"""
Training script for Multi-Bridge Fleet Management (v0.5)

Improvements:
- 8 rural strategies (was 5)
- Enhanced urban degradation penalties
- Diverse bridge ages (20-50 years)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import argparse
from collections import deque
from tqdm import tqdm
import sys
from torch.amp import autocast, GradScaler

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from fleet_environment_v05 import (
    MultiBridgeFleetV05, FleetConfig, UrbanAgentDQN, RuralAgentDQN,
    BridgeCluster, FLEET_ACTIONS, RURAL_STRATEGIES
)


class NStepBuffer:
    """N-step replay buffer without prioritization (Phase 2.2)"""
    def __init__(self, capacity: int, n_steps: int = 3, gamma: float = 0.99):
        self.capacity = capacity
        self.n_steps = n_steps
        self.gamma = gamma
        self.n_step_buffer = deque(maxlen=n_steps)
        
        # Storage
        self.buffer = []
        self.position = 0
        self.size = 0
    
    def push(self, urban_state, urban_actions, rural_state, rural_action,
             reward, next_urban_state, next_rural_state, done):
        """Add experience to n-step buffer and store when ready"""
        self.n_step_buffer.append((
            urban_state, urban_actions, rural_state, rural_action,
            reward, next_urban_state, next_rural_state, done
        ))
        
        # When n-step buffer is full or episode ends, compute n-step return
        if len(self.n_step_buffer) == self.n_steps or done:
            n_step_reward = 0.0
            for i, (_, _, _, _, r, _, _, _) in enumerate(self.n_step_buffer):
                n_step_reward += (self.gamma ** i) * r
            
            # Store (s_0, a_0, n_step_reward, s_n, done_n)
            s0_urban, a0_urban, s0_rural, a0_rural = self.n_step_buffer[0][:4]
            sn_urban, sn_rural, done_n = self.n_step_buffer[-1][5:8]
            
            experience = (
                s0_urban, a0_urban, s0_rural, a0_rural,
                n_step_reward, sn_urban, sn_rural, done_n
            )
            
            if len(self.buffer) < self.capacity:
                self.buffer.append(experience)
            else:
                self.buffer[self.position] = experience
            
            self.position = (self.position + 1) % self.capacity
            self.size = len(self.buffer)
            
            # Clear n-step buffer if episode ended
            if done:
                self.n_step_buffer.clear()
    
    def sample(self, batch_size: int):
        """Sample random batch (uniform sampling, no prioritization)"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]
        
        batch_urban_states = []
        batch_urban_actions = []
        batch_rural_states = []
        batch_rural_actions = []
        batch_rewards = []
        batch_next_urban_states = []
        batch_next_rural_states = []
        batch_dones = []
        
        for experience in batch:
            u_s, u_a, r_s, r_a, rew, next_u_s, next_r_s, d = experience
            batch_urban_states.append(u_s)
            batch_urban_actions.append(u_a)
            batch_rural_states.append(r_s)
            batch_rural_actions.append(r_a)
            batch_rewards.append(rew)
            batch_next_urban_states.append(next_u_s)
            batch_next_rural_states.append(next_r_s)
            batch_dones.append(float(d))
        
        return (batch_urban_states, batch_urban_actions, batch_rural_states,
                batch_rural_actions, batch_rewards, batch_next_urban_states,
                batch_next_rural_states, batch_dones)
    
    def __len__(self):
        return len(self.buffer)


class PrioritizedNStepBuffer:
    """Prioritized N-step replay buffer for both agents
    Phase 2.2: N-step returns for better sample efficiency
    Phase 2.3: Prioritized sampling based on TD-error for faster convergence
    """
    def __init__(self, capacity: int, n_steps: int = 3, gamma: float = 0.99, 
                 alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        self.capacity = capacity
        self.n_steps = n_steps
        self.gamma = gamma
        self.alpha = alpha  # Priority exponent (0=uniform, 1=full prioritization)
        self.beta = beta    # Importance sampling exponent
        self.beta_increment = beta_increment
        self.n_step_buffer = deque(maxlen=n_steps)
        
        # Storage
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
    
    def push(self, urban_state, urban_actions, rural_state, rural_action,
             reward, next_urban_state, next_rural_state, done):
        """Add experience to n-step buffer and store when ready"""
        self.n_step_buffer.append((
            urban_state, urban_actions, rural_state, rural_action,
            reward, next_urban_state, next_rural_state, done
        ))
        
        # When n-step buffer is full or episode ends, compute n-step return
        if len(self.n_step_buffer) == self.n_steps or done:
            n_step_reward = 0.0
            for i, (_, _, _, _, r, _, _, _) in enumerate(self.n_step_buffer):
                n_step_reward += (self.gamma ** i) * r
            
            # Store (s_0, a_0, n_step_reward, s_n, done_n)
            s0_urban, a0_urban, s0_rural, a0_rural = self.n_step_buffer[0][:4]
            sn_urban, sn_rural, done_n = self.n_step_buffer[-1][5:8]
            
            experience = (
                s0_urban, a0_urban, s0_rural, a0_rural,
                n_step_reward, sn_urban, sn_rural, done_n
            )
            
            # Max priority for new experiences
            max_priority = self.priorities[:self.size].max() if self.size > 0 else 1.0
            
            if len(self.buffer) < self.capacity:
                self.buffer.append(experience)
            else:
                self.buffer[self.position] = experience
            
            self.priorities[self.position] = max_priority
            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            
            # Clear n-step buffer if episode ends
            if done:
                self.n_step_buffer.clear()
    
    def sample(self, batch_size: int):
        """Sample batch with prioritized sampling"""
        # Normalize priorities
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs_sum = probs.sum()
        
        # Handle edge case: if sum is 0 or nan, use uniform distribution
        if probs_sum == 0 or np.isnan(probs_sum) or np.isinf(probs_sum):
            probs = np.ones(self.size) / self.size
        else:
            probs /= probs_sum
            # Clip very small probabilities to avoid numerical issues
            probs = np.clip(probs, 1e-8, 1.0)
            probs /= probs.sum()  # Re-normalize after clipping
        
        # Sample indices based on priorities
        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)
        
        # Importance sampling weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
        # Increment beta towards 1
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # Get samples
        batch = [self.buffer[i] for i in indices]
        
        urban_states = np.array([b[0] for b in batch], dtype=np.float32)
        urban_actions = np.array([b[1] for b in batch], dtype=np.int64)
        rural_states = np.array([b[2] for b in batch], dtype=np.float32)
        rural_actions = np.array([b[3] for b in batch], dtype=np.int64)
        rewards = np.array([b[4] for b in batch], dtype=np.float32)
        next_urban_states = np.array([b[5] for b in batch], dtype=np.float32)
        next_rural_states = np.array([b[6] for b in batch], dtype=np.float32)
        dones = np.array([b[7] for b in batch], dtype=np.float32)
        
        return (urban_states, urban_actions, rural_states, rural_actions,
                rewards, next_urban_states, next_rural_states, dones, 
                indices, weights)
    
    def update_priorities(self, indices, td_errors):
        """Update priorities based on TD-errors"""
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6  # Small epsilon to avoid zero priority
    
    def __len__(self):
        return self.size


def train_fleet_management_v05(cfg: FleetConfig, n_episodes: int, save_dir: str = "outputs_v05", phase: str = '2.3'):
    """
    v0.5 Cooperative multi-agent training with improvements
    """
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    (save_dir / "models").mkdir(exist_ok=True)
    (save_dir / "logs").mkdir(exist_ok=True)
    
    # Initialize environment and agents
    fleet = MultiBridgeFleetV05(cfg)
    
    # Create base models
    urban_agent = UrbanAgentDQN(state_dim=81, n_bridges=20, n_actions=5).to(cfg.device)
    urban_target = UrbanAgentDQN(state_dim=81, n_bridges=20, n_actions=5).to(cfg.device)
    urban_target.load_state_dict(urban_agent.state_dict())
    urban_target.eval()
    
    rural_agent = RuralAgentDQN(state_dim=10, n_strategies=8).to(cfg.device)  # 8 strategies
    rural_target = RuralAgentDQN(state_dim=10, n_strategies=8).to(cfg.device)
    rural_target.load_state_dict(rural_agent.state_dict())
    rural_target.eval()
    
    # Phase 1 Optimization: Apply torch.compile() for model compilation
    # Expected speedup: 1.3-2x
    # Note: torch.compile() requires Triton which is not available on Windows
    # Keeping models in eager mode for Windows compatibility
    use_compile = False  # Set to True if Triton is available (Linux/WSL2)
    if cfg.device == 'cuda' and use_compile:
        try:
            print("Compiling models with torch.compile() (reduce-overhead mode)...")
            urban_agent = torch.compile(urban_agent, mode="reduce-overhead")
            urban_target = torch.compile(urban_target, mode="reduce-overhead")
            rural_agent = torch.compile(rural_agent, mode="reduce-overhead")
            rural_target = torch.compile(rural_target, mode="reduce-overhead")
            print("Models compiled successfully!")
        except Exception as e:
            print(f"Warning: torch.compile() failed ({e}). Continuing without compilation...")
            print("Models will run in eager mode (no compilation speedup).")
    else:
        print("Running in eager mode (torch.compile() disabled for Windows compatibility)")
    
    urban_optimizer = optim.AdamW(urban_agent.parameters(), lr=cfg.lr, weight_decay=1e-5)
    rural_optimizer = optim.AdamW(rural_agent.parameters(), lr=cfg.lr, weight_decay=1e-5)
    
    # Phase 1 Optimization: Mixed Precision Training (AMP)
    # Expected speedup: 1.5-2x, reduces memory usage by ~50%
    scaler = GradScaler('cuda') if cfg.device == 'cuda' else None
    
    # Phase 2.2 & 2.3 Optimization: Prioritized N-step Learning
    # N-step (n=3): 1.5-2x better sample efficiency
    # PER: 2-3x faster convergence with TD-error prioritization
    use_per = (phase == '2.3')
    if use_per:
        buffer = PrioritizedNStepBuffer(cfg.buffer_capacity, n_steps=3, gamma=cfg.gamma,
                                         alpha=0.6, beta=0.4, beta_increment=0.001)
    else:
        # Phase 2.2: N-step Learning only (no prioritization)
        buffer = NStepBuffer(cfg.buffer_capacity, n_steps=3, gamma=cfg.gamma)
    
    # Training tracking
    rewards_history = []
    urban_rewards = []
    rural_rewards = []
    costs_history = []
    losses_urban = []
    losses_rural = []
    total_steps = 0
    
    print("\n" + "="*80)
    print("MULTI-BRIDGE FLEET MANAGEMENT DQN v0.5 TRAINING (100 BRIDGES)")
    if use_per:
        print("Phase 2.3: Prioritized Experience Replay (PER)")
        print("Previous: N-step Learning + Dueling DQN + AMP + Double DQN")
    else:
        print("Phase 2.2: N-step Learning (n=3)")
        print("Previous: Dueling DQN + AMP + Double DQN")
    print("="*80)
    print(f"Episodes: {n_episodes}")
    print(f"Device: {cfg.device}")
    print(f"Fleet: {cfg.n_urban_bridges} urban + {cfg.n_rural_bridges} rural = {cfg.n_urban_bridges + cfg.n_rural_bridges} bridges")
    print(f"Total Budget: ${cfg.total_annual_budget}k/year (SEVERE DEFICIT - 20%)")
    print(f"  Urban: ${cfg.total_annual_budget * cfg.urban_budget_share}k ({cfg.urban_budget_share*100:.0f}%)")
    print(f"  Rural: ${cfg.total_annual_budget * cfg.rural_budget_share}k ({cfg.rural_budget_share*100:.0f}%)")
    print(f"  Carryover: {cfg.budget_carryover*100:.0f}% (NO CARRYOVER - realistic constraint)")
    print(f"Horizon: {cfg.horizon_years} years")
    print(f"Batch Size: {cfg.batch_size} | Learning Rate: {cfg.lr}")
    print(f"Buffer: {cfg.buffer_capacity} | Gradient Clip: {cfg.gradient_clip}")
    print(f"Cost Penalty: {cfg.cost_lambda} (3x stronger)")
    print(f"\nv0.5.1_lack Budget Deficit Scenario (20% shortage):")
    print(f"  - Annual budget: $56k (20% less than needed)")
    print(f"  - Carryover: 0% (no carryover - strict annual reset)")
    print(f"  - Overspend penalty: 5x + quadratic")
    print(f"  - High usage penalty: >90% warning, >98% critical")
    print(f"  - Cost penalty: 3x (severe cost consciousness)")
    print(f"\nv0.5 Features:")
    print(f"  - Diverse bridge ages: 20-50 years")
    print(f"  - Enhanced urban penalties: Degradation={cfg.urban_degradation_penalty}, Critical={cfg.urban_critical_penalty}")
    print(f"  - Rural strategies expanded: 5 -> 8 (added Preventive, Balanced, Adaptive)")
    print(f"  - Cross-subsidy budget sharing + Unified municipality reward")
    print("="*80 + "\n")
    
    for episode in tqdm(range(n_episodes), desc="Training Fleet Management v0.5"):
        urban_state, rural_state = fleet.reset()
        episode_reward = 0
        episode_cost = 0
        episode_loss_urban = []
        episode_loss_rural = []
        episode_urban_reward = 0
        episode_rural_reward = 0
        
        # Epsilon decay
        eps = cfg.eps_end + (cfg.eps_start - cfg.eps_end) * \
              max(0, 1 - episode / cfg.eps_decay_episodes)
        
        for t in range(cfg.horizon_years):
            # Urban agent: Select action for each bridge
            urban_actions = []
            if np.random.random() < eps:
                # Exploration: random actions
                urban_actions = [np.random.randint(0, 5) for _ in range(cfg.n_urban_bridges)]
            else:
                # Exploitation: greedy actions
                with torch.no_grad():
                    urban_state_t = torch.FloatTensor(urban_state).unsqueeze(0).to(cfg.device)
                    q_values_batch = urban_agent(urban_state_t)  # [1, n_urban_bridges, 5]
                    q_values = q_values_batch[0]  # [n_urban_bridges, 5]
                    actions_tensor = q_values.argmax(dim=1)  # [n_urban_bridges]
                    # Convert tensor to list safely
                    urban_actions = [int(actions_tensor[i].item()) for i in range(actions_tensor.size(0))]
            
            # Rural agent: Select strategy (8 options now)
            if np.random.random() < eps:
                rural_action = np.random.randint(0, 8)
            else:
                with torch.no_grad():
                    rural_state_t = torch.FloatTensor(rural_state).unsqueeze(0).to(cfg.device)
                    q_values = rural_agent(rural_state_t)[0]
                    rural_action = int(q_values.argmax())
            
            # Execute actions
            (next_urban_state, next_rural_state), reward, done, info = fleet.step(
                urban_actions, rural_action
            )
            
            # NEW v0.5: Use unified municipality reward for both agents
            municipality_reward = info.get('municipality_reward', reward)
            
            # Store experience with unified reward
            buffer.push(
                urban_state, urban_actions, rural_state, rural_action,
                municipality_reward, next_urban_state, next_rural_state, done
            )
            
            episode_reward += municipality_reward
            episode_cost += info.get('total_cost', info.get('urban_spent', 0) + info.get('rural_spent', 0))
            episode_urban_reward += info['urban_reward']
            episode_rural_reward += info['rural_reward']
            
            urban_state = next_urban_state
            rural_state = next_rural_state
            total_steps += 1
            
            # Training step (if enough data)
            if len(buffer) >= cfg.batch_size:
                if use_per:
                    batch = buffer.sample(cfg.batch_size)
                    (batch_urban_states, batch_urban_actions, batch_rural_states, 
                     batch_rural_actions, batch_rewards, batch_next_urban_states,
                     batch_next_rural_states, batch_dones, sample_indices, importance_weights) = batch
                else:
                    # Phase 2.2: No importance weights
                    batch = buffer.sample(cfg.batch_size)
                    (batch_urban_states, batch_urban_actions, batch_rural_states, 
                     batch_rural_actions, batch_rewards, batch_next_urban_states,
                     batch_next_rural_states, batch_dones) = batch
                    importance_weights = np.ones(cfg.batch_size)
                    sample_indices = None
                
                # Convert to tensors
                batch_urban_states_t = torch.FloatTensor(batch_urban_states).to(cfg.device)
                batch_urban_actions_t = torch.LongTensor(batch_urban_actions).to(cfg.device)
                
                # Ensure batch_urban_actions_t is [batch_size, n_urban_bridges] then add dimension for gather
                if batch_urban_actions_t.ndim == 1:
                    batch_urban_actions_t = batch_urban_actions_t.view(cfg.batch_size, cfg.n_urban_bridges)
                elif batch_urban_actions_t.ndim != 2:
                    raise ValueError(f"Unexpected batch_urban_actions_t dimensions: {batch_urban_actions_t.ndim}, shape: {batch_urban_actions_t.shape}")
                # Now batch_urban_actions_t is guaranteed to be [batch, n_urban_bridges]
                batch_urban_actions_for_gather = batch_urban_actions_t.unsqueeze(2)  # [batch, n_urban_bridges, 1]
                
                batch_rural_states_t = torch.FloatTensor(batch_rural_states).to(cfg.device)
                batch_rural_actions_t = torch.LongTensor(batch_rural_actions).to(cfg.device)
                batch_rewards_t = torch.FloatTensor(batch_rewards).to(cfg.device)
                batch_next_urban_states_t = torch.FloatTensor(batch_next_urban_states).to(cfg.device)
                batch_next_rural_states_t = torch.FloatTensor(batch_next_rural_states).to(cfg.device)
                batch_dones_t = torch.FloatTensor(batch_dones).to(cfg.device)
                
                # Phase 2.3: Importance sampling weights for PER (Phase 2.2: all weights = 1.0)
                importance_weights_t = torch.FloatTensor(importance_weights).to(cfg.device)
                
                # Train Urban Agent with AMP and Double DQN
                urban_optimizer.zero_grad()
                
                # Use autocast for forward pass (AMP)
                if scaler is not None:
                    with autocast('cuda'):
                        urban_q_values = urban_agent(batch_urban_states_t)  # [batch, 20, 5]
                        # Emergency debug: check shapes before gather
                        if urban_q_values.ndim != 3 or batch_urban_actions_for_gather.ndim != 3:
                            raise RuntimeError(
                                f"Shape mismatch before gather:\n"
                                f"  urban_q_values: {urban_q_values.shape} (ndim={urban_q_values.ndim})\n"
                                f"  batch_urban_actions_for_gather: {batch_urban_actions_for_gather.shape} (ndim={batch_urban_actions_for_gather.ndim})\n"
                                f"  Expected: urban_q_values [batch, 20, 5], actions [batch, 20, 1]"
                            )
                        urban_q_selected = urban_q_values.gather(2, batch_urban_actions_for_gather).squeeze(2)
                        urban_q_selected = urban_q_selected.mean(dim=1)  # Average over bridges
                        
                        # Phase 1 Optimization: Double DQN
                        # Phase 2.2: N-step Learning - batch_rewards_t already contains n-step returns
                        # Use policy network to select actions, target network to evaluate
                        with torch.no_grad():
                            next_urban_actions = urban_agent(batch_next_urban_states_t).argmax(dim=2)  # [batch, 20]
                            next_urban_q_values = urban_target(batch_next_urban_states_t)  # [batch, 20, 5]
                            next_urban_q = next_urban_q_values.gather(2, next_urban_actions.unsqueeze(2)).squeeze(2)
                            next_urban_q = next_urban_q.mean(dim=1)  # Average over bridges
                            # N-step TD target: R_n + gamma^n * Q(s_n, a*)
                            urban_targets = batch_rewards_t + (cfg.gamma ** buffer.n_steps) * next_urban_q * (1 - batch_dones_t)
                        
                        # Phase 2.3: Weighted loss with importance sampling
                        urban_td_errors = torch.abs(urban_q_selected - urban_targets)
                        urban_loss = (importance_weights_t * (urban_td_errors ** 2)).mean()
                    
                    # Scaled backpropagation
                    scaler.scale(urban_loss).backward()
                    scaler.unscale_(urban_optimizer)
                    torch.nn.utils.clip_grad_norm_(urban_agent.parameters(), cfg.gradient_clip)
                    scaler.step(urban_optimizer)
                    scaler.update()
                else:
                    # CPU fallback without AMP
                    urban_q_values = urban_agent(batch_urban_states_t)
                    urban_q_selected = urban_q_values.gather(2, batch_urban_actions_for_gather).squeeze(2)
                    urban_q_selected = urban_q_selected.mean(dim=1)
                    
                    with torch.no_grad():
                        next_urban_actions = urban_agent(batch_next_urban_states_t).argmax(dim=2)
                        next_urban_q_values = urban_target(batch_next_urban_states_t)
                        next_urban_q = next_urban_q_values.gather(2, next_urban_actions.unsqueeze(2)).squeeze(2)
                        next_urban_q = next_urban_q.mean(dim=1)
                        # N-step TD target: R_n + gamma^n * Q(s_n, a*)
                        urban_targets = batch_rewards_t + (cfg.gamma ** buffer.n_steps) * next_urban_q * (1 - batch_dones_t)
                    
                    # Phase 2.3: Weighted loss with importance sampling
                    urban_td_errors = torch.abs(urban_q_selected - urban_targets)
                    urban_loss = (importance_weights_t * (urban_td_errors ** 2)).mean()
                    urban_loss.backward()
                    torch.nn.utils.clip_grad_norm_(urban_agent.parameters(), cfg.gradient_clip)
                    urban_optimizer.step()
                
                episode_loss_urban.append(urban_loss.item())
                
                # Train Rural Agent with AMP and Double DQN
                rural_optimizer.zero_grad()
                
                # Use autocast for forward pass (AMP)
                if scaler is not None:
                    with autocast('cuda'):
                        rural_q_values = rural_agent(batch_rural_states_t)
                        rural_q_selected = rural_q_values.gather(1, batch_rural_actions_t.unsqueeze(1)).squeeze()
                        
                        # Phase 1 Optimization: Double DQN
                        # Phase 2.2: N-step Learning - batch_rewards_t already contains n-step returns
                        # Use policy network to select actions, target network to evaluate
                        with torch.no_grad():
                            next_rural_actions = rural_agent(batch_next_rural_states_t).argmax(dim=1)
                            next_rural_q_values = rural_target(batch_next_rural_states_t)
                            next_rural_q = next_rural_q_values.gather(1, next_rural_actions.unsqueeze(1)).squeeze()
                            # N-step TD target: R_n + gamma^n * Q(s_n, a*)
                            rural_targets = batch_rewards_t + (cfg.gamma ** buffer.n_steps) * next_rural_q * (1 - batch_dones_t)
                        
                        # Phase 2.3: Weighted loss with importance sampling
                        rural_td_errors = torch.abs(rural_q_selected - rural_targets)
                        rural_loss = (importance_weights_t * (rural_td_errors ** 2)).mean()
                    
                    # Scaled backpropagation
                    scaler.scale(rural_loss).backward()
                    scaler.unscale_(rural_optimizer)
                    torch.nn.utils.clip_grad_norm_(rural_agent.parameters(), cfg.gradient_clip)
                    scaler.step(rural_optimizer)
                    scaler.update()
                else:
                    # CPU fallback without AMP
                    rural_q_values = rural_agent(batch_rural_states_t)
                    rural_q_selected = rural_q_values.gather(1, batch_rural_actions_t.unsqueeze(1)).squeeze()
                    
                    with torch.no_grad():
                        next_rural_actions = rural_agent(batch_next_rural_states_t).argmax(dim=1)
                        next_rural_q_values = rural_target(batch_next_rural_states_t)
                        next_rural_q = next_rural_q_values.gather(1, next_rural_actions.unsqueeze(1)).squeeze()
                        # N-step TD target: R_n + gamma^n * Q(s_n, a*)
                        rural_targets = batch_rewards_t + (cfg.gamma ** buffer.n_steps) * next_rural_q * (1 - batch_dones_t)
                    
                    # Phase 2.3: Weighted loss with importance sampling
                    rural_td_errors = torch.abs(rural_q_selected - rural_targets)
                    rural_loss = (importance_weights_t * (rural_td_errors ** 2)).mean()
                    rural_loss.backward()
                    torch.nn.utils.clip_grad_norm_(rural_agent.parameters(), cfg.gradient_clip)
                    rural_optimizer.step()
                
                episode_loss_rural.append(rural_loss.item())
                
                # Phase 2.3: Update priorities based on combined TD-errors
                if use_per:
                    combined_td_errors = (urban_td_errors + rural_td_errors).detach().cpu().numpy()
                    buffer.update_priorities(sample_indices, combined_td_errors)
            
            # Sync target networks
            if total_steps % cfg.target_sync_steps == 0:
                urban_target.load_state_dict(urban_agent.state_dict())
                rural_target.load_state_dict(rural_agent.state_dict())
            
            if done:
                break
        
        # Record episode statistics
        rewards_history.append(episode_reward)
        urban_rewards.append(episode_urban_reward)
        rural_rewards.append(episode_rural_reward)
        costs_history.append(episode_cost)
        if episode_loss_urban:
            losses_urban.append(np.mean(episode_loss_urban))
        if episode_loss_rural:
            losses_rural.append(np.mean(episode_loss_rural))
        
        # Logging
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            avg_urban = np.mean(urban_rewards[-100:])
            avg_rural = np.mean(rural_rewards[-100:])
            avg_cost = np.mean(costs_history[-100:])
            avg_loss_urban = np.mean(losses_urban[-100:]) if losses_urban else 0
            avg_loss_rural = np.mean(losses_rural[-100:]) if losses_rural else 0
            
            print(f"\nEpisode {episode+1}/{n_episodes}")
            print(f"  Municipality Reward (last 100): {avg_reward:.2f}")
            print(f"    Urban Component: {avg_urban:.2f} | Rural Component: {avg_rural:.2f}")
            print(f"  Avg Cost: ${avg_cost:.0f}k")
            print(f"  Loss - Urban: {avg_loss_urban:.4f} | Rural: {avg_loss_rural:.4f}")
            print(f"  Epsilon: {eps:.3f}")
            print(f"  Buffer: {len(buffer)}")
        
        # Save checkpoints
        if (episode + 1) % 500 == 0:
            checkpoint = {
                'episode': episode + 1,
                'urban_agent': urban_agent.state_dict(),
                'rural_agent': rural_agent.state_dict(),
                'urban_optimizer': urban_optimizer.state_dict(),
                'rural_optimizer': rural_optimizer.state_dict(),
                'rewards_history': rewards_history,
                'costs_history': costs_history
            }
            torch.save(checkpoint, save_dir / "models" / f"checkpoint_ep{episode+1}.pt")
            print(f"\nCheckpoint saved: checkpoint_ep{episode+1}.pt")
    
    # Save final models
    torch.save(urban_agent, save_dir / "models" / "urban_agent_final.pt")
    torch.save(rural_agent, save_dir / "models" / "rural_agent_final.pt")
    
    # Save final checkpoint
    final_checkpoint = {
        'episode': n_episodes,
        'urban_agent': urban_agent.state_dict(),
        'rural_agent': rural_agent.state_dict(),
        'urban_optimizer': urban_optimizer.state_dict(),
        'rural_optimizer': rural_optimizer.state_dict(),
        'rewards_history': rewards_history,
        'urban_rewards': urban_rewards,
        'rural_rewards': rural_rewards,
        'costs_history': costs_history,
        'losses_urban': losses_urban,
        'losses_rural': losses_rural
    }
    torch.save(final_checkpoint, save_dir / "models" / "final_checkpoint.pt")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE - v0.5 (Cross-Subsidy + Unified Reward)")
    print("="*80)
    print(f"Models saved:")
    print(f"  Urban Agent: {save_dir / 'models' / 'urban_agent_final.pt'}")
    print(f"  Rural Agent: {save_dir / 'models' / 'rural_agent_final.pt'}")
    print(f"\nMunicipality Performance (last 100 episodes):")
    print(f"  Total Municipality Reward: {np.mean(rewards_history[-100:]):.2f}")
    print(f"    Urban Component: {np.mean(urban_rewards[-100:]):.2f}")
    print(f"    Rural Component: {np.mean(rural_rewards[-100:]):.2f}")
    print(f"  Average Cost: ${np.mean(costs_history[-100:]):.0f}k")
    print(f"\nFeatures:")
    print(f"  ✓ Cross-subsidy budget sharing (Urban ↔ Rural)")
    print(f"  ✓ Unified municipality reward (cooperative objective)")
    print(f"  ✓ Diverse bridge ages (20-50 years)")
    print(f"  ✓ Enhanced Urban penalties (degradation: 10.0, critical: 30.0)")
    print(f"  ✓ 8 Rural strategies (expanded from 5)")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Train Fleet Management v0.5")
    parser.add_argument('--episodes', type=int, default=1000, help="Number of episodes")
    parser.add_argument('--device', type=str, default='cuda', help="Device (cuda/cpu)")
    parser.add_argument('--output', type=str, default='outputs_v05', help="Output directory")
    parser.add_argument('--phase', type=str, default='2.3', choices=['2.2', '2.3'], 
                        help="Phase: 2.2 (N-step only) or 2.3 (N-step + PER)")
    args = parser.parse_args()
    
    cfg = FleetConfig()
    cfg.device = args.device if torch.cuda.is_available() else 'cpu'
    
    train_fleet_management_v05(cfg, args.episodes, args.output, phase=args.phase)


if __name__ == "__main__":
    main()
