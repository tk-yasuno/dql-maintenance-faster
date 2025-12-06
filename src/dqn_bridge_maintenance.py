"""
Deep Q-Network for Bridge Maintenance Decision Support

Core implementation of:
- BridgeEnv: 3-state MDP with stochastic transitions
- ExperienceBuffer: Replay buffer for off-policy learning
- DQN: Multi-layer perceptron Q-network
- train_dqn: Training loop with epsilon-greedy exploration

Based on NBI-derived transition matrices and health-cost reward function.
"""

import math
import random
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ----- MDP Constants (NBI-derived) -----

STATE_NAMES = ["Good", "Fair", "Poor"]  # 0, 1, 2
ACTION_NAMES = ["None", "Work31", "Work33", "Work34", "Work35", "Work38"]

# Transition matrices: P[a][s][s'] = Pr(s'|s,a)
# Each action has a 3x3 matrix (current state -> next state)
TRANSITIONS = {
    0: np.array([  # None (do nothing)
        [0.99, 0.01, 0.00],  # from Good
        [0.00, 0.98, 0.02],  # from Fair
        [0.00, 0.00, 1.00],  # from Poor
    ]),
    1: np.array([  # Work 31 (major rehabilitation)
        [0.87, 0.05, 0.08],
        [0.02, 0.97, 0.01],
        [0.21, 0.10, 0.68],
    ]),
    2: np.array([  # Work 33 (rehabilitation) - same as None in paper
        [0.99, 0.01, 0.00],
        [0.00, 0.98, 0.02],
        [0.00, 0.00, 1.00],
    ]),
    3: np.array([  # Work 34 (deck work)
        [0.87, 0.13, 0.00],
        [0.03, 0.97, 0.00],
        [0.00, 0.00, 1.00],
    ]),
    4: np.array([  # Work 35 (deck replacement)
        [0.95, 0.05, 0.00],
        [0.02, 0.97, 0.01],
        [0.06, 0.20, 0.74],
    ]),
    5: np.array([  # Work 38 (widening)
        [0.90, 0.08, 0.02],
        [0.02, 0.97, 0.01],
        [0.00, 0.17, 0.83],
    ]),
}

# Average action costs (USD thousands)
ACTION_COST_KUSD = np.array([
    0.0,      # None
    2279.69,  # Work 31
    1018.62,  # Work 33
    766.76,   # Work 34
    1005.71,  # Work 35
    3126.26,  # Work 38
], dtype=np.float32)

# Health transition reward table: R[from_state][to_state]
HEALTH_REWARD = np.array([
    [3, -1, -3],  # from Good to Good/Fair/Poor
    [2,  0, -2],  # from Fair to Good/Fair/Poor
    [5,  2, -1],  # from Poor to Good/Fair/Poor
], dtype=np.float32)


# ----- Configuration -----

@dataclass
class Config:
    """Training and MDP hyperparameters"""
    # MDP parameters
    gamma: float = 0.95  # discount factor
    horizon_years: int = 30  # episode length
    cost_lambda: float = 1e-3  # cost penalty scaling (per USD thousand)
    
    # Training parameters
    lr: float = 1.5e-3  # learning rate
    eps_start: float = 1.0  # initial exploration
    eps_end: float = 0.1  # final exploration
    eps_decay_episodes: int = 2000  # linear decay schedule
    
    # Replay buffer
    buffer_capacity: int = 1000
    batch_size: int = 32
    
    # Network sync
    target_sync_steps: int = 500  # update target network frequency
    
    # Environment
    seed: int = 42
    device: str = "cpu"  # or "cuda" if available
    
    def __post_init__(self):
        if torch.cuda.is_available() and self.device == "cuda":
            self.device = "cuda"


# ----- Bridge Environment -----

class BridgeEnv:
    """
    3-state MDP for single-bridge maintenance.
    
    States: 0=Good, 1=Fair, 2=Poor
    Actions: 0=None, 1-5=Work types (31,33,34,35,38)
    Transitions: Stochastic based on NBI-derived matrices
    Reward: Health improvement - cost penalty
    """
    
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.state = None
        self.t = 0
        
    def reset(self, init_state: Optional[int] = None) -> int:
        """Reset to initial state (random if not specified)"""
        self.t = 0
        if init_state is not None:
            self.state = init_state
        else:
            self.state = np.random.choice([0, 1, 2])
        return self.state
    
    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """
        Execute action and return (next_state, reward, done, info)
        
        Args:
            action: Action index 0-5
            
        Returns:
            next_state: Next state index
            reward: Health reward - cost penalty
            done: True if horizon reached
            info: Diagnostic dict
        """
        # Sample next state from transition probabilities
        probs = TRANSITIONS[action][self.state]
        # Normalize to handle floating point rounding errors
        probs = probs / probs.sum()
        next_state = np.random.choice([0, 1, 2], p=probs)
        
        # Health transition reward
        health_r = HEALTH_REWARD[self.state, next_state]
        
        # Cost penalty
        cost_penalty = -self.cfg.cost_lambda * ACTION_COST_KUSD[action]
        
        # Total reward
        reward = float(health_r + cost_penalty)
        
        # Update state and time
        self.state = next_state
        self.t += 1
        done = self.t >= self.cfg.horizon_years
        
        info = {
            "year": self.t,
            "next_state": next_state,
            "health_reward": float(health_r),
            "cost_penalty": float(cost_penalty),
            "action_name": ACTION_NAMES[action],
        }
        
        return next_state, reward, done, info


# ----- Experience Replay Buffer -----

class ExperienceBuffer:
    """
    Circular replay buffer for storing (s, a, r, s', done) transitions.
    Implements uniform sampling for off-policy learning.
    """
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = []
        self.pos = 0
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def push(self, s: int, a: int, r: float, s_next: int, done: bool):
        """Add transition to buffer"""
        exp = (s, a, r, s_next, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(exp)
        else:
            self.buffer[self.pos] = exp
            self.pos = (self.pos + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """Sample random batch of transitions"""
        idxs = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idxs]
        
        # Unpack batch
        s, a, r, s_next, done = zip(*batch)
        
        return (
            np.array(s, dtype=np.int64),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(s_next, dtype=np.int64),
            np.array(done, dtype=np.uint8),
        )


# ----- DQN Network -----

class DQN(nn.Module):
    """
    Multi-layer perceptron Q-network.
    
    Input: One-hot encoded state (3 dims)
    Output: Q-values for each action (6 dims)
    Architecture: [3] -> [64] -> [128] -> [64] -> [6]
    """
    
    def __init__(self, n_states: int = 3, n_actions: int = 6):
        super().__init__()
        self.n_states = n_states
        self.n_actions = n_actions
        
        self.net = nn.Sequential(
            nn.Linear(n_states, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: One-hot encoded state batch [batch_size, n_states]
            
        Returns:
            Q-values [batch_size, n_actions]
        """
        return self.net(x)


def one_hot_state(s_batch: torch.Tensor, device: str) -> torch.Tensor:
    """Convert state indices to one-hot encoding"""
    return torch.eye(3)[s_batch].to(device)


# ----- Training Loop -----

def train_dqn(
    cfg: Config,
    num_episodes: int = 2000,
    verbose: bool = True,
) -> Tuple[DQN, List[float]]:
    """
    Train DQN agent with experience replay and epsilon-greedy exploration.
    
    Args:
        cfg: Configuration object
        num_episodes: Number of training episodes
        verbose: Print progress
        
    Returns:
        net: Trained Q-network
        rewards_history: List of episode returns
    """
    # Set seeds
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    
    # Initialize environment and buffer
    env = BridgeEnv(cfg)
    buffer = ExperienceBuffer(cfg.buffer_capacity)
    
    # Initialize networks (policy and target)
    net = DQN().to(cfg.device)
    tgt_net = DQN().to(cfg.device)
    tgt_net.load_state_dict(net.state_dict())
    
    # Optimizer and loss
    optimizer = optim.Adam(net.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    
    # Training state
    rewards_history = []
    eps = cfg.eps_start
    eps_decay = (cfg.eps_start - cfg.eps_end) / max(1, cfg.eps_decay_episodes)
    steps = 0
    
    for ep in range(num_episodes):
        s = env.reset()
        ep_reward = 0.0
        done = False
        
        # Episode loop
        while not done:
            steps += 1
            
            # Epsilon-greedy action selection
            if random.random() < eps:
                a = random.randrange(6)
            else:
                with torch.no_grad():
                    s_onehot = one_hot_state(torch.tensor([s]), cfg.device)
                    q_values = net(s_onehot)
                    a = int(torch.argmax(q_values).item())
            
            # Environment step
            s_next, r, done, _ = env.step(a)
            buffer.push(s, a, r, s_next, done)
            s = s_next
            ep_reward += r
            
            # Optimization step
            if len(buffer) >= cfg.batch_size:
                s_b, a_b, r_b, sn_b, d_b = buffer.sample(cfg.batch_size)
                
                # Convert to tensors
                s_b_t = one_hot_state(torch.tensor(s_b), cfg.device)
                sn_b_t = one_hot_state(torch.tensor(sn_b), cfg.device)
                a_b_t = torch.tensor(a_b, dtype=torch.long).unsqueeze(-1).to(cfg.device)
                r_b_t = torch.tensor(r_b).to(cfg.device)
                d_b_t = torch.tensor(d_b, dtype=torch.float32).to(cfg.device)
                
                # Compute Q(s,a) for taken actions
                q_vals = net(s_b_t).gather(1, a_b_t).squeeze(-1)
                
                # Compute target: r + γ * max_a' Q_target(s', a') * (1 - done)
                with torch.no_grad():
                    max_next_q = tgt_net(sn_b_t).max(1)[0]
                    targets = r_b_t + cfg.gamma * max_next_q * (1 - d_b_t)
                
                # MSE loss
                loss = loss_fn(q_vals, targets)
                
                # Backprop
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Sync target network
            if steps % cfg.target_sync_steps == 0:
                tgt_net.load_state_dict(net.state_dict())
        
        # Episode complete
        rewards_history.append(ep_reward)
        
        # Decay epsilon
        eps = max(cfg.eps_end, eps - eps_decay)
        
        # Logging
        if verbose and (ep + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"Episode {ep+1}/{num_episodes} | "
                  f"Avg Reward (last 100): {avg_reward:.2f} | "
                  f"Epsilon: {eps:.3f}")
    
    return net, rewards_history


# ----- Policy Simulation -----

def simulate_policy(
    net: DQN,
    cfg: Config,
    init_state: int,
    years: int = 30,
    deterministic: bool = True,
) -> Tuple[List[int], List[int], List[float]]:
    """
    Simulate learned policy from initial state.
    
    Args:
        net: Trained Q-network
        cfg: Configuration
        init_state: Starting state
        years: Simulation horizon
        deterministic: Use greedy policy (vs. epsilon-greedy)
        
    Returns:
        states: State trajectory (length years+1)
        actions: Action sequence (length years)
        rewards: Reward sequence (length years)
    """
    env = BridgeEnv(cfg)
    state = env.reset(init_state=init_state)
    
    states = [state]
    actions = []
    rewards = []
    
    for t in range(years):
        # Select action
        with torch.no_grad():
            s_onehot = one_hot_state(torch.tensor([state]), cfg.device)
            q_values = net(s_onehot)
            action = int(torch.argmax(q_values).item())
        
        # Environment step
        next_state, r, done, info = env.step(action)
        
        actions.append(action)
        rewards.append(r)
        states.append(next_state)
        
        state = next_state
        if done:
            break
    
    return states, actions, rewards


# ----- Utilities -----

def get_transition_matrix(action: int) -> np.ndarray:
    """Get transition matrix for action"""
    return TRANSITIONS[action]

def get_action_cost(action: int) -> float:
    """Get average cost for action (USD thousands)"""
    return float(ACTION_COST_KUSD[action])

def get_health_reward(from_state: int, to_state: int) -> float:
    """Get health reward for state transition"""
    return float(HEALTH_REWARD[from_state, to_state])
