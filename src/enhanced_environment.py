"""
Enhanced Bridge Maintenance Environment with Realistic Features

Extensions beyond MVP:
1. Continuous age tracking (degradation accelerates with age)
2. Multi-component states (deck, superstructure, substructure)
3. Budget constraints and action masking
4. Uncertainty in transition outcomes
5. Time-varying costs (inflation)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass


@dataclass
class EnhancedConfig:
    """Extended configuration for realistic scenarios"""
    # MDP parameters
    gamma: float = 0.95
    horizon_years: int = 50  # Longer planning horizon
    cost_lambda: float = 1e-3
    
    # Multi-component settings
    use_multicomponent: bool = True  # Deck, Super, Sub states
    n_components: int = 3
    
    # Age-based degradation
    use_age: bool = True
    max_age: int = 100  # Maximum bridge age
    age_degradation_factor: float = 0.02  # Degradation increases with age
    
    # Budget constraints
    use_budget: bool = True
    annual_budget: float = 3000.0  # USD thousands (more realistic constraint)
    budget_carryover: float = 0.3  # 30% can carry over to next year (reduced accumulation)
    
    # Uncertainty
    transition_noise: float = 0.1  # Stochastic variation in transitions
    cost_uncertainty: float = 0.15  # ±15% cost variation
    
    # Traffic impact
    use_traffic: bool = True
    aadt_levels: int = 3  # Low, Medium, High traffic
    
    # Training parameters
    lr: float = 1e-3
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 10000
    buffer_capacity: int = 50000
    batch_size: int = 128
    target_sync_steps: int = 1000
    seed: int = 42
    device: str = "cuda"


# Component health ratings (NBI scale)
COMPONENT_NAMES = ["Deck", "Superstructure", "Substructure"]
STATE_LEVELS = {
    "Excellent": 9, "VeryGood": 8, "Good": 7,
    "Fair": 6, "Satisfactory": 5, "Poor": 4,
    "Serious": 3, "Critical": 2, "Failed": 1
}

# Enhanced action set with component-specific interventions
ENHANCED_ACTIONS = {
    0: {"name": "None", "cost": 0, "target": None},
    1: {"name": "DeckOverlay", "cost": 200, "target": "Deck"},  # Increased from 150
    2: {"name": "DeckReplacement", "cost": 1000, "target": "Deck"},
    3: {"name": "SuperPainting", "cost": 150, "target": "Superstructure"},  # Reduced from 200
    4: {"name": "SuperRepair", "cost": 1500, "target": "Superstructure"},
    5: {"name": "SubRepair", "cost": 2000, "target": "Substructure"},
    6: {"name": "MajorRehab", "cost": 5000, "target": "All"},
    7: {"name": "Replacement", "cost": 10000, "target": "All"},
}


class EnhancedBridgeEnv:
    """
    Realistic multi-component bridge environment with:
    - 3 components (Deck, Superstructure, Substructure)
    - Age-dependent degradation
    - Budget constraints
    - Traffic levels (AADT)
    - Stochastic transitions with uncertainty
    """
    
    def __init__(self, cfg: EnhancedConfig):
        self.cfg = cfg
        self.t = 0
        self.age = 0
        self.budget_balance = cfg.annual_budget if cfg.use_budget else float('inf')
        
        # State: [deck_health, super_health, sub_health, age, traffic_level]
        self.component_states = np.array([6.0, 6.0, 6.0], dtype=np.float32)  # Start at Fair
        self.traffic_level = 1  # 0=Low, 1=Medium, 2=High
        
    def reset(self, init_states: Optional[np.ndarray] = None, 
              init_age: int = 10, traffic: int = 1) -> np.ndarray:
        """Reset environment with initial conditions"""
        self.t = 0
        self.age = init_age
        self.traffic_level = traffic
        self.budget_balance = self.cfg.annual_budget if self.cfg.use_budget else float('inf')
        
        if init_states is not None:
            self.component_states = init_states.astype(np.float32).copy()
        else:
            self.component_states = np.array([6.0, 6.0, 6.0], dtype=np.float32)  # Fair condition
        
        return self._get_state_vector()
    
    def _get_state_vector(self) -> np.ndarray:
        """Return state as feature vector"""
        if self.cfg.use_multicomponent:
            state = np.concatenate([
                self.component_states,  # [3] component healths
                [self.age / self.cfg.max_age],  # [1] normalized age
                [self.traffic_level / 2],  # [1] normalized traffic
            ])
        else:
            # Simple aggregate: minimum component health
            agg_health = np.min(self.component_states)
            state = np.array([
                agg_health / 9,  # Normalized health
                self.age / self.cfg.max_age,
                self.traffic_level / 2
            ])
        return state.astype(np.float32)
    
    def _get_valid_actions(self) -> List[int]:
        """Return actions within budget constraint"""
        if not self.cfg.use_budget:
            return list(range(len(ENHANCED_ACTIONS)))
        
        valid = []
        for action_id, action_info in ENHANCED_ACTIONS.items():
            cost = action_info["cost"] * (1 + np.random.uniform(-self.cfg.cost_uncertainty, 
                                                                  self.cfg.cost_uncertainty))
            if cost <= self.budget_balance:
                valid.append(action_id)
        
        return valid if valid else [0]  # Always allow "None"
    
    def _degrade_components(self) -> np.ndarray:
        """
        Age-dependent degradation with traffic impact and component dependencies.
        Older bridges and high traffic degrade faster.
        Poor condition in one component accelerates degradation in others.
        """
        degradation = np.zeros(3, dtype=np.float32)
        
        # Base degradation rates per component
        base_rates = np.array([0.15, 0.12, 0.10], dtype=np.float32)  # More balanced degradation
        
        # Age factor: older bridges degrade faster
        age_factor = 1.0 + (self.age / self.cfg.max_age) * self.cfg.age_degradation_factor
        
        # Traffic factor
        traffic_factors = [0.8, 1.0, 1.3]  # Low, Medium, High
        traffic_factor = traffic_factors[self.traffic_level]
        
        # Component dependency factor: poor components accelerate others' degradation
        min_state = np.min(self.component_states)
        if min_state < 5:  # Poor or worse
            dependency_factor = 1.0 + (5 - min_state) * 0.15  # Up to +60% faster degradation
        else:
            dependency_factor = 1.0
        
        # Apply degradation with uncertainty
        for i in range(3):
            rate = base_rates[i] * age_factor * traffic_factor * dependency_factor
            rate += np.random.normal(0, self.cfg.transition_noise)
            rate = max(0, rate)  # No negative degradation
            
            # Probability of condition drop
            if np.random.random() < rate:
                degradation[i] = 1.0  # Drop one condition level
        
        return degradation
    
    def _apply_action_effect(self, action_id: int) -> np.ndarray:
        """
        Apply maintenance action to improve component states.
        Returns improvement for each component.
        """
        action_info = ENHANCED_ACTIONS[action_id]
        improvement = np.zeros(3, dtype=np.float32)
        
        if action_info["target"] == "All":
            # Major rehab or replacement improves all components
            if action_info["name"] == "MajorRehab":
                improvement = np.array([3.0, 2.0, 2.0], dtype=np.float32)
            elif action_info["name"] == "Replacement":
                improvement = (np.array([9.0, 9.0, 9.0], dtype=np.float32) - 
                              self.component_states.astype(np.float32))
        elif action_info["target"] == "Deck":
            if action_info["name"] == "DeckOverlay":
                improvement[0] = 1.5  # Reduced from 2.0 (overlay less effective than replacement)
            elif action_info["name"] == "DeckReplacement":
                improvement[0] = 5.0  # Fixed improvement instead of full restoration
        elif action_info["target"] == "Superstructure":
            if action_info["name"] == "SuperPainting":
                improvement[1] = 1.5  # Increased from 1.0 (better cost-effectiveness)
            elif action_info["name"] == "SuperRepair":
                improvement[1] = 3.0
        elif action_info["target"] == "Substructure":
            improvement[2] = 3.0
        
        # Add uncertainty to improvement
        improvement += np.random.normal(0, 0.3, size=3).astype(np.float32)
        improvement = np.maximum(0, improvement)
        
        return improvement
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute action and return next state, reward, done, info"""
        action_info = ENHANCED_ACTIONS[action]
        
        # Cost with uncertainty
        action_cost = action_info["cost"] * (1 + np.random.uniform(
            -self.cfg.cost_uncertainty, self.cfg.cost_uncertainty))
        
        # Check budget constraint
        if self.cfg.use_budget and action_cost > self.budget_balance:
            # Action not allowed, force to "None"
            action = 0
            action_cost = 0
        
        # Apply action improvement
        improvement = self._apply_action_effect(action)
        
        # Apply natural degradation
        degradation = self._degrade_components()
        
        # Update component states
        old_states = self.component_states.copy()
        self.component_states = self.component_states + improvement - degradation
        self.component_states = np.clip(self.component_states, 1, 9)  # NBI scale 1-9
        
        # Compute reward
        health_reward = self._compute_health_reward(old_states, self.component_states)
        cost_penalty = -self.cfg.cost_lambda * action_cost
        
        # Additional penalties for poor conditions (strengthened)
        condition_penalty = 0
        for state in self.component_states:
            if state < 4:  # Critical
                condition_penalty -= 15  # Severe penalty
            elif state < 5:  # Poor
                condition_penalty -= 8  # Strong penalty
            elif state < 6:  # Satisfactory (new penalty)
                condition_penalty -= 3  # Moderate penalty
            elif state <= 6.5:  # Fair (lower end)
                condition_penalty -= 1  # Small penalty
        
        reward = health_reward + cost_penalty + condition_penalty
        
        # Update budget (annual refresh with carryover)
        if self.cfg.use_budget:
            self.budget_balance -= action_cost
            if self.t % 1 == 0:  # Annual budget refresh
                carryover = max(0, self.budget_balance) * self.cfg.budget_carryover
                self.budget_balance = self.cfg.annual_budget + carryover
        
        # Update time and age
        self.t += 1
        self.age += 1
        done = self.t >= self.cfg.horizon_years
        
        # Info
        info = {
            "year": self.t,
            "age": self.age,
            "action": action_info["name"],
            "action_cost": action_cost,
            "component_states": self.component_states.copy(),
            "health_reward": health_reward,
            "cost_penalty": cost_penalty,
            "condition_penalty": condition_penalty,
            "budget_balance": self.budget_balance if self.cfg.use_budget else None,
            "valid_actions": self._get_valid_actions(),
        }
        
        next_state = self._get_state_vector()
        return next_state, reward, done, info
    
    def _compute_health_reward(self, old_states: np.ndarray, new_states: np.ndarray) -> float:
        """
        Reward based on health transitions with preventive maintenance incentives.
        Prioritize keeping components in good condition and early intervention.
        """
        # Weighted importance: Deck > Super > Sub
        weights = np.array([0.4, 0.35, 0.25])
        
        # Reward for improvements, penalty for degradation
        delta = new_states - old_states
        
        # State-based rewards with strong incentive for good maintenance
        reward = 0
        for i in range(3):
            # Base reward for current state (preventive maintenance incentive)
            if new_states[i] >= 8:  # Very Good or Excellent
                reward += weights[i] * 8  # Strong bonus for maintaining excellent condition
            elif new_states[i] >= 7:  # Good
                reward += weights[i] * 5
            elif new_states[i] >= 6:  # Fair
                reward += weights[i] * 1
            elif new_states[i] >= 5:  # Satisfactory
                reward += weights[i] * (-2)
            elif new_states[i] >= 4:  # Poor
                reward += weights[i] * (-5)
            else:  # Critical
                reward += weights[i] * (-15)
            
            # Early intervention bonus: reward for improving before critical
            if delta[i] > 0:
                if old_states[i] >= 6:  # Preventive maintenance
                    reward += weights[i] * delta[i] * 3  # Extra bonus for early action
                else:  # Reactive maintenance
                    reward += weights[i] * delta[i] * 1.5
            elif delta[i] < 0:  # Degradation penalty
                if new_states[i] < 6:  # Degraded to concerning level
                    reward += weights[i] * delta[i] * 5  # Heavy penalty
                else:
                    reward += weights[i] * delta[i] * 3  # Standard penalty
        
        return reward


class EnhancedDQN(nn.Module):
    """
    Larger network for enhanced state space.
    Input: [deck, super, sub, age, traffic] = 5 features (or 3 if aggregated)
    """
    
    def __init__(self, state_dim: int = 5, action_dim: int = 8, hidden_dims: List[int] = [128, 256, 128]):
        super().__init__()
        
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Example usage
if __name__ == "__main__":
    cfg = EnhancedConfig()
    env = EnhancedBridgeEnv(cfg)
    
    state = env.reset(init_age=30, traffic=2)
    print(f"Initial state: {state}")
    print(f"State shape: {state.shape}")
    
    # Simulate a few steps
    for t in range(5):
        valid_actions = env._get_valid_actions()
        action = np.random.choice(valid_actions)
        next_state, reward, done, info = env.step(action)
        
        print(f"\nYear {t+1}:")
        print(f"  Action: {info['action']} (cost: ${info['action_cost']:.0f}k)")
        print(f"  Components: {info['component_states']}")
        print(f"  Reward: {reward:.2f}")
        print(f"  Budget: ${info['budget_balance']:.0f}k" if info['budget_balance'] else "")
        
        if done:
            break
