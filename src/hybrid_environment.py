"""
Hybrid Bridge Maintenance Environment (v0.3)

Combines:
- NBI-derived transition matrices (from v0.1)
- Enhanced reward functions with preventive maintenance incentives (from v0.2)
- Multi-component states with component-level transition matrices
- Budget constraints and realistic cost structures
- Age-dependent degradation modifiers
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass


@dataclass
class HybridConfig:
    """Configuration for hybrid environment"""
    # MDP parameters
    gamma: float = 0.95
    horizon_years: int = 50
    cost_lambda: float = 1e-3
    
    # Multi-component settings
    n_components: int = 3  # Deck, Superstructure, Substructure
    
    # Age-based degradation
    use_age: bool = True
    max_age: int = 100
    age_degradation_factor: float = 0.02  # Modifies transition probabilities
    
    # Budget constraints
    use_budget: bool = True
    annual_budget: float = 3000.0
    budget_carryover: float = 0.3
    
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


# Component-level transition matrices (9x9 for NBI scale 1-9)
# Simplified: Group into 3 macro-states for tractability
# Good (7-9), Fair (4-6), Poor (1-3)

def create_component_transitions():
    """
    Create 9x9 transition matrices for each component and action type.
    Based on NBI degradation patterns, adapted for continuous scale.
    """
    # For "None" action - natural degradation
    P_none = np.zeros((9, 9), dtype=np.float32)
    for i in range(9):
        if i >= 7:  # Good states (7-9)
            P_none[i, i] = 0.85
            P_none[i, max(0, i-1)] = 0.14
            P_none[i, max(0, i-2)] = 0.01
        elif i >= 4:  # Fair states (4-6)
            P_none[i, i] = 0.80
            P_none[i, max(0, i-1)] = 0.18
            P_none[i, max(0, i-2)] = 0.02
        else:  # Poor states (1-3)
            P_none[i, i] = 0.90
            P_none[i, max(0, i-1)] = 0.10
    
    # For light maintenance (overlay, painting)
    P_light = np.zeros((9, 9), dtype=np.float32)
    for i in range(9):
        if i >= 7:  # Already good
            P_light[i, min(8, i)] = 0.60
            P_light[i, min(8, i+1)] = 0.35
            P_light[i, i] = 0.05
        elif i >= 4:  # Fair - can improve
            P_light[i, min(8, i+1)] = 0.50
            P_light[i, min(8, i+2)] = 0.35
            P_light[i, i] = 0.15
        else:  # Poor - modest improvement
            P_light[i, min(8, i+1)] = 0.60
            P_light[i, min(8, i+2)] = 0.30
            P_light[i, i] = 0.10
    
    # For major repair/replacement
    P_major = np.zeros((9, 9), dtype=np.float32)
    for i in range(9):
        if i >= 7:  # Already good
            P_major[i, 8] = 0.70
            P_major[i, 7] = 0.25
            P_major[i, 6] = 0.05
        elif i >= 4:  # Fair
            P_major[i, 8] = 0.50
            P_major[i, 7] = 0.35
            P_major[i, 6] = 0.15
        else:  # Poor
            P_major[i, 8] = 0.30
            P_major[i, 7] = 0.40
            P_major[i, 6] = 0.25
            P_major[i, 5] = 0.05
    
    return {
        'none': P_none,
        'light': P_light,
        'major': P_major
    }


# Action definitions with transition matrix types
HYBRID_ACTIONS = {
    0: {"name": "None", "cost": 0, "target": None, "transition": "none"},
    1: {"name": "DeckOverlay", "cost": 200, "target": 0, "transition": "light"},
    2: {"name": "DeckReplacement", "cost": 1000, "target": 0, "transition": "major"},
    3: {"name": "SuperPainting", "cost": 150, "target": 1, "transition": "light"},
    4: {"name": "SuperRepair", "cost": 1500, "target": 1, "transition": "major"},
    5: {"name": "SubRepair", "cost": 2000, "target": 2, "transition": "major"},
    6: {"name": "MajorRehab", "cost": 5000, "target": "all", "transition": "major"},
    7: {"name": "Replacement", "cost": 10000, "target": "all", "transition": "major"},
}

COMPONENT_NAMES = ["Deck", "Superstructure", "Substructure"]


class HybridBridgeEnv:
    """
    Hybrid environment combining transition matrices with enhanced features.
    
    State space: [deck(1-9), super(1-9), sub(1-9), age_norm, budget_norm]
    Actions: 8 component-specific interventions
    Transitions: Probabilistic based on NBI-derived matrices
    """
    
    def __init__(self, cfg: HybridConfig):
        self.cfg = cfg
        self.transitions = create_component_transitions()
        
        # Initialize state
        self.t = 0
        self.age = 0
        self.budget_balance = cfg.annual_budget if cfg.use_budget else float('inf')
        self.component_states = np.array([6, 6, 6], dtype=np.int32)  # Discrete NBI ratings
        self.traffic_level = 1  # Medium traffic
        
    def reset(self, init_states: Optional[np.ndarray] = None,
              init_age: int = 10, traffic: int = 1) -> np.ndarray:
        """Reset environment"""
        self.t = 0
        self.age = init_age
        self.traffic_level = traffic
        self.budget_balance = self.cfg.annual_budget if self.cfg.use_budget else float('inf')
        
        if init_states is not None:
            self.component_states = init_states.astype(np.int32).copy()
        else:
            self.component_states = np.array([6, 6, 6], dtype=np.int32)
        
        return self._get_state_vector()
    
    def _get_state_vector(self) -> np.ndarray:
        """Return normalized state vector"""
        return np.array([
            self.component_states[0] / 9.0,  # Deck
            self.component_states[1] / 9.0,  # Super
            self.component_states[2] / 9.0,  # Sub
            self.age / self.cfg.max_age,     # Age
            min(self.budget_balance / (self.cfg.annual_budget * 2), 1.0),  # Budget
        ], dtype=np.float32)
    
    def _get_valid_actions(self) -> List[int]:
        """Return budget-constrained valid actions"""
        valid = []
        for action_id, action_info in HYBRID_ACTIONS.items():
            cost = action_info["cost"]
            if cost <= self.budget_balance:
                valid.append(action_id)
        return valid if valid else [0]
    
    def _apply_transition_matrix(self, component_idx: int, transition_type: str) -> int:
        """
        Apply transition matrix to a component with age-dependent modification.
        
        Args:
            component_idx: Component index (0=Deck, 1=Super, 2=Sub)
            transition_type: 'none', 'light', or 'major'
        
        Returns:
            New component state (1-9)
        """
        current_state = self.component_states[component_idx] - 1  # Convert to 0-8
        P = self.transitions[transition_type].copy()
        
        # Age-dependent degradation modifier
        if self.cfg.use_age and transition_type == 'none':
            age_factor = 1.0 + (self.age / self.cfg.max_age) * self.cfg.age_degradation_factor
            # Shift probability mass toward worse states
            for i in range(9):
                if i > 0:
                    # Transfer some probability from staying/improving to degrading
                    transfer = min(P[i, i] * (age_factor - 1.0), 0.15)
                    P[i, i] -= transfer
                    P[i, max(0, i-1)] += transfer
        
        # Component dependency: if other components are poor, increase degradation
        min_other_state = min([self.component_states[j] for j in range(3) if j != component_idx])
        if min_other_state < 5 and transition_type == 'none':
            dependency_factor = (5 - min_other_state) * 0.05
            for i in range(9):
                if i > 0:
                    transfer = min(P[i, i] * dependency_factor, 0.10)
                    P[i, i] -= transfer
                    P[i, max(0, i-1)] += transfer
        
        # Normalize probabilities
        P[current_state] = P[current_state] / P[current_state].sum()
        
        # Sample next state
        next_state = np.random.choice(9, p=P[current_state])
        return next_state + 1  # Convert back to 1-9
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute action and return transition"""
        action_info = HYBRID_ACTIONS[action]
        
        # Cost with uncertainty
        action_cost = action_info["cost"] * (1 + np.random.uniform(-0.15, 0.15))
        
        # Budget check
        if self.cfg.use_budget and action_cost > self.budget_balance:
            action = 0
            action_cost = 0
            action_info = HYBRID_ACTIONS[0]
        
        # Store old states for reward computation
        old_states = self.component_states.copy()
        
        # Apply transitions
        if action_info["target"] == "all":
            # Apply to all components
            for i in range(3):
                self.component_states[i] = self._apply_transition_matrix(i, action_info["transition"])
        elif action_info["target"] is not None:
            # Apply to specific component
            target_idx = action_info["target"]
            self.component_states[target_idx] = self._apply_transition_matrix(
                target_idx, action_info["transition"]
            )
            # Natural degradation for others
            for i in range(3):
                if i != target_idx:
                    self.component_states[i] = self._apply_transition_matrix(i, 'none')
        else:
            # No action - natural degradation for all
            for i in range(3):
                self.component_states[i] = self._apply_transition_matrix(i, 'none')
        
        # Clip to valid range
        self.component_states = np.clip(self.component_states, 1, 9)
        
        # Compute reward
        health_reward = self._compute_health_reward(old_states, self.component_states)
        cost_penalty = -self.cfg.cost_lambda * action_cost
        
        # Condition penalties (strengthened)
        condition_penalty = 0
        for state in self.component_states:
            if state < 4:
                condition_penalty -= 15
            elif state < 5:
                condition_penalty -= 8
            elif state < 6:
                condition_penalty -= 3
            elif state <= 6:
                condition_penalty -= 1
        
        reward = health_reward + cost_penalty + condition_penalty
        
        # Update budget
        if self.cfg.use_budget:
            self.budget_balance -= action_cost
            if self.t % 1 == 0:
                carryover = max(0, self.budget_balance) * self.cfg.budget_carryover
                self.budget_balance = self.cfg.annual_budget + carryover
        
        # Update time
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
        
        return self._get_state_vector(), reward, done, info
    
    def _compute_health_reward(self, old_states: np.ndarray, new_states: np.ndarray) -> float:
        """
        Enhanced reward function with preventive maintenance incentives.
        """
        weights = np.array([0.4, 0.35, 0.25])  # Deck > Super > Sub
        delta = new_states - old_states
        
        reward = 0
        for i in range(3):
            # State-based rewards (preventive maintenance incentive)
            if new_states[i] >= 8:
                reward += weights[i] * 8
            elif new_states[i] >= 7:
                reward += weights[i] * 5
            elif new_states[i] >= 6:
                reward += weights[i] * 1
            elif new_states[i] >= 5:
                reward += weights[i] * (-2)
            elif new_states[i] >= 4:
                reward += weights[i] * (-5)
            else:
                reward += weights[i] * (-15)
            
            # Improvement/degradation bonuses
            if delta[i] > 0:
                if old_states[i] >= 6:  # Preventive
                    reward += weights[i] * delta[i] * 3
                else:  # Reactive
                    reward += weights[i] * delta[i] * 1.5
            elif delta[i] < 0:
                if new_states[i] < 6:
                    reward += weights[i] * delta[i] * 5
                else:
                    reward += weights[i] * delta[i] * 3
        
        return reward


class HybridDQN(nn.Module):
    """DQN for hybrid environment"""
    def __init__(self, state_dim: int = 5, n_actions: int = 8, hidden_sizes: List[int] = [128, 256, 128]):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h_dim in hidden_sizes:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
