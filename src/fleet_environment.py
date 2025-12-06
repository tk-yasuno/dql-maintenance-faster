"""
Multi-Bridge Fleet Management Environment (v0.4)

Two-Agent System:
- Urban Agent: Manages 10 high-traffic urban bridges (preventive maintenance)
- Rural Agent: Manages 40 low-traffic rural bridges (reactive maintenance)

Total: 50 bridges with heterogeneous characteristics
Budget allocation across fleet with priority weighting
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional, List, NamedTuple
from dataclasses import dataclass
from enum import Enum


class BridgeCluster(Enum):
    """Bridge cluster types"""
    URBAN = "urban"      # 都市部: High traffic, large, preventive
    RURAL = "rural"      # 郊外山間部: Low traffic, small, reactive


@dataclass
class BridgeProfile:
    """Individual bridge characteristics"""
    bridge_id: int
    cluster: BridgeCluster
    deck_area: float        # m² (urban: 500-2000, rural: 100-400)
    traffic_aadt: int       # Average Annual Daily Traffic (urban: 10k-50k, rural: 500-5k)
    age: int                # years
    target_condition: int   # Target maintenance level (urban: 8, rural: 6)
    maintenance_cost_factor: float  # Cost multiplier (urban: 1.5, rural: 0.8)
    closure_impact: float   # Social cost of closure (urban: high, rural: low)


@dataclass
class FleetConfig:
    """Configuration for multi-bridge fleet management"""
    # Fleet composition
    n_urban_bridges: int = 20
    n_rural_bridges: int = 80
    
    # MDP parameters
    gamma: float = 0.95
    horizon_years: int = 30
    cost_lambda: float = 1e-3
    
    # Budget allocation
    total_annual_budget: float = 100000.0  # $100M for 100 bridges
    urban_budget_share: float = 0.60       # 60% to urban (20 bridges)
    rural_budget_share: float = 0.40       # 40% to rural (80 bridges)
    budget_carryover: float = 0.3
    
    # Target conditions
    urban_target_condition: int = 8       # Excellent condition
    rural_target_condition: int = 6       # Fair condition
    
    # Training parameters (optimized for 100 bridges)
    lr: float = 5e-4                      # Lower LR for stability
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 10000
    buffer_capacity: int = 200000         # Larger buffer
    batch_size: int = 512                 # Larger batch for efficiency
    target_sync_steps: int = 1000
    gradient_clip: float = 10.0           # Gradient clipping
    seed: int = 42
    device: str = "cuda"


# Enhanced action set for fleet management
FLEET_ACTIONS = {
    0: {"name": "None", "cost_base": 0, "effect": "none"},
    1: {"name": "MinorRepair", "cost_base": 50, "effect": "light"},      # +1 state
    2: {"name": "MajorRepair", "cost_base": 200, "effect": "medium"},    # +2-3 state
    3: {"name": "Rehabilitation", "cost_base": 500, "effect": "major"},  # +3-5 state
    4: {"name": "Replacement", "cost_base": 2000, "effect": "replace"},  # → state 9
}


class FleetTransitionMatrices:
    """Transition matrices for fleet bridges with cluster-specific modifications"""
    
    @staticmethod
    def create_base_transitions():
        """Base 9×9 transition matrices"""
        P_none = np.zeros((9, 9), dtype=np.float32)
        for i in range(9):
            if i >= 7:
                P_none[i, i] = 0.80
                P_none[i, max(0, i-1)] = 0.18
                P_none[i, max(0, i-2)] = 0.02
            elif i >= 4:
                P_none[i, i] = 0.75
                P_none[i, max(0, i-1)] = 0.22
                P_none[i, max(0, i-2)] = 0.03
            else:
                P_none[i, i] = 0.85
                P_none[i, max(0, i-1)] = 0.15
        
        P_light = np.zeros((9, 9), dtype=np.float32)
        for i in range(9):
            if i >= 7:
                P_light[i, min(8, i)] = 0.70
                P_light[i, min(8, i+1)] = 0.30
            else:
                P_light[i, min(8, i+1)] = 0.70
                P_light[i, min(8, i+2)] = 0.25
                P_light[i, i] = 0.05
        
        P_medium = np.zeros((9, 9), dtype=np.float32)
        for i in range(9):
            if i >= 6:
                P_medium[i, 8] = 0.50
                P_medium[i, 7] = 0.40
                P_medium[i, 6] = 0.10
            else:
                P_medium[i, min(8, i+2)] = 0.40
                P_medium[i, min(8, i+3)] = 0.40
                P_medium[i, min(8, i+4)] = 0.20
        
        P_major = np.zeros((9, 9), dtype=np.float32)
        for i in range(9):
            P_major[i, 8] = 0.60
            P_major[i, 7] = 0.30
            P_major[i, 6] = 0.10
        
        P_replace = np.zeros((9, 9), dtype=np.float32)
        for i in range(9):
            P_replace[i, 8] = 0.90
            P_replace[i, 7] = 0.10
        
        return {
            'none': P_none,
            'light': P_light,
            'medium': P_medium,
            'major': P_major,
            'replace': P_replace
        }
    
    @staticmethod
    def modify_for_cluster(P: np.ndarray, cluster: BridgeCluster, 
                          traffic_factor: float, age_factor: float) -> np.ndarray:
        """
        Modify transition matrix based on cluster and bridge characteristics
        
        Urban bridges:
        - High traffic → faster degradation
        - Better inspection → more accurate transitions
        
        Rural bridges:
        - Low traffic → slower degradation
        - Less inspection → more uncertainty
        """
        P_modified = P.copy()
        
        if cluster == BridgeCluster.URBAN:
            # Urban: High traffic accelerates degradation
            degradation_multiplier = 1.0 + (traffic_factor - 1.0) * 0.3
            for i in range(9):
                if i > 0:
                    transfer = min(P_modified[i, i] * (degradation_multiplier - 1.0), 0.15)
                    P_modified[i, i] -= transfer
                    P_modified[i, max(0, i-1)] += transfer
        else:
            # Rural: Low traffic reduces degradation
            degradation_multiplier = 0.8 + (traffic_factor - 0.5) * 0.2
            for i in range(9):
                if i > 0 and i < 8:
                    boost = min(P_modified[i, max(0, i-1)] * (1.0 - degradation_multiplier), 0.10)
                    P_modified[i, max(0, i-1)] -= boost
                    P_modified[i, i] += boost
        
        # Age effect (common to both)
        for i in range(9):
            if i > 0:
                age_transfer = min(P_modified[i, i] * age_factor * 0.02, 0.12)
                P_modified[i, i] -= age_transfer
                P_modified[i, max(0, i-1)] += age_transfer
        
        # Normalize and ensure non-negative
        for i in range(9):
            P_modified[i] = np.maximum(P_modified[i], 0)  # Ensure non-negative
            if P_modified[i].sum() > 0:
                P_modified[i] = P_modified[i] / P_modified[i].sum()
            else:
                # Fallback: uniform distribution
                P_modified[i] = np.ones(9) / 9.0
        
        return P_modified


class MultiBridgeFleet:
    """
    Fleet of 50 bridges managed by two specialized agents
    """
    
    def __init__(self, cfg: FleetConfig):
        self.cfg = cfg
        self.base_transitions = FleetTransitionMatrices.create_base_transitions()
        
        # Initialize bridge fleet
        self.bridges = self._create_fleet()
        
        # Budget tracking
        self.urban_budget = cfg.total_annual_budget * cfg.urban_budget_share
        self.rural_budget = cfg.total_annual_budget * cfg.rural_budget_share
        
        self.t = 0
        
    def _create_fleet(self) -> List[BridgeProfile]:
        """Create heterogeneous bridge fleet"""
        bridges = []
        
        # Urban bridges (20)
        for i in range(self.cfg.n_urban_bridges):
            bridges.append(BridgeProfile(
                bridge_id=i,
                cluster=BridgeCluster.URBAN,
                deck_area=np.random.uniform(500, 2000),
                traffic_aadt=np.random.randint(10000, 50000),
                age=np.random.randint(10, 50),
                target_condition=self.cfg.urban_target_condition,
                maintenance_cost_factor=np.random.uniform(1.3, 1.7),
                closure_impact=np.random.uniform(5.0, 10.0)  # High social cost
            ))
        
        # Rural bridges (80)
        for i in range(self.cfg.n_rural_bridges):
            bridges.append(BridgeProfile(
                bridge_id=i + self.cfg.n_urban_bridges,
                cluster=BridgeCluster.RURAL,
                deck_area=np.random.uniform(100, 400),
                traffic_aadt=np.random.randint(500, 5000),
                age=np.random.randint(15, 60),
                target_condition=self.cfg.rural_target_condition,
                maintenance_cost_factor=np.random.uniform(0.6, 1.0),
                closure_impact=np.random.uniform(0.5, 2.0)  # Low social cost
            ))
        
        return bridges
    
    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset fleet and return initial states for both agents
        
        Returns:
            urban_state: [20 bridges x 4 features + budget] = 81D
            rural_state: [40 bridges × 3 components + age + budget] = 162D (aggregated)
        """
        self.t = 0
        self.urban_budget = self.cfg.total_annual_budget * self.cfg.urban_budget_share
        self.rural_budget = self.cfg.total_annual_budget * self.cfg.rural_budget_share
        
        # Initialize bridge states
        self.bridge_states = {}
        for bridge in self.bridges:
            if bridge.cluster == BridgeCluster.URBAN:
                # Urban: Start at fair-good (6-7)
                init_state = np.random.randint(6, 8, size=3)
            else:
                # Rural: Start at satisfactory-fair (5-6)
                init_state = np.random.randint(5, 7, size=3)
            
            self.bridge_states[bridge.bridge_id] = init_state
        
        return self._get_state_vectors()
    
    def _get_state_vectors(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get state representations for both agents
        
        Urban agent: Detailed state for each bridge (10 × 4 = 40D + 1D budget = 41D)
        Rural agent: Aggregated statistics (mean, std, worst for each component + budget = 10D)
        """
        urban_states = []
        rural_component_states = []
        
        for bridge in self.bridges:
            state = self.bridge_states[bridge.bridge_id]
            age_norm = bridge.age / 100.0
            
            if bridge.cluster == BridgeCluster.URBAN:
                # Urban: Individual bridge detail
                urban_states.extend([
                    state[0] / 9.0,  # Deck
                    state[1] / 9.0,  # Super
                    state[2] / 9.0,  # Sub
                    age_norm         # Age
                ])
            else:
                # Rural: Collect for aggregation
                rural_component_states.append(state)
        
        # Urban agent state
        urban_states.append(self.urban_budget / (self.cfg.total_annual_budget * self.cfg.urban_budget_share * 2))
        urban_state = np.array(urban_states, dtype=np.float32)
        
        # Rural agent state (aggregated statistics)
        rural_component_states = np.array(rural_component_states)
        rural_state = np.array([
            np.mean(rural_component_states[:, 0]) / 9.0,  # Mean deck
            np.std(rural_component_states[:, 0]) / 9.0,   # Std deck
            np.min(rural_component_states[:, 0]) / 9.0,   # Worst deck
            np.mean(rural_component_states[:, 1]) / 9.0,  # Mean super
            np.std(rural_component_states[:, 1]) / 9.0,   # Std super
            np.min(rural_component_states[:, 1]) / 9.0,   # Worst super
            np.mean(rural_component_states[:, 2]) / 9.0,  # Mean sub
            np.std(rural_component_states[:, 2]) / 9.0,   # Std sub
            np.min(rural_component_states[:, 2]) / 9.0,   # Worst sub
            self.rural_budget / (self.cfg.total_annual_budget * self.cfg.rural_budget_share * 2)
        ], dtype=np.float32)
        
        return urban_state, rural_state
    
    def step(self, urban_actions: list, rural_action: int) -> Tuple:
        """
        Execute actions from both agents
        
        Args:
            urban_actions: List of n_urban_bridges actions (one per urban bridge)
            rural_action: Single strategic action for rural fleet
                         (0=none, 1=worst10, 2=worst20, 3=all_minor, 4=emergency)
        
        Returns:
            next_states, rewards, done, info
        """
        total_cost = 0
        total_reward = 0
        actions_taken = {'urban': [], 'rural': []}
        
        # Urban agent: Individual bridge management
        urban_reward = 0
        urban_bridges = [b for b in self.bridges if b.cluster == BridgeCluster.URBAN]
        for i, bridge in enumerate(urban_bridges):
            action = urban_actions[i]
            
            cost, reward, new_state = self._apply_action(bridge, action)
            
            if cost <= self.urban_budget:
                self.bridge_states[bridge.bridge_id] = new_state
                self.urban_budget -= cost
                total_cost += cost
                urban_reward += reward
                actions_taken['urban'].append((bridge.bridge_id, action, cost))
        
        # Rural agent: Strategic fleet management
        rural_reward = self._apply_rural_strategy(rural_action, actions_taken)
        
        total_reward = urban_reward + rural_reward
        
        # Annual budget refresh
        self.t += 1
        if self.t % 1 == 0:
            urban_carryover = max(0, self.urban_budget) * self.cfg.budget_carryover
            rural_carryover = max(0, self.rural_budget) * self.cfg.budget_carryover
            self.urban_budget = self.cfg.total_annual_budget * self.cfg.urban_budget_share + urban_carryover
            self.rural_budget = self.cfg.total_annual_budget * self.cfg.rural_budget_share + rural_carryover
        
        # Natural degradation for all bridges
        self._apply_natural_degradation()
        
        done = self.t >= self.cfg.horizon_years
        
        info = {
            'year': self.t,
            'total_cost': total_cost,
            'urban_reward': urban_reward,
            'rural_reward': rural_reward,
            'actions_taken': actions_taken,
            'urban_budget': self.urban_budget,
            'rural_budget': self.rural_budget,
        }
        
        next_states = self._get_state_vectors()
        return next_states, total_reward, done, info
    
    def _apply_action(self, bridge: BridgeProfile, action: int) -> Tuple[float, float, np.ndarray]:
        """Apply maintenance action to a bridge"""
        action_info = FLEET_ACTIONS[action]
        
        # Calculate cost
        base_cost = action_info['cost_base']
        area_factor = bridge.deck_area / 1000.0  # Normalize by 1000 m²
        cost = base_cost * area_factor * bridge.maintenance_cost_factor
        
        # Get current state
        current_state = self.bridge_states[bridge.bridge_id]
        
        # Apply transition matrix
        new_state = current_state.copy()
        if action != 0:
            for component in range(3):
                P = self.base_transitions[action_info['effect']]
                traffic_factor = bridge.traffic_aadt / 20000.0
                age_factor = bridge.age / 100.0
                P_modified = FleetTransitionMatrices.modify_for_cluster(
                    P, bridge.cluster, traffic_factor, age_factor
                )
                
                current_level = current_state[component] - 1
                P_modified[current_level] = P_modified[current_level] / P_modified[current_level].sum()
                next_level = np.random.choice(9, p=P_modified[current_level])
                new_state[component] = next_level + 1
        
        # Compute reward
        reward = self._compute_bridge_reward(bridge, current_state, new_state, cost)
        
        return cost, reward, new_state
    
    def _apply_rural_strategy(self, strategy: int, actions_taken: dict) -> float:
        """
        Apply strategic rural fleet management
        
        Strategy types:
        0: None (minimal maintenance)
        1: Worst 10 (repair 10 worst bridges)
        2: Worst 20 (repair 20 worst bridges)
        3: All Minor (minor repair for all)
        4: Emergency (major repair for critical bridges)
        """
        rural_bridges = [b for b in self.bridges if b.cluster == BridgeCluster.RURAL]
        rural_reward = 0
        
        if strategy == 0:
            # Do nothing
            pass
        
        elif strategy == 1:
            # Repair worst 10
            worst_bridges = sorted(rural_bridges, 
                                 key=lambda b: np.min(self.bridge_states[b.bridge_id]))[:10]
            for bridge in worst_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=2)  # Major repair
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 2, cost))
        
        elif strategy == 2:
            # Repair worst 20
            worst_bridges = sorted(rural_bridges,
                                 key=lambda b: np.min(self.bridge_states[b.bridge_id]))[:20]
            for bridge in worst_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=1)  # Minor repair
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
        elif strategy == 3:
            # All minor repair
            for bridge in rural_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=1)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
        elif strategy == 4:
            # Emergency: major repair for critical (<5)
            critical_bridges = [b for b in rural_bridges 
                              if np.any(self.bridge_states[b.bridge_id] < 5)]
            for bridge in critical_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=3)  # Rehabilitation
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 3, cost))
        
        return rural_reward
    
    def _apply_natural_degradation(self):
        """Apply natural degradation to all bridges"""
        for bridge in self.bridges:
            current_state = self.bridge_states[bridge.bridge_id]
            new_state = current_state.copy()
            
            for component in range(3):
                P = self.base_transitions['none']
                traffic_factor = bridge.traffic_aadt / 20000.0
                age_factor = bridge.age / 100.0
                P_modified = FleetTransitionMatrices.modify_for_cluster(
                    P, bridge.cluster, traffic_factor, age_factor
                )
                
                current_level = current_state[component] - 1
                P_modified[current_level] = P_modified[current_level] / P_modified[current_level].sum()
                next_level = np.random.choice(9, p=P_modified[current_level])
                new_state[component] = next_level + 1
            
            self.bridge_states[bridge.bridge_id] = new_state
            bridge.age += 1
    
    def _compute_bridge_reward(self, bridge: BridgeProfile, 
                               old_state: np.ndarray, new_state: np.ndarray,
                               cost: float) -> float:
        """
        Compute reward for individual bridge maintenance
        
        Urban bridges: Higher penalties for poor condition, preventive bonus
        Rural bridges: Lower penalties, reactive acceptable
        """
        weights = np.array([0.4, 0.35, 0.25])
        delta = new_state - old_state
        
        # Target-based reward
        reward = 0
        for i in range(3):
            deviation = new_state[i] - bridge.target_condition
            
            if bridge.cluster == BridgeCluster.URBAN:
                # Urban: Strong preventive incentive
                if new_state[i] >= bridge.target_condition:
                    reward += weights[i] * 10  # Above target
                elif new_state[i] >= 7:
                    reward += weights[i] * 5   # Good
                elif new_state[i] >= 6:
                    reward += weights[i] * 0   # Fair
                else:
                    reward += weights[i] * (-15)  # Poor (heavy penalty)
                
                # Preventive bonus
                if delta[i] > 0 and old_state[i] >= 7:
                    reward += weights[i] * delta[i] * 3
            
            else:
                # Rural: Acceptable reactive maintenance
                if new_state[i] >= bridge.target_condition:
                    reward += weights[i] * 5   # At target
                elif new_state[i] >= 5:
                    reward += weights[i] * 2   # Satisfactory
                elif new_state[i] >= 4:
                    reward += weights[i] * (-3)  # Poor
                else:
                    reward += weights[i] * (-8)  # Critical
                
                # Improvement bonus
                if delta[i] > 0:
                    reward += weights[i] * delta[i] * 1.5
        
        # Cost penalty
        cost_penalty = -self.cfg.cost_lambda * cost
        
        # Closure impact (if critical)
        closure_penalty = 0
        if np.any(new_state < 4):
            closure_penalty = -bridge.closure_impact
        
        return reward + cost_penalty + closure_penalty


class UrbanAgentDQN(nn.Module):
    """DQN for urban bridge management (81D -> 20x5 actions)"""
    def __init__(self, state_dim: int = 81, n_bridges: int = 20, n_actions: int = 5):
        super().__init__()
        self.n_bridges = n_bridges
        self.n_actions = n_actions
        
        # Larger network for 100-bridge scale
        self.net = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, n_bridges * n_actions)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_values = self.net(x)
        return q_values.view(-1, self.n_bridges, self.n_actions)


class RuralAgentDQN(nn.Module):
    """DQN for rural fleet management (10D -> 5 strategies)"""
    def __init__(self, state_dim: int = 10, n_strategies: int = 5):
        super().__init__()
        # Larger network for 80-bridge fleet
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_strategies)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
