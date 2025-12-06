"""
Multi-Bridge Fleet Management Environment (v0.5)

Improvements over v0.4:
1. Diverse initial bridge ages (20-50 years)
2. Enhanced reward function to prevent urban bridge degradation
3. Smarter rural strategies with adaptive decision-making

Two-Agent System:
- Urban Agent: Manages 20 high-traffic urban bridges (preventive maintenance)
- Rural Agent: Manages 80 low-traffic rural bridges (adaptive reactive maintenance)

Total: 100 bridges with heterogeneous characteristics
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
from enum import Enum


class BridgeCluster(Enum):
    """Bridge cluster types"""
    URBAN = "urban"
    RURAL = "rural"


@dataclass
class BridgeProfile:
    """Individual bridge characteristics"""
    bridge_id: int
    cluster: BridgeCluster
    deck_area: float
    traffic_aadt: int
    age: int                # IMPROVED: Now 20-50 years diverse
    target_condition: int
    maintenance_cost_factor: float
    closure_impact: float
    initial_age: int        # NEW: Remember starting age for analysis


@dataclass
class FleetConfig:
    """Configuration for multi-bridge fleet management v0.5"""
    # Fleet composition
    n_urban_bridges: int = 20
    n_rural_bridges: int = 80
    
    # MDP parameters
    gamma: float = 0.95
    horizon_years: int = 30
    cost_lambda: float = 4e-3                 # 4x stronger (alert level)
    
    # Budget allocation - ALERT v0.5.1
    total_annual_budget: float = 37000.0      # 47% deficit (was 70k)
    urban_budget_share: float = 0.60
    rural_budget_share: float = 0.40
    budget_carryover: float = 0.0             # No carryover (realistic)
    
    # NEW v0.5: Cross-subsidy between agents
    enable_cross_subsidy: bool = True         # Allow budget transfer between agents
    cross_subsidy_limit: float = 0.3          # Max 30% of allocated budget can be transferred
    
    # Target conditions
    urban_target_condition: int = 8
    rural_target_condition: int = 6
    
    # NEW v0.5: Enhanced reward penalties (BALANCED)
    urban_degradation_penalty: float = 10.0  # Moderate penalty for urban decline
    urban_critical_penalty: float = 30.0     # Strong penalty for urban < 6
    
    # Cooperative reward
    cooperative_bonus: float = 0.1            # 10% bonus for joint success
    
    # Training parameters
    lr: float = 5e-4
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 10000
    buffer_capacity: int = 200000
    batch_size: int = 512
    target_sync_steps: int = 1000
    gradient_clip: float = 10.0
    seed: int = 42
    device: str = "cuda"


FLEET_ACTIONS = {
    0: {"name": "None", "cost_base": 0, "effect": "none"},
    1: {"name": "MinorRepair", "cost_base": 50, "effect": "light"},
    2: {"name": "MajorRepair", "cost_base": 200, "effect": "medium"},
    3: {"name": "Rehabilitation", "cost_base": 500, "effect": "major"},
    4: {"name": "Replacement", "cost_base": 2000, "effect": "replace"},
}

# NEW v0.5: Expanded rural strategies
RURAL_STRATEGIES = {
    0: "None",
    1: "Worst10Major",      # Major repair for 10 worst
    2: "Worst20Minor",      # Minor repair for 20 worst
    3: "AllMinor",          # Minor repair all
    4: "Emergency",         # Rehab for critical (<5)
    5: "Preventive",        # NEW: Minor for bridges 6-7
    6: "Balanced",          # NEW: Mix of minor+major based on condition
    7: "Adaptive",          # NEW: Dynamic based on fleet statistics
}


class FleetTransitionMatrices:
    """Transition matrices with cluster-specific modifications"""
    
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
        """Modify transition matrix based on cluster and bridge characteristics"""
        P_modified = P.copy()
        
        if cluster == BridgeCluster.URBAN:
            degradation_multiplier = 1.0 + (traffic_factor - 1.0) * 0.3
        else:
            degradation_multiplier = 0.8 + (traffic_factor - 0.5) * 0.2
        
        for i in range(9):
            if i > 0:
                age_transfer = min(P[i, i] * age_factor * 0.02, 0.12)
                P_modified[i, i] = max(0.5, P[i, i] - age_transfer * degradation_multiplier)
                if i > 1:
                    P_modified[i, i-1] += age_transfer * degradation_multiplier * 0.7
                    if i > 2:
                        P_modified[i, i-2] += age_transfer * degradation_multiplier * 0.3
        
        P_modified = np.maximum(P_modified, 0)
        for i in range(9):
            row_sum = P_modified[i].sum()
            if row_sum > 0:
                P_modified[i] = P_modified[i] / row_sum
        
        return P_modified


class MultiBridgeFleetV05:
    """Multi-bridge fleet environment v0.5 with realistic improvements"""
    
    def __init__(self, cfg: FleetConfig):
        self.cfg = cfg
        self.base_transitions = FleetTransitionMatrices.create_base_transitions()
        
        # Initialize diverse bridge fleet
        self.bridges = self._create_fleet()
        
        # NEW v0.5: Unified budget pool for cross-subsidy
        self.total_budget = cfg.total_annual_budget
        self.urban_allocated = 0.0
        self.rural_allocated = 0.0
        
        # Budget tracking (legacy for compatibility)
        self.urban_budget = 0.0
        self.rural_budget = 0.0
        
        self.t = 0
        
    def _create_fleet(self) -> List[BridgeProfile]:
        """Create heterogeneous bridge fleet with diverse ages"""
        bridges = []
        
        # Urban bridges (20) - IMPROVED: Diverse ages 20-50
        for i in range(self.cfg.n_urban_bridges):
            initial_age = np.random.randint(20, 51)  # 20-50 years
            bridges.append(BridgeProfile(
                bridge_id=i,
                cluster=BridgeCluster.URBAN,
                deck_area=np.random.uniform(500, 2000),
                traffic_aadt=np.random.randint(10000, 50000),
                age=initial_age,
                initial_age=initial_age,
                target_condition=self.cfg.urban_target_condition,
                maintenance_cost_factor=np.random.uniform(1.3, 1.7),
                closure_impact=np.random.uniform(5.0, 10.0)
            ))
        
        # Rural bridges (80) - IMPROVED: Diverse ages 20-50
        for i in range(self.cfg.n_rural_bridges):
            initial_age = np.random.randint(20, 51)  # 20-50 years
            bridges.append(BridgeProfile(
                bridge_id=i + self.cfg.n_urban_bridges,
                cluster=BridgeCluster.RURAL,
                deck_area=np.random.uniform(100, 400),
                traffic_aadt=np.random.randint(500, 5000),
                age=initial_age,
                initial_age=initial_age,
                target_condition=self.cfg.rural_target_condition,
                maintenance_cost_factor=np.random.uniform(0.6, 1.0),
                closure_impact=np.random.uniform(0.5, 2.0)
            ))
        
        return bridges
    
    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Reset fleet and return initial states"""
        self.t = 0
        
        # NEW v0.5: Reset unified budget pool
        self.total_budget = self.cfg.total_annual_budget
        self.urban_allocated = 0.0
        self.rural_allocated = 0.0
        
        # Legacy budget fields (for compatibility)
        self.urban_budget = self.cfg.total_annual_budget * self.cfg.urban_budget_share
        self.rural_budget = self.cfg.total_annual_budget * self.cfg.rural_budget_share
        
        # Initialize bridge states based on age
        self.bridge_states = {}
        for bridge in self.bridges:
            if bridge.cluster == BridgeCluster.URBAN:
                # Urban: Better initial condition (7-8) for newer, 6-7 for older
                if bridge.age < 30:
                    init_state = np.random.randint(7, 9, size=3)
                else:
                    init_state = np.random.randint(6, 8, size=3)
            else:
                # Rural: Fair condition (5-6) for newer, 5 for older
                if bridge.age < 35:
                    init_state = np.random.randint(5, 7, size=3)
                else:
                    init_state = np.random.randint(5, 6, size=3)
            
            self.bridge_states[bridge.bridge_id] = init_state
        
        return self._get_state_vectors()
    
    def _get_state_vectors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get state representations for both agents"""
        urban_states = []
        rural_component_states = []
        
        for bridge in self.bridges:
            state = self.bridge_states[bridge.bridge_id]
            
            if bridge.cluster == BridgeCluster.URBAN:
                # Urban: [deck/9, super/9, sub/9, age/100]
                bridge_features = np.concatenate([
                    state / 9.0,
                    [bridge.age / 100.0]
                ])
                urban_states.append(bridge_features)
            else:
                # Rural: Collect for aggregation
                rural_component_states.append(state)
        
        urban_state = np.concatenate([
            np.array(urban_states).flatten(),
            [self.urban_budget / (self.cfg.total_annual_budget * self.cfg.urban_budget_share)]
        ])
        
        # Rural: Aggregated statistics
        rural_states = np.array(rural_component_states)
        rural_state = np.array([
            rural_states[:, 0].mean() / 9.0,
            rural_states[:, 0].std() / 9.0,
            rural_states[:, 0].min() / 9.0,
            rural_states[:, 1].mean() / 9.0,
            rural_states[:, 1].std() / 9.0,
            rural_states[:, 1].min() / 9.0,
            rural_states[:, 2].mean() / 9.0,
            rural_states[:, 2].std() / 9.0,
            rural_states[:, 2].min() / 9.0,
            self.rural_budget / (self.cfg.total_annual_budget * self.cfg.rural_budget_share)
        ])
        
        return urban_state.astype(np.float32), rural_state.astype(np.float32)
    
    def step(self, urban_actions: list, rural_action: int) -> Tuple:
        """
        Execute actions from both agents with cross-subsidy budget sharing
        
        v0.5.1_lack: Severe budget deficit scenario (20% shortage)
        - Annual budget: 56k (20% deficit, realistic constraint)
        - Carryover: 0% (no carryover - strict annual reset)
        - Severe penalties for overspending and high usage (>90%/98%)
        - 3x cost penalty (extreme cost consciousness required)
        """
        total_cost = 0
        actions_taken = {'urban': [], 'rural': []}
        
        # NEW v0.5: Initialize budget allocation from unified pool
        initial_urban_budget = self.cfg.total_annual_budget * self.cfg.urban_budget_share
        initial_rural_budget = self.cfg.total_annual_budget * self.cfg.rural_budget_share
        
        # Set legacy budget fields for action execution
        self.urban_budget = initial_urban_budget
        self.rural_budget = initial_rural_budget
        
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
        
        # Rural agent: Strategic fleet management - IMPROVED v0.5
        rural_reward = self._apply_rural_strategy_v05(rural_action, actions_taken)
        
        # NEW v0.5: Cross-subsidy budget sharing with strict enforcement
        urban_spent = initial_urban_budget - self.urban_budget
        rural_spent = initial_rural_budget - self.rural_budget
        
        self.urban_allocated = urban_spent
        self.rural_allocated = rural_spent
        
        total_spent = urban_spent + rural_spent
        
        # Apply cross-subsidy if enabled
        if self.cfg.enable_cross_subsidy:
            # Check if total spent exceeds total budget
            if total_spent > self.cfg.total_annual_budget:
                # Severe over-budget penalty (quadratic)
                overspend_amount = total_spent - self.cfg.total_annual_budget
                overspend_penalty = overspend_amount * self.cfg.cost_lambda * 5.0
                overspend_penalty += (overspend_amount ** 2) * self.cfg.cost_lambda * 0.01  # Quadratic component
                urban_reward -= overspend_penalty * 0.6
                rural_reward -= overspend_penalty * 0.4
            
            # Severe penalty for approaching budget limit (alert deficit scenario)
            budget_usage_rate = total_spent / self.cfg.total_annual_budget
            if budget_usage_rate > 0.87:
                # Strong warning when using >87% of severely limited budget
                high_usage_penalty = (budget_usage_rate - 0.87) * 250.0
                urban_reward -= high_usage_penalty * 0.6
                rural_reward -= high_usage_penalty * 0.4
            
            # Additional penalty for very high usage (>93%)
            if budget_usage_rate > 0.93:
                critical_usage_penalty = (budget_usage_rate - 0.93) * 600.0
                urban_reward -= critical_usage_penalty * 0.6
                rural_reward -= critical_usage_penalty * 0.4
        
        # NEW v0.5: Unified municipality reward (shared objective)
        municipality_reward = urban_reward + rural_reward
        
        # Cooperative bonus if both agents perform well
        if urban_reward > 0 and rural_reward > 0:
            cooperative_bonus = municipality_reward * self.cfg.cooperative_bonus
            municipality_reward += cooperative_bonus
        
        total_reward = municipality_reward
        
        # Annual budget refresh - STRICT (no carryover in deficit scenario)
        self.t += 1
        if self.t % 1 == 0:
            # No carryover - strict annual budget reset
            self.urban_budget = self.cfg.total_annual_budget * self.cfg.urban_budget_share
            self.rural_budget = self.cfg.total_annual_budget * self.cfg.rural_budget_share
        
        # Natural degradation for all bridges
        self._apply_natural_degradation()
        
        done = self.t >= self.cfg.horizon_years
        
        info = {
            'year': self.t,
            'total_cost': total_spent,
            'urban_spent': urban_spent,
            'rural_spent': rural_spent,
            'urban_reward': urban_reward,
            'rural_reward': rural_reward,
            'municipality_reward': municipality_reward,
            'actions_taken': actions_taken
        }
        
        next_urban_state, next_rural_state = self._get_state_vectors()
        
        return (next_urban_state, next_rural_state), total_reward, done, info
    
    def _apply_action(self, bridge: BridgeProfile, action: int) -> Tuple[float, float, np.ndarray]:
        """Apply maintenance action to individual bridge"""
        current_state = self.bridge_states[bridge.bridge_id].copy()
        new_state = current_state.copy()
        
        action_info = FLEET_ACTIONS[action]
        base_cost = action_info["cost_base"]
        effect = action_info["effect"]
        
        # Cost computation
        area_factor = bridge.deck_area / 1000.0
        cost = base_cost * area_factor * bridge.maintenance_cost_factor
        
        # Apply effect
        if effect == "none":
            P = self.base_transitions['none']
        elif effect == "light":
            P = self.base_transitions['light']
        elif effect == "medium":
            P = self.base_transitions['medium']
        elif effect == "major":
            P = self.base_transitions['major']
        elif effect == "replace":
            P = self.base_transitions['replace']
        
        for component in range(3):
            traffic_factor = bridge.traffic_aadt / 20000.0
            age_factor = bridge.age / 100.0
            P_modified = FleetTransitionMatrices.modify_for_cluster(
                P, bridge.cluster, traffic_factor, age_factor
            )
            
            current_level = current_state[component] - 1
            P_modified[current_level] = P_modified[current_level] / P_modified[current_level].sum()
            next_level = np.random.choice(9, p=P_modified[current_level])
            new_state[component] = next_level + 1
        
        # Compute reward - IMPROVED v0.5
        reward = self._compute_bridge_reward_v05(bridge, current_state, new_state, cost)
        
        return cost, reward, new_state
    
    def _apply_rural_strategy_v05(self, strategy: int, actions_taken: dict) -> float:
        """
        IMPROVED v0.5: Enhanced rural strategies with adaptive decision-making
        
        Strategies 0-4: Original
        Strategy 5: Preventive (minor for bridges at 6-7)
        Strategy 6: Balanced (mix minor+major based on condition)
        Strategy 7: Adaptive (dynamic based on fleet statistics)
        """
        rural_bridges = [b for b in self.bridges if b.cluster == BridgeCluster.RURAL]
        rural_reward = 0
        
        if strategy == 0:
            # None
            pass
        
        elif strategy == 1:
            # Worst 10 Major
            worst_bridges = sorted(rural_bridges, 
                                 key=lambda b: np.min(self.bridge_states[b.bridge_id]))[:10]
            for bridge in worst_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=2)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 2, cost))
        
        elif strategy == 2:
            # Worst 20 Minor
            worst_bridges = sorted(rural_bridges,
                                 key=lambda b: np.min(self.bridge_states[b.bridge_id]))[:20]
            for bridge in worst_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=1)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
        elif strategy == 3:
            # All Minor
            for bridge in rural_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=1)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
        elif strategy == 4:
            # Emergency
            critical_bridges = [b for b in rural_bridges 
                              if np.any(self.bridge_states[b.bridge_id] < 5)]
            for bridge in critical_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=3)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 3, cost))
        
        elif strategy == 5:
            # NEW: Preventive - Minor repair for bridges at 6-7 (borderline)
            borderline_bridges = [b for b in rural_bridges
                                 if 6 <= np.mean(self.bridge_states[b.bridge_id]) <= 7]
            for bridge in borderline_bridges:
                cost, reward, new_state = self._apply_action(bridge, action=1)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
        elif strategy == 6:
            # NEW: Balanced - Major for worst 10, Minor for next 20
            sorted_bridges = sorted(rural_bridges,
                                   key=lambda b: np.mean(self.bridge_states[b.bridge_id]))
            worst_10 = sorted_bridges[:10]
            next_20 = sorted_bridges[10:30]
            
            for bridge in worst_10:
                cost, reward, new_state = self._apply_action(bridge, action=2)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 2, cost))
            
            for bridge in next_20:
                cost, reward, new_state = self._apply_action(bridge, action=1)
                if cost <= self.rural_budget:
                    self.bridge_states[bridge.bridge_id] = new_state
                    self.rural_budget -= cost
                    rural_reward += reward
                    actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
        elif strategy == 7:
            # NEW: Adaptive - Decision based on fleet condition statistics
            mean_condition = np.mean([np.mean(self.bridge_states[b.bridge_id]) for b in rural_bridges])
            
            if mean_condition < 5.5:
                # Fleet poor: Emergency mode
                for bridge in rural_bridges:
                    if np.any(self.bridge_states[bridge.bridge_id] < 6):
                        cost, reward, new_state = self._apply_action(bridge, action=2)
                        if cost <= self.rural_budget:
                            self.bridge_states[bridge.bridge_id] = new_state
                            self.rural_budget -= cost
                            rural_reward += reward
                            actions_taken['rural'].append((bridge.bridge_id, 2, cost))
            elif mean_condition < 6.5:
                # Fleet fair: All minor
                for bridge in rural_bridges:
                    cost, reward, new_state = self._apply_action(bridge, action=1)
                    if cost <= self.rural_budget:
                        self.bridge_states[bridge.bridge_id] = new_state
                        self.rural_budget -= cost
                        rural_reward += reward
                        actions_taken['rural'].append((bridge.bridge_id, 1, cost))
            else:
                # Fleet good: Target worst 20
                worst_bridges = sorted(rural_bridges,
                                     key=lambda b: np.mean(self.bridge_states[b.bridge_id]))[:20]
                for bridge in worst_bridges:
                    cost, reward, new_state = self._apply_action(bridge, action=1)
                    if cost <= self.rural_budget:
                        self.bridge_states[bridge.bridge_id] = new_state
                        self.rural_budget -= cost
                        rural_reward += reward
                        actions_taken['rural'].append((bridge.bridge_id, 1, cost))
        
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
    
    def _compute_bridge_reward_v05(self, bridge: BridgeProfile, 
                                    old_state: np.ndarray, new_state: np.ndarray,
                                    cost: float) -> float:
        """
        IMPROVED v0.5: Enhanced reward with strong penalties for urban degradation
        """
        weights = np.array([0.4, 0.35, 0.25])
        delta = new_state - old_state
        
        # Target-based reward
        reward = 0
        for i in range(3):
            deviation = new_state[i] - bridge.target_condition
            
            if bridge.cluster == BridgeCluster.URBAN:
                # IMPROVED: Strong preventive incentive and degradation penalty
                if new_state[i] >= 8:
                    reward += weights[i] * 10
                elif new_state[i] >= 7:
                    reward += weights[i] * 5
                elif new_state[i] >= 6:
                    reward += weights[i] * 0
                else:
                    # CRITICAL: Heavy penalty for urban < 6
                    reward += weights[i] * (-self.cfg.urban_critical_penalty)
                
                # NEW: Additional penalty for degradation
                if delta[i] < 0:
                    reward -= weights[i] * self.cfg.urban_degradation_penalty * abs(delta[i])
                
                # NEW: Bonus for improvement when below target
                if delta[i] > 0 and old_state[i] < bridge.target_condition:
                    reward += weights[i] * delta[i] * 5
                
            else:
                # Rural: Original reward structure
                if new_state[i] >= 6:
                    reward += weights[i] * 5
                elif new_state[i] >= 5:
                    reward += weights[i] * 2
                elif new_state[i] >= 4:
                    reward += weights[i] * (-3)
                else:
                    reward += weights[i] * (-8)
                
                if delta[i] > 0:
                    reward += weights[i] * delta[i] * 1.5
        
        cost_penalty = -self.cfg.cost_lambda * cost
        
        # Closure impact (if critical)
        closure_penalty = 0
        if np.any(new_state < 4):
            closure_penalty = -bridge.closure_impact
        
        return reward + cost_penalty + closure_penalty


class UrbanAgentDQN(nn.Module):
    """Dueling DQN for urban bridge management (81D -> 20x5 actions)
    Phase 2 Optimization: Separates value and advantage streams for better learning
    """
    def __init__(self, state_dim: int = 81, n_bridges: int = 20, n_actions: int = 5):
        super().__init__()
        self.n_bridges = n_bridges
        self.n_actions = n_actions
        
        # Shared feature extraction
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU()
        )
        
        # Value stream V(s) - estimates state value
        self.value_stream = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Advantage stream A(s,a) - estimates action advantages
        self.advantage_stream = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_bridges * n_actions)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        features = self.feature(x)
        value = self.value_stream(features)  # [batch, 1]
        advantage = self.advantage_stream(features)  # [batch, n_bridges * n_actions]
        advantage = advantage.view(batch_size, self.n_bridges, self.n_actions)
        
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        # Subtract mean for identifiability
        # value: [batch, 1] -> [batch, 1, 1] to broadcast with advantage [batch, n_bridges, n_actions]
        q_values = value.unsqueeze(2) + (advantage - advantage.mean(dim=2, keepdim=True))
        
        return q_values


class RuralAgentDQN(nn.Module):
    """Dueling DQN for rural fleet management (10D -> 8 strategies) - EXPANDED v0.5
    Phase 2 Optimization: Separates value and advantage streams for better learning
    """
    def __init__(self, state_dim: int = 10, n_strategies: int = 8):  # 5 -> 8 strategies
        super().__init__()
        
        # Shared feature extraction
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        
        # Value stream V(s) - estimates state value
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Advantage stream A(s,a) - estimates action advantages
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_strategies)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value_stream(features)  # [batch, 1]
        advantage = self.advantage_stream(features)  # [batch, n_strategies]
        
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values
