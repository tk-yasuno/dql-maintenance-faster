"""Test script for Gymnasium environment"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Import directly without going through __init__.py
from fleet_environment_gym import FleetManagementGym

# Test environment creation
print("Creating FleetManagementGym environment...")
env = FleetManagementGym()

# Test reset
print("Resetting environment...")
observation, info = env.reset()

# Check observation structure
print(f"\nObservation structure:")
print(f"  Urban obs shape: {observation['urban'].shape}")
print(f"  Rural obs shape: {observation['rural'].shape}")

# Test action space
print(f"\nAction space:")
print(f"  Urban: {env.action_space['urban']}")
print(f"  Rural: {env.action_space['rural']}")

# Test step
print("\nTesting step function...")
import numpy as np
action = {
    'urban': np.zeros(20, dtype=np.int64),  # No action for all urban bridges
    'rural': 0  # No action strategy
}

observation, reward, terminated, truncated, info = env.step(action)

print(f"  Reward: {reward:.2f}")
print(f"  Terminated: {terminated}")
print(f"  Truncated: {truncated}")
print(f"  Info keys: {list(info.keys())}")

print("\n✓ Environment test passed!")
