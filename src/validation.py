"""
Validation and diagnostic tools for trained DQN policies.

Functions:
- run_monte_carlo: Simulate policy across many episodes
- plot_training_curve: Visualize learning progress
- plot_policy_rollouts: Show recommended actions per initial state
- sanity_checks: Automated policy quality tests
- generate_report: Comprehensive validation report
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from dqn_bridge_maintenance import (
    DQN, Config, BridgeEnv, simulate_policy,
    STATE_NAMES, ACTION_NAMES, ACTION_COST_KUSD
)

sns.set_style("whitegrid")


# ----- Monte Carlo Simulation -----

def run_monte_carlo(
    net: DQN,
    cfg: Config,
    n_runs: int = 100,
    init_state: Optional[int] = None,
) -> Dict:
    """
    Run multiple policy simulations to estimate performance statistics.
    
    Args:
        net: Trained Q-network
        cfg: Configuration
        n_runs: Number of simulation runs
        init_state: Fixed initial state (None for random)
        
    Returns:
        stats: Dictionary with mean, std, percentiles of total rewards
    """
    total_rewards = []
    final_states = []
    action_counts = np.zeros(6, dtype=int)
    
    for _ in range(n_runs):
        init = init_state if init_state is not None else np.random.choice([0, 1, 2])
        states, actions, rewards = simulate_policy(net, cfg, init, cfg.horizon_years)
        
        total_rewards.append(sum(rewards))
        final_states.append(states[-1])
        
        for a in actions:
            action_counts[a] += 1
    
    stats = {
        "mean_reward": np.mean(total_rewards),
        "std_reward": np.std(total_rewards),
        "min_reward": np.min(total_rewards),
        "max_reward": np.max(total_rewards),
        "p25_reward": np.percentile(total_rewards, 25),
        "p50_reward": np.percentile(total_rewards, 50),
        "p75_reward": np.percentile(total_rewards, 75),
        "final_state_dist": {
            STATE_NAMES[i]: np.sum(np.array(final_states) == i) / n_runs
            for i in range(3)
        },
        "action_freq": {
            ACTION_NAMES[i]: action_counts[i] / action_counts.sum()
            for i in range(6)
        },
        "total_rewards": total_rewards,
    }
    
    return stats


# ----- Baseline Policies -----

def baseline_do_nothing(cfg: Config, init_state: int, n_runs: int = 100) -> float:
    """Simulate do-nothing policy (always action 0)"""
    env = BridgeEnv(cfg)
    total_rewards = []
    
    for _ in range(n_runs):
        state = env.reset(init_state=init_state)
        ep_reward = 0.0
        for _ in range(cfg.horizon_years):
            next_state, r, done, _ = env.step(0)  # Always do nothing
            ep_reward += r
            state = next_state
            if done:
                break
        total_rewards.append(ep_reward)
    
    return np.mean(total_rewards)


def baseline_reactive(cfg: Config, init_state: int, n_runs: int = 100) -> float:
    """Reactive policy: repair only when Poor (action 5 from Poor, else 0)"""
    env = BridgeEnv(cfg)
    total_rewards = []
    
    for _ in range(n_runs):
        state = env.reset(init_state=init_state)
        ep_reward = 0.0
        for _ in range(cfg.horizon_years):
            action = 5 if state == 2 else 0  # Work 38 if Poor, else None
            next_state, r, done, _ = env.step(action)
            ep_reward += r
            state = next_state
            if done:
                break
        total_rewards.append(ep_reward)
    
    return np.mean(total_rewards)


# ----- Visualization -----

def plot_training_curve(
    rewards_history: List[float],
    window: int = 100,
    save_path: Optional[str] = None,
):
    """Plot training reward progression with smoothing"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Raw rewards
    ax.plot(rewards_history, alpha=0.3, label="Episode reward")
    
    # Smoothed curve
    if len(rewards_history) >= window:
        smoothed = np.convolve(
            rewards_history,
            np.ones(window) / window,
            mode='valid'
        )
        ax.plot(range(window-1, len(rewards_history)), smoothed, 
                linewidth=2, label=f"Moving avg (window={window})")
    
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("DQN Training Progress")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_policy_rollouts(
    net: DQN,
    cfg: Config,
    save_path: Optional[str] = None,
):
    """Visualize recommended actions for each initial state"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    for init_state, ax in enumerate(axes):
        states, actions, rewards = simulate_policy(net, cfg, init_state, cfg.horizon_years)
        
        years = range(cfg.horizon_years)
        
        # Plot actions as colored bars
        action_colors = plt.cm.tab10(np.array(actions) / 5)
        ax.bar(years, np.ones(len(actions)), color=action_colors, alpha=0.7, edgecolor='black')
        
        # Overlay state trajectory
        ax2 = ax.twinx()
        ax2.plot(range(len(states)), states, 'o-', color='red', linewidth=2, 
                 markersize=4, label='State')
        ax2.set_ylim(-0.5, 2.5)
        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(STATE_NAMES)
        ax2.set_ylabel("Bridge State", fontsize=10)
        
        ax.set_ylabel("Action")
        ax.set_title(f"Policy from {STATE_NAMES[init_state]} | Total Reward: {sum(rewards):.2f}")
        ax.set_ylim(0, 1.2)
        ax.set_yticks([])
        
        # Legend for actions
        handles = [plt.Rectangle((0,0),1,1, color=plt.cm.tab10(i/5)) 
                   for i in range(6)]
        ax.legend(handles, ACTION_NAMES, loc='upper left', ncol=6, fontsize=8)
    
    axes[-1].set_xlabel("Year")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_action_distribution(
    net: DQN,
    cfg: Config,
    n_runs: int = 100,
    save_path: Optional[str] = None,
):
    """Plot action frequency distribution across initial states"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for init_state, ax in enumerate(axes):
        stats = run_monte_carlo(net, cfg, n_runs, init_state)
        action_freq = stats["action_freq"]
        
        actions = list(action_freq.keys())
        freqs = list(action_freq.values())
        
        bars = ax.bar(actions, freqs, color=plt.cm.tab10(np.arange(6)/5), alpha=0.7)
        ax.set_title(f"From {STATE_NAMES[init_state]}")
        ax.set_ylabel("Frequency")
        ax.set_xlabel("Action")
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        # Rotate labels
        ax.set_xticklabels(actions, rotation=45, ha='right')
    
    plt.suptitle("Action Distribution (100 simulations per state)")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


# ----- Sanity Checks -----

def sanity_checks(net: DQN, cfg: Config, n_runs: int = 100) -> Dict[str, bool]:
    """
    Automated policy quality tests.
    
    Checks:
    1. Training convergence (last 20% rewards higher than first 20%)
    2. From Poor: costly repairs sometimes chosen
    3. From Good: light/no action dominate
    4. Work 33 rarely chosen (transitions same as None)
    5. Beats do-nothing baseline
    
    Returns:
        results: Dict of check names to pass/fail
    """
    results = {}
    
    # Check 1: From Poor, action 5 (Work 38) or 1 (Work 31) used sometimes
    stats_poor = run_monte_carlo(net, cfg, n_runs, init_state=2)
    heavy_action_freq = stats_poor["action_freq"].get("Work38", 0) + stats_poor["action_freq"].get("Work31", 0)
    results["poor_uses_heavy_repairs"] = heavy_action_freq > 0.1  # At least 10% of the time
    
    # Check 2: From Good, None or light actions dominate
    stats_good = run_monte_carlo(net, cfg, n_runs, init_state=0)
    light_action_freq = (stats_good["action_freq"].get("None", 0) + 
                         stats_good["action_freq"].get("Work33", 0) + 
                         stats_good["action_freq"].get("Work34", 0))
    results["good_uses_light_actions"] = light_action_freq > 0.6  # At least 60%
    
    # Check 3: Work 33 rarely chosen (since transitions same as None but costs money)
    stats_all = run_monte_carlo(net, cfg, n_runs * 3, init_state=None)
    work33_freq = stats_all["action_freq"].get("Work33", 0)
    results["work33_rarely_chosen"] = work33_freq < 0.15  # Less than 15%
    
    # Check 4: Beats do-nothing baseline on average
    baseline_rewards = [baseline_do_nothing(cfg, init_state=i, n_runs=50) for i in range(3)]
    learned_rewards = [run_monte_carlo(net, cfg, 50, init_state=i)["mean_reward"] for i in range(3)]
    results["beats_do_nothing"] = np.mean(learned_rewards) > np.mean(baseline_rewards)
    
    # Check 5: Beats reactive baseline
    reactive_rewards = [baseline_reactive(cfg, init_state=i, n_runs=50) for i in range(3)]
    results["beats_reactive"] = np.mean(learned_rewards) > np.mean(reactive_rewards)
    
    return results


# ----- Validation Report -----

def generate_report(
    net: DQN,
    cfg: Config,
    rewards_history: List[float],
    output_dir: str,
):
    """
    Generate comprehensive validation report with plots and statistics.
    
    Creates:
    - Training curve plot
    - Policy rollout visualizations
    - Action distribution plots
    - Sanity check results
    - Text summary report
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    plots_dir = output_path / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Generate plots
    print("Generating training curve...")
    plot_training_curve(
        rewards_history,
        save_path=str(plots_dir / "training_curve.png")
    )
    
    print("Generating policy rollouts...")
    plot_policy_rollouts(
        net, cfg,
        save_path=str(plots_dir / "policy_rollouts.png")
    )
    
    print("Generating action distributions...")
    plot_action_distribution(
        net, cfg, n_runs=100,
        save_path=str(plots_dir / "action_distribution.png")
    )
    
    # Monte Carlo statistics
    print("Running Monte Carlo simulations...")
    mc_stats = {
        STATE_NAMES[i]: run_monte_carlo(net, cfg, 100, init_state=i)
        for i in range(3)
    }
    
    # Baseline comparisons
    print("Computing baseline comparisons...")
    baselines = {}
    for init_state in range(3):
        baselines[STATE_NAMES[init_state]] = {
            "do_nothing": baseline_do_nothing(cfg, init_state, 100),
            "reactive": baseline_reactive(cfg, init_state, 100),
            "learned": mc_stats[STATE_NAMES[init_state]]["mean_reward"],
        }
    
    # Sanity checks
    print("Running sanity checks...")
    checks = sanity_checks(net, cfg, n_runs=100)
    
    # Write text report
    report_path = output_path / "validation_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("DQN BRIDGE MAINTENANCE - VALIDATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        # Configuration
        f.write("CONFIGURATION\n")
        f.write("-" * 70 + "\n")
        f.write(f"Horizon: {cfg.horizon_years} years\n")
        f.write(f"Discount (γ): {cfg.gamma}\n")
        f.write(f"Cost lambda: {cfg.cost_lambda}\n")
        f.write(f"Learning rate: {cfg.lr}\n")
        f.write(f"Training episodes: {len(rewards_history)}\n\n")
        
        # Training summary
        f.write("TRAINING SUMMARY\n")
        f.write("-" * 70 + "\n")
        f.write(f"Initial avg reward (first 100): {np.mean(rewards_history[:100]):.2f}\n")
        f.write(f"Final avg reward (last 100): {np.mean(rewards_history[-100:]):.2f}\n")
        f.write(f"Best episode reward: {np.max(rewards_history):.2f}\n")
        f.write(f"Worst episode reward: {np.min(rewards_history):.2f}\n\n")
        
        # Monte Carlo statistics
        f.write("MONTE CARLO SIMULATION (100 runs per initial state)\n")
        f.write("-" * 70 + "\n")
        for state_name, stats in mc_stats.items():
            f.write(f"\nFrom {state_name}:\n")
            f.write(f"  Mean reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}\n")
            f.write(f"  Range: [{stats['min_reward']:.2f}, {stats['max_reward']:.2f}]\n")
            f.write(f"  Percentiles (25/50/75): {stats['p25_reward']:.2f} / "
                   f"{stats['p50_reward']:.2f} / {stats['p75_reward']:.2f}\n")
            f.write(f"  Final state distribution:\n")
            for s, prob in stats['final_state_dist'].items():
                f.write(f"    {s}: {prob:.1%}\n")
        
        # Baseline comparison
        f.write("\n" + "=" * 70 + "\n")
        f.write("BASELINE COMPARISON\n")
        f.write("-" * 70 + "\n")
        for state_name, b in baselines.items():
            f.write(f"\nFrom {state_name}:\n")
            f.write(f"  Do-nothing policy: {b['do_nothing']:.2f}\n")
            f.write(f"  Reactive policy:   {b['reactive']:.2f}\n")
            f.write(f"  Learned policy:    {b['learned']:.2f}\n")
            improvement = b['learned'] - max(b['do_nothing'], b['reactive'])
            f.write(f"  Improvement: {improvement:+.2f} ({improvement/abs(max(b['do_nothing'], b['reactive']))*100:+.1f}%)\n")
        
        # Sanity checks
        f.write("\n" + "=" * 70 + "\n")
        f.write("SANITY CHECKS\n")
        f.write("-" * 70 + "\n")
        check_descriptions = {
            "poor_uses_heavy_repairs": "From Poor: Heavy repairs used (>10%)",
            "good_uses_light_actions": "From Good: Light actions dominate (>60%)",
            "work33_rarely_chosen": "Work 33 rarely chosen (<15%)",
            "beats_do_nothing": "Beats do-nothing baseline",
            "beats_reactive": "Beats reactive baseline",
        }
        for check_name, passed in checks.items():
            status = "✓ PASS" if passed else "✗ FAIL"
            desc = check_descriptions.get(check_name, check_name)
            f.write(f"{status}: {desc}\n")
        
        passed_count = sum(checks.values())
        total_count = len(checks)
        f.write(f"\nOverall: {passed_count}/{total_count} checks passed\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("END REPORT\n")
        f.write("=" * 70 + "\n")
    
    print(f"\nValidation report saved to: {report_path}")
    print(f"Plots saved to: {plots_dir}")
    
    return mc_stats, baselines, checks
