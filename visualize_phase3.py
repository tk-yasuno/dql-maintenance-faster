"""
Visualization script for Phase 3 (Vectorized Training) results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from pathlib import Path

def load_training_data(output_dir):
    """Load training metrics"""
    output_path = Path(output_dir)
    
    # Load metrics
    with open(output_path / 'metrics.json', 'r') as f:
        metrics = json.load(f)
    
    return metrics

def plot_learning_curves(metrics, output_dir):
    """Plot learning curves for Phase 3"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    rewards = metrics['episode_rewards']
    costs = metrics['episode_costs']
    episodes = list(range(1, len(rewards) + 1))
    
    # Moving average window
    window = 50
    
    # Episode Rewards
    ax = axes[0, 0]
    ax.plot(episodes, rewards, alpha=0.3, label='Raw', color='blue')
    if len(rewards) >= window:
        rewards_ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(rewards)+1), rewards_ma, 
                label=f'{window}-Episode MA', color='blue', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title('Episode Rewards (Phase 3: Vectorized)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Episode Costs
    ax = axes[0, 1]
    ax.plot(episodes, costs, alpha=0.3, label='Raw', color='red')
    if len(costs) >= window:
        costs_ma = np.convolve(costs, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(costs)+1), costs_ma, 
                label=f'{window}-Episode MA', color='red', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Cost')
    ax.set_title('Episode Costs')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Urban/Rural Loss
    if 'urban_losses' in metrics and metrics['urban_losses']:
        ax = axes[1, 0]
        urban_losses = metrics['urban_losses']
        rural_losses = metrics['rural_losses']
        steps = list(range(len(urban_losses)))
        ax.plot(steps, urban_losses, label='Urban DQN Loss', alpha=0.7)
        ax.plot(steps, rural_losses, label='Rural DQN Loss', alpha=0.7)
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('DQN Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
    
    # Reward Distribution (last 200 episodes)
    ax = axes[1, 1]
    last_rewards = rewards[-200:] if len(rewards) >= 200 else rewards
    ax.hist(last_rewards, bins=30, alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(last_rewards), color='red', linestyle='--', 
               linewidth=2, label=f'Mean: {np.mean(last_rewards):.2f}')
    ax.set_xlabel('Total Reward')
    ax.set_ylabel('Frequency')
    ax.set_title('Reward Distribution (Last 200 Episodes)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = Path(output_dir)
    plt.savefig(output_path / 'learning_curves.png', dpi=300, bbox_inches='tight')
    print(f"Saved learning curves to {output_path / 'learning_curves.png'}")
    plt.close()

def plot_phase_comparison(phase2_dir, phase3_dir):
    """Compare Phase 2.3 and Phase 3 performance"""
    # Load Phase 2.3 data
    phase2_path = Path(phase2_dir)
    with open(phase2_path / 'metrics.json', 'r') as f:
        phase2_metrics = json.load(f)
    
    # Load Phase 3 data
    phase3_path = Path(phase3_dir)
    with open(phase3_path / 'metrics.json', 'r') as f:
        phase3_metrics = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    window = 50
    
    # Rewards comparison
    ax = axes[0, 0]
    phase2_rewards = phase2_metrics['episode_rewards']
    phase3_rewards = phase3_metrics['episode_rewards']
    
    if len(phase2_rewards) >= window:
        phase2_ma = np.convolve(phase2_rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(phase2_rewards)+1), phase2_ma, 
                label='Phase 2.3 (PER)', linewidth=2, color='blue')
    
    if len(phase3_rewards) >= window:
        phase3_ma = np.convolve(phase3_rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(phase3_rewards)+1), phase3_ma, 
                label='Phase 3 (Vectorized)', linewidth=2, color='green')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward (MA)')
    ax.set_title('Reward Comparison: Phase 2.3 vs Phase 3')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Costs comparison
    ax = axes[0, 1]
    phase2_costs = phase2_metrics['episode_costs']
    phase3_costs = phase3_metrics['episode_costs']
    
    if len(phase2_costs) >= window:
        phase2_costs_ma = np.convolve(phase2_costs, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(phase2_costs)+1), phase2_costs_ma, 
                label='Phase 2.3 (PER)', linewidth=2, color='blue')
    
    if len(phase3_costs) >= window:
        phase3_costs_ma = np.convolve(phase3_costs, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(phase3_costs)+1), phase3_costs_ma, 
                label='Phase 3 (Vectorized)', linewidth=2, color='green')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Cost (MA)')
    ax.set_title('Cost Comparison: Phase 2.3 vs Phase 3')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Statistical comparison (last 100 episodes)
    ax = axes[1, 0]
    phase2_final = phase2_rewards[-100:]
    phase3_final = phase3_rewards[-100:]
    
    data = [phase2_final, phase3_final]
    labels = ['Phase 2.3\n(PER)', 'Phase 3\n(Vectorized)']
    
    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], ['lightblue', 'lightgreen']):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Total Reward')
    ax.set_title('Final Performance Comparison (Last 100 Episodes)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add statistics text
    stats_text = f"Phase 2.3: {np.mean(phase2_final):.2f} ± {np.std(phase2_final):.2f}\n"
    stats_text += f"Phase 3: {np.mean(phase3_final):.2f} ± {np.std(phase3_final):.2f}\n"
    stats_text += f"Improvement: {(np.mean(phase3_final)/np.mean(phase2_final) - 1)*100:.1f}%"
    ax.text(0.5, 0.95, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Training speed comparison
    ax = axes[1, 1]
    phase2_time = phase2_metrics.get('total_time', 2712)  # 45min12s
    phase3_time = phase3_metrics.get('total_time', 215)   # 3min35s
    
    times = [phase2_time/60, phase3_time/60]  # Convert to minutes
    colors = ['blue', 'green']
    bars = ax.bar(['Phase 2.3\n(PER)', 'Phase 3\n(Vectorized)'], times, color=colors, alpha=0.7)
    
    # Add value labels on bars
    for bar, time in zip(bars, times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.1f} min',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Training Time (minutes)')
    ax.set_title(f'Training Speed: {phase2_time/phase3_time:.1f}x Speedup')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(phase3_path / 'phase_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved phase comparison to {phase3_path / 'phase_comparison.png'}")
    plt.close()

def print_statistics(metrics, output_dir):
    """Print detailed statistics"""
    rewards = metrics['episode_rewards']
    costs = metrics['episode_costs']
    
    print("\n" + "="*80)
    print("PHASE 3 TRAINING STATISTICS")
    print("="*80)
    
    print(f"\nTotal Episodes: {len(rewards)}")
    print(f"Total Training Time: {metrics.get('total_time', 0):.2f} seconds ({metrics.get('total_time', 0)/60:.2f} minutes)")
    
    print("\n--- Reward Statistics ---")
    print(f"Final 100 episodes average: {np.mean(rewards[-100:]):.2f}")
    print(f"Best episode reward: {np.max(rewards):.2f}")
    print(f"Worst episode reward: {np.min(rewards):.2f}")
    print(f"Overall average: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    
    print("\n--- Cost Statistics ---")
    print(f"Final 100 episodes average: {np.mean(costs[-100:]):.2f}")
    print(f"Overall average: {np.mean(costs):.2f} ± {np.std(costs):.2f}")
    
    if 'urban_losses' in metrics and metrics['urban_losses']:
        print("\n--- Training Loss ---")
        print(f"Final Urban Loss: {metrics['urban_losses'][-1]:.6f}")
        print(f"Final Rural Loss: {metrics['rural_losses'][-1]:.6f}")
    
    print("\n--- Learning Progress ---")
    first_100 = np.mean(rewards[:100])
    last_100 = np.mean(rewards[-100:])
    print(f"First 100 episodes: {first_100:.2f}")
    print(f"Last 100 episodes: {last_100:.2f}")
    print(f"Improvement: {((last_100/first_100 - 1)*100):.1f}%")
    
    print("\n" + "="*80)

def main():
    # Phase 3 visualization
    phase3_dir = 'long_train_phase3_vectorized'
    
    print("Loading Phase 3 training data...")
    metrics = load_training_data(phase3_dir)
    
    print("Generating learning curves...")
    plot_learning_curves(metrics, phase3_dir)
    
    print_statistics(metrics, phase3_dir)
    
    # Phase comparison
    phase2_dir = 'long_train_phase2_per'
    if Path(phase2_dir).exists():
        print("\nGenerating Phase 2.3 vs Phase 3 comparison...")
        plot_phase_comparison(phase2_dir, phase3_dir)
    
    print("\n✓ Visualization complete!")

if __name__ == '__main__':
    main()
