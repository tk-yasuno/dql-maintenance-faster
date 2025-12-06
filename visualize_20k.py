"""
Visualize 20k episodes training results
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_metrics(output_dir):
    """Load training metrics"""
    metrics_path = Path(output_dir) / 'metrics.json'
    with open(metrics_path, 'r') as f:
        return json.load(f)

def plot_learning_curves(metrics, output_dir):
    """Plot comprehensive learning curves"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    episodes = range(len(metrics['episode_rewards']))
    
    # 1. Reward curve
    ax = axes[0, 0]
    window = 100
    rewards = metrics['episode_rewards']
    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
    
    ax.plot(smoothed, linewidth=2, color='#2ecc71', alpha=0.8)
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=12, fontweight='bold')
    ax.set_title('Reward Progression (20000 Episodes, Smoothed)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add milestone markers
    milestones = [0, 5000, 10000, 15000, 20000]
    for m in milestones:
        if m < len(smoothed):
            ax.axvline(x=m, color='red', linestyle='--', alpha=0.3)
            ax.text(m, ax.get_ylim()[1]*0.95, f'{m}', ha='center', fontsize=9)
    
    # 2. Loss curves
    ax = axes[0, 1]
    if 'urban_losses' in metrics and 'rural_losses' in metrics:
        urban_losses = metrics['urban_losses']
        rural_losses = metrics['rural_losses']
        
        # Smooth losses
        urban_smooth = np.convolve(urban_losses, np.ones(window)/window, mode='valid')
        rural_smooth = np.convolve(rural_losses, np.ones(window)/window, mode='valid')
        
        ax.plot(urban_smooth, label='Urban Loss', linewidth=2, color='#3498db', alpha=0.8)
        ax.plot(rural_smooth, label='Rural Loss', linewidth=2, color='#e74c3c', alpha=0.8)
        ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
        ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
        ax.set_title('Training Loss (Smoothed)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
    
    # 3. Reward distribution by period
    ax = axes[1, 0]
    periods = {
        '0-5k': rewards[:5000],
        '5k-10k': rewards[5000:10000],
        '10k-15k': rewards[10000:15000],
        '15k-20k': rewards[15000:20000]
    }
    
    bp = ax.boxplot([periods[p] for p in periods.keys()], 
                     labels=list(periods.keys()),
                     patch_artist=True)
    
    for patch, color in zip(bp['boxes'], ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax.set_xlabel('Episode Range', fontsize=12, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=12, fontweight='bold')
    ax.set_title('Reward Distribution by Training Period', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Learning rate / Improvement
    ax = axes[1, 1]
    # Calculate moving average improvement
    window_size = 1000
    improvements = []
    for i in range(window_size, len(rewards), window_size):
        prev_avg = np.mean(rewards[i-window_size:i])
        curr_avg = np.mean(rewards[i:min(i+window_size, len(rewards))])
        improvements.append(((curr_avg - prev_avg) / prev_avg) * 100 if prev_avg != 0 else 0)
    
    x_pos = range(1, len(improvements)+1)
    colors = ['green' if imp >= 0 else 'red' for imp in improvements]
    ax.bar(x_pos, improvements, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.set_xlabel('Period (×1000 episodes)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
    ax.set_title('Performance Improvement per 1000 Episodes', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = Path(output_dir) / 'learning_curves_20k.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved learning curves to: {output_path}")
    plt.close()

def print_statistics(metrics):
    """Print comprehensive statistics"""
    rewards = metrics['episode_rewards']
    
    print("\n" + "="*80)
    print("20000 EPISODES TRAINING STATISTICS")
    print("="*80)
    
    # Overall statistics
    print("\n--- Overall Performance ---")
    print(f"Total Episodes: {len(rewards)}")
    print(f"Mean Reward: {np.mean(rewards):.2f}")
    print(f"Std Reward: {np.std(rewards):.2f}")
    print(f"Min Reward: {np.min(rewards):.2f}")
    print(f"Max Reward: {np.max(rewards):.2f}")
    
    # Period analysis
    print("\n--- Performance by Period ---")
    periods = {
        '0-5k': rewards[:5000],
        '5k-10k': rewards[5000:10000],
        '10k-15k': rewards[10000:15000],
        '15k-20k': rewards[15000:20000]
    }
    
    print(f"{'Period':<12} {'Mean':<12} {'Std':<12} {'Best':<12}")
    print("-"*50)
    for name, data in periods.items():
        print(f"{name:<12} {np.mean(data):<12.2f} {np.std(data):<12.2f} {np.max(data):<12.2f}")
    
    # Final convergence
    print("\n--- Final Convergence (Last 100 Episodes) ---")
    final_100 = rewards[-100:]
    print(f"Mean: {np.mean(final_100):.2f}")
    print(f"Std: {np.std(final_100):.2f}")
    print(f"Min: {np.min(final_100):.2f}")
    print(f"Max: {np.max(final_100):.2f}")
    print(f"Stability: {(np.std(final_100) / np.mean(final_100)) * 100:.2f}% CV")
    
    # Improvement analysis
    print("\n--- Learning Progress ---")
    early_1k = np.mean(rewards[:1000])
    mid_10k = np.mean(rewards[9000:10000])
    final_1k = np.mean(rewards[-1000:])
    
    print(f"Early (0-1k): {early_1k:.2f}")
    print(f"Middle (9k-10k): {mid_10k:.2f} ({((mid_10k-early_1k)/early_1k)*100:+.2f}%)")
    print(f"Final (19k-20k): {final_1k:.2f} ({((final_1k-early_1k)/early_1k)*100:+.2f}%)")
    
    # Training time
    if 'total_time' in metrics:
        total_time = metrics['total_time']
        print(f"\n--- Training Efficiency ---")
        print(f"Total Time: {total_time:.2f}s ({total_time/60:.2f} min)")
        print(f"Time per Episode: {total_time/len(rewards):.3f}s")
        print(f"Episodes per Second: {len(rewards)/total_time:.2f}")
    
    print("\n" + "="*80)

def main():
    output_dir = 'long_train_20k'
    
    print("Loading 20k episodes training data...")
    metrics = load_metrics(output_dir)
    
    print("Generating visualizations...")
    plot_learning_curves(metrics, output_dir)
    
    print_statistics(metrics)
    
    print("\n✓ 20k episodes analysis complete!")

if __name__ == '__main__':
    main()
