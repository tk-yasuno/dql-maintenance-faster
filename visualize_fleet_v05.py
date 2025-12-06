"""
Visualization tool for Fleet Management v0.5 training results
Shows cross-subsidy budget sharing and unified municipality reward
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def plot_training_curves_v05(checkpoint_path: str, save_dir: str = "outputs_v05/plots"):
    """Plot comprehensive training curves for v0.5"""
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    rewards_history = checkpoint['rewards_history']
    urban_rewards = checkpoint['urban_rewards']
    rural_rewards = checkpoint['rural_rewards']
    costs_history = checkpoint['costs_history']
    losses_urban = checkpoint.get('losses_urban', [])
    losses_rural = checkpoint.get('losses_rural', [])
    
    episodes = len(rewards_history)
    
    # Create save directory
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Compute moving averages
    window = 50
    def moving_average(data, w):
        if len(data) < w:
            return data
        return np.convolve(data, np.ones(w)/w, mode='valid')
    
    ma_rewards = moving_average(rewards_history, window)
    ma_urban = moving_average(urban_rewards, window)
    ma_rural = moving_average(rural_rewards, window)
    ma_costs = moving_average(costs_history, window)
    
    # Create comprehensive figure
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Municipality Reward (Unified)
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(rewards_history, alpha=0.3, label='Raw', color='blue')
    if len(ma_rewards) > 0:
        ax1.plot(range(window-1, episodes), ma_rewards, label=f'MA({window})', color='darkblue', linewidth=2)
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Municipality Reward')
    ax1.set_title('v0.5: Unified Municipality Reward\n(Urban + Rural + Cooperative Bonus)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Urban Component
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(urban_rewards, alpha=0.3, label='Raw', color='orange')
    if len(ma_urban) > 0:
        ax2.plot(range(window-1, episodes), ma_urban, label=f'MA({window})', color='darkorange', linewidth=2)
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Urban Reward Component')
    ax2.set_title('Urban Agent Contribution\n(20 bridges, individual management)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Rural Component
    ax3 = plt.subplot(3, 3, 3)
    ax3.plot(rural_rewards, alpha=0.3, label='Raw', color='green')
    if len(ma_rural) > 0:
        ax3.plot(range(window-1, episodes), ma_rural, label=f'MA({window})', color='darkgreen', linewidth=2)
    ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Rural Reward Component')
    ax3.set_title('Rural Agent Contribution\n(80 bridges, 8 strategies)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Total Cost
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(costs_history, alpha=0.3, label='Raw', color='purple')
    if len(ma_costs) > 0:
        ax4.plot(range(window-1, episodes), ma_costs, label=f'MA({window})', color='indigo', linewidth=2)
    ax4.axhline(y=100000*30, color='red', linestyle='--', alpha=0.5, label='Total Budget (30 years)')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Total Cost ($k)')
    ax4.set_title('Total Maintenance Cost\n(Cross-Subsidy Enabled)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Reward vs Cost
    ax5 = plt.subplot(3, 3, 5)
    scatter = ax5.scatter(costs_history, rewards_history, c=range(episodes), 
                         cmap='viridis', alpha=0.6, s=20)
    ax5.set_xlabel('Total Cost ($k)')
    ax5.set_ylabel('Municipality Reward')
    ax5.set_title('Reward-Cost Trade-off\n(Color = Episode)')
    plt.colorbar(scatter, ax=ax5, label='Episode')
    ax5.grid(True, alpha=0.3)
    
    # 6. Urban vs Rural Rewards
    ax6 = plt.subplot(3, 3, 6)
    scatter2 = ax6.scatter(urban_rewards, rural_rewards, c=range(episodes),
                          cmap='plasma', alpha=0.6, s=20)
    ax6.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax6.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Urban Reward Component')
    ax6.set_ylabel('Rural Reward Component')
    ax6.set_title('Urban-Rural Balance\n(Both positive = Cooperative Bonus)')
    plt.colorbar(scatter2, ax=ax6, label='Episode')
    ax6.grid(True, alpha=0.3)
    
    # 7. Training Loss - Urban
    ax7 = plt.subplot(3, 3, 7)
    if losses_urban:
        ax7.plot(losses_urban, alpha=0.6, color='orange', linewidth=1)
        if len(losses_urban) >= window:
            ma_loss_urban = moving_average(losses_urban, window)
            ax7.plot(range(window-1, len(losses_urban)), ma_loss_urban, 
                    color='darkorange', linewidth=2, label=f'MA({window})')
    ax7.set_xlabel('Training Step')
    ax7.set_ylabel('Urban Agent Loss')
    ax7.set_title('Urban Agent Training Loss')
    ax7.set_yscale('log')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. Training Loss - Rural
    ax8 = plt.subplot(3, 3, 8)
    if losses_rural:
        ax8.plot(losses_rural, alpha=0.6, color='green', linewidth=1)
        if len(losses_rural) >= window:
            ma_loss_rural = moving_average(losses_rural, window)
            ax8.plot(range(window-1, len(losses_rural)), ma_loss_rural,
                    color='darkgreen', linewidth=2, label=f'MA({window})')
    ax8.set_xlabel('Training Step')
    ax8.set_ylabel('Rural Agent Loss')
    ax8.set_title('Rural Agent Training Loss')
    ax8.set_yscale('log')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. Performance Summary
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    # Compute statistics
    last_100_reward = np.mean(rewards_history[-100:])
    last_100_urban = np.mean(urban_rewards[-100:])
    last_100_rural = np.mean(rural_rewards[-100:])
    last_100_cost = np.mean(costs_history[-100:])
    
    max_reward = np.max(rewards_history)
    max_reward_ep = np.argmax(rewards_history)
    
    # Check cooperative bonus frequency
    cooperative_episodes = sum(1 for u, r in zip(urban_rewards[-100:], rural_rewards[-100:]) 
                               if u > 0 and r > 0)
    
    summary_text = f"""
v0.5 Training Summary
{'='*30}

Episodes: {episodes}

Last 100 Episodes:
  Municipality Reward: {last_100_reward:.2f}
    Urban: {last_100_urban:.2f}
    Rural: {last_100_rural:.2f}
  Avg Cost: ${last_100_cost:.0f}k
  
Cooperative Bonus:
  Frequency: {cooperative_episodes}/100
  ({cooperative_episodes}% of episodes)

Best Performance:
  Max Reward: {max_reward:.2f}
  Episode: {max_reward_ep}

Features:
  ✓ Cross-subsidy budget
  ✓ Unified municipality reward
  ✓ Diverse ages (20-50yr)
  ✓ Urban penalties (10/30)
  ✓ 8 Rural strategies
"""
    
    ax9.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
             verticalalignment='center')
    
    plt.tight_layout()
    
    # Save figure
    output_path = save_path / "training_curves_v05.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved: {output_path}")
    
    plt.show()
    
    return {
        'last_100_reward': last_100_reward,
        'last_100_urban': last_100_urban,
        'last_100_rural': last_100_rural,
        'last_100_cost': last_100_cost,
        'cooperative_frequency': cooperative_episodes
    }


def plot_comparison_v04_v05(checkpoint_v04: str, checkpoint_v05: str, 
                            save_dir: str = "outputs_v05/plots"):
    """Compare v0.4 and v0.5 performance"""
    
    # Load checkpoints
    cp_v04 = torch.load(checkpoint_v04, map_location='cpu', weights_only=False)
    cp_v05 = torch.load(checkpoint_v05, map_location='cpu', weights_only=False)
    
    # Extract data
    rewards_v04 = cp_v04['rewards_history']
    costs_v04 = cp_v04['costs_history']
    
    rewards_v05 = cp_v05['rewards_history']
    urban_v05 = cp_v05['urban_rewards']
    rural_v05 = cp_v05['rural_rewards']
    costs_v05 = cp_v05['costs_history']
    
    # Create comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    window = 50
    def moving_average(data, w):
        if len(data) < w:
            return data
        return np.convolve(data, np.ones(w)/w, mode='valid')
    
    # 1. Total Rewards Comparison
    ax1 = axes[0, 0]
    ma_v04 = moving_average(rewards_v04, window)
    ma_v05 = moving_average(rewards_v05, window)
    
    ax1.plot(range(window-1, len(rewards_v04)), ma_v04, 
            label='v0.4 (Separate rewards)', color='blue', linewidth=2)
    ax1.plot(range(window-1, len(rewards_v05)), ma_v05,
            label='v0.5 (Unified reward)', color='red', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward (MA50)')
    ax1.set_title('Total Reward Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Costs Comparison
    ax2 = axes[0, 1]
    ma_cost_v04 = moving_average(costs_v04, window)
    ma_cost_v05 = moving_average(costs_v05, window)
    
    ax2.plot(range(window-1, len(costs_v04)), ma_cost_v04,
            label='v0.4', color='blue', linewidth=2)
    ax2.plot(range(window-1, len(costs_v05)), ma_cost_v05,
            label='v0.5 (Cross-subsidy)', color='red', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Total Cost ($k, MA50)')
    ax2.set_title('Cost Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Reward Components v0.5
    ax3 = axes[1, 0]
    ma_urban = moving_average(urban_v05, window)
    ma_rural = moving_average(rural_v05, window)
    
    ax3.plot(range(window-1, len(urban_v05)), ma_urban,
            label='Urban Component', color='orange', linewidth=2)
    ax3.plot(range(window-1, len(rural_v05)), ma_rural,
            label='Rural Component', color='green', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Reward Component (MA50)')
    ax3.set_title('v0.5: Urban/Rural Components')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Performance Summary Table
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Compute statistics
    stats_v04 = {
        'reward': np.mean(rewards_v04[-100:]),
        'cost': np.mean(costs_v04[-100:])
    }
    
    stats_v05 = {
        'reward': np.mean(rewards_v05[-100:]),
        'urban': np.mean(urban_v05[-100:]),
        'rural': np.mean(rural_v05[-100:]),
        'cost': np.mean(costs_v05[-100:])
    }
    
    comparison_text = f"""
Performance Comparison (Last 100 Episodes)
{'='*40}

v0.4 (Separate Rewards):
  Total Reward: {stats_v04['reward']:.2f}
  Avg Cost: ${stats_v04['cost']:.0f}k

v0.5 (Unified Reward + Cross-Subsidy):
  Municipality Reward: {stats_v05['reward']:.2f}
    Urban Component: {stats_v05['urban']:.2f}
    Rural Component: {stats_v05['rural']:.2f}
  Avg Cost: ${stats_v05['cost']:.0f}k

Improvements:
  Reward Change: {stats_v05['reward'] - stats_v04['reward']:.2f}
  Cost Change: ${stats_v05['cost'] - stats_v04['cost']:.0f}k

v0.5 Features:
  ✓ Cross-subsidy budget sharing
  ✓ Unified municipality objective
  ✓ Cooperative learning
  ✓ Enhanced Urban penalties
  ✓ 8 Rural strategies
  ✓ Diverse bridge ages (20-50yr)
"""
    
    ax4.text(0.1, 0.5, comparison_text, fontsize=10, family='monospace',
             verticalalignment='center')
    
    plt.tight_layout()
    
    # Save
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    output_path = save_path / "comparison_v04_v05.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved: {output_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize Fleet Management v0.5")
    parser.add_argument('--checkpoint', type=str, 
                       default='outputs_v05/models/final_checkpoint.pt',
                       help='Path to v0.5 checkpoint')
    parser.add_argument('--compare', action='store_true',
                       help='Compare with v0.4')
    parser.add_argument('--checkpoint_v04', type=str,
                       default='outputs/models/final_checkpoint.pt',
                       help='Path to v0.4 checkpoint (for comparison)')
    parser.add_argument('--output', type=str, default='outputs_v05/plots',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    print("="*80)
    print("FLEET MANAGEMENT v0.5 VISUALIZATION")
    print("="*80)
    
    # Main visualization
    print("\nGenerating v0.5 training curves...")
    stats = plot_training_curves_v05(args.checkpoint, args.output)
    
    print("\nPerformance Summary:")
    print(f"  Municipality Reward: {stats['last_100_reward']:.2f}")
    print(f"  Urban Component: {stats['last_100_urban']:.2f}")
    print(f"  Rural Component: {stats['last_100_rural']:.2f}")
    print(f"  Average Cost: ${stats['last_100_cost']:.0f}k")
    print(f"  Cooperative Bonus Frequency: {stats['cooperative_frequency']}%")
    
    # Comparison with v0.4
    if args.compare:
        print("\nGenerating v0.4 vs v0.5 comparison...")
        plot_comparison_v04_v05(args.checkpoint_v04, args.checkpoint, args.output)
    
    print("\n" + "="*80)
    print("Visualization complete!")
    print("="*80)


if __name__ == "__main__":
    main()
