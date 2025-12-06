"""
Phase 4 Analysis: Compare Phase 2.3, Phase 3, and Phase 4
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import torch
import sys

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from fleet_environment_v05 import MultiBridgeFleetV05, FleetConfig

def analyze_model(model_dir, n_episodes=30):
    """Analyze model performance"""
    cfg = FleetConfig()
    env = MultiBridgeFleetV05(cfg)
    
    urban_agent = torch.load(Path(model_dir) / "models" / "urban_agent_final.pt", 
                             weights_only=False, map_location='cpu')
    rural_agent = torch.load(Path(model_dir) / "models" / "rural_agent_final.pt", 
                             weights_only=False, map_location='cpu')
    urban_agent.eval()
    rural_agent.eval()
    
    total_rewards = []
    urban_rewards = []
    rural_rewards = []
    urban_budget_usage = []
    rural_budget_usage = []
    
    for _ in range(n_episodes):
        urban_state, rural_state = env.reset()
        episode_reward = 0
        urban_spent = 0
        rural_spent = 0
        
        for _ in range(30):
            with torch.no_grad():
                urban_state_t = torch.FloatTensor(urban_state).unsqueeze(0)
                urban_actions = urban_agent(urban_state_t).argmax(dim=2).squeeze().numpy()
                
                rural_state_t = torch.FloatTensor(rural_state).unsqueeze(0)
                rural_action = rural_agent(rural_state_t).argmax(dim=1).item()
            
            (next_urban_state, next_rural_state), reward, done, info = env.step(
                urban_actions, rural_action
            )
            
            episode_reward += reward
            urban_spent += info.get('urban_spent', 0)
            rural_spent += info.get('rural_spent', 0)
            
            urban_state = next_urban_state
            rural_state = next_rural_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
        urban_rewards.append(info.get('urban_reward', 0))
        rural_rewards.append(info.get('rural_reward', 0))
        
        urban_budget = (cfg.total_annual_budget * cfg.urban_budget_share) * 30
        rural_budget = (cfg.total_annual_budget * cfg.rural_budget_share) * 30
        urban_budget_usage.append((urban_spent / urban_budget) * 100)
        rural_budget_usage.append((rural_spent / rural_budget) * 100)
    
    return {
        'total_rewards': total_rewards,
        'urban_rewards': urban_rewards,
        'rural_rewards': rural_rewards,
        'urban_budget_usage': urban_budget_usage,
        'rural_budget_usage': rural_budget_usage
    }

def load_metrics(model_dir):
    """Load training metrics"""
    with open(Path(model_dir) / 'metrics.json', 'r') as f:
        return json.load(f)

def print_comparison():
    """Print comprehensive comparison"""
    print("\n" + "="*80)
    print("PHASE 3 vs PHASE 4 COMPARISON")
    print("="*80)
    
    # Load metrics
    phase3_metrics = load_metrics('long_train_phase3_vectorized')
    phase4_metrics = load_metrics('long_train_phase4_ultimate')
    
    # Training performance
    print("\n--- Training Performance (1000 Episodes) ---")
    print(f"{'Phase':<20} {'Time (min)':<12} {'Time/Ep (s)':<12} {'Final Reward':<15} {'Improvement':<12}")
    print("-"*80)
    
    p3_time = phase3_metrics['total_time'] / 60
    p3_time_per_ep = phase3_metrics['total_time'] / 1000
    p3_reward = np.mean(phase3_metrics['episode_rewards'][-100:])
    
    p4_time = phase4_metrics['total_time'] / 60
    p4_time_per_ep = phase4_metrics['total_time'] / 1000
    p4_reward = np.mean(phase4_metrics['episode_rewards'][-100:])
    time_improvement = ((p3_time - p4_time) / p3_time) * 100
    
    print(f"{'Phase 3 (Vec)':<20} {p3_time:<12.2f} {p3_time_per_ep:<12.3f} {p3_reward:<15.2f} {'Baseline':<12}")
    print(f"{'Phase 4 (Ultimate)':<20} {p4_time:<12.2f} {p4_time_per_ep:<12.3f} {p4_reward:<15.2f} {f'{time_improvement:+.1f}%':<12}")
    
    # Model performance analysis
    print("\n--- Model Performance (30-Episode Test) ---")
    print("Analyzing Phase 3 model...")
    p3_results = analyze_model('long_train_phase3_vectorized', 30)
    
    print("Analyzing Phase 4 model...")
    p4_results = analyze_model('long_train_phase4_ultimate', 30)
    
    print(f"\n{'Metric':<30} {'Phase 3':<15} {'Phase 4':<15} {'Improvement':<15}")
    print("-"*80)
    
    p3_cum = np.mean(p3_results['total_rewards'])
    p4_cum = np.mean(p4_results['total_rewards'])
    print(f"{'Cumulative Reward:':<30} {p3_cum:<15.2f} {p4_cum:<15.2f} {((p4_cum-p3_cum)/p3_cum)*100:+.1f}%")
    
    p3_urb = np.mean(p3_results['urban_rewards'])
    p4_urb = np.mean(p4_results['urban_rewards'])
    print(f"{'Urban Reward:':<30} {p3_urb:<15.2f} {p4_urb:<15.2f} {p4_urb-p3_urb:+.2f}")
    
    p3_rur = np.mean(p3_results['rural_rewards'])
    p4_rur = np.mean(p4_results['rural_rewards'])
    print(f"{'Rural Reward:':<30} {p3_rur:<15.2f} {p4_rur:<15.2f} {p4_rur-p3_rur:+.2f}")
    
    p3_urb_budget = np.mean(p3_results['urban_budget_usage'])
    p4_urb_budget = np.mean(p4_results['urban_budget_usage'])
    print(f"{'Urban Budget Usage (%):':<30} {p3_urb_budget:<15.2f} {p4_urb_budget:<15.2f} {p4_urb_budget-p3_urb_budget:+.2f}%")
    
    p3_rur_budget = np.mean(p3_results['rural_budget_usage'])
    p4_rur_budget = np.mean(p4_results['rural_budget_usage'])
    print(f"{'Rural Budget Usage (%):':<30} {p3_rur_budget:<15.2f} {p4_rur_budget:<15.2f} {p4_rur_budget-p3_rur_budget:+.2f}%")
    
    # Key improvements
    print("\n" + "="*80)
    print("KEY IMPROVEMENTS (Phase 4 over Phase 3)")
    print("="*80)
    
    if p4_cum > p3_cum:
        print(f"\n✓ **REWARD**: +{((p4_cum-p3_cum)/p3_cum)*100:.1f}% improvement")
    else:
        print(f"\n✗ **REWARD**: {((p4_cum-p3_cum)/p3_cum)*100:.1f}% decrease")
    
    if time_improvement > 0:
        print(f"✓ **SPEED**: {time_improvement:.1f}% faster training")
    else:
        print(f"✗ **SPEED**: {-time_improvement:.1f}% slower training")
    
    print(f"\n**Phase 4 Features:**")
    print(f"  - Epsilon-greedy exploration (1.0 → 0.01)")
    print(f"  - More aggressive training updates (every 4 steps vs {phase3_metrics.get('update_freq', 'unknown')})")
    print(f"  - Combines PER + Vectorization + Phase 2.3 strategy")
    
    if p4_cum > p3_cum:
        print(f"\n**RECOMMENDATION: Use Phase 4**")
        print(f"  Phase 4 achieves better performance with comparable speed")
    else:
        print(f"\n**RECOMMENDATION: Use Phase 3**")
        print(f"  Phase 3 is faster with acceptable performance")
    
    print("\n" + "="*80)

def plot_comparison():
    """Create comparison visualization"""
    # Load metrics
    phase2_metrics = load_metrics('long_train_phase2_per')
    phase3_metrics = load_metrics('long_train_phase3_vectorized')
    phase4_metrics = load_metrics('long_train_phase4_ultimate')
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    window = 50
    
    # Learning curves
    ax = axes[0, 0]
    for metrics, label, color in [
        (phase2_metrics, 'Phase 2.3 (PER)', 'blue'),
        (phase3_metrics, 'Phase 3 (Vectorized)', 'green'),
        (phase4_metrics, 'Phase 4 (Ultimate)', 'red')
    ]:
        rewards = metrics['episode_rewards']
        if len(rewards) >= window:
            ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax.plot(range(window, len(rewards)+1), ma, label=label, linewidth=2, color=color)
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward (Moving Average)')
    ax.set_title('Learning Curves Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Training time comparison
    ax = axes[0, 1]
    times = [45.2, phase3_metrics['total_time']/60, phase4_metrics['total_time']/60]
    colors = ['blue', 'green', 'red']
    bars = ax.bar(['Phase 2.3', 'Phase 3', 'Phase 4'], times, color=colors, alpha=0.7)
    
    for bar, time in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{time:.1f} min', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Training Time (minutes)')
    ax.set_title('Training Speed Comparison (1000 Episodes)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Final performance
    ax = axes[1, 0]
    p2_rewards = phase2_metrics['episode_rewards'][-100:]
    p3_rewards = phase3_metrics['episode_rewards'][-100:]
    p4_rewards = phase4_metrics['episode_rewards'][-100:]
    
    bp = ax.boxplot([p2_rewards, p3_rewards, p4_rewards], 
                     labels=['Phase 2.3', 'Phase 3', 'Phase 4'],
                     patch_artist=True)
    
    for patch, color in zip(bp['boxes'], ['lightblue', 'lightgreen', 'lightcoral']):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Reward')
    ax.set_title('Final Performance (Last 100 Episodes)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Speed vs Quality
    ax = axes[1, 1]
    speedups = [1.0, 45.2/(phase3_metrics['total_time']/60), 45.2/(phase4_metrics['total_time']/60)]
    qualities = [np.mean(p2_rewards), np.mean(p3_rewards), np.mean(p4_rewards)]
    
    ax.scatter(speedups, qualities, s=200, c=['blue', 'green', 'red'], alpha=0.6)
    ax.annotate('Phase 2.3', (speedups[0], qualities[0]), 
                xytext=(10, -10), textcoords='offset points', fontsize=10, fontweight='bold')
    ax.annotate('Phase 3', (speedups[1], qualities[1]), 
                xytext=(10, 10), textcoords='offset points', fontsize=10, fontweight='bold')
    ax.annotate('Phase 4', (speedups[2], qualities[2]), 
                xytext=(-10, 10), textcoords='offset points', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Speedup (x)')
    ax.set_ylabel('Average Reward')
    ax.set_title('Speed vs Quality Trade-off')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('long_train_phase4_ultimate/phase_comparison_all.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved comparison plot to long_train_phase4_ultimate/phase_comparison_all.png")
    plt.close()

def main():
    print_comparison()
    plot_comparison()
    print("\n✓ Phase 4 analysis complete!")

if __name__ == '__main__':
    main()
