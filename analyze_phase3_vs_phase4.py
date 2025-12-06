"""
Phase 3 vs Phase 4 Comprehensive Comparison

This script compares Phase 3 (Vectorized) and Phase 4 (Ultimate) implementations:
- Phase 3: Basic vectorization with AsyncVectorEnv
- Phase 4: Vectorization + epsilon-greedy exploration + aggressive training

Analyzes:
1. Training performance (speed, final reward)
2. Model evaluation (30-episode test)
3. Budget utilization patterns
4. Speed vs quality trade-offs
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import torch
from pathlib import Path
import sys
sys.path.insert(0, 'src')

from fleet_environment_v05 import MultiBridgeFleetV05, FleetConfig
from fleet_environment_gym import UrbanAgentDQN, RuralAgentDQN

def load_metrics(output_dir):
    """Load training metrics from JSON file"""
    metrics_path = Path(output_dir) / 'metrics.json'
    with open(metrics_path, 'r') as f:
        return json.load(f)

def analyze_model(model_path, num_episodes=30):
    """Analyze trained model performance"""
    print(f"\nAnalyzing: {model_path}")
    
    # Load models (Phase 3/4 save entire model objects)
    urban_net = torch.load(f'{model_path}/models/urban_agent_final.pt', 
                          map_location='cpu', weights_only=False)
    rural_net = torch.load(f'{model_path}/models/rural_agent_final.pt', 
                          map_location='cpu', weights_only=False)
    
    # Create environment
    cfg = FleetConfig()
    env = MultiBridgeFleetV05(cfg)
    
    # Set models to evaluation mode
    urban_net.eval()
    rural_net.eval()
    
    # Run episodes
    results = {
        'total_rewards': [],
        'urban_rewards': [],
        'rural_rewards': [],
        'urban_budget_usage': [],
        'rural_budget_usage': []
    }
    
    urban_annual_budget = cfg.total_annual_budget * cfg.urban_budget_share
    rural_annual_budget = cfg.total_annual_budget * (1 - cfg.urban_budget_share)
    
    for ep in range(num_episodes):
        (urban_state, rural_state) = env.reset()
        done = False
        total_reward = 0
        urban_reward = 0
        rural_reward = 0
        urban_cost = 0
        rural_cost = 0
        
        while not done:
            with torch.no_grad():
                urban_obs = torch.FloatTensor(urban_state).unsqueeze(0)
                rural_obs = torch.FloatTensor(rural_state).unsqueeze(0)
                
                urban_actions = urban_net(urban_obs).argmax(dim=2).squeeze().cpu().numpy()
                rural_action = rural_net(rural_obs).argmax(dim=1).item()
            
            (next_urban_state, next_rural_state), reward, done, info = env.step(
                urban_actions, rural_action
            )
            
            total_reward += reward
            urban_reward += info.get('urban_reward', 0)
            rural_reward += info.get('rural_reward', 0)
            urban_cost += info.get('urban_cost', 0)
            rural_cost += info.get('rural_cost', 0)
            
            urban_state = next_urban_state
            rural_state = next_rural_state
        
        results['total_rewards'].append(total_reward)
        results['urban_rewards'].append(urban_reward)
        results['rural_rewards'].append(rural_reward)
        results['urban_budget_usage'].append((urban_cost / (urban_annual_budget * 30)) * 100)
        results['rural_budget_usage'].append((rural_cost / (rural_annual_budget * 30)) * 100)
    
    print(f"  Avg Total Reward: {np.mean(results['total_rewards']):.2f}")
    print(f"  Avg Urban Budget: {np.mean(results['urban_budget_usage']):.2f}%")
    print(f"  Avg Rural Budget: {np.mean(results['rural_budget_usage']):.2f}%")
    
    return results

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
    print(f"  - More aggressive training updates (every 4 steps)")
    print(f"  - Combines PER + Vectorization + Phase 2.3 strategy")
    
    if p4_cum > p3_cum:
        print(f"\n**RECOMMENDATION: Use Phase 4**")
        print(f"  Phase 4 achieves better performance with comparable speed")
    else:
        print(f"\n**RECOMMENDATION: Use Phase 3**")
        print(f"  Phase 3 is faster with acceptable performance")
    
    print("\n" + "="*80)
    
    return p3_results, p4_results

def plot_comparison(p3_results, p4_results):
    """Generate comparison visualizations"""
    print("\n--- Generating Comparison Plots ---")
    
    # Load metrics
    phase3_metrics = load_metrics('long_train_phase3_vectorized')
    phase4_metrics = load_metrics('long_train_phase4_ultimate')
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    window = 50
    
    # Learning curves
    ax = axes[0, 0]
    for metrics, label, color in [
        (phase3_metrics, 'Phase 3 (Vectorized)', 'green'),
        (phase4_metrics, 'Phase 4 (Ultimate)', 'red')
    ]:
        rewards = metrics['episode_rewards']
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax.plot(smoothed, label=label, linewidth=2, alpha=0.7, color=color)
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Learning Curves (1000 Episodes)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Training time comparison
    ax = axes[0, 1]
    times = [phase3_metrics['total_time']/60, phase4_metrics['total_time']/60]
    colors = ['green', 'red']
    bars = ax.bar(['Phase 3', 'Phase 4'], times, color=colors, alpha=0.7)
    
    for bar, time in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{time:.2f} min', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Training Time (minutes)', fontsize=12)
    ax.set_title('Training Speed Comparison (1000 Episodes)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Final performance
    ax = axes[1, 0]
    p3_rewards = phase3_metrics['episode_rewards'][-100:]
    p4_rewards = phase4_metrics['episode_rewards'][-100:]
    
    bp = ax.boxplot([p3_rewards, p4_rewards], 
                     labels=['Phase 3', 'Phase 4'],
                     patch_artist=True)
    
    for patch, color in zip(bp['boxes'], ['lightgreen', 'lightcoral']):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Final Performance (Last 100 Episodes)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Budget usage comparison
    ax = axes[1, 1]
    x = np.arange(2)
    width = 0.35
    
    urban_usage = [np.mean(p3_results['urban_budget_usage']), np.mean(p4_results['urban_budget_usage'])]
    rural_usage = [np.mean(p3_results['rural_budget_usage']), np.mean(p4_results['rural_budget_usage'])]
    
    ax.bar(x - width/2, urban_usage, width, label='Urban', alpha=0.7, color='blue', edgecolor='black')
    ax.bar(x + width/2, rural_usage, width, label='Rural', alpha=0.7, color='orange', edgecolor='black')
    
    ax.set_ylabel('Budget Usage (%)', fontsize=12)
    ax.set_title('Budget Utilization Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Phase 3', 'Phase 4'])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('long_train_phase4_ultimate/phase_comparison_3vs4.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved comparison plot to long_train_phase4_ultimate/phase_comparison_3vs4.png")
    plt.close()

def main():
    p3_results, p4_results = print_comparison()
    plot_comparison(p3_results, p4_results)
    print("\n✓ Phase 3 vs Phase 4 analysis complete!")

if __name__ == '__main__':
    main()
