"""
Analyze detailed action patterns of 20k trained model
"""
import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
sys.path.insert(0, 'src')

from fleet_environment_v05 import MultiBridgeFleetV05, FleetConfig

def analyze_model_actions(model_path, n_episodes=50):
    """Detailed action analysis"""
    print(f"\nAnalyzing: {model_path}")
    print("="*80)
    
    # Load models
    urban_agent = torch.load(f'{model_path}/models/urban_agent_final.pt', 
                            map_location='cpu', weights_only=False)
    rural_agent = torch.load(f'{model_path}/models/rural_agent_final.pt', 
                            map_location='cpu', weights_only=False)
    
    urban_agent.eval()
    rural_agent.eval()
    
    # Create environment
    cfg = FleetConfig()
    env = MultiBridgeFleetV05(cfg)
    
    # Statistics collection
    total_rewards = []
    urban_rewards = []
    rural_rewards = []
    total_costs = []
    urban_budget_usage = []
    rural_budget_usage = []
    
    urban_action_counts = np.zeros(5)
    rural_action_counts = np.zeros(8)
    
    # Condition-based action analysis
    condition_action_matrix = np.zeros((4, 5))  # 4 conditions × 5 actions
    
    urban_annual_budget = cfg.total_annual_budget * cfg.urban_budget_share
    rural_annual_budget = cfg.total_annual_budget * cfg.rural_budget_share
    
    print(f"\nRunning {n_episodes} test episodes...")
    
    for ep in range(n_episodes):
        urban_state, rural_state = env.reset()
        episode_reward = 0
        episode_cost = 0
        urban_spent = 0
        rural_spent = 0
        
        for year in range(30):
            # Urban actions
            with torch.no_grad():
                urban_state_t = torch.FloatTensor(urban_state).unsqueeze(0)
                urban_q_values = urban_agent(urban_state_t)
                urban_actions = urban_q_values.argmax(dim=2).squeeze().cpu().numpy()
            
            # Rural action
            with torch.no_grad():
                rural_state_t = torch.FloatTensor(rural_state).unsqueeze(0)
                rural_q_values = rural_agent(rural_state_t)
                rural_action = rural_q_values.argmax(dim=1).item()
            
            # Count actions
            for bridge_idx, action in enumerate(urban_actions):
                urban_action_counts[action] += 1
                # Get bridge condition (from state representation)
                condition = int(np.argmax(urban_state[bridge_idx*4:(bridge_idx+1)*4]))
                condition_action_matrix[condition, action] += 1
                
            rural_action_counts[rural_action] += 1
            
            # Step environment
            (next_urban_state, next_rural_state), reward, done, info = env.step(
                urban_actions, rural_action
            )
            
            episode_reward += reward
            episode_cost += info['total_cost']
            urban_spent += info.get('urban_spent', 0)
            rural_spent += info.get('rural_spent', 0)
            
            urban_state = next_urban_state
            rural_state = next_rural_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
        urban_rewards.append(info.get('urban_reward', 0))
        rural_rewards.append(info.get('rural_reward', 0))
        total_costs.append(episode_cost)
        
        # Calculate budget usage
        urban_budget = urban_annual_budget * 30
        rural_budget = rural_annual_budget * 30
        urban_budget_usage.append((urban_spent / urban_budget) * 100)
        rural_budget_usage.append((rural_spent / rural_budget) * 100)
    
    # Normalize counts
    urban_action_pct = (urban_action_counts / urban_action_counts.sum()) * 100
    rural_action_pct = (rural_action_counts / rural_action_counts.sum()) * 100
    
    # Normalize condition-action matrix
    condition_action_pct = np.zeros_like(condition_action_matrix)
    for i in range(4):
        row_sum = condition_action_matrix[i].sum()
        if row_sum > 0:
            condition_action_pct[i] = (condition_action_matrix[i] / row_sum) * 100
    
    results = {
        'total_rewards': total_rewards,
        'urban_rewards': urban_rewards,
        'rural_rewards': rural_rewards,
        'total_costs': total_costs,
        'urban_budget_usage': urban_budget_usage,
        'rural_budget_usage': rural_budget_usage,
        'urban_action_pct': urban_action_pct,
        'rural_action_pct': rural_action_pct,
        'condition_action_pct': condition_action_pct
    }
    
    return results

def print_results(results):
    """Print detailed analysis results"""
    print("\n" + "="*80)
    print("DETAILED ACTION ANALYSIS (50 Episodes)")
    print("="*80)
    
    print("\n--- Performance Metrics ---")
    print(f"Average Total Reward: {np.mean(results['total_rewards']):.2f} ± {np.std(results['total_rewards']):.2f}")
    print(f"Average Urban Reward: {np.mean(results['urban_rewards']):.2f} ± {np.std(results['urban_rewards']):.2f}")
    print(f"Average Rural Reward: {np.mean(results['rural_rewards']):.2f} ± {np.std(results['rural_rewards']):.2f}")
    print(f"Average Total Cost: ${np.mean(results['total_costs']):.2f}k")
    
    print("\n--- Budget Usage ---")
    print(f"Urban Budget Usage: {np.mean(results['urban_budget_usage']):.2f}% ± {np.std(results['urban_budget_usage']):.2f}%")
    print(f"Rural Budget Usage: {np.mean(results['rural_budget_usage']):.2f}% ± {np.std(results['rural_budget_usage']):.2f}%")
    
    print("\n--- Urban Action Distribution ---")
    action_names = ['Do Nothing', 'Minor Repair', 'Major Repair', 'Rehabilitation', 'Replacement']
    for i, (name, pct) in enumerate(zip(action_names, results['urban_action_pct'])):
        print(f"{name:<20}: {pct:>6.2f}%")
    
    print("\n--- Rural Strategy Distribution ---")
    for i, pct in enumerate(results['rural_action_pct']):
        print(f"Strategy {i:<14}: {pct:>6.2f}%")
    
    print("\n--- Condition-Based Action Strategy ---")
    conditions = ['Good', 'Fair', 'Poor', 'Critical']
    print(f"{'Condition':<12}", end='')
    for action in action_names:
        print(f"{action:<15}", end='')
    print()
    print("-"*80)
    
    for i, condition in enumerate(conditions):
        print(f"{condition:<12}", end='')
        for j in range(5):
            print(f"{results['condition_action_pct'][i, j]:>6.2f}%{'':<8}", end='')
        print()
    
    print("\n" + "="*80)

def plot_action_analysis(results, output_path):
    """Plot comprehensive action analysis"""
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Performance distribution
    ax = fig.add_subplot(gs[0, 0])
    metrics = ['Total', 'Urban', 'Rural']
    means = [
        np.mean(results['total_rewards']),
        np.mean(results['urban_rewards']),
        np.mean(results['rural_rewards'])
    ]
    stds = [
        np.std(results['total_rewards']),
        np.std(results['urban_rewards']),
        np.std(results['rural_rewards'])
    ]
    
    x_pos = np.arange(len(metrics))
    ax.bar(x_pos, means, yerr=stds, alpha=0.7, color=['#2ecc71', '#3498db', '#e74c3c'],
           edgecolor='black', capsize=5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics)
    ax.set_ylabel('Reward', fontsize=12, fontweight='bold')
    ax.set_title('Reward Distribution', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 2. Urban action distribution
    ax = fig.add_subplot(gs[0, 1])
    action_names = ['Do\nNothing', 'Minor\nRepair', 'Major\nRepair', 'Rehab', 'Replace']
    colors = ['#95a5a6', '#3498db', '#f39c12', '#e74c3c', '#c0392b']
    bars = ax.bar(range(5), results['urban_action_pct'], color=colors, alpha=0.7, edgecolor='black')
    ax.set_xticks(range(5))
    ax.set_xticklabels(action_names, fontsize=10)
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Urban Action Distribution', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add percentages on bars
    for bar, pct in zip(bars, results['urban_action_pct']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 3. Rural strategy distribution
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(range(8), results['rural_action_pct'], alpha=0.7, color='#9b59b6', edgecolor='black')
    ax.set_xticks(range(8))
    ax.set_xticklabels([f'S{i}' for i in range(8)])
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Rural Strategy Distribution', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Budget usage
    ax = fig.add_subplot(gs[1, 0])
    budget_data = [results['urban_budget_usage'], results['rural_budget_usage']]
    bp = ax.boxplot(budget_data, labels=['Urban', 'Rural'], patch_artist=True)
    for patch, color in zip(bp['boxes'], ['#3498db', '#e74c3c']):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel('Budget Usage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Budget Utilization', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 5. Condition-based action heatmap
    ax = fig.add_subplot(gs[1, 1:])
    im = ax.imshow(results['condition_action_pct'], cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)
    
    # Set ticks
    ax.set_xticks(range(5))
    ax.set_xticklabels(['Do Nothing', 'Minor Repair', 'Major Repair', 'Rehab', 'Replace'], rotation=45, ha='right')
    ax.set_yticks(range(4))
    ax.set_yticklabels(['Good', 'Fair', 'Poor', 'Critical'])
    
    # Add text annotations
    for i in range(4):
        for j in range(5):
            text = ax.text(j, i, f'{results["condition_action_pct"][i, j]:.1f}%',
                          ha="center", va="center", color="black", fontweight='bold', fontsize=10)
    
    ax.set_title('Condition-Based Action Strategy (% of actions per condition)', 
                fontsize=13, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Percentage (%)', rotation=270, labelpad=20, fontsize=11, fontweight='bold')
    
    plt.suptitle('20k Episodes Model - Detailed Action Analysis (50 Test Episodes)', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved action analysis plot to: {output_path}")
    plt.close()

def main():
    model_path = 'long_train_20k'
    
    results = analyze_model_actions(model_path, n_episodes=50)
    print_results(results)
    
    output_path = f'{model_path}/action_analysis_20k.png'
    plot_action_analysis(results, output_path)
    
    print("\n✓ 20k model action analysis complete!")

if __name__ == '__main__':
    main()
