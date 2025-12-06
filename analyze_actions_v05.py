"""
Action Analysis Tool for Fleet Management v0.5
Analyzes detailed agent behavior and action patterns
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from collections import Counter
import sys

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from fleet_environment_v05 import (
    MultiBridgeFleetV05, FleetConfig, UrbanAgentDQN, RuralAgentDQN,
    BridgeCluster, FLEET_ACTIONS, RURAL_STRATEGIES
)


def analyze_episode(fleet, urban_agent, rural_agent, device='cuda', verbose=False):
    """Run one episode and collect detailed action statistics"""
    
    urban_state, rural_state = fleet.reset()
    
    # Statistics collectors
    urban_action_counts = Counter()
    rural_strategy_counts = Counter()
    urban_bridge_actions = {i: Counter() for i in range(20)}
    
    costs_per_year = []
    rewards_per_year = []
    urban_rewards_per_year = []
    rural_rewards_per_year = []
    
    bridge_states_over_time = {i: [] for i in range(100)}
    budget_usage_per_year = []
    
    for year in range(fleet.cfg.horizon_years):
        # Record initial states
        for bridge_id, state in fleet.bridge_states.items():
            bridge_states_over_time[bridge_id].append(np.mean(state))
        
        # Urban agent actions
        action_names = ['None', 'Light', 'Medium', 'Major', 'Replace']
        urban_actions = []
        with torch.no_grad():
            urban_state_t = torch.FloatTensor(urban_state).unsqueeze(0).to(device)
            q_values = urban_agent(urban_state_t)[0]
            for bridge_idx in range(20):
                action = int(q_values[bridge_idx].argmax())
                urban_actions.append(action)
                urban_action_counts[action_names[action]] += 1
                urban_bridge_actions[bridge_idx][action_names[action]] += 1
        
        # Rural agent strategy
        with torch.no_grad():
            rural_state_t = torch.FloatTensor(rural_state).unsqueeze(0).to(device)
            q_values = rural_agent(rural_state_t)[0]
            rural_action = int(q_values.argmax())
            rural_strategy_counts[RURAL_STRATEGIES[rural_action]] += 1
        
        # Execute step
        (next_urban_state, next_rural_state), reward, done, info = fleet.step(
            urban_actions, rural_action
        )
        
        costs_per_year.append(info.get('total_cost', 0))
        rewards_per_year.append(info.get('municipality_reward', reward))
        urban_rewards_per_year.append(info['urban_reward'])
        rural_rewards_per_year.append(info['rural_reward'])
        
        # Budget usage
        urban_spent = info.get('urban_spent', 0)
        rural_spent = info.get('rural_spent', 0)
        total_budget = fleet.cfg.total_annual_budget
        budget_usage_per_year.append((urban_spent + rural_spent) / total_budget * 100)
        
        urban_state = next_urban_state
        rural_state = next_rural_state
        
        if done:
            break
    
    return {
        'urban_action_counts': urban_action_counts,
        'rural_strategy_counts': rural_strategy_counts,
        'urban_bridge_actions': urban_bridge_actions,
        'costs_per_year': costs_per_year,
        'rewards_per_year': rewards_per_year,
        'urban_rewards_per_year': urban_rewards_per_year,
        'rural_rewards_per_year': rural_rewards_per_year,
        'bridge_states_over_time': bridge_states_over_time,
        'budget_usage_per_year': budget_usage_per_year,
        'total_reward': sum(rewards_per_year),
        'total_cost': sum(costs_per_year)
    }


def plot_action_analysis(stats, save_path):
    """Create comprehensive action analysis visualization"""
    
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Urban Action Distribution
    ax1 = plt.subplot(3, 4, 1)
    actions = list(stats['urban_action_counts'].keys())
    counts = list(stats['urban_action_counts'].values())
    colors = ['gray', 'lightblue', 'orange', 'red', 'purple']
    ax1.bar(actions, counts, color=colors)
    ax1.set_xlabel('Action Type')
    ax1.set_ylabel('Count')
    ax1.set_title('Urban Agent: Action Distribution\n(20 bridges × 30 years)')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # 2. Rural Strategy Distribution
    ax2 = plt.subplot(3, 4, 2)
    strategies = list(stats['rural_strategy_counts'].keys())
    strategy_counts = list(stats['rural_strategy_counts'].values())
    ax2.bar(strategies, strategy_counts, color='green', alpha=0.7)
    ax2.set_xlabel('Strategy')
    ax2.set_ylabel('Count')
    ax2.set_title('Rural Agent: Strategy Distribution\n(30 years)')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # 3. Cost per Year
    ax3 = plt.subplot(3, 4, 3)
    years = range(len(stats['costs_per_year']))
    ax3.plot(years, stats['costs_per_year'], marker='o', linewidth=2, color='purple')
    ax3.axhline(y=np.mean(stats['costs_per_year']), color='red', 
                linestyle='--', label=f'Mean: ${np.mean(stats["costs_per_year"]):.0f}k')
    ax3.set_xlabel('Year')
    ax3.set_ylabel('Cost ($k)')
    ax3.set_title('Annual Cost Progression')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Budget Usage per Year
    ax4 = plt.subplot(3, 4, 4)
    ax4.plot(years, stats['budget_usage_per_year'], marker='s', linewidth=2, color='darkred')
    ax4.axhline(y=95, color='orange', linestyle='--', label='95% Warning')
    ax4.axhline(y=100, color='red', linestyle='--', label='100% Limit')
    ax4.set_xlabel('Year')
    ax4.set_ylabel('Budget Usage (%)')
    ax4.set_title('Annual Budget Usage Rate')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 110])
    
    # 5. Reward Components per Year
    ax5 = plt.subplot(3, 4, 5)
    ax5.plot(years, stats['urban_rewards_per_year'], marker='o', label='Urban', color='orange', linewidth=2)
    ax5.plot(years, stats['rural_rewards_per_year'], marker='s', label='Rural', color='green', linewidth=2)
    ax5.plot(years, stats['rewards_per_year'], marker='^', label='Total', color='blue', linewidth=2)
    ax5.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax5.set_xlabel('Year')
    ax5.set_ylabel('Reward')
    ax5.set_title('Reward Components per Year')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Per-Bridge Action Frequency (Urban)
    ax6 = plt.subplot(3, 4, 6)
    bridge_indices = list(range(20))
    action_types = ['None', 'Light', 'Medium', 'Major', 'Replace']
    action_data = np.zeros((20, 5))
    
    for bridge_idx in range(20):
        for action_idx, action_name in enumerate(action_types):
            action_data[bridge_idx, action_idx] = stats['urban_bridge_actions'][bridge_idx].get(action_name, 0)
    
    bottom = np.zeros(20)
    colors_stacked = ['gray', 'lightblue', 'orange', 'red', 'purple']
    for action_idx, action_name in enumerate(action_types):
        ax6.bar(bridge_indices, action_data[:, action_idx], bottom=bottom, 
                label=action_name, color=colors_stacked[action_idx], alpha=0.8)
        bottom += action_data[:, action_idx]
    
    ax6.set_xlabel('Bridge ID')
    ax6.set_ylabel('Action Count')
    ax6.set_title('Urban: Actions per Bridge (Stacked)')
    ax6.legend(loc='upper right', fontsize=8)
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. Bridge States Over Time (Urban sample)
    ax7 = plt.subplot(3, 4, 7)
    for bridge_id in range(0, 20, 5):  # Sample every 5th bridge
        states = stats['bridge_states_over_time'][bridge_id]
        ax7.plot(years, states, marker='o', label=f'Bridge {bridge_id}', alpha=0.7)
    ax7.set_xlabel('Year')
    ax7.set_ylabel('Mean Condition')
    ax7.set_title('Urban Bridge States (Sample)')
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)
    ax7.set_ylim([1, 9])
    
    # 8. Bridge States Over Time (Rural sample)
    ax8 = plt.subplot(3, 4, 8)
    for bridge_id in range(20, 100, 20):  # Sample rural bridges
        states = stats['bridge_states_over_time'][bridge_id]
        ax8.plot(years, states, marker='s', label=f'Bridge {bridge_id}', alpha=0.7)
    ax8.set_xlabel('Year')
    ax8.set_ylabel('Mean Condition')
    ax8.set_title('Rural Bridge States (Sample)')
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)
    ax8.set_ylim([1, 9])
    
    # 9. Action Type Distribution by Bridge Condition
    ax9 = plt.subplot(3, 4, 9)
    initial_states = [np.mean(stats['bridge_states_over_time'][i][0]) for i in range(20)]
    action_counts_by_bridge = [sum(stats['urban_bridge_actions'][i].values()) for i in range(20)]
    scatter = ax9.scatter(initial_states, action_counts_by_bridge, c=initial_states, 
                         cmap='RdYlGn', s=100, alpha=0.7)
    ax9.set_xlabel('Initial Mean Condition')
    ax9.set_ylabel('Total Actions Taken')
    ax9.set_title('Urban: Actions vs Initial State')
    plt.colorbar(scatter, ax=ax9, label='Condition')
    ax9.grid(True, alpha=0.3)
    
    # 10. Final State Distribution
    ax10 = plt.subplot(3, 4, 10)
    final_states_urban = [stats['bridge_states_over_time'][i][-1] for i in range(20)]
    final_states_rural = [stats['bridge_states_over_time'][i][-1] for i in range(20, 100)]
    
    ax10.hist(final_states_urban, bins=15, alpha=0.6, label='Urban', color='orange', edgecolor='black')
    ax10.hist(final_states_rural, bins=15, alpha=0.6, label='Rural', color='green', edgecolor='black')
    ax10.axvline(x=np.mean(final_states_urban), color='darkorange', linestyle='--', 
                linewidth=2, label=f'Urban Mean: {np.mean(final_states_urban):.2f}')
    ax10.axvline(x=np.mean(final_states_rural), color='darkgreen', linestyle='--',
                linewidth=2, label=f'Rural Mean: {np.mean(final_states_rural):.2f}')
    ax10.set_xlabel('Final Mean Condition')
    ax10.set_ylabel('Frequency')
    ax10.set_title('Final State Distribution')
    ax10.legend(fontsize=8)
    ax10.grid(True, alpha=0.3)
    
    # 11. Summary Statistics
    ax11 = plt.subplot(3, 4, 11)
    ax11.axis('off')
    
    summary = f"""
Action Analysis Summary
{'='*35}

Total Reward: {stats['total_reward']:.2f}
Total Cost: ${stats['total_cost']:.0f}k

Urban Actions (Total: {sum(stats['urban_action_counts'].values())}):
"""
    for action, count in sorted(stats['urban_action_counts'].items(), 
                                key=lambda x: x[1], reverse=True):
        pct = count / sum(stats['urban_action_counts'].values()) * 100
        summary += f"  {action}: {count} ({pct:.1f}%)\n"
    
    summary += f"\nRural Strategies (Total: {sum(stats['rural_strategy_counts'].values())}):\n"
    for strategy, count in sorted(stats['rural_strategy_counts'].items(),
                                  key=lambda x: x[1], reverse=True):
        pct = count / sum(stats['rural_strategy_counts'].values()) * 100
        summary += f"  {strategy}: {count} ({pct:.1f}%)\n"
    
    summary += f"\nBudget Usage:\n"
    summary += f"  Average: {np.mean(stats['budget_usage_per_year']):.1f}%\n"
    summary += f"  Max: {np.max(stats['budget_usage_per_year']):.1f}%\n"
    summary += f"  Over 95%: {sum(1 for x in stats['budget_usage_per_year'] if x > 95)} years\n"
    
    ax11.text(0.1, 0.5, summary, fontsize=9, family='monospace',
             verticalalignment='center')
    
    # 12. Cumulative Reward
    ax12 = plt.subplot(3, 4, 12)
    cumulative_reward = np.cumsum(stats['rewards_per_year'])
    ax12.plot(years, cumulative_reward, marker='o', linewidth=2, color='blue')
    ax12.set_xlabel('Year')
    ax12.set_ylabel('Cumulative Reward')
    ax12.set_title('Cumulative Municipality Reward')
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Action analysis saved: {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Analyze Fleet Management v0.5 Actions")
    parser.add_argument('--models_dir', type=str, default='outputs_v051_long/models',
                       help='Directory containing trained models')
    parser.add_argument('--output', type=str, default='outputs_v051_long/plots',
                       help='Output directory for analysis')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("FLEET MANAGEMENT v0.5 ACTION ANALYSIS")
    print("="*80)
    
    # Load configuration and models
    cfg = FleetConfig()
    cfg.device = args.device if torch.cuda.is_available() else 'cpu'
    
    fleet = MultiBridgeFleetV05(cfg)
    
    urban_agent = torch.load(Path(args.models_dir) / 'urban_agent_final.pt', 
                            map_location=cfg.device, weights_only=False)
    rural_agent = torch.load(Path(args.models_dir) / 'rural_agent_final.pt',
                            map_location=cfg.device, weights_only=False)
    
    urban_agent.eval()
    rural_agent.eval()
    
    print(f"\nRunning episode analysis...")
    print(f"Fleet: {cfg.n_urban_bridges} urban + {cfg.n_rural_bridges} rural bridges")
    print(f"Budget: ${cfg.total_annual_budget}k/year")
    print(f"Horizon: {cfg.horizon_years} years\n")
    
    # Analyze episode
    stats = analyze_episode(fleet, urban_agent, rural_agent, cfg.device)
    
    print(f"\nEpisode Results:")
    print(f"  Total Reward: {stats['total_reward']:.2f}")
    print(f"  Total Cost: ${stats['total_cost']:.0f}k")
    print(f"  Avg Budget Usage: {np.mean(stats['budget_usage_per_year']):.1f}%")
    
    # Create visualization
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating action analysis visualization...")
    plot_action_analysis(stats, output_path / 'action_analysis_v05.png')
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    main()
