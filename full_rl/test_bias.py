#!/usr/bin/env python3
"""
TD3 Bias Testing Script for F1TENTH

This script tests for bias in the TD3 agent's action outputs and analyzes
the full range of steering and speed commands across various input scenarios.

Tests include:
1. Action distribution analysis
2. Input-output bias detection
3. Range coverage analysis
4. Statistical bias tests
5. Visualization of action patterns
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import pandas as pd
import os
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator

from td3 import TD3
from config import Config

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_env():
    """Create F1TENTH environment for testing"""
    map_path = os.path.join(os.path.dirname(__file__), 'f1tenth_gym/gym/f110_gym/envs/maps/Austin/Austin_map')
    
    env = gym.make(
        'f1tenth_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4
    )
    return env

def get_state(obs):
    """Extract scan data from observation"""
    return np.array(obs['scans'][0]).astype(np.float32)

def load_trained_model(model_path_prefix):
    """Load a trained TD3 model"""
    # Create environment to get dimensions
    env = create_env()
    obs = env.reset()[0]
    state_dim = len(get_state(obs))
    action_dim = 2
    max_action = 1.0
    env.close()
    
    # Create and load model
    agent = TD3(state_dim, action_dim, max_action)
    
    # Try to load the model
    actor_path = f"{model_path_prefix}_actor.pth"
    if os.path.exists(actor_path):
        agent.actor.load_state_dict(torch.load(actor_path, map_location='cpu'))
        print(f"Loaded model from {actor_path}")
        return agent, state_dim, action_dim, max_action
    else:
        print(f"No trained model found at {actor_path}")
        print("Using randomly initialized model for bias testing...")
        return agent, state_dim, action_dim, max_action

def generate_test_states(state_dim, num_samples=10000):
    """Generate diverse test states for bias analysis"""
    test_states = []
    
    # 1. Random states (uniform distribution)
    random_states = np.random.uniform(0.1, 10.0, (num_samples // 4, state_dim))
    test_states.append(random_states)
    
    # 2. Normal distributed states (around typical LiDAR values)
    normal_states = np.random.normal(3.0, 1.5, (num_samples // 4, state_dim))
    normal_states = np.clip(normal_states, 0.1, 10.0)  # Clip to valid LiDAR range
    test_states.append(normal_states)
    
    # 3. Extreme states (very close obstacles)
    extreme_close = np.random.uniform(0.1, 0.5, (num_samples // 8, state_dim))
    test_states.append(extreme_close)
    
    # 4. Extreme states (very far obstacles)
    extreme_far = np.random.uniform(8.0, 10.0, (num_samples // 8, state_dim))
    test_states.append(extreme_far)
    
    # 5. Symmetric states (test left-right bias)
    base_state = np.ones((num_samples // 4, state_dim)) * 3.0
    # Create symmetric patterns
    for i in range(len(base_state)):
        mid = state_dim // 2
        # Left side closer
        base_state[i, :mid//2] = np.random.uniform(0.5, 1.5, mid//2)
        # Right side farther
        base_state[i, -mid//2:] = np.random.uniform(4.0, 6.0, mid//2)
    test_states.append(base_state)
    
    return np.vstack(test_states)

def test_action_distribution(agent, test_states):
    """Test the distribution of actions across test states"""
    print("Testing action distribution...")
    
    actions = []
    agent.actor.eval()
    
    with torch.no_grad():
        for state in test_states:
            action = agent.select_action(state)
            actions.append(action)
    
    actions = np.array(actions)
    steering_actions = actions[:, 0]
    speed_actions = actions[:, 1]
    
    results = {
        'steering': {
            'mean': np.mean(steering_actions),
            'std': np.std(steering_actions),
            'min': np.min(steering_actions),
            'max': np.max(steering_actions),
            'median': np.median(steering_actions),
            'q25': np.percentile(steering_actions, 25),
            'q75': np.percentile(steering_actions, 75),
            'values': steering_actions
        },
        'speed': {
            'mean': np.mean(speed_actions),
            'std': np.std(speed_actions),
            'min': np.min(speed_actions),
            'max': np.max(speed_actions),
            'median': np.median(speed_actions),
            'q25': np.percentile(speed_actions, 25),
            'q75': np.percentile(speed_actions, 75),
            'values': speed_actions
        }
    }
    
    return results, actions

def test_symmetry_bias(agent, state_dim, num_tests=1000):
    """Test for left-right steering bias"""
    print("Testing symmetry bias...")
    
    steering_diffs = []
    agent.actor.eval()
    
    with torch.no_grad():
        for _ in range(num_tests):
            # Create a base state
            base_state = np.random.uniform(1.0, 5.0, state_dim)
            
            # Create mirrored state (flip left-right)
            mirrored_state = np.flip(base_state)
            
            # Get actions for both
            action1 = agent.select_action(base_state)
            action2 = agent.select_action(mirrored_state)
            
            # For perfect symmetry, steering should be opposite
            # action1[0] ≈ -action2[0]
            expected_diff = action1[0] + action2[0]  # Should be close to 0
            steering_diffs.append(expected_diff)
    
    steering_diffs = np.array(steering_diffs)
    
    # Statistical test for bias
    t_stat, p_value = stats.ttest_1samp(steering_diffs, 0)
    
    symmetry_results = {
        'mean_diff': np.mean(steering_diffs),
        'std_diff': np.std(steering_diffs),
        'abs_mean_diff': np.mean(np.abs(steering_diffs)),
        't_statistic': t_stat,
        'p_value': p_value,
        'is_biased': p_value < 0.05,  # Significant bias if p < 0.05
        'diffs': steering_diffs
    }
    
    return symmetry_results

def test_range_coverage(agent, test_states, expected_ranges):
    """Test how well the model covers the expected action ranges"""
    print("Testing range coverage...")
    
    actions = []
    agent.actor.eval()
    
    with torch.no_grad():
        for state in test_states:
            action = agent.select_action(state)
            actions.append(action)
    
    actions = np.array(actions)
    steering_actions = actions[:, 0]
    speed_actions = actions[:, 1]
    
    # Expected ranges
    expected_steering_range = expected_ranges['steering']  # [-1, 1]
    expected_speed_range = expected_ranges['speed']        # [0.1, 1.0]
    
    # Calculate coverage
    steering_coverage = {
        'min_reached': np.min(steering_actions),
        'max_reached': np.max(steering_actions),
        'expected_min': expected_steering_range[0],
        'expected_max': expected_steering_range[1],
        'min_coverage': (np.min(steering_actions) - expected_steering_range[0]) / (expected_steering_range[1] - expected_steering_range[0]),
        'max_coverage': (expected_steering_range[1] - np.max(steering_actions)) / (expected_steering_range[1] - expected_steering_range[0]),
        'total_range_used': np.max(steering_actions) - np.min(steering_actions),
        'expected_range': expected_steering_range[1] - expected_steering_range[0],
        'range_utilization': (np.max(steering_actions) - np.min(steering_actions)) / (expected_steering_range[1] - expected_steering_range[0])
    }
    
    speed_coverage = {
        'min_reached': np.min(speed_actions),
        'max_reached': np.max(speed_actions),
        'expected_min': expected_speed_range[0],
        'expected_max': expected_speed_range[1],
        'min_coverage': (np.min(speed_actions) - expected_speed_range[0]) / (expected_speed_range[1] - expected_speed_range[0]),
        'max_coverage': (expected_speed_range[1] - np.max(speed_actions)) / (expected_speed_range[1] - expected_speed_range[0]),
        'total_range_used': np.max(speed_actions) - np.min(speed_actions),
        'expected_range': expected_speed_range[1] - expected_speed_range[0],
        'range_utilization': (np.max(speed_actions) - np.min(speed_actions)) / (expected_speed_range[1] - expected_speed_range[0])
    }
    
    return {'steering': steering_coverage, 'speed': speed_coverage}

def visualize_results(distribution_results, symmetry_results, coverage_results, save_dir="bias_test_results"):
    """Create comprehensive visualizations of bias test results"""
    print("Creating visualizations...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Create a large figure with subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Action Distribution Histograms
    ax1 = plt.subplot(3, 4, 1)
    plt.hist(distribution_results['steering']['values'], bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(distribution_results['steering']['mean'], color='red', linestyle='--', 
                label=f"Mean: {distribution_results['steering']['mean']:.3f}")
    plt.axvline(0, color='green', linestyle='-', alpha=0.5, label='Center (0)')
    plt.xlabel('Steering Action')
    plt.ylabel('Frequency')
    plt.title('Steering Action Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(3, 4, 2)
    plt.hist(distribution_results['speed']['values'], bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(distribution_results['speed']['mean'], color='red', linestyle='--',
                label=f"Mean: {distribution_results['speed']['mean']:.3f}")
    plt.xlabel('Speed Action')
    plt.ylabel('Frequency')
    plt.title('Speed Action Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Box plots
    ax3 = plt.subplot(3, 4, 3)
    data_to_plot = [distribution_results['steering']['values'], distribution_results['speed']['values']]
    box_plot = plt.boxplot(data_to_plot, labels=['Steering', 'Speed'], patch_artist=True)
    box_plot['boxes'][0].set_facecolor('lightblue')
    box_plot['boxes'][1].set_facecolor('lightgreen')
    plt.ylabel('Action Value')
    plt.title('Action Value Box Plots')
    plt.grid(True, alpha=0.3)
    
    # 3. Symmetry bias test
    ax4 = plt.subplot(3, 4, 4)
    plt.hist(symmetry_results['diffs'], bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(symmetry_results['mean_diff'], color='red', linestyle='--',
                label=f"Mean Diff: {symmetry_results['mean_diff']:.4f}")
    plt.axvline(0, color='green', linestyle='-', alpha=0.5, label='Perfect Symmetry')
    plt.xlabel('Steering Difference (State - Mirrored)')
    plt.ylabel('Frequency')
    plt.title(f'Symmetry Bias Test\np-value: {symmetry_results["p_value"]:.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Range Coverage Visualization
    ax5 = plt.subplot(3, 4, 5)
    steering_cov = coverage_results['steering']
    speed_cov = coverage_results['speed']
    
    categories = ['Steering\nRange Used', 'Speed\nRange Used']
    utilizations = [steering_cov['range_utilization'], speed_cov['range_utilization']]
    colors = ['red' if u < 0.8 else 'orange' if u < 0.9 else 'green' for u in utilizations]
    
    bars = plt.bar(categories, utilizations, color=colors, alpha=0.7, edgecolor='black')
    plt.ylabel('Range Utilization')
    plt.title('Action Range Coverage')
    plt.ylim(0, 1.1)
    
    # Add percentage labels on bars
    for bar, util in zip(bars, utilizations):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{util:.1%}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(True, alpha=0.3)
    
    # 5. Action scatter plot
    ax6 = plt.subplot(3, 4, 6)
    plt.scatter(distribution_results['steering']['values'], 
                distribution_results['speed']['values'], 
                alpha=0.5, s=1)
    plt.xlabel('Steering Action')
    plt.ylabel('Speed Action')
    plt.title('Steering vs Speed Actions')
    plt.grid(True, alpha=0.3)
    
    # 6. Range boundaries visualization
    ax7 = plt.subplot(3, 4, 7)
    
    # Steering range
    steering_data = [
        ['Expected Min', steering_cov['expected_min']],
        ['Actual Min', steering_cov['min_reached']],
        ['Actual Max', steering_cov['max_reached']],
        ['Expected Max', steering_cov['expected_max']]
    ]
    
    labels, values = zip(*steering_data)
    colors = ['blue', 'red', 'red', 'blue']
    bars = plt.barh(labels, values, color=colors, alpha=0.7)
    plt.xlabel('Steering Value')
    plt.title('Steering Range Comparison')
    plt.grid(True, alpha=0.3)
    
    # 7. Speed range boundaries
    ax8 = plt.subplot(3, 4, 8)
    
    speed_data = [
        ['Expected Min', speed_cov['expected_min']],
        ['Actual Min', speed_cov['min_reached']],
        ['Actual Max', speed_cov['max_reached']],
        ['Expected Max', speed_cov['expected_max']]
    ]
    
    labels, values = zip(*speed_data)
    colors = ['blue', 'red', 'red', 'blue']
    bars = plt.barh(labels, values, color=colors, alpha=0.7)
    plt.xlabel('Speed Value')
    plt.title('Speed Range Comparison')
    plt.grid(True, alpha=0.3)
    
    # 8. Statistical summary table
    ax9 = plt.subplot(3, 4, 9)
    ax9.axis('tight')
    ax9.axis('off')
    
    stats_data = [
        ['Metric', 'Steering', 'Speed'],
        ['Mean', f"{distribution_results['steering']['mean']:.4f}", 
         f"{distribution_results['speed']['mean']:.4f}"],
        ['Std Dev', f"{distribution_results['steering']['std']:.4f}", 
         f"{distribution_results['speed']['std']:.4f}"],
        ['Min', f"{distribution_results['steering']['min']:.4f}", 
         f"{distribution_results['speed']['min']:.4f}"],
        ['Max', f"{distribution_results['steering']['max']:.4f}", 
         f"{distribution_results['speed']['max']:.4f}"],
        ['Median', f"{distribution_results['steering']['median']:.4f}", 
         f"{distribution_results['speed']['median']:.4f}"]
    ]
    
    table = ax9.table(cellText=stats_data, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax9.set_title('Statistical Summary', y=0.8)
    
    # 9. Bias summary
    ax10 = plt.subplot(3, 4, 10)
    ax10.axis('tight')
    ax10.axis('off')
    
    bias_data = [
        ['Bias Test', 'Result', 'Status'],
        ['Symmetry Test', f"p={symmetry_results['p_value']:.4f}", 
         'BIASED' if symmetry_results['is_biased'] else 'OK'],
        ['Steering Range', f"{steering_cov['range_utilization']:.1%}", 
         'LOW' if steering_cov['range_utilization'] < 0.8 else 'OK'],
        ['Speed Range', f"{speed_cov['range_utilization']:.1%}", 
         'LOW' if speed_cov['range_utilization'] < 0.8 else 'OK'],
        ['Steering Bias', f"{abs(distribution_results['steering']['mean']):.4f}", 
         'HIGH' if abs(distribution_results['steering']['mean']) > 0.1 else 'OK']
    ]
    
    table = ax10.table(cellText=bias_data, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax10.set_title('Bias Test Summary', y=0.8)
    
    # Color code the status column
    for i in range(1, len(bias_data)):
        status = bias_data[i][2]
        if status in ['BIASED', 'LOW', 'HIGH']:
            table[(i, 2)].set_facecolor('#ffcccc')  # Light red
        else:
            table[(i, 2)].set_facecolor('#ccffcc')  # Light green
    
    # 10. Action correlation heatmap
    ax11 = plt.subplot(3, 4, 11)
    
    # Calculate correlation between steering and speed
    correlation_matrix = np.corrcoef(distribution_results['steering']['values'], 
                                   distribution_results['speed']['values'])
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                xticklabels=['Steering', 'Speed'], yticklabels=['Steering', 'Speed'],
                ax=ax11)
    ax11.set_title('Action Correlation Matrix')
    
    # 11. Range utilization pie chart
    ax12 = plt.subplot(3, 4, 12)
    
    steering_used = steering_cov['range_utilization']
    steering_unused = 1 - steering_used
    
    plt.pie([steering_used, steering_unused], 
            labels=[f'Used ({steering_used:.1%})', f'Unused ({steering_unused:.1%})'],
            autopct='%1.1f%%', startangle=90, colors=['lightgreen', 'lightcoral'])
    plt.title('Steering Range Utilization')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'bias_analysis_comprehensive.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualizations saved to {save_dir}/")

def print_detailed_report(distribution_results, symmetry_results, coverage_results):
    """Print a detailed text report of the bias analysis"""
    print("\n" + "="*80)
    print("TD3 BIAS ANALYSIS REPORT")
    print("="*80)
    
    print("\n1. ACTION DISTRIBUTION ANALYSIS")
    print("-" * 40)
    print(f"Steering Actions:")
    print(f"  Mean: {distribution_results['steering']['mean']:.4f}")
    print(f"  Std:  {distribution_results['steering']['std']:.4f}")
    print(f"  Min:  {distribution_results['steering']['min']:.4f}")
    print(f"  Max:  {distribution_results['steering']['max']:.4f}")
    print(f"  Median: {distribution_results['steering']['median']:.4f}")
    
    print(f"\nSpeed Actions:")
    print(f"  Mean: {distribution_results['speed']['mean']:.4f}")
    print(f"  Std:  {distribution_results['speed']['std']:.4f}")
    print(f"  Min:  {distribution_results['speed']['min']:.4f}")
    print(f"  Max:  {distribution_results['speed']['max']:.4f}")
    print(f"  Median: {distribution_results['speed']['median']:.4f}")
    
    print("\n2. SYMMETRY BIAS TEST")
    print("-" * 40)
    print(f"Mean symmetry difference: {symmetry_results['mean_diff']:.6f}")
    print(f"Absolute mean difference: {symmetry_results['abs_mean_diff']:.6f}")
    print(f"Standard deviation: {symmetry_results['std_diff']:.6f}")
    print(f"T-statistic: {symmetry_results['t_statistic']:.6f}")
    print(f"P-value: {symmetry_results['p_value']:.6f}")
    
    if symmetry_results['is_biased']:
        print("⚠️  SIGNIFICANT SYMMETRY BIAS DETECTED")
    else:
        print("✅ No significant symmetry bias detected")
    
    print("\n3. RANGE COVERAGE ANALYSIS")
    print("-" * 40)
    
    steering_cov = coverage_results['steering']
    speed_cov = coverage_results['speed']
    
    print("Steering Range Coverage:")
    print(f"  Expected range: [{steering_cov['expected_min']:.2f}, {steering_cov['expected_max']:.2f}]")
    print(f"  Actual range:   [{steering_cov['min_reached']:.4f}, {steering_cov['max_reached']:.4f}]")
    print(f"  Range utilization: {steering_cov['range_utilization']:.1%}")
    
    if steering_cov['range_utilization'] < 0.8:
        print("⚠️  LOW STEERING RANGE UTILIZATION")
    else:
        print("✅ Good steering range utilization")
    
    print(f"\nSpeed Range Coverage:")
    print(f"  Expected range: [{speed_cov['expected_min']:.2f}, {speed_cov['expected_max']:.2f}]")
    print(f"  Actual range:   [{speed_cov['min_reached']:.4f}, {speed_cov['max_reached']:.4f}]")
    print(f"  Range utilization: {speed_cov['range_utilization']:.1%}")
    
    if speed_cov['range_utilization'] < 0.8:
        print("⚠️  LOW SPEED RANGE UTILIZATION")
    else:
        print("✅ Good speed range utilization")
    
    print("\n4. BIAS INDICATORS")
    print("-" * 40)
    
    bias_indicators = []
    
    # Check for steering bias towards one direction
    if abs(distribution_results['steering']['mean']) > 0.1:
        direction = "RIGHT" if distribution_results['steering']['mean'] > 0 else "LEFT"
        bias_indicators.append(f"Steering bias towards {direction} ({distribution_results['steering']['mean']:.4f})")
    
    # Check for speed bias
    expected_speed_center = 0.55  # Center of [0.1, 1.0] range
    if abs(distribution_results['speed']['mean'] - expected_speed_center) > 0.1:
        tendency = "HIGH" if distribution_results['speed']['mean'] > expected_speed_center else "LOW"
        bias_indicators.append(f"Speed bias towards {tendency} values ({distribution_results['speed']['mean']:.4f})")
    
    # Check for symmetry bias
    if symmetry_results['is_biased']:
        bias_indicators.append("Significant left-right asymmetry detected")
    
    # Check for range utilization issues
    if steering_cov['range_utilization'] < 0.8:
        bias_indicators.append(f"Poor steering range coverage ({steering_cov['range_utilization']:.1%})")
    
    if speed_cov['range_utilization'] < 0.8:
        bias_indicators.append(f"Poor speed range coverage ({speed_cov['range_utilization']:.1%})")
    
    if bias_indicators:
        print("⚠️  BIAS ISSUES DETECTED:")
        for indicator in bias_indicators:
            print(f"  • {indicator}")
    else:
        print("✅ No significant bias issues detected")
    
    print("\n5. RECOMMENDATIONS")
    print("-" * 40)
    
    recommendations = []
    
    if abs(distribution_results['steering']['mean']) > 0.1:
        recommendations.append("Consider rebalancing training data or adjusting reward function to reduce steering bias")
    
    if symmetry_results['is_biased']:
        recommendations.append("Add data augmentation with mirrored states to improve symmetry")
    
    if steering_cov['range_utilization'] < 0.8:
        recommendations.append("Increase exploration during training to utilize full steering range")
        recommendations.append("Consider adjusting actor network initialization or adding noise during training")
    
    if speed_cov['range_utilization'] < 0.8:
        recommendations.append("Review speed reward structure to encourage full speed range utilization")
    
    if not recommendations:
        recommendations.append("Model shows good action distribution characteristics")
    
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    
    print("\n" + "="*80)

def main():
    """Main function to run the bias testing suite"""
    print("TD3 Bias Testing Suite")
    print("=" * 50)
    
    # Configuration
    model_path = "td3_model"  # Change this to your model path
    num_test_samples = 10000
    
    # Expected action ranges based on your actor model
    expected_ranges = {
        'steering': [-1.0, 1.0],    # tanh output scaled by max_action
        'speed': [0.1, 1.0]         # sigmoid output with min speed constraint
    }
    
    # Load model
    agent, state_dim, action_dim, max_action = load_trained_model(model_path)
    
    print(f"Model loaded: state_dim={state_dim}, action_dim={action_dim}, max_action={max_action}")
    
    # Generate test states
    print(f"Generating {num_test_samples} test states...")
    test_states = generate_test_states(state_dim, num_test_samples)
    
    # Run tests
    print("Running bias tests...")
    
    # 1. Action distribution test
    distribution_results, all_actions = test_action_distribution(agent, test_states)
    
    # 2. Symmetry bias test
    symmetry_results = test_symmetry_bias(agent, state_dim, num_tests=1000)
    
    # 3. Range coverage test
    coverage_results = test_range_coverage(agent, test_states, expected_ranges)
    
    # Print detailed report
    print_detailed_report(distribution_results, symmetry_results, coverage_results)
    
    # Create visualizations
    visualize_results(distribution_results, symmetry_results, coverage_results)
    
    # Save raw data for further analysis
    results_dir = "bias_test_results"
    os.makedirs(results_dir, exist_ok=True)
    
    np.savez(os.path.join(results_dir, "bias_test_data.npz"),
             test_states=test_states,
             actions=all_actions,
             steering=distribution_results['steering']['values'],
             speed=distribution_results['speed']['values'],
             symmetry_diffs=symmetry_results['diffs'])
    
    print(f"\nRaw data saved to {results_dir}/bias_test_data.npz")
    print("Bias testing complete!")

if __name__ == "__main__":
    main()
