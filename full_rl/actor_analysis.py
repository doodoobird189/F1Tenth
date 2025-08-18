#!/usr/bin/env python3
"""
Actor Network Range Analysis

Direct testing of the actor network to understand output characteristics
and potential bias issues at the network level.
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from model import Actor

def test_actor_network_directly():
    """Test the actor network with various inputs to understand its behavior"""
    print("Direct Actor Network Analysis")
    print("=" * 50)
    
    # Network parameters (matching your setup)
    state_dim = 1080  # Common LiDAR scan size
    action_dim = 2
    max_action = 1.0
    
    # Create actor network
    actor = Actor(state_dim, action_dim, max_action)
    actor.eval()
    
    print(f"Actor network: {state_dim} → {action_dim} (max_action={max_action})")
    
    # Test 1: Understand output ranges with different input patterns
    print("\n1. TESTING OUTPUT RANGES")
    print("-" * 30)
    
    test_scenarios = {
        'random_uniform': np.random.uniform(0.1, 10.0, (1000, state_dim)),
        'random_normal': np.random.normal(3.0, 1.5, (1000, state_dim)),
        'all_close': np.full((1000, state_dim), 0.2),  # All obstacles very close
        'all_far': np.full((1000, state_dim), 8.0),    # All obstacles far
        'zeros': np.zeros((1000, state_dim)),           # Edge case
        'ones': np.ones((1000, state_dim)),             # Another edge case
        'left_close': np.ones((1000, state_dim)) * 3.0,  # Will modify left side
        'right_close': np.ones((1000, state_dim)) * 3.0, # Will modify right side
    }
    
    # Modify left/right scenarios
    test_scenarios['left_close'][:, :state_dim//2] = 0.3  # Left side close
    test_scenarios['right_close'][:, state_dim//2:] = 0.3  # Right side close
    
    all_results = {}
    
    with torch.no_grad():
        for scenario_name, states in test_scenarios.items():
            states = np.clip(states, 0.01, 10.0)  # Ensure valid range
            states_tensor = torch.FloatTensor(states)
            
            actions = actor(states_tensor).numpy()
            steering = actions[:, 0]
            speed = actions[:, 1]
            
            all_results[scenario_name] = {
                'steering': steering,
                'speed': speed,
                'steering_stats': {
                    'min': np.min(steering),
                    'max': np.max(steering),
                    'mean': np.mean(steering),
                    'std': np.std(steering)
                },
                'speed_stats': {
                    'min': np.min(speed),
                    'max': np.max(speed),
                    'mean': np.mean(speed),
                    'std': np.std(speed)
                }
            }
            
            print(f"{scenario_name:15} | Steering: [{np.min(steering):.3f}, {np.max(steering):.3f}] "
                  f"(μ={np.mean(steering):.3f}) | Speed: [{np.min(speed):.3f}, {np.max(speed):.3f}] "
                  f"(μ={np.mean(speed):.3f})")
    
    # Test 2: Gradual input sweep to see response
    print("\n2. INPUT-OUTPUT RESPONSE ANALYSIS")
    print("-" * 35)
    
    # Create states with gradual changes
    base_state = np.ones(state_dim) * 3.0  # Baseline: 3m clearance everywhere
    
    # Test how front sensor affects speed
    front_sensors = [state_dim//2 - 5, state_dim//2, state_dim//2 + 5]  # Front-facing sensors
    front_values = np.linspace(0.1, 8.0, 50)  # Range of front distances
    
    front_responses = []
    
    with torch.no_grad():
        for front_dist in front_values:
            test_state = base_state.copy()
            for sensor in front_sensors:
                test_state[sensor] = front_dist
            
            state_tensor = torch.FloatTensor(test_state.reshape(1, -1))
            action = actor(state_tensor).numpy().flatten()
            front_responses.append((front_dist, action[0], action[1]))
    
    front_responses = np.array(front_responses)
    
    # Test how side sensors affect steering
    left_sensors = list(range(0, state_dim//4))  # Left sensors
    right_sensors = list(range(3*state_dim//4, state_dim))  # Right sensors
    
    side_responses = []
    side_values = np.linspace(0.1, 5.0, 30)
    
    with torch.no_grad():
        for side_dist in side_values:
            # Left side close, right side normal
            test_state = base_state.copy()
            for sensor in left_sensors:
                test_state[sensor] = side_dist
            
            state_tensor = torch.FloatTensor(test_state.reshape(1, -1))
            action = actor(state_tensor).numpy().flatten()
            side_responses.append(('left_close', side_dist, action[0], action[1]))
            
            # Right side close, left side normal
            test_state = base_state.copy()
            for sensor in right_sensors:
                test_state[sensor] = side_dist
            
            state_tensor = torch.FloatTensor(test_state.reshape(1, -1))
            action = actor(state_tensor).numpy().flatten()
            side_responses.append(('right_close', side_dist, action[0], action[1]))
    
    # Test 3: Symmetry test
    print("\n3. SYMMETRY ANALYSIS")
    print("-" * 20)
    
    symmetry_tests = []
    
    with torch.no_grad():
        for _ in range(100):
            # Random state
            state = np.random.uniform(0.5, 5.0, state_dim)
            mirrored_state = np.flip(state)
            
            state_tensor = torch.FloatTensor(state.reshape(1, -1))
            mirrored_tensor = torch.FloatTensor(mirrored_state.reshape(1, -1))
            
            action1 = actor(state_tensor).numpy().flatten()
            action2 = actor(mirrored_tensor).numpy().flatten()
            
            # For perfect symmetry: action1[0] ≈ -action2[0], action1[1] ≈ action2[1]
            steering_symmetry_error = action1[0] + action2[0]  # Should be ~0
            speed_symmetry_error = action1[1] - action2[1]     # Should be ~0
            
            symmetry_tests.append((steering_symmetry_error, speed_symmetry_error))
    
    symmetry_tests = np.array(symmetry_tests)
    
    print(f"Steering symmetry error: {np.mean(np.abs(symmetry_tests[:, 0])):.6f} ± {np.std(symmetry_tests[:, 0]):.6f}")
    print(f"Speed symmetry error:    {np.mean(np.abs(symmetry_tests[:, 1])):.6f} ± {np.std(symmetry_tests[:, 1]):.6f}")
    
    # Test 4: Analyze network internals
    print("\n4. NETWORK INTERNAL ANALYSIS")
    print("-" * 30)
    
    # Test final layer bias and weights
    final_layer = actor.l6
    print(f"Final layer weights range: [{final_layer.weight.min():.4f}, {final_layer.weight.max():.4f}]")
    print(f"Final layer bias: {final_layer.bias.data.numpy()}")
    
    # Test with extreme inputs
    extreme_tests = {
        'all_zeros': torch.zeros(1, state_dim),
        'all_max': torch.ones(1, state_dim) * 10.0,
        'alternating': torch.tensor([[10.0 if i % 2 == 0 else 0.1 for i in range(state_dim)]]),
    }
    
    print("\nExtreme input responses:")
    with torch.no_grad():
        for name, extreme_input in extreme_tests.items():
            action = actor(extreme_input).numpy().flatten()
            print(f"{name:12}: steering={action[0]:.4f}, speed={action[1]:.4f}")
    
    # Visualization
    create_analysis_plots(all_results, front_responses, side_responses, symmetry_tests)
    
    return all_results

def create_analysis_plots(all_results, front_responses, side_responses, symmetry_tests):
    """Create comprehensive visualization of actor network analysis"""
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Scenario comparison - steering
    ax1 = plt.subplot(3, 4, 1)
    scenario_names = list(all_results.keys())
    steering_means = [all_results[name]['steering_stats']['mean'] for name in scenario_names]
    steering_stds = [all_results[name]['steering_stats']['std'] for name in scenario_names]
    
    bars = plt.bar(range(len(scenario_names)), steering_means, yerr=steering_stds, 
                   capsize=5, alpha=0.7)
    plt.xticks(range(len(scenario_names)), scenario_names, rotation=45, ha='right')
    plt.ylabel('Mean Steering')
    plt.title('Steering Response by Scenario')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.grid(True, alpha=0.3)
    
    # 2. Scenario comparison - speed
    ax2 = plt.subplot(3, 4, 2)
    speed_means = [all_results[name]['speed_stats']['mean'] for name in scenario_names]
    speed_stds = [all_results[name]['speed_stats']['std'] for name in scenario_names]
    
    plt.bar(range(len(scenario_names)), speed_means, yerr=speed_stds, 
            capsize=5, alpha=0.7, color='green')
    plt.xticks(range(len(scenario_names)), scenario_names, rotation=45, ha='right')
    plt.ylabel('Mean Speed')
    plt.title('Speed Response by Scenario')
    plt.grid(True, alpha=0.3)
    
    # 3. Front distance vs speed response
    ax3 = plt.subplot(3, 4, 3)
    plt.plot(front_responses[:, 0], front_responses[:, 2], 'b-', linewidth=2)
    plt.xlabel('Front Distance (m)')
    plt.ylabel('Speed Action')
    plt.title('Speed Response to Front Distance')
    plt.grid(True, alpha=0.3)
    
    # 4. Front distance vs steering response
    ax4 = plt.subplot(3, 4, 4)
    plt.plot(front_responses[:, 0], front_responses[:, 1], 'r-', linewidth=2)
    plt.xlabel('Front Distance (m)')
    plt.ylabel('Steering Action')
    plt.title('Steering Response to Front Distance')
    plt.grid(True, alpha=0.3)
    
    # 5. Side distance responses
    ax5 = plt.subplot(3, 4, 5)
    side_data = np.array(side_responses)
    left_mask = side_data[:, 0] == 'left_close'
    right_mask = side_data[:, 0] == 'right_close'
    
    left_data = side_data[left_mask]
    right_data = side_data[right_mask]
    
    plt.plot(left_data[:, 1].astype(float), left_data[:, 2].astype(float), 
             'b-', label='Left obstacle', linewidth=2)
    plt.plot(right_data[:, 1].astype(float), right_data[:, 2].astype(float), 
             'r-', label='Right obstacle', linewidth=2)
    plt.xlabel('Side Distance (m)')
    plt.ylabel('Steering Action')
    plt.title('Steering Response to Side Obstacles')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Symmetry test results
    ax6 = plt.subplot(3, 4, 6)
    plt.scatter(symmetry_tests[:, 0], symmetry_tests[:, 1], alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.axvline(x=0, color='r', linestyle='--', alpha=0.5)
    plt.xlabel('Steering Symmetry Error')
    plt.ylabel('Speed Symmetry Error')
    plt.title('Symmetry Test Results')
    plt.grid(True, alpha=0.3)
    
    # 7. Action range heatmap
    ax7 = plt.subplot(3, 4, 7)
    
    # Create heatmap data
    scenario_data = []
    for name in scenario_names:
        steering_range = all_results[name]['steering_stats']['max'] - all_results[name]['steering_stats']['min']
        speed_range = all_results[name]['speed_stats']['max'] - all_results[name]['speed_stats']['min']
        scenario_data.append([steering_range, speed_range])
    
    scenario_data = np.array(scenario_data)
    
    sns.heatmap(scenario_data.T, annot=True, fmt='.3f', 
                xticklabels=scenario_names, yticklabels=['Steering Range', 'Speed Range'],
                cmap='viridis', ax=ax7)
    plt.title('Action Range by Scenario')
    
    # 8. Combined distribution
    ax8 = plt.subplot(3, 4, 8)
    
    # Combine all steering values
    all_steering = np.concatenate([all_results[name]['steering'] for name in scenario_names])
    all_speed = np.concatenate([all_results[name]['speed'] for name in scenario_names])
    
    plt.hist2d(all_steering, all_speed, bins=50, cmap='Blues')
    plt.xlabel('Steering Action')
    plt.ylabel('Speed Action')
    plt.title('Combined Action Distribution')
    plt.colorbar()
    
    # 9-12: Individual scenario distributions
    for i, scenario in enumerate(scenario_names[:4]):
        ax = plt.subplot(3, 4, 9 + i)
        plt.scatter(all_results[scenario]['steering'], all_results[scenario]['speed'], 
                   alpha=0.5, s=1)
        plt.xlabel('Steering')
        plt.ylabel('Speed')
        plt.title(f'{scenario}')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('actor_network_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\\nAnalysis plots saved as: actor_network_analysis.png")

def main():
    """Run the direct actor network analysis"""
    results = test_actor_network_directly()
    
    print("\\n" + "="*60)
    print("ACTOR NETWORK ANALYSIS SUMMARY")
    print("="*60)
    
    # Overall statistics
    all_steering = np.concatenate([results[name]['steering'] for name in results.keys()])
    all_speed = np.concatenate([results[name]['speed'] for name in results.keys()])
    
    print(f"Overall steering range: [{np.min(all_steering):.4f}, {np.max(all_steering):.4f}]")
    print(f"Overall speed range:    [{np.min(all_speed):.4f}, {np.max(all_speed):.4f}]")
    print(f"Steering utilization:   {(np.max(all_steering) - np.min(all_steering)) / 2.0:.1%}")
    print(f"Speed utilization:      {(np.max(all_speed) - np.min(all_speed)) / 0.9:.1%}")
    
    # Bias indicators
    mean_steering = np.mean(all_steering)
    mean_speed = np.mean(all_speed)
    
    print(f"\\nBias indicators:")
    print(f"  Steering bias: {mean_steering:.4f} ({'RIGHT' if mean_steering > 0.05 else 'LEFT' if mean_steering < -0.05 else 'NONE'})")
    print(f"  Speed bias:    {mean_speed:.4f} ({'HIGH' if mean_speed > 0.6 else 'LOW' if mean_speed < 0.5 else 'NORMAL'})")
    
    print("\\nAnalysis complete!")

if __name__ == "__main__":
    main()
