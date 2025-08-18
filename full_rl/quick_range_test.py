#!/usr/bin/env python3
"""
Quick TD3 Action Range Tester

A lightweight script to quickly analyze the action output ranges
of your TD3 agent without requiring a trained model.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator

from td3 import TD3
from config import Config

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

def quick_range_test(model_path=None, num_samples=5000):
    """Quick test of action ranges"""
    print("Quick TD3 Action Range Test")
    print("-" * 40)
    
    # Setup environment and model
    env = create_env()
    obs = env.reset()[0]
    state_dim = len(get_state(obs))
    action_dim = 2
    max_action = 1.0
    env.close()
    
    # Create agent
    agent = TD3(state_dim, action_dim, max_action)
    
    # Try to load trained model
    if model_path and os.path.exists(f"{model_path}_actor.pth"):
        agent.actor.load_state_dict(torch.load(f"{model_path}_actor.pth", map_location='cpu'))
        print(f"✅ Loaded trained model from {model_path}_actor.pth")
    else:
        print("⚠️  Using randomly initialized model (no trained model found)")
    
    print(f"Model specs: {state_dim} states → {action_dim} actions (max_action={max_action})")
    
    # Generate diverse test states
    print(f"Testing with {num_samples} diverse states...")
    
    test_states = []
    # Various scenarios
    test_states.append(np.random.uniform(0.1, 10.0, (num_samples//3, state_dim)))  # Random
    test_states.append(np.random.normal(3.0, 1.5, (num_samples//3, state_dim)))   # Normal
    test_states.append(np.random.uniform(0.1, 0.5, (num_samples//3, state_dim)))  # Close obstacles
    
    test_states = np.vstack(test_states)
    test_states = np.clip(test_states, 0.1, 10.0)  # Valid LiDAR range
    
    # Test actions
    actions = []
    agent.actor.eval()
    
    with torch.no_grad():
        for state in test_states:
            action = agent.select_action(state)
            actions.append(action)
    
    actions = np.array(actions)
    steering = actions[:, 0]
    speed = actions[:, 1]
    
    # Analyze results
    print("\nACTION RANGE ANALYSIS")
    print("=" * 50)
    
    print("STEERING:")
    print(f"  Range: [{np.min(steering):.4f}, {np.max(steering):.4f}]")
    print(f"  Expected: [-1.0000, 1.0000]")
    print(f"  Mean: {np.mean(steering):.4f}")
    print(f"  Std:  {np.std(steering):.4f}")
    
    steering_range_used = np.max(steering) - np.min(steering)
    steering_utilization = steering_range_used / 2.0  # Expected range is 2.0
    print(f"  Range utilization: {steering_utilization:.1%}")
    
    if abs(np.mean(steering)) > 0.1:
        bias_direction = "RIGHT" if np.mean(steering) > 0 else "LEFT"
        print(f"  ⚠️  Steering bias detected: {bias_direction} ({np.mean(steering):.4f})")
    else:
        print(f"  ✅ No significant steering bias")
    
    print("\\nSPEED:")
    print(f"  Range: [{np.min(speed):.4f}, {np.max(speed):.4f}]")
    print(f"  Expected: [0.1000, 1.0000]")
    print(f"  Mean: {np.mean(speed):.4f}")
    print(f"  Std:  {np.std(speed):.4f}")
    
    speed_range_used = np.max(speed) - np.min(speed)
    speed_utilization = speed_range_used / 0.9  # Expected range is 0.9
    print(f"  Range utilization: {speed_utilization:.1%}")
    
    expected_speed_center = 0.55
    if abs(np.mean(speed) - expected_speed_center) > 0.1:
        bias_direction = "HIGH" if np.mean(speed) > expected_speed_center else "LOW"
        print(f"  ⚠️  Speed bias detected: {bias_direction} ({np.mean(speed):.4f})")
    else:
        print(f"  ✅ No significant speed bias")
    
    # Quick visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Steering histogram
    ax1.hist(steering, bins=50, alpha=0.7, edgecolor='black')
    ax1.axvline(np.mean(steering), color='red', linestyle='--', label=f'Mean: {np.mean(steering):.3f}')
    ax1.axvline(0, color='green', linestyle='-', alpha=0.5, label='Center')
    ax1.set_xlabel('Steering Action')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Steering Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Speed histogram
    ax2.hist(speed, bins=50, alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(speed), color='red', linestyle='--', label=f'Mean: {np.mean(speed):.3f}')
    ax2.set_xlabel('Speed Action')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Speed Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Scatter plot
    ax3.scatter(steering, speed, alpha=0.5, s=1)
    ax3.set_xlabel('Steering')
    ax3.set_ylabel('Speed')
    ax3.set_title('Steering vs Speed')
    ax3.grid(True, alpha=0.3)
    
    # Range utilization
    utilizations = [steering_utilization, speed_utilization]
    colors = ['red' if u < 0.8 else 'orange' if u < 0.9 else 'green' for u in utilizations]
    bars = ax4.bar(['Steering', 'Speed'], utilizations, color=colors, alpha=0.7)
    ax4.set_ylabel('Range Utilization')
    ax4.set_title('Action Range Coverage')
    ax4.set_ylim(0, 1.1)
    
    for bar, util in zip(bars, utilizations):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{util:.1%}', ha='center', va='bottom', fontweight='bold')
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_action_range_test.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\\nSUMMARY")
    print("=" * 20)
    
    issues = []
    if abs(np.mean(steering)) > 0.1:
        issues.append("Steering bias detected")
    if abs(np.mean(speed) - expected_speed_center) > 0.1:
        issues.append("Speed bias detected")
    if steering_utilization < 0.8:
        issues.append("Poor steering range coverage")
    if speed_utilization < 0.8:
        issues.append("Poor speed range coverage")
    
    if issues:
        print("⚠️  Issues found:")
        for issue in issues:
            print(f"   • {issue}")
    else:
        print("✅ Action ranges look good!")
    
    print(f"\\nPlot saved as: quick_action_range_test.png")
    
    return {
        'steering': {'min': np.min(steering), 'max': np.max(steering), 
                    'mean': np.mean(steering), 'std': np.std(steering),
                    'utilization': steering_utilization},
        'speed': {'min': np.min(speed), 'max': np.max(speed), 
                 'mean': np.mean(speed), 'std': np.std(speed),
                 'utilization': speed_utilization}
    }

if __name__ == "__main__":
    # Test with your model - change this path if you have a trained model
    model_path = "td3_model"  # Will use random model if not found
    
    results = quick_range_test(model_path, num_samples=5000)
    
    print("\\nTest complete! Use test_bias.py for comprehensive bias analysis.")
