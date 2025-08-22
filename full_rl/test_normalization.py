#!/usr/bin/env python3
"""
Test script to verify get_state normalization is working correctly
Run with: python3 test_normalization.py
"""

import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os
import matplotlib.pyplot as plt

# Import your get_state function
import sys
sys.path.append('.')
from main import get_state, create_env

def test_normalization(num_samples=1000):
    """Test that get_state normalization works correctly"""
    print("🔍 Testing get_state normalization...")
    
    # Create environment
    env = create_env()
    
    # Reset with initial bearing
    INITIAL_BEARING = -0.652
    obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
    
    # Collect state data
    all_states = []
    lidar_values = []
    vx_values = []
    vy_values = []
    yaw_rate_values = []
    steering_angle_values = []
    
    print(f"📊 Collecting {num_samples} state samples...")
    
    last_action = None  # Track last action for get_state
    
    for i in range(num_samples):
        # Take random actions to explore different states
        steering = np.random.uniform(-0.8, 0.8)
        speed = np.random.uniform(1.0, 6.0)
        action = np.array([[steering, speed]])
        
        obs, _, terminated, truncated, _ = env.step(action)
        
        # Reset if crashed
        if terminated or truncated:
            obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
            last_action = None  # Reset last action after crash
        else:
            last_action = np.array([steering, speed])  # Update last action
        
        # Get normalized state (with last action for steering normalization)
        state = get_state(obs, last_action)
        all_states.append(state)
        
        # Extract individual components for analysis
        # State structure: [lidar_scan (1080), vx, vy, yaw_rate, steering_angle]
        lidar_scan = state[:-4]  # All but last 4 values
        vx = state[-4]
        vy = state[-3] 
        yaw_rate = state[-2]
        steering_angle = state[-1]
        
        lidar_values.extend(lidar_scan)
        vx_values.append(vx)
        vy_values.append(vy)
        yaw_rate_values.append(yaw_rate)
        steering_angle_values.append(steering_angle)
        
        # Progress indicator
        if (i + 1) % 200 == 0:
            print(f"  Progress: {i+1}/{num_samples}")
    
    env.close()
    
    # Convert to numpy arrays
    all_states = np.array(all_states)
    lidar_values = np.array(lidar_values)
    vx_values = np.array(vx_values)
    vy_values = np.array(vy_values)
    yaw_rate_values = np.array(yaw_rate_values)
    steering_angle_values = np.array(steering_angle_values)
    
    # Analysis
    print(f"\n📋 Normalization Analysis Results:")
    print(f"  Total state samples: {len(all_states):,}")
    print(f"  State vector length: {all_states.shape[1]}")
    print(f"  Expected length: 1084 (1080 LiDAR + 4 dynamics)")
    
    print(f"\n📏 Component Range Analysis:")
    
    # LiDAR analysis (should be [0, 1])
    print(f"  🎯 LiDAR scan ({len(lidar_values):,} values):")
    print(f"    Min: {np.min(lidar_values):.6f} (should be ≥ 0.0)")
    print(f"    Max: {np.max(lidar_values):.6f} (should be ≤ 1.0)")
    print(f"    Mean: {np.mean(lidar_values):.3f}")
    print(f"    ✅ In range [0,1]: {np.all((lidar_values >= 0) & (lidar_values <= 1))}")
    
    # Velocity vx analysis (should be [-1, 1], normalized by 6.0 m/s)
    print(f"  🏎️  Forward velocity vx:")
    print(f"    Min: {np.min(vx_values):.6f} (should be ≥ -1.0)")
    print(f"    Max: {np.max(vx_values):.6f} (should be ≤ 1.0)")
    print(f"    Mean: {np.mean(vx_values):.3f}")
    print(f"    ✅ In range [-1,1]: {np.all((vx_values >= -1) & (vx_values <= 1))}")
    
    # Velocity vy analysis (should be [-1, 1], normalized by 3.0 m/s)
    print(f"  ↔️  Lateral velocity vy:")
    print(f"    Min: {np.min(vy_values):.6f} (should be ≥ -1.0)")
    print(f"    Max: {np.max(vy_values):.6f} (should be ≤ 1.0)")
    print(f"    Mean: {np.mean(vy_values):.3f}")
    print(f"    ✅ In range [-1,1]: {np.all((vy_values >= -1) & (vy_values <= 1))}")
    
    # Yaw rate analysis (should be [-1, 1], normalized by 4.0 rad/s)
    print(f"  🔄 Yaw rate:")
    print(f"    Min: {np.min(yaw_rate_values):.6f} (should be ≥ -1.0)")
    print(f"    Max: {np.max(yaw_rate_values):.6f} (should be ≤ 1.0)")
    print(f"    Mean: {np.mean(yaw_rate_values):.3f}")
    print(f"    ✅ In range [-1,1]: {np.all((yaw_rate_values >= -1) & (yaw_rate_values <= 1))}")
    
    # Steering angle analysis (should be [-1, 1], normalized by π)
    print(f"  🎯 Steering angle:")
    print(f"    Min: {np.min(steering_angle_values):.6f} (should be ≥ -1.0)")
    print(f"    Max: {np.max(steering_angle_values):.6f} (should be ≤ 1.0)")
    print(f"    Mean: {np.mean(steering_angle_values):.3f}")
    print(f"    ✅ In range [-1,1]: {np.all((steering_angle_values >= -1) & (steering_angle_values <= 1))}")
    
    # Overall validation
    print(f"\n🔍 Overall Validation:")
    
    # Check for any NaN or inf values
    has_nan = np.any(np.isnan(all_states))
    has_inf = np.any(np.isinf(all_states))
    print(f"  ❌ Contains NaN: {has_nan}")
    print(f"  ❌ Contains Inf: {has_inf}")
    
    # Check all values are in expected ranges
    lidar_ok = np.all((lidar_values >= -0.01) & (lidar_values <= 1.01))  # Small tolerance
    dynamics_ok = np.all((vx_values >= -1.01) & (vx_values <= 1.01) &
                        (vy_values >= -1.01) & (vy_values <= 1.01) &
                        (yaw_rate_values >= -1.01) & (yaw_rate_values <= 1.01) &
                        (steering_angle_values >= -1.01) & (steering_angle_values <= 1.01))
    
    print(f"  ✅ LiDAR properly normalized: {lidar_ok}")
    print(f"  ✅ Dynamics properly normalized: {dynamics_ok}")
    
    if lidar_ok and dynamics_ok and not has_nan and not has_inf:
        print(f"\n🎉 SUCCESS: All normalization is working correctly!")
    else:
        print(f"\n⚠️  WARNING: Some normalization issues detected!")
    
    # Optional: Create histograms
    try:
        print(f"\n📊 Creating normalization histograms...")
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # LiDAR histogram
        axes[0,0].hist(lidar_values, bins=50, alpha=0.7, color='blue')
        axes[0,0].set_title('LiDAR Values [0,1]')
        axes[0,0].axvline(0, color='red', linestyle='--', alpha=0.5)
        axes[0,0].axvline(1, color='red', linestyle='--', alpha=0.5)
        
        # Velocity histograms
        axes[0,1].hist(vx_values, bins=50, alpha=0.7, color='green')
        axes[0,1].set_title('Forward Velocity [-1,1]')
        axes[0,1].axvline(-1, color='red', linestyle='--', alpha=0.5)
        axes[0,1].axvline(1, color='red', linestyle='--', alpha=0.5)
        
        axes[0,2].hist(vy_values, bins=50, alpha=0.7, color='orange')
        axes[0,2].set_title('Lateral Velocity [-1,1]')
        axes[0,2].axvline(-1, color='red', linestyle='--', alpha=0.5)
        axes[0,2].axvline(1, color='red', linestyle='--', alpha=0.5)
        
        # Yaw rate and steering angle
        axes[1,0].hist(yaw_rate_values, bins=50, alpha=0.7, color='purple')
        axes[1,0].set_title('Yaw Rate [-1,1]')
        axes[1,0].axvline(-1, color='red', linestyle='--', alpha=0.5)
        axes[1,0].axvline(1, color='red', linestyle='--', alpha=0.5)
        
        axes[1,1].hist(steering_angle_values, bins=50, alpha=0.7, color='red')
        axes[1,1].set_title('Steering Angle [-1,1]')
        axes[1,1].axvline(-1, color='red', linestyle='--', alpha=0.5)
        axes[1,1].axvline(1, color='red', linestyle='--', alpha=0.5)
        
        # Overall state distribution
        axes[1,2].hist(all_states.flatten(), bins=100, alpha=0.7, color='gray')
        axes[1,2].set_title('All State Values')
        axes[1,2].axvline(-1, color='red', linestyle='--', alpha=0.5)
        axes[1,2].axvline(0, color='blue', linestyle='--', alpha=0.5)
        axes[1,2].axvline(1, color='red', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig('normalization_test.png', dpi=150, bbox_inches='tight')
        print(f"  📊 Histograms saved as 'normalization_test.png'")
        
    except Exception as e:
        print(f"  ⚠️  Could not create histograms: {e}")

if __name__ == "__main__":
    test_normalization()
