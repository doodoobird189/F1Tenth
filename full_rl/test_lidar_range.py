#!/usr/bin/env python3
"""
Quick LiDAR range tester for F1TENTH environment
Run with: python3 test_lidar_range.py
"""

import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os

def create_env():
    """Create F1TENTH environment"""
    map_path = os.path.join(os.path.dirname(__file__), 'f1tenth_gym/gym/f110_gym/envs/maps/Austin/Austin_map')
    
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=None
    )
    return env

def test_lidar_range(num_samples=500):
    """Test actual LiDAR min/max range values"""
    print("🔍 Testing F1TENTH LiDAR Range...")
    
    # Create environment
    env = create_env()
    
    # Reset with initial bearing
    INITIAL_BEARING = -0.652
    obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
    
    all_ranges = []
    
    print(f"📊 Collecting {num_samples} samples...")
    
    for i in range(num_samples):
        # Take random actions to explore environment
        steering = np.random.uniform(-0.8, 0.8)
        speed = np.random.uniform(1.0, 4.0)
        action = np.array([[steering, speed]])
        
        obs, _, terminated, truncated, _ = env.step(action)
        
        # Reset if crashed
        if terminated or truncated:
            obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
        
        # Collect LiDAR data
        scan = np.array(obs['scans'][0])
        all_ranges.extend(scan)
        
        # Progress indicator
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{num_samples}")
    
    env.close()
    
    # Analyze data
    all_ranges = np.array(all_ranges)
    
    # Filter out inf/nan values
    finite_mask = np.isfinite(all_ranges)
    valid_ranges = all_ranges[finite_mask]
    
    # Results
    print(f"\n📋 LiDAR Range Analysis Results:")
    print(f"  Total samples collected: {len(all_ranges):,}")
    print(f"  Valid (finite) samples: {len(valid_ranges):,}")
    print(f"  Invalid (inf/nan) samples: {len(all_ranges) - len(valid_ranges):,}")
    print(f"\n📏 Range Statistics:")
    print(f"  Minimum range: {np.min(valid_ranges):.6f} m")
    print(f"  Maximum range: {np.max(valid_ranges):.6f} m")
    print(f"  Mean range: {np.mean(valid_ranges):.3f} m")
    print(f"  Standard deviation: {np.std(valid_ranges):.3f} m")
    print(f"  5th percentile: {np.percentile(valid_ranges, 5):.6f} m")
    print(f"  95th percentile: {np.percentile(valid_ranges, 95):.6f} m")
    
    print(f"\n🔧 Recommended constants for your code:")
    print(f"  MIN_LIDAR_RANGE = {np.min(valid_ranges):.6f}")
    print(f"  MAX_LIDAR_RANGE = {np.max(valid_ranges):.6f}")
    
    # Check if your current values are correct
    current_min = 0.05
    current_max = 30.0
    
    print(f"\n✅ Current vs Actual:")
    print(f"  Your current MIN_LIDAR_RANGE: {current_min}")
    print(f"  Actual minimum: {np.min(valid_ranges):.6f}")
    print(f"  Difference: {abs(current_min - np.min(valid_ranges)):.6f}")
    
    print(f"  Your current MAX_LIDAR_RANGE: {current_max}")
    print(f"  Actual maximum: {np.max(valid_ranges):.6f}")
    print(f"  Difference: {abs(current_max - np.max(valid_ranges)):.6f}")
    
    if abs(current_min - np.min(valid_ranges)) < 0.01 and abs(current_max - np.max(valid_ranges)) < 1.0:
        print("  ✅ Your current values are close to actual!")
    else:
        print("  ⚠️  Your current values differ significantly from actual!")

if __name__ == "__main__":
    test_lidar_range()
