#!/usr/bin/env python3
"""
Test script to find the actual yaw rate range for proper normalization
"""

import numpy as np
import sys
sys.path.append('.')
from main import create_env

def test_yaw_rate_range(num_samples=2000):
    """Test actual yaw rate range in F1TENTH environment"""
    
    env = create_env()
    INITIAL_BEARING = -0.652
    obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
    
    yaw_rates = []
    
    print(f"📊 Collecting {num_samples} yaw rate samples...")
    
    for i in range(num_samples):
        # Test extreme steering to find max yaw rates
        steering = np.random.choice([-0.8, -0.4, 0.0, 0.4, 0.8])  # Include extreme values
        speed = np.random.uniform(1.0, 6.0)
        action = np.array([[steering, speed]])
        
        obs, _, terminated, truncated, _ = env.step(action)
        
        # Reset if crashed
        if terminated or truncated:
            obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
        
        yaw_rate = obs.get('ang_vels_z', [0.0])[0]
        yaw_rates.append(yaw_rate)
        
        if (i + 1) % 500 == 0:
            print(f"  Progress: {i+1}/{num_samples}")
    
    env.close()
    
    yaw_rates = np.array(yaw_rates)
    
    print(f"\n📏 Yaw Rate Analysis:")
    print(f"  Min: {np.min(yaw_rates):.6f} rad/s")
    print(f"  Max: {np.max(yaw_rates):.6f} rad/s")
    print(f"  Mean: {np.mean(yaw_rates):.6f} rad/s")
    print(f"  Std: {np.std(yaw_rates):.6f} rad/s")
    print(f"  95th percentile: {np.percentile(yaw_rates, 95):.6f} rad/s")
    print(f"  5th percentile: {np.percentile(yaw_rates, 5):.6f} rad/s")
    
    # Suggest normalization factor
    max_magnitude = max(abs(np.min(yaw_rates)), abs(np.max(yaw_rates)))
    suggested_factor = max_magnitude * 1.1  # Add 10% margin
    
    print(f"\n💡 Suggested normalization factor: {suggested_factor:.2f} rad/s")
    print(f"  This would normalize [-{max_magnitude:.2f}, {max_magnitude:.2f}] to [-1, 1]")

if __name__ == "__main__":
    test_yaw_rate_range()
