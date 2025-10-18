#!/usr/bin/env python3

"""Test the minimal reward function to ensure proper implementation"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'td3'))

import numpy as np
from td3.main import compute_reward_minimal, load_centerline

def test_minimal_reward():
    """Test the minimal reward function with various scenarios"""
    print("Testing minimal reward function...")
    
    # Load centerline for testing
    centerline = load_centerline('ims')
    print(f"Loaded centerline with {len(centerline)} points")
    
    # Test scenario 1: Normal progress
    print("\n=== Test 1: Normal Progress ===")
    mock_obs = {'poses_x': [5.0], 'poses_y': [2.0], 'lap_counts': [0]}
    prev_progress = 0.3
    lap_completed = False
    start_idx = 0
    prev_x, prev_y = 4.8, 1.9
    cumulative_distance = 120.0
    
    reward, progress, cum_dist, car_x, car_y = compute_reward_minimal(
        mock_obs, False, centerline, prev_progress, lap_completed, 
        start_idx, prev_x, prev_y, cumulative_distance
    )
    
    print(f"Reward: {reward:.3f}")
    print(f"Progress: {progress:.3f} (previous: {prev_progress:.3f})")
    print(f"Cumulative distance: {cum_dist:.1f}")
    print(f"Car position: ({car_x:.2f}, {car_y:.2f})")
    
    # Test scenario 2: Collision/Done
    print("\n=== Test 2: Collision/Done ===")
    reward_collision, _, _, _, _ = compute_reward_minimal(
        mock_obs, True, centerline, prev_progress, False, 
        start_idx, prev_x, prev_y, cumulative_distance
    )
    
    print(f"Collision reward: {reward_collision:.3f}")
    
    # Test scenario 3: Lap completion
    print("\n=== Test 3: Lap Completion ===")
    reward_lap, _, _, _, _ = compute_reward_minimal(
        mock_obs, False, centerline, prev_progress, True, 
        start_idx, prev_x, prev_y, cumulative_distance
    )
    
    print(f"Lap completion reward: {reward_lap:.3f}")
    
    # Test scenario 4: Backward progress (should be minimal negative)
    print("\n=== Test 4: Backward Progress ===")
    mock_obs_back = {'poses_x': [4.5], 'poses_y': [1.8], 'lap_counts': [0]}
    
    reward_back, progress_back, _, _, _ = compute_reward_minimal(
        mock_obs_back, False, centerline, prev_progress, False, 
        start_idx, prev_x, prev_y, cumulative_distance
    )
    
    print(f"Backward progress reward: {reward_back:.3f}")
    print(f"Progress change: {progress_back - prev_progress:.3f}")
    
    print("\n=== Minimal Reward Function Test Complete ===")
    print("Expected behavior:")
    print("- Normal progress: Small positive reward (~0.5-2.0)")
    print("- Collision: Large negative reward (-5.0)")
    print("- Lap completion: Large positive reward (8.0)")
    print("- Backward progress: Small negative reward (~-0.1 to -0.5)")

if __name__ == "__main__":
    test_minimal_reward()
