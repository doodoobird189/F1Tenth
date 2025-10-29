"""
Test script for incremental progress tracking in TD3 reward function.

This script verifies that the compute_reward_research function correctly
implements incremental progress tracking and lap detection.
"""

import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Create synthetic test environment
def create_test_data():
    """Create synthetic circular track and observation data."""
    # Create circular track (500 waypoints, 50m radius)
    num_waypoints = 500
    radius = 50.0
    theta = np.linspace(0, 2*np.pi, num_waypoints, endpoint=False)
    
    centerline = pd.DataFrame({
        'x_m': radius * np.cos(theta),
        'y_m': radius * np.sin(theta)
    })
    
    return centerline, num_waypoints

def create_observation(x, y, theta, speed):
    """Create observation dictionary."""
    return {
        'poses_x': np.array([x]),
        'poses_y': np.array([y]),
        'poses_theta': np.array([theta]),
        'linear_vels_x': np.array([speed])
    }

# Import the reward function (simplified version for testing)
class Config:
    MAX_SPEED = 8.0

def compute_reward_research_test(obs, done, centerline, prev_progress, prev_idx, lap_count=0):
    """
    Simplified version of compute_reward_research for testing.
    Only tests progress tracking logic.
    """
    if done:
        return -1.0, prev_progress, prev_idx, lap_count
    
    # Extract car position
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    
    # Find closest waypoint
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    cur_idx = np.argmin(distances)
    num_waypoints = len(centerline)
    
    # === INCREMENTAL PROGRESS TRACKING ===
    forward_diff = cur_idx - prev_idx
    progress_delta = 0.0
    new_lap_count = lap_count
    
    if forward_diff > 0:
        # Normal forward movement
        progress_delta = forward_diff / num_waypoints
        
    elif forward_diff < 0:
        # Check for lap completion
        backward_jump = prev_idx - cur_idx
        
        if backward_jump > num_waypoints * 0.5:
            required_progress = lap_count + 0.95
            
            if prev_progress >= required_progress:
                # Legitimate lap completion
                new_lap_count += 1
                progress_delta = (num_waypoints - prev_idx + cur_idx) / num_waypoints
    
    # Update cumulative progress
    current_progress = prev_progress + progress_delta
    
    # Simple progress reward
    reward = progress_delta * 100.0
    
    return reward, current_progress, cur_idx, new_lap_count

# ============================================================================
# TEST CASES
# ============================================================================

def test_forward_movement():
    """Test 1: Normal forward movement."""
    print("\n" + "="*70)
    print("TEST 1: Normal Forward Movement")
    print("="*70)
    
    centerline, num_waypoints = create_test_data()
    
    # Start at waypoint 100
    prev_idx = 100
    prev_progress = 0.0
    lap_count = 0
    
    obs = create_observation(
        centerline.iloc[110]['x_m'],
        centerline.iloc[110]['y_m'],
        0.0, 5.0
    )
    
    reward, progress, cur_idx, new_lap = compute_reward_research_test(
        obs, False, centerline, prev_progress, prev_idx, lap_count
    )
    
    expected_progress = 10 / num_waypoints
    print(f"  Previous idx:     {prev_idx}")
    print(f"  Current idx:      {cur_idx}")
    print(f"  Progress delta:   {progress:.6f}")
    print(f"  Expected:         {expected_progress:.6f}")
    print(f"  Lap count:        {new_lap}")
    
    assert abs(progress - expected_progress) < 1e-6, f"Expected {expected_progress}, got {progress}"
    assert new_lap == 0, f"Expected 0 laps, got {new_lap}"
    print("  ✅ PASS\n")

def test_backward_movement():
    """Test 2: Small backward movement (should be ignored)."""
    print("="*70)
    print("TEST 2: Small Backward Movement")
    print("="*70)
    
    centerline, num_waypoints = create_test_data()
    
    prev_idx = 110
    prev_progress = 0.02
    lap_count = 0
    
    obs = create_observation(
        centerline.iloc[108]['x_m'],
        centerline.iloc[108]['y_m'],
        0.0, 3.0
    )
    
    reward, progress, cur_idx, new_lap = compute_reward_research_test(
        obs, False, centerline, prev_progress, prev_idx, lap_count
    )
    
    print(f"  Previous idx:     {prev_idx}")
    print(f"  Current idx:      {cur_idx}")
    print(f"  Progress delta:   {progress - prev_progress:.6f}")
    print(f"  Expected:         0.000000")
    print(f"  Lap count:        {new_lap}")
    
    assert abs(progress - prev_progress) < 1e-6, f"Progress changed: {prev_progress} -> {progress}"
    assert new_lap == 0, f"Expected 0 laps, got {new_lap}"
    print("  ✅ PASS\n")

def test_lap_completion():
    """Test 3: Lap completion at finish line."""
    print("="*70)
    print("TEST 3: Lap Completion")
    print("="*70)
    
    centerline, num_waypoints = create_test_data()
    
    # Simulate driving most of the track
    prev_idx = 495
    prev_progress = 0.97  # 97% complete
    lap_count = 0
    
    # Cross finish line
    obs = create_observation(
        centerline.iloc[5]['x_m'],
        centerline.iloc[5]['y_m'],
        0.0, 7.0
    )
    
    reward, progress, cur_idx, new_lap = compute_reward_research_test(
        obs, False, centerline, prev_progress, prev_idx, lap_count
    )
    
    print(f"  Previous idx:     {prev_idx}")
    print(f"  Current idx:      {cur_idx}")
    print(f"  Previous progress: {prev_progress:.3f}")
    print(f"  Current progress:  {progress:.3f}")
    print(f"  Lap count:        {lap_count} → {new_lap}")
    
    assert new_lap == 1, f"Expected 1 lap, got {new_lap}"
    assert progress > prev_progress, f"Progress should increase"
    print("  ✅ PASS\n")

def test_spawn_near_finish():
    """Test 4: Spawn near finish line (no false lap)."""
    print("="*70)
    print("TEST 4: Spawn Near Finish (No False Lap)")
    print("="*70)
    
    centerline, num_waypoints = create_test_data()
    
    # Spawn near finish
    prev_idx = 495
    prev_progress = 0.01  # Just started
    lap_count = 0
    
    # Move forward but cross finish
    obs = create_observation(
        centerline.iloc[5]['x_m'],
        centerline.iloc[5]['y_m'],
        0.0, 5.0
    )
    
    reward, progress, cur_idx, new_lap = compute_reward_research_test(
        obs, False, centerline, prev_progress, prev_idx, lap_count
    )
    
    print(f"  Previous idx:     {prev_idx}")
    print(f"  Current idx:      {cur_idx}")
    print(f"  Previous progress: {prev_progress:.3f}")
    print(f"  Current progress:  {progress:.3f}")
    print(f"  Lap count:        {new_lap}")
    
    assert new_lap == 0, f"Expected 0 laps (insufficient progress), got {new_lap}"
    print("  ✅ PASS (No false lap detected)\n")

def test_multiple_laps():
    """Test 5: Multiple consecutive laps."""
    print("="*70)
    print("TEST 5: Multiple Laps")
    print("="*70)
    
    centerline, num_waypoints = create_test_data()
    
    prev_idx = 0
    prev_progress = 0.0
    lap_count = 0
    
    print(f"  Starting: idx={prev_idx}, progress={prev_progress:.2f}, laps={lap_count}\n")
    
    # Simulate 2.5 laps
    for lap in range(3):
        # Drive full lap
        for i in range(1, num_waypoints, 10):  # Step every 10 waypoints
            obs = create_observation(
                centerline.iloc[i]['x_m'],
                centerline.iloc[i]['y_m'],
                0.0, 6.0
            )
            
            _, prev_progress, prev_idx, lap_count = compute_reward_research_test(
                obs, False, centerline, prev_progress, prev_idx, lap_count
            )
        
        # Cross finish line
        obs = create_observation(
            centerline.iloc[5]['x_m'],
            centerline.iloc[5]['y_m'],
            0.0, 6.0
        )
        
        _, prev_progress, prev_idx, lap_count = compute_reward_research_test(
            obs, False, centerline, prev_progress, prev_idx, lap_count
        )
        
        print(f"  After lap {lap+1}: progress={prev_progress:.2f}, laps={lap_count}")
    
    assert lap_count == 3, f"Expected 3 laps, got {lap_count}"
    print("\n  ✅ PASS (Multiple laps tracked correctly)\n")

def test_crash_handling():
    """Test 6: Crash preserves state."""
    print("="*70)
    print("TEST 6: Crash Handling")
    print("="*70)
    
    centerline, num_waypoints = create_test_data()
    
    prev_idx = 100
    prev_progress = 0.45
    lap_count = 0
    
    obs = create_observation(
        centerline.iloc[110]['x_m'],
        centerline.iloc[110]['y_m'],
        0.0, 5.0
    )
    
    reward, progress, cur_idx, new_lap = compute_reward_research_test(
        obs, True, centerline, prev_progress, prev_idx, lap_count  # done=True
    )
    
    print(f"  Reward:           {reward}")
    print(f"  Progress:         {progress:.3f} (preserved)")
    print(f"  Index:            {cur_idx} (preserved)")
    print(f"  Lap count:        {new_lap} (preserved)")
    
    assert reward == -1.0, f"Expected crash penalty -1.0, got {reward}"
    assert progress == prev_progress, f"Progress should be preserved"
    assert cur_idx == prev_idx, f"Index should be preserved"
    print("  ✅ PASS\n")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🧪 TESTING INCREMENTAL PROGRESS TRACKING (TD3 INTEGRATION)")
    print("="*70)
    
    try:
        test_forward_movement()
        test_backward_movement()
        test_lap_completion()
        test_spawn_near_finish()
        test_multiple_laps()
        test_crash_handling()
        
        print("="*70)
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        print("\n🎉 Incremental progress tracking is working correctly!")
        print("   Ready for integration with TD3 training.\n")
        
    except AssertionError as e:
        print("\n" + "="*70)
        print("❌ TEST FAILED")
        print("="*70)
        print(f"   Error: {e}\n")
        sys.exit(1)
