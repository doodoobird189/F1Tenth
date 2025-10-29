"""
Comprehensive Test Suite for Progress Tracking and Lap Detection Logic
========================================================================

Tests the progress calculation, lap completion, and wrap-around behavior
across full range of speeds, spawn positions, and edge cases.

Author: Progress Tracking Validation Suite
Date: October 29, 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Track configuration
TRACK_NAME = "BrandsHatch"
NUM_WAYPOINTS = 781
AVG_WAYPOINT_SPACING = 0.456  # meters
TIMESTEP = 0.01  # seconds
MAX_DELTA_PER_STEP = 10
LAP_COMPLETION_THRESHOLD = 0.95

# Test parameters
SPEEDS_TO_TEST = [1, 2, 3, 4, 5, 6, 7, 8]  # m/s
SPAWN_POSITIONS = [0, 195, 390, 585, 730]  # start, 25%, 50%, 75%, near-finish
STEPS_PER_TEST = 5000

print("=" * 80)
print("🧪 PROGRESS TRACKING VALIDATION SUITE")
print("=" * 80)
print(f"\nTrack: {TRACK_NAME}")
print(f"Waypoints: {NUM_WAYPOINTS}")
print(f"Avg Spacing: {AVG_WAYPOINT_SPACING:.3f} m")
print(f"Timestep: {TIMESTEP} s")
print(f"MAX_DELTA_PER_STEP: {MAX_DELTA_PER_STEP}")
print(f"Lap Threshold: {LAP_COMPLETION_THRESHOLD * 100}%")
print()

# ============================================================================
# PROGRESS TRACKING LOGIC (COPY FROM MAIN.PY)
# ============================================================================

def compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, num_waypoints):
    """
    Core progress tracking logic - identical to main.py implementation
    
    Returns:
        progress_delta: raw waypoint count
        progress_delta_normalized: fraction of lap
        current_progress: cumulative progress (lap_count + lap_fraction)
        new_lap_count: updated lap count
    """
    MAX_DELTA_PER_STEP = 10
    
    forward_diff = cur_idx - prev_idx
    progress_delta = 0.0
    progress_delta_normalized = 0.0
    new_lap_count = lap_count
    
    if forward_diff >= 0:
        # ✅ Case 1: Normal forward movement
        forward_diff_clamped = min(forward_diff, MAX_DELTA_PER_STEP)
        progress_delta = forward_diff_clamped
        progress_delta_normalized = forward_diff_clamped / num_waypoints
        
    else:
        # ⚠️ Case 2: Negative jump - check if lap completion or backward motion
        backward_jump = abs(forward_diff)
        
        if backward_jump > num_waypoints * 0.5:
            # 🔄 Large backward jump detected - potential finish line crossing
            
            # Check legitimate lap completion
            lap_progress = prev_progress - lap_count
            if lap_progress >= LAP_COMPLETION_THRESHOLD:
                # ✅ Legitimate lap completion!
                new_lap_count += 1
                # Now calculate wrap-around progress
                waypoints_crossed = num_waypoints - prev_idx + cur_idx
                waypoints_crossed = min(waypoints_crossed, MAX_DELTA_PER_STEP)
                progress_delta = waypoints_crossed
                progress_delta_normalized = waypoints_crossed / num_waypoints
    
    # Update cumulative progress with wrapping
    current_progress = lap_count + np.clip((prev_progress - lap_count) + progress_delta_normalized, 0.0, 1.0)
    
    return progress_delta, progress_delta_normalized, current_progress, new_lap_count


# ============================================================================
# TEST 1: PROGRESS PER STEP AT VARIOUS SPEEDS
# ============================================================================

def test_progress_per_step_vs_speed():
    """Test that progress per step matches physical expectations at different speeds"""
    print("\n" + "=" * 80)
    print("TEST 1: Progress Per Step vs Speed")
    print("=" * 80)
    
    results = []
    
    for speed in SPEEDS_TO_TEST:
        # Calculate expected waypoints per step
        distance_per_step = speed * TIMESTEP
        expected_waypoints_per_step = distance_per_step / AVG_WAYPOINT_SPACING
        expected_progress_per_step = expected_waypoints_per_step / NUM_WAYPOINTS
        
        # Simulate 100 steps of constant forward motion
        prev_idx = 100  # Start at waypoint 100
        prev_progress = 0.0
        lap_count = 0
        
        total_progress = 0.0
        
        for step in range(100):
            # Simulate forward movement
            waypoints_moved = int(expected_waypoints_per_step)
            if np.random.random() < (expected_waypoints_per_step - waypoints_moved):
                waypoints_moved += 1  # Probabilistic rounding
            
            cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
            
            progress_delta, progress_delta_norm, current_progress, new_lap_count = \
                compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
            
            total_progress += progress_delta_norm
            
            prev_idx = cur_idx
            prev_progress = current_progress
            lap_count = new_lap_count
        
        avg_progress_per_step = total_progress / 100
        error_pct = abs(avg_progress_per_step - expected_progress_per_step) / expected_progress_per_step * 100
        
        results.append({
            'Speed (m/s)': speed,
            'Expected Waypoints/Step': f"{expected_waypoints_per_step:.3f}",
            'Expected Progress/Step': f"{expected_progress_per_step:.5f}",
            'Actual Progress/Step': f"{avg_progress_per_step:.5f}",
            'Error (%)': f"{error_pct:.2f}%",
            'Status': '✅ PASS' if error_pct < 5 else '❌ FAIL'
        })
    
    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    
    # Check for failures
    failures = [r for r in results if '❌' in r['Status']]
    if failures:
        print(f"\n⚠️  {len(failures)} test(s) FAILED!")
        return False
    else:
        print(f"\n✅ All {len(results)} speed tests PASSED!")
        return True


# ============================================================================
# TEST 2: LAP COMPLETION AT VARIOUS SPAWN POSITIONS
# ============================================================================

def test_lap_completion_from_various_spawns():
    """Test that lap completion works correctly from different spawn positions"""
    print("\n" + "=" * 80)
    print("TEST 2: Lap Completion from Various Spawn Positions")
    print("=" * 80)
    
    results = []
    speed = 8  # m/s (fast speed for quick testing)
    
    for spawn_idx in SPAWN_POSITIONS:
        prev_idx = spawn_idx
        prev_progress = 0.0
        lap_count = 0
        
        steps = 0
        max_steps = 10000
        lap_completed = False
        
        # Expected steps to complete lap
        waypoints_to_finish = NUM_WAYPOINTS
        distance_to_finish = waypoints_to_finish * AVG_WAYPOINT_SPACING
        expected_steps = int(distance_to_finish / (speed * TIMESTEP))
        
        while steps < max_steps and lap_count == 0:
            # Simulate forward movement
            distance_per_step = speed * TIMESTEP
            waypoints_per_step = distance_per_step / AVG_WAYPOINT_SPACING
            waypoints_moved = int(waypoints_per_step)
            if np.random.random() < (waypoints_per_step - waypoints_moved):
                waypoints_moved += 1
            
            cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
            
            progress_delta, progress_delta_norm, current_progress, new_lap_count = \
                compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
            
            if new_lap_count > lap_count:
                lap_completed = True
                steps_to_lap = steps + 1
                break
            
            prev_idx = cur_idx
            prev_progress = current_progress
            lap_count = new_lap_count
            steps += 1
        
        if lap_completed:
            error_pct = abs(steps_to_lap - expected_steps) / expected_steps * 100
            status = '✅ PASS' if error_pct < 10 else '⚠️  WARN' if error_pct < 20 else '❌ FAIL'
        else:
            steps_to_lap = max_steps
            error_pct = 999
            status = '❌ FAIL'
        
        results.append({
            'Spawn Position': f"Waypoint {spawn_idx}",
            'Expected Steps': expected_steps,
            'Actual Steps': steps_to_lap,
            'Error (%)': f"{error_pct:.1f}%",
            'Status': status
        })
    
    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    
    failures = [r for r in results if '❌' in r['Status']]
    if failures:
        print(f"\n⚠️  {len(failures)} test(s) FAILED!")
        return False
    else:
        print(f"\n✅ All {len(results)} spawn position tests PASSED!")
        return True


# ============================================================================
# TEST 3: WRAP-AROUND BEHAVIOR AT FINISH LINE
# ============================================================================

def test_wraparound_at_finish_line():
    """Test that crossing finish line updates progress and lap count correctly"""
    print("\n" + "=" * 80)
    print("TEST 3: Wrap-Around Behavior at Finish Line")
    print("=" * 80)
    
    results = []
    
    # Test different speeds crossing finish line
    for speed in [4, 6, 8]:
        prev_idx = NUM_WAYPOINTS - 5  # Start 5 waypoints before finish
        prev_progress = 0.94  # Just below lap completion threshold
        lap_count = 0
        
        # Simulate movement that crosses finish line
        waypoints_per_step = (speed * TIMESTEP) / AVG_WAYPOINT_SPACING
        waypoints_moved = int(waypoints_per_step) + 8  # Ensure we cross finish
        
        cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
        
        progress_delta, progress_delta_norm, current_progress, new_lap_count = \
            compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
        
        # Check if wrap-around was handled
        wrapped = cur_idx < prev_idx
        lap_incremented = new_lap_count > lap_count
        
        # At 94% progress, we shouldn't complete lap yet
        expected_lap_increment = False
        
        results.append({
            'Speed (m/s)': speed,
            'Prev Progress': f"{prev_progress:.2%}",
            'Wrapped': '✓' if wrapped else '✗',
            'Lap Incremented': '✓' if lap_incremented else '✗',
            'Expected Increment': '✓' if expected_lap_increment else '✗',
            'Status': '✅ PASS' if lap_incremented == expected_lap_increment else '❌ FAIL'
        })
        
        # Now test with progress >= 0.95
        prev_idx = NUM_WAYPOINTS - 5
        prev_progress = 0.96  # Above threshold
        lap_count = 0
        
        cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
        
        progress_delta, progress_delta_norm, current_progress, new_lap_count = \
            compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
        
        wrapped = cur_idx < prev_idx
        lap_incremented = new_lap_count > lap_count
        expected_lap_increment = True  # Should complete lap
        
        results.append({
            'Speed (m/s)': speed,
            'Prev Progress': f"{prev_progress:.2%}",
            'Wrapped': '✓' if wrapped else '✗',
            'Lap Incremented': '✓' if lap_incremented else '✗',
            'Expected Increment': '✓' if expected_lap_increment else '✗',
            'Status': '✅ PASS' if lap_incremented == expected_lap_increment else '❌ FAIL'
        })
    
    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    
    failures = [r for r in results if '❌' in r['Status']]
    if failures:
        print(f"\n⚠️  {len(failures)} wrap-around test(s) FAILED!")
        return False
    else:
        print(f"\n✅ All {len(results)} wrap-around tests PASSED!")
        return True


# ============================================================================
# TEST 4: SLOWDOWNS AND STOPS
# ============================================================================

def test_slowdowns_and_stops():
    """Test that progress stops correctly during slowdowns/stops"""
    print("\n" + "=" * 80)
    print("TEST 4: Slowdowns and Stops")
    print("=" * 80)
    
    results = []
    
    # Test complete stop
    prev_idx = 100
    prev_progress = 0.50
    lap_count = 0
    
    cur_idx = 100  # No movement
    
    progress_delta, progress_delta_norm, current_progress, new_lap_count = \
        compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
    
    progress_changed = current_progress != prev_progress
    
    results.append({
        'Scenario': 'Complete Stop (0 m/s)',
        'Progress Changed': '✓' if progress_changed else '✗',
        'Expected Change': '✗',
        'Status': '✅ PASS' if not progress_changed else '❌ FAIL'
    })
    
    # Test very slow movement
    prev_idx = 100
    prev_progress = 0.50
    lap_count = 0
    
    speed = 1  # m/s
    waypoints_per_step = (speed * TIMESTEP) / AVG_WAYPOINT_SPACING
    waypoints_moved = max(1, int(waypoints_per_step))  # At least 1
    
    cur_idx = prev_idx + waypoints_moved
    
    progress_delta, progress_delta_norm, current_progress, new_lap_count = \
        compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
    
    progress_small = progress_delta_norm < 0.01  # Less than 1% per step
    progress_positive = progress_delta_norm > 0
    
    results.append({
        'Scenario': 'Slow Movement (1 m/s)',
        'Progress Changed': '✓' if progress_positive else '✗',
        'Expected Change': '✓ (small)',
        'Status': '✅ PASS' if progress_positive and progress_small else '❌ FAIL'
    })
    
    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    
    failures = [r for r in results if '❌' in r['Status']]
    if failures:
        print(f"\n⚠️  {len(failures)} slowdown test(s) FAILED!")
        return False
    else:
        print(f"\n✅ All {len(results)} slowdown tests PASSED!")
        return True


# ============================================================================
# TEST 5: RANDOM SPAWN NEAR FINISH (NO FALSE LAP COMPLETION)
# ============================================================================

def test_random_spawn_near_finish():
    """Test that spawning near finish line doesn't falsely complete lap"""
    print("\n" + "=" * 80)
    print("TEST 5: Random Spawn Near Finish (No False Lap Completion)")
    print("=" * 80)
    
    results = []
    
    # Spawn at waypoint 750 (near finish at waypoint 780)
    prev_idx = 750
    prev_progress = 0.0  # Starting fresh
    lap_count = 0
    
    # Move forward and cross finish line
    waypoints_moved = 35  # Cross finish (750 + 35 = 785 → wraps to 4)
    cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
    
    progress_delta, progress_delta_norm, current_progress, new_lap_count = \
        compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
    
    false_lap_completion = new_lap_count > lap_count
    
    results.append({
        'Scenario': 'Spawn near finish, cross line',
        'Initial Progress': f"{prev_progress:.2%}",
        'Lap Incremented': '✓' if false_lap_completion else '✗',
        'Expected': '✗ (not earned)',
        'Status': '✅ PASS' if not false_lap_completion else '❌ FAIL'
    })
    
    # Now spawn and drive most of lap, then cross
    prev_idx = 750
    prev_progress = 0.96  # Earned 96% of lap
    lap_count = 0
    
    cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
    
    progress_delta, progress_delta_norm, current_progress, new_lap_count = \
        compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
    
    legitimate_lap_completion = new_lap_count > lap_count
    
    results.append({
        'Scenario': 'Earned 96%, cross finish',
        'Initial Progress': f"{prev_progress:.2%}",
        'Lap Incremented': '✓' if legitimate_lap_completion else '✗',
        'Expected': '✓ (earned it)',
        'Status': '✅ PASS' if legitimate_lap_completion else '❌ FAIL'
    })
    
    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    
    failures = [r for r in results if '❌' in r['Status']]
    if failures:
        print(f"\n⚠️  {len(failures)} spawn test(s) FAILED!")
        return False
    else:
        print(f"\n✅ All {len(results)} spawn tests PASSED!")
        return True


# ============================================================================
# TEST 6: MAX_DELTA_PER_STEP CLAMPING
# ============================================================================

def test_max_delta_clamping():
    """Test that MAX_DELTA_PER_STEP properly limits progress jumps"""
    print("\n" + "=" * 80)
    print("TEST 6: MAX_DELTA_PER_STEP Clamping")
    print("=" * 80)
    
    results = []
    
    # Test various forward_diff values
    test_cases = [
        (1, 1, "Normal (1 waypoint)"),
        (5, 5, "Normal (5 waypoints)"),
        (10, 10, "At limit (10 waypoints)"),
        (15, 10, "Above limit (15 → 10)"),
        (50, 10, "Way above (50 → 10)"),
        (100, 10, "Huge jump (100 → 10)"),
    ]
    
    for forward_diff, expected_clamped, description in test_cases:
        prev_idx = 100
        cur_idx = prev_idx + forward_diff
        prev_progress = 0.5
        lap_count = 0
        
        progress_delta, progress_delta_norm, current_progress, new_lap_count = \
            compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
        
        actual_delta = progress_delta
        clamped_correctly = actual_delta == expected_clamped
        
        max_progress_per_step = MAX_DELTA_PER_STEP / NUM_WAYPOINTS
        within_bounds = progress_delta_norm <= max_progress_per_step
        
        results.append({
            'Test Case': description,
            'Forward Diff': forward_diff,
            'Expected Delta': expected_clamped,
            'Actual Delta': int(actual_delta),
            'Progress/Step': f"{progress_delta_norm:.4f}",
            'Within Bounds': '✓' if within_bounds else '✗',
            'Status': '✅ PASS' if clamped_correctly and within_bounds else '❌ FAIL'
        })
    
    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    
    failures = [r for r in results if '❌' in r['Status']]
    if failures:
        print(f"\n⚠️  {len(failures)} clamping test(s) FAILED!")
        return False
    else:
        print(f"\n✅ All {len(results)} clamping tests PASSED!")
        return True


# ============================================================================
# TEST 7: FULL LAP SIMULATION WITH PLOTS
# ============================================================================

def test_full_lap_simulation_with_plots():
    """Simulate a full lap and plot progress over time"""
    print("\n" + "=" * 80)
    print("TEST 7: Full Lap Simulation with Visualization")
    print("=" * 80)
    
    speed = 8  # m/s
    prev_idx = 0
    prev_progress = 0.0
    lap_count = 0
    
    history = {
        'step': [],
        'cur_idx': [],
        'prev_idx': [],
        'forward_diff': [],
        'progress_delta': [],
        'current_progress': [],
        'lap_count': [],
        'expected_progress': []
    }
    
    max_steps = 6000
    waypoints_per_step_avg = (speed * TIMESTEP) / AVG_WAYPOINT_SPACING
    
    for step in range(max_steps):
        # Simulate forward movement with small noise
        waypoints_per_step = waypoints_per_step_avg + np.random.normal(0, 0.02)
        waypoints_moved = int(waypoints_per_step)
        if np.random.random() < (waypoints_per_step - waypoints_moved):
            waypoints_moved += 1
        
        cur_idx = (prev_idx + waypoints_moved) % NUM_WAYPOINTS
        forward_diff = cur_idx - prev_idx if cur_idx >= prev_idx else cur_idx - prev_idx + NUM_WAYPOINTS
        
        progress_delta, progress_delta_norm, current_progress, new_lap_count = \
            compute_progress_step(cur_idx, prev_idx, prev_progress, lap_count, NUM_WAYPOINTS)
        
        # Calculate expected progress (physical)
        expected_progress = (step + 1) * waypoints_per_step_avg / NUM_WAYPOINTS
        
        history['step'].append(step)
        history['cur_idx'].append(cur_idx)
        history['prev_idx'].append(prev_idx)
        history['forward_diff'].append(forward_diff)
        history['progress_delta'].append(progress_delta)
        history['current_progress'].append(current_progress)
        history['lap_count'].append(new_lap_count)
        history['expected_progress'].append(expected_progress)
        
        prev_idx = cur_idx
        prev_progress = current_progress
        lap_count = new_lap_count
        
        if lap_count >= 1:
            print(f"✅ Lap completed at step {step + 1}")
            break
    
    # Create plots
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Plot 1: Progress over time
    ax = axes[0]
    ax.plot(history['step'], history['current_progress'], label='Actual Progress', linewidth=2)
    ax.plot(history['step'], history['expected_progress'], label='Expected Progress', linestyle='--', linewidth=2)
    ax.axhline(y=1.0, color='r', linestyle=':', label='Lap Completion (100%)')
    ax.set_xlabel('Step')
    ax.set_ylabel('Progress (laps)')
    ax.set_title(f'Progress Tracking Over Time ({speed} m/s)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Progress delta per step
    ax = axes[1]
    ax.plot(history['step'], history['progress_delta'], label='Progress Delta (waypoints)', linewidth=1)
    ax.axhline(y=MAX_DELTA_PER_STEP, color='r', linestyle='--', label=f'MAX_DELTA_PER_STEP ({MAX_DELTA_PER_STEP})')
    ax.set_xlabel('Step')
    ax.set_ylabel('Progress Delta (waypoints)')
    ax.set_title('Progress Delta Per Step (Should Stay Below Clamp)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Waypoint index over time
    ax = axes[2]
    ax.plot(history['step'], history['cur_idx'], label='Current Waypoint Index', linewidth=1)
    ax.axhline(y=NUM_WAYPOINTS, color='r', linestyle=':', label=f'Total Waypoints ({NUM_WAYPOINTS})')
    ax.set_xlabel('Step')
    ax.set_ylabel('Waypoint Index')
    ax.set_title('Waypoint Progression (Wrap-Around Visible)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = Path('/home/ethan/F1Tenth/full_rl/test_progress_tracking_plots.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Plots saved to: {plot_path}")
    
    # Calculate error
    final_actual = history['current_progress'][-1]
    final_expected = history['expected_progress'][-1]
    error_pct = abs(final_actual - final_expected) / final_expected * 100
    
    print(f"\nFinal Progress: {final_actual:.4f} laps")
    print(f"Expected Progress: {final_expected:.4f} laps")
    print(f"Error: {error_pct:.2f}%")
    
    if error_pct < 5:
        print("✅ Full lap simulation PASSED!")
        return True
    else:
        print("❌ Full lap simulation FAILED!")
        return False


# ============================================================================
# MAIN TEST EXECUTION
# ============================================================================

def main():
    """Run all tests and generate final report"""
    
    test_results = {}
    
    # Run all tests
    test_results['Test 1: Progress vs Speed'] = test_progress_per_step_vs_speed()
    test_results['Test 2: Lap Completion from Spawns'] = test_lap_completion_from_various_spawns()
    test_results['Test 3: Wrap-Around at Finish'] = test_wraparound_at_finish_line()
    test_results['Test 4: Slowdowns and Stops'] = test_slowdowns_and_stops()
    test_results['Test 5: Random Spawn Near Finish'] = test_random_spawn_near_finish()
    test_results['Test 6: MAX_DELTA Clamping'] = test_max_delta_clamping()
    test_results['Test 7: Full Lap Simulation'] = test_full_lap_simulation_with_plots()
    
    # Final report
    print("\n" + "=" * 80)
    print("📋 FINAL TEST REPORT")
    print("=" * 80)
    
    passed = sum(test_results.values())
    total = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}  {test_name}")
    
    print("\n" + "=" * 80)
    print(f"Results: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("=" * 80)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Progress tracking logic is ROBUST.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} TEST(S) FAILED! Review logic above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
