"""
🏎️ INCREMENTAL PROGRESS AND LAP DETECTION MODULE
F1TENTH Reinforcement Learning Racing Simulator

This module provides robust lap detection and incremental progress tracking
for RL reward functions, designed to work with centerline waypoint data.

Key Features:
✅ Incremental progress tracking (no absolute position dependence)
✅ Handles random spawn points (including near finish line)
✅ Robust lap detection with 95% completion threshold
✅ Works across any track (curved, tight, long, etc.)
✅ No false positives on spawn or backward motion

Author: GitHub Copilot
Date: October 29, 2025
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict


class IncrementalProgressTracker:
    """
    Tracks incremental progress and lap completion for F1TENTH racing.
    
    Design Principles:
    • Progress increases ONLY when moving forward along the track
    • Lap completion requires: (1) finish line crossing AND (2) 95% lap progress
    • Spawning near finish line does NOT give free progress
    • Small backward movements are ignored (no negative progress)
    
    Args:
        centerline: pandas DataFrame with 'x_m' and 'y_m' columns
        dt: Environment timestep (default: 0.01s)
        lap_threshold: Minimum progress required before lap increment (default: 0.95)
        wrap_threshold: Wraparound detection threshold (default: 0.5)
    """
    
    def __init__(self, 
                 centerline: pd.DataFrame,
                 dt: float = 0.01,
                 lap_threshold: float = 0.95,
                 wrap_threshold: float = 0.5):
        
        self.centerline = centerline
        self.num_waypoints = len(centerline)
        self.dt = dt
        self.lap_threshold = lap_threshold
        self.wrap_threshold = wrap_threshold
        
        # Precompute centerline coordinates for faster distance calculations
        self.centerline_x = centerline['x_m'].values
        self.centerline_y = centerline['y_m'].values
        
        # State variables
        self.prev_idx = None
        self.cumulative_progress = 0.0
        self.lap_count = 0
        
        print(f"📊 IncrementalProgressTracker initialized:")
        print(f"   • Waypoints: {self.num_waypoints}")
        print(f"   • Lap threshold: {self.lap_threshold * 100:.0f}%")
        print(f"   • Wrap threshold: {self.wrap_threshold * 100:.0f}%")
    
    def reset(self, car_x: float, car_y: float) -> Tuple[int, float]:
        """
        Reset tracker at episode start.
        
        Args:
            car_x: Car's initial x position
            car_y: Car's initial y position
        
        Returns:
            (initial_idx, initial_progress): Starting waypoint index and progress
        """
        # Find closest waypoint to spawn position
        distances = np.sqrt((self.centerline_x - car_x)**2 + 
                           (self.centerline_y - car_y)**2)
        self.prev_idx = np.argmin(distances)
        
        # Start at zero progress (no matter where we spawn)
        self.cumulative_progress = 0.0
        self.lap_count = 0
        
        return self.prev_idx, self.cumulative_progress
    
    def update(self, car_x: float, car_y: float) -> Tuple[float, int, int, Dict]:
        """
        Update progress and lap count based on car position.
        
        Args:
            car_x: Car's current x position
            car_y: Car's current y position
        
        Returns:
            (progress_delta, cur_idx, lap_count, debug_info):
                • progress_delta: Forward progress this timestep (normalized 0-1)
                • cur_idx: Current closest waypoint index
                • lap_count: Total completed laps
                • debug_info: Dictionary with debugging information
        """
        # Find closest waypoint
        distances = np.sqrt((self.centerline_x - car_x)**2 + 
                           (self.centerline_y - car_y)**2)
        cur_idx = np.argmin(distances)
        
        # Calculate forward difference
        forward_diff = cur_idx - self.prev_idx
        progress_delta = 0.0
        lap_completed = False
        
        # Debug info
        debug_info = {
            'prev_idx': self.prev_idx,
            'cur_idx': cur_idx,
            'forward_diff': forward_diff,
            'lap_completed': False,
            'wrap_detected': False,
            'backward_jump': 0
        }
        
        if forward_diff > 0:
            # Normal forward movement
            progress_delta = forward_diff / self.num_waypoints
            
        elif forward_diff < 0:
            # Potential wrap-around or backward motion
            backward_jump = self.prev_idx - cur_idx
            debug_info['backward_jump'] = backward_jump
            
            # Check if this is a finish line crossing (large negative jump)
            if backward_jump > self.num_waypoints * self.wrap_threshold:
                debug_info['wrap_detected'] = True
                
                # Calculate required progress for legitimate lap completion
                required_progress = self.lap_count + self.lap_threshold
                
                # Only count as lap if we've driven at least 95% since last lap
                if self.cumulative_progress >= required_progress:
                    # Legitimate lap completion!
                    self.lap_count += 1
                    lap_completed = True
                    debug_info['lap_completed'] = True
                    
                    # Calculate progress delta across finish line
                    # (from prev_idx to end, then from 0 to cur_idx)
                    progress_delta = (self.num_waypoints - self.prev_idx + cur_idx) / self.num_waypoints
                else:
                    # False positive: spawn near finish or haven't driven full lap
                    # Don't count progress or lap
                    progress_delta = 0.0
            
            # else: Small backward movement - ignore (no progress)
        
        # Update cumulative progress
        self.cumulative_progress += progress_delta
        
        # Update prev_idx for next iteration
        self.prev_idx = cur_idx
        
        debug_info['progress_delta'] = progress_delta
        debug_info['cumulative_progress'] = self.cumulative_progress
        debug_info['lap_count'] = self.lap_count
        
        return progress_delta, cur_idx, self.lap_count, debug_info
    
    def get_state(self) -> Tuple[float, int, int]:
        """
        Get current state for checkpointing.
        
        Returns:
            (cumulative_progress, prev_idx, lap_count)
        """
        return self.cumulative_progress, self.prev_idx, self.lap_count
    
    def set_state(self, cumulative_progress: float, prev_idx: int, lap_count: int):
        """
        Restore state from checkpoint.
        
        Args:
            cumulative_progress: Cumulative progress value
            prev_idx: Previous waypoint index
            lap_count: Number of completed laps
        """
        self.cumulative_progress = cumulative_progress
        self.prev_idx = prev_idx
        self.lap_count = lap_count


def compute_reward_with_incremental_progress(
    obs: Dict,
    done: bool,
    centerline: pd.DataFrame,
    prev_progress: float,
    prev_idx: int,
    lap_count: int,
    current_action: np.ndarray = None,
    prev_action: np.ndarray = None,
    max_speed: float = 8.0
) -> Tuple[float, float, int, int]:
    """
    Complete reward function using incremental progress tracking.
    
    This function implements the full reward calculation with robust
    lap detection and incremental progress tracking as specified.
    
    Args:
        obs: Observation dictionary with 'poses_x', 'poses_y', 'poses_theta', 'linear_vels_x'
        done: Whether episode terminated (crash)
        centerline: Track centerline DataFrame
        prev_progress: Previous cumulative progress
        prev_idx: Previous closest waypoint index
        lap_count: Current lap count
        current_action: Current action [steering, velocity]
        prev_action: Previous action [steering, velocity]
        max_speed: Maximum car speed (m/s)
    
    Returns:
        (reward, current_progress, cur_idx, lap_count):
            • reward: Total reward for this timestep
            • current_progress: Updated cumulative progress
            • cur_idx: Current waypoint index
            • lap_count: Updated lap count
    """
    
    # === CRASH PENALTY ===
    if done:
        return -1.0, prev_progress, prev_idx, lap_count
    
    # === EXTRACT CAR STATE ===
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    car_theta = obs.get('poses_theta', [0.0])[0]
    car_speed = obs.get('linear_vels_x', [0.0])[0]
    
    # === INCREMENTAL PROGRESS TRACKING ===
    num_waypoints = len(centerline)
    
    # Find closest waypoint
    centerline_x = centerline['x_m'].values
    centerline_y = centerline['y_m'].values
    distances = np.sqrt((centerline_x - car_x)**2 + (centerline_y - car_y)**2)
    cur_idx = np.argmin(distances)
    
    # Calculate forward difference
    forward_diff = cur_idx - prev_idx
    progress_delta = 0.0
    new_lap_count = lap_count
    
    if forward_diff > 0:
        # Normal forward movement
        progress_delta = forward_diff / num_waypoints
        
    elif forward_diff < 0:
        # Check for lap completion (wraparound at finish line)
        backward_jump = prev_idx - cur_idx
        
        if backward_jump > num_waypoints * 0.5:
            # Large negative jump = potential finish line crossing
            required_progress = lap_count + 0.95
            
            if prev_progress >= required_progress:
                # Legitimate lap completion
                new_lap_count += 1
                progress_delta = (num_waypoints - prev_idx + cur_idx) / num_waypoints
        
        # else: Small backward movement - no progress
    
    # Update cumulative progress
    current_progress = prev_progress + progress_delta
    
    # === PROGRESS REWARD (DOMINANT) ===
    r_progress = progress_delta * 100.0
    
    # === SPEED BONUS (SECONDARY) ===
    # Small bonus to encourage speed (0.0 to 0.1)
    speed_normalized = np.clip(car_speed / max_speed, 0.0, 1.0)
    r_speed = 0.1 * speed_normalized
    
    # === HEADING ALIGNMENT (TERTIARY) ===
    # Reward alignment with track direction
    lookahead = 5  # waypoints ahead
    next_idx = (cur_idx + lookahead) % num_waypoints
    dx = centerline.iloc[next_idx]['x_m'] - centerline.iloc[cur_idx]['x_m']
    dy = centerline.iloc[next_idx]['y_m'] - centerline.iloc[cur_idx]['y_m']
    track_theta = np.arctan2(dy, dx)
    
    # Heading error (wrapped to [-π, π])
    delta_theta = car_theta - track_theta
    delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))
    
    # Cosine similarity: +1 when aligned, -1 when opposite
    heading_alignment = np.cos(delta_theta)
    r_heading = 0.05 * heading_alignment
    
    # === SMOOTHNESS PENALTY (MINIMAL) ===
    r_smoothness = 0.0
    if current_action is not None and prev_action is not None:
        delta_steer = abs(current_action[0] - prev_action[0])
        r_smoothness = -0.02 * delta_steer
    
    # === TOTAL REWARD ===
    reward = r_progress + r_speed + r_heading + r_smoothness
    
    return float(reward), current_progress, cur_idx, new_lap_count


# ============================================================================
# TESTING AND VALIDATION
# ============================================================================

def test_incremental_progress_tracker():
    """
    Unit tests for IncrementalProgressTracker.
    
    Test cases:
    1. Normal forward movement
    2. Small backward movement (ignored)
    3. Lap completion at finish line
    4. Spawn near finish line (no false lap)
    5. Multiple lap completions
    """
    print("\n" + "="*80)
    print("🧪 TESTING INCREMENTAL PROGRESS TRACKER")
    print("="*80 + "\n")
    
    # Create synthetic circular track (100 waypoints, 10m radius)
    num_waypoints = 100
    radius = 10.0
    theta = np.linspace(0, 2*np.pi, num_waypoints, endpoint=False)
    centerline = pd.DataFrame({
        'x_m': radius * np.cos(theta),
        'y_m': radius * np.sin(theta)
    })
    
    tracker = IncrementalProgressTracker(centerline)
    
    # Test 1: Normal forward movement
    print("📌 Test 1: Normal forward movement")
    tracker.reset(centerline.iloc[50]['x_m'], centerline.iloc[50]['y_m'])
    progress_delta, cur_idx, lap_count, info = tracker.update(
        centerline.iloc[60]['x_m'], centerline.iloc[60]['y_m']
    )
    assert progress_delta == 10/100, f"Expected 0.1, got {progress_delta}"
    assert lap_count == 0, f"Expected 0 laps, got {lap_count}"
    print(f"   ✅ Progress delta: {progress_delta:.4f} (expected 0.1000)")
    print(f"   ✅ Lap count: {lap_count} (expected 0)\n")
    
    # Test 2: Small backward movement
    print("📌 Test 2: Small backward movement (should be ignored)")
    progress_delta, cur_idx, lap_count, info = tracker.update(
        centerline.iloc[58]['x_m'], centerline.iloc[58]['y_m']
    )
    assert progress_delta == 0.0, f"Expected 0.0, got {progress_delta}"
    print(f"   ✅ Progress delta: {progress_delta:.4f} (expected 0.0000)")
    print(f"   ✅ Lap count: {lap_count} (expected 0)\n")
    
    # Test 3: Lap completion
    print("📌 Test 3: Lap completion (crossing finish line)")
    tracker.reset(centerline.iloc[0]['x_m'], centerline.iloc[0]['y_m'])
    
    # Drive 97% of track
    for i in range(1, 97):
        tracker.update(centerline.iloc[i]['x_m'], centerline.iloc[i]['y_m'])
    
    # Cross finish line
    progress_delta, cur_idx, lap_count, info = tracker.update(
        centerline.iloc[2]['x_m'], centerline.iloc[2]['y_m']
    )
    assert lap_count == 1, f"Expected 1 lap, got {lap_count}"
    assert info['lap_completed'] == True
    print(f"   ✅ Lap completed: {info['lap_completed']}")
    print(f"   ✅ Lap count: {lap_count} (expected 1)\n")
    
    # Test 4: Spawn near finish (no false lap)
    print("📌 Test 4: Spawn near finish line (should not trigger lap)")
    tracker.reset(centerline.iloc[95]['x_m'], centerline.iloc[95]['y_m'])
    progress_delta, cur_idx, lap_count, info = tracker.update(
        centerline.iloc[98]['x_m'], centerline.iloc[98]['y_m']
    )
    assert lap_count == 0, f"Expected 0 laps, got {lap_count}"
    print(f"   ✅ No false lap detected")
    print(f"   ✅ Lap count: {lap_count} (expected 0)\n")
    
    # Now cross finish line
    progress_delta, cur_idx, lap_count, info = tracker.update(
        centerline.iloc[5]['x_m'], centerline.iloc[5]['y_m']
    )
    assert lap_count == 0, f"Expected 0 laps (insufficient progress), got {lap_count}"
    print(f"   ✅ Still no lap (insufficient progress)")
    print(f"   ✅ Lap count: {lap_count} (expected 0)\n")
    
    # Test 5: Multiple laps
    print("📌 Test 5: Multiple lap completions")
    tracker.reset(centerline.iloc[0]['x_m'], centerline.iloc[0]['y_m'])
    
    for lap in range(3):
        # Drive full lap
        for i in range(1, num_waypoints):
            tracker.update(centerline.iloc[i]['x_m'], centerline.iloc[i]['y_m'])
        
        # Cross finish line
        progress_delta, cur_idx, lap_count, info = tracker.update(
            centerline.iloc[2]['x_m'], centerline.iloc[2]['y_m']
        )
        
        print(f"   Lap {lap+1}: lap_count={lap_count}, cumulative_progress={tracker.cumulative_progress:.2f}")
    
    assert lap_count == 3, f"Expected 3 laps, got {lap_count}"
    print(f"   ✅ All laps completed correctly\n")
    
    print("="*80)
    print("✅ ALL TESTS PASSED")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Run tests
    test_incremental_progress_tracker()
    
    print("📚 Example usage:")
    print("""
    # Initialize tracker
    tracker = IncrementalProgressTracker(centerline)
    
    # Reset at episode start
    prev_idx, progress = tracker.reset(car_x, car_y)
    
    # Update each timestep
    progress_delta, cur_idx, lap_count, info = tracker.update(car_x, car_y)
    
    # Use progress_delta in reward function
    reward = progress_delta * 100.0 + other_components
    """)
