#!/usr/bin/env python3
"""
Test script to diagnose lap completion detection issues
"""
import numpy as np
import sys
sys.path.insert(0, '/home/ethan/F1Tenth/full_rl/sac')
from config import Config

def check_lap_completion(car_x, car_y, start_x, start_y, cumulative_distance, current_progress, lap_count=0,
                        min_lap_distance=None, return_threshold=None, min_progress=None):
    """
    IMPROVED lap completion logic that works with continuous progress tracking.
    """
    # Use config defaults if not specified
    if min_lap_distance is None:
        min_lap_distance = Config.LAP_COMPLETION['min_lap_distance']
    if return_threshold is None:
        return_threshold = Config.LAP_COMPLETION['return_threshold']  
    if min_progress is None:
        min_progress = Config.LAP_COMPLETION['min_progress']
    
    # SIMPLE: If progress tracker detected a completed lap, that's sufficient!
    if lap_count >= 1:
        return True
    
    # Fallback: Original criteria for when progress tracker hasn't detected lap yet
    distance_from_start = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)
    
    # Use base progress (without lap count) for traditional check
    base_progress = current_progress - lap_count if current_progress >= 1.0 else current_progress
    
    # All criteria must be met for lap completion
    distance_criterion = cumulative_distance >= min_lap_distance
    progress_criterion = base_progress >= min_progress
    position_criterion = distance_from_start <= return_threshold
    
    lap_completed = distance_criterion and progress_criterion and position_criterion
    
    return lap_completed

print('🧪 Testing Lap Completion Detection Logic')
print('═' * 70)

# Config values
print(f'\n📊 Configuration:')
print(f'   min_lap_distance: {Config.LAP_COMPLETION["min_lap_distance"]} m')
print(f'   return_threshold: {Config.LAP_COMPLETION["return_threshold"]} m')
print(f'   min_progress: {Config.LAP_COMPLETION["min_progress"]:.1%}')

# Test scenarios
start_x, start_y = 10.0, 5.0

print('\n' + '─' * 70)
print('TEST 1: Normal lap completion (lap_count = 1)')
print('─' * 70)
result = check_lap_completion(
    car_x=12.0, car_y=6.0, 
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=1.05,  # Just past finish
    lap_count=1
)
print(f'   Car: (12.0, 6.0), Start: ({start_x}, {start_y})')
print(f'   Distance: 1250.0m, Progress: 1.05, Lap count: 1')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 2: Progress tracker says lap done (lap_count = 1, far from start)')
print('─' * 70)
result = check_lap_completion(
    car_x=50.0, car_y=30.0,  # Far from start
    start_x=start_x, start_y=start_y,
    cumulative_distance=1300.0,
    current_progress=1.15,
    lap_count=1
)
distance = np.sqrt((50.0 - start_x)**2 + (30.0 - start_y)**2)
print(f'   Car: (50.0, 30.0), Start: ({start_x}, {start_y})')
print(f'   Distance from start: {distance:.1f}m (> threshold)')
print(f'   Cumulative: 1300.0m, Progress: 1.15, Lap count: 1')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')
print(f'   → Lap count >= 1 should trigger immediately!')

print('\n' + '─' * 70)
print('TEST 3: Near completion but lap_count = 0 (fallback criteria)')
print('─' * 70)
result = check_lap_completion(
    car_x=12.0, car_y=7.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=0.85,  # 85% progress
    lap_count=0
)
distance = np.sqrt((12.0 - start_x)**2 + (7.0 - start_y)**2)
print(f'   Car: (12.0, 7.0), Start: ({start_x}, {start_y})')
print(f'   Distance from start: {distance:.1f}m')
print(f'   Cumulative: 1250.0m ≥ {Config.LAP_COMPLETION["min_lap_distance"]}? {1250.0 >= Config.LAP_COMPLETION["min_lap_distance"]}')
print(f'   Progress: 0.85 ≥ {Config.LAP_COMPLETION["min_progress"]}? {0.85 >= Config.LAP_COMPLETION["min_progress"]}')
print(f'   Distance: {distance:.1f} ≤ {Config.LAP_COMPLETION["return_threshold"]}? {distance <= Config.LAP_COMPLETION["return_threshold"]}')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 4: FAILURE CASE - Progress shows lap but lap_count stuck at 0')
print('─' * 70)
result = check_lap_completion(
    car_x=11.0, car_y=6.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=0.05,  # Just wrapped around (was 0.98 → 0.05)
    lap_count=0  # BUG: lap_count not incremented!
)
distance = np.sqrt((11.0 - start_x)**2 + (6.0 - start_y)**2)
print(f'   Car: (11.0, 6.0), Start: ({start_x}, {start_y})')
print(f'   Distance from start: {distance:.1f}m')
print(f'   Cumulative: 1250.0m ≥ {Config.LAP_COMPLETION["min_lap_distance"]}? {1250.0 >= Config.LAP_COMPLETION["min_lap_distance"]}')
print(f'   Progress: 0.05 ≥ {Config.LAP_COMPLETION["min_progress"]}? {0.05 >= Config.LAP_COMPLETION["min_progress"]} ❌')
print(f'   → PROBLEM: Progress wrapped around but lap_count = 0, so fallback fails!')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 5: Edge case - Exactly at thresholds')
print('─' * 70)
result = check_lap_completion(
    car_x=35.0, car_y=5.0,  # Exactly 25m away
    start_x=start_x, start_y=start_y,
    cumulative_distance=1200.0,  # Exactly minimum
    current_progress=0.80,  # Exactly minimum
    lap_count=0
)
distance = np.sqrt((35.0 - start_x)**2 + (5.0 - start_y)**2)
print(f'   Car: (35.0, 5.0), Start: ({start_x}, {start_y})')
print(f'   Distance from start: {distance:.1f}m')
print(f'   All criteria exactly at threshold')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 6: Just under thresholds (should fail)')
print('─' * 70)
result = check_lap_completion(
    car_x=12.0, car_y=7.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=1195.0,  # Just under
    current_progress=0.78,  # Just under
    lap_count=0
)
print(f'   Cumulative: 1195.0m < 1200.0m')
print(f'   Progress: 0.78 < 0.80')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '═' * 70)
print('🔍 DIAGNOSIS')
print('═' * 70)
print('\n⚠️ IDENTIFIED ISSUE:')
print('   The function relies on lap_count being incremented in the reward function.')
print('   If lap detection in reward function FAILS (missed the wraparound),')
print('   then lap_count stays 0, and fallback criteria fail if progress < 0.8')
print('')
print('   Example: Progress goes 0.98 → 0.05 but detection misses it:')
print('   - lap_count = 0 (not incremented)')
print('   - current_progress = 0.05 (< 0.8 threshold)')
print('   - Lap completion never triggers!')
print('')
print('💡 ROOT CAUSE:')
print('   In compute_reward_paper_style(), lap detection uses:')
print('   if prev_progress > 0.9 and base_progress < 0.1 and progress_delta < -0.5:')
print('')
print('   This can MISS laps if:')
print('   1. Agent spawns at random position (prev_progress not near 0.9)')
print('   2. Progress tracking has noise/jumps')
print('   3. Agent completes lap while moving slowly (edge case)')
