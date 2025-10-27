#!/usr/bin/env python3
"""
FIXED lap completion detection with robust wraparound detection
"""
import numpy as np
import sys
sys.path.insert(0, '/home/ethan/F1Tenth/full_rl/sac')
from config import Config

def check_lap_completion_FIXED(car_x, car_y, start_x, start_y, cumulative_distance, current_progress, lap_count=0,
                        min_lap_distance=None, return_threshold=None, min_progress=None):
    """
    FIXED lap completion logic with robust detection.
    
    Key improvements:
    1. Primary: Use lap_count if available (reward function detected wraparound)
    2. Fallback A: Use high progress (>= min_progress) with position check
    3. Fallback B: Detect wraparound pattern (high cumulative distance + back at start + low progress)
       → This catches cases where reward function missed the lap increment
    """
    # Use config defaults if not specified
    if min_lap_distance is None:
        min_lap_distance = Config.LAP_COMPLETION['min_lap_distance']
    if return_threshold is None:
        return_threshold = Config.LAP_COMPLETION['return_threshold']  
    if min_progress is None:
        min_progress = Config.LAP_COMPLETION['min_progress']
    
    # PRIMARY: If progress tracker detected a completed lap, that's sufficient!
    if lap_count >= 1:
        return True
    
    # Calculate derived metrics
    distance_from_start = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)
    base_progress = current_progress - lap_count if current_progress >= 1.0 else current_progress
    
    # FALLBACK A: Traditional completion (near end of track, back at start)
    distance_criterion = cumulative_distance >= min_lap_distance
    progress_criterion = base_progress >= min_progress
    position_criterion = distance_from_start <= return_threshold
    
    if distance_criterion and progress_criterion and position_criterion:
        return True
    
    # FALLBACK B: WRAPAROUND DETECTION (NEW!)
    # If we've driven far enough AND we're back at start AND progress is low,
    # then we likely completed a lap but reward function missed it
    wraparound_distance_criterion = cumulative_distance >= min_lap_distance
    wraparound_position_criterion = distance_from_start <= return_threshold
    wraparound_progress_criterion = base_progress < 0.3  # Low progress (wrapped around)
    
    if wraparound_distance_criterion and wraparound_position_criterion and wraparound_progress_criterion:
        print(f"  🔧 WRAPAROUND DETECTED: distance={cumulative_distance:.0f}m, pos_error={distance_from_start:.1f}m, progress={base_progress:.2f}")
        return True
    
    return False

print('🧪 Testing FIXED Lap Completion Detection Logic')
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
result = check_lap_completion_FIXED(
    car_x=12.0, car_y=6.0, 
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=1.05,
    lap_count=1
)
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 2: Fallback A - High progress, back at start')
print('─' * 70)
result = check_lap_completion_FIXED(
    car_x=12.0, car_y=7.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=0.85,
    lap_count=0
)
print(f'   Progress: 0.85 ≥ 0.8, near start')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 3: Fallback B - WRAPAROUND (lap_count stuck at 0)')
print('─' * 70)
result = check_lap_completion_FIXED(
    car_x=11.0, car_y=6.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=0.05,  # Wrapped around!
    lap_count=0  # Reward function missed it
)
distance = np.sqrt((11.0 - start_x)**2 + (6.0 - start_y)**2)
print(f'   Progress: 0.05 (< 0.8 but < 0.3 triggers wraparound)')
print(f'   Distance: {distance:.1f}m, Cumulative: 1250.0m')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED"}')

print('\n' + '─' * 70)
print('TEST 4: False positive check - Early in lap, near start')
print('─' * 70)
result = check_lap_completion_FIXED(
    car_x=11.0, car_y=6.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=50.0,  # Only 50m traveled
    current_progress=0.05,
    lap_count=0
)
print(f'   Low distance (50m < 1200m) should prevent false trigger')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED (correct!)"}')

print('\n' + '─' * 70)
print('TEST 5: False positive check - Far from start, low progress')
print('─' * 70)
result = check_lap_completion_FIXED(
    car_x=50.0, car_y=30.0,  # Far from start
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=0.05,
    lap_count=0
)
distance = np.sqrt((50.0 - start_x)**2 + (30.0 - start_y)**2)
print(f'   Distance from start: {distance:.1f}m (> 25m threshold)')
print(f'   Should NOT trigger (not back at start)')
print(f'   Result: {"✅ LAP COMPLETED" if result else "❌ NOT COMPLETED (correct!)"}')

print('\n' + '═' * 70)
print('✅ SOLUTION SUMMARY')
print('═' * 70)
print('\nAdded FALLBACK B: Wraparound detection')
print('  Triggers when:')
print('    1. Cumulative distance >= min_lap_distance (1200m)')
print('    2. Back at start position (<= 25m)')
print('    3. Progress < 0.3 (wraparound indicator)')
print('')
print('  This catches laps that reward function missed!')
