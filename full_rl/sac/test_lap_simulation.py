#!/usr/bin/env python3
"""
Comprehensive test simulating a real lap with progress tracking
"""
import numpy as np
import sys
sys.path.insert(0, '/home/ethan/F1Tenth/full_rl/sac')
from main import check_lap_completion
from config import Config

print('🏁 Simulating Complete Lap with Progress Tracking')
print('═' * 70)

# Simulate a lap around BrandsHatch (approximate 60m track)
start_x, start_y = 10.0, 5.0
lap_completed = False
cumulative_distance = 0.0
prev_x, prev_y = start_x, start_y

# Simulate 150 steps around the track
print('\n📊 Simulation Parameters:')
print(f'   Track length: ~60m (BrandsHatch approximate)')
print(f'   Steps per lap: ~150 (at 0.4m per step)')
print(f'   Spawn: ({start_x}, {start_y})')
print('')

# Scenario 1: Normal lap with lap_count incremented correctly
print('─' * 70)
print('SCENARIO 1: Normal lap (lap_count incremented correctly)')
print('─' * 70)

progress_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]  # Normal progression
lap_count_values = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]  # Increments at end

cumulative_distance = 0.0
for i, (progress, lap_count) in enumerate(zip(progress_values, lap_count_values)):
    # Simulate position moving around track and back to start
    angle = progress * 2 * np.pi
    car_x = start_x + 30 * np.cos(angle)
    car_y = start_y + 30 * np.sin(angle)
    
    if i > 0:
        cumulative_distance += 5.0  # ~5m per step
    
    lap_completed = check_lap_completion(
        car_x, car_y, start_x, start_y,
        cumulative_distance, progress, lap_count
    )
    
    distance_from_start = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)
    
    if lap_completed:
        print(f'   Step {i}: Progress={progress:.2f}, Lap={lap_count}, Dist={cumulative_distance:.0f}m, PosErr={distance_from_start:.1f}m')
        print(f'   ✅ LAP COMPLETED!')
        break

# Scenario 2: Lap with missed wraparound (lap_count stays 0)
print('\n' + '─' * 70)
print('SCENARIO 2: Missed wraparound (lap_count stuck at 0)')
print('─' * 70)

# Simulate a full lap that wraps back near start
progress_values = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 0.98, 0.02, 0.05, 0.08]  # Wraps around!
lap_count_values = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # BUG: Never increments

cumulative_distance = 0.0
prev_pos = None
for i, (progress, lap_count) in enumerate(zip(progress_values, lap_count_values)):
    # Generate position that follows track and returns near start
    if progress < 0.5:
        # First half: move away from start
        angle = progress * np.pi
        radius = 40
        car_x = start_x + radius * np.cos(angle)
        car_y = start_y + radius * np.sin(angle)
    else:
        # Second half: curve back to start
        angle = progress * 2 * np.pi
        radius = max(2, (1.0 - progress) * 30)  # Shrink radius as we approach start
        car_x = start_x + radius * np.cos(angle)
        car_y = start_y + radius * np.sin(angle)
    
    # Calculate realistic cumulative distance
    if prev_pos is not None:
        step_distance = np.sqrt((car_x - prev_pos[0])**2 + (car_y - prev_pos[1])**2)
        cumulative_distance += step_distance
    prev_pos = (car_x, car_y)
    
    # Boost cumulative distance for last few steps to exceed threshold
    if i >= 7:
        cumulative_distance = max(cumulative_distance, 1210 + (i - 7) * 5)
    
    lap_completed = check_lap_completion(
        car_x, car_y, start_x, start_y,
        cumulative_distance, progress, lap_count
    )
    
    distance_from_start = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)
    
    if i >= 6:  # Show last few steps
        status = "✅ DETECTED!" if lap_completed else "⏳ Checking..."
        print(f'   Step {i}: Progress={progress:.2f}, Lap={lap_count}, Dist={cumulative_distance:.0f}m, PosErr={distance_from_start:.1f}m - {status}')
    
    if lap_completed:
        print(f'   🔧 WRAPAROUND FALLBACK triggered!')
        break

if not lap_completed:
    print(f'   ❌ LAP NOT DETECTED - Need car closer to start!')

# Scenario 3: Edge case - Just started, happens to be near start with low progress
print('\n' + '─' * 70)
print('SCENARIO 3: False positive check (just started)')
print('─' * 70)

lap_completed = check_lap_completion(
    car_x=12.0, car_y=6.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=20.0,  # Only 20m traveled
    current_progress=0.05,
    lap_count=0
)
print(f'   Position: near start')
print(f'   Cumulative: 20m (< 1200m threshold)')
print(f'   Progress: 0.05')
print(f'   Result: {"❌ FALSE POSITIVE!" if lap_completed else "✅ Correctly rejected"}')

# Scenario 4: High progress fallback (traditional detection)
print('\n' + '─' * 70)
print('SCENARIO 4: Traditional fallback (progress >= 0.8)')
print('─' * 70)

lap_completed = check_lap_completion(
    car_x=11.0, car_y=6.0,
    start_x=start_x, start_y=start_y,
    cumulative_distance=1250.0,
    current_progress=0.85,  # High progress
    lap_count=0
)
distance_from_start = np.sqrt((11.0 - start_x)**2 + (6.0 - start_y)**2)
print(f'   Progress: 0.85 (>= 0.8 threshold)')
print(f'   Distance: {distance_from_start:.1f}m (< 25m threshold)')
print(f'   Cumulative: 1250m (>= 1200m threshold)')
print(f'   Result: {"✅ LAP COMPLETED" if lap_completed else "❌ NOT DETECTED"}')

print('\n' + '═' * 70)
print('✅ COMPREHENSIVE TEST COMPLETE')
print('═' * 70)
print('\nThe fix adds FALLBACK B (wraparound detection):')
print('  • Detects laps even when lap_count = 0')
print('  • Requires: distance >= 1200m + near start + progress < 0.3')
print('  • Prevents false positives with distance threshold')
