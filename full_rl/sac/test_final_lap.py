#!/usr/bin/env python3
"""
Final realistic lap completion test
"""
import numpy as np
import sys
sys.path.insert(0, '/home/ethan/F1Tenth/full_rl/sac')
from main import check_lap_completion

print('🏁 FINAL LAP COMPLETION TEST')
print('═' * 70)
print('\nTesting the exact scenario where lap completion fails:\n')

start_x, start_y = 10.0, 5.0

print('─' * 70)
print('CRITICAL TEST: Wraparound with car back at start')
print('─' * 70)
print('Situation: Agent completed lap, returned to start area,')
print('but reward function missed the wraparound (lap_count = 0)')
print('')

# This is the EXACT scenario that fails in training
car_x, car_y = 12.0, 7.0  # Near start (within 3m)
cumulative_distance = 1280.0  # Clearly completed a lap
current_progress = 0.08  # Just wrapped around (was ~0.98, now 0.08)
lap_count = 0  # Reward function missed it!

distance_from_start = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)

print(f'Car position: ({car_x}, {car_y})')
print(f'Start position: ({start_x}, {start_y})')
print(f'Distance from start: {distance_from_start:.2f}m')
print(f'Cumulative distance: {cumulative_distance}m')
print(f'Current progress: {current_progress:.2f}')
print(f'Lap count: {lap_count}')
print('')

result = check_lap_completion(
    car_x, car_y, start_x, start_y,
    cumulative_distance, current_progress, lap_count
)

print('Checking criteria:')
print(f'  1. lap_count >= 1? {lap_count >= 1} ❌')
print(f'  2. FALLBACK A (progress >= 0.8)? {current_progress >= 0.8} ❌')
print(f'  3. FALLBACK B (wraparound):')
print(f'     - Distance >= 1200m? {cumulative_distance >= 1200.0} ✅')
print(f'     - Near start (<= 25m)? {distance_from_start <= 25.0} ✅')
print(f'     - Low progress (< 0.3)? {current_progress < 0.3} ✅')
print('')
print(f'RESULT: {"✅ LAP COMPLETED!" if result else "❌ NOT DETECTED"}')

if result:
    print('\n🎉 SUCCESS! Wraparound fallback detected the missed lap!')
else:
    print('\n❌ FAILURE! Lap completion still not detected.')
    
print('\n' + '─' * 70)
print('Additional realistic scenarios:')
print('─' * 70)

# Test various positions near start with wraparound
test_cases = [
    (11.0, 5.5, 1250.0, 0.02, "Very close to start, just wrapped"),
    (15.0, 10.0, 1220.0, 0.15, "Moderately close, low progress"),
    (30.0, 20.0, 1300.0, 0.10, "Too far from start (should fail)"),
    (12.0, 6.0, 800.0, 0.05, "Close but not enough distance (should fail)"),
    (11.0, 5.0, 1250.0, 0.28, "Near boundary (progress=0.28)"),
    (11.0, 5.0, 1250.0, 0.32, "Just over boundary (progress=0.32, should fail)"),
]

for car_x, car_y, cum_dist, progress, description in test_cases:
    result = check_lap_completion(
        car_x, car_y, start_x, start_y,
        cum_dist, progress, 0  # lap_count = 0 (missed)
    )
    dist = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)
    status = "✅" if result else "❌"
    print(f'{status} {description}')
    print(f'   pos=({car_x},{car_y}), dist={dist:.1f}m, cum={cum_dist}m, prog={progress:.2f}')

print('\n' + '═' * 70)
print('SUMMARY')
print('═' * 70)
print('\nThe fix adds FALLBACK B that detects laps when:')
print('  • Traveled >= 1200m (full lap distance)')
print('  • Within 25m of start position')
print('  • Progress < 0.3 (indicates wraparound)')
print('\nThis catches cases where the reward function failed to')
print('increment lap_count when progress wrapped 0.98 → 0.05')
