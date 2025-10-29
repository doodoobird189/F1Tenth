#!/usr/bin/env python3
"""
Test lap completion logic independently
"""

def test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len=500):
    """Simulate the lap completion logic from compute_reward_research"""
    
    forward_diff = cur_idx - prev_idx
    progress_delta = 0.0
    new_lap_count = lap_count
    
    print(f"\n{'='*60}")
    print(f"Testing: prev_idx={prev_idx}, cur_idx={cur_idx}")
    print(f"  prev_progress={prev_progress:.3f}, lap_count={lap_count}")
    print(f"  forward_diff={forward_diff}")
    
    if forward_diff > 0:
        # Normal forward movement
        progress_delta = forward_diff / centerline_len
        print(f"  ✓ Forward movement: progress_delta={progress_delta:.4f}")
    elif forward_diff < 0:
        # Check for lap completion (wraparound at finish line)
        backward_jump = prev_idx - cur_idx
        print(f"  Backward movement detected: jump={backward_jump}")
        
        if backward_jump > centerline_len * 0.5:
            print(f"  ✓ Large negative jump detected (>{centerline_len * 0.5})")
            print(f"    🔍 Finish line crossed!")
            
            # FIXED: Check if we've driven at least 95% of a lap since last lap completion
            required_progress = lap_count + 0.95
            print(f"    Validation: prev_progress={prev_progress:.3f} >= {required_progress:.3f}?")
            
            if prev_progress >= required_progress:
                print(f"    ✅ VALIDATION PASSED!")
                new_lap_count += 1
                progress_delta = (centerline_len - prev_idx + cur_idx) / centerline_len
                print(f"    LAP INCREMENT: {lap_count} → {new_lap_count}")
                print(f"    progress_delta across finish: {progress_delta:.4f}")
            else:
                print(f"    ❌ VALIDATION FAILED: prev_progress={prev_progress:.3f} < {required_progress:.3f}")
                print(f"    No lap credit given")
        else:
            print(f"  ✗ Small backward jump (≤{centerline_len * 0.5}), no progress")
    
    current_progress = prev_progress + progress_delta
    print(f"  Result: current_progress={current_progress:.3f} ({current_progress*100:.1f}%)")
    print(f"  Result: new_lap_count={new_lap_count}")
    
    return current_progress, new_lap_count, progress_delta


print("=" * 60)
print("LAP COMPLETION LOGIC TEST")
print("=" * 60)

# Test Case 1: Normal progression through the lap
print("\n🧪 TEST CASE 1: Normal forward progression through full lap")
print("Simulating a realistic lap where agent accumulates progress...")

prev_progress = 0.0
lap_count = 0
centerline_len = 500

# Simulate agent starting at waypoint 0 and driving through lap
print("Starting at waypoint 0...")
prev_idx = 0

# Drive to 30%
cur_idx = 150
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)
prev_idx = cur_idx

# Drive to 60%
cur_idx = 300
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)
prev_idx = cur_idx

# Drive to 90%
cur_idx = 450
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)
prev_idx = cur_idx

# Drive to 97%
cur_idx = 485
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)
prev_idx = cur_idx

# Cross finish line: jump from 497 to 5
print("\n🏁 CROSSING FINISH LINE")
prev_idx = 497
cur_idx = 5
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)
prev_idx = cur_idx

# Continue after finish line - should NOT increment again
print("\n📍 After lap completion, continue driving...")
cur_idx = 50
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)
prev_idx = cur_idx

# Try to cross finish line AGAIN - should this increment?
print("\n🏁 SECOND LAP ATTEMPT")
prev_idx = 495
cur_idx = 10
prev_progress, lap_count, delta = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)

# Test Case 2: Spawn near finish line
print("\n\n🧪 TEST CASE 2: Spawn near finish, try to cheat")
print("Agent spawns at 99%, moves backward then forward...")

prev_progress = 0.0
lap_count = 0

# Spawn at 99%
prev_idx = 495
cur_idx = 493  # Move backward
prev_progress, lap_count, _ = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)

# Move forward but not enough progress
prev_idx = 493
cur_idx = 497
prev_progress, lap_count, _ = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)

# Try to cross finish line without 95% progress
print("\n🏁 ATTEMPT TO CROSS FINISH LINE (should fail validation)")
prev_idx = 497
cur_idx = 5
prev_progress, lap_count, _ = test_lap_logic(prev_idx, cur_idx, prev_progress, lap_count, centerline_len)

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)
