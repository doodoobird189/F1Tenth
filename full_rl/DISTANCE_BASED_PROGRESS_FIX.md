# Distance-Based Progress Tracking Fix - FINAL

**Date:** October 29, 2025  
**Issue:** Progress tracking 3.5x slower than expected (8000 steps for 50% vs 2280 expected)  
**Root Cause:** Integer waypoint indices only change every ~6 steps, so 83% of steps had `forward_diff = 0`

## The Problem

### Original Logic (Waypoint-Based)
```python
cur_idx = np.argmin(distances)  # Integer waypoint index
forward_diff = cur_idx - prev_idx

if forward_diff >= 0:
    progress_delta = forward_diff  # Only counts when cur_idx changes!
```

**At 8 m/s:**
- Distance per step: 0.08m
- Waypoints per step: 0.08m / 0.456m = 0.175
- Steps to cross 1 waypoint: ~6 steps
- Result: 5 out of 6 steps have `forward_diff = 0` → **NO PROGRESS ADDED**

**Observed:** Only 28.5% of steps counted → 3.5x slower than expected

## The Fix

### New Logic (Distance-Based)
```python
# Track actual Euclidean distance traveled
if prev_x is not None and prev_y is not None:
    distance_traveled = np.sqrt((car_x - prev_x)**2 + (car_y - prev_y)**2)
    progress_delta_normalized = distance_traveled / track_length
    
    # Safety guard for teleports/resets only
    if distance_traveled > 0.2:  # meters (~2.5x max expected)
        progress_delta_normalized = 0.0
```

**Result:** Every step now contributes fractional progress, even when `cur_idx` doesn't change

## Key Insight: MAX_DELTA_PER_STEP No Longer Needed ✅

**Q: Why remove `MAX_DELTA_PER_STEP`?**

With distance-based progress:
- Progress is naturally bounded by **physical distance** traveled
- At 8 m/s, 0.01s timestep: max possible = 0.08m per step
- This automatically equals 0.08/356 = 0.022% progress per step
- **No artificial clamp needed** - physics provides the limit!

**Old waypoint-based logic needed it because:**
- Random spawn near finish → `cur_idx` jump of 100+ waypoints
- Needed `MAX_DELTA_PER_STEP = 10` to prevent false progress

**Distance-based logic doesn't need it because:**
- Random spawn → `prev_x, prev_y = None` → progress = 0 ✓
- Teleport/reset → `distance > 0.2m` guard catches it ✓
- Normal fast movement → naturally limited by timestep × speed ✓

**We only keep:**
- `MAX_PHYSICAL_DISTANCE = 0.2m` - Detects resets/teleports (not a clamp, a guard)

## Changes Required

### 1. Function Signature
```python
# OLD:
def compute_reward_research(obs, done, centerline, prev_progress, prev_idx, lap_count=0,
                           current_action=None, prev_action=None, episode_start_progress=0.0):

# NEW:
def compute_reward_research(obs, done, centerline, prev_progress, prev_idx, lap_count=0,
                           current_action=None, prev_action=None, episode_start_progress=0.0, 
                           prev_x=None, prev_y=None):
```

### 2. Progress Tracking Logic
Replace lines ~872-914 in `compute_reward_research()`:

```python
# ═══════════════════════════════════════════════════════════════════════
# 🏁 DISTANCE-BASED FRACTIONAL PROGRESS TRACKING
# ═══════════════════════════════════════════════════════════════════════
AVG_WAYPOINT_SPACING = 0.456  # meters (BrandsHatch)
track_length = num_waypoints * AVG_WAYPOINT_SPACING

progress_delta = 0.0  # Distance in meters
progress_delta_normalized = 0.0  # Fraction of lap
new_lap_count = lap_count

if prev_x is not None and prev_y is not None:
    # Calculate Euclidean distance traveled
    distance_traveled = np.sqrt((car_x - prev_x)**2 + (car_y - prev_y)**2)
    progress_delta = distance_traveled
    progress_delta_normalized = distance_traveled / track_length
    
    # Safety guard: Detect teleports/resets (not an artificial clamp)
    # Progress is naturally bounded by physical distance (timestep × speed)
    MAX_PHYSICAL_DISTANCE = 0.2  # meters (~2.5x max expected at 8 m/s)
    if distance_traveled > MAX_PHYSICAL_DISTANCE:
        # Reset detected (random spawn, collision reset, etc.)
        progress_delta = 0.0
        progress_delta_normalized = 0.0
    
    # Check lap completion using waypoint wrap-around
    forward_diff = cur_idx - prev_idx
    if forward_diff < 0:
        backward_jump = abs(forward_diff)
        if backward_jump > num_waypoints * 0.5:
            lap_progress = prev_progress - lap_count
            if lap_progress >= 0.95:
                new_lap_count += 1

current_progress = lap_count + np.clip((prev_progress - lap_count) + progress_delta_normalized, 0.0, 1.0)
```

### 3. Reward Calculation
Update progress reward to use distance instead of waypoints:

```python
# OLD:
r_prog = progress_delta * (400.0 / num_waypoints)

# NEW:
r_prog = progress_delta * (400.0 / track_length)
```

### 4. Position Tracking
Initialize at episode start:

```python
car_x_start = obs.get('poses_x', [0.0])[0]
car_y_start = obs.get('poses_y', [0.0])[0]
prev_x = car_x_start
prev_y = car_y_start
```

Update after each step:

```python
reward, current_progress, cur_idx, new_lap_count = compute_reward(
    next_obs, done, centerline, prev_progress, prev_idx, lap_count, 
    action, current_action, episode_start_progress, prev_x, prev_y)

# Update position
prev_x = next_obs.get('poses_x', [0.0])[0]
prev_y = next_obs.get('poses_y', [0.0])[0]
```

## Expected Results

**Before Fix:**
- 8000 steps to 50% progress (3.5x slower)
- Only 28.5% of steps counting
- Effective speed: 2.23 m/s (vs actual 7.8 m/s)

**After Fix:**
- **~2280 steps to 50% progress** (matches physics!)
- 100% of steps count (fractional progress)
- Effective speed: 7.8 m/s ✓

## Files Modified

✅ **SAC:** `/home/ethan/F1Tenth/full_rl/sac/main.py`
- Function signature updated
- Progress tracking replaced with distance-based
- Position tracking added
- Reward calculation updated

⏳ **TD3:** `/home/ethan/F1Tenth/full_rl/td3/main.py`
- Apply same changes as SAC

## Validation

Run test to confirm:
```bash
python3 test_progress_tracking.py
```

Expected: Test 7 error should drop from 6.46% to <1%

---

**Status:** SAC COMPLETE ✅ | TD3 PENDING ⏳
