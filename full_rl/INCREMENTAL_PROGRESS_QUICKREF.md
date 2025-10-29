# 🏁 Incremental Progress Tracking - Quick Reference

## Core Algorithm (3 Lines)

```python
forward_diff = cur_idx - prev_idx
if forward_diff > 0:
    progress_delta = forward_diff / num_waypoints
elif backward_jump > num_waypoints * 0.5 and prev_progress >= lap_count + 0.95:
    lap_count += 1; progress_delta = (num_waypoints - prev_idx + cur_idx) / num_waypoints
else:
    progress_delta = 0.0
```

---

## Decision Tree

```
Start
  │
  ├─ Find cur_idx (closest waypoint)
  │
  ├─ Calculate forward_diff = cur_idx - prev_idx
  │
  ├─ forward_diff > 0?
  │   ├─ YES → progress_delta = forward_diff / num_waypoints ✅
  │   │
  │   └─ NO → backward_jump = prev_idx - cur_idx
  │           │
  │           ├─ backward_jump > 50% track?
  │           │   ├─ YES → prev_progress >= lap_count + 0.95?
  │           │   │   ├─ YES → Lap complete! 🎉
  │           │   │   │         lap_count += 1
  │           │   │   │         progress_delta = wrap distance
  │           │   │   │
  │           │   │   └─ NO → False positive (spawn near finish) ❌
  │           │   │            progress_delta = 0.0
  │           │   │
  │           │   └─ NO → Small backward motion ⏸️
  │           │            progress_delta = 0.0
  │           │
  │           └─ Update: cumulative_progress += progress_delta
  │                     prev_idx = cur_idx
  │
  └─ Return: (reward, cumulative_progress, cur_idx, lap_count)
```

---

## Key Variables

| Variable | Type | Description | Initial Value |
|----------|------|-------------|---------------|
| `prev_idx` | int | Previous closest waypoint | `find_closest(spawn)` |
| `cur_idx` | int | Current closest waypoint | Updated each step |
| `cumulative_progress` | float | Total progress (can exceed 1.0) | `0.0` |
| `lap_count` | int | Completed laps | `0` |
| `progress_delta` | float | Progress this timestep | Computed each step |

---

## Example Scenarios (500-waypoint track)

### ✅ Normal Forward
```
prev_idx: 100 → cur_idx: 110
forward_diff: +10
progress_delta: 10/500 = 0.02
lap_count: 0 (unchanged)
```

### ❌ Small Backward
```
prev_idx: 110 → cur_idx: 108
forward_diff: -2
backward_jump: 2 < 250 (50% threshold)
progress_delta: 0.0
lap_count: 0 (unchanged)
```

### 🎉 Lap Complete
```
prev_idx: 498 → cur_idx: 5
forward_diff: -493
backward_jump: 493 > 250 ✅
cumulative_progress: 0.97 >= 0.95 ✅
lap_count: 0 → 1
progress_delta: (500 - 498 + 5) / 500 = 0.014
```

### 🚫 Spawn Near Finish (No False Lap)
```
prev_idx: 495 → cur_idx: 3
forward_diff: -492
backward_jump: 492 > 250 ✅
cumulative_progress: 0.01 < 0.95 ❌
lap_count: 0 (unchanged)
progress_delta: 0.0
```

---

## Configuration

```python
# Defaults (work for all tracks)
LAP_THRESHOLD = 0.95      # 95% completion required
WRAP_THRESHOLD = 0.5      # 50% jump = finish line crossing
PROGRESS_WEIGHT = 100.0   # Reward scaling
```

---

## Integration Checklist

- [ ] Import centerline data: `pd.read_csv('centerline.csv')`
- [ ] Initialize at episode start: `prev_idx, prev_progress, lap_count = 0`
- [ ] Update in reward function: `reward, progress, idx, laps = compute_reward(...)`
- [ ] Store prev_idx after step: `prev_idx = cur_idx`
- [ ] Test with spawn near finish line

---

## Reward Function Template

```python
def compute_reward(obs, done, centerline, prev_progress, prev_idx, lap_count):
    if done:
        return -1.0, prev_progress, prev_idx, lap_count
    
    # Find closest waypoint
    car_x, car_y = obs['poses_x'][0], obs['poses_y'][0]
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    cur_idx = np.argmin(distances)
    num_waypoints = len(centerline)
    
    # Incremental progress tracking
    forward_diff = cur_idx - prev_idx
    progress_delta, new_lap_count = 0.0, lap_count
    
    if forward_diff > 0:
        progress_delta = forward_diff / num_waypoints
    elif forward_diff < 0:
        backward_jump = prev_idx - cur_idx
        if backward_jump > num_waypoints * 0.5 and prev_progress >= lap_count + 0.95:
            new_lap_count += 1
            progress_delta = (num_waypoints - prev_idx + cur_idx) / num_waypoints
    
    current_progress = prev_progress + progress_delta
    
    # Reward (progress-dominant)
    reward = progress_delta * 100.0  # Primary signal
    
    return reward, current_progress, cur_idx, new_lap_count
```

---

## Common Mistakes

### ❌ Using absolute position
```python
# WRONG
progress = cur_idx / num_waypoints  # Depends on spawn!
```

### ✅ Using incremental tracking
```python
# CORRECT
progress_delta = (cur_idx - prev_idx) / num_waypoints
cumulative_progress += progress_delta
```

---

### ❌ No lap threshold
```python
# WRONG
if backward_jump > num_waypoints * 0.5:
    lap_count += 1  # False positives on spawn!
```

### ✅ With lap threshold
```python
# CORRECT
if backward_jump > num_waypoints * 0.5 and prev_progress >= lap_count + 0.95:
    lap_count += 1  # Robust!
```

---

## Debugging Tips

### Print debug info
```python
if episode_steps % 100 == 0:
    print(f"Progress: {cumulative_progress:.2f}, Laps: {lap_count}")
    print(f"prev_idx: {prev_idx}, cur_idx: {cur_idx}, Δ: {forward_diff}")
```

### Check lap detection
```python
if new_lap_count > lap_count:
    print(f"🎉 LAP {new_lap_count} COMPLETE!")
    print(f"   Progress: {prev_progress:.3f} → {current_progress:.3f}")
```

---

## Testing Command

```bash
cd /home/ethan/F1Tenth/full_rl
python3 incremental_progress_tracker.py
```

Expected: ✅ ALL TESTS PASSED

---

## Files

| File | Purpose |
|------|---------|
| `incremental_progress_tracker.py` | Standalone module + tests |
| `td3/main.py` | TD3 implementation |
| `INCREMENTAL_PROGRESS_GUIDE.md` | Full documentation |
| `INCREMENTAL_PROGRESS_QUICKREF.md` | This file |

---

**Version:** 1.0  
**Last Updated:** October 29, 2025  
**Status:** ✅ Production Ready
