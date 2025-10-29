# Evaluation Update: F1Tenth Lap-Based Completion

## Summary
Updated both SAC and TD3 evaluation functions to use the F1Tenth environment's native lap counting system instead of progress-based lap detection.

## Key Changes

### 1. **Lap Completion Detection**
- **Before**: Used progress threshold (95%) to detect lap completion
- **After**: Use F1Tenth's `obs['lap_counts'][0]` directly
- **Why**: More reliable and matches real-world deployment

### 2. **Starting Position**
- **Always** start at the beginning of centerline (`reset_env_start_centerline()`)
- **Ensures**: Consistent evaluation across all runs

### 3. **Evaluation Loop**
- **Before**: Fixed number of episodes per map (2 episodes, unknown lap count)
- **After**: Single evaluation per map running until target laps completed
- **Default**: 2 laps per map (configurable via `laps_per_item` parameter)
- **Timeout**: 15,000 steps (safety limit, should complete well before)

### 4. **Termination Conditions**
1. ✅ **Success**: Complete target laps (`env_lap_count >= target_laps`)
2. ❌ **Crash**: Collision detected (`done or truncated`)
3. ⏱️ **Timeout**: Safety limit reached (15,000 steps)

### 5. **Results Tracking**
Per-map results now include:
- `reward`: Total reward accumulated
- `laps_completed`: Actual laps finished
- `target_laps`: Target to achieve
- `crashes`: Whether crashed
- `success`: Boolean (completed target laps)

## Code Location

**SAC**: `/home/ethan/F1Tenth/full_rl/sac/main.py`
- Function: `evaluate_policy(agent, laps_per_item=2)`
- Lines: ~1135-1243

**TD3**: `/home/ethan/F1Tenth/full_rl/td3/main.py`
- Function: `evaluate_policy(agent, laps_per_item=2)`
- Lines: ~1152-1260

## Example Output

```
🎯 Evaluating policy...
  📊 Evaluation Results (2 laps per map):
    ✓ BrandsHatch: 125.3 reward, 2/2 laps
    ✗ Spielberg: 87.1 reward, 1/2 laps
    ✓ Nuerburgring: 142.7 reward, 2/2 laps
  📊 Overall: 118.4 avg reward, 5/6 total laps
```

Status symbols:
- ✓ = Successfully completed target laps
- ✗ = Failed (crashed or timeout)

## Technical Details

### Environment Lap Count Access
```python
# F1Tenth provides lap_counts in observation
env_lap_count = next_obs.get('lap_counts', [0])[0]  # Index 0 = ego agent

# Check if target reached
if env_lap_count >= target_laps:
    map_laps = target_laps
    break
```

### Evaluation Flow
```
For each map in [BrandsHatch, Spielberg, Nuerburgring]:
  1. Create environment with map
  2. Reset to start of centerline
  3. Run until:
     - Complete 2 laps (SUCCESS) ✓
     - Crash (FAILURE) ✗
     - Timeout at 15k steps (FAILURE) ⏱️
  4. Record results
  
Return average reward across all maps
```

## Advantages

1. **Reliability**: F1Tenth's lap counter is authoritative and tested
2. **Consistency**: Always start at same position (beginning of centerline)
3. **Clarity**: Clear success/failure criteria per map
4. **Flexibility**: Configurable lap count (default 2)
5. **Realism**: Matches deployment scenario (complete full laps)

## Testing

Run test script to verify logic:
```bash
cd /home/ethan/F1Tenth/full_rl
python3 test_eval_lap_based.py
```

## Migration Notes

### Before (Old System)
```python
# Progress-based lap detection
if prev_progress_eval < 0.95 and current_progress_eval >= 0.95:
    map_laps += 1

# Multiple episodes per map
for _ in range(episodes_per_map):
    # ... run for max 7000 steps
```

### After (New System)
```python
# F1Tenth lap count detection
env_lap_count = next_obs.get('lap_counts', [0])[0]
if env_lap_count >= target_laps:
    map_laps = target_laps
    break

# Single evaluation per map (until target laps)
while step < max_steps:
    # ... run until 2 laps OR crash
```

## Impact on Training

- **Training loop**: Unchanged (still uses progress-based mastery for curriculum)
- **Evaluation**: Now uses F1Tenth lap counts (more accurate)
- **Reward calculation**: Unchanged (still uses incremental progress for r_prog component)

This separation ensures:
- Training gets fine-grained progress feedback for learning
- Evaluation uses authoritative lap completion for benchmarking
