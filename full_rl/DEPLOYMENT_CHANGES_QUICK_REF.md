# Deployment Code Changes - Quick Reference

## State Vector Comparison

### OLD (TD3)
```
State dimension: 1084
- LiDAR: 1080 beams
- Dynamics: 4 features
  - vx (normalized)
  - yaw_rate (normalized)
  - prev_steering (normalized)
  - prev_speed (normalized)
```

### NEW (TD3 & SAC)
```
State dimension: 727
- LiDAR: 720 beams (downsampled from 1080)
- Dynamics: 7 features
  - vx (normalized [0,1])
  - yaw_rate (normalized [0,1])
  - rel_heading (normalized [0,1]) ← NEW
  - curr_steering (normalized [0,1]) ← NEW
  - curr_speed (normalized [0,1]) ← NEW
  - prev_steering (normalized [0,1])
  - prev_speed (normalized [0,1])
```

## Speed Range Comparison

| Parameter | OLD | NEW |
|-----------|-----|-----|
| Training Max Speed | 6.0 m/s | **8.0 m/s** |
| vx Normalization | `(vx - 1.0) / 5.0` | `(vx - 1.0) / 7.0` |
| Speed Action Range | [1.0, 6.0] | **[1.0, 8.0]** |
| Deployment Safety Limit | 2.0 m/s (TD3) | **3.0 m/s** (both) |

## LiDAR Processing Comparison

### OLD
```python
ranges = np.array(scan_msg.ranges)  # 1080 values
ranges = np.clip(ranges, 0.259861, 30.040707)
ranges = (ranges - 0.259861) / (30.040707 - 0.259861)
# Result: 1080 normalized values
```

### NEW
```python
ranges = np.array(scan_msg.ranges)  # 1080 values
ranges = np.clip(ranges, 0.259861, 30.040707)

# DOWNSAMPLE: 1080 → 720
if len(ranges) == 1080:
    indices = np.arange(0, 1080, 1.5).astype(int)
    ranges = ranges[indices]

ranges = (ranges - 0.259861) / (30.040707 - 0.259861)
# Result: 720 normalized values (33% reduction)
```

## Action Tracking Comparison

### OLD (TD3)
```python
self.last_action = np.array([0.0, 0.0])  # [steering, speed]
# Updated after each action
```

### NEW (TD3 & SAC)
```python
self.last_action = np.array([0.0, 4.5])  # [steering, speed]
# Initial speed: 4.5 m/s (mid-range)
# Updated with actual commanded values (not raw model output)
```

## Model Architecture Match

Both deployment drivers now match the exact training architecture:

```
INPUT: 727 dimensions
├── LiDAR encoder (720 → 512 features)
│   └── 4-stage 1D CNN with adaptive pooling
├── Dynamics encoder (7 → 16 features)
│   └── 2-layer MLP
└── Fusion (528 → 64 → 32 → 2 actions)
    └── LayerNorm + tanh scaling

OUTPUT: 2 actions
├── Steering: [-0.8, 0.8] rad
└── Speed: [1.0, 8.0] m/s
```

## Key Improvements

1. **Faster Processing**: 33% reduction in LiDAR data (1080→720)
2. **Higher Speed**: 33% increase in max speed (6.0→8.0 m/s)
3. **Better State**: Added relative heading and current action tracking
4. **Consistent Architecture**: Both TD3 and SAC use identical state representation
5. **Safety First**: Conservative 3.0 m/s limit for initial testing

## Testing Checklist

- [ ] Model checkpoint loaded successfully
- [ ] State vector is exactly 727 dimensions
- [ ] LiDAR downsamples to 720 beams
- [ ] All dynamics values normalized to [0, 1]
- [ ] Actions output in correct ranges
- [ ] Speed clipped to 3.0 m/s safety limit
- [ ] Previous actions tracked correctly
- [ ] ROS message synchronization working (±50ms)

## Next Steps

1. **Test in simulation** with new deployment code
2. **Verify state vector dimensions** match training
3. **Check action outputs** are reasonable
4. **Test safety speed limit** (3.0 m/s)
5. **Implement centerline tracking** for rel_heading
6. **Gradually increase speed** after stability confirmed
7. **Deploy to real car** with emergency stop ready
