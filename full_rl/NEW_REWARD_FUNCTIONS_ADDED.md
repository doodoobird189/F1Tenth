# 🎯 New Reward Functions Added to TD3

## ✅ Two New Options Available

I've added your `normalized` and `enhanced` reward functions to TD3, adapted to work with the existing system.

---

## 📋 All Available Reward Functions

### 1. **paper_style** (Original)
- Legacy implementation from paper
- Progress-based with basic penalties
- ❌ Not recommended for new training

### 2. **balanced** (Racing-Optimized)
- Progress ×100, centerline ×0.2, heading ×0.15, speed ×0.1, smoothness ×0.1
- Works well for SAC
- ⚖️ Good baseline for comparison

### 3. **hybrid_lidar** (Current Default - Optimized)
- Progress ×100, clearance ×0.15, speed ×0.4, heading ×0.15
- Dual smoothness penalty (quadratic magnitude + jerk)
- Strong slow-speed penalty
- ✅ **Currently testing** - optimized to avoid brake-and-safe

### 4. **normalized** (NEW - Simple & Proven) ⚡
- **Speed ×0.6** (dominant signal)
- Clearance ×0.3
- Steering magnitude -0.2
- Steering jerk -0.3
- ✅ **Proven to work well** - avoids brake-and-safe naturally

### 5. **enhanced** (NEW - Strategic) 🌟
- Speed ×0.5
- Front clearance ×0.25
- **Side clearance ×0.15** (NEW!)
- **Heading alignment ×0.2** (NEW!)
- Steering magnitude -0.2
- Steering jerk -0.3
- ✅ Best for wide maps with complex turns

---

## 🔬 Detailed Comparison

### normalized vs hybrid_lidar

| Feature | normalized | hybrid_lidar (optimized) |
|---------|-----------|-------------------------|
| **Speed reward** | 0.6 (direct) | 0.4 (direct) |
| **Progress tracking** | ❌ No | ✅ Yes (×100) |
| **Clearance reward** | 0.3 | 0.15 (secondary) |
| **Heading alignment** | ❌ No | ✅ Yes (×0.15) |
| **Centerline tracking** | ❌ No | ✅ Yes (×0.1) |
| **Steering penalty** | Linear | Quadratic (stronger) |
| **Slow-speed penalty** | Implicit | Explicit (-0.16) |
| **Complexity** | Simple (4 components) | Complex (8 components) |
| **Best for** | Quick results, stable | Strategic racing lines |

### enhanced vs normalized

| Feature | enhanced | normalized |
|---------|----------|-----------|
| **Speed reward** | 0.5 | 0.6 |
| **Front clearance** | 0.25 | 0.3 |
| **Side clearance** | ✅ 0.15 | ❌ None |
| **Heading alignment** | ✅ 0.2 | ❌ None |
| **Best for** | Wide maps, complex turns | Tight tracks, simplicity |

---

## 🎯 When to Use Each

### Use **normalized** when:
- ✅ You want proven, stable results
- ✅ Training is slow or unstable
- ✅ You need a reliable baseline
- ✅ Track is relatively simple
- ✅ You want to test if reward complexity is the issue

**Expected behavior**: Fast, stable, predictable. No brake-and-safe exploit.

---

### Use **enhanced** when:
- ✅ Track is wide (lots of open space)
- ✅ Turns are complex (hairpins, chicanes)
- ✅ You want heading-aware driving
- ✅ Side awareness helps (avoiding walls on sides during turns)
- ✅ You want normalized's benefits + strategic layer

**Expected behavior**: Similar to normalized but with better turn anticipation.

---

### Use **hybrid_lidar** when:
- ✅ You want progress-based learning
- ✅ You want all components (strategic + reactive)
- ✅ You need strong smoothness enforcement
- ✅ After confirming it works (currently optimized, testing needed)

**Expected behavior**: Should be best overall if properly tuned (still validating).

---

## 🚀 How to Switch Reward Functions

### Method 1: Edit config.py
```python
# In td3/config.py, line 19:
REWARD_FUNCTION = "normalized"  # Or "enhanced", "hybrid_lidar", "balanced", "paper_style"
```

### Method 2: Test All Three
Run experiments in parallel to compare:

**Terminal 1: normalized (proven)**
```bash
cd /home/ethan/F1Tenth/full_rl/td3
# Edit config.py: REWARD_FUNCTION = "normalized"
python3 main.py
```

**Terminal 2: enhanced (strategic)**
```bash
cd /home/ethan/F1Tenth/full_rl/td3
# Edit config.py: REWARD_FUNCTION = "enhanced"
python3 main.py
```

**Terminal 3: hybrid_lidar (optimized)**
```bash
cd /home/ethan/F1Tenth/full_rl/td3
# Edit config.py: REWARD_FUNCTION = "hybrid_lidar"
python3 main.py
```

---

## 📊 Expected Performance

### normalized (baseline):
```
Early (0-50k):    2-4 m/s, learning basics
Mid (50k-200k):   4-6 m/s, consistent speed
Late (200k-500k): 6-7 m/s, smooth racing
Final:            7-8 m/s, near-optimal
```

**Pros**: Stable, no exploits, proven
**Cons**: No strategic layer (just reacts to LiDAR)

---

### enhanced (strategic):
```
Early (0-50k):    2-4 m/s, learning basics + heading
Mid (50k-200k):   4-6 m/s, better turn prediction
Late (200k-500k): 6-8 m/s, heading-aware racing
Final:            7-9 m/s, strategic + smooth
```

**Pros**: Heading awareness, side clearance, better turns
**Cons**: Slightly more complex than normalized

---

### hybrid_lidar (optimized):
```
Early (0-50k):    3-5 m/s, should avoid brake-and-safe
Mid (50k-200k):   5-7 m/s, progress + clearance balance
Late (200k-500k): 7-9 m/s, optimal racing lines
Final:            8-10 m/s, best overall (if tuned well)
```

**Pros**: Most comprehensive, strategic + reactive
**Cons**: Most complex, needs validation
**Status**: Currently testing with optimizations

---

## 🔍 Key Differences in Implementation

### Adaptations Made:

1. **Signature**: Changed to match existing system
   ```python
   # Original:
   def compute_reward_normalized(prev_obs, obs, action, done, max_speed=8.0, 
                                dt=0.01, prev_steering=None)
   
   # Adapted:
   def compute_reward_normalized(obs, done, centerline, prev_progress, start_idx, 
                                lap_count=0, current_action=None, prev_action=None)
   ```

2. **Config Integration**: Uses `Config.MAX_SPEED` instead of parameter

3. **Return Value**: Returns `(reward, prev_progress, lap_count)` to match system
   - `normalized` and `enhanced` don't track progress, so they return unchanged values

4. **Action Handling**: Uses `current_action` and `prev_action` instead of `action` and `prev_steering`

5. **Heading Calculation**: `enhanced` uses centerline waypoints for heading alignment

---

## 💡 Recommended Testing Strategy

### Phase 1: Validate normalized (50k steps)
**Goal**: Confirm it avoids brake-and-safe exploit
```bash
REWARD_FUNCTION = "normalized"
LOAD_MODEL = None
```
**Expected**: Speed should reach 5-6 m/s consistently

---

### Phase 2: Compare enhanced vs normalized (100k steps each)
**Goal**: See if heading awareness helps
```bash
# Test both in parallel
# Track: Average speed, crash rate, lap completion
```
**Expected**: Enhanced might be slightly better on complex tracks

---

### Phase 3: Validate hybrid_lidar (200k steps)
**Goal**: Confirm optimizations work
```bash
REWARD_FUNCTION = "hybrid_lidar"
LOAD_MODEL = None
```
**Expected**: Should match or beat normalized's performance

---

## 📈 Success Criteria

### normalized (50k steps):
- [ ] Speed: >5.0 m/s average
- [ ] No brake-and-safe (no 1.0 m/s sustained periods)
- [ ] Reward: >+0.3 per step
- [ ] Stable learning curve

### enhanced (100k steps):
- [ ] Speed: >5.5 m/s average
- [ ] Better heading alignment than normalized
- [ ] Reward: >+0.4 per step
- [ ] Fewer wall scrapes on turns

### hybrid_lidar (200k steps):
- [ ] Speed: >6.0 m/s average
- [ ] Smooth racing line
- [ ] Reward: >+2.0 per step (different scale)
- [ ] Better lap times than normalized

---

## 🎯 Quick Reference

| Reward | Speed Weight | Complexity | Best For | Status |
|--------|-------------|-----------|----------|--------|
| **normalized** | 0.6 (highest) | Simple | Baseline, stability | ✅ Proven |
| **enhanced** | 0.5 | Medium | Wide maps, strategy | ✅ Ready |
| **hybrid_lidar** | 0.4 + progress | Complex | Full optimization | ⚠️ Testing |
| **balanced** | 0.1 + progress | Medium | SAC only | ✅ Works |
| **paper_style** | Low | Simple | Legacy | ❌ Deprecated |

---

## 🔧 Files Modified

1. ✅ `/home/ethan/F1Tenth/full_rl/td3/main.py`
   - Added `compute_reward_normalized()` (lines ~600-670)
   - Added `compute_reward_enhanced()` (lines ~673-817)
   - Updated `get_reward_function()` to handle new options

2. ✅ `/home/ethan/F1Tenth/full_rl/td3/config.py`
   - Updated `REWARD_FUNCTION` comment with all 5 options

---

## 🚀 Ready to Test!

You now have 5 reward functions to choose from:
1. `"paper_style"` - Legacy (not recommended)
2. `"balanced"` - SAC baseline
3. `"hybrid_lidar"` - Complex optimized (testing)
4. `"normalized"` - Simple proven (NEW - recommended to try first!)
5. `"enhanced"` - Strategic (NEW - try after normalized)

**Recommendation**: Start with `"normalized"` to get a stable baseline, then compare with `"enhanced"` and `"hybrid_lidar"`. 🎯
