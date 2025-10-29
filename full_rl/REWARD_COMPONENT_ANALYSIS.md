# Reward Component Analysis - Progress Dominance Check

**Date:** October 29, 2025  
**Context:** Verifying that progress reward maintains 70-80% dominance in total reward

---

## 🎯 Current Reward Components

### Component Ranges (from code)

| Component | Formula | Range | Target % |
|-----------|---------|-------|----------|
| **Progress** | `progress_delta × (400 / track_length)` | 0.0 → ? | 70-80% |
| **Heading** | `0.02 × cos(Δθ)` | -0.02 → +0.02 | ~10% |
| **Speed** | `0.02 × v_norm × cos(Δθ)` | -0.02 → +0.02 | ~10% |
| **Smoothness** | `-0.05 × (Δsteer² + Δspeed²)` | -0.05 → 0.0 | 2-5% |
| **TOTAL** | Sum of all components | ? → ? | 100% |

---

## 📊 Detailed Analysis

### Progress Reward Calculation

**Formula:**
```python
r_prog = progress_delta * (400.0 / track_length)
```

**Where:**
- `progress_delta` = Euclidean distance traveled (meters)
- `track_length` = Total track length (meters)

**At 8 m/s (MAX_SPEED):**
- Distance per step: `8.0 × 0.01 = 0.08m`

**BrandsHatch (356.1m):**
```
r_prog = 0.08 × (400 / 356.1) = 0.0898 ≈ 0.09
```

**Spielberg (~4,300m):**
```
r_prog = 0.08 × (400 / 4300) = 0.0074 ≈ 0.0074
```

---

## ⚠️ PROBLEM DETECTED: Progress Reward TOO WEAK!

### Scenario 1: BrandsHatch (356m track)

**At 8 m/s (maximum speed):**

| Component | Value | % of Total |
|-----------|-------|------------|
| Progress | +0.09 | **69%** ✅ |
| Heading | +0.02 (best case) | 15% |
| Speed | +0.02 (best case) | 15% |
| Smoothness | 0.0 (best case) | 0% |
| **TOTAL** | **+0.13** | **100%** |

**✅ BrandsHatch is OK** - Progress dominates at 69%

---

### Scenario 2: Spielberg (4,300m track) - PROBLEM!

**At 8 m/s (maximum speed):**

| Component | Value | % of Total |
|-----------|-------|------------|
| Progress | +0.0074 | **16%** ❌ |
| Heading | +0.02 (best case) | 43% |
| Speed | +0.02 (best case) | 43% |
| Smoothness | 0.0 (best case) | 0% |
| **TOTAL** | **+0.047** | **100%** |

**❌ CRITICAL ISSUE:** Progress only 16% of reward on long tracks!
- Heading + Speed (86%) dominate over progress (16%)
- This completely breaks the reward balance
- Agent will optimize for alignment/speed, NOT lap completion

---

### Scenario 3: BrandsHatch at 4 m/s (moderate speed)

**At 4 m/s (half speed):**

| Component | Value | % of Total |
|-----------|-------|------------|
| Progress | +0.045 | **53%** ⚠️ |
| Heading | +0.02 (best case) | 24% |
| Speed | +0.01 (half speed) | 12% |
| Smoothness | -0.01 (typical) | 12% |
| **TOTAL** | **+0.065** | **100%** |

**⚠️ Marginal** - Progress at 53% (target: 70-80%)

---

### Scenario 4: Worst Case (any track, slow + misaligned)

**At 2 m/s, poor heading:**

| Component | Value | % of Total |
|-----------|-------|------------|
| Progress | +0.01-0.02 | ~20-30% ❌ |
| Heading | -0.02 (worst) | 20-30% |
| Speed | -0.01 (low + misaligned) | 10-20% |
| Smoothness | -0.05 (oscillating) | 40-60% |
| **TOTAL** | **-0.06 to +0.01** | **100%** |

**❌ BROKEN:** Smoothness penalty dominates, not progress!

---

## 🔍 Root Cause Analysis

### Why Progress is Too Weak

**The Problem:**
```python
r_prog = progress_delta * (400.0 / track_length)
```

**BrandsHatch (356m):**
```
multiplier = 400 / 356 = 1.12 ✅
```

**Spielberg (4300m):**
```
multiplier = 400 / 4300 = 0.093 ❌ (12x weaker!)
```

**At 8 m/s:**
- BrandsHatch: `0.08 × 1.12 = 0.09` ✅
- Spielberg: `0.08 × 0.093 = 0.0074` ❌

**The multiplier `400.0` was tuned for BrandsHatch!**
- It works for 356m tracks
- It's 12x too weak for 4300m tracks

---

## 🔧 Solution: Scale-Invariant Progress Reward

### Goal
Make progress reward **70-80% of total reward** regardless of:
- Track length (356m or 4300m)
- Speed (2 m/s or 8 m/s)
- Alignment (good or poor heading)

### Option 1: Absolute Progress Multiplier (Track-Independent)

**Concept:** Make progress reward a fixed value per step at max speed

```python
# Target: 0.09 reward at 8 m/s on ANY track
# At 8 m/s: distance_per_step = 0.08m
# Target: 0.09 / 0.08 = 1.125 multiplier

r_prog = progress_delta * 1.125  # Fixed multiplier
```

**Results:**

| Track | Speed | Distance | r_prog | % of Total |
|-------|-------|----------|--------|------------|
| BrandsHatch | 8 m/s | 0.08m | 0.09 | 69% ✅ |
| Spielberg | 8 m/s | 0.08m | 0.09 | 69% ✅ |
| Any track | 4 m/s | 0.04m | 0.045 | 53% ⚠️ |
| Any track | 2 m/s | 0.02m | 0.0225 | 33% ❌ |

**❌ Problem:** Progress % drops at low speeds

---

### Option 2: Speed-Normalized Progress (Velocity-Independent) ⭐ RECOMMENDED

**Concept:** Normalize by actual speed to maintain reward balance

```python
# Get current speed
vx = obs['linear_vels_x'][0]

# Target: 0.09 reward per step at ANY speed
# Normalize by fraction of max speed
speed_factor = vx / Config.MAX_SPEED  # 0.0 to 1.0

# Base progress reward
base_progress = 0.09  # Target at max speed

# Scale progress by speed (so slower = proportionally less reward)
r_prog = base_progress * speed_factor
```

**Wait, this doesn't work either!** If we scale by speed, we're just rewarding speed, not progress.

---

### Option 3: Fractional Progress Reward (Direct Scaling) ⭐⭐ BEST

**Concept:** Reward based on **fraction of lap completed**, not distance

```python
# progress_delta_normalized = distance_traveled / track_length
# This is already calculated!

# Target: Complete 1 lap = +100 reward total
# At 8 m/s on BrandsHatch: 4452 steps per lap
# Per step: 100 / 4452 = 0.0225 per step
# But we want ~0.09 per step to maintain 70%

# Scale fractional progress to target reward
PROGRESS_SCALE = 400.0  # Total reward for 1 full lap

r_prog = progress_delta_normalized * PROGRESS_SCALE
```

**Results:**

| Track | Speed | Progress/step | r_prog | % of Total |
|-------|-------|---------------|--------|------------|
| BrandsHatch (356m) | 8 m/s | 0.0225% | 0.09 | 69% ✅ |
| Spielberg (4300m) | 8 m/s | 0.0019% | 0.0074 | 16% ❌ |

**❌ Still broken!** This is what we have now!

---

### Option 4: Absolute Distance Reward (Speed-Aware) ⭐⭐⭐ RECOMMENDED

**Concept:** Reward absolute distance, but keep other components speed-aware

```python
# Reward for distance traveled (not normalized by track)
# Target: 0.09 per step at 8 m/s = 0.09 / 0.08 = 1.125 per meter
DISTANCE_SCALE = 1.125  # Reward per meter traveled

r_prog = progress_delta * DISTANCE_SCALE

# This gives:
# 8 m/s: 0.08m × 1.125 = 0.09 ✅
# 4 m/s: 0.04m × 1.125 = 0.045 ✅
# 2 m/s: 0.02m × 1.125 = 0.0225 ✅
```

**But we need to scale OTHER components by speed to maintain balance!**

```python
# Heading and speed rewards should scale with actual speed
vx = obs['linear_vels_x'][0]
speed_factor = vx / Config.MAX_SPEED  # Normalize

# Scale non-progress components by speed
r_heading = 0.02 * np.cos(delta_theta) * speed_factor
r_speed = 0.02 * vx_normalized * np.cos(delta_theta)  # Already speed-scaled
r_smooth = -0.05 * (norm_steer_change**2 + norm_speed_change**2) * speed_factor
```

**Results:**

| Track | Speed | r_prog | r_heading | r_speed | r_smooth | Total | Prog % |
|-------|-------|--------|-----------|---------|----------|-------|--------|
| Any | 8 m/s | 0.09 | 0.02 | 0.02 | 0.0 | 0.13 | **69%** ✅ |
| Any | 4 m/s | 0.045 | 0.01 | 0.01 | -0.0125 | 0.0525 | **86%** ✅ |
| Any | 2 m/s | 0.0225 | 0.005 | 0.005 | -0.00625 | 0.026 | **87%** ✅ |

**✅ This works!** Progress dominates at all speeds and all track lengths!

---

## 💡 Recommended Fix

### Update `compute_reward_research()` in both SAC and TD3:

```python
# === 1. PROGRESS REWARD (Distance-based, track-independent) ===
# Reward absolute distance traveled, not normalized by track length
# Target: ~0.09 per step at 8 m/s (70% of total reward)
DISTANCE_REWARD_SCALE = 1.125  # Reward per meter traveled

r_prog = progress_delta * DISTANCE_REWARD_SCALE
# At 8 m/s: 0.08m × 1.125 = 0.09 per step
# At 4 m/s: 0.04m × 1.125 = 0.045 per step
# At 2 m/s: 0.02m × 1.125 = 0.0225 per step

# === 2. HEADING REWARD (Speed-scaled) ===
vx = obs['linear_vels_x'][0]
speed_factor = np.clip(vx / Config.MAX_SPEED, 0.0, 1.0)

r_heading = 0.02 * np.cos(delta_theta) * speed_factor
# At 8 m/s: ±0.02
# At 4 m/s: ±0.01
# At 2 m/s: ±0.005

# === 3. SPEED REWARD (Already speed-scaled) ===
vx_normalized = vx / Config.MAX_SPEED
r_speed = 0.02 * vx_normalized * np.cos(delta_theta)
# This is already correct!

# === 4. SMOOTHNESS PENALTY (Speed-scaled) ===
if current_action is not None and prev_action is not None:
    delta_steer = current_action[0] - prev_action[0]
    delta_speed = current_action[1] - prev_action[1]
    
    max_steer_change = 2.0 * 0.8
    max_speed_change = Config.MAX_SPEED - 1.0
    
    norm_steer_change = delta_steer / max_steer_change
    norm_speed_change = delta_speed / max_speed_change
    
    r_smooth = -0.05 * (norm_steer_change**2 + norm_speed_change**2) * speed_factor
    # At 8 m/s: -0.05 max
    # At 4 m/s: -0.025 max
    # At 2 m/s: -0.0125 max
else:
    r_smooth = 0.0

# === TOTAL REWARD ===
reward = r_prog + r_heading + r_speed + r_smooth
reward = float(np.clip(reward, -1.0, 1.0))
```

---

## 📊 Verification After Fix

### BrandsHatch (356m)

| Speed | r_prog | r_head | r_speed | r_smooth | Total | Prog % |
|-------|--------|--------|---------|----------|-------|--------|
| 8 m/s | 0.09 | 0.02 | 0.02 | 0.0 | 0.13 | **69%** ✅ |
| 4 m/s | 0.045 | 0.01 | 0.01 | -0.0125 | 0.0525 | **86%** ✅ |
| 2 m/s | 0.0225 | 0.005 | 0.005 | -0.00625 | 0.026 | **87%** ✅ |

### Spielberg (4,300m)

| Speed | r_prog | r_head | r_speed | r_smooth | Total | Prog % |
|-------|--------|--------|---------|----------|-------|--------|
| 8 m/s | 0.09 | 0.02 | 0.02 | 0.0 | 0.13 | **69%** ✅ |
| 4 m/s | 0.045 | 0.01 | 0.01 | -0.0125 | 0.0525 | **86%** ✅ |
| 2 m/s | 0.0225 | 0.005 | 0.005 | -0.00625 | 0.026 | **87%** ✅ |

**✅ Perfect!** Same reward balance on ALL tracks!

---

## 🎯 Summary

### Current Implementation: ❌ BROKEN

**Problem:**
```python
r_prog = progress_delta * (400.0 / track_length)
```

- Works on BrandsHatch (356m): Progress = 69% ✅
- **Fails on Spielberg (4300m): Progress = 16%** ❌
- Multiplier `400.0` is track-specific, not universal

### Recommended Fix: ✅ SCALE-INVARIANT

**Solution:**
```python
# Progress: Absolute distance (track-independent)
r_prog = progress_delta * 1.125

# Other components: Speed-scaled
r_heading = 0.02 * cos(Δθ) * speed_factor
r_speed = 0.02 * v_norm * cos(Δθ)  # Already correct
r_smooth = -0.05 * changes² * speed_factor
```

**Results:**
- Progress dominates at 69-87% on ALL tracks ✅
- Works at ANY speed (2-8 m/s) ✅
- Track-length independent ✅
- Maintains proper reward balance ✅

---

## 🚨 Action Required

1. **Update SAC (`sac/main.py` line ~984)**
2. **Update TD3 (`td3/main.py` line ~999)**
3. **Re-test on multiple tracks** (BrandsHatch, Spielberg, Nuerburgring)
4. **Verify reward ratios in logs** during training

**Priority:** 🔴 **CRITICAL** - Current reward is broken for multi-track training!

---

**Last Updated:** October 29, 2025  
**Status:** 🔴 **FIX REQUIRED** - Progress reward not track-invariant
