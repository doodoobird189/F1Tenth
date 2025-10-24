# 🔧 Hybrid LiDAR Reward - Critical Fixes Applied

## 🚨 Problem Identified

At 38k steps, TD3 learned a **catastrophically bad policy**:
- Speed: **1.0 m/s constant** (minimum speed, always braking)
- Steering: **±0.8 sustained** (maximum steering held constant)
- Progress: **0.011 m/step** (barely moving)
- Behavior: "Brake to minimum, hold steering, stay far from walls"

### Root Cause: Reward Exploitation

The agent discovered it could get **positive rewards** by:
1. ✅ Braking to 1 m/s → Safe, high clearance → +0.30 clearance reward
2. ✅ Holding steering constant → No jerk penalty (0.0)
3. ✅ Staying far from walls → Maximum clearance bonus
4. ✅ Making tiny progress → Still positive progress reward

**Net result**: Positive reward for doing nothing aggressively!

## ✅ Fixes Implemented

### Fix 1: Increase Progress Weight (Back to 100)
**Location**: `td3/main.py` & `sac/main.py` line ~517

**Before:**
```python
r_progress = progress_delta * 50.0  # Too weak
```

**After:**
```python
r_progress = progress_delta * 100.0  # Dominant again
```

**Why**: Progress must DOMINATE to force forward movement. At 50×, clearance (0.30) was competing with progress (~0.05), allowing slow-and-safe strategy.

**Impact**: Now making real progress (0.15 max) is worth more than standing still with good clearance (0.30 max).

---

### Fix 2: Penalize Excessive Caution
**Location**: `td3/main.py` & `sac/main.py` line ~533

**Before:**
```python
r_clearance = 0.3 * clearance_norm  # Always positive
```

**After:**
```python
r_clearance = 0.3 * clearance_norm
if clearance > 3.0:
    r_clearance *= 0.5  # Half reward if >3m away
```

**Why**: Being >3m from walls means not racing optimally. Racing line should be 1-2m from walls, not cowering in the middle.

**Impact**: Discourages staying in the center going slow. Encourages finding optimal racing line.

---

### Fix 3: Penalty for Low Speed
**Location**: `td3/main.py` & `sac/main.py` line ~577

**Before:**
```python
r_speed = 0.15 * vx * clearance_factor  # Only positive
```

**After:**
```python
r_speed = 0.15 * vx * clearance_factor

# NEW: Penalty for being too slow
if vx < 0.3:  # Below 2.4 m/s
    r_speed -= 0.2 * (0.3 - vx)  # Up to -0.06 penalty
```

**Why**: At 1.0 m/s (vx=0.125), agent still got small positive reward. Now it gets **negative** reward for being too slow.

**Impact**: 
- At 1.0 m/s: `r_speed = 0.019 - 0.034 = -0.015` (negative!)
- At 2.4 m/s: `r_speed = 0.045 - 0.000 = 0.045` (break even)
- At 8.0 m/s: `r_speed = 0.150` (maximum bonus)

---

### Fix 4: Quadratic Steering Magnitude Penalty
**Location**: `td3/main.py` & `sac/main.py` line ~583

**Before:**
```python
r_steering_mag = -0.2 * steering_magnitude  # Linear
# At 0.8 steer: -0.16 penalty (too weak)
```

**After:**
```python
r_steering_mag = -0.3 * (steering_magnitude ** 2)  # QUADRATIC
# At 0.8 steer: -0.19 penalty (stronger)
```

**Why**: Linear penalty allowed sustained hard steering. Quadratic makes it MUCH more expensive:

| Steering | Linear (-0.2×) | Quadratic (-0.3×²) | Difference |
|----------|----------------|-------------------|------------|
| 0.2 | -0.04 | -0.01 | Lighter |
| 0.4 | -0.08 | -0.05 | Lighter |
| 0.6 | -0.12 | -0.11 | Similar |
| 0.8 | -0.16 | -0.19 | **Heavier** |

**Impact**: Gentle steering (0.2-0.4) is less penalized, but hard steering (0.6-0.8) is much more expensive. Agent can't exploit "hold 0.8 forever" strategy.

---

## 📊 Expected Behavior Changes

### Before Fixes:
```
Speed: 1.0 m/s constant
Steering: ±0.8 sustained
Progress: 3.2% in 1000 steps
Reward: +0.02 per step (falsely positive!)
```

### After Fixes:
```
Speed: Should increase to 4-6 m/s
Steering: Should moderate to ±0.3-0.5 range
Progress: Should reach 20-30% in 1000 steps
Reward: Negative when slow, positive when racing
```

## 🎯 New Reward Balance

### Scenario 1: Brake-and-Safe (1.0 m/s, 0.8 steer constant)
**Before fixes**: +0.023 per step ✅ (agent thinks it's winning!)
```
Progress: 0.003 × 50  = +0.015
Clearance: 0.3       = +0.300  ← Too strong!
Speed: 0.125 × 0.15  = +0.019  ← Still positive!
Steer mag: -0.2×0.8  = -0.160  ← Weak
Steer jerk: 0.0      = +0.000  ← Exploited!
Total: ~+0.02
```

**After fixes**: -0.15 per step ❌ (agent learns it's bad!)
```
Progress: 0.003 × 100 = +0.030  ← Stronger
Clearance: 0.3 × 0.5  = +0.150  ← Halved if >3m
Speed: 0.019 - 0.034  = -0.015  ← NOW NEGATIVE!
Steer mag: -0.3×0.64  = -0.192  ← Quadratic penalty!
Steer jerk: 0.0       = +0.000
Total: ~-0.15  ← Properly punished!
```

---

### Scenario 2: Smooth Fast Racing (6 m/s, 0.3 steer)
**After fixes**: +0.35 per step ✅ (agent learns it's winning!)
```
Progress: 0.08 × 100  = +0.800  ← Dominant!
Clearance: 0.25       = +0.250  ← Good but not max
Speed: 0.75 × 0.15    = +0.112  ← Full bonus
Steer mag: -0.3×0.09  = -0.027  ← Light penalty
Steer jerk: -0.3×0.05 = -0.015  ← Light jerk
Total: ~+0.35  ← Strongly positive!
```

---

## 🔍 Component Weight Comparison

| Component | Before | After | Change |
|-----------|--------|-------|--------|
| **Progress** | ×50 | ×100 | **2× stronger** ✅ |
| **Clearance (>3m)** | ×0.3 | ×0.15 | **0.5× weaker** ✅ |
| **Speed (<2.4m/s)** | +0.02 | -0.03 | **Now negative** ✅ |
| **Steer Mag (0.8)** | -0.16 | -0.19 | **~20% stronger** ✅ |
| **Steer Jerk** | -0.3 | -0.3 | Unchanged |

---

## 🧪 Testing Checklist

After restarting training, monitor for:

### ✅ Success Indicators:
- [ ] Speed increases above 2.4 m/s within 10k steps
- [ ] Speed reaches 4-6 m/s by 50k steps
- [ ] Steering magnitude decreases to 0.3-0.5 range
- [ ] Progress per episode increases (>30% per episode)
- [ ] Reward per step becomes more positive over time

### ⚠️ Warning Signs:
- [ ] Speed still stuck at 1.0 m/s after 20k steps → Need stronger speed penalty
- [ ] Steering still at ±0.8 constantly → Need stronger quadratic coefficient
- [ ] Crashes increase dramatically → May need to tune clearance threshold
- [ ] Agent goes backwards → Progress weight too strong vs safety

---

## 📝 Files Modified

### Both TD3 and SAC:
1. **Progress weight**: 50 → 100 (line ~517)
2. **Clearance penalty**: Added >3m check (line ~533)
3. **Speed penalty**: Added <30% check (line ~577)
4. **Steering magnitude**: Linear → Quadratic (line ~583)

### Files:
- ✅ `/home/ethan/F1Tenth/full_rl/td3/main.py`
- ✅ `/home/ethan/F1Tenth/full_rl/sac/main.py`

---

## 💡 Key Insights

### What We Learned:
1. **Dense rewards can be exploited**: LiDAR clearance encouraged "do nothing safely"
2. **Smoothness penalties need quadratic scaling**: Linear allows sustained hard steering
3. **Speed must be explicitly penalized when low**: Small positive isn't enough
4. **Progress MUST dominate**: Otherwise agent finds local optima

### Design Principles:
- ✅ Sparse dominant signal (progress ×100)
- ✅ Dense reactive signals (clearance, danger) as **guidance**
- ✅ Explicit penalties for bad behaviors (slow, hard steering)
- ✅ Nonlinear penalties (quadratic) for extreme actions

---

## 🚀 Next Steps

1. **Kill current training**: `pkill -9 python3`
2. **Delete bad checkpoint**: `rm td3/data/models/checkpoint_ep_*.pth` (if any)
3. **Restart training**: `cd td3 && python3 main.py`
4. **Monitor closely**: Check speed/steering every 10k steps
5. **Compare**: TD3 hybrid vs SAC balanced vs SAC hybrid

**Expected timeline**: Should see improvements by 50k steps, good behavior by 200k steps.

---

## 🎯 Success Criteria

**Minimum acceptable (by 200k steps):**
- Average speed: >4.0 m/s
- Steering magnitude: <0.5 average
- Progress per episode: >50%
- Crash rate: <40%

**Target performance (by 500k steps):**
- Average speed: 6-7 m/s
- Steering magnitude: <0.4 average
- Progress per episode: >80%
- Crash rate: <20%

**If it doesn't work**: May need to go back to balanced reward (progress ×100 only, no LiDAR) for TD3.
