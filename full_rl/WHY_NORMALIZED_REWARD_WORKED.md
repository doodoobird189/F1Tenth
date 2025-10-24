# 🔍 Why compute_reward_normalized() Avoided the Brake-and-Safe Hack

## 🎯 The Key Difference: **Absolute vs Relative Rewards**

### ❌ hybrid_lidar (VULNERABLE):
```python
r_progress = progress_delta * 100  # RELATIVE to track position
r_clearance = 0.3 * clearance_norm  # ABSOLUTE clearance value
```

### ✅ normalized (SAFE):
```python
reward = 0.6 * vx_norm + 0.3 * clearance_norm  # BOTH are absolute per-step values
```

---

## 📊 Reward Comparison: 1.0 m/s vs 6.0 m/s

### Scenario 1: Brake-and-Safe (1.0 m/s, high clearance)

#### hybrid_lidar (BEFORE FIXES):
```python
vx = 1.0 / 8.0 = 0.125
clearance = 4.0m (very safe, middle of track)

r_progress = 0.003 × 50      = +0.015  ← Tiny but positive
r_clearance = 0.3 × 0.95     = +0.285  ← HUGE reward for being safe!
r_speed = 0.15 × 0.125 × 1.0 = +0.019  ← Still positive
r_steering_mag = -0.2 × 0.8  = -0.160  ← Small penalty
r_steering_jerk = 0.0        = +0.000  ← No change = no penalty!

TOTAL = +0.16 per step  ✅ POSITIVE (agent thinks it's winning!)
```

#### normalized:
```python
vx = 1.0 / 8.0 = 0.125
clearance = 4.0m → tanh(0.8) = 0.66

reward = 0.6 × 0.125       = +0.075  ← Speed component
       + 0.3 × 0.66        = +0.198  ← Clearance component
       - 0.2 × 0.8         = -0.160  ← Steering magnitude
       - 0.3 × 0.0         = -0.000  ← Smoothness (if constant)

TOTAL = +0.11 per step
```

---

### Scenario 2: Fast Racing (6.0 m/s, moderate clearance)

#### hybrid_lidar (BEFORE FIXES):
```python
vx = 6.0 / 8.0 = 0.75
clearance = 2.0m (racing line)

r_progress = 0.06 × 50       = +0.300  ← Better progress
r_clearance = 0.3 × 0.54     = +0.162  ← Less clearance
r_speed = 0.15 × 0.75 × 1.0  = +0.112  ← Good speed
r_steering_mag = -0.2 × 0.5  = -0.100  ← Moderate steering
r_steering_jerk = -0.3 × 0.1 = -0.030  ← Some changes

TOTAL = +0.44 per step  ← Better than slow, but only 2.75× more!
```

#### normalized:
```python
vx = 6.0 / 8.0 = 0.75
clearance = 2.0m → tanh(0.4) = 0.38

reward = 0.6 × 0.75        = +0.450  ← Speed dominates!
       + 0.3 × 0.38        = +0.114  ← Less clearance reward
       - 0.2 × 0.5         = -0.100  ← Moderate steering
       - 0.3 × 0.1         = -0.030  ← Smoothness

TOTAL = +0.43 per step  ← 3.9× MORE than slow strategy!
```

---

## 🔑 Why normalized() Was Immune

### 1. **Speed Directly in Reward Formula** (Not Scaled)
```python
# normalized:
reward = 0.6 * vx_norm  # Direct speed component with HIGH weight (0.6)

# hybrid_lidar (VULNERABLE):
r_speed = 0.15 * vx * clearance_factor  # Speed scaled by safety + LOW weight
```

**Impact**: In `normalized`, going 6× faster gives you **6× more speed reward**. In `hybrid_lidar`, clearance scaling and low weight (0.15 vs 0.6) weakened this.

---

### 2. **Speed Weight >> Clearance Weight**
```python
# normalized:
Speed weight:     0.6  (dominant!)
Clearance weight: 0.3  (half of speed)

# hybrid_lidar (BEFORE FIXES):
Progress weight:  50   (but relative to movement)
Clearance weight: 0.3  (absolute per step)
Speed weight:     0.15 (too weak!)
```

**Impact**: In `normalized`, doubling speed (+0.3) beats staying safe with high clearance (+0.2 max). In `hybrid_lidar`, clearance reward (+0.3 max) competed with speed bonus (+0.15 max).

---

### 3. **No Progress-Based Rewards**
```python
# normalized:
# No progress tracking - only SPEED matters for forward movement

# hybrid_lidar:
r_progress = progress_delta * 50  # Requires MOVEMENT
```

**Impact**: `normalized` can't be gamed by "tiny progress = still positive". You MUST go fast to get high rewards. Period.

---

### 4. **Clearance Reward Naturally Lower at High Speed**
```python
# normalized:
clearance at 1 m/s (middle): 4.0m → tanh(0.8) = 0.66 → +0.198
clearance at 6 m/s (racing):  2.0m → tanh(0.4) = 0.38 → +0.114

# hybrid_lidar (BEFORE FIXES):
clearance at 1 m/s: 4.0m → +0.285 (high!)
clearance at 6 m/s: 2.0m → +0.162 (still good)
```

**Impact**: In `normalized`, natural racing line (tighter) reduces clearance reward, but speed gain (+0.45 vs +0.075) MORE than compensates. In `hybrid_lidar`, the gain wasn't enough.

---

## 📉 Numerical Proof

### Reward Ratio: Fast / Slow

#### normalized:
```
Fast:  +0.43
Slow:  +0.11
Ratio: 3.9× more reward for racing!
```

#### hybrid_lidar (BEFORE FIXES):
```
Fast:  +0.44
Slow:  +0.16
Ratio: 2.75× more reward for racing
```

**Problem**: 2.75× wasn't enough incentive! The agent found that:
- Slow is **easier** (less crashes)
- Slow is **safer** (guaranteed +0.16)
- Fast is **risky** (might crash for -5.0)

Risk-adjusted expected value favored slow strategy!

---

## 🎯 The Mathematical Insight

### normalized reward structure:
```
R = 0.6×speed + 0.3×clearance - penalties

dR/d(speed) = 0.6 - (d_clearance/d_speed × 0.3) - (d_penalties/d_speed)
            = 0.6 - (small decrease) - (moderate increase)
            ≈ +0.4 NET BENEFIT
```
**Conclusion**: Increasing speed ALWAYS increases reward (until crash risk).

---

### hybrid_lidar reward structure (BEFORE FIXES):
```
R = 100×progress + 0.3×clearance + 0.15×speed - penalties

At low speed:
  - progress ≈ 0.01 per step → 1.0 reward
  - clearance high → 0.3 reward
  - speed = 0.019 reward
  - Total ≈ +1.3 per step (if we extrapolate to episode)

At high speed:
  - progress ≈ 0.06 per step → 6.0 reward
  - clearance lower → 0.2 reward
  - speed = 0.112 reward
  - But 5× more crashes! → -25.0 over episode

Risk-adjusted: High speed not worth it!
```

---

## ✅ What Made normalized() Robust

### Design Principles:
1. ✅ **Speed dominates** (0.6 weight > 0.3 clearance)
2. ✅ **Absolute per-step rewards** (no relative progress tracking)
3. ✅ **Direct speed component** (not scaled by other factors)
4. ✅ **Natural trade-off** (racing line has lower clearance, but speed gain compensates)
5. ✅ **Strong crash penalty** (-5.0 to -7.0 with speed scaling)

---

## 🔧 What We Fixed in hybrid_lidar

### Before Fixes (VULNERABLE):
```python
r_progress = progress_delta × 50        # Too weak
r_clearance = 0.3 × clearance_norm      # Too strong (absolute)
r_speed = 0.15 × vx × clearance_factor  # Too weak + scaled down
r_steering_mag = -0.2 × |steer|         # Linear (exploitable)
```

### After Fixes (ROBUST):
```python
r_progress = progress_delta × 100       # DOUBLED (now dominant)
r_clearance = 0.3 × clearance_norm      
if clearance > 3.0: r_clearance *= 0.5  # Penalize excessive caution
r_speed = 0.15 × vx × clearance_factor
if vx < 0.3: r_speed -= 0.2 × (0.3-vx)  # Explicit slow penalty
r_steering_mag = -0.3 × steer²          # Quadratic (can't exploit)
```

---

## 💡 Key Takeaway

**normalized() was immune because**:
- Speed had **direct, dominant, unscaled reward** (0.6 coefficient)
- Fast strategy gave **4× more reward** than slow strategy
- No way to game it - must go fast to win

**hybrid_lidar was vulnerable because**:
- Progress was relative (requires movement, but tiny movement = positive)
- Clearance competed with speed (0.3 vs 0.15)
- Speed was scaled by clearance (negative feedback loop)
- Fast strategy only gave **2.75× more reward** (not enough!)

**The fix**: Make progress dominant again (×100), penalize excessive safety, penalize low speed explicitly. Now fast strategy gives **5-10× more reward**, matching `normalized`'s incentive structure.

---

## 🎓 Lesson for Reward Design

When combining multiple objectives:
1. ✅ Make the PRIMARY objective (speed/progress) have the **highest weight**
2. ✅ Use **direct** rewards, not scaled/relative when possible
3. ✅ Test edge cases: "What if agent does X slowly and safely?"
4. ✅ Calculate reward ratios: Fast/Slow should be >3× minimum
5. ✅ Use **explicit penalties** for bad strategies (not just absence of reward)

**Golden rule**: If slow-and-safe gives >50% of fast-and-risky reward, agent will choose safe!
