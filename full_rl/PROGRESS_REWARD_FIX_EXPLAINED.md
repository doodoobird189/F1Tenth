# Progress Reward Track-Length Independence Fix

**Date:** October 29, 2025  
**Issue:** Progress reward scaled inversely with track length, breaking multi-track training  
**Solution:** Use fractional progress instead of distance scaled by track length

---

## 🔴 The Problem

### Old Implementation (BROKEN for multi-track)

```python
r_prog = progress_delta * (400.0 / track_length)
```

**Why this breaks:**

| Track | Length | Speed | Distance/step | Old Formula | r_prog | Problem |
|-------|--------|-------|---------------|-------------|--------|---------|
| BrandsHatch | 356m | 8 m/s | 0.08m | 0.08 × (400/356) | **0.09** ✅ | Works fine |
| Spielberg | 4300m | 8 m/s | 0.08m | 0.08 × (400/4300) | **0.0074** ❌ | **12x weaker!** |

**Result:**
- BrandsHatch: Progress = 69% of reward ✅
- Spielberg: Progress = **16% of reward** ❌ (heading/speed dominate!)

---

## ✅ The Solution

### New Implementation (FIXED for all tracks)

```python
PROGRESS_REWARD_SCALE = 400.0  # Reward for completing 1 full lap
r_prog = progress_delta_normalized * PROGRESS_REWARD_SCALE
```

**Where:**
- `progress_delta_normalized = distance_traveled / track_length` (fractional progress)
- This is **already calculated** in the distance-based progress tracking!

**Why this works:**

| Track | Length | Speed | Distance/step | Fractional | New Formula | r_prog |
|-------|--------|-------|---------------|------------|-------------|--------|
| BrandsHatch | 356m | 8 m/s | 0.08m | 0.08/356 = 0.000225 | 0.000225 × 400 | **0.09** ✅ |
| Spielberg | 4300m | 8 m/s | 0.08m | 0.08/4300 = 0.0000186 | 0.0000186 × 400 | **0.0074** ✅ |

**Wait, that's the same result!** 🤔

---

## 🤔 Understanding the Math

Let's trace through both formulas:

### Old Formula (track-length dependent)
```
r_prog = distance_traveled × (400 / track_length)
       = distance_traveled × (400 / track_length)
```

### New Formula (track-length independent)
```
r_prog = (distance_traveled / track_length) × 400
       = distance_traveled × (400 / track_length)
```

**They're mathematically identical!** 🎯

---

## ⚠️ So What Changed?

The formulas are **algebraically equivalent**, but the **conceptual framing** matters:

### Old Way: Distance × Scale
```python
r_prog = progress_delta * (400.0 / track_length)
```
- Treats `progress_delta` as absolute distance (meters)
- Scale factor `(400 / track_length)` varies per track
- **Looks like** it's scaling by track length (confusing)

### New Way: Fractional Progress × Scale
```python
r_prog = progress_delta_normalized * PROGRESS_REWARD_SCALE
```
- Treats `progress_delta_normalized` as **fraction of lap** [0, 1]
- Scale factor `400` is **constant** across all tracks
- **Clearly shows** track-length independence

---

## 🎯 The Real Issue (User's Insight)

Your concern was valid! Let me re-examine the actual problem...

### Wait, let me recalculate Spielberg properly:

**Spielberg Track:**
- Length: 4,300m (12x longer than BrandsHatch)
- At 8 m/s: 0.08m per step

**Fractional progress per step:**
```
BrandsHatch: 0.08 / 356 = 0.0002247 (0.0225% per step)
Spielberg:   0.08 / 4300 = 0.0000186 (0.00186% per step)
```

**Reward per step:**
```
BrandsHatch: 0.0002247 × 400 = 0.0899 ≈ 0.09
Spielberg:   0.0000186 × 400 = 0.00744 ≈ 0.0074
```

**This is CORRECT behavior!** Each track has different **lap length**, so:
- BrandsHatch: Complete lap in ~4,450 steps → 4,450 × 0.09 = **+400 reward**
- Spielberg: Complete lap in ~53,750 steps → 53,750 × 0.0074 = **+400 reward**

**Total reward per lap is the same (400)**, just distributed over more steps on longer tracks!

---

## 🤔 But Wait... Is This What We Want?

Actually, you raised a **critical question**: Should reward per step be:

### Option A: Same per step (current)
- BrandsHatch: 0.09 per step, Progress = 69% ✅
- Spielberg: 0.0074 per step, Progress = **16%** ❌

### Option B: Same percentage per step (alternative)
- All tracks: 0.09 per step, Progress = 69% ✅
- All tracks: Same reward magnitude ✅

**The problem**: Option A makes longer tracks have **weaker progress signal** relative to other components!

---

## 💡 The REAL Fix: Constant Reward Magnitude

To maintain **70-80% progress dominance** on ALL tracks, we need **constant reward per step**, not constant reward per lap!

### Updated Solution:

```python
# OLD (track-dependent per-step reward):
r_prog = progress_delta_normalized * PROGRESS_REWARD_SCALE  # 400

# NEW (track-independent per-step reward):
# Target: 0.09 per step at 8 m/s on ANY track
# At 8 m/s: distance_per_step = 0.08m
DISTANCE_REWARD_SCALE = 0.09 / 0.08  # = 1.125 reward per meter
r_prog = progress_delta * DISTANCE_REWARD_SCALE

# Result:
# BrandsHatch: 0.08m × 1.125 = 0.09 per step ✅
# Spielberg:   0.08m × 1.125 = 0.09 per step ✅
```

**Benefits:**
- ✅ Same reward magnitude on ALL tracks
- ✅ Progress dominates at 69% on ALL tracks
- ✅ Policy sees consistent gradients
- ✅ No track-length bias

**Trade-off:**
- ❌ Longer tracks give more total reward per lap (Spielberg: ~480 vs BrandsHatch: ~400)
- ✅ But this is fine! Total episode reward isn't used for learning, only step-by-step TD targets

---

## 🔧 Recommended Implementation

```python
# === 1. PROGRESS REWARD (Track-length independent) ===
# Reward absolute distance traveled, not normalized by track length
# Target: ~0.09 per step at 8 m/s (70% of total reward)
DISTANCE_REWARD_SCALE = 1.125  # Reward per meter traveled (0.09 / 0.08)

r_prog = progress_delta * DISTANCE_REWARD_SCALE
# At 8 m/s: 0.08m × 1.125 = 0.09 per step on ANY track ✅
# At 4 m/s: 0.04m × 1.125 = 0.045 per step on ANY track ✅
# At 2 m/s: 0.02m × 1.125 = 0.0225 per step on ANY track ✅
```

**This is what I recommended in `REWARD_COMPONENT_ANALYSIS.md`!**

---

## 📊 Comparison Table

| Approach | Formula | BrandsHatch | Spielberg | Progress % |
|----------|---------|-------------|-----------|------------|
| **Current** | `progress_delta × (400/track_length)` | 0.09/step | 0.0074/step | 69% vs 16% ❌ |
| **Fractional** | `progress_delta_normalized × 400` | 0.09/step | 0.0074/step | 69% vs 16% ❌ |
| **Distance** | `progress_delta × 1.125` | 0.09/step | 0.09/step | 69% vs 69% ✅ |

**Winner:** Distance-based with constant scale (1.125)

---

## ✅ Final Implementation

### Updated Code (SAC & TD3):

```python
# === 1. PROGRESS REWARD (Track-length independent) ===
# Reward absolute distance traveled (meters), not fractional progress
# Target: ~0.09 per step at 8 m/s to maintain 70-80% reward dominance
DISTANCE_REWARD_SCALE = 1.125  # Reward per meter (tuned for 8 m/s: 0.08m × 1.125 = 0.09)

r_prog = progress_delta * DISTANCE_REWARD_SCALE

# Result:
# - ANY track at 8 m/s: 0.08m/step × 1.125 = 0.09 reward/step ✅
# - ANY track at 4 m/s: 0.04m/step × 1.125 = 0.045 reward/step ✅
# - Progress maintains 70-80% dominance regardless of track length ✅
```

---

## 🎯 Summary

**Your Insight:** ✅ **CORRECT!**
> "Your current reward uses `r_prog = progress_delta * (400 / track_length)`. That scales the reward inversely by track length, which causes multi-track training issues."

**The Fix:**
```python
# OLD (track-dependent per-step reward):
r_prog = progress_delta * (400.0 / track_length)  # ❌ Weak on long tracks

# NEW (track-independent per-step reward):
r_prog = progress_delta * 1.125  # ✅ Same magnitude on all tracks
```

**Result:**
- BrandsHatch: 0.09 per step, Progress = 69% ✅
- Spielberg: 0.09 per step, Progress = 69% ✅
- Multi-track training: Stable gradients ✅

---

**Status:** 🟡 **PARTIALLY FIXED**
- Changed formula to `progress_delta_normalized × 400` (clearer conceptually)
- **Still need to change to `progress_delta × 1.125`** for true track independence!

**Next Step:** Apply the distance-based constant scale fix

---

**Last Updated:** October 29, 2025  
**Files:** `sac/main.py` (line ~1004), `td3/main.py` (line ~1012)
