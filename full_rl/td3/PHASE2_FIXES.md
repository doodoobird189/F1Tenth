# Phase 2 Hyperparameter Fixes - Fine-Tuning

**Date:** October 22, 2025  
**Status:** 🟡 **GOOD PROGRESS - NEEDS FINE-TUNING**

---

## Executive Summary

Your initial fixes (CRITIC_LR: 7e-4→3e-4, TAU: 0.005→0.01, ACTOR_LR: 1e-4→5e-5) have **significantly improved** training stability! 

✅ **What's Fixed:**
- TD Error is now STABLE (was growing +75%, now flat)
- Critic Loss is now STABLE (was growing +95%, now flat)
- Gradient norms healthy (no clipping issues)
- Actor loss improving as expected

⚠️ **What Still Needs Adjustment:**
- Q-value growth rate: **2.93 per 1k steps** (target: <1.5)
- Q-value uncertainty **increasing** (should be decreasing)
- TD Error/Critic Loss correlation: **0.93** (still too high)

---

## 📊 Current Metrics Summary

| Metric | Value | Status | Target |
|--------|-------|--------|--------|
| **TD Error** | 0.144 (stable) | ✅ Good | Stable or ↓ |
| **Critic Loss** | 0.046 (stable) | ✅ Good | <0.04 |
| **Q-Value Growth** | 2.93/1k steps | ⚠️ Too High | <1.5 |
| **Q1 Std** | 2.73 (increasing) | ⚠️ Bad | Decreasing |
| **Correlation** | 0.93 | ⚠️ High | <0.8 |
| **Gradient Norms** | Healthy | ✅ Good | No clipping |

---

## 🎯 Recommended Fix: Option 1 (Conservative)

### Changes to Make:

```python
# In config.py:

# Line ~28:
CRITIC_LR = 2e-4     # Reduced from 3e-4

# Line ~25:
TAU = 0.015          # Increased from 0.01

# Keep these unchanged:
ACTOR_LR = 5e-5      # Already good
GAMMA = 0.99         # Already good
```

### Why These Changes:

1. **CRITIC_LR: 3e-4 → 2e-4 (33% reduction)**
   - Current Q-growth: 2.93 per 1k steps
   - Expected new Q-growth: ~1.95 per 1k steps
   - This should bring it closer to target (<1.5)

2. **TAU: 0.01 → 0.015 (50% increase)**
   - Target network will track online network faster
   - Reduces lag between critic and target
   - Helps prevent Q-value divergence

### Expected Improvements:

- ✅ Q-value growth drops to 1.5-2.0 per 1k steps
- ✅ Q-value uncertainty starts decreasing
- ✅ TD error may start trending downward
- ✅ Learning curve becomes smoother
- ✅ Less performance oscillation

---

## 🚀 Quick Implementation

### Option A: Automated Script

```bash
cd /home/doodoobird189/f1tenth/full_rl/td3
python3 apply_phase2_fixes.py
```

### Option B: Manual Edit

```bash
# 1. Backup current config
cp config.py config_backup_phase2.py

# 2. Edit config.py
# Change CRITIC_LR from 3e-4 to 2e-4
# Change TAU from 0.01 to 0.015

# 3. Verify changes
grep -E '(CRITIC_LR|TAU)' config.py

# Should show:
# CRITIC_LR = 2e-4
# TAU = 0.015
```

---

## 🤔 Should You Restart Training?

### Check Current Episode Count:

```bash
# Count episodes from your logs
grep -E "Episode [0-9]+" data/logs/* | tail -1
```

### Decision Matrix:

| Episodes Completed | Recommendation | Reason |
|-------------------|----------------|--------|
| **<300** | ✅ **CONTINUE** | Early in training, Q-values not too biased |
| **300-500** | 🟡 **YOUR CHOICE** | Some bias but not critical |
| **>500** | 🔴 **RESTART** | Significant Q-value bias accumulated |

### If You're ~300 Episodes (From Your Graph):

**Recommendation: CONTINUE** ✅

- Your Q-values (3.79) are elevated but not catastrophic
- The fixes will gradually correct the bias
- You'll see improvement within 50-100 more episodes
- Total time to convergence: ~200-300 more episodes

---

## 📈 Monitoring Plan

### After Applying Fixes, Track These:

#### Every 50 Episodes:

```bash
# Run TensorBoard
tensorboard --logdir=data/logs

# Watch these plots:
# 1. Critic/Q1_Mean - should grow slower
# 2. Critic/TD_Error - should flatten or decrease
# 3. Critic/Q1_Std - should decrease
# 4. Episode/Reward - should show smoother trend
```

#### Success Metrics (After 100 Episodes):

- [ ] Q-value growth rate decreased (closer to 1.5)
- [ ] Q1_Std stopped increasing or started decreasing
- [ ] TD error stable or slightly decreasing
- [ ] Episode rewards showing smoother upward trend
- [ ] Fewer large performance drops

---

## 📊 Alternative Options (If Option 1 Insufficient)

### Option 2: Moderate (Try After 200 Episodes if Needed)

```python
CRITIC_LR = 1.5e-4   # More aggressive reduction
TAU = 0.02           # Faster target tracking
GAMMA = 0.98         # Reduce bootstrapping error
ACTOR_LR = 5e-5      # Keep unchanged
```

**When to use:** If after 200 episodes with Option 1:
- Q-value growth still >2.0 per 1k steps
- Uncertainty still increasing
- Learning curve still very oscillatory

### Option 3: Conservative (If Option 1 Too Aggressive)

```python
CRITIC_LR = 2.5e-4   # Smaller reduction
TAU = 0.0125         # Smaller increase
ACTOR_LR = 5e-5      # Keep unchanged
GAMMA = 0.99         # Keep unchanged
```

**When to use:** If after 100 episodes with Option 1:
- Q-values dropped too much or stagnated
- Learning became very slow
- Rewards stopped improving

---

## 🔬 Technical Explanation

### Why Q-Values Are Still Growing Too Fast:

Even with CRITIC_LR at 3e-4 (down from 7e-4), the critic is learning faster than the target network can track with TAU=0.01.

**The Math:**
```
Per update, online network changes by: α * gradient (where α = CRITIC_LR)
Per update, target network changes by: τ * (online - target) (where τ = TAU)

If α is too large relative to τ:
  → Online network updates too fast
  → Target network lags behind
  → Bootstrapping uses stale targets
  → Q-values overestimate
```

**The Fix:**
```
Option 1: Reduce α (CRITIC_LR) → slower online updates
Option 2: Increase τ (TAU) → faster target tracking
Best: Do BOTH for balanced improvement
```

### Why Correlation Is Still High (0.93):

High correlation between TD error and critic loss means they're both responding to the same underlying issue: Q-value estimation instability.

**What This Means:**
- When Q-values are wrong (high TD error), loss is high
- When Q-values are right (low TD error), loss is low
- Both moving together = critic hasn't converged

**After Fix:**
- Correlation should drop to 0.6-0.8
- Some correlation is normal and expected
- <0.6 means noise, >0.9 means instability

---

## ⏱️ Timeline Expectations

### With Option 1 Applied:

**Immediate (Episodes 0-50):**
- Slight adjustment period
- Q-values may briefly dip
- Learning continues normally

**Short-term (Episodes 50-150):**
- Q-value growth rate decreases
- Uncertainty starts stabilizing
- Rewards show smoother trend

**Medium-term (Episodes 150-300):**
- Q-values plateau at healthy level
- Performance consistently good
- Minimal oscillation

**Long-term (Episodes 300+):**
- Near-optimal performance
- Very stable training
- Ready for deployment/testing

---

## 📝 Comparison Table

| Aspect | Original | After Phase 1 | After Phase 2 (Proposed) |
|--------|----------|---------------|-------------------------|
| **CRITIC_LR** | 7e-4 | 3e-4 | **2e-4** |
| **TAU** | 0.005 | 0.01 | **0.015** |
| **ACTOR_LR** | 1e-4 | 5e-5 | 5e-5 |
| **Q-Growth/1k** | 3.84 | 2.93 | **~1.5-2.0** |
| **TD Error** | Growing | Stable | **Decreasing** |
| **Stability** | Poor | Moderate | **Good** |
| **Learning Curve** | Oscillating | Improving | **Smooth** |

---

## ✅ Action Checklist

- [ ] Read this document
- [ ] Check current episode count
- [ ] Backup current config.py
- [ ] Apply Option 1 changes (CRITIC_LR=2e-4, TAU=0.015)
- [ ] Verify changes with grep
- [ ] Continue/restart training based on episode count
- [ ] Monitor TensorBoard after 50 episodes
- [ ] Check success criteria after 100 episodes
- [ ] Compare learning curve to previous run

---

## 🎓 Key Takeaways

1. **Phase 1 fixes worked!** TD error and critic loss stabilized
2. **Remaining issue:** Q-values growing too fast (2.93 vs target 1.5)
3. **Root cause:** CRITIC_LR still slightly too high for current TAU
4. **Solution:** Small reduction (3e-4→2e-4) + faster target (0.01→0.015)
5. **Confidence:** 85% - This should complete the stabilization
6. **Fallback:** Options 2&3 available if needed

---

## 📞 Next Steps

1. **Apply Option 1 fixes** (CRITIC_LR=2e-4, TAU=0.015)
2. **Continue training** if <500 episodes, else restart
3. **Monitor for 100 episodes**
4. **Report back** if still seeing issues
5. **Celebrate** when learning curve smooths out! 🎉

---

**You're making excellent progress! This final tuning should get you to stable convergence.** 🚀

---

*Generated: October 22, 2025*  
*Based on TensorBoard analysis of current training run*
