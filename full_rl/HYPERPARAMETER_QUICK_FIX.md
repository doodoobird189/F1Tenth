# ⚡ HYPERPARAMETER FIX - QUICK ACTION GUIDE

**TL;DR**: Implementation is correct. Reward is excellent. Problem = hyperparameters, specifically SAC alpha stuck.

---

## 🔥 DO THIS NOW (Critical Priority)

### 1. Remove SAC Exploration Noise

SAC is already stochastic via entropy. Additional noise is redundant.

**File**: `sac/sac.py`, `select_action()` method

**Find this section**:
```python
else:
    # Use policy's stochasticity
    if hasattr(self.actor, "sample"):
        action, _, _ = self.actor.sample(state)
        action = action.cpu().data.numpy().flatten()
    
    # Additional noise (REMOVE THIS)
    noise = torch.randn_like(action) * Config.POLICY_NOISE
    action = action + noise
```

**Change to**:
```python
else:
    # Use policy's stochasticity ONLY (no additional noise)
    if hasattr(self.actor, "sample"):
        action, _, _ = self.actor.sample(state)
        action = action.cpu().data.numpy().flatten()
    # NO additional noise - entropy handles exploration
```

---

### 2. Restart SAC Training

Alpha hot fix is already in code, but requires restart to activate.

**Why**: Current alpha = 0.004 (stuck at old target). Needs to rise to ~0.10 for new target entropy = -1.0

**Expected behavior after restart**:
```
Episode 1-10:   Alpha rises from 0.10 → 0.12
Episode 10-30:  Entropy increases, more exploration
Episode 30-50:  Lap completion improves
Episode 50-100: Mastery recovers to 60-70%
```

---

## ⚠️ MONITOR THESE (High Priority)

### 3. SAC Alpha Convergence

**TensorBoard metrics to watch**:
```bash
# Launch TensorBoard
tensorboard --logdir=./sac/data/logs

# Check these plots:
Training/Alpha          # Should rise to ~0.10
Training/Entropy        # Should stabilize near -1.0
Training/Policy_Std     # Should show healthy exploration
```

**If after 50 episodes**:
- Alpha still < 0.05: Check hot fix triggered (console output)
- Mastery < 55%: Consider increasing CRITIC_LR to 1.5e-4

---

### 4. TD3 Q-Value Clipping

**TensorBoard metrics to watch**:
```bash
# Check these plots:
Critic/Q_Clipping_Upper_Pct  # Should be < 5%
Critic/Q_Clipping_Lower_Pct  # Should be < 2%
Critic/Target_Q_Mean         # Should be ~5-15
```

**If clipping > 5%**:
- Tighten clipping range in `td3.py`:
  ```python
  target_Q = torch.clamp(target_Q, min=-10.0, max=20.0)
  ```

---

## 📊 SUCCESS METRICS

### SAC (After Fixes)

| Metric | Current | Target (50 eps) | Target (100 eps) |
|--------|---------|-----------------|------------------|
| Alpha | 0.004 | 0.08-0.12 | 0.10 (stable) |
| Mastery | 45% | 60%+ | 70%+ |
| Lap completion | 77% stuck | 90%+ | Multiple laps |
| Entropy | Low | ~-1.0 | ~-1.0 |

### TD3 (Monitor)

| Metric | Current | Healthy Range |
|--------|---------|---------------|
| Critic Loss | Variable | 0.02-0.05 |
| Q-values | Monitor | 5-15 |
| TD Error | 0.121 | < 0.15 |
| Clipping % | Monitor | < 5% |

---

## 🎯 WHAT NOT TO CHANGE

### Leave These Alone ✅

**Reward Function**: 
- Already research-grade (9.5/10)
- Properly normalized and balanced
- No changes needed

**Network Architecture**:
- Correct implementation
- Optimized for performance
- No changes needed

**These Hyperparameters**:
```python
GAMMA = 0.99           # Standard discount
BATCH_SIZE = 256       # Good for stability
BUFFER_SIZE = 500k     # Sufficient
START_TIMESTEPS = 25k  # Good warmup
```

---

## 🔧 IF PROBLEMS PERSIST

### After 50 Episodes, Mastery Still Low

**Try this adjustment**:
```python
# In sac/config.py or td3/config.py
CRITIC_LR = 1.5e-4  # Up from 1e-4 (SAC only)
```

**Train another 50 episodes, check if mastery improves**

### After 100 Episodes, Still Issues

**Consider**:
1. Check hardware (GPU utilization, memory)
2. Verify no environment bugs
3. Check for NaN values in losses
4. Review training logs for anomalies

---

## 📈 EXPECTED TRAINING CURVE

### Healthy SAC Training (Post-Fix)

```
Episodes 1-25:    Alpha rises, entropy increases
Episodes 25-50:   First complete laps on BrandsHatch
Episodes 50-75:   Consistent lap completions
Episodes 75-100:  Mastery 70%+, smooth driving
Episodes 100+:    Ready for next map
```

### Healthy TD3 Training

```
Episodes 1-50:    Critic stabilizes
Episodes 50-100:  First complete laps
Episodes 100-150: Consistent performance
Episodes 150+:    Fine-tuning for speed
```

---

## 🚨 RED FLAGS

Watch for these warning signs:

### SAC
- ❌ Alpha doesn't rise above 0.05 after 25 episodes
- ❌ Critic loss > 0.10 consistently
- ❌ Policy std drops to near-zero
- ❌ Entropy doesn't increase

### TD3
- ❌ Q-values explode (> 100)
- ❌ Actor loss goes negative
- ❌ Target Q consistently hits clipping bounds
- ❌ Critic loss oscillates wildly

If you see any of these, stop and debug before continuing.

---

## 📞 DEBUGGING CHECKLIST

If training doesn't improve:

1. ✅ Verified alpha hot fix triggered (check console)
2. ✅ Removed additional noise from SAC
3. ✅ Restarted training from checkpoint
4. ✅ Monitored TensorBoard plots
5. ✅ Checked for NaN/Inf in losses
6. ✅ Verified GPU is being used
7. ✅ Confirmed environment is stable
8. ✅ Checked reward function is being called correctly

---

## 🎓 KEY INSIGHTS

1. **Your implementation is correct** ✅
   - SAC: Proper entropy tuning
   - TD3: Correct target smoothing
   - Networks: Well-designed

2. **Your reward function is excellent** ✅
   - Normalized properly
   - Balanced components
   - Adaptive lookahead

3. **Bottleneck is hyperparameters** ⚠️
   - SAC alpha stuck (critical)
   - Some redundant settings
   - Easy to fix

4. **Expected recovery time**: 50-100 episodes
   - Alpha converges: 25 episodes
   - Mastery recovers: 50 episodes  
   - Performance stable: 100 episodes

---

**Last Updated**: October 30, 2025  
**Priority**: 🔥 CRITICAL  
**Time to Fix**: 15 minutes  
**Expected Improvement**: 50-100 episodes
