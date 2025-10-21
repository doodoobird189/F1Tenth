# TD3 Hyperparameter Analysis Report

**Date:** October 21, 2025  
**Status:** 🔴 **CRITICAL ISSUES DETECTED**

---

## Executive Summary

Your TD3 agent is experiencing **Q-value overestimation** and **training instability**, which explains the "learning then unlearning" pattern you're observing. The analysis of your TensorBoard logs reveals several critical issues with your current hyperparameters.

---

## 📊 Key Findings

### 1. **Q-Value Overestimation** (CRITICAL)
- **Early Q-values:** 2.37
- **Late Q-values:** 4.59
- **Growth rate:** +3.84 per 1000 steps (+94.8% total increase)
- **Diagnosis:** Your Q-values are growing far too quickly, indicating the critic is overestimating future rewards

**Why this is bad:**
- Overestimated Q-values lead to overconfident policies
- The actor learns to exploit these overestimates rather than finding genuinely good policies
- When reality doesn't match the inflated expectations, performance collapses ("unlearning")

### 2. **TD Error Growth** (CRITICAL)
- **Early TD Error:** 0.073
- **Late TD Error:** 0.127
- **Growth:** +75.1%
- **Diagnosis:** TD error should decrease as the critic becomes more accurate, but yours is increasing

**Why this is bad:**
- Growing TD error means the critic is becoming LESS accurate over time
- This creates a feedback loop: bad Q-values → bad policy → worse Q-values

### 3. **Critic Loss Growth** (CRITICAL)
- **Early Critic Loss:** 0.016
- **Late Critic Loss:** 0.032
- **Growth:** +94.6%
- **Correlation with TD Error:** 0.91 (extremely high)
- **Diagnosis:** Both critic loss and TD error growing together = unstable learning

### 4. **Actor Loss Trends**
- **Early Actor Loss:** -2.40
- **Late Actor Loss:** -4.63
- **Change:** +92.4% (more negative = actor chasing inflated Q-values)

### 5. **Gradient Norms** (GOOD)
- **Critic Grad Norm:** 1.92 avg (rarely hits clip threshold of 10)
- **Actor Grad Norm:** 0.29 avg (never hits clip threshold of 5)
- **Diagnosis:** Gradients are stable, so the issue is not gradient explosion

---

## 🔍 Root Cause Analysis

The primary issue is **your CRITIC_LR is too high** (7e-4), causing:

1. **Fast Q-value updates** → overestimation
2. **Target network can't keep up** (TAU=0.005 is very slow)
3. **Bootstrapping error compounds** (learning from its own mistakes)

Your learning rate combination creates a "race condition":
- Critic learns too fast (7e-4)
- Target updates too slow (0.5% per update)
- Actor learns at intermediate speed (1e-4)

This creates instability where different parts of your agent are "out of sync."

---

## ✅ Recommended Hyperparameter Changes

### **CRITICAL CHANGES (Implement immediately)**

#### 1. **Reduce CRITIC_LR** (MOST IMPORTANT)
```python
# Current
CRITIC_LR = 7e-4  # TOO HIGH

# Recommended
CRITIC_LR = 3e-4  # Standard TD3 default, 2.3x reduction
```

**Rationale:**
- Standard TD3 uses 3e-4 for critic
- Your 7e-4 is causing rapid Q-value growth
- This should cut growth rate by ~60%

#### 2. **Increase TAU** (Target Network Update Rate)
```python
# Current
TAU = 0.005  # TOO SLOW

# Recommended
TAU = 0.01  # 2x faster, helps target track better
```

**Rationale:**
- With slower critic learning, target network can update faster
- Better balance between stability and adaptation
- Reduces lag between critic and target

#### 3. **Consider Actor LR Adjustment**
```python
# Current
ACTOR_LR = 1e-4  # Reasonable, but could go lower

# Option A (Conservative - Recommended)
ACTOR_LR = 5e-5  # More stable, especially with reduced critic LR

# Option B (Keep current)
ACTOR_LR = 1e-4  # Fine if critic changes work
```

**Rationale:**
- Actor should learn slower than critic for stability
- With new CRITIC_LR = 3e-4, ratio is 6:1 (good)
- If still unstable, reduce to 5e-5 (ratio 6:1 maintained)

---

### **SECONDARY CHANGES (Implement if still unstable)**

#### 4. **Reduce Gamma** (Discount Factor)
```python
# Current
GAMMA = 0.99  # Very far-sighted

# Alternative
GAMMA = 0.98  # Slightly more myopic, reduces bootstrapping error
```

**Rationale:**
- Lower gamma reduces compounding of Q-value estimation errors
- 0.98 still considers long-term rewards but is more conservative
- Try this ONLY if issues persist after critic LR change

#### 5. **Increase Batch Size** (More Stable Gradients)
```python
# Current
BATCH_SIZE = 256  # Decent

# Alternative
BATCH_SIZE = 512  # More stable gradient estimates
```

**Rationale:**
- Larger batches = less noisy gradients
- Can help stabilize critic learning
- Trade-off: slower training per step, more memory

#### 6. **Add Critic Learning Rate Decay**
```python
# Add to config.py
CRITIC_LR_DECAY = 0.9995  # Decay by 0.05% per update
CRITIC_LR_MIN = 1e-4      # Floor at 1e-4
```

**Implementation needed in td3.py:**
```python
# In train() method, after critic optimizer step
if self.total_it % 1000 == 0:
    for param_group in self.critic_optimizer.param_groups:
        param_group['lr'] = max(
            param_group['lr'] * Config.CRITIC_LR_DECAY,
            Config.CRITIC_LR_MIN
        )
```

---

## 📋 Implementation Priority

### **Phase 1: Critical Fixes (Do First)**
1. ✅ Change `CRITIC_LR` from 7e-4 to 3e-4
2. ✅ Change `TAU` from 0.005 to 0.01
3. ✅ Monitor for 100-200 episodes

**Expected Results:**
- TD error should stabilize or decrease
- Q-values should grow much slower (~1.5 per 1000 steps instead of 3.8)
- Critic loss should plateau around 0.02-0.03
- Learning curve should be more stable (less oscillation)

### **Phase 2: If Still Unstable**
4. ⚠️ Reduce `ACTOR_LR` to 5e-5
5. ⚠️ Reduce `GAMMA` to 0.98
6. ⚠️ Increase `BATCH_SIZE` to 512

### **Phase 3: Advanced (Optional)**
7. 🔧 Implement critic learning rate decay
8. 🔧 Add Q-value clipping (max Q = 50 or 100)
9. 🔧 Experiment with different TAU values (0.007 - 0.015)

---

## 🎯 Success Criteria

After implementing changes, you should see:

1. **TD Error:** 
   - Should decrease or stabilize around 0.05-0.08
   - Should NOT increase over time

2. **Q-Values:**
   - Growth rate < 1.0 per 1000 steps
   - Should stabilize after ~200k steps

3. **Critic Loss:**
   - Should decrease and stabilize < 0.02
   - Should NOT grow over time

4. **Episode Rewards:**
   - More consistent (less variance)
   - Steady upward trend without major drops
   - Less "unlearning"

---

## 📈 Monitoring Plan

### Track These Metrics Every 50 Episodes:

```python
# Add to your training loop
if episode % 50 == 0:
    print(f"\n=== Health Check (Episode {episode}) ===")
    print(f"Recent TD Error: {recent_td_error:.4f} (target: < 0.10)")
    print(f"Recent Q-value: {recent_q:.2f} (growth should be slow)")
    print(f"Recent Critic Loss: {recent_critic_loss:.4f} (target: < 0.03)")
    print(f"Episode Reward Std (last 50): {np.std(rewards[-50:])} (lower = more stable)")
```

### TensorBoard Commands:
```bash
# Start TensorBoard to monitor training
tensorboard --logdir=data/logs --port=6006

# View in browser: http://localhost:6006
```

**Key plots to watch:**
1. `Critic/TD_Error` - Should flatten or decrease
2. `Critic/Q1_Mean` - Should grow slowly and plateau
3. `Training/Critic_Loss` - Should decrease and stabilize
4. `Episode/Reward` - Should show upward trend with less oscillation

---

## 🔬 Technical Explanation

### Why Q-Value Overestimation Happens:

1. **Bootstrapping Bias:** 
   - TD learning uses `target = r + γ * max(Q_target(s', a'))`
   - The `max` operation introduces positive bias
   - TD3 uses double Q-learning to mitigate this, but high LR exacerbates it

2. **Fast Learning + Slow Target:**
   - Your critic learns from data sampled from replay buffer
   - Fast updates (high LR) cause rapid Q-value changes
   - Slow target updates (low TAU) mean target lags behind
   - Result: critic "chases" a moving target, overshoots

3. **Function Approximation Error:**
   - Neural networks approximate Q-values
   - Errors compound through bootstrapping
   - High LR amplifies these errors

### Why This Causes "Learning Then Unlearning":

```
Episode 1-300: Q-values grow, policy improves (initial learning)
Episode 300-500: Q-values overestimated, policy exploits bad estimates
Episode 500-700: Reality check - policy performs poorly, reward drops
Episode 700+: Critic tries to correct, but high LR causes instability
```

The oscillation you see is the agent cycling through:
**Optimism → Overconfidence → Failure → Pessimism → Optimism → ...**

---

## 🛠️ Quick Start: Minimal Code Changes

**File: `/home/doodoobird189/f1tenth/full_rl/td3/config.py`**

```python
# Replace lines 27-28 with:
ACTOR_LR = 1e-4       # Keep current (or reduce to 5e-5 if needed)
CRITIC_LR = 3e-4      # REDUCED from 7e-4 (CRITICAL FIX)

# Replace line 25 with:
TAU = 0.01            # INCREASED from 0.005 (helps target tracking)
```

**That's it!** Start a new training run and monitor the metrics above.

---

## 📚 Additional Resources

### Recommended Reading:
1. **Fujimoto et al. (2018)** - "Addressing Function Approximation Error in Actor-Critic Methods" (Original TD3 paper)
2. **Hasselt et al. (2016)** - "Deep Reinforcement Learning with Double Q-learning" (Why Q-values overestimate)
3. **Lillicrap et al. (2015)** - "Continuous control with deep reinforcement learning" (DDPG, TD3's predecessor)

### Hyperparameter Tuning Tips:
- Always change ONE thing at a time
- Run for at least 100-200 episodes before judging
- Keep detailed logs of what you tried
- If in doubt, use paper defaults (CRITIC_LR=3e-4, TAU=0.005-0.01)

---

## ❓ FAQ

**Q: Should I restart training from scratch?**
A: YES. Your current checkpoint has learned unstable Q-values. Better to start fresh with corrected hyperparameters.

**Q: How long until I see improvement?**
A: You should see more stable TD error within 50-100 episodes. Full convergence takes 300-500 episodes.

**Q: What if these changes don't work?**
A: Try Phase 2 changes (lower actor LR, lower gamma). Also check your reward function - are rewards too sparse or too dense?

**Q: Can I keep my replay buffer?**
A: Not recommended. The buffer contains experiences with bad Q-value estimates. Fresh start is cleaner.

---

## 📞 Next Steps

1. ✅ **Backup current model** (in case you want to compare)
2. ✅ **Update `config.py`** with new hyperparameters
3. ✅ **Delete old logs** or create new log directory
4. ✅ **Start fresh training run**
5. ✅ **Monitor TensorBoard** for improvements
6. ✅ **Report back after 200 episodes**

---

**Good luck! Your diagnostics look thorough - with these changes, you should see much more stable learning! 🚀**
