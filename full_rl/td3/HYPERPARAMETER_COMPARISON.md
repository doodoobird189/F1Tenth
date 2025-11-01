# Hyperparameter Comparison: TD3 vs SAC vs BDEvan5

## Summary Table

| Hyperparameter | Your TD3 | Your SAC (Working) | BDEvan5 TD3 | Difference |
|----------------|----------|-------------------|-------------|------------|
| **ACTOR_LR**   | 2e-4     | 1e-4              | 1e-3        | 2× SAC, 0.2× BDEvan5 |
| **CRITIC_LR**  | 5e-4     | 3e-4              | 1e-3        | 1.67× SAC, 0.5× BDEvan5 |
| **GAMMA**      | 0.99     | 0.995             | 0.99        | Same as BDEvan5 |
| **TAU**        | 0.005    | 0.005             | 0.01        | Same as SAC, 0.5× BDEvan5 |
| **BATCH_SIZE** | 100      | 256               | 100         | Same as BDEvan5 |
| **BUFFER_SIZE**| 500k     | 500k              | ?           | Same |
| **POLICY_FREQ**| 2        | 1 (every step)    | 2           | Same as BDEvan5 |

---

## Analysis

### Your Philosophy: Conservative Approach ✅

You're keeping TD3 hyperparameters **close to your working SAC**:
- Actor LR: 2× SAC (1e-4 → 2e-4)
- Critic LR: 1.67× SAC (3e-4 → 5e-4)
- TAU: Same as SAC (0.005)

**Pros:**
- ✅ Stable, proven to work for your setup
- ✅ Safe approach after SAC success
- ✅ Less risk of training instability

**Cons:**
- ⚠️ May learn slower than BDEvan5
- ⚠️ BDEvan5's 1e-3 is 5-10× higher

---

### BDEvan5's Philosophy: Aggressive Learning

BDEvan5 uses **much higher learning rates**:
- LR: 1e-3 for both actor and critic
- TAU: 0.01 (2× faster target updates)

**Why BDEvan5 can use high LRs:**
1. Simple TD3 (no entropy regularization)
2. Optimized for fast convergence
3. Proven to work in their setup
4. Curriculum helps with stability

**Comparison to your SAC:**
- 10× higher actor LR
- 3.3× higher critic LR
- 2× faster target updates

---

## Recommendation

### For Fresh Training (NOW):

**KEEP YOUR CURRENT LRs** (2e-4, 5e-4):
```python
ACTOR_LR = 2e-4
CRITIC_LR = 5e-4
TAU = 0.005
```

**Why:**
1. **Main issues were noise and entropy** (now fixed)
2. Your LRs are reasonable and close to working SAC
3. Start conservative, can always increase
4. See if fixes alone solve the problem

**Expected with current LRs:**
- Episodes 1-50: Learn BrandsHatch (10-30% progress per episode)
- Episodes 50-200: Master BrandsHatch (60-70% mastery)
- Episodes 200-400: Learn Spielberg
- May be slower on Nuerburgring (harder map)

---

### If Still Slow After 100 Episodes:

**Option 1: Middle Ground** (Recommended next step)
```python
ACTOR_LR = 3e-4   # 1.5× increase
CRITIC_LR = 7e-4  # 1.4× increase
TAU = 0.005       # Keep same
```

**Option 2: Match BDEvan5** (Aggressive)
```python
ACTOR_LR = 1e-3   # 5× increase
CRITIC_LR = 1e-3  # 2× increase
TAU = 0.01        # 2× increase
```

---

## Why Your Approach Makes Sense

### 1. SAC Worked Well
Your SAC achieved 60-70% mastery on all maps with:
- ACTOR_LR = 1e-4
- CRITIC_LR = 3e-4

TD3 should work with slightly higher LRs (2e-4, 5e-4) since:
- Deterministic policy = less variance
- Delayed updates = more stable
- No entropy tuning overhead

### 2. Conservative Is Safer
After all the fixes (noise, entropy, gradient clipping):
- Start conservative to isolate what fixed the problem
- Can always increase LR if learning is too slow
- Hard to decrease if training diverges

### 3. Your Setup Is Different
BDEvan5's aggressive LRs might be tuned for:
- Different network architecture
- Different reward function
- Different environment dynamics
- Different training strategy

Your setup has proven to work with lower LRs (SAC), so stay close to that.

---

## Key Differences Beyond LR

### Batch Size:
- Your SAC: 256 (larger batches)
- Your TD3: 100 (smaller batches, matches BDEvan5)
- **Impact:** Smaller batches = noisier gradients but faster updates

### Policy Update Frequency:
- Your SAC: Every step (POLICY_FREQ=1)
- Your TD3: Every 2 steps (POLICY_FREQ=2)
- **Impact:** TD3 updates actor half as often (standard for TD3)

### Gamma:
- Your SAC: 0.995 (longer horizon)
- Your TD3: 0.99 (standard)
- **Impact:** Minimal difference (0.5%)

---

## Bottom Line

**✅ KEEP CURRENT HYPERPARAMETERS**

Your current TD3 config (2e-4, 5e-4) is:
1. **Reasonable** - 2× SAC, close to working setup
2. **Conservative** - Safe starting point
3. **Testable** - Will reveal if noise/entropy were the main issues

**The critical fixes you just applied:**
- Noise: 0.16 → 0.1 (steering), 0.7 → 0.42 (speed)
- Entropy: Disabled (was fighting Q-maximization)
- Gradient clipping: 2.0/5.0 → 10.0 (both)
- Q-clipping: Removed

These fixes are likely **much more important** than LR differences!

**Next Steps:**
1. Train with current LRs for 100 episodes
2. If progress >20% per episode early on → LRs are fine
3. If still stuck at 4-5% progress → increase LRs
4. Only match BDEvan5 (1e-3) if nothing else works

---

## TL;DR

**Your LRs are fine! Don't change them yet.**

The main issues were:
- ❌ Noise too high (0.16, 0.7) → Fixed (0.1, 0.42)
- ❌ Entropy fighting Q-max → Fixed (disabled)
- ❌ Gradient clipping too strict → Fixed (10.0)

These fixes >> LR tuning. Test current LRs first!

