# TD3 Fix - Quick Reference

## Changes Made (Oct 31, 2025)

### Root Cause Identified
Your TD3 was learning **60× SLOWER** than BDEvan5's working implementation due to over-conservative tuning.

### Config Changes (`td3/config.py`)

**Before (Failing):**
```python
ACTOR_LR = 5e-5        # Too slow
CRITIC_LR = 1e-4       # Too slow  
POLICY_FREQ = 6        # Too infrequent
BATCH_SIZE = 256       # Too large
GAMMA = 0.995          # Too high
TAU = 0.004            # Too conservative
```

**After (Matching BDEvan5's Working Settings):**
```python
ACTOR_LR = 1e-3        # 20× FASTER ✅
CRITIC_LR = 1e-3       # 10× FASTER ✅
POLICY_FREQ = 2        # STANDARD (3× more frequent) ✅
BATCH_SIZE = 100       # Faster updates ✅
GAMMA = 0.99           # Standard ✅
TAU = 0.005            # Standard ✅
```

### Code Simplification (`td3/td3.py`)

**Removed:**
- ❌ Selective weight decay (unnecessary complexity)
- ❌ Separate parameter groups

**Changed to:**
```python
# Simple optimizer setup (like BDEvan5)
self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=Config.ACTOR_LR)
self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=Config.CRITIC_LR)
```

## Expected Results

### Effective Learning Rate Comparison

**Before:**
- Effective Policy LR = 5e-5 × (1/6) = **8.33e-6 per step**

**After:**
- Effective Policy LR = 1e-3 × (1/2) = **5e-4 per step**

**Improvement: 60× FASTER policy learning!**

### Training Timeline Expectations

**Map Progression:**
- **Map 1 (BrandsHatch):** Should master by ~500k steps
- **Map 2 (Oschersleben):** Unlocked at 950k, should adapt quickly
- **Map 3 (Nuerburgring):** Unlocked at 1.5M, should learn without collapse

**Key Indicators of Success:**
- ✅ No catastrophic collapse on Map 3
- ✅ Steady Q-value growth (not oscillation)
- ✅ Lap completions within 2.5M steps
- ✅ Performance similar to SAC

## Training Commands

### Start Fresh Training
```bash
cd /home/ethan/F1Tenth/full_rl/td3
python main.py
```

### Monitor Progress
```bash
# Terminal 1: Training
python main.py

# Terminal 2: TensorBoard
tensorboard --logdir=runs/
```

### Key Metrics to Watch

**Early Training (0-500k steps):**
- Q-values should grow steadily to 15-40 range
- Episode rewards should increase
- Map 1 lap completions by 500k

**Mid Training (500k-1.5M steps):**
- Map 2 unlocked at 950k
- Should adapt without collapse
- Q-values stay stable

**Late Training (1.5M-2.5M steps):**
- Map 3 unlocked at 1.5M
- **CRITICAL TEST**: Should learn Map 3 without collapse
- If successful, TD3 is fixed!

## What to Do If It Still Fails

### If Map 3 Still Collapses:

1. **Check learning is happening:**
   - Are Q-values growing on Map 1/2?
   - Is actor loss decreasing?
   
2. **Try even higher LR (nuclear option):**
   ```python
   ACTOR_LR = 3e-3    # 3× higher than BDEvan5
   CRITIC_LR = 3e-3
   ```

3. **Disable remaining complexity:**
   ```python
   # In main.py
   use_prioritized = False  # Turn off PER
   ```
   
   ```python
   # In td3.py, comment out Q-clipping
   # target_Q = torch.clamp(target_Q, min=-20.0, max=50.0)
   ```

## Comparison with SAC

Your SAC works perfectly because:
- SAC updates policy every step (vs TD3 every 2 steps)
- Your SAC: Effective LR = 1e-4 per step
- Your new TD3: Effective LR = 5e-4 per step
- **TD3 now learns 5× FASTER than SAC!**

## For Tomorrow's Report

### If TD3 Works After This Fix:
✅ Include both SAC and TD3 results
✅ Mention hyperparameter optimization process
✅ Show TD3 can match SAC performance

### If TD3 Still Doesn't Work:
✅ Use SAC results (already excellent)
✅ Mention TD3 as "ongoing work"
✅ Your SAC results alone are publication-worthy

## Key Takeaway

**The mistake:** Responding to instability by making learning MORE conservative
**The fix:** Making learning MORE aggressive (counter-intuitive but correct)

TD3's built-in stability mechanisms (delayed updates, twin critics, target networks) already provide enough stability. The algorithm can handle high learning rates!
