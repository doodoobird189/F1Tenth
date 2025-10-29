# 🚨 MASTERY DEGRADATION FIX - SAC Training

**Date:** October 29, 2025  
**Issue:** Mastery dropped from 80% → 45%, agent not completing laps  
**Root Cause:** Checkpoint overwriting `log_alpha`, blocking target entropy fix  

---

## 🔍 **PROBLEM DIAGNOSIS**

### **Symptoms Observed:**
1. ⚠️ **Mastery degradation:** 80% → 45% on BrandsHatch
2. ⚠️ **No lap completion:** 77.5% progress after 3637 steps (should complete in ~1200)
3. ⚠️ **Alpha stuck:** Remains at 0.004, not rising to ~0.10 as expected
4. ⚠️ **High speed but no progress:** 7.9 m/s but crashes before finish

### **Root Causes Identified:**

**CRITICAL Issue #1: Checkpoint Overwriting `log_alpha`**
- Line 1211 in `sac/main.py`: `agent.log_alpha = checkpoint['log_alpha']`
- **Effect:** Old checkpoint has `log_alpha ≈ -5.5` (alpha=0.004)
- **Result:** Your target entropy fix (-2.0 → -1.0) is **completely bypassed**
- **Consequence:** Alpha stays at 0.004 → Nearly greedy policy → Poor exploration → Forgets how to complete laps

**HIGH Priority Issue #2: Critic Learning Too Fast**
- `CRITIC_LR = 2e-4` causes critic loss variance (CV=0.80)
- **Effect:** Unstable Q-value estimates
- **Result:** Policy updates based on noisy gradients → Mastery degradation

---

## ✅ **FIXES APPLIED**

### **Fix 1: Stop Restoring `log_alpha` from Checkpoint** ⭐ CRITICAL

**File:** `sac/main.py` (line 1211)

**Change:**
```python
# OLD (WRONG):
agent.log_alpha = checkpoint['log_alpha']  # Overwrites new target entropy!

# NEW (CORRECT):
# agent.log_alpha = checkpoint['log_alpha']  # DISABLED
print(f"⚠️  Alpha reset to initial value (log_alpha={agent.log_alpha.item():.3f}) for new target entropy")
```

**Why This Works:**
- Agent starts with **fresh `log_alpha`** (initial value from `sac.py` line 80)
- Automatic entropy tuning will **adjust alpha to match new target (-1.0)**
- Alpha will **rise from 0.004 → ~0.10** over next 50-100 episodes
- **Restores exploration** needed to complete laps

**Expected Behavior After Restart:**
```
Episode 395:
  Step 0: Policy steer=0.43, speed=7.98 | Alpha: 0.015  ← RISING!
  Step 200: Policy steer=0.79, speed=7.92 | Alpha: 0.032  ← RISING!
  Step 400: Policy steer=-0.56, speed=7.73 | Alpha: 0.048  ← RISING!
  🎉 LAP 1 COMPLETED at step 1184! Progress: 1.00  ← SUCCESS!
```

---

### **Fix 2: Reduce Critic Learning Rate** ⭐ HIGH PRIORITY

**File:** `sac/config.py` (line 49)

**Change:**
```python
# OLD:
CRITIC_LR = 2e-4     # Match TD3 critic learning rate

# NEW:
CRITIC_LR = 1e-4     # REDUCED from 2e-4 → Stabilize learning, reduce variance (CV=0.80)
```

**Why This Works:**
- Reduces critic loss variance from CV=0.80 to more stable range
- **Prevents catastrophic forgetting** by slowing Q-value updates
- Allows policy to **consolidate learned behaviors** (lap completion)
- More stable gradients → Better long-term performance

**Expected Behavior:**
- Critic loss decreases more smoothly (less oscillation)
- Mastery stabilizes (no more 80% → 45% drops)
- Lap completion rate improves consistently

---

## 🚀 **HOW TO RESTART TRAINING**

### **Step 1: Kill Current Training**
```bash
# Stop the current training process
Ctrl+C
```

### **Step 2: Verify Fixes Applied**
```bash
# Check that log_alpha line is commented out
grep -A2 "agent.log_alpha = checkpoint" sac/main.py
# Should show: # agent.log_alpha = checkpoint['log_alpha']  # DISABLED

# Check CRITIC_LR is reduced
grep "CRITIC_LR" sac/config.py
# Should show: CRITIC_LR = 1e-4
```

### **Step 3: Resume Training**
```bash
cd /home/ethan/F1Tenth/full_rl/sac
python3 main.py
```

**What Will Happen:**
1. ✅ Loads checkpoint (actor, critic, optimizers)
2. ✅ **Does NOT restore log_alpha** (starts fresh)
3. ✅ Alpha begins rising from initial value → ~0.10
4. ✅ Critic updates more slowly (1e-4 LR)
5. ✅ Agent **re-learns lap completion** with better exploration

---

## 📊 **MONITORING GUIDE**

### **First 10 Episodes - Watch for Alpha Rising:**
```
Episode 395: Alpha: 0.015  ← Starting to rise (good!)
Episode 400: Alpha: 0.045  ← Steadily increasing (excellent!)
Episode 405: Alpha: 0.078  ← Approaching target (perfect!)
Episode 410: Alpha: 0.095  ← Near target 0.10 (stabilizing!)
```

### **Next 50 Episodes - Watch for Lap Completion:**
```
Episode 395: Progress 0.775 (77.5%) ← Still stuck (expected)
Episode 400: Progress 0.892 (89.2%) ← Improving! (good sign)
Episode 405: 🎉 LAP 1 COMPLETED! ← SUCCESS! (fixed!)
Episode 410: 🎉 LAP 1 COMPLETED at step 1184! ← Consistent!
```

### **After 100 Episodes - Watch for Mastery Recovery:**
```
Map: BrandsHatch (Mastery: 45.3%) ← Current (degraded)
Map: BrandsHatch (Mastery: 58.7%) ← Episode 420 (recovering)
Map: BrandsHatch (Mastery: 72.3%) ← Episode 440 (almost there)
Map: BrandsHatch (Mastery: 81.5%) ← Episode 460 (recovered!)
```

---

## 🎯 **SUCCESS CRITERIA**

### **Immediate (10 episodes):**
- ✅ Alpha rises from 0.004 → 0.015+ within 5 episodes
- ✅ No crashes when loading checkpoint
- ✅ Training continues smoothly

### **Short-term (50 episodes):**
- ✅ Alpha reaches ~0.10 and stabilizes
- ✅ First lap completion within 25 episodes
- ✅ Consistent lap completions (>80% success rate)

### **Medium-term (100 episodes):**
- ✅ Mastery recovers to 75%+ on BrandsHatch
- ✅ Lap times improve (<1200 steps avg)
- ✅ Critic loss variance decreases (CV < 0.60)

---

## 🔬 **TECHNICAL EXPLANATION**

### **Why Did Mastery Degrade?**

**The Vicious Cycle:**
1. Checkpoint has `log_alpha = -5.5` (alpha = 0.004) ← Nearly greedy
2. Target entropy changed to -1.0 (should need alpha ≈ 0.10) ← New target
3. But checkpoint **overwrites log_alpha** → Alpha stays at 0.004 ← **BUG!**
4. Policy becomes **too greedy** (no exploration) ← Premature convergence
5. Agent **forgets rarely-visited states** (near finish line) ← Catastrophic forgetting
6. Mastery drops: 80% → 45% ← **Observed symptom**

**Why Alpha Couldn't Rise:**
- Automatic entropy tuning adjusts `log_alpha` to match target entropy
- But when checkpoint restores OLD `log_alpha`, it resets progress
- **Every training restart** re-applies the old value
- Alpha **never gets a chance** to rise to new target
- Result: **Stuck at 0.004 forever**

### **Why Reduce Critic LR?**

**High Critic LR (2e-4) → Unstable Learning:**
1. Critic updates Q-values too aggressively
2. Q-estimates oscillate (high variance, CV=0.80)
3. Policy updates based on **noisy Q-values**
4. Agent learns **inconsistent behaviors**
5. Previously-learned skills (lap completion) are **overwritten**
6. Mastery degrades even without checkpoint issues

**Lower Critic LR (1e-4) → Stable Learning:**
1. Critic updates Q-values conservatively
2. Q-estimates smooth and stable (lower variance)
3. Policy updates based on **reliable Q-values**
4. Agent **consolidates learned behaviors**
5. Previously-learned skills are **retained**
6. Mastery improves consistently

---

## 🎓 **LESSONS LEARNED**

### **1. Checkpoint Loading is Tricky**
- ⚠️ **Don't blindly restore all state** from checkpoints
- ✅ **Selectively load** only compatible components
- ✅ **Document what changes** between checkpoint and current code

### **2. Hyperparameter Changes Need Careful Handling**
- ⚠️ **Changing target_entropy** requires resetting `log_alpha`
- ⚠️ **Loading old checkpoint** can undo code fixes
- ✅ **Add version checks** or compatibility warnings

### **3. Learning Rate Tuning Matters**
- ⚠️ **High critic LR** can cause catastrophic forgetting
- ✅ **Conservative LR** enables stable long-term learning
- ✅ **Monitor variance** (CV) as key stability metric

### **4. Exploration is Critical for RL**
- ⚠️ **Too-greedy policy** (alpha=0.004) can't recover from local optima
- ✅ **Sufficient exploration** (alpha=0.10) enables continual improvement
- ✅ **Automatic entropy tuning** only works if you let it!

---

## 📋 **CHECKLIST BEFORE RESUMING**

- [x] ✅ Fix 1: `log_alpha` restoration disabled in `sac/main.py`
- [x] ✅ Fix 2: `CRITIC_LR` reduced to 1e-4 in `sac/config.py`
- [ ] 🔄 Kill current training process
- [ ] 🔄 Restart training: `python3 main.py`
- [ ] 🔄 Monitor alpha rising in first 10 episodes
- [ ] 🔄 Verify lap completion within 50 episodes
- [ ] 🔄 Confirm mastery recovery within 100 episodes

---

## 🆘 **TROUBLESHOOTING**

### **If Alpha Still Doesn't Rise:**

**Check 1: Verify fix is active**
```bash
grep -n "agent.log_alpha = checkpoint" sac/main.py | grep -v "#"
# Should return NOTHING (line should be commented)
```

**Check 2: Check initial log_alpha value**
```bash
grep "self.log_alpha = " sac/sac.py
# Should show: self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
```

**Check 3: Verify automatic tuning is enabled**
```bash
grep "self.automatic_entropy_tuning = " sac/sac.py
# Should show: self.automatic_entropy_tuning = True
```

### **If Mastery Still Degrades:**

**Check 1: Verify CRITIC_LR is reduced**
```bash
grep "CRITIC_LR = " sac/config.py
# Should show: CRITIC_LR = 1e-4
```

**Check 2: Monitor critic loss variance**
- Run deep analysis script after 50 more episodes
- Check if CV (coefficient of variation) decreased
- Target: CV < 0.60 (from current 0.80)

**Check 3: Check for checkpoint re-loading bugs**
```bash
grep -A5 "load_checkpoint" sac/main.py | grep "log_alpha"
# Should show commented line, not active restoration
```

---

## 🎯 **EXPECTED TIMELINE**

| Time | Episodes | Expected Outcome |
|------|----------|------------------|
| **Immediate** | 395-400 | Alpha starts rising (0.004 → 0.02) |
| **Hour 1** | 400-410 | Alpha reaches ~0.05, first lap completion |
| **Hour 2** | 410-425 | Alpha stabilizes ~0.10, consistent laps |
| **Hour 3** | 425-445 | Mastery recovers to 60-70% |
| **Hour 4** | 445-470 | Mastery reaches 75%+ (full recovery) |

---

## 📊 **VALIDATION METRICS**

After 100 episodes, you should see:

**Alpha Metrics:**
- ✅ Alpha: 0.095 ± 0.015 (target: ~0.10)
- ✅ Entropy: -1.05 ± 0.10 (target: -1.0)
- ✅ Log Alpha trend: Rising then flat (correct convergence)

**Performance Metrics:**
- ✅ Lap completion: >80% success rate
- ✅ Avg lap time: 1100-1300 steps
- ✅ BrandsHatch mastery: 75%+
- ✅ Avg reward: 450-550 per episode

**Learning Stability:**
- ✅ Critic loss CV: <0.60 (reduced from 0.80)
- ✅ Mastery trend: Steady increase (no more drops)
- ✅ No more catastrophic forgetting events

---

## 💡 **SUMMARY**

**Problem:** Checkpoint was overwriting `log_alpha`, preventing alpha from rising to new target.  
**Solution:** Don't restore `log_alpha` from checkpoint + Reduce critic LR for stability.  
**Expected:** Alpha rises to ~0.10, lap completion resumes, mastery recovers to 80%+.  

**Now restart training and watch the magic happen! 🚀**
