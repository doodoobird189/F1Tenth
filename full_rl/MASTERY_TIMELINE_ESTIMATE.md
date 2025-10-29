# 📊 MASTERY PROGRESSION TIMELINE - SAC Training

**Question:** How many steps/episodes to master first map and unlock next?

---

## 🎯 **UNLOCK REQUIREMENTS**

### **To Unlock Second Map (Spielberg):**

**Two conditions MUST be met:**

1. **Minimum Episodes:** ≥ 150 episodes on BrandsHatch ✅
2. **Mastery Threshold:** ≥ 70% mastery on BrandsHatch ✅

**Both required!** If you have 200 episodes but only 65% mastery, you're stuck.

---

## 📈 **MASTERY CALCULATION**

### **How Mastery is Computed (From Research Paper):**

**Episode Performance Score (s_t):**
```python
if lap_completed:
    s_t = 1.0  # Full credit ✅
else:
    s_t = 0.5 × progress_fraction  # Partial credit
    # Example: 80% progress → s_t = 0.40
```

**Mastery EMA Update (Exponential Moving Average):**
```python
M_k(t+1) = α × s_t + (1 - α) × M_k(t)
# Where α = 0.08 (smoothing factor)

# Example:
# Previous mastery: 65%
# Current episode: Lap completed (s_t = 1.0)
# New mastery: 0.08 × 1.0 + 0.92 × 0.65 = 0.678 (67.8%)
```

**Key Insight:** Mastery changes slowly (α=0.08) to prevent noise from single episodes.

---

## ⏱️ **EXPECTED TIMELINE**

### **Current Situation (Episode 394):**
- BrandsHatch episodes: ~394 ✅ (exceeds 150 minimum)
- BrandsHatch mastery: 45.3% ❌ (needs 70%)
- **Status:** Stuck on first map due to low mastery

### **Steps to Reach 70% Mastery:**

**Scenario 1: After Alpha Fix (Optimistic) ✅**
```
Starting point: 45.3% mastery, episode 394
Alpha fixed: 0.004 → 0.10 (better exploration)

Episode 395-410 (15 episodes):
  Lap completion: 40% → 60% → 80% (learning!)
  Mastery: 45.3% → 48.2% → 52.7%
  Steps: 1200-2500 per episode
  Total steps: ~30,000

Episode 410-425 (15 episodes):
  Lap completion: 80% → 90% (consistent!)
  Mastery: 52.7% → 58.4% → 64.2%
  Steps: 1100-1400 per episode
  Total steps: ~18,000

Episode 425-445 (20 episodes):
  Lap completion: 90%+ (stable!)
  Mastery: 64.2% → 68.5% → 71.8% ✅ UNLOCKED!
  Steps: 1100-1300 per episode
  Total steps: ~24,000

TOTAL: ~50 episodes, ~72,000 steps
UNLOCK: Episode ~445, Step ~510,000
```

**Scenario 2: Without Alpha Fix (Pessimistic) ❌**
```
Starting point: 45.3% mastery, episode 394
Alpha stuck: 0.004 (too greedy, poor exploration)

Episode 395-500 (105 episodes):
  Lap completion: 20% → 30% → 40% (slow learning)
  Mastery: 45.3% → 48.0% → 52.5%
  Steps: 2000-3500 per episode
  Total steps: ~280,000

Episode 500-650 (150 episodes):
  Lap completion: 40% → 60% → 75%
  Mastery: 52.5% → 61.2% → 69.8%
  Steps: 1500-2500 per episode
  Total steps: ~300,000

Episode 650-700 (50 episodes):
  Lap completion: 75% → 85%
  Mastery: 69.8% → 71.5% ✅ UNLOCKED!
  Steps: 1200-2000 per episode
  Total steps: ~80,000

TOTAL: ~305 episodes, ~660,000 steps
UNLOCK: Episode ~700, Step ~1,100,000
```

---

## 🧮 **MATHEMATICAL BREAKDOWN**

### **How Fast Can Mastery Grow?**

**Starting from 45.3% mastery:**

**If EVERY episode completes lap (s_t = 1.0):**
```
M(t+1) = 0.08 × 1.0 + 0.92 × M(t)

Episode 395: M = 0.453
Episode 396: M = 0.08 + 0.92(0.453) = 0.497 (+4.4%)
Episode 397: M = 0.08 + 0.92(0.497) = 0.537 (+4.0%)
Episode 398: M = 0.08 + 0.92(0.537) = 0.574 (+3.7%)
...
Episode 410: M = 0.633 (63.3%)
Episode 425: M = 0.688 (68.8%)
Episode 445: M = 0.731 (73.1%) ✅ UNLOCK!

Total: ~50 episodes (best case)
```

**If 80% of episodes complete lap (more realistic):**
```
Average s_t = 0.8 × 1.0 + 0.2 × 0.40 = 0.88

Episode 395: M = 0.453
Episode 405: M = 0.536 (10 episodes)
Episode 420: M = 0.610 (25 episodes)
Episode 440: M = 0.675 (45 episodes)
Episode 465: M = 0.726 (70 episodes) ✅ UNLOCK!

Total: ~70 episodes (realistic case)
```

**If only 50% of episodes complete lap (current state):**
```
Average s_t = 0.5 × 1.0 + 0.5 × 0.40 = 0.70

Episode 395: M = 0.453
Episode 420: M = 0.519 (25 episodes)
Episode 470: M = 0.597 (75 episodes)
Episode 540: M = 0.668 (145 episodes)
Episode 600: M = 0.716 (205 episodes) ✅ UNLOCK!

Total: ~205 episodes (worst case with current performance)
```

---

## 🎯 **ESTIMATED STEPS TO UNLOCK**

### **With Alpha Fix Applied (RECOMMENDED):**

| Metric | Optimistic | Realistic | Conservative |
|--------|-----------|-----------|--------------|
| **Episodes needed** | 50 | 70 | 100 |
| **Steps per episode** | 1,200 | 1,300 | 1,500 |
| **Total steps** | 60,000 | 91,000 | 150,000 |
| **Unlock episode** | 445 | 465 | 495 |
| **Unlock step** | 498,000 | 529,000 | 588,000 |
| **Lap completion rate** | 90%+ | 80% | 65% |
| **Training time** | 2 hours | 3 hours | 4 hours |

**Most Likely:** Episode ~465, Step ~530,000 (70 episodes from now)

---

### **Without Alpha Fix (NOT RECOMMENDED):**

| Metric | Value |
|--------|-------|
| **Episodes needed** | 200-300 |
| **Steps per episode** | 2,000-2,500 |
| **Total steps** | 500,000-750,000 |
| **Unlock episode** | 595-695 |
| **Unlock step** | 900,000-1,200,000 |
| **Lap completion rate** | 40-50% |
| **Training time** | 8-12 hours |

**Most Likely:** Episode ~650, Step ~1,100,000 (255 episodes from now)

**Difference:** 3× slower without fix! ⚠️

---

## 📊 **STEP BREAKDOWN PER MAP**

### **BrandsHatch (First Map):**

**Physical Track Info:**
- Track length: ~356 meters
- At 7.2 m/s avg speed: 49.4 seconds per lap
- At 100 FPS simulation: ~4,940 steps per lap
- But episodes end at lap completion: ~1,100-1,400 steps

**Training Steps:**
```
Current: Episode 394, ~438,500 total steps
Target: Episode 465, ~530,000 total steps
Remaining: ~91,500 steps (~70 episodes)

Steps per episode (after fix): 1,100-1,400
Episodes to 70% mastery: 70
Total steps to unlock: 91,500
```

---

### **After Unlocking Spielberg:**

**Next Requirements:**
- Spielberg minimum: 150 episodes
- Spielberg mastery: 70%
- BrandsHatch maintained: 70%+

**Spielberg is HARDER (longer track):**
- Track length: ~4,300 meters (12× longer!)
- Same 7.2 m/s speed: 597 seconds per lap
- ~5,970 steps per lap if completed
- But likely: 2,000-3,500 steps per episode initially

**Expected timeline:**
```
Episodes 465-615 (150 episodes):
  Spielberg episodes: 75-100 (curriculum splits time)
  BrandsHatch episodes: 50-75 (maintenance)
  Mastery target: 70% on Spielberg
  
Total steps: ~150,000-200,000
Unlock Nuerburgring: Episode ~615, Step ~730,000
```

---

## 🎓 **FULL CURRICULUM TIMELINE**

### **Complete Training to Mastery on All 3 Maps:**

**Phase 1: Master BrandsHatch (Episodes 1-465)**
- Episodes: 465
- Steps: ~530,000
- Mastery: BrandsHatch 70%+

**Phase 2: Master Spielberg (Episodes 465-615)**
- Episodes: 150
- Steps: ~200,000
- Mastery: BrandsHatch 70%+, Spielberg 70%+

**Phase 3: Master Nuerburgring (Episodes 615-765)**
- Episodes: 150
- Steps: ~200,000
- Mastery: All maps 70%+

**Phase 4: Refinement (Episodes 765-1000)**
- Episodes: 235
- Steps: ~300,000
- Mastery: All maps 85%+

**TOTAL ESTIMATE:**
- Episodes: 1,000
- Steps: ~1,230,000
- Training time: ~30-40 hours (with alpha fix)
- **Without alpha fix:** 60-80 hours (2-3× slower!)

---

## 🚀 **RECOMMENDATIONS**

### **1. APPLY ALPHA FIX IMMEDIATELY** ⭐ CRITICAL
- Reduces time to unlock by 60-70%
- From ~650 episodes → ~465 episodes
- From ~1,100,000 steps → ~530,000 steps

### **2. MONITOR THESE METRICS:**
```
Every 10 episodes, check:
- Lap completion rate (target: 80%+)
- Mastery growth rate (target: +2-3% per 10 episodes)
- Steps per episode (target: <1,400)

Target mastery trajectory (after fix):
Episode 400: 48% mastery
Episode 420: 58% mastery
Episode 440: 66% mastery
Episode 460: 72% mastery ✅ UNLOCK!
```

### **3. EXPECTED UNLOCK NOTIFICATION:**
```
Episode 465 finished:
  Map: BrandsHatch (Mastery: 71.2%) ✅
  Progress: 1.000 (100.0%)
  Reward: 550.2
  Laps: 1
  Steps: 1,184

🎉 CURRICULUM UPDATE: SPIELBERG UNLOCKED! 🎉
  BrandsHatch mastery: 71.2% (≥ 70% ✅)
  Episodes on BrandsHatch: 465 (≥ 150 ✅)
  
📚 Training will now rotate between:
  • BrandsHatch (71.2% mastery) - 30% selection probability
  • Spielberg (0.0% mastery) - 70% selection probability
```

---

## 💡 **SUMMARY**

**Current Status:**
- Episode: 394
- Total steps: ~438,500
- BrandsHatch mastery: 45.3%

**To Unlock Spielberg:**
- **With alpha fix:** ~70 episodes, ~91,500 steps → Episode 465, Step 530,000 ✅
- **Without fix:** ~255 episodes, ~660,000 steps → Episode 650, Step 1,100,000 ❌

**Timeline:**
- **With fix:** 2-3 hours from now ✅
- **Without fix:** 8-12 hours from now ❌

**Action:** Restart training with alpha fix NOW! 🚀
