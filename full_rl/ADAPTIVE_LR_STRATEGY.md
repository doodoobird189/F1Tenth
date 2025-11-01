# Adaptive Learning Rate Strategy for TD3

## Problem Identified

**Current Setup:**
- ACTOR_LR = 1e-4, CRITIC_LR = 5e-4 (conservative)
- ✅ Works great for BrandsHatch (72.3% mastery) and Spielberg (75.4% mastery)
- ❌ Fails for Nuerburgring (1.3% mastery after 1116 episodes)

**Root Cause:**
- Conservative LR prevents catastrophic forgetting between maps
- But conservative LR is too slow to learn the hardest map (Nuerburgring)
- Need **adaptive LR** that increases when encountering hard maps

---

## Solution 1: Hard Map LR Boost (RECOMMENDED)

### Strategy:
When Nuerburgring is unlocked, temporarily boost LR to accelerate learning.

### Implementation:

```python
# td3/config.py - Add these parameters

# Adaptive Learning Rate for hard maps
ADAPTIVE_LR = {
    'enable': True,
    'base_actor_lr': 1e-4,        # Base LR for easy maps
    'base_critic_lr': 5e-4,       # Base LR for easy maps
    'boost_actor_lr': 5e-4,       # Boosted LR for hard maps (5× increase)
    'boost_critic_lr': 1e-3,      # Boosted LR for hard maps (2× increase)
    'boost_maps': ['Nuerburgring'], # Maps that trigger LR boost
    'boost_duration': 300,         # Episodes to keep boost active
    'gradual_decay': True,         # Gradually reduce back to base LR
}
```

### Timeline:

**Phase 1: BrandsHatch (Episodes 0-323)**
- LR = 1e-4 (base)
- Result: 72.3% mastery ✅

**Phase 2: Spielberg (Episodes 323-473)**
- LR = 1e-4 (base)
- Result: 75.4% mastery ✅

**Phase 3: Nuerburgring Unlocked (Episode ~473)**
- **LR boost activated**: 1e-4 → 5e-4 (actor), 5e-4 → 1e-3 (critic)
- Train for 300 episodes with boosted LR
- **Expected**: Learn Nuerburgring quickly without forgetting others

**Phase 4: Stabilization (Episode ~773+)**
- Gradually decay LR back to base (1e-4)
- Fine-tune all three maps
- Maintain mastery across all maps

---

## Solution 2: Curriculum-Aware LR Schedule

### Strategy:
Use different LR for each curriculum phase.

```python
# td3/config.py

LR_SCHEDULE = {
    'phase1': {  # Easy maps only (BrandsHatch)
        'actor_lr': 1e-4,
        'critic_lr': 5e-4,
        'episodes': 400,
    },
    'phase2': {  # Medium maps (BrandsHatch + Spielberg)
        'actor_lr': 2e-4,
        'critic_lr': 7e-4,
        'episodes': 500,
    },
    'phase3': {  # All maps (including Nuerburgring)
        'actor_lr': 5e-4,  # Boost to learn hard map
        'critic_lr': 1e-3,
        'episodes': 800,
    },
    'phase4': {  # Fine-tuning
        'actor_lr': 1e-4,  # Reduce back for stability
        'critic_lr': 5e-4,
        'episodes': float('inf'),
    }
}
```

---

## Solution 3: Performance-Based LR Adjustment (ADVANCED)

### Strategy:
Automatically increase LR when a map shows poor mastery.

```python
# Pseudo-code for main.py

def adjust_learning_rate(curriculum_status):
    for map_name, stats in curriculum_status.items():
        if stats['mastery'] < 0.05 and stats['episodes'] > 200:
            # Map is hard and not improving - boost LR
            increase_lr(factor=3.0)
            print(f"🔥 Boosting LR for {map_name}")
        elif stats['mastery'] > 0.70:
            # Map is mastered - reduce LR for stability
            decrease_lr(factor=0.5)
            print(f"✅ Reducing LR - {map_name} mastered")
```

---

## Recommended Implementation (Quick Fix)

### For Your Current Run:

Since you're already deep into training, manually adjust the LR:

```python
# td3/config.py

# Increase LR to help with Nuerburgring
ACTOR_LR = 5e-4       # 5× increase from 1e-4
CRITIC_LR = 1e-3      # 2× increase from 5e-4
```

**Why this works:**
1. **BrandsHatch & Spielberg already mastered** - stored in replay buffer
2. **Replay buffer prevents catastrophic forgetting** - old experiences still sampled
3. **Higher LR accelerates Nuerburgring learning** - can finally make progress
4. **Won't destroy previous learning** - diverse replay buffer protects it

### Expected Results:

**Before (LR=1e-4):**
- Nuerburgring: 1.3% mastery after 1116 episodes ❌

**After (LR=5e-4):**
- Nuerburgring: Should reach 10-20% mastery in 200-300 episodes ✅
- BrandsHatch/Spielberg: Should maintain 70%+ mastery ✅

---

## Why This Works: Replay Buffer Protection

### Key Insight:
Your replay buffer contains ~500k transitions from all three maps:

```
BrandsHatch:   20.3% × 500k = 101,500 transitions
Spielberg:      9.4% × 500k =  47,000 transitions  
Nuerburgring:  70.2% × 500k = 351,000 transitions
```

**What this means:**
- Even if you train on Nuerburgring 100% of the time
- Each batch (size=100) contains ~20 BrandsHatch + ~9 Spielberg experiences
- **These 29 easy-map samples prevent forgetting!**

**Higher LR is safe because:**
1. ✅ Replay buffer diversity maintains old knowledge
2. ✅ Target networks smooth rapid updates
3. ✅ Delayed policy updates (POLICY_FREQ=2) provide stability
4. ✅ You're not starting from scratch - building on existing knowledge

---

## Comparison with Your Previous Experiments

### Experiment 1: LR = 3e-3
- ❌ Too high from the start
- ❌ Caused catastrophic forgetting early
- ❌ Couldn't stabilize on any map

### Experiment 2: LR = 1e-4 (Current)
- ✅ Stable, learned easy maps well
- ❌ Too low for hard map
- ❌ Stuck at 1.3% Nuerburgring mastery

### Experiment 3: LR = 5e-4 (Proposed)
- ✅ Stable enough (replay buffer protection)
- ✅ Fast enough for Nuerburgring
- ✅ **Goldilocks for your curriculum setup**

---

## Alternative: Just Focus on Nuerburgring

### Nuclear Option:
Temporarily set curriculum to **Nuerburgring only**:

```python
# In main.py or config.py
# Force training on Nuerburgring only for 500 episodes

FORCE_SINGLE_MAP = "Nuerburgring"  # Override curriculum
ACTOR_LR = 7e-4  # Even higher since single-task
```

**After 500 episodes:**
- Switch back to multi-map rotation
- Reduce LR back to 1e-4
- Fine-tune all three maps

**Pros:**
- Fastest way to master Nuerburgring
- High LR safe for single map

**Cons:**
- Might forget BrandsHatch/Spielberg slightly
- Need extra fine-tuning phase after

---

## Final Recommendation

### Immediate Action (For Current Run):

```python
# td3/config.py

# Boost LR to help Nuerburgring
ACTOR_LR = 5e-4       # 5× increase
CRITIC_LR = 1e-3      # 2× increase  
POLICY_FREQ = 2       # Keep standard

# Keep training on all 3 maps
# Replay buffer will protect BrandsHatch/Spielberg knowledge
```

**Expected timeline:**
- **Episodes 1600-1800**: Nuerburgring mastery increases to 10-20%
- **Episodes 1800-2000**: Nuerburgring mastery reaches 40-50%
- **Episodes 2000-2200**: All three maps stable at 60-70% mastery

### Future Runs:

Implement adaptive LR strategy:
- Start with LR = 1e-4 for easy maps
- Boost to LR = 5e-4 when Nuerburgring unlocks
- Gradually decay back to 1e-4 after 300 episodes

This gives you:
✅ Stability for easy maps
✅ Speed for hard maps
✅ Final fine-tuning for all maps

---

## Key Insight: One-Size-Fits-All LR Doesn't Work

**The fundamental problem:**
- Easy maps need low LR (stability)
- Hard maps need high LR (speed)
- **You can't have both with fixed LR!**

**The solution:**
- Use adaptive LR that responds to curriculum difficulty
- Leverage replay buffer to prevent forgetting
- Higher LR is safe mid-training (not early training)

Your current situation is actually **PERFECT** for increasing LR:
1. ✅ Solid foundation (2 maps mastered)
2. ✅ Large diverse replay buffer
3. ✅ Clear target (learn Nuerburgring)
4. ✅ Protective mechanisms (replay buffer, target networks, delayed updates)

**Increase that LR and watch Nuerburgring mastery climb! 🚀**
