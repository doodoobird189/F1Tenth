#!/usr/bin/env python3
"""
Step-by-Step Implementation Guide

This shows exactly what changes to make in your main.py to fix the biases.
"""

# ============================================================================
# STEP 1: FIX EXPLORATION SETTINGS
# ============================================================================

print("STEP 1: Fix exploration settings in main.py")
print("-" * 40)
print("FIND this section around line 118:")
print("""
# OLD (BIASED):
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 0.15, 0.6  # ❌ Too conservative!
""")
print("REPLACE with:")
print("""
# NEW (FIXED):
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 0.1, 0.9   # ✅ Full speed range
""")

# ============================================================================
# STEP 2: ADD DATA AUGMENTATION FUNCTIONS
# ============================================================================

print("\nSTEP 2: Add data augmentation functions")
print("-" * 40)
print("ADD these functions after your existing functions (around line 170):")

data_augmentation_code = '''
def mirror_lidar_state(state):
    """Mirror LiDAR state for data augmentation."""
    return np.flip(state).copy()

def mirror_action(action):
    """Mirror action for data augmentation."""
    mirrored = action.copy()
    mirrored[0] = -action[0]  # Flip steering
    return mirrored

def add_augmented_experience(buffer, state, action, next_state, reward, done, prob=0.5):
    """Add original and optionally mirrored experience."""
    # Always add original
    buffer.add(state, action, next_state, reward, done)
    
    # 50% chance to add mirrored version
    if np.random.random() < prob:
        mirrored_state = mirror_lidar_state(state)
        mirrored_action = mirror_action(action)
        mirrored_next_state = mirror_lidar_state(next_state)
        buffer.add(mirrored_state, mirrored_action, mirrored_next_state, reward, done)
'''

print(data_augmentation_code)

# ============================================================================
# STEP 3: REPLACE BUFFER.ADD CALLS
# ============================================================================

print("\nSTEP 3: Replace buffer.add() calls")
print("-" * 40)
print("FIND this line around line 280:")
print("""
# OLD:
buffer.add(state, action, next_state, reward, float(done))
""")
print("REPLACE with:")
print("""
# NEW:
add_augmented_experience(buffer, state, action, next_state, reward, float(done))
""")

# ============================================================================
# STEP 4: UPDATE REWARD WEIGHTS
# ============================================================================

print("\nSTEP 4: Update reward weights")
print("-" * 40)
print("FIND the reward weights section around line 86:")
print("""
# OLD WEIGHTS:
w_speed_cmd  = 0.5   # Too low - discourages speed
w_steer_pen  = 0.15  # Too high - discourages steering
w_min_speed_pen = 1.0  # Too harsh on low speeds
w_extreme_steer_pen = 0.5  # Too harsh on aggressive steering
""")
print("REPLACE with:")
print("""
# NEW WEIGHTS:
w_speed_cmd  = 0.8   # ✅ Encourage more speed
w_steer_pen  = 0.1   # ✅ Allow more steering freedom
w_min_speed_pen = 0.8  # ✅ Less harsh on low speeds
w_extreme_steer_pen = 0.3  # ✅ Allow more aggressive maneuvers
""")

# ============================================================================
# STEP 5: ADD BIAS MONITORING
# ============================================================================

print("\nSTEP 5: Add bias monitoring")
print("-" * 40)
print("ADD this class before main() function:")

bias_monitor_code = '''
class BiasMonitor:
    def __init__(self, check_interval=1000):
        self.check_interval = check_interval
        self.step_count = 0
        self.recent_actions = []
        
    def add_action(self, action):
        self.step_count += 1
        self.recent_actions.append(action.copy())
        
        if len(self.recent_actions) > self.check_interval:
            self.recent_actions.pop(0)
        
        if self.step_count % self.check_interval == 0:
            self.check_bias()
    
    def check_bias(self):
        if len(self.recent_actions) < 100:
            return
            
        actions = np.array(self.recent_actions)
        steering_bias = np.mean(actions[:, 0])
        speed_bias = np.mean(actions[:, 1])
        
        print(f"\\n📊 Bias Check: Steering={steering_bias:.3f}, Speed={speed_bias:.3f}")
        if abs(steering_bias) > 0.1:
            print(f"   ⚠️  Steering bias detected!")
        if speed_bias < 0.3 or speed_bias > 0.8:
            print(f"   ⚠️  Speed bias detected!")
'''

print(bias_monitor_code)

print("\nThen INITIALIZE the monitor in main():")
print("""
# ADD this line after creating the agent:
bias_monitor = BiasMonitor(check_interval=1000)
""")

print("\nAnd ADD this line after choosing each action:")
print("""
# ADD after action selection:
bias_monitor.add_action(action)
""")

print("\n" + "="*60)
print("COMPLETE IMPLEMENTATION EXAMPLE")
print("="*60)
