#!/usr/bin/env python3
"""
Bias Fixes for TD3 Training

This file contains the modifications needed to fix the biases detected in your TD3 agent.
Apply these changes to your main.py to get balanced training.
"""

import numpy as np

# ============================================================================
# FIX 1: IMPROVED EXPLORATION SETTINGS
# ============================================================================

# OLD (BIASED) SETTINGS:
# EXPL_SPEED_MIN, EXPL_SPEED_MAX = 0.15, 0.6  # TOO CONSERVATIVE!

# NEW (UNBIASED) SETTINGS:
EXPL_STEER_RANGE = 1.0         # Keep full steering range [-1.0, 1.0]
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 0.1, 0.9   # 🔧 FIX: Full speed range exploration
EXPL_HOLD_STEER_STEPS = 12     # Keep same steering for N steps
EXPL_HOLD_SPEED_STEPS = 6      # Keep same speed for M steps
EXPL_SMOOTH_ALPHA = 0.8        # Smoothing factor

print("🔧 Fix 1: Exploration now covers full speed range [0.1, 0.9]")
print("   - Agent will learn high-speed behaviors")
print("   - Should eliminate speed bias toward low values")

# ============================================================================
# FIX 2: DATA AUGMENTATION FOR SYMMETRY
# ============================================================================

def mirror_lidar_state(state):
    """
    Mirror a LiDAR state to create symmetric training data.
    
    Args:
        state: LiDAR scan array (1080 points typical)
    
    Returns:
        mirrored_state: Horizontally flipped LiDAR scan
    """
    # LiDAR points are arranged from right to left typically
    # Flipping the array mirrors the scan horizontally
    return np.flip(state).copy()

def mirror_action(action):
    """
    Mirror an action for symmetric training data.
    
    Args:
        action: [steering, speed] where steering in [-1, 1], speed in [0, 1]
    
    Returns:
        mirrored_action: [flipped_steering, same_speed]
    """
    mirrored_action = action.copy()
    mirrored_action[0] = -action[0]  # Flip steering: left <-> right
    # Speed stays the same: mirrored_action[1] = action[1]
    return mirrored_action

def add_augmented_experience(buffer, state, action, next_state, reward, done, augmentation_prob=0.5):
    """
    Add both original and potentially mirrored experience to buffer.
    
    Args:
        buffer: Replay buffer
        state, action, next_state, reward, done: Experience tuple
        augmentation_prob: Probability of adding mirrored data (0.5 = 50% chance)
    """
    # Always add original experience
    buffer.add(state, action, next_state, reward, done)
    
    # Randomly add mirrored experience for symmetry
    if np.random.random() < augmentation_prob:
        mirrored_state = mirror_lidar_state(state)
        mirrored_action = mirror_action(action)
        mirrored_next_state = mirror_lidar_state(next_state)
        
        # Reward should be the same for mirrored scenarios
        buffer.add(mirrored_state, mirrored_action, mirrored_next_state, reward, done)

print("🔧 Fix 2: Data augmentation with mirrored states")
print("   - 50% chance to add mirrored (left<->right) training data")
print("   - Should eliminate steering bias and improve symmetry")

# ============================================================================
# FIX 3: IMPROVED REWARD BALANCING
# ============================================================================

def improved_reward_weights():
    """
    Improved reward weights to encourage balanced behavior.
    """
    weights = {
        'w_progress': 1.5,        # Forward progress
        'w_clearance': 0.6,       # Safe distance to obstacles  
        'w_speed_cmd': 0.8,       # 🔧 FIX: Increased from 0.5 to encourage higher speeds
        'w_steer_pen': 0.1,       # 🔧 FIX: Reduced from 0.15 to allow more steering
        'w_yaw_pen': 0.05,        # Stability penalty
        'w_near_crash': 0.5,      # Near-collision penalty
        'w_min_speed_pen': 0.8,   # 🔧 FIX: Reduced from 1.0 to be less harsh on low speeds
        'w_extreme_steer_pen': 0.3, # 🔧 FIX: Reduced from 0.5 to allow more aggressive steering
        'collision_penalty': 100.0
    }
    return weights

print("🔧 Fix 3: Rebalanced reward weights")
print("   - Increased speed reward to encourage higher speeds")
print("   - Reduced steering penalties to allow more diverse actions")

# ============================================================================
# FIX 4: BIAS MONITORING DURING TRAINING
# ============================================================================

class BiasMonitor:
    """Monitor bias development during training."""
    
    def __init__(self, check_interval=1000):
        self.check_interval = check_interval
        self.step_count = 0
        self.recent_actions = []
        
    def add_action(self, action):
        """Add action to monitoring."""
        self.step_count += 1
        self.recent_actions.append(action.copy())
        
        # Keep only recent actions
        if len(self.recent_actions) > self.check_interval:
            self.recent_actions.pop(0)
        
        # Check bias periodically
        if self.step_count % self.check_interval == 0:
            self.check_bias()
    
    def check_bias(self):
        """Check for bias in recent actions."""
        if len(self.recent_actions) < 100:
            return
            
        actions = np.array(self.recent_actions)
        steering = actions[:, 0]
        speed = actions[:, 1]
        
        steering_bias = np.mean(steering)
        speed_bias = np.mean(speed)
        
        print(f"\n📊 Bias Monitor (last {len(actions)} actions):")
        print(f"   Steering bias: {steering_bias:.4f} ({'RIGHT' if steering_bias > 0.05 else 'LEFT' if steering_bias < -0.05 else 'OK'})")
        print(f"   Speed bias: {speed_bias:.4f} ({'HIGH' if speed_bias > 0.6 else 'LOW' if speed_bias < 0.4 else 'OK'})")
        
        # Warnings
        if abs(steering_bias) > 0.1:
            print(f"   ⚠️  Strong steering bias detected!")
        if speed_bias < 0.3 or speed_bias > 0.8:
            print(f"   ⚠️  Speed bias detected!")

print("🔧 Fix 4: Real-time bias monitoring during training")
print("   - Monitor every 1000 steps for developing biases")
print("   - Early warning system for training issues")

# ============================================================================
# FIX 5: PROGRESSIVE EXPLORATION SCHEDULE
# ============================================================================

def get_exploration_params(total_steps, start_timesteps):
    """
    Progressive exploration that gradually shifts from exploration to policy.
    
    Args:
        total_steps: Current training step
        start_timesteps: When to start using policy (e.g., 5000)
    
    Returns:
        dict with exploration parameters
    """
    if total_steps < start_timesteps * 0.3:
        # Phase 1: Wide exploration (first 30% of exploration period)
        return {
            'speed_min': 0.1,
            'speed_max': 0.9,
            'steer_range': 1.0,
            'noise_level': 0.05,
            'phase': 'wide_exploration'
        }
    elif total_steps < start_timesteps * 0.7:
        # Phase 2: Focused exploration (middle 40% of exploration period)
        return {
            'speed_min': 0.2,
            'speed_max': 0.8,
            'steer_range': 0.8,
            'noise_level': 0.03,
            'phase': 'focused_exploration'
        }
    elif total_steps < start_timesteps:
        # Phase 3: Conservative exploration (last 30% of exploration period)
        return {
            'speed_min': 0.3,
            'speed_max': 0.7,
            'steer_range': 0.6,
            'noise_level': 0.02,
            'phase': 'conservative_exploration'
        }
    else:
        # Phase 4: Policy with minimal noise
        return {
            'noise_level': 0.01,
            'phase': 'policy'
        }

print("🔧 Fix 5: Progressive exploration schedule")
print("   - Starts with wide exploration, gradually focuses")
print("   - Ensures full action space coverage early in training")

# ============================================================================
# USAGE INSTRUCTIONS
# ============================================================================

print("\n" + "="*60)
print("HOW TO APPLY THESE FIXES TO YOUR main.py:")
print("="*60)
print("1. Replace exploration settings with new values")
print("2. Replace buffer.add() calls with add_augmented_experience()")
print("3. Update reward weights using improved_reward_weights()")
print("4. Add BiasMonitor to your training loop")
print("5. Optional: Use progressive exploration schedule")
print("\nSee the detailed implementation examples below...")
print("="*60)
