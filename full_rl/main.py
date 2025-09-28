import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import torch
import time
import os

# Initialize PyTorch device early
print("🔧 Initializing PyTorch device...")
try:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        # Test CUDA
        torch.randn(2, 2, device=device)
        print(f"✅ Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        print("⚠️ CUDA not available, using CPU")
except Exception as e:
    device = torch.device("cpu")
    print(f"⚠️ GPU initialization failed ({e}), using CPU")

from td3 import TD3
from buffer import ReplayBuffer
from config import Config
import pandas as pd
import random
# For learning curve monitoring
import matplotlib.pyplot as plt
import threading

from learning_curve import LearningCurveMonitor, SimpleRewardMonitor


def reset_env_random_centerline(env, centerline):
    idx = random.randint(0, len(centerline) - 1)
    x = centerline.iloc[idx, 0]
    y = centerline.iloc[idx, 1]
    # Add Gaussian noise to x, y
    x += np.random.normal(0, 0.2)  # 0.2m stddev, adjust as needed
    y += np.random.normal(0, 0.2)
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next, 0]
    y_next = centerline.iloc[idx_next, 1]
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    # Add Gaussian noise to yaw
    yaw += np.random.normal(0, 0.1)  # 0.1 rad stddev, adjust as needed
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

def reset_env_start_centerline(env, centerline):
    idx = 0
    x = centerline.iloc[idx, 0]
    y = centerline.iloc[idx, 1]
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next, 0]
    y_next = centerline.iloc[idx_next, 1]
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

def get_current_map(training_episode):
    """
    Get the current map based on the curriculum phase and training episode count.
    training_episode: Episode count after exploration warmup phase.
    """
    import random
    
    if training_episode <= Config.MAP_CURRICULUM['phase1_episodes']:
        # Phase 1: Single easiest map
        return random.choice(Config.MAP_CURRICULUM['phase1_maps'])
    
    elif training_episode <= (Config.MAP_CURRICULUM['phase1_episodes'] + 
                             Config.MAP_CURRICULUM['phase2_episodes']):
        # Phase 2: Single Austin map
        return random.choice(Config.MAP_CURRICULUM['phase2_maps'])
    
    elif training_episode <= (Config.MAP_CURRICULUM['phase1_episodes'] + 
                             Config.MAP_CURRICULUM['phase2_episodes'] + 
                             Config.MAP_CURRICULUM['phase3_episodes']):
        # Phase 3: Rotate across maps every N episodes
        phase3_start = Config.MAP_CURRICULUM['phase1_episodes'] + Config.MAP_CURRICULUM['phase2_episodes']
        episodes_in_phase3 = training_episode - phase3_start
        rotation_interval = Config.MAP_CURRICULUM['phase3_rotation_interval']
        
        map_index = (episodes_in_phase3 - 1) // rotation_interval
        available_maps = Config.MAP_CURRICULUM['phase3_maps']
        selected_map = available_maps[map_index % len(available_maps)]
        return selected_map
    
    else:
        # Phase 4: Random sampling from all maps
        return random.choice(Config.MAP_CURRICULUM['phase4_maps'])


def print_curriculum_info(training_episode, current_map):
    """Print information about the current curriculum phase."""
    phase1_end = Config.MAP_CURRICULUM['phase1_episodes']
    phase2_end = phase1_end + Config.MAP_CURRICULUM['phase2_episodes']
    phase3_end = phase2_end + Config.MAP_CURRICULUM['phase3_episodes']
    
    if training_episode <= phase1_end:
        phase = 1
        progress = f"{training_episode}/{phase1_end}"
    elif training_episode <= phase2_end:
        phase = 2
        progress = f"{training_episode - phase1_end}/{Config.MAP_CURRICULUM['phase2_episodes']}"
    elif training_episode <= phase3_end:
        phase = 3
        progress = f"{training_episode - phase2_end}/{Config.MAP_CURRICULUM['phase3_episodes']}"
    else:
        phase = 4
        progress = f"{training_episode - phase3_end}+"
    
    print(f"\n\n  🗺️ Curriculum Phase {phase} ({progress}) - Map: {current_map}")


def create_env_with_map(map_name):
    """Create F1TENTH environment with specified map"""
    map_path = f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=None  # Disable rendering to avoid pyglet conflicts
    )
    return env


def load_centerline_for_map(map_name):
    """Load centerline CSV for the specified map"""
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    return pd.read_csv(centerline_path, header=0, sep=',')


def create_env():
    """Create F1TENTH environment"""
    # map_path = os.path.join(os.path.dirname(__file__), f'f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_map')
    
    map_path = f'f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_map'
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=None  # Disable rendering to avoid pyglet conflicts
    )
    return env

def get_state(obs, last_action=None):
    """
    Extract and normalize state vector from observations
    LiDAR range: [0.259861, 30.040707] -> normalized to [0, 1]
    State includes: LiDAR scan + velocity/dynamics information
    
    Note: F1TENTH gym doesn't provide steering angle in observations,
    so we track the last action's steering command instead.
    """

    # lidar
    scan = np.array(obs['scans'][0]).astype(np.float32)
    MAX_LIDAR_RANGE = 30.040707
    MIN_LIDAR_RANGE = 0.259861

    # Clip outliers and normalize to [0, 1] range
    scan = np.clip(scan, MIN_LIDAR_RANGE, MAX_LIDAR_RANGE)
    scan = (scan - MIN_LIDAR_RANGE) / (MAX_LIDAR_RANGE - MIN_LIDAR_RANGE)

    # velocity and dynamics
    # Velocity (dynamic)
    vx = obs.get('linear_vels_x', [0.0])[0] / 8.0  # Normalize by max speed (8 m/s)
    vy = obs.get('linear_vels_y', [0.0])[0] / 8.0  # Normalize by max speed
    yaw_rate = obs.get('ang_vels_z', [0.0])[0] / 3.0  # Normalize by reasonable max yaw rate
    
    # Use last action's steering instead of poses_theta (which is heading, not steering)
    if last_action is not None:
        steering_angle = last_action[0] / 0.8  # Normalize by max steering [-0.8, 0.8] -> [-1, 1]
    else:
        steering_angle = 0.0  # Default when no previous action

    # Combine all features
    state = np.concatenate([
        scan,                    # LiDAR readings [0, 1]
        [vx],                   # Forward velocity [-1, 1]
        [vy],                   # Lateral velocity [-1, 1] 
        [yaw_rate],             # Yaw rate [-1, 1]
        [steering_angle]        # Steering angle [-1, 1]
    ])
    
    return state.astype(np.float32)

def compute_reward_normalized(prev_obs, obs, action, done, max_speed=8.0, dt=0.01, prev_steering=None):
    """
    Normalized reward for TD3 driving task.
    Key features:
      - Forward progress (normalized by max_speed)
      - Clearance (from LiDAR, normalized and squashed)
      - Small steering + smoothness penalties
      - Bounded crash penalty
    
    FIXED: No longer modifies obs - uses prev_steering parameter instead
    """

    # --- Forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)  # [0,1]

    # --- LiDAR clearance - FIXED: Wider sector and smoothing ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2
    # FIXED: Widen from 10% to 20% front sector for less noise sensitivity
    sector = scan[mid - n//10 : mid + n//10]  # 20% front (was 10%)
    front_min = float(np.min(sector))
    front_mean = float(np.mean(sector))
    # FIXED: Use median for better noise robustness
    front_median = float(np.median(sector))

    # FIXED: Blend min, median, and mean for smoother clearance metric
    clearance = 0.3 * front_min + 0.4 * front_median + 0.3 * front_mean
    clearance_norm = np.tanh(clearance / 5.0)  # smooth [0,1)

    # --- Steering penalty (normalized) ---
    steering = float(action[0])
    steering_pen = abs(steering) / 1.0  # ~[0,1]

    # --- Smoothness penalty (delta steering) - FIXED: Use parameter instead of obs corruption ---
    if prev_steering is not None:
        delta_steer = steering - prev_steering
        smooth_pen = abs(delta_steer) / 1.0
    else:
        smooth_pen = 0.0

    # --- Combine terms ---
    reward = (
        0.6 * vx_norm +               # forward progress
        0.3 * clearance_norm -        # keep distance
        0.2 * steering_pen -          # penalize sharp steering
        0.3 * smooth_pen              # penalize jerks
    )

    # --- Crash penalty (bounded) ---
    if done and front_min < 0.5:
        reward -= 5.0  # FIXED: Increased from 1.0 to 5.0 for stronger discouragement
    
    # --- Early warning penalties for risky behavior ---
    if front_min < 1.0:
        risk_penalty = 0.3 * (1.0 - front_min)  # Progressive penalty as clearance decreases
        reward -= risk_penalty
    
    # --- Speed-based crash penalty (riskier at high speed) ---
    if done and front_min < 0.5:
        speed_crash_penalty = 2.0 * vx_norm  # Additional penalty based on speed
        reward -= speed_crash_penalty

    # --- Bound reward to [-10,1] to allow stronger penalties ---
    reward = float(np.clip(reward, -10.0, 1.0))

    # FIXED: Return steering value for next iteration instead of corrupting obs
    return reward, steering


def compute_reward(prev_obs, obs, action, done, dt=0.01):
    # Safe extraction helper
    def g(d, k, default=0.0):
        return d.get(k, [default])[0] if isinstance(d.get(k, [default]), (list, tuple, np.ndarray)) else d.get(k, default)

    vx = g(obs, 'linear_vels_x', 0.0)
    yaw_rate = g(obs, 'ang_vels_z', 0.0)
    steering = float(action[0])
    speed_cmd = float(action[1])

    # --- LiDAR ---
    scan = np.array(obs['scans'][0], dtype=np.float32)
    n = len(scan)
    mid = n // 2
    max_range = 30.0

    # Forward sector (10% centered)
    sector_width = int(0.1 * n)
    front_sector = scan[mid - sector_width//2 : mid + sector_width//2]
    front_min = float(np.min(front_sector))
    front_mean = float(np.mean(front_sector))
    clearance = np.clip(0.7*front_min + 0.3*front_mean, 0.0, max_range) / max_range  # 0..1

    # --- Wall hugging penalty (side + diagonal) ---
    side_width = int(0.1 * n)
    front_width = int(0.1 * n)
    left_sector = scan[:side_width]
    front_left_sector = scan[side_width:mid - front_width//2]
    front_right_sector = scan[mid + front_width//2:-side_width]
    right_sector = scan[-side_width:]

    left_min = float(np.min(left_sector))
    front_left_min = float(np.min(front_left_sector))
    front_right_min = float(np.min(front_right_sector))
    right_min = float(np.min(right_sector))
    wall_dist_thresh = 0.4 # was 0.5
    w_wall_hug = 0.8
    wall_hug_penalty = (
        0.5 * max(0.0, wall_dist_thresh - left_min) ** 2+
        1.0 * max(0.0, wall_dist_thresh - front_left_min) ** 2 +
        1.0 * max(0.0, wall_dist_thresh - front_right_min) ** 2+
        0.5 * max(0.0, wall_dist_thresh - right_min) ** 2
    )

    # --- Penalties ---
    steering_pen = abs(steering)
    yaw_pen = abs(yaw_rate)
    near_crash = 1.0 if front_min < 0.5 else 0.0
    extreme_steer_penalty = 1.0 if abs(steering) > 0.8 else 0.0
    saturation_penalty = 3.0 if abs(steering) > 0.9 else 0.0
    min_speed_penalty = 2.0 if speed_cmd < 1.5 and clearance > 0.6 else 0.0

    # --- Turning penalty (linear) ---
    turning_penalty = abs(yaw_rate) * speed_cmd * 0.2

    # --- Safe speed reward (soft gating by clearance) ---
    safe_speed_term = speed_cmd * clearance

    # --- Progress proxy ---
    progress = np.clip(vx, 0.0, 8.0)

    # --- Weights ---
    w_progress = 2.5
    w_clearance = 0.6
    w_speed_cmd = 1.0
    w_steer_pen = 0.1
    w_yaw_pen = 0.05
    w_near_crash = 0.5
    w_min_speed_pen = 0.6
    w_saturation = 1.0
    w_extreme_steer_pen = 0.3
    collision_penalty = 100.0

    # --- Reward calculation ---
    reward = 0.0
    if done:
        reward -= collision_penalty
    else:
        reward += (
            w_progress * progress +
            w_clearance * clearance +
            w_speed_cmd * safe_speed_term -
            w_steer_pen * steering_pen -
            w_yaw_pen * yaw_pen -
            w_near_crash * near_crash -
            w_min_speed_pen * min_speed_penalty -
            w_extreme_steer_pen * extreme_steer_penalty -
            w_saturation * saturation_penalty -
            turning_penalty
        )
        reward -= w_wall_hug * wall_hug_penalty

    return reward

def compute_reward_smooth(prev_obs, obs, action, done, max_speed=8.0, dt=0.01, prev_steering=None):
    """
    Reward for steering + speed task.
    Components:
      - forward progress
      - clearance from obstacles
      - steering magnitude penalty
      - steering smoothness penalty
      - crash penalty scaled by speed
    
    FIXED: No longer modifies obs - uses prev_steering parameter instead
    """

    # --- Extract forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = vx / max_speed  # normalized but not clipped, allows >1 if overspeed

    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    front_min = np.min(scan)

    # --- Steering penalties ---
    steering = action[0]
    steering_pen = abs(steering) / 0.8  # normalized [0,1]

    # --- Smoothness penalty - FIXED: Use parameter instead of obs corruption ---
    if prev_steering is not None:
        delta_steer = steering - prev_steering
        smooth_penalty = abs(delta_steer) / 0.8
    else:
        smooth_penalty = 0.0

    # --- Reward components (unclipped) ---
    progress_reward = 0.4 * vx_norm                     # encourage speed
    clearance_reward = 0.3 * np.tanh(front_min / 5.0)   # encourage clearance
    steering_penalty = 0.2 * steering_pen               # discourage large steering
    smooth_penalty *= 0.1                               # discourage sudden changes

    reward = progress_reward + clearance_reward - steering_penalty - smooth_penalty

    # --- Crash penalty scaled by speed ---
    if done and front_min < 0.5:
        crash_penalty = 0.5 + 0.5 * np.clip(vx_norm, 0, 1)
        reward -= crash_penalty

    # FIXED: Return steering value for next iteration instead of corrupting obs
    return reward, steering

def compute_reward_stable(prev_obs, obs, action, done, max_speed=8.0, prev_steering=None):
    """
    Stable reward for F1TENTH TD3 with side LiDAR awareness:
      - Encourages forward progress
      - Penalizes unsafe steering / yaw at high speeds
      - Rewards smooth driving
      - Encourages higher speed on straight sections
      - Uses side LiDAR to guide turning toward the open side
      
    CRITICAL FIX: No longer modifies obs state - uses prev_steering parameter instead
    """

    # --- Extract velocity & normalize ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)

    # --- LiDAR processing ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    if len(scan) == 0:
        return -1.0  # bad observation

    n = len(scan)
    
    # FIXED: Wider side LiDAR readings for better wall awareness (±10° sectors)
    # Index 900 = +90° (left side), Index 180 = -90° (right side)
    if n == 1080:  # Standard F1Tenth lidar
        left_side_indices = slice(860, 941)    # Left side (80° to 100°) - 81 beams
        right_side_indices = slice(140, 221)   # Right side (-100° to -80°) - 81 beams
        
        # Use both min and mean for more robust side detection
        left_readings = scan[left_side_indices]
        right_readings = scan[right_side_indices]
        left_min = float(np.min(left_readings))
        right_min = float(np.min(right_readings))
        # Optional: Also calculate mean for smoother response
        left_mean = float(np.mean(left_readings))
        right_mean = float(np.mean(right_readings))
    else:
        # Fallback for different lidar sizes
        left_min = float(np.min(scan[n // 2:]))     # left half
        right_min = float(np.min(scan[:n // 2]))    # right half
    
    front_min  = float(np.min(scan[n//3:2*n//3])) # middle third
    front_mean = float(np.mean(scan[n//3:2*n//3]))

    # --- Clearance reward (bounded with tanh) ---
    clearance_reward = 0.4 * np.tanh(0.5 * front_min + 0.5 * front_mean)

    # --- Steering & yaw penalties ---
    steering = float(action[0])
    yaw_rate = obs.get('ang_vels_z', [0.0])[0]

    steering_pen = 0.2 * (abs(steering) / 0.8)

    # FIXED: Use passed prev_steering parameter instead of corrupting state
    if prev_steering is not None:
        delta_steer = steering - prev_steering
        smooth_penalty = 0.2 * (abs(delta_steer) / 0.8)
    else:
        smooth_penalty = 0.0

    # IMPROVED: Speed-dependent yaw penalty (high yaw at high speed is riskier)
    yaw_penalty = 0.1 * abs(yaw_rate) * (1.0 + 0.5 * vx_norm)

    # --- Speed-dependent penalties (quadratic) ---
    speed_steer_penalty = 0.15 * (vx_norm ** 2) * abs(steering)
    speed_yaw_penalty   = 0.1  * (vx_norm ** 2) * abs(yaw_rate)

    # --- Forward progress ---
    progress_reward = 0.6 * vx_norm * np.tanh(front_min / 3.0) * (1 - abs(steering))

    # --- Straight-line bonus ---
    straight_bonus = 0.1 * vx_norm * (1 - abs(steering)) if front_min > 2.0 else 0.0

    # --- Side LiDAR turn guidance ---
    # IMPROVED: Stronger turn guidance based on clearance difference
    # If right side is clearer (right_min > left_min), encourage right turn (positive steering)
    # If left side is clearer (left_min > right_min), encourage left turn (negative steering)
    clearance_diff = right_min - left_min  # Positive if right is clearer
    turn_bias = np.tanh(clearance_diff / 2.0)  # Smoother response
    # IMPROVED: Increased scaling for stronger side clearance influence
    turn_reward = 0.3 * turn_bias * steering  # Positive reward when steering matches clearance

    # --- Crash and near-crash penalties ---
    crash_penalty = 0.0
    near_crash_penalty = 0.0
    
    # IMPROVED: Soft near-crash penalty to nudge earlier
    if front_min < 0.7:
        if front_min < 0.5:
            # Severe near-crash penalty
            near_crash_penalty = 0.5 * (0.5 - front_min) / 0.5  # 0 to 0.5
        else:
            # Soft warning penalty
            near_crash_penalty = 0.2 * (0.7 - front_min) / 0.2  # 0 to 0.2
    
    # Terminal crash penalty (only at termination)
    if done and front_min < 0.5:
        crash_penalty = 1.0 * (0.5 + 0.5 * vx_norm)

    # --- Combine all terms ---
    reward = (
        progress_reward +
        clearance_reward +
        straight_bonus +
        turn_reward -
        steering_pen -
        smooth_penalty -
        yaw_penalty -
        speed_steer_penalty -
        speed_yaw_penalty -
        near_crash_penalty -
        crash_penalty
    )

    # FIXED: Return steering value for next iteration instead of corrupting obs
    return reward, steering





# ----- Sticky exploration settings (REFINED FOR STABILITY) -----
EXPL_STEER_RANGE = 0.6         # Reduced from 0.8 for smoother exploration
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 1.0, 8.0  # Narrower racing speed range for stability
EXPL_HOLD_STEER_STEPS = 8       # Reduced hold time for faster adaptation
EXPL_HOLD_SPEED_STEPS = 10      # Longer speed hold for steadier learning
EXPL_SMOOTH_ALPHA = 0.9         # Higher smoothing for less noise

def sticky_exploration(prev_action, counters):
    """Piecewise-constant exploration with light smoothing."""
    if counters is None:
        counters = {'steer': 0, 'speed': 0}
    if prev_action is None:
        prev_action = np.array([0.0, 2.5], dtype=np.float32)  # Updated default speed (mid-range)

    # Decide steering
    if counters['steer'] <= 0:
        steer = np.random.uniform(-EXPL_STEER_RANGE, EXPL_STEER_RANGE)
        counters['steer'] = EXPL_HOLD_STEER_STEPS
        steer_is_new = True
    else:
        steer = float(prev_action[0])
        counters['steer'] -= 1
        steer_is_new = False

    # Decide speed
    if counters['speed'] <= 0:
        speed = np.random.uniform(EXPL_SPEED_MIN, EXPL_SPEED_MAX)
        counters['speed'] = EXPL_HOLD_SPEED_STEPS
        speed_is_new = True
    else:
        speed = float(prev_action[1])
        counters['speed'] -= 1
        speed_is_new = False

    # Only smooth when keeping previous values, not when generating new ones
    if steer_is_new:
        final_steer = steer  # Use new random value directly
    else:
        final_steer = EXPL_SMOOTH_ALPHA * prev_action[0] + (1.0 - EXPL_SMOOTH_ALPHA) * steer
    
    if speed_is_new:
        final_speed = speed  # Use new random value directly
    else:
        final_speed = EXPL_SMOOTH_ALPHA * prev_action[1] + (1.0 - EXPL_SMOOTH_ALPHA) * speed

    action = np.array([final_steer, final_speed], dtype=np.float32)

    # Clip to action bounds
    action[0] = np.clip(action[0], -0.8, 0.8)   # Steering: [-0.8, 0.8] (reduced from ±1.0)
    action[1] = np.clip(action[1],  1.0, 8.0)   # Speed: [1.0, 8.0] m/s

    return action, counters

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create environment
    env = create_env()
    
    # Get dimensions with default reset
    obs, _ = env.reset()
    state_dim = len(get_state(obs))
    action_dim = 2  # [steering, speed]
    max_action = 0.8
    
    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    
    # Initialize agent with prioritized replay
    agent = TD3(state_dim, action_dim, max_action, training_device=device, use_prioritized=False)
    
    # Initialize the replay buffer after agent creation
    agent.init_replay_buffer(state_dim, action_dim)
    
    # For backward compatibility, keep buffer reference
    buffer = agent.replay_buffer

    learning_curve = LearningCurveMonitor(plot_interval=10, save_interval=25)
    simple_rewards = SimpleRewardMonitor(plot_interval=15, save_interval=30, save_path="./plots/raw_rewards6.png")
    
    # ===== NEW: SAFEGUARD SYSTEM =====
    def save_checkpoint(agent, episode, reward, filepath):
        """Save complete model checkpoint"""
        torch.save({
            'episode': episode,
            'actor_state_dict': agent.actor.state_dict(),
            'critic_state_dict': agent.critic.state_dict(),
            'actor_target_state_dict': agent.actor_target.state_dict(),
            'critic_target_state_dict': agent.critic_target.state_dict(),
            'actor_optimizer_state_dict': agent.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': agent.critic_optimizer.state_dict(),
            'reward': reward,
            'total_steps': total_steps
        }, filepath)
        print(f"💾 Checkpoint saved: {filepath} (reward: {reward:.1f})")
    
    def load_checkpoint(agent, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=device, weights_only=False)
        agent.actor.load_state_dict(checkpoint['actor_state_dict'])
        agent.critic.load_state_dict(checkpoint['critic_state_dict'])
        agent.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        agent.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        agent.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        agent.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        print(f"📂 Checkpoint loaded: {filepath} (reward: {checkpoint['reward']:.1f})")
        return checkpoint['episode'], checkpoint['reward'], checkpoint.get('total_steps', 0)
    
    def evaluate_policy(agent, env, centerline, episodes=3):
        """Deterministic evaluation without exploration noise"""
        total_reward = 0
        for _ in range(episodes):
            obs = reset_env_random_centerline(env, centerline)
            state = get_state(obs)
            episode_reward = 0
            
            for step in range(1000):  # Max steps per episode
                # NO NOISE - deterministic policy
                action = agent.actor(torch.FloatTensor(state).unsqueeze(0).to(agent.device)).cpu().data.numpy().flatten()
                action = np.clip(action, [-0.8, 1.0], [0.8, 8.0])
                
                control_inputs = np.array([[action[0], action[1]]])
                next_obs, _, done, truncated, _ = env.step(control_inputs)
                next_state = get_state(next_obs, last_action=action)
                
                reward, _ = compute_reward_normalized(obs, next_obs, action, done or truncated)  # FIXED: Handle new return format
                episode_reward += reward
                
                if done or truncated:
                    break
                    
                obs = next_obs
                state = next_state
                
            total_reward += episode_reward
            
        return total_reward / episodes
    
    # Safeguard variables
    best_reward = -float('inf')
    best_eval_reward = -float('inf')
    last_eval_reward = 0
    collapse_counter = 0
    exploration_noise = Config.POLICY_NOISE  # Start with full noise
    critic_loss_history = []
    
    # Training variables
    total_steps = 0
    episode = 0
    training_episode = 0  # Episodes after exploration warmup
    episode_rewards = []
    current_map = Config.MAP_NAME  # Start with default map
    current_env = env  # Start with default environment
    
    while total_steps < Config.MAX_STEPS:

        # exploration
        episode += 1
        episode_reward = 0
        episode_steps = 0
        episode_actions = []  # Track actions for diagnostics
        
        # Map curriculum logic (only after exploration warmup)
        if total_steps >= Config.START_TIMESTEPS:
            training_episode += 1
            new_map = get_current_map(training_episode)
            
            # Switch environment if map changed
            if new_map != current_map:
                print(f"🗺️ Switching from {current_map} to {new_map}")
                current_map = new_map
                current_env = create_env_with_map(current_map)
            
            # Load centerline for current map
            centerline = load_centerline_for_map(current_map)
            print_curriculum_info(training_episode, current_map)
        else:
            # During exploration warmup, use default map
            centerline_path = os.path.join(
                os.path.dirname(__file__),
                f'f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_centerline.csv'
            )
            centerline = pd.read_csv(centerline_path, header=0, sep=',')

        obs = reset_env_random_centerline(current_env, centerline)

        state = get_state(obs)  # No last action at start
        done = False
        last_action = None  # Track last action for state normalization
        
        # FIXED: Reset steering state for each episode
        prev_steering = None
        
        print(f"Episode {episode}")
        # Per-episode exploration/policy smoothing state
        expl_prev_action = None
        expl_counters = None
        policy_prev_action = None
        safety_msg_count = 0  # Reset safety message counter per episode
        exploration_just_ended = False  # Track if exploration just ended this episode
        
        # training loop
        while not done and episode_steps < 3000: 
            
            # Check if exploration just ended and reset car to starting position
            if total_steps >= Config.START_TIMESTEPS and not exploration_just_ended:
                print(f"  🔄 Resetting car to starting position...")
                
                obs = reset_env_random_centerline(current_env, centerline)

                # Reset and get new state without last action
                state = get_state(obs)
                last_action = None
                prev_steering = None  
                exploration_just_ended = True
                episode_steps = 0  
                print(f"  ✅ Car reset to starting position for TD3 policy training")
            
            # Choose action
            if total_steps < Config.START_TIMESTEPS:
                # Sticky, piecewise-constant exploration (holds steer/speed for several steps)
                action, expl_counters = sticky_exploration(expl_prev_action, expl_counters)
                expl_prev_action = action
                if episode_steps % 50 == 0:
                    print(f"  Step {episode_steps}: Exploration (sticky) steer={action[0]:.2f}, speed={action[1]:.2f}")
            else:
                action = agent.select_action(state)
                
                action[0] = np.clip(action[0], -0.8, 0.8)   # Matches actor scaling
                action[1] = np.clip(action[1], 1.0, 8.0)   # Speed bounds

                if episode_steps % 100 == 0:
                    print(f"  Step {episode_steps}: Policy steer={action[0]:.2f}, speed={action[1]:.2f}")
            
            # Execute action (reshape to 2D for environment)
            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = current_env.step(action_2d)
            done = terminated or truncated
            
            # Compute reward with proper steering state management - FIXED: Handle new return format
            reward, current_steering = compute_reward_normalized(obs, next_obs, action, done, prev_steering=prev_steering)
            prev_steering = current_steering  # Update for next iteration

            # transitions (FIXED FOR BIAS)
            next_state = get_state(next_obs, last_action=action)

            buffer.add(state, action, next_state, reward, done)
            
            episode_reward += reward
            state = next_state
            obs = next_obs
            last_action = action  # Update last action for next iteration
            episode_steps += 1
            total_steps += 1
            
            # Track action for diagnostics
            episode_actions.append(action.copy())
            
            # Train agent if we have enough samples
            if total_steps >= Config.START_TIMESTEPS:
                metrics = agent.train()  # Use agent's own buffer
                '''
                # Log prioritized replay metrics periodically
                if episode % 25 == 0 and agent.use_prioritized:
                    print(f"📊 PER Stats - Beta: {metrics.get('beta', 0):.3f}, "
                          f"Elite: {metrics.get('elite_count', 0)}, "
                          f"TD Error: {metrics.get('td_error_mean', 0):.4f}")
                          '''
            
            # Render
            #env.render()
            #time.sleep(0.01)
        
        # Episode finished
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-10:])  # Last 10 episodes average
        # Update learning curve monitor with episode and episode_reward
        learning_curve.add(episode, episode_reward)
        simple_rewards.add(episode, episode_reward)

        print(f"Episode {episode} finished:")
        if total_steps >= Config.START_TIMESTEPS:
            print(f"  Training Episode: {training_episode} | Map: {current_map}")
        print(f"  Reward: {episode_reward:.1f}")
        print(f"  Avg (last 10): {avg_reward:.1f}")
        print(f"  Steps: {episode_steps}")
        print(f"  Avg reward per step {(episode_reward/episode_steps):.4f}")
        print(f"  Total steps: {total_steps}")

        # ===== DIAGNOSTIC LOGGING FOR COLLAPSE DETECTION =====
        if episode % 10 == 0 and episode > 50:
            # Action statistics for the last episode
            if 'episode_actions' in locals():
                actions_array = np.array(episode_actions)
                steering_std = np.std(actions_array[:, 0])
                speed_mean = np.mean(actions_array[:, 1])
                print(f"  🔍 Action Stats - Steering σ: {steering_std:.3f}, Speed μ: {speed_mean:.2f}")
                
                # Detect potential collapse indicators
                if steering_std > 0.7:  # High steering variance
                    print(f"  ⚠️ High steering variance detected: {steering_std:.3f}")
                if speed_mean < 2.0:  # Very low speeds
                    print(f"  ⚠️ Low speed behavior detected: {speed_mean:.2f}")
                    
        # Track reward components for analysis
        if hasattr(agent, 'last_critic_loss') and episode % 25 == 0:
            print(f"  🎯 Training - Critic Loss: {agent.last_critic_loss:.4f}")
            if agent.last_critic_loss > 5.0:
                print(f"  🚨 High TD error - potential collapse warning!")

        if total_steps < Config.START_TIMESTEPS:
            progress = total_steps / Config.START_TIMESTEPS * 100
            print(f"  Exploration: {progress:.1f}% complete")
        else:
            print(f"  Training with TD3 policy")

        # ===== NEW: SAFEGUARD SYSTEM =====
        
        # 1. CHECKPOINT ON PEAKS
        if episode_reward > best_reward:
            best_reward = episode_reward
            save_checkpoint(agent, episode, episode_reward, "./models/best_checkpoint.pth")
        
        # 2. REGULAR CHECKPOINTS
        if episode % 50 == 0 and episode > 200:
            save_checkpoint(agent, episode, episode_reward, f"./models/checkpoint_ep_{episode}.pth")
        
        # 3. DETERMINISTIC EVALUATION EVERY 50 EPISODES
        if episode % 25 == 0 and episode > 250:
            eval_reward = evaluate_policy(agent, current_env, centerline)
            print(f"🎯 Deterministic Eval Reward: {eval_reward:.1f} (best: {best_eval_reward:.1f})")
            
            # Check for collapse
            if eval_reward < best_eval_reward * 0.3 and best_eval_reward > 1000:
                collapse_counter += 1
                print(f"🚨 POLICY COLLAPSE DETECTED! ({collapse_counter}/3)")
                
                if collapse_counter >= 3:
                    print("💀 Severe collapse detected - restoring best checkpoint!")
                    load_checkpoint(agent, "./models/best_checkpoint.pth")
                    collapse_counter = 0
                    exploration_noise *= 0.5  # Reduce noise after restore
            else:
                collapse_counter = 0
                if eval_reward > best_eval_reward:
                    best_eval_reward = eval_reward
                    save_checkpoint(agent, episode, eval_reward, "./models/best_eval_checkpoint.pth")
            
            last_eval_reward = eval_reward

    # Training finished
    print(f"\nTraining completed after {total_steps} steps!")
    agent.save("./models/td3_final")
    learning_curve.save()
    learning_curve.close()
    simple_rewards.save()
    simple_rewards.close()
    env.close()

if __name__ == "__main__":
    main()
