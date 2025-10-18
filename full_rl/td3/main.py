import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import torch
import time
import os
from torch.utils.tensorboard import SummaryWriter
from utils.learning_curve import LearningCurveMonitor, SimpleRewardMonitor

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
        # Phase 1: Single Austin map
        return random.choice(Config.MAP_CURRICULUM['phase1_maps'])
    
    elif training_episode <= (Config.MAP_CURRICULUM['phase1_episodes'] + 
                             Config.MAP_CURRICULUM['phase2_episodes']):
        # Phase 2: Rotate across maps every N episodes
        phase2_start = Config.MAP_CURRICULUM['phase1_episodes']
        episodes_in_phase2 = training_episode - phase2_start
        rotation_interval = Config.MAP_CURRICULUM['phase2_rotation_interval']
        
        map_index = (episodes_in_phase2 - 1) // rotation_interval
        available_maps = Config.MAP_CURRICULUM['phase2_maps']
        selected_map = available_maps[map_index % len(available_maps)]
        return selected_map
    
    else:
        # Phase 3: Random sampling from all maps
        return random.choice(Config.MAP_CURRICULUM['phase3_maps'])


def print_curriculum_info(training_episode, current_map):
    """Print information about the current curriculum phase."""
    phase1_end = Config.MAP_CURRICULUM['phase1_episodes']
    phase2_end = phase1_end + Config.MAP_CURRICULUM['phase2_episodes']
    
    if training_episode <= phase1_end:
        phase = 1
        progress = f"{training_episode}/{phase1_end}"
    elif training_episode <= phase2_end:
        phase = 2
        progress = f"{training_episode - phase1_end}/{phase2_end-phase1_end}"
    else:
        phase = 3
        progress = f"{training_episode - phase2_end}+"
    
    print(f"\n\n  🗺️ Curriculum Phase {phase} ({progress}) - Map: {current_map}")


def create_env_with_map(map_name):
    """Create F1TENTH environment with specified map"""
    map_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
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
        f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    return pd.read_csv(centerline_path, header=0, sep=',')


def create_env():
    """Create F1TENTH environment"""
    # map_path = os.path.join(os.path.dirname(__file__), f'f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_map')
    
    map_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_map'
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
    # Velocity (dynamic) - REMOVED vy (lateral velocity)
    vx = obs.get('linear_vels_x', [0.0])[0] / Config.MAX_SPEED  # Normalize by max speed (8 m/s)
    yaw_rate = obs.get('ang_vels_z', [0.0])[0] / 3.0  # Normalize by reasonable max yaw rate
    
    # Use last action's steering instead of poses_theta (which is heading, not steering)
    if last_action is not None:
        steering_angle = last_action[0] / 0.8  # Normalize by max steering [-0.8, 0.8] -> [-1, 1]
    else:
        steering_angle = 0.0  # Default when no previous action

    # Combine all features (REMOVED vy)
    state = np.concatenate([
        scan,                    # LiDAR readings [0, 1]
        [vx],                   # Forward velocity [-1, 1]
        [yaw_rate],             # Yaw rate [-1, 1]
        [steering_angle]        # Steering angle [-1, 1]
    ])
    
    return state.astype(np.float32)

def compute_reward_turn_assist(obs, action, done, max_speed=8.0, dt=0.01, prev_steering=None):
    """
    Normalized reward with light turn anticipation for F1 racing.
    Key features:
      - Forward progress
      - Front clearance
      - Steering & smoothness penalties
      - Light anticipatory speed adjustment for sharp turns
      - Bounded crash penalty
    """

    # --- Forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)  # [0,1]

    # --- LiDAR clearance ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2

    # Front sector (20%)
    sector_front = scan[mid - n//10 : mid + n//10]
    front_min = float(np.min(sector_front))
    front_median = float(np.median(sector_front))
    front_mean = float(np.mean(sector_front))
    clearance = 0.3 * front_min + 0.4 * front_median + 0.3 * front_mean
    clearance_norm = np.tanh(clearance / 5.0)

    # --- Side sectors for turn anticipation (±20-40°) ---
    sector_left = scan[mid - n//5 : mid - n//10]
    sector_right = scan[mid + n//10 : mid + n//5]
    left_min = float(np.min(sector_left)) if len(sector_left) > 0 else 10.0
    right_min = float(np.min(sector_right)) if len(sector_right) > 0 else 10.0

    # Anticipate sharp turns: smaller clearance on one side = turn ahead
    turn_bias = right_min - left_min  # positive = left turn coming
    turn_magnitude = abs(turn_bias)
    # Scale factor for braking incentive (only triggers on significant upcoming turn)
    speed_penalty = 0.0
    if turn_magnitude > 1.0:
        speed_penalty = 0.5 * vx_norm * (turn_magnitude / 5.0)  # mild reduction of reward for high speed

    # --- Steering penalty ---
    steering = float(action[0])
    steering_pen = abs(steering) / 1.0

    # --- Smoothness penalty ---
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
        0.3 * smooth_pen -            # penalize jerks
        speed_penalty                  # mild anticipatory speed adjustment
    )

    # --- Crash penalty ---
    if done and front_min < 0.5:
        reward -= 5.0

    # --- Early warning penalties for risky behavior ---
    if front_min < 1.0:
        risk_penalty = 0.3 * (1.0 - front_min)
        reward -= risk_penalty

    # --- Speed-based crash penalty ---
    if done and front_min < 0.5:
        speed_crash_penalty = 2.0 * vx_norm
        reward -= speed_crash_penalty

    # --- Bound reward ---
    reward = float(np.clip(reward, -10.0, 1.0))

    return reward, steering

def compute_reward_turn_aware(obs, action, done, max_speed=8.0, dt=0.01, prev_steering=None):
    """
    Reward for fast driving with simple turn anticipation.
    - Forward velocity
    - Front clearance
    - Turn anticipation using near + far LiDAR sectors
    - Steering and smoothness penalties
    - Crash and risk penalties
    """

    # --- Forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)

    # --- LiDAR scan ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2

    # Front sector (±10°)
    front_sector = scan[mid - n//18 : mid + n//18]
    front_clearance = float(np.median(front_sector))
    front_norm = np.tanh(front_clearance / 5.0)

    # Near sectors for turn detection (±20–40°)
    left_near = scan[mid - n//9 : mid - n//18]
    right_near = scan[mid + n//18 : mid + n//9]
    left_near_clear = float(np.median(left_near))
    right_near_clear = float(np.median(right_near))

    # Far sectors for sharper turns (±40–60°)
    left_far = scan[mid - n//6 : mid - n//9]
    right_far = scan[mid + n//9 : mid + n//6]
    left_far_clear = float(np.median(left_far))
    right_far_clear = float(np.median(right_far))

    # Combine near + far for turn anticipation (weight near higher)
    left_clear = 0.7 * left_near_clear + 0.3 * left_far_clear
    right_clear = 0.7 * right_near_clear + 0.3 * right_far_clear

    # --- Turn anticipation bonus ---
    steering = float(action[0])
    turn_bias = right_clear - left_clear  # positive = left turn ahead
    anticipation_bonus = 0.0
    if abs(turn_bias) > 1.0:
        turn_dir = np.tanh(turn_bias / 3.0)   # normalize
        steering_alignment = -steering * turn_dir
        anticipation_bonus = max(0, steering_alignment) * 0.2

    # --- Steering & smoothness penalties ---
    steering_pen = abs(steering) / 1.0
    smooth_pen = abs(steering - prev_steering) / 1.0 if prev_steering is not None else 0.0

    # --- Base reward ---
    reward = (
        0.7 * vx_norm +           # forward progress
        0.3 * front_norm +        # front clearance
        anticipation_bonus -       # turn anticipation
        0.2 * steering_pen -
        0.3 * smooth_pen
    )

    # --- Crash penalties ---
    if done and front_clearance < 0.5:
        reward -= 5.0
        reward -= 2.0 * vx_norm

    # --- Early warning for risky behavior ---
    if front_clearance < 1.0:
        reward -= 0.3 * (1.0 - front_clearance)

    # --- Bound reward ---
    reward = float(np.clip(reward, -10.0, 1.0))

    return reward, steering


def compute_reward_normalized(prev_obs, obs, action, done, max_speed=Config.MAX_SPEED, dt=0.01, prev_steering=None):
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

def compute_reward_normalized(obs, action, done, max_speed=Config.MAX_SPEED, dt=0.01, prev_steering=None):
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

def compute_reward_turn_anticipation(obs, action, done, max_speed=Config.MAX_SPEED, dt=0.01, prev_steering=None):
    """
    Turn-anticipation focused reward for F1 racing.
    Focus: Early turn prediction and smooth cornering (not lane centering)
    
    Key features:
      - Front clearance (keep moving forward)
      - Front-left/front-right sectors (20-40° offset) for turn detection
      - Turn anticipation bonus (reward early steering adjustments)
      - Smooth cornering (penalize abrupt steering changes)
      - Speed maintenance through turns
    """

    # --- Forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)  # [0,1]

    # --- LiDAR sectors for turn anticipation ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2
    
    # Front clearance (±10°, ~20% sector)
    front_sector = scan[mid - n//18 : mid + n//18]  # ±10° front
    front_clearance = float(np.median(front_sector))
    front_norm = np.tanh(front_clearance / 5.0)
    
    # Multiple sector analysis for better turn detection
    
    # Front-left sectors for left turn anticipation
    # Near sector (10-30° left) for immediate turns
    front_left_near_start = mid - n//12  # -30°
    front_left_near_end = mid - n//36    # -10°
    front_left_near = scan[front_left_near_start:front_left_near_end]
    front_left_near_clearance = float(np.median(front_left_near)) if len(front_left_near) > 0 else 10.0
    
    # Far sector (30-60° left) for early turn detection
    front_left_far_start = mid - n//6    # -60°
    front_left_far_end = mid - n//12     # -30°
    front_left_far = scan[front_left_far_start:front_left_far_end]
    front_left_far_clearance = float(np.median(front_left_far)) if len(front_left_far) > 0 else 10.0
    
    # Combined left clearance with weighted average (near more important)
    front_left_clearance = 0.7 * front_left_near_clearance + 0.3 * front_left_far_clearance
    
    # Front-right sectors for right turn anticipation
    # Near sector (10-30° right) for immediate turns
    front_right_near_start = mid + n//36  # +10°
    front_right_near_end = mid + n//12    # +30°
    front_right_near = scan[front_right_near_start:front_right_near_end]
    front_right_near_clearance = float(np.median(front_right_near)) if len(front_right_near) > 0 else 10.0
    
    # Far sector (30-60° right) for early turn detection  
    front_right_far_start = mid + n//12   # +30°
    front_right_far_end = mid + n//6      # +60°
    front_right_far = scan[front_right_far_start:front_right_far_end]
    front_right_far_clearance = float(np.median(front_right_far)) if len(front_right_far) > 0 else 10.0
    
    # Combined right clearance with weighted average (near more important)
    front_right_clearance = 0.7 * front_right_near_clearance + 0.3 * front_right_far_clearance

    # --- Simple turn detection and anticipation ---
    steering = float(action[0])
    
    # Detect upcoming turn by comparing front-left vs front-right clearance
    turn_bias = front_right_clearance - front_left_clearance  # positive = left turn ahead
    
    # Simple anticipation bonus: reward steering in direction of upcoming turn
    anticipation_bonus = 0.0
    if abs(turn_bias) > 1.0:  # significant turn detected
        turn_direction = np.tanh(turn_bias / 3.0)  # normalize to [-1, 1]
        steering_alignment = -steering * turn_direction  # negative because steering convention
        anticipation_bonus = max(0, steering_alignment) * 0.3  # only positive alignment
        
    # --- Smooth cornering reward ---
    smooth_cornering = 0.0
    if prev_steering is not None:
        delta_steer = abs(steering - prev_steering)
        # Reward smooth steering changes, especially during turns
        if abs(steering) > 0.1:  # currently turning
            smooth_cornering = max(0, 0.2 - delta_steer)  # bonus for smooth turns

    # --- Simple speed control for turns ---
    speed_bonus = 0.0
    if abs(steering) > 0.3:  # in a turn
        # Reward appropriate speed for turning
        if vx_norm > 0.8:  # too fast for turn
            speed_bonus = -0.2
        elif vx_norm > 0.5:  # good turn speed
            speed_bonus = 0.1

    # --- Basic steering penalties ---
    steering_pen = abs(steering) * 0.1  # light penalty for excessive steering
    
    # --- Jerk penalty (abrupt steering changes) ---
    jerk_penalty = 0.0
    if prev_steering is not None:
        delta_steer = abs(steering - prev_steering)
        jerk_penalty = min(delta_steer * 0.4, 0.3)  # cap at 0.3

    # --- Simple reward combination ---
    reward = (
        0.6 * vx_norm +              # forward progress
        0.2 * front_norm +           # keep front clear
        anticipation_bonus +         # turn anticipation
        smooth_cornering +           # smooth cornering bonus
        speed_bonus -                # speed control
        steering_pen -               # steering penalty
        jerk_penalty                 # jerk penalty
    )

    # --- Crash penalties ---
    if done and front_clearance < 0.5:
        reward -= 8.0  # strong crash penalty
        # Speed-based crash penalty
        speed_crash_penalty = 3.0 * vx_norm
        reward -= speed_crash_penalty

    # --- Progressive risk penalty for close obstacles ---
    if front_clearance < 2.0:
        risk_penalty = 0.4 * (2.0 - front_clearance) / 2.0
        reward -= risk_penalty

    # --- Bound reward ---
    reward = float(np.clip(reward, -15.0, 1.5))

    return reward, steering

def compute_reward_enhanced(obs, action, done, max_speed=Config.MAX_SPEED, dt=0.01, prev_steering=None, heading_to_goal=0.0):
    """
    Enhanced reward for TD3 driving task.
    Adds:
      - Side LiDAR sectors for early turn awareness
      - Heading alignment reward (relative goal)
    Existing features kept:
      - Forward progress
      - Clearance (front sector)
      - Steering + smoothness penalties
      - Crash penalties
    """

    # --- Forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)  # [0,1]

    # --- LiDAR clearance ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2

    # Front sector (20%)
    sector_front = scan[mid - n//10 : mid + n//10]
    front_min = float(np.min(sector_front))
    front_median = float(np.median(sector_front))
    front_mean = float(np.mean(sector_front))
    clearance_front = 0.3*front_min + 0.4*front_median + 0.3*front_mean
    clearance_front_norm = np.tanh(clearance_front / 5.0)

    # Side sectors (±45° from front) for wide-map turn awareness
    side_range = n // 8  # ~45° on each side
    sector_left = scan[mid - n//8 : mid - n//10]
    sector_right = scan[mid + n//10 : mid + n//8]
    left_min = float(np.min(sector_left))
    right_min = float(np.min(sector_right))
    side_clearance = np.tanh(min(left_min, right_min) / 5.0)  # [0,1]

    # --- Steering penalty ---
    steering = float(action[0])
    steering_pen = abs(steering) / 1.0  # [0,1]

    # --- Smoothness penalty ---
    if prev_steering is not None:
        delta_steer = steering - prev_steering
        smooth_pen = abs(delta_steer) / 1.0
    else:
        smooth_pen = 0.0


    # --- Combine terms ---
    reward = (
        0.8 * vx_norm +              # forward progress
        0.25 * clearance_front_norm +# front clearance
        0.15 * side_clearance +      # side clearance for wide maps
        0.2 * steering_pen -          # sharp steering penalty
        0.3 * smooth_pen              # jerk penalty
    )

    # --- Crash penalty ---
    if done and front_min < 0.5:
        reward -= 5.0
        speed_crash_penalty = 2.0 * vx_norm
        reward -= speed_crash_penalty

    # --- Early warning for close obstacles ---
    if front_min < 1.0:
        risk_penalty = 0.3 * (1.0 - front_min)
        reward -= risk_penalty

    # --- Bound reward ---
    reward = float(np.clip(reward, -10.0, 1.0))

    return reward, steering

# ----- Sticky exploration settings (REFINED FOR STABILITY) -----
EXPL_STEER_RANGE = 0.6         # Reduced from 0.8 for smoother exploration
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 1.0, Config.MAX_SPEED  # Narrower racing speed range for stability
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
    action[1] = np.clip(action[1],  1.0, Config.MAX_SPEED)   # Speed: [1.0, 8.0] m/s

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
    
    # Initialize TensorBoard logging
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)
    print(f"📊 TensorBoard logging initialized: {log_dir}")
    
    # For backward compatibility, keep buffer reference
    buffer = agent.replay_buffer

    learning_curve = LearningCurveMonitor(plot_interval=10, save_interval=25, save_path="./data/plots/learning_curve.png")
    simple_rewards = SimpleRewardMonitor(plot_interval=15, save_interval=30, save_path="./data/plots/raw_rewards.png")
    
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
            
            prev_steering_eval = None  # Track steering for evaluation
            for step in range(1000):  # Max steps per episode
                # NO NOISE - deterministic policy
                action = agent.actor(torch.FloatTensor(state).unsqueeze(0).to(agent.device)).cpu().data.numpy().flatten()
                action = np.clip(action, [-0.8, 0.8], [1.0, Config.MAX_SPEED])
                
                control_inputs = np.array([[action[0], action[1]]])
                next_obs, _, done, truncated, _ = env.step(control_inputs)
                next_state = get_state(next_obs, last_action=action)

                reward, current_steering_eval = compute_reward_turn_assist(next_obs, action, done or truncated, prev_steering=prev_steering_eval)
                prev_steering_eval = current_steering_eval  # Update for next step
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
                f'../f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_centerline.csv'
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
        while not done and episode_steps < 4000: 
            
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
                action = agent.select_action(state, step=total_steps, max_steps=Config.MAX_STEPS)
                
                action[0] = np.clip(action[0], -0.8, 0.8)   # Matches actor scaling
                action[1] = np.clip(action[1], 1.0, Config.MAX_SPEED)   # Speed bounds

                if episode_steps % 100 == 0:
                    print(f"  Step {episode_steps}: Policy steer={action[0]:.2f}, speed={action[1]:.2f}")
            
            # Execute action (reshape to 2D for environment)
            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = current_env.step(action_2d)
            done = terminated or truncated

            # Compute reward with turn-anticipation focus - prioritizes early turn prediction
            reward, current_steering = compute_reward_turn_assist(next_obs, action, done, prev_steering=prev_steering)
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
        
        # TensorBoard logging
        writer.add_scalar('Episode/Reward', episode_reward, episode)
        writer.add_scalar('Episode/Average_Reward_10', avg_reward, episode)
        writer.add_scalar('Episode/Steps', episode_steps, episode)
        if total_steps >= Config.START_TIMESTEPS:
            writer.add_scalar('Training/Episode', training_episode, episode)
            writer.add_scalar('Training/Map', hash(current_map) % 100, episode)  # Simple map encoding
        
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

        if total_steps < Config.START_TIMESTEPS:
            progress = total_steps / Config.START_TIMESTEPS * 100
            print(f"  Exploration: {progress:.1f}% complete")
        else:
            print(f"  Training with TD3 policy")

        # ===== NEW: SAFEGUARD SYSTEM =====
        
        # 1. CHECKPOINT ON PEAKS
        if episode_reward > best_reward:
            best_reward = episode_reward
            save_checkpoint(agent, episode, episode_reward, "./data/models/best_checkpoint.pth")

        # 2. REGULAR CHECKPOINTS
        if episode % 50 == 0 and episode > 300:
            save_checkpoint(agent, episode, episode_reward, f"./data/models/checkpoint_ep_{episode}.pth")

        # 3. DETERMINISTIC EVALUATION EVERY 50 EPISODES
        if episode % 25 == 0 and episode > 250:
            eval_reward = evaluate_policy(agent, current_env, centerline)
            best_display = "N/A" if best_eval_reward == -float('inf') else f"{best_eval_reward:.1f}"
            print(f"🎯 Deterministic Eval Reward: {eval_reward:.1f} (best: {best_display})")
            
            # Check for collapse
            if eval_reward < best_eval_reward * 0.3 and best_eval_reward > 1000:
                collapse_counter += 1
                print(f"🚨 POLICY COLLAPSE DETECTED! ({collapse_counter}/3)")
                
                if collapse_counter >= 3:
                    print("💀 Severe collapse detected - restoring best checkpoint!")
                    load_checkpoint(agent, "./data/models/best_checkpoint.pth")
                    collapse_counter = 0
                    exploration_noise *= 0.5  # Reduce noise after restore
            else:
                collapse_counter = 0
                if eval_reward > best_eval_reward:
                    best_eval_reward = eval_reward
                    save_checkpoint(agent, episode, eval_reward, "./data/models/best_eval_checkpoint.pth")
            
            last_eval_reward = eval_reward

    # Training finished
    print(f"\nTraining completed after {total_steps} steps!")
    agent.save("./data/models/td3_final")
    learning_curve.save()
    learning_curve.close()
    simple_rewards.save()
    simple_rewards.close()
    
    # Close TensorBoard writer
    writer.close()
    print("📊 TensorBoard logging finished")
    
    env.close()

if __name__ == "__main__":
    main()