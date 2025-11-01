import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import torch
import time
import os
import random
from torch.utils.tensorboard import SummaryWriter
from utils.learning_curve import LearningCurveMonitor, SimpleRewardMonitor


def set_seed(seed):
    """Set random seed for reproducibility across all random number generators."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Make CuDNN deterministic (may reduce performance)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        print(f"🎲 Random seed set to {seed}")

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

# Import adaptive curriculum system
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from adaptive_curriculum import AdaptiveCurriculum

# Cache for track lengths to avoid recalculating every step
_track_length_cache = {}




def reset_env_random_centerline(env, centerline):
    idx = random.randint(0, len(centerline) - 1)
    x = centerline.iloc[idx]['x_m']
    y = centerline.iloc[idx]['y_m']
    
    # Calculate track direction using centerline points BEFORE adding noise
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next]['x_m']
    y_next = centerline.iloc[idx_next]['y_m']
    dx = x_next - x  # Use original centerline points
    dy = y_next - y  # Use original centerline points
    yaw = np.arctan2(dy, dx)  # Track direction
    
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

def reset_env_start_centerline(env, centerline):
    idx = 0
    x = centerline.iloc[idx]['x_m']
    y = centerline.iloc[idx]['y_m']
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next]['x_m']
    y_next = centerline.iloc[idx_next]['y_m']
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

# Removed old curriculum functions - now using AdaptiveCurriculum class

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


def calculate_track_length(centerline):
    """
    Calculate actual track length by summing distances between consecutive waypoints.
    This is more accurate than assuming uniform spacing, and works for any track.
    Uses caching to avoid recalculating for the same centerline.
    
    Args:
        centerline: DataFrame with 'x_m' and 'y_m' columns
    
    Returns:
        track_length: Total track length in meters
    """
    # Create cache key from centerline data (hash of first/last points and length)
    cache_key = (len(centerline), 
                 float(centerline['x_m'].iloc[0]), 
                 float(centerline['y_m'].iloc[0]),
                 float(centerline['x_m'].iloc[-1]), 
                 float(centerline['y_m'].iloc[-1]))
    
    # Check cache
    if cache_key in _track_length_cache:
        return _track_length_cache[cache_key]
    
    # Calculate track length
    x = centerline['x_m'].values
    y = centerline['y_m'].values
    
    # Calculate distances between consecutive waypoints
    dx = np.diff(x, append=x[0])  # Append first point to close the loop
    dy = np.diff(y, append=y[0])
    distances = np.sqrt(dx**2 + dy**2)
    
    track_length = np.sum(distances)
    
    # Cache result
    _track_length_cache[cache_key] = track_length
    
    return track_length


def load_centerline_for_map(map_name):
    """Load centerline CSV for the specified map"""
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    # Skip the comment line and provide column names
    return pd.read_csv(centerline_path, skiprows=1, sep=',', 
                      names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])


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

def get_state(obs, last_action=None, prev_action=None, centerline=None):
    """
    Extract and normalize state vector from observations including current and previous actions
    LiDAR range: [0.259861, 30.040707] -> normalized to [0, 1]
    State includes: LiDAR scan + velocity/dynamics + relative heading + current action + previous action
    
    Including both current and previous actions gives the agent 2-timestep memory for:
      - Learning smooth control transitions (no jerky steering)
      - Detecting and preventing oscillations
      - Understanding control momentum and acceleration patterns
    
    Relative heading tells the agent how aligned it is with the track direction:
      - 0° = perfectly aligned with track
      - +90° = facing left of track direction
      - -90° = facing right of track direction
    
    ⚡ OPTIMIZED: Downsampled from 1080 → 720 beams for:
      - ~35-45% faster CNN forward passes
      - Reduced redundancy (0.25° → 0.375° angular resolution)
      - More stable learning (lower-dimensional noise)
      - No significant performance loss on F1TENTH tracks
    """

    # lidar - raw scan is 1080 beams
    scan = np.array(obs['scans'][0]).astype(np.float32)
    MAX_LIDAR_RANGE = 30.040707
    MIN_LIDAR_RANGE = 0.259861

    # ⚡ DOWNSAMPLE: 1080 → 720 beams via uniform angular subsampling
    # Uses 1080//720 = 1.5, so we take every ~1.5th beam via indexing
    # This maintains uniform angular coverage across 270° FoV
    downsample_indices = np.linspace(0, len(scan) - 1, 720, dtype=int)
    scan = scan[downsample_indices]
    
    # Optional: Apply 3-beam moving average for smoother curvature (improves corner detection)
    # Uncomment if you notice jittery obstacle boundaries in tight corners:
    # scan = np.convolve(scan, np.ones(3)/3, mode='same')

    # Clip outliers and normalize to [0, 1] range
    scan = np.clip(scan, MIN_LIDAR_RANGE, MAX_LIDAR_RANGE)
    scan = (scan - MIN_LIDAR_RANGE) / (MAX_LIDAR_RANGE - MIN_LIDAR_RANGE)

    # velocity and dynamics - ALL normalized to [0, 1] for consistency
    # vx: [1.0, 8.0] -> [0, 1]
    vx = (obs.get('linear_vels_x', [0.0])[0] - 1.0) / (Config.MAX_SPEED - 1.0)
    
    # Yaw rate: Observed range [-3.97, 3.80] rad/s from testing
    # Clip to ±3.0 (captures 99%+ of values) then normalize to [0, 1]
    yaw_rate_raw = obs.get('ang_vels_z', [0.0])[0]
    yaw_rate = (np.clip(yaw_rate_raw, -3.0, 3.0) + 3.0) / 6.0
    
    # Relative heading: angle between car's heading and track direction
    # Range: [-π, π] -> normalized to [0, 1]
    if centerline is not None:
        # Get car position and heading
        car_x = obs.get('poses_x', [0.0])[0]
        car_y = obs.get('poses_y', [0.0])[0]
        car_theta = obs.get('poses_theta', [0.0])[0]
        
        # Find nearest centerline point
        distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
        nearest_idx = np.argmin(distances)
        
        # Calculate track direction from centerline (use next point for direction)
        next_idx = (nearest_idx + 1) % len(centerline)
        dx = centerline.iloc[next_idx]['x_m'] - centerline.iloc[nearest_idx]['x_m']
        dy = centerline.iloc[next_idx]['y_m'] - centerline.iloc[nearest_idx]['y_m']
        track_theta = np.arctan2(dy, dx)
        
        # Compute relative heading (car heading - track heading)
        # Normalize to [-π, π] range
        relative_heading_raw = car_theta - track_theta
        relative_heading_raw = np.arctan2(np.sin(relative_heading_raw), np.cos(relative_heading_raw))
        
        # Normalize to [0, 1]: [-π, π] -> [0, 1]
        relative_heading = (relative_heading_raw + np.pi) / (2 * np.pi)
    else:
        # If no centerline provided, use neutral value (0.5 = 0° relative heading)
        relative_heading = 0.5
    
    # Current action (what's being applied right now) - normalized to [0, 1]
    if last_action is not None and len(last_action) >= 2:
        # current_steering: [-0.8, 0.8] -> [0, 1]
        current_steering = (last_action[0] + 0.8) / 1.6
        # current_speed: [1.0, 8.0] -> [0, 1]
        current_speed = (last_action[1] - 1.0) / (Config.MAX_SPEED - 1.0)
    else:
        current_steering = 0.5  # Center of [0, 1] range (neutral steering)
        current_speed = 0.0     # Minimum speed
    
    # Previous action (from timestep t-2) for 2-step memory - normalized to [0, 1]
    if prev_action is not None and len(prev_action) >= 2:
        # prev_steering: [-0.8, 0.8] -> [0, 1]
        prev_steering = (prev_action[0] + 0.8) / 1.6
        # prev_speed: [1.0, 8.0] -> [0, 1]
        prev_speed = (prev_action[1] - 1.0) / (Config.MAX_SPEED - 1.0)
    else:
        prev_steering = 0.5  # Center of [0, 1] range (neutral steering)
        prev_speed = 0.0     # Minimum speed

    # Combine all features including relative heading + current + previous actions
    state = np.concatenate([
        scan,                    # LiDAR readings [0, 1] - 720 values (downsampled from 1080)
        [vx],                   # Forward velocity [0, 1] - 1 value
        [yaw_rate],             # Yaw rate [0, 1] - 1 value
        [relative_heading],     # Relative heading to track [0, 1] - 1 value (NEW!)
        [current_steering],     # Current steering [0, 1] - 1 value (t)
        [current_speed],        # Current speed command [0, 1] - 1 value (t)
        [prev_steering],        # Previous steering [0, 1] - 1 value (t-1)
        [prev_speed]            # Previous speed command [0, 1] - 1 value (t-1)
    ])
    
    return state.astype(np.float32)

def compute_reward_paper_style(obs, done, centerline, prev_progress, start_idx, lap_count=0, current_action=None, prev_action=None):
    """
    SAC-OPTIMIZED paper-style reward function with stability improvements.
    
    From the paper: "st denotes the progress along the centerline expressed
    in Frenet coordinates. Progress along the centerline is used as an
    effective proxy that provides denser feedback."
    
    Improvements for SAC stability:
      - Reward clipping to prevent TD error spikes
      - Adaptive steering smoothness penalty  
      - Track-optimized velocity scaling for long straights + tight corners
      - Higher crash penalty to discourage reckless behavior
      
    Reward range: [-5.0, 5.0] - bounded for SAC stability
    """
    if done:
        return -1.0, prev_progress, lap_count  # Reduced crash penalty to encourage exploration
    
    # Calculate current position along centerline
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    closest_idx = np.argmin(distances)
    centerline_len = len(centerline)
    
    # Base progress from start position
    progress_from_start = (closest_idx - start_idx) % centerline_len
    base_progress = progress_from_start / centerline_len
    
    # Add completed laps to get continuous progress
    current_progress = base_progress + lap_count
    
    # Calculate progress delta for reward
    progress_delta = current_progress - prev_progress
    
    # Detect lap completion (progress went from ~1.0 back to ~0.0)
    new_lap_count = lap_count
    if prev_progress > 0.9 and base_progress < 0.1 and progress_delta < -0.5:
        new_lap_count += 1
        current_progress = base_progress + new_lap_count
        progress_delta = current_progress - prev_progress  # Recalculate with new lap
    
    # Handle backwards movement (but not lap completion)
    elif progress_delta > 0.5:  # Going backwards significantly
        progress_delta -= 1.0
    elif progress_delta < -0.5 and new_lap_count == lap_count:  # Large backward jump (not lap completion)
        progress_delta += 1.0
    
    # PROGRESS + MINIMAL SPEED INCENTIVE
    # Primary: Progress reward naturally encourages speed (faster = more progress)
    # Secondary: Tiny speed bonus to break ties and overcome crash-aversion
    vx = obs['linear_vels_x'][0] / Config.MAX_SPEED
    vx = np.clip(vx, 0.0, 1.0)
    
    progress_reward = progress_delta * 100.0
    speed_bonus = 0.1 * vx  # Small bonus: 0.0 at 0 m/s, 0.1 at 8 m/s
    
    reward = progress_reward + speed_bonus
    
    # Optional lateral offset penalty to encourage staying near racing line
    lateral_distance = np.min(distances)  # Distance to closest centerline point

    # Centerline adherence incentive (for 2.2m-wide track)
    track_half_width = 1.1
    normalized_offset = lateral_distance / track_half_width  # 0 = center, 1 = track edge

    # STRENGTHENED: Gaussian bonus for staying near center (peaks at center, fades by 0.5m)
    centerline_bonus = np.exp(- (normalized_offset / 0.45) ** 2)  # 0.45 ~ 0.5m stddev
    reward *= (0.5 + 0.5 * centerline_bonus)  # STRONGER scaling: 0.5-1.0× (was 0.8-1.0×)
    
    # STRENGTHENED: Quadratic penalty for lateral offset to discourage wall-riding
    reward -= 0.5 * (normalized_offset ** 2)  # Cost increases with distance from center

    # STRENGTHENED: Harsh penalty if nearing edge (>70% of half-width)
    if normalized_offset > 0.7:  # Trigger earlier (was 0.8)
        excess = normalized_offset - 0.7
        reward -= 3.0 * (excess ** 2)  # Much stronger penalty (was 0.8×)

    
    # Tiny steering smoothness penalty - encourages gradual steering changes
    smoothness_penalty = compute_steering_smoothness_reward(current_action, prev_action)
    reward += smoothness_penalty
    
    return float(reward), current_progress, new_lap_count

def compute_steering_smoothness_reward(current_action, prev_action, lambda_smooth=0.02):
    """
    Moderate steering smoothness penalty to reduce oscillations and wall-bouncing.
    
    Penalty is scaled to be ~2-6% of typical progress reward (0.05-0.25 per step),
    strong enough to discourage jerky wall-avoidance without dominating progress.
    
    Args:
        lambda_smooth: Penalty coefficient (0.02 = moderate, 0.01 = gentle, 0.05 = strong)
    
    Physics context:
        - Timestep: 0.01s (100 Hz)
        - Max speed: 8 m/s → 0.08m per step
        - Track length: ~60m → progress_delta = 0.08/60 = 0.00133
        - Progress reward: 0.00133 × 100 = 0.13 per step (fast)
        - Progress reward: 0.0005 × 100 = 0.05 per step (slow corners)
    
    With λ = 0.02:
        - Small change (0.1 rad): penalty ≈ -0.002 (~1-2% of reward)
        - Medium change (0.3 rad): penalty ≈ -0.006 (~2-6% of reward)
        - Large change (0.6 rad): penalty ≈ -0.012 (~4-12% of reward)
    
    Over a full lap (~100 steps), rough steering costs ~0.2-0.6 cumulative reward.
    """
    if current_action is None or prev_action is None:
        return 0.0

    # Simple linear penalty: -λ * |Δsteer|
    delta_steer = abs(current_action[0] - prev_action[0])
    return -lambda_smooth * delta_steer

def compute_reward_balanced(obs, done, centerline, prev_progress, start_idx, lap_count=0, 
                           current_action=None, prev_action=None):
    """
    🏎️ BALANCED REWARD FUNCTION - F1TENTH Racing Optimized
    
    Based on empirical findings from F1TENTH literature and competition results.
    Balances speed, precision, and smoothness without over-penalizing racing lines.
    
    Components:
    ✅ r_progress (×1.0):    Primary signal - distance along centerline [dominant]
    ✅ r_center (×0.2):      Weak lateral penalty - guides but doesn't restrict [-0.2 typical]
    ✅ r_heading (×0.15):    Heading alignment - encourages smooth cornering [0 to +0.15]
    ✅ r_speed (×0.1):       Speed bonus - rewards velocity maintenance [0 to +0.1]
    ✅ r_smooth (×0.1):      Steering smoothness - reduces oscillations [-0.08 typical]
    ✅ r_crash (−5.0):       Collision penalty - instant termination signal
    
    Expected reward ranges per step:
        Fast straight:  +0.15 (progress) + 0.15 (heading) + 0.1 (speed) - 0.02 (smooth) = +0.38
        Tight corner:   +0.05 (progress) + 0.10 (heading) + 0.06 (speed) - 0.05 (smooth) - 0.1 (lateral) = +0.06
        Crash:          -5.0 (instant)
    
    Key design principles:
        • Progress dominates (not throttled by lateral penalties)
        • Centerline is a guide, not a constraint (allows racing line)
        • Speed + heading bonuses reward momentum through corners
        • Smoothness prevents wall-bouncing without killing aggressiveness
    """
    # Collision - strong negative signal
    if done:
        return -3.0, prev_progress, lap_count
    
    # === 1. PROGRESS REWARD (Primary signal) ===
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    closest_idx = np.argmin(distances)
    centerline_len = len(centerline)
    
    # Continuous progress tracking with lap counting
    progress_from_start = (closest_idx - start_idx) % centerline_len
    base_progress = progress_from_start / centerline_len
    current_progress = base_progress + lap_count
    progress_delta = current_progress - prev_progress
    
    # Lap completion detection
    new_lap_count = lap_count
    if prev_progress > 0.9 and base_progress < 0.1 and progress_delta < -0.5:
        new_lap_count += 1
        current_progress = base_progress + new_lap_count
        progress_delta = current_progress - prev_progress
    elif progress_delta > 0.5:  # Backwards wrap-around
        progress_delta -= 1.0
    elif progress_delta < -0.5 and new_lap_count == lap_count:  # Large backward jump
        progress_delta += 1.0
    
    # Progress reward: scaled by 100 to be dominant signal
    r_progress = progress_delta * 100.0
    
    # === 2. CENTERLINE DEVIATION (Weak regularizer) ===
    lateral_distance = np.min(distances)
    track_half_width = 1.1  # meters (2.2m wide track)
    normalized_offset = lateral_distance / track_half_width  # 0 = center, 1 = edge
    
    # Linear penalty: allows racing line deviation without harsh punishment
    r_center = -0.2 * normalized_offset  # Range: 0 to -0.2
    
    # === 3. HEADING ALIGNMENT (Smooth cornering) ===
    car_theta = obs.get('poses_theta', [0.0])[0]
    
    # Get tangent direction with look-ahead distance
    # Use ~2-3m look-ahead for stable heading (5-7 waypoints at 0.46m spacing)
    lookahead_points = 5  # 5 waypoints × 0.46m ≈ 2.3m ahead
    next_idx = (closest_idx + lookahead_points) % centerline_len
    dx = centerline.iloc[next_idx]['x_m'] - centerline.iloc[closest_idx]['x_m']
    dy = centerline.iloc[next_idx]['y_m'] - centerline.iloc[closest_idx]['y_m']
    centerline_theta = np.arctan2(dy, dx)
    
    # Heading difference: how aligned is car with track direction
    delta_theta = car_theta - centerline_theta
    delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))  # Wrap to [-π, π]
    
    # Cosine bonus: +0.15 when aligned, 0 when perpendicular, -0.15 when backwards
    r_heading = 0.15 * np.cos(delta_theta)
    
    # === 4. SPEED BONUS (Momentum reward) ===
    vx = obs['linear_vels_x'][0] / Config.MAX_SPEED
    vx = np.clip(vx, 0.0, 1.0)
    r_speed = 0.15 * vx  # Range: 0 to +0.15

    # === 5. STEERING SMOOTHNESS (Oscillation damping) ===
    if current_action is not None and prev_action is not None:
        delta_steer = abs(current_action[0] - prev_action[0])
        r_smooth = -Config.SMOOTHNESS_LAMBDA * delta_steer  # Configurable smoothness penalty
    else:
        r_smooth = 0.0
    
    # === TOTAL REWARD ===
    reward = r_progress + r_center + r_heading + r_speed + r_smooth
    
    return float(reward), current_progress, new_lap_count


def compute_reward_hybrid_lidar(obs, done, centerline, prev_progress, start_idx, lap_count=0,
                               current_action=None, prev_action=None):
    """
    🔬 HYBRID LIDAR REWARD - Combines Progress Tracking + LiDAR Clearance
    
    Best of both worlds for TD3:
    - Progress tracking for strategic navigation (from balanced)
    - LiDAR clearance for immediate reactive feedback (from normalized)
    - Dual smoothness penalty for TD3's deterministic policy
    
    Components:
    ✅ r_progress (×50):         Strategic progress signal (reduced from 100 for TD3)
    ✅ r_clearance (×0.3):       LiDAR-based safety/smoothness (NEW - helps TD3!)
    ✅ r_center (×0.1):          Weak centerline guidance (reduced, LiDAR does most)
    ✅ r_heading (×0.15):        Heading alignment (same as balanced)
    ✅ r_speed (×0.15):          Speed bonus scaled by safety
    ✅ r_steering_mag (×0.2):    Magnitude penalty - prevents wall-hugging (NEW!)
    ✅ r_steering_jerk (×0.3):   Jerk penalty - prevents overcorrection (NEW!)
    ✅ r_crash (−5.0 to −7.0):   Speed-scaled collision penalty
    
    Key improvements for TD3:
    • Dense LiDAR feedback → immediate reactive signals (TD3's strength)
    • Dual smoothness (mag+jerk) → prevents wall-hugging AND jerking
    • Reduced progress weight → less reliance on sparse rewards
    • Speed-scaled rewards → encourages safe speed management
    """
    
    # === CRASH PENALTY (Speed-aware) ===
    if done:
        # Get LiDAR to check if it was a wall crash
        scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
        n = len(scan)
        mid = n // 2
        sector = scan[mid - n//10 : mid + n//10]  # Front 20%
        front_min = float(np.min(sector))
        
        # Base crash penalty
        crash_penalty = -5.0
        
        # Additional penalty based on speed (crashing fast is worse)
        vx = obs.get('linear_vels_x', [0.0])[0]
        speed_factor = vx / Config.MAX_SPEED  # 0 to 1
        crash_penalty -= 2.0 * speed_factor  # Up to -2.0 more
        
        return crash_penalty, prev_progress, lap_count
    
    # === 1. PROGRESS REWARD (Reduced weight for TD3) ===
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    closest_idx = np.argmin(distances)
    centerline_len = len(centerline)
    
    # Continuous progress tracking
    progress_from_start = (closest_idx - start_idx) % centerline_len
    base_progress = progress_from_start / centerline_len
    current_progress = base_progress + lap_count
    progress_delta = current_progress - prev_progress
    
    # Lap completion detection
    new_lap_count = lap_count
    if prev_progress > 0.9 and base_progress < 0.1 and progress_delta < -0.5:
        new_lap_count += 1
        current_progress = base_progress + new_lap_count
        progress_delta = current_progress - prev_progress
    elif progress_delta > 0.5:
        progress_delta -= 1.0
    elif progress_delta < -0.5 and new_lap_count == lap_count:
        progress_delta += 1.0
    
    # Progress reward: INCREASED back to 100 to dominate over clearance (prevent slow-and-safe strategy)
    r_progress = progress_delta * 100.0
    
    # === 4. HEADING ALIGNMENT (Same as balanced) ===
    car_theta = obs.get('poses_theta', [0.0])[0]
    
    lookahead_points = 5
    next_idx = (closest_idx + lookahead_points) % centerline_len
    dx = centerline.iloc[next_idx]['x_m'] - centerline.iloc[closest_idx]['x_m']
    dy = centerline.iloc[next_idx]['y_m'] - centerline.iloc[closest_idx]['y_m']
    centerline_theta = np.arctan2(dy, dx)
    
    delta_theta = car_theta - centerline_theta
    delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))
    
    r_heading = 0.15 * np.cos(delta_theta)  # Range: -0.15 to +0.15
    
    # === 5. SPEED BONUS (STRENGTHENED to match normalized's speed dominance) ===
    vx = obs['linear_vels_x'][0] / Config.MAX_SPEED
    vx = np.clip(vx, 0.0, 1.0)
    
    # Direct speed reward (like normalized) - only reduce if VERY close to walls
    r_speed = 0.1 * vx  # INCREASED from 0.15 to 0.25 (closer to normalized's 0.6)
    
    # === LIDAR CLEARANCE (placeholder - not fully implemented) ===
    r_clearance = 0.0  # Placeholder for now
    
    # === 6. STEERING SMOOTHNESS (Dual Penalty: Magnitude + Jerk) ===
    if current_action is not None and prev_action is not None:

        # Steering jerk penalty - prevents jerky overcorrection
        delta_steer = abs(current_action[0] - prev_action[0])
        r_smooth = -0.2 * delta_steer  # Range: 0 to -0.48 (at full change)
        
    else:
        r_smooth = 0.0
    
    # === TOTAL REWARD ===
    reward = r_progress + r_clearance + r_heading + r_speed + r_smooth

    return float(reward), current_progress, new_lap_count


def compute_reward_normalized(obs, done, centerline, prev_progress, start_idx, lap_count=0,
                              current_action=None, prev_action=None):
    """
    🔬 NORMALIZED REWARD - Simple and Effective (ENHANCED with QUADRATIC Smoothness)
    
    Proven to work well with TD3. Focus on direct speed reward without complex progress tracking.
    Now includes quadratic smoothness penalties from hybrid_lidar for superior driving quality.
    
    Key features:
      - Forward velocity (normalized by max_speed) - DOMINANT signal
      - LiDAR clearance (front sector, normalized and squashed)
      - **QUADRATIC** steering magnitude penalty (heavily punishes large angles)
      - **QUADRATIC** smoothness penalty (jerk - heavily punishes sudden changes)
      - Bounded crash penalty with speed scaling
      - Early warning for risky proximity
      - Progress tracking (for lap completion ONLY, not used in reward)
    
    Components:
    ✅ r_speed (×0.6):              Direct speed reward [0, 0.6] (DOMINANT)
    ✅ r_clearance (×0.3):          LiDAR-based safety [0, 0.3]
    ✅ r_steering_mag (×0.15²):     QUADRATIC magnitude penalty [0, -0.15] (was linear -0.2)
    ✅ r_steering_jerk (×0.2²):     QUADRATIC jerk penalty [0, -0.2] (was linear -0.3)
    ✅ r_crash (−5.0 to −7.0):      Speed-scaled collision penalty
    ✅ r_risk (−0.3):               Early warning for proximity <1m
    
    Quadratic Benefits:
    • Small steering (0.2 rad) → minimal penalty (~-0.006)
    • Large steering (0.8 rad) → heavy penalty (-0.15)
    • Encourages smooth, gentle steering over aggressive corrections
    • 4× more penalty for 2× larger steering (non-linear punishment)
    
    Range: [-10.0, 1.0] (clipped)
    Typical: +0.4 to +0.5 per step when racing well with smooth steering
    """
    
    # === CRASH PENALTY (Speed-aware) ===
    if done:
        scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
        n = len(scan)
        mid = n // 2
        sector = scan[mid - n//10 : mid + n//10]
        front_min = float(np.min(sector))
        
        # Base crash penalty
        crash_penalty = -5.0
        
        # Additional penalty based on speed
        vx = obs.get('linear_vels_x', [0.0])[0]
        speed_factor = vx / Config.MAX_SPEED
        crash_penalty -= 2.0 * speed_factor  # Up to -2.0 more
        
        return crash_penalty, prev_progress, lap_count
    
    # === PROGRESS TRACKING (For lap completion detection only, NOT used in reward) ===
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    closest_idx = np.argmin(distances)
    centerline_len = len(centerline)
    
    # Continuous progress tracking
    progress_from_start = (closest_idx - start_idx) % centerline_len
    base_progress = progress_from_start / centerline_len
    current_progress = base_progress + lap_count
    progress_delta = current_progress - prev_progress
    
    # Lap completion detection
    new_lap_count = lap_count
    if prev_progress > 0.9 and base_progress < 0.1 and progress_delta < -0.5:
        new_lap_count += 1
        current_progress = base_progress + new_lap_count
        progress_delta = current_progress - prev_progress
    elif progress_delta > 0.5:  # Backwards wrap-around
        progress_delta -= 1.0
    elif progress_delta < -0.5 and new_lap_count == lap_count:  # Large backward jump
        progress_delta += 1.0
    elif progress_delta < -0.5 and new_lap_count == lap_count:  # Large backward jump
        progress_delta += 1.0
    
    # === 1. FORWARD VELOCITY (Primary signal) ===
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / Config.MAX_SPEED, 0.0, 1.0)
    r_speed = 0.5 * vx_norm  # Range: [0, 0.5] - DOMINANT signal

    # === 2. LIDAR CLEARANCE ===
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2
    sector = scan[mid - n//10 : mid + n//10]  # Front 20%
    
    front_min = float(np.min(sector))
    front_median = float(np.median(sector))
    front_mean = float(np.mean(sector))
    
    # Blended clearance metric (robust to noise)
    clearance = 0.3 * front_min + 0.4 * front_median + 0.3 * front_mean
    clearance_norm = np.tanh(clearance / 5.0)  # Smooth [0,1)
    r_clearance = 0.3 * clearance_norm  # Range: [0, 0.3]
    
    # === 3. STEERING MAGNITUDE PENALTY (QUADRATIC) ===
    if current_action is not None:
        steering = float(current_action[0])
        # Quadratic penalty: heavily punishes large steering angles
        # At max_steering=0.8: penalty = -0.15 * 0.64 = -0.096
        # At half steering=0.4: penalty = -0.15 * 0.16 = -0.024 (4× less!)
        # Normalized by max_steering² to keep consistent across different limits
        normalized_steering = steering / Config.MAX_STEERING  # [-1, 1]
        r_steering_mag = -0.15 * (normalized_steering ** 2)  # Range: [0, -0.15]
    else:
        r_steering_mag = 0.0
    
    # === 4. SMOOTHNESS PENALTY (JERK - QUADRATIC) ===
    if current_action is not None and prev_action is not None:
        delta_steer = abs(current_action[0] - prev_action[0])
        # Quadratic jerk penalty: heavily punishes sudden steering changes
        # At max change (1.6): penalty = -0.2 * 4.0 = -0.8 (HARSH!)
        # At small change (0.1): penalty = -0.2 * 0.015 = -0.003 (minimal)
        # Normalized by max possible change (2 × max_steering)
        max_change = 2.0 * Config.MAX_STEERING  # Maximum possible change
        normalized_jerk = delta_steer / max_change  # [0, 1]
        r_steering_jerk = -0.2 * (normalized_jerk ** 2)  # Range: [0, -0.2]
    else:
        r_steering_jerk = 0.0
    
    # === 5. EARLY WARNING FOR RISKY PROXIMITY ===
    if front_min < 1.0:
        r_risk = -0.3 * (1.0 - front_min)  # Progressive penalty: [0, -0.3]
    else:
        r_risk = 0.0
    
    # === TOTAL REWARD (Progress NOT included - purely reactive reward) ===
    reward = r_speed + r_clearance + r_steering_mag + r_steering_jerk + r_risk
    
    # Clip to prevent extreme values
    reward = float(np.clip(reward, -10.0, 1.0))
    
    # Return reward with updated progress tracking (for lap completion detection)
    return reward, current_progress, new_lap_count


def compute_reward_enhanced(obs, done, centerline, prev_progress, start_idx, lap_count=0,
                           current_action=None, prev_action=None):
    """
    🌟 ENHANCED REWARD - Normalized + Heading + Side Clearance
    
    Extends normalized reward with:
      - Heading alignment toward next waypoint (strategic)
      - Side LiDAR sectors for wide-map turn awareness
      - All benefits of normalized reward
    
    Components:
    ✅ r_speed (×0.5):          Direct speed reward [0, 0.5]
    ✅ r_clearance_front (×0.25): Front LiDAR clearance [0, 0.25]
    ✅ r_clearance_side (×0.15):  Side LiDAR clearance [0, 0.15] (NEW!)
    ✅ r_heading (×0.2):        Alignment with next waypoint [0, 0.2] (NEW!)
    ✅ r_steering_mag (×0.2):   Magnitude penalty [0, -0.2]
    ✅ r_steering_jerk (×0.3):  Jerk penalty [0, -0.3]
    ✅ r_crash (−5.0 to −7.0):  Speed-scaled collision penalty
    ✅ r_risk (−0.3):           Early warning for proximity <1m
    
    Range: [-10.0, 1.0] (clipped)
    Typical: +0.4 to +0.6 per step when racing well with good heading
    """
    
    # === CRASH PENALTY (Speed-aware) ===
    if done:
        scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
        n = len(scan)
        mid = n // 2
        sector = scan[mid - n//10 : mid + n//10]
        front_min = float(np.min(sector))
        
        crash_penalty = -5.0
        vx = obs.get('linear_vels_x', [0.0])[0]
        speed_factor = vx / Config.MAX_SPEED
        crash_penalty -= 2.0 * speed_factor
        
        return crash_penalty, prev_progress, lap_count
    
    # === 1. FORWARD VELOCITY ===
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / Config.MAX_SPEED, 0.0, 1.0)
    r_speed = 0.5 * vx_norm  # Range: [0, 0.5] - slightly reduced to make room for heading
    
    # === 2. LIDAR CLEARANCE (FRONT + SIDES) ===
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2
    
    # Front sector (20%)
    sector_front = scan[mid - n//10 : mid + n//10]
    front_min = float(np.min(sector_front))
    front_median = float(np.median(sector_front))
    front_mean = float(np.mean(sector_front))
    clearance_front = 0.3 * front_min + 0.4 * front_median + 0.3 * front_mean
    clearance_front_norm = np.tanh(clearance_front / 5.0)
    r_clearance_front = 0.25 * clearance_front_norm  # Range: [0, 0.25]
    
    # Side sectors (±45° from front) for turn awareness
    sector_left = scan[mid - n//8 : mid - n//10]
    sector_right = scan[mid + n//10 : mid + n//8]
    left_min = float(np.min(sector_left)) if len(sector_left) > 0 else 10.0
    right_min = float(np.min(sector_right)) if len(sector_right) > 0 else 10.0
    side_clearance = np.tanh(min(left_min, right_min) / 5.0)
    r_clearance_side = 0.15 * side_clearance  # Range: [0, 0.15]
    
    # === 3. HEADING ALIGNMENT ===
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    car_theta = obs.get('poses_theta', [0.0])[0]
    
    # Find closest waypoint and next waypoint
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    closest_idx = np.argmin(distances)
    centerline_len = len(centerline)
    
    # Look ahead 5-10 waypoints for heading target
    lookahead_points = 7
    next_idx = (closest_idx + lookahead_points) % centerline_len
    dx = centerline.iloc[next_idx]['x_m'] - car_x
    dy = centerline.iloc[next_idx]['y_m'] - car_y
    heading_to_goal = np.arctan2(dy, dx)
    
    # Heading difference
    delta_heading = car_theta - heading_to_goal
    delta_heading = np.arctan2(np.sin(delta_heading), np.cos(delta_heading))
    
    # Reward alignment (cos gives 1.0 when aligned, 0.0 when perpendicular)
    heading_reward = np.cos(delta_heading)
    heading_reward = np.clip(heading_reward, 0.0, 1.0)  # Only positive
    r_heading = 0.2 * heading_reward  # Range: [0, 0.2]
    
    # === 4. STEERING MAGNITUDE PENALTY ===
    if current_action is not None:
        steering = float(current_action[0])
        r_steering_mag = -0.2 * abs(steering)
    else:
        r_steering_mag = 0.0
    
    # === 5. SMOOTHNESS PENALTY (Jerk) ===
    if current_action is not None and prev_action is not None:
        delta_steer = abs(current_action[0] - prev_action[0])
        r_steering_jerk = -0.3 * delta_steer
    else:
        r_steering_jerk = 0.0
    
    # === 6. EARLY WARNING FOR RISKY PROXIMITY ===
    if front_min < 1.0:
        r_risk = -0.3 * (1.0 - front_min)
    else:
        r_risk = 0.0
    
    # === TOTAL REWARD ===
    reward = (r_speed + r_clearance_front + r_clearance_side + r_heading + 
              r_steering_mag + r_steering_jerk + r_risk)
    
    # Clip to prevent extreme values
    reward = float(np.clip(reward, -10.0, 1.0))
    
    # No progress tracking - just return previous state
    return reward, prev_progress, lap_count


def compute_reward_research(obs, done, centerline, prev_progress, prev_idx, lap_count=0,
                           current_action=None, prev_action=None, episode_start_progress=0.0, prev_x=None, prev_y=None):
    """
    🎓 BALANCED MULTI-COMPONENT REWARD - F1TENTH Racing (Paper Formulation)
    
    ✨ NORMALIZED & PROPERLY SCALED ✨
    
    Based on F1TENTH/autonomous racing literature with proper component balancing:
    - Evans et al. "Deep RL for High-Speed Autonomous Racing" (2020)
    - Wymann et al. "TORCS: The Open Racing Car Simulator" (2000)
    
    Components (Properly Normalized & Balanced):
    ✅ r_progress:     0.0 → +0.30  (70-80% of reward) - Drive forward
    ✅ r_heading:     -0.05 → +0.05 (~10%) - Track alignment
    ✅ r_speed:       -0.05 → +0.05 (~10%) - High speed when aligned
    ✅ r_smoothness:  -0.02 → 0.00  (2-5%) - Penalize oscillation
    ✅ r_crash:       -1.0          (Terminal) - Collision penalty
    
    Target Reward Distribution (per timestep):
    • Good racing:      +0.30 to +0.40 (progress-dominated, smooth)
    • Moderate racing:  +0.15 to +0.25 (slower or misaligned)
    • Poor racing:      +0.05 to +0.10 (very slow or oscillating)
    • Crash:            -1.0
    
    Key Design Principles:
    • Progress NORMALIZED by track length (prevents domination)
    • All components in comparable magnitude ranges
    • Stable gradients for policy learning
    • Incremental tracking: Spawn-independent progress
    • Robust lap detection: 95% threshold prevents false positives
    • Clipped to [-1.0, +1.0] for training stability
    
    Incremental Progress Tracking:
    1. forward_diff > 0: Normal forward movement
    2. forward_diff < 0 + backward_jump > 50%: Potential lap completion
       → Verify with 95% progress threshold
    3. Otherwise: Ignore (backward motion or spawn near finish)
    """
    
    # === CRASH PENALTY ===
    if done:
        crash_penalty = -1.0
        # Scale crash penalty to match reward scale
        return crash_penalty * Config.REWARD_SCALE, prev_progress, prev_idx, lap_count
    
    # === 1. PROGRESS REWARD (Incremental waypoint tracking) ===
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    
    # Find closest waypoint
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    cur_idx = np.argmin(distances)
    num_waypoints = len(centerline)
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🏁 DISTANCE-BASED FRACTIONAL PROGRESS TRACKING
    # ═══════════════════════════════════════════════════════════════════════
    # KEY FIX: Use Euclidean distance traveled instead of integer waypoint indices
    # Problem: cur_idx only changes every ~6 steps at 8 m/s (0.171 waypoints/step)
    # Solution: Track actual distance moved and convert to fractional progress
    # Result: Every step contributes fractional progress, matching physics
    
    # Calculate actual track length from centerline (works for any track/map)
    track_length = calculate_track_length(centerline)
    
    progress_delta = 0.0  # Distance in meters
    progress_delta_normalized = 0.0  # Fraction of lap
    new_lap_count = lap_count
    
    if prev_x is not None and prev_y is not None:
        # Calculate Euclidean distance traveled this step
        distance_traveled = np.sqrt((car_x - prev_x)**2 + (car_y - prev_y)**2)
        
        # Convert distance to fractional progress
        progress_delta = distance_traveled  # meters
        progress_delta_normalized = distance_traveled / track_length
        
        # Safety guard: Detect teleports/resets (not an artificial clamp)
        # At 8 m/s max speed, 0.01s timestep: max physical distance = 0.08m
        # Set threshold at 0.2m to allow margin for measurement noise
        MAX_PHYSICAL_DISTANCE = 0.2  # meters (~2.5x max expected at 8 m/s)
        if distance_traveled > MAX_PHYSICAL_DISTANCE:
            # This is a teleport/reset, not normal movement - ignore this step
            progress_delta = 0.0
            progress_delta_normalized = 0.0
        
        # ═══════════════════════════════════════════════════════════════════════
        # 🏁 LAP COMPLETION DETECTION (Dual Method)
        # ═══════════════════════════════════════════════════════════════════════
        # Method 1: Progress-based (Primary) - Detects when we cross 1.0 threshold
        # Method 2: Waypoint wrap-around (Backup) - Handles edge cases on real tracks
        
        lap_progress = prev_progress - lap_count  # Current progress within lap (0.0 to 1.0)
        new_progress = lap_progress + progress_delta_normalized  # Progress after this step
        
        # Method 1: Progress-based lap detection (PRIMARY)
        # If we've completed 95%+ of lap and next step crosses 1.0, increment lap
        if lap_progress >= 0.95 and new_progress >= 1.0:
            new_lap_count += 1
        
        # Method 2: Waypoint-based lap detection (BACKUP)
        # Check for waypoint wrap-around (finish line crossing on real tracks)
        # Only increment if we haven't already detected lap completion above
        if new_lap_count == lap_count:
            forward_diff = cur_idx - prev_idx
            if forward_diff < 0:
                backward_jump = abs(forward_diff)
                if backward_jump > num_waypoints * 0.5:
                    # Large backward jump - potential finish line crossing
                    if lap_progress >= 0.95:
                        # Legitimate lap completion!
                        new_lap_count += 1
    
    # Update cumulative progress with wrapping
    # Progress naturally bounded by physical distance, no artificial clamp needed
    current_progress = lap_count + np.clip((prev_progress - lap_count) + progress_delta_normalized, 0.0, 1.0)
    
    # === BALANCED REWARD FORMULATION (Normalized Components) ===
    # Goal: Progress ~70-80%, Heading/Speed ~20%, Smoothness ~2-5%
    
    # === 1. PROGRESS REWARD (Track-length INDEPENDENT) ===
    # Reward absolute distance traveled, NOT normalized by track length
    # This maintains consistent reward magnitude across ALL tracks
    # 
    # Target: 0.09 per step at 8 m/s → 0.09 / 0.08m = 1.125 reward per meter
    DISTANCE_REWARD_SCALE = 1.125  # Reward per meter traveled
    
    r_prog = progress_delta * DISTANCE_REWARD_SCALE
    # 
    # Results on ANY track:
    #   At 8 m/s: 0.08m × 1.125 = 0.09 per step ✅
    #   At 4 m/s: 0.04m × 1.125 = 0.045 per step ✅
    #   At 2 m/s: 0.02m × 1.125 = 0.0225 per step ✅
    # 
    # BrandsHatch (356m): 0.09 per step → Progress = 69% ✅
    # Spielberg (4300m): 0.09 per step → Progress = 69% ✅
    # 
    # Multi-track benefit: Policy sees consistent reward magnitudes!
    
    # === 2. HEADING REWARD (Alignment with track) ===
    # Scale: [-0.02, +0.02] to keep ~10% of total reward
    car_theta = obs.get('poses_theta', [0.0])[0]
    
    # Adaptive lookahead: scales with speed to maintain ~1-2 timesteps ahead
    # 4 m/s → 2 waypoints, 6 m/s → 3 waypoints, 8 m/s → 4 waypoints
    vx = obs['linear_vels_x'][0]
    lookahead_points = max(2, min(5, round(vx * 0.5)))
    next_idx = (cur_idx + lookahead_points) % num_waypoints
    dx = centerline.iloc[next_idx]['x_m'] - centerline.iloc[cur_idx]['x_m']
    dy = centerline.iloc[next_idx]['y_m'] - centerline.iloc[cur_idx]['y_m']
    centerline_theta = np.arctan2(dy, dx)
    
    # Heading error ∆θ (wrapped to [-π, π])
    delta_theta = car_theta - centerline_theta
    delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))
    
    r_heading = 0.04 * np.cos(delta_theta)  # Range: [-0.04, +0.04]
    
    # === 3. LATERAL DRIFT PENALTY ===
    # Penalize sideways sliding which indicates loss of control and can lead to wall bouncing
    vy = obs.get('linear_vels_y', [0.0])[0]
    r_lateral = -0.05 * abs(vy)  # Range: [0, ~-0.1] for typical lateral speeds
    
    # === 4. SMOOTHNESS PENALTY (Steering and speed jerk) ===
    # Penalize rapid steering changes that cause wall bouncing
    # Speed changes less critical - removed for simplicity
    if current_action is not None and prev_action is not None:
        delta_steer = current_action[0] - prev_action[0]  # ∆δ
        delta_speed = current_action[1] - prev_action[1]  # ∆v 
        
        # Normalize by max possible steering change (from -0.8 to +0.8 = range 1.6)
        max_steer_change = 1.6  # Max steering delta: 0.8 - (-0.8)
        norm_steer_change = abs(delta_steer) / max_steer_change  # [0, 1]
        
        # Strong penalty for steering jerk to prevent wall bouncing
        r_smooth = -0.2 * (norm_steer_change**2)  # Range: [0, -0.20]

        max_speed_change = 7.0  # Max speed delta: 8.0 - 1.0
        norm_speed_change = abs(delta_speed) / max_speed_change  # [0, 1]
        r_smooth += -0.05 * (norm_speed_change**2)  # Range: [0, -0.05]
    else:
        r_smooth = 0.0
    
    # === TOTAL REWARD ===
    reward = r_prog + r_heading + r_lateral + r_smooth
    
    # 🔧 SCALE REWARD for critic learning (Config.REWARD_SCALE = 5.0)
    # This amplifies reward magnitude without changing proportions
    # Result: Q-values move from [3, 8] → [15, 40] range (better for gradients)
    reward = reward * Config.REWARD_SCALE
    
    # Clip to wider range (scaled accordingly)
    reward = float(np.clip(reward, -5.0, 5.0))
    
    return reward, current_progress, cur_idx, new_lap_count


def get_reward_function():
    """Select reward function based on config."""
    if Config.REWARD_FUNCTION == "balanced":
        print("🏁 Using BALANCED reward function (racing-optimized)")
        return compute_reward_balanced
    elif Config.REWARD_FUNCTION == "hybrid_lidar":
        print("🔬 Using HYBRID LIDAR reward function (TD3-optimized with LiDAR clearance)")
        return compute_reward_hybrid_lidar
    elif Config.REWARD_FUNCTION == "normalized":
        print("⚡ Using NORMALIZED reward function (simple speed-focused)")
        return compute_reward_normalized
    elif Config.REWARD_FUNCTION == "enhanced":
        print("🌟 Using ENHANCED reward function (normalized + heading + side clearance)")
        return compute_reward_enhanced
    elif Config.REWARD_FUNCTION == "research":
        print(f"🎓 Using RESEARCH-GRADE reward function (Progress-Dominant Multi-Component)")
        print(f"   Reward Scale: {Config.REWARD_SCALE}× (amplifies magnitude for better gradients)")
        return compute_reward_research
    else:
        print("📄 Using PAPER_STYLE reward function (original)")
        return compute_reward_paper_style


def check_lap_completion(lap_count=0):
    """
    SIMPLIFIED lap completion logic using incremental progress tracking.
    
    With the new incremental waypoint system, lap completion is detected
    during reward calculation when waypoint index wraps around the finish line.
    
    Args:
        lap_count: Number of completed laps from progress tracker
    
    Returns:
        bool: True if lap completed
    """
    # Lap completion: Trust the reward function's incremental progress tracking
    if lap_count >= 1:
        return True
    
    return False

# ----- Sticky exploration settings (REFINED FOR STABILITY) -----
EXPL_STEER_RANGE = 0.6         # Reduced from 0.8 for smoother exploration
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 1.0, Config.MAX_SPEED  # Scaled for 8 m/s max speed (was 1.0 for 6 m/s)
EXPL_HOLD_STEER_STEPS = 8       # Reduced hold time for faster adaptation
EXPL_HOLD_SPEED_STEPS = 10      # Longer speed hold for steadier learning
EXPL_SMOOTH_ALPHA = 0.9         # Higher smoothing for less noise

def sticky_exploration(prev_action, counters):
    """Piecewise-constant exploration with light smoothing."""
    if counters is None:
        counters = {'steer': 0, 'speed': 0}
    if prev_action is None:
        prev_action = np.array([0.0, 3.3], dtype=np.float32)  # Updated default speed for 8 m/s max (mid-range)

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
    # Setup seed for reproducibility
    set_seed(Config.SEED)
    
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
    
    # Select reward function
    compute_reward = get_reward_function()
    
    # Initialize TensorBoard logging
    log_dir = "./data/logs"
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
    
    def evaluate_policy(agent, laps_per_item=2):
        """Deterministic evaluation on ALL maps - complete N laps per item"""
        all_maps = ['BrandsHatch', 'Spielberg', 'MoscowRaceway']  # Match training curriculum
        
        total_reward_all_maps = 0
        total_laps_completed = 0
        total_items = 0
        map_results = {}
        
        for map_name in all_maps:
            # Create environment and load centerline for this map
            eval_env = create_env_with_map(map_name)
            eval_centerline = load_centerline_for_map(map_name)
            
            map_reward = 0
            map_laps = 0
            map_crashes = 0
            
            # Start car at beginning of centerline
            obs = reset_env_start_centerline(eval_env, eval_centerline)
            state = get_state(obs, centerline=eval_centerline)
            episode_reward = 0
            
            # Track starting waypoint for incremental progress (for reward calculation only)
            car_x_start = obs.get('poses_x', [0.0])[0]
            car_y_start = obs.get('poses_y', [0.0])[0]
            distances_start = np.sqrt((eval_centerline['x_m'] - car_x_start)**2 + (eval_centerline['y_m'] - car_y_start)**2)
            prev_idx_eval = np.argmin(distances_start)
            
            prev_progress_eval = 0.0
            lap_count_eval = 0
            episode_start_progress_eval = 0.0
            current_action_eval = None
            prev_action_eval = None
            
            # Initialize position tracking for distance-based progress (CRITICAL for lap detection!)
            prev_x_eval = car_x_start
            prev_y_eval = car_y_start
            
            # Run until N laps completed OR crash OR timeout
            target_laps = laps_per_item
            max_steps = 15000  # Safety timeout (should complete 2 laps well before this)
            step = 0
            
            while step < max_steps:
                # NO NOISE - deterministic policy
                action = agent.actor(torch.FloatTensor(state).unsqueeze(0).to(agent.device)).cpu().data.numpy().flatten()
                # Clip action components separately (match training loop)
                action[0] = np.clip(action[0], -0.8, 0.8)   # Steering
                action[1] = np.clip(action[1], 1.0, Config.MAX_SPEED)   # Speed
                
                control_inputs = np.array([[action[0], action[1]]])
                next_obs, _, done, truncated, _ = eval_env.step(control_inputs)
                next_state = get_state(next_obs, last_action=action, prev_action=current_action_eval, centerline=eval_centerline)

                # Pass prev_x_eval and prev_y_eval for distance-based lap detection (CRITICAL!)
                reward, current_progress_eval, cur_idx_eval, lap_count_eval = compute_reward(
                    next_obs, done or truncated, eval_centerline, prev_progress_eval, prev_idx_eval, 
                    lap_count_eval, action, current_action_eval, episode_start_progress_eval, 
                    prev_x_eval, prev_y_eval)
                
                # Update position tracking for next step
                prev_x_eval = next_obs.get('poses_x', [0.0])[0]
                prev_y_eval = next_obs.get('poses_y', [0.0])[0]
                
                prev_progress_eval = current_progress_eval
                prev_idx_eval = cur_idx_eval
                episode_reward += reward
                
                # Update action tracking AFTER reward calculation (matches training loop)
                prev_action_eval = current_action_eval
                current_action_eval = action
                
                # Terminate if crashed
                if done or truncated:
                    map_crashes += 1
                    break
                
                # Terminate if completed target laps (using training's lap detection)
                if lap_count_eval >= target_laps:
                    map_laps = target_laps
                    break
                    
                obs = next_obs
                state = next_state
                step += 1
            
            map_reward += episode_reward
            
            eval_env.close()
            
            # Store per-map results
            map_results[map_name] = {
                'reward': map_reward,
                'laps_completed': map_laps,
                'target_laps': target_laps,
                'crashes': map_crashes,
                'success': map_laps >= target_laps
            }
            
            total_reward_all_maps += map_reward
            total_laps_completed += map_laps
            total_items += 1
        
        avg_reward = total_reward_all_maps / total_items
        
        # Print detailed results
        print(f"  📊 Evaluation Results ({laps_per_item} laps per map):")
        for map_name, results in map_results.items():
            status = "✓" if results['success'] else "✗"
            print(f"    {status} {map_name}: {results['reward']:.1f} reward, {results['laps_completed']}/{results['target_laps']} laps")
        print(f"  📊 Overall: {avg_reward:.1f} avg reward, {total_laps_completed}/{len(all_maps)*laps_per_item} total laps")
        
        return avg_reward
    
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
    episode_rewards = []
    current_map = 'BrandsHatch'  # Start with first map
    current_env = create_env_with_map(current_map)  # Create environment for first map
    
    # Initialize adaptive curriculum
    curriculum = AdaptiveCurriculum(
        min_episodes_per_map=150,
        mastery_unlock_threshold=0.70,
        mastery_ema_alpha=0.08
    )
    print("\n📚 Adaptive Curriculum Initialized:")
    print(f"  Minimum episodes per map: {curriculum.min_episodes_per_map}")
    print(f"  Mastery unlock threshold: {curriculum.mastery_unlock_threshold:.1%}")
    print(f"  Starting map: {current_map}")
    
    # Load checkpoint if specified
    if Config.LOAD_MODEL is not None:
        if os.path.exists(Config.LOAD_MODEL):
            print(f"\n🔄 Loading checkpoint from: {Config.LOAD_MODEL}")
            start_episode, checkpoint_reward, loaded_steps = load_checkpoint(agent, Config.LOAD_MODEL)
            episode = start_episode
            total_steps = loaded_steps
            best_reward = checkpoint_reward
            
            print(f"✅ Resumed from episode {episode}, total steps: {total_steps}")
            print(f"   Previous best reward: {checkpoint_reward:.1f}")
            print(f"⚠️  Note: Curriculum state not restored from checkpoint")
            print(f"   Curriculum will restart from BrandsHatch")
        else:
            print(f"⚠️ Checkpoint file not found: {Config.LOAD_MODEL}")
            print(f"   Starting training from scratch...")
    else:
        print("\n🆕 Starting training from scratch")
    
    while total_steps < Config.MAX_STEPS:

        # exploration
        episode += 1
        episode_reward = 0
        episode_steps = 0
        episode_actions = []  # Track actions for diagnostics
        
        # Select map using adaptive curriculum (only after exploration warmup)
        if total_steps >= Config.START_TIMESTEPS:
            new_map = curriculum.select_map()
            
            # Switch environment if map changed
            if new_map != current_map:
                print(f"\n🗺️  Switching from {current_map} to {new_map}")
                current_map = new_map
                current_env = create_env_with_map(current_map)
            
            # Load centerline for current map
            centerline = load_centerline_for_map(current_map)
            
            # Print curriculum status every 25 episodes
            if episode % 25 == 0:
                print(curriculum.get_status_string())
                
                # Print training distribution
                dist = curriculum.get_training_distribution()
                print(f"\n📊 Training Distribution:")
                for map_name in ['BrandsHatch', 'Spielberg', 'MoscowRaceway']:
                    print(f"  {map_name:15s}: {dist[map_name]:5.1f}%")
                
                # Adaptive Learning Rate Adjustment
                if Config.ADAPTIVE_LR['enable'] and episode % Config.ADAPTIVE_LR['check_interval'] == 0:
                    # Check if any hard map has low mastery
                    needs_lr_boost = False
                    for hard_map in Config.ADAPTIVE_LR['hard_maps']:
                        if hard_map in curriculum.mastery_ema:
                            mastery = curriculum.mastery_ema[hard_map]
                            if mastery < Config.ADAPTIVE_LR['mastery_threshold']:
                                needs_lr_boost = True
                                print(f"\n🔥 LR Boost: {hard_map} mastery ({mastery:.1%}) < threshold ({Config.ADAPTIVE_LR['mastery_threshold']:.1%})")
                                break
                    
                    # Update learning rates based on need
                    if needs_lr_boost:
                        new_actor_lr = Config.ADAPTIVE_LR['boost_actor_lr']
                        new_critic_lr = Config.ADAPTIVE_LR['boost_critic_lr']
                        if agent.current_actor_lr != new_actor_lr:
                            agent.update_learning_rate(new_actor_lr, new_critic_lr)
                            print(f"   Actor LR: {agent.current_actor_lr:.2e} | Critic LR: {agent.current_critic_lr:.2e}")
                    else:
                        new_actor_lr = Config.ADAPTIVE_LR['base_actor_lr']
                        new_critic_lr = Config.ADAPTIVE_LR['base_critic_lr']
                        if agent.current_actor_lr != new_actor_lr:
                            agent.update_learning_rate(new_actor_lr, new_critic_lr)
                            print(f"\n✅ LR Normalized: All maps stable")
                            print(f"   Actor LR: {agent.current_actor_lr:.2e} | Critic LR: {agent.current_critic_lr:.2e}")
        else:
            # During exploration warmup, use BrandsHatch only
            current_map = 'BrandsHatch'
            centerline = load_centerline_for_map(current_map)

        # Reset using random centerline position for better learning diversity
        obs = reset_env_random_centerline(current_env, centerline)
        
        # Track starting waypoint for incremental progress calculation
        car_x_start = obs.get('poses_x', [0.0])[0]
        car_y_start = obs.get('poses_y', [0.0])[0]
        distances_start = np.sqrt((centerline['x_m'] - car_x_start)**2 + (centerline['y_m'] - car_y_start)**2)
        prev_idx = np.argmin(distances_start)  # Remember where we started (for incremental tracking)

        state = get_state(obs, centerline=centerline)  # No last action at start
        done = False
        current_action = None  # Track current action (t)
        prev_action = None     # Track previous action (t-1)
        
        # Progress tracking variables (incremental system - for reward only)
        prev_progress = 0.0  # Start at 0% progress (incremental from spawn)
        lap_count = 0  # Track completed laps for continuous progress
        episode_start_progress = 0.0  # Track starting progress for lap validation
        
        # Position tracking for distance-based progress
        prev_x = car_x_start
        prev_y = car_y_start
        
        print(f"Episode {episode}")
        # Per-episode exploration/policy smoothing state
        expl_prev_action = None
        expl_counters = None
        policy_prev_action = None
        safety_msg_count = 0  # Reset safety message counter per episode
        exploration_just_ended = False  # Track if exploration just ended this episode
        
        # training loop - end when crashed or hit step limit
        max_steps = 15000  # Fixed step limit per episode
        while not done and episode_steps < max_steps: 
            
            # Check if exploration just ended and reset car to random position for diverse learning
            if total_steps >= Config.START_TIMESTEPS and not exploration_just_ended:
                print(f"  🔄 Resetting car to random position for diverse learning...")
                
                obs = reset_env_random_centerline(current_env, centerline)
                
                # Track new starting waypoint for incremental progress calculation
                car_x_start = obs.get('poses_x', [0.0])[0]
                car_y_start = obs.get('poses_y', [0.0])[0]
                distances_start = np.sqrt((centerline['x_m'] - car_x_start)**2 + (centerline['y_m'] - car_y_start)**2)
                prev_idx = np.argmin(distances_start)  # Reset to new spawn waypoint

                # Reset and get new state without last action
                state = get_state(obs, centerline=centerline)
                current_action = None  # Reset current action (t)
                prev_action = None     # Reset previous action (t-1)
                prev_progress = 0.0  # Reset progress tracking (incremental from new spawn)
                lap_count = 0  # Reset lap count for new episode start
                episode_start_progress = 0.0  # Reset starting progress for lap validation
                
                # Reset position tracking
                prev_x = car_x_start
                prev_y = car_y_start
                
                exploration_just_ended = True
                episode_steps = 0  
                print(f"  ✅ Car reset to random position for TD3 policy training")
            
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

            reward, current_progress, cur_idx, new_lap_count = compute_reward(next_obs, done, centerline, prev_progress, prev_idx, lap_count, action, current_action, episode_start_progress, prev_x, prev_y)
            
            # 🏁 LAP COMPLETION TERMINATION: End episode when lap is completed
            lap_completed_this_step = (new_lap_count > lap_count)
            if lap_completed_this_step:
                done = True  # Terminate episode on lap completion
                print(f"  🎉 LAP {new_lap_count} COMPLETED at step {episode_steps}! Progress: {current_progress:.2f}")
            
            # Update lap count
            lap_count = new_lap_count
            
            # Update position tracking for next step
            prev_x = next_obs.get('poses_x', [0.0])[0]
            prev_y = next_obs.get('poses_y', [0.0])[0]
            
            # Debug info every 1000 steps to monitor progress
            if episode_steps > 0 and episode_steps % 1000 == 0:
                print(f"  📊 Step {episode_steps}: Progress {current_progress:.1%}, Laps: {lap_count}")
            
            # Update tracking variables
            prev_idx = cur_idx
            prev_progress = current_progress
            
            # transitions (FIXED FOR BIAS) - include both current and previous actions + relative heading
            next_state = get_state(next_obs, last_action=action, prev_action=current_action, centerline=centerline)

            buffer.add(state, action, next_state, reward, done)
            
            episode_reward += reward
            state = next_state
            obs = next_obs
            prev_action = current_action  # Shift: prev = current (t-1)
            current_action = action       # Update: current = new action (t)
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
        
        # Update adaptive curriculum (only after exploration warmup)
        if total_steps >= Config.START_TIMESTEPS:
            # Calculate progress fraction for mastery tracking
            # Extract fractional part (0.0-1.0) representing progress within current lap
            progress_fraction = prev_progress - int(prev_progress)
            
            # Mastery score computation (from paper Eq. 3.10):
            # s_t = 1.0 if lap completed, else 0.5 * p_t
            # where p_t is fraction of track completed
            lap_completed_this_episode = (lap_count >= 1)
            if lap_completed_this_episode:
                episode_performance_score = 1.0  # Full credit for lap completion
            else:
                episode_performance_score = 0.5 * progress_fraction  # Partial credit proportional to progress
            
            # Check if completed full 7000 steps without crashing
            completed_full_episode = (episode_steps >= max_steps)
            
            curriculum.update(
                map_name=current_map,
                lap_completed=lap_completed_this_episode,
                progress_fraction=progress_fraction,
                episode_reward=episode_reward,
                completed_full_episode=completed_full_episode,
                episode_performance_score=episode_performance_score  # NEW: Pass performance score
            )
        
        # TensorBoard logging
        writer.add_scalar('Episode/Reward', episode_reward, episode)
        writer.add_scalar('Episode/Average_Reward_10', avg_reward, episode)
        writer.add_scalar('Episode/Steps', episode_steps, episode)
        
        # Step-based logging for fair algorithm comparison
        writer.add_scalar('Training/Reward_vs_Steps', episode_reward, total_steps)
        writer.add_scalar('Training/AvgReward_vs_Steps', avg_reward, total_steps)
        writer.add_scalar('Training/Episode_Length_vs_Steps', episode_steps, total_steps)
        
        if total_steps >= Config.START_TIMESTEPS:
            writer.add_scalar('Training/Map', hash(current_map) % 100, episode)  # Simple map encoding
            writer.add_scalar('Training/Progress', prev_progress, episode)
            writer.add_scalar('Training/Lap_Count', lap_count, episode)  # Log actual lap count
            lap_completed_for_logging = (lap_count >= 1)
            writer.add_scalar('Training/Lap_Completed', 1.0 if lap_completed_for_logging else 0.0, episode)
            writer.add_scalar('Training/Success_Rate_vs_Steps', 1.0 if lap_completed_for_logging else 0.0, total_steps)
            writer.add_scalar('Training/Performance_Score', episode_performance_score, episode)  # NEW: Log performance score
            # Log curriculum metrics
            writer.add_scalar('Curriculum/Mastery_' + current_map, curriculum.mastery_ema[current_map], episode)
            writer.add_scalar('Curriculum/Episodes_' + current_map, curriculum.episode_counts[current_map], episode)
        
        # Update learning curve monitor with episode and episode_reward
        learning_curve.add(episode, episode_reward)
        simple_rewards.add(episode, episode_reward)

        print(f"Episode {episode} finished:")
        if total_steps >= Config.START_TIMESTEPS:
            print(f"  Map: {current_map} (Mastery: {curriculum.mastery_ema[current_map]:.1%})")
            print(f"  Progress: {prev_progress:.3f} ({prev_progress*100:.1f}%)")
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
        if episode % 50 == 0 and episode > 250:
            save_checkpoint(agent, episode, episode_reward, f"./data/models/checkpoint_ep_{episode}.pth")

        # 3. DETERMINISTIC EVALUATION EVERY 25 EPISODES (ALL MAPS)
        if episode % 25 == 0 and episode > 250:
            eval_reward = evaluate_policy(agent, laps_per_item=2)
            best_display = "N/A" if best_eval_reward == -float('inf') else f"{best_eval_reward:.1f}"
            print(f"🎯 Deterministic Eval Reward (All Maps): {eval_reward:.1f} (best: {best_display})")
            
            # Log evaluation metrics to TensorBoard
            writer.add_scalar('Evaluation/Reward', eval_reward, episode)
            writer.add_scalar('Evaluation/Reward_vs_Steps', eval_reward, total_steps)
            writer.add_scalar('Evaluation/Best_Reward', best_eval_reward if best_eval_reward != -float('inf') else 0, episode)
            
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