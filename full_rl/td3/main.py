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
    x = centerline.iloc[idx]['x_m']
    y = centerline.iloc[idx]['y_m']
    # Add Gaussian noise to x, y
    x += np.random.normal(0, 0.2)  # 0.2m stddev, adjust as needed
    y += np.random.normal(0, 0.2)
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next]['x_m']
    y_next = centerline.iloc[idx_next]['y_m']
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

def select_map_for_episode(training_episode):
    """
    Select map based on curriculum phase.
    training_episode: current training episode (starts from 1)
    """
    import random
    
    phase1_end = Config.MAP_CURRICULUM['phase1_episodes']
    phase2_end = Config.MAP_CURRICULUM['phase2_episodes']
    phase3_end = Config.MAP_CURRICULUM['phase3_episodes']
    
    if training_episode <= phase1_end:
        # Phase 1: IMS map only
        return random.choice(Config.MAP_CURRICULUM['phase1_maps'])
    
    elif training_episode <= phase2_end:
        # Phase 2: Austin map only
        return random.choice(Config.MAP_CURRICULUM['phase2_maps'])
    
    elif training_episode <= phase3_end:
        # Phase 3: Rotate across maps every N episodes
        phase3_start = phase2_end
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
    phase2_end = Config.MAP_CURRICULUM['phase2_episodes'] 
    phase3_end = Config.MAP_CURRICULUM['phase3_episodes']
    
    if training_episode <= phase1_end:
        phase = 1
        progress = f"{training_episode}/{phase1_end}"
        phase_description = "IMS only"
    elif training_episode <= phase2_end:
        phase = 2
        progress = f"{training_episode - phase1_end}/{phase2_end - phase1_end}"
        phase_description = "Austin only"
    elif training_episode <= phase3_end:
        phase = 3
        progress = f"{training_episode - phase2_end}/{phase3_end - phase2_end}"
        phase_description = "Multi-map rotation"
    else:
        phase = 4
        progress = f"{training_episode - phase3_end}+"
        phase_description = "Random sampling"
    
    print(f"\n\n  🗺️ Curriculum Phase {phase} ({progress}) - {phase_description} - Map: {current_map}")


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

def compute_reward_minimal(obs, done, centerline, prev_progress=0.0, lap_completed=False, start_idx=0, prev_x=None, prev_y=None, cumulative_distance=0.0):
    """
    MINIMAL reward function for TD3 - let the agent discover racing naturally.
    
    Philosophy:
      - Progress is king - just move forward around the track
      - Light penalties for extreme actions (stability)
      - No complex curvature/speed heuristics
      - Smooth reward surface for stable TD3 gradients
      
    Reward range: [-5.0, 8.0] - clean and bounded
    """
    # --- Extract basic state ---
    car_x = obs.get('poses_x', [0.0])[0]
    car_y = obs.get('poses_y', [0.0])[0]
    vx = obs.get('linear_vels_x', [0.0])[0]
    
    # Calculate cumulative distance traveled
    if prev_x is not None and prev_y is not None:
        distance_traveled = np.sqrt((car_x - prev_x)**2 + (car_y - prev_y)**2)
        cumulative_distance += distance_traveled
    
    # --- Track progress (core signal) ---
    distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
    closest_idx = np.argmin(distances)
    centerline_len = len(centerline)
    
    # Relative progress from random start
    progress_from_start = (closest_idx - start_idx) % centerline_len
    current_progress = progress_from_start / centerline_len
    
    # Handle wraparound
    progress_delta = current_progress - prev_progress
    if progress_delta < -0.5:  # Completed lap
        progress_delta += 1.0
    elif progress_delta > 0.5:  # Going backwards
        progress_delta -= 1.0
    
    # --- Core reward: PROGRESS ---
    progress_reward = progress_delta * 5.0  # Main driving force
    
    # --- Lap completion bonus ---
    lap_bonus = 0.0
    if lap_completed:
        lap_bonus = 8.0  # Large positive reward for completing lap
    
    # --- Obstacle avoidance (safety) ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    n = len(scan)
    mid = n // 2
    front_sector = scan[mid - n//18 : mid + n//18]
    front_clearance = float(np.median(front_sector))
    
    obstacle_penalty = 0.0
    if front_clearance < 1.0:
        obstacle_penalty = 0.5 * (1.0 - front_clearance)  # Gentle wall avoidance
    
    # --- Combine (minimal components) ---
    reward = (
        progress_reward           # Primary: forward motion
        + lap_bonus              # Large reward for lap completion
        - obstacle_penalty       # Safety: avoid walls
    )
    
    # --- Crash penalty ---
    if done and front_clearance < 0.3:
        reward = -5.0  # Clear failure signal
    
    # --- Going backwards penalty ---
    if progress_delta < -0.01:
        reward -= 1.0  # Discourage reverse
    
    # Bound reward for stable gradients
    reward = float(np.clip(reward, -5.0, 8.0))
    
    return reward, current_progress, cumulative_distance, car_x, car_y


def check_lap_completion(car_x, car_y, start_x, start_y, cumulative_distance, current_progress, 
                        min_lap_distance=None, return_threshold=None, min_progress=None):
    """
    IMPROVED lap completion logic that combines distance, position, and track progress.
    Works correctly with random spawn positions by checking multiple criteria.
    
    Args:
        car_x, car_y: Current car position
        start_x, start_y: Original spawn position 
        cumulative_distance: Total distance traveled since spawn
        current_progress: Current progress around track [0, 1]
        min_lap_distance: Minimum distance to travel (None = use config)
        return_threshold: Maximum distance from start position (None = use config)
        min_progress: Minimum track progress required (None = use config)
    
    Returns:
        bool: True if lap completed (multiple criteria satisfied)
    """
    # Use config defaults if not specified
    if min_lap_distance is None:
        min_lap_distance = Config.LAP_COMPLETION['min_lap_distance']
    if return_threshold is None:
        return_threshold = Config.LAP_COMPLETION['return_threshold']  
    if min_progress is None:
        min_progress = Config.LAP_COMPLETION['min_progress']
    
    # Calculate distance from current position to original spawn point
    distance_from_start = np.sqrt((car_x - start_x)**2 + (car_y - start_y)**2)
    
    # Lap completion criteria (ALL must be satisfied):
    # 1. Traveled sufficient distance (prevents circles/shortcuts)
    distance_criterion = cumulative_distance >= min_lap_distance
    
    # 2. Made significant track progress (prevents local circles)
    progress_criterion = current_progress >= min_progress
    
    # 3. Returned reasonably close to starting position
    position_criterion = distance_from_start <= return_threshold
    
    # All criteria must be met for lap completion
    lap_completed = distance_criterion and progress_criterion and position_criterion
    
    return lap_completed

# ----- Sticky exploration settings (REFINED FOR STABILITY) -----
EXPL_STEER_RANGE = 0.6         # Reduced from 0.8 for smoother exploration
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 1.0, Config.MAX_SPEED  # Use updated max speed (8.0)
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
    
    def evaluate_policy(agent, env, centerline, episodes=3):
        """Deterministic evaluation without exploration noise"""
        total_reward = 0
        laps_completed = 0
        
        for _ in range(episodes):
            obs = reset_env_start_centerline(env, centerline)  # Start at beginning for consistent evaluation
            state = get_state(obs)
            episode_reward = 0
            
            # Track starting position for relative progress
            car_x_start = obs.get('poses_x', [0.0])[0]
            car_y_start = obs.get('poses_y', [0.0])[0]
            distances_start = np.sqrt((centerline['x_m'] - car_x_start)**2 + (centerline['y_m'] - car_y_start)**2)
            start_idx = np.argmin(distances_start)
            
            prev_progress_eval = 0.0
            lap_completed_eval = False
            
            # Lap completion tracking for evaluation (NEW SYSTEM)
            prev_x_eval, prev_y_eval = None, None
            cumulative_distance_eval = 0.0
            
            for step in range(3000):  # Enough steps for lap completion
                # NO NOISE - deterministic policy
                action = agent.actor(torch.FloatTensor(state).unsqueeze(0).to(agent.device)).cpu().data.numpy().flatten()
                action = np.clip(action, [-0.8, 0.8], [1.0, Config.MAX_SPEED])
                
                control_inputs = np.array([[action[0], action[1]]])
                next_obs, _, done, truncated, _ = env.step(control_inputs)
                next_state = get_state(next_obs, last_action=action)

                # Use minimal reward function
                reward, current_progress_eval, cumulative_distance_eval, car_x_eval, car_y_eval = compute_reward_minimal(
                    next_obs, done or truncated, centerline, prev_progress_eval, lap_completed_eval, 
                    start_idx, prev_x_eval, prev_y_eval, cumulative_distance_eval
                )
                
                # Check for lap completion (IMPROVED: position + distance + progress based)
                if not lap_completed_eval:
                    lap_completed_eval = check_lap_completion(car_x_eval, car_y_eval, car_x_start, car_y_start, 
                                                            cumulative_distance_eval, current_progress_eval)
                    if lap_completed_eval:
                        laps_completed += 1
                
                # Update tracking variables
                prev_progress_eval = current_progress_eval
                prev_x_eval, prev_y_eval = car_x_eval, car_y_eval
                episode_reward += reward
                
                if done or truncated or lap_completed_eval:
                    break
                    
                obs = next_obs
                state = next_state
                
            total_reward += episode_reward
        
        avg_reward = total_reward / episodes
        print(f"  📊 Evaluation: {laps_completed}/{episodes} laps completed")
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
            new_map = select_map_for_episode(training_episode)
            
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
            centerline = load_centerline_for_map(Config.MAP_NAME)

        # Reset using random centerline position for better learning diversity
        obs = reset_env_random_centerline(current_env, centerline)
        
        # Track starting position for relative progress calculation
        car_x_start = obs.get('poses_x', [0.0])[0]
        car_y_start = obs.get('poses_y', [0.0])[0]
        distances_start = np.sqrt((centerline['x_m'] - car_x_start)**2 + (centerline['y_m'] - car_y_start)**2)
        start_idx = np.argmin(distances_start)  # Remember where we started

        state = get_state(obs)  # No last action at start
        done = False
        last_action = None  # Track last action for state normalization
        
        # Progress tracking variables
        prev_progress = 0.0  # Start at beginning of track
        lap_completed = False
        
        # Lap completion tracking variables (NEW SYSTEM)
        prev_x, prev_y = None, None  # Previous position for distance calculation
        cumulative_distance = 0.0  # Total distance traveled since spawn
        
        print(f"Episode {episode}")
        # Per-episode exploration/policy smoothing state
        expl_prev_action = None
        expl_counters = None
        policy_prev_action = None
        safety_msg_count = 0  # Reset safety message counter per episode
        exploration_just_ended = False  # Track if exploration just ended this episode
        
        # training loop - end when lap completed or crashed
        max_steps = 2000 if total_steps < Config.START_TIMESTEPS else 5000  # More steps for lap completion
        while not done and episode_steps < max_steps and not lap_completed: 
            
            # Check if exploration just ended and reset car to random position for diverse learning
            if total_steps >= Config.START_TIMESTEPS and not exploration_just_ended:
                print(f"  🔄 Resetting car to random position for diverse learning...")
                
                obs = reset_env_random_centerline(current_env, centerline)
                
                # Track new starting position for relative progress calculation
                car_x_start = obs.get('poses_x', [0.0])[0]
                car_y_start = obs.get('poses_y', [0.0])[0]
                distances_start = np.sqrt((centerline['x_m'] - car_x_start)**2 + (centerline['y_m'] - car_y_start)**2)
                start_idx = np.argmin(distances_start)

                # Reset and get new state without last action
                state = get_state(obs)
                last_action = None
                prev_progress = 0.0  # Reset progress tracking (now relative to new start)
                lap_completed = False
                
                # Reset lap completion tracking variables (NEW SYSTEM)
                prev_x, prev_y = None, None  # Reset previous position
                cumulative_distance = 0.0  # Reset distance counter
                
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

            # Use minimal reward function
            reward, current_progress, cumulative_distance, car_x, car_y = compute_reward_minimal(
                next_obs, done, centerline, prev_progress, lap_completed, 
                start_idx, prev_x, prev_y, cumulative_distance
            )
            
            # Check for lap completion (IMPROVED: position + distance + progress based)
            if not lap_completed:
                lap_completed = check_lap_completion(car_x, car_y, car_x_start, car_y_start, 
                                                   cumulative_distance, current_progress)
                if lap_completed:
                    print(f"  🏁 LAP COMPLETED at step {episode_steps}! Distance: {cumulative_distance:.1f}m, Progress: {current_progress:.1%}")
                
                # Debug info every 1000 steps to monitor progress
                if episode_steps > 0 and episode_steps % 1000 == 0:
                    distance_from_start = np.sqrt((car_x - car_x_start)**2 + (car_y - car_y_start)**2)
                    print(f"  📊 Step {episode_steps}: Progress {current_progress:.1%}, Distance {cumulative_distance:.0f}m, From start {distance_from_start:.1f}m")
            
            # Update tracking variables
            prev_progress = current_progress
            prev_x, prev_y = car_x, car_y  # Update position for next iteration
            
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
            writer.add_scalar('Training/Progress', prev_progress, episode)
            writer.add_scalar('Training/Lap_Completed', 1.0 if lap_completed else 0.0, episode)
        
        # Update learning curve monitor with episode and episode_reward
        learning_curve.add(episode, episode_reward)
        simple_rewards.add(episode, episode_reward)

        print(f"Episode {episode} finished:")
        if total_steps >= Config.START_TIMESTEPS:
            print(f"  Training Episode: {training_episode} | Map: {current_map}")
            if lap_completed:
                print(f"  🏁 LAP COMPLETED! Progress: {prev_progress:.3f}")
            else:
                print(f"  ❌ Lap not completed. Progress: {prev_progress:.3f} ({prev_progress*100:.1f}%)")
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