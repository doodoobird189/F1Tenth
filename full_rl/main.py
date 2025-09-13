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

from learning_curve import LearningCurveMonitor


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
    vx = obs.get('linear_vels_x', [0.0])[0] / 6.0  # Normalize by max speed (6 m/s)
    vy = obs.get('linear_vels_y', [0.0])[0] / 3.0  # Normalize by expected max lateral speed
    yaw_rate = obs.get('ang_vels_z', [0.0])[0] / 4.0  # Normalize by actual max yaw rate (4.0 rad/s)
    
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
    progress = np.clip(vx, 0.0, 6.0)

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

def compute_reward_smooth(prev_obs, obs, action, done, max_speed=6.0, dt=0.01):
    """
    Reward for steering + speed task.
    Components:
      - forward progress
      - clearance from obstacles
      - steering magnitude penalty
      - steering smoothness penalty
      - crash penalty scaled by speed
    """

    # --- Extract forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = vx / max_speed  # normalized but not clipped, allows >1 if overspeed

    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    front_min = np.min(scan)

    # --- Steering penalties ---
    steering = action[0]
    steering_pen = abs(steering) / 0.8  # normalized [0,1]

    # --- Smoothness penalty ---
    if prev_obs is not None and 'prev_steering' in prev_obs:
        delta_steer = steering - prev_obs['prev_steering']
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

    # --- Store steering for smoothness calc ---
    obs['prev_steering'] = steering

    return reward

def compute_reward_tuned(prev_obs, obs, action, done, max_speed=6.0, dt=0.01):
    """
    Tuned reward for TD3 steering + speed task.
    Components:
      - forward progress (speed)
      - clearance from obstacles
      - steering magnitude penalty
      - steering smoothness penalty
      - crash penalty scaled by speed
    """

    # --- Forward velocity ---
    vx = obs.get('linear_vels_x', [0.0])[0]
    vx_norm = np.clip(vx / max_speed, 0.0, 1.0)  # normalized [0,1]

    # --- LiDAR scan ---
    scan = np.array(obs.get('scans', [0.0])[0], dtype=np.float32)
    front_min = np.min(scan)
    front_mean = np.mean(scan)

    # Clearance reward (weighted mix of min + mean distance)
    clearance_reward = 0.4 * np.tanh(0.5 * front_min + 0.5 * front_mean)

    # --- Steering penalties ---
    steering = float(action[0])
    steering_pen = 0.2 * (abs(steering) / 0.8)  # normalized [0,1]

    # --- Steering smoothness penalty ---
    if prev_obs is not None and 'prev_steering' in prev_obs:
        delta_steer = steering - prev_obs['prev_steering']
        smooth_penalty = 0.05 * (abs(delta_steer) / 0.8)
    else:
        smooth_penalty = 0.0

    # --- Progress reward ---
    progress_reward = 0.5 * vx_norm  # slightly higher weight than clearance

    # --- Crash penalty scaled by speed ---
    crash_penalty = 0.0
    if done and front_min < 0.5:
        crash_penalty = 0.5 + 0.5 * vx_norm  # scaled by speed

    # --- Combine ---
    reward = progress_reward + clearance_reward - steering_pen - smooth_penalty - crash_penalty

    # --- Store current steering for next step ---
    obs['prev_steering'] = steering

    return reward


# ----- Sticky exploration settings (FIXED FOR BIAS) -----
EXPL_STEER_RANGE = 0.8         # Reduced from 1.0 to prevent saturation learning
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 1.0, 6.0  # 🔧 FIX: Racing speed range (1.0-6.0 m/s)
EXPL_HOLD_STEER_STEPS = 12      # keep same steering for N steps
EXPL_HOLD_SPEED_STEPS = 6       # keep same speed for M steps
EXPL_SMOOTH_ALPHA = 0.8         # 0..1, higher = smoother/noiseless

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
    action[1] = np.clip(action[1],  1.0, 6.0)   # Speed: [1.0, 6.0] m/s

    return action, counters

def mirror_lidar_state(state):
    """Mirror LiDAR state and dynamics for data augmentation (left-right flip)."""
    # Assume state = [LiDAR (1080), vx, vy, yaw_rate, steering_angle]
    lidar = np.flip(state[:-4]).copy()
    vx = state[-4]
    vy = -state[-3]  # flip sign
    yaw_rate = -state[-2]  # flip sign
    steering_angle = -state[-1]  # flip sign
    return np.concatenate([lidar, [vx, vy, yaw_rate, steering_angle]]).astype(state.dtype)

def mirror_action(action):
    """Mirror action for data augmentation (flip steering, keep speed)."""
    mirrored = action.copy()
    mirrored[0] = -action[0]  # Flip steering: left <-> right
    return mirrored

def add_augmented_experience(buffer, state, action, next_state, reward, done, prob=0.5):
    """Add original and optionally mirrored experience for balanced training."""
    # Always add original experience
    buffer.add(state, action, next_state, reward, done)
    
    # Add mirrored experience with specified probability
    if np.random.random() < prob:
        mirrored_state = mirror_lidar_state(state)
        mirrored_action = mirror_action(action)
        mirrored_next_state = mirror_lidar_state(next_state)
        buffer.add(mirrored_state, mirrored_action, mirrored_next_state, reward, done)

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Austin track initial bearing (car direction aligned with centerline)
    # Calculated from first centerline points: -0.652 radians (-37.4 degrees)
    INITIAL_BEARING = -0.652
    
    # Create environment
    env = create_env()
    
    # Get dimensions with proper initial pose
    obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
    state_dim = len(get_state(obs))
    action_dim = 2  # [steering, speed]
    max_action = 0.8
    
    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    
    # Initialize agent with prioritized replay
    agent = TD3(state_dim, action_dim, max_action, training_device=device, use_prioritized=True)
    
    # Initialize the replay buffer after agent creation
    agent.init_replay_buffer(state_dim, action_dim)
    
    # For backward compatibility, keep buffer reference
    buffer = agent.replay_buffer

    learning_curve = LearningCurveMonitor(plot_interval=10, save_interval=25)
    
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
    
    def evaluate_policy(agent, env, episodes=3):
        """Deterministic evaluation without exploration noise"""
        total_reward = 0
        for _ in range(episodes):
            obs = reset_env_random_centerline(env, centerline)
            state = get_state(obs)
            episode_reward = 0
            
            for step in range(1000):  # Max steps per episode
                # NO NOISE - deterministic policy
                action = agent.actor(torch.FloatTensor(state).unsqueeze(0).to(agent.device)).cpu().data.numpy().flatten()
                action = np.clip(action, [-0.8, 1.0], [0.8, 6.0])
                
                control_inputs = np.array([[action[0], action[1]]])
                next_obs, _, done, truncated, _ = env.step(control_inputs)
                next_state = get_state(next_obs, last_action=action)
                
                reward = compute_reward_smooth(obs, next_obs, action, done or truncated)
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
    episode_rewards = []
    
    while total_steps < Config.MAX_STEPS:

        # exploration
        episode += 1
        episode_reward = 0
        episode_steps = 0
        
        # Load centerline once per episode
        centerline_path = os.path.join(
            os.path.dirname(__file__),
            f'f1tenth_gym/gym/f110_gym/envs/maps/{Config.MAP_NAME}/{Config.MAP_NAME}_centerline.csv'
        )
        centerline = pd.read_csv(centerline_path, header=0, sep=',')

        obs = reset_env_random_centerline(env, centerline)

        state = get_state(obs)  # No last action at start
        done = False
        last_action = None  # Track last action for state normalization
        
        print(f"\nEpisode {episode}")
        # Per-episode exploration/policy smoothing state
        expl_prev_action = None
        expl_counters = None
        policy_prev_action = None
        safety_msg_count = 0  # Reset safety message counter per episode
        exploration_just_ended = False  # Track if exploration just ended this episode
        
        # training loop
        while not done and episode_steps < 20000:  # Max 2000 steps per episode
            
            # Check if exploration just ended and reset car to starting position
            if total_steps >= Config.START_TIMESTEPS and not exploration_just_ended:
                print(f"  🔄 Resetting car to starting position...")
                # obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
                

                if total_steps < Config.PHASE1_STEPS:
                    obs = reset_env_random_centerline(env, centerline)
                else:
                    obs = reset_env_start_centerline(env, centerline)

                # Reset and get new state without last action
                state = get_state(obs)
                last_action = None
                exploration_just_ended = True
                episode_steps = 0  # Reset episode step counter
                print(f"  ✅ Car reset to starting position for TD3 policy training")
            
            # Choose action
            if total_steps < Config.START_TIMESTEPS:
                # Sticky, piecewise-constant exploration (holds steer/speed for several steps)
                action, expl_counters = sticky_exploration(expl_prev_action, expl_counters)
                expl_prev_action = action
                if episode_steps % 50 == 0:
                    print(f"  Step {episode_steps}: Exploration (sticky) steer={action[0]:.2f}, speed={action[1]:.2f}")
            else:
                # TD3 policy with exploration noise
                base = agent.select_action(state, noise_scale=exploration_noise)
                action = base
                
                # SIMPLIFIED: Single clipping to match actor output range
                action[0] = np.clip(action[0], -0.8, 0.8)   # Matches actor scaling
                action[1] = np.clip(action[1], 1.0, 6.0)   # Speed bounds
                
                # Light smoothing only
                if policy_prev_action is not None:
                    action = 0.8 * policy_prev_action + 0.2 * action  # Lighter smoothing
                policy_prev_action = action
                
                if episode_steps % 100 == 0:
                    print(f"  Step {episode_steps}: Policy steer={action[0]:.2f}, speed={action[1]:.2f}")
                    #print(f"    Raw actor output: steer={base[0]:.2f}, speed={base[1]:.2f}")
            
            # Execute action (reshape to 2D for environment)
            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            
            # Compute reward
            reward = compute_reward_tuned(obs, next_obs, action, done)

            # transitions (FIXED FOR BIAS)
            next_state = get_state(next_obs, last_action=action)  # Use current action as last_action for next state
            # 🔧 FIX: Use data augmentation instead of direct buffer.add
            add_augmented_experience(buffer, state, action, next_state, reward, float(done))
            

            episode_reward += reward
            state = next_state
            obs = next_obs
            last_action = action  # Update last action for next iteration
            episode_steps += 1
            total_steps += 1
            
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

        print(f"Episode {episode} finished:")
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
            save_checkpoint(agent, episode, episode_reward, "./models/best_checkpoint.pth")
        
        # 2. REGULAR CHECKPOINTS
        if episode % 25 == 0 and episode > 100:
            save_checkpoint(agent, episode, episode_reward, f"./models/checkpoint_ep_{episode}.pth")
        
        # 3. DETERMINISTIC EVALUATION EVERY 50 EPISODES
        if episode % 50 == 0 and episode > 200:
            eval_reward = evaluate_policy(agent, env)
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
        
        # 4. ADAPTIVE NOISE DECAY
        if total_steps > Config.START_TIMESTEPS:
            # Decay noise as agent gets better
            if episode % 100 == 0 and avg_reward > 1000:
                exploration_noise *= 0.95
                exploration_noise = max(exploration_noise, 0.05)  # Min noise
                print(f"🔧 Exploration noise reduced to: {exploration_noise:.3f}")
        
        # 5. CRITIC LOSS MONITORING 
        if hasattr(agent, 'last_critic_loss'):
            critic_loss_history.append(agent.last_critic_loss)
            if len(critic_loss_history) > 100:
                critic_loss_history.pop(0)
            
            # Check for critic instability
            recent_loss = np.mean(critic_loss_history[-20:]) if len(critic_loss_history) >= 20 else 0
            if recent_loss > 2.0 and len(critic_loss_history) >= 20:
                print(f"⚠️ High critic loss detected: {recent_loss:.3f} - reducing learning rates")
                # Temporarily reduce learning rates
                for param_group in agent.critic_optimizer.param_groups:
                    param_group['lr'] *= 0.8

    # Training finished
    print(f"\nTraining completed after {total_steps} steps!")
    agent.save("./models/td3_final")
    learning_curve.save()
    learning_curve.close()
    env.close()

if __name__ == "__main__":
    main()
