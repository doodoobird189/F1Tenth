import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import torch
import time
import os

from td3 import TD3
from buffer import ReplayBuffer
from config import Config
import pandas as pd
import random
# For learning curve monitoring
import matplotlib.pyplot as plt
import threading

# --- Learning Curve Monitor ---
class LearningCurveMonitor:
    """Monitors and plots the learning curve (reward vs episode) during training."""
    def __init__(self, plot_interval=10, save_interval=100, save_path="./plots/learning_curve3.png"):
        self.episode_rewards = []
        self.episodes = []
        self.plot_interval = plot_interval
        self.save_interval = save_interval
        self.save_path = save_path
        self._lock = threading.Lock()
        self._fig = None
        self._ax = None

    def add(self, episode, reward):
        with self._lock:
            self.episodes.append(episode)
            self.episode_rewards.append(reward)
            if episode % self.plot_interval == 0:
                self.plot()
            if episode % self.save_interval == 0:
                self.save()

    def plot(self):
        if self._fig is None or self._ax is None:
            self._fig, self._ax = plt.subplots()
        self._ax.clear()
        self._ax.plot(self.episodes, self.episode_rewards, label="Episode Reward")
        self._ax.set_xlabel("Episode")
        self._ax.set_ylabel("Reward")
        self._ax.set_title("TD3 Learning Curve")
        self._ax.grid(True, alpha=0.3)
        self._ax.legend()
        plt.pause(0.001)

    def save(self):
        if self._fig is None:
            self.plot()
        self._fig.savefig(self.save_path, dpi=150, bbox_inches="tight")

    def close(self):
        if self._fig is not None:
            plt.close(self._fig)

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
    import numpy as np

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
    progress = np.clip(vx, 0.0, 5.0)

    # --- Weights ---
    w_progress = 2.8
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


# ----- Sticky exploration settings (FIXED FOR BIAS) -----
EXPL_STEER_RANGE = 0.8         # Reduced from 1.0 to prevent saturation learning
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 1.0, 6.0  # 🔧 FIX: Racing speed range (1.0-4.0 m/s)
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

class BiasMonitor:
    """Monitor bias development during training."""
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
        
        print(f"\n📊 Bias Monitor: Steering={steering_bias:.3f}, Speed={speed_bias:.3f}")
        if abs(steering_bias) > 0.1:
            print(f"   ⚠️  Steering bias detected!")
        if speed_bias < 2.0 or speed_bias > 3.5:  # Good range is 2.0-3.5 m/s
            print(f"   ⚠️  Speed bias detected!")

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
    max_action = 1.0
    
    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    
    # Initialize agent and buffer
    agent = TD3(state_dim, action_dim, max_action)
    buffer = ReplayBuffer(state_dim, action_dim, Config.BUFFER_SIZE)
    
    # 🔧 FIX: Add bias monitoring
    bias_monitor = BiasMonitor(check_interval=1000)
    # Learning curve monitor
    learning_curve = LearningCurveMonitor(plot_interval=10, save_interval=100)
    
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
                # TD3 policy with minimal processing to avoid saturation cascade
                #base = agent.select_action(state)
                #noise = np.random.normal(0, 0.005, size=base.shape)  # Minimal noise
                #action = base + noise

                base = agent.select_action(state, total_steps)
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
                    print(f"    Raw actor output: steer={base[0]:.2f}, speed={base[1]:.2f}")
            
            # Execute action (reshape to 2D for environment)
            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            
            # Compute reward
            reward = compute_reward(obs, next_obs, action, done)

            # transitions (FIXED FOR BIAS)
            next_state = get_state(next_obs, last_action=action)  # Use current action as last_action for next state
            # 🔧 FIX: Use data augmentation instead of direct buffer.add
            add_augmented_experience(buffer, state, action, next_state, reward, float(done))
            
            # 🔧 FIX: Monitor for bias development
            bias_monitor.add_action(action)

            episode_reward += reward
            state = next_state
            obs = next_obs
            last_action = action  # Update last action for next iteration
            episode_steps += 1
            total_steps += 1
            
            # Train agent if we have enough samples
            if total_steps >= Config.START_TIMESTEPS:
                agent.train(buffer)
            
            # Render
            #env.render()
            #time.sleep(0.01)
        
        # Episode finished
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-10:])  # Last 10 episodes average
        # Update learning curve monitor
        learning_curve.add(episode, episode_reward)
        
        # Check for policy saturation (consistently maxed out actions)
        if total_steps >= Config.START_TIMESTEPS and episode_steps < 200 and episode_reward < 100:
            print(f"  WARNING: Possible policy saturation detected (short episode, low reward)")
        
        print(f"Episode {episode} finished:")
        print(f"  Reward: {episode_reward:.1f}")
        print(f"  Avg (last 10): {avg_reward:.1f}")
        print(f"  Steps: {episode_steps}")
        print(f"  Total steps: {total_steps}")
        
        if total_steps < Config.START_TIMESTEPS:
            progress = total_steps / Config.START_TIMESTEPS * 100
            print(f"  Exploration: {progress:.1f}% complete")
        else:
            print(f"  Training with TD3 policy")
        
        # Save model every 50 episodes
        if episode % 50 == 0:
            os.makedirs("./models", exist_ok=True)
            agent.save(f"./models/td3_episode_{episode}")
            print(f"  Model saved!")
    
    # Training finished
    print(f"\nTraining completed after {total_steps} steps!")
    agent.save("./models/td3_final")
    learning_curve.save()
    learning_curve.close()
    env.close()

if __name__ == "__main__":
    main()
