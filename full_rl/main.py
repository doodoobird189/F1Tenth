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

def create_env():
    """Create F1TENTH environment"""
    map_path = os.path.join(os.path.dirname(__file__), 'f1tenth_gym/gym/f110_gym/envs/maps/Austin/Austin_map')
    
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4
    )
    return env

def get_state(obs):
    """Extract scan data from observation"""
    return np.array(obs['scans'][0]).astype(np.float32)

def compute_reward(prev_obs, obs, action, done, dt=0.01):
    """
    Reward components:
      + Forward progress (approx) via forward velocity
      + LiDAR clearance (encourage free space ahead)
      - Steering magnitude (smooth control)
      - Yaw rate (stability)
      - Collision / termination penalty
    """
    # Safe extraction with fallbacks
    def g(d, k, default=0.0):
        return d.get(k, [default])[0] if isinstance(d.get(k, [default]), (list, tuple, np.ndarray)) else d.get(k, default)

    # Velocity & heading
    vx = g(obs, 'linear_vels_x', 0.0)
    yaw_rate = g(obs, 'ang_vels_z', 0.0)

    # Steering (before inversion logic you applied)
    steering = float(action[0])
    speed_cmd = float(action[1])

    # LiDAR
    scan = obs['scans'][0]
    scan = np.array(scan, dtype=np.float32)
    max_range = 30.0  # typical F1TENTH max range (adjust if different)

    # Forward sector (narrow cone)
    n = len(scan)
    sector_width = int(0.1 * n)  # 10% of beams centered front
    mid = n // 2
    front_sector = scan[mid - sector_width//2 : mid + sector_width//2]
    front_min = float(np.min(front_sector))
    front_mean = float(np.mean(front_sector))

    # Clearance term (0..1)
    clearance = np.clip(front_mean / max_range, 0.0, 1.0)

    # Progress proxy: forward velocity (clip to avoid spikes)
    progress = np.clip(vx, 0.0, 5.0)  # adjust expected top speed

    # Smoothness penalties
    steering_pen = abs(steering)
    yaw_pen = abs(yaw_rate)

    # Near-crash soft penalty if very close
    near_crash = 1.0 if front_min < 0.5 else 0.0
    
    # Penalty for not moving (encourage minimum speed)
    min_speed_penalty = 0.0
    if speed_cmd < 0.1:  # If commanded speed is too low
        min_speed_penalty = 2.0  # Strong penalty for sitting still
    
    # Penalty for extreme steering (encourage smoother driving)
    extreme_steer_penalty = 0.0
    if abs(steering) > 0.8:
        extreme_steer_penalty = 1.0

    # Weights (tune)
    w_progress   = 1.5
    w_clearance  = 0.6
    w_speed_cmd  = 0.5   # Increased to encourage more speed
    w_steer_pen  = 0.15
    w_yaw_pen    = 0.05
    w_near_crash = 0.5
    w_min_speed_pen = 1.0  # New: penalty for sitting still
    w_extreme_steer_pen = 0.5  # New: penalty for extreme steering
    collision_penalty = 100.0

    reward = 0.0
    if done:
        reward -= collision_penalty
    else:
        # Gate speed reward by clearance so it learns to go fast only when safe
        safe_speed_term = w_speed_cmd * speed_cmd * clearance
        reward += (
            w_progress * progress +
            w_clearance * clearance +
            safe_speed_term -
            w_steer_pen * steering_pen -
            w_yaw_pen * yaw_pen -
            w_near_crash * near_crash -
            w_min_speed_pen * min_speed_penalty -
            w_extreme_steer_pen * extreme_steer_penalty
        )

    return reward

# ----- Sticky exploration settings -----
EXPL_STEER_RANGE = 1.0         # Use FULL steering range for exploration [-1.0, 1.0]
EXPL_SPEED_MIN, EXPL_SPEED_MAX = 0.15, 0.6  # Increased speed range for more aggressive exploration
EXPL_HOLD_STEER_STEPS = 12      # keep same steering for N steps
EXPL_HOLD_SPEED_STEPS = 6       # keep same speed for M steps
EXPL_SMOOTH_ALPHA = 0.8         # 0..1, higher = smoother/noiseless

def sticky_exploration(prev_action, counters):
    """Piecewise-constant exploration with light smoothing."""
    if counters is None:
        counters = {'steer': 0, 'speed': 0}
    if prev_action is None:
        prev_action = np.array([0.0, 0.3], dtype=np.float32)  # Updated default speed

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
    action[0] = np.clip(action[0], -1.0, 1.0)
    action[1] = np.clip(action[1],  0.0, 1.0)

    return action, counters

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
    
    # Training variables
    total_steps = 0
    episode = 0
    episode_rewards = []
    
    while total_steps < Config.MAX_STEPS:
        episode += 1
        episode_reward = 0
        episode_steps = 0
        
        # Reset environment with proper initial bearing aligned to track
        # Car will start facing along the centerline direction
        obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
        state = get_state(obs)
        done = False
        
        print(f"\nEpisode {episode}")
        # Per-episode exploration/policy smoothing state
        expl_prev_action = None
        expl_counters = None
        policy_prev_action = None
        safety_msg_count = 0  # Reset safety message counter per episode
        exploration_just_ended = False  # Track if exploration just ended this episode
        
        # training loop
        while not done and episode_steps < 2000:  # Max 2000 steps per episode
            
            # Check if exploration just ended and reset car to starting position
            if total_steps >= Config.START_TIMESTEPS and not exploration_just_ended:
                print(f"  🔄 Exploration ended! Resetting car to starting position...")
                obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
                state = get_state(obs)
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
                # TD3 policy with light smoothing and small noise
                base = agent.select_action(state)
                noise = np.random.normal(0, 0.02, size=base.shape)  # Reduced noise
                # Actor already outputs correct ranges: steering [-1,1], speed [0,1]
                # Just apply noise and clip to ensure bounds are respected
                action = base + noise
                action[0] = np.clip(action[0], -1.0, 1.0)  # steering bounds
                action[1] = np.clip(action[1], 0.0, 1.0)   # speed bounds
                
                # Add safety constraints to prevent extreme behaviors
                if abs(action[0]) > 0.8 and action[1] > 0.7:  # High steer + high speed = dangerous
                    action[1] = min(action[1], 0.5)  # Limit speed when steering hard
                    # Limit safety logging to avoid spam
                    if safety_msg_count < 5 and episode_steps % 500 == 0:  # Much less frequent
                        print(f"    Safety: Limited speed due to high steering")
                        safety_msg_count += 1
                
                if policy_prev_action is not None:
                    action = 0.7 * policy_prev_action + 0.3 * action  # low-pass filter
                policy_prev_action = action
                if episode_steps % 100 == 0:
                    print(f"  Step {episode_steps}: Policy steer={action[0]:.2f}, speed={action[1]:.2f}")
                    # Debug: show raw actor output vs final action
                    print(f"    Raw actor output: steer={base[0]:.2f}, speed={base[1]:.2f}")
            
            # Fix steering inversion (F1TENTH has inverted steering)
            corrected_action = action.copy()
            corrected_action[0] = -action[0]  # Invert steering
            
            # Execute action (reshape to 2D for environment)
            action_2d = corrected_action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            
            # Compute reward
            reward = compute_reward(obs, next_obs, action, done)

            # transitions
            next_state = get_state(next_obs)
            buffer.add(state, action, next_state, reward, float(done))

            # bookkeeping
            episode_reward += reward
            state = next_state
            obs = next_obs
            episode_steps += 1
            total_steps += 1
            
            # Train agent if we have enough samples
            if total_steps >= Config.START_TIMESTEPS:
                agent.train(buffer)
            
            # Render
            env.render()
            time.sleep(0.01)
        
        # Episode finished
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-10:])  # Last 10 episodes average
        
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
    env.close()

if __name__ == "__main__":
    main()
