"""
Hybrid RL Speed + Pure Pursuit Steering (No Rendering)
Training version without GUI for headless training
"""
import time
import numpy as np
import pandas as pd
import torch
from numba import njit

# Import your RL components
from td3 import TD3
from buffer import ReplayBuffer
from config import Config

# Import the pure pursuit functions from main.py
from main import (
    nearest_point_on_trajectory, 
    first_point_on_trajectory_intersecting_circle,
    get_actuation,
    CenterlinePurePursuitPlanner
)

import gymnasium as gym

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class RLSpeedPurePursuitPlanner:
    """
    Hybrid planner: RL controls speed, Pure Pursuit controls steering
    """
    def __init__(self, centerline_path, wheelbase, state_dim=10, max_speed=8.0):
        self.wheelbase = wheelbase
        self.max_speed = max_speed
        self.max_reacquire = 20.0
        self.load_centerline(centerline_path)
        
        # RL components for speed control
        self.state_dim = state_dim
        self.action_dim = 1  # Only speed
        self.max_action = max_speed
        
        # Initialize TD3 agent
        self.agent = TD3(state_dim, self.action_dim, self.max_action)
        self.replay_buffer = ReplayBuffer(state_dim, self.action_dim, Config.BUFFER_SIZE)
        
        # Training variables
        self.total_timesteps = 0
        self.episode_timesteps = 0
        self.episode_reward = 0
        self.episode_num = 0
        
    def load_centerline(self, centerline_path):
        """Load centerline waypoints from CSV"""
        data = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
        self.waypoints = data[:, 0:2]  # Extract only x, y columns
        print(f"✓ Loaded {len(self.waypoints)} centerline waypoints")
        
    def _get_current_waypoint(self, lookahead_distance, position):
        """Gets the current waypoint to follow from centerline"""
        try:
            nearest_point, nearest_dist, t, i = nearest_point_on_trajectory(position, self.waypoints)
        except Exception as e:
            print(f"Error in nearest_point_on_trajectory: {e}")
            return None
        
        if nearest_dist < lookahead_distance:
            lookahead_point, i2, t2 = first_point_on_trajectory_intersecting_circle(
                position, lookahead_distance, self.waypoints, i+t, wrap=True)
            if i2 is None:
                return None
            return lookahead_point
        elif nearest_dist < self.max_reacquire:
            return self.waypoints[i, :]
        else:
            return None
    
    def get_state(self, obs, lookahead_point, previous_speed=0.0):
        """
        Create state vector for RL agent
        Features: position, velocity, track info, etc.
        """
        pose_x = obs['poses_x'][0]
        pose_y = obs['poses_y'][0] 
        pose_theta = obs['poses_theta'][0]
        
        # Linear velocities
        linear_vel_x = obs['linear_vels_x'][0]
        linear_vel_y = obs['linear_vels_y'][0]
        
        # Angular velocity  
        angular_vel_z = obs['ang_vels_z'][0]  # Fixed key name
        
        # Distance to lookahead point
        if lookahead_point is not None:
            lookahead_distance = np.linalg.norm([pose_x - lookahead_point[0], pose_y - lookahead_point[1]])
            lookahead_angle = np.arctan2(lookahead_point[1] - pose_y, lookahead_point[0] - pose_x) - pose_theta
        else:
            lookahead_distance = 0.0
            lookahead_angle = 0.0
        
        # Current speed
        current_speed = np.sqrt(linear_vel_x**2 + linear_vel_y**2)
        
        state = np.array([
            pose_x, pose_y, pose_theta,
            linear_vel_x, linear_vel_y, angular_vel_z,
            lookahead_distance, lookahead_angle,
            current_speed, previous_speed
        ])
        
        return state
    
    def get_reward(self, obs, action, previous_obs=None, collision=False, lap_complete=False):
        """
        Reward function for speed control
        """
        if collision:
            return -100.0
        
        if lap_complete:
            return 100.0
        
        # Current speed
        current_speed = np.sqrt(obs['linear_vels_x'][0]**2 + obs['linear_vels_y'][0]**2)
        
        # Speed reward - encourage higher speeds but penalize extreme speeds
        speed_reward = current_speed * 1.0  # Reduced from 2.0 to normalize rewards
        if current_speed > self.max_speed * 0.9:
            speed_reward -= (current_speed - self.max_speed * 0.9) * 5.0  # Reduced penalty
        
        # Progress reward (small baseline for surviving)
        progress_reward = 0.1
        
        # Smoothness penalty (encourage smooth speed changes)
        if previous_obs is not None:
            prev_speed = np.sqrt(previous_obs['linear_vels_x'][0]**2 + previous_obs['linear_vels_y'][0]**2)
            speed_change = abs(current_speed - prev_speed)
            smoothness_penalty = -speed_change * 2.0  # Reduced from 5.0
        else:
            smoothness_penalty = 0.0
        
        total_reward = speed_reward + progress_reward + smoothness_penalty
        return total_reward
    
    def plan(self, obs, lookahead_distance, training=True, previous_obs=None, previous_speed=0.0):
        """
        Plan steering (pure pursuit) and speed (RL)
        """
        pose_x = obs['poses_x'][0]
        pose_y = obs['poses_y'][0] 
        pose_theta = obs['poses_theta'][0]
        
        position = np.array([pose_x, pose_y])
        lookahead_point = self._get_current_waypoint(lookahead_distance, position)
        
        if lookahead_point is None:
            return 2.0, 0.0, None  # Emergency fallback
        
        # Get steering from pure pursuit (with default speed for calculation)
        _, steering_angle = get_actuation(
            pose_theta, lookahead_point, position, lookahead_distance, 
            self.wheelbase, default_speed=5.0)
        
        # Get speed from RL agent
        state = self.get_state(obs, lookahead_point, previous_speed)
        
        if training and self.total_timesteps < Config.START_TIMESTEPS:
            # Random exploration at the beginning
            speed = np.random.uniform(0, self.max_speed)
        else:
            # Use RL policy
            speed = self.agent.select_action(state)[0]
            
            if training:
                # Add exploration noise during training
                noise = np.random.normal(0, self.max_action * 0.1)
                speed = np.clip(speed + noise, 0, self.max_action)
        
        return speed, steering_angle, state

def main():
    """
    Main training loop for RL speed control with Pure Pursuit steering (No Rendering)
    """
    # Configuration
    centerline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_centerline.csv"
    raceline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_raceline.csv"
    wheelbase = 0.33
    lookahead_distance = 1.0
    state_dim = 10
    max_speed = 8.0
    
    # Create planner
    planner = RLSpeedPurePursuitPlanner(centerline_csv, wheelbase, state_dim, max_speed)
    
    # Load starting pose
    column_names = ['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2']
    df = pd.read_csv(raceline_csv, delimiter=';', comment='#', names=column_names)
    starting_data = df.iloc[0]
    start_x = starting_data['x_m']
    start_y = starting_data['y_m'] 
    start_theta = starting_data['psi_rad']
    
    # Create environment (no rendering)
    try:
        env = gym.make('f110_gym:f110-v0',
                       map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                       map_ext='.png',
                       num_agents=1,
                       timestep=0.01,
                       render_mode=None)  # No rendering
    except Exception as e:
        print(f"Error creating environment: {e}")
        print("Make sure f110_gym is properly installed")
        return
    
    print("🏁 Starting RL training with Pure Pursuit steering (Headless Mode)...")
    print(f"📊 Training Configuration:")
    print(f"   Episodes: {Config.MAX_EPISODES}")
    print(f"   Max Steps per Episode: {Config.MAX_STEPS}")
    print(f"   Exploration Steps: {Config.START_TIMESTEPS}")
    print(f"   State Dimension: {state_dim}")
    print(f"   Max Speed: {max_speed} m/s")
    print(f"   Lookahead Distance: {lookahead_distance} m")
    print("=" * 60)
    
    # Training loop
    for episode in range(Config.MAX_EPISODES):
        obs, info = env.reset(options={'poses': np.array([[start_x, start_y, start_theta]])})
        
        episode_reward = 0
        episode_timesteps = 0
        previous_obs = None
        previous_speed = 0.0
        previous_state = None
        previous_action = None
        
        done = False
        start_time = time.time()
        
        while not done and episode_timesteps < Config.MAX_STEPS:
            # Get action from planner
            speed, steer, state = planner.plan(
                obs, lookahead_distance, training=True, 
                previous_obs=previous_obs, previous_speed=previous_speed)
            
            if state is None:
                break  # Emergency fallback triggered
            
            action = np.array([speed])
            
            # Execute action
            step_action = np.array([[steer, speed]])
            next_obs, step_reward, done, truncated, info = env.step(step_action)
            
            # Calculate RL reward (ignore step_reward which is just survival reward)
            collision = bool(next_obs['collisions'][0])  # Check collision from observation
            reward = planner.get_reward(next_obs, action, previous_obs, collision, done)
            # Note: step_reward is just timestep (0.01) survival reward - we use our custom reward instead
            
            # Store transition
            if previous_state is not None and previous_action is not None:
                planner.replay_buffer.add(previous_state, previous_action, state, reward, done)
            
            # Train agent
            if (planner.total_timesteps >= Config.START_TIMESTEPS and 
                planner.replay_buffer.size >= Config.BATCH_SIZE):
                planner.agent.train(planner.replay_buffer, Config.BATCH_SIZE)
            
            # Update variables
            previous_obs = obs.copy()
            previous_speed = speed
            previous_state = state
            previous_action = action
            obs = next_obs
            episode_reward += reward
            episode_timesteps += 1
            planner.total_timesteps += 1
        
        episode_time = time.time() - start_time
        avg_speed = np.mean([previous_speed]) if previous_speed > 0 else 0.0
        
        # Print episode summary
        if episode < 10 or (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1:4d}: "
                  f"Reward={episode_reward:7.2f}, "
                  f"Steps={episode_timesteps:4d}, "
                  f"AvgSpeed={avg_speed:.2f}, "
                  f"Time={episode_time:.1f}s, "
                  f"TotalSteps={planner.total_timesteps}")
        
        # Save model periodically
        if (episode + 1) % 50 == 0:
            model_path = f"./models/td3_speed_control_episode_{episode + 1}"
            planner.agent.save(model_path)
            print(f"💾 Model saved: {model_path}")
        
        # Early stopping if training is going well
        if episode_reward > 1000 and episode > 100:
            print(f"🎉 Training completed early! High reward achieved: {episode_reward:.2f}")
            break
    
    # Final model save
    final_path = "./models/td3_speed_control_final"
    planner.agent.save(final_path)
    print(f"🏁 Training completed! Final model saved: {final_path}")
    
    env.close()

if __name__ == '__main__':
    main()
