import time
import yaml
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from numba import njit
from pyglet.gl import GL_POINTS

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
        print(f"Loaded {len(self.waypoints)} centerline waypoints")
        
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
    
    def calculate_track_curvature(self, position, lookahead_point):
        """
        Calculate track curvature based on current position and lookahead point
        """
        try:
            # Find nearest point on trajectory
            nearest_point, nearest_dist, t, i = nearest_point_on_trajectory(position, self.waypoints)
            
            # Get surrounding points for curvature calculation
            n_points = len(self.waypoints)
            prev_idx = (i - 1) % n_points
            next_idx = (i + 1) % n_points
            next_next_idx = (i + 2) % n_points
            
            # Get three points: previous, current, next
            p1 = self.waypoints[prev_idx]
            p2 = self.waypoints[i]
            p3 = self.waypoints[next_idx]
            
            # Calculate curvature using three points
            # Curvature = 2 * area of triangle / (side1 * side2 * side3)
            a = np.linalg.norm(p2 - p1)
            b = np.linalg.norm(p3 - p2) 
            c = np.linalg.norm(p3 - p1)
            
            if a < 1e-6 or b < 1e-6 or c < 1e-6:
                return 0.0
            
            # Semi-perimeter
            s = (a + b + c) / 2.0
            
            # Area using Heron's formula
            area_squared = s * (s - a) * (s - b) * (s - c)
            if area_squared <= 0:
                return 0.0
            
            area = np.sqrt(area_squared)
            
            # Curvature calculation
            curvature = 4.0 * area / (a * b * c)
            
            # Determine sign of curvature (left turn positive, right turn negative)
            # Cross product to determine turn direction
            v1 = p2 - p1
            v2 = p3 - p2
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            
            return curvature if cross > 0 else -curvature
            
        except Exception:
            return 0.0  # Default to straight line if calculation fails
    
    def get_reward(self, obs, action, previous_obs=None, collision=False, lap_complete=False, track_curvature=0.0, lookahead_angle=0.0):
        """
        Advanced reward function for speed control that considers track geometry
        """
        if collision:
            return -100.0
        
        if lap_complete:
            return 100.0
        
        # Current speed and action
        current_speed = np.sqrt(obs['linear_vels_x'][0]**2 + obs['linear_vels_y'][0]**2)
        commanded_speed = action[0] if isinstance(action, (list, np.ndarray)) else action
        
        # Calculate optimal speed based on track curvature
        # Higher curvature = lower optimal speed, straights = higher optimal speed
        abs_curvature = abs(track_curvature)
        abs_lookahead_angle = abs(lookahead_angle)
        
        # Combine curvature and lookahead angle to estimate turn severity
        turn_severity = max(abs_curvature * 20.0, abs_lookahead_angle * 2.0)  # Scale factors
        turn_severity = min(turn_severity, 1.0)  # Cap at 1.0
        
        # Dynamic optimal speed: slower for turns, faster for straights
        if turn_severity > 0.3:  # Sharp turn
            optimal_speed = self.max_speed * (0.4 + 0.3 * (1.0 - turn_severity))  # 0.4-0.7 of max
        elif turn_severity > 0.1:  # Moderate turn
            optimal_speed = self.max_speed * (0.6 + 0.3 * (1.0 - turn_severity))  # 0.6-0.9 of max
        else:  # Straight or gentle curve
            optimal_speed = self.max_speed * 0.95  # Near maximum speed
        
        # Speed appropriateness reward - highest when actual speed matches optimal
        speed_diff = abs(current_speed - optimal_speed)
        if speed_diff < 0.5:
            speed_reward = 10.0 - speed_diff * 4.0  # High reward for being close
        else:
            speed_reward = 10.0 - speed_diff * 8.0  # Penalty for being far from optimal
        
        # Bonus for high speeds on straights
        if turn_severity < 0.1 and current_speed > self.max_speed * 0.8:
            speed_reward += 5.0
        
        # Bonus for appropriate slowing in turns
        if turn_severity > 0.3 and current_speed < optimal_speed * 1.1:
            speed_reward += 3.0
        
        # Progress reward
        progress_reward = 1.0
        
        # Smoothness penalty (encourage smooth speed transitions)
        if previous_obs is not None:
            prev_speed = np.sqrt(previous_obs['linear_vels_x'][0]**2 + previous_obs['linear_vels_y'][0]**2)
            speed_change = abs(current_speed - prev_speed)
            if speed_change > 2.0:  # Harsh acceleration/deceleration
                smoothness_penalty = -speed_change * 3.0
            else:
                smoothness_penalty = -speed_change * 1.0
        else:
            smoothness_penalty = 0.0
        
        # Command vs execution penalty (encourage following RL commands)
        command_penalty = -abs(commanded_speed - current_speed) * 2.0
        
        total_reward = speed_reward + progress_reward + smoothness_penalty + command_penalty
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
            return 2.0, 0.0, None, 0.0, 0.0  # Emergency fallback
        
        # Calculate track curvature
        track_curvature = self.calculate_track_curvature(position, lookahead_point)
        
        # Calculate lookahead angle
        lookahead_angle = np.arctan2(lookahead_point[1] - pose_y, lookahead_point[0] - pose_x) - pose_theta
        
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
        
        return speed, steering_angle, state, track_curvature, lookahead_angle

def main():
    """
    Main training loop for RL speed control with Pure Pursuit steering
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
    
    # Create environment
    try:
        env = gym.make('f110_gym:f110-v0',
                       map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                       map_ext='.png',
                       num_agents=1,
                       timestep=0.01)
    except Exception as e:
        print(f"Error creating environment: {e}")
        print("Make sure f110_gym is properly installed")
        return
    
    print("🏁 Starting RL training with Pure Pursuit steering...")
    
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
        
        while not done and episode_timesteps < Config.MAX_STEPS:
            # Get action from planner
            speed, steer, state, track_curvature, lookahead_angle = planner.plan(
                obs, lookahead_distance, training=True, 
                previous_obs=previous_obs, previous_speed=previous_speed)
            
            action = np.array([speed])
            
            # Execute action
            step_action = np.array([[steer, speed]])
            next_obs, step_reward, done, truncated, info = env.step(step_action)
            
            # Calculate RL reward (ignore step_reward which is just survival reward)
            collision = bool(next_obs['collisions'][0])  # Check collision from observation
            reward = planner.get_reward(next_obs, action, previous_obs, collision, done, 
                                      track_curvature, lookahead_angle)
            # Note: step_reward is just timestep (0.01) survival reward - we use our custom reward instead
            
            # Store transition
            if previous_state is not None and previous_action is not None:
                planner.replay_buffer.add(previous_state, previous_action, state, reward, done)
            
            # Train agent
            if (planner.total_timesteps >= Config.START_TIMESTEPS and 
                planner.replay_buffer.size() >= Config.BATCH_SIZE):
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
            
            env.render()
        
        print(f"Episode {episode + 1}: Reward={episode_reward:.2f}, Steps={episode_timesteps}, Total_Steps={planner.total_timesteps}")
        
        # Save model periodically
        if (episode + 1) % 50 == 0:
            planner.agent.save(f"./models/td3_speed_control_episode_{episode + 1}")
            print(f"Model saved at episode {episode + 1}")

if __name__ == '__main__':
    main()
