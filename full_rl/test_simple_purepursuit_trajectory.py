import numpy as np
import sys
import os
sys.path.append('/home/ethan/F1Tenth/full_rl')
from trajectory_logger import TrajectoryLogger
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import pandas as pd

map_name = "Austin"

def create_env():
    map_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
    )
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=None  # No rendering for trajectory collection
    )
    return env

def simple_pure_pursuit(current_position, current_theta, waypoints, lookahead_distance=1.5):
    """Simple Pure Pursuit implementation without numba"""
    
    # Find the closest waypoint
    distances = np.linalg.norm(waypoints - current_position, axis=1)
    closest_idx = np.argmin(distances)
    
    # Look ahead from the closest point
    lookahead_idx = closest_idx
    for i in range(closest_idx, min(closest_idx + 20, len(waypoints))):
        dist = np.linalg.norm(waypoints[i] - current_position)
        if dist >= lookahead_distance:
            lookahead_idx = i
            break
    
    # Get lookahead point
    lookahead_point = waypoints[lookahead_idx]
    
    # Calculate steering angle using Pure Pursuit formula
    dx = lookahead_point[0] - current_position[0]
    dy = lookahead_point[1] - current_position[1]
    
    # Transform to vehicle frame
    alpha = np.arctan2(dy, dx) - current_theta
    
    # Calculate steering angle
    wheelbase = 0.3302  # F1TENTH wheelbase
    steering_angle = np.arctan(2 * wheelbase * np.sin(alpha) / lookahead_distance)
    
    # Calculate speed based on curvature (simple heuristic)
    speed = 6.0 - 3.0 * abs(steering_angle)  # Slow down for sharp turns
    speed = np.clip(speed, 1.0, 8.0)
    
    return speed, steering_angle

def test_simple_pure_pursuit_with_trajectory(episodes=3):
    """Test Simple Pure Pursuit algorithm and log trajectory data"""
    
    # Initialize trajectory logger
    logger = TrajectoryLogger("PurePursuit", map_name)
    
    env = create_env()
    
    # Load waypoints
    waypoint_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    waypoints = pd.read_csv(waypoint_path, header=0, sep=',').values[:, :2]  # x, y columns
    
    total_rewards = []
    
    for ep in range(episodes):
        logger.start_new_episode()
        
        # Reset environment - start at a waypoint
        obs, _ = env.reset()
        
        # Place car at start of waypoint path
        start_idx = ep * 50 % len(waypoints)  # Different start positions
        reset_pose = np.array([waypoints[start_idx, 0], waypoints[start_idx, 1], 0.0])  # x, y, theta
        obs, _ = env.reset(options={'poses': reset_pose.reshape(1, -1)})
        
        logger.log_step(obs, step=0)  # Log initial position
        
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\n🏁 Starting Pure Pursuit Episode {ep+1}/{episodes}")
        
        while not done and steps < 1500:  # Shorter episodes
            # Get current pose
            current_x = obs['poses_x'][0]
            current_y = obs['poses_y'][0]
            current_theta = obs['poses_theta'][0]
            current_position = np.array([current_x, current_y])
            
            # Get action from Simple Pure Pursuit
            speed, steering_angle = simple_pure_pursuit(
                current_position, current_theta, waypoints, lookahead_distance=1.5
            )
            
            # Clip values to safe ranges
            steering_angle = np.clip(steering_angle, -0.8, 0.8)
            speed = np.clip(speed, 1.0, 8.0)
            
            action_array = np.array([steering_angle, speed])
            action_2d = action_array.reshape(1, -1)
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            
            # Log trajectory data
            logger.log_step(next_obs, action=action_array, reward=reward, step=steps+1)
            
            obs = next_obs
            total_reward += reward
            steps += 1
            
            if steps % 100 == 0:
                print(f"  Step {steps}: Reward={total_reward:.1f}")
        
        total_rewards.append(total_reward)
        print(f"Episode {ep+1}: Reward={total_reward:.1f}, Steps={steps}")
    
    env.close()
    
    # Save trajectory data
    trajectory_file = logger.save_trajectory()
    
    print(f"\n📊 Pure Pursuit Testing Summary:")
    print(f"   Average Reward: {np.mean(total_rewards):.1f} ± {np.std(total_rewards):.1f}")
    print(f"   Trajectory saved to: {trajectory_file}")
    
    return trajectory_file

if __name__ == "__main__":
    trajectory_file = test_simple_pure_pursuit_with_trajectory(episodes=3)
    print(f"🎯 Pure Pursuit trajectory logging complete: {trajectory_file}")
