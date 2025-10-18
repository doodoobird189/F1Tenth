import numpy as np
import sys
sys.path.append('/home/ethan/F1Tenth/full_rl')
from trajectory_logger import TrajectoryLogger
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os
import pandas as pd
import yaml
from numba import njit

map_name = "Austin"

# Import Pure Pursuit functions
sys.path.append('/home/ethan/F1Tenth/full_rl/pure_pursuit')
from main import nearest_point_on_trajectory, first_point_on_trajectory_intersecting_circle, get_actuation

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

def test_pure_pursuit_with_trajectory(episodes=3):
    """Test Pure Pursuit algorithm and log trajectory data"""
    
    # Initialize trajectory logger
    logger = TrajectoryLogger("PurePursuit", map_name)
    
    env = create_env()
    
    # Load waypoints for Pure Pursuit
    waypoint_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    waypoints = pd.read_csv(waypoint_path, header=0, sep=',').values[:, :2]  # x, y columns
    
    # Pure Pursuit parameters
    LOOKAHEAD_DISTANCE = 1.5  # meters
    WHEELBASE_LENGTH = 0.3302  # meters (F1TENTH car)
    MAX_SPEED = 8.0
    MIN_SPEED = 1.0
    
    total_rewards = []
    
    for ep in range(episodes):
        logger.start_new_episode()
        
        # Reset environment - start at a random waypoint
        obs, _ = env.reset()
        
        # Place car at start of waypoint path
        reset_pose = np.array([waypoints[0, 0], waypoints[0, 1], 0.0])  # x, y, theta
        env.reset(options={'poses': reset_pose.reshape(1, -1)})
        obs, _ = env.reset(options={'poses': reset_pose.reshape(1, -1)})
        
        logger.log_step(obs, step=0)  # Log initial position
        
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\n🏁 Starting Pure Pursuit Episode {ep+1}/{episodes}")
        
        while not done and steps < 2000:  # Add step limit to prevent infinite episodes
            # Get current pose
            current_x = obs['poses_x'][0]
            current_y = obs['poses_y'][0]
            current_theta = obs['poses_theta'][0]
            current_position = np.array([current_x, current_y])
            
            # Find lookahead point
            lookahead_point, _, _ = first_point_on_trajectory_intersecting_circle(
                current_position, LOOKAHEAD_DISTANCE, waypoints
            )
            
            # Calculate steering angle using Pure Pursuit
            speed, steering_angle = get_actuation(
                current_position, current_theta, lookahead_point, 
                LOOKAHEAD_DISTANCE, WHEELBASE_LENGTH
            )
            
            # Scale speed
            speed = np.clip(speed * MAX_SPEED, MIN_SPEED, MAX_SPEED)
            steering_angle = np.clip(steering_angle, -0.8, 0.8)
            
            action = np.array([steering_angle, speed])
            action_2d = action.reshape(1, -1)
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            
            # Log trajectory data
            logger.log_step(next_obs, action=action, reward=reward, step=steps+1)
            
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
    trajectory_file = test_pure_pursuit_with_trajectory(episodes=3)
    print(f"🎯 Pure Pursuit trajectory logging complete: {trajectory_file}")
