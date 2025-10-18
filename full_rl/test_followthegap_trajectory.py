import numpy as np
import sys
sys.path.append('/home/ethan/F1Tenth/full_rl')
from trajectory_logger import TrajectoryLogger
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os
import pandas as pd

map_name = "Austin"

# Import Follow the Gap class
sys.path.append('/home/ethan/F1Tenth/full_rl/follow_the_gap')
from main import FollowTheGapPlanner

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

def test_follow_the_gap_with_trajectory(episodes=3):
    """Test Follow the Gap algorithm and log trajectory data"""
    
    # Initialize trajectory logger
    logger = TrajectoryLogger("FollowTheGap", map_name)
    
    env = create_env()
    
    # Initialize Follow the Gap planner
    planner = FollowTheGapPlanner(
        max_speed=8.0,
        min_speed=1.0,
        bubble_radius=0.8,
        gap_threshold=1.5
    )
    
    # Load waypoints for starting position
    waypoint_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    waypoints = pd.read_csv(waypoint_path, header=0, sep=',').values[:, :2]  # x, y columns
    
    total_rewards = []
    
    for ep in range(episodes):
        logger.start_new_episode()
        
        # Reset environment - start at a random waypoint
        obs, _ = env.reset()
        
        # Place car at start of waypoint path
        reset_pose = np.array([waypoints[0, 0], waypoints[0, 1], 0.0])  # x, y, theta
        obs, _ = env.reset(options={'poses': reset_pose.reshape(1, -1)})
        
        logger.log_step(obs, step=0)  # Log initial position
        
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\n🏁 Starting Follow the Gap Episode {ep+1}/{episodes}")
        
        while not done and steps < 2000:  # Add step limit to prevent infinite episodes
            # Get LiDAR scan
            lidar_ranges = obs['scans'][0]  # First agent's scan
            
            # Get action from Follow the Gap planner
            action = planner.plan(lidar_ranges)
            
            # Ensure action is in correct format
            if len(action) == 2:
                steering_angle, speed = action
            else:
                steering_angle = action[0] if len(action) > 0 else 0.0
                speed = 3.0  # Default speed
            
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
    
    print(f"\n📊 Follow the Gap Testing Summary:")
    print(f"   Average Reward: {np.mean(total_rewards):.1f} ± {np.std(total_rewards):.1f}")
    print(f"   Trajectory saved to: {trajectory_file}")
    
    return trajectory_file

if __name__ == "__main__":
    trajectory_file = test_follow_the_gap_with_trajectory(episodes=3)
    print(f"🎯 Follow the Gap trajectory logging complete: {trajectory_file}")
