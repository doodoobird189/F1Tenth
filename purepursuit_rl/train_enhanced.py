"""
Enhanced RL training with curvature-aware speed control
This version teaches the car to slow down for turns and speed up on straights
"""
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

def main():
    """
    Enhanced training with curvature-aware rewards
    """
    print("🏎️ Enhanced RL Training - Curvature-Aware Speed Control")
    print("=" * 60)
    
    # Import the updated planner
    from main_rl import RLSpeedPurePursuitPlanner
    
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
    
    print("🏁 Starting Enhanced RL training...")
    print("Features:")
    print("  • Curvature-aware speed control")  
    print("  • Dynamic optimal speed based on turns")
    print("  • Rewards for appropriate speed in different track sections")
    print("  • Smooth speed transitions")
    print("")
    
    # Training loop
    best_reward = -float('inf')
    episode_rewards = []
    
    for episode in range(Config.MAX_EPISODES):
        obs, info = env.reset(options={'poses': np.array([[start_x, start_y, start_theta]])})
        
        episode_reward = 0
        episode_timesteps = 0
        previous_obs = None
        previous_speed = 0.0
        previous_state = None
        previous_action = None
        
        # Track episode statistics
        speeds = []
        curvatures = []
        rewards_breakdown = []
        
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
            
            # Calculate RL reward with curvature information
            collision = bool(next_obs['collisions'][0])
            reward = planner.get_reward(next_obs, action, previous_obs, collision, done, 
                                      track_curvature, lookahead_angle)
            
            # Store transition
            if previous_state is not None and previous_action is not None:
                planner.replay_buffer.add(previous_state, previous_action, state, reward, done)
            
            # Train agent
            if (planner.total_timesteps >= Config.START_TIMESTEPS and 
                planner.replay_buffer.size() >= Config.BATCH_SIZE):
                planner.agent.train(planner.replay_buffer, Config.BATCH_SIZE)
            
            # Update variables and track statistics
            previous_obs = obs.copy()
            previous_speed = speed
            previous_state = state
            previous_action = action
            obs = next_obs
            episode_reward += reward
            episode_timesteps += 1
            planner.total_timesteps += 1
            
            # Track episode data
            speeds.append(speed)
            curvatures.append(abs(track_curvature))
            rewards_breakdown.append(reward)
            
            # Render
            env.render()
        
        # Episode summary
        episode_rewards.append(episode_reward)
        avg_speed = np.mean(speeds) if speeds else 0
        max_curvature = np.max(curvatures) if curvatures else 0
        speed_variance = np.var(speeds) if speeds else 0
        
        print(f"Episode {episode + 1:3d}: "
              f"Reward={episode_reward:8.1f}, "
              f"Steps={episode_timesteps:4d}, "
              f"AvgSpeed={avg_speed:.2f}, "
              f"SpeedVar={speed_variance:.3f}, "
              f"MaxCurv={max_curvature:.3f}")
        
        # Track best performance
        if episode_reward > best_reward:
            best_reward = episode_reward
            print(f"🎯 New best reward: {best_reward:.1f}")
        
        # Save model periodically
        if (episode + 1) % 25 == 0:
            planner.agent.save(f"./models/enhanced_td3_episode_{episode + 1}")
            print(f"📁 Model saved at episode {episode + 1}")
            
            # Print learning progress
            recent_rewards = episode_rewards[-25:] if len(episode_rewards) >= 25 else episode_rewards
            avg_recent_reward = np.mean(recent_rewards)
            print(f"📊 Last 25 episodes average reward: {avg_recent_reward:.1f}")
            
            # Analyze speed behavior
            if speeds:
                print(f"   Speed analysis: Min={np.min(speeds):.2f}, "
                      f"Max={np.max(speeds):.2f}, "
                      f"Std={np.std(speeds):.3f}")
    
    # Final save
    planner.agent.save(f"./models/enhanced_td3_final")
    print("\n🎉 Enhanced training completed!")
    print(f"Final best reward: {best_reward:.1f}")
    print("Model saved as: enhanced_td3_final")

if __name__ == '__main__':
    main()
