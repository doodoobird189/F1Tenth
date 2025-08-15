"""
Enhanced RL training without rendering for faster learning
"""
import time
import yaml
import gymnasium as gym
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    """
    Enhanced training with curvature-aware rewards - NO RENDERING
    """
    print("🚀 Enhanced RL Training (Headless) - Curvature-Aware Speed Control")
    print("=" * 70)
    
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
    
    # Create environment WITHOUT rendering
    try:
        env = gym.make('f110_gym:f110-v0',
                       map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                       map_ext='.png',
                       num_agents=1,
                       timestep=0.01,
                       render_mode=None)  # No rendering for speed
    except Exception as e:
        print(f"Error creating environment: {e}")
        print("Make sure f110_gym is properly installed")
        return
    
    print("🏁 Starting Enhanced RL training (HEADLESS)...")
    print("Features:")
    print("  • Curvature-aware speed control")  
    print("  • Dynamic optimal speed based on turns")
    print("  • Rewards for appropriate speed in different track sections")
    print("  • Smooth speed transitions")
    print("  • NO RENDERING for 10x faster training")
    print("")
    
    # Training loop
    best_reward = -float('inf')
    episode_rewards = []
    start_time = time.time()
    
    for episode in range(Config.MAX_EPISODES):
        episode_start = time.time()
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
        turn_speeds = []  # Speeds in turns
        straight_speeds = []  # Speeds on straights
        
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
                planner.replay_buffer.size >= Config.BATCH_SIZE):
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
            
            # Categorize speeds by track section
            abs_curvature = abs(track_curvature)
            abs_lookahead_angle = abs(lookahead_angle)
            turn_severity = max(abs_curvature * 20.0, abs_lookahead_angle * 2.0)
            
            if turn_severity > 0.3:  # Turn
                turn_speeds.append(speed)
            else:  # Straight
                straight_speeds.append(speed)
        
        # Episode summary
        episode_rewards.append(episode_reward)
        episode_time = time.time() - episode_start
        
        # Calculate statistics
        avg_speed = np.mean(speeds) if speeds else 0
        max_curvature = np.max(curvatures) if curvatures else 0
        speed_variance = np.var(speeds) if speeds else 0
        
        avg_turn_speed = np.mean(turn_speeds) if turn_speeds else 0
        avg_straight_speed = np.mean(straight_speeds) if straight_speeds else 0
        speed_adaptation = avg_straight_speed - avg_turn_speed if turn_speeds and straight_speeds else 0
        
        print(f"Ep {episode + 1:3d}: "
              f"R={episode_reward:7.1f}, "
              f"Steps={episode_timesteps:4d}, "
              f"AvgSpd={avg_speed:.2f}, "
              f"TurnSpd={avg_turn_speed:.2f}, "
              f"StrSpd={avg_straight_speed:.2f}, "
              f"Adapt={speed_adaptation:.2f}, "
              f"Time={episode_time:.1f}s")
        
        # Track best performance
        if episode_reward > best_reward:
            best_reward = episode_reward
            print(f"    🎯 New best reward: {best_reward:.1f}")
        
        # Save model periodically
        if (episode + 1) % 25 == 0:
            planner.agent.save(f"./models/enhanced_td3_episode_{episode + 1}")
            print(f"    📁 Model saved at episode {episode + 1}")
            
            # Print learning progress
            recent_rewards = episode_rewards[-25:] if len(episode_rewards) >= 25 else episode_rewards
            avg_recent_reward = np.mean(recent_rewards)
            elapsed_time = time.time() - start_time
            
            print(f"    📊 Last 25 episodes average: {avg_recent_reward:.1f}")
            print(f"    ⏱️  Training time: {elapsed_time/60:.1f} minutes")
            
            # Check for speed adaptation learning
            if turn_speeds and straight_speeds:
                print(f"    🏎️  Speed adaptation: Turn={avg_turn_speed:.2f} vs Straight={avg_straight_speed:.2f}")
                if speed_adaptation > 0.5:
                    print(f"    ✅ Model is learning to adapt speed to track geometry!")
    
    # Final save
    planner.agent.save(f"./models/enhanced_td3_final")
    total_time = time.time() - start_time
    
    print("\n🎉 Enhanced training completed!")
    print(f"📊 Final best reward: {best_reward:.1f}")
    print(f"⏱️  Total training time: {total_time/60:.1f} minutes")
    print(f"📁 Model saved as: enhanced_td3_final")
    
    # Final analysis
    if episode_rewards:
        improvement = episode_rewards[-1] - episode_rewards[0] if len(episode_rewards) > 1 else 0
        print(f"📈 Reward improvement: {improvement:.1f}")

if __name__ == '__main__':
    main()
