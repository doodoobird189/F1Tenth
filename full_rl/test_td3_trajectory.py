import numpy as np
import torch
import sys
import os
sys.path.append('/home/ethan/F1Tenth/full_rl')
sys.path.append('/home/ethan/F1Tenth/full_rl/td3')
from trajectory_logger import TrajectoryLogger
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import pandas as pd

# Import TD3 and related modules
from td3 import TD3
from config import Config
from main import get_state, reset_env_start_centerline

map_name = "Zandvoort"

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

def test_policy_with_trajectory(model_path, episodes=3):
    """Test TD3 policy and log trajectory data"""
    
    # Initialize trajectory logger
    logger = TrajectoryLogger("TD3", map_name)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = create_env()
    obs, _ = env.reset()
    state_dim = len(get_state(obs))
    action_dim = 2
    max_action = 0.8  # Match training configuration
    agent = TD3(state_dim, action_dim, max_action, training_device=device, use_prioritized=False)
    
    # Handle different checkpoint formats
    if "best_checkpoint.pth" in model_path or "checkpoint_ep_" in model_path or "best_eval_checkpoint.pth" in model_path:
        # New checkpoint format with full model state
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        agent.actor.load_state_dict(checkpoint['actor_state_dict'])
        print(f"✅ Loaded TD3 checkpoint from episode {checkpoint.get('episode', 'unknown')} with reward {checkpoint.get('reward', 'unknown')}")
    else:
        # Old format - just actor weights
        agent.actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    centerline = pd.read_csv(centerline_path, header=0, sep=',')

    total_rewards = []
    
    for ep in range(episodes):
        logger.start_new_episode()
        obs = reset_env_start_centerline(env, centerline)
        logger.log_step(obs, step=0)  # Log initial position

        state = get_state(obs)
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\n🏁 Starting TD3 Episode {ep+1}/{episodes}")
        
        while not done and steps < 2000:  # Add step limit to prevent infinite episodes
            # For testing, use minimal noise (step=max_steps results in minimum noise scale)
            action = agent.select_action(state, step=1000000, max_steps=1000000)
            action[0] = np.clip(action[0], -0.8, 0.8)
            action[1] = np.clip(action[1], 1.0, 8.0)
            action_2d = action.reshape(1, -1)
            
            next_obs, env_reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            
            # Use our custom reward function instead of the gym's default reward
            from main import compute_reward_turn_anticipation
            custom_reward, _ = compute_reward_turn_anticipation(next_obs, action, done)
            reward = custom_reward  # Use our custom reward for tracking
            
            # Log trajectory data
            logger.log_step(next_obs, action=action, reward=reward, step=steps+1)
            
            state = get_state(next_obs, last_action=action)
            total_reward += reward
            steps += 1
            
            if steps % 100 == 0:
                print(f"  Step {steps}: Reward={total_reward:.1f}")
        
        total_rewards.append(total_reward)
        print(f"Episode {ep+1}: Reward={total_reward:.1f}, Steps={steps}")
    
    env.close()
    
    # Save trajectory data
    trajectory_file = logger.save_trajectory()
    
    print(f"\n📊 TD3 Testing Summary:")
    print(f"   Average Reward: {np.mean(total_rewards):.1f} ± {np.std(total_rewards):.1f}")
    print(f"   Trajectory saved to: {trajectory_file}")
    
    return trajectory_file

if __name__ == "__main__":
    model_path = "/home/ethan/F1Tenth/full_rl/td3/data/models/best_checkpoint.pth"
    trajectory_file = test_policy_with_trajectory(model_path, episodes=3)
    print(f"🎯 TD3 trajectory logging complete: {trajectory_file}")
