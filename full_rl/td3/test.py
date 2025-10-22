import numpy as np
import torch
from td3 import TD3
from config import Config
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os
import time
from config import Config
import pandas as pd

map_name = "Austin"

def create_env():
    map_path = os.path.join(
        os.path.dirname(__file__),
        f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
    )
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode='human'  # Enable rendering
    )
    return env

from main import get_state
from main import reset_env_start_centerline, reset_env_random_centerline

def test_policy(model_path, episodes=1):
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
        print(f"✅ Loaded checkpoint from episode {checkpoint.get('episode', 'unknown')} with reward {checkpoint.get('reward', 'unknown')}")
    else:
        # Old format - just actor weights
        agent.actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    # Skip the comment line and provide column names
    centerline = pd.read_csv(centerline_path, skiprows=1, sep=',', 
                           names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])

    obs = reset_env_start_centerline(env, centerline)
    for ep in range(episodes):
        obs = reset_env_start_centerline(env, centerline)

        state = get_state(obs)
        done = False
        total_reward = 0
        steps = 0
        while not done:
            # For testing, use minimal noise (step=max_steps results in minimum noise scale)
            action = agent.select_action(state, step=1000000, max_steps=1000000)
            action[0] = np.clip(action[0], -0.8, 0.8)
            action[1] = np.clip(action[1], 1.0, 8.0)

            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            
            if steps % 100 == 0:
                # Get actual velocity from observations
                vx = next_obs.get('linear_vels_x', [0.0])[0] if hasattr(next_obs, 'get') else 0.0
                print(f"Step {steps}: Speed Command: {action[1]:.2f}, Actual Speed: {vx:.2f}, Steering: {action[0]:.3f}")
            done = terminated or truncated
            state = get_state(next_obs, last_action=action)
            total_reward += reward
            steps += 1
            env.render()  # Commented out for testing
            #time.sleep(0.01)  # Commented out for testing
        print(f"Episode {ep+1}: Reward={total_reward:.1f}, Steps={steps}")
    env.close()

if __name__ == "__main__":
    #model_path = "./data/models/best_checkpoint.pth"
<<<<<<< HEAD
    model_path = "./data/models/checkpoint_ep_1150.pth"  # Use the best checkpoint (reward: 5603.67)
=======
    model_path = "./data/models/checkpoint_ep_550.pth"  # Use the best checkpoint (reward: 5603.67)
>>>>>>> 3a3ecdff95b92879c5ae521f13472f5512b39abc
    #5200
    test_policy(model_path, episodes=5)