import numpy as np
import torch
from sac import SAC
from config import Config
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os
import time
from config import Config
import pandas as pd

map_name = "Nuerburgring"  # Match training configuration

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
from main import reset_env_start_centerline

def test_policy(model_path, episodes=1, deterministic=True):
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    env = create_env()
    obs, _ = env.reset()
    state_dim = len(get_state(obs))
    action_dim = 2
    max_action = 0.8  # Match training configuration
    
    agent = SAC(state_dim, action_dim, max_action, training_device=device, use_prioritized=False)
    
    # Handle different checkpoint formats
    if "best_checkpoint.pth" in model_path or "checkpoint_ep_" in model_path or "best_eval_checkpoint.pth" in model_path:
        # New checkpoint format with full model state
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        agent.actor.load_state_dict(checkpoint['actor_state_dict'])
        print(f"✅ Loaded checkpoint from episode {checkpoint.get('episode', 'unknown')} with reward {checkpoint.get('reward', 'unknown')}")
    else:
        # Old format - just actor weights
        agent.actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        print(f"✅ Loaded actor weights from {model_path}")
    
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    # Skip the comment line and provide column names (same as main.py)
    centerline = pd.read_csv(centerline_path, skiprows=1, sep=',', 
                           names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])

    obs = reset_env_start_centerline(env, centerline)
    for ep in range(episodes):
        obs = reset_env_start_centerline(env, centerline)

        state = get_state(obs)
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\n🏁 Starting Episode {ep+1}/{episodes}")
        
        while not done:
            # Use deterministic policy for evaluation (no exploration noise)
            action = agent.select_action(state, evaluate=deterministic)
            action[0] = np.clip(action[0], -0.8, 0.8)
            action[1] = np.clip(action[1], 1.0, 8.0)

            if steps % 100 == 0:
                print(f"  Step {steps}: Action steer={action[0]:.2f}, speed={action[1]:.2f}")
            
            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            state = get_state(next_obs, last_action=action)
            total_reward += reward
            steps += 1
            
            env.render()
            #time.sleep(0.01)  # Slow down for visualization
            
        print(f"📊 Episode {ep+1}: Reward={total_reward:.1f}, Steps={steps}")
        
    env.close()
    print("\n✅ Testing complete!")

if __name__ == "__main__":
    # Choose which model to test
    #model_path = "./data/models/best_checkpoint.pth"  # Best training checkpoint
    model_path = "./data/models/checkpoint_ep_1050.pth"  # Best evaluation checkpoint
    #model_path = "./data/models/sac_final_actor.pth"  # Final model after all training
    #model_path = "./data/models/best_eval_checkpoint.pth"  # Best training checkpoint
    
    # Test with deterministic policy (no exploration noise)
    test_policy(model_path, episodes=5, deterministic=False)
    
    # Optionally test with stochastic policy (with exploration)
    #test_policy(model_path, episodes=5, deterministic=False)
