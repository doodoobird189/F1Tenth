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

map_name = "Nuerburgring"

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
        render_mode='human'  # Enable rendering
    )
    return env

from main import get_state
from main import reset_env_start_centerline

def test_policy(model_path, episodes=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = create_env()
    obs, _ = env.reset()
    state_dim = len(get_state(obs))
    action_dim = 2
    max_action = 1.0
    agent = TD3(state_dim, action_dim, max_action)
    agent.actor.load_state_dict(torch.load(model_path, map_location=device))
    
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    centerline = pd.read_csv(centerline_path, header=0, sep=',')

    obs = reset_env_start_centerline(env, centerline)
    for ep in range(episodes):
        obs = reset_env_start_centerline(env, centerline)

        state = get_state(obs)
        done = False
        total_reward = 0
        steps = 0
        while not done:
            action = agent.select_action(state, steps)
            action[0] = np.clip(action[0], -0.8, 0.8)
            action[1] = np.clip(action[1], 1.0, 6.0)
            action_2d = action.reshape(1, -1)
            next_obs, reward, terminated, truncated, info = env.step(action_2d)
            done = terminated or truncated
            state = get_state(next_obs, last_action=action)
            total_reward += reward
            steps += 1
            env.render()
            time.sleep(0.01)
        print(f"Episode {ep+1}: Reward={total_reward:.1f}, Steps={steps}")
    env.close()

if __name__ == "__main__":
    # model_path = "./models/td3_episode_2150_actor.pth"
    model_path = "./models/td3_episode_600_actor.pth"
    #5200
    test_policy(model_path, episodes=5)