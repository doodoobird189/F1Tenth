import gymnasium as gym
import torch
import numpy as np
from config import Config
from buffer import ReplayBuffer
from model import Actor, Critic
from utils import soft_update
import f110_gym
import f110_gym.envs
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TD3:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=Config.ACTOR_LR)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=Config.CRITIC_LR)

        self.max_action = max_action
        self.total_it = 0

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size=Config.BATCH_SIZE):
        self.total_it += 1

        state, action, next_state, reward, done = replay_buffer.sample(batch_size)

        state = state.to(device)
        action = action.to(device)
        next_state = next_state.to(device)
        reward = reward.to(device)
        done = done.to(device)

        with torch.no_grad():
            noise = (torch.randn_like(action) * Config.POLICY_NOISE).clamp(-Config.NOISE_CLIP, Config.NOISE_CLIP)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + ((1 - done) * Config.GAMMA * target_Q)

        current_Q1, current_Q2 = self.critic(state, action)

        critic_loss = torch.nn.functional.mse_loss(current_Q1, target_Q) + torch.nn.functional.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % Config.POLICY_FREQ == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            soft_update(self.critic, self.critic_target, Config.TAU)
            soft_update(self.actor, self.actor_target, Config.TAU)

    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor.pth")
        torch.save(self.actor_target.state_dict(), filename + "_actor_target.pth")
        torch.save(self.critic.state_dict(), filename + "_critic.pth")
        torch.save(self.critic_target.state_dict(), filename + "_critic_target.pth")

def main():
    print("Starting F1Tenth TD3 Training with Visual Rendering...")
    
    # Create environment with rendering enabled and only 1 agent
    env = gym.make(Config.ENV_NAME, render_mode='human', num_agents=1, map=Config.MAP_NAME)
    
    print("Action space:", env.action_space)
    print("Observation space:", env.observation_space)
    print("Rendering mode: human (visual)")

    initial_poses = np.array([[0, 0, 0]])  # Only one car now

    obs, _ = env.reset(options={'poses': initial_poses})
    ego_idx = obs['ego_idx']

    state = obs['scans'][ego_idx]
    state_dim = len(state)
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = TD3(state_dim, action_dim, max_action)
    replay_buffer = ReplayBuffer(state_dim, action_dim, Config.BUFFER_SIZE)

    total_steps = 0

    for episode in range(Config.MAX_EPISODES):
        obs, _ = env.reset(options={'poses': initial_poses})
        ego_idx = obs['ego_idx']
        state = obs['scans'][ego_idx]
        episode_reward = 0

        for step in range(Config.MAX_STEPS):
            total_steps += 1

            if total_steps < Config.START_TIMESTEPS:
                action = env.action_space.sample()
                # Ensure minimum speed during exploration to avoid stationary car
                action[1] = max(action[1], 0.3)  # Minimum 30% throttle
                action_source = "RANDOM"
            else:
                action = agent.select_action(np.array(state))
                action = (action + np.random.normal(0, max_action * 0.1, size=action_dim)).clip(-max_action, max_action)
                # Fix action bounds: steering [-1,1], speed [0,1]
                action[0] = np.clip(action[0], -0.5, 0.5) 
                action[1] = np.clip(action[1], -5.0, 20.0)
                action_source = "POLICY"

            # Debug info every 100 steps
            if step % 100 == 0:
                print(f"Ep{episode+1}, Step{step}: Action=[{action[0]:.3f}, {action[1]:.3f}], Source={action_source}, Total_steps={total_steps}")
                #if total_steps < Config.START_TIMESTEPS:
                    #print(f"  -> Still in exploration phase ({total_steps}/{Config.START_TIMESTEPS})")
                #else:
                    #print(f"  -> Using trained policy")
                    
            control_inputs = np.array([action])  # Only one car to control
            obs, reward, done, _ = env.step(control_inputs)

            env.render()

            next_state = obs['scans'][ego_idx]
            replay_buffer.add(state, action, next_state, reward, float(done))

            state = next_state
            episode_reward += reward

            if total_steps >= Config.START_TIMESTEPS and step % 10 == 0:
                agent.train(replay_buffer)

            if done or step == Config.MAX_STEPS - 1:
                print(f"Episode: {episode+1}, Reward: {episode_reward:.2f}, Steps: {step+1}")
                break
    
    # Close the rendering window
    env.close()        
    agent.save("models/td3_with_rendering")

if __name__ == "__main__":
    main()
