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
    # obs is now a flat array with enhanced observations (LiDAR + vehicle state)
    # No need to extract ego_idx or scans anymore
    
    state = obs  # Enhanced observation is already the state we want
    state_dim = len(state)
    action_dim = env.action_space.shape[0]
    # TD3 now works with normalized actions [-1, 1] which the environment will convert
    max_action = 1.0  # TD3 normalized action range

    agent = TD3(state_dim, action_dim, max_action)
    replay_buffer = ReplayBuffer(state_dim, action_dim, Config.BUFFER_SIZE)

    total_steps = 0
    collision_occurred = False  # Track if collision happened in previous episode

    for episode in range(Config.MAX_EPISODES):
        # Use random reset only after collisions during exploration phase
        if episode > 0 and collision_occurred and total_steps < Config.START_TIMESTEPS:
            print(f"🔄 Collision detected during exploration - using random reset for episode {episode+1}")
            # Access the underlying environment to call reset_random
            obs, _ = env.unwrapped.reset_random()
        else:
            obs, _ = env.reset(options={'poses': initial_poses})
        
        # obs is now the enhanced observation array, not a dictionary
        state = obs
        episode_reward = 0
        collision_occurred = False  # Reset collision flag for this episode

        for step in range(Config.MAX_STEPS):
            total_steps += 1

            if total_steps < Config.START_TIMESTEPS:
                # Random exploration with normalized actions [-1, 1]
                action = np.random.uniform(-1.0, 1.0, size=action_dim)
                # Encourage forward motion during exploration: bias speed toward positive values
                action[1] = np.random.uniform(0.0, 1.0)  # Speed biased toward forward motion
                action_source = "RANDOM"
            else:
                # Get normalized action from policy [-1, 1]
                action = agent.select_action(np.array(state))
                # Add exploration noise
                action = (action + np.random.normal(0, 0.1, size=action_dim)).clip(-1.0, 1.0)
                action_source = "POLICY"

            # Debug info every 50 steps for better tracking
            if step % 50 == 0:
                print(f"Ep{episode+1}, Step{step}: Normalized_Action=[{action[0]:.3f}, {action[1]:.3f}], Source={action_source}, Total_steps={total_steps}")

            # Extra debug when policy learning starts
            if total_steps == Config.START_TIMESTEPS:
                print("🚗 POLICY LEARNING STARTED! Watch for progress improvements...")
                    
            control_inputs = np.array([action])  # Only one car to control
            next_obs, reward, done, _ = env.step(control_inputs)

            env.render()

            next_state = next_obs  # Enhanced observation is the state
            
            # Convert action back to normalized form for replay buffer
            # Store normalized action in replay buffer
            replay_buffer.add(state, action, next_state, reward, float(done))

            state = next_state
            episode_reward += reward

            if total_steps >= Config.START_TIMESTEPS and step % 10 == 0:
                agent.train(replay_buffer)

            if done:
                # Check if episode ended due to collision
                # In F1Tenth, collision is typically the main reason for episode termination
                collision_occurred = True
                break
            elif step == Config.MAX_STEPS - 1:
                collision_occurred = False  # Episode ended due to max steps, not collision
                break
        
        # Episode summary with collision info
        collision_info = "💥 COLLISION" if collision_occurred else "⏱️ MAX_STEPS"
        progress_indicator = "🔥" if episode_reward > 800 else "📈" if episode_reward > 500 else "📊"
        exploration_status = "EXPLORING" if total_steps < Config.START_TIMESTEPS else "LEARNING"
        print(f"{progress_indicator} Ep{episode+1} ({exploration_status}): Reward={episode_reward:.2f}, Steps={step+1}, End={collision_info}")
    
    # Close the rendering window
    env.close()        
    agent.save("models/td3_with_rendering")

if __name__ == "__main__":
    main()
