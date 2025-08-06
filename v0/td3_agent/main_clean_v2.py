import gym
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
    print("Starting F1Tenth TD3 Training...")
    
    env = gym.make(Config.ENV_NAME)
    
    print("Action space:", env.action_space)
    print("Observation space:", env.observation_space)

    initial_poses = np.array([[0, 0, 0], [1, 0, 0]])

    obs, _, _, _ = env.reset(initial_poses)
    ego_idx = obs['ego_idx']

    state = obs['scans'][ego_idx]
    state_dim = len(state)
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = TD3(state_dim, action_dim, max_action)
    replay_buffer = ReplayBuffer(state_dim, action_dim, Config.BUFFER_SIZE)

    total_steps = 0

    for episode in range(Config.MAX_EPISODES):
        obs, _, _, _ = env.reset(initial_poses)
        ego_idx = obs['ego_idx']
        state = obs['scans'][ego_idx]
        episode_reward = 0

        for step in range(Config.MAX_STEPS):
            total_steps += 1

            # random action during initial exploration
            if total_steps < Config.START_TIMESTEPS:
                action = env.action_space.sample()
                action_source = "RANDOM"
            # learned action after exploration phase
            else:
                action = agent.select_action(np.array(state))
                action = (action + np.random.normal(0, max_action * 0.1, size=action_dim))
                action_source = "LEARNED"

            # debug info every 100 steps
            if step % 100 == 0:
                print(f"Ep{episode+1}, Step{step}: Action=[{action[0]:.3f}, {action[1]:.3f}], Source={action_source}, Total_steps={total_steps}")
            
            control_inputs = np.array([action, np.array([0.0, 0.0])])
            obs, reward, done, _ = env.step(control_inputs)
            
            # Additional debugging for steering patterns (after env.step)
            if step % 500 == 0:
                steering_direction = "HARD_RIGHT" if action[0] > 0.8 else "HARD_LEFT" if action[0] < -0.8 else "NORMAL"
                print(f"  Step {step}: Steering={steering_direction} ({action[0]:.3f}), Speed={action[1]:.3f}, Done={done}")

            # Custom reward shaping to encourage better racing behavior
            base_reward = reward  # Original time-based reward
            
            # Make speed absolutely mandatory - no reward if not moving
            if action[1] < 0.05:  # Very strict - must have some meaningful speed
                # Extremely heavy penalty for not moving - make it completely unviable
                shaped_reward = -2.0  # Much larger penalty to prevent zero-speed exploitation
                print(f"    ZERO SPEED EXPLOITATION PENALTY: speed={action[1]:.3f}, penalty={shaped_reward}")
            else:
                # Normal reward calculation only if moving
                # Penalize excessive turning (encourage straighter paths)
                turn_penalty = -abs(action[0]) * 0.02
                
                # Moderate penalty for consecutive hard turns (prevent circular driving)
                if hasattr(agent, 'last_action'):
                    if abs(action[0]) > 0.7 and abs(agent.last_action[0]) > 0.7:
                        # Both current and last action are hard turns
                        if action[0] * agent.last_action[0] > 0:  # Same direction
                            turn_penalty -= 0.05  # Moderate penalty for consecutive hard turns
                            
                        # Small extra penalty for extreme steering (near ±1.0)
                        if abs(action[0]) > 0.9:
                            turn_penalty -= 0.05 
                
                # Reward forward speed more strongly
                speed_reward = action[1] * 0.3 
                
                # Penalize repetitive actions (prevent getting stuck in loops)
                if hasattr(agent, 'last_action'):
                    action_diff = np.linalg.norm(action - agent.last_action)
                    diversity_reward = min(action_diff * 0.2, 0.1)  # Reward diverse actions more
                    
                    # Track if agent is stuck in repetitive patterns
                    if not hasattr(agent, 'action_history'):
                        agent.action_history = []
                    agent.action_history.append(action[0])  # Store steering
                    if len(agent.action_history) > 50:
                        agent.action_history.pop(0)  # Keep last 50 actions
                        
                    # If last 50 actions have very similar steering, moderately penalize
                    if len(agent.action_history) == 50:
                        steering_variance = np.var(agent.action_history)
                        if steering_variance < 0.01:  # Very repetitive steering
                            diversity_reward -= 0.2  # Moderate penalty for repetitive behavior
                            if step % 500 == 0:
                                print(f"  REPETITIVE STEERING DETECTED: variance={steering_variance:.4f}, penalty=-0.2")
                        
                        # Additional check for circular driving pattern
                        mean_steering = np.mean(agent.action_history)
                        if abs(mean_steering) > 0.8:  # Consistently turning hard in one direction
                            diversity_reward -= 0.5  # Moderate penalty for circular driving
                            if step % 500 == 0:
                                print(f"  CIRCULAR DRIVING DETECTED: mean_steering={mean_steering:.3f}, penalty=-0.5")
                else:
                    diversity_reward = 0
                
                # Bonus for completing full episodes (lap completion)
                completion_bonus = 0
                if done and step >= 950:
                    completion_bonus = 5.0
                    print(f"LAP COMPLETED! Bonus: {completion_bonus}")
                
                # Combined reward - only available if moving
                shaped_reward = base_reward + turn_penalty + speed_reward + diversity_reward + completion_bonus
            
            # Store last action for diversity calculation
            agent.last_action = action.copy()

            next_state = obs['scans'][ego_idx]
            replay_buffer.add(state, action, next_state, shaped_reward, float(done))

            state = next_state
            episode_reward += shaped_reward

            if total_steps >= Config.START_TIMESTEPS and step % 10 == 0:
                agent.train(replay_buffer)

            if done or step == Config.MAX_STEPS - 1:
                print(f"Episode: {episode+1}, Reward: {episode_reward:.2f}, Steps: {step+1}")
                break
            
    agent.save("models/td3_clean")

if __name__ == "__main__":
    main()
