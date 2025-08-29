from buffer import ReplayBuffer
from model import Actor
from model import Critic
from config import Config
import torch
import numpy as np
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def soft_update(source, target, tau):
    """Soft update of target network parameters"""
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)

class TD3:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # CRITICAL FIX: Selective weight decay - exclude final layer to preserve ultra-conservative initialization
        actor_params_with_decay = []
        actor_params_no_decay = []
        for name, param in self.actor.named_parameters():
            if 'l6' in name:  # Final layer (l6) - no weight decay
                actor_params_no_decay.append(param)
            else:  # All other layers - apply weight decay
                actor_params_with_decay.append(param)
        
        self.actor_optimizer = torch.optim.Adam([
            {'params': actor_params_with_decay, 'weight_decay': 1e-6},
            {'params': actor_params_no_decay, 'weight_decay': 0.0}
        ], lr=Config.ACTOR_LR)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=Config.CRITIC_LR, weight_decay=1e-6)

        self.max_action = max_action
        self.total_it = 0

    '''
    def select_action(self, state):
        # No longer need eval/train switching since we removed BatchNorm
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()
        return action

    '''

    # with linear noise decay
    def select_action(self, state, timestep):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()

        # Decaying exploration noise (only for steering)
        max_noise = 0.15 
        min_noise = 0.05                               # don’t go to 0 → avoids stuck policy
        decay_steps = Config.PHASE1_STEPS              # how long to decay
        noise_scale = max(min_noise, max_noise * (1 - timestep / decay_steps))

        noise = np.zeros_like(action)
        noise[0] = np.random.normal(0, noise_scale)  # Only add noise to steering

        action = action + noise
        # Clip steering and speed separately
        action[0] = np.clip(action[0], -0.8, 0.8)   # Steering
        action[1] = np.clip(action[1], 1.0, 6.0)    # Speed
        return action

    def train(self, replay_buffer, batch_size=Config.BATCH_SIZE):
        self.total_it += 1

        # Sample replay buffer
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        # Move all tensors to the correct device
        state = torch.FloatTensor(state).to(device)
        action = torch.FloatTensor(action).to(device)
        next_state = torch.FloatTensor(next_state).to(device)
        reward = torch.FloatTensor(reward).to(device)
        not_done = torch.FloatTensor(not_done).to(device)

        with torch.no_grad():
            # Decaying target policy noise
            max_policy_noise = Config.POLICY_NOISE  # e.g. 0.1
            min_policy_noise = 0.01
            decay_steps = Config.PHASE1_STEPS
            current_policy_noise = max(
                min_policy_noise,
                max_policy_noise * (1 - self.total_it / decay_steps)
            )

            noise = (torch.randn_like(action) * current_policy_noise).clamp(
                -Config.NOISE_CLIP, Config.NOISE_CLIP
            )

            # Target action
            next_action = (
                self.actor_target(next_state) + noise
            ).clamp(-self.max_action, self.max_action)

            # Target Q-value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * Config.GAMMA * target_Q

        # Critic update
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=5.0)
        self.critic_optimizer.step()

        # Delayed policy updates
        if self.total_it % Config.POLICY_FREQ == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            self.actor_optimizer.step()

            # Soft update of target networks
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(Config.TAU * param.data + (1 - Config.TAU) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(Config.TAU * param.data + (1 - Config.TAU) * target_param.data)


    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor.pth")
        torch.save(self.actor_target.state_dict(), filename + "_actor_target.pth")
        torch.save(self.critic.state_dict(), filename + "_critic.pth")
        torch.save(self.critic_target.state_dict(), filename + "_critic_target.pth")