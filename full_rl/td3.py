from buffer import ReplayBuffer
from model import Actor
from model import Critic
from config import Config
import torch
import numpy as np
import torch.nn.functional as F

# Default device - will be overridden when TD3 is initialized
device = torch.device("cpu")

def soft_update(source, target, tau):
    """Soft update of target network parameters"""
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)

class TD3:

    def __init__(self, state_dim, action_dim, max_action, training_device=None):
        # Set device - use provided device or default to global device
        if training_device is not None:
            self.device = training_device
        else:
            self.device = device
        
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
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

        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=Config.CRITIC_LR, weight_decay=1e-6)

        self.max_action = max_action
        self.total_it = 0

    '''
    def select_action(self, state):
        # No longer need eval/train switching since we removed BatchNorm
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()
        return action

    '''

        # with adaptive noise 
    def select_action(self, state, timestep, noise_scale=None):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()

        # Use provided noise scale or default decay
        if noise_scale is None:
            # Default decaying exploration noise
            max_noise = 0.15 
            min_noise = 0.05
            decay_steps = 4500000
            noise_scale = max(min_noise, max_noise * (1 - timestep / decay_steps))
        
        noise = np.zeros_like(action)
        noise[0] = np.random.normal(0, noise_scale)  # Adaptive noise to steering

        action = action + noise
        # Clip steering and speed separately
        action[0] = np.clip(action[0], -0.8, 0.8)   # Steering
        action[1] = np.clip(action[1], 1.0, 6.0)    # Speed
        return action


    def train(self, replay_buffer, batch_size=Config.BATCH_SIZE):
        self.total_it += 1

        # Sample replay buffer
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        # Print some done and not_done values for debugging every 1000 steps
        if self.total_it % 1000 == 0:
            print(f"[TD3 Debug] Step {self.total_it} | not_done sample:", not_done[:5].flatten().cpu().numpy())
            print(f"[TD3 Debug] Step {self.total_it} | reward sample:", reward[:5].flatten().cpu().numpy())

        # Move all tensors to the correct device
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        not_done = torch.FloatTensor(not_done).to(self.device)

        with torch.no_grad():
            # Proper TD3 target policy noise (applied to all action dimensions)
            noise = (torch.randn_like(action) * Config.POLICY_NOISE).clamp(
                -Config.NOISE_CLIP, Config.NOISE_CLIP
            )

            # Target action with properly clipped noise
            target_action = self.actor_target(next_state) + noise
            target_action[:, 0] = target_action[:, 0].clamp(-0.8, 0.8)  # Steering
            target_action[:, 1] = target_action[:, 1].clamp(1.0, 6.0)   # Speed



            # Target Q-value
            target_Q1, target_Q2 = self.critic_target(next_state, target_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * Config.GAMMA * target_Q

        # Critic update with Huber loss (more stable than MSE for outliers)
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.smooth_l1_loss(current_Q1, target_Q) + F.smooth_l1_loss(current_Q2, target_Q)

        # Print Q-values and critic loss for debugging every 500 steps
        if self.total_it % 500 == 0:
            print(f"[TD3 Debug] Step {self.total_it} | Q1 mean: {current_Q1.mean().item():.3f}, Q2 mean: {current_Q2.mean().item():.3f}")
            print(f"[TD3 Debug] Step {self.total_it} | Target Q mean: {target_Q.mean().item():.3f}, std: {target_Q.std().item():.3f}")
            print(f"[TD3 Debug] Step {self.total_it} | Critic loss: {critic_loss.item():.6f}")
            print(f"[TD3 Debug] Step {self.total_it} | Q1 range: [{current_Q1.min().item():.1f}, {current_Q1.max().item():.1f}]")
            print(f"[TD3 Debug] Step {self.total_it} | Q2 range: [{current_Q2.min().item():.1f}, {current_Q2.max().item():.1f}]")
            
            # Check for potential explosions
            if current_Q1.max().item() > 1e6 or current_Q2.max().item() > 1e6:
                print(f"[TD3 WARNING] Q-values exploding! Q1_max: {current_Q1.max().item()}, Q2_max: {current_Q2.max().item()}")
            if critic_loss.item() > 1e6:
                print(f"[TD3 WARNING] Critic loss exploding! Loss: {critic_loss.item()}")

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # SAFEGUARD: Gradient clipping and tracking
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)  # More aggressive clipping
        
        # Track critic loss for safeguards
        self.last_critic_loss = critic_loss.item()
        
        if self.total_it % 500 == 0:
            print(f"[TD3 Debug] Step {self.total_it} | Critic grad norm: {critic_grad_norm:.6f}")
            print(f"[TD3 Debug] Step {self.total_it} | Critic loss: {critic_loss.item():.6f}")
            print(f"[TD3 Debug] Step {self.total_it} | Q1 range: [{current_Q1.min().item():.1f}, {current_Q1.max().item():.1f}]")
            print(f"[TD3 Debug] Step {self.total_it} | Q2 range: [{current_Q2.min().item():.1f}, {current_Q2.max().item():.1f}]")
            
            # Check for potential explosions
            if current_Q1.max().item() > 1e6 or current_Q2.max().item() > 1e6:
                print(f"[TD3 WARNING] Q-values exploding! Q1_max: {current_Q1.max().item()}, Q2_max: {current_Q2.max().item()}")
            if critic_loss.item() > 2.0:  # Lower threshold
                print(f"[TD3 WARNING] High critic loss! Loss: {critic_loss.item()}")
            if critic_grad_norm > 5.0:  # Lower threshold  
                print(f"[TD3 WARNING] Large critic gradients detected! Norm: {critic_grad_norm}")
        
        self.critic_optimizer.step()

        # Delayed policy updates
        if self.total_it % Config.POLICY_FREQ == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

            # Print actor loss for debugging every policy update
            if self.total_it % (Config.POLICY_FREQ * 250) == 0:  # Every 250 policy updates (500 steps if POLICY_FREQ=2)
                print(f"[TD3 Debug] Step {self.total_it} | Actor loss: {actor_loss.item():.6f}")
                
                # Check for potential explosions
                if abs(actor_loss.item()) > 1e6:
                    print(f"[TD3 WARNING] Actor loss exploding! Loss: {actor_loss.item()}")
                
                # Monitor action statistics
                sample_actions = self.actor(state[:32])  # Sample of 32 actions
                print(f"[TD3 Debug] Step {self.total_it} | Action stats - Steer mean: {sample_actions[:, 0].mean().item():.3f}, std: {sample_actions[:, 0].std().item():.3f}")
                print(f"[TD3 Debug] Step {self.total_it} | Action stats - Speed mean: {sample_actions[:, 1].mean().item():.3f}, std: {sample_actions[:, 1].std().item():.3f}")

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            
            # Monitor gradient norms for actor
            if self.total_it % (Config.POLICY_FREQ * 250) == 0:
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
                print(f"[TD3 Debug] Step {self.total_it} | Actor grad norm: {actor_grad_norm:.6f}")
                if actor_grad_norm > 25.0:
                    print(f"[TD3 WARNING] Large actor gradients detected! Norm: {actor_grad_norm}")
            else:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
            
            self.actor_optimizer.step()

            # Soft update of target networks
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(Config.TAU * param.data + (1 - Config.TAU) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(Config.TAU * param.data + (1 - Config.TAU) * target_param.data)
            
            # Monitor target network updates
            if self.total_it % (Config.POLICY_FREQ * 500) == 0:  # Every 500 policy updates
                print(f"[TD3 Debug] Step {self.total_it} | Target networks updated with TAU={Config.TAU}")
                
        # Additional monitoring every 1000 steps regardless of policy updates
        if self.total_it % 1000 == 0:
            print(f"[TD3 Debug] Step {self.total_it} | Training summary complete")
            print("-" * 60)


    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor.pth")
        torch.save(self.actor_target.state_dict(), filename + "_actor_target.pth")
        torch.save(self.critic.state_dict(), filename + "_critic.pth")
        torch.save(self.critic_target.state_dict(), filename + "_critic_target.pth")

    def load(self, filename):
        """Load model weights from checkpoint files."""
        self.actor.load_state_dict(torch.load(filename + "_actor.pth", map_location=device))
        self.actor_target.load_state_dict(torch.load(filename + "_actor_target.pth", map_location=device))
        self.critic.load_state_dict(torch.load(filename + "_critic.pth", map_location=device))
        self.critic_target.load_state_dict(torch.load(filename + "_critic_target.pth", map_location=device))
        print(f"Loaded TD3 model from {filename}")