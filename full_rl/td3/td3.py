from buffer import ReplayBuffer
from prioritized_buffer import PrioritizedReplayBuffer
from model import Actor
from model import Critic
from config import Config
import torch
import numpy as np
import torch.nn.functional as F

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    print("TensorBoard not available. Install with: pip install tensorboard")
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

# Default device - will be overridden when TD3 is initialized
device = torch.device("cpu")

def soft_update(source, target, tau):
    """Soft update of target network parameters"""
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)

class TD3:

    def __init__(self, state_dim, action_dim, max_action, training_device=None, log_dir="./data/logs", use_prioritized=False):
        # Set device - use provided device or default to global device
        if training_device is not None:
            self.device = training_device
        else:
            self.device = device
        
        # Initialize TensorBoard writer
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(log_dir)
        else:
            self.writer = None
        
        # Store dimensions for replay buffer initialization
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_prioritized = use_prioritized
        
        # Initialize replay buffer
        if use_prioritized:
            print("🎯 Using Prioritized Experience Replay")
            # Will be initialized in main.py when we know the exact dimensions
            self.replay_buffer = None
        else:
            print("📝 Using Standard Replay Buffer")
            self.replay_buffer = None
        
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

    def init_replay_buffer(self, state_dim, action_dim):
        """Initialize replay buffer with correct dimensions"""
        if self.use_prioritized:
            self.replay_buffer = PrioritizedReplayBuffer(
                state_dim=state_dim,
                action_dim=action_dim,
                max_size=int(1e6),
                alpha=0.6,      # Prioritization strength
                beta=0.4,       # Importance sampling (will increase to 1.0)
                beta_increment=0.0001  # How fast beta increases
            )
            print(f"✅ Prioritized replay buffer initialized: {state_dim}D state, {action_dim}D action")
        else:
            from buffer import ReplayBuffer
            self.replay_buffer = ReplayBuffer(state_dim, action_dim, int(1e6))
            print(f"✅ Standard replay buffer initialized: {state_dim}D state, {action_dim}D action")

    def select_action(self, state, step=0, max_steps=None):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()

        # Add annealed exploration noise
        noise = np.zeros_like(action)
        if max_steps is not None and max_steps > 0:
            # Anneal noise from 0.5 to 0.1 over training
            noise_scale = max(0.1, 0.5 * (1 - step / max_steps))
            noise[0] = np.random.normal(0, 0.1 * noise_scale)      # Steering noise
            noise[1] = np.random.normal(0, 0.34 * noise_scale)     # Speed noise (scaled for 6 m/s: 0.475 * 5/7 = 0.34)
            
            # Log noise scale periodically for monitoring
            if step % 10000 == 0 and self.writer is not None:
                self.writer.add_scalar('Training/Noise_Scale', noise_scale, step)
        else:
            # Fallback to constant noise if no annealing info provided
            noise[0] = np.random.normal(0, 0.1)     # Steering noise
            noise[1] = np.random.normal(0, 0.34)    # Speed noise (scaled for 6 m/s)

        action = action + noise
        # Clip steering and speed separately
        action[0] = np.clip(action[0], -0.8, 0.8)   # Steering
        action[1] = np.clip(action[1], 1.0, Config.MAX_SPEED)    # Speed
        return action


    def train(self, replay_buffer=None, batch_size=Config.BATCH_SIZE):
        if replay_buffer is None:
            replay_buffer = self.replay_buffer
            
        self.total_it += 1

        # Sample from replay buffer
        if self.use_prioritized:
            sample_result = replay_buffer.sample(batch_size)
            if sample_result is None:
                return {"critic_loss": 0, "actor_loss": 0, "td_error": 0}
            
            state, action, next_state, reward, not_done, idxs, weights = sample_result
            
            # Update beta for importance sampling
            replay_buffer.update_beta()
            
            # Convert to tensors
            state = torch.FloatTensor(state).to(self.device)
            action = torch.FloatTensor(action).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            not_done = torch.FloatTensor(not_done).to(self.device)
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            # Standard sampling - buffer already returns tensors on correct device
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)
            weights = torch.ones(batch_size).to(self.device)
            idxs = None
            
            # No need to convert - already tensors on correct device from ReplayBuffer.sample()

        # Print some done and not_done values for debugging every 1000 steps
        if self.total_it % 1000 == 0:
            
            # Log prioritized replay stats
            if self.use_prioritized:
                stats = replay_buffer.get_stats()

            # Log basic training stats to TensorBoard
            if self.writer:
                self.writer.add_scalar('Training/Reward_Mean', reward.mean().item(), self.total_it)
                self.writer.add_scalar('Training/Reward_Std', reward.std().item(), self.total_it)
                self.writer.add_scalar('Training/Episode_Done_Rate', (1 - not_done).mean().item(), self.total_it)
                
                if self.use_prioritized:
                    stats = replay_buffer.get_stats()
                    self.writer.add_scalar('PER/Beta', stats['beta'], self.total_it)
                    self.writer.add_scalar('PER/Max_Priority', stats['max_priority'], self.total_it)
                    self.writer.add_scalar('PER/Elite_Count', stats['elite_count'], self.total_it)
                    self.writer.add_scalar('PER/Buffer_Size', stats['size'], self.total_it)


        with torch.no_grad():
            # Target policy smoothing: Add noise to target actions for robustness
            noise = torch.zeros_like(action)
            noise[:, 0] = torch.randn_like(noise[:, 0]) * 0.1    # Steering noise (unchanged)
            noise[:, 1] = torch.randn_like(noise[:, 1]) * 0.375  # Speed noise (scaled for 6 m/s: 0.525 * 5/7 = 0.375)
            noise = noise.clamp(-Config.NOISE_CLIP, Config.NOISE_CLIP)

            # Target action with noise
            target_action = self.actor_target(next_state) + noise
            target_action[:, 0] = target_action[:, 0].clamp(-0.8, 0.8)
            target_action[:, 1] = target_action[:, 1].clamp(1.0, Config.MAX_SPEED)

            # Target Q
            target_Q1, target_Q2 = self.critic_target(next_state, target_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * Config.GAMMA * target_Q
            
            # CRITICAL: Clip target Q-values to prevent explosive overestimation
            # Based on reward analysis: per-step reward ~0.5-3.0, episodes ~500 steps
            # Theoretical max Q ~ 300 (infinite horizon), but empirical rewards suggest much lower
            # Tight clipping (50.0) prevents bootstrapping from inflated estimates
            target_Q = torch.clamp(target_Q, min=-20.0, max=50.0)


        # Critic update with Huber loss (more stable than MSE for outliers)
        current_Q1, current_Q2 = self.critic(state, action)
        
        # Compute TD errors for priority updates (CRITICAL FIX: Use only Q1 to match actor loss)
        with torch.no_grad():
            # FIXED: TD error should match what the actor is optimizing against (Q1 only)
            td_errors = torch.abs(target_Q - current_Q1).detach().cpu().numpy().flatten()
            
        # Weighted loss for importance sampling
        if self.use_prioritized:
            # Proper weighted mean: (w * loss).sum() / w.sum(), and ensure shapes match
            w = weights.view(-1, 1)
            l1_q1 = F.smooth_l1_loss(current_Q1, target_Q, reduction='none')
            l1_q2 = F.smooth_l1_loss(current_Q2, target_Q, reduction='none')
            critic_loss_q1 = (w * l1_q1).sum() / (w.sum() + 1e-8)
            critic_loss_q2 = (w * l1_q2).sum() / (w.sum() + 1e-8)
            critic_loss = critic_loss_q1 + critic_loss_q2
        else:
            critic_loss = F.smooth_l1_loss(current_Q1, target_Q) + F.smooth_l1_loss(current_Q2, target_Q)

        # Print Q-values and critic loss for debugging every 500 steps
        if self.total_it % 500 == 0:

            # Log to TensorBoard
            if self.writer:
                # Q-value analysis
                self.writer.add_scalar('Critic/Q1_Mean', current_Q1.mean().item(), self.total_it)
                self.writer.add_scalar('Critic/Q2_Mean', current_Q2.mean().item(), self.total_it)
                self.writer.add_scalar('Critic/Q1_Std', current_Q1.std().item(), self.total_it)
                self.writer.add_scalar('Critic/Q2_Std', current_Q2.std().item(), self.total_it)
                self.writer.add_scalar('Critic/Target_Q_Mean', target_Q.mean().item(), self.total_it)
                self.writer.add_scalar('Critic/Target_Q_Std', target_Q.std().item(), self.total_it)
                
                # Q-value clipping statistics
                # Compute unclipped target Q for comparison
                with torch.no_grad():
                    target_Q1_unc, target_Q2_unc = self.critic_target(next_state, target_action)
                    target_Q_unclipped = torch.min(target_Q1_unc, target_Q2_unc)
                    target_Q_unclipped = reward + not_done * Config.GAMMA * target_Q_unclipped
                    
                    clip_upper_pct = (target_Q_unclipped > 50.0).float().mean().item() * 100
                    clip_lower_pct = (target_Q_unclipped < -20.0).float().mean().item() * 100
                    
                    self.writer.add_scalar('Critic/Q_Clipping_Upper_Pct', clip_upper_pct, self.total_it)
                    self.writer.add_scalar('Critic/Q_Clipping_Lower_Pct', clip_lower_pct, self.total_it)
                    self.writer.add_scalar('Critic/Target_Q_Unclipped_Mean', target_Q_unclipped.mean().item(), self.total_it)
                
                # TD Error analysis (FIXED: consistent with PER computation - Q1 only)
                td_error = torch.abs(target_Q - current_Q1).mean()
                self.writer.add_scalar('Critic/TD_Error', td_error.item(), self.total_it)
                
                # Q-value histograms
                self.writer.add_histogram('Critic/Q1_Distribution', current_Q1, self.total_it)
                self.writer.add_histogram('Critic/Q2_Distribution', current_Q2, self.total_it)
                self.writer.add_histogram('Critic/Target_Q_Distribution', target_Q, self.total_it)
            
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # Update priorities with TD errors
        if self.use_prioritized and idxs is not None:
            replay_buffer.update_priorities(idxs, td_errors)
        
        # SAFEGUARD: Gradient clipping to prevent TD error explosion
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        
        # Track critic loss for safeguards
        self.last_critic_loss = critic_loss.item()
        
        if self.total_it % 500 == 0:

            # Log critic training metrics to TensorBoard
            if self.writer:
                self.writer.add_scalar('Training/Critic_Loss', critic_loss.item(), self.total_it)
                self.writer.add_scalar('Training/Critic_Grad_Norm', critic_grad_norm, self.total_it)
                
                # Log PER-specific metrics if using prioritized replay
                if self.use_prioritized:
                    self.writer.add_scalar('PER/TD_Error_Mean', td_errors.mean(), self.total_it)
                    self.writer.add_scalar('PER/TD_Error_Max', td_errors.max(), self.total_it)
                    self.writer.add_scalar('PER/Weight_Range_Min', weights.min().item(), self.total_it)
                    self.writer.add_scalar('PER/Weight_Range_Max', weights.max().item(), self.total_it)
        
        self.critic_optimizer.step()

        # Delayed policy updates
        if self.total_it % Config.POLICY_FREQ == 0:
            # Compute actor loss - Use Q1 only as per TD3 paper (PER weights NOT applied to actor)
            actor_actions = self.actor(state)
            actor_loss = -self.critic.Q1(state, actor_actions).mean()  # Standard TD3 - no PER weights
            
            # Print actor loss for debugging every policy update
            if self.total_it % (Config.POLICY_FREQ * 250) == 0:  # Every 250 policy updates (500 steps if POLICY_FREQ=2)

                # Log to TensorBoard
                if self.writer:
                    self.writer.add_scalar('Training/Actor_Loss', actor_loss.item(), self.total_it)
                    
                    # Action distribution analysis (same as terminal output)
                    self.writer.add_scalar('Policy/Steering_Mean', actor_actions[:, 0].mean().item(), self.total_it)
                    self.writer.add_scalar('Policy/Steering_Std', actor_actions[:, 0].std().item(), self.total_it)
                    self.writer.add_scalar('Policy/Speed_Mean', actor_actions[:, 1].mean().item(), self.total_it)
                    self.writer.add_scalar('Policy/Speed_Std', actor_actions[:, 1].std().item(), self.total_it)
                    
                    # Action histograms
                    self.writer.add_histogram('Policy/Steering_Distribution', actor_actions[:, 0], self.total_it)
                    self.writer.add_histogram('Policy/Speed_Distribution', actor_actions[:, 1], self.total_it)

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            
            # Monitor gradient norms for actor (do this BEFORE clipping to see real norms)
            if self.total_it % (Config.POLICY_FREQ * 250) == 0:
                # Get gradient norm before clipping
                total_norm = 0
                for p in self.actor.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                raw_grad_norm = total_norm ** (1. / 2)
                
                # Now clip gradients
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
                #print(f"[TD3 Debug] Step {self.total_it} | Actor grad norm (raw): {raw_grad_norm:.6f}, (clipped): {actor_grad_norm:.6f}")
                
                # Log to TensorBoard
                if self.writer:
                    self.writer.add_scalar('Training/Actor_Grad_Norm', actor_grad_norm, self.total_it)
                    self.writer.add_scalar('Training/Actor_Grad_Norm_Raw', raw_grad_norm, self.total_it)
                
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
            
        # Return training metrics
        metrics = {
            "critic_loss": critic_loss.item(),
            "td_error_mean": td_errors.mean() if self.use_prioritized else 0,
            "td_error_max": td_errors.max() if self.use_prioritized else 0
        }
        
        if self.total_it % Config.POLICY_FREQ == 0:
            metrics["actor_loss"] = actor_loss.item()
        else:
            metrics["actor_loss"] = 0
            
        if self.use_prioritized:
            stats = self.replay_buffer.get_stats() if self.replay_buffer else {}
            metrics.update({
                "beta": stats.get('beta', 0),
                "max_priority": stats.get('max_priority', 0),
                "elite_count": stats.get('elite_count', 0)
            })
        
        return metrics


    def log_episode_metrics(self, episode_reward, episode_length, episode_num, success_rate=None):
        """Log episode-level metrics to TensorBoard"""
        if self.writer:
            self.writer.add_scalar('Episode/Reward', episode_reward, episode_num)
            self.writer.add_scalar('Episode/Length', episode_length, episode_num)
            self.writer.add_scalar('Episode/Average_Reward_Per_Step', episode_reward / max(episode_length, 1), episode_num)
            
            if success_rate is not None:
                self.writer.add_scalar('Episode/Success_Rate', success_rate, episode_num)
    
    def log_evaluation_metrics(self, eval_rewards, eval_lengths, episode_num):
        """Log evaluation metrics to TensorBoard"""
        if self.writer and len(eval_rewards) > 0:
            mean_reward = np.mean(eval_rewards)
            std_reward = np.std(eval_rewards)
            mean_length = np.mean(eval_lengths)
            
            self.writer.add_scalar('Evaluation/Mean_Reward', mean_reward, episode_num)
            self.writer.add_scalar('Evaluation/Std_Reward', std_reward, episode_num)
            self.writer.add_scalar('Evaluation/Mean_Episode_Length', mean_length, episode_num)
            
            # Add histogram of evaluation rewards
            self.writer.add_histogram('Evaluation/Reward_Distribution', np.array(eval_rewards), episode_num)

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
    
    def close(self):
        """Close TensorBoard writer"""
        if self.writer:
            self.writer.close()
            print("TensorBoard writer closed")