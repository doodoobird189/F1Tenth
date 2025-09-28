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

    def __init__(self, state_dim, action_dim, max_action, training_device=None, log_dir="./logs", use_prioritized=False):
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

    '''
    def select_action(self, state):
        # No longer need eval/train switching since we removed BatchNorm
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()
        return action

    '''

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()

        # Add constant exploration noise to steering only
        noise = np.zeros_like(action)
        noise[0] = np.random.normal(0, 0.1)  # Steering noise (unchanged)
        noise[1] = np.random.normal(0, 0.42) # Speed noise (increased from 0.3 to 0.42 for 8 m/s max)

        action = action + noise
        # Clip steering and speed separately
        action[0] = np.clip(action[0], -0.8, 0.8)   # Steering
        action[1] = np.clip(action[1], 1.0, 8.0)    # Speed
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
            #print(f"[TD3 Debug] Step {self.total_it} | not_done sample:", not_done[:5].flatten().cpu().numpy())
            #print(f"[TD3 Debug] Step {self.total_it} | reward sample:", reward[:5].flatten().cpu().numpy())
            
            # Log prioritized replay stats
            if self.use_prioritized:
                stats = replay_buffer.get_stats()
                #print(f"[PER Debug] Step {self.total_it} | Buffer size: {stats['size']}, Beta: {stats['beta']:.3f}")
                #print(f"[PER Debug] Step {self.total_it} | Elite count: {stats['elite_count']}, Max priority: {stats['max_priority']:.3f}")
            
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

        # Move all tensors to the correct device (already done above)
        # state = torch.FloatTensor(state).to(self.device)
        # action = torch.FloatTensor(action).to(self.device)
        # next_state = torch.FloatTensor(next_state).to(self.device)
        # reward = torch.FloatTensor(reward).to(self.device)
        # not_done = torch.FloatTensor(not_done).to(self.device)

        with torch.no_grad():
            # FIXED: Use proportionally scaled noise values for 8 m/s max speed
            noise = torch.zeros_like(action)
            noise[:, 0] = torch.randn_like(noise[:, 0]) * 0.1   # Steering noise (unchanged)
            noise[:, 1] = torch.randn_like(noise[:, 1]) * 0.42  # Speed noise (scaled from 0.3 to 0.42 for 8 m/s)
            noise = noise.clamp(-Config.NOISE_CLIP, Config.NOISE_CLIP)

            # Target action with noise
            target_action = self.actor_target(next_state) + noise
            target_action[:, 0] = target_action[:, 0].clamp(-0.8, 0.8)
            target_action[:, 1] = target_action[:, 1].clamp(1.0, 8.0)

            # Target Q
            target_Q1, target_Q2 = self.critic_target(next_state, target_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * Config.GAMMA * target_Q


        # Critic update with Huber loss (more stable than MSE for outliers)
        current_Q1, current_Q2 = self.critic(state, action)
        
        # Compute TD errors for priority updates (CRITICAL FIX: Use only Q1 to match actor loss)
        with torch.no_grad():
            # FIXED: TD error should match what the actor is optimizing against (Q1 only)
            td_errors = torch.abs(target_Q - current_Q1).detach().cpu().numpy().flatten()
            
            # Let PER work naturally without artificial TD error capping
            # td_errors = np.clip(td_errors, 0, 10.0)  # REMOVED for stability
        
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
            '''
            print(f"[TD3 Debug] Step {self.total_it} | Q1 mean: {current_Q1.mean().item():.3f}, Q2 mean: {current_Q2.mean().item():.3f}")
            print(f"[TD3 Debug] Step {self.total_it} | Target Q mean: {target_Q.mean().item():.3f}, std: {target_Q.std().item():.3f}")
            print(f"[TD3 Debug] Step {self.total_it} | Critic loss: {critic_loss.item():.6f}")
            print(f"[TD3 Debug] Step {self.total_it} | Q1 range: [{current_Q1.min().item():.1f}, {current_Q1.max().item():.1f}]")
            print(f"[TD3 Debug] Step {self.total_it} | Q2 range: [{current_Q2.min().item():.1f}, {current_Q2.max().item():.1f}]")
            
            if self.use_prioritized:
                print(f"[TD3 Debug] Step {self.total_it} | TD error mean: {td_errors.mean():.6f}, max: {td_errors.max():.6f}")
                print(f"[TD3 Debug] Step {self.total_it} | Weight range: [{weights.min().item():.3f}, {weights.max().item():.3f}]")
            
            '''
            # Log to TensorBoard
            if self.writer:
                # Q-value analysis
                self.writer.add_scalar('Critic/Q1_Mean', current_Q1.mean().item(), self.total_it)
                self.writer.add_scalar('Critic/Q2_Mean', current_Q2.mean().item(), self.total_it)
                self.writer.add_scalar('Critic/Q1_Std', current_Q1.std().item(), self.total_it)
                self.writer.add_scalar('Critic/Q2_Std', current_Q2.std().item(), self.total_it)
                self.writer.add_scalar('Critic/Target_Q_Mean', target_Q.mean().item(), self.total_it)
                self.writer.add_scalar('Critic/Target_Q_Std', target_Q.std().item(), self.total_it)
                
                # TD Error analysis (FIXED: consistent with PER computation - Q1 only)
                td_error = torch.abs(target_Q - current_Q1).mean()
                self.writer.add_scalar('Critic/TD_Error', td_error.item(), self.total_it)
                
                # Q-value histograms
                self.writer.add_histogram('Critic/Q1_Distribution', current_Q1, self.total_it)
                self.writer.add_histogram('Critic/Q2_Distribution', current_Q2, self.total_it)
                self.writer.add_histogram('Critic/Target_Q_Distribution', target_Q, self.total_it)
            
            '''
            # Check for potential explosions
            if current_Q1.max().item() > 1e6 or current_Q2.max().item() > 1e6:
                print(f"[TD3 WARNING] Q-values exploding! Q1_max: {current_Q1.max().item()}, Q2_max: {current_Q2.max().item()}")
            if critic_loss.item() > 1e6:
                print(f"[TD3 WARNING] Critic loss exploding! Loss: {critic_loss.item()}")
            '''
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
            '''
            print(f"[TD3 Debug] Step {self.total_it} | Critic grad norm: {critic_grad_norm:.6f}")
            print(f"[TD3 Debug] Step {self.total_it} | Critic loss: {critic_loss.item():.6f}")
            print(f"[TD3 Debug] Step {self.total_it} | Q1 range: [{current_Q1.min().item():.1f}, {current_Q1.max().item():.1f}]")
            print(f"[TD3 Debug] Step {self.total_it} | Q2 range: [{current_Q2.min().item():.1f}, {current_Q2.max().item():.1f}]")
            '''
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
            
            '''
            # Check for potential explosions
            if current_Q1.max().item() > 1e6 or current_Q2.max().item() > 1e6:
                print(f"[TD3 WARNING] Q-values exploding! Q1_max: {current_Q1.max().item()}, Q2_max: {current_Q2.max().item()}")
            if critic_loss.item() > 2.0:  # Lower threshold
                print(f"[TD3 WARNING] High critic loss! Loss: {critic_loss.item()}")
            if critic_grad_norm > 5.0:  # Lower threshold  
                print(f"[TD3 WARNING] Large critic gradients detected! Norm: {critic_grad_norm}")
                '''
        
        self.critic_optimizer.step()

        # Delayed policy updates
        if self.total_it % Config.POLICY_FREQ == 0:
            # Compute actor loss - Use Q1 only as per TD3 paper (PER weights NOT applied to actor)
            actor_actions = self.actor(state)
            actor_loss = -self.critic.Q1(state, actor_actions).mean()  # Standard TD3 - no PER weights
            
            # Print actor loss for debugging every policy update
            if self.total_it % (Config.POLICY_FREQ * 250) == 0:  # Every 250 policy updates (500 steps if POLICY_FREQ=2)
                '''
                print(f"[TD3 Debug] Step {self.total_it} | Actor loss: {actor_loss.item():.6f}")
                
                # Check for potential explosions
                if abs(actor_loss.item()) > 1e6:
                    print(f"[TD3 WARNING] Actor loss exploding! Loss: {actor_loss.item()}")
                
                # Monitor action statistics (reuse actor_actions for efficiency)
                print(f"[TD3 Debug] Step {self.total_it} | Action stats - Steer mean: {actor_actions[:, 0].mean().item():.3f}, std: {actor_actions[:, 0].std().item():.3f}")
                print(f"[TD3 Debug] Step {self.total_it} | Action stats - Speed mean: {actor_actions[:, 1].mean().item():.3f}, std: {actor_actions[:, 1].std().item():.3f}")
                '''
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
            
            '''
            # Monitor target network updates
            if self.total_it % (Config.POLICY_FREQ * 500) == 0:  # Every 500 policy updates
                print(f"[TD3 Debug] Step {self.total_it} | Target networks updated with TAU={Config.TAU}")
            '''
            '''
        # Additional monitoring every 1000 steps regardless of policy updates
        if self.total_it % 1000 == 0:
            print(f"[TD3 Debug] Step {self.total_it} | Training summary complete")
            print("-" * 60)
        '''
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