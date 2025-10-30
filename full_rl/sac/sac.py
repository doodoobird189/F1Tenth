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

# Replace your existing SAC class with this one (keep your imports & helper functions)
class SAC:
    """
    Soft Actor-Critic (SAC) implementation for F1TENTH racing.

    REQUIREMENT / ASSUMPTION about Actor class:
      - Actor(state) : legacy deterministic call returning action (optional fallback)
      - Preferred: Actor.sample(state) -> (action, log_pi, mean)
          where:
             action : sampled action (tensor, shape [B, action_dim])
             log_pi : log probability of sampled action (tensor, shape [B, 1])
             mean   : mean action (tensor, shape [B, action_dim]) useful for evaluation
      - If your Actor does not implement `sample`, the code falls back to treating actor(state)
        as deterministic and uses a small Gaussian for exploration in select_action only.
    """
    def __init__(self, state_dim, action_dim, max_action, training_device=None, log_dir="./data/logs", use_prioritized=False):
        # Device
        self.device = training_device if training_device is not None else device

        # TensorBoard writer
        self.writer = SummaryWriter(log_dir) if TENSORBOARD_AVAILABLE else None

        # dims
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_prioritized = use_prioritized

        # Replay buffer will be set with init_replay_buffer
        self.replay_buffer = None

        # Actor (stochastic policy)
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)

        # Actor optimizer: selective weight decay as in original
        actor_params_with_decay = []
        actor_params_no_decay = []
        for name, param in self.actor.named_parameters():
            if 'fc.4' in name:
                actor_params_no_decay.append(param)
            else:
                actor_params_with_decay.append(param)

        self.actor_optimizer = torch.optim.Adam([
            {'params': actor_params_with_decay, 'weight_decay': 1e-6},
            {'params': actor_params_no_decay, 'weight_decay': 0.0}
        ], lr=Config.ACTOR_LR)

        # Critics (two Q networks)
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=Config.CRITIC_LR, weight_decay=1e-6)

        # Entropy (alpha) automatic tuning
        # Adjusted target entropy for balanced exploration in racing environment
        # Default: -action_dim = -2.0 (aggressive, low exploration)
        # Adjusted: -action_dim * 0.5 = -1.0 (balanced exploration/exploitation)
        self.target_entropy = -float(action_dim) * 0.5  # More exploration than default
        
        # ⚠️ CRITICAL FIX: Initialize log_alpha closer to target to speed up convergence
        # Target entropy = -1.0 requires alpha ≈ 0.10 → log(0.10) ≈ -2.3
        # Starting from log_alpha = -2.3 instead of 0.0 helps converge faster
        # (Old value: 0.0 → alpha=1.0, too exploratory. New: -2.3 → alpha=0.10, balanced)
        self.log_alpha = torch.tensor([-2.3], requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=Config.ALPHA_LR)

        self.max_action = max_action
        self.total_it = 0

        # bookkeeping
        self.last_critic_loss = 0.0
        self.last_actor_loss = 0.0
        self.last_alpha_loss = 0.0
        self.last_entropy = 0.0

    def init_replay_buffer(self, state_dim, action_dim):
        """Initialize replay buffer with correct dimensions"""
        if self.use_prioritized:
            print("🎯 Using Prioritized Experience Replay")
            self.replay_buffer = PrioritizedReplayBuffer(
                state_dim=state_dim,
                action_dim=action_dim,
                max_size=int(1e6),
                alpha=0.6,
                beta=0.4,
                beta_increment=0.0001
            )
            print(f"✅ Prioritized replay buffer initialized: {state_dim}D state, {action_dim}D action")
        else:
            print("📝 Using Standard Replay Buffer")
            self.replay_buffer = ReplayBuffer(state_dim, action_dim, int(1e6))
            print(f"✅ Standard replay buffer initialized: {state_dim}D state, {action_dim}D action")

    def select_action(self, state, evaluate=False):
        """
        Select action from policy.
        - If actor implements sample(state) -> (action, log_pi, mean), we use it.
        - If evaluate=True, we use mean (deterministic).
        - Otherwise, we sample from the policy (no manual additive Gaussian noise needed).
        """
        # Handle state tensor creation with device compatibility
        if isinstance(state, torch.Tensor):
            state_tensor = state.reshape(1, -1).to(self.device)
        else:
            state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            # Preferred API: actor.sample(state) -> action, log_pi, mean
            if hasattr(self.actor, "sample"):
                action_sampled, log_pi, mean = self.actor.sample(state_tensor)
                if evaluate:
                    action = mean.cpu().numpy().flatten()
                else:
                    action = action_sampled.cpu().numpy().flatten()
            else:
                # Fallback to older deterministic actor API
                action = self.actor(state_tensor).cpu().data.numpy().flatten()
                if not evaluate:
                    # small exploration only as a fallback; prefer implementing actor.sample()
                    action += np.random.normal(0, 0.05, size=action.shape)

        # Clip to action bounds (user-specified)
        action[0] = np.clip(action[0], -0.8, 0.8)   # Steering
        action[1] = np.clip(action[1], 1.0, 8.0)    # Speed
        return action

    def train(self, replay_buffer=None, batch_size=Config.BATCH_SIZE):
        if replay_buffer is None:
            replay_buffer = self.replay_buffer

        if replay_buffer is None:
            # Nothing to train on yet
            return {"critic_loss": 0, "actor_loss": 0, "alpha_loss": 0, "alpha": 0, "entropy": 0}

        self.total_it += 1

        # ---------- Sample from replay ----------
        if self.use_prioritized:
            sample_result = replay_buffer.sample(batch_size)
            if sample_result is None:
                return {"critic_loss": 0, "actor_loss": 0, "alpha_loss": 0, "alpha": 0, "entropy": 0}
            state, action, next_state, reward, not_done, idxs, weights = sample_result
            replay_buffer.update_beta()
            # Handle weights tensor creation with device compatibility
            if isinstance(weights, torch.Tensor):
                weights = weights.to(self.device).view(-1, 1)
            else:
                weights = torch.FloatTensor(weights).to(self.device).view(-1, 1)
            idxs_for_update = idxs
        else:
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)
            weights = torch.ones((batch_size, 1), device=self.device)
            idxs_for_update = None

        # tensors - handle device compatibility
        if isinstance(state, torch.Tensor):
            # Already tensors from buffer
            state = state.to(self.device)
            action = action.to(self.device)
            next_state = next_state.to(self.device)
            reward = reward.to(self.device).unsqueeze(1) if reward.dim() == 1 else reward.to(self.device)
            not_done = not_done.to(self.device).unsqueeze(1) if not_done.dim() == 1 else not_done.to(self.device)
        else:
            # Convert from numpy arrays
            state = torch.FloatTensor(state).to(self.device)
            action = torch.FloatTensor(action).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device).unsqueeze(1)
            not_done = torch.FloatTensor(not_done).to(self.device).unsqueeze(1)

        # ---------- get current alpha ----------
        alpha = self.log_alpha.exp()

        # ========== Critic update ==========
        with torch.no_grad():
            # Sample next actions from policy and get log_pi for entropy
            if hasattr(self.actor, "sample"):
                next_actions, next_log_pi, _ = self.actor.sample(next_state)
            else:
                # fallback: deterministic actor (no logprob available)
                next_actions = self.actor(next_state)
                next_log_pi = torch.zeros((batch_size, 1), device=self.device)

            # Optional target smoothing: small gaussian added to next action but not necessary for SAC;
            # we keep it similar but small. Use clamp to avoid pushing out of action bounds.
            noise = torch.zeros_like(next_actions)
            noise[:, 0] = torch.randn_like(noise[:, 0]) * 0.05
            noise[:, 1] = torch.randn_like(noise[:, 1]) * 0.1  # Speed noise (scaled proportionally for 8 m/s)
            noise = noise.clamp(-Config.NOISE_CLIP, Config.NOISE_CLIP)
            next_actions = (next_actions + noise)
            # clamp action components to environment bounds if your actor doesn't already squash
            next_actions[:, 0] = next_actions[:, 0].clamp(-0.8, 0.8)
            next_actions[:, 1] = next_actions[:, 1].clamp(1.0, 8.0)

            # Get target Q-values
            target_Q1, target_Q2 = self.critic_target(next_state, next_actions)
            target_Q = torch.min(target_Q1, target_Q2)
            # incorporate entropy into target: Q_target = r + gamma * (min_q - alpha * log_pi(next))
            # If next_log_pi not available (fallback) it is zero so entropy term vanishes.
            target_Q = reward + not_done * Config.GAMMA * (target_Q - alpha.detach() * next_log_pi)

        # Current Q estimates
        current_Q1, current_Q2 = self.critic(state, action)

        # TD errors for prioritized replay
        with torch.no_grad():
            td_errors = torch.abs(target_Q - current_Q1).detach().cpu().numpy().flatten()

        # Critic loss (weighted for PER)
        if self.use_prioritized:
            l1_q1 = F.smooth_l1_loss(current_Q1, target_Q, reduction='none')
            l1_q2 = F.smooth_l1_loss(current_Q2, target_Q, reduction='none')
            critic_loss_q1 = (weights * l1_q1).sum() / (weights.sum() + 1e-8)
            critic_loss_q2 = (weights * l1_q2).sum() / (weights.sum() + 1e-8)
            critic_loss = critic_loss_q1 + critic_loss_q2
        else:
            critic_loss = F.smooth_l1_loss(current_Q1, target_Q) + F.smooth_l1_loss(current_Q2, target_Q)

        # optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()
        self.last_critic_loss = critic_loss.item()

        # update priorities for PER
        if self.use_prioritized and idxs_for_update is not None:
            replay_buffer.update_priorities(idxs_for_update, td_errors)

        # ========== Actor update ==========
        # Sample actions from current policy to compute actor loss
        if hasattr(self.actor, "sample"):
            actor_actions, log_pi, mean_actions = self.actor.sample(state)
            # compute Q-values of actions sampled from current policy
            actor_Q1, actor_Q2 = self.critic(state, actor_actions)
            actor_Q = torch.min(actor_Q1, actor_Q2)
            # actor objective: minimize (alpha * log_pi - Q) => actor_loss = mean(alpha * log_pi - Q)
            actor_loss = (alpha.detach() * log_pi - actor_Q).mean()
        else:
            # fallback deterministic actor (older API). This is suboptimal for SAC.
            # We compute deterministic actor loss: -Q(s, pi(s)) (like DDPG style) as fallback.
            actor_actions = self.actor(state)
            actor_Q1, actor_Q2 = self.critic(state, actor_actions)
            actor_Q = torch.min(actor_Q1, actor_Q2)
            actor_loss = -actor_Q.mean()
            log_pi = torch.zeros((batch_size, 1), device=self.device)  # no entropy info

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
        self.actor_optimizer.step()
        self.last_actor_loss = actor_loss.item()

        # ========== Alpha (temperature) update ==========
        if hasattr(self.actor, "sample"):
            # alpha loss: -(log_alpha * (log_pi + target_entropy)).mean()
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.last_alpha_loss = alpha_loss.item()
            self.last_entropy = -log_pi.mean().item()
        else:
            alpha_loss = torch.tensor(0.0)
            self.last_alpha_loss = 0.0
            self.last_entropy = 0.0

        # Soft update target networks
        soft_update(self.critic, self.critic_target, Config.TAU)

        # Logging to TensorBoard periodically
        if self.total_it % 500 == 0 and self.writer:
            # Critic & actor metrics
            self.writer.add_scalar('Training/Critic_Loss', self.last_critic_loss, self.total_it)
            self.writer.add_scalar('Training/Actor_Loss', self.last_actor_loss, self.total_it)
            self.writer.add_scalar('Training/Critic_Grad_Norm', critic_grad_norm, self.total_it)
            self.writer.add_scalar('Training/Actor_Grad_Norm', actor_grad_norm, self.total_it)

            # Q stats
            self.writer.add_scalar('Critic/Q1_Mean', current_Q1.mean().item(), self.total_it)
            self.writer.add_scalar('Critic/Q2_Mean', current_Q2.mean().item(), self.total_it)
            self.writer.add_scalar('Critic/Target_Q_Mean', target_Q.mean().item(), self.total_it)

            if hasattr(self.actor, "sample"):
                self.writer.add_scalar('SAC/Alpha', self.log_alpha.exp().item(), self.total_it)
                self.writer.add_scalar('SAC/Entropy', self.last_entropy, self.total_it)
                self.writer.add_scalar('Policy/Steering_Mean', actor_actions[:, 0].mean().item(), self.total_it)
                self.writer.add_scalar('Policy/Steering_Std', actor_actions[:, 0].std().item(), self.total_it)
                self.writer.add_scalar('Policy/Speed_Mean', actor_actions[:, 1].mean().item(), self.total_it)
                self.writer.add_scalar('Policy/Speed_Std', actor_actions[:, 1].std().item(), self.total_it)
                self.writer.add_histogram('Policy/Steering_Distribution', actor_actions[:, 0].detach().cpu().numpy(), self.total_it)
                self.writer.add_histogram('Policy/Speed_Distribution', actor_actions[:, 1].detach().cpu().numpy(), self.total_it)

            if self.use_prioritized:
                stats = replay_buffer.get_stats()
                self.writer.add_scalar('PER/Beta', stats['beta'], self.total_it)
                self.writer.add_scalar('PER/Max_Priority', stats['max_priority'], self.total_it)
                self.writer.add_scalar('PER/Buffer_Size', stats['size'], self.total_it)

        metrics = {
            "critic_loss": self.last_critic_loss,
            "actor_loss": self.last_actor_loss,
            "alpha": self.log_alpha.exp().item(),
            "alpha_loss": self.last_alpha_loss,
            "entropy": self.last_entropy,
            "td_error_mean": td_errors.mean() if self.use_prioritized else 0,
            "td_error_max": td_errors.max() if self.use_prioritized else 0
        }

        if self.use_prioritized:
            stats = self.replay_buffer.get_stats() if self.replay_buffer else {}
            metrics.update({
                "beta": stats.get('beta', 0),
                "max_priority": stats.get('max_priority', 0),
                "elite_count": stats.get('elite_count', 0)
            })

        return metrics

    def log_episode_metrics(self, episode_reward, episode_length, episode_num, success_rate=None):
        if self.writer:
            self.writer.add_scalar('Episode/Reward', episode_reward, episode_num)
            self.writer.add_scalar('Episode/Length', episode_length, episode_num)
            self.writer.add_scalar('Episode/Avg_Reward_Per_Step', episode_reward / max(episode_length, 1), episode_num)
            if success_rate is not None:
                self.writer.add_scalar('Episode/Success_Rate', success_rate, episode_num)

    def log_evaluation_metrics(self, eval_rewards, eval_lengths, episode_num):
        if self.writer and len(eval_rewards) > 0:
            mean_reward = np.mean(eval_rewards)
            std_reward = np.std(eval_rewards)
            mean_length = np.mean(eval_lengths)
            self.writer.add_scalar('Evaluation/Mean_Reward', mean_reward, episode_num)
            self.writer.add_scalar('Evaluation/Std_Reward', std_reward, episode_num)
            self.writer.add_scalar('Evaluation/Mean_Episode_Length', mean_length, episode_num)
            self.writer.add_histogram('Evaluation/Reward_Distribution', np.array(eval_rewards), episode_num)

    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor.pth")
        torch.save(self.critic.state_dict(), filename + "_critic.pth")
        torch.save(self.critic_target.state_dict(), filename + "_critic_target.pth")
        torch.save(self.log_alpha.detach().cpu(), filename + "_alpha.pth")

    def load(self, filename):
        self.actor.load_state_dict(torch.load(filename + "_actor.pth", map_location=self.device))
        self.critic.load_state_dict(torch.load(filename + "_critic.pth", map_location=self.device))
        self.critic_target.load_state_dict(torch.load(filename + "_critic_target.pth", map_location=self.device))
        self.log_alpha = torch.load(filename + "_alpha.pth", map_location=self.device)
        self.log_alpha.requires_grad = True
        print(f"Loaded SAC model from {filename}")

    def close(self):
        if self.writer:
            self.writer.close()
            print("TensorBoard writer closed")
