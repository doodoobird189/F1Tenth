import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6

class Actor(nn.Module):
    """
    SAC-style stochastic actor with tanh-squash and log-prob correction.
    - Keeps your LiDAR conv + dynamics MLP structure.
    - sample(state) -> (action_scaled, log_pi, mean_action_scaled)
    - forward(state) returns the deterministic mean action (useful for eval)
    """
    def __init__(self, state_dim, action_dim, max_action=None):
        super().__init__()
        # Use the same lidar/dynamics split as your original Actor
        lidar_dim = 1080
        dyn_dim = state_dim - lidar_dim
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim
        self.action_dim = action_dim
        # max_action is unused here because we have custom scaling per-dim
        self.max_action = max_action

        # LiDAR encoder (same structure)
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Conv1d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32),
            nn.Conv1d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        conv_out_size = 32 * 16  # 512 features

        # Dynamics encoder (same)
        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        # Fusion head now outputs mean and log_std for each action -> 2 * action_dim
        self.fc_shared = nn.Sequential(
            nn.Linear(conv_out_size + 32, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # final layer outputs both mean and log_std concatenated
        self.fc_out = nn.Linear(64, 2 * action_dim)

        # init
        self.min_log_std = -20.0
        self.max_log_std = 2.0

    def _encode(self, state):
        """Return concatenated lidar + dyn features"""
        lidar = state[:, :self.lidar_dim]
        dynamics = state[:, self.lidar_dim:]
        lidar = lidar.unsqueeze(1)                   # [B,1,1080]
        lidar_feat = self.lidar_conv(lidar).view(lidar.size(0), -1)
        dyn_feat = self.dyn_fc(dynamics)
        x = torch.cat([lidar_feat, dyn_feat], dim=1)
        return self.fc_shared(x)

    def forward(self, state):
        """
        Deterministic forward: return the mean action scaled to env range.
        Use for evaluation: e.g., actor(state) in evaluate mode.
        """
        x = self._encode(state)
        out = self.fc_out(x)
        mean, log_std = out.chunk(2, dim=-1)
        # clamp for stability
        log_std = torch.tanh(log_std)  # keep in sensible range before scaling
        log_std = self.min_log_std + 0.5 * (self.max_log_std - self.min_log_std) * (log_std + 1)
        std = log_std.exp()

        # deterministic action = tanh(mean) scaled to env ranges
        mean_tanh = torch.tanh(mean)
        steer = 0.8 * mean_tanh[:, 0:1]
        speed = 4.5 + 3.5 * mean_tanh[:, 1:2]
        return torch.cat([steer, speed], dim=1)

    def sample(self, state):
        """
        Sample action with reparameterization and return the corrected log-prob.
        Returns: (action_scaled, log_pi, mean_action_scaled)
          - action_scaled: tensor [B, action_dim] in environment ranges
          - log_pi: tensor [B, 1]
          - mean_action_scaled: deterministic (mean) action in env ranges
        """
        x = self._encode(state)
        out = self.fc_out(x)
        mean, log_std = out.chunk(2, dim=-1)

        # Stabilize log_std into [min_log_std, max_log_std]
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)
        std = torch.exp(log_std)

        # Reparameterized sample from Normal
        normal = torch.distributions.Normal(mean, std)
        # rsample for gradient through sampling
        u = normal.rsample()          # pre-squash action
        a = torch.tanh(u)             # squashed action in (-1,1)

        # Log-prob correction for tanh squashing
        # normal.log_prob(u) shape: [B, action_dim]
        log_prob_u = normal.log_prob(u)
        # Sum over action dim
        log_prob_u = log_prob_u.sum(dim=-1, keepdim=True)   # [B,1]

        # Compute log-det of tanh transform Jacobian:
        # sum log (1 - tanh(u)^2) -> numerical stable: 1 - a^2 + EPS
        log_det = torch.log(1.0 - a * a + EPS).sum(dim=-1, keepdim=True)  # [B,1]

        # corrected log_prob
        log_pi = log_prob_u - log_det

        # Scale actions to your environment range
        steer = 0.8 * a[:, 0:1]                        # [-0.8, 0.8]
        speed = 4.5 + 3.5 * a[:, 1:2]                 # [1, 8]
        action_scaled = torch.cat([steer, speed], dim=1)

        # Also compute deterministic mean action (for evaluation)
        mean_tanh = torch.tanh(mean)
        mean_steer = 0.8 * mean_tanh[:, 0:1]
        mean_speed = 4.5 + 3.5 * mean_tanh[:, 1:2]
        mean_action_scaled = torch.cat([mean_steer, mean_speed], dim=1)

        return action_scaled, log_pi, mean_action_scaled



class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 1080
        dyn_dim = state_dim - lidar_dim  # Usually 4 (vx, vy, yaw_rate, steering)
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # LiDAR encoder (same as Actor for consistency) - OPTIMIZED
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=8, stride=4),  # Reduced channels
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64),  # Fixed size pooling
            nn.Conv1d(16, 32, kernel_size=4, stride=2), # Reduced channels
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32),  # Another pooling layer
            nn.Conv1d(32, 32, kernel_size=3, stride=1), # Reduced channels
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)   # Final pooling to fixed size
        )
        # Fixed conv output size after pooling
        conv_out_size = 32 * 16  # 512 features

        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        def build_q():
            return nn.Sequential(
                nn.Linear(conv_out_size + 32 + action_dim, 128),  # Reduced: 256->128
                nn.ReLU(),
                nn.Linear(128, 64),                               # Reduced: 256->64
                nn.ReLU(),
                nn.Linear(64, 1)
            )

        self.q1 = build_q()
        self.q2 = build_q()

    def _calculate_conv_output_size(self, input_size):
        """Calculate the output size of the convolutional layers"""
        with torch.no_grad():
            x = torch.zeros(1, 1, input_size)
            x = self.lidar_conv(x)
            return x.view(x.size(0), -1).size(1)

    def forward(self, state, action):
        # Split state into LiDAR and dynamics
        lidar = state[:, :self.lidar_dim]  # First 1080 elements
        dynamics = state[:, self.lidar_dim:]  # Remaining elements
        
        lidar = lidar.unsqueeze(1)
        lidar_feat = self.lidar_conv(lidar).view(lidar.size(0), -1)
        dyn_feat = self.dyn_fc(dynamics)
        x = torch.cat([lidar_feat, dyn_feat, action], dim=1)
        return self.q1(x), self.q2(x)
    
    def Q1(self, state, action):
        # Split state into LiDAR and dynamics
        lidar = state[:, :self.lidar_dim]  # First 1080 elements
        dynamics = state[:, self.lidar_dim:]  # Remaining elements
        
        lidar = lidar.unsqueeze(1)
        lidar_feat = self.lidar_conv(lidar).view(lidar.size(0), -1)
        dyn_feat = self.dyn_fc(dynamics)
        x = torch.cat([lidar_feat, dyn_feat, action], dim=1)
        return self.q1(x)
