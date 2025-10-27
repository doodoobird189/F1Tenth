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
        # ⚡ UPDATED: 1080 → 720 beams for faster inference and more stable learning
        # State: 720 LiDAR + 2 velocities + 1 relative heading + 2 current actions + 2 previous actions = 727
        lidar_dim = 720  # Downsampled from 1080 (0.375° vs 0.25° angular resolution)
        dyn_dim = state_dim - lidar_dim  # 7 values: vx, yaw_rate, rel_heading, current_steer, current_speed, prev_steer, prev_speed
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim
        self.action_dim = action_dim
        # max_action is unused here because we have custom scaling per-dim
        self.max_action = max_action

        # LiDAR encoder - ULTRA-OPTIMIZED: ~4× faster, minimal capacity loss
        # Input now 720 beams instead of 1080 → additional ~35% speedup in first conv layer
        self.lidar_conv = nn.Sequential(
            # Stage 1: Local obstacle extraction (halved channels)
            nn.Conv1d(1, 8, kernel_size=7, stride=2, padding=3),    # 720 → 360
            nn.ReLU(),
            # Stage 2: Medium-scale context
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2),   # 360 → 180
            nn.ReLU(),
            # Stage 3: High-level compression
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),  # 180 → 90
            nn.ReLU(),
            # Stage 4: Final aggregation
            nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1),  # 90 → 45
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)                                # 45 → 16
        )
        conv_out_size = 32 * 16  # 512 features (4× smaller than original)

        # Dynamics encoder (same)
        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 16),  # Now handles 7 inputs: vx, yaw_rate, rel_heading, current_steer, current_speed, prev_steer, prev_speed
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Fusion head now outputs mean and log_std for each action -> 2 * action_dim
        self.fc_shared = nn.Sequential(
            nn.Linear(conv_out_size + 16, 64),   # 512 + 16 = 528 input features
            nn.ReLU(),
            nn.LayerNorm(64),                    # Stability for high-dim LiDAR features
            nn.Linear(64, 32),                   # Downsized but sufficient capacity
            nn.ReLU()
        )

        # final layer outputs both mean and log_std concatenated  
        self.fc_out = nn.Linear(32, 2 * action_dim)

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
        # clamp for stability (consistent with sample())
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)
        std = log_std.exp()

        # deterministic action = tanh(mean) scaled to env ranges (corrected scaling)
        mean_tanh = torch.tanh(mean)
        steer = 0.8 * mean_tanh[:, 0:1]                         # [-0.8, 0.8]
        speed = 4.5 + 3.5 * mean_tanh[:, 1:2]                  # [1.0, 8.0] - corrected from sigmoid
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

        # Scale actions to your environment range (corrected scaling)
        steer = 0.8 * a[:, 0:1]                                  # [-0.8, 0.8]
        speed = 4.5 + 3.5 * a[:, 1:2]                           # [1.0, 8.0] - corrected linear scaling
        action_scaled = torch.cat([steer, speed], dim=1)

        # Also compute deterministic mean action (for evaluation)
        mean_tanh = torch.tanh(mean)
        mean_steer = 0.8 * mean_tanh[:, 0:1]
        mean_speed = 4.5 + 3.5 * mean_tanh[:, 1:2]              # Corrected linear scaling
        mean_action_scaled = torch.cat([mean_steer, mean_speed], dim=1)

        return action_scaled, log_pi, mean_action_scaled



class Critic(nn.Module):
    """
    ULTRA-OPTIMIZED: Shared LiDAR encoder + downsized MLPs = ~4× faster
    """
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        # ⚡ UPDATED: 1080 → 720 beams for faster inference and more stable learning
        # State: 720 LiDAR + 2 velocities + 1 relative heading + 2 current actions + 2 previous actions = 727
        lidar_dim = 720  # Downsampled from 1080 (0.375° vs 0.25° angular resolution)
        dyn_dim = state_dim - lidar_dim  # 7 values: vx, yaw_rate, rel_heading, current_steer, current_speed, prev_steer, prev_speed
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # SHARED LiDAR encoder (computed once, used by both Q1 and Q2)
        # Input now 720 beams instead of 1080 → additional ~35% speedup
        self.lidar_conv = nn.Sequential(
            # Stage 1: Local obstacle extraction (halved channels)
            nn.Conv1d(1, 8, kernel_size=7, stride=2, padding=3),    # 720 → 360
            nn.ReLU(),
            # Stage 2: Medium-scale context
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2),   # 360 → 180
            nn.ReLU(),
            # Stage 3: High-level compression
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),  # 180 → 90
            nn.ReLU(),
            # Stage 4: Final aggregation
            nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1),  # 90 → 45
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)                                # 45 → 16
        )
        conv_out_size = 32 * 16  # 512 features (4× smaller than original)

        # Shared dynamics encoder
        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 16),  # Now handles 7 inputs: vx, yaw_rate, rel_heading, current_steer, current_speed, prev_steer, prev_speed
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Separate Q-function heads (lightweight, further downsized)
        def build_q():
            return nn.Sequential(
                nn.Linear(conv_out_size + 16 + action_dim, 64),   # 512 + 16 + 2 = 530 input features  
                nn.ReLU(),
                nn.Linear(64, 32),                                # Downsized but sufficient
                nn.ReLU(),
                nn.Linear(32, 1)
            )

        self.q1 = build_q()
        self.q2 = build_q()

    def _encode(self, state):
        """
        Encode state features once (shared computation for Q1 and Q2).
        Returns: (lidar_feat, dyn_feat) - concatenated features ready for Q-heads.
        """
        lidar = state[:, :self.lidar_dim].unsqueeze(1)
        lidar_feat = self.lidar_conv(lidar).view(lidar.size(0), -1)
        dyn_feat = self.dyn_fc(state[:, self.lidar_dim:])
        return lidar_feat, dyn_feat

    def forward(self, state, action):
        """
        Compute both Q-values using SHARED encoder (computed once).
        Returns: (q1_value, q2_value)
        """
        lidar_feat, dyn_feat = self._encode(state)
        x = torch.cat([lidar_feat, dyn_feat, action], dim=1)
        return self.q1(x), self.q2(x)
    
    def Q1(self, state, action):
        """
        Compute only Q1 value (used for policy gradient).
        Reuses _encode() to avoid redundant conv computation.
        """
        lidar_feat, dyn_feat = self._encode(state)
        x = torch.cat([lidar_feat, dyn_feat, action], dim=1)
        return self.q1(x)