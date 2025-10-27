import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    """
    TD3 deterministic actor - ULTRA-OPTIMIZED: ~4× faster, minimal capacity loss
    """
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 720  # Downsampled from 1080 for performance
        dyn_dim = state_dim - lidar_dim  # 7 values: vx, yaw_rate, rel_heading, curr_steer, curr_speed, prev_steer, prev_speed
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # LiDAR encoder - ULTRA-OPTIMIZED: ~4× faster, minimal capacity loss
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

        # Dynamics encoder - direct input processing
        self.dynamics_encoder = nn.Sequential(
            nn.Linear(dyn_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Fusion + action head - Updated for optimized conv features
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size + 16, 64),   # 512 + 16 = 528 input features
            nn.ReLU(),
            nn.LayerNorm(64),                    # Stability for high-dim LiDAR features
            nn.Linear(64, 32),                   # Downsized but sufficient capacity
            nn.ReLU(),
            nn.Linear(32, action_dim)
        )

    def forward(self, state):
        # Split state into LiDAR and dynamics
        lidar = state[:, :self.lidar_dim]  # First 720 elements
        dynamics = state[:, self.lidar_dim:]  # Remaining 7 elements
        
        lidar = lidar.unsqueeze(1)  # [B, 1, 720]
        lidar_feat = self.lidar_conv(lidar).view(lidar.size(0), -1)
        dyn_feat = self.dynamics_encoder(dynamics)
        x = torch.cat([lidar_feat, dyn_feat], dim=1)
        out = self.fc(x)

        # Action scaling - Consistent with SAC: tanh-based linear scaling
        # Split action outputs
        steer_raw = out[:, 0:1]
        speed_raw = out[:, 1:2]

        # Keep tanh for steering (symmetric around 0)
        steer = 0.8 * torch.tanh(steer_raw)                     # [-0.8, 0.8]
        
        # Use tanh for speed with linear scaling (consistent with SAC)
        speed = 4.5 + 3.5 * torch.tanh(speed_raw)               # [1.0, 8.0] m/s

        
        return torch.cat([steer, speed], dim=1)


class Critic(nn.Module):
    """
    TD3 twin critics - ULTRA-OPTIMIZED: Shared LiDAR encoder + downsized MLPs = ~4× faster
    """
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 720  # Downsampled from 1080 for performance
        dyn_dim = state_dim - lidar_dim  # 7 values: vx, yaw_rate, rel_heading, curr_steer, curr_speed, prev_steer, prev_speed
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # SHARED LiDAR encoder (computed once, used by both Q1 and Q2)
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
            nn.Linear(dyn_dim, 16),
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