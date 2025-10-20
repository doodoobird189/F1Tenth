import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 1080
        dyn_dim = state_dim - lidar_dim 
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # LiDAR encoder - Balanced Conv1D for F1TENTH racing (lightweight + rich spatial detail)
        self.lidar_conv = nn.Sequential(
            # Stage 1: Local obstacle extraction (fine detail)
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),   # 1080 → 540
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2),  # 540 → 540
            nn.ReLU(),

            # Stage 2: Medium-scale context (curvature + walls)
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2),  # 540 → 270
            nn.ReLU(),
            nn.Conv1d(48, 64, kernel_size=3, stride=1, padding=1),  # 270 → 270
            nn.ReLU(),

            # Stage 3: High-level compression (track layout)
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),  # 270 → 135
            nn.ReLU(),

            # Stage 4: Final aggregation (keep resolution meaningful)
            nn.AdaptiveAvgPool1d(64)  # 135 → 64
        )
        # Output: 64 channels * 64 length = 4096 features (balanced detail + efficiency)
        conv_out_size = 64 * 64  # 4096 features

        # Dynamics encoder - direct input processing
        self.dynamics_encoder = nn.Sequential(
            nn.Linear(dyn_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Fusion + action head - Updated for balanced conv features
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size + 16, 256),  # 4096 + 16 = 4112 input features
            nn.ReLU(),
            nn.Linear(256, 128),                 # Rich capacity for detailed spatial features
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def _calculate_conv_output_size(self, input_size):
        """Calculate the output size of the convolutional layers"""
        with torch.no_grad():
            x = torch.zeros(1, 1, input_size)
            x = self.lidar_conv(x)
            return x.view(x.size(0), -1).size(1)

    def forward(self, state):
        # Split state into LiDAR and dynamics
        lidar = state[:, :self.lidar_dim]  # First 1080 elements
        dynamics = state[:, self.lidar_dim:]  # Remaining elements
        
        lidar = lidar.unsqueeze(1)  # [B, 1, 1080]
        lidar_feat = self.lidar_conv(lidar).view(lidar.size(0), -1)
        dyn_feat = self.dynamics_encoder(dynamics)
        x = torch.cat([lidar_feat, dyn_feat], dim=1)
        out = self.fc(x)

        # Action scaling - IMPROVED: Better gradient flow with sigmoid for speed
        # Split action outputs
        steer_raw = out[:, 0:1]
        speed_raw = out[:, 1:2]

        # Keep tanh for steering (symmetric around 0)
        steer = 0.8 * torch.tanh(steer_raw)
        
        # Use sigmoid for speed to avoid gradient vanishing at boundaries
        speed = 1.0 + 7.0 * torch.sigmoid(speed_raw)  # Maps to [1.0, 8.0] m/s

        
        return torch.cat([steer, speed], dim=1)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 1080
        dyn_dim = state_dim - lidar_dim  # Usually 4 (vx, yaw_rate, steering)
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # LiDAR encoder (same as Actor) - Balanced Conv1D for F1TENTH racing
        self.lidar_conv = nn.Sequential(
            # Stage 1: Local obstacle extraction (fine detail)
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),   # 1080 → 540
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2),  # 540 → 540
            nn.ReLU(),

            # Stage 2: Medium-scale context (curvature + walls)
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2),  # 540 → 270
            nn.ReLU(),
            nn.Conv1d(48, 64, kernel_size=3, stride=1, padding=1),  # 270 → 270
            nn.ReLU(),

            # Stage 3: High-level compression (track layout)
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),  # 270 → 135
            nn.ReLU(),

            # Stage 4: Final aggregation (keep resolution meaningful)
            nn.AdaptiveAvgPool1d(64)  # 135 → 64
        )
        # Output: 64 channels * 64 length = 4096 features (balanced detail + efficiency)
        conv_out_size = 64 * 64  # 4096 features

        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        def build_q():
            return nn.Sequential(
                nn.Linear(conv_out_size + 16 + action_dim, 256),  # 4096 + 16 + 2 = 4114 input features  
                nn.ReLU(),
                nn.Linear(256, 128),                              # Rich capacity for detailed spatial features
                nn.ReLU(),
                nn.Linear(128, 1)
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