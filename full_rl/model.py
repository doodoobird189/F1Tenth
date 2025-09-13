import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 1080
        dyn_dim = state_dim - lidar_dim  # Usually 4 (vx, vy, yaw_rate, steering)
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        # LiDAR encoder (1D conv for local features)
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2),
            nn.ReLU()
        )
        # Calculate conv output size dynamically
        conv_out_size = self._calculate_conv_output_size(lidar_dim)

        # Dynamics encoder (vx, vy, yaw_rate, steering)
        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        # Fusion + action head
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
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
        dyn_feat = self.dyn_fc(dynamics)
        x = torch.cat([lidar_feat, dyn_feat], dim=1)
        out = self.fc(x)

        # Action scaling with less aggressive activation functions
        # Split action outputs
        steer_raw = out[:, 0:1]
        speed_raw = out[:, 1:2]
        
        # Use softer scaling to prevent saturation
        steer = 0.8 * torch.tanh(steer_raw * 0.5)      # Scale input to tanh to prevent saturation
        speed = 3.5 + 2.5 * torch.tanh(speed_raw * 0.5) # [1, 6] with center at 3.5
        
        return torch.cat([steer, speed], dim=1)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        # Determine split for LiDAR and dynamics
        lidar_dim = 1080
        dyn_dim = state_dim - lidar_dim  # Usually 4 (vx, vy, yaw_rate, steering)
        
        self.lidar_dim = lidar_dim
        self.dyn_dim = dyn_dim

        self.lidar_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2),
            nn.ReLU()
        )
        # Calculate conv output size dynamically
        conv_out_size = self._calculate_conv_output_size(lidar_dim)

        self.dyn_fc = nn.Sequential(
            nn.Linear(dyn_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        def build_q():
            return nn.Sequential(
                nn.Linear(conv_out_size + 32 + action_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, 1)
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
