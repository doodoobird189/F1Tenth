import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        
        # Deeper network for complex LiDAR processing
        # Progressive dimensionality reduction with batch normalization
        self.l1 = nn.Linear(state_dim, 1024)       # 1080 → 1024
        self.bn1 = nn.BatchNorm1d(1024)
        self.l2 = nn.Linear(1024, 512)             # 1024 → 512  
        self.bn2 = nn.BatchNorm1d(512)
        self.l3 = nn.Linear(512, 256)              # 512 → 256
        self.bn3 = nn.BatchNorm1d(256)
        self.l4 = nn.Linear(256, 128)              # 256 → 128
        self.bn4 = nn.BatchNorm1d(128)
        self.l5 = nn.Linear(128, 64)               # 128 → 64
        self.l6 = nn.Linear(64, action_dim)        # 64 → 2 (final)
        
        self.dropout = nn.Dropout(0.1)             # Light regularization
        self.max_action = max_action
        
        # Proper weight initialization
        self.apply(self._init_weights)
        
        # Initialize final layer for FULL action space coverage
        # More aggressive initialization to reach extreme values
        nn.init.uniform_(self.l6.weight, -1.0, 1.0)  # Much larger range
        nn.init.uniform_(self.l6.bias, -0.5, 0.5)    # Larger bias range

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Xavier/Glorot initialization for hidden layers
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(self, state):
        # Progressive feature extraction with normalization
        x = F.relu(self.bn1(self.l1(state)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.l2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.l3(x)))
        x = F.relu(self.bn4(self.l4(x)))
        x = F.relu(self.l5(x))
        
        # Final layer for actions
        a = self.l6(x)
        
        # Split output for steering and speed with proper scaling
        steering = torch.tanh(a[:, 0:1])  # Steering: [-1, 1] 
        speed_raw = torch.sigmoid(a[:, 1:2])  # Speed: [0, 1]
        
        # Apply minimum speed constraint: map [0,1] to [0.1,1.0]
        speed = 0.1 + 0.9 * speed_raw  # Minimum speed of 0.1
        
        # Apply max_action scaling
        steering = self.max_action * steering
        speed = self.max_action * speed
        
        return torch.cat([steering, speed], dim=1)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        # Q1 architecture - deeper for complex state space
        self.l1 = nn.Linear(state_dim + action_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.l2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.l3 = nn.Linear(512, 256)
        self.l4 = nn.Linear(256, 128)
        self.l5 = nn.Linear(128, 1)

        # Q2 architecture - identical structure
        self.l6 = nn.Linear(state_dim + action_dim, 1024)
        self.bn6 = nn.BatchNorm1d(1024)
        self.l7 = nn.Linear(1024, 512)
        self.bn7 = nn.BatchNorm1d(512)
        self.l8 = nn.Linear(512, 256)
        self.l9 = nn.Linear(256, 128)
        self.l10 = nn.Linear(128, 1)
        
        self.dropout = nn.Dropout(0.1)
        
        # Proper weight initialization
        self.apply(self._init_weights)
        
        # Initialize final layers with smaller weights
        nn.init.uniform_(self.l5.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.l5.bias, -3e-3, 3e-3)
        nn.init.uniform_(self.l10.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.l10.bias, -3e-3, 3e-3)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Xavier/Glorot initialization
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)

        # Q1 network
        q1 = F.relu(self.bn1(self.l1(sa)))
        q1 = self.dropout(q1)
        q1 = F.relu(self.bn2(self.l2(q1)))
        q1 = self.dropout(q1)
        q1 = F.relu(self.l3(q1))
        q1 = F.relu(self.l4(q1))
        q1 = self.l5(q1)

        # Q2 network
        q2 = F.relu(self.bn6(self.l6(sa)))
        q2 = self.dropout(q2)
        q2 = F.relu(self.bn7(self.l7(q2)))
        q2 = self.dropout(q2)
        q2 = F.relu(self.l8(q2))
        q2 = F.relu(self.l9(q2))
        q2 = self.l10(q2)
        
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)

        q1 = F.relu(self.bn1(self.l1(sa)))
        q1 = self.dropout(q1)
        q1 = F.relu(self.bn2(self.l2(q1)))
        q1 = self.dropout(q1)
        q1 = F.relu(self.l3(q1))
        q1 = F.relu(self.l4(q1))
        q1 = self.l5(q1)
        return q1
