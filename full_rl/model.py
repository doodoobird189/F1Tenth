import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        
        # Deeper network for complex LiDAR processing
        # Progressive dimensionality reduction with layer normalization (more stable than batch norm)
        self.l1 = nn.Linear(state_dim, 1024)       # 1085 → 1024
        self.ln1 = nn.LayerNorm(1024)              # More stable than BatchNorm for RL
        self.l2 = nn.Linear(1024, 512)             # 1024 → 512  
        self.ln2 = nn.LayerNorm(512)               # Stable across batch sizes
        self.l3 = nn.Linear(512, 256)              # 512 → 256
        self.ln3 = nn.LayerNorm(256)               # No running statistics issues
        self.l4 = nn.Linear(256, 128)              # 256 → 128
        self.ln4 = nn.LayerNorm(128)               # Works well with eval/train switching
        self.l5 = nn.Linear(128, 64)               # 128 → 64
        self.l6 = nn.Linear(64, action_dim)        # 64 → 2 (final)
        
        self.dropout = nn.Dropout(0.1)             # Light regularization
        self.max_action = max_action
        
        # Proper weight initialization for normalized inputs
        self.apply(self._init_weights)
        
        # Standard final layer initialization for normalized inputs
        # With normalized inputs [0,1] and [-1,1], we can use normal initialization
        nn.init.uniform_(self.l6.weight, -0.1, 0.1)   # Standard range for final layer
        nn.init.uniform_(self.l6.bias, -0.1, 0.1)     # Allows better initial exploration

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Xavier/Glorot initialization for hidden layers
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(self, state):
        # Progressive feature extraction with layer normalization
        x = F.relu(self.ln1(self.l1(state)))
        x = self.dropout(x)
        x = F.relu(self.ln2(self.l2(x)))
        x = self.dropout(x)
        x = F.relu(self.ln3(self.l3(x)))
        x = F.relu(self.ln4(self.l4(x)))
        x = F.relu(self.l5(x))
        
        # Final layer for actions
        a = self.l6(x)
        
        # Split output for steering and speed with proper scaling
        steering = torch.tanh(a[:, 0:1])  # Steering: [-1, 1] 
        speed_raw = torch.sigmoid(a[:, 1:2])  # Speed: [0, 1]
        
        speed = 1.0 + 5.0 * speed_raw  # Speed range: 1.0 to 6.0 m/s
        
        # CRITICAL FIX: Scale steering to match actual usage bounds [-0.8, 0.8]
        # This prevents the network from fighting against clipping
        steering = 0.8 * steering  # Scale to [-0.8, 0.8] to match main.py bounds
        
        return torch.cat([steering, speed], dim=1)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        # Q1 architecture - deeper for complex state space
        self.l1 = nn.Linear(state_dim + action_dim, 1024)
        self.ln1 = nn.LayerNorm(1024)              # Stable normalization
        self.l2 = nn.Linear(1024, 512)
        self.ln2 = nn.LayerNorm(512)               # No batch size dependency
        self.l3 = nn.Linear(512, 256)
        self.l4 = nn.Linear(256, 128)
        self.l5 = nn.Linear(128, 1)

        # Q2 architecture - identical structure
        self.l6 = nn.Linear(state_dim + action_dim, 1024)
        self.ln6 = nn.LayerNorm(1024)              # Stable normalization
        self.l7 = nn.Linear(1024, 512)
        self.ln7 = nn.LayerNorm(512)               # No batch size dependency
        self.l8 = nn.Linear(512, 256)
        self.l9 = nn.Linear(256, 128)
        self.l10 = nn.Linear(128, 1)
        
        # REMOVED: self.dropout = nn.Dropout(0.1)  # Dropout causes high variance in target Q computation
        
        # Proper weight initialization
        self.apply(self._init_weights)
        
        # Standard final layers initialization for normalized inputs
        # Q-values can have larger range, so we use slightly larger init than actor
        nn.init.uniform_(self.l5.weight, -0.05, 0.05)
        nn.init.uniform_(self.l5.bias, -0.05, 0.05)
        nn.init.uniform_(self.l10.weight, -0.05, 0.05)
        nn.init.uniform_(self.l10.bias, -0.05, 0.05)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Xavier/Glorot initialization
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)

        # Q1 network
        q1 = F.relu(self.ln1(self.l1(sa)))
        # REMOVED: q1 = self.dropout(q1)  # Dropout removed to reduce target variance
        q1 = F.relu(self.ln2(self.l2(q1)))
        # REMOVED: q1 = self.dropout(q1)  # Dropout removed to reduce target variance
        q1 = F.relu(self.l3(q1))
        q1 = F.relu(self.l4(q1))
        q1 = self.l5(q1)

        # Q2 network
        q2 = F.relu(self.ln6(self.l6(sa)))
        # REMOVED: q2 = self.dropout(q2)  # Dropout removed to reduce target variance
        q2 = F.relu(self.ln7(self.l7(q2)))
        # REMOVED: q2 = self.dropout(q2)  # Dropout removed to reduce target variance
        q2 = F.relu(self.l8(q2))
        q2 = F.relu(self.l9(q2))
        q2 = self.l10(q2)
        
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)

        q1 = F.relu(self.ln1(self.l1(sa)))
        # REMOVED: q1 = self.dropout(q1)  # Dropout removed to reduce target variance
        q1 = F.relu(self.ln2(self.l2(q1)))
        # REMOVED: q1 = self.dropout(q1)  # Dropout removed to reduce target variance
        q1 = F.relu(self.l3(q1))
        q1 = F.relu(self.l4(q1))
        q1 = self.l5(q1)
        return q1
