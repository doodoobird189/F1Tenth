import numpy as np
import torch
import random
from collections import namedtuple

class SumTree:
    """Sum tree data structure for efficient priority sampling"""
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.n_entries % self.capacity
        self.data[idx] = data
        self.update(idx, p)
        self.n_entries += 1

    def update(self, idx, p):
        idx = idx % self.capacity
        change = p - self.tree[idx + self.capacity - 1]
        self.tree[idx + self.capacity - 1] = p
        self._propagate(idx + self.capacity - 1, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        data = self.data[dataIdx]
        # Debug: Check if data is valid
        if data is None or not isinstance(data, tuple):
            return (idx, self.tree[idx], None)
        return (idx, self.tree[idx], data)

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer for TD3"""
    
    def __init__(self, state_dim, action_dim, max_size=int(1e6), alpha=0.6, beta=0.4, beta_increment=0.001):
        self.max_size = max_size
        self.alpha = alpha  # How much prioritization to use (0 = uniform, 1 = full priority)
        self.beta = beta    # Importance sampling weight (starts low, increases to 1)
        self.beta_increment = beta_increment
        self.epsilon = 0.01  # Small constant to ensure non-zero priorities
        
        # Sum tree for efficient sampling
        self.tree = SumTree(max_size)
        
        # Experience components
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))
        self.not_done = np.zeros((max_size, 1))
        
        self.ptr = 0
        self.size = 0
        
        # Track statistics for priority computation
        self.max_priority = 1.0
        
        # Elite buffer to preserve best experiences
        self.elite_buffer = []
        self.elite_size = int(max_size * 0.03)  # Keep top 5% of experiences
        self.min_elite_reward = 0.3  # Initial minimum, will be dynamic
        self.reward_history = []  # Track all rewards for dynamic threshold
        self.elite_percentile = 90  # Top 10% of rewards are considered elite
        
    def add(self, state, action, next_state, reward, done):
        """Add experience with initial maximum priority"""
        
        # Store experience in arrays as NumPy float32 (no gradients, lightweight)
        self.state[self.ptr] = np.array(state, dtype=np.float32)
        self.action[self.ptr] = np.array(action, dtype=np.float32)
        self.next_state[self.ptr] = np.array(next_state, dtype=np.float32)
        self.reward[self.ptr] = np.array(reward, dtype=np.float32)
        self.not_done[self.ptr] = np.array(1. - done, dtype=np.float32)
        
        # Track reward for dynamic elite threshold
        reward_val = float(reward[0]) if hasattr(reward, '__len__') else float(reward)
        self.reward_history.append(reward_val)
        
        # Keep only recent rewards for threshold calculation (last 1000 episodes)
        if len(self.reward_history) > 1000:
            self.reward_history = self.reward_history[-1000:]
        
        # Update dynamic elite threshold (top 10% of recent rewards)
        if len(self.reward_history) >= 10:
            self.min_elite_reward = np.percentile(self.reward_history, self.elite_percentile)
        
        # Create experience tuple for tree storage
        experience = (self.ptr, state.copy(), action.copy(), next_state.copy(), reward_val, done)
        
        # Add to sum tree with max priority
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, experience)
        
        # Add to elite buffer if reward is high enough
        if reward_val > self.min_elite_reward:
            if len(self.elite_buffer) < self.elite_size:
                self.elite_buffer.append(experience)
            else:
                # Replace worst elite experience if current is better
                worst_idx = min(range(len(self.elite_buffer)), 
                              key=lambda i: self.elite_buffer[i][4])  # reward
                if reward_val > self.elite_buffer[worst_idx][4]:
                    self.elite_buffer[worst_idx] = experience
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        
    def sample(self, batch_size):
        """Sample batch with priorities and importance sampling weights - SIMPLIFIED"""
        
        # Ensure we have enough samples
        if self.size < batch_size:
            return None
            
        batch = []
        idxs = []
        priorities = []
        
        # Calculate segment size for stratified sampling
        total_priority = self.tree.total()
        if total_priority <= 0:
            return None
            
        segment = total_priority / batch_size
        
        # Stratified sampling - one sample per segment
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            (tree_idx, p, data) = self.tree.get(s)
            
            # If tree data is invalid, fall back to direct array access
            if data is None or not isinstance(data, tuple) or len(data) != 6:
                # Use tree index to get from arrays - convert not_done back to done for consistency
                array_idx = tree_idx % self.size
                done_value = 1.0 - self.not_done[array_idx][0]  # Convert not_done back to done
                data = (array_idx, self.state[array_idx].copy(), self.action[array_idx].copy(), 
                       self.next_state[array_idx].copy(), self.reward[array_idx], 
                       done_value)  # Store as done flag for consistency
                p = max(p, self.epsilon)  # Ensure non-zero priority
            
            batch.append(data)
            idxs.append(data[0])  # Use actual array index from data tuple
            priorities.append(p)
        
        # Replace random samples with elite experiences if available
        try:
            from config import Config
            elite_frac = getattr(Config, 'PER_ELITE_FRAC', 0.0)
        except Exception:
            elite_frac = 0.0

        elite_count = int(batch_size * elite_frac)
        if elite_count > 0 and len(self.elite_buffer) >= elite_count:
            elite_samples = random.sample(self.elite_buffer, elite_count)
            # Randomly select which batch samples to replace (not always first ones)
            replace_indices = random.sample(range(batch_size), elite_count)
            for i, elite_exp in enumerate(elite_samples):
                replace_idx = replace_indices[i]
                batch[replace_idx] = elite_exp
                idxs[replace_idx] = elite_exp[0]
                priorities[replace_idx] = max(priorities[replace_idx], self.max_priority)
        
        # Calculate importance sampling weights
        sampling_probabilities = np.array(priorities) / (total_priority + 1e-8)
        weights = np.power(sampling_probabilities * batch_size, -self.beta)
        weights = weights / (weights.max() + 1e-8)  # Normalize
        
        # Clip weights to prevent extremely large updates (stability improvement)
        weights = np.clip(weights, 0.1, 10.0)
        
        # Extract batch components with safe shape handling
        states = np.array([exp[1] for exp in batch])
        actions = np.array([exp[2] for exp in batch])
        next_states = np.array([exp[3] for exp in batch])
        
        # Safe reward extraction
        rewards = []
        for exp in batch:
            reward = exp[4]
            if hasattr(reward, '__len__') and len(reward) > 0:
                reward = float(reward[0])
            else:
                reward = float(reward)
            rewards.append(reward)
        rewards = np.array(rewards).reshape(-1, 1)
        
        # Safe done extraction - convert consistently to not_done format
        not_dones = []
        for exp in batch:
            done_flag = exp[5]  # This should be the done flag (1.0=terminal, 0.0=continue)
            if hasattr(done_flag, '__len__') and len(done_flag) > 0:
                done_flag = float(done_flag[0])
            else:
                done_flag = float(done_flag)
            not_dones.append(1.0 - done_flag)  # Convert done to not_done
        not_dones = np.array(not_dones).reshape(-1, 1)
        
        return (states, actions, next_states, rewards, not_dones, idxs, weights)
    
    def update_priorities(self, idxs, errors):
        """Update priorities based on TD errors"""
        for i, idx in enumerate(idxs):
            # Ensure index is valid and within current buffer size
            if idx >= 0 and idx < self.size and i < len(errors):
                error = abs(float(errors[i])) + self.epsilon
                # Prevent priority explosion by capping error
                error = min(error, 100.0)  # Cap TD error to prevent priority explosion
                priority = error ** self.alpha
                self.tree.update(idx, priority)
                self.max_priority = max(self.max_priority, priority)
    
    def update_beta(self):
        """Increase beta towards 1.0"""
        self.beta = min(1.0, self.beta + self.beta_increment)
    
    def get_stats(self):
        """Get buffer statistics"""
        return {
            'size': self.size,
            'max_priority': self.max_priority,
            'beta': self.beta,
            'elite_count': len(self.elite_buffer),
            'elite_min_reward': min([exp[4] for exp in self.elite_buffer]) if self.elite_buffer else 0,
            'elite_max_reward': max([exp[4] for exp in self.elite_buffer]) if self.elite_buffer else 0,
            'dynamic_elite_threshold': self.min_elite_reward,
            'recent_reward_mean': np.mean(self.reward_history) if self.reward_history else 0,
            'recent_reward_std': np.std(self.reward_history) if len(self.reward_history) > 1 else 0
        }
