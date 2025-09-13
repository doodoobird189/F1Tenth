#!/usr/bin/env python3
"""
Quick test of Prioritized Experience Replay implementation
"""

import numpy as np
import torch
from prioritized_buffer import PrioritizedReplayBuffer

def test_prioritized_buffer():
    print("🧪 Testing Prioritized Experience Replay Buffer...")
    
    # Create buffer
    state_dim = 1083  # F1TENTH state dimension
    action_dim = 2    # steering, speed
    buffer = PrioritizedReplayBuffer(state_dim, action_dim, max_size=1000)
    
    print(f"✅ Buffer created: {state_dim}D state, {action_dim}D action")
    
    # Add some experiences with varying rewards
    for i in range(100):
        state = np.random.random(state_dim)
        action = np.random.random(action_dim)
        next_state = np.random.random(state_dim)
        reward = np.random.random() * (2.0 if i % 10 == 0 else 0.5)  # Some high rewards
        done = False
        
        buffer.add(state, action, next_state, reward, done)
    
    print(f"✅ Added 100 experiences to buffer")
    
    # Sample a batch
    batch = buffer.sample(32)
    if batch is not None:
        states, actions, next_states, rewards, not_dones, idxs, weights = batch
        print(f"✅ Sampled batch: {states.shape}, weights range: [{weights.min():.3f}, {weights.max():.3f}]")
        
        # Simulate TD errors and update priorities
        td_errors = np.random.random(len(idxs)) * 0.5
        buffer.update_priorities(idxs, td_errors)
        print(f"✅ Updated priorities with TD errors")
        
        # Get buffer stats
        stats = buffer.get_stats()
        print(f"📊 Buffer stats: {stats}")
        
        return True
    else:
        print("❌ Failed to sample batch")
        return False

if __name__ == "__main__":
    success = test_prioritized_buffer()
    if success:
        print("🎉 Prioritized Experience Replay test completed successfully!")
    else:
        print("💥 Test failed!")
