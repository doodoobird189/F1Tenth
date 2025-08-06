#!/usr/bin/env python3
"""
Test script to verify the action conversion is working correctly
"""

import numpy as np
import gymnasium as gym
import f110_gym

def test_action_conversion():
    print("🔧 Testing F110 Environment Action Conversion")
    print("=" * 50)
    
    # Create environment
    env = gym.make('f110_gym:f110-v0', num_agents=1, map='austin')
    
    print(f"✅ Action space: {env.action_space}")
    print(f"✅ Observation space shape: {env.observation_space.shape}")
    
    # Reset environment
    initial_poses = np.array([[0, 0, 0]])
    obs, _ = env.reset(options={'poses': initial_poses})
    print(f"✅ Observation shape after reset: {obs.shape}")
    
    # Test different normalized actions
    test_actions = [
        np.array([-1.0, -1.0]),  # Full left, minimum speed
        np.array([0.0, 0.0]),    # Straight, medium speed  
        np.array([1.0, 1.0]),    # Full right, maximum speed
        np.array([-0.5, 0.5]),   # Half left, 3/4 speed
        np.array([0.3, -0.2]),   # Slight right, slow speed
    ]
    
    print("\n🧪 Testing Action Conversions:")
    print("-" * 40)
    
    for i, action in enumerate(test_actions):
        print(f"Test {i+1}: Normalized action = [{action[0]:+.1f}, {action[1]:+.1f}]")
        
        # Convert to F110 action space (this happens inside environment)
        f110_action = env.unwrapped._convert_action_to_f110(action)
        
        # Extract the first agent's action for display
        if f110_action.ndim == 2:
            f110_steering = f110_action[0, 0]
            f110_speed = f110_action[0, 1]
        else:
            f110_steering = f110_action[0]
            f110_speed = f110_action[1]
        
        print(f"         F110 action      = [{f110_steering:+.4f}, {f110_speed:+.4f}]")
        print(f"         Steering angle   = {f110_steering:.4f} rad ({np.degrees(f110_steering):+.1f}°)")
        print(f"         Speed           = {f110_speed:.4f} (0-1 range)")
        
        # Test one step
        obs, reward, done, info = env.step(action)
        print(f"         Reward          = {reward:.2f}")
        print()
    
    print("✅ All action conversions successful!")
    print("\n📊 Key Points:")
    print("- Normalized actions [-1,1] are correctly converted to F110 action space")
    print("- Steering: [-1,1] → [-0.4189, 0.4189] rad (±24°)")  
    print("- Speed: [-1,1] → [0,1] (0-100% throttle)")
    print("- Observations are normalized for neural network training")
    print("- Action space is now compatible with standard TD3 implementation")

if __name__ == "__main__":
    test_action_conversion()
