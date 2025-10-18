#!/usr/bin/env python3
"""
Test script to validate TD3 model loading and basic inference.
Run this before deploying to ROS to ensure everything works.
"""

import sys
import os
import numpy as np
import torch

# Add parent directory for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from td3 import TD3
from config import Config

def test_model_loading(model_path):
    """Test loading and running inference with the TD3 model"""
    
    print(f"🧪 Testing TD3 model: {model_path}")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    # Initialize device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✅ Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("⚠️  Using CPU")
    
    try:
        # Initialize TD3 agent (same as in ROS node)
        state_dim = 1084  # 1080 LiDAR + 4 dynamics
        action_dim = 2    # steering, speed
        max_action = 1.0
        
        agent = TD3(state_dim, action_dim, max_action, training_device=device, use_prioritized=False)
        print("✅ TD3 agent initialized")
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
            agent.actor.load_state_dict(checkpoint['actor_state_dict'])
            print("✅ Loaded full checkpoint")
            if 'episode' in checkpoint:
                print(f"   Trained for {checkpoint['episode']} episodes")
            if 'best_reward' in checkpoint:
                print(f"   Best reward: {checkpoint['best_reward']:.3f}")
        else:
            agent.actor.load_state_dict(checkpoint)
            print("✅ Loaded state dict")
        
        agent.actor.eval()
        print("✅ Model set to evaluation mode")
        
        # Test inference with dummy data
        print("\n🔍 Testing inference...")
        
        # Create dummy state (matching expected format)
        lidar_dummy = np.random.uniform(0, 1, 1080)  # Normalized LiDAR
        dynamics_dummy = np.array([0.5, 0.0, 0.1, 0.0])  # vx, vy, yaw_rate, steering
        state_dummy = np.concatenate([lidar_dummy, dynamics_dummy]).astype(np.float32)
        
        print(f"   State shape: {state_dummy.shape}")
        print(f"   State range: [{state_dummy.min():.3f}, {state_dummy.max():.3f}]")
        
        # Run inference
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_dummy.reshape(1, -1)).to(device)
            action = agent.actor(state_tensor).cpu().numpy().flatten()
        
        print(f"   Action shape: {action.shape}")
        print(f"   Raw action: [{action[0]:.3f}, {action[1]:.3f}]")
        
        # Convert to physical units (as in ROS node)
        max_steering = 0.8
        max_speed = 6.0
        steering_phys = np.clip(action[0] * max_steering, -max_steering, max_steering)
        speed_phys = np.clip(action[1] * max_speed, 0.1, max_speed)
        
        print(f"   Physical steering: {steering_phys:.3f} rad ({np.degrees(steering_phys):.1f}°)")
        print(f"   Physical speed: {speed_phys:.3f} m/s")
        
        # Check for reasonable values
        if abs(steering_phys) > 1.0:
            print("⚠️  Warning: Large steering angle detected")
        if speed_phys < 0.1 or speed_phys > 10.0:
            print("⚠️  Warning: Unusual speed command")
        
        print("✅ Inference test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_observation_processing():
    """Test the observation processing pipeline"""
    
    print("\n🔍 Testing observation processing...")
    
    # Simulate typical F1TENTH observations
    MAX_LIDAR_RANGE = 30.040707
    MIN_LIDAR_RANGE = 0.259861
    
    # Create dummy LiDAR scan
    scan_raw = np.random.uniform(MIN_LIDAR_RANGE, MAX_LIDAR_RANGE, 1080)
    # Add some inf values (common in real LiDAR)
    scan_raw[100:110] = np.inf
    scan_raw[500] = np.nan
    
    # Process like in ROS node
    scan = np.nan_to_num(scan_raw, nan=MAX_LIDAR_RANGE, 
                        posinf=MAX_LIDAR_RANGE, 
                        neginf=MIN_LIDAR_RANGE)
    scan = np.clip(scan, MIN_LIDAR_RANGE, MAX_LIDAR_RANGE)
    scan_norm = (scan - MIN_LIDAR_RANGE) / (MAX_LIDAR_RANGE - MIN_LIDAR_RANGE)
    
    # Dummy dynamics
    vx, vy, yaw_rate = 4.0, 0.2, 0.5
    last_steering = 0.1
    
    # Normalize dynamics
    vx_norm = vx / 8.0
    vy_norm = vy / 8.0  
    yaw_rate_norm = yaw_rate / 3.0
    
    # Combine state
    state = np.concatenate([
        scan_norm,
        [vx_norm, vy_norm, yaw_rate_norm, last_steering]
    ]).astype(np.float32)
    
    print(f"   Processed scan range: [{scan_norm.min():.3f}, {scan_norm.max():.3f}]")
    print(f"   Dynamics: vx={vx_norm:.3f}, vy={vy_norm:.3f}, yaw_rate={yaw_rate_norm:.3f}")
    print(f"   Final state shape: {state.shape}")
    print(f"   State range: [{state.min():.3f}, {state.max():.3f}]")
    
    if state.shape[0] != 1084:
        print(f"❌ Wrong state dimension: expected 1084, got {state.shape[0]}")
        return False
    
    print("✅ Observation processing test passed!")
    return True

def main():
    """Main test function"""
    
    print("🚀 TD3 ROS Integration Test Suite\n")
    
    # Test observation processing first
    if not test_observation_processing():
        print("❌ Observation processing test failed")
        return
    
    # Default model path
    default_model = "/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth"
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = default_model
    
    # Test model loading
    if test_model_loading(model_path):
        print(f"\n🎉 All tests passed! Model ready for ROS deployment.")
        print(f"\nTo deploy in ROS:")
        print(f"ros2 launch f1tenth_td3 td3_driver.launch.py model_path:={model_path}")
    else:
        print(f"\n❌ Tests failed. Please check your model and dependencies.")

if __name__ == "__main__":
    main()
