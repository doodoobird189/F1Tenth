#!/usr/bin/env python3
"""
SAC Model Validation Script
Tests that the SAC model can be loaded and produces valid actions.
"""

import sys
import os
import torch
import numpy as np

# Add SAC directory to path
sys.path.append('/home/ethan/F1Tenth/full_rl/sac')
from model import Actor

def test_sac_model():
    """Test SAC model loading and inference"""
    print("🧪 SAC Model Validation Test")
    print("=" * 35)
    
    # Model parameters
    state_dim = 1083  # 1080 LiDAR + 3 dynamics
    action_dim = 2    # steering + speed
    max_action = 1.0
    
    # Try to load model
    model_path = '/home/ethan/F1Tenth/full_rl/sac/car_deployment/best_sac_model.pth'
    
    print(f"📁 Checking model file: {os.path.basename(model_path)}")
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"✅ Model file found ({file_size:.1f} MB)")
    
    # Initialize SAC actor
    try:
        actor = Actor(state_dim, action_dim, max_action)
        print(f"✅ SAC Actor initialized")
        print(f"   State dim: {state_dim}")
        print(f"   Action dim: {action_dim}")
        print(f"   Parameters: {sum(p.numel() for p in actor.parameters()):,}")
    except Exception as e:
        print(f"❌ Failed to initialize actor: {e}")
        return False
    
    # Load model weights
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
            actor.load_state_dict(checkpoint['actor_state_dict'])
            print(f"✅ Loaded SAC actor from checkpoint")
        else:
            actor.load_state_dict(checkpoint)
            print(f"✅ Loaded SAC actor from state dict")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Set to evaluation mode
    actor.eval()
    print(f"✅ Model set to evaluation mode")
    
    # Test inference
    try:
        # Create dummy state (similar to real sensor data)
        dummy_lidar = np.random.uniform(0.1, 30.0, 1080)  # LiDAR ranges
        dummy_dynamics = np.array([2.0, 0.1, 0.0])        # vx, yaw_rate, steering
        dummy_state = np.concatenate([dummy_lidar, dummy_dynamics])
        
        print(f"\n🎯 Testing SAC Inference:")
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(dummy_state).unsqueeze(0)
            
            # Test deterministic forward pass (for deployment)
            det_action = actor.forward(state_tensor)
            det_action = det_action.squeeze(0).numpy()
            
            # Test stochastic sampling (for training verification)
            stoch_action, log_pi, mean_action = actor.sample(state_tensor)
            stoch_action = stoch_action.squeeze(0).numpy()
            mean_action = mean_action.squeeze(0).numpy()
            log_pi = log_pi.squeeze(0).item()
            
            print(f"   Deterministic action: [{det_action[0]:.3f}, {det_action[1]:.3f}]")
            print(f"   Stochastic action:    [{stoch_action[0]:.3f}, {stoch_action[1]:.3f}]")
            print(f"   Mean action:          [{mean_action[0]:.3f}, {mean_action[1]:.3f}]")
            print(f"   Log probability:      {log_pi:.3f}")
            
            # Validate action ranges
            steering_ok = -0.8 <= det_action[0] <= 0.8
            speed_ok = 1.0 <= det_action[1] <= 8.0
            
            print(f"\n📊 Action Validation:")
            print(f"   Steering range [-0.8, 0.8]: {'✅' if steering_ok else '❌'} ({det_action[0]:.3f})")
            print(f"   Speed range [1.0, 8.0]:     {'✅' if speed_ok else '❌'} ({det_action[1]:.3f})")
            
            if steering_ok and speed_ok:
                print(f"\n🎉 SAC Model Validation PASSED!")
                print(f"   ✅ Model loads correctly")
                print(f"   ✅ Produces valid actions")
                print(f"   ✅ Ready for deployment")
                return True
            else:
                print(f"\n⚠ Action ranges invalid - check model training")
                return False
                
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        return False

def compare_with_td3():
    """Compare SAC model size with TD3"""
    print(f"\n📊 SAC vs TD3 Comparison:")
    
    sac_path = '/home/ethan/F1Tenth/full_rl/sac/car_deployment/best_sac_model.pth'
    td3_path = '/home/ethan/F1Tenth/full_rl/td3/car_deployment/best_sep2_model.pth_actor.pth'
    
    if os.path.exists(sac_path):
        sac_size = os.path.getsize(sac_path) / (1024 * 1024)
        print(f"   SAC model: {sac_size:.1f} MB")
    else:
        print(f"   SAC model: Not found")
    
    if os.path.exists(td3_path):
        td3_size = os.path.getsize(td3_path) / (1024 * 1024)  
        print(f"   TD3 model: {td3_size:.1f} MB")
    else:
        print(f"   TD3 model: Not found")

if __name__ == "__main__":
    success = test_sac_model()
    compare_with_td3()
    
    if success:
        print(f"\n🚀 SAC deployment ready!")
        print(f"   Run: cd ros2_ws && ./test_sac_gazebo.sh")
    else:
        print(f"\n❌ SAC validation failed - check model and training")
    
    sys.exit(0 if success else 1)
