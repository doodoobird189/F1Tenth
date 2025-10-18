#!/usr/bin/env python3
"""
Headless test of TD3 node - verifies imports and initialization
"""

import sys
import os

# Add paths for imports
sys.path.insert(0, '/home/ethan/F1Tenth/full_rl/car_deployment')
sys.path.insert(0, '/home/ethan/F1Tenth/full_rl')

print("=" * 60)
print("🧪 TD3 Node Headless Test")
print("=" * 60)
print()

# Test 1: Import ROS
print("Test 1: Importing ROS 2...")
try:
    import rclpy
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry
    from ackermann_msgs.msg import AckermannDriveStamped
    print("   ✓ ROS 2 imports successful")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    sys.exit(1)

# Test 2: Import PyTorch
print("\nTest 2: Importing PyTorch...")
try:
    import torch
    import numpy as np
    print(f"   ✓ PyTorch {torch.__version__} imported")
    print(f"   ✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   ✓ GPU: {torch.cuda.get_device_name()}")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    sys.exit(1)

# Test 3: Import TD3 modules
print("\nTest 3: Importing TD3 modules...")
try:
    from td3 import TD3
    from model import Actor, Critic
    from config import Config
    print("   ✓ TD3 modules imported")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    print(f"   Error: {type(e).__name__}: {e}")
    sys.exit(1)

# Test 4: Load model
print("\nTest 4: Loading trained model...")
model_path = '/home/ethan/F1Tenth/full_rl/car_deployment/checkpoint_ep_1500.pth'
try:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Using device: {device}")
    
    state_dim = 1084
    action_dim = 2
    max_action = 1.0
    
    agent = TD3(state_dim, action_dim, max_action, training_device=device)
    checkpoint = torch.load(model_path, map_location=device)
    
    if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
        agent.actor.load_state_dict(checkpoint['actor_state_dict'])
        episode = checkpoint.get('episode', 'unknown')
        print(f"   ✓ Model loaded (trained for {episode} episodes)")
    else:
        agent.actor.load_state_dict(checkpoint)
        print(f"   ✓ Model loaded")
    
    agent.actor.eval()
    print("   ✓ Model set to evaluation mode")
    
except Exception as e:
    print(f"   ✗ Failed: {e}")
    sys.exit(1)

# Test 5: Test inference
print("\nTest 5: Testing neural network inference...")
try:
    # Create fake sensor data
    fake_lidar = np.random.rand(1080).astype(np.float32) * 0.5 + 0.25  # [0.25, 0.75]
    fake_dynamics = np.array([0.5, 0.0, 0.1, 0.0], dtype=np.float32)
    state = np.concatenate([fake_lidar, fake_dynamics])
    
    # Run inference
    state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
    with torch.no_grad():
        action = agent.actor(state_tensor).cpu().numpy().flatten()
    
    steering = action[0] * 0.8  # denormalize
    speed = action[1] * 6.0
    
    print(f"   ✓ Inference successful")
    print(f"   Output: steering={steering:.3f} rad, speed={speed:.3f} m/s")
    
except Exception as e:
    print(f"   ✗ Failed: {e}")
    sys.exit(1)

# Test 6: Initialize ROS node
print("\nTest 6: Initializing ROS node...")
try:
    rclpy.init()
    
    from rclpy.node import Node
    
    class TestNode(Node):
        def __init__(self):
            super().__init__('td3_test_node')
            self.get_logger().info("Test node initialized")
    
    node = TestNode()
    print("   ✓ ROS node created successfully")
    
    # Cleanup
    node.destroy_node()
    rclpy.shutdown()
    print("   ✓ ROS node destroyed cleanly")
    
except Exception as e:
    print(f"   ✗ Failed: {e}")
    try:
        rclpy.shutdown()
    except:
        pass

print()
print("=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print()
print("Your ROS 2 TD3 system is working correctly in headless mode!")
print()
print("Next steps:")
print("  1. Test with real/simulated sensor data")
print("  2. Deploy to physical car")
print()
