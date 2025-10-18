#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import torch
import numpy as np
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
import sys
import os

# Add the parent directory to sys.path to import modules
sys.path.append('/home/ethan/F1Tenth/full_rl/sac')
from model import Actor

class SACROSDriver(Node):
    def __init__(self):
        super().__init__('sac_ros_driver')
        
        # Load the trained SAC model
        model_path = '/home/ethan/F1Tenth/full_rl/sac/car_deployment/best_sac_model.pth'
        
        # SAC Actor network setup (matches TD3 state dimensions)
        state_dim = 1083  # Laser scan (1080) + dynamics (3: vx, yaw_rate, steering)
        action_dim = 2    # Speed and steering
        max_action = 1.0
        
        self.actor = Actor(state_dim, action_dim, max_action)
        
        # Load SAC model (handle both checkpoint and direct state_dict formats)
        try:
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
                if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
                    # Checkpoint format
                    self.actor.load_state_dict(checkpoint['actor_state_dict'])
                    print(f"✅ Loaded SAC actor from checkpoint: {model_path}")
                else:
                    # Direct state_dict format
                    self.actor.load_state_dict(checkpoint)
                    print(f"✅ Loaded SAC actor from state dict: {model_path}")
            else:
                print(f"❌ Model file not found: {model_path}")
                print("Available model files:")
                model_dir = os.path.dirname(model_path)
                if os.path.exists(model_dir):
                    for f in os.listdir(model_dir):
                        if f.endswith('.pth'):
                            print(f"  - {f}")
                # Try to load from data/models if available
                fallback_path = '/home/ethan/F1Tenth/full_rl/sac/data/models/best_checkpoint.pth'
                if os.path.exists(fallback_path):
                    checkpoint = torch.load(fallback_path, map_location='cpu', weights_only=True)
                    if 'actor_state_dict' in checkpoint:
                        self.actor.load_state_dict(checkpoint['actor_state_dict'])
                        print(f"✅ Loaded SAC actor from fallback: {fallback_path}")
                    else:
                        print(f"❌ Invalid checkpoint format in fallback model")
                        sys.exit(1)
                else:
                    print(f"❌ No trained SAC model found. Please train a model first.")
                    sys.exit(1)
        except Exception as e:
            print(f"❌ Error loading SAC model: {e}")
            sys.exit(1)
        
        self.actor.eval()
        print("🚗 SAC ROS Driver initialized successfully")
        
        # ROS2 Publishers
        self.drive_publisher = self.create_publisher(
            AckermannDriveStamped, 
            '/drive', 
            10
        )
        
        # Synchronized subscribers using message_filters
        self.scan_sub = Subscriber(self, LaserScan, '/scan')
        self.odom_sub = Subscriber(self, Odometry, '/ego_racecar/odom')
        
        # Approximate time synchronizer (allows 50ms timestamp difference)
        self.sync = ApproximateTimeSynchronizer(
            [self.scan_sub, self.odom_sub],
            queue_size=10,
            slop=0.05  # 50ms tolerance
        )
        self.sync.registerCallback(self.synchronized_callback)
        
        # State tracking
        self.last_steering = 0.0
        self.step_count = 0
        
        print("🎯 SAC ROS Driver ready for autonomous racing!")

    def synchronized_callback(self, scan_msg, odom_msg):
        """Process synchronized LiDAR and odometry data"""
        try:
            # Extract state information
            state = self.process_observations(scan_msg, odom_msg)
            
            # Get action from SAC policy (deterministic mode for deployment)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                # Use deterministic forward pass (not stochastic sampling)
                action = self.actor.forward(state_tensor)
                action = action.squeeze(0).numpy()
            
            # Create and publish drive command
            drive_msg = AckermannDriveStamped()
            drive_msg.header.stamp = self.get_clock().now().to_msg()
            drive_msg.header.frame_id = "base_link"
            
            # Extract steering and speed from SAC action
            steering = float(action[0])  # Already in [-0.8, 0.8] range
            speed = float(action[1])     # Already in [1.0, 8.0] range
            
            # SAFETY: Clip speed to 3 m/s for testing purposes (model trained for 8 m/s)
            speed = np.clip(speed, 0.1, 3.0)  # Testing speed limit for safety
            
            # Apply action to drive message
            drive_msg.drive.steering_angle = steering
            drive_msg.drive.speed = speed
            
            # Publish the command
            self.drive_publisher.publish(drive_msg)
            
            # Update tracking
            self.last_steering = steering
            self.step_count += 1
            
            # Periodic logging
            if self.step_count % 50 == 0:
                self.get_logger().info(
                    f"SAC Step {self.step_count}: "
                    f"steering={steering:.3f}, speed={speed:.2f}"
                )
                
        except Exception as e:
            self.get_logger().error(f"Error in SAC callback: {e}")

    def process_observations(self, scan_msg, odom_msg):
        """Convert ROS messages to state vector for SAC"""
        # Process LiDAR scan (1080 values)
        lidar_data = np.array(scan_msg.ranges)
        
        # Handle infinite and NaN values
        lidar_data = np.nan_to_num(lidar_data, 
                                  nan=30.0,      # Replace NaN with max range
                                  posinf=30.0,   # Replace +inf with max range  
                                  neginf=0.0)    # Replace -inf with 0
        
        # Ensure exactly 1080 LiDAR points
        if len(lidar_data) != 1080:
            if len(lidar_data) > 1080:
                lidar_data = lidar_data[:1080]
            else:
                # Pad with max range values
                padding = np.full(1080 - len(lidar_data), 30.0)
                lidar_data = np.concatenate([lidar_data, padding])
        
        # Extract vehicle dynamics from odometry
        vx = odom_msg.twist.twist.linear.x      # Longitudinal velocity
        yaw_rate = odom_msg.twist.twist.angular.z  # Angular velocity
        steering = self.last_steering             # Current steering angle
        
        # Combine into state vector (1083 dimensions)
        dynamics = np.array([vx, yaw_rate, steering])
        state = np.concatenate([lidar_data, dynamics])
        
        return state

def main(args=None):
    """Main function to run the SAC ROS driver"""
    print("🚀 Starting SAC ROS Driver for F1TENTH")
    
    rclpy.init(args=args)
    
    try:
        sac_driver = SACROSDriver()
        print("🏁 SAC autonomous racing active - press Ctrl+C to stop")
        rclpy.spin(sac_driver)
    except KeyboardInterrupt:
        print("\n🛑 SAC Driver stopped by user")
    except Exception as e:
        print(f"❌ SAC Driver error: {e}")
    finally:
        if 'sac_driver' in locals():
            sac_driver.destroy_node()
        rclpy.shutdown()
        print("👋 SAC ROS Driver shutdown complete")

if __name__ == '__main__':
    main()
