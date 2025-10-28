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
        
        # SAC Actor network setup (UPDATED: 720 LiDAR + 7 dynamics)
        # State: 720 LiDAR + vx + yaw_rate + rel_heading + curr_steer + curr_speed + prev_steer + prev_speed = 727
        state_dim = 727   # Laser scan (720, downsampled) + dynamics (7)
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
        self.last_scan = None
        self.last_velocity = None
        self.last_data_time = None
        self.last_action = np.array([0.0, 4.5])  # [steering, speed] from previous action (speed starts at mid-range)
        self.relative_heading = 0.0  # Tracking relative heading to centerline
        self.step_count = 0
        
        print("🎯 SAC ROS Driver ready for autonomous racing!")

    def synchronized_callback(self, scan_msg, odom_msg):
        """Process synchronized LiDAR and odometry data"""
        
        # Debug: Log synchronization info occasionally
        if self.step_count % 100 == 1:  # Log first sync and every 100th
            scan_time = scan_msg.header.stamp.sec + scan_msg.header.stamp.nanosec / 1e9
            odom_time = odom_msg.header.stamp.sec + odom_msg.header.stamp.nanosec / 1e9
            time_diff_ms = abs(scan_time - odom_time) * 1000
            self.get_logger().info(f'🔄 Sync #{self.step_count}: scan/odom time diff = {time_diff_ms:.1f}ms')
        
        # --- Process LiDAR ---
        ranges = np.array(scan_msg.ranges)
        # Handle infinite values
        ranges = np.clip(ranges, 0.259861, 30.040707)
        
        # UPDATED: Downsample from 1080 to 720 beams (matches training)
        if len(ranges) == 1080:
            # Take every 1.5th element: indices 0, 1, 3, 4, 6, 7, ... to get 720 values
            indices = np.arange(0, 1080, 1.5).astype(int)
            ranges = ranges[indices]
        
        # Normalize to [0, 1] range like in training
        ranges = (ranges - 0.259861) / (30.040707 - 0.259861)
        self.last_scan = ranges
        
        # --- Process Odometry ---
        # Extract velocity components and normalize exactly like in training
        # vx: [1.0, 8.0] -> [0, 1] (UPDATED to match training MAX_SPEED=8.0)
        vx_raw = odom_msg.twist.twist.linear.x
        vx = (vx_raw - 1.0) / (8.0 - 1.0)  # Normalize to [0, 1]
        
        # yaw_rate: [-3.0, 3.0] -> [0, 1] (clip then normalize)
        yaw_rate_raw = odom_msg.twist.twist.angular.z
        yaw_rate = (np.clip(yaw_rate_raw, -3.0, 3.0) + 3.0) / 6.0  # Normalize to [0, 1]
        
        self.last_velocity = np.array([vx, yaw_rate])
        
        # Mark data as fresh and synchronized
        self.last_data_time = self.get_clock().now()
        
        # Process state and get action
        try:
            # Check if data is available
            if self.last_scan is None or self.last_velocity is None:
                self.get_logger().warn('⚠️ No synchronized data available yet')
                return
            
            # Build state vector to match training format (UPDATED: 727 dimensions)
            # [scan(720), vx(1), yaw_rate(1), rel_heading(1), curr_steer(1), curr_speed(1), prev_steer(1), prev_speed(1)] = 727
            
            # Current action components (normalized)
            # curr_steering: [-0.8, 0.8] -> [0, 1]
            curr_steering_norm = (self.last_action[0] + 0.8) / 1.6
            # curr_speed: [1.0, 8.0] -> [0, 1]
            curr_speed_norm = (self.last_action[1] - 1.0) / 7.0
            
            # Previous action components (same normalization)
            prev_steering_norm = curr_steering_norm  # For first step, prev = curr
            prev_speed_norm = curr_speed_norm
            
            # Relative heading: normalized to [0, 1] (placeholder, needs centerline tracking)
            # For now, use 0.5 (neutral) - in full deployment, compute from centerline
            rel_heading_norm = 0.5
            
            state = np.concatenate([
                self.last_scan,                    # 720 LiDAR readings [0, 1]
                [self.last_velocity[0]],          # vx (normalized [0, 1])
                [self.last_velocity[1]],          # yaw_rate (normalized [0, 1])
                [rel_heading_norm],               # relative heading to centerline [0, 1]
                [curr_steering_norm],             # current steering [0, 1]
                [curr_speed_norm],                # current speed [0, 1]
                [prev_steering_norm],             # previous steering [0, 1]
                [prev_speed_norm]                 # previous speed [0, 1]
            ])
            
            # Get action from SAC policy (deterministic mode for deployment)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                # Use deterministic forward pass (not stochastic sampling)
                action = self.actor.forward(state_tensor)
                action = action.squeeze(0).numpy()
            
            # SAC outputs: [steering_raw, speed_raw]
            # Actor already applies tanh and scaling:
            # steering = 0.8 * tanh(raw) -> [-0.8, 0.8]
            # speed = 4.5 + 3.5 * tanh(raw) -> [1.0, 8.0]
            
            # Extract steering and speed from SAC action
            steering = float(action[0])  # Already in [-0.8, 0.8] range
            speed_raw = float(action[1])  # Already in [1.0, 8.0] range
            
            # SAFETY: Clip speed to 3 m/s for testing purposes (model trained for 8 m/s)
            speed = np.clip(speed_raw, 1.0, 3.0)  # Testing speed limit for safety
            
            # Debug: Log raw vs clipped speeds occasionally
            if self.step_count % 50 == 1:
                self.get_logger().info(f'🐛 Debug - Raw speed: {speed_raw:.2f}, Clipped: {speed:.2f}')
            
            # Store action for next iteration (store the actual commanded values)
            self.last_action = np.array([steering, speed])
            
            # Create and publish drive command
            drive_msg = AckermannDriveStamped()
            drive_msg.header.stamp = self.get_clock().now().to_msg()
            drive_msg.header.frame_id = "base_link"
            
            # Publish the command
            self.drive_publisher.publish(drive_msg)
            
            # Update tracking
            self.step_count += 1
            
            # Periodic logging
            if self.step_count % 50 == 0:
                self.get_logger().info(
                    f"SAC Step {self.step_count}: "
                    f"steering={steering:.3f}, speed={speed:.2f}"
                )
                
        except Exception as e:
            self.get_logger().error(f"Error in SAC callback: {e}")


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
