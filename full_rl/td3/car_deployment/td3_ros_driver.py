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
sys.path.append('/home/ethan/F1Tenth/full_rl/td3')
from model import Actor

class TD3ROSDriver(Node):
    def __init__(self):
        super().__init__('td3_ros_driver')
        
        # Load the trained TD3 model - FIXED PATH
        model_path = '/home/ethan/F1Tenth/full_rl/td3/data/models/checkpoint_ep_850.pth'
        
        # TD3 Actor network setup (UPDATED: includes previous action - 4 dynamics features)
        state_dim = 1084  # Laser scan (1080) + dynamics (4: vx, yaw_rate, prev_steering, prev_speed)
        action_dim = 2    # Speed and steering
        max_action = 1.0
        
        self.actor = Actor(state_dim, action_dim, max_action)
        
        # FIXED: Load checkpoint and extract actor state dict
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
            # Full checkpoint with metadata
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.get_logger().info(f'Loaded TD3 checkpoint from: {model_path}')
            if 'episode' in checkpoint:
                self.get_logger().info(f'Model trained for {checkpoint["episode"]} episodes with reward {checkpoint.get("reward", "unknown")}')
        else:
            # Direct state dict (fallback)
            self.actor.load_state_dict(checkpoint)
            self.get_logger().info(f'Loaded TD3 state dict from: {model_path}')
        
        self.actor.eval()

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
            slop=0.05  # 50 ms allowed difference
        )
        self.sync.registerCallback(self.synced_callback)
        
        # State tracking
        self.last_scan = None
        self.last_velocity = None
        self.last_data_time = None  # Track when last synchronized data arrived
        self.last_action = np.array([0.0, 0.0])  # [steering, speed] from previous action
        self.control_timer = self.create_timer(0.1, self.control_loop)  # 10 Hz control
        
        self.get_logger().info('TD3 ROS Driver initialized with synchronized message filtering!')
        self.get_logger().info('🔄 Using message_filters for scan/odom synchronization (±50ms)')
    
    def synced_callback(self, scan_msg, odom_msg):
        """Synchronized scan + odometry callback using message_filters"""
        
        # Debug: Log synchronization info occasionally
        if not hasattr(self, 'sync_count'):
            self.sync_count = 0
        self.sync_count += 1
        
        if self.sync_count % 100 == 1:  # Log first sync and every 100th
            scan_time = scan_msg.header.stamp.sec + scan_msg.header.stamp.nanosec / 1e9
            odom_time = odom_msg.header.stamp.sec + odom_msg.header.stamp.nanosec / 1e9
            time_diff_ms = abs(scan_time - odom_time) * 1000
            self.get_logger().info(f'🔄 Sync #{self.sync_count}: scan/odom time diff = {time_diff_ms:.1f}ms')
        
        # --- Process LiDAR ---
        ranges = np.array(scan_msg.ranges)
        # Handle infinite values
        ranges = np.clip(ranges, 0.259861, 30.040707)
        # Normalize to [0, 1] range like in training
        ranges = (ranges - 0.259861) / (30.040707 - 0.259861)
        self.last_scan = ranges
        
        # --- Process Odometry ---
        # Extract velocity components and normalize exactly like in training
        # vx: [1.0, 6.0] -> [0, 1] (updated to match training MAX_SPEED=6.0)
        vx_raw = odom_msg.twist.twist.linear.x
        vx = (vx_raw - 1.0) / (6.0 - 1.0)  # Normalize to [0, 1]
        
        # yaw_rate: [-3.0, 3.0] -> [0, 1] (clip then normalize)
        yaw_rate_raw = odom_msg.twist.twist.angular.z
        yaw_rate = (np.clip(yaw_rate_raw, -3.0, 3.0) + 3.0) / 6.0  # Normalize to [0, 1]
        
        self.last_velocity = np.array([vx, yaw_rate])
        
        # Mark data as fresh and synchronized
        self.last_data_time = self.get_clock().now()
    
    def control_loop(self):
        """Control loop that runs at 10 Hz - uses most recent synchronized data"""
        if self.last_scan is None or self.last_velocity is None:
            self.get_logger().warn('⚠️ No synchronized data available yet')
            return
        
        # Check if data is reasonably fresh (within 200ms)
        if self.last_data_time is not None:
            age_ms = (self.get_clock().now() - self.last_data_time).nanoseconds / 1e6
            if age_ms > 200:  # 200ms threshold
                self.get_logger().warn(f'⚠️ Using stale data: {age_ms:.1f}ms old')
        
        try:
            # Build state vector to match training format (UPDATED: includes prev_steering AND prev_speed)
            # [scan(1080), vx(1), yaw_rate(1), prev_steering(1), prev_speed(1)] = 1084 features
            
            # Normalize previous action components to [0, 1] range like in training
            # prev_steering: [-0.8, 0.8] -> [0, 1]
            prev_steering_norm = (self.last_action[0] + 0.8) / 1.6
            # prev_speed: [1.0, 8.0] -> [0, 1] (use training max speed range)
            prev_speed_norm = (self.last_action[1] - 1.0) / 7.0
            
            state = np.concatenate([
                self.last_scan,                    # 1080 LiDAR readings [0, 1]
                [self.last_velocity[0]],          # vx (normalized [0, 1])
                [self.last_velocity[1]],          # yaw_rate (normalized)  
                [prev_steering_norm],             # previous steering [0, 1]
                [prev_speed_norm]                 # previous speed [0, 1]
            ])
            
            # Get action from policy
            state_tensor = torch.FloatTensor(state).unsqueeze(0)  # Add batch dim
            with torch.no_grad():
                action_tensor = self.actor(state_tensor)
                action = action_tensor.cpu().numpy().flatten()
            
            # TD3 outputs: [steering_raw, speed_raw]
            # Convert to actual control values
            steering = np.clip(action[0], -0.8, 0.8)  # Already in correct range
            speed_raw = action[1]  # Raw TD3 output (could be 1-8 m/s)
            speed = np.clip(speed_raw, 1.0, 2.0)     # VERY CONSERVATIVE: Max 2 m/s for testing
            
            # OPTIONAL: Force constant slow speed for testing
            # speed = 1.5  # Uncomment this line to force 1.5 m/s constant speed
            
            # Debug: Log raw vs clipped speeds occasionally
            if self.sync_count % 50 == 1:
                self.get_logger().info(f'🐛 Debug - Raw speed: {speed_raw:.2f}, Clipped: {speed:.2f}')
            
            # Store action for next iteration
            self.last_action = action
            
            # Create and publish drive message
            drive_msg = AckermannDriveStamped()
            drive_msg.header.stamp = self.get_clock().now().to_msg()
            drive_msg.header.frame_id = "base_link"
            drive_msg.drive.steering_angle = float(steering)
            drive_msg.drive.speed = float(speed)
            
            self.drive_publisher.publish(drive_msg)
            
            # Log occasionally
            if self.sync_count % 50 == 1:  # Every 5 seconds at 10Hz
                self.get_logger().info(f'🏎️  Control: steering={steering:.3f}, speed={speed:.2f}')
                
        except Exception as e:
            self.get_logger().error(f'❌ Control loop error: {e}')


def main(args=None):
    rclpy.init(args=args)
    
    try:
        td3_driver = TD3ROSDriver()
        print('🏁 TD3 ROS Driver started! Press Ctrl+C to stop.')
        rclpy.spin(td3_driver)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()
