#!/usr/bin/env python3
"""
TD3-ROS integration for PHYSICAL F1TENTH car.
This version subscribes to real sensor data instead of using gymnasium.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
import numpy as np
import torch
import sys
import os

# Add the parent directory to sys.path to import TD3 modules
# For deployment, the TD3 modules are in the car_deployment root
deployment_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(deployment_root)

from td3 import TD3

class TD3PhysicalCarNode(Node):
    """
    ROS 2 node for running TD3 on physical F1TENTH car
    """
    
    def __init__(self):
        super().__init__('td3_physical_car_node')
        
        self.get_logger().info("🚗 Starting TD3 Physical Car Node")
        
        # Parameters
        self.declare_parameter('model_path', '/home/racecar/td3_deployment/checkpoint_ep_1500.pth')
        self.declare_parameter('device', 'cpu')  # Physical car usually uses CPU
        self.declare_parameter('max_speed', 3.0)  # Slower for safety on physical car
        self.declare_parameter('max_steering', 0.8)
        
        # Get parameters
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        device_name = self.get_parameter('device').get_parameter_value().string_value
        self.max_speed = self.get_parameter('max_speed').get_parameter_value().double_value
        self.max_steering = self.get_parameter('max_steering').get_parameter_value().double_value
        
        # Initialize device
        if device_name == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
            self.get_logger().info(f"Using GPU: {torch.cuda.get_device_name()}")
        else:
            self.device = torch.device('cpu')
            self.get_logger().info("Using CPU")
        
        # Initialize TD3 agent
        state_dim = 1084  # 1080 LiDAR + 4 dynamics
        action_dim = 2    # steering, speed
        max_action = 1.0  # actions are normalized
        
        self.agent = TD3(state_dim, action_dim, max_action, training_device=self.device)
        
        # Load trained model
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
                self.agent.actor.load_state_dict(checkpoint['actor_state_dict'])
                self.get_logger().info(f"✅ Loaded TD3 checkpoint from episode {checkpoint.get('episode', 'unknown')}")
            else:
                self.agent.actor.load_state_dict(checkpoint)
                self.get_logger().info("✅ Loaded TD3 state dict")
            self.agent.actor.eval()
        else:
            self.get_logger().error(f"❌ Model file not found: {model_path}")
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Initialize state tracking
        self.MAX_LIDAR_RANGE = 30.040707
        self.MIN_LIDAR_RANGE = 0.259861
        self.current_scan = None
        self.current_odom = None
        self.last_action = None
        
        # Subscribers (from physical car sensors)
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        
        # Publisher (to physical car drive system)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        
        # Control timer (runs TD3 inference)
        self.control_timer = self.create_timer(0.02, self.control_callback)  # 50Hz
        
        self.get_logger().info("✅ TD3 Physical Car Node ready!")
        
        # Stats
        self.step_count = 0
    
    def scan_callback(self, msg):
        """Receive LiDAR data from physical car"""
        self.current_scan = np.array(msg.ranges, dtype=np.float32)
    
    def odom_callback(self, msg):
        """Receive odometry data from physical car"""
        self.current_odom = msg
    
    def get_state_from_sensors(self):
        """Convert real sensor data to TD3 state format"""
        if self.current_scan is None or self.current_odom is None:
            return None
        
        # Process LiDAR scan (same as training)
        scan = self.current_scan.copy()
        
        # Handle invalid ranges
        scan = np.nan_to_num(scan, nan=self.MAX_LIDAR_RANGE, 
                            posinf=self.MAX_LIDAR_RANGE, 
                            neginf=self.MIN_LIDAR_RANGE)
        
        # Clip and normalize LiDAR to [0, 1]
        scan = np.clip(scan, self.MIN_LIDAR_RANGE, self.MAX_LIDAR_RANGE)
        scan = (scan - self.MIN_LIDAR_RANGE) / (self.MAX_LIDAR_RANGE - self.MIN_LIDAR_RANGE)
        
        # Extract velocity from odometry
        vx = self.current_odom.twist.twist.linear.x / self.max_speed
        vy = self.current_odom.twist.twist.linear.y / self.max_speed
        yaw_rate = self.current_odom.twist.twist.angular.z / 3.0
        
        # Use last action's steering
        if self.last_action is not None:
            steering_angle = self.last_action[0]  # Already normalized
        else:
            steering_angle = 0.0
        
        # Combine all features (same as training)
        state = np.concatenate([
            scan,                    # LiDAR readings [0, 1] - 1080 dims
            [vx],                   # Forward velocity
            [vy],                   # Lateral velocity 
            [yaw_rate],             # Yaw rate
            [steering_angle]        # Steering angle
        ])
        
        return state.astype(np.float32)
    
    def control_callback(self):
        """Main control loop - runs TD3 inference and sends commands"""
        # Get current state from real sensors
        state = self.get_state_from_sensors()
        
        if state is None:
            self.get_logger().warn("Waiting for sensor data...")
            return
        
        # Get action from TD3 policy (deterministic)
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.agent.actor(state_tensor).cpu().numpy().flatten()
        
        # Convert to physical units
        steering = np.clip(action[0] * self.max_steering, -self.max_steering, self.max_steering)
        speed = np.clip(action[1] * self.max_speed, 0.1, self.max_speed)
        
        # Create drive message for physical car
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "ego_racecar/base_link"
        drive_msg.drive.steering_angle = float(steering)
        drive_msg.drive.speed = float(speed)
        
        # Send command to physical car
        self.drive_pub.publish(drive_msg)
        
        # Update tracking
        self.last_action = action
        self.step_count += 1
        
        # Log progress
        if self.step_count % 100 == 0:
            self.get_logger().info(f"Step {self.step_count}: "
                                  f"speed={speed:.2f}m/s, steer={np.degrees(steering):.1f}°")

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = TD3PhysicalCarNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
