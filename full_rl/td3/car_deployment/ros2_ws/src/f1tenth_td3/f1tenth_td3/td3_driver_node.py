#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
import numpy as np
import torch
import os
import sys
from typing import Optional

# Add the parent directory to sys.path to import TD3 modules
# Try multiple paths: installed location, source location, and deployment root
possible_paths = [
    os.path.join(os.path.dirname(__file__), '..'),  # Parent of module
    '/home/ethan/F1Tenth/full_rl/car_deployment',    # Deployment root
    '/home/ethan/F1Tenth/full_rl',                  # Project root
]
for path in possible_paths:
    if os.path.exists(os.path.join(path, 'td3.py')):
        sys.path.insert(0, path)
        break

from td3 import TD3
from config import Config

class TD3DriverNode(Node):
    """
    ROS 2 node that loads a trained TD3 policy and drives the F1TENTH car.
    
    Subscribes to:
    - /scan (LaserScan): LiDAR data
    - /odom (Odometry): Vehicle dynamics (velocity, angular velocity)
    
    Publishes to:
    - /drive (AckermannDriveStamped): Control commands
    """
    
    def __init__(self):
        super().__init__('td3_driver')
        
        # Parameters
        self.declare_parameter('model_path', '/home/ethan/F1Tenth/full_rl/car_deployment/checkpoint_ep_1500.pth')
        self.declare_parameter('device', 'cuda')  # or 'cpu'
        self.declare_parameter('max_speed', 8.0)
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
        state_dim = 1084  # 1080 LiDAR + 4 dynamics (vx, vy, yaw_rate, steering)
        action_dim = 2    # steering, speed
        max_action = 1.0  # actions are normalized
        
        self.agent = TD3(state_dim, action_dim, max_action, training_device=self.device)
        
        # Load trained model
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
                # Full checkpoint with metadata
                self.agent.actor.load_state_dict(checkpoint['actor_state_dict'])
                self.get_logger().info(f"Loaded TD3 checkpoint from {model_path}")
                if 'episode' in checkpoint:
                    self.get_logger().info(f"Model trained for {checkpoint['episode']} episodes")
            else:
                # Direct state dict
                self.agent.actor.load_state_dict(checkpoint)
                self.get_logger().info(f"Loaded TD3 state dict from {model_path}")
            
            # Set to evaluation mode
            self.agent.actor.eval()
        else:
            self.get_logger().error(f"Model file not found: {model_path}")
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Initialize state tracking
        self.last_action = None
        self.current_scan = None
        self.current_odom = None
        self.state_ready = False
        
        # Observation normalization constants (from your training)
        self.MAX_LIDAR_RANGE = 30.040707
        self.MIN_LIDAR_RANGE = 0.259861
        
        # Publishers
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, 
            '/drive', 
            10
        )
        
        # Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )
        
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        # Control timer - run at 50Hz (matching typical F1TENTH control rate)
        self.control_timer = self.create_timer(0.02, self.control_callback)
        
        self.get_logger().info("TD3 Driver Node initialized successfully!")
        self.get_logger().info(f"Listening to /scan and /odom, publishing to /drive")
    
    def scan_callback(self, msg: LaserScan):
        """Process incoming LiDAR scan"""
        self.current_scan = np.array(msg.ranges, dtype=np.float32)
        self.check_state_ready()
    
    def odom_callback(self, msg: Odometry):
        """Process incoming odometry data"""
        self.current_odom = msg
        self.check_state_ready()
    
    def check_state_ready(self):
        """Check if we have all necessary data for inference"""
        self.state_ready = (self.current_scan is not None and 
                           self.current_odom is not None)
    
    def get_state_from_observations(self) -> Optional[np.ndarray]:
        """
        Convert ROS observations to the state format expected by TD3.
        This matches the preprocessing from your training code.
        """
        if not self.state_ready:
            return None
        
        # Process LiDAR scan
        scan = self.current_scan.copy()
        
        # Handle invalid ranges (inf, nan) by replacing with max range
        scan = np.nan_to_num(scan, nan=self.MAX_LIDAR_RANGE, 
                            posinf=self.MAX_LIDAR_RANGE, 
                            neginf=self.MIN_LIDAR_RANGE)
        
        # Clip and normalize LiDAR to [0, 1]
        scan = np.clip(scan, self.MIN_LIDAR_RANGE, self.MAX_LIDAR_RANGE)
        scan = (scan - self.MIN_LIDAR_RANGE) / (self.MAX_LIDAR_RANGE - self.MIN_LIDAR_RANGE)
        
        # Extract velocity and dynamics from odometry
        twist = self.current_odom.twist.twist
        vx = twist.linear.x / self.max_speed    # Normalize by max speed
        vy = twist.linear.y / self.max_speed    # Normalize by max speed  
        yaw_rate = twist.angular.z / 3.0        # Normalize by reasonable max yaw rate
        
        # Use last action's steering (or 0.0 if first step)
        if self.last_action is not None:
            steering_angle = self.last_action[0]  # Already normalized in [-1, 1]
        else:
            steering_angle = 0.0
        
        # Combine all features (matching training format)
        state = np.concatenate([
            scan,                    # LiDAR readings [0, 1] - 1080 dims
            [vx],                   # Forward velocity [-1, 1]
            [vy],                   # Lateral velocity [-1, 1]
            [yaw_rate],             # Yaw rate [-1, 1]
            [steering_angle]        # Steering angle [-1, 1]
        ])
        
        return state.astype(np.float32)
    
    def select_action_deterministic(self, state: np.ndarray) -> np.ndarray:
        """
        Select action using the trained TD3 policy (deterministic, no exploration noise).
        """
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        
        with torch.no_grad():
            action = self.agent.actor(state_tensor).cpu().numpy().flatten()
        
        return action
    
    def control_callback(self):
        """Main control loop - called at 50Hz"""
        if not self.state_ready:
            return
        
        try:
            # Get current state
            state = self.get_state_from_observations()
            if state is None:
                return
            
            # Get action from TD3 policy
            action = self.select_action_deterministic(state)
            
            # Convert normalized action to actual control commands
            # action[0] = steering [-1, 1] -> [-max_steering, max_steering]
            # action[1] = speed [-1, 1] -> [0, max_speed] (clamp to positive)
            steering = np.clip(action[0] * self.max_steering, -self.max_steering, self.max_steering)
            speed = np.clip(action[1] * self.max_speed, 0.1, self.max_speed)  # Min speed 0.1 m/s
            
            # SAFETY: Clip speed to 3 m/s for testing purposes (model trained for 8 m/s)
            speed = np.clip(speed, 0.1, 3.0)  # Testing speed limit for safety
            
            # Create and publish drive command
            drive_msg = AckermannDriveStamped()
            drive_msg.header.stamp = self.get_clock().now().to_msg()
            drive_msg.header.frame_id = "base_link"
            
            drive_msg.drive.steering_angle = float(steering)
            drive_msg.drive.speed = float(speed)
            
            self.drive_pub.publish(drive_msg)
            
            # Store action for next iteration
            self.last_action = action
            
            # Optional: Log control commands (reduce frequency for less spam)
            if hasattr(self, '_log_counter'):
                self._log_counter += 1
            else:
                self._log_counter = 0
                
            if self._log_counter % 25 == 0:  # Log every 0.5 seconds
                self.get_logger().info(
                    f"Control: steering={steering:.3f}, speed={speed:.3f}"
                )
        
        except Exception as e:
            self.get_logger().error(f"Error in control callback: {e}")

def main(args=None):
    """Main entry point"""
    rclpy.init(args=args)
    
    try:
        node = TD3DriverNode()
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
