#!/usr/bin/env python3
"""
TD3 Gazebo Bridge - Controls 3D F1TENTH car in Gazebo using trained TD3 policy.
This subscribes to real Gazebo sensor data and publishes control commands.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import numpy as np
import torch
import sys
import os

# Add the parent directory to sys.path to import TD3 modules
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from td3 import TD3
from config import Config

class TD3GazeboBridge(Node):
    """
    ROS 2 node that controls F1TENTH car in Gazebo using TD3 policy.
    """
    
    def __init__(self):
        super().__init__('td3_gazebo_bridge')
        
        self.get_logger().info("🚀 Starting TD3 Gazebo Bridge")
        
        # Parameters
        self.declare_parameter('model_path', '/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('max_speed', 6.0)
        self.declare_parameter('max_steering', 0.6)
        self.declare_parameter('control_frequency', 20.0)  # Lower for Gazebo
        
        # Get parameters
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        device_name = self.get_parameter('device').get_parameter_value().string_value
        self.max_speed = self.get_parameter('max_speed').get_parameter_value().double_value
        self.max_steering = self.get_parameter('max_steering').get_parameter_value().double_value
        control_freq = self.get_parameter('control_frequency').get_parameter_value().double_value
        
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
        self.current_scan = None
        self.current_odom = None
        self.last_action = None
        self.state_ready = False
        
        # Observation normalization constants
        self.MAX_LIDAR_RANGE = 30.040707
        self.MIN_LIDAR_RANGE = 0.259861
        
        # Publishers and Subscribers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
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
        
        # Control timer
        self.control_timer = self.create_timer(1.0/control_freq, self.control_callback)
        
        self.get_logger().info(f"✅ TD3 Gazebo Bridge ready! Publishing at {control_freq} Hz")
        
        # Stats
        self.step_count = 0
    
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
    
    def get_state_from_sensors(self):
        """Convert Gazebo sensor data to TD3 state format"""
        if not self.state_ready:
            return None
        
        # Process LiDAR scan
        scan = self.current_scan.copy()
        
        # Handle invalid ranges (inf, nan) by replacing with max range
        scan = np.nan_to_num(scan, nan=self.MAX_LIDAR_RANGE, 
                            posinf=self.MAX_LIDAR_RANGE, 
                            neginf=self.MIN_LIDAR_RANGE)
        
        # Ensure we have exactly 1080 points (pad or truncate if needed)
        if len(scan) != 1080:
            if len(scan) > 1080:
                # Subsample to 1080 points
                indices = np.linspace(0, len(scan)-1, 1080, dtype=int)
                scan = scan[indices]
            else:
                # Pad with max range values
                scan = np.pad(scan, (0, 1080 - len(scan)), 'constant', constant_values=self.MAX_LIDAR_RANGE)
        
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
    
    def control_callback(self):
        """Main control loop"""
        if not self.state_ready:
            return
        
        try:
            # Get current state
            state = self.get_state_from_sensors()
            if state is None:
                return
            
            # Get action from TD3 policy (deterministic, no exploration noise)
            state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
            
            with torch.no_grad():
                action = self.agent.actor(state_tensor).cpu().numpy().flatten()
            
            # Convert normalized action to actual control commands
            # action[0] = steering [-1, 1] -> angular velocity for Gazebo
            # action[1] = speed [-1, 1] -> linear velocity [0, max_speed]
            steering_cmd = np.clip(action[0] * self.max_steering, -self.max_steering, self.max_steering)
            speed_cmd = np.clip(action[1] * self.max_speed, 0.1, self.max_speed)  # Min speed 0.1 m/s
            
            # Create and publish Twist command for Gazebo
            cmd_msg = Twist()
            cmd_msg.linear.x = float(speed_cmd)
            cmd_msg.linear.y = 0.0
            cmd_msg.linear.z = 0.0
            cmd_msg.angular.x = 0.0
            cmd_msg.angular.y = 0.0
            cmd_msg.angular.z = float(steering_cmd)  # Use as angular velocity for simple control
            
            self.cmd_vel_pub.publish(cmd_msg)
            
            # Store action for next iteration
            self.last_action = action
            self.step_count += 1
            
            # Log control commands (reduce frequency for less spam)
            if self.step_count % 20 == 0:  # Log every second at 20Hz
                self.get_logger().info(
                    f"Step {self.step_count}: speed={speed_cmd:.2f}m/s, steer={np.degrees(steering_cmd):.1f}°"
                )
        
        except Exception as e:
            self.get_logger().error(f"Error in control callback: {e}")

def main(args=None):
    """Main entry point"""
    rclpy.init(args=args)
    
    try:
        node = TD3GazeboBridge()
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
