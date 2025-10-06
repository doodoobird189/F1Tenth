#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import torch
import numpy as np
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
import sys
import os

# Add the parent directory to sys.path to import modules
sys.path.append('/home/ethan/F1Tenth/full_rl/td3')
from model import Actor

class TD3ROSDriver(Node):
    def __init__(self):
        super().__init__('td3_ros_driver')
        
        # Load the trained TD3 model
        model_path = '/home/ethan/F1Tenth/full_rl/td3/car_deployment/checkpoint_ep_1500.pth'
        
        # TD3 Actor network setup (UPDATED: removed vy from state)
        state_dim = 1083  # Laser scan (1080) + dynamics (3: vx, yaw_rate, steering)
        action_dim = 2    # Speed and steering
        max_action = 1.0
        
        self.actor = Actor(state_dim, action_dim, max_action)
        checkpoint = torch.load(model_path, map_location='cpu')
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.actor.eval()
        
        # ROS2 Publishers and Subscribers
        self.drive_publisher = self.create_publisher(
            AckermannDriveStamped, 
            '/drive', 
            10
        )
        
        self.scan_subscriber = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )
        
        self.odom_subscriber = self.create_subscription(
            Odometry,
            '/ego_racecar/odom',
            self.odom_callback,
            10
        )
        
        # State tracking
        self.last_scan = None
        self.last_velocity = None
        self.last_action = np.array([0.0, 0.0])  # [steering, speed] from previous action
        self.control_timer = self.create_timer(0.1, self.control_loop)  # 10 Hz control
        
        self.get_logger().info('TD3 ROS Driver initialized!')
        self.get_logger().info(f'Loaded model from: {model_path}')
    
    def scan_callback(self, msg):
        """Process laser scan data"""
        # Convert laser scan to numpy array and normalize
        ranges = np.array(msg.ranges)
        
        # Handle infinite values
        ranges = np.clip(ranges, 0.259861, 30.040707)
        
        # Normalize to [0, 1] range like in training
        ranges = (ranges - 0.259861) / (30.040707 - 0.259861)
        
        self.last_scan = ranges
    
    def odom_callback(self, msg):
        """Process odometry data"""
        # Extract velocity components and normalize like in training (REMOVED vy)
        vx = msg.twist.twist.linear.x / 8.0    # Normalize by max speed
        yaw_rate = msg.twist.twist.angular.z / 3.0  # Normalize by max yaw rate
        
        self.last_velocity = np.array([vx, yaw_rate])
    
    def control_loop(self):
        """Main control loop - run TD3 inference and publish commands"""
        if self.last_scan is None or self.last_velocity is None:
            self.get_logger().warn('Waiting for scan and odometry data')
            return
        
        # Build state like in training: scan + dynamics
        steering_normalized = self.last_action[0] / 0.8  # Last steering action normalized
        dynamics = np.concatenate([self.last_velocity, [steering_normalized]])
        state = np.concatenate([self.last_scan, dynamics])
        
        # Initialize iteration counter once
        if not hasattr(self, 'iteration_count'):
            self.iteration_count = 0
        self.iteration_count += 1
            
        # Debug: Print state statistics every 20th iteration
        if self.iteration_count % 20 == 0:
            scan_stats = f"Scan: min={self.last_scan.min():.3f}, max={self.last_scan.max():.3f}, mean={self.last_scan.mean():.3f}"
            vel_stats = f"Vel: vx={self.last_velocity[0]:.3f}, yaw_rate={self.last_velocity[1]:.3f}"
            steering_stats = f"Steering_norm={steering_normalized:.3f}"
            state_stats = f"State: shape={state.shape}, min={state.min():.3f}, max={state.max():.3f}, std={state.std():.3f}"
            self.get_logger().info(f'State Debug: {scan_stats} | {vel_stats} | {steering_stats} | {state_stats}')
        
        # Prepare state for TD3 model
        state_tensor = torch.FloatTensor(state).unsqueeze(0)  # Add batch dimension
        
        # Run TD3 inference
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        
        # Debug: Print raw action from neural network every 10th iteration  
        if self.iteration_count % 10 == 0:
            self.get_logger().info(f'Raw TD3 action: {action}, Iteration: {self.iteration_count}')
        
        # Use raw TD3 action directly (no scaling needed)
        # action[0] is steering in radians, action[1] is speed in m/s
        steering = action[0]  # Use raw steering value
        speed = action[1]     # Use raw speed value
        
        # Safety: Cap speed to maximum 2 m/s
        speed = min(abs(speed), 2.0)
        
        # Store action for next iteration
        self.last_action = np.array([steering, speed])
        
        # Create and publish Ackermann command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'ego_racecar/base_link'
        drive_msg.drive.speed = float(speed)
        drive_msg.drive.steering_angle = float(steering)
        
        self.drive_publisher.publish(drive_msg)
        
        # Log action for debugging
        self.get_logger().info(f'Action: speed={speed:.2f} m/s, steering={steering:.2f} rad')

def main(args=None):
    rclpy.init(args=args)
    
    td3_driver = TD3ROSDriver()
    
    try:
        rclpy.spin(td3_driver)
    except KeyboardInterrupt:
        td3_driver.get_logger().info('TD3 Driver shutting down')
    finally:
        td3_driver.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
