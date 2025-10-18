#!/usr/bin/env python3        # Load the trained TD3 model
        model_path = '/home/ethan/F1Tenth/full_rl/td3/car_deployment/best_checkpoint.pth'
        
        # TD3 Actor network setup (UPDATED: removed vy from state)
        state_dim = 1083  # Laser scan (1080) + dynamics (3: vx, yaw_rate, steering)
        action_dim = 2    # Speed and steering
        max_action = 1.0
        
        self.actor = Actor(state_dim, action_dim, max_action)
        
        # Load checkpoint and extract actor state dict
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
        
        self.actor.eval()y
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
        
        # Load the trained TD3 model
        model_path = '/home/ethan/F1Tenth/full_rl/td3/car_deployment/best_checkpoint.pth'
        
        # TD3 Actor network setup (UPDATED: removed vy from state)
        state_dim = 1083  # Laser scan (1080) + dynamics (3: vx, yaw_rate, steering)
        action_dim = 2    # Speed and steering
        max_action = 1.0
        
        self.actor = Actor(state_dim, action_dim, max_action)
        # Load state dict directly (the file contains the state_dict, not a checkpoint dictionary)
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        self.actor.load_state_dict(state_dict)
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
        self.get_logger().info(f'Loaded model from: {model_path}')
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
        # Extract velocity components and normalize like in training (REMOVED vy)
        vx = odom_msg.twist.twist.linear.x / 6.0    # Normalize by max speed
        yaw_rate = odom_msg.twist.twist.angular.z / 3.0  # Normalize by max yaw rate
        self.last_velocity = np.array([vx, yaw_rate])
        
        # Mark data as fresh and synchronized
        self.last_data_time = self.get_clock().now()
    
    def control_loop(self):
        """Main control loop - run TD3 inference and publish commands"""
        if self.last_scan is None or self.last_velocity is None:
            self.get_logger().warn('Waiting for synchronized scan and odometry data')
            return
        
        # Ensure data freshness (avoid old synchronized messages)
        if self.last_data_time is not None:
            time_diff = (self.get_clock().now() - self.last_data_time).nanoseconds / 1e9
            if time_diff > 0.2:  # Data older than 200ms
                self.get_logger().warn(f'Synchronized data too old ({time_diff:.3f}s), skipping control cycle')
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
            front_lidar = f"Front LiDAR: {self.last_scan[540:544]}"  # Check front-facing sensors
            self.get_logger().info(f'State Debug: {scan_stats} | {vel_stats} | {steering_stats} | {state_stats}')
            self.get_logger().info(f'Front LiDAR samples: {front_lidar}')
        
        # Prepare state for TD3 model
        state_tensor = torch.FloatTensor(state).unsqueeze(0)  # Add batch dimension
        
        # Run TD3 inference
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        
        # Debug: Print raw action from neural network every 10th iteration  
        if self.iteration_count % 10 == 0:
            self.get_logger().info(f'Raw TD3 action: {action}, Iteration: {self.iteration_count}')
        
        # TD3 actor outputs are already properly scaled:
        # steering: [-0.8, 0.8] radians
        # speed: [1.0, 6.0] m/s
        steering = action[0]  # Already in [-0.8, 0.8] range
        speed = action[1]     # Already in [1.0, 8.0] range
        
        # Safety: Cap speed to maximum 2 m/s for real deployment
        speed = min(speed, 3.0)
        
        # Ensure steering is within safe bounds
        steering = np.clip(steering, -0.8, 0.8)
        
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
