#!/usr/bin/env python3
"""
Direct TD3-ROS integration without the problematic f1tenth_gym_ros bridge.
This creates a ROS node that runs the F1TENTH gym internally and publishes/subscribes to ROS topics.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseWithCovariance, Pose, Point, Quaternion, Twist, TwistWithCovariance
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import numpy as np
import torch
import sys
import os
import math

# Add the parent directory to sys.path to import TD3 modules
sys.path.append('/home/ethan/F1Tenth/full_rl/td3/car_deployment')
sys.path.append('/home/ethan/F1Tenth/full_rl/td3')

from td3 import TD3
from config import Config

def quaternion_from_euler(roll, pitch, yaw):
    """Convert euler angles to quaternion (simple implementation)"""
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    q = [0] * 4
    q[0] = sr * cp * cy - cr * sp * sy  # x
    q[1] = cr * sp * cy + sr * cp * sy  # y
    q[2] = cr * cp * sy - sr * sp * cy  # z
    q[3] = cr * cp * cy + sr * sp * sy  # w

    return q

class TD3F1TenthNode(Node):
    """
    ROS 2 node that runs F1TENTH gym internally and provides ROS interface for TD3 policy.
    """
    
    def __init__(self):
        super().__init__('td3_f1tenth_node')
        
        self.get_logger().info("🚀 Starting TD3 F1TENTH Node")
        
        # Parameters
        self.declare_parameter('model_path', '/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth')
        self.declare_parameter('map_name', 'Nuerburgring')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('max_speed', 6.0)
        self.declare_parameter('max_steering', 0.8)
        self.declare_parameter('control_frequency', 50.0)
        
        # Get parameters
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        map_name = self.get_parameter('map_name').get_parameter_value().string_value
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
        
        # Initialize F1TENTH environment
        self.get_logger().info(f"Creating F1TENTH environment with map: {map_name}")
        map_path = f'/home/ethan/F1Tenth/full_rl/f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
        self.env = gym.make(
            'f110_gym:f110-v0',
            map=map_path,
            num_agents=1,
            timestep=0.01,
            integrator=Integrator.RK4,
            render_mode="human"  # Enable visualization
        )
        
        # Reset environment
        self.obs, _ = self.env.reset()
        self.last_action = None
        
        self.get_logger().info("✅ F1TENTH environment initialized")
        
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
        
        # Publishers
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        
        # Control timer
        self.control_timer = self.create_timer(1.0/control_freq, self.control_callback)
        
        self.get_logger().info(f"✅ TD3 F1TENTH Node ready! Publishing at {control_freq} Hz")
        
        # Stats
        self.step_count = 0
        self.total_reward = 0.0
    
    def get_state_from_obs(self):
        """Convert F1TENTH gym observation to TD3 state format"""
        # Process LiDAR scan
        scan = np.array(self.obs['scans'][0]).astype(np.float32)
        
        # Handle invalid ranges
        scan = np.nan_to_num(scan, nan=self.MAX_LIDAR_RANGE, 
                            posinf=self.MAX_LIDAR_RANGE, 
                            neginf=self.MIN_LIDAR_RANGE)
        
        # Clip and normalize LiDAR to [0, 1]
        scan = np.clip(scan, self.MIN_LIDAR_RANGE, self.MAX_LIDAR_RANGE)
        scan = (scan - self.MIN_LIDAR_RANGE) / (self.MAX_LIDAR_RANGE - self.MIN_LIDAR_RANGE)
        
        # Extract velocity and dynamics
        vx = self.obs.get('linear_vels_x', [0.0])[0] / self.max_speed
        vy = self.obs.get('linear_vels_y', [0.0])[0] / self.max_speed
        yaw_rate = self.obs.get('ang_vels_z', [0.0])[0] / 3.0
        
        # Use last action's steering
        if self.last_action is not None:
            steering_angle = self.last_action[0]  # Already normalized
        else:
            steering_angle = 0.0
        
        # Combine all features
        state = np.concatenate([
            scan,                    # LiDAR readings [0, 1] - 1080 dims
            [vx],                   # Forward velocity
            [vy],                   # Lateral velocity 
            [yaw_rate],             # Yaw rate
            [steering_angle]        # Steering angle
        ])
        
        return state.astype(np.float32)
    
    def publish_scan(self):
        """Publish LiDAR scan as ROS LaserScan message"""
        scan_msg = LaserScan()
        scan_msg.header.stamp = self.get_clock().now().to_msg()
        scan_msg.header.frame_id = "ego_racecar/laser"
        
        # LiDAR parameters (matching F1TENTH specifications)
        scan_msg.angle_min = -2.35  # -135 degrees
        scan_msg.angle_max = 2.35   # +135 degrees  
        scan_msg.angle_increment = (scan_msg.angle_max - scan_msg.angle_min) / 1080
        scan_msg.time_increment = 0.0
        scan_msg.scan_time = 0.1
        scan_msg.range_min = 0.1
        scan_msg.range_max = 30.0
        
        # Get raw scan data
        scan_data = np.array(self.obs['scans'][0]).astype(np.float32)
        scan_msg.ranges = scan_data.tolist()
        
        self.scan_pub.publish(scan_msg)
    
    def publish_odom(self):
        """Publish odometry as ROS Odometry message"""
        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
        odom_msg.header.frame_id = "map"
        odom_msg.child_frame_id = "ego_racecar/base_link"
        
        # Position (from poses)
        x = self.obs.get('poses_x', [0.0])[0]
        y = self.obs.get('poses_y', [0.0])[0] 
        theta = self.obs.get('poses_theta', [0.0])[0]
        
        # Convert to quaternion
        q = quaternion_from_euler(0, 0, theta)
        
        odom_msg.pose.pose.position = Point(x=x, y=y, z=0.0)
        odom_msg.pose.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
        
        # Velocity
        vx = self.obs.get('linear_vels_x', [0.0])[0]
        vy = self.obs.get('linear_vels_y', [0.0])[0]
        vyaw = self.obs.get('ang_vels_z', [0.0])[0]
        
        odom_msg.twist.twist.linear.x = vx
        odom_msg.twist.twist.linear.y = vy
        odom_msg.twist.twist.angular.z = vyaw
        
        self.odom_pub.publish(odom_msg)
    
    def control_callback(self):
        """Main control loop"""
        # Get current state
        state = self.get_state_from_obs()
        
        # DEBUG: Print state info occasionally
        if self.step_count % 20 == 0:
            self.get_logger().info(f"🔍 DEBUG - State shape: {state.shape}, "
                                  f"LiDAR range: [{state[:1080].min():.3f}, {state[:1080].max():.3f}], "
                                  f"Dynamics: {state[1080:]}")
        
        # Get action from TD3 policy (deterministic)
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action = self.agent.actor(state_tensor).cpu().numpy().flatten()
        
        # DEBUG: Print raw action
        if self.step_count % 20 == 0:
            self.get_logger().info(f"🔍 DEBUG - Raw TD3 action: {action}")
        
        # Convert to physical units
        steering = np.clip(action[0] * self.max_steering, -self.max_steering, self.max_steering)
        speed = np.clip(action[1] * self.max_speed, 0.1, self.max_speed)
        
        # DEBUG: Check if we're getting the same action every time
        if hasattr(self, 'last_steering') and hasattr(self, 'last_speed'):
            if abs(steering - self.last_steering) < 1e-6 and abs(speed - self.last_speed) < 1e-6:
                self.get_logger().warn(f"⚠️  IDENTICAL ACTION DETECTED! This indicates a problem.")
        
        self.last_steering = steering
        self.last_speed = speed
        
        # Create drive message
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "ego_racecar/base_link"
        drive_msg.drive.steering_angle = float(steering)
        drive_msg.drive.speed = float(speed)
        
        self.drive_pub.publish(drive_msg)
        
        # Step environment
        gym_action = np.array([[steering, speed]], dtype=np.float32)
        self.obs, reward, done, truncated, info = self.env.step(gym_action)
        
        # Update tracking
        self.last_action = action
        self.step_count += 1
        self.total_reward += reward
        
        # Publish sensor data
        self.publish_scan()
        self.publish_odom()
        
        # Reset if done
        if done or truncated:
            self.get_logger().info(f"🏁 Episode finished after {self.step_count} steps, total reward: {self.total_reward:.2f}")
            self.obs, _ = self.env.reset()
            self.last_action = None
            self.step_count = 0
            self.total_reward = 0.0
        
        # Log progress
        if self.step_count % 100 == 0:
            avg_reward = self.total_reward / max(1, self.step_count)
            self.get_logger().info(f"Step {self.step_count}: avg_reward={avg_reward:.3f}, "
                                  f"speed={speed:.2f}m/s, steer={np.degrees(steering):.1f}°")

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = TD3F1TenthNode()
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
