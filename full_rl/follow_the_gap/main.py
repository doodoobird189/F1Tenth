#!/usr/bin/env python3
"""
Follow the Gap Algorithm for F1TENTH Racing
Author: Ethan
Description: Implementation of Follow the Gap reactive navigation algorithm with dynamic speed control
"""

import numpy as np
import gymnasium as gym
import math
import os
from f110_gym.envs.base_classes import Integrator
import random
import pandas as pd


class FollowTheGapPlanner:
    """
    Improved Follow the Gap Algorithm Implementation
    
    This algorithm finds the largest gap in LiDAR scan data and drives towards it.
    Speed is dynamically adjusted based on the gap size and distance to obstacles.
    Enhanced with stability features to reduce swerving.
    """
    
    def __init__(self, 
                 max_speed=10.0,           # Maximum speed (m/s)
                 min_speed=1.0,           # Minimum speed (m/s) 
                 bubble_radius=0.8,       # Safety bubble radius around obstacles (m) - increased
                 max_lidar_range=10.0,    # Maximum LiDAR range to consider (m)
                 gap_threshold=1.5,       # Minimum gap width to consider (m) - increased
                 smoothing_window=7,      # Window size for scan smoothing - increased
                 steering_smoothing=0.3,  # Steering smoothing factor (0-1)
                 min_gap_width=15):       # Minimum gap width in degrees - increased
        
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.bubble_radius = bubble_radius
        self.max_lidar_range = max_lidar_range
        self.gap_threshold = gap_threshold
        self.smoothing_window = smoothing_window
        self.steering_smoothing = steering_smoothing
        self.min_gap_width = np.radians(min_gap_width)
        
        # Speed control parameters
        self.speed_decay_factor = 0.8  # How much to reduce speed for tight gaps
        self.distance_speed_factor = 0.3  # How much distance affects speed
        
        # Stability improvements
        self.previous_steering = 0.0  # For steering smoothing
        self.previous_gap_angle = 0.0  # For gap consistency
        self.gap_hysteresis = np.radians(10)  # Prevent rapid gap switching
        
    def preprocess_lidar(self, scan_data, scan_angles):
        """
        Preprocess LiDAR data: remove invalid readings, smooth, and apply safety bubble
        Enhanced with better filtering for stability
        """
        # Remove invalid readings (inf, nan, out of range)
        valid_mask = np.isfinite(scan_data) & (scan_data > 0.1) & (scan_data < self.max_lidar_range)
        processed_scan = np.where(valid_mask, scan_data, self.max_lidar_range)
        
        # Apply more aggressive smoothing to reduce noise
        if self.smoothing_window > 1:
            kernel = np.ones(self.smoothing_window) / self.smoothing_window
            processed_scan = np.convolve(processed_scan, kernel, mode='same')
        
        # Apply larger safety bubble to improve safety margin
        bubble_indices = processed_scan < self.bubble_radius
        processed_scan[bubble_indices] = 0.0
        
        # Additional filtering: remove very close readings in front
        front_mask = np.abs(scan_angles) < np.radians(30)  # 30 degrees in front
        close_front = (processed_scan < 1.5) & front_mask
        processed_scan[close_front] = 0.0
        
        return processed_scan
    
    def find_gaps(self, processed_scan, scan_angles):
        """
        Find all gaps in the LiDAR scan that are wider than gap_threshold
        Returns list of (start_idx, end_idx, gap_width, avg_distance) tuples
        """
        gaps = []
        gap_start = None
        
        for i, distance in enumerate(processed_scan):
            if distance > self.gap_threshold:  # Part of a gap
                if gap_start is None:
                    gap_start = i
            else:  # Not part of a gap
                if gap_start is not None:
                    # Gap ended, calculate properties
                    gap_end = i - 1
                    gap_indices = range(gap_start, gap_end + 1)
                    
                    # Calculate gap width (angular)
                    gap_width = abs(scan_angles[gap_end] - scan_angles[gap_start])
                    
                    # Calculate average distance in gap
                    gap_distances = processed_scan[gap_indices]
                    avg_distance = np.mean(gap_distances[gap_distances > 0])
                    
                    if gap_width > self.min_gap_width:  # Use configurable minimum gap width
                        gaps.append((gap_start, gap_end, gap_width, avg_distance))
                    
                    gap_start = None
        
        # Handle case where scan ends in a gap
        if gap_start is not None:
            gap_end = len(processed_scan) - 1
            gap_width = abs(scan_angles[gap_end] - scan_angles[gap_start])
            gap_indices = range(gap_start, gap_end + 1)
            gap_distances = processed_scan[gap_indices]
            avg_distance = np.mean(gap_distances[gap_distances > 0])
            
            if gap_width > self.min_gap_width:
                gaps.append((gap_start, gap_end, gap_width, avg_distance))
        
        return gaps
    
    def select_best_gap(self, gaps, scan_angles):
        """
        Select the best gap based on width, distance, and position
        Enhanced with gap consistency to reduce swerving
        """
        if not gaps:
            return None
            
        best_gap = None
        best_score = -1
        
        for gap_start, gap_end, gap_width, avg_distance in gaps:
            # Calculate gap center angle
            gap_center_idx = (gap_start + gap_end) // 2
            gap_center_angle = scan_angles[gap_center_idx]
            
            # Score based on multiple factors
            width_score = min(gap_width / np.radians(60), 1.0)  # Normalize to 60 degrees max
            distance_score = min(avg_distance / self.max_lidar_range, 1.0)
            center_score = 1.0 - abs(gap_center_angle) / np.pi  # Prefer centered gaps
            
            # Add consistency bonus - prefer gaps close to previous selection
            consistency_score = 1.0 - min(abs(gap_center_angle - self.previous_gap_angle) / np.pi, 1.0)
            
            # Combined score with weights (increased weight for consistency)
            total_score = (0.3 * width_score + 
                          0.3 * distance_score + 
                          0.2 * center_score +
                          0.2 * consistency_score)
            
            if total_score > best_score:
                best_score = total_score
                best_gap = (gap_start, gap_end, gap_width, avg_distance, gap_center_angle)
        
        # Update previous gap angle for next iteration
        if best_gap is not None:
            self.previous_gap_angle = best_gap[4]
        
        return best_gap
    
    def calculate_speed(self, gap_info, scan_data):
        """
        Calculate dynamic speed based on gap properties and overall scan
        Speed range: 1-8 m/s based on:
        1. Gap width (wider = faster)
        2. Gap distance (farther = faster) 
        3. Overall safety (more open space = faster)
        """
        if gap_info is None:
            return self.min_speed
            
        gap_start, gap_end, gap_width, avg_distance, gap_center_angle = gap_info
        
        # Factor 1: Gap width (wider gaps allow higher speeds)
        width_factor = min(gap_width / np.radians(45), 1.0)  # Normalize to 45 degrees
        
        # Factor 2: Gap distance (farther gaps allow higher speeds)
        distance_factor = min(avg_distance / 8.0, 1.0)  # Normalize to 8m
        
        # Factor 3: Overall safety - average of front-facing scans
        front_angles = np.abs(np.linspace(-np.pi, np.pi, len(scan_data))) < np.radians(60)
        front_distances = scan_data[front_angles]
        valid_front = front_distances[front_distances > 0.1]
        
        if len(valid_front) > 0:
            safety_distance = np.mean(valid_front)
            safety_factor = min(safety_distance / 5.0, 1.0)  # Normalize to 5m
        else:
            safety_factor = 0.3  # Conservative if no valid readings
        
        # Factor 4: Steering requirement (less steering = higher speed)
        steering_factor = 1.0 - min(abs(gap_center_angle) / np.radians(30), 1.0)
        
        # Combine factors with weights
        speed_factor = (0.3 * width_factor + 
                       0.3 * distance_factor + 
                       0.2 * safety_factor + 
                       0.2 * steering_factor)
        
        # Calculate final speed
        speed_range = self.max_speed - self.min_speed
        target_speed = self.min_speed + speed_factor * speed_range
        
        # Apply additional safety constraints
        if avg_distance < 2.0:  # Very close obstacles
            target_speed = min(target_speed, 3.0)
        elif avg_distance < 1.0:  # Extremely close
            target_speed = self.min_speed
            
        return np.clip(target_speed, self.min_speed, self.max_speed)
    
    def plan(self, scan_data, scan_angles, current_speed, pose_x, pose_y, pose_theta):
        """
        Main planning function that returns steering angle and speed
        Enhanced with steering smoothing and stability improvements
        """
        # Preprocess LiDAR data
        processed_scan = self.preprocess_lidar(scan_data, scan_angles)
        
        # Find all potential gaps
        gaps = self.find_gaps(processed_scan, scan_angles)
        
        # Select the best gap
        best_gap = self.select_best_gap(gaps, scan_angles)
        
        # Calculate target speed
        target_speed = self.calculate_speed(best_gap, processed_scan)
        
        # Calculate steering angle with smoothing
        if best_gap is not None:
            _, _, _, _, gap_center_angle = best_gap
            
            # Apply steering limits and smoothing
            max_steering = np.radians(20)  # Reduced from 25 degrees for stability
            raw_steering = np.clip(gap_center_angle, -max_steering, max_steering)
            
            # Apply steering smoothing to reduce oscillations
            smooth_steering = (self.steering_smoothing * self.previous_steering + 
                             (1 - self.steering_smoothing) * raw_steering)
            
            # Update previous steering for next iteration
            self.previous_steering = smooth_steering
            steering_angle = smooth_steering
            
        else:
            # No gap found - gentle turn towards center and slow down
            steering_angle = self.previous_steering * 0.5  # Gradually return to center
            target_speed = self.min_speed
            self.previous_steering = steering_angle
        
        return target_speed, steering_angle
    
def reset_env_random_centerline(env, centerline):
    idx = random.randint(0, len(centerline) - 1)
    x = centerline.iloc[idx, 0]
    y = centerline.iloc[idx, 1]
    # Add Gaussian noise to x, y
    x += np.random.normal(0, 0.2)  # 0.2m stddev, adjust as needed
    y += np.random.normal(0, 0.2)
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next, 0]
    y_next = centerline.iloc[idx_next, 1]
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    # Add Gaussian noise to yaw
    yaw += np.random.normal(0, 0.1)  # 0.1 rad stddev, adjust as needed
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

def reset_env_start_centerline(env, centerline):
    idx = 0
    x = centerline.iloc[idx, 0]
    y = centerline.iloc[idx, 1]
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next, 0]
    y_next = centerline.iloc[idx_next, 1]
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

def reset_env_random_raceline(env, centerline):
    idx = random.randint(0, len(centerline) - 1)
    x = centerline.iloc[idx, 0]
    y = centerline.iloc[idx, 1]
    # Add Gaussian noise to x, y
    x += np.random.normal(0, 0.2)  # 0.2m stddev, adjust as needed
    y += np.random.normal(0, 0.2)
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next, 0]
    y_next = centerline.iloc[idx_next, 1]
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    # Add Gaussian noise to yaw
    yaw += np.random.normal(0, 0.1)  # 0.1 rad stddev, adjust as needed
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs

def reset_env_start_raceline(env, centerline):
    idx = 0
    x = centerline.iloc[idx, 0]
    y = centerline.iloc[idx, 1]
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next, 0]
    y_next = centerline.iloc[idx_next, 1]
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs


def main():
    """
    Main function to run Follow the Gap algorithm in F1TENTH gym environment
    """
    # Get absolute path to map
    map_name = 'Austin'
    map_path = os.path.join(os.path.dirname(__file__), f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map')
    centerline_path = os.path.join(os.path.dirname(__file__), f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv')
    centerline = pd.read_csv(centerline_path, header=0, sep=',')

    # Create F1TENTH environment
    env = gym.make('f110_gym:f110-v0', map=map_path, num_agents=1, timestep=0.01, integrator=Integrator.RK4)
    
    # Initialize improved planner with stability enhancements
    planner = FollowTheGapPlanner(
        max_speed=10.0,              # Reduced max speed for better control
        min_speed=1.5,              # Increased min speed to maintain momentum
        bubble_radius=0.8,          # Larger safety bubble
        max_lidar_range=8.0,        # Shorter range for more reactive planning
        gap_threshold=2.0,          # Larger gap threshold for stability
        smoothing_window=9,         # More smoothing
        steering_smoothing=0.4,     # Moderate steering smoothing
        min_gap_width=20            # Larger minimum gap width (20 degrees)
    )
    
    # Reset environment
    #obs, _ = env.reset()
    obs = reset_env_start_centerline(env, centerline)
    env.render()
    
    print("🏁 Follow the Gap Algorithm Started!")
    print(f"Speed range: {planner.min_speed:.1f} - {planner.max_speed:.1f} m/s")
    print("Press Ctrl+C to stop")
    
    step_count = 0
    lap_time = 0.0
    
    try:
        while True:
            # Extract observation data
            scan_data = obs['scans'][0]  # LiDAR scan data
            pose_x = obs['poses_x'][0]
            pose_y = obs['poses_y'][0] 
            pose_theta = obs['poses_theta'][0]
            linear_vel_x = obs['linear_vels_x'][0]
            angular_vel_z = obs['ang_vels_z'][0]
            
            # Create scan angles array
            num_beams = len(scan_data)
            scan_angles = np.linspace(-2.35, 2.35, num_beams)  # F1TENTH LiDAR range
            
            # Plan next action
            target_speed, steering_angle = planner.plan(
                scan_data, scan_angles, linear_vel_x, pose_x, pose_y, pose_theta
            )
            
            # Create action
            action = np.array([[steering_angle, target_speed]])
            
            # Step environment
            obs, rewards, done, truncated, info = env.step(action)
            
            # Update counters
            step_count += 1
            lap_time += 0.01  # 10ms timestep
            
            # Print status every 100 steps
            if step_count % 100 == 0:
                print(f"Step: {step_count:4d} | "
                      f"Speed: {target_speed:.2f} m/s | "
                      f"Steering: {np.degrees(steering_angle):+6.1f}° | "
                      f"Time: {lap_time:.1f}s | "
                      f"Pos: ({pose_x:.1f}, {pose_y:.1f})")
            
            # Check for collisions or completion
            if done:
                if rewards < 0:  # Collision
                    print(f"💥 Collision detected after {lap_time:.2f}s")
                else:  # Lap completed
                    print(f"🏆 Lap completed in {lap_time:.2f}s!")
                break
                
            env.render()
    
    except KeyboardInterrupt:
        print(f"\n⏹️ Stopped after {lap_time:.2f}s")
    
    finally:
        env.close()


if __name__ == '__main__':
    main()
