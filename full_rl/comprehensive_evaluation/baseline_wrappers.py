"""
Baseline algorithm wrappers for evaluation
Provides unified interface for Follow-the-Gap and Pure Pursuit
"""
import sys
import os
sys.path.append('..')

import numpy as np
import pandas as pd


class FollowTheGapWrapper:
    """Wrapper for Follow-the-Gap algorithm - matches standalone implementation exactly"""
    
    def __init__(self, max_speed=8.0, min_speed=1.5, bubble_radius=0.8,
                 max_lidar_range=8.0, gap_threshold=2.0, smoothing_window=9,
                 steering_smoothing=0.4, min_gap_width=20):
        # Import here to avoid circular dependencies
        sys.path.append('../follow_the_gap')
        from follow_the_gap.main import FollowTheGapPlanner
        
        # Create planner with EXACT same parameters as standalone main.py
        self.planner = FollowTheGapPlanner(
            max_speed=max_speed,              # Use 8.0 for fair comparison 
            min_speed=min_speed,              # 1.5 - matches standalone
            bubble_radius=bubble_radius,      # 0.8 - matches standalone
            max_lidar_range=max_lidar_range,  # 8.0 - matches standalone
            gap_threshold=gap_threshold,      # 2.0 - matches standalone
            smoothing_window=smoothing_window, # 9 - matches standalone
            steering_smoothing=steering_smoothing, # 0.4 - matches standalone
            min_gap_width=min_gap_width       # 20 - matches standalone
        )
    
    def get_action(self, obs):
        """
        Get action from Follow-the-Gap planner - EXACT same as standalone main.py
        Args:
            obs: Environment observation dict
        Returns:
            action: np.array([steering, speed])
        """
        # Extract observation data EXACTLY as in standalone main.py
        scan_data = obs['scans'][0]  # LiDAR scan data
        pose_x = obs['poses_x'][0]
        pose_y = obs['poses_y'][0] 
        pose_theta = obs['poses_theta'][0]
        linear_vel_x = obs['linear_vels_x'][0]
        
        # Create scan angles EXACTLY as in standalone main.py
        num_beams = len(scan_data)
        scan_angles = np.linspace(-2.35, 2.35, num_beams)  # F1TENTH LiDAR range
        
        # Plan next action EXACTLY as in standalone main.py
        target_speed, steering_angle = self.planner.plan(
            scan_data, scan_angles, linear_vel_x, pose_x, pose_y, pose_theta
        )
        
        return np.array([steering_angle, target_speed])


class PurePursuitWrapper:
    """Wrapper for Pure Pursuit algorithm"""
    
    def __init__(self, map_name: str, wheelbase=0.33, max_speed=8.0, 
                 min_speed=1.5, lookahead_distance=1.5):
        # Import here to avoid circular dependencies
        sys.path.append('../pure_pursuit')
        from pure_pursuit.main import CenterlinePurePursuitPlanner
        
        # Load centerline for the specified map (use centerline instead of raceline)
        centerline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
        
        if not os.path.exists(centerline_path):
            raise FileNotFoundError(f"Centerline not found for {map_name} at {centerline_path}")
        
        # Load centerline and convert to waypoints
        centerline = pd.read_csv(centerline_path, skiprows=1, sep=',',
                                names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])
        self.waypoints = centerline[['x_m', 'y_m']].values
        
        self.planner = CenterlinePurePursuitPlanner(
            centerline_path=centerline_path,
            wheelbase=wheelbase,
            default_speed=max_speed
        )
        
        self.lookahead_distance = lookahead_distance
        self.max_speed = max_speed
        self.min_speed = min_speed
    
    def get_action(self, obs):
        """
        Get action from Pure Pursuit planner
        Args:
            obs: Environment observation dict
        Returns:
            action: np.array([steering, speed])
        """
        # Extract pose from observation
        pose_x = obs.get('poses_x', [0.0])[0]
        pose_y = obs.get('poses_y', [0.0])[0]
        pose_theta = obs.get('poses_theta', [0.0])[0]
        
        # Get action from planner (let planner handle its own speed control)
        speed, steering = self.planner.plan(
            pose_x, pose_y, pose_theta,
            self.lookahead_distance,
            speed_gain=1.0  # Use full speed - let planner decide
        )
        
        # Clip to bounds (planner should already do this, but just in case)
        speed = np.clip(speed, self.min_speed, self.max_speed)
        
        return np.array([steering, speed])
