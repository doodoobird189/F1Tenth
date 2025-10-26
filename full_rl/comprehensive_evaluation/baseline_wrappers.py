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
    """Wrapper for Follow-the-Gap algorithm"""
    
    def __init__(self, max_speed=10.0, min_speed=1.0, bubble_radius=0.8):
        # Import here to avoid circular dependencies
        sys.path.append('../follow_the_gap')
        from follow_the_gap.main import FollowTheGapPlanner
        
        self.planner = FollowTheGapPlanner(
            max_speed=max_speed,
            min_speed=min_speed,
            bubble_radius=bubble_radius
        )
    
    def get_action(self, obs):
        """
        Get action from Follow-the-Gap planner
        Args:
            obs: Environment observation dict
        Returns:
            action: np.array([steering, speed])
        """
        # Extract required data from observation
        scan_data = obs['scans'][0] if 'scans' in obs else obs.get('lidar', np.zeros(1080))[0]
        
        # Create scan angles (-135 to 135 degrees, 1080 points)
        scan_angles = np.linspace(-3*np.pi/4, 3*np.pi/4, len(scan_data))
        
        # Get pose information
        current_speed = obs.get('linear_vels_x', [3.0])[0]
        pose_x = obs.get('poses_x', [0.0])[0]
        pose_y = obs.get('poses_y', [0.0])[0]
        pose_theta = obs.get('poses_theta', [0.0])[0]
        
        # Get action from planner
        steering, speed = self.planner.plan(
            scan_data, scan_angles, current_speed,
            pose_x, pose_y, pose_theta
        )
        
        return np.array([steering, speed])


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
        
        # Get LiDAR scan for speed adaptation
        scan = obs.get('scans', np.zeros((1, 1080)))[0]
        
        # Check distance to nearest obstacle for safety
        min_dist = np.min(scan[scan > 0.1]) if len(scan[scan > 0.1]) > 0 else 10.0
        
        # Only reduce speed in emergency situations (planner already handles normal curves)
        if min_dist < 1.0:
            speed_gain = 0.5  # Emergency braking
        elif min_dist < 1.5:
            speed_gain = 0.7  # Caution
        else:
            speed_gain = 1.0  # Trust the planner's speed control
        
        # Get action from planner (planner already does sophisticated speed control)
        speed, steering = self.planner.plan(
            pose_x, pose_y, pose_theta,
            self.lookahead_distance,
            speed_gain=speed_gain
        )
        
        # Clip to bounds (planner should already do this, but just in case)
        speed = np.clip(speed, self.min_speed, self.max_speed)
        
        return np.array([steering, speed])
