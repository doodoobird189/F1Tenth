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
        from pure_pursuit.main import RacelinePurePursuitPlanner
        
        # Load raceline for the specified map
        raceline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_raceline.csv'
        
        if not os.path.exists(raceline_path):
            # Fallback to centerline if raceline not available
            print(f"⚠️ Raceline not found for {map_name}, using centerline instead")
            raceline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
            # Load centerline and convert to waypoints
            centerline = pd.read_csv(raceline_path, skiprows=1, sep=',',
                                    names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])
            self.waypoints = centerline[['x_m', 'y_m']].values
            self.use_centerline = True
        else:
            self.use_centerline = False
        
        self.planner = RacelinePurePursuitPlanner(
            raceline_path=raceline_path,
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
        
        # Adapt lookahead distance based on speed/obstacles
        # Check distance to nearest obstacle
        min_dist = np.min(scan[scan > 0.1]) if len(scan[scan > 0.1]) > 0 else 10.0
        
        # Adapt speed based on track conditions
        if min_dist < 2.0:
            speed_factor = 0.6  # Slow down if close to obstacles
        elif min_dist < 4.0:
            speed_factor = 0.8
        else:
            speed_factor = 1.0
        
        # Get action from planner
        speed, steering = self.planner.plan(
            pose_x, pose_y, pose_theta,
            self.lookahead_distance,
            speed_gain=speed_factor
        )
        
        # Clip speed
        speed = np.clip(speed * speed_factor, self.min_speed, self.max_speed)
        
        return np.array([steering, speed])
