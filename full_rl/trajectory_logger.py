#!/usr/bin/env python3
"""
Trajectory Logger for F1TENTH Racing
Author: Ethan
Description: Common utility for logging x,y positions during simulation runs
"""

import numpy as np
import csv
import os
from datetime import datetime

class TrajectoryLogger:
    """
    Logs x, y positions and other relevant data during simulation runs
    """
    
    def __init__(self, algorithm_name, map_name, log_dir="./trajectory_logs"):
        self.algorithm_name = algorithm_name
        self.map_name = map_name
        self.log_dir = log_dir
        
        # Create log directory if it doesn't exist
        os.makedirs(log_dir, exist_ok=True)
        
        # Generate unique filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"{algorithm_name}_{map_name}_{timestamp}.csv"
        self.filepath = os.path.join(log_dir, self.filename)
        
        # Initialize data storage
        self.trajectory_data = []
        self.episode_count = 0
        
        print(f"📝 Trajectory logger initialized: {self.filepath}")
    
    def log_step(self, obs, action=None, reward=None, step=None):
        """
        Log a single step of the trajectory
        
        Args:
            obs: Observation from the environment (contains pose data)
            action: Action taken (optional)
            reward: Reward received (optional) 
            step: Step number (optional)
        """
        # Extract pose from observation
        # obs['poses_x'] and obs['poses_y'] contain the x,y positions
        x = obs['poses_x'][0]  # First agent
        y = obs['poses_y'][0]  # First agent
        theta = obs['poses_theta'][0]  # Heading angle
        
        # Extract velocities if available
        vx = obs.get('linear_vels_x', [0])[0]
        vy = obs.get('linear_vels_y', [0])[0]
        angular_vel = obs.get('ang_vels_z', [0])[0]
        
        # Create data row
        row_data = {
            'episode': self.episode_count,
            'step': step if step is not None else len(self.trajectory_data),
            'x': x,
            'y': y, 
            'theta': theta,
            'vx': vx,
            'vy': vy,
            'angular_vel': angular_vel
        }
        
        # Add action data if provided
        if action is not None:
            row_data['steering'] = action[0] if len(action) > 0 else 0
            row_data['speed'] = action[1] if len(action) > 1 else 0
            
        # Add reward if provided
        if reward is not None:
            row_data['reward'] = reward
            
        self.trajectory_data.append(row_data)
    
    def start_new_episode(self):
        """Mark the start of a new episode"""
        self.episode_count += 1
        print(f"📊 Starting episode {self.episode_count}")
    
    def save_trajectory(self):
        """Save the trajectory data to CSV file"""
        if not self.trajectory_data:
            print("⚠️ No trajectory data to save!")
            return
        
        # Dynamically determine headers from the actual data
        all_keys = set()
        for row in self.trajectory_data:
            all_keys.update(row.keys())
        
        # Define header order (put common ones first)
        priority_headers = ['episode', 'step', 'x', 'y', 'theta', 'vx', 'vy', 'angular_vel']
        headers = [h for h in priority_headers if h in all_keys]
        
        # Add any remaining headers
        remaining_headers = sorted(all_keys - set(headers))
        headers.extend(remaining_headers)
        
        # Write to CSV
        with open(self.filepath, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            writer.writerows(self.trajectory_data)
        
        print(f"✅ Trajectory saved: {self.filepath}")
        print(f"📈 Total data points: {len(self.trajectory_data)}")
        print(f"🏁 Episodes completed: {self.episode_count}")
        
        return self.filepath
    
    def get_episode_data(self, episode_num):
        """Get trajectory data for a specific episode"""
        return [row for row in self.trajectory_data if row['episode'] == episode_num]
    
    def get_latest_episode_data(self):
        """Get trajectory data for the most recent episode"""
        return self.get_episode_data(self.episode_count)


def create_env_with_map(map_name):
    """Helper function to create environment with specified map"""
    import gymnasium as gym
    import f110_gym
    from f110_gym.envs.base_classes import Integrator
    
    map_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
    )
    
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=None  # No rendering for trajectory collection
    )
    return env


def get_centerline_path(map_name):
    """Helper function to get centerline path for a map"""
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        f'f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    )
    return centerline_path
