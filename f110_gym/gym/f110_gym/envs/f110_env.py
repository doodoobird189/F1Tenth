# MIT License

# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

'''
Author: Hongrui Zheng
'''

# gym imports
import gymnasium as gym
from gymnasium import error, spaces, utils
from gymnasium.utils import seeding

# base classes
from f110_gym.envs.base_classes import Simulator, Integrator

# others
import numpy as np
import os
import time

# gl
import pyglet
pyglet.options['debug_gl'] = False
from pyglet import gl

# constants

# rendering
VIDEO_W = 600
VIDEO_H = 400
WINDOW_W = 1000
WINDOW_H = 800

class F110Env(gym.Env):
    """
    OpenAI gym environment for F1TENTH
    
    Env should be initialized by calling gym.make('f110_gym:f110-v0', **kwargs)

    Args:
        kwargs:
            seed (int, default=12345): seed for random state and reproducibility
            
            map (str, default='vegas'): name of the map used for the environment. Currently, available environments include: 'berlin', 'vegas', 'skirk'. You could use a string of the absolute path to the yaml file of your custom map.
        
            map_ext (str, default='png'): image extension of the map image file. For example 'png', 'pgm'
        
            params (dict, default={'mu': 1.0489, 'C_Sf':, 'C_Sr':, 'lf': 0.15875, 'lr': 0.17145, 'h': 0.074, 'm': 3.74, 'I': 0.04712, 's_min': -0.4189, 's_max': 0.4189, 'sv_min': -3.2, 'sv_max': 3.2, 'v_switch':7.319, 'a_max': 9.51, 'v_min':-5.0, 'v_max': 20.0, 'width': 0.31, 'length': 0.58}): dictionary of vehicle parameters.
            mu: surface friction coefficient
            C_Sf: Cornering stiffness coefficient, front
            C_Sr: Cornering stiffness coefficient, rear
            lf: Distance from center of gravity to front axle
            lr: Distance from center of gravity to rear axle
            h: Height of center of gravity
            m: Total mass of the vehicle
            I: Moment of inertial of the entire vehicle about the z axis
            s_min: Minimum steering angle constraint
            s_max: Maximum steering angle constraint
            sv_min: Minimum steering velocity constraint
            sv_max: Maximum steering velocity constraint
            v_switch: Switching velocity (velocity at which the acceleration is no longer able to create wheel spin)
            a_max: Maximum longitudinal acceleration
            v_min: Minimum longitudinal velocity
            v_max: Maximum longitudinal velocity
            width: width of the vehicle in meters
            length: length of the vehicle in meters

            num_agents (int, default=2): number of agents in the environment

            timestep (float, default=0.01): physics timestep

            ego_idx (int, default=0): ego's index in list of agents
            
            lidar_dist (float, default=0): vertical distance between LiDAR and backshaft
    """
    metadata = {'render.modes': ['human', 'human_fast']}

    # rendering
    renderer = None
    current_obs = None
    render_callbacks = []

    def __init__(self, **kwargs):     
        # ===== added by me =====
        # TD3-compatible action space: normalized [-1, 1] range
        # TD3 will output actions in [-1, 1], we'll convert them in step()
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0]),  # Normalized action space for TD3
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        
        # Store the actual F110 action ranges for conversion
        self.f110_steering_range = [-0.4189, 0.4189]  # Real F110 steering limits
        self.f110_speed_range = [0.0, 1.0]  # Speed range

        # Enhanced observation space: LiDAR + vehicle state + track info
        # LiDAR: 1080 values + vehicle state: 8 values = 1088 total
        # All values normalized to reasonable ranges for neural networks
        self.observation_space = spaces.Box(
            low=np.concatenate([
                np.zeros(1080),  # Normalized LiDAR scan (0 to 1)
                np.array([-3.0, -3.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0])  # Normalized vehicle state
            ]),
            high=np.concatenate([
                np.ones(1080),  # Normalized LiDAR max range
                np.array([3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # Normalized vehicle state
            ]),
            dtype=np.float32
        )
        # Vehicle state: [pos_x_norm, pos_y_norm, theta_norm, vel_x_norm, vel_y_norm, progress_norm, centerline_norm, s_norm]

        ## ===== end of added by me ===== ##


        # kwargs extraction
        try:
            self.seed = kwargs['seed']
        except:
            self.seed = 12345
        try:
            self.map_name = kwargs['map']
            # different default maps
            if self.map_name == 'berlin':
                self.map_path = os.path.dirname(os.path.abspath(__file__)) + '/maps/berlin.yaml'
            elif self.map_name == 'skirk':
                self.map_path = os.path.dirname(os.path.abspath(__file__)) + '/maps/skirk.yaml'
            elif self.map_name == 'levine':
                self.map_path = os.path.dirname(os.path.abspath(__file__)) + '/maps/levine.yaml'
            elif self.map_name == 'vegas':
                self.map_path = os.path.dirname(os.path.abspath(__file__)) + '/maps/vegas.yaml'
            elif self.map_name == 'austin':
                self.map_path = os.path.dirname(os.path.abspath(__file__)) + '/maps/Austin/Austin_map.yaml'
            else:
                self.map_path = self.map_name + '.yaml'
        except:
            self.map_path = os.path.dirname(os.path.abspath(__file__)) + '/maps/vegas.yaml'

        try:
            self.map_ext = kwargs['map_ext']
        except:
            self.map_ext = '.png'

        try:
            self.params = kwargs['params']
        except:
            self.params = {'mu': 1.0489, 'C_Sf': 4.718, 'C_Sr': 5.4562, 'lf': 0.15875, 'lr': 0.17145, 'h': 0.074, 'm': 3.74, 'I': 0.04712, 's_min': -0.4189, 's_max': 0.4189, 'sv_min': -3.2, 'sv_max': 3.2, 'v_switch': 7.319, 'a_max': 9.51, 'v_min':-5.0, 'v_max': 20.0, 'width': 0.31, 'length': 0.58}

        # simulation parameters
        try:
            self.num_agents = kwargs['num_agents']
        except:
            self.num_agents = 2

        try:
            self.timestep = kwargs['timestep']
        except:
            self.timestep = 0.01

        # default ego index
        try:
            self.ego_idx = kwargs['ego_idx']
        except:
            self.ego_idx = 0

        # default integrator
        try:
            self.integrator = kwargs['integrator']
        except:
            self.integrator = Integrator.RK4
            
        # default LiDAR position
        try:
            self.lidar_dist = kwargs['lidar_dist']
        except:
            self.lidar_dist = 0.0

        # radius to consider done
        self.start_thresh = 0.5  # 10cm

        # env states
        self.poses_x = []
        self.poses_y = []
        self.poses_theta = []
        self.collisions = np.zeros((self.num_agents, ))
        # TODO: collision_idx not used yet
        # self.collision_idx = -1 * np.ones((self.num_agents, ))

        # loop completion
        self.near_start = True
        self.num_toggles = 0

        # race info
        self.lap_times = np.zeros((self.num_agents, ))
        self.lap_counts = np.zeros((self.num_agents, ))
        self.current_time = 0.0

        # finish line info
        self.num_toggles = 0
        self.near_start = True
        self.near_starts = np.array([True]*self.num_agents)
        self.toggle_list = np.zeros((self.num_agents,))
        self.start_xs = np.zeros((self.num_agents, ))
        self.start_ys = np.zeros((self.num_agents, ))
        self.start_thetas = np.zeros((self.num_agents, ))
        self.start_rot = np.eye(2)

        # s-coordinate tracking
        self.track_centerline = None  # Will be loaded with map
        self.s_distances = np.zeros((self.num_agents, ))  # Current s-position for each agent
        self.total_track_length = 0.0
        self.previous_s_distances = np.zeros((self.num_agents, ))  # Previous s-position for progress calculation

        # initiate stuff
        self.sim = Simulator(self.params, self.num_agents, self.seed, time_step=self.timestep, integrator=self.integrator, lidar_dist=self.lidar_dist)
        self.sim.set_map(self.map_path, self.map_ext)
        
        # Load track centerline for s-coordinate calculation
        if 'Austin_map.yaml' in self.map_path:
            centerline_path = self.map_path.replace('_map.yaml', '_centerline.csv')
        else:
            # For other maps like vegas.yaml, berlin.yaml, etc.
            centerline_path = self.map_path.replace('.yaml', '_centerline.csv')
        self._load_track_centerline(centerline_path)

        # stateful observations for rendering
        self.render_obs = None

    def __del__(self):
        """
        Finalizer, does cleanup
        """
        pass

    def _check_done(self):
        """
        Check if the current rollout is done
        
        Args:
            None

        Returns:
            done (bool): whether the rollout is done
            toggle_list (list[int]): each agent's toggle list for crossing the finish zone
        """

        # this is assuming 2 agents
        # TODO: switch to maybe s-based
        left_t = 2
        right_t = 2
        
        poses_x = np.array(self.poses_x)-self.start_xs
        poses_y = np.array(self.poses_y)-self.start_ys
        delta_pt = np.dot(self.start_rot, np.stack((poses_x, poses_y), axis=0))
        temp_y = delta_pt[1,:]
        idx1 = temp_y > left_t
        idx2 = temp_y < -right_t
        temp_y[idx1] -= left_t
        temp_y[idx2] = -right_t - temp_y[idx2]
        temp_y[np.invert(np.logical_or(idx1, idx2))] = 0

        dist2 = delta_pt[0, :]**2 + temp_y**2
        closes = dist2 <= 0.1
        for i in range(self.num_agents):
            if closes[i] and not self.near_starts[i]:
                self.near_starts[i] = True
                self.toggle_list[i] += 1
            elif not closes[i] and self.near_starts[i]:
                self.near_starts[i] = False
                self.toggle_list[i] += 1
            self.lap_counts[i] = self.toggle_list[i] // 2
            if self.toggle_list[i] < 4:
                self.lap_times[i] = self.current_time
        
        done = (self.collisions[self.ego_idx]) or np.all(self.toggle_list >= 4)
        
        return bool(done), self.toggle_list >= 4

    def _load_track_centerline(self, centerline_path=None):
        """
        Load or generate track centerline for s-coordinate calculation
        
        Args:
            centerline_path (str, optional): path to centerline waypoints file
            
        Returns:
            None
        """
        if centerline_path and os.path.exists(centerline_path):
            print("Loading track centerline from:", centerline_path)
            try:
                # Load from file (format: x_m, y_m, w_tr_right_m, w_tr_left_m)
                # Skip header if present, only extract x and y coordinates (first 2 columns)
                data = np.loadtxt(centerline_path, delimiter=',', skiprows=1)  # Skip header row
                if data.shape[1] >= 2:
                    self.track_centerline = data[:, :2]  # Only take first 2 columns (x, y)
                else:
                    # Fallback if file doesn't have enough columns
                    self.track_centerline = data
            except:
                # Try without skipping header if that fails
                data = np.loadtxt(centerline_path, delimiter=',')
                if data.shape[1] >= 2:
                    self.track_centerline = data[:, :2]  # Only take first 2 columns (x, y)
                else:
                    self.track_centerline = data
        else:
            # Generate a simple centerline (you'd replace this with actual track data)
            # This is a placeholder - you'd need real track waypoints
            print("Warning: Using placeholder centerline. Provide actual track waypoints for accurate s-distance.")
            self.track_centerline = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
        
        # Calculate cumulative distances along centerline
        distances = np.sqrt(np.sum(np.diff(self.track_centerline, axis=0)**2, axis=1))
        self.centerline_s = np.concatenate([[0], np.cumsum(distances)])
        self.total_track_length = self.centerline_s[-1]

    def _calculate_s_distance(self, x, y):
        """
        Calculate s-coordinate (arc length) for a given x,y position
        
        Args:
            x (float): x coordinate
            y (float): y coordinate
            
        Returns:
            s (float): arc length distance along track centerline
        """
        if self.track_centerline is None:
            return 0.0
            
        # Find closest point on centerline
        distances_to_centerline = np.sqrt((self.track_centerline[:, 0] - x)**2 + 
                                        (self.track_centerline[:, 1] - y)**2)
        closest_idx = np.argmin(distances_to_centerline)
        
        # Get s-coordinate of closest centerline point
        s_distance = self.centerline_s[closest_idx]
        
        # Optional: interpolate between waypoints for more accuracy
        if closest_idx < len(self.track_centerline) - 1:
            # Project point onto line segment between closest_idx and closest_idx+1
            p1 = self.track_centerline[closest_idx]
            p2 = self.track_centerline[closest_idx + 1]
            
            # Vector from p1 to p2
            v = p2 - p1
            # Vector from p1 to current point
            w = np.array([x, y]) - p1
            
            # Project w onto v
            if np.dot(v, v) > 0:
                t = np.clip(np.dot(w, v) / np.dot(v, v), 0, 1)
                # Interpolate s-coordinate
                s_distance = self.centerline_s[closest_idx] + t * (self.centerline_s[closest_idx + 1] - self.centerline_s[closest_idx])
        
        return s_distance

    def _update_s_distances(self):
        """
        Update s-coordinates for all agents
        
        Returns:
            None
        """
        # Store previous distances for progress calculation
        self.previous_s_distances = self.s_distances.copy()
        
        # Calculate new distances
        for i in range(self.num_agents):
            self.s_distances[i] = self._calculate_s_distance(self.poses_x[i], self.poses_y[i])

    def get_progress_percentage(self, agent_idx=None):
        """
        Get track progress as percentage for an agent
        
        Args:
            agent_idx (int, optional): agent index. If None, returns ego agent progress
            
        Returns:
            progress (float): percentage of track completed (0.0 to 100.0)
        """
        if agent_idx is None:
            agent_idx = self.ego_idx
            
        if self.total_track_length == 0:
            return 0.0
            
        return (self.s_distances[agent_idx] / self.total_track_length) * 100.0

    def _calculate_progress_reward(self, agent_idx=None):
        """
        Anti-local-minima reward function
        
        Reward components:
        1. Progress along track (main reward)
        2. Collision penalty 
        3. Speed bonus/penalty (only when making progress)
        4. Survival bonus
        5. Direction alignment bonus
        6. Stagnation penalty
        
        Args:
            agent_idx (int, optional): agent index. If None, calculates for ego agent
            
        Returns:
            reward (float): reward designed to prevent local minima
        """
        if agent_idx is None:
            agent_idx = self.ego_idx
        
        # === 1. PROGRESS REWARD ===
        progress_reward = 0.0
        progress_delta = 0.0
        
        if self.track_centerline is not None:
            current_s = self.s_distances[agent_idx]
            previous_s = self.previous_s_distances[agent_idx]
            
            # Calculate progress made this step
            progress_delta = current_s - previous_s
            
            # Handle lap completion (when agent crosses finish line)
            if progress_delta < -self.total_track_length * 0.5:
                progress_delta += self.total_track_length
            
            # Main reward: progress along centerline
            progress_reward = (progress_delta / self.total_track_length) * 100.0
        else:
            # Fallback: reward for moving forward
            progress_reward = self.last_speed * 1.0
            progress_delta = self.last_speed * self.timestep  # Estimate progress
        
        # === 2. COLLISION PENALTY ===
        collision_penalty = -50.0 if self.collisions[agent_idx] else 0.0
        
        # === 3. SMART SPEED BONUS/PENALTY (Only when making progress) ===
        current_speed = self.last_speed
        speed_reward = 0.0
        
        # Only reward speed when actually making forward progress
        if progress_delta > 0.001:  # Making meaningful progress
            if current_speed < 0.1:  # Stationary penalty
                speed_reward = -2.0  # Reduced penalty since we're making progress
            elif current_speed > 0.8:  # High speed bonus
                speed_reward = 2.0   # Reward for going fast AND making progress
            else:
                speed_reward = current_speed * 0.5  # Reduced linear reward
        else:
            # Penalize high speed without progress (prevents circles)
            if current_speed > 0.5:
                speed_reward = -current_speed * 2.0  # Strong penalty for fast circles
            elif current_speed < 0.1:
                speed_reward = -3.0  # Penalty for being stationary
            else:
                speed_reward = -1.0  # Small penalty for slow drift
        
        # === 4. DIRECTION ALIGNMENT BONUS ===
        alignment_bonus = 0.0
        if self.track_centerline is not None and len(self.track_centerline) > 1:
            # Find closest centerline point and desired direction
            pos = np.array([self.poses_x[agent_idx], self.poses_y[agent_idx]])
            distances_to_centerline = np.sqrt((self.track_centerline[:, 0] - pos[0])**2 + 
                                            (self.track_centerline[:, 1] - pos[1])**2)
            closest_idx = np.argmin(distances_to_centerline)
            
            # Get track direction at closest point
            if closest_idx < len(self.track_centerline) - 1:
                track_direction = self.track_centerline[closest_idx + 1] - self.track_centerline[closest_idx]
            else:
                track_direction = self.track_centerline[closest_idx] - self.track_centerline[closest_idx - 1]
            
            # Normalize track direction
            track_direction = track_direction / (np.linalg.norm(track_direction) + 1e-8)
            
            # Vehicle direction
            vehicle_direction = np.array([np.cos(self.poses_theta[agent_idx]), 
                                        np.sin(self.poses_theta[agent_idx])])
            
            # Calculate alignment (dot product)
            alignment = np.dot(vehicle_direction, track_direction)
            
            # Bonus for being aligned with track direction
            alignment_bonus = alignment * current_speed * 5.0  # trying to motivate alignment
        
        # === 5. STAGNATION PENALTY ===
        stagnation_penalty = 0.0
        if not hasattr(self, 'progress_history'):
            self.progress_history = []
        
        # Track recent progress
        self.progress_history.append(progress_delta)
        if len(self.progress_history) > 50:  # Keep last 50 steps (0.5 seconds)
            self.progress_history.pop(0)
        
        # Check for stagnation (little progress over recent history)
        if len(self.progress_history) >= 30:
            recent_progress = sum(self.progress_history[-30:])  # Last 0.3 seconds
            if abs(recent_progress) < 0.001:  # Very little progress
                stagnation_penalty = -5.0  # Strong penalty for stagnation
            elif recent_progress < 0:  # Going backwards
                stagnation_penalty = -2.0
        
        # === 6. SURVIVAL BONUS ===
        survival_bonus = 0.1  # Small reward for staying alive

        # === 7. STEERING PENALTY (Anti-Loop Mechanism) ===
        current_steering = abs(self.steering_angles[agent_idx])  # Now in [-1, 1] range
        
        # Strong penalty for large steering angles to prevent tight loops
        if current_steering > 0.7:  # High steering angle (70% of max)
            steering_penalty = -current_steering * 15.0  # Very strong penalty
        elif current_steering > 0.4:  # Moderate steering (40% of max)
            steering_penalty = -current_steering * 8.0   # Strong penalty
        else:
            steering_penalty = -current_steering * 3.0   # Mild penalty for small steering
        
        # Additional penalty for sustained high steering (indicates looping)
        if not hasattr(self, 'steering_history'):
            self.steering_history = []
        
        self.steering_history.append(current_steering)
        if len(self.steering_history) > 30:  # Keep last 30 steps (0.3 seconds)
            self.steering_history.pop(0)
        
        # Check for sustained high steering (indicates looping behavior)
        if len(self.steering_history) >= 20:
            avg_steering = np.mean(self.steering_history[-20:])
            if avg_steering > 0.5:  # High average steering indicates loops (50% of max)
                steering_penalty -= 20.0  # Severe loop penalty
        
        # === 8. COMBINE REWARDS ===
        total_reward = (progress_reward + collision_penalty + speed_reward + 
                       alignment_bonus + stagnation_penalty + survival_bonus + steering_penalty)
        
        # Debug info every 100 steps
        if hasattr(self, 'step_count') and self.step_count % 100 == 0:
            print(f"Anti-Circle Reward - Progress: {progress_reward:.2f}, "
                  f"Collision: {collision_penalty:.1f}, Speed: {speed_reward:.2f}, "
                  f"Alignment: {alignment_bonus:.2f}, Stagnation: {stagnation_penalty:.2f}, "
                  f"Steering: {steering_penalty:.2f}, Total: {total_reward:.2f}")
            # Convert normalized steering to actual angle for display
            actual_steering_angle = current_steering * 0.4189
            print(f"Normalized steering: {current_steering:.3f} -> Actual: {actual_steering_angle:.3f} rad ({np.degrees(actual_steering_angle):.1f}°)")
        
        return total_reward
    

    def _enhance_observation(self, obs):
        """
        Enhance observation with vehicle state and track information
        
        Args:
            obs (dict): raw observation from simulator
            
        Returns:
            enhanced_obs (np.ndarray): enhanced observation vector
        """
        # Get LiDAR scan for ego agent
        lidar_scan = obs['scans'][self.ego_idx]
        
        # Vehicle state information
        pos_x = self.poses_x[self.ego_idx]
        pos_y = self.poses_y[self.ego_idx]
        theta = self.poses_theta[self.ego_idx]
        
        # Get velocities (if available in obs)
        vel_x = obs.get('linear_vels_x', [0.0])[self.ego_idx]
        vel_y = obs.get('linear_vels_y', [0.0])[self.ego_idx]
        
        # Track progress information
        progress_pct = self.get_progress_percentage(self.ego_idx)
        s_distance = self.s_distances[self.ego_idx]
        
        # Distance to centerline
        centerline_dist = 0.0
        if self.track_centerline is not None:
            current_pos = np.array([pos_x, pos_y])
            distances_to_centerline = np.sqrt((self.track_centerline[:, 0] - pos_x)**2 + 
                                            (self.track_centerline[:, 1] - pos_y)**2)
            centerline_dist = np.min(distances_to_centerline)
        
        # NORMALIZE all features to similar scale for neural network
        # Use standardization approach: most values in [-3, 3] range
        
        # Positions: normalize by track size (Austin is ~200m diameter)
        pos_x_norm = pos_x / 100.0  # Scale to roughly [-2, 2] range
        pos_y_norm = pos_y / 100.0
        
        # Theta: already in [-pi, pi], normalize to [-1, 1]
        theta_norm = theta / np.pi
        
        # Velocities: assume max ~20 m/s, scale to [-1, 1]
        vel_x_norm = vel_x / 20.0
        vel_y_norm = vel_y / 20.0
        
        # Progress: 0-100% -> 0-1
        progress_norm = progress_pct / 100.0
        
        # Centerline distance: assume max 10m, scale to [0, 1]
        centerline_norm = min(centerline_dist / 10.0, 1.0)
        
        # S-coordinate: normalize by track length
        s_norm = s_distance / max(self.total_track_length, 1.0) if self.total_track_length > 0 else 0.0
        
        # Combine all information with normalized values
        vehicle_state = np.array([
            pos_x_norm, pos_y_norm, theta_norm, vel_x_norm, vel_y_norm, 
            progress_norm, centerline_norm, s_norm
        ], dtype=np.float32)
        
        # Normalize LiDAR to [0, 1] range (was 0-30m)
        lidar_normalized = lidar_scan / 30.0
        
        # Concatenate normalized LiDAR with vehicle state
        enhanced_obs = np.concatenate([lidar_normalized, vehicle_state]).astype(np.float32)
        
        return enhanced_obs

    def _update_state(self, obs_dict):
        """
        Update the env's states according to observations
        
        Args:
            obs_dict (dict): dictionary of observation

        Returns:
            None
        """
        self.poses_x = obs_dict['poses_x']
        self.poses_y = obs_dict['poses_y']
        self.poses_theta = obs_dict['poses_theta']
        self.collisions = obs_dict['collisions']
        
        # Update s-coordinates if centerline is available
        if self.track_centerline is not None:
            self._update_s_distances()

    def _convert_action_to_f110(self, action):
        """
        Convert normalized action [-1, 1] to F110 action space
        
        Args:
            action (np.ndarray): Normalized action in [-1, 1] range
            
        Returns:
            f110_action (np.ndarray): Action in F110 action space with proper shape
        """
        if action.ndim == 2:
            # Multiple agents
            f110_action = np.zeros_like(action)
            # Steering: [-1, 1] -> [-0.4189, 0.4189]
            f110_action[:, 0] = action[:, 0] * 0.4189
            # Speed: [-1, 1] -> [0, 1] (shift and scale)
            f110_action[:, 1] = (action[:, 1] + 1.0) / 2.0
            # Clamp to bounds
            f110_action[:, 0] = np.clip(f110_action[:, 0], -0.4189, 0.4189)
            f110_action[:, 1] = np.clip(f110_action[:, 1], 0.0, 1.0)
        else:
            # Single agent - need to ensure proper 2D shape for simulator
            f110_action = np.zeros((self.num_agents, 2))
            # Steering: [-1, 1] -> [-0.4189, 0.4189]
            f110_action[0, 0] = action[0] * 0.4189
            # Speed: [-1, 1] -> [0, 1] (shift and scale)
            f110_action[0, 1] = (action[1] + 1.0) / 2.0
            # Clamp to bounds
            f110_action[0, 0] = np.clip(f110_action[0, 0], -0.4189, 0.4189)
            f110_action[0, 1] = np.clip(f110_action[0, 1], 0.0, 1.0)
        
        return f110_action

    def step(self, action):
        """
        Step function for the gym env

        Args:
            action (np.ndarray(num_agents, 2)): Normalized actions in [-1, 1] range

        Returns:
            obs (dict): observation of the current step
            reward (float, default=self.timestep): step reward, currently is physics timestep
            done (bool): if the simulation is done
            info (dict): auxillary information dictionary
        """
        
        # Convert normalized action [-1, 1] to F110 action space
        f110_action = self._convert_action_to_f110(action)
        
        # Store action components for reward calculation (use normalized actions)
        self.last_action = action
        
        # Initialize steering angles array if not exists
        if not hasattr(self, 'steering_angles'):
            self.steering_angles = np.zeros(self.num_agents)
        
        # Store steering angles for all agents (use normalized actions for penalties)
        if action.ndim == 2:
            self.steering_angles = action[:, 0] if action.shape[0] == self.num_agents else np.zeros(self.num_agents)
            self.last_steering = action[self.ego_idx, 0] if len(action) > self.ego_idx else action[0, 0]
            self.last_speed = action[self.ego_idx, 1] if len(action) > self.ego_idx else action[0, 1]
        else:
            # Handle 1D action array
            self.steering_angles[self.ego_idx] = action[0] if len(action) > 0 else 0.0
            self.last_steering = action[0] if len(action) > 0 else 0.0
            self.last_speed = action[1] if len(action) > 1 else 0.0
        
        # Initialize step counter for debug output
        if not hasattr(self, 'step_count'):
            self.step_count = 0
        self.step_count += 1
        
        # call simulation step with converted F110 actions
        obs = self.sim.step(f110_action)
        obs['lap_times'] = self.lap_times
        obs['lap_counts'] = self.lap_counts

        F110Env.current_obs = obs

        self.render_obs = {
            'ego_idx': obs['ego_idx'],
            'poses_x': obs['poses_x'],
            'poses_y': obs['poses_y'],
            'poses_theta': obs['poses_theta'],
            'lap_times': obs['lap_times'],
            'lap_counts': obs['lap_counts'],
            's_distances': self.s_distances.copy(),
            'progress_percentage': [self.get_progress_percentage(i) for i in range(self.num_agents)]
            }

        # times
        self.current_time = self.current_time + self.timestep
        
        # update data member
        self._update_state(obs)
        
        # enhance observation with vehicle state and track info
        enhanced_obs = self._enhance_observation(obs)
        
        # calculate progress-based reward
        reward = self._calculate_progress_reward()
        #reward = self.timestep

        # check done
        done, toggle_list = self._check_done()
        info = {'checkpoint_done': toggle_list}

        return enhanced_obs, reward, done, info

    def reset(self, seed=None, options=None):
        """
        Reset the gym environment by given poses

        Args:
            seed (int): random seed (not used but required by Gymnasium API)
            options (dict): options dictionary containing poses

        Returns:
            obs (dict): observation of the current step
            info (dict): auxiliary information dictionary
        """
        super().reset(seed=seed)
        
        # Extract poses from options
        if options is not None and 'poses' in options:
            poses = options['poses']
        else:
            # Default poses matching number of agents
            poses = np.zeros((self.num_agents, 3))
            for i in range(self.num_agents):
                poses[i] = [i, 0, 0]  # Simple default positioning
        
        # reset counters and data members
        self.current_time = 0.0
        self.collisions = np.zeros((self.num_agents, ))
        self.num_toggles = 0
        self.near_start = True
        self.near_starts = np.array([True]*self.num_agents)
        self.toggle_list = np.zeros((self.num_agents,))
        
        # Reset s-distance tracking
        self.s_distances = np.zeros((self.num_agents, ))
        self.previous_s_distances = np.zeros((self.num_agents, ))
        
        # Reset action tracking for reward calculation
        self.last_steering = 0.0
        self.last_speed = 0.0
        self.prev_steering = 0.0
        self.step_count = 0
        self.steering_angles = np.zeros(self.num_agents)  # Reset steering angles array
        
        # Reset progress history for stagnation detection
        self.progress_history = []
        
        # Reset steering history for loop detection
        self.steering_history = []

        # states after reset
        self.start_xs = poses[:, 0]
        self.start_ys = poses[:, 1]
        self.start_thetas = poses[:, 2]
        self.start_rot = np.array([[np.cos(-self.start_thetas[self.ego_idx]), -np.sin(-self.start_thetas[self.ego_idx])], [np.sin(-self.start_thetas[self.ego_idx]), np.cos(-self.start_thetas[self.ego_idx])]])

        # call reset to simulator
        self.sim.reset(poses)

        # get no input observations
        action = np.zeros((self.num_agents, 2))
        enhanced_obs, reward, done, info = self.step(action)

        self.render_obs = {
            'ego_idx': self.ego_idx,
            'poses_x': self.poses_x,
            'poses_y': self.poses_y,
            'poses_theta': self.poses_theta,
            'lap_times': self.lap_times,
            'lap_counts': self.lap_counts
            }
        
        return enhanced_obs, info
    
    def reset_random(self, seed=None, options=None):
        """
        Reset the gym environment with random poses for exploration
        
        Args:
            seed (int): random seed for reproducibility
            options (dict): options dictionary (unused but kept for compatibility)
            
        Returns:
            obs (dict): observation of the current step
            info (dict): auxiliary information dictionary
        """
        # Set up random number generator with seed
        if seed is not None:
            np.random.seed(seed)
        
        # Generate random poses for all agents
        poses = np.zeros((self.num_agents, 3))
        
        for i in range(self.num_agents):
            if self.track_centerline is not None and len(self.track_centerline) > 1:
                # Generate random position along centerline
                # Pick a random waypoint index
                random_idx = np.random.randint(0, len(self.track_centerline))
                
                # Get centerline point
                centerline_point = self.track_centerline[random_idx]

                # Add small random offset perpendicular to track direction (±1.0m from centerline)
                offset_distance = np.random.uniform(-1.0, 1.0)

                # Calculate track direction at this point for perpendicular offset
                if random_idx < len(self.track_centerline) - 1:
                    # Vector from current to next waypoint
                    track_direction = self.track_centerline[random_idx + 1] - centerline_point
                else:
                    # Vector from previous to current waypoint  
                    track_direction = centerline_point - self.track_centerline[random_idx - 1]
                
                # Normalize track direction
                track_direction = track_direction / (np.linalg.norm(track_direction) + 1e-8)
                
                # Perpendicular direction (rotate 90 degrees)
                perpendicular = np.array([-track_direction[1], track_direction[0]])
                
                # Apply offset
                poses[i, 0] = centerline_point[0] + offset_distance * perpendicular[0]  # x position
                poses[i, 1] = centerline_point[1] + offset_distance * perpendicular[1]  # y position
                
                # Set orientation to roughly follow track direction with some randomness
                track_angle = np.arctan2(track_direction[1], track_direction[0])
                angle_noise = np.random.uniform(-np.pi/4, np.pi/4)  # ±45 degrees
                poses[i, 2] = track_angle + angle_noise
            else:
                # Fallback to random positioning if no centerline available
                x_range = [-15.0, 15.0]
                y_range = [-15.0, 15.0]
                poses[i, 0] = np.random.uniform(x_range[0], x_range[1])  # x position
                poses[i, 1] = np.random.uniform(y_range[0], y_range[1])  # y position
                poses[i, 2] = np.random.uniform(-np.pi, np.pi)          # random orientation
        
        # Create options with random poses
        random_options = {'poses': poses}
        
        # Call the standard reset with the random poses
        return self.reset(seed=seed, options=random_options)

    def update_map(self, map_path, map_ext):
        """
        Updates the map used by simulation

        Args:
            map_path (str): absolute path to the map yaml file
            map_ext (str): extension of the map image file

        Returns:
            None
        """
        self.sim.set_map(map_path, map_ext)

    def update_params(self, params, index=-1):
        """
        Updates the parameters used by simulation for vehicles
        
        Args:
            params (dict): dictionary of parameters
            index (int, default=-1): if >= 0 then only update a specific agent's params

        Returns:
            None
        """
        self.sim.update_params(params, agent_idx=index)

    def add_render_callback(self, callback_func):
        """
        Add extra drawing function to call during rendering.

        Args:
            callback_func (function (EnvRenderer) -> None): custom function to called during render()
        """

        F110Env.render_callbacks.append(callback_func)

    def render(self, mode='human'):
        """
        Renders the environment with pyglet. Use mouse scroll in the window to zoom in/out, use mouse click drag to pan. Shows the agents, the map, current fps (bottom left corner), and the race information near as text.

        Args:
            mode (str, default='human'): rendering mode, currently supports:
                'human': slowed down rendering such that the env is rendered in a way that sim time elapsed is close to real time elapsed
                'human_fast': render as fast as possible

        Returns:
            None
        """
        assert mode in ['human', 'human_fast']
        
        if F110Env.renderer is None:
            # first call, initialize everything
            from f110_gym.envs.rendering import EnvRenderer
            F110Env.renderer = EnvRenderer(WINDOW_W, WINDOW_H)
            # Remove .yaml extension from map_path since renderer adds it
            map_path_without_ext = self.map_path.replace('.yaml', '')
            F110Env.renderer.update_map(map_path_without_ext, self.map_ext)
            
        F110Env.renderer.update_obs(self.render_obs)

        for render_callback in F110Env.render_callbacks:
            render_callback(F110Env.renderer)
        
        F110Env.renderer.dispatch_events()
        F110Env.renderer.on_draw()
        F110Env.renderer.flip()
        if mode == 'human':
            time.sleep(0.005)
        elif mode == 'human_fast':
            pass
