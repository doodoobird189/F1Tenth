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
        # Example action space: [steering_angle, speed], both continuous values
        self.action_space = spaces.Box(
            low=np.array([-0.4189, 0.0]),  # Real F110 steering limits, throttle from 0 to 1
            high=np.array([0.4189, 1.0]),
            dtype=np.float32
        )

        # Enhanced observation space: LiDAR + vehicle state + track info
        # LiDAR: 1080 values + vehicle state: 8 values = 1088 total
        self.observation_space = spaces.Box(
            low=np.concatenate([
                np.zeros(1080),  # LiDAR scan (0 to 30m)
                np.array([-50.0, -50.0, -np.pi, -20.0, -20.0, 0.0, 0.0, 0.0])  # vehicle state
            ]),
            high=np.concatenate([
                np.full(1080, 30.0),  # LiDAR max range
                np.array([50.0, 50.0, np.pi, 20.0, 20.0, 100.0, 10.0, 420.0])  # vehicle state
            ]),
            dtype=np.float32
        )
        # Vehicle state: [pos_x, pos_y, theta, vel_x, vel_y, progress_%, centerline_dist, s_distance]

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
        COMPLETELY OVERHAULED REWARD FUNCTION
        
        New Philosophy:
        1. Stability-first approach - penalize extreme actions heavily
        2. Smooth driving rewards - encourage gradual steering changes
        3. Speed-efficiency balance - reward moderate speeds with good control
        4. Progress-based rewards only when driving properly
        
        Args:
            agent_idx (int, optional): agent index. If None, calculates for ego agent
            
        Returns:
            reward (float): reward based on stable, efficient driving
        """
        if agent_idx is None:
            agent_idx = self.ego_idx
            
        if self.track_centerline is None:
            # Fallback reward for tracks without centerline
            return -0.1  # Small negative to encourage finishing episodes
        
        # === 1. STABILITY PENALTIES (Most Important) ===
        # Get current action from last step (stored in environment)
        current_steering = getattr(self, 'last_steering', 0.0)
        current_speed = getattr(self, 'last_speed', 0.0)
        
        # HEAVY penalty for extreme steering - makes max steering impossible to be optimal
        steering_penalty = 0.0
        abs_steering = abs(current_steering)
        if abs_steering > 0.35:  # Beyond 85% of max steering
            steering_penalty = -((abs_steering - 0.35) * 50.0) ** 2  # Reduced but still quadratic
        elif abs_steering > 0.25:  # Beyond 60% of max steering  
            steering_penalty = -(abs_steering - 0.25) * 5.0  # Reduced linear penalty
            
        # Penalty for sudden steering changes (if we have previous steering)
        steering_change_penalty = 0.0
        if hasattr(self, 'prev_steering'):
            steering_change = abs(current_steering - self.prev_steering)
            if steering_change > 0.15:  # Sudden steering change
                steering_change_penalty = -(steering_change * 10.0) ** 2  # Reduced penalty
        
        # === 2. SPEED CONTROL REWARDS ===
        # Reward moderate speeds, penalize stopping or going too fast when turning
        speed_reward = 0.0
        if abs_steering < 0.1:  # Straight driving
            speed_reward = min(current_speed * 2.0, 3.0)  # Reward speed when going straight
        elif abs_steering < 0.2:  # Moderate turning
            optimal_speed = max(0.3, 0.8 - abs_steering)  # Slower when turning more
            speed_diff = abs(current_speed - optimal_speed)
            speed_reward = max(0.0, 1.0 - speed_diff * 5.0)  # Reward staying near optimal
        else:  # Sharp turning
            if current_speed > 0.4:  # Too fast for sharp turn
                speed_reward = -(current_speed - 0.4) * 5.0
            else:
                speed_reward = current_speed * 1.0  # Moderate reward for controlled sharp turns
                
        # === 3. PROGRESS REWARDS (Only when driving properly) ===
        progress_reward = 0.0
        if abs_steering < 0.35:  # Only reward progress when not driving extremely
            current_s = self.s_distances[agent_idx]
            previous_s = self.previous_s_distances[agent_idx]
            
            # Handle lap completion
            progress_delta = current_s - previous_s
            if progress_delta < -self.total_track_length * 0.5:
                progress_delta += self.total_track_length
                
            # Scale progress reward by driving quality
            driving_quality = max(0.1, 1.0 - abs_steering * 2.0)  # Less reward for more steering
            progress_reward = progress_delta * 5.0 * driving_quality
        
        # === 4. TRACK POSITION PENALTIES ===
        centerline_penalty = 0.0
        if self.track_centerline is not None:
            current_pos = np.array([self.poses_x[agent_idx], self.poses_y[agent_idx]])
            distances_to_centerline = np.sqrt((self.track_centerline[:, 0] - current_pos[0])**2 + 
                                            (self.track_centerline[:, 1] - current_pos[1])**2)
            min_distance = np.min(distances_to_centerline)
            
            # Reduced penalties for being off the racing line
            if min_distance > 3.0:  # Very far off track
                centerline_penalty = -(min_distance - 3.0) * 2.0  # Reduced penalty
            elif min_distance > 2.0:  # Moderately off track
                centerline_penalty = -(min_distance - 2.0) * 1.0  # Reduced penalty
            else:  # On or near racing line
                centerline_penalty = -min_distance * 0.1  # Very small penalty
        
        # === 5. COLLISION AND SAFETY ===
        collision_penalty = -50.0 if self.collisions[agent_idx] else 0.0  # Reduced from -100
        
        # Time penalty to encourage efficiency
        time_penalty = -0.01
        
        # === 6. COMBINE ALL REWARDS ===
        total_reward = (
            steering_penalty +          # Most important: prevent extreme steering
            steering_change_penalty +   # Encourage smooth driving
            speed_reward +              # Reward appropriate speeds
            progress_reward +           # Reward forward progress when driving well
            centerline_penalty +        # Stay on track
            collision_penalty +         # Avoid crashes
            time_penalty               # Encourage efficiency
        )
        
        # Store current values for next step
        self.prev_steering = current_steering
        
        # Debug info (remove in production)
        if hasattr(self, 'step_count') and self.step_count % 100 == 0:
            print(f"Reward breakdown: Steering={steering_penalty:.2f}, Speed={speed_reward:.2f}, "
                  f"Progress={progress_reward:.2f}, Centerline={centerline_penalty:.2f}, Total={total_reward:.2f}")
        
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
        
        # NORMALIZE vehicle state features to be on similar scale as LiDAR (0-30 range)
        # Scale positions to reasonable range (track is roughly ~50m long/wide)
        pos_x_scaled = pos_x / 5.0  # Scale position to roughly 0-10 range
        pos_y_scaled = pos_y / 5.0
        
        # Keep theta in radians (-pi to pi) but scale to 0-6 range  
        theta_scaled = (theta + np.pi) / (2 * np.pi) * 6.0
        
        # Scale velocities (max expected ~15 m/s) to similar range
        vel_x_scaled = vel_x  # Already in reasonable range
        vel_y_scaled = vel_y
        
        # Scale progress percentage to 0-10 range
        progress_scaled = progress_pct / 10.0
        
        # Scale centerline distance (max expected ~5m) to 0-10 range  
        centerline_scaled = centerline_dist * 2.0
        
        # Scale s-coordinate to 0-10 range (assuming track ~100m)
        s_scaled = s_distance / 10.0
        
        # Combine all information with scaled values
        vehicle_state = np.array([
            pos_x_scaled, pos_y_scaled, theta_scaled, vel_x_scaled, vel_y_scaled, 
            progress_scaled, centerline_scaled, s_scaled
        ], dtype=np.float32)
        
        # Concatenate LiDAR with vehicle state
        enhanced_obs = np.concatenate([lidar_scan, vehicle_state])
        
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

    def step(self, action):
        """
        Step function for the gym env

        Args:
            action (np.ndarray(num_agents, 2))

        Returns:
            obs (dict): observation of the current step
            reward (float, default=self.timestep): step reward, currently is physics timestep
            done (bool): if the simulation is done
            info (dict): auxillary information dictionary
        """
        
        # Store action components for reward calculation
        self.last_action = action
        # Extract ego agent's action for detailed reward calculation
        if action.ndim == 2:
            self.last_steering = action[self.ego_idx, 0] if len(action) > self.ego_idx else action[0, 0]
            self.last_speed = action[self.ego_idx, 1] if len(action) > self.ego_idx else action[0, 1]
        else:
            # Handle 1D action array
            self.last_steering = action[0] if len(action) > 0 else 0.0
            self.last_speed = action[1] if len(action) > 1 else 0.0
        
        # Initialize step counter for debug output
        if not hasattr(self, 'step_count'):
            self.step_count = 0
        self.step_count += 1
        
        # call simulation step
        obs = self.sim.step(action)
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
