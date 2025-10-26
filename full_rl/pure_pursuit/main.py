import time
from f110_gym.envs.base_classes import Integrator
import yaml
import gymnasium as gym
import numpy as np
from argparse import Namespace
import pandas as pd

from numba import njit

from pyglet.gl import GL_POINTS

@njit(fastmath=False, cache=True)
def nearest_point_on_trajectory(point, trajectory):
    """
    Return the nearest point along the given piecewise linear trajectory.

    Same as nearest_point_on_line_segment, but vectorized. This method is quite fast, time constraints should
    not be an issue so long as trajectories are not insanely long.

        Order of magnitude: trajectory length: 1000 --> 0.0002 second computation (5000fps)

    point: size 2 numpy array
    trajectory: Nx2 matrix of (x,y) trajectory waypoints
        - these must be unique. If they are not unique, a divide by 0 error will destroy the world
    """
    diffs = trajectory[1:,:] - trajectory[:-1,:]
    l2s   = diffs[:,0]**2 + diffs[:,1]**2
    # this is equivalent to the elementwise dot product
    # dots = np.sum((point - trajectory[:-1,:]) * diffs[:,:], axis=1)
    dots = np.empty((trajectory.shape[0]-1, ))
    for i in range(dots.shape[0]):
        dots[i] = np.dot((point - trajectory[i, :]), diffs[i, :])
    t = np.clip(dots / l2s, 0.0, 1.0)
    projections = trajectory[:-1,:] + (t*diffs.T).T
    # dists = np.linalg.norm(point - projections, axis=1)
    dists = np.empty((projections.shape[0],))
    for i in range(dists.shape[0]):
        temp = point - projections[i]
        dists[i] = np.sqrt(np.sum(temp*temp))
    min_dist_segment = np.argmin(dists)
    return projections[min_dist_segment], dists[min_dist_segment], t[min_dist_segment], min_dist_segment

@njit(fastmath=False, cache=True)
def first_point_on_trajectory_intersecting_circle(point, radius, trajectory, t=0.0, wrap=False):
    """
    starts at beginning of trajectory, and find the first point one radius away from the given point along the trajectory.

    Assumes that the first segment passes within a single radius of the point

    http://codereview.stackexchange.com/questions/86421/line-segment-to-circle-collision-algorithm
    """
    start_i = int(t)
    start_t = t % 1.0
    first_t = None
    first_i = None
    first_p = None
    trajectory = np.ascontiguousarray(trajectory)
    for i in range(start_i, trajectory.shape[0]-1):
        start = trajectory[i,:]
        end = trajectory[i+1,:]+1e-6
        V = np.ascontiguousarray(end - start)

        a = np.dot(V,V)
        b = 2.0*np.dot(V, start - point)
        c = np.dot(start, start) + np.dot(point,point) - 2.0*np.dot(start, point) - radius*radius
        discriminant = b*b-4*a*c

        if discriminant < 0:
            continue
        #   print "NO INTERSECTION"
        # else:
        # if discriminant >= 0.0:
        discriminant = np.sqrt(discriminant)
        t1 = (-b - discriminant) / (2.0*a)
        t2 = (-b + discriminant) / (2.0*a)
        if i == start_i:
            if t1 >= 0.0 and t1 <= 1.0 and t1 >= start_t:
                first_t = t1
                first_i = i
                first_p = start + t1 * V
                break
            if t2 >= 0.0 and t2 <= 1.0 and t2 >= start_t:
                first_t = t2
                first_i = i
                first_p = start + t2 * V
                break
        elif t1 >= 0.0 and t1 <= 1.0:
            first_t = t1
            first_i = i
            first_p = start + t1 * V
            break
        elif t2 >= 0.0 and t2 <= 1.0:
            first_t = t2
            first_i = i
            first_p = start + t2 * V
            break
    # wrap around to the beginning of the trajectory if no intersection is found1
    if wrap and first_p is None:
        for i in range(-1, start_i):
            start = trajectory[i % trajectory.shape[0],:]
            end = trajectory[(i+1) % trajectory.shape[0],:]+1e-6
            V = end - start

            a = np.dot(V,V)
            b = 2.0*np.dot(V, start - point)
            c = np.dot(start, start) + np.dot(point,point) - 2.0*np.dot(start, point) - radius*radius
            discriminant = b*b-4*a*c

            if discriminant < 0:
                continue
            discriminant = np.sqrt(discriminant)
            t1 = (-b - discriminant) / (2.0*a)
            t2 = (-b + discriminant) / (2.0*a)
            if t1 >= 0.0 and t1 <= 1.0:
                first_t = t1
                first_i = i
                first_p = start + t1 * V
                break
            elif t2 >= 0.0 and t2 <= 1.0:
                first_t = t2
                first_i = i
                first_p = start + t2 * V
                break

    return first_p, first_i, first_t

@njit(fastmath=False, cache=True)
def get_actuation(pose_theta, lookahead_point, position, lookahead_distance, wheelbase, default_speed=5.0):
    """
    Returns actuation for centerline following (no speed data in waypoints)
    """
    waypoint_y = np.dot(np.array([np.sin(-pose_theta), np.cos(-pose_theta)]), lookahead_point[0:2]-position)
    speed = default_speed  # Use constant speed since no speed data in centerline
    if np.abs(waypoint_y) < 1e-6:
        return speed, 0.
    radius = 1/(2.0*waypoint_y/lookahead_distance**2)
    steering_angle = np.arctan(wheelbase/radius)
    return speed, steering_angle

class CenterlinePurePursuitPlanner:
    """
    Pure Pursuit planner for centerline CSV (track centerline with x, y coordinates)
    """
    def __init__(self, centerline_path, wheelbase=0.33, default_speed=8.0):
        self.wheelbase = wheelbase
        self.default_speed = default_speed
        self.max_reacquire = 20.0
        self.load_centerline(centerline_path)

    def load_centerline(self, centerline_path):
        """
        Load centerline waypoints from CSV (x_m, y_m columns from centerline format)
        """
        # Load centerline CSV with comma delimiter, skip header row
        # Format: x_m, y_m, w_tr_right_m, w_tr_left_m
        data = pd.read_csv(centerline_path, skiprows=1, sep=',', 
                          names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])
        self.waypoints = data[['x_m', 'y_m']].values  # Extract x, y columns as numpy array
        print(f"Loaded {len(self.waypoints)} centerline waypoints")
        print(f"Waypoints shape: {self.waypoints.shape}")
        print(f"First few waypoints:\n{self.waypoints[:5]}")

    def _get_current_waypoint(self, lookahead_distance, position):
        """
        Gets the current waypoint to follow from centerline
        """
        try:
            nearest_point, nearest_dist, t, i = nearest_point_on_trajectory(position, self.waypoints)
        except Exception as e:
            print(f"Error in nearest_point_on_trajectory: {e}")
            return None
        
        if nearest_dist < lookahead_distance:
            lookahead_point, i2, t2 = first_point_on_trajectory_intersecting_circle(
                position, lookahead_distance, self.waypoints, i+t, wrap=True)
            if i2 is None:
                return None
            # Return x, y coordinates (no speed data)
            return lookahead_point
        elif nearest_dist < self.max_reacquire:
            return self.waypoints[i, :]
        else:
            return None

    def plan(self, pose_x, pose_y, pose_theta, lookahead_distance, speed_gain=1.0):
        """
        Plan steering and speed for centerline following with dynamic speed control
        """
        position = np.array([pose_x, pose_y])
        lookahead_point = self._get_current_waypoint(lookahead_distance, position)

        if lookahead_point is None:
            # Emergency fallback
            return 2.0, 0.0

        # Get steering command (speed will be default_speed)
        speed, steering_angle = get_actuation(
            pose_theta, lookahead_point, position, lookahead_distance, 
            self.wheelbase, self.default_speed)
        
        # Dynamic speed control based on steering curvature
        # Reduce speed for sharp turns (high steering angles)
        max_steering = 0.4  # Maximum expected steering angle (radians)
        min_speed_factor = 0.3  # Minimum speed as fraction of default_speed
        
        # Calculate speed reduction based on steering angle
        steering_ratio = min(abs(steering_angle) / max_steering, 1.0)
        speed_factor = 1.0 - steering_ratio * (1.0 - min_speed_factor)
        
        # Apply dynamic speed control and speed gain
        speed = self.default_speed * speed_factor * speed_gain
        
        # Ensure minimum speed for stability
        speed = max(speed, 1.0)

        return speed, steering_angle
    
map_name = "Nuerburgring"  # Map name for the environment

def main():
    """
    Main function for centerline Pure Pursuit
    """
    # Configuration
    centerline_csv = f"/home/ethan/F1Tenth/full_rl/f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv"  # Path to centerline CSV
    wheelbase = 0.33  # F1TENTH wheelbase (meters)
    default_speed = 8.0  # Default speed (m/s)
    lookahead_distance = 1.0  # Lookahead distance (meters)
    speed_gain = 1.0  # Speed multiplier

    # Reading the starting pose from the centerline csv
    # Format: x_m, y_m, w_tr_right_m, w_tr_left_m
    df = pd.read_csv(centerline_csv, skiprows=1, sep=',', 
                     names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])
    starting_data = df.iloc[0]
    start_x = starting_data['x_m']
    start_y = starting_data['y_m']
    # Calculate initial heading from first two points
    next_data = df.iloc[1]
    dx = next_data['x_m'] - start_x
    dy = next_data['y_m'] - start_y
    start_theta = np.arctan2(dy, dx)
    
    # Create planner using centerline
    planner = CenterlinePurePursuitPlanner(centerline_csv, wheelbase, default_speed)
    
    # Create F110 environment
    env = gym.make('f110_gym:f110-v0', 
                   map=f'/home/ethan/F1Tenth/full_rl/f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map',  # Update with your map
                   map_ext='.png', 
                   num_agents=1, 
                   timestep=0.01, 
                   integrator=Integrator.RK4)
    
    # Reset environment with proper starting pose
    obs, info = env.reset(options={'poses': np.array([[start_x, start_y, start_theta]])})
    env.render()
    
    print(f"🏁 Starting at position: ({start_x:.3f}, {start_y:.3f}), heading: {start_theta:.3f} rad")

    laptime = 0.0
    start = time.time()
    done = False
    step_count = 0

    while not done:
        # Get control commands from planner
        speed, steer = planner.plan(
            obs['poses_x'][0], 
            obs['poses_y'][0], 
            obs['poses_theta'][0], 
            lookahead_distance, 
            speed_gain)
        
        # Apply commands to vehicle
        obs, step_reward, done, truncated, info = env.step(np.array([[steer, speed]]))
        laptime += step_reward
        step_count += 1
        
        # Print progress every 100 steps
        if step_count % 100 == 0:
            print(f"Step {step_count}: Position=({obs['poses_x'][0]:.2f}, {obs['poses_y'][0]:.2f}), Speed={speed:.2f}, Steer={steer:.3f}")
        
        env.render()
        
    print(f'🏁 Lap completed! Sim time: {laptime:.2f}s, Real time: {time.time()-start:.2f}s, Steps: {step_count}')

if __name__ == '__main__':
    main()
