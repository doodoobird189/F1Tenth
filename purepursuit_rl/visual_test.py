"""
Simple visual test for trained RL speed control model
"""
import time
import numpy as np
import pandas as pd
import torch
import gymnasium as gym

# Import your RL components
from td3 import TD3
from main import (
    nearest_point_on_trajectory, 
    first_point_on_trajectory_intersecting_circle,
    get_actuation
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def quick_visual_test(model_path="./models/td3_speed_control_final"):
    """Quick visual test with rendering"""
    
    print("🎮 Quick Visual Test - RL Speed Control")
    print("=" * 50)
    
    # Configuration
    centerline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_centerline.csv"
    raceline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_raceline.csv"
    wheelbase = 0.33
    lookahead_distance = 1.0
    state_dim = 10
    max_speed = 8.0
    
    # Load centerline
    data = np.loadtxt(centerline_csv, delimiter=',', skiprows=1)
    waypoints = data[:, 0:2]
    print(f"✓ Loaded {len(waypoints)} waypoints")
    
    # Load model
    agent = TD3(state_dim, 1, max_speed)
    try:
        agent.actor.load_state_dict(torch.load(f"{model_path}_actor.pth", map_location=device))
        agent.actor.eval()
        print(f"✓ Model loaded: {model_path}")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Load starting pose
    column_names = ['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2']
    df = pd.read_csv(raceline_csv, delimiter=';', comment='#', names=column_names)
    start_x = df.iloc[0]['x_m']
    start_y = df.iloc[0]['y_m'] 
    start_theta = df.iloc[0]['psi_rad']
    
    # Create environment with rendering
    env = gym.make('f110_gym:f110-v0',
                   map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                   map_ext='.png',
                   num_agents=1,
                   timestep=0.01)
    
    obs, info = env.reset(options={'poses': np.array([[start_x, start_y, start_theta]])})
    
    print("🏁 Running visual test (press Ctrl+C to stop)")
    print("Watch the car drive with RL speed control!")
    
    step = 0
    previous_speed = 0.0
    speeds = []
    
    try:
        while step < 2000:  # Run for 2000 steps
            # Get current position
            pose_x = obs['poses_x'][0]
            pose_y = obs['poses_y'][0] 
            pose_theta = obs['poses_theta'][0]
            position = np.array([pose_x, pose_y])
            
            # Find lookahead point
            try:
                nearest_point, nearest_dist, t, i = nearest_point_on_trajectory(position, waypoints)
                lookahead_point, i2, t2 = first_point_on_trajectory_intersecting_circle(
                    position, lookahead_distance, waypoints, i+t, wrap=True)
            except:
                lookahead_point = None
            
            if lookahead_point is None:
                speed, steer = 2.0, 0.0
                print("⚠️ Fallback mode")
            else:
                # Pure pursuit steering
                _, steer = get_actuation(pose_theta, lookahead_point, position, 
                                       lookahead_distance, wheelbase, default_speed=5.0)
                
                # RL speed control
                linear_vel_x = obs['linear_vels_x'][0]
                linear_vel_y = obs['linear_vels_y'][0]
                angular_vel_z = obs['ang_vels_z'][0]
                
                lookahead_distance_calc = np.linalg.norm([pose_x - lookahead_point[0], pose_y - lookahead_point[1]])
                lookahead_angle = np.arctan2(lookahead_point[1] - pose_y, lookahead_point[0] - pose_x) - pose_theta
                current_speed = np.sqrt(linear_vel_x**2 + linear_vel_y**2)
                
                state = np.array([
                    pose_x, pose_y, pose_theta,
                    linear_vel_x, linear_vel_y, angular_vel_z,
                    lookahead_distance_calc, lookahead_angle,
                    current_speed, previous_speed
                ])
                
                with torch.no_grad():
                    speed = agent.select_action(state)[0]
            
            # Execute action
            action = np.array([[steer, speed]])
            obs, reward, done, truncated, info = env.step(action)
            
            # Track speeds
            speeds.append(speed)
            previous_speed = speed
            
            # Print progress
            if step % 200 == 0:
                current_speed = np.sqrt(obs['linear_vels_x'][0]**2 + obs['linear_vels_y'][0]**2)
                avg_speed = np.mean(speeds[-200:]) if len(speeds) >= 200 else np.mean(speeds)
                print(f"Step {step}: RL_Speed={speed:.2f} m/s, Actual={current_speed:.2f} m/s, Avg={avg_speed:.2f} m/s")
            
            # Render
            env.render()
            step += 1
            
            # Check for collision
            if obs['collisions'][0]:
                print("💥 Collision detected!")
                break
                
            if done:
                print("🏁 Lap completed!")
                break
                
    except KeyboardInterrupt:
        print("\n⏹️ Test stopped by user")
    
    env.close()
    
    # Summary
    if speeds:
        print(f"\n📊 Test Summary:")
        print(f"   Steps completed: {step}")
        print(f"   Average RL speed: {np.mean(speeds):.2f} m/s")
        print(f"   Max RL speed: {np.max(speeds):.2f} m/s")
        print(f"   Min RL speed: {np.min(speeds):.2f} m/s")
        print(f"   Speed consistency: {np.std(speeds):.3f} (lower = more consistent)")

if __name__ == "__main__":
    quick_visual_test()
