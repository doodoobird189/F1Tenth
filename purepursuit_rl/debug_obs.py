"""
Debug script to check F1TENTH observation keys
"""
import gymnasium as gym
import numpy as np
import pandas as pd

def debug_observation_keys():
    """Check what keys are available in F1TENTH observations"""
    
    # Load starting pose
    raceline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_raceline.csv"
    column_names = ['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2']
    df = pd.read_csv(raceline_csv, delimiter=';', comment='#', names=column_names)
    starting_data = df.iloc[0]
    start_x = starting_data['x_m']
    start_y = starting_data['y_m'] 
    start_theta = starting_data['psi_rad']
    
    # Create environment
    env = gym.make('f110_gym:f110-v0',
                   map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                   map_ext='.png',
                   num_agents=1,
                   timestep=0.01)
    
    # Reset environment
    obs, info = env.reset(options={'poses': np.array([[start_x, start_y, start_theta]])})
    
    print("🔍 F1TENTH Observation Keys:")
    print("=" * 40)
    if isinstance(obs, dict):
        for key in sorted(obs.keys()):
            value = obs[key]
            if hasattr(value, 'shape'):
                print(f"'{key}': shape={value.shape}, dtype={value.dtype}")
                if value.size <= 10:  # Only print small arrays
                    print(f"  values: {value}")
            else:
                print(f"'{key}': {type(value)} = {value}")
    else:
        print(f"Observation is not a dict, it's: {type(obs)}")
        print(f"Shape: {obs.shape if hasattr(obs, 'shape') else 'No shape'}")
    
    print("\n" + "=" * 40)
    
    # Take one step to see if keys change
    action = np.array([[0.0, 1.0]])  # [steering, speed]
    obs, reward, done, truncated, info = env.step(action)
    
    print("🔍 After One Step:")
    print("=" * 40)
    if isinstance(obs, dict):
        for key in sorted(obs.keys()):
            value = obs[key]
            if hasattr(value, 'shape'):
                print(f"'{key}': shape={value.shape}, dtype={value.dtype}")
                if value.size <= 10:  # Only print small arrays
                    print(f"  values: {value}")
            else:
                print(f"'{key}': {type(value)} = {value}")
    
    env.close()

if __name__ == "__main__":
    debug_observation_keys()
