#!/usr/bin/env python3
"""
Debug script to check what observation keys are actually available
"""

import numpy as np
import sys
sys.path.append('.')
from main import create_env

def check_observation_keys():
    """Check what keys are actually in the observation dict"""
    
    # Create environment using your function
    env = create_env()
    
    # Reset with initial bearing
    INITIAL_BEARING = -0.652
    obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
    
    print("🔍 Available observation keys:")
    for key, value in obs.items():
        if isinstance(value, (list, np.ndarray)):
            if hasattr(value, 'shape'):
                print(f"  {key}: {type(value)} with shape {value.shape}")
            else:
                print(f"  {key}: {type(value)} with length {len(value)}")
            
            # Show sample values
            if isinstance(value, np.ndarray):
                if value.size > 10:
                    print(f"    Sample values: {value.flatten()[:5]}...")
                else:
                    print(f"    Values: {value.flatten()}")
            elif isinstance(value, list):
                if len(value) > 10:
                    print(f"    Sample values: {value[:5]}...")
                else:
                    print(f"    Values: {value}")
        else:
            print(f"  {key}: {type(value)} = {value}")
    
    # Take a few actions to see how values change
    print(f"\n🎯 Testing with different actions:")
    
    for i, (steer, speed) in enumerate([(-0.5, 2.0), (0.0, 4.0), (0.5, 6.0)]):
        action = np.array([[steer, speed]])
        obs, _, _, _, _ = env.step(action)
        
        print(f"\n  Action {i+1}: steering={steer}, speed={speed}")
        print(f"    linear_vels_x: {obs.get('linear_vels_x', 'NOT FOUND')}")
        print(f"    linear_vels_y: {obs.get('linear_vels_y', 'NOT FOUND')}")
        print(f"    ang_vels_z: {obs.get('ang_vels_z', 'NOT FOUND')}")
        print(f"    poses_theta: {obs.get('poses_theta', 'NOT FOUND')}")
        
        # Look for steering-related keys
        steering_keys = [k for k in obs.keys() if 'steer' in k.lower()]
        if steering_keys:
            print(f"    Steering keys found: {steering_keys}")
            for key in steering_keys:
                print(f"      {key}: {obs[key]}")
        else:
            print(f"    No steering keys found")
            
        # Show all keys that might be relevant
        relevant_keys = [k for k in obs.keys() if any(word in k.lower() for word in ['angle', 'steer', 'vel', 'angular'])]
        print(f"    All relevant keys: {relevant_keys}")
    
    env.close()

if __name__ == "__main__":
    check_observation_keys()
