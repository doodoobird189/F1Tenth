#!/usr/bin/env python3
"""
Debug script to check state vector dimensions
"""

import numpy as np
import sys
sys.path.append('.')
from main import create_env, get_state

def debug_state_dimensions():
    """Debug why state vector has wrong dimensions"""
    
    env = create_env()
    INITIAL_BEARING = -0.652
    obs, _ = env.reset(options={'poses': np.array([[0.0, 0.0, INITIAL_BEARING]])})
    
    # Check LiDAR scan length
    scan = np.array(obs['scans'][0])
    print(f"🔍 LiDAR scan length: {len(scan)}")
    
    # Check individual components of state
    last_action = np.array([0.5, 3.0])  # Example action
    state = get_state(obs, last_action)
    
    print(f"🔍 Total state length: {len(state)}")
    print(f"🔍 Expected: 1081 (LiDAR) + 4 (dynamics) = 1085")
    
    # Break down the state
    lidar_part = state[:-4]
    vx = state[-4]
    vy = state[-3]
    yaw_rate = state[-2]
    steering = state[-1]
    
    print(f"🔍 LiDAR part length: {len(lidar_part)}")
    print(f"🔍 Dynamics: vx={vx:.3f}, vy={vy:.3f}, yaw_rate={yaw_rate:.3f}, steering={steering:.3f}")
    
    # Check without last_action
    state_no_action = get_state(obs, None)
    print(f"🔍 State length without last_action: {len(state_no_action)}")
    
    env.close()

if __name__ == "__main__":
    debug_state_dimensions()
