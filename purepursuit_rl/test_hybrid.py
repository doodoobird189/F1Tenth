"""
Simple test for hybrid RL Speed + Pure Pursuit Steering
No GUI rendering - just console output
"""
import numpy as np
import pandas as pd
from main import (
    nearest_point_on_trajectory, 
    first_point_on_trajectory_intersecting_circle,
    get_actuation
)
from model import Actor
from td3 import TD3
from config import Config
import torch

class SimpleHybridPlanner:
    """
    Simplified hybrid planner for testing: RL controls speed, Pure Pursuit controls steering
    """
    def __init__(self, centerline_path, wheelbase, state_dim=10, max_speed=8.0):
        self.wheelbase = wheelbase
        self.max_speed = max_speed
        self.max_reacquire = 20.0
        self.load_centerline(centerline_path)
        
        # RL components for speed control
        self.state_dim = state_dim
        self.action_dim = 1  # Only speed
        self.max_action = max_speed
        
        # Initialize TD3 agent
        self.agent = TD3(state_dim, self.action_dim, self.max_action)
        
    def load_centerline(self, centerline_path):
        """Load centerline waypoints from CSV"""
        try:
            data = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
            self.waypoints = data[:, 0:2]  # Extract only x, y columns
            print(f"✓ Loaded {len(self.waypoints)} centerline waypoints")
            return True
        except Exception as e:
            print(f"✗ Error loading centerline: {e}")
            # Create dummy waypoints for testing
            self.waypoints = np.array([[i, 0] for i in range(100)])  # Straight line
            print(f"✓ Created {len(self.waypoints)} dummy waypoints for testing")
            return False
        
    def _get_current_waypoint(self, lookahead_distance, position):
        """Gets the current waypoint to follow from centerline"""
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
            return lookahead_point
        elif nearest_dist < self.max_reacquire:
            return self.waypoints[i, :]
        else:
            return None
    
    def get_state(self, pose_x, pose_y, pose_theta, linear_vel_x, linear_vel_y, angular_vel_z, lookahead_point, previous_speed=0.0):
        """Create state vector for RL agent"""
        
        # Distance to lookahead point
        if lookahead_point is not None:
            lookahead_distance = np.linalg.norm([pose_x - lookahead_point[0], pose_y - lookahead_point[1]])
            lookahead_angle = np.arctan2(lookahead_point[1] - pose_y, lookahead_point[0] - pose_x) - pose_theta
        else:
            lookahead_distance = 0.0
            lookahead_angle = 0.0
        
        # Current speed
        current_speed = np.sqrt(linear_vel_x**2 + linear_vel_y**2)
        
        state = np.array([
            pose_x, pose_y, pose_theta,
            linear_vel_x, linear_vel_y, angular_vel_z,
            lookahead_distance, lookahead_angle,
            current_speed, previous_speed
        ])
        
        return state
    
    def plan(self, pose_x, pose_y, pose_theta, linear_vel_x, linear_vel_y, angular_vel_z, lookahead_distance, previous_speed=0.0):
        """
        Plan steering (pure pursuit) and speed (RL)
        Returns: (speed, steering_angle, state)
        """
        position = np.array([pose_x, pose_y])
        lookahead_point = self._get_current_waypoint(lookahead_distance, position)
        
        if lookahead_point is None:
            return 2.0, 0.0, None  # Emergency fallback
        
        # Get steering from pure pursuit (with default speed for calculation)
        _, steering_angle = get_actuation(
            pose_theta, lookahead_point, position, lookahead_distance, 
            self.wheelbase, default_speed=5.0)
        
        # Get speed from RL agent
        state = self.get_state(pose_x, pose_y, pose_theta, linear_vel_x, linear_vel_y, angular_vel_z, lookahead_point, previous_speed)
        
        # Use RL policy for speed
        speed = self.agent.select_action(state)[0]
        
        return speed, steering_angle, state

def test_hybrid_planner():
    """Test the hybrid planner without F1TENTH environment"""
    print("🧪 Testing Hybrid RL Speed + Pure Pursuit Steering")
    print("=" * 60)
    
    # Try to load real centerline, fallback to dummy if not available
    centerline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_centerline.csv"
    wheelbase = 0.33
    lookahead_distance = 1.0
    state_dim = 10
    max_speed = 8.0
    
    # Create planner
    planner = SimpleHybridPlanner(centerline_csv, wheelbase, state_dim, max_speed)
    
    print("\n🚗 Simulating different driving scenarios:")
    print("-" * 60)
    
    # Test scenarios
    scenarios = [
        {
            "name": "Starting position",
            "pose": [0.0, 0.0, 0.0],
            "velocities": [0.0, 0.0, 0.0]
        },
        {
            "name": "Straight driving",
            "pose": [5.0, 0.1, 0.1],
            "velocities": [3.0, 0.1, 0.05]
        },
        {
            "name": "Curved section",
            "pose": [10.0, 2.0, 0.5],
            "velocities": [4.0, 1.0, 0.3]
        },
        {
            "name": "Sharp turn",
            "pose": [15.0, 5.0, 1.0],
            "velocities": [2.0, 1.5, 0.8]
        },
        {
            "name": "High speed straight",
            "pose": [25.0, 6.0, 0.2],
            "velocities": [6.0, 0.2, 0.1]
        }
    ]
    
    previous_speed = 0.0
    
    for i, scenario in enumerate(scenarios):
        pose_x, pose_y, pose_theta = scenario["pose"]
        linear_vel_x, linear_vel_y, angular_vel_z = scenario["velocities"]
        
        # Get control commands
        speed, steer, state = planner.plan(
            pose_x, pose_y, pose_theta, 
            linear_vel_x, linear_vel_y, angular_vel_z,
            lookahead_distance, previous_speed
        )
        
        if state is not None:
            print(f"{i+1}. {scenario['name']:<20}: Speed={speed:.2f} m/s, Steer={steer:.3f} rad")
            print(f"   Position: ({pose_x:.1f}, {pose_y:.1f}), Velocity: {np.sqrt(linear_vel_x**2 + linear_vel_y**2):.2f} m/s")
        else:
            print(f"{i+1}. {scenario['name']:<20}: Emergency fallback")
        
        previous_speed = speed
    
    print("\n" + "=" * 60)
    print("✅ Hybrid planner test completed successfully!")
    print("\n📊 Summary:")
    print(f"   • Pure Pursuit handles steering control")
    print(f"   • RL neural network controls speed (1D output)")
    print(f"   • State vector dimension: {state_dim}")
    print(f"   • Speed range: [0, {max_speed}] m/s")
    print(f"   • Waypoints loaded: {len(planner.waypoints)}")
    
    return planner

def test_speed_progression():
    """Test how the RL agent would adapt speed over time"""
    print("\n🏃 Testing Speed Progression Simulation")
    print("=" * 60)
    
    planner = SimpleHybridPlanner("dummy_path", 0.33, 10, 8.0)
    
    # Simulate a sequence of driving states
    print("\nSimulating speed control over time:")
    print("Time | Speed | Steer | Scenario")
    print("-" * 40)
    
    time_steps = [
        (0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], "Start"),
        (1.0, [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], "Accelerating"),
        (2.0, [4.0, 0.0, 0.0], [4.0, 0.0, 0.0], "Steady speed"),
        (3.0, [6.0, 1.0, 0.3], [5.0, 0.5, 0.2], "Entering curve"),
        (4.0, [7.0, 2.0, 0.8], [4.0, 1.0, 0.5], "Mid curve"),
        (5.0, [8.0, 1.0, 0.3], [5.0, 0.5, 0.2], "Exiting curve"),
        (6.0, [10.0, 0.0, 0.1], [6.0, 0.0, 0.0], "Straight again"),
    ]
    
    previous_speed = 0.0
    
    for t, pose, velocities, scenario in time_steps:
        speed, steer, _ = planner.plan(
            pose[0], pose[1], pose[2],
            velocities[0], velocities[1], velocities[2],
            1.0, previous_speed
        )
        
        print(f"{t:4.1f}s | {speed:5.2f} | {steer:5.3f} | {scenario}")
        previous_speed = speed
    
    print("\n✅ Speed progression test completed!")

if __name__ == "__main__":
    # Test hybrid planner
    planner = test_hybrid_planner()
    
    # Test speed progression
    test_speed_progression()
    
    print("\n🎯 Next Steps:")
    print("1. Train the RL agent using: python main_rl.py")
    print("2. The neural network will learn to optimize speed based on:")
    print("   - Current position and heading")
    print("   - Current velocity") 
    print("   - Track geometry (lookahead distance/angle)")
    print("   - Previous speed (for smoothness)")
    print("3. Pure pursuit handles all steering decisions")
    print("4. Rewards encourage: high speed + smoothness + safety")
