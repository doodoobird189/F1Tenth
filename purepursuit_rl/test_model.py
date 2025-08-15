"""
Test script for trained RL Speed Control + Pure Pursuit Steering
Loads saved model and evaluates performance
"""
import time
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from numba import njit

# Import your RL components
from td3 import TD3
from config import Config

# Import the pure pursuit functions from main.py
from main import (
    nearest_point_on_trajectory, 
    first_point_on_trajectory_intersecting_circle,
    get_actuation
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class RLSpeedTester:
    """
    Test class for evaluating trained RL speed control model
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
        
        # Initialize TD3 agent (will load weights later)
        self.agent = TD3(state_dim, self.action_dim, self.max_action)
        
    def load_centerline(self, centerline_path):
        """Load centerline waypoints from CSV"""
        data = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
        self.waypoints = data[:, 0:2]  # Extract only x, y columns
        print(f"✓ Loaded {len(self.waypoints)} centerline waypoints")
        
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
    
    def get_state(self, obs, lookahead_point, previous_speed=0.0):
        """Create state vector for RL agent"""
        pose_x = obs['poses_x'][0]
        pose_y = obs['poses_y'][0] 
        pose_theta = obs['poses_theta'][0]
        
        # Linear velocities
        linear_vel_x = obs['linear_vels_x'][0]
        linear_vel_y = obs['linear_vels_y'][0]
        
        # Angular velocity  
        angular_vel_z = obs['ang_vels_z'][0]
        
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
    
    def load_model(self, model_path):
        """Load trained model weights"""
        try:
            self.agent.actor.load_state_dict(torch.load(f"{model_path}_actor.pth", map_location=device))
            self.agent.critic.load_state_dict(torch.load(f"{model_path}_critic.pth", map_location=device))
            print(f"✓ Model loaded from {model_path}")
            
            # Set to evaluation mode
            self.agent.actor.eval()
            self.agent.critic.eval()
            return True
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            return False
    
    def plan(self, obs, lookahead_distance, previous_speed=0.0):
        """Plan steering (pure pursuit) and speed (RL)"""
        pose_x = obs['poses_x'][0]
        pose_y = obs['poses_y'][0] 
        pose_theta = obs['poses_theta'][0]
        
        position = np.array([pose_x, pose_y])
        lookahead_point = self._get_current_waypoint(lookahead_distance, position)
        
        if lookahead_point is None:
            return 2.0, 0.0, None  # Emergency fallback
        
        # Get steering from pure pursuit
        _, steering_angle = get_actuation(
            pose_theta, lookahead_point, position, lookahead_distance, 
            self.wheelbase, default_speed=5.0)
        
        # Get speed from trained RL agent
        state = self.get_state(obs, lookahead_point, previous_speed)
        
        with torch.no_grad():
            speed = self.agent.select_action(state)[0]
        
        return speed, steering_angle, state

def test_model(model_path, num_episodes=5, render=True, max_steps=5000):
    """
    Test the trained model for multiple episodes
    
    Args:
        model_path (str): Path to saved model (without .pth extension)
        num_episodes (int): Number of test episodes to run
        render (bool): Whether to show visualization
        max_steps (int): Maximum steps per episode
    """
    # Configuration
    centerline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_centerline.csv"
    raceline_csv = "f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_raceline.csv"
    wheelbase = 0.33
    lookahead_distance = 1.0
    state_dim = 10
    max_speed = 8.0
    
    print("🧪 Testing Trained RL Speed Control Model")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Episodes: {num_episodes}")
    print(f"Max Steps: {max_steps}")
    print(f"Render: {render}")
    print("=" * 60)
    
    # Create tester
    tester = RLSpeedTester(centerline_csv, wheelbase, state_dim, max_speed)
    
    # Load trained model
    if not tester.load_model(model_path):
        print("❌ Failed to load model. Exiting...")
        return
    
    # Load starting pose
    column_names = ['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2']
    df = pd.read_csv(raceline_csv, delimiter=';', comment='#', names=column_names)
    starting_data = df.iloc[0]
    start_x = starting_data['x_m']
    start_y = starting_data['y_m'] 
    start_theta = starting_data['psi_rad']
    
    # Create environment
    try:
        if render:
            env = gym.make('f110_gym:f110-v0',
                           map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                           map_ext='.png',
                           num_agents=1,
                           timestep=0.01)
        else:
            env = gym.make('f110_gym:f110-v0',
                           map='f1tenth_gym/gym/f110_gym/envs/maps/Sepang/Sepang_map',
                           map_ext='.png',
                           num_agents=1,
                           timestep=0.01,
                           render_mode=None)
    except Exception as e:
        print(f"❌ Error creating environment: {e}")
        return
    
    # Statistics tracking
    episode_stats = []
    
    # Test episodes
    for episode in range(num_episodes):
        print(f"\n🏁 Episode {episode + 1}/{num_episodes}")
        print("-" * 40)
        
        obs, info = env.reset(options={'poses': np.array([[start_x, start_y, start_theta]])})
        
        episode_reward = 0
        episode_steps = 0
        previous_speed = 0.0
        done = False
        start_time = time.time()
        
        # Track statistics
        speeds = []
        positions = []
        collisions = 0
        
        while not done and episode_steps < max_steps:
            # Get action from trained model
            speed, steer, state = tester.plan(obs, lookahead_distance, previous_speed)
            
            if state is None:
                print("⚠️ Emergency fallback triggered")
                break
            
            # Execute action
            step_action = np.array([[steer, speed]])
            next_obs, step_reward, done, truncated, info = env.step(step_action)
            
            # Track statistics
            speeds.append(speed)
            positions.append([obs['poses_x'][0], obs['poses_y'][0]])
            if obs['collisions'][0]:
                collisions += 1
            
            # Update for next step
            previous_speed = speed
            obs = next_obs
            episode_steps += 1
            
            # Render if requested
            if render:
                try:
                    env.render()
                except:
                    pass  # Continue if rendering fails
            
            # Print progress
            if episode_steps % 1000 == 0:
                current_speed = np.sqrt(obs['linear_vels_x'][0]**2 + obs['linear_vels_y'][0]**2)
                print(f"  Step {episode_steps}: Speed={speed:.2f} m/s, Current={current_speed:.2f} m/s, Position=({obs['poses_x'][0]:.1f}, {obs['poses_y'][0]:.1f})")
        
        episode_time = time.time() - start_time
        
        # Calculate episode statistics
        avg_speed = np.mean(speeds) if speeds else 0.0
        max_speed_reached = np.max(speeds) if speeds else 0.0
        min_speed = np.min(speeds) if speeds else 0.0
        speed_std = np.std(speeds) if speeds else 0.0
        distance_traveled = calculate_distance(positions) if len(positions) > 1 else 0.0
        
        # Episode completion reason
        if done:
            if obs['collisions'][0]:
                completion_reason = "🔴 COLLISION"
            else:
                completion_reason = "🏁 LAP COMPLETE"
        elif episode_steps >= max_steps:
            completion_reason = "⏰ TIMEOUT"
        else:
            completion_reason = "⚠️ EMERGENCY STOP"
        
        # Store episode stats
        episode_stat = {
            'episode': episode + 1,
            'steps': episode_steps,
            'time': episode_time,
            'avg_speed': avg_speed,
            'max_speed': max_speed_reached,
            'min_speed': min_speed,
            'speed_std': speed_std,
            'distance': distance_traveled,
            'collisions': collisions,
            'completion': completion_reason
        }
        episode_stats.append(episode_stat)
        
        # Print episode summary
        print(f"📊 Results:")
        print(f"   Steps: {episode_steps}")
        print(f"   Time: {episode_time:.1f}s") 
        print(f"   Avg Speed: {avg_speed:.2f} m/s")
        print(f"   Max Speed: {max_speed_reached:.2f} m/s")
        print(f"   Speed Std: {speed_std:.2f}")
        print(f"   Distance: {distance_traveled:.1f}m")
        print(f"   Collisions: {collisions}")
        print(f"   Result: {completion_reason}")
    
    env.close()
    
    # Overall statistics
    print("\n" + "=" * 60)
    print("📈 OVERALL TEST RESULTS")
    print("=" * 60)
    
    avg_episode_steps = np.mean([stat['steps'] for stat in episode_stats])
    avg_episode_time = np.mean([stat['time'] for stat in episode_stats])
    avg_speed_overall = np.mean([stat['avg_speed'] for stat in episode_stats])
    max_speed_overall = np.max([stat['max_speed'] for stat in episode_stats])
    total_collisions = sum([stat['collisions'] for stat in episode_stats])
    successful_episodes = sum([1 for stat in episode_stats if 'COMPLETE' in stat['completion']])
    
    print(f"Episodes Completed: {num_episodes}")
    print(f"Successful Laps: {successful_episodes}/{num_episodes} ({successful_episodes/num_episodes*100:.1f}%)")
    print(f"Average Steps: {avg_episode_steps:.0f}")
    print(f"Average Time: {avg_episode_time:.1f}s")
    print(f"Average Speed: {avg_speed_overall:.2f} m/s")
    print(f"Peak Speed: {max_speed_overall:.2f} m/s")
    print(f"Total Collisions: {total_collisions}")
    
    # Performance rating
    if successful_episodes == num_episodes and total_collisions == 0:
        rating = "🏆 EXCELLENT"
    elif successful_episodes >= num_episodes * 0.8:
        rating = "🥈 GOOD"
    elif successful_episodes >= num_episodes * 0.5:
        rating = "🥉 FAIR"
    else:
        rating = "❌ NEEDS IMPROVEMENT"
    
    print(f"Performance Rating: {rating}")
    print("=" * 60)
    
    return episode_stats

def calculate_distance(positions):
    """Calculate total distance traveled"""
    if len(positions) < 2:
        return 0.0
    
    total_distance = 0.0
    for i in range(1, len(positions)):
        dx = positions[i][0] - positions[i-1][0]
        dy = positions[i][1] - positions[i-1][1]
        total_distance += np.sqrt(dx*dx + dy*dy)
    
    return total_distance

def compare_models(model_paths, num_episodes=3):
    """Compare multiple trained models"""
    print("🔄 COMPARING MULTIPLE MODELS")
    print("=" * 60)
    
    results = {}
    
    for model_path in model_paths:
        print(f"\n🧪 Testing {model_path}...")
        stats = test_model(model_path, num_episodes, render=False, max_steps=3000)
        
        if stats:
            # Calculate summary metrics
            avg_speed = np.mean([stat['avg_speed'] for stat in stats])
            success_rate = sum([1 for stat in stats if 'COMPLETE' in stat['completion']]) / len(stats)
            total_collisions = sum([stat['collisions'] for stat in stats])
            
            results[model_path] = {
                'avg_speed': avg_speed,
                'success_rate': success_rate,
                'collisions': total_collisions,
                'episodes': len(stats)
            }
    
    # Print comparison
    print("\n📊 MODEL COMPARISON")
    print("-" * 60)
    print(f"{'Model':<30} {'Avg Speed':<12} {'Success %':<12} {'Collisions':<12}")
    print("-" * 60)
    
    for model, metrics in results.items():
        model_name = model.split('/')[-1]  # Get filename only
        print(f"{model_name:<30} {metrics['avg_speed']:<12.2f} {metrics['success_rate']*100:<12.1f} {metrics['collisions']:<12}")
    
    return results

def main():
    """Main testing function"""
    print("🚗 RL Speed Control Model Tester")
    print("=" * 60)
    
    # Available models
    available_models = [
        "./models/td3_speed_control_episode_50",
        "./models/td3_speed_control_episode_100", 
        "./models/td3_speed_control_final"
    ]
    
    print("Available models:")
    for i, model in enumerate(available_models):
        print(f"{i+1}. {model}")
    
    print(f"\n🎯 Testing latest model...")
    
    # Test the final model
    final_model = "./models/td3_speed_control_final"
    stats = test_model(final_model, num_episodes=3, render=False, max_steps=5000)
    
    # Option to compare all models
    print(f"\n🔄 Comparing all available models...")
    compare_models(available_models, num_episodes=2)

if __name__ == '__main__':
    main()
