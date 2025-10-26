"""
Test 2: Robustness and Generalization Tests
Tests with sensor noise, actuator noise, and different starting positions
"""
import sys
import os

# Add parent directory to path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, parent_dir)

import numpy as np
import torch
import pandas as pd
from typing import Dict, List
import json
from datetime import datetime

from config_eval import EvaluationConfig
from utils_eval import *

# Import RL agents - Isolate each module to avoid model.py and config.py conflicts
# Strategy: Use importlib and clean sys.modules after each import
import importlib.util

td3_dir = os.path.join(parent_dir, 'td3')
sac_dir = os.path.join(parent_dir, 'sac')

# Import TD3 with isolated namespace
sys.path.insert(0, td3_dir)
td3_spec = importlib.util.spec_from_file_location("td3_pkg.td3", os.path.join(td3_dir, "td3.py"))
td3_module = importlib.util.module_from_spec(td3_spec)
td3_spec.loader.exec_module(td3_module)
TD3 = td3_module.TD3
sys.path.remove(td3_dir)

# Clean up sys.modules to avoid conflicts with SAC's imports
# Keep track of what was added by TD3
modules_to_clean = ['config', 'model', 'buffer', 'prioritized_buffer']
for mod in modules_to_clean:
    if mod in sys.modules and hasattr(sys.modules[mod], '__file__') and td3_dir in sys.modules[mod].__file__:
        del sys.modules[mod]

# Import SAC with isolated namespace
sys.path.insert(0, sac_dir)
sac_spec = importlib.util.spec_from_file_location("sac_pkg.sac", os.path.join(sac_dir, "sac.py"))
sac_module = importlib.util.module_from_spec(sac_spec)
sac_spec.loader.exec_module(sac_module)
SAC = sac_module.SAC
sys.path.remove(sac_dir)

# Import state functions
import importlib.util

td3_main_spec = importlib.util.spec_from_file_location("td3_main", os.path.join(td3_dir, "main.py"))
td3_main = importlib.util.module_from_spec(td3_main_spec)
td3_main_spec.loader.exec_module(td3_main)
get_state_td3 = td3_main.get_state

sac_main_spec = importlib.util.spec_from_file_location("sac_main", os.path.join(sac_dir, "main.py"))
sac_main = importlib.util.module_from_spec(sac_main_spec)
sac_main_spec.loader.exec_module(sac_main)
get_state_sac = sac_main.get_state


class RobustnessEvaluator:
    """Evaluates robustness to noise and disturbances"""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        
    def load_agents(self):
        """Load TD3 and SAC agents"""
        # TD3
        env = create_env("BrandsHatch")
        obs, _ = env.reset()
        state_dim_td3 = len(get_state_td3(obs))
        action_dim = 2
        env.close()
        
        td3_agent = TD3(state_dim_td3, action_dim, self.config.MAX_STEERING,
                       training_device=self.device, use_prioritized=False)
        
        try:
            checkpoint = torch.load(self.config.TD3_MODEL_PATH,
                                   map_location=self.device, weights_only=False)
            td3_agent.actor.load_state_dict(checkpoint['actor_state_dict'])
            print(f"✅ Loaded TD3 from {self.config.TD3_MODEL_PATH}")
        except RuntimeError as e:
            print(f"⚠️ Warning: TD3 loading failed, attempting compatible loading...")
            print(f"   Error: {str(e)[:100]}...")
            td3_agent.actor.load_state_dict(checkpoint['actor_state_dict'], strict=False)
            print(f"✅ Loaded TD3 (partial) - some weights may be randomly initialized")
        except Exception as e:
            print(f"❌ Error loading TD3: {e}")
            raise
        
        # SAC
        env = create_env("BrandsHatch")
        obs, _ = env.reset()
        state_dim_sac = len(get_state_sac(obs))
        env.close()
        
        sac_agent = SAC(state_dim_sac, action_dim, self.config.MAX_STEERING,
                       training_device=self.device, use_prioritized=False)
        
        try:
            checkpoint = torch.load(self.config.SAC_MODEL_PATH,
                                   map_location=self.device, weights_only=False)
            sac_agent.actor.load_state_dict(checkpoint['actor_state_dict'])
            print(f"✅ Loaded SAC from {self.config.SAC_MODEL_PATH}")
        except RuntimeError as e:
            print(f"⚠️ Warning: SAC loading failed, attempting compatible loading...")
            print(f"   Error: {str(e)[:100]}...")
            sac_agent.actor.load_state_dict(checkpoint['actor_state_dict'], strict=False)
            print(f"✅ Loaded SAC (partial) - some weights may be randomly initialized")
        except Exception as e:
            print(f"❌ Error loading SAC: {e}")
            raise
        
        print("✅ Successfully loaded both TD3 and SAC agents")
        return td3_agent, sac_agent
    
    def test_lidar_noise(self, map_name: str = "BrandsHatch", episodes: int = 5):
        """Test robustness to LiDAR noise"""
        print(f"\n{'='*80}")
        print(f"TEST 2A: LIDAR NOISE ROBUSTNESS ({map_name})")
        print(f"{'='*80}")
        
        td3_agent, sac_agent = self.load_agents()
        
        results = {
            'TD3': {level: {'success_rate': [], 'collisions': [], 'lap_times': []} 
                   for level in self.config.LIDAR_NOISE_LEVELS},
            'SAC': {level: {'success_rate': [], 'collisions': [], 'lap_times': []} 
                   for level in self.config.LIDAR_NOISE_LEVELS}
        }
        
        for noise_level in self.config.LIDAR_NOISE_LEVELS:
            print(f"\n🔊 Testing with LiDAR noise level: {noise_level*100:.1f}%")
            
            # Test TD3
            td3_results = self._evaluate_with_lidar_noise(
                td3_agent, 'TD3', map_name, noise_level, episodes
            )
            results['TD3'][noise_level] = td3_results
            
            # Test SAC
            sac_results = self._evaluate_with_lidar_noise(
                sac_agent, 'SAC', map_name, noise_level, episodes
            )
            results['SAC'][noise_level] = sac_results
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.config.RESULTS_DIR, f"test2a_lidar_noise_{timestamp}.json")
        save_results_json(results, results_file)
        print(f"\n✅ LiDAR noise test results saved to {results_file}")
        
        return results
    
    def _evaluate_with_lidar_noise(self, agent, agent_type: str, map_name: str, 
                                   noise_level: float, episodes: int) -> Dict:
        """Helper to evaluate agent with LiDAR noise"""
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        
        get_state_fn = get_state_td3 if agent_type == 'TD3' else get_state_sac
        
        successes = []
        collisions = []
        lap_times = []
        
        for ep in range(episodes):
            obs = reset_env_centerline_start(env, centerline)
            state = get_state_fn(obs)
            done = False
            steps = 0
            collision = False
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                # Add noise to LiDAR scan in observation
                if 'scans' in obs:
                    noisy_scan = add_lidar_noise(obs['scans'][0], noise_level)
                    obs['scans'] = np.array([noisy_scan])
                
                # Get action
                if agent_type == 'TD3':
                    action = agent.select_action(state, step=1000000, max_steps=1000000)
                else:
                    action = agent.select_action(state, evaluate=True)
                
                action[0] = np.clip(action[0], -self.config.MAX_STEERING, self.config.MAX_STEERING)
                action[1] = np.clip(action[1], 1.0, self.config.MAX_SPEED)
                
                action_2d = action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                done = terminated or truncated
                state = get_state_fn(obs, last_action=action)
                steps += 1
            
            successes.append(0 if collision else 1)
            collisions.append(1 if collision else 0)
            lap_times.append(compute_lap_time(steps, self.config.TIMESTEP))
            
            print_progress(ep + 1, episodes, f"{agent_type} Noise={noise_level:.2f}")
        
        env.close()
        
        return {
            'success_rate': np.mean(successes),
            'collisions': np.mean(collisions),
            'lap_times': np.mean(lap_times),
            'lap_times_std': np.std(lap_times)
        }
    
    def test_actuator_noise(self, map_name: str = "BrandsHatch", episodes: int = 5):
        """Test robustness to actuator noise"""
        print(f"\n{'='*80}")
        print(f"TEST 2B: ACTUATOR NOISE ROBUSTNESS ({map_name})")
        print(f"{'='*80}")
        
        td3_agent, sac_agent = self.load_agents()
        
        results = {
            'TD3': {},
            'SAC': {}
        }
        
        for steering_noise in self.config.STEERING_NOISE_LEVELS:
            for speed_noise in [0.0]:  # Test steering noise only first
                noise_key = f"steer_{steering_noise:.2f}_speed_{speed_noise:.2f}"
                print(f"\n🔊 Testing with Steering noise: {steering_noise:.2f}, Speed noise: {speed_noise:.2f}")
                
                # Test TD3
                td3_results = self._evaluate_with_actuator_noise(
                    td3_agent, 'TD3', map_name, steering_noise, speed_noise, episodes
                )
                results['TD3'][noise_key] = td3_results
                
                # Test SAC
                sac_results = self._evaluate_with_actuator_noise(
                    sac_agent, 'SAC', map_name, steering_noise, speed_noise, episodes
                )
                results['SAC'][noise_key] = sac_results
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.config.RESULTS_DIR, f"test2b_actuator_noise_{timestamp}.json")
        save_results_json(results, results_file)
        print(f"\n✅ Actuator noise test results saved to {results_file}")
        
        return results
    
    def _evaluate_with_actuator_noise(self, agent, agent_type: str, map_name: str,
                                      steering_noise: float, speed_noise: float,
                                      episodes: int) -> Dict:
        """Helper to evaluate agent with actuator noise"""
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        
        get_state_fn = get_state_td3 if agent_type == 'TD3' else get_state_sac
        
        successes = []
        collisions = []
        lap_times = []
        
        for ep in range(episodes):
            obs = reset_env_centerline_start(env, centerline)
            state = get_state_fn(obs)
            done = False
            steps = 0
            collision = False
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                # Get action
                if agent_type == 'TD3':
                    action = agent.select_action(state, step=1000000, max_steps=1000000)
                else:
                    action = agent.select_action(state, evaluate=True)
                
                # Add actuator noise
                noisy_action = add_action_noise(action, steering_noise, speed_noise)
                noisy_action[0] = np.clip(noisy_action[0], -self.config.MAX_STEERING, self.config.MAX_STEERING)
                noisy_action[1] = np.clip(noisy_action[1], 1.0, self.config.MAX_SPEED)
                
                action_2d = noisy_action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                done = terminated or truncated
                state = get_state_fn(obs, last_action=noisy_action)
                steps += 1
            
            successes.append(0 if collision else 1)
            collisions.append(1 if collision else 0)
            lap_times.append(compute_lap_time(steps, self.config.TIMESTEP))
            
            print_progress(ep + 1, episodes, f"{agent_type} Steer={steering_noise:.2f}")
        
        env.close()
        
        return {
            'success_rate': np.mean(successes),
            'collisions': np.mean(collisions),
            'lap_times': np.mean(lap_times),
            'lap_times_std': np.std(lap_times)
        }
    
    def test_starting_position_variation(self, map_name: str = "BrandsHatch", episodes: int = 10):
        """Test with different starting positions"""
        print(f"\n{'='*80}")
        print(f"TEST 2C: STARTING POSITION VARIATION ({map_name})")
        print(f"{'='*80}")
        
        td3_agent, sac_agent = self.load_agents()
        
        results = {
            'TD3': {'success_rate': [], 'collisions': [], 'lap_times': []},
            'SAC': {'success_rate': [], 'collisions': [], 'lap_times': []}
        }
        
        # TD3
        print("\n🤖 Testing TD3 with random starting positions...")
        td3_results = self._evaluate_with_random_starts(td3_agent, 'TD3', map_name, episodes)
        results['TD3'] = td3_results
        
        # SAC
        print("\n🤖 Testing SAC with random starting positions...")
        sac_results = self._evaluate_with_random_starts(sac_agent, 'SAC', map_name, episodes)
        results['SAC'] = sac_results
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.config.RESULTS_DIR, f"test2c_start_variation_{timestamp}.json")
        save_results_json(results, results_file)
        print(f"\n✅ Starting position variation results saved to {results_file}")
        
        return results
    
    def _evaluate_with_random_starts(self, agent, agent_type: str, map_name: str, episodes: int) -> Dict:
        """Helper to evaluate with random starting positions"""
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        
        get_state_fn = get_state_td3 if agent_type == 'TD3' else get_state_sac
        
        successes = []
        collisions = []
        lap_times = []
        
        for ep in range(episodes):
            # Random starting position with some noise
            obs = reset_env_random_centerline(env, centerline, position_noise=0.3, yaw_noise=0.1)
            state = get_state_fn(obs)
            done = False
            steps = 0
            collision = False
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                if agent_type == 'TD3':
                    action = agent.select_action(state, step=1000000, max_steps=1000000)
                else:
                    action = agent.select_action(state, evaluate=True)
                
                action[0] = np.clip(action[0], -self.config.MAX_STEERING, self.config.MAX_STEERING)
                action[1] = np.clip(action[1], 1.0, self.config.MAX_SPEED)
                
                action_2d = action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                done = terminated or truncated
                state = get_state_fn(obs, last_action=action)
                steps += 1
            
            successes.append(0 if collision else 1)
            collisions.append(1 if collision else 0)
            lap_times.append(compute_lap_time(steps, self.config.TIMESTEP))
            
            print_progress(ep + 1, episodes, f"{agent_type} Random Start")
        
        env.close()
        
        return {
            'success_rate': np.mean(successes),
            'collisions': np.mean(collisions),
            'lap_times': np.mean(lap_times),
            'lap_times_std': np.std(lap_times)
        }
    
    def run_all_tests(self):
        """Run all robustness tests"""
        print("\n" + "="*80)
        print("TEST 2: ROBUSTNESS AND GENERALIZATION TESTS")
        print("="*80)
        
        # Run all tests on BrandsHatch map (primary curriculum map)
        map_name = "BrandsHatch"
        
        lidar_results = self.test_lidar_noise(map_name, episodes=5)
        actuator_results = self.test_actuator_noise(map_name, episodes=5)
        start_results = self.test_starting_position_variation(map_name, episodes=10)
        
        return {
            'lidar_noise': lidar_results,
            'actuator_noise': actuator_results,
            'start_variation': start_results
        }


if __name__ == "__main__":
    config = EvaluationConfig()
    evaluator = RobustnessEvaluator(config)
    results = evaluator.run_all_tests()
