"""
Test 1: Quantitative Performance Metrics
Measures lap completion, lap times, collisions, velocity and steering behavior
"""
import sys
import os

# Add parent directory to path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, parent_dir)

import numpy as np
import torch
import pandas as pd
from typing import Dict, List, Tuple
import json
from datetime import datetime

from config_eval import EvaluationConfig
from utils_eval import *
from baseline_wrappers import FollowTheGapWrapper, PurePursuitWrapper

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

# Re-add for state functions
sys.path.insert(0, td3_dir)
sys.path.insert(0, sac_dir)

# Import main modules to get state functions
import importlib.util

# Load TD3 main module
td3_main_spec = importlib.util.spec_from_file_location("td3_main", os.path.join(td3_dir, "main.py"))
td3_main = importlib.util.module_from_spec(td3_main_spec)
td3_main_spec.loader.exec_module(td3_main)
get_state_td3 = td3_main.get_state

# Load SAC main module
sac_main_spec = importlib.util.spec_from_file_location("sac_main", os.path.join(sac_dir, "main.py"))
sac_main = importlib.util.module_from_spec(sac_main_spec)
sac_main_spec.loader.exec_module(sac_main)
get_state_sac = sac_main.get_state


class PerformanceEvaluator:
    """Evaluates quantitative performance metrics for all algorithms"""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Create output directories
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        
    def load_td3_agent(self) -> TD3:
        """Load TD3 agent from checkpoint"""
        # Create dummy env to get dimensions
        env = create_env("BrandsHatch")
        obs, _ = env.reset()
        state_dim = len(get_state_td3(obs))
        action_dim = 2
        env.close()
        
        agent = TD3(state_dim, action_dim, self.config.MAX_STEERING, 
                   training_device=self.device, use_prioritized=False)
        
        checkpoint = torch.load(self.config.TD3_MODEL_PATH, 
                               map_location=self.device, weights_only=False)
        
        try:
            agent.actor.load_state_dict(checkpoint['actor_state_dict'])
            print(f"✅ Loaded TD3 from {self.config.TD3_MODEL_PATH}")
        except RuntimeError as e:
            print(f"⚠️ Warning: Direct loading failed, attempting compatible loading...")
            print(f"   Error: {str(e)[:100]}...")
            # Try loading with strict=False to see what can be loaded
            agent.actor.load_state_dict(checkpoint['actor_state_dict'], strict=False)
            print(f"✅ Loaded TD3 (partial) from {self.config.TD3_MODEL_PATH}")
            print(f"   Some weights may be randomly initialized")
        
        return agent
    
    def load_sac_agent(self) -> SAC:
        """Load SAC agent from checkpoint"""
        # Create dummy env to get dimensions
        env = create_env("BrandsHatch")
        obs, _ = env.reset()
        state_dim = len(get_state_sac(obs))
        action_dim = 2
        env.close()
        
        agent = SAC(state_dim, action_dim, self.config.MAX_STEERING,
                   training_device=self.device, use_prioritized=False)
        
        checkpoint = torch.load(self.config.SAC_MODEL_PATH,
                               map_location=self.device, weights_only=False)
        
        try:
            agent.actor.load_state_dict(checkpoint['actor_state_dict'])
            print(f"✅ Loaded SAC from {self.config.SAC_MODEL_PATH}")
        except RuntimeError as e:
            print(f"⚠️ Warning: Direct loading failed, attempting compatible loading...")
            print(f"   Error: {str(e)[:100]}...")
            # Try loading with strict=False
            agent.actor.load_state_dict(checkpoint['actor_state_dict'], strict=False)
            print(f"✅ Loaded SAC (partial) from {self.config.SAC_MODEL_PATH}")
            print(f"   Some weights may be randomly initialized")
        
        return agent
    
    def evaluate_td3(self, map_name: str, episodes: int) -> Dict:
        """Evaluate TD3 on specified map"""
        print(f"\n🤖 Evaluating TD3 on {map_name}...")
        
        agent = self.load_td3_agent()
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        raceline = load_raceline(map_name)
        
        results = {
            'lap_times': [],
            'steps': [],
            'collisions': [],
            'success': [],
            'speeds': [],
            'steerings': [],
            'trajectories': [],
            'mean_speeds': [],
            'std_speeds': [],
            'mean_steerings': [],
            'std_steerings': [],
            'path_deviations': []
        }
        
        for ep in range(episodes):
            obs = reset_env_centerline_start(env, centerline)
            state = get_state_td3(obs)
            done = False
            steps = 0
            collision = False
            lap_completed = False
            
            trajectory = []
            speeds = []
            steerings = []
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                # Deterministic policy for evaluation
                action = agent.select_action(state, step=1000000, max_steps=1000000)
                action[0] = np.clip(action[0], -self.config.MAX_STEERING, self.config.MAX_STEERING)
                action[1] = np.clip(action[1], 1.0, self.config.MAX_SPEED)
                
                # Store metrics
                speeds.append(action[1])
                steerings.append(action[0])
                
                # Get current position
                if hasattr(obs, '__getitem__'):
                    x = obs['poses_x'][0] if 'poses_x' in obs else 0
                    y = obs['poses_y'][0] if 'poses_y' in obs else 0
                    theta = obs['poses_theta'][0] if 'poses_theta' in obs else 0
                    trajectory.append([x, y, theta])
                
                # Step environment
                action_2d = action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                # Check if lap completed (using F1Tenth's lap tracking)
                if self.config.USE_LAP_COMPLETION and 'lap_counts' in obs:
                    if obs['lap_counts'][0] >= 1:
                        lap_completed = True
                        done = True
                
                if not done:
                    done = terminated or truncated
                    
                state = get_state_td3(obs, last_action=action)
                steps += 1
            
            # Compute metrics (path deviation measured against raceline)
            lap_time = compute_lap_time(steps, self.config.TIMESTEP)
            trajectory = np.array(trajectory)
            
            mean_dev, std_dev, _ = compute_path_deviation(trajectory, raceline) if len(trajectory) > 0 else (0, 0, [])
            
            results['lap_times'].append(lap_time)
            results['steps'].append(steps)
            results['collisions'].append(1 if collision else 0)
            results['success'].append(1 if lap_completed and not collision else 0)
            results['speeds'].extend(speeds)
            results['steerings'].extend(steerings)
            results['trajectories'].append(trajectory)
            results['mean_speeds'].append(np.mean(speeds))
            results['std_speeds'].append(np.std(speeds))
            results['mean_steerings'].append(np.mean(np.abs(steerings)))
            results['std_steerings'].append(np.std(steerings))
            results['path_deviations'].append(mean_dev)
            
            print_progress(ep + 1, episodes, f"TD3 {map_name}")
        
        env.close()
        return results
    
    def evaluate_sac(self, map_name: str, episodes: int) -> Dict:
        """Evaluate SAC on specified map"""
        print(f"\n🤖 Evaluating SAC on {map_name}...")
        
        agent = self.load_sac_agent()
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        raceline = load_raceline(map_name)
        
        results = {
            'lap_times': [],
            'steps': [],
            'collisions': [],
            'success': [],
            'speeds': [],
            'steerings': [],
            'trajectories': [],
            'mean_speeds': [],
            'std_speeds': [],
            'mean_steerings': [],
            'std_steerings': [],
            'path_deviations': []
        }
        
        for ep in range(episodes):
            obs = reset_env_centerline_start(env, centerline)
            state = get_state_sac(obs)
            done = False
            steps = 0
            collision = False
            lap_completed = False
            
            trajectory = []
            speeds = []
            steerings = []
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                # Deterministic policy for evaluation
                action = agent.select_action(state, evaluate=True)
                action[0] = np.clip(action[0], -self.config.MAX_STEERING, self.config.MAX_STEERING)
                action[1] = np.clip(action[1], 1.0, self.config.MAX_SPEED)
                
                # Store metrics
                speeds.append(action[1])
                steerings.append(action[0])
                
                # Get current position
                if hasattr(obs, '__getitem__'):
                    x = obs['poses_x'][0] if 'poses_x' in obs else 0
                    y = obs['poses_y'][0] if 'poses_y' in obs else 0
                    theta = obs['poses_theta'][0] if 'poses_theta' in obs else 0
                    trajectory.append([x, y, theta])
                
                # Step environment
                action_2d = action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                # Check if lap completed (using F1Tenth's lap tracking)
                if self.config.USE_LAP_COMPLETION and 'lap_counts' in obs:
                    if obs['lap_counts'][0] >= 1:
                        lap_completed = True
                        done = True
                
                if not done:
                    done = terminated or truncated
                    
                state = get_state_sac(obs, last_action=action)
                steps += 1
            
            # Compute metrics (path deviation measured against raceline)
            lap_time = compute_lap_time(steps, self.config.TIMESTEP)
            trajectory = np.array(trajectory)
            
            mean_dev, std_dev, _ = compute_path_deviation(trajectory, raceline) if len(trajectory) > 0 else (0, 0, [])
            
            results['lap_times'].append(lap_time)
            results['steps'].append(steps)
            results['collisions'].append(1 if collision else 0)
            results['success'].append(1 if lap_completed and not collision else 0)
            results['speeds'].extend(speeds)
            results['steerings'].extend(steerings)
            results['trajectories'].append(trajectory)
            results['mean_speeds'].append(np.mean(speeds))
            results['std_speeds'].append(np.std(speeds))
            results['mean_steerings'].append(np.mean(np.abs(steerings)))
            results['std_steerings'].append(np.std(steerings))
            results['path_deviations'].append(mean_dev)
            
            print_progress(ep + 1, episodes, f"SAC {map_name}")
        
        env.close()
        return results
    
    def evaluate_ftg(self, map_name: str, episodes: int) -> Dict:
        """Evaluate Follow-the-Gap on specified map"""
        print(f"\n🎯 Evaluating Follow-the-Gap on {map_name}...")
        
        # Create FTG wrapper
        planner = FollowTheGapWrapper(
            max_speed=self.config.FTG_MAX_SPEED,
            min_speed=self.config.FTG_MIN_SPEED,
            bubble_radius=self.config.FTG_BUBBLE_RADIUS
        )
        
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        raceline = load_raceline(map_name)
        
        results = {
            'lap_times': [],
            'steps': [],
            'collisions': [],
            'success': [],
            'speeds': [],
            'steerings': [],
            'trajectories': [],
            'mean_speeds': [],
            'std_speeds': [],
            'mean_steerings': [],
            'std_steerings': [],
            'path_deviations': []
        }
        
        for ep in range(episodes):
            # Start on centerline for fair comparison with RL agents
            obs = reset_env_centerline_start(env, centerline)
            done = False
            steps = 0
            collision = False
            lap_completed = False
            
            trajectory = []
            speeds = []
            steerings = []
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                # Get action from planner
                action = planner.get_action(obs)
                steering, speed = action[0], action[1]
                
                # Store metrics
                speeds.append(speed)
                steerings.append(steering)
                
                # Get current position
                x = obs['poses_x'][0] if 'poses_x' in obs else 0
                y = obs['poses_y'][0] if 'poses_y' in obs else 0
                theta = obs['poses_theta'][0] if 'poses_theta' in obs else 0
                trajectory.append([x, y, theta])
                
                # Step environment
                action_2d = action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                # Check if lap completed (using F1Tenth's lap tracking)
                if self.config.USE_LAP_COMPLETION and 'lap_counts' in obs:
                    if obs['lap_counts'][0] >= 1:
                        lap_completed = True
                        done = True
                
                if not done:
                    done = terminated or truncated
                    
                steps += 1
            
            # Compute metrics (path deviation measured against raceline)
            lap_time = compute_lap_time(steps, self.config.TIMESTEP)
            trajectory = np.array(trajectory)
            
            mean_dev, std_dev, _ = compute_path_deviation(trajectory, raceline) if len(trajectory) > 0 else (0, 0, [])
            
            results['lap_times'].append(lap_time)
            results['steps'].append(steps)
            results['collisions'].append(1 if collision else 0)
            results['success'].append(1 if lap_completed and not collision else 0)
            results['speeds'].extend(speeds)
            results['steerings'].extend(steerings)
            results['trajectories'].append(trajectory)
            results['mean_speeds'].append(np.mean(speeds))
            results['std_speeds'].append(np.std(speeds))
            results['mean_steerings'].append(np.mean(np.abs(steerings)))
            results['std_steerings'].append(np.std(steerings))
            results['path_deviations'].append(mean_dev)
            
            print_progress(ep + 1, episodes, f"FTG {map_name}")
        
        env.close()
        return results
    
    def evaluate_pp(self, map_name: str, episodes: int) -> Dict:
        """Evaluate Pure Pursuit on specified map"""
        print(f"\n🎯 Evaluating Pure Pursuit on {map_name}...")
        
        # Create PP wrapper
        planner = PurePursuitWrapper(
            map_name=map_name,
            wheelbase=self.config.PP_WHEELBASE,
            max_speed=self.config.PP_MAX_SPEED,
            min_speed=self.config.PP_MIN_SPEED,
            lookahead_distance=self.config.PP_LOOKAHEAD_DISTANCE
        )
        
        env = create_env(map_name)
        centerline = load_centerline(map_name)
        raceline = load_raceline(map_name)
        
        results = {
            'lap_times': [],
            'steps': [],
            'collisions': [],
            'success': [],
            'speeds': [],
            'steerings': [],
            'trajectories': [],
            'mean_speeds': [],
            'std_speeds': [],
            'mean_steerings': [],
            'std_steerings': [],
            'path_deviations': []
        }
        
        for ep in range(episodes):
            # Pure Pursuit works best when starting on the centerline it's following
            obs = reset_env_centerline_start(env, centerline)
            done = False
            steps = 0
            collision = False
            lap_completed = False
            
            trajectory = []
            speeds = []
            steerings = []
            
            while not done and steps < self.config.MAX_STEPS_PER_EPISODE:
                # Get action from planner
                action = planner.get_action(obs)
                steering, speed = action[0], action[1]
                
                # Store metrics
                speeds.append(speed)
                steerings.append(steering)
                
                # Get current position
                x = obs['poses_x'][0] if 'poses_x' in obs else 0
                y = obs['poses_y'][0] if 'poses_y' in obs else 0
                theta = obs['poses_theta'][0] if 'poses_theta' in obs else 0
                trajectory.append([x, y, theta])
                
                # Step environment
                action_2d = action.reshape(1, -1)
                obs, reward, terminated, truncated, info = env.step(action_2d)
                
                if terminated:
                    collision = True
                
                # Check if lap completed (using F1Tenth's lap tracking)
                if self.config.USE_LAP_COMPLETION and 'lap_counts' in obs:
                    if obs['lap_counts'][0] >= 1:
                        lap_completed = True
                        done = True
                
                if not done:
                    done = terminated or truncated
                    
                steps += 1
            
            # Compute metrics (path deviation measured against raceline)
            lap_time = compute_lap_time(steps, self.config.TIMESTEP)
            trajectory = np.array(trajectory)
            
            mean_dev, std_dev, _ = compute_path_deviation(trajectory, raceline) if len(trajectory) > 0 else (0, 0, [])
            
            results['lap_times'].append(lap_time)
            results['steps'].append(steps)
            results['collisions'].append(1 if collision else 0)
            results['success'].append(1 if lap_completed and not collision else 0)
            results['speeds'].extend(speeds)
            results['steerings'].extend(steerings)
            results['trajectories'].append(trajectory)
            results['mean_speeds'].append(np.mean(speeds))
            results['std_speeds'].append(np.std(speeds))
            results['mean_steerings'].append(np.mean(np.abs(steerings)))
            results['std_steerings'].append(np.std(steerings))
            results['path_deviations'].append(mean_dev)
            
            print_progress(ep + 1, episodes, f"PP {map_name}")
        
        env.close()
        return results
    
    def run_all_tests(self):
        """Run performance evaluation for all algorithms and maps"""
        print("\n" + "="*80)
        print("TEST 1: QUANTITATIVE PERFORMANCE METRICS")
        print("="*80)
        
        all_results = {
            'TD3': {},
            'SAC': {},
            'FTG': {},
            'PP': {}
        }
        
        for map_name in self.config.ALL_TEST_MAPS:
            print(f"\n{'='*80}")
            print(f"Testing on map: {map_name}")
            print(f"{'='*80}")
            
            # Evaluate all algorithms
            all_results['TD3'][map_name] = self.evaluate_td3(map_name, self.config.EPISODES_PER_MAP)
            all_results['SAC'][map_name] = self.evaluate_sac(map_name, self.config.EPISODES_PER_MAP)
            all_results['FTG'][map_name] = self.evaluate_ftg(map_name, self.config.EPISODES_PER_MAP)
            all_results['PP'][map_name] = self.evaluate_pp(map_name, self.config.EPISODES_PER_MAP)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.config.RESULTS_DIR, f"test1_performance_{timestamp}.json")
        save_results_json(all_results, results_file)
        print(f"\n✅ Results saved to {results_file}")
        
        # Generate summary
        self.generate_summary(all_results, timestamp)
        
        return all_results
    
    def generate_summary(self, results: Dict, timestamp: str):
        """Generate summary statistics and tables"""
        print("\n" + "="*80)
        print("GENERATING SUMMARY")
        print("="*80)
        
        # Create summary table
        summary_file = os.path.join(self.config.TABLES_DIR, f"test1_summary_{timestamp}.csv")
        df = create_results_summary_table(results, summary_file)
        print(f"\n✅ Summary table saved to {summary_file}")
        print("\nPreview:")
        print(df.to_string())


if __name__ == "__main__":
    config = EvaluationConfig()
    evaluator = PerformanceEvaluator(config)
    results = evaluator.run_all_tests()
