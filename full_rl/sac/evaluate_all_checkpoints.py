"""
Evaluate all SAC checkpoints on all maps to find the best model.
Runs 2 laps per map (6 episodes total per checkpoint).
"""

import torch
import numpy as np
import glob
import os
import json
from datetime import datetime
from model import GaussianPolicy
from config import Config
import gymnasium as gym

def create_env_with_map(map_name):
    """Create F1Tenth environment with specified map."""
    map_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}'
    env = gym.make('f110_gym:f110-v0',
                   map=map_path,
                   map_ext='.png',
                   num_agents=1)
    return env

def load_centerline(map_name):
    """Load centerline for the specified map."""
    centerline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}_centerline.csv'
    try:
        centerline = np.loadtxt(centerline_path, delimiter=',')
        return centerline
    except:
        print(f"Warning: Could not load centerline for {map_name}")
        return None

def evaluate_checkpoint(checkpoint_path, maps, episodes_per_map=2):
    """
    Evaluate a single checkpoint on all maps.
    
    Args:
        checkpoint_path: Path to checkpoint file
        maps: List of map names to test
        episodes_per_map: Number of episodes per map (default: 2)
    
    Returns:
        Dictionary with results per map and overall average
    """
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = GaussianPolicy(Config.STATE_DIM, Config.ACTION_DIM, Config.HIDDEN_SIZE, Config.MAX_SPEED).to(device)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(checkpoint['policy_state_dict'])
        policy.eval()
    except Exception as e:
        print(f"Error loading {checkpoint_path}: {e}")
        return None
    
    results = {
        'checkpoint': os.path.basename(checkpoint_path),
        'maps': {},
        'overall': {}
    }
    
    all_rewards = []
    all_laps_completed = []
    all_collisions = []
    
    for map_name in maps:
        print(f"  Testing on {map_name}...")
        env = create_env_with_map(map_name)
        centerline = load_centerline(map_name)
        
        map_rewards = []
        map_laps = []
        map_collisions = []
        
        for episode in range(episodes_per_map):
            obs, info = env.reset()
            done = False
            episode_reward = 0
            steps = 0
            lap_completed = False
            collision = False
            max_steps = 15000  # Safety limit
            
            while not done and steps < max_steps:
                state = np.hstack([
                    obs['poses_x'][0],
                    obs['poses_y'][0], 
                    obs['poses_theta'][0],
                    obs['linear_vels_x'][0],
                    obs['linear_vels_y'][0],
                    obs['ang_vels_z'][0],
                    obs['scans'][0]
                ])
                
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    # Deterministic action (mean of Gaussian)
                    action, _, _ = policy.sample(state_tensor)
                    action = action.cpu().numpy()[0]
                
                obs, reward, done, truncated, info = env.step(np.array([action]))
                episode_reward += reward
                steps += 1
                
                # Check lap completion (2 full laps)
                TARGET_LAPS = 2
                if 'lap_counts' in obs and obs['lap_counts'][0] >= TARGET_LAPS:
                    lap_completed = True
                    done = True
                
                # Check collision
                if obs['collisions'][0] == 1:
                    collision = True
                    done = True
            
            map_rewards.append(episode_reward)
            map_laps.append(1 if lap_completed else 0)
            map_collisions.append(1 if collision else 0)
        
        env.close()
        
        # Store map results
        results['maps'][map_name] = {
            'avg_reward': float(np.mean(map_rewards)),
            'std_reward': float(np.std(map_rewards)),
            'lap_completion_rate': float(np.mean(map_laps)),
            'collision_rate': float(np.mean(map_collisions)),
            'episodes': episodes_per_map
        }
        
        all_rewards.extend(map_rewards)
        all_laps_completed.extend(map_laps)
        all_collisions.extend(map_collisions)
    
    # Overall statistics
    results['overall'] = {
        'avg_reward': float(np.mean(all_rewards)),
        'std_reward': float(np.std(all_rewards)),
        'lap_completion_rate': float(np.mean(all_laps_completed)),
        'collision_rate': float(np.mean(all_collisions)),
        'total_episodes': len(all_rewards)
    }
    
    return results

def main():
    """Main evaluation loop."""
    print("=" * 80)
    print("SAC Checkpoint Evaluation - All Maps")
    print("=" * 80)
    
    # Configuration
    maps = ['Spielberg', 'MoscowRaceway', 'SaoPaulo']
    episodes_per_map = 2  # 2 laps per map
    checkpoint_dir = 'data/models'
    
    # Find all checkpoints
    checkpoint_patterns = [
        'best_checkpoint.pth',
        'best_eval_checkpoint.pth',
        'sac_final.pth',
        'checkpoint_ep_*.pth'
    ]
    
    all_checkpoints = []
    for pattern in checkpoint_patterns:
        found = glob.glob(os.path.join(checkpoint_dir, pattern))
        all_checkpoints.extend(found)
    
    # Sort checkpoints
    all_checkpoints = sorted(set(all_checkpoints))
    
    print(f"\nFound {len(all_checkpoints)} checkpoints to evaluate")
    print(f"Maps: {', '.join(maps)}")
    print(f"Episodes per map: {episodes_per_map}")
    print(f"Total episodes per checkpoint: {len(maps) * episodes_per_map}")
    print()
    
    # Evaluate all checkpoints
    all_results = []
    
    for i, checkpoint_path in enumerate(all_checkpoints, 1):
        print(f"\n[{i}/{len(all_checkpoints)}] Evaluating {os.path.basename(checkpoint_path)}...")
        
        results = evaluate_checkpoint(checkpoint_path, maps, episodes_per_map)
        
        if results is not None:
            all_results.append(results)
            
            # Print summary
            print(f"  Overall avg reward: {results['overall']['avg_reward']:.2f}")
            print(f"  Lap completion: {results['overall']['lap_completion_rate']*100:.1f}%")
            print(f"  Collision rate: {results['overall']['collision_rate']*100:.1f}%")
    
    # Save results
    output_file = f"data/checkpoint_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    
    # Sort by overall average reward
    all_results_sorted = sorted(all_results, key=lambda x: x['overall']['avg_reward'], reverse=True)
    
    print("\nTop 5 Checkpoints (by average reward across all maps):")
    print("-" * 80)
    for i, result in enumerate(all_results_sorted[:5], 1):
        print(f"{i}. {result['checkpoint']}")
        print(f"   Avg Reward: {result['overall']['avg_reward']:.2f} ± {result['overall']['std_reward']:.2f}")
        print(f"   Lap Completion: {result['overall']['lap_completion_rate']*100:.1f}%")
        print(f"   Collision Rate: {result['overall']['collision_rate']*100:.1f}%")
        
        # Show per-map breakdown
        print("   Per-map performance:")
        for map_name, map_data in result['maps'].items():
            print(f"     {map_name}: {map_data['avg_reward']:.2f} (laps: {map_data['lap_completion_rate']*100:.0f}%)")
        print()
    
    print(f"\nDetailed results saved to: {output_file}")
    print(f"\nBest checkpoint: {all_results_sorted[0]['checkpoint']}")
    print(f"Use this for comprehensive evaluation with 50 episodes per map.")

if __name__ == "__main__":
    main()
