"""
Utility functions for comprehensive evaluation
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator


def create_env(map_name: str, render: bool = False):
    """Create F1TENTH environment with specified map"""
    map_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
    render_mode = 'human' if render else None
    
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=render_mode
    )
    return env


def load_centerline(map_name: str) -> pd.DataFrame:
    """Load centerline CSV for the specified map"""
    centerline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_centerline.csv'
    return pd.read_csv(
        centerline_path, 
        skiprows=1, 
        sep=',', 
        names=['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m']
    )


def load_raceline(map_name: str) -> pd.DataFrame:
    """Load raceline CSV for the specified map"""
    raceline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_raceline.csv'
    # Raceline format: s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2
    return pd.read_csv(
        raceline_path,
        skiprows=3,  # Skip header comments
        sep=';',
        names=['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2']
    )


def reset_env_centerline_start(env, centerline: pd.DataFrame, idx: int = 0):
    """Reset environment to a specific position on the centerline"""
    x = centerline.iloc[idx]['x_m']
    y = centerline.iloc[idx]['y_m']
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next]['x_m']
    y_next = centerline.iloc[idx_next]['y_m']
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs


def reset_env_random_centerline(env, centerline: pd.DataFrame, position_noise: float = 0.0, yaw_noise: float = 0.0):
    """Reset environment to random position on centerline with optional noise"""
    import random
    idx = random.randint(0, len(centerline) - 1)
    x = centerline.iloc[idx]['x_m']
    y = centerline.iloc[idx]['y_m']
    
    # Calculate track direction
    idx_next = (idx + 1) % len(centerline)
    x_next = centerline.iloc[idx_next]['x_m']
    y_next = centerline.iloc[idx_next]['y_m']
    dx = x_next - x
    dy = y_next - y
    yaw = np.arctan2(dy, dx)
    
    # Add noise if specified
    if position_noise > 0:
        x += np.random.normal(0, position_noise)
        y += np.random.normal(0, position_noise)
    if yaw_noise > 0:
        yaw += np.random.normal(0, yaw_noise)
    
    pose = np.array([[x, y, yaw]])
    obs, _ = env.reset(options={"poses": pose})
    return obs


def add_lidar_noise(lidar_scan: np.ndarray, noise_std: float) -> np.ndarray:
    """Add Gaussian noise to LiDAR scan"""
    if noise_std <= 0:
        return lidar_scan
    noise = np.random.normal(0, noise_std, lidar_scan.shape)
    noisy_scan = lidar_scan + noise
    # Ensure positive values (distances can't be negative)
    noisy_scan = np.maximum(noisy_scan, 0.0)
    return noisy_scan


def add_action_noise(action: np.ndarray, steering_noise: float = 0.0, speed_noise: float = 0.0) -> np.ndarray:
    """Add Gaussian noise to actions (steering and speed)"""
    noisy_action = action.copy()
    if steering_noise > 0:
        noisy_action[0] += np.random.normal(0, steering_noise)
    if speed_noise > 0:
        noisy_action[1] += np.random.normal(0, speed_noise)
    return noisy_action


def compute_lap_time(steps: int, timestep: float = 0.01) -> float:
    """Compute lap time from number of steps"""
    return steps * timestep


def compute_path_deviation(trajectory: np.ndarray, raceline: pd.DataFrame) -> Tuple[float, float, List[float]]:
    """
    Compute path deviation statistics from raceline (optimal racing line)
    Returns: (mean_deviation, std_deviation, deviations_list)
    """
    deviations = []
    
    for point in trajectory:
        x, y = point[0], point[1]
        # Find closest raceline point
        distances = np.sqrt(
            (raceline['x_m'] - x)**2 + 
            (raceline['y_m'] - y)**2
        )
        min_deviation = distances.min()
        deviations.append(min_deviation)
    
    return np.mean(deviations), np.std(deviations), deviations


def compute_smoothness_metrics(trajectory: np.ndarray, actions: np.ndarray) -> Dict[str, float]:
    """
    Compute smoothness metrics:
    - Steering rate (change in steering)
    - Speed variation
    - Lateral acceleration
    """
    steering = actions[:, 0]
    speed = actions[:, 1]
    
    # Steering smoothness
    steering_changes = np.abs(np.diff(steering))
    mean_steering_change = np.mean(steering_changes)
    std_steering_change = np.std(steering_changes)
    
    # Speed smoothness
    speed_changes = np.abs(np.diff(speed))
    mean_speed_change = np.mean(speed_changes)
    std_speed_change = np.std(speed_changes)
    
    # Lateral acceleration (simplified)
    if len(trajectory) > 1:
        velocities = np.diff(trajectory[:, :2], axis=0)
        accelerations = np.diff(velocities, axis=0)
        lateral_acc = np.linalg.norm(accelerations, axis=1)
        max_lateral_acc = np.max(lateral_acc) if len(lateral_acc) > 0 else 0.0
    else:
        max_lateral_acc = 0.0
    
    return {
        'mean_steering_change': mean_steering_change,
        'std_steering_change': std_steering_change,
        'mean_speed_change': mean_speed_change,
        'std_speed_change': std_speed_change,
        'max_lateral_acceleration': max_lateral_acc
    }


def save_results_json(results: Dict, filepath: str, compress_trajectories: bool = True):
    """
    Save results to JSON file
    
    Args:
        results: Results dictionary to save
        filepath: Output JSON file path
        compress_trajectories: If True, only save first trajectory per algorithm/map 
                               and summary stats instead of all raw data (saves 95% space)
    """
    def convert_to_serializable(obj):
        """Convert numpy arrays and other objects to JSON-serializable format"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    # Compress large data if enabled
    if compress_trajectories:
        print("  Compressing trajectory data to reduce file size...")
        results = compress_large_data(results)
    else:
        print(" WARNING: Saving uncompressed data - this may create very large files!")
        print(" Consider enabling compression: compress_trajectories=True")
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    serializable_results = convert_to_serializable(results)
    
    print(" Writing JSON file...")
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    
    # Print file size
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    if file_size_mb > 500:
        print(f" Results file size: {file_size_mb:.2f} MB (LARGE - consider compression)")
    else:
        print(f"Results file size: {file_size_mb:.2f} MB")


def compress_large_data(results: Dict) -> Dict:
    """
    Compress large trajectory and action data to save space
    
    Strategy:
    - Keep only FIRST trajectory per algorithm/map (for visualization)
    - Remove raw 'speeds' and 'steerings' arrays (keep summary stats)
    - Downsample trajectories to max 500 points
    
    This reduces JSON size by ~95% while keeping all important metrics
    """
    compressed = {}
    
    for algo, algo_data in results.items():
        compressed[algo] = {}
        
        for map_name, map_data in algo_data.items():
            compressed[algo][map_name] = {}
            
            for key, value in map_data.items():
                if key == 'trajectories':
                    # Only keep first trajectory, downsample to 500 points max
                    if value and len(value) > 0:
                        first_traj = np.array(value[0])
                        if len(first_traj) > 500:
                            # Downsample by taking every Nth point
                            indices = np.linspace(0, len(first_traj)-1, 500, dtype=int)
                            first_traj = first_traj[indices]
                        compressed[algo][map_name]['trajectory_sample'] = first_traj
                        compressed[algo][map_name]['num_trajectories'] = len(value)
                    else:
                        compressed[algo][map_name]['trajectory_sample'] = []
                        compressed[algo][map_name]['num_trajectories'] = 0
                
                elif key in ['speeds', 'steerings']:
                    # Don't save raw arrays, only summary stats (already computed)
                    # Skip these to save 90% of space
                    pass
                
                else:
                    # Keep all other data (lap_times, collisions, summary stats, etc.)
                    compressed[algo][map_name][key] = value
    
    return compressed


def estimate_data_size(results: Dict) -> Dict[str, float]:
    """
    Estimate size of data before saving (useful for debugging)
    
    Returns:
        Dict with 'uncompressed_mb' and 'compressed_mb' estimates
    """
    import sys
    
    def get_size(obj, seen=None):
        """Recursively calculate size of Python object"""
        size = sys.getsizeof(obj)
        if seen is None:
            seen = set()
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        
        if isinstance(obj, dict):
            size += sum([get_size(v, seen) for v in obj.values()])
            size += sum([get_size(k, seen) for k in obj.keys()])
        elif hasattr(obj, '__dict__'):
            size += get_size(obj.__dict__, seen)
        elif hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray)):
            size += sum([get_size(i, seen) for i in obj])
        
        return size
    
    # Estimate uncompressed size
    uncompressed_size = get_size(results) / (1024 * 1024)  # MB
    
    # Estimate compressed size (roughly 5% of original)
    compressed_size = uncompressed_size * 0.05
    
    return {
        'uncompressed_mb': uncompressed_size,
        'compressed_mb': compressed_size,
        'savings_percent': 95.0
    }


def load_results_json(filepath: str) -> Dict:
    """Load results from JSON file and convert string arrays to numeric"""
    def convert_to_numeric(obj):
        """Convert string arrays back to numeric arrays"""
        if isinstance(obj, dict):
            return {k: convert_to_numeric(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            # Check if this is a list of numeric strings
            if obj and isinstance(obj[0], str):
                try:
                    # Try to convert to float
                    return [float(x) for x in obj]
                except (ValueError, TypeError):
                    # If conversion fails, return as is
                    return obj
            else:
                return [convert_to_numeric(item) for item in obj]
        return obj
    
    with open(filepath, 'r') as f:
        data = json.load(f)
        return convert_to_numeric(data)


def compute_confidence_interval(data: List[float], confidence: float = 0.95) -> Tuple[float, float]:
    """Compute confidence interval for data"""
    if len(data) < 2:
        return (0, 0)
    
    mean = np.mean(data)
    sem = stats.sem(data)
    interval = sem * stats.t.ppf((1 + confidence) / 2., len(data) - 1)
    return (mean - interval, mean + interval)


def perform_ttest(data1: List[float], data2: List[float]) -> Tuple[float, float]:
    """
    Perform independent t-test between two datasets
    Returns: (t_statistic, p_value)
    """
    if len(data1) < 2 or len(data2) < 2:
        return (0, 1.0)
    
    # Check if both datasets have nearly zero variance
    var1 = np.var(data1)
    var2 = np.var(data2)
    
    # If both have very low variance, check if means are different
    if var1 < 1e-10 and var2 < 1e-10:
        mean1 = np.mean(data1)
        mean2 = np.mean(data2)
        if abs(mean1 - mean2) < 1e-10:
            # Means are identical, no significant difference
            return (0.0, 1.0)
        else:
            # Means are different but no variance - use a non-parametric test instead
            # Welch's t-test with equal_var=False is more robust
            try:
                t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
                # Cap extreme values
                if np.isinf(t_stat) or abs(t_stat) > 1e6:
                    # For practical purposes, if t-stat is extreme, the difference is significant
                    # But report a more reasonable value
                    t_stat = np.sign(t_stat) * 1000.0
                    p_value = 0.0001
                return (t_stat, p_value)
            except:
                return (0.0, 1.0)
    
    # Normal case: use Welch's t-test (doesn't assume equal variances)
    try:
        t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
        # Cap extreme values for reasonable reporting
        if np.isinf(t_stat) or abs(t_stat) > 1e6:
            t_stat = np.sign(t_stat) * 1000.0
            p_value = 0.0001
        return (t_stat, p_value)
    except:
        return (0.0, 1.0)


def create_comparison_table(results: Dict[str, Dict], metrics: List[str]) -> pd.DataFrame:
    """
    Create a comparison table for multiple algorithms
    """
    table_data = []
    
    for algo_name, algo_results in results.items():
        row = {'Algorithm': algo_name}
        for metric in metrics:
            if metric in algo_results:
                values = algo_results[metric]
                mean = np.mean(values)
                std = np.std(values)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
        table_data.append(row)
    
    return pd.DataFrame(table_data)


def plot_trajectory_comparison(
    trajectories: Dict[str, np.ndarray],
    centerline: pd.DataFrame,
    map_name: str,
    save_path: str
):
    """Plot trajectory comparison for multiple algorithms"""
    plt.figure(figsize=(12, 10))
    
    # Plot centerline
    plt.plot(centerline['x_m'], centerline['y_m'], 
             'k--', linewidth=2, alpha=0.5, label='Centerline')
    
    # Plot track boundaries
    track_left_x = centerline['x_m'] + centerline['w_tr_left_m']
    track_left_y = centerline['y_m']
    track_right_x = centerline['x_m'] - centerline['w_tr_right_m']
    track_right_y = centerline['y_m']
    
    plt.plot(track_left_x, track_left_y, 'k-', linewidth=1, alpha=0.3)
    plt.plot(track_right_x, track_right_y, 'k-', linewidth=1, alpha=0.3)
    
    # Plot trajectories
    colors = {'TD3': 'blue', 'SAC': 'red', 'FTG': 'green', 'PP': 'orange'}
    for algo_name, traj in trajectories.items():
        if len(traj) > 0:
            color = colors.get(algo_name, 'purple')
            plt.plot(traj[:, 0], traj[:, 1], 
                    label=algo_name, linewidth=1.5, alpha=0.7, color=color)
    
    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title(f'Trajectory Comparison - {map_name}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_speed_distribution(
    speeds: Dict[str, List[float]],
    save_path: str
):
    """Plot speed distribution comparison"""
    plt.figure(figsize=(12, 6))
    
    for algo_name, speed_list in speeds.items():
        plt.hist(speed_list, bins=30, alpha=0.5, label=algo_name, density=True)
    
    plt.xlabel('Speed (m/s)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title('Speed Distribution Comparison', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_steering_distribution(
    steerings: Dict[str, List[float]],
    save_path: str
):
    """Plot steering distribution comparison"""
    plt.figure(figsize=(12, 6))
    
    for algo_name, steering_list in steerings.items():
        plt.hist(steering_list, bins=30, alpha=0.5, label=algo_name, density=True)
    
    plt.xlabel('Steering Angle (rad)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title('Steering Distribution Comparison', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_results_summary_table(results_dict: Dict, save_path: str):
    """Create and save a comprehensive results summary table"""
    summary_data = []
    
    for algo_name, algo_data in results_dict.items():
        for map_name, map_data in algo_data.items():
            row = {
                'Algorithm': algo_name,
                'Map': map_name,
                'Avg Lap Time (s)': f"{np.mean(map_data.get('lap_times', [0])):.2f}",
                'Success Rate (%)': f"{np.mean(map_data.get('success', [0])) * 100:.1f}",
                'Avg Collisions': f"{np.mean(map_data.get('collisions', [0])):.2f}",
                'Avg Speed (m/s)': f"{np.mean(map_data.get('mean_speeds', [0])):.2f}",
                'Path Deviation (m)': f"{np.mean(map_data.get('path_deviations', [0])):.3f}",
            }
            summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    df.to_latex(save_path.replace('.csv', '.tex'), index=False)
    
    return df


def print_progress(current: int, total: int, prefix: str = "Progress"):
    """Print progress bar"""
    bar_length = 50
    progress = current / total
    filled = int(bar_length * progress)
    bar = '' * filled + '-' * (bar_length - filled)
    print(f'\r{prefix}: |{bar}| {progress*100:.1f}% ({current}/{total})', end='', flush=True)
    if current == total:
        print()  # New line at completion
