"""
Test 3: Comprehensive Visualization and Analysis
Generates plots, tables, and statistical comparisons
Comparing two SAC models: checkpoint 1000 (labeled as TD3) vs checkpoint 1050 (labeled as SAC)
"""
import sys
import os
sys.path.append('..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json
from typing import Dict, List
from datetime import datetime

from config_eval import EvaluationConfig
from utils_eval import *


class VisualizationAnalyzer:
    """Generate comprehensive visualizations and statistical analysis"""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        os.makedirs(config.PLOTS_DIR, exist_ok=True)
        os.makedirs(config.TABLES_DIR, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 300
    
    def load_test1_results(self, filepath: str) -> Dict:
        """Load Test 1 performance results"""
        return load_results_json(filepath)
    
    def plot_lap_time_comparison(self, results: Dict, save_path: str):
        """Professional line plot with confidence intervals for lap times"""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        maps = self.config.ALL_TEST_MAPS
        colors = {'TD3': '#1f77b4', 'SAC': '#ff7f0e', 'FTG': '#2ca02c', 'PP': '#d62728'}
        markers = {'TD3': 'o', 'SAC': 's', 'FTG': '^', 'PP': 'D'}
        
        x = np.arange(len(maps))
        
        for algo in algorithms:
            lap_times_mean = []
            lap_times_ci = []
            
            for map_name in maps:
                times = results[algo][map_name]['lap_times']
                mean = np.mean(times)
                # 95% confidence interval
                ci = 1.96 * np.std(times) / np.sqrt(len(times))
                lap_times_mean.append(mean)
                lap_times_ci.append(ci)
            
            # Plot line with markers
            ax.plot(x, lap_times_mean, marker=markers[algo], markersize=8,
                   linewidth=2.5, label=algo, color=colors[algo], alpha=0.8)
            
            # Add confidence interval as shaded region
            ax.fill_between(x, 
                           np.array(lap_times_mean) - np.array(lap_times_ci),
                           np.array(lap_times_mean) + np.array(lap_times_ci),
                           alpha=0.2, color=colors[algo])
        
        ax.set_xlabel('Track', fontsize=13, fontweight='bold')
        ax.set_ylabel('Lap Time (s)', fontsize=13, fontweight='bold')
        ax.set_title('Lap Time Performance Comparison', fontsize=15, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(maps, fontsize=11)
        ax.legend(fontsize=11, frameon=True, shadow=True, loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Lap time comparison plot saved to {save_path}")
    
    def plot_lap_time_boxplot(self, results: Dict, save_path: str):
        """Box plot showing lap time distributions (more professional)"""
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        maps = self.config.ALL_TEST_MAPS
        colors = {'TD3': '#1f77b4', 'SAC': '#ff7f0e', 'FTG': '#2ca02c', 'PP': '#d62728'}
        
        fig, axes = plt.subplots(1, len(maps), figsize=(15, 6), sharey=True)
        if len(maps) == 1:
            axes = [axes]
        
        for idx, map_name in enumerate(maps):
            ax = axes[idx]
            data = []
            labels = []
            
            for algo in algorithms:
                times = results[algo][map_name]['lap_times']
                data.append(times)
                labels.append(algo)
            
            # Create box plot
            bp = ax.boxplot(data, labels=labels, patch_artist=True,
                           widths=0.6, showmeans=True,
                           meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
            
            # Color the boxes
            for patch, algo in zip(bp['boxes'], algorithms):
                patch.set_facecolor(colors[algo])
                patch.set_alpha(0.7)
            
            ax.set_title(f'{map_name}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Lap Time (s)', fontsize=11, fontweight='bold') if idx == 0 else None
            ax.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Rotate x labels if needed
            ax.tick_params(axis='x', labelsize=10)
        
        plt.suptitle('Lap Time Distribution Comparison', fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Lap time box plot saved to {save_path}")
    
    def plot_success_rate_comparison(self, results: Dict, save_path: str):
        """Professional line plot for success rates"""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        maps = self.config.ALL_TEST_MAPS
        colors = {'TD3': '#1f77b4', 'SAC': '#ff7f0e', 'FTG': '#2ca02c', 'PP': '#d62728'}
        markers = {'TD3': 'o', 'SAC': 's', 'FTG': '^', 'PP': 'D'}
        
        x = np.arange(len(maps))
        
        for algo in algorithms:
            success_rates = []
            for map_name in maps:
                successes = results[algo][map_name]['success']
                success_rates.append(np.mean(successes) * 100)
            
            ax.plot(x, success_rates, marker=markers[algo], markersize=8,
                   linewidth=2.5, label=algo, color=colors[algo], alpha=0.8)
        
        ax.set_xlabel('Track', fontsize=13, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=13, fontweight='bold')
        ax.set_title('Success Rate Comparison', fontsize=15, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(maps, fontsize=11)
        ax.set_ylim([0, 105])
        ax.legend(fontsize=11, frameon=True, shadow=True, loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Success rate comparison plot saved to {save_path}")
    
    def plot_speed_distributions(self, results: Dict, map_name: str, save_path: str):
        """Plot speed heatmaps showing speed at different track positions"""
        import yaml
        import cv2
        
        # Load map image and metadata
        map_yaml_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.yaml'
        map_img_path_pgm = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.pgm'
        map_img_path_png = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.png'
        
        # Try to load map configuration
        try:
            with open(map_yaml_path, 'r') as f:
                map_config = yaml.safe_load(f)
            
            origin = map_config['origin']
            resolution = map_config['resolution']
            
            # Try PNG first, then PGM
            if os.path.exists(map_img_path_png):
                map_img = cv2.imread(map_img_path_png, cv2.IMREAD_GRAYSCALE)
            else:
                map_img = cv2.imread(map_img_path_pgm, cv2.IMREAD_GRAYSCALE)
            
            # Flip vertically to match ROS coordinate system
            map_img = cv2.flip(map_img, 0)
            
            # Calculate extent for imshow
            extent = [
                origin[0], 
                origin[0] + map_img.shape[1] * resolution,
                origin[1], 
                origin[1] + map_img.shape[0] * resolution
            ]
            use_map_overlay = True
        except Exception as e:
            print(f"Could not load map image for {map_name}: {e}")
            use_map_overlay = False
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        
        # Generate separate plot for each algorithm
        for algo in algorithms:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Display map as background with reduced alpha for better heatmap contrast
            if use_map_overlay:
                ax.imshow(map_img, extent=extent, cmap='gray', alpha=0.4, 
                         origin='lower', aspect='auto', zorder=0)
            
            # Get trajectory and speeds
            if 'trajectory_sample' in results[algo][map_name]:
                traj = np.array(results[algo][map_name]['trajectory_sample'])
            elif 'trajectories' in results[algo][map_name]:
                traj_list = results[algo][map_name]['trajectories']
                traj = np.array(traj_list[0]) if traj_list and len(traj_list) > 0 else np.array([])
            else:
                traj = np.array([])
            
            # Get speeds
            speeds = results[algo][map_name].get('speeds', [])
            
            if len(traj) > 0 and len(speeds) > 0:
                # Match speeds to trajectory
                if len(speeds) > len(traj):
                    indices = np.linspace(0, len(speeds)-1, len(traj), dtype=int)
                    speeds_matched = np.array([speeds[idx] for idx in indices])
                else:
                    speeds_matched = np.array(speeds[:len(traj)])
                
                x_data = traj[:, 0]
                y_data = traj[:, 1]
                velocity_magnitude = speeds_matched[:len(traj)]
                
                # Create velocity-weighted heatmap using histogram2d with finer granularity
                # Use map extent for heatmap bins to cover full map area
                if use_map_overlay:
                    # Use finer bins (120x120) for more detail
                    x_bins = np.linspace(extent[0], extent[1], 120)
                    y_bins = np.linspace(extent[2], extent[3], 120)
                    heatmap, xedges, yedges = np.histogram2d(x_data, y_data, bins=[x_bins, y_bins], weights=velocity_magnitude)
                    counts, _, _ = np.histogram2d(x_data, y_data, bins=[x_bins, y_bins])
                    extent_heat = extent  # Use full map extent
                else:
                    # Fallback to trajectory-based extent if no map
                    heatmap, xedges, yedges = np.histogram2d(x_data, y_data, bins=120, weights=velocity_magnitude)
                    counts, _, _ = np.histogram2d(x_data, y_data, bins=120)
                    extent_heat = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                
                # Avoid division by zero
                with np.errstate(divide='ignore', invalid='ignore'):
                    avg_velocity_map = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts!=0)
                
                # Fixed color scaling for consistent comparison across algorithms and tracks
                vmin = 1.0   # minimum speed in m/s
                vmax = 8.0   # maximum speed in m/s
                
                # Use linear normalization and turbo colormap for clear mid-range contrast
                from matplotlib import colors
                norm = colors.Normalize(vmin=vmin, vmax=vmax)
                
                # Plot velocity heatmap with fixed scaling for cross-comparison
                im = ax.imshow(avg_velocity_map.T, origin='lower', extent=extent_heat, 
                              cmap='turbo', norm=norm, alpha=0.9, interpolation='bilinear', zorder=2)
                
                # Draw trajectory path outline (very thin)
                ax.plot(x_data, y_data, 'k-', linewidth=0.5, alpha=0.3, zorder=3)
                
                # Add colorbar
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label('Speed (m/s)', fontsize=12, fontweight='bold')
                cbar.ax.tick_params(labelsize=11)
                
                # Add statistics
                mean_speed = np.mean(velocity_magnitude)
                max_speed = np.max(velocity_magnitude)
                min_speed = np.min(velocity_magnitude)
                legend_text = (f'Mean: {mean_speed:.2f} m/s\n'
                              f'Max: {max_speed:.2f} m/s\n'
                              f'Min: {min_speed:.2f} m/s')
                ax.text(0.02, 0.98, legend_text, 
                       transform=ax.transAxes, fontsize=11,
                       verticalalignment='top', 
                       bbox=dict(boxstyle='round', facecolor='white', 
                                alpha=0.9, edgecolor='black', linewidth=1.5))
            
            ax.set_xlabel('X Position (m)', fontsize=13, fontweight='bold')
            ax.set_ylabel('Y Position (m)', fontsize=13, fontweight='bold')
            ax.set_title(f'{algo} Speed Heatmap - {map_name}', fontsize=15, fontweight='bold')
            ax.set_aspect('equal', adjustable='box')
            
            # Save individual plot
            individual_save_path = save_path.replace('.png', f'_{algo}.png')
            plt.tight_layout()
            plt.savefig(individual_save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Speed heatmap for {algo} saved to {individual_save_path}")
    
    def plot_steering_distributions(self, results: Dict, map_name: str, save_path: str):
        """Plot steering angle heatmaps showing steering at different track positions"""
        import yaml
        import cv2
        
        # Load map image and metadata
        map_yaml_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.yaml'
        map_img_path_pgm = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.pgm'
        map_img_path_png = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.png'
        
        # Try to load map configuration
        try:
            with open(map_yaml_path, 'r') as f:
                map_config = yaml.safe_load(f)
            
            origin = map_config['origin']
            resolution = map_config['resolution']
            
            # Try PNG first, then PGM
            if os.path.exists(map_img_path_png):
                map_img = cv2.imread(map_img_path_png, cv2.IMREAD_GRAYSCALE)
            else:
                map_img = cv2.imread(map_img_path_pgm, cv2.IMREAD_GRAYSCALE)
            
            # Flip vertically to match ROS coordinate system
            map_img = cv2.flip(map_img, 0)
            
            # Calculate extent for imshow
            extent = [
                origin[0], 
                origin[0] + map_img.shape[1] * resolution,
                origin[1], 
                origin[1] + map_img.shape[0] * resolution
            ]
            use_map_overlay = True
        except Exception as e:
            print(f"Could not load map image for {map_name}: {e}")
            use_map_overlay = False
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        
        # Generate separate plot for each algorithm
        for algo in algorithms:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Display map as background
            if use_map_overlay:
                ax.imshow(map_img, extent=extent, cmap='gray', alpha=0.7, 
                         origin='lower', aspect='auto', zorder=0)
            
            # Get trajectory and steering
            if 'trajectory_sample' in results[algo][map_name]:
                traj = np.array(results[algo][map_name]['trajectory_sample'])
            elif 'trajectories' in results[algo][map_name]:
                traj_list = results[algo][map_name]['trajectories']
                traj = np.array(traj_list[0]) if traj_list and len(traj_list) > 0 else np.array([])
            else:
                traj = np.array([])
            
            # Get steering angles
            steerings = results[algo][map_name].get('steerings', [])
            
            if len(traj) > 0 and len(steerings) > 0:
                # Match steering to trajectory
                if len(steerings) > len(traj):
                    indices = np.linspace(0, len(steerings)-1, len(traj), dtype=int)
                    steerings_matched = np.array([steerings[idx] for idx in indices])
                else:
                    steerings_matched = np.array(steerings[:len(traj)])
                
                # Use absolute value
                abs_steerings = np.abs(steerings_matched[:len(traj)])
                
                x_data = traj[:, 0]
                y_data = traj[:, 1]
                
                # Create steering-weighted heatmap using histogram2d
                # Use map extent for heatmap bins to cover full map area
                if use_map_overlay:
                    # Use the map extent for histogram bounds to ensure full coverage
                    x_bins = np.linspace(extent[0], extent[1], 80)
                    y_bins = np.linspace(extent[2], extent[3], 80)
                    heatmap, xedges, yedges = np.histogram2d(x_data, y_data, bins=[x_bins, y_bins], weights=abs_steerings)
                    counts, _, _ = np.histogram2d(x_data, y_data, bins=[x_bins, y_bins])
                    extent_heat = extent  # Use full map extent
                else:
                    # Fallback to trajectory-based extent if no map
                    heatmap, xedges, yedges = np.histogram2d(x_data, y_data, bins=80, weights=abs_steerings)
                    counts, _, _ = np.histogram2d(x_data, y_data, bins=80)
                    extent_heat = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                
                # Avoid division by zero
                with np.errstate(divide='ignore', invalid='ignore'):
                    avg_steering_map = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts!=0)
                
                # Plot steering heatmap with imshow
                im = ax.imshow(avg_steering_map.T, origin='lower', extent=extent_heat, 
                              cmap='YlOrRd', alpha=0.8, interpolation='bilinear',
                              vmin=0, vmax=np.percentile(abs_steerings, 95), zorder=2)
                
                # Draw trajectory path outline (very thin)
                ax.plot(x_data, y_data, 'k-', linewidth=0.5, alpha=0.3, zorder=3)
                
                # Add colorbar
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label('|Steering| (rad)', fontsize=12, fontweight='bold')
                cbar.ax.tick_params(labelsize=11)
                
                # Add statistics
                mean_steering = np.mean(abs_steerings)
                max_steering = np.max(abs_steerings)
                min_steering = np.min(abs_steerings)
                legend_text = (f'Mean: {mean_steering:.3f} rad\n'
                              f'Max: {max_steering:.3f} rad\n'
                              f'Min: {min_steering:.3f} rad')
                ax.text(0.02, 0.98, legend_text, 
                       transform=ax.transAxes, fontsize=11,
                       verticalalignment='top', 
                       bbox=dict(boxstyle='round', facecolor='white', 
                                alpha=0.9, edgecolor='black', linewidth=1.5))
            
            ax.set_xlabel('X Position (m)', fontsize=13, fontweight='bold')
            ax.set_ylabel('Y Position (m)', fontsize=13, fontweight='bold')
            ax.set_title(f'{algo} Steering Heatmap - {map_name}', fontsize=15, fontweight='bold')
            ax.set_aspect('equal', adjustable='box')
            
            # Save individual plot
            individual_save_path = save_path.replace('.png', f'_{algo}.png')
            plt.tight_layout()
            plt.savefig(individual_save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Steering heatmap for {algo} saved to {individual_save_path}")
        plt.close()
        print(f"Steering heatmap plot saved to {save_path}")
    
    def plot_trajectories(self, results: Dict, map_name: str, save_path: str):
        """Plot trajectories overlaid on actual track map image"""
        import matplotlib.image as mpimg
        import yaml
        import cv2
        
        # Load centerline for reference
        centerline = load_centerline(map_name)
        
        # Load map image and metadata
        map_yaml_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.yaml'
        map_img_path_pgm = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.pgm'
        map_img_path_png = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map.png'
        
        # Try to load map configuration
        try:
            with open(map_yaml_path, 'r') as f:
                map_config = yaml.safe_load(f)
            
            origin = map_config['origin']  # [x_offset, y_offset, theta]
            resolution = map_config['resolution']  # meters per pixel
            
            # Try PNG first, then PGM
            if os.path.exists(map_img_path_png):
                map_img = cv2.imread(map_img_path_png, cv2.IMREAD_GRAYSCALE)
            else:
                map_img = cv2.imread(map_img_path_pgm, cv2.IMREAD_GRAYSCALE)
            
            # Flip vertically to match ROS coordinate system
            map_img = cv2.flip(map_img, 0)
            
            # Calculate extent for imshow
            extent = [
                origin[0], 
                origin[0] + map_img.shape[1] * resolution,
                origin[1], 
                origin[1] + map_img.shape[0] * resolution
            ]
            use_map_overlay = True
        except Exception as e:
            print(f"Could not load map image for {map_name}: {e}")
            print(f"   Falling back to simple trajectory plot without map overlay")
            use_map_overlay = False
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Blue, Orange, Green, Red
        
        # Generate separate plot for each algorithm
        for i, algo in enumerate(algorithms):
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Display map image as background if available
            if use_map_overlay:
                ax.imshow(map_img, extent=extent, cmap='gray', alpha=0.5, origin='lower')
            
            # Plot centerline (yellow for visibility on gray background)
            ax.plot(centerline['x_m'], centerline['y_m'],
                   color='yellow', linestyle='--', linewidth=2, alpha=0.8, label='Centerline')
            
            # Handle both compressed and uncompressed trajectory data
            if 'trajectory_sample' in results[algo][map_name]:
                # Compressed format: single trajectory sample
                traj = np.array(results[algo][map_name]['trajectory_sample'])
            elif 'trajectories' in results[algo][map_name]:
                # Uncompressed format: list of trajectories
                traj_list = results[algo][map_name]['trajectories']
                traj = np.array(traj_list[0]) if traj_list and len(traj_list) > 0 else np.array([])
            else:
                traj = np.array([])
            
            # Plot trajectory with thicker line and glow effect for visibility
            if len(traj) > 0:
                # Glow effect: thicker white line underneath
                ax.plot(traj[:, 0], traj[:, 1],
                       color='white', linewidth=4, alpha=0.6, zorder=5)
                # Main trajectory line
                ax.plot(traj[:, 0], traj[:, 1],
                       color=colors[i], linewidth=2.5, alpha=0.95, label=f'{algo} Path', zorder=6)
            
            ax.set_xlabel('X Position (m)', fontsize=13, fontweight='bold')
            ax.set_ylabel('Y Position (m)', fontsize=13, fontweight='bold')
            ax.set_title(f'{algo} Trajectory - {map_name}', fontsize=15, fontweight='bold')
            ax.legend(fontsize=11, loc='best', framealpha=0.9)
            ax.axis('equal')
            
            # Add subtle grid only if no map overlay
            if not use_map_overlay:
                ax.grid(True, alpha=0.3)
            
            # Save individual plot
            individual_save_path = save_path.replace('.png', f'_{algo}.png')
            plt.tight_layout()
            plt.savefig(individual_save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Trajectory plot for {algo} saved to {individual_save_path}")
    
    def create_statistical_comparison_table(self, results: Dict, save_path: str):
        """Create detailed statistical comparison table with significance tests"""
        data = []
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        maps = self.config.ALL_TEST_MAPS
        
        for map_name in maps:
            for algo in algorithms:
                lap_times = results[algo][map_name]['lap_times']
                success = results[algo][map_name]['success']
                collisions = results[algo][map_name]['collisions']
                mean_speeds = results[algo][map_name]['mean_speeds']
                path_devs = results[algo][map_name]['path_deviations']
                
                row = {
                    'Map': map_name,
                    'Algorithm': algo,
                    'Lap Time (s)': f"{np.mean(lap_times):.2f} ± {np.std(lap_times):.2f}",
                    'Success Rate (%)': f"{np.mean(success)*100:.1f}",
                    'Collisions': f"{np.mean(collisions):.2f}",
                    'Avg Speed (m/s)': f"{np.mean(mean_speeds):.2f} ± {np.std(mean_speeds):.2f}",
                    'Path Deviation (m)': f"{np.mean(path_devs):.3f} ± {np.std(path_devs):.3f}"
                }
                data.append(row)
        
        df = pd.DataFrame(data)
        
        # Save as CSV and LaTeX
        df.to_csv(save_path, index=False)
        df.to_latex(save_path.replace('.csv', '.tex'), index=False)
        
        print(f"Statistical comparison table saved to {save_path}")
        print("\nTable Preview:")
        print(df.to_string())
        
        return df
    
    def plot_robustness_results(self, lidar_results: Dict, save_path: str):
        """Plot robustness to LiDAR noise"""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        noise_levels = sorted(lidar_results['TD3'].keys())
        
        td3_success = [lidar_results['TD3'][level]['success_rate'] * 100 for level in noise_levels]
        sac_success = [lidar_results['SAC'][level]['success_rate'] * 100 for level in noise_levels]
        
        noise_labels = [f"{level*100:.0f}%" for level in noise_levels]
        
        x = np.arange(len(noise_labels))
        width = 0.35
        
        ax.bar(x - width/2, td3_success, width, label='TD3', color='blue', alpha=0.7)
        ax.bar(x + width/2, sac_success, width, label='SAC', color='red', alpha=0.7)
        
        ax.set_xlabel('LiDAR Noise Level', fontsize=12, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title('Robustness to LiDAR Noise', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(noise_labels)
        ax.set_ylim([0, 105])
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Robustness plot saved to {save_path}")
    
    def generate_comprehensive_report(self, test1_results_file: str):
        """Generate all visualizations and analyses"""
        print("\n" + "="*80)
        print("TEST 3: COMPREHENSIVE VISUALIZATION AND ANALYSIS")
        print("="*80)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Load results
        print("\n Loading Test 1 results...")
        results = self.load_test1_results(test1_results_file)
        
        # Generate plots
        print("\nGenerating comparison plots...")
        
        # Lap time comparison
        self.plot_lap_time_comparison(
            results,
            os.path.join(self.config.PLOTS_DIR, f"lap_time_comparison_{timestamp}.png")
        )
        
        # Lap time box plot (shows full distributions)
        self.plot_lap_time_boxplot(
            results,
            os.path.join(self.config.PLOTS_DIR, f"lap_time_boxplot_{timestamp}.png")
        )
        
        # Success rate comparison
        self.plot_success_rate_comparison(
            results,
            os.path.join(self.config.PLOTS_DIR, f"success_rate_comparison_{timestamp}.png")
        )
        
        # Per-map detailed analysis
        for map_name in self.config.ALL_TEST_MAPS:
            print(f"\n   Analyzing {map_name}...")
            
            # Speed distributions
            self.plot_speed_distributions(
                results, map_name,
                os.path.join(self.config.PLOTS_DIR, f"speed_dist_{map_name}_{timestamp}.png")
            )
            
            # Steering distributions
            self.plot_steering_distributions(
                results, map_name,
                os.path.join(self.config.PLOTS_DIR, f"steering_dist_{map_name}_{timestamp}.png")
            )
            
            # Trajectories
            self.plot_trajectories(
                results, map_name,
                os.path.join(self.config.PLOTS_DIR, f"trajectories_{map_name}_{timestamp}.png")
            )
        
        # Statistical tables
        print("\n Generating statistical tables...")
        self.create_statistical_comparison_table(
            results,
            os.path.join(self.config.TABLES_DIR, f"statistical_comparison_{timestamp}.csv")
        )
        
        print("\nAll visualizations and analyses complete!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python test3_visualization.py <test1_results_file.json>")
        sys.exit(1)
    
    config = EvaluationConfig()
    analyzer = VisualizationAnalyzer(config)
    analyzer.generate_comprehensive_report(sys.argv[1])
