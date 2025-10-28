"""
Test 3: Comprehensive Visualization and Analysis
Generates plots, tables, and statistical comparisons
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
        print(f"✅ Lap time comparison plot saved to {save_path}")
    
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
        print(f"✅ Lap time box plot saved to {save_path}")
    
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
        print(f"✅ Success rate comparison plot saved to {save_path}")
    
    def plot_speed_distributions(self, results: Dict, map_name: str, save_path: str):
        """Plot speed distributions for all algorithms on a specific map"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        
        for i, algo in enumerate(algorithms):
            ax = axes[i // 2, i % 2]
            speeds = results[algo][map_name]['speeds']
            
            ax.hist(speeds, bins=40, alpha=0.7, color=['blue', 'red', 'green', 'orange'][i], edgecolor='black')
            ax.set_xlabel('Speed (m/s)', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{algo} Speed Distribution', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add statistics
            mean_speed = np.mean(speeds)
            std_speed = np.std(speeds)
            ax.axvline(mean_speed, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_speed:.2f} m/s')
            ax.legend(fontsize=9)
        
        plt.suptitle(f'Speed Distribution Comparison - {map_name}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Speed distribution plot saved to {save_path}")
    
    def plot_steering_distributions(self, results: Dict, map_name: str, save_path: str):
        """Plot steering distributions for all algorithms on a specific map"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        
        for i, algo in enumerate(algorithms):
            ax = axes[i // 2, i % 2]
            steerings = results[algo][map_name]['steerings']
            
            ax.hist(steerings, bins=40, alpha=0.7, color=['blue', 'red', 'green', 'orange'][i], edgecolor='black')
            ax.set_xlabel('Steering Angle (rad)', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{algo} Steering Distribution', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add statistics
            mean_steer = np.mean(np.abs(steerings))
            std_steer = np.std(steerings)
            ax.axvline(mean_steer, color='red', linestyle='--', linewidth=2,
                      label=f'Mean |θ|: {mean_steer:.3f}')
            ax.axvline(-mean_steer, color='red', linestyle='--', linewidth=2)
            ax.legend(fontsize=9)
        
        plt.suptitle(f'Steering Distribution Comparison - {map_name}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Steering distribution plot saved to {save_path}")
    
    def plot_trajectories(self, results: Dict, map_name: str, save_path: str):
        """Plot trajectories for all algorithms (handles both full and compressed data)"""
        centerline = load_centerline(map_name)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        colors = ['blue', 'red', 'green', 'orange']
        
        for i, algo in enumerate(algorithms):
            ax = axes[i // 2, i % 2]
            
            # Plot centerline
            ax.plot(centerline['x_m'], centerline['y_m'],
                   'k--', linewidth=2, alpha=0.5, label='Centerline')
            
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
            
            # Plot trajectory
            if len(traj) > 0:
                ax.plot(traj[:, 0], traj[:, 1],
                       color=colors[i], linewidth=1.5, alpha=0.8, label=algo)
            
            ax.set_xlabel('X Position (m)', fontsize=11)
            ax.set_ylabel('Y Position (m)', fontsize=11)
            ax.set_title(f'{algo} Trajectory', fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.axis('equal')
        
        plt.suptitle(f'Trajectory Comparison - {map_name}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Trajectory plot saved to {save_path}")
    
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
        
        print(f"✅ Statistical comparison table saved to {save_path}")
        print("\nTable Preview:")
        print(df.to_string())
        
        return df
    
    def perform_significance_tests(self, results: Dict, save_path: str):
        """Perform t-tests between algorithms"""
        print("\n" + "="*80)
        print("STATISTICAL SIGNIFICANCE TESTS")
        print("="*80)
        
        algorithms = ['TD3', 'SAC', 'FTG', 'PP']
        maps = self.config.ALL_TEST_MAPS
        
        significance_results = []
        
        for map_name in maps:
            print(f"\n📊 Map: {map_name}")
            
            # Compare TD3 vs baselines
            td3_lap_times = results['TD3'][map_name]['lap_times']
            
            for algo in ['SAC', 'FTG', 'PP']:
                algo_lap_times = results[algo][map_name]['lap_times']
                t_stat, p_value = perform_ttest(td3_lap_times, algo_lap_times)
                
                is_significant = p_value < 0.05
                significance_results.append({
                    'Map': map_name,
                    'Comparison': f'TD3 vs {algo}',
                    'Metric': 'Lap Time',
                    't-statistic': f"{t_stat:.3f}",
                    'p-value': f"{p_value:.4f}",
                    'Significant (α=0.05)': 'Yes' if is_significant else 'No'
                })
                
                print(f"  TD3 vs {algo}: t={t_stat:.3f}, p={p_value:.4f} {'✓ Significant' if is_significant else '✗ Not significant'}")
        
        # Save significance test results
        df = pd.DataFrame(significance_results)
        df.to_csv(save_path, index=False)
        df.to_latex(save_path.replace('.csv', '.tex'), index=False)
        
        print(f"\n✅ Significance test results saved to {save_path}")
    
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
        print(f"✅ Robustness plot saved to {save_path}")
    
    def generate_comprehensive_report(self, test1_results_file: str):
        """Generate all visualizations and analyses"""
        print("\n" + "="*80)
        print("TEST 3: COMPREHENSIVE VISUALIZATION AND ANALYSIS")
        print("="*80)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Load results
        print("\n📂 Loading Test 1 results...")
        results = self.load_test1_results(test1_results_file)
        
        # Generate plots
        print("\n📊 Generating comparison plots...")
        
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
            print(f"\n  📍 Analyzing {map_name}...")
            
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
        print("\n📋 Generating statistical tables...")
        self.create_statistical_comparison_table(
            results,
            os.path.join(self.config.TABLES_DIR, f"statistical_comparison_{timestamp}.csv")
        )
        
        # Significance tests
        self.perform_significance_tests(
            results,
            os.path.join(self.config.TABLES_DIR, f"significance_tests_{timestamp}.csv")
        )
        
        print("\n✅ All visualizations and analyses complete!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python test3_visualization.py <test1_results_file.json>")
        sys.exit(1)
    
    config = EvaluationConfig()
    analyzer = VisualizationAnalyzer(config)
    analyzer.generate_comprehensive_report(sys.argv[1])
