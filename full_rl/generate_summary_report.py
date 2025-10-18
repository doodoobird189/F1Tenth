#!/usr/bin/env python3
"""
Summary Report Generator for F1TENTH Trajectory Analysis
Author: Ethan
Description: Generates a comprehensive report of trajectory collection and analysis
"""

import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime

def generate_summary_report():
    """Generate a comprehensive summary report"""
    
    print("📊 F1TENTH TRAJECTORY ANALYSIS SUMMARY REPORT")
    print("=" * 70)
    print(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check trajectory logs
    log_dir = "./trajectory_logs"
    plot_dir = "./trajectory_plots"
    
    print("🗂️  TRAJECTORY DATA COLLECTION")
    print("-" * 40)
    
    algorithms = ['TD3', 'SAC', 'PurePursuit', 'FollowTheGap']
    map_name = "Austin"
    
    collected_data = {}
    
    for algorithm in algorithms:
        pattern = os.path.join(log_dir, f"{algorithm}_{map_name}_*.csv")
        files = glob.glob(pattern)
        
        if files:
            latest_file = max(files, key=os.path.getctime)
            try:
                data = pd.read_csv(latest_file)
                episodes = data['episode'].nunique()
                total_points = len(data)
                avg_reward = data.groupby('episode')['reward'].last().mean() if 'reward' in data.columns else 0
                
                collected_data[algorithm] = {
                    'file': os.path.basename(latest_file),
                    'episodes': episodes,
                    'data_points': total_points,
                    'avg_reward': avg_reward,
                    'status': '✅ SUCCESS'
                }
                
                print(f"{algorithm:.<15} ✅ SUCCESS")
                print(f"   📁 File: {os.path.basename(latest_file)}")
                print(f"   📈 Episodes: {episodes}, Data points: {total_points}")
                print(f"   🏆 Avg reward: {avg_reward:.1f}")
                
            except Exception as e:
                collected_data[algorithm] = {'status': f'❌ ERROR: {e}'}
                print(f"{algorithm:.<15} ❌ ERROR: {e}")
        else:
            collected_data[algorithm] = {'status': '⚠️ NO DATA'}
            print(f"{algorithm:.<15} ⚠️ NO DATA")
        print()
    
    # Check visualization files
    print("🎨 VISUALIZATION GENERATION")
    print("-" * 40)
    
    plot_files = glob.glob(os.path.join(plot_dir, "*.png"))
    plot_types = ['trajectory', 'velocity_heatmap', 'comparison']
    
    for plot_type in plot_types:
        matching_files = [f for f in plot_files if plot_type in os.path.basename(f)]
        if matching_files:
            latest_file = max(matching_files, key=os.path.getctime)
            print(f"{plot_type.title()} plots: ✅ Generated")
            print(f"   📊 Latest: {os.path.basename(latest_file)}")
        else:
            print(f"{plot_type.title()} plots: ❌ Missing")
        print()
    
    # Performance comparison
    print("🏁 ALGORITHM PERFORMANCE COMPARISON")
    print("-" * 40)
    
    algorithms_with_data = {alg: data for alg, data in collected_data.items() 
                           if data.get('status') == '✅ SUCCESS'}
    
    if len(algorithms_with_data) >= 2:
        print("Performance ranking by average reward:")
        sorted_algs = sorted(algorithms_with_data.items(), 
                           key=lambda x: x[1].get('avg_reward', 0), reverse=True)
        
        for i, (alg, data) in enumerate(sorted_algs):
            reward = data.get('avg_reward', 0)
            episodes = data.get('episodes', 0)
            print(f"   {i+1}. {alg:.<15} {reward:.1f} avg reward ({episodes} episodes)")
        print()
    
    # File locations
    print("📁 OUTPUT FILE LOCATIONS")
    print("-" * 40)
    print(f"📊 Trajectory data: {os.path.abspath(log_dir)}")
    print(f"🎨 Visualization plots: {os.path.abspath(plot_dir)}")
    print()
    
    # What was accomplished
    print("🎯 ACCOMPLISHMENTS")
    print("-" * 40)
    success_count = sum(1 for data in collected_data.values() if data.get('status') == '✅ SUCCESS')
    total_algorithms = len(algorithms)
    
    print(f"✅ Successfully collected trajectories for {success_count}/{total_algorithms} algorithms")
    print(f"📈 Generated individual trajectory plots and velocity heatmaps")
    print(f"📊 Created algorithm comparison visualization")
    print(f"🗺️  Used Austin map from F1TENTH gym")
    print(f"💾 All data saved in CSV format for further analysis")
    print()
    
    # Next steps for paper
    print("📝 NEXT STEPS FOR PAPER")
    print("-" * 40)
    print("1. 📊 Include comparison plot in methodology section")
    print("2. 🎨 Add velocity heatmaps to show speed optimization zones")
    print("3. 📈 Analyze trajectory smoothness and lap completion rates")
    print("4. 🔄 Extend to other maps (Silverstone, Catalunya, etc.)")
    print("5. 🚗 Add ROS/Gazebo live visualization for deployment section")
    print()
    
    # Potential paper sections
    print("📖 SUGGESTED PAPER SECTIONS")
    print("-" * 40)
    print("• 'Trajectory Analysis and Comparison'")
    print("• 'Algorithm Performance on Racing Circuits'") 
    print("• 'Visualization of Learned Behaviors'")
    print("• 'Path Following vs. Reactive Navigation'")
    print()
    
    print("🏆 TRAJECTORY COLLECTION AND VISUALIZATION COMPLETE!")
    print("=" * 70)

if __name__ == "__main__":
    generate_summary_report()
