#!/usr/bin/env python3
"""
Trajectory Visualization for F1TENTH Racing
Author: Ethan
Description: Creates beautiful trajectory plots and heatmaps from logged data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import cv2
import os
import glob
from datetime import datetime

class TrajectoryVisualizer:
    """
    Creates publication-quality trajectory visualizations
    """
    
    def __init__(self, map_name="Austin", log_dir="./trajectory_logs"):
        self.map_name = map_name
        self.log_dir = log_dir
        
        # Load map image if available
        self.map_img = self.load_map_image()
        self.map_origin = None
        self.map_resolution = None
        self.load_map_metadata()
        
        # Color scheme for different algorithms
        self.colors = {
            'TD3': '#e74c3c',           # Red
            'SAC': '#3498db',           # Blue
            'PurePursuit': '#2ecc71',   # Green
            'FollowTheGap': '#f39c12'   # Orange
        }
        
        print(f"🎨 Trajectory visualizer initialized for {map_name} map")
    
    def load_map_image(self):
        """Load the map image (PGM or PNG format)"""
        # Try PGM first
        map_path_pgm = os.path.join(
            os.path.dirname(__file__),
            f'f1tenth_gym/gym/f110_gym/envs/maps/{self.map_name}/{self.map_name}_map.pgm'
        )
        
        # Try PNG as fallback
        map_path_png = os.path.join(
            os.path.dirname(__file__),
            f'f1tenth_gym/gym/f110_gym/envs/maps/{self.map_name}/{self.map_name}_map.png'
        )
        
        for map_path in [map_path_pgm, map_path_png]:
            if os.path.exists(map_path):
                # Load image
                img = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    # Flip vertically to match ROS coordinate system
                    img = cv2.flip(img, 0)
                    print(f"✅ Loaded map image: {map_path}")
                    return img
        
        print(f"⚠️ Map image not found for {self.map_name} (tried .pgm and .png)")
        return None
    
    def load_map_metadata(self):
        """Load map metadata (origin, resolution) from YAML file"""
        yaml_path = os.path.join(
            os.path.dirname(__file__),
            f'f1tenth_gym/gym/f110_gym/envs/maps/{self.map_name}/{self.map_name}_map.yaml'
        )
        
        if os.path.exists(yaml_path):
            try:
                import yaml
                with open(yaml_path, 'r') as f:
                    metadata = yaml.safe_load(f)
                    self.map_resolution = metadata.get('resolution', 0.05)  # Default 5cm/pixel
                    self.map_origin = metadata.get('origin', [0, 0, 0])[:2]  # x, y only
                    print(f"✅ Loaded map metadata: resolution={self.map_resolution}, origin={self.map_origin}")
            except Exception as e:
                print(f"⚠️ Could not load map metadata: {e}")
                self.map_resolution = 0.05
                self.map_origin = [0, 0]
        else:
            print(f"⚠️ Map metadata not found: {yaml_path}")
            self.map_resolution = 0.05
            self.map_origin = [0, 0]
    
    def world_to_pixel(self, x, y):
        """Convert world coordinates to pixel coordinates"""
        if self.map_origin is None or self.map_resolution is None:
            return x, y
        
        pixel_x = (x - self.map_origin[0]) / self.map_resolution
        pixel_y = (y - self.map_origin[1]) / self.map_resolution
        return pixel_x, pixel_y
    
    def load_trajectory_data(self, csv_file):
        """Load trajectory data from CSV file"""
        try:
            data = pd.read_csv(csv_file)
            print(f"📊 Loaded trajectory: {len(data)} points from {csv_file}")
            return data
        except Exception as e:
            print(f"❌ Error loading {csv_file}: {e}")
            return None
    
    def find_latest_trajectories(self):
        """Find the most recent trajectory file for each algorithm"""
        trajectories = {}
        
        for algorithm in ['TD3', 'SAC', 'PurePursuit', 'FollowTheGap']:
            pattern = os.path.join(self.log_dir, f"{algorithm}_{self.map_name}_*.csv")
            files = glob.glob(pattern)
            
            if files:
                # Get the most recent file
                latest_file = max(files, key=os.path.getctime)
                trajectories[algorithm] = latest_file
                print(f"📁 Found {algorithm}: {os.path.basename(latest_file)}")
            else:
                print(f"⚠️ No trajectory files found for {algorithm}")
        
        return trajectories
    
    def plot_single_trajectory(self, csv_file, algorithm_name, save_path=None):
        """Plot a single algorithm's trajectory"""
        data = self.load_trajectory_data(csv_file)
        if data is None:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot map if available
        if self.map_img is not None:
            extent = [
                self.map_origin[0],
                self.map_origin[0] + self.map_img.shape[1] * self.map_resolution,
                self.map_origin[1],
                self.map_origin[1] + self.map_img.shape[0] * self.map_resolution
            ]
            ax.imshow(self.map_img, cmap='gray', alpha=0.7, extent=extent, origin='lower')
        
        # Plot trajectory for each episode
        episodes = data['episode'].unique()
        for ep in episodes:
            ep_data = data[data['episode'] == ep]
            ax.plot(ep_data['x'], ep_data['y'], 
                   color=self.colors.get(algorithm_name, '#333333'),
                   linewidth=2, alpha=0.8, label=f'Episode {ep}')
        
        # Formatting
        ax.set_xlabel('X Position (m)', fontsize=12)
        ax.set_ylabel('Y Position (m)', fontsize=12)
        ax.set_title(f'{algorithm_name} Trajectory - {self.map_name} Map', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved trajectory plot: {save_path}")
        
        return fig
    
    def plot_comparison_trajectories(self, trajectory_files, save_path=None):
        """Plot comparison of multiple algorithms on the same map"""
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Plot map if available
        if self.map_img is not None:
            extent = [
                self.map_origin[0],
                self.map_origin[0] + self.map_img.shape[1] * self.map_resolution,
                self.map_origin[1],
                self.map_origin[1] + self.map_img.shape[0] * self.map_resolution
            ]
            ax.imshow(self.map_img, cmap='gray', alpha=0.5, extent=extent, origin='lower')
        
        # Plot each algorithm's trajectory
        for algorithm, csv_file in trajectory_files.items():
            data = self.load_trajectory_data(csv_file)
            if data is None:
                continue
            
            # Use the first episode for comparison
            ep_data = data[data['episode'] == 1]
            
            ax.plot(ep_data['x'], ep_data['y'], 
                   color=self.colors.get(algorithm, '#333333'),
                   linewidth=3, alpha=0.9, label=algorithm)
        
        # Formatting
        ax.set_xlabel('X Position (m)', fontsize=14)
        ax.set_ylabel('Y Position (m)', fontsize=14)
        ax.set_title(f'Algorithm Comparison - {self.map_name} Map', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=12, loc='upper right')
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved comparison plot: {save_path}")
        
        return fig
    
    def plot_trajectory_heatmap(self, csv_file, algorithm_name, save_path=None):
        """Create a heatmap showing velocity distribution across the trajectory"""
        data = self.load_trajectory_data(csv_file)
        if data is None:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot map if available
        if self.map_img is not None:
            extent = [
                self.map_origin[0],
                self.map_origin[0] + self.map_img.shape[1] * self.map_resolution,
                self.map_origin[1],
                self.map_origin[1] + self.map_img.shape[0] * self.map_resolution
            ]
            ax.imshow(self.map_img, cmap='gray', alpha=0.6, extent=extent, origin='lower')
        
        # Get position and velocity data
        x_data = data['x'].values
        y_data = data['y'].values
        
        # Calculate velocity magnitude if we have velocity components
        if 'vx' in data.columns and 'vy' in data.columns:
            velocity_magnitude = np.sqrt(data['vx'].values**2 + data['vy'].values**2)
        elif 'speed' in data.columns:
            # Use commanded speed if available
            velocity_magnitude = data['speed'].values
        else:
            # Fallback: estimate velocity from position changes
            dx = np.diff(x_data, prepend=x_data[0])
            dy = np.diff(y_data, prepend=y_data[0])
            dt = 0.01  # timestep from simulation
            velocity_magnitude = np.sqrt(dx**2 + dy**2) / dt
        
        # Create velocity-weighted heatmap
        # Use histogram2d with weights parameter
        heatmap, xedges, yedges = np.histogram2d(x_data, y_data, bins=80, weights=velocity_magnitude)
        counts, _, _ = np.histogram2d(x_data, y_data, bins=80)
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            avg_velocity_map = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts!=0)
        
        extent_heat = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
        
        # Plot velocity heatmap
        im = ax.imshow(avg_velocity_map.T, origin='lower', extent=extent_heat, 
                      cmap='plasma', alpha=0.8, interpolation='bilinear',
                      vmin=0, vmax=np.percentile(velocity_magnitude, 95))  # Cap at 95th percentile
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Average Velocity (m/s)', fontsize=12)
        
        # Formatting
        ax.set_xlabel('X Position (m)', fontsize=12)
        ax.set_ylabel('Y Position (m)', fontsize=12)
        ax.set_title(f'{algorithm_name} Velocity Heatmap - {self.map_name} Map', 
                    fontsize=14, fontweight='bold')
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved velocity heatmap: {save_path}")
        
        return fig
    
    def generate_all_visualizations(self, output_dir="./trajectory_plots"):
        """Generate all trajectory visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Find latest trajectory files
        trajectory_files = self.find_latest_trajectories()
        
        if not trajectory_files:
            print("❌ No trajectory files found!")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Generate individual trajectory plots
        for algorithm, csv_file in trajectory_files.items():
            # Individual trajectory plot
            save_path = os.path.join(output_dir, f"{algorithm}_{self.map_name}_trajectory_{timestamp}.png")
            self.plot_single_trajectory(csv_file, algorithm, save_path)
            
            # Velocity heatmap
            save_path = os.path.join(output_dir, f"{algorithm}_{self.map_name}_velocity_heatmap_{timestamp}.png")
            self.plot_trajectory_heatmap(csv_file, algorithm, save_path)
        
        # Generate comparison plot
        if len(trajectory_files) > 1:
            save_path = os.path.join(output_dir, f"comparison_{self.map_name}_{timestamp}.png")
            self.plot_comparison_trajectories(trajectory_files, save_path)
        
        print(f"\n🎯 All visualizations generated in: {output_dir}")

    def plot_single_trajectory_file(self, trajectory_file, save_path):
        """Plot a single trajectory file"""
        try:
            # Load trajectory data
            data = pd.read_csv(trajectory_file)
            x_coords = data['x'].values
            y_coords = data['y'].values
            
            print(f"📊 Loaded trajectory: {len(data)} points from {trajectory_file}")
            
            # Create the plot
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Display map if available
            if self.map_img is not None:
                extent = [
                    self.map_origin[0],
                    self.map_origin[0] + self.map_img.shape[1] * self.map_resolution,
                    self.map_origin[1],
                    self.map_origin[1] + self.map_img.shape[0] * self.map_resolution
                ]
                ax.imshow(self.map_img, cmap='gray', alpha=0.7, extent=extent, origin='lower')
                
            # Plot trajectory  
            ax.plot(x_coords, y_coords, 'r-', linewidth=2, label='Trajectory', alpha=0.8)
            ax.scatter(x_coords[0], y_coords[0], color='green', s=100, label='Start', zorder=5)
            ax.scatter(x_coords[-1], y_coords[-1], color='red', s=100, label='End', zorder=5)
            
            ax.legend()
            ax.set_title(f'Trajectory - {self.map_name}')
            ax.set_xlabel('X (world coordinates)')
            ax.set_ylabel('Y (world coordinates)')
            ax.set_aspect('equal')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"💾 Saved trajectory plot: {save_path}")
            
        except Exception as e:
            print(f"❌ Error plotting trajectory: {e}")

    def plot_velocity_heatmap_file(self, trajectory_file, save_path):
        """Plot velocity heatmap for a single trajectory"""
        try:
            # Load trajectory data
            data = pd.read_csv(trajectory_file)
            x_coords = data['x'].values
            y_coords = data['y'].values
            vx = data['vx'].values
            vy = data['vy'].values
            
            # Calculate velocity magnitude
            velocity_magnitude = np.sqrt(vx**2 + vy**2)
            
            print(f"📊 Loaded trajectory: {len(data)} points from {trajectory_file}")
            
            # Create the plot
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Display map if available
            if self.map_img is not None:
                extent = [
                    self.map_origin[0],
                    self.map_origin[0] + self.map_img.shape[1] * self.map_resolution,
                    self.map_origin[1],
                    self.map_origin[1] + self.map_img.shape[0] * self.map_resolution
                ]
                ax.imshow(self.map_img, cmap='gray', alpha=0.7, extent=extent, origin='lower')
                
            # Create velocity heatmap
            scatter = ax.scatter(x_coords, y_coords, c=velocity_magnitude, 
                               cmap='viridis', s=20, alpha=0.8)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Velocity (m/s)', rotation=270, labelpad=20)
            
            ax.set_title(f'Velocity Heatmap - {self.map_name}')
            ax.set_xlabel('X (world coordinates)')
            ax.set_ylabel('Y (world coordinates)')
            ax.set_aspect('equal')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"💾 Saved velocity heatmap: {save_path}")
            
        except Exception as e:
            print(f"❌ Error plotting velocity heatmap: {e}")


def main():
    """Main function for generating trajectory visualizations"""
    import sys
    
    print("🚗 F1TENTH Trajectory Visualizer")
    print("=" * 50)
    
    # Check command line arguments
    if len(sys.argv) >= 3:
        trajectory_file = sys.argv[1]
        map_name = sys.argv[2]
        
        # Initialize visualizer with specified map
        visualizer = TrajectoryVisualizer(map_name=map_name)
        
        # Visualize specific trajectory file
        if os.path.exists(trajectory_file):
            print(f"📊 Visualizing single trajectory: {trajectory_file}")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = "./trajectory_plots"
            os.makedirs(output_dir, exist_ok=True)
            
            # Generate trajectory plot
            save_path = os.path.join(output_dir, f"single_trajectory_{map_name}_{timestamp}.png")
            visualizer.plot_single_trajectory_file(trajectory_file, save_path)
            
            # Generate velocity heatmap
            save_path = os.path.join(output_dir, f"single_velocity_heatmap_{map_name}_{timestamp}.png")
            visualizer.plot_velocity_heatmap_file(trajectory_file, save_path)
            
            print(f"\n🎯 Single trajectory visualizations saved in: {output_dir}")
        else:
            print(f"❌ Trajectory file not found: {trajectory_file}")
    else:
        # Default behavior: visualize all trajectories for Austin
        visualizer = TrajectoryVisualizer(map_name="Austin")
        visualizer.generate_all_visualizations()
    
    print("\n✅ Trajectory visualization complete!")


if __name__ == "__main__":
    main()
