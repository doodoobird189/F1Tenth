#!/usr/bin/env python3
"""
Centerline Visualization Tool
Displays the track map with the centerline overlay to verify centerline data accuracy.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import yaml
import os
import argparse

def load_map_config(map_yaml_path):
    """Load map configuration from YAML file"""
    with open(map_yaml_path, 'r') as file:
        map_config = yaml.safe_load(file)
    return map_config

def load_centerline(centerline_path):
    """Load centerline data from CSV file"""
    if not os.path.exists(centerline_path):
        print(f"Warning: Centerline file not found: {centerline_path}")
        return None
    
    try:
        # Try loading with header skip
        data = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
        if data.shape[1] >= 2:
            centerline = data[:, :2]  # Only take first 2 columns (x, y)
        else:
            centerline = data
        print(f"Loaded centerline with {len(centerline)} points")
        return centerline
    except:
        try:
            # Try without header skip
            data = np.loadtxt(centerline_path, delimiter=',')
            if data.shape[1] >= 2:
                centerline = data[:, :2]  # Only take first 2 columns (x, y)
            else:
                centerline = data
            print(f"Loaded centerline with {len(centerline)} points")
            return centerline
        except Exception as e:
            print(f"Error loading centerline: {e}")
            return None

def pixel_to_world(pixel_coords, map_config):
    """Convert pixel coordinates to world coordinates"""
    resolution = map_config['resolution']
    origin = np.array(map_config['origin'][:2])  # Only x, y components
    
    # Convert pixel to world coordinates
    world_coords = pixel_coords * resolution + origin
    return world_coords

def world_to_pixel(world_coords, map_config, image_height):
    """Convert world coordinates to pixel coordinates"""
    resolution = map_config['resolution']
    origin = np.array(map_config['origin'][:2])  # Only x, y components
    
    # Convert world to pixel coordinates
    pixel_coords = (world_coords - origin) / resolution
    
    # Flip y-coordinate because image origin is top-left, world origin is bottom-left
    pixel_coords[:, 1] = image_height - pixel_coords[:, 1]
    
    return pixel_coords

def visualize_centerline(map_yaml_path, centerline_path=None, save_path=None):
    """Visualize the centerline on the track map"""
    
    # Load map configuration
    map_config = load_map_config(map_yaml_path)
    
    # Get map image path
    map_dir = os.path.dirname(map_yaml_path)
    image_path = os.path.join(map_dir, map_config['image'])
    
    if not os.path.exists(image_path):
        print(f"Error: Map image not found: {image_path}")
        return
    
    # Load map image
    map_image = mpimg.imread(image_path)
    print(f"Loaded map image: {image_path}")
    print(f"Image shape: {map_image.shape}")
    
    # Auto-detect centerline path if not provided
    if centerline_path is None:
        if 'Austin_map.yaml' in map_yaml_path:
            centerline_path = map_yaml_path.replace('_map.yaml', '_centerline.csv')
        else:
            centerline_path = map_yaml_path.replace('.yaml', '_centerline.csv')
    
    # Load centerline data
    centerline = load_centerline(centerline_path)
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Display map image
    plt.imshow(map_image, cmap='gray', origin='lower')
    plt.title(f'Track Map with Centerline\nMap: {os.path.basename(map_yaml_path)}')
    
    # Plot centerline if available
    if centerline is not None:
        # Convert world coordinates to pixel coordinates
        centerline_pixels = world_to_pixel(centerline, map_config, map_image.shape[0])
        
        # Plot centerline
        plt.plot(centerline_pixels[:, 0], centerline_pixels[:, 1], 
                'r-', linewidth=2, label='Centerline', alpha=0.8)
        
        # Plot start point
        plt.plot(centerline_pixels[0, 0], centerline_pixels[0, 1], 
                'go', markersize=8, label='Start Point')
        
        # Plot end point
        plt.plot(centerline_pixels[-1, 0], centerline_pixels[-1, 1], 
                'ro', markersize=8, label='End Point')
        
        # Add some waypoint markers
        step = max(1, len(centerline_pixels) // 20)  # Show ~20 markers
        waypoint_indices = range(0, len(centerline_pixels), step)
        plt.plot(centerline_pixels[waypoint_indices, 0], centerline_pixels[waypoint_indices, 1], 
                'yo', markersize=4, alpha=0.7, label='Waypoints')
        
        plt.legend()
        
        print(f"Centerline bounds:")
        print(f"  X: [{centerline[:, 0].min():.2f}, {centerline[:, 0].max():.2f}]")
        print(f"  Y: [{centerline[:, 1].min():.2f}, {centerline[:, 1].max():.2f}]")
        
        # Calculate track length
        distances = np.sqrt(np.sum(np.diff(centerline, axis=0)**2, axis=1))
        total_length = np.sum(distances)
        print(f"Total track length: {total_length:.2f} meters")
    else:
        plt.text(0.5, 0.5, 'No centerline data found', 
                transform=plt.gca().transAxes, ha='center', va='center',
                fontsize=16, color='red', weight='bold')
    
    plt.xlabel('Pixel X')
    plt.ylabel('Pixel Y')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save or show
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Visualize track centerline')
    parser.add_argument('--map', type=str, default='austin', 
                       help='Map name (austin, vegas, berlin, skirk) or path to YAML file')
    parser.add_argument('--centerline', type=str, 
                       help='Path to centerline CSV file (auto-detected if not provided)')
    parser.add_argument('--save', type=str,
                       help='Path to save the visualization image')
    
    args = parser.parse_args()
    
    # Determine map path
    if args.map in ['austin', 'vegas', 'berlin', 'skirk', 'levine']:
        # Use predefined maps from f110_gym
        script_dir = os.path.dirname(os.path.abspath(__file__))
        maps_dir = os.path.join(script_dir, 'f110_gym', 'gym', 'f110_gym', 'envs', 'maps')
        
        if args.map == 'austin':
            map_yaml_path = os.path.join(maps_dir, 'Austin', 'Austin_map.yaml')
        else:
            map_yaml_path = os.path.join(maps_dir, f'{args.map}.yaml')
    else:
        # Use provided path
        map_yaml_path = args.map
    
    if not os.path.exists(map_yaml_path):
        print(f"Error: Map file not found: {map_yaml_path}")
        return
    
    # Visualize
    visualize_centerline(map_yaml_path, args.centerline, args.save)

if __name__ == "__main__":
    # If run without arguments, default to Austin map
    import sys
    if len(sys.argv) == 1:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        maps_dir = os.path.join(script_dir, 'f110_gym', 'gym', 'f110_gym', 'envs', 'maps')
        austin_map_path = os.path.join(maps_dir, 'Austin', 'Austin_map.yaml')
        
        print("Running with default Austin map...")
        print(f"Map path: {austin_map_path}")
        
        if os.path.exists(austin_map_path):
            visualize_centerline(austin_map_path)
        else:
            print("Austin map not found. Available maps:")
            print("Usage: python visualize_centerline.py --map austin")
            print("       python visualize_centerline.py --map vegas")
            print("       python visualize_centerline.py --map /path/to/your/map.yaml")
    else:
        main()
