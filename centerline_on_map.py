#!/usr/bin/env python3
"""
Centerline on Map Visualization
Overlays the centerline on the actual track map image.
"""

import numpy as np
import os
import yaml

# Try to import matplotlib and PIL
try:
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from PIL import Image
    HAS_REQUIRED = True
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Install with: pip install matplotlib pillow")
    HAS_REQUIRED = False

def load_map_config(map_yaml_path):
    """Load map configuration from YAML file"""
    with open(map_yaml_path, 'r') as file:
        map_config = yaml.safe_load(file)
    return map_config

def load_centerline_data(centerline_path):
    """Load centerline data with the same logic as your F110Env"""
    if not os.path.exists(centerline_path):
        print(f"Centerline file not found: {centerline_path}")
        return None
    
    print(f"Loading centerline from: {centerline_path}")
    
    try:
        # Try with header skip (same as F110Env)
        data = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
        if data.shape[1] >= 2:
            centerline = data[:, :2]  # Only take first 2 columns (x, y)
        else:
            centerline = data
        print(f"✓ Loaded centerline: {centerline.shape}")
    except:
        try:
            # Try without header skip
            data = np.loadtxt(centerline_path, delimiter=',')
            if data.shape[1] >= 2:
                centerline = data[:, :2]  # Only take first 2 columns (x, y)
            else:
                centerline = data
            print(f"✓ Loaded centerline: {centerline.shape}")
        except Exception as e:
            print(f"✗ Error loading centerline: {e}")
            return None
    
    return centerline

def world_to_pixel(world_coords, map_config, image_height):
    """Convert world coordinates to pixel coordinates"""
    resolution = map_config['resolution']
    origin = np.array(map_config['origin'][:2])  # Only x, y components
    
    # Convert world to pixel coordinates
    pixel_coords = (world_coords - origin) / resolution
    
    # Flip y-coordinate because image origin is top-left, world origin is bottom-left
    pixel_coords[:, 1] = image_height - pixel_coords[:, 1]
    
    return pixel_coords

def visualize_centerline_on_map(map_yaml_path, save_path=None):
    """Visualize the centerline overlaid on the track map"""
    
    if not HAS_REQUIRED:
        print("Required packages not available")
        return
    
    # Load map configuration
    print(f"Loading map config: {map_yaml_path}")
    map_config = load_map_config(map_yaml_path)
    
    # Get map image path
    map_dir = os.path.dirname(map_yaml_path)
    image_path = os.path.join(map_dir, map_config['image'])
    
    if not os.path.exists(image_path):
        print(f"Error: Map image not found: {image_path}")
        return
    
    # Load map image
    print(f"Loading map image: {image_path}")
    
    # Try different image loading methods
    try:
        map_image = mpimg.imread(image_path)
        print(f"✓ Loaded with matplotlib: {map_image.shape}")
    except:
        try:
            # Try with PIL
            pil_image = Image.open(image_path)
            map_image = np.array(pil_image)
            print(f"✓ Loaded with PIL: {map_image.shape}")
        except Exception as e:
            print(f"✗ Error loading image: {e}")
            return
    
    # Auto-detect centerline path
    if 'Austin_map.yaml' in map_yaml_path:
        centerline_path = map_yaml_path.replace('_map.yaml', '_centerline.csv')
    else:
        centerline_path = map_yaml_path.replace('.yaml', '_centerline.csv')
    
    # Load centerline data
    centerline = load_centerline_data(centerline_path)
    
    if centerline is None:
        print("No centerline data available")
        return
    
    # Convert world coordinates to pixel coordinates
    print("Converting coordinates...")
    centerline_pixels = world_to_pixel(centerline, map_config, map_image.shape[0])
    
    # Create figure with larger size for better visibility
    plt.figure(figsize=(16, 12))
    
    # Display map image
    if len(map_image.shape) == 3:
        # Color image
        plt.imshow(map_image, origin='lower')
    else:
        # Grayscale image
        plt.imshow(map_image, cmap='gray', origin='lower')
    
    plt.title(f'Austin Track with Centerline\nMap: {os.path.basename(map_yaml_path)}', fontsize=16)
    
    # Plot centerline
    plt.plot(centerline_pixels[:, 0], centerline_pixels[:, 1], 
             'r-', linewidth=3, label='Centerline', alpha=0.9)
    
    # Plot start point (larger, more visible)
    plt.plot(centerline_pixels[0, 0], centerline_pixels[0, 1], 
             'go', markersize=12, label='Start Point', markeredgewidth=2, markeredgecolor='black')
    
    # Plot end point
    plt.plot(centerline_pixels[-1, 0], centerline_pixels[-1, 1], 
             'bo', markersize=12, label='End Point', markeredgewidth=2, markeredgecolor='black')
    
    # Add waypoint markers (every 50th point for visibility)
    step = max(1, len(centerline_pixels) // 20)  # Show ~20 markers
    waypoint_indices = range(0, len(centerline_pixels), step)
    plt.plot(centerline_pixels[waypoint_indices, 0], centerline_pixels[waypoint_indices, 1], 
             'yo', markersize=6, alpha=0.8, label='Waypoints', markeredgewidth=1, markeredgecolor='black')
    
    # Add some coordinate annotations
    for i, idx in enumerate([0, len(centerline)//4, len(centerline)//2, 3*len(centerline)//4]):
        world_point = centerline[idx]
        pixel_point = centerline_pixels[idx]
        plt.annotate(f'({world_point[0]:.1f}, {world_point[1]:.1f})', 
                    (pixel_point[0], pixel_point[1]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    fontsize=10, ha='left')
    
    plt.legend(loc='upper right', fontsize=12)
    plt.xlabel('Pixel X', fontsize=12)
    plt.ylabel('Pixel Y', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Print some debug info
    print(f"\n=== Coordinate Info ===")
    print(f"Map resolution: {map_config['resolution']} m/pixel")
    print(f"Map origin: {map_config['origin']}")
    print(f"Image size: {map_image.shape}")
    print(f"Centerline world bounds: X[{centerline[:, 0].min():.1f}, {centerline[:, 0].max():.1f}], Y[{centerline[:, 1].min():.1f}, {centerline[:, 1].max():.1f}]")
    print(f"Centerline pixel bounds: X[{centerline_pixels[:, 0].min():.1f}, {centerline_pixels[:, 0].max():.1f}], Y[{centerline_pixels[:, 1].min():.1f}, {centerline_pixels[:, 1].max():.1f}]")
    
    # Check if centerline is within image bounds
    img_h, img_w = map_image.shape[:2]
    in_bounds = ((centerline_pixels[:, 0] >= 0) & (centerline_pixels[:, 0] < img_w) & 
                 (centerline_pixels[:, 1] >= 0) & (centerline_pixels[:, 1] < img_h))
    print(f"Centerline points within image: {np.sum(in_bounds)}/{len(centerline_pixels)} ({100*np.sum(in_bounds)/len(centerline_pixels):.1f}%)")
    
    plt.tight_layout()
    
    # Save the plot
    if save_path is None:
        save_path = "austin_track_with_centerline.png"
    
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {save_path}")
    plt.close()

def main():
    # Austin map path
    austin_map_path = "/home/doodoobird189/f1tenth/f110_gym/gym/f110_gym/envs/maps/Austin/Austin_map.yaml"
    
    if not os.path.exists(austin_map_path):
        print(f"Austin map not found: {austin_map_path}")
        return
    
    print("Creating Austin track visualization with centerline...")
    visualize_centerline_on_map(austin_map_path)

if __name__ == "__main__":
    main()
