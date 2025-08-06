#!/usr/bin/env python3
"""
Simple Centerline Checker
Quick script to visualize centerline data and verify it's loading correctly.
"""

import numpy as np
import os

# Try to import matplotlib, but continue without it if not available
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Note: matplotlib not available, skipping plots")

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
        print(f"✓ Loaded with skiprows=1: {centerline.shape}")
    except:
        try:
            # Try without header skip
            data = np.loadtxt(centerline_path, delimiter=',')
            if data.shape[1] >= 2:
                centerline = data[:, :2]  # Only take first 2 columns (x, y)
            else:
                centerline = data
            print(f"✓ Loaded without skiprows: {centerline.shape}")
        except Exception as e:
            print(f"✗ Error loading centerline: {e}")
            return None
    
    return centerline

def analyze_centerline(centerline):
    """Analyze centerline properties"""
    print(f"\n=== Centerline Analysis ===")
    print(f"Number of waypoints: {len(centerline)}")
    print(f"X range: [{centerline[:, 0].min():.2f}, {centerline[:, 0].max():.2f}]")
    print(f"Y range: [{centerline[:, 1].min():.2f}, {centerline[:, 1].max():.2f}]")
    
    # Calculate distances between consecutive points
    distances = np.sqrt(np.sum(np.diff(centerline, axis=0)**2, axis=1))
    total_length = np.sum(distances)
    
    print(f"Track length: {total_length:.2f} meters")
    print(f"Average waypoint spacing: {np.mean(distances):.3f} meters")
    print(f"Min waypoint spacing: {np.min(distances):.3f} meters")
    print(f"Max waypoint spacing: {np.max(distances):.3f} meters")
    
    return distances, total_length

def plot_centerline(centerline, title="Track Centerline"):
    """Plot centerline in 2D"""
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available, skipping plot")
        return
        
    plt.figure(figsize=(12, 10))
    
    # Main centerline plot
    plt.subplot(2, 2, 1)
    plt.plot(centerline[:, 0], centerline[:, 1], 'b-', linewidth=2, alpha=0.8)
    plt.plot(centerline[0, 0], centerline[0, 1], 'go', markersize=8, label='Start')
    plt.plot(centerline[-1, 0], centerline[-1, 1], 'ro', markersize=8, label='End')
    
    # Add waypoint numbers for first and last few points
    for i in [0, 1, 2, -3, -2, -1]:
        if i < 0:
            idx = len(centerline) + i
        else:
            idx = i
        plt.annotate(f'{idx}', (centerline[idx, 0], centerline[idx, 1]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    plt.title('Track Centerline (World Coordinates)')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.axis('equal')
    
    # X coordinates over waypoint index
    plt.subplot(2, 2, 2)
    plt.plot(centerline[:, 0], 'b-', linewidth=1)
    plt.title('X Coordinates vs Waypoint Index')
    plt.xlabel('Waypoint Index')
    plt.ylabel('X (meters)')
    plt.grid(True, alpha=0.3)
    
    # Y coordinates over waypoint index
    plt.subplot(2, 2, 3)
    plt.plot(centerline[:, 1], 'r-', linewidth=1)
    plt.title('Y Coordinates vs Waypoint Index')
    plt.xlabel('Waypoint Index')
    plt.ylabel('Y (meters)')
    plt.grid(True, alpha=0.3)
    
    # Distance between consecutive waypoints
    plt.subplot(2, 2, 4)
    distances = np.sqrt(np.sum(np.diff(centerline, axis=0)**2, axis=1))
    plt.plot(distances, 'g-', linewidth=1)
    plt.title('Spacing Between Consecutive Waypoints')
    plt.xlabel('Waypoint Index')
    plt.ylabel('Distance (meters)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot instead of showing it (for headless environments)
    filename = f"centerline_plot_{title.replace(' ', '_').replace(':', '_')}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Plot saved as: {filename}")
    plt.close()  # Close to free memory

def check_track_closure(centerline, threshold=2.0):
    """Check if the track forms a closed loop"""
    start_point = centerline[0]
    end_point = centerline[-1]
    distance = np.sqrt(np.sum((end_point - start_point)**2))
    
    print(f"\n=== Track Closure Check ===")
    print(f"Distance between start and end: {distance:.3f} meters")
    
    if distance < threshold:
        print(f"✓ Track appears to be a closed loop (distance < {threshold}m)")
        return True
    else:
        print(f"✗ Track is NOT a closed loop (distance >= {threshold}m)")
        print(f"  Start point: ({start_point[0]:.3f}, {start_point[1]:.3f})")
        print(f"  End point: ({end_point[0]:.3f}, {end_point[1]:.3f})")
        return False

def main():
    # Default paths - adjust these to match your setup
    base_path = "/home/doodoobird189/f1tenth/f110_gym/gym/f110_gym/envs/maps"
    
    # Check different possible centerline files
    possible_paths = [
        f"{base_path}/Austin/Austin_centerline.csv",
        f"{base_path}/vegas_centerline.csv",
        f"{base_path}/berlin_centerline.csv",
        f"{base_path}/skirk_centerline.csv",
    ]
    
    print("Looking for centerline files...")
    found_files = []
    for path in possible_paths:
        if os.path.exists(path):
            found_files.append(path)
            print(f"✓ Found: {path}")
        else:
            print(f"✗ Not found: {path}")
    
    if not found_files:
        print("\nNo centerline files found. Please check the paths.")
        return
    
    # Process each found file
    for centerline_path in found_files:
        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(centerline_path)}")
        print(f"{'='*60}")
        
        # Load centerline
        centerline = load_centerline_data(centerline_path)
        if centerline is None:
            continue
        
        # Analyze
        distances, total_length = analyze_centerline(centerline)
        check_track_closure(centerline)
        
        # Plot (only if matplotlib is available)
        if HAS_MATPLOTLIB:
            plot_centerline(centerline, f"Centerline: {os.path.basename(centerline_path)}")
        else:
            print("Install matplotlib to see plots: pip install matplotlib")

if __name__ == "__main__":
    main()
