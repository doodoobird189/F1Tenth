#!/usr/bin/env python3
"""
Architecture Comparison Visualizer
Shows the differences between old and new SAC architecture.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_architecture_comparison():
    """Create a visual comparison of old vs new architecture"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 12))
    fig.suptitle('SAC Architecture Evolution: Old vs New (Improved)', fontsize=16, fontweight='bold')
    
    # Colors for different components
    colors = {
        'lidar': '#FF6B6B',      # Red
        'dynamics': '#4ECDC4',    # Teal  
        'fusion': '#45B7D1',      # Blue
        'output': '#96CEB4',      # Green
        'improvement': '#FECA57'  # Yellow
    }
    
    # === OLD ARCHITECTURE (LEFT) ===
    ax1.set_title('Old SAC Architecture', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 20)
    ax1.axis('off')
    
    # Old LiDAR processing
    ax1.add_patch(patches.Rectangle((1, 16), 8, 1.5, facecolor=colors['lidar'], alpha=0.7))
    ax1.text(5, 16.75, 'LiDAR Input: 1 Channel (Distance Only)', ha='center', fontsize=10, fontweight='bold')
    
    ax1.add_patch(patches.Rectangle((1, 14), 8, 1.5, facecolor=colors['lidar'], alpha=0.5))
    ax1.text(5, 14.75, 'Conv: 1→16→32→32 channels', ha='center', fontsize=9)
    
    ax1.add_patch(patches.Rectangle((1, 12), 8, 1.5, facecolor=colors['lidar'], alpha=0.5))
    ax1.text(5, 12.75, 'Aggressive Pooling: 64→32→16', ha='center', fontsize=9)
    
    ax1.add_patch(patches.Rectangle((1, 10), 8, 1.5, facecolor=colors['lidar'], alpha=0.3))
    ax1.text(5, 10.75, 'Output: 512 features', ha='center', fontsize=9)
    
    # Old dynamics processing  
    ax1.add_patch(patches.Rectangle((1, 8), 8, 1.5, facecolor=colors['dynamics'], alpha=0.5))
    ax1.text(5, 8.75, 'Dynamics: 32-dim (no normalization)', ha='center', fontsize=9)
    
    # Old fusion
    ax1.add_patch(patches.Rectangle((1, 6), 8, 1.5, facecolor=colors['fusion'], alpha=0.5))
    ax1.text(5, 6.75, 'Fusion: 544→128→64 layers', ha='center', fontsize=9)
    
    # Old output
    ax1.add_patch(patches.Rectangle((1, 4), 8, 1.5, facecolor=colors['output'], alpha=0.5))
    ax1.text(5, 4.75, 'Output: 64→actions (no regularization)', ha='center', fontsize=9)
    
    # Stats
    ax1.text(5, 2, 'Parameters: ~200K\nSpatial Detail: Limited\nPerformance: Baseline', 
             ha='center', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray'))
    
    # === NEW ARCHITECTURE (RIGHT) ===
    ax2.set_title('New SAC Architecture (Enhanced)', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 20)
    ax2.axis('off')
    
    # New LiDAR processing
    ax2.add_patch(patches.Rectangle((1, 16), 8, 1.5, facecolor=colors['improvement'], alpha=0.8))
    ax2.text(5, 16.75, 'LiDAR Input: 3 Channels (Distance + Angle + Gradient)', ha='center', fontsize=10, fontweight='bold')
    
    ax2.add_patch(patches.Rectangle((1, 14), 8, 1.5, facecolor=colors['improvement'], alpha=0.6))
    ax2.text(5, 14.75, 'Conv: 3→24→48→64 channels', ha='center', fontsize=9)
    
    ax2.add_patch(patches.Rectangle((1, 12), 8, 1.5, facecolor=colors['improvement'], alpha=0.6))
    ax2.text(5, 12.75, 'Moderate Pooling: 128→64→32', ha='center', fontsize=9)
    
    ax2.add_patch(patches.Rectangle((1, 10), 8, 1.5, facecolor=colors['improvement'], alpha=0.4))
    ax2.text(5, 10.75, 'Output: 2048 features (+4x)', ha='center', fontsize=9, fontweight='bold')
    
    # New dynamics processing
    ax2.add_patch(patches.Rectangle((1, 8), 8, 1.5, facecolor=colors['improvement'], alpha=0.6))
    ax2.text(5, 8.75, 'Dynamics: 48-dim + LayerNorm', ha='center', fontsize=9, fontweight='bold')
    
    # New fusion
    ax2.add_patch(patches.Rectangle((1, 6), 8, 1.5, facecolor=colors['improvement'], alpha=0.6))
    ax2.text(5, 6.75, 'Fusion: 2096→256→128 layers + Dropout', ha='center', fontsize=9, fontweight='bold')
    
    # New output
    ax2.add_patch(patches.Rectangle((1, 4), 8, 1.5, facecolor=colors['improvement'], alpha=0.6))
    ax2.text(5, 4.75, 'Output: 128→actions (with regularization)', ha='center', fontsize=9)
    
    # Stats
    ax2.text(5, 2, 'Parameters: 1.7M\nSpatial Detail: Rich (4x)\nPerformance: Enhanced', 
             ha='center', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor=colors['improvement'], alpha=0.3))
    
    # Add arrows showing improvement
    arrow_props = dict(arrowstyle='->', lw=3, color='red')
    ax1.annotate('', xy=(9.5, 10), xytext=(0.5, 10), arrowprops=arrow_props)
    
    plt.tight_layout()
    plt.savefig('sac_architecture_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('sac_architecture_comparison.pdf', bbox_inches='tight')
    print("✅ Architecture comparison saved as 'sac_architecture_comparison.png' and '.pdf'")
    
    return fig

def create_feature_flow_diagram():
    """Create a diagram showing the feature flow through the network"""
    
    # Colors for different components
    colors = {
        'lidar': '#FF6B6B',      # Red
        'dynamics': '#4ECDC4',    # Teal  
        'fusion': '#45B7D1',      # Blue
        'output': '#96CEB4',      # Green
        'improvement': '#FECA57'  # Yellow
    }
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    fig.suptitle('SAC Feature Flow: From Sensors to Actions', fontsize=16, fontweight='bold')
    
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Define positions and sizes
    boxes = [
        # (x, y, width, height, text, color)
        (1, 10, 2, 1, 'LiDAR\n1080 rays', colors['lidar']),
        (1, 8, 2, 1, 'Dynamics\nvx, ω, δ', colors['dynamics']),
        
        (4, 9, 2.5, 2, '3-Channel\nEnhancement\n• Distance\n• Angle\n• Gradient', colors['improvement']),
        
        (7.5, 10, 2, 0.8, 'Conv1d\n3→24 ch', colors['lidar']),
        (7.5, 9, 2, 0.8, 'Pool(128)', colors['lidar']),
        (7.5, 8, 2, 0.8, 'Conv1d\n24→48 ch', colors['lidar']),
        (7.5, 7, 2, 0.8, 'Pool(64)', colors['lidar']),
        (7.5, 6, 2, 0.8, 'Conv1d\n48→64 ch', colors['lidar']),
        (7.5, 5, 2, 0.8, 'Pool(32)', colors['lidar']),
        
        (10.5, 8, 2, 1, '2048 LiDAR\nFeatures', colors['lidar']),
        (10.5, 6, 2, 1, '48 Dynamics\nFeatures', colors['dynamics']),
        
        (13, 7, 1.5, 2, 'Fusion\n256→128\n+ Dropout', colors['fusion']),
        
        (13, 4, 1.5, 1, 'Stochastic\nPolicy', colors['output']),
        (13, 2, 1.5, 1, 'Actions\nστέερ, speed', colors['output']),
    ]
    
    # Draw boxes
    for x, y, w, h, text, color in boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, facecolor=color, alpha=0.7, edgecolor='black'))
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Draw arrows
    arrows = [
        # (start_x, start_y, end_x, end_y)
        (3, 10.5, 4, 10.5),  # LiDAR to enhancement
        (3, 8.5, 4, 9.5),    # Dynamics to enhancement  
        (6.5, 10, 7.5, 9),   # Enhancement to conv
        (9.5, 8, 10.5, 8.5), # Conv to features
        (10.5, 6.5, 10.5, 7.5), # Dynamics processing
        (12.5, 8.5, 13, 8),  # LiDAR features to fusion
        (12.5, 6.5, 13, 7),  # Dynamics features to fusion
        (13.75, 7, 13.75, 5), # Fusion to policy
        (13.75, 4, 13.75, 3), # Policy to actions
    ]
    
    for start_x, start_y, end_x, end_y in arrows:
        ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    
    # Add feature count annotations
    feature_counts = [
        (5.25, 11, '1080 → 3240\n(3× channels)'),
        (11.5, 9.5, '2048\n(4× richer)'),
        (11.5, 5.5, '48\n(1.5× larger)'),
        (14, 8.5, '2096\ntotal features'),
    ]
    
    for x, y, text in feature_counts:
        ax.text(x, y, text, ha='center', fontsize=8, 
               bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('sac_feature_flow.png', dpi=300, bbox_inches='tight')
    plt.savefig('sac_feature_flow.pdf', bbox_inches='tight')
    print("✅ Feature flow diagram saved as 'sac_feature_flow.png' and '.pdf'")
    
    return fig

if __name__ == "__main__":
    print("📊 Creating Architecture Comparison Diagrams")
    print("=" * 45)
    
    # Create comparison diagram
    create_architecture_comparison()
    
    # Create feature flow diagram  
    create_feature_flow_diagram()
    
    print("\n🎨 Additional Diagrams Generated:")
    print("   • sac_architecture_comparison.png/pdf")
    print("   • sac_feature_flow.png/pdf")
    
    print("\n📈 Summary of Improvements:")
    print("   ✅ 4x more spatial features (512 → 2048)")
    print("   ✅ 3-channel LiDAR input for richer perception")
    print("   ✅ Better pooling strategy preserves track details")
    print("   ✅ Enhanced dynamics processing with normalization")
    print("   ✅ Larger fusion networks with regularization")
    print("   ✅ 8.7x more parameters for increased capacity")
