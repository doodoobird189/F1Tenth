#!/usr/bin/env python3
"""
Neural Network Architecture Visualizer for SAC Actor and Critic
Generates computational graphs using torchviz to show the network structure.
"""

import torch
import torch.nn as nn
from torchviz import make_dot
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Actor, Critic

def visualize_networks():
    """Generate visualization graphs for both Actor and Critic networks"""
    
    # Network parameters
    state_dim = 1083  # 1080 LiDAR + 3 dynamics (vx, yaw_rate, steering)
    action_dim = 2    # steering and speed
    max_action = 1.0
    batch_size = 1    # Use batch size 1 for cleaner visualization
    
    print("🎨 Generating Neural Network Architecture Visualizations")
    print("=" * 60)
    
    # Create networks
    actor = Actor(state_dim, action_dim, max_action)
    critic = Critic(state_dim, action_dim)
    
    # Create sample inputs
    sample_state = torch.randn(batch_size, state_dim, requires_grad=True)
    sample_action = torch.randn(batch_size, action_dim, requires_grad=True)
    
    print(f"📊 Network Details:")
    print(f"   • State dimension: {state_dim} (1080 LiDAR + 3 dynamics)")
    print(f"   • Action dimension: {action_dim} (steering + speed)")
    print(f"   • Batch size: {batch_size}")
    
    # === ACTOR VISUALIZATION ===
    print(f"\n🎭 Generating Actor Network Visualization...")
    
    # Forward pass through actor (deterministic)
    actor_output = actor.forward(sample_state)
    
    # Generate Actor computational graph
    actor_graph = make_dot(
        actor_output.mean(),  # Use mean to get scalar for visualization
        params=dict(list(actor.named_parameters()) + [('input_state', sample_state)]),
        show_attrs=True,
        show_saved=True
    )
    
    # Customize Actor graph appearance
    actor_graph.attr(rankdir='TB')  # Top to bottom layout
    actor_graph.attr('graph', size='12,16')
    actor_graph.attr('node', shape='box', style='rounded,filled', fontsize='10')
    
    # Save Actor graph
    actor_graph.render('sac_actor_architecture', format='png', cleanup=True)
    actor_graph.render('sac_actor_architecture', format='pdf', cleanup=True)
    print(f"   ✅ Actor graph saved as 'sac_actor_architecture.png' and '.pdf'")
    
    # === CRITIC VISUALIZATION ===
    print(f"\n🔍 Generating Critic Network Visualization...")
    
    # Forward pass through critic
    q1_output, q2_output = critic.forward(sample_state, sample_action)
    
    # Generate Critic computational graph (for Q1 network)
    critic_graph = make_dot(
        q1_output.mean(),  # Use Q1 output for visualization
        params=dict(list(critic.named_parameters()) + [
            ('input_state', sample_state),
            ('input_action', sample_action)
        ]),
        show_attrs=True,
        show_saved=True
    )
    
    # Customize Critic graph appearance
    critic_graph.attr(rankdir='TB')  # Top to bottom layout
    critic_graph.attr('graph', size='12,16')
    critic_graph.attr('node', shape='box', style='rounded,filled', fontsize='10')
    
    # Save Critic graph
    critic_graph.render('sac_critic_architecture', format='png', cleanup=True)
    critic_graph.render('sac_critic_architecture', format='pdf', cleanup=True)
    print(f"   ✅ Critic graph saved as 'sac_critic_architecture.png' and '.pdf'")
    
    # === ACTOR STOCHASTIC SAMPLING VISUALIZATION ===
    print(f"\n🎲 Generating Actor Stochastic Sampling Visualization...")
    
    # Forward pass through actor sampling
    sampled_action, log_pi, mean_action = actor.sample(sample_state)
    
    # Generate Actor sampling computational graph
    actor_sample_graph = make_dot(
        sampled_action.mean(),  # Use sampled action for visualization
        params=dict(list(actor.named_parameters()) + [('input_state', sample_state)]),
        show_attrs=True,
        show_saved=True
    )
    
    # Customize Actor sampling graph appearance
    actor_sample_graph.attr(rankdir='TB')
    actor_sample_graph.attr('graph', size='12,18')
    actor_sample_graph.attr('node', shape='box', style='rounded,filled', fontsize='10')
    
    # Save Actor sampling graph
    actor_sample_graph.render('sac_actor_sampling_architecture', format='png', cleanup=True)
    actor_sample_graph.render('sac_actor_sampling_architecture', format='pdf', cleanup=True)
    print(f"   ✅ Actor sampling graph saved as 'sac_actor_sampling_architecture.png' and '.pdf'")
    
    # === NETWORK STATISTICS ===
    print(f"\n📈 Network Architecture Statistics:")
    print("=" * 40)
    
    # Actor statistics
    actor_params = sum(p.numel() for p in actor.parameters())
    actor_trainable = sum(p.numel() for p in actor.parameters() if p.requires_grad)
    
    print(f"🎭 Actor Network:")
    print(f"   • Total parameters: {actor_params:,}")
    print(f"   • Trainable parameters: {actor_trainable:,}")
    print(f"   • Model size: ~{actor_params * 4 / 1024 / 1024:.1f} MB (float32)")
    
    # Critic statistics
    critic_params = sum(p.numel() for p in critic.parameters())
    critic_trainable = sum(p.numel() for p in critic.parameters() if p.requires_grad)
    
    print(f"\n🔍 Critic Network:")
    print(f"   • Total parameters: {critic_params:,}")
    print(f"   • Trainable parameters: {critic_trainable:,}")
    print(f"   • Model size: ~{critic_params * 4 / 1024 / 1024:.1f} MB (float32)")
    
    print(f"\n📊 Combined SAC Model:")
    total_params = actor_params + critic_params
    print(f"   • Total parameters: {total_params:,}")
    print(f"   • Combined model size: ~{total_params * 4 / 1024 / 1024:.1f} MB (float32)")
    
    # === ARCHITECTURE SUMMARY ===
    print(f"\n🏗️ Architecture Highlights:")
    print("=" * 30)
    print(f"✅ 3-Channel LiDAR Input:")
    print(f"   • Distance channel: Raw LiDAR readings")
    print(f"   • Angle channel: Positional encoding (-1 to +1)")
    print(f"   • Gradient channel: Edge detection (differences)")
    
    print(f"\n✅ Improved Conv Layers:")
    print(f"   • Layer 1: Conv1d(3→24, k=8, s=2) → Pool(128)")
    print(f"   • Layer 2: Conv1d(24→48, k=4, s=2) → Pool(64)")
    print(f"   • Layer 3: Conv1d(48→64, k=3, s=1) → Pool(32)")
    print(f"   • Output: 2048 spatial features (64×32)")
    
    print(f"\n✅ Enhanced Dynamics:")
    print(f"   • LayerNorm for input stabilization")
    print(f"   • 48-dimensional processing (vs 32 before)")
    
    print(f"\n✅ Robust Fusion Networks:")
    print(f"   • Actor: 2096→256→128→4 (mean+logstd for 2 actions)")
    print(f"   • Critic: 2098→256→128→1 (includes action input)")
    print(f"   • Dropout(0.1) for regularization")
    
    print(f"\n🎯 Key Improvements vs Previous Architecture:")
    print(f"   • 4x more spatial features (2048 vs 512)")
    print(f"   • Better spatial awareness with 3-channel input")
    print(f"   • Less aggressive pooling preserves track details")
    print(f"   • Enhanced dynamics processing with normalization")
    
    return {
        'actor_params': actor_params,
        'critic_params': critic_params,
        'total_params': total_params,
        'files_generated': [
            'sac_actor_architecture.png',
            'sac_actor_architecture.pdf',
            'sac_critic_architecture.png', 
            'sac_critic_architecture.pdf',
            'sac_actor_sampling_architecture.png',
            'sac_actor_sampling_architecture.pdf'
        ]
    }

def create_architecture_summary():
    """Create a detailed text summary of the architecture"""
    
    summary = """
# SAC Neural Network Architecture Summary

## Overview
This SAC (Soft Actor-Critic) implementation features an enhanced architecture optimized for F1TENTH autonomous racing with rich LiDAR processing and robust vehicle dynamics modeling.

## Input Processing

### State Vector (1083 dimensions)
- **LiDAR Data (1080 dims)**: 360° laser scan readings
- **Vehicle Dynamics (3 dims)**: 
  - vx: longitudinal velocity
  - yaw_rate: angular velocity
  - steering: current steering angle

### Multi-Channel LiDAR Enhancement
The raw LiDAR data is enhanced into 3 channels:
1. **Distance Channel**: Raw LiDAR readings [0, max_range]
2. **Angle Channel**: Positional encoding [-1, +1] for spatial awareness
3. **Gradient Channel**: Edge detection via differences for obstacle boundaries

## Actor Network Architecture

### LiDAR Convolutional Encoder
```
Input: [B, 3, 1080] (3-channel enhanced LiDAR)
├── Conv1d(3→24, kernel=8, stride=2) + ReLU
├── AdaptiveAvgPool1d(128)
├── Conv1d(24→48, kernel=4, stride=2) + ReLU  
├── AdaptiveAvgPool1d(64)
├── Conv1d(48→64, kernel=3, stride=1) + ReLU
└── AdaptiveAvgPool1d(32)
Output: [B, 2048] (64×32 flattened features)
```

### Dynamics Encoder  
```
Input: [B, 3] (vehicle dynamics)
├── LayerNorm(3)
├── Linear(3→48) + ReLU
└── Linear(48→48) + ReLU
Output: [B, 48] (enhanced dynamics features)
```

### Stochastic Policy Head
```
Input: [B, 2096] (2048 LiDAR + 48 dynamics)
├── Linear(2096→256) + ReLU + Dropout(0.1)
├── Linear(256→128) + ReLU
└── Linear(128→4) (mean + logstd for 2 actions)
Output: Gaussian policy π(a|s) with tanh squashing
```

### Action Scaling
- **Steering**: tanh(μ) × 0.8 → [-0.8, 0.8] radians
- **Speed**: 4.5 + 3.5 × tanh(μ) → [1.0, 8.0] m/s

## Critic Network Architecture

### Shared LiDAR + Dynamics Encoder
Same as Actor for consistency and feature sharing.

### Twin Q-Networks (Q1, Q2)
```
Input: [B, 2098] (2048 LiDAR + 48 dynamics + 2 actions)
├── Linear(2098→256) + ReLU + Dropout(0.1)
├── Linear(256→128) + ReLU  
└── Linear(128→1)
Output: Q-value estimates
```

## Key Architecture Innovations

### 1. Multi-Channel LiDAR Processing
- **Distance**: Raw sensor readings for obstacle detection
- **Angle**: Spatial positioning for track geometry understanding
- **Gradient**: Edge detection for precise wall/barrier identification

### 2. Progressive Spatial Preservation
- Moderate pooling (128→64→32) vs aggressive (64→32→16)
- Preserves fine-grained track details crucial for racing
- 4x more spatial features (2048 vs 512) for complex geometry

### 3. Enhanced Dynamics Integration
- LayerNorm for training stability
- Larger capacity (48 vs 32 dims) for vehicle modeling
- Better fusion with spatial features

### 4. Robust Training Features
- Dropout regularization for generalization
- Twin critics for reduced Q-value overestimation
- Stochastic policy with entropy regularization

## Performance Characteristics

### Model Complexity
- **Actor**: ~X million parameters
- **Critic**: ~Y million parameters  
- **Total**: ~Z million parameters
- **Memory**: ~W MB (float32)

### Computational Efficiency
- Optimized conv operations with adaptive pooling
- Efficient feature fusion minimizing redundant computations
- GPU-friendly architecture for fast training/inference

## Usage in F1TENTH Racing

This architecture is specifically designed for:
- **High-speed racing**: Rapid inference for real-time control
- **Complex tracks**: Rich spatial understanding for tight corners
- **Robust control**: Enhanced dynamics modeling for stability
- **Adaptive behavior**: Stochastic policy for exploration/exploitation

The enhanced spatial processing enables precise navigation through tight racing circuits while the robust dynamics modeling ensures stable high-speed control.
"""
    
    with open('sac_architecture_summary.md', 'w') as f:
        f.write(summary)
    
    print(f"\n📝 Architecture summary saved as 'sac_architecture_summary.md'")

if __name__ == "__main__":
    # Generate visualizations
    results = visualize_networks()
    
    # Create detailed summary
    create_architecture_summary()
    
    print(f"\n🎉 Visualization Complete!")
    print("=" * 30)
    print(f"📁 Generated Files:")
    for file in results['files_generated']:
        print(f"   • {file}")
    print(f"   • sac_architecture_summary.md")
    
    print(f"\n📋 Quick Stats:")
    print(f"   • Actor: {results['actor_params']:,} parameters")
    print(f"   • Critic: {results['critic_params']:,} parameters")
    print(f"   • Total: {results['total_params']:,} parameters")
    
    print(f"\n🖼️ View the generated PNG files to see your network architectures!")
    print(f"📄 PDF versions are also available for high-quality printing.")
