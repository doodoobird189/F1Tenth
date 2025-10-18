#!/usr/bin/env python3
"""
Neural Network Architecture Visualizer for TD3 Actor and Critic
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
    
    print("🎨 Generating TD3 Neural Network Architecture Visualizations")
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
    
    # Forward pass through actor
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
    actor_graph.render('td3_actor_architecture', format='png', cleanup=True)
    actor_graph.render('td3_actor_architecture', format='pdf', cleanup=True)
    print(f"   ✅ Actor graph saved as 'td3_actor_architecture.png' and '.pdf'")
    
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
    critic_graph.render('td3_critic_architecture', format='png', cleanup=True)
    critic_graph.render('td3_critic_architecture', format='pdf', cleanup=True)
    print(f"   ✅ Critic graph saved as 'td3_critic_architecture.png' and '.pdf'")
    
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
    
    print(f"\n📊 Combined TD3 Model:")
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
    print(f"   • 48-dimensional processing")
    
    print(f"\n✅ Deterministic Policy:")
    print(f"   • Actor: 2096→256→128→2 (steering + speed)")
    print(f"   • Critic: 2098→256→128→1 (twin networks)")
    print(f"   • Dropout(0.1) for regularization")
    
    return {
        'actor_params': actor_params,
        'critic_params': critic_params,
        'total_params': total_params,
        'files_generated': [
            'td3_actor_architecture.png',
            'td3_actor_architecture.pdf',
            'td3_critic_architecture.png', 
            'td3_critic_architecture.pdf'
        ]
    }

if __name__ == "__main__":
    results = visualize_networks()
    
    print(f"\n🎉 TD3 Visualization Complete!")
    print("=" * 30)
    print(f"📁 Generated Files:")
    for file in results['files_generated']:
        print(f"   • {file}")
    
    print(f"\n📋 Quick Stats:")
    print(f"   • Actor: {results['actor_params']:,} parameters")
    print(f"   • Critic: {results['critic_params']:,} parameters")
    print(f"   • Total: {results['total_params']:,} parameters")
    
    print(f"\n🖼️ View the generated PNG files to see your TD3 network architectures!")
    print(f"📄 PDF versions are also available for high-quality printing.")
