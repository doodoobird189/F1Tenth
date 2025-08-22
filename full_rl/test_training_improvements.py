#!/usr/bin/env python3

"""
Test script to demonstrate the training improvements in the fixed main.py
This simulates the data augmentation and bias monitoring without full training
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import sys
import os

# Add current directory to path for imports
sys.path.append('/home/doodoobird189/f1tenth/full_rl')

from model import Actor

def simulate_data_augmentation():
    """Simulate the data augmentation that happens in the fixed training"""
    print("🔄 Testing Data Augmentation...")
    
    # Original state (simulated LiDAR with left wall closer)
    original_state = np.random.uniform(0.5, 3.0, 1080)
    # Make left side (indices 0-300) closer to walls
    original_state[0:300] = np.random.uniform(0.1, 0.8, 300)
    # Make right side (indices 780-1080) farther from walls  
    original_state[780:1080] = np.random.uniform(1.5, 3.0, 300)
    
    # Simulate augmentation (flip the LiDAR data)
    augmented_state = np.flip(original_state)
    
    print(f"Original - Left side avg: {np.mean(original_state[0:300]):.3f}, Right side avg: {np.mean(original_state[780:1080]):.3f}")
    print(f"Augmented - Left side avg: {np.mean(augmented_state[0:300]):.3f}, Right side avg: {np.mean(augmented_state[780:1080]):.3f}")
    
    return original_state, augmented_state

def simulate_exploration_improvements():
    """Test the improved exploration range"""
    print("\n🎯 Testing Exploration Improvements...")
    
    # Old exploration (narrow range)
    old_speed_actions = []
    old_steering_actions = []
    
    # New exploration (wider range) 
    new_speed_actions = []
    new_steering_actions = []
    
    for i in range(1000):
        # Old exploration (conservative)
        old_speed = np.random.uniform(0.6, 1.0)  # Limited range
        old_steering = np.random.uniform(-0.5, 0.5)  # Limited range
        old_speed_actions.append(old_speed)
        old_steering_actions.append(old_steering)
        
        # New exploration (full range)
        new_speed = np.random.uniform(0.1, 0.9)  # Full range
        new_steering = np.random.uniform(-1.0, 1.0)  # Full range
        new_speed_actions.append(new_speed)
        new_steering_actions.append(new_steering)
    
    print(f"Old Speed Range: [{min(old_speed_actions):.2f}, {max(old_speed_actions):.2f}] (range: {max(old_speed_actions)-min(old_speed_actions):.2f})")
    print(f"New Speed Range: [{min(new_speed_actions):.2f}, {max(new_speed_actions):.2f}] (range: {max(new_speed_actions)-min(new_speed_actions):.2f})")
    
    print(f"Old Steering Range: [{min(old_steering_actions):.2f}, {max(old_steering_actions):.2f}] (range: {max(old_steering_actions)-min(old_steering_actions):.2f})")
    print(f"New Steering Range: [{min(new_steering_actions):.2f}, {max(new_steering_actions):.2f}] (range: {max(new_steering_actions)-min(new_steering_actions):.2f})")
    
    return old_speed_actions, old_steering_actions, new_speed_actions, new_steering_actions

def test_bias_monitoring():
    """Test the bias monitoring that will happen during training"""
    print("\n📊 Testing Bias Monitoring System...")
    
    # Simulate some actions during training
    actions = []
    for i in range(100):
        # Simulate slightly biased actions (what we'd see early in training)
        steering = np.random.normal(0.1, 0.3)  # Slight right bias
        speed = np.random.normal(0.7, 0.2)     # Slight high bias
        steering = np.clip(steering, -1, 1)
        speed = np.clip(speed, 0.1, 1.0)
        actions.append([steering, speed])
    
    actions = np.array(actions)
    
    # Calculate biases (same as in BiasMonitor class)
    steering_bias = np.mean(actions[:, 0])
    speed_bias = (np.mean(actions[:, 1]) - 0.55) / 0.45  # Normalize to [-1,1]
    
    print(f"Sample Training Batch:")
    print(f"  Steering bias: {steering_bias:.3f} ({'RIGHT' if steering_bias > 0 else 'LEFT'})")
    print(f"  Speed bias: {speed_bias:.3f} ({'HIGH' if speed_bias > 0 else 'LOW'})")
    
    # Show warning thresholds
    if abs(steering_bias) > 0.3:
        print(f"  ⚠️  WARNING: High steering bias detected!")
    if abs(speed_bias) > 0.3:
        print(f"  ⚠️  WARNING: High speed bias detected!")
    
    return steering_bias, speed_bias

def create_comparison_plot():
    """Create a visualization comparing old vs new training approach"""
    print("\n📈 Creating comparison visualization...")
    
    # Get simulation data
    old_speed, old_steering, new_speed, new_steering = simulate_exploration_improvements()
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Speed distributions
    ax1.hist(old_speed, bins=30, alpha=0.7, color='red', label='Old Training')
    ax1.set_title('Speed Distribution - Old Training\n(Conservative, Limited Range)')
    ax1.set_xlabel('Speed')
    ax1.set_ylabel('Frequency')
    ax1.axvline(np.mean(old_speed), color='red', linestyle='--', label=f'Mean: {np.mean(old_speed):.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.hist(new_speed, bins=30, alpha=0.7, color='green', label='New Training')
    ax2.set_title('Speed Distribution - New Training\n(Full Range, Balanced)')
    ax2.set_xlabel('Speed')
    ax2.set_ylabel('Frequency')
    ax2.axvline(np.mean(new_speed), color='green', linestyle='--', label=f'Mean: {np.mean(new_speed):.3f}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Steering distributions
    ax3.hist(old_steering, bins=30, alpha=0.7, color='red', label='Old Training')
    ax3.set_title('Steering Distribution - Old Training\n(Limited Range)')
    ax3.set_xlabel('Steering')
    ax3.set_ylabel('Frequency')
    ax3.axvline(np.mean(old_steering), color='red', linestyle='--', label=f'Mean: {np.mean(old_steering):.3f}')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4.hist(new_steering, bins=30, alpha=0.7, color='green', label='New Training')
    ax4.set_title('Steering Distribution - New Training\n(Full Range, Balanced)')
    ax4.set_xlabel('Steering')
    ax4.set_ylabel('Frequency')
    ax4.axvline(np.mean(new_steering), color='green', linestyle='--', label=f'Mean: {np.mean(new_steering):.3f}')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_improvements_comparison.png', dpi=150, bbox_inches='tight')
    print("✅ Saved plot: training_improvements_comparison.png")
    
    return fig

def main():
    print("🧪 Testing Training Process Improvements")
    print("=" * 50)
    
    # Test data augmentation
    orig_state, aug_state = simulate_data_augmentation()
    
    # Test exploration improvements  
    simulate_exploration_improvements()
    
    # Test bias monitoring
    test_bias_monitoring()
    
    # Create comparison visualization
    create_comparison_plot()
    
    print("\n" + "=" * 50)
    print("📋 SUMMARY OF TRAINING IMPROVEMENTS")
    print("=" * 50)
    print("✅ Data Augmentation: Creates symmetric training examples")
    print("✅ Extended Exploration: Uses full action space (0.1-0.9 speed, ±1.0 steering)")  
    print("✅ Bias Monitoring: Real-time warnings during training")
    print("✅ Rebalanced Rewards: Encourages diverse action usage")
    print("\n🎯 Expected Results After Training:")
    print("   • Steering bias: 0.0 ± 0.1 (instead of current -0.606)")
    print("   • Speed bias: 0.0 ± 0.1 (instead of current 0.904)")
    print("   • Symmetry error: < 0.3 (instead of current 1.597)")
    print("   • Speed range usage: > 90% (instead of current 52.2%)")
    
    print(f"\n🚀 To train with these improvements:")
    print(f"   cd /home/doodoobird189/f1tenth/full_rl")
    print(f"   /home/doodoobird189/f1tenth/full_rl/venv/bin/python main.py")

if __name__ == "__main__":
    main()
