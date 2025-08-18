#!/usr/bin/env python3
"""
Simple test to verify the actor network without complex dependencies
"""

import numpy as np
import torch
from model import Actor

def simple_actor_test():
    """Simple test of actor network output ranges"""
    print("Simple Actor Test")
    print("=" * 30)
    
    # Create actor
    state_dim = 1080
    action_dim = 2
    max_action = 1.0
    
    actor = Actor(state_dim, action_dim, max_action)
    actor.eval()
    
    print(f"Actor: {state_dim} -> {action_dim} (max_action={max_action})")
    
    # Test with various inputs
    test_cases = [
        ("Random normal", np.random.normal(3.0, 1.5, (1000, state_dim))),
        ("All close", np.full((1000, state_dim), 0.2)),
        ("All far", np.full((1000, state_dim), 8.0)),
        ("Random uniform", np.random.uniform(0.1, 10.0, (1000, state_dim))),
    ]
    
    all_steering = []
    all_speed = []
    
    with torch.no_grad():
        for test_name, states in test_cases:
            states = np.clip(states, 0.01, 10.0)
            states_tensor = torch.FloatTensor(states)
            actions = actor(states_tensor).numpy()
            
            steering = actions[:, 0]
            speed = actions[:, 1]
            
            all_steering.extend(steering)
            all_speed.extend(speed)
            
            print(f"{test_name:15}: Steering [{np.min(steering):.3f}, {np.max(steering):.3f}] "
                  f"(μ={np.mean(steering):.3f}) | Speed [{np.min(speed):.3f}, {np.max(speed):.3f}] "
                  f"(μ={np.mean(speed):.3f})")
    
    all_steering = np.array(all_steering)
    all_speed = np.array(all_speed)
    
    print("\nOVERALL RESULTS:")
    print(f"Steering range: [{np.min(all_steering):.4f}, {np.max(all_steering):.4f}]")
    print(f"Expected:       [-1.0000, 1.0000]")
    print(f"Speed range:    [{np.min(all_speed):.4f}, {np.max(all_speed):.4f}]")
    print(f"Expected:       [0.1000, 1.0000]")
    
    # Calculate utilization
    steering_util = (np.max(all_steering) - np.min(all_steering)) / 2.0
    speed_util = (np.max(all_speed) - np.min(all_speed)) / 0.9
    
    print(f"\nRange Utilization:")
    print(f"Steering: {steering_util:.1%}")
    print(f"Speed:    {speed_util:.1%}")
    
    # Check for bias
    steering_bias = np.mean(all_steering)
    speed_bias = np.mean(all_speed)
    
    print(f"\nBias Analysis:")
    print(f"Steering bias: {steering_bias:.4f} ({'RIGHT' if steering_bias > 0.05 else 'LEFT' if steering_bias < -0.05 else 'MINIMAL'})")
    print(f"Speed bias:    {speed_bias:.4f} ({'HIGH' if speed_bias > 0.6 else 'LOW' if speed_bias < 0.5 else 'NORMAL'})")
    
    # Simple symmetry test
    print(f"\nSymmetry Test:")
    symmetry_errors = []
    with torch.no_grad():
        for _ in range(100):
            state = np.random.uniform(0.5, 5.0, state_dim)
            mirrored = np.flip(state).copy()  # Add .copy() to fix stride issue
            
            action1 = actor(torch.FloatTensor(state.reshape(1, -1))).numpy().flatten()
            action2 = actor(torch.FloatTensor(mirrored.reshape(1, -1))).numpy().flatten()
            
            # Steering should be opposite for mirrored states
            symmetry_error = action1[0] + action2[0]
            symmetry_errors.append(abs(symmetry_error))
    
    avg_symmetry_error = np.mean(symmetry_errors)
    print(f"Average symmetry error: {avg_symmetry_error:.6f}")
    print(f"Symmetry quality: {'GOOD' if avg_symmetry_error < 0.1 else 'POOR'}")
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    
    issues = []
    if steering_util < 0.8:
        issues.append(f"Low steering range utilization ({steering_util:.1%})")
    if speed_util < 0.8:
        issues.append(f"Low speed range utilization ({speed_util:.1%})")
    if abs(steering_bias) > 0.1:
        issues.append(f"Significant steering bias ({steering_bias:.3f})")
    if abs(speed_bias - 0.55) > 0.15:
        issues.append(f"Significant speed bias ({speed_bias:.3f})")
    if avg_symmetry_error > 0.1:
        issues.append(f"Poor symmetry ({avg_symmetry_error:.3f})")
    
    if issues:
        print("⚠️  Issues detected:")
        for issue in issues:
            print(f"   • {issue}")
    else:
        print("✅ No major issues detected!")
    
    print("\nFor detailed analysis with visualizations, run:")
    print("  python test_bias.py       (comprehensive)")
    print("  python quick_range_test.py (with plots)")
    print("  python actor_analysis.py  (network-level)")

if __name__ == "__main__":
    simple_actor_test()
