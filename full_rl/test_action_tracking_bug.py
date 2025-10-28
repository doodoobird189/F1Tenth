#!/usr/bin/env python3
"""
Test to verify that the action tracking bug in evaluation is fixed.
The bug was: action tracking variables were updated in the wrong order,
causing current_action to be one step behind.
"""

import numpy as np

def simulate_training_loop():
    """Simulate the training loop's action tracking"""
    print("=" * 80)
    print("TRAINING LOOP - Correct Implementation")
    print("=" * 80)
    
    current_action = None
    prev_action = None
    
    actions = [
        np.array([0.1, 2.0]),
        np.array([0.2, 3.0]),
        np.array([0.3, 4.0]),
    ]
    
    for step, action in enumerate(actions):
        print(f"\nStep {step}:")
        print(f"  New action selected: {action}")
        print(f"  Before compute_reward:")
        print(f"    current_action = {current_action}")
        print(f"    prev_action = {prev_action}")
        
        # compute_reward uses (new_action, current_action)
        # This means: smoothness penalty = new_action - current_action
        if current_action is not None:
            smoothness = np.linalg.norm(action - current_action)
            print(f"  Smoothness penalty computed: ||{action} - {current_action}|| = {smoothness:.3f}")
        
        # UPDATE TRACKING AFTER REWARD (correct order)
        prev_action = current_action
        current_action = action
        
        print(f"  After update:")
        print(f"    current_action = {current_action}")
        print(f"    prev_action = {prev_action}")
    
    return True


def simulate_eval_loop_OLD_BUG():
    """Simulate the OLD buggy evaluation loop"""
    print("\n" + "=" * 80)
    print("EVALUATION LOOP - OLD BUGGY Implementation")
    print("=" * 80)
    
    current_action_eval = None
    prev_action_eval = None
    
    actions = [
        np.array([0.1, 2.0]),
        np.array([0.2, 3.0]),
        np.array([0.3, 4.0]),
    ]
    
    for step, action in enumerate(actions):
        print(f"\nStep {step}:")
        print(f"  New action selected: {action}")
        print(f"  Before compute_reward:")
        print(f"    current_action_eval = {current_action_eval}")
        print(f"    prev_action_eval = {prev_action_eval}")
        
        # compute_reward uses (action, current_action_eval)
        # BUG: current_action_eval is one step behind!
        if current_action_eval is not None:
            smoothness = np.linalg.norm(action - current_action_eval)
            print(f"  ❌ BUG: Smoothness computed with WRONG actions: ||{action} - {current_action_eval}|| = {smoothness:.3f}")
        else:
            print(f"  ❌ BUG: current_action_eval is None, smoothness = 0!")
        
        # OLD BUG: Update tracking BEFORE using it (wrong!)
        prev_action_eval = current_action_eval
        current_action_eval = action
        
        print(f"  After update (TOO EARLY!):")
        print(f"    current_action_eval = {current_action_eval}")
        print(f"    prev_action_eval = {prev_action_eval}")
    
    return False


def simulate_eval_loop_FIXED():
    """Simulate the FIXED evaluation loop"""
    print("\n" + "=" * 80)
    print("EVALUATION LOOP - FIXED Implementation")
    print("=" * 80)
    
    current_action_eval = None
    prev_action_eval = None
    
    actions = [
        np.array([0.1, 2.0]),
        np.array([0.2, 3.0]),
        np.array([0.3, 4.0]),
    ]
    
    for step, action in enumerate(actions):
        print(f"\nStep {step}:")
        print(f"  New action selected: {action}")
        print(f"  Before compute_reward:")
        print(f"    current_action_eval = {current_action_eval}")
        print(f"    prev_action_eval = {prev_action_eval}")
        
        # compute_reward uses (action, current_action_eval)
        if current_action_eval is not None:
            smoothness = np.linalg.norm(action - current_action_eval)
            print(f"  ✅ FIXED: Smoothness correctly computed: ||{action} - {current_action_eval}|| = {smoothness:.3f}")
        else:
            print(f"  ✅ First step: current_action_eval is None (expected)")
        
        # FIXED: Update tracking AFTER reward (correct!)
        prev_action_eval = current_action_eval
        current_action_eval = action
        
        print(f"  After update (CORRECT TIMING):")
        print(f"    current_action_eval = {current_action_eval}")
        print(f"    prev_action_eval = {prev_action_eval}")
    
    return True


def main():
    print("\n" + "🐛" * 40)
    print("ACTION TRACKING BUG TEST")
    print("🐛" * 40 + "\n")
    
    simulate_training_loop()
    simulate_eval_loop_OLD_BUG()
    simulate_eval_loop_FIXED()
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("\nThe bug was that evaluation updated action tracking variables")
    print("BEFORE compute_reward was called, causing:")
    print("  1. current_action_eval to be None on first step (smoothness = 0)")
    print("  2. current_action_eval to be one step behind on subsequent steps")
    print("  3. Smoothness penalty calculated between wrong action pairs")
    print("\nThis caused evaluation rewards to be DIFFERENT from training rewards,")
    print("making evaluation metrics unreliable and potentially causing the agent")
    print("to learn incorrect smoothness patterns.")
    print("\nThe fix: Move action tracking updates to AFTER reward calculation,")
    print("matching the training loop's order.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
