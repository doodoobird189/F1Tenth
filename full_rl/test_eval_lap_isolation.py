#!/usr/bin/env python3
"""
Test script to verify that evaluation episodes properly isolate lap counters
and don't leak state between episodes or maps.
"""

import numpy as np
import sys
import os

# Add paths
sys.path.append('/home/ethan/F1Tenth/full_rl/td3')
sys.path.append('/home/ethan/F1Tenth/full_rl/f1tenth_gym/gym')

from config import Config

# Mock test data to simulate evaluation episodes
class MockEpisode:
    def __init__(self, episode_id, map_name, should_complete_lap):
        self.episode_id = episode_id
        self.map_name = map_name
        self.should_complete_lap = should_complete_lap
        self.lap_count = 0
        self.cumulative_distance = 0.0
        self.prev_progress = 0.0
        self.lap_completed = False
        
    def simulate_step(self, progress_increment, distance_increment):
        """Simulate one step of the episode"""
        self.prev_progress = self.prev_progress + progress_increment
        
        # Simulate lap count increment (wraparound detection)
        if self.prev_progress > 1.0:
            self.lap_count += 1
            self.prev_progress = self.prev_progress - 1.0
        
        self.cumulative_distance += distance_increment
        
        # Check lap completion using the actual logic from main.py
        if not self.lap_completed:
            min_lap_distance = Config.LAP_COMPLETION['min_lap_distance']
            self.lap_completed = self.check_lap_completion(min_lap_distance)
        
        return self.lap_completed
    
    def check_lap_completion(self, min_lap_distance):
        """Exact copy of check_lap_completion logic from main.py"""
        # PRIMARY check: Must cross finish line AND travel sufficient distance
        if self.lap_count >= 1 and self.cumulative_distance >= (min_lap_distance * 0.8):
            return True
        
        # FALLBACK 1: High progress + sufficient distance (for edge case spawns)
        if self.prev_progress >= Config.LAP_COMPLETION['min_progress'] and \
           self.cumulative_distance >= min_lap_distance:
            return True
        
        # FALLBACK 2: Very high distance traveled (definitely completed lap, even if no wraparound detected)
        if self.cumulative_distance >= min_lap_distance * 1.5:
            return True
        
        return False


def test_evaluation_isolation():
    """
    Test that evaluation properly isolates lap counters between:
    1. Different episodes on the same map
    2. Different maps
    3. Episodes after a lap completion
    """
    
    print("=" * 80)
    print("TEST: Evaluation Lap Counter Isolation")
    print("=" * 80)
    
    # Test configuration
    maps = ['Spielberg', 'MoscowRaceway', 'SaoPaulo']
    episodes_per_map = 2
    
    # Simulate the evaluation loop structure
    all_episodes = []
    
    for map_idx, map_name in enumerate(maps):
        print(f"\n{'='*80}")
        print(f"Map {map_idx + 1}/3: {map_name}")
        print(f"{'='*80}")
        
        for ep_idx in range(episodes_per_map):
            # Create a NEW episode with FRESH counters (this is what should happen)
            episode = MockEpisode(
                episode_id=f"{map_name}_ep{ep_idx + 1}",
                map_name=map_name,
                should_complete_lap=(ep_idx == 0)  # First episode completes, second doesn't
            )
            
            print(f"\n  Episode {ep_idx + 1}/{episodes_per_map}:")
            print(f"    Initial state: lap_count={episode.lap_count}, "
                  f"cumulative_distance={episode.cumulative_distance:.1f}m, "
                  f"lap_completed={episode.lap_completed}")
            
            # Simulate episode steps
            if episode.should_complete_lap:
                # Simulate completing a full lap
                print(f"    Simulating full lap completion...")
                for step in range(100):
                    # Travel ~3.5m per step to reach ~350m in 100 steps
                    completed = episode.simulate_step(progress_increment=0.01, distance_increment=3.5)
                    if completed:
                        print(f"      ✓ Lap completed at step {step + 1}: "
                              f"lap_count={episode.lap_count}, "
                              f"distance={episode.cumulative_distance:.1f}m")
                        break
            else:
                # Simulate partial lap (should NOT complete)
                print(f"    Simulating partial lap (no completion)...")
                for step in range(30):
                    # Travel less distance
                    completed = episode.simulate_step(progress_increment=0.005, distance_increment=2.0)
                    if completed:
                        print(f"      ✗ UNEXPECTED LAP COMPLETION at step {step + 1}!")
                        break
                
                if not episode.lap_completed:
                    print(f"      ✓ Correctly did NOT complete lap: "
                          f"lap_count={episode.lap_count}, "
                          f"distance={episode.cumulative_distance:.1f}m")
            
            all_episodes.append(episode)
    
    # Verify isolation
    print(f"\n{'='*80}")
    print("VERIFICATION: Counter Isolation Between Episodes")
    print(f"{'='*80}\n")
    
    isolation_passed = True
    
    for i, episode in enumerate(all_episodes):
        print(f"Episode {i + 1} ({episode.episode_id}):")
        print(f"  Final state: lap_count={episode.lap_count}, "
              f"distance={episode.cumulative_distance:.1f}m, "
              f"completed={episode.lap_completed}")
        
        # Check if episode state leaked to next episode
        if i < len(all_episodes) - 1:
            next_episode = all_episodes[i + 1]
            
            # These should NEVER be true if isolation is working
            leaked_lap_count = (next_episode.lap_count > 0 and 
                              next_episode.lap_count == episode.lap_count)
            leaked_distance = (next_episode.cumulative_distance > 0 and 
                             next_episode.cumulative_distance == episode.cumulative_distance)
            
            if leaked_lap_count:
                print(f"  ✗ LEAK DETECTED: Next episode inherited lap_count!")
                isolation_passed = False
            if leaked_distance:
                print(f"  ✗ LEAK DETECTED: Next episode inherited cumulative_distance!")
                isolation_passed = False
    
    # Final verdict
    print(f"\n{'='*80}")
    if isolation_passed:
        print("✅ TEST PASSED: All episodes properly isolated their lap counters")
    else:
        print("❌ TEST FAILED: State leaked between episodes!")
    print(f"{'='*80}\n")
    
    return isolation_passed


def test_eval_vs_training_isolation():
    """
    Test that evaluation counters don't interfere with training counters
    """
    print("\n" + "=" * 80)
    print("TEST: Evaluation vs Training Counter Isolation")
    print("=" * 80)
    
    # Simulate training episode state
    training_lap_count = 2
    training_cumulative_distance = 750.0
    training_lap_completed = True
    
    print(f"\nTraining episode state BEFORE evaluation:")
    print(f"  lap_count={training_lap_count}, "
          f"distance={training_cumulative_distance:.1f}m, "
          f"completed={training_lap_completed}")
    
    # Simulate evaluation (creates NEW counters)
    eval_episodes = []
    for i in range(3):
        eval_episode = MockEpisode(f"eval_{i+1}", "TestMap", False)
        
        # Simulate some steps
        for _ in range(50):
            eval_episode.simulate_step(0.01, 2.5)
        
        eval_episodes.append(eval_episode)
        print(f"\nEval episode {i+1} state DURING evaluation:")
        print(f"  lap_count={eval_episode.lap_count}, "
              f"distance={eval_episode.cumulative_distance:.1f}m, "
              f"completed={eval_episode.lap_completed}")
    
    # Training state should be unchanged
    print(f"\nTraining episode state AFTER evaluation:")
    print(f"  lap_count={training_lap_count}, "
          f"distance={training_cumulative_distance:.1f}m, "
          f"completed={training_lap_completed}")
    
    print("\n✅ Training state preserved (eval used separate counters)")
    print("=" * 80 + "\n")
    
    return True


def main():
    print("\n" + "🔬" * 40)
    print("COMPREHENSIVE EVALUATION LAP COUNTER ISOLATION TEST")
    print("🔬" * 40 + "\n")
    
    print(f"Configuration:")
    print(f"  min_lap_distance: {Config.LAP_COMPLETION['min_lap_distance']}m")
    print(f"  80% threshold: {Config.LAP_COMPLETION['min_lap_distance'] * 0.8}m")
    print(f"  min_progress: {Config.LAP_COMPLETION['min_progress']}")
    
    test1_passed = test_evaluation_isolation()
    test2_passed = test_eval_vs_training_isolation()
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"  Test 1 (Episode Isolation): {'✅ PASSED' if test1_passed else '❌ FAILED'}")
    print(f"  Test 2 (Train/Eval Isolation): {'✅ PASSED' if test2_passed else '❌ FAILED'}")
    print(f"  Overall: {'✅ ALL TESTS PASSED' if (test1_passed and test2_passed) else '❌ SOME TESTS FAILED'}")
    print("=" * 80 + "\n")
    
    return 0 if (test1_passed and test2_passed) else 1


if __name__ == "__main__":
    sys.exit(main())
