#!/usr/bin/env python3
"""Test the map curriculum logic"""

from config import Config
import sys
import os

# Add current directory to path so we can import main functions
sys.path.append(os.path.dirname(__file__))

def get_current_map(training_episode):
    """
    Get the current map based on the curriculum phase and training episode count.
    training_episode: Episode count after exploration warmup phase.
    """
    import random
    
    if training_episode <= Config.MAP_CURRICULUM['phase1_episodes']:
        # Phase 1: Single easiest map
        return Config.MAP_CURRICULUM['phase1_maps'][0]  # Use first map instead of random for testing
    
    elif training_episode <= (Config.MAP_CURRICULUM['phase1_episodes'] + 
                             Config.MAP_CURRICULUM['phase2_episodes']):
        # Phase 2: Rotate across maps every N episodes
        phase2_start = Config.MAP_CURRICULUM['phase1_episodes']
        episodes_in_phase2 = training_episode - phase2_start
        rotation_interval = Config.MAP_CURRICULUM['phase2_rotation_interval']
        
        map_index = (episodes_in_phase2 - 1) // rotation_interval
        available_maps = Config.MAP_CURRICULUM['phase2_maps']
        selected_map = available_maps[map_index % len(available_maps)]
        return selected_map
    
    else:
        # Phase 3: Random sampling from all maps
        return Config.MAP_CURRICULUM['phase3_maps'][0]  # Use first map instead of random for testing


def test_curriculum():
    """Test the curriculum progression"""
    print("🧪 Testing Map Curriculum Logic")
    print("="*50)
    
    # Test key episodes
    test_episodes = [1, 50, 100, 200, 201, 210, 220, 230, 400, 600, 601, 800, 1000]
    
    for episode in test_episodes:
        map_name = get_current_map(episode)
        
        # Determine phase
        phase1_end = Config.MAP_CURRICULUM['phase1_episodes']
        phase2_end = phase1_end + Config.MAP_CURRICULUM['phase2_episodes']
        
        if episode <= phase1_end:
            phase = f"Phase 1 ({episode}/{phase1_end})"
        elif episode <= phase2_end:
            phase = f"Phase 2 ({episode-phase1_end}/{Config.MAP_CURRICULUM['phase2_episodes']})"
        else:
            phase = f"Phase 3 ({episode-phase2_end}+)"
        
        print(f"Episode {episode:4d}: {phase:20s} -> {map_name}")

    print("="*50)
    print("✅ Curriculum test completed!")


if __name__ == "__main__":
    test_curriculum()
