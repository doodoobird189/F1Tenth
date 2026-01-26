"""
EXAMPLE: Quick demonstration of the evaluation suite
Run this to see a simple example with minimal episodes
Comparing two SAC models: checkpoint 1000 (labeled as TD3) vs checkpoint 1050 (labeled as SAC)
"""
import sys
import os

# Update configuration for quick demo
from config_eval import EvaluationConfig

# Override for quick demo
config = EvaluationConfig()
config.EPISODES_PER_MAP = 2  # Only 2 episodes for quick demo
config.ALL_TEST_MAPS = ["BrandsHatch"]  # Only test BrandsHatch (IMS is first in training but might not have raceline)

print("\n" + "="*80)
print("QUICK DEMO - Comprehensive F1TENTH Evaluation")
print("Comparing SAC Checkpoint 1000 (labeled as TD3) vs 1050 (labeled as SAC)")
print("="*80)
print(f"\n This is a quick demo with minimal episodes")
print(f"   Episodes per map: {config.EPISODES_PER_MAP}")
print(f"   Maps tested: {config.ALL_TEST_MAPS}")
print(f"\n   For full evaluation, run: python3 run_all_tests.py")
print("="*80)

# Run Test 1 only
print("\n\nRunning Test 1: Performance Metrics (Demo)")
print("="*80)

from test1_performance import PerformanceEvaluator

evaluator = PerformanceEvaluator(config)

# Test only SAC checkpoints (labeled as TD3 and SAC)
print("\nTesting SAC checkpoint 1000 (labeled as TD3) and SAC checkpoint 1050...")
print("   (FTG and PP skipped for demo - uncomment to include)")

all_results = {
    'TD3': {},  # This is actually SAC checkpoint 1000
    'SAC': {},  # This is SAC checkpoint 1050
    'FTG': {},  # Will be empty
    'PP': {}    # Will be empty
}

map_name = "BrandsHatch"

try:
    print(f"\n{'='*80}")
    print(f"Testing SAC checkpoint 1000 (labeled as TD3) on {map_name}")
    print(f"{'='*80}")
    all_results['TD3'][map_name] = evaluator.evaluate_td3(map_name, config.EPISODES_PER_MAP)
    
    print(f"\n{'='*80}")
    print(f"Testing SAC checkpoint 1050 (labeled as SAC) on {map_name}")
    print(f"{'='*80}")
    all_results['SAC'][map_name] = evaluator.evaluate_sac(map_name, config.EPISODES_PER_MAP)
    
    # Uncomment to test baselines (takes longer)
    # print(f"\n{'='*80}")
    # print(f"Testing Follow-the-Gap on {map_name}")
    # print(f"{'='*80}")
    # all_results['FTG'][map_name] = evaluator.evaluate_ftg(map_name, config.EPISODES_PER_MAP)
    
    # print(f"\n{'='*80}")
    # print(f"Testing Pure Pursuit on {map_name}")
    # print(f"{'='*80}")
    # all_results['PP'][map_name] = evaluator.evaluate_pp(map_name, config.EPISODES_PER_MAP)
    
    # Quick results summary
    print("\n\n" + "="*80)
    print("DEMO RESULTS SUMMARY")
    print("="*80)
    
    for algo in ['TD3', 'SAC']:
        if map_name in all_results[algo] and all_results[algo][map_name]:
            data = all_results[algo][map_name]
            label = "SAC checkpoint 1000" if algo == 'TD3' else "SAC checkpoint 1050"
            print(f"\n{algo} ({label}):")
            print(f"  Average Lap Time: {sum(data['lap_times'])/len(data['lap_times']):.2f} s")
            print(f"  Success Rate: {sum(data['success'])/len(data['success'])*100:.1f}%")
            print(f"  Collisions: {sum(data['collisions'])}")
            print(f"  Average Speed: {sum(data['mean_speeds'])/len(data['mean_speeds']):.2f} m/s")
    
    print("\n" + "="*80)
    print("DEMO COMPLETE!")
    print("="*80)
    print("\nTo run the full comprehensive evaluation with all algorithms and maps:")
    print("  python3 run_all_tests.py")
    print("\nTo customize settings, edit config_eval.py")
    print("="*80 + "\n")

except Exception as e:
    print(f"\nDemo failed with error: {e}")
    print(f"\nTroubleshooting:")
    print(f"  1. Check that model paths in config_eval.py are correct")
    print(f"  2. Ensure you're in the comprehensive_evaluation directory")
    print(f"  3. Verify all dependencies are installed")
    import traceback
    traceback.print_exc()
