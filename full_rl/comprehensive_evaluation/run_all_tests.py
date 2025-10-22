"""
MASTER SCRIPT: Run All Comprehensive Evaluations
Execute this script to run all tests sequentially
"""
import os
import sys
from datetime import datetime
import argparse

from config_eval import EvaluationConfig

def main():
    parser = argparse.ArgumentParser(description='Run comprehensive F1TENTH evaluation suite')
    parser.add_argument('--test', type=str, choices=['all', '1', '2', '3'],
                       default='all', help='Which test to run (default: all)')
    parser.add_argument('--episodes', type=int, default=None,
                       help='Override number of episodes per map')
    
    args = parser.parse_args()
    
    config = EvaluationConfig()
    
    if args.episodes:
        config.EPISODES_PER_MAP = args.episodes
    
    print("\n" + "="*80)
    print("COMPREHENSIVE F1TENTH EVALUATION SUITE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  TD3 Model: {config.TD3_MODEL_PATH}")
    print(f"  SAC Model: {config.SAC_MODEL_PATH}")
    print(f"  Episodes per map: {config.EPISODES_PER_MAP}")
    print(f"  Test maps: {', '.join(config.ALL_TEST_MAPS)}")
    print("="*80)
    
    start_time = datetime.now()
    
    # TEST 1: Performance Metrics
    if args.test in ['all', '1']:
        print("\n\n🚀 STARTING TEST 1: QUANTITATIVE PERFORMANCE METRICS")
        print("="*80)
        
        from test1_performance import PerformanceEvaluator
        
        evaluator = PerformanceEvaluator(config)
        test1_results = evaluator.run_all_tests()
        
        # Find the latest results file
        results_dir = config.RESULTS_DIR
        test1_files = [f for f in os.listdir(results_dir) if f.startswith('test1_performance')]
        if test1_files:
            latest_test1 = max(test1_files)
            test1_results_path = os.path.join(results_dir, latest_test1)
        else:
            test1_results_path = None
        
        print(f"\n✅ TEST 1 COMPLETE")
    else:
        test1_results_path = None
    
    # TEST 2: Robustness Tests
    if args.test in ['all', '2']:
        print("\n\n🚀 STARTING TEST 2: ROBUSTNESS AND GENERALIZATION")
        print("="*80)
        
        from test2_robustness import RobustnessEvaluator
        
        evaluator = RobustnessEvaluator(config)
        test2_results = evaluator.run_all_tests()
        
        print(f"\n✅ TEST 2 COMPLETE")
    
    # TEST 3: Visualization and Analysis
    if args.test in ['all', '3']:
        if test1_results_path is None:
            # Find latest test1 results
            results_dir = config.RESULTS_DIR
            test1_files = [f for f in os.listdir(results_dir) if f.startswith('test1_performance')]
            if test1_files:
                latest_test1 = max(test1_files)
                test1_results_path = os.path.join(results_dir, latest_test1)
            else:
                print("\n⚠️ WARNING: No Test 1 results found. Skipping Test 3.")
                test1_results_path = None
        
        if test1_results_path:
            print("\n\n🚀 STARTING TEST 3: VISUALIZATION AND ANALYSIS")
            print("="*80)
            
            from test3_visualization import VisualizationAnalyzer
            
            analyzer = VisualizationAnalyzer(config)
            analyzer.generate_comprehensive_report(test1_results_path)
            
            print(f"\n✅ TEST 3 COMPLETE")
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n\n" + "="*80)
    print("🎉 ALL TESTS COMPLETE!")
    print("="*80)
    print(f"\nTotal execution time: {duration}")
    print(f"\nResults saved to:")
    print(f"  - Results: {config.RESULTS_DIR}")
    print(f"  - Plots: {config.PLOTS_DIR}")
    print(f"  - Tables: {config.TABLES_DIR}")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
