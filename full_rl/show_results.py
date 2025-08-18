#!/usr/bin/env python3
"""
Bias Analysis Results Summary

Load and display key findings from the bias analysis data.
"""

import numpy as np
import os

def load_and_summarize_results():
    """Load saved bias analysis data and provide summary"""
    
    print("TD3 BIAS ANALYSIS RESULTS SUMMARY")
    print("=" * 50)
    
    # Check for saved data
    data_file = "bias_test_results/comprehensive_bias_data.npz"
    
    if os.path.exists(data_file):
        print("✅ Loading saved bias analysis data...")
        
        # Load the data
        data = np.load(data_file)
        
        steering = data['steering']
        speed = data['speed']
        symmetry_diffs = data['symmetry_diffs']
        
        print(f"📊 Analyzed {len(steering)} action samples")
        
        print("\n1. ACTION RANGE ANALYSIS")
        print("-" * 30)
        
        # Steering analysis
        print("STEERING:")
        print(f"  Range: [{np.min(steering):.4f}, {np.max(steering):.4f}]")
        print(f"  Expected: [-1.0000, 1.0000]")
        print(f"  Mean: {np.mean(steering):.4f}")
        print(f"  Std: {np.std(steering):.4f}")
        
        steering_util = (np.max(steering) - np.min(steering)) / 2.0
        print(f"  Range utilization: {steering_util:.1%}")
        
        # Speed analysis  
        print("\nSPEED:")
        print(f"  Range: [{np.min(speed):.4f}, {np.max(speed):.4f}]")
        print(f"  Expected: [0.1000, 1.0000]")
        print(f"  Mean: {np.mean(speed):.4f}")
        print(f"  Std: {np.std(speed):.4f}")
        
        speed_util = (np.max(speed) - np.min(speed)) / 0.9
        print(f"  Range utilization: {speed_util:.1%}")
        
        print("\n2. BIAS DETECTION")
        print("-" * 20)
        
        # Steering bias
        steering_bias = np.mean(steering)
        if abs(steering_bias) > 0.1:
            direction = "RIGHT" if steering_bias > 0 else "LEFT"
            print(f"⚠️  STEERING BIAS: {direction} ({steering_bias:.4f})")
        else:
            print(f"✅ Steering bias: MINIMAL ({steering_bias:.4f})")
        
        # Speed bias
        expected_speed_center = 0.55
        speed_bias = np.mean(speed) - expected_speed_center
        if abs(speed_bias) > 0.1:
            direction = "HIGH" if speed_bias > 0 else "LOW"
            print(f"⚠️  SPEED BIAS: {direction} ({np.mean(speed):.4f})")
        else:
            print(f"✅ Speed bias: MINIMAL ({np.mean(speed):.4f})")
        
        # Symmetry analysis
        avg_symmetry_error = np.mean(np.abs(symmetry_diffs))
        if avg_symmetry_error > 0.1:
            print(f"⚠️  SYMMETRY: POOR ({avg_symmetry_error:.4f})")
        else:
            print(f"✅ Symmetry: GOOD ({avg_symmetry_error:.4f})")
        
        # Range utilization
        min_util = min(steering_util, speed_util)
        if min_util < 0.8:
            print(f"⚠️  RANGE COVERAGE: LOW ({min_util:.1%})")
        else:
            print(f"✅ Range coverage: GOOD ({min_util:.1%})")
        
        print("\n3. OVERALL ASSESSMENT")
        print("-" * 25)
        
        issues = []
        if abs(steering_bias) > 0.1:
            issues.append("Steering bias")
        if abs(speed_bias) > 0.1:
            issues.append("Speed bias")
        if avg_symmetry_error > 0.1:
            issues.append("Poor symmetry")
        if min_util < 0.8:
            issues.append("Low range coverage")
        
        if issues:
            print(f"⚠️  Issues found: {', '.join(issues)}")
            print("\n💡 Recommendations:")
            if "Steering bias" in issues:
                print("  • Balance training data for left/right scenarios")
            if "Speed bias" in issues:
                print("  • Review speed reward structure")
            if "Poor symmetry" in issues:
                print("  • Add data augmentation with mirrored states")
            if "Low range coverage" in issues:
                print("  • Increase exploration during training")
        else:
            print("✅ No major issues detected!")
            print("💡 Your TD3 agent shows good action characteristics")
        
        print(f"\n📊 Detailed visualizations: bias_test_results/comprehensive_bias_analysis.png")
        print(f"📊 Quick overview: quick_action_range_test.png")
        
    else:
        print("❌ No bias analysis data found.")
        print("Run: python test_bias_standalone.py")
    
    print("\n" + "=" * 50)

def show_file_info():
    """Show information about generated files"""
    print("\nGENERATED FILES:")
    print("-" * 20)
    
    files_to_check = [
        ("quick_action_range_test.png", "Quick visual overview"),
        ("bias_test_results/comprehensive_bias_analysis.png", "Detailed analysis plots"),
        ("bias_test_results/comprehensive_bias_data.npz", "Raw analysis data"),
        ("simple_test.py", "Simple testing script"),
        ("quick_range_test_standalone.py", "Quick visual test"),
        ("test_bias_standalone.py", "Comprehensive analysis"),
        ("actor_analysis.py", "Network-level analysis"),
        ("BIAS_TESTING_README.md", "Documentation")
    ]
    
    for filename, description in files_to_check:
        if os.path.exists(filename):
            size = os.path.getsize(filename)
            if size > 1024*1024:
                size_str = f"{size/(1024*1024):.1f}MB"
            elif size > 1024:
                size_str = f"{size/1024:.1f}KB"
            else:
                size_str = f"{size}B"
            print(f"✅ {filename:<45} ({size_str}) - {description}")
        else:
            print(f"❌ {filename:<45} - {description}")

if __name__ == "__main__":
    load_and_summarize_results()
    show_file_info()
    
    print("\n🚀 USAGE TIPS:")
    print("  • Run 'python simple_test.py' for quick diagnosis")
    print("  • Run 'python quick_range_test_standalone.py' for visual overview")  
    print("  • Run 'python test_bias_standalone.py' for comprehensive analysis")
    print("  • Check .png files for visualizations")
    print("  • Use these scripts to monitor bias during training!")
