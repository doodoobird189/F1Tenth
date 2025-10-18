#!/usr/bin/env python3
"""
Master script to collect trajectories from all algorithms and generate visualizations
Author: Ethan
"""

import os
import sys
import subprocess
import time

def run_script(script_path, description):
    """Run a Python script and handle errors"""
    print(f"\n🚀 Running {description}...")
    print("=" * 60)
    
    try:
        # Change to script directory
        script_dir = os.path.dirname(script_path)
        script_name = os.path.basename(script_path)
        
        if script_dir:
            original_cwd = os.getcwd()
            os.chdir(script_dir)
        
        # Run the script
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, timeout=300)  # 5 min timeout
        
        if script_dir:
            os.chdir(original_cwd)
        
        if result.returncode == 0:
            print(f"✅ {description} completed successfully!")
            print("Output:", result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        else:
            print(f"❌ {description} failed!")
            print("Error:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} timed out (5 minutes)")
        return False
    except Exception as e:
        print(f"💥 Error running {description}: {e}")
        return False
    
    return True

def main():
    """Main function to collect all trajectories and generate visualizations"""
    print("🏁 F1TENTH Trajectory Collection & Visualization Pipeline")
    print("=" * 70)
    
    base_dir = "/home/ethan/F1Tenth/full_rl"
    
    # Define scripts to run
    scripts = [
        (os.path.join(base_dir, "test_td3_trajectory.py"), "TD3 Trajectory Collection"),
        (os.path.join(base_dir, "test_sac_trajectory.py"), "SAC Trajectory Collection"),
        (os.path.join(base_dir, "test_purepursuit_trajectory.py"), "Pure Pursuit Trajectory Collection"),
        (os.path.join(base_dir, "test_followthegap_trajectory.py"), "Follow the Gap Trajectory Collection"),
        (os.path.join(base_dir, "visualize_trajectories.py"), "Trajectory Visualization Generation")
    ]
    
    # Track success/failure
    results = {}
    start_time = time.time()
    
    # Run each script
    for script_path, description in scripts:
        if os.path.exists(script_path):
            success = run_script(script_path, description)
            results[description] = success
            
            if success:
                print(f"✅ {description} - SUCCESS")
            else:
                print(f"❌ {description} - FAILED")
                # Continue with other scripts even if one fails
        else:
            print(f"⚠️ Script not found: {script_path}")
            results[description] = False
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 TRAJECTORY COLLECTION SUMMARY")
    print("=" * 70)
    
    for description, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{description:.<50} {status}")
    
    total_time = time.time() - start_time
    success_count = sum(results.values())
    total_count = len(results)
    
    print(f"\n⏱️  Total execution time: {total_time:.1f} seconds")
    print(f"📈 Success rate: {success_count}/{total_count} ({100*success_count/total_count:.1f}%)")
    
    if success_count == total_count:
        print("\n🎉 All trajectory collection and visualization completed successfully!")
        print("📁 Check the following directories for output:")
        print("   • ./trajectory_logs/ - for CSV trajectory data")
        print("   • ./trajectory_plots/ - for visualization images")
    else:
        print(f"\n⚠️ {total_count - success_count} script(s) failed. Check error messages above.")
    
    print("\n🏆 Trajectory collection pipeline complete!")

if __name__ == "__main__":
    main()
