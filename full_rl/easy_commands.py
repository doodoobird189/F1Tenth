#!/usr/bin/env python3
"""
Easy Commands Script

Use this to run the bias analysis with the correct Python environment.
"""

import subprocess
import os

def run_command(description, command):
    """Run a command and show results"""
    print(f"\n🚀 {description}")
    print("=" * 50)
    print(f"Command: {command}")
    print("-" * 50)
    
    try:
        # Change to the correct directory and run command
        result = subprocess.run(command, shell=True, cwd="/home/doodoobird189/f1tenth/full_rl", 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ SUCCESS!")
            if result.stdout:
                print("Output:")
                print(result.stdout)
        else:
            print("❌ ERROR!")
            if result.stderr:
                print("Error details:")
                print(result.stderr)
    except Exception as e:
        print(f"❌ Failed to run command: {e}")

def main():
    print("TD3 Bias Testing - Easy Commands")
    print("=" * 60)
    
    # The correct python command to use
    python_cmd = "/home/doodoobird189/f1tenth/full_rl/venv/bin/python"
    
    print(f"\n📝 IMPORTANT: Always use this Python command:")
    print(f"   {python_cmd}")
    print(f"\n❌ DON'T use: python3 (uses system Python, not your venv)")
    print(f"✅ DO use: {python_cmd}")
    
    commands = [
        ("Quick bias test (30 seconds)", f"{python_cmd} simple_test.py"),
        ("Visual range test with plots", f"{python_cmd} quick_range_test_standalone.py"),
        ("Comprehensive bias analysis", f"{python_cmd} test_bias_standalone.py"),
        ("Show results summary", f"{python_cmd} show_results.py"),
    ]
    
    print(f"\n🔧 AVAILABLE COMMANDS:")
    for i, (desc, cmd) in enumerate(commands, 1):
        print(f"   {i}. {desc}")
        print(f"      {cmd}")
    
    print(f"\n🏃‍♂️ QUICK START:")
    print(f"   cd /home/doodoobird189/f1tenth/full_rl")
    print(f"   {python_cmd} simple_test.py")
    
    print(f"\n📊 TO TRAIN WITH BIAS FIXES:")
    print(f"   cd /home/doodoobird189/f1tenth/full_rl")
    print(f"   {python_cmd} main.py")
    
    print(f"\n🔍 TO CHECK FILES:")
    print(f"   ls -la *.png                    # Check for plots")
    print(f"   ls -la bias_test_results/       # Check for detailed results")
    
    # Show current status
    print(f"\n📁 CURRENT STATUS:")
    
    files_to_check = [
        ("main.py", "Fixed training script"),
        ("main_original.py", "Backup of original"),
        ("simple_test.py", "Quick bias test"),
        ("test_bias_standalone.py", "Comprehensive test"),
        ("bias_test_results/", "Results directory"),
        ("BIAS_FIXES_EXPLANATION.md", "Complete explanation"),
    ]
    
    for filename, description in files_to_check:
        filepath = f"/home/doodoobird189/f1tenth/full_rl/{filename}"
        if os.path.exists(filepath):
            print(f"   ✅ {filename:<30} - {description}")
        else:
            print(f"   ❌ {filename:<30} - {description}")

if __name__ == "__main__":
    main()
