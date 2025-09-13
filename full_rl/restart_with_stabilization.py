#!/usr/bin/env python3
"""
Quick restart script with TD error stabilization fixes
"""

import os
import sys
import time

def main():
    print("🚨 Detected TD Error Escalation - Implementing Stabilization Fixes")
    print("📊 Current status: TD error increased from ~0.27 to ~0.38")
    print("🛠️ Fixes applied:")
    print("   ✅ Reduced gradient clipping to 0.5 (from 1.0)")
    print("   ✅ Dynamic learning rate reduction after step 20000")
    print("   ✅ Q-value regularization to prevent overestimation")
    print("   ✅ Enhanced monitoring and warnings")
    
    print("\n⚠️  The current training session needs to be restarted to apply these fixes.")
    print("💡 The fixes will:")
    print("   - Prevent TD error explosion through aggressive gradient clipping")
    print("   - Reduce learning rates dynamically (50% reduction after step 20k, 70% after step 20k)")
    print("   - Add Q-value regularization to combat overestimation")
    print("   - Maintain all existing PER and speed enhancements")
    
    choice = input("\n🔄 Would you like to restart training with stabilization fixes? (y/n): ")
    
    if choice.lower().startswith('y'):
        print("🔄 Restarting training with stabilization fixes...")
        
        # Change to the correct directory
        os.chdir('/home/ethan/F1Tenth/full_rl')
        
        # Load the environment and restart main.py
        cmd = "source venv/bin/activate && python3 main.py"
        print(f"🚀 Executing: {cmd}")
        
        # Execute the command
        os.system(cmd)
    else:
        print("❌ Training restart cancelled. Fixes are ready when you decide to restart.")
        print("📝 Note: Current fixes will only take effect after restarting the training process.")

if __name__ == "__main__":
    main()
