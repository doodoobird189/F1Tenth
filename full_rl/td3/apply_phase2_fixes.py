#!/usr/bin/env python3
"""
Phase 2 Hyperparameter Fixes - Fine-tuning for Q-value stability
Applies recommended changes based on latest training analysis
"""

import os
import shutil
from datetime import datetime

def backup_config():
    """Create a timestamped backup of the current config"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"config_backup_phase2_{timestamp}.py"
    shutil.copy("config.py", backup_name)
    print(f"✅ Backed up config.py to {backup_name}")
    return backup_name

def apply_option1():
    """Apply Option 1: Conservative fixes (recommended)"""
    with open("config.py", "r") as f:
        lines = f.readlines()
    
    changes_made = []
    
    for i, line in enumerate(lines):
        # Fix CRITIC_LR
        if "CRITIC_LR = 3e-4" in line:
            lines[i] = "    CRITIC_LR = 2e-4     # reduced from 3e-4 (Phase 2 fix for Q-value stability)\n"
            changes_made.append("CRITIC_LR: 3e-4 → 2e-4")
        
        # Fix TAU
        if "TAU = 0.01" in line and "# soft update" in line:
            lines[i] = "    TAU = 0.015          # increased from 0.01 (Phase 2 fix for better target tracking)\n"
            changes_made.append("TAU: 0.01 → 0.015")
    
    with open("config.py", "w") as f:
        f.writelines(lines)
    
    return changes_made

def apply_option2():
    """Apply Option 2: Moderate fixes (if Option 1 insufficient)"""
    with open("config.py", "r") as f:
        lines = f.readlines()
    
    changes_made = []
    
    for i, line in enumerate(lines):
        # Fix CRITIC_LR
        if "CRITIC_LR" in line and "=" in line:
            lines[i] = "    CRITIC_LR = 1.5e-4   # reduced to 1.5e-4 (Phase 2 Option 2)\n"
            changes_made.append("CRITIC_LR: → 1.5e-4")
        
        # Fix TAU  
        if "TAU" in line and "=" in line and "# soft" in line:
            lines[i] = "    TAU = 0.02           # increased to 0.02 (Phase 2 Option 2)\n"
            changes_made.append("TAU: → 0.02")
        
        # Fix GAMMA
        if "GAMMA = 0.99" in line:
            lines[i] = "    GAMMA = 0.98         # reduced from 0.99 (Phase 2 Option 2)\n"
            changes_made.append("GAMMA: 0.99 → 0.98")
    
    with open("config.py", "w") as f:
        f.writelines(lines)
    
    return changes_made

def apply_option3():
    """Apply Option 3: Aggressive fixes (last resort)"""
    with open("config.py", "r") as f:
        lines = f.readlines()
    
    changes_made = []
    
    for i, line in enumerate(lines):
        # Fix CRITIC_LR
        if "CRITIC_LR" in line and "=" in line:
            lines[i] = "    CRITIC_LR = 1e-4     # reduced to 1e-4 (Phase 2 Option 3)\n"
            changes_made.append("CRITIC_LR: → 1e-4")
        
        # Fix ACTOR_LR
        if "ACTOR_LR = 5e-5" in line:
            lines[i] = "    ACTOR_LR = 3e-5      # reduced from 5e-5 (Phase 2 Option 3)\n"
            changes_made.append("ACTOR_LR: 5e-5 → 3e-5")
        
        # Fix TAU
        if "TAU" in line and "=" in line and "# soft" in line:
            lines[i] = "    TAU = 0.02           # increased to 0.02 (Phase 2 Option 3)\n"
            changes_made.append("TAU: → 0.02")
        
        # Fix GAMMA
        if "GAMMA = 0.99" in line:
            lines[i] = "    GAMMA = 0.97         # reduced from 0.99 (Phase 2 Option 3)\n"
            changes_made.append("GAMMA: 0.99 → 0.97")
        
        # Fix BATCH_SIZE
        if "BATCH_SIZE = 256" in line:
            lines[i] = "    BATCH_SIZE = 512     # increased from 256 (Phase 2 Option 3)\n"
            changes_made.append("BATCH_SIZE: 256 → 512")
    
    with open("config.py", "w") as f:
        f.writelines(lines)
    
    return changes_made

def print_summary(backup_file, changes, option_num):
    """Print a summary of changes made"""
    print("\n" + "="*80)
    print(f"PHASE 2 HYPERPARAMETER FIXES APPLIED (OPTION {option_num})")
    print("="*80)
    print(f"\n📁 Backup saved: {backup_file}")
    print("\n🔧 Changes made:")
    for change in changes:
        print(f"   ✅ {change}")
    
    print("\n" + "="*80)
    print("WHAT TO EXPECT:")
    print("="*80)
    
    if option_num == 1:
        print("\n✅ With Option 1 (Conservative):")
        print("   • Q-value growth should drop from 2.93 to ~1.5-2.0 per 1k steps")
        print("   • TD error should start decreasing or stay very stable")
        print("   • Q-value uncertainty should stop increasing")
        print("   • Learning curve should become smoother")
        print("\n📊 Timeline:")
        print("   • See improvements: 50-100 episodes")
        print("   • Confirm stabilization: 200 episodes")
        print("   • Full convergence: 400-500 episodes")
    
    elif option_num == 2:
        print("\n✅ With Option 2 (Moderate):")
        print("   • More aggressive Q-value growth reduction")
        print("   • Faster target network tracking")
        print("   • Reduced bootstrapping error (lower gamma)")
        print("   • Very stable learning, possibly slower initially")
    
    elif option_num == 3:
        print("\n✅ With Option 3 (Aggressive):")
        print("   • Maximum stability")
        print("   • Slowest learning but most conservative")
        print("   • Use only if Options 1 & 2 failed")
    
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("\n1. Review the changes in config.py")
    print("   $ grep -E '(CRITIC_LR|ACTOR_LR|TAU|GAMMA)' config.py")
    
    print("\n2. Decide: Continue or Restart?")
    print("   • If <300 episodes: CONTINUE current training")
    print("   • If >500 episodes: RESTART for clean slate")
    print("   • If 300-500: Your choice")
    
    print("\n3. Start/Continue training:")
    print("   $ python3 main.py")
    
    print("\n4. Monitor progress in TensorBoard:")
    print("   $ tensorboard --logdir=data/logs")
    print("   Watch: Critic/Q1_Mean, Critic/TD_Error, Critic/Q1_Std")
    
    print("\n5. Check success criteria after 100 episodes:")
    print("   ✓ Q-value growth <1.5 per 1k steps")
    print("   ✓ TD error stable or decreasing")
    print("   ✓ Q1_Std not increasing")
    print("   ✓ Smoother episode rewards")
    
    print("\n" + "="*80)
    print("MONITORING TIPS:")
    print("="*80)
    print("\n📈 Key metrics to watch:")
    print("   • Critic/Q1_Mean - Should grow slower now")
    print("   • Critic/TD_Error - Should flatten or decrease")
    print("   • Critic/Q1_Std - Should stop increasing")
    print("   • Episode/Reward - Should show smoother upward trend")
    
    print("\n⚠️  Warning signs (if you see these after 100 episodes):")
    print("   • Q-values still growing >2.0 per 1k steps → Try Option 2")
    print("   • Q-values dropping significantly → Try Option 3 or revert")
    print("   • Learning very slow, no progress → May have overcorrected")
    
    print("\n✅ Good signs (what you want to see):")
    print("   • Q-value growth 1.0-1.5 per 1k steps")
    print("   • TD error stable around 0.08-0.12")
    print("   • Rewards increasing with less variance")
    print("   • Std dev bands narrowing over time")
    
    print("\n" + "="*80)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Apply Phase 2 TD3 hyperparameter fixes for Q-value stability"
    )
    parser.add_argument(
        "--option", 
        type=int, 
        choices=[1, 2, 3], 
        default=1,
        help="Which option to apply: 1=Conservative (recommended), 2=Moderate, 3=Aggressive"
    )
    args = parser.parse_args()
    
    option_names = {
        1: "Conservative (Recommended)",
        2: "Moderate",
        3: "Aggressive"
    }
    
    print("="*80)
    print("TD3 PHASE 2 HYPERPARAMETER FIX UTILITY")
    print("="*80)
    print(f"\nSelected Option: {args.option} - {option_names[args.option]}")
    
    print("\n📊 Current Issue:")
    print("   • Q-value growth: 2.93 per 1k steps (target: <1.5)")
    print("   • Q-value uncertainty increasing (should decrease)")
    print("   • TD Error/Critic Loss correlation: 0.93 (still high)")
    
    print(f"\n🔧 Option {args.option} will change:")
    if args.option == 1:
        print("   • CRITIC_LR: 3e-4 → 2e-4")
        print("   • TAU: 0.01 → 0.015")
    elif args.option == 2:
        print("   • CRITIC_LR: 3e-4 → 1.5e-4")
        print("   • TAU: 0.01 → 0.02")
        print("   • GAMMA: 0.99 → 0.98")
    elif args.option == 3:
        print("   • CRITIC_LR: 3e-4 → 1e-4")
        print("   • ACTOR_LR: 5e-5 → 3e-5")
        print("   • TAU: 0.01 → 0.02")
        print("   • GAMMA: 0.99 → 0.97")
        print("   • BATCH_SIZE: 256 → 512")
    
    response = input("\nProceed? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("❌ Aborted. No changes made.")
        return
    
    # Apply the fixes
    backup_file = backup_config()
    
    if args.option == 1:
        changes = apply_option1()
    elif args.option == 2:
        changes = apply_option2()
    elif args.option == 3:
        changes = apply_option3()
    
    if not changes:
        print("\n⚠️  No changes detected. Config may already be updated or format changed.")
        print("   Please manually verify config.py")
        return
    
    print_summary(backup_file, changes, args.option)

if __name__ == "__main__":
    main()
