#!/usr/bin/env python3
"""
Automated script to apply recommended hyperparameter fixes to config.py
Creates a backup before modifying.
"""

import os
import shutil
from datetime import datetime

def backup_config():
    """Create a timestamped backup of the current config"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"config_backup_{timestamp}.py"
    shutil.copy("config.py", backup_name)
    print(f"✅ Backed up config.py to {backup_name}")
    return backup_name

def apply_fixes(conservative=True):
    """
    Apply recommended hyperparameter fixes to config.py
    
    Args:
        conservative (bool): If True, uses more conservative settings (recommended for first try)
    """
    
    with open("config.py", "r") as f:
        lines = f.readlines()
    
    changes_made = []
    
    for i, line in enumerate(lines):
        # Fix GAMMA (optional - only if conservative)
        if "GAMMA = 0.99" in line and not conservative:
            lines[i] = "    GAMMA = 0.98          # reduced from 0.99 to reduce Q-value overestimation\n"
            changes_made.append("GAMMA: 0.99 → 0.98")
        
        # Fix TAU (CRITICAL)
        if "TAU = 0.005" in line:
            lines[i] = "    TAU = 0.01           # increased from 0.005 for faster target tracking\n"
            changes_made.append("TAU: 0.005 → 0.01")
        
        # Fix ACTOR_LR (conservative option)
        if "ACTOR_LR = 1e-4" in line and conservative:
            lines[i] = "    ACTOR_LR = 5e-5      # reduced from 1e-4 for more stable learning\n"
            changes_made.append("ACTOR_LR: 1e-4 → 5e-5")
        
        # Fix CRITIC_LR (CRITICAL)
        if "CRITIC_LR = 7e-4" in line:
            lines[i] = "    CRITIC_LR = 3e-4     # reduced from 7e-4 to prevent Q-value overestimation (CRITICAL FIX)\n"
            changes_made.append("CRITIC_LR: 7e-4 → 3e-4")
    
    # Write the modified config
    with open("config.py", "w") as f:
        f.writelines(lines)
    
    return changes_made

def print_summary(backup_file, changes):
    """Print a summary of changes made"""
    print("\n" + "="*80)
    print("HYPERPARAMETER FIXES APPLIED SUCCESSFULLY")
    print("="*80)
    print(f"\n📁 Backup saved: {backup_file}")
    print("\n🔧 Changes made:")
    for change in changes:
        print(f"   ✅ {change}")
    
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("1. Review the changes in config.py")
    print("2. Delete old training logs (optional but recommended):")
    print("   rm -rf data/logs/*")
    print("3. Start fresh training:")
    print("   python3 main.py")
    print("4. Monitor TensorBoard:")
    print("   tensorboard --logdir=data/logs")
    print("5. Check for improvements after ~200 episodes")
    print("\n📊 Expected improvements:")
    print("   - TD Error should stabilize or decrease")
    print("   - Q-values should grow slower (~1.5 per 1k steps instead of 3.8)")
    print("   - Critic loss should stabilize around 0.02-0.03")
    print("   - More consistent episode rewards with less oscillation")
    print("\n💡 If still unstable after 200 episodes, run this script again with:")
    print("   python3 apply_hyperparameter_fixes.py --aggressive")
    print("="*80)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Apply TD3 hyperparameter fixes")
    parser.add_argument("--conservative", action="store_true", default=True,
                      help="Use conservative settings (default, recommended)")
    parser.add_argument("--aggressive", action="store_true",
                      help="Use more aggressive fixes (includes actor LR reduction)")
    args = parser.parse_args()
    
    # Aggressive overrides conservative
    conservative = not args.aggressive
    
    print("="*80)
    print("TD3 HYPERPARAMETER FIX UTILITY")
    print("="*80)
    print(f"\nMode: {'Conservative (Recommended)' if conservative else 'Aggressive'}")
    print("\nThis script will:")
    print("  1. Create a backup of your current config.py")
    print("  2. Apply recommended hyperparameter changes")
    print("  3. Preserve all other settings")
    
    response = input("\nProceed? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("❌ Aborted. No changes made.")
        return
    
    # Apply the fixes
    backup_file = backup_config()
    changes = apply_fixes(conservative=conservative)
    
    if not changes:
        print("\n⚠️  No changes detected. Config may already be updated or format changed.")
        print("   Please manually verify config.py")
        return
    
    print_summary(backup_file, changes)

if __name__ == "__main__":
    main()
