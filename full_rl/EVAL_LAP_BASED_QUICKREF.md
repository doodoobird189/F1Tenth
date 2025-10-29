#!/usr/bin/env python3
"""
Quick reference for the new lap-based evaluation system
"""

print("=" * 70)
print("📋 EVALUATION QUICK REFERENCE")
print("=" * 70)
print()

print("🎯 NEW EVALUATION SYSTEM (F1Tenth Lap-Based)")
print("-" * 70)
print()

print("📍 STARTING POSITION:")
print("  • Always starts at beginning of centerline")
print("  • Function: reset_env_start_centerline(env, centerline)")
print("  • Ensures consistency across evaluations")
print()

print("🏁 LAP COMPLETION DETECTION:")
print("  • Uses F1Tenth environment's lap counter")
print("  • Access: obs['lap_counts'][0]  # Index 0 = ego agent")
print("  • Authoritative and reliable")
print()

print("⚙️ EVALUATION PARAMETERS:")
print("  • Default: 2 laps per map")
print("  • Configurable: laps_per_item parameter")
print("  • Timeout: 15,000 steps (safety limit)")
print()

print("📊 MAPS EVALUATED:")
print("  1. BrandsHatch")
print("  2. Spielberg") 
print("  3. Nuerburgring")
print()

print("🔄 EVALUATION LOOP:")
print("""
  for each map:
      Reset to start of centerline
      
      while step < 15000:
          action = agent.select_action(state, evaluate=True)  # Deterministic
          obs, reward, done, ... = env.step(action)
          
          lap_count = obs['lap_counts'][0]
          
          if done or truncated:
              ✗ CRASHED - Record failure
              break
          
          if lap_count >= target_laps:
              ✓ SUCCESS - Record completion
              break
""")
print()

print("📈 RESULTS TRACKED:")
print("  • reward: Total reward accumulated")
print("  • laps_completed: Actual laps finished")
print("  • target_laps: Goal (default 2)")
print("  • crashes: Boolean crash indicator")
print("  • success: Boolean success indicator")
print()

print("📊 EXAMPLE OUTPUT:")
print("""
  🎯 Evaluating policy...
    📊 Evaluation Results (2 laps per map):
      ✓ BrandsHatch: 125.3 reward, 2/2 laps
      ✗ Spielberg: 87.1 reward, 1/2 laps
      ✓ Nuerburgring: 142.7 reward, 2/2 laps
    📊 Overall: 118.4 avg reward, 5/6 total laps
""")
print()

print("🔧 CODE LOCATIONS:")
print("  SAC:  /home/ethan/F1Tenth/full_rl/sac/main.py")
print("        Function: evaluate_policy(agent, laps_per_item=2)")
print()
print("  TD3:  /home/ethan/F1Tenth/full_rl/td3/main.py")
print("        Function: evaluate_policy(agent, laps_per_item=2)")
print()

print("=" * 70)
print("✅ SUMMARY")
print("=" * 70)
print()
print("Before: Progress-based lap detection (95% threshold)")
print("After:  F1Tenth native lap counter (obs['lap_counts'][0])")
print()
print("Benefits:")
print("  ✓ More reliable and accurate")
print("  ✓ Matches real-world deployment")
print("  ✓ Clear success/failure per map")
print("  ✓ Consistent starting position")
print("  ✓ Configurable lap targets")
print()

print("=" * 70)
print("🚀 Ready for training and evaluation!")
print("=" * 70)
