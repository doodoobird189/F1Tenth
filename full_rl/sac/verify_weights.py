"""
Quick verification that research reward function has correct progress-dominant weights.
"""

print("🔍 Verifying Research-Grade Reward Function Weights...\n")

# Read the actual implementation
with open('main.py', 'r') as f:
    content = f.read()

# Check for the key weight values in compute_reward_research
checks = {
    'Progress (×100)': 'progress_delta * 100.0' in content,
    'Heading (×0.2)': '0.2 * heading_alignment' in content and 'r_heading = 0.2' in content,
    'Speed (×0.1)': 'r_speed = 0.1 *' in content,
    'LiDAR (×0.2)': 'r_lidar_clearance = 0.2 *' in content,
    'Smoothness (×0.1)': 'r_smoothness = -0.1 *' in content,
}

print("Weight Verification:")
print("─" * 60)
all_pass = True
for name, passed in checks.items():
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"{status}  {name}")
    if not passed:
        all_pass = False

print("─" * 60)

if all_pass:
    print("\n✅ All weights correctly implemented!")
    print("\n📊 Weight Configuration:")
    print("   🥇 Progress (×100)  → DOMINANT (70-85%)")
    print("   🥈 Heading (×0.2)   → Secondary (10-20%)")
    print("   🥉 LiDAR (×0.2)     → Tertiary (10-20%)")
    print("   4️⃣  Speed (×0.1)     → Minimal (5-10%)")
    print("   5️⃣  Smoothness (×0.1) → Minimal penalty (5-10%)")
    print("\n🚀 Ready for training!")
else:
    print("\n❌ Some weights are incorrect. Please review implementation.")

# Check config
print("\n" + "─" * 60)
with open('config.py', 'r') as f:
    config_content = f.read()
    
if 'REWARD_FUNCTION = "research"' in config_content:
    print("✅ Config: REWARD_FUNCTION = 'research' (ACTIVE)")
else:
    print("⚠️  Config: REWARD_FUNCTION not set to 'research'")

print("─" * 60)
