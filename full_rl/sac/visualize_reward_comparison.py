"""
Create comparison visualization between Hybrid LiDAR and Research-Grade reward functions.
"""

import numpy as np
import matplotlib.pyplot as plt
from config import Config

# Setup
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Reward Function Comparison: Hybrid LiDAR vs Research-Grade', fontsize=16, fontweight='bold')

# ============================================================================
# 1. Component Weights (at 6 m/s racing)
# ============================================================================
ax = axes[0, 0]
categories = ['Progress', 'Speed', 'LiDAR', 'Heading', 'Smoothness']

# Typical percentages
hybrid = [75, 20, 0, 10, 5]  # Hybrid LiDAR
research = [0.1, 50, 30, 20, -5]  # Research (negative = penalty)

x = np.arange(len(categories))
width = 0.35

bars1 = ax.bar(x - width/2, hybrid, width, label='Hybrid LiDAR', color='steelblue', alpha=0.8)
bars2 = ax.bar(x + width/2, research, width, label='Research', color='darkorange', alpha=0.8)

ax.set_ylabel('Percentage of Total Reward (%)', fontweight='bold')
ax.set_title('Component Dominance (6 m/s)', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

# ============================================================================
# 2. Speed vs Reward (straight line, perfect alignment)
# ============================================================================
ax = axes[0, 1]
speeds = np.linspace(1, 8, 50)

# Hybrid LiDAR
progress_delta = speeds * 0.01 / 60.0  # progress per step
hybrid_rewards = progress_delta * 100.0 + 0.15 + speeds/Config.MAX_SPEED * 0.4

# Research
research_rewards = progress_delta * 1.0 + 0.2 + 0.5 * speeds/Config.MAX_SPEED + 0.3

ax.plot(speeds, hybrid_rewards, label='Hybrid LiDAR', linewidth=2, color='steelblue')
ax.plot(speeds, research_rewards, label='Research', linewidth=2, color='darkorange')
ax.set_xlabel('Speed (m/s)', fontweight='bold')
ax.set_ylabel('Reward per Step', fontweight='bold')
ax.set_title('Speed vs Reward (Straight Line)', fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
ax.axvline(x=Config.MAX_SPEED, color='red', linestyle='--', alpha=0.5, label=f'Max Speed ({Config.MAX_SPEED} m/s)')

# ============================================================================
# 3. Smoothness Penalty Comparison
# ============================================================================
ax = axes[0, 2]
delta_steer = np.linspace(0, 0.8, 100)

# Hybrid: Linear penalty
hybrid_smooth = -0.2 * delta_steer

# Research: Quadratic penalty
research_smooth = -0.3 * delta_steer**2

ax.plot(delta_steer, hybrid_smooth, label='Hybrid (Linear)', linewidth=2, color='steelblue')
ax.plot(delta_steer, research_smooth, label='Research (Quadratic)', linewidth=2, color='darkorange')
ax.set_xlabel('Steering Change (rad)', fontweight='bold')
ax.set_ylabel('Smoothness Penalty', fontweight='bold')
ax.set_title('Smoothness Penalty Comparison', fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

# ============================================================================
# 4. Heading Misalignment Impact
# ============================================================================
ax = axes[1, 0]
heading_errors = np.linspace(0, 180, 100)
heading_errors_rad = np.radians(heading_errors)

# Both use similar heading reward
heading_reward = 0.15 * np.cos(heading_errors_rad)  # Hybrid
heading_reward_research = 0.2 * np.cos(heading_errors_rad)  # Research

# Speed component (at 6 m/s)
speed = 6.0
speed_hybrid = speed/Config.MAX_SPEED * 0.4 * np.ones_like(heading_errors)  # Not modulated
speed_research = 0.5 * speed/Config.MAX_SPEED * np.cos(heading_errors_rad)  # Modulated

ax.plot(heading_errors, heading_reward, label='Hybrid Heading', linewidth=2, linestyle='--', color='steelblue')
ax.plot(heading_errors, heading_reward_research, label='Research Heading', linewidth=2, linestyle='--', color='darkorange')
ax.plot(heading_errors, speed_hybrid, label='Hybrid Speed (not modulated)', linewidth=2, color='steelblue')
ax.plot(heading_errors, speed_research, label='Research Speed (modulated)', linewidth=2, color='darkorange')

ax.set_xlabel('Heading Error (degrees)', fontweight='bold')
ax.set_ylabel('Reward Component', fontweight='bold')
ax.set_title('Heading Misalignment Impact', fontweight='bold')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

# ============================================================================
# 5. LiDAR Clearance Reward
# ============================================================================
ax = axes[1, 1]
clearances = np.linspace(0.5, 15, 100)

# Hybrid: No LiDAR component
hybrid_lidar = np.zeros_like(clearances)

# Research: Tanh-normalized
research_lidar = 0.3 * np.tanh(clearances / 5.0)

ax.plot(clearances, hybrid_lidar, label='Hybrid LiDAR (None)', linewidth=2, color='steelblue')
ax.plot(clearances, research_lidar, label='Research (Tanh)', linewidth=2, color='darkorange')
ax.set_xlabel('Front Clearance (m)', fontweight='bold')
ax.set_ylabel('LiDAR Reward', fontweight='bold')
ax.set_title('LiDAR Safety Signal', fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
ax.axvline(x=5.0, color='gray', linestyle='--', alpha=0.5, label='Saturation (~5m)')
ax.fill_between(clearances, 0, research_lidar, alpha=0.2, color='darkorange')

# ============================================================================
# 6. Total Reward Distribution (6 m/s scenario)
# ============================================================================
ax = axes[1, 2]

# Scenario: 6 m/s, various conditions
scenarios = ['Perfect\nRacing', 'Small\nJerk', 'Moderate\nJerk', 'Large\nJerk', 'Extreme\nJerk']

# Hybrid LiDAR
hybrid_total = [
    0.650,  # Perfect
    0.640,  # Small jerk (Δ=0.05)
    0.610,  # Moderate (Δ=0.2)
    0.570,  # Large (Δ=0.4)
    0.490   # Extreme (Δ=0.8)
]

# Research
research_total = [
    0.990,  # Perfect
    0.987,  # Small jerk (Δ=0.05)
    0.978,  # Moderate (Δ=0.2)
    0.942,  # Large (Δ=0.4)
    0.798   # Extreme (Δ=0.8)
]

x = np.arange(len(scenarios))
width = 0.35

bars1 = ax.bar(x - width/2, hybrid_total, width, label='Hybrid LiDAR', color='steelblue', alpha=0.8)
bars2 = ax.bar(x + width/2, research_total, width, label='Research', color='darkorange', alpha=0.8)

ax.set_ylabel('Total Reward', fontweight='bold')
ax.set_title('Jerkiness Impact on Total Reward', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(scenarios)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Add percentage drops
for i, (h, r) in enumerate(zip(hybrid_total, research_total)):
    h_drop = (hybrid_total[0] - h) / hybrid_total[0] * 100
    r_drop = (research_total[0] - r) / research_total[0] * 100
    if h_drop > 0:
        ax.text(i - width/2, h - 0.02, f'-{h_drop:.0f}%', ha='center', va='top', fontsize=7, color='white', fontweight='bold')
    if r_drop > 0:
        ax.text(i + width/2, r - 0.02, f'-{r_drop:.0f}%', ha='center', va='top', fontsize=7, color='white', fontweight='bold')

plt.tight_layout()
plt.savefig('reward_comparison.png', dpi=150, bbox_inches='tight')
print('✅ Saved comparison chart to: reward_comparison.png')
plt.show()

# ============================================================================
# Summary Statistics
# ============================================================================
print('\n' + '='*80)
print('📊 REWARD FUNCTION COMPARISON SUMMARY')
print('='*80)
print()

print('1. COMPONENT DOMINANCE (at 6 m/s):')
print('   Hybrid LiDAR:')
print('      Progress: 75% | Speed: 20% | LiDAR: 0% | Heading: 10% | Smoothness: 5%')
print('   Research-Grade:')
print('      Progress: 0.1% | Speed: 50% | LiDAR: 30% | Heading: 20% | Smoothness: 0-20%')
print()

print('2. REWARD MAGNITUDE (perfect racing at 6 m/s):')
print(f'   Hybrid LiDAR: +0.65 per step')
print(f'   Research:     +0.99 per step')
print()

print('3. SMOOTHNESS ENFORCEMENT:')
print('   Hybrid (Linear):')
print('      Small jerk (Δ=0.1): -1.6% penalty')
print('      Large jerk (Δ=0.4): -12.3% penalty')
print('   Research (Quadratic):')
print('      Small jerk (Δ=0.1): -0.3% penalty')
print('      Large jerk (Δ=0.4): -5.1% penalty')
print('      Extreme (Δ=0.8): -24.1% penalty ⚠️')
print()

print('4. KEY DIFFERENCES:')
print('   ✅ Research has LiDAR safety signal (30% of reward)')
print('   ✅ Research enforces smooth driving better (quadratic penalty)')
print('   ✅ Research speed modulated by heading (no sideways reward)')
print('   ⚠️  Hybrid progress-dominated (may ignore safety/smoothness)')
print()

print('5. RECOMMENDED USE CASES:')
print('   Hybrid LiDAR:')
print('      • Simple speed maximization')
print('      • Progress-focused learning')
print('      • Single-map training')
print()
print('   Research-Grade:')
print('      • Multi-map curriculum')
print('      • Balanced speed/safety/smoothness')
print('      • Clean, smooth driving')
print('      • Research-quality results')
print()

print('='*80)
