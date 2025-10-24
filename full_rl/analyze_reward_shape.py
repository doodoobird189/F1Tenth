"""
REWARD SHAPE ANALYSIS - Hybrid LiDAR Reward Function
Visualizes the reward landscape across different driving scenarios
"""

import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("HYBRID LIDAR REWARD FUNCTION - SHAPE ANALYSIS")
print("=" * 80)

# ============================================================================
# REWARD COMPONENTS - Ranges and Coefficients
# ============================================================================

print("\n" + "=" * 80)
print("COMPONENT BREAKDOWN")
print("=" * 80)

components = {
    'r_progress': {
        'coefficient': 50.0,
        'base_range': (0.0, 0.003),  # progress_delta per step
        'final_range': (0.0, 0.15),  # after scaling
        'typical': 0.05,
        'type': 'positive',
        'description': 'Strategic navigation - forward track progress'
    },
    'r_clearance': {
        'coefficient': 0.3,
        'base_range': (0.0, 1.0),  # tanh normalized
        'final_range': (0.0, 0.3),
        'typical': 0.2,
        'type': 'positive',
        'description': 'LiDAR-based safety - distance from walls'
    },
    'r_heading': {
        'coefficient': 0.15,
        'base_range': (-1.0, 1.0),  # cos(Δθ)
        'final_range': (-0.15, 0.15),
        'typical': 0.12,
        'type': 'mixed',
        'description': 'Alignment with track direction'
    },
    'r_speed': {
        'coefficient': 0.15,
        'base_range': (0.0, 1.0),  # vx/vmax × clearance_factor
        'final_range': (0.0, 0.15),
        'typical': 0.10,
        'type': 'positive',
        'description': 'Speed bonus scaled by safety'
    },
    'r_danger': {
        'coefficient': -0.2,
        'base_range': (0.0, 1.0),  # when front_min < 1.0m
        'final_range': (-0.2, 0.0),
        'typical': -0.05,
        'type': 'negative',
        'description': 'Early warning for proximity to walls'
    },
    'r_center': {
        'coefficient': -0.1,
        'base_range': (0.0, 1.0),  # normalized offset
        'final_range': (-0.1, 0.0),
        'typical': -0.05,
        'type': 'negative',
        'description': 'Weak centerline guidance'
    },
    'r_steering_mag': {
        'coefficient': -0.2,
        'base_range': (0.0, 0.8),  # |steering|
        'final_range': (-0.16, 0.0),
        'typical': -0.08,
        'type': 'negative',
        'description': 'Magnitude penalty - prevents wall-hugging'
    },
    'r_steering_jerk': {
        'coefficient': -0.3,
        'base_range': (0.0, 1.6),  # |Δsteering| max
        'final_range': (-0.48, 0.0),
        'typical': -0.06,
        'type': 'negative',
        'description': 'Jerk penalty - prevents overcorrection'
    },
    'r_crash': {
        'coefficient': 1.0,
        'base_range': (-7.0, -5.0),  # speed-scaled
        'final_range': (-7.0, -5.0),
        'typical': -5.0,
        'type': 'negative',
        'description': 'Collision termination penalty'
    }
}

for name, info in components.items():
    print(f"\n{name}:")
    print(f"  Coefficient: {info['coefficient']:+.2f}")
    print(f"  Range: [{info['final_range'][0]:+.2f}, {info['final_range'][1]:+.2f}]")
    print(f"  Typical: {info['typical']:+.2f}")
    print(f"  Type: {info['type']}")
    print(f"  {info['description']}")

# ============================================================================
# AGGREGATE STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("AGGREGATE REWARD STATISTICS")
print("=" * 80)

max_positive = (
    components['r_progress']['final_range'][1] +
    components['r_clearance']['final_range'][1] +
    components['r_heading']['final_range'][1] +
    components['r_speed']['final_range'][1]
)

max_negative = (
    components['r_danger']['final_range'][0] +
    components['r_center']['final_range'][0] +
    components['r_steering_mag']['final_range'][0] +
    components['r_steering_jerk']['final_range'][0]
)

typical_positive = (
    components['r_progress']['typical'] +
    components['r_clearance']['typical'] +
    components['r_heading']['typical'] +
    components['r_speed']['typical']
)

typical_negative = (
    components['r_danger']['typical'] +
    components['r_center']['typical'] +
    components['r_steering_mag']['typical'] +
    components['r_steering_jerk']['typical']
)

print(f"\nMaximum possible reward (per step):  {max_positive:+.2f}")
print(f"Maximum penalties (per step):        {max_negative:+.2f}")
print(f"Theoretical range (no crash):        [{max_negative:+.2f}, {max_positive:+.2f}]")
print(f"\nTypical positive components:         {typical_positive:+.2f}")
print(f"Typical negative components:         {typical_negative:+.2f}")
print(f"Typical net reward:                  {typical_positive + typical_negative:+.2f}")

print(f"\nCrash penalty range:                 [{components['r_crash']['final_range'][0]}, {components['r_crash']['final_range'][1]}]")

# ============================================================================
# SCENARIO ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("SCENARIO-BASED REWARD ANALYSIS")
print("=" * 80)

scenarios = {
    'Optimal Straight': {
        'progress': 0.15, 'clearance': 0.30, 'heading': 0.15, 'speed': 0.15,
        'danger': 0.0, 'center': -0.02, 'steer_mag': -0.04, 'steer_jerk': -0.01
    },
    'Fast Corner (Good)': {
        'progress': 0.08, 'clearance': 0.22, 'heading': 0.13, 'speed': 0.11,
        'danger': -0.03, 'center': -0.06, 'steer_mag': -0.10, 'steer_jerk': -0.04
    },
    'Tight Hairpin': {
        'progress': 0.03, 'clearance': 0.18, 'heading': 0.10, 'speed': 0.06,
        'danger': -0.08, 'center': -0.08, 'steer_mag': -0.14, 'steer_jerk': -0.06
    },
    'Panic Braking': {
        'progress': 0.01, 'clearance': 0.10, 'heading': 0.05, 'speed': 0.02,
        'danger': -0.15, 'center': -0.10, 'steer_mag': -0.16, 'steer_jerk': -0.10
    },
    'Jerky Overcorrection': {
        'progress': 0.02, 'clearance': 0.12, 'heading': 0.03, 'speed': 0.04,
        'danger': -0.12, 'center': -0.12, 'steer_mag': -0.16, 'steer_jerk': -0.24
    },
    'Wall-Hugging': {
        'progress': 0.04, 'clearance': 0.15, 'heading': 0.08, 'speed': 0.08,
        'danger': -0.10, 'center': -0.15, 'steer_mag': -0.16, 'steer_jerk': 0.0
    },
    'Smooth Racing Line': {
        'progress': 0.12, 'clearance': 0.25, 'heading': 0.14, 'speed': 0.13,
        'danger': 0.0, 'center': -0.05, 'steer_mag': -0.10, 'steer_jerk': -0.02
    },
}

for scenario_name, values in scenarios.items():
    total = sum(values.values())
    positive = sum(v for v in values.values() if v > 0)
    negative = sum(v for v in values.values() if v < 0)
    
    print(f"\n{scenario_name}:")
    print(f"  Progress:     {values['progress']:+.2f}")
    print(f"  Clearance:    {values['clearance']:+.2f}")
    print(f"  Heading:      {values['heading']:+.2f}")
    print(f"  Speed:        {values['speed']:+.2f}")
    print(f"  Danger:       {values['danger']:+.2f}")
    print(f"  Center:       {values['center']:+.2f}")
    print(f"  Steer mag:    {values['steer_mag']:+.2f}")
    print(f"  Steer jerk:   {values['steer_jerk']:+.2f}")
    print(f"  ─────────────────────")
    print(f"  Positives:    {positive:+.2f}")
    print(f"  Negatives:    {negative:+.2f}")
    print(f"  TOTAL:        {total:+.2f}  {'✅' if total > 0.2 else '⚠️' if total > 0 else '❌'}")

# ============================================================================
# COMPONENT IMPORTANCE ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("COMPONENT IMPORTANCE (by max magnitude)")
print("=" * 80)

importance = []
for name, info in components.items():
    if name == 'r_crash':
        continue  # Skip crash (special case)
    max_mag = max(abs(info['final_range'][0]), abs(info['final_range'][1]))
    importance.append((name, max_mag, info['type']))

importance.sort(key=lambda x: x[1], reverse=True)

print("\nRank | Component         | Max Magnitude | Type      | Impact")
print("-" * 70)
for i, (name, mag, typ) in enumerate(importance, 1):
    symbol = '🔺' if typ == 'positive' else '🔻' if typ == 'negative' else '⚖️'
    print(f"{i:2d}   | {name:17s} | {mag:+.2f}        | {typ:8s}  | {symbol}")

# ============================================================================
# BALANCE ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("REWARD BALANCE ANALYSIS")
print("=" * 80)

pos_components = ['r_progress', 'r_clearance', 'r_heading', 'r_speed']
neg_components = ['r_danger', 'r_center', 'r_steering_mag', 'r_steering_jerk']

pos_max = sum(components[c]['final_range'][1] for c in pos_components)
neg_max = sum(components[c]['final_range'][0] for c in neg_components)

pos_typical = sum(components[c]['typical'] for c in pos_components)
neg_typical = sum(components[c]['typical'] for c in neg_components)

print(f"\nPositive Components:")
print(f"  Max possible:  {pos_max:+.2f}")
print(f"  Typical sum:   {pos_typical:+.2f}")
print(f"  Components:    {len(pos_components)}")

print(f"\nNegative Components:")
print(f"  Max penalty:   {neg_max:+.2f}")
print(f"  Typical sum:   {neg_typical:+.2f}")
print(f"  Components:    {len(neg_components)}")

print(f"\nBalance Ratio (typical):")
ratio = pos_typical / abs(neg_typical)
print(f"  Positive/Negative = {pos_typical:.2f} / {abs(neg_typical):.2f} = {ratio:.2f}")
if ratio > 1.5:
    print(f"  Assessment: ✅ Positively biased (encourages action)")
elif ratio > 0.8:
    print(f"  Assessment: ⚖️ Well balanced")
else:
    print(f"  Assessment: ⚠️ Negatively biased (may discourage action)")

# ============================================================================
# SMOOTHNESS ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("SMOOTHNESS PENALTY DETAILED ANALYSIS")
print("=" * 80)

print("\nDual Smoothness Breakdown:")
print(f"  Magnitude penalty:   {components['r_steering_mag']['final_range'][0]:+.2f} to {components['r_steering_mag']['final_range'][1]:+.2f}")
print(f"  Jerk penalty:        {components['r_steering_jerk']['final_range'][0]:+.2f} to {components['r_steering_jerk']['final_range'][1]:+.2f}")
print(f"  Combined max:        {components['r_steering_mag']['final_range'][0] + components['r_steering_jerk']['final_range'][0]:+.2f}")

print("\nExample Steering Scenarios:")
steering_scenarios = [
    ("Straight (0.0)", 0.0, 0.0),
    ("Gentle curve (0.3, constant)", 0.3, 0.0),
    ("Medium curve (0.5, constant)", 0.5, 0.0),
    ("Hard corner (0.7, constant)", 0.7, 0.0),
    ("Max steer (0.8, constant)", 0.8, 0.0),
    ("Small correction (0.3→0.4)", 0.4, 0.1),
    ("Medium correction (0.2→0.5)", 0.5, 0.3),
    ("Large correction (0.0→0.8)", 0.8, 0.8),
    ("Oscillation (-0.8→+0.8)", 0.8, 1.6),
]

for scenario, steer, delta in steering_scenarios:
    mag_penalty = -0.2 * abs(steer)
    jerk_penalty = -0.3 * abs(delta)
    total = mag_penalty + jerk_penalty
    print(f"  {scenario:30s} : mag={mag_penalty:+.2f}, jerk={jerk_penalty:+.2f}, total={total:+.2f}")

# ============================================================================
# CONVERGENCE TARGETS
# ============================================================================

print("\n" + "=" * 80)
print("OPTIMAL POLICY REWARD TARGETS")
print("=" * 80)

print("\nExpected reward evolution during training:")
print(f"  Early (0-100k steps):        {-0.05:+.2f} to {0.10:+.2f}  (learning basics)")
print(f"  Mid (100k-500k steps):       {0.10:+.2f} to {0.30:+.2f}  (developing strategy)")
print(f"  Late (500k-1M steps):        {0.30:+.2f} to {0.50:+.2f}  (optimizing racing)")
print(f"  Expert (1M+ steps):          {0.45:+.2f} to {0.60:+.2f}  (near-optimal)")

print("\nTarget per-step reward for optimal racing: ~0.47")
print(f"  (Progress 0.12 + Clearance 0.25 + Heading 0.14 + Speed 0.13 - Smoothness 0.17)")

print("\n" + "=" * 80)
print("REWARD SHAPE SUMMARY")
print("=" * 80)

print(f"""
STRUCTURE:
  • 4 positive components (progress, clearance, heading, speed)
  • 4 negative components (danger, center, steering mag, steering jerk)
  • Total range: [{max_negative:.2f}, {max_positive:.2f}] per step
  • Typical net: {typical_positive + typical_negative:+.2f} per step

DESIGN PHILOSOPHY:
  • Progress-driven (×50 scaling) but not dominant (reduced from ×100)
  • LiDAR clearance provides dense immediate feedback (TD3's strength)
  • Dual smoothness prevents both wall-hugging AND jerking
  • Speed reward scaled by safety (encourages smart speed management)
  • Overall positively biased ({ratio:.1f}× ratio) to encourage exploration

KEY FEATURES FOR TD3:
  ✅ Dense feedback every step (clearance + danger)
  ✅ Immediate reactive signals (LiDAR-based)
  ✅ Strong smoothness deterrent (5× stronger than SAC's 0.1)
  ✅ Prevents local optima (magnitude penalty stops wall-hugging)
  ✅ Balanced incentives (can't optimize just one component)

EXPECTED BEHAVIOR:
  • Early: Slow, cautious (positive rewards from clearance)
  • Mid: Faster, exploring racing lines (progress + speed increase)
  • Late: Smooth fast racing (all components optimized together)
""")

print("=" * 80)
