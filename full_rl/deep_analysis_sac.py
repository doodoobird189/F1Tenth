#!/usr/bin/env python3
"""
Comprehensive SAC Training Analysis
Analyzes TensorBoard logs and episode data to provide actionable insights
"""

import os
import sys
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
LOG_DIR = './sac/data/logs'
PLOT_DIR = './sac/data/plots'
os.makedirs(PLOT_DIR, exist_ok=True)

print("="*80)
print("🔬 COMPREHENSIVE SAC TRAINING ANALYSIS")
print("="*80)

# Load TensorBoard logs
def load_all_metrics(log_dir):
    """Load all metrics from TensorBoard logs"""
    event_files = list(Path(log_dir).glob('events.out.tfevents.*'))
    if not event_files:
        print(f"❌ No TensorBoard log files found in {log_dir}")
        return None
    
    print(f"\n📁 Found {len(event_files)} TensorBoard log files")
    
    # Use the largest/most recent file
    event_file = max(event_files, key=lambda p: p.stat().st_size)
    print(f"📊 Loading: {event_file.name}")
    print(f"   File size: {event_file.stat().st_size / 1024 / 1024:.2f} MB")
    
    ea = event_accumulator.EventAccumulator(str(event_file))
    ea.Reload()
    
    # Get all available scalar tags
    tags = ea.Tags()['scalars']
    print(f"\n📈 Available metrics: {len(tags)}")
    
    # Extract data
    data = {}
    for tag in sorted(tags):
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = pd.DataFrame({'step': steps, 'value': values})
        print(f"  • {tag}: {len(events)} data points")
    
    return data

# Load data
data = load_all_metrics(LOG_DIR)

if data is None:
    print("\n❌ Cannot proceed without log data")
    sys.exit(1)

print("\n" + "="*80)
print("📊 DETAILED METRICS ANALYSIS")
print("="*80)

# Helper functions
def get_stats(series, name=""):
    """Calculate comprehensive statistics"""
    return {
        'current': series.iloc[-1] if len(series) > 0 else 0,
        'mean': series.mean(),
        'std': series.std(),
        'min': series.min(),
        'max': series.max(),
        'median': series.median(),
        'q25': series.quantile(0.25),
        'q75': series.quantile(0.75),
    }

def get_recent_stats(df, window=100):
    """Get statistics for recent window"""
    if len(df) < window:
        window = len(df)
    recent = df.tail(window)
    stats = get_stats(recent['value'])
    stats['window'] = window
    stats['trend'] = 'improving' if recent['value'].iloc[-1] > recent['value'].iloc[0] else 'declining'
    return stats

# Store analysis results
analysis = {'total_updates': 0}

# 1. CRITIC ANALYSIS
print("\n🔷 CRITIC NETWORK ANALYSIS")
print("-" * 80)

if 'Training/Critic_Loss' in data:
    df = data['Training/Critic_Loss']
    analysis['total_updates'] = len(df)
    stats = get_recent_stats(df, window=200)
    
    print(f"📉 Critic Loss (last 200 updates)")
    print(f"   Current: {stats['current']:.4f}")
    print(f"   Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
    print(f"   Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
    print(f"   Trend: {stats['trend']}")
    
    # Stability check
    cv = stats['std'] / stats['mean'] if stats['mean'] > 0 else float('inf')
    if cv > 1.0:
        print(f"   ⚠️  HIGH VARIANCE (CV={cv:.2f}) - Loss is unstable!")
        analysis['critic_stable'] = False
    elif cv > 0.5:
        print(f"   ⚠️  MODERATE VARIANCE (CV={cv:.2f})")
        analysis['critic_stable'] = False
    else:
        print(f"   ✅ STABLE (CV={cv:.2f})")
        analysis['critic_stable'] = True
    
    analysis['critic_loss'] = stats

# Q-values
if 'Critic/Q1_Mean' in data and 'Critic/Q2_Mean' in data:
    q1_df = data['Critic/Q1_Mean']
    q2_df = data['Critic/Q2_Mean']
    target_df = data['Critic/Target_Q_Mean']
    
    q1_stats = get_recent_stats(q1_df, 200)
    q2_stats = get_recent_stats(q2_df, 200)
    target_stats = get_recent_stats(target_df, 200)
    
    print(f"\n📊 Q-Value Estimates (last 200 updates)")
    print(f"   Q1: {q1_stats['current']:.2f} (mean: {q1_stats['mean']:.2f})")
    print(f"   Q2: {q2_stats['current']:.2f} (mean: {q2_stats['mean']:.2f})")
    print(f"   Target Q: {target_stats['current']:.2f} (mean: {target_stats['mean']:.2f})")
    
    # Check Q-value divergence
    q_diff = abs(q1_stats['mean'] - q2_stats['mean'])
    if q_diff > 50:
        print(f"   ⚠️  Q-networks diverging (diff: {q_diff:.2f})")
        analysis['q_diverged'] = True
    else:
        print(f"   ✅ Q-networks aligned (diff: {q_diff:.2f})")
        analysis['q_diverged'] = False
    
    # Check overestimation
    avg_q = (q1_stats['mean'] + q2_stats['mean']) / 2
    if avg_q > 500:
        print(f"   ⚠️  HIGH Q-VALUES - Possible overestimation")
        analysis['q_overestimate'] = True
    elif avg_q < 0:
        print(f"   ⚠️  NEGATIVE Q-VALUES - Pessimistic estimates")
        analysis['q_overestimate'] = False
    else:
        print(f"   ✅ Reasonable Q-value magnitudes")
        analysis['q_overestimate'] = False
    
    analysis['q1_mean'] = q1_stats['mean']
    analysis['q2_mean'] = q2_stats['mean']

# Critic gradient norm
if 'Training/Critic_Grad_Norm' in data:
    df = data['Training/Critic_Grad_Norm']
    stats = get_recent_stats(df, 200)
    
    print(f"\n🔢 Critic Gradient Norm (last 200 updates)")
    print(f"   Current: {stats['current']:.4f}")
    print(f"   Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    if stats['mean'] > 10.0:
        print(f"   ⚠️  LARGE GRADIENTS - May cause instability")
        analysis['critic_grad_large'] = True
    elif stats['mean'] < 0.01:
        print(f"   ⚠️  TINY GRADIENTS - Learning may be slow")
        analysis['critic_grad_large'] = False
    else:
        print(f"   ✅ Gradients in good range")
        analysis['critic_grad_large'] = False

# 2. ACTOR/POLICY ANALYSIS
print("\n🎭 ACTOR/POLICY NETWORK ANALYSIS")
print("-" * 80)

if 'Training/Actor_Loss' in data:
    df = data['Training/Actor_Loss']
    stats = get_recent_stats(df, 200)
    
    print(f"📉 Actor Loss (last 200 updates)")
    print(f"   Current: {stats['current']:.4f}")
    print(f"   Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
    print(f"   Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
    print(f"   Trend: {stats['trend']}")
    
    # Actor loss should generally be negative (maximizing Q)
    if stats['mean'] > 0:
        print(f"   ⚠️  POSITIVE ACTOR LOSS - Check if this is expected")
    
    analysis['actor_loss'] = stats

# Policy statistics
if 'Policy/Steering_Mean' in data and 'Policy/Speed_Mean' in data:
    steer_mean_df = data['Policy/Steering_Mean']
    steer_std_df = data['Policy/Steering_Std']
    speed_mean_df = data['Policy/Speed_Mean']
    speed_std_df = data['Policy/Speed_Std']
    
    steer_mean = get_recent_stats(steer_mean_df, 200)
    steer_std = get_recent_stats(steer_std_df, 200)
    speed_mean = get_recent_stats(speed_mean_df, 200)
    speed_std = get_recent_stats(speed_std_df, 200)
    
    print(f"\n🎮 Policy Output Statistics (last 200 updates)")
    print(f"   Steering Mean: {steer_mean['current']:.3f} (avg: {steer_mean['mean']:.3f})")
    print(f"   Steering Std: {steer_std['current']:.3f} (avg: {steer_std['mean']:.3f})")
    print(f"   Speed Mean: {speed_mean['current']:.2f} m/s (avg: {speed_mean['mean']:.2f})")
    print(f"   Speed Std: {speed_std['current']:.2f} (avg: {speed_std['mean']:.2f})")
    
    # Check for policy collapse
    if steer_std['mean'] < 0.1 and speed_std['mean'] < 0.5:
        print(f"   ⚠️  LOW EXPLORATION - Policy may have collapsed to deterministic")
        analysis['policy_collapsed'] = True
    else:
        print(f"   ✅ Healthy exploration levels")
        analysis['policy_collapsed'] = False
    
    # Check speed preference
    if speed_mean['mean'] < 4.0:
        print(f"   ⚠️  LOW SPEED PREFERENCE - Agent being too cautious")
        analysis['too_cautious'] = True
    elif speed_mean['mean'] > 7.5:
        print(f"   ✅ AGGRESSIVE SPEED - Agent learned to go fast")
        analysis['too_cautious'] = False
    else:
        print(f"   ✅ MODERATE SPEED")
        analysis['too_cautious'] = False
    
    analysis['speed_mean'] = speed_mean['mean']
    analysis['steer_std'] = steer_std['mean']

# Actor gradient norm
if 'Training/Actor_Grad_Norm' in data:
    df = data['Training/Actor_Grad_Norm']
    stats = get_recent_stats(df, 200)
    
    print(f"\n🔢 Actor Gradient Norm (last 200 updates)")
    print(f"   Current: {stats['current']:.4f}")
    print(f"   Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    if stats['mean'] > 5.0:
        print(f"   ⚠️  LARGE GRADIENTS")
        analysis['actor_grad_large'] = True
    elif stats['mean'] < 0.001:
        print(f"   ⚠️  TINY GRADIENTS")
        analysis['actor_grad_large'] = False
    else:
        print(f"   ✅ Gradients in good range")
        analysis['actor_grad_large'] = False

# 3. SAC-SPECIFIC ANALYSIS
print("\n🌡️  SAC TEMPERATURE (ALPHA) ANALYSIS")
print("-" * 80)

if 'SAC/Alpha' in data:
    df = data['SAC/Alpha']
    stats = get_recent_stats(df, 200)
    
    print(f"🔥 Alpha (Temperature) (last 200 updates)")
    print(f"   Current: {stats['current']:.6f}")
    print(f"   Mean: {stats['mean']:.6f} ± {stats['std']:.6f}")
    print(f"   Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
    print(f"   Trend: {stats['trend']}")
    
    # Check convergence
    if stats['std'] < 0.001:
        print(f"   ✅ CONVERGED - Alpha stabilized")
        analysis['alpha_converged'] = True
    else:
        print(f"   🔄 ADJUSTING - Alpha still changing")
        analysis['alpha_converged'] = False
    
    # Check value
    if stats['mean'] < 0.01:
        print(f"   ⚠️  VERY LOW - Almost greedy policy (low exploration)")
        analysis['alpha_status'] = 'too_low'
    elif stats['mean'] > 0.5:
        print(f"   ⚠️  HIGH - Lots of exploration (may be too random)")
        analysis['alpha_status'] = 'too_high'
    else:
        print(f"   ✅ REASONABLE - Good exploration/exploitation balance")
        analysis['alpha_status'] = 'good'
    
    analysis['alpha'] = stats

if 'SAC/Entropy' in data:
    df = data['SAC/Entropy']
    stats = get_recent_stats(df, 200)
    
    print(f"\n🎲 Policy Entropy (last 200 updates)")
    print(f"   Current: {stats['current']:.4f}")
    print(f"   Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    if stats['mean'] < -5.0:
        print(f"   ⚠️  LOW ENTROPY - Policy becoming deterministic")
    elif stats['mean'] > -1.0:
        print(f"   ⚠️  HIGH ENTROPY - Policy too random")
    else:
        print(f"   ✅ HEALTHY ENTROPY")
    
    analysis['entropy'] = stats['mean']

# 4. LEARNING DYNAMICS
print("\n📈 LEARNING DYNAMICS")
print("-" * 80)

# Compare early vs recent performance
metrics_to_compare = ['Training/Critic_Loss', 'Training/Actor_Loss', 'SAC/Alpha']
for metric in metrics_to_compare:
    if metric in data:
        df = data[metric]
        if len(df) >= 100:
            early = df.head(100)['value'].mean()
            recent = df.tail(100)['value'].mean()
            change = ((recent - early) / abs(early)) * 100 if early != 0 else 0
            
            metric_name = metric.split('/')[-1]
            print(f"{metric_name}:")
            print(f"   Early (first 100): {early:.4f}")
            print(f"   Recent (last 100): {recent:.4f}")
            print(f"   Change: {change:+.1f}%")

print("\n" + "="*80)
print("🎯 HYPERPARAMETER RECOMMENDATIONS")
print("="*80)

recommendations = []

# 1. Critic Stability
if not analysis.get('critic_stable', True):
    recommendations.append({
        'priority': 'HIGH',
        'issue': 'Unstable critic loss (high variance)',
        'suggestion': 'Reduce critic learning rate: 3e-4 → 1e-4',
        'config': 'CRITIC_LR = 1e-4'
    })

# 2. Q-value divergence
if analysis.get('q_diverged', False):
    recommendations.append({
        'priority': 'HIGH',
        'issue': 'Q-networks diverging',
        'suggestion': 'Increase target network update rate: tau = 0.005 → 0.01',
        'config': 'TAU = 0.01'
    })

# 3. Q-value overestimation
if analysis.get('q_overestimate', False):
    recommendations.append({
        'priority': 'MEDIUM',
        'issue': 'Q-values very high (possible overestimation)',
        'suggestion': 'Reduce discount factor: gamma = 0.99 → 0.98',
        'config': 'GAMMA = 0.98'
    })

# 4. Large gradients
if analysis.get('critic_grad_large', False) or analysis.get('actor_grad_large', False):
    recommendations.append({
        'priority': 'HIGH',
        'issue': 'Large gradient norms detected',
        'suggestion': 'Enable gradient clipping: max_norm = 1.0',
        'config': 'Add: torch.nn.utils.clip_grad_norm_(params, 1.0)'
    })

# 5. Policy collapse
if analysis.get('policy_collapsed', False):
    recommendations.append({
        'priority': 'HIGH',
        'issue': 'Policy collapsed to near-deterministic',
        'suggestion': 'Increase target entropy or use fixed alpha = 0.2',
        'config': 'TARGET_ENTROPY = -2.0 or ALPHA = 0.2 (fixed)'
    })

# 6. Alpha tuning
alpha_status = analysis.get('alpha_status', 'unknown')
if alpha_status == 'too_low':
    recommendations.append({
        'priority': 'MEDIUM',
        'issue': 'Alpha very low (insufficient exploration)',
        'suggestion': 'Increase target entropy: target_entropy = -dim_actions',
        'config': 'TARGET_ENTROPY = -2.0 (less negative = more exploration)'
    })
elif alpha_status == 'too_high':
    recommendations.append({
        'priority': 'MEDIUM',
        'issue': 'Alpha high (too much exploration)',
        'suggestion': 'Decrease target entropy or use fixed alpha',
        'config': 'TARGET_ENTROPY = -4.0 or ALPHA = 0.1 (fixed)'
    })

# 7. Speed preference
if analysis.get('too_cautious', False):
    recommendations.append({
        'priority': 'LOW',
        'issue': 'Agent prefers low speeds (too cautious)',
        'suggestion': 'Increase speed reward component or reduce crash penalty',
        'config': 'Review reward balance in compute_reward_research()'
    })

# 8. General stability
if len(recommendations) == 0:
    print("\n✅ NO CRITICAL ISSUES DETECTED")
    print("\nCurrent training appears stable. Recommendations:")
    print("  • Continue training for 100-200 more episodes")
    print("  • Monitor lap completion rate")
    print("  • Check if lap times are improving")
    print("  • Consider curriculum progression if mastery > 70%")
else:
    priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
    recommendations.sort(key=lambda x: priority_order[x['priority']])
    
    for i, rec in enumerate(recommendations, 1):
        emoji = {'HIGH': '🔴', 'MEDIUM': '🟡', 'LOW': '🟢'}[rec['priority']]
        print(f"\n{i}. {emoji} {rec['priority']} PRIORITY")
        print(f"   Issue: {rec['issue']}")
        print(f"   Recommendation: {rec['suggestion']}")
        print(f"   Config change: {rec['config']}")

print("\n" + "="*80)
print("📊 CURRENT HYPERPARAMETERS (from config)")
print("="*80)

# Try to read current config
try:
    import sys
    sys.path.insert(0, './sac')
    from config import Config
    
    print(f"\nLearning Rates:")
    print(f"  ACTOR_LR:  {Config.ACTOR_LR}")
    print(f"  CRITIC_LR: {Config.CRITIC_LR}")
    print(f"  ALPHA_LR:  {Config.ALPHA_LR}")
    
    print(f"\nNetwork Updates:")
    print(f"  TAU:         {Config.TAU}")
    print(f"  GAMMA:       {Config.GAMMA}")
    print(f"  BATCH_SIZE:  {Config.BATCH_SIZE}")
    
    print(f"\nExploration:")
    print(f"  ALPHA (if fixed): {getattr(Config, 'ALPHA', 'Auto-tuned')}")
    print(f"  TARGET_ENTROPY:   {getattr(Config, 'TARGET_ENTROPY', 'Auto (negative action dim)')}")
    
    print(f"\nTraining:")
    print(f"  MAX_STEPS:        {Config.MAX_STEPS}")
    print(f"  START_TIMESTEPS:  {Config.START_TIMESTEPS}")
    print(f"  REWARD_FUNCTION:  {Config.REWARD_FUNCTION}")
except Exception as e:
    print(f"⚠️  Could not load config: {e}")

print("\n" + "="*80)
print("🎨 GENERATING VISUALIZATIONS")
print("="*80)

# Create comprehensive visualization
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

axes = {
    'critic_loss': fig.add_subplot(gs[0, 0]),
    'actor_loss': fig.add_subplot(gs[0, 1]),
    'alpha': fig.add_subplot(gs[0, 2]),
    'q_values': fig.add_subplot(gs[1, 0]),
    'policy_steering': fig.add_subplot(gs[1, 1]),
    'policy_speed': fig.add_subplot(gs[1, 2]),
    'critic_grad': fig.add_subplot(gs[2, 0]),
    'actor_grad': fig.add_subplot(gs[2, 1]),
    'entropy': fig.add_subplot(gs[2, 2]),
    'q1_hist': fig.add_subplot(gs[3, 0]),
    'steering_hist': fig.add_subplot(gs[3, 1]),
    'speed_hist': fig.add_subplot(gs[3, 2]),
}

fig.suptitle('SAC Training Analysis - Detailed Metrics', fontsize=16, fontweight='bold')

# Plot 1: Critic Loss
if 'Training/Critic_Loss' in data:
    ax = axes['critic_loss']
    df = data['Training/Critic_Loss']
    ax.plot(df['step'], df['value'], alpha=0.3)
    if len(df) > 50:
        df['smooth'] = df['value'].rolling(50, min_periods=1).mean()
        ax.plot(df['step'], df['smooth'], linewidth=2, color='red')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Critic Loss')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

# Plot 2: Actor Loss
if 'Training/Actor_Loss' in data:
    ax = axes['actor_loss']
    df = data['Training/Actor_Loss']
    ax.plot(df['step'], df['value'], alpha=0.3, color='orange')
    if len(df) > 50:
        df['smooth'] = df['value'].rolling(50, min_periods=1).mean()
        ax.plot(df['step'], df['smooth'], linewidth=2, color='darkred')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Actor Loss')
    ax.grid(True, alpha=0.3)

# Plot 3: Alpha
if 'SAC/Alpha' in data:
    ax = axes['alpha']
    df = data['SAC/Alpha']
    ax.plot(df['step'], df['value'], linewidth=2, color='green')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Alpha')
    ax.set_title('Temperature (Alpha)')
    ax.grid(True, alpha=0.3)

# Plot 4: Q-values
if 'Critic/Q1_Mean' in data:
    ax = axes['q_values']
    q1 = data['Critic/Q1_Mean']
    q2 = data['Critic/Q2_Mean']
    target = data['Critic/Target_Q_Mean']
    ax.plot(q1['step'], q1['value'], alpha=0.5, label='Q1', color='blue')
    ax.plot(q2['step'], q2['value'], alpha=0.5, label='Q2', color='cyan')
    ax.plot(target['step'], target['value'], alpha=0.5, label='Target Q', color='green')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Q-Value')
    ax.set_title('Q-Value Estimates')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 5: Policy Steering
if 'Policy/Steering_Mean' in data:
    ax = axes['policy_steering']
    mean_df = data['Policy/Steering_Mean']
    std_df = data['Policy/Steering_Std']
    ax.plot(mean_df['step'], mean_df['value'], label='Mean', linewidth=2)
    ax.plot(std_df['step'], std_df['value'], label='Std', linewidth=2, alpha=0.7)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Steering')
    ax.set_title('Policy Steering Output')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 6: Policy Speed
if 'Policy/Speed_Mean' in data:
    ax = axes['policy_speed']
    mean_df = data['Policy/Speed_Mean']
    std_df = data['Policy/Speed_Std']
    ax.plot(mean_df['step'], mean_df['value'], label='Mean', linewidth=2, color='purple')
    ax.plot(std_df['step'], std_df['value'], label='Std', linewidth=2, alpha=0.7, color='pink')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Speed (m/s)')
    ax.set_title('Policy Speed Output')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 7: Critic Gradients
if 'Training/Critic_Grad_Norm' in data:
    ax = axes['critic_grad']
    df = data['Training/Critic_Grad_Norm']
    ax.plot(df['step'], df['value'], alpha=0.3)
    if len(df) > 50:
        df['smooth'] = df['value'].rolling(50, min_periods=1).mean()
        ax.plot(df['step'], df['smooth'], linewidth=2, color='red')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Gradient Norm')
    ax.set_title('Critic Gradient Norm')
    ax.grid(True, alpha=0.3)

# Plot 8: Actor Gradients
if 'Training/Actor_Grad_Norm' in data:
    ax = axes['actor_grad']
    df = data['Training/Actor_Grad_Norm']
    ax.plot(df['step'], df['value'], alpha=0.3, color='orange')
    if len(df) > 50:
        df['smooth'] = df['value'].rolling(50, min_periods=1).mean()
        ax.plot(df['step'], df['smooth'], linewidth=2, color='darkred')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Gradient Norm')
    ax.set_title('Actor Gradient Norm')
    ax.grid(True, alpha=0.3)

# Plot 9: Entropy
if 'SAC/Entropy' in data:
    ax = axes['entropy']
    df = data['SAC/Entropy']
    ax.plot(df['step'], df['value'], linewidth=2, color='brown')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Entropy')
    ax.set_title('Policy Entropy')
    ax.grid(True, alpha=0.3)

# Plot 10: Q1 Histogram (recent)
if 'Critic/Q1_Mean' in data:
    ax = axes['q1_hist']
    df = data['Critic/Q1_Mean'].tail(200)
    ax.hist(df['value'], bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax.set_xlabel('Q1 Value')
    ax.set_ylabel('Frequency')
    ax.set_title('Q1 Distribution (last 200)')
    ax.grid(True, alpha=0.3, axis='y')

# Plot 11: Steering Histogram (recent)
if 'Policy/Steering_Mean' in data:
    ax = axes['steering_hist']
    df = data['Policy/Steering_Mean'].tail(200)
    ax.hist(df['value'], bins=30, alpha=0.7, color='green', edgecolor='black')
    ax.set_xlabel('Steering Mean')
    ax.set_ylabel('Frequency')
    ax.set_title('Steering Distribution (last 200)')
    ax.grid(True, alpha=0.3, axis='y')

# Plot 12: Speed Histogram (recent)
if 'Policy/Speed_Mean' in data:
    ax = axes['speed_hist']
    df = data['Policy/Speed_Mean'].tail(200)
    ax.hist(df['value'], bins=30, alpha=0.7, color='purple', edgecolor='black')
    ax.set_xlabel('Speed Mean (m/s)')
    ax.set_ylabel('Frequency')
    ax.set_title('Speed Distribution (last 200)')
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plot_path = os.path.join(PLOT_DIR, 'sac_deep_analysis.png')
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"\n✅ Saved comprehensive visualization: {plot_path}")

print("\n" + "="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)
print(f"\n📊 Analyzed {analysis['total_updates']} training updates")
print(f"📈 Visualizations saved to: {PLOT_DIR}")
print("\n💡 Next Steps:")
print("  1. Review the priority recommendations above")
print("  2. Check the comprehensive visualization plot")
print("  3. Implement suggested hyperparameter changes if needed")
print("  4. Continue training and re-analyze after 50-100 more episodes")
print("  5. Monitor lap completion rate and episode rewards")
print("\n" + "="*80)
