#!/usr/bin/env python3
"""
Deep Analysis of SAC Training Logs
Analyzes TensorBoard logs and provides hyperparameter recommendations
"""

import os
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
print("🔬 DEEP ANALYSIS OF SAC TRAINING LOGS")
print("="*80)

# Load TensorBoard logs
def load_tensorboard_logs(log_dir):
    """Load all metrics from TensorBoard logs"""
    event_files = list(Path(log_dir).glob('events.out.tfevents.*'))
    if not event_files:
        print(f"❌ No TensorBoard log files found in {log_dir}")
        return None
    
    print(f"\n📁 Found {len(event_files)} TensorBoard log files")
    
    # Use the most recent file
    event_file = max(event_files, key=lambda p: p.stat().st_mtime)
    print(f"📊 Loading: {event_file.name}")
    
    ea = event_accumulator.EventAccumulator(str(event_file))
    ea.Reload()
    
    # Get all available scalar tags
    tags = ea.Tags()['scalars']
    print(f"\n📈 Available metrics: {len(tags)}")
    for tag in sorted(tags):
        print(f"  • {tag}")
    
    # Extract data
    data = {}
    for tag in tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = pd.DataFrame({'step': steps, 'value': values})
    
    return data

# Load data
data = load_tensorboard_logs(LOG_DIR)

if data is None:
    print("\n❌ Cannot proceed without log data")
    exit(1)

print("\n" + "="*80)
print("📊 TRAINING METRICS ANALYSIS")
print("="*80)

# Helper function to get latest values
def get_recent_stats(df, window=50):
    """Get statistics for recent window"""
    if len(df) < window:
        window = len(df)
    recent = df.tail(window)
    return {
        'mean': recent['value'].mean(),
        'std': recent['value'].std(),
        'min': recent['value'].min(),
        'max': recent['value'].max(),
        'trend': 'increasing' if recent['value'].iloc[-1] > recent['value'].iloc[0] else 'decreasing'
    }

# Analyze each metric
analysis = {}

# 1. EPISODE REWARD
if 'train/episode_reward' in data:
    df = data['train/episode_reward']
    recent = get_recent_stats(df, window=50)
    all_time = {
        'mean': df['value'].mean(),
        'std': df['value'].std(),
        'max': df['value'].max(),
        'episodes': len(df)
    }
    
    print("\n🎯 EPISODE REWARD")
    print(f"  Total episodes: {all_time['episodes']}")
    print(f"  All-time average: {all_time['mean']:.1f} ± {all_time['std']:.1f}")
    print(f"  All-time max: {all_time['max']:.1f}")
    print(f"  Recent 50 episodes: {recent['mean']:.1f} ± {recent['std']:.1f}")
    print(f"  Recent range: [{recent['min']:.1f}, {recent['max']:.1f}]")
    print(f"  Trend: {recent['trend']}")
    
    analysis['reward'] = {
        'recent_mean': recent['mean'],
        'recent_std': recent['std'],
        'all_mean': all_time['mean'],
        'max': all_time['max'],
        'trend': recent['trend'],
        'episodes': all_time['episodes']
    }

# 2. CRITIC LOSS
if 'train/critic_loss' in data:
    df = data['train/critic_loss']
    recent = get_recent_stats(df, window=100)
    
    print("\n📉 CRITIC LOSS")
    print(f"  Recent 100 updates: {recent['mean']:.4f} ± {recent['std']:.4f}")
    print(f"  Recent range: [{recent['min']:.4f}, {recent['max']:.4f}]")
    print(f"  Trend: {recent['trend']}")
    
    # Check for instability
    if recent['std'] > recent['mean']:
        print("  ⚠️  HIGH VARIANCE - Critic loss is unstable!")
    
    analysis['critic_loss'] = {
        'recent_mean': recent['mean'],
        'recent_std': recent['std'],
        'trend': recent['trend'],
        'stable': recent['std'] < recent['mean']
    }

# 3. ACTOR LOSS
if 'train/actor_loss' in data:
    df = data['train/actor_loss']
    recent = get_recent_stats(df, window=100)
    
    print("\n🎭 ACTOR LOSS")
    print(f"  Recent 100 updates: {recent['mean']:.4f} ± {recent['std']:.4f}")
    print(f"  Recent range: [{recent['min']:.4f}, {recent['max']:.4f}]")
    print(f"  Trend: {recent['trend']}")
    
    analysis['actor_loss'] = {
        'recent_mean': recent['mean'],
        'recent_std': recent['std'],
        'trend': recent['trend']
    }

# 4. ALPHA (TEMPERATURE)
if 'train/alpha' in data:
    df = data['train/alpha']
    recent = get_recent_stats(df, window=100)
    
    print("\n🌡️  ALPHA (TEMPERATURE)")
    print(f"  Recent 100 updates: {recent['mean']:.6f} ± {recent['std']:.6f}")
    print(f"  Recent range: [{recent['min']:.6f}, {recent['max']:.6f}]")
    print(f"  Trend: {recent['trend']}")
    
    # Check if alpha has converged
    if recent['std'] < 0.001:
        print("  ✅ Alpha has converged")
    else:
        print("  🔄 Alpha still adjusting")
    
    analysis['alpha'] = {
        'recent_mean': recent['mean'],
        'recent_std': recent['std'],
        'trend': recent['trend'],
        'converged': recent['std'] < 0.001
    }

# 5. LAP COMPLETION RATE
if 'train/lap_count' in data:
    df = data['train/lap_count']
    total_laps = df['value'].iloc[-1] if len(df) > 0 else 0
    episodes = analysis['reward']['episodes']
    lap_rate = total_laps / episodes if episodes > 0 else 0
    
    print("\n🏁 LAP COMPLETION")
    print(f"  Total laps completed: {int(total_laps)}")
    print(f"  Lap completion rate: {lap_rate:.2%}")
    
    if lap_rate < 0.1:
        print("  ❌ LOW - Agent struggling to complete laps")
    elif lap_rate < 0.5:
        print("  ⚠️  MODERATE - Agent completing some laps")
    else:
        print("  ✅ GOOD - Agent completing laps consistently")
    
    analysis['lap_rate'] = lap_rate

# 6. PROGRESS
if 'train/progress' in data:
    df = data['train/progress']
    recent = get_recent_stats(df, window=50)
    
    print("\n📍 PROGRESS")
    print(f"  Recent 50 episodes: {recent['mean']:.3f} ({recent['mean']*100:.1f}%)")
    print(f"  Recent range: [{recent['min']:.3f}, {recent['max']:.3f}]")
    
    if recent['mean'] < 0.3:
        print("  ❌ LOW - Agent not making much progress")
    elif recent['mean'] < 0.7:
        print("  ⚠️  MODERATE - Agent making partial progress")
    else:
        print("  ✅ GOOD - Agent making strong progress")
    
    analysis['progress'] = recent['mean']

# 7. STEPS PER EPISODE
if 'train/episode_steps' in data:
    df = data['train/episode_steps']
    recent = get_recent_stats(df, window=50)
    
    print("\n⏱️  EPISODE LENGTH")
    print(f"  Recent 50 episodes: {recent['mean']:.0f} ± {recent['std']:.0f} steps")
    print(f"  Recent range: [{recent['min']:.0f}, {recent['max']:.0f}]")
    
    analysis['episode_length'] = recent['mean']

print("\n" + "="*80)
print("🎯 HYPERPARAMETER RECOMMENDATIONS")
print("="*80)

recommendations = []

# Analyze reward trends
if 'reward' in analysis:
    reward_info = analysis['reward']
    
    print("\n1️⃣  REWARD PERFORMANCE")
    if reward_info['recent_mean'] < -50:
        print("  ❌ POOR: Agent crashing frequently")
        recommendations.append({
            'issue': 'Very low rewards (frequent crashes)',
            'suggestion': 'Reduce learning rates (actor: 1e-4, critic: 3e-4)',
            'priority': 'HIGH'
        })
    elif reward_info['recent_mean'] < 50:
        print("  ⚠️  BELOW TARGET: Agent learning but struggling")
        recommendations.append({
            'issue': 'Below-target rewards',
            'suggestion': 'Consider increasing entropy weight or reducing discount factor',
            'priority': 'MEDIUM'
        })
    elif reward_info['recent_mean'] > 300:
        print("  ✅ EXCELLENT: Agent performing very well!")
    else:
        print("  ✅ GOOD: Agent making progress")
    
    # Check variance
    if reward_info['recent_std'] > 100:
        print("  ⚠️  HIGH VARIANCE: Inconsistent performance")
        recommendations.append({
            'issue': 'High reward variance',
            'suggestion': 'Increase batch size (512→1024) or reduce learning rates',
            'priority': 'MEDIUM'
        })

# Analyze critic loss
if 'critic_loss' in analysis:
    critic = analysis['critic_loss']
    
    print("\n2️⃣  CRITIC STABILITY")
    if not critic['stable']:
        print("  ❌ UNSTABLE: Critic loss has high variance")
        recommendations.append({
            'issue': 'Unstable critic loss',
            'suggestion': 'Reduce critic LR (3e-4 → 1e-4) and increase tau (0.005 → 0.01)',
            'priority': 'HIGH'
        })
    else:
        print("  ✅ STABLE: Critic loss is converging")

# Analyze alpha
if 'alpha' in analysis:
    alpha = analysis['alpha']
    
    print("\n3️⃣  EXPLORATION (ALPHA)")
    if alpha['recent_mean'] < 0.01:
        print("  ⚠️  LOW: Alpha very low - might be too greedy")
        if alpha['converged']:
            recommendations.append({
                'issue': 'Alpha converged to very low value',
                'suggestion': 'Consider increasing target entropy or using fixed alpha=0.1',
                'priority': 'LOW'
            })
    elif alpha['recent_mean'] > 0.5:
        print("  ⚠️  HIGH: Alpha high - too much exploration")
        recommendations.append({
            'issue': 'High alpha (too much exploration)',
            'suggestion': 'Reduce target entropy or use fixed alpha=0.2',
            'priority': 'MEDIUM'
        })
    else:
        print("  ✅ GOOD: Alpha in reasonable range")

# Analyze lap completion
if 'lap_rate' in analysis:
    lap_rate = analysis['lap_rate']
    
    print("\n4️⃣  LAP COMPLETION RATE")
    if lap_rate < 0.2:
        print("  ❌ LOW: Agent rarely completing laps")
        recommendations.append({
            'issue': 'Low lap completion rate',
            'suggestion': 'Increase warmup steps, reduce max speed, or simplify reward',
            'priority': 'HIGH'
        })
    elif lap_rate > 0.8:
        print("  ✅ EXCELLENT: High lap completion")
        recommendations.append({
            'issue': 'Excellent performance - consider harder curriculum',
            'suggestion': 'Unlock more challenging tracks or increase speed limits',
            'priority': 'LOW'
        })
    else:
        print("  ✅ GOOD: Reasonable lap completion")

# Analyze progress
if 'progress' in analysis:
    progress = analysis['progress']
    
    print("\n5️⃣  TRACK PROGRESS")
    if progress < 0.5:
        print("  ❌ LOW: Agent not reaching halfway")
        recommendations.append({
            'issue': 'Low track progress',
            'suggestion': 'Check reward function balance - progress should dominate',
            'priority': 'HIGH'
        })

# Analyze episode length
if 'episode_length' in analysis:
    length = analysis['episode_length']
    
    print("\n6️⃣  EPISODE LENGTH")
    if length < 500:
        print("  ❌ SHORT: Episodes ending quickly (crashes)")
        recommendations.append({
            'issue': 'Very short episodes',
            'suggestion': 'Reduce learning rates and increase warmup period',
            'priority': 'HIGH'
        })
    elif length > 5000:
        print("  ✅ LONG: Agent surviving well")

print("\n" + "="*80)
print("📋 PRIORITY RECOMMENDATIONS")
print("="*80)

if not recommendations:
    print("\n✅ No critical issues detected!")
    print("   Training appears to be progressing well.")
    print("   Continue monitoring for another 100-200 episodes.")
else:
    # Sort by priority
    priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
    recommendations.sort(key=lambda x: priority_order[x['priority']])
    
    for i, rec in enumerate(recommendations, 1):
        priority_emoji = {'HIGH': '🔴', 'MEDIUM': '🟡', 'LOW': '🟢'}
        print(f"\n{i}. {priority_emoji[rec['priority']]} {rec['priority']} PRIORITY")
        print(f"   Issue: {rec['issue']}")
        print(f"   Suggestion: {rec['suggestion']}")

print("\n" + "="*80)
print("🎨 GENERATING VISUALIZATIONS")
print("="*80)

# Create comprehensive visualization
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle('SAC Training Analysis', fontsize=16, fontweight='bold')

# Plot 1: Episode Reward
if 'train/episode_reward' in data:
    ax = axes[0, 0]
    df = data['train/episode_reward']
    ax.plot(df['step'], df['value'], alpha=0.3, label='Raw')
    # Rolling average
    if len(df) > 10:
        window = min(50, len(df) // 10)
        df['rolling'] = df['value'].rolling(window=window, min_periods=1).mean()
        ax.plot(df['step'], df['rolling'], linewidth=2, label=f'{window}-ep avg', color='red')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Episode Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 2: Critic Loss
if 'train/critic_loss' in data:
    ax = axes[0, 1]
    df = data['train/critic_loss']
    ax.plot(df['step'], df['value'], alpha=0.5)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Critic Loss')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

# Plot 3: Actor Loss
if 'train/actor_loss' in data:
    ax = axes[1, 0]
    df = data['train/actor_loss']
    ax.plot(df['step'], df['value'], alpha=0.5, color='orange')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Actor Loss')
    ax.grid(True, alpha=0.3)

# Plot 4: Alpha
if 'train/alpha' in data:
    ax = axes[1, 1]
    df = data['train/alpha']
    ax.plot(df['step'], df['value'], linewidth=2, color='green')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Alpha')
    ax.set_title('Temperature (Alpha)')
    ax.grid(True, alpha=0.3)

# Plot 5: Progress
if 'train/progress' in data:
    ax = axes[2, 0]
    df = data['train/progress']
    ax.plot(df['step'], df['value'], alpha=0.3)
    if len(df) > 10:
        window = min(50, len(df) // 10)
        df['rolling'] = df['value'].rolling(window=window, min_periods=1).mean()
        ax.plot(df['step'], df['rolling'], linewidth=2, color='purple')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Progress (fraction of lap)')
    ax.set_title('Track Progress')
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Lap completion')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 6: Episode Length
if 'train/episode_steps' in data:
    ax = axes[2, 1]
    df = data['train/episode_steps']
    ax.plot(df['step'], df['value'], alpha=0.3)
    if len(df) > 10:
        window = min(50, len(df) // 10)
        df['rolling'] = df['value'].rolling(window=window, min_periods=1).mean()
        ax.plot(df['step'], df['rolling'], linewidth=2, color='brown')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Steps')
    ax.set_title('Episode Length')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(PLOT_DIR, 'sac_training_analysis.png')
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"\n✅ Saved visualization: {plot_path}")

print("\n" + "="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)
print(f"\n📊 Analyzed {analysis.get('reward', {}).get('episodes', 0)} episodes")
print(f"📈 Visualizations saved to: {PLOT_DIR}")
print("\nNext steps:")
print("  1. Review the priority recommendations above")
print("  2. Check the visualization plot for trends")
print("  3. Monitor for another 50-100 episodes")
print("  4. Adjust hyperparameters if needed")
print("\n" + "="*80)
