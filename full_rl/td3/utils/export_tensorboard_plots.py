#!/usr/bin/env python3
"""
Export TensorBoard logs to publication-quality image files
"""

import os
import glob
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from collections import defaultdict

# Set up professional plotting style
sns.set_theme(style="whitegrid", context="talk", font_scale=1.2)
colors = sns.color_palette("deep")

# Global style tweaks for publication quality
plt.rcParams.update({
    'figure.dpi': 150,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 1.2,
    'axes.labelweight': 'bold',
    'axes.titlesize': 16,
    'axes.titlepad': 10,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'legend.frameon': False,
    'font.family': 'serif',
})

def extract_scalar_data(log_dir):
    """Extract scalar data from all TensorBoard log files"""
    
    # Find all event files
    event_files = glob.glob(os.path.join(log_dir, 'events.out.tfevents.*'))
    print(f"Found {len(event_files)} event files")
    
    all_data = defaultdict(list)
    
    for event_file in event_files:
        print(f"Processing: {os.path.basename(event_file)}")
        
        # Load the event file
        event_acc = EventAccumulator(event_file)
        event_acc.Reload()
        
        # Get all scalar tags
        scalar_tags = event_acc.Tags()['scalars']
        print(f"  Found scalar tags: {scalar_tags}")
        
        # Extract data for each tag
        for tag in scalar_tags:
            scalar_events = event_acc.Scalars(tag)
            
            for event in scalar_events:
                all_data[tag].append({
                    'step': event.step,
                    'value': event.value,
                    'wall_time': event.wall_time
                })
    
    return all_data

def plot_scalar_data(data, output_dir='../data/plots/tensorboard_exports'):
    """Plot scalar data and save as images"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    for tag, events in data.items():
        if not events:
            continue
            
        # Sort by step
        events.sort(key=lambda x: x['step'])
        
        steps = [e['step'] for e in events]
        values = [e['value'] for e in events]
        
        # Create the plot with professional styling
        plt.figure(figsize=(8, 5))
        plt.plot(steps, values, linewidth=2.5, color=colors[0], label='Raw', alpha=0.9)
        plt.title(f'{tag.replace("_", " ").title()}', fontsize=18, pad=12)
        plt.xlabel('Training Steps', fontsize=14)
        plt.ylabel(tag.split('/')[-1].replace('_', ' ').title(), fontsize=14)
        plt.grid(True, which='major', alpha=0.2)
        plt.grid(True, which='minor', alpha=0.1)
        plt.minorticks_on()
        
        # Add some statistical info with improved styling
        if len(values) > 10:
            # Moving average with professional styling
            window_size = min(len(values) // 10, 50)
            if window_size > 1:
                moving_avg = np.convolve(values, np.ones(window_size)/window_size, mode='valid')
                moving_steps = steps[window_size-1:]
                plt.plot(
                    moving_steps, moving_avg,
                    linestyle='--',
                    linewidth=3,
                    alpha=0.9,
                    color=colors[1],
                    label=f'Moving Avg (window={window_size})'
                )
        
        # Add statistical annotations
        plt.legend(frameon=False, fontsize=12)
        plt.text(
            0.02, 0.95,
            f"Final: {values[-1]:.2f}\nMean: {np.mean(values):.2f}",
            transform=plt.gca().transAxes,
            verticalalignment='top',
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.6)
        )
        
        # Save the plot
        safe_tag = tag.replace('/', '_').replace(' ', '_')
        filename = f"{safe_tag}.png"
        filepath = os.path.join(output_dir, filename)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=400, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {filepath}")
        
        # Also create a summary stats file
        stats_file = os.path.join(output_dir, f"{safe_tag}_stats.txt")
        with open(stats_file, 'w') as f:
            f.write(f"Statistics for {tag}\n")
            f.write(f"="*50 + "\n")
            f.write(f"Total data points: {len(values)}\n")
            f.write(f"Min value: {min(values):.6f}\n")
            f.write(f"Max value: {max(values):.6f}\n")
            f.write(f"Mean value: {np.mean(values):.6f}\n")
            f.write(f"Std deviation: {np.std(values):.6f}\n")
            f.write(f"Final value: {values[-1]:.6f}\n")
            if len(values) > 10:
                f.write(f"Final 10 mean: {np.mean(values[-10:]):.6f}\n")

def create_summary_plot(data, output_dir='../data/plots/tensorboard_exports'):
    """Create a summary plot with multiple metrics"""
    
    # Filter for the most important metrics
    important_tags = []
    for tag in data.keys():
        if any(keyword in tag.lower() for keyword in ['loss', 'reward', 'value', 'error']):
            important_tags.append(tag)
    
    if len(important_tags) > 1:
        fig, axes = plt.subplots(len(important_tags), 1, figsize=(8, 4 * len(important_tags)), sharex=True)
        if len(important_tags) == 1:
            axes = [axes]
        
        for i, tag in enumerate(important_tags):
            events = sorted(data[tag], key=lambda x: x['step'])
            steps = [e['step'] for e in events]
            values = [e['value'] for e in events]
            
            axes[i].plot(steps, values, linewidth=2.5, color=colors[i % len(colors)], alpha=0.9)
            axes[i].set_title(tag.replace('/', ' → ').replace('_', ' ').title(), fontsize=16, pad=10)
            axes[i].set_ylabel("Value", fontsize=13)
            axes[i].grid(alpha=0.2)
            
            # Add moving average if enough data
            if len(values) > 20:
                window_size = min(len(values) // 10, 50)
                if window_size > 1:
                    moving_avg = np.convolve(values, np.ones(window_size)/window_size, mode='valid')
                    moving_steps = steps[window_size-1:]
                    axes[i].plot(moving_steps, moving_avg, '--', linewidth=3, alpha=0.9, 
                               color=colors[(i+1) % len(colors)])
        
        plt.xlabel("Training Steps", fontsize=13)
        plt.tight_layout(pad=2.0)
        summary_path = os.path.join(output_dir, 'training_summary.png')
        plt.savefig(summary_path, dpi=400, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved summary plot: {summary_path}")

if __name__ == "__main__":
    log_dir = "../data/logs"
    output_dir = "../data/plots/tensorboard_exports"
    
    print("Extracting TensorBoard data...")
    data = extract_scalar_data(log_dir)
    
    if data:
        print(f"Found data for {len(data)} metrics")
        print("Creating individual plots...")
        plot_scalar_data(data, output_dir)
        
        print("Creating summary plot...")
        create_summary_plot(data, output_dir)
        
        print(f"\n✅ All plots exported to: {output_dir}")
        print(f"📊 Generated {len(data)} individual plots + 1 summary plot")
    else:
        print("❌ No scalar data found in TensorBoard logs")
