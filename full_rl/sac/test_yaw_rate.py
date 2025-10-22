"""
Test script to analyze yaw rate (ang_vels_z) statistics in F1TENTH environment
This will help determine proper normalization bounds
"""
import numpy as np
import gymnasium as gym
import f110_gym
from f110_gym.envs.base_classes import Integrator
import os
import sys

# Add parent directory to path
sys.path.append('..')

from config import Config


def test_yaw_rate_statistics(episodes=5, steps_per_episode=1000):
    """
    Test yaw rate statistics with various actions
    """
    # Create environment
    map_name = "Austin"
    map_path = os.path.join(
        os.path.dirname(__file__),
        f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_map'
    )
    
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
        render_mode=None
    )
    
    yaw_rates = []
    velocities = []
    steering_angles = []
    
    print("\n" + "="*80)
    print("Testing Yaw Rate Statistics")
    print("="*80)
    print(f"Episodes: {episodes}")
    print(f"Steps per episode: {steps_per_episode}")
    print(f"Max steering: ±0.8 rad")
    print(f"Speed range: 1.0 - {Config.MAX_SPEED} m/s")
    print("="*80 + "\n")
    
    for ep in range(episodes):
        obs, _ = env.reset()
        
        for step in range(steps_per_episode):
            # Random action
            steering = np.random.uniform(-0.8, 0.8)
            speed = np.random.uniform(1.0, Config.MAX_SPEED)
            action = np.array([[steering, speed]])
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Extract yaw rate
            yaw_rate = obs.get('ang_vels_z', [0.0])[0]
            vx = obs.get('linear_vels_x', [0.0])[0]
            
            yaw_rates.append(yaw_rate)
            velocities.append(vx)
            steering_angles.append(steering)
            
            if terminated or truncated:
                break
        
        print(f"Episode {ep+1}/{episodes} complete - {step+1} steps")
    
    env.close()
    
    # Convert to numpy arrays
    yaw_rates = np.array(yaw_rates)
    velocities = np.array(velocities)
    steering_angles = np.array(steering_angles)
    
    # Calculate statistics
    print("\n" + "="*80)
    print("YAW RATE STATISTICS")
    print("="*80)
    print(f"Total samples: {len(yaw_rates)}")
    print(f"\nYaw Rate (ang_vels_z):")
    print(f"  Min:       {np.min(yaw_rates):.4f} rad/s")
    print(f"  Max:       {np.max(yaw_rates):.4f} rad/s")
    print(f"  Mean:      {np.mean(yaw_rates):.4f} rad/s")
    print(f"  Std:       {np.std(yaw_rates):.4f} rad/s")
    print(f"  Median:    {np.median(yaw_rates):.4f} rad/s")
    print(f"  95th %ile: {np.percentile(yaw_rates, 95):.4f} rad/s")
    print(f"  99th %ile: {np.percentile(yaw_rates, 99):.4f} rad/s")
    print(f"  5th %ile:  {np.percentile(yaw_rates, 5):.4f} rad/s")
    print(f"  1st %ile:  {np.percentile(yaw_rates, 1):.4f} rad/s")
    
    print(f"\nVelocity (linear_vels_x):")
    print(f"  Min:       {np.min(velocities):.4f} m/s")
    print(f"  Max:       {np.max(velocities):.4f} m/s")
    print(f"  Mean:      {np.mean(velocities):.4f} m/s")
    print(f"  Std:       {np.std(velocities):.4f} m/s")
    
    print(f"\nSteering Angle:")
    print(f"  Min:       {np.min(steering_angles):.4f} rad")
    print(f"  Max:       {np.max(steering_angles):.4f} rad")
    print(f"  Mean:      {np.mean(steering_angles):.4f} rad")
    print(f"  Std:       {np.std(steering_angles):.4f} rad")
    
    # Theoretical maximum yaw rate calculation
    print("\n" + "="*80)
    print("THEORETICAL MAXIMUM YAW RATE")
    print("="*80)
    wheelbase = 0.33  # meters (F1TENTH car)
    max_steering = 0.8  # radians
    max_speed = Config.MAX_SPEED  # m/s
    
    # v * tan(steering) / wheelbase (bicycle model)
    theoretical_max = max_speed * np.tan(max_steering) / wheelbase
    print(f"Formula: v * tan(steering) / wheelbase")
    print(f"  Max speed: {max_speed} m/s")
    print(f"  Max steering: {max_steering} rad ({np.degrees(max_steering):.1f}°)")
    print(f"  Wheelbase: {wheelbase} m")
    print(f"  Theoretical max: {theoretical_max:.4f} rad/s")
    print(f"  Observed max: {np.max(np.abs(yaw_rates)):.4f} rad/s")
    print(f"  Ratio: {np.max(np.abs(yaw_rates)) / theoretical_max:.2%}")
    
    # Recommend normalization bounds
    print("\n" + "="*80)
    print("NORMALIZATION RECOMMENDATIONS")
    print("="*80)
    
    # Method 1: Use 99th percentile
    p99 = max(np.abs(np.percentile(yaw_rates, 99)), np.abs(np.percentile(yaw_rates, 1)))
    print(f"\n1. Based on 99th percentile:")
    print(f"   Clip range: [{-p99:.2f}, {p99:.2f}]")
    print(f"   Normalization: yaw_rate = np.clip(yaw_rate, {-p99:.2f}, {p99:.2f}) / {p99:.2f}")
    
    # Method 2: Use max observed + buffer
    max_obs = np.max(np.abs(yaw_rates))
    buffer_factor = 1.2
    max_with_buffer = max_obs * buffer_factor
    print(f"\n2. Based on max observed + 20% buffer:")
    print(f"   Clip range: [{-max_with_buffer:.2f}, {max_with_buffer:.2f}]")
    print(f"   Normalization: yaw_rate = np.clip(yaw_rate, {-max_with_buffer:.2f}, {max_with_buffer:.2f}) / {max_with_buffer:.2f}")
    
    # Method 3: Use theoretical max
    print(f"\n3. Based on theoretical maximum:")
    print(f"   Clip range: [{-theoretical_max:.2f}, {theoretical_max:.2f}]")
    print(f"   Normalization: yaw_rate = np.clip(yaw_rate, {-theoretical_max:.2f}, {theoretical_max:.2f}) / {theoretical_max:.2f}")
    
    # Method 4: Round to nice number
    nice_number = np.ceil(max_obs)
    print(f"\n4. Based on rounded maximum (nice number):")
    print(f"   Clip range: [{-nice_number:.1f}, {nice_number:.1f}]")
    print(f"   Normalization: yaw_rate = np.clip(yaw_rate, {-nice_number:.1f}, {nice_number:.1f}) / {nice_number:.1f}")
    
    # Current normalization
    print(f"\n5. Current normalization (divide by 3.0):")
    current_max_normalized = np.max(np.abs(yaw_rates)) / 3.0
    print(f"   Current: yaw_rate / 3.0")
    print(f"   Max normalized value: {current_max_normalized:.4f}")
    if current_max_normalized > 1.5:
        print(f"   ⚠️  WARNING: Values exceed reasonable range!")
        print(f"   Some values will be > 1.0 or < -1.0")
    
    # Distribution analysis
    print("\n" + "="*80)
    print("VALUE DISTRIBUTION")
    print("="*80)
    bins = [-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10]
    hist, _ = np.histogram(yaw_rates, bins=bins)
    total = len(yaw_rates)
    
    print(f"Range             | Count    | Percentage")
    print(f"------------------+----------+-----------")
    for i in range(len(bins)-1):
        count = hist[i]
        pct = 100.0 * count / total
        print(f"[{bins[i]:6.1f}, {bins[i+1]:6.1f}) | {count:8d} | {pct:6.2f}%")
    
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    recommended_max = max(3.0, np.ceil(p99))
    print(f"\n✅ Recommended normalization:")
    print(f"   yaw_rate_raw = obs.get('ang_vels_z', [0.0])[0]")
    print(f"   yaw_rate = np.clip(yaw_rate_raw, {-recommended_max:.1f}, {recommended_max:.1f}) / {recommended_max:.1f}")
    print(f"\nThis will:")
    print(f"  - Capture 99% of observed values")
    print(f"  - Prevent extreme outliers from affecting training")
    print(f"  - Normalize to [-1, 1] range")
    print(f"  - Be consistent with other normalized features")
    print("="*80 + "\n")
    
    return {
        'yaw_rates': yaw_rates,
        'velocities': velocities,
        'steering_angles': steering_angles,
        'recommended_max': recommended_max,
        'theoretical_max': theoretical_max
    }


if __name__ == "__main__":
    print("\n🔬 Starting Yaw Rate Analysis...\n")
    results = test_yaw_rate_statistics(episodes=5, steps_per_episode=1000)
    print("✅ Analysis complete!")
