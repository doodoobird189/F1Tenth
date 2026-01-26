# F1TENTH Gym Environment - Reinforcement Learning Integration

This directory contains the F1TENTH Gym environment, specifically configured and optimized for deep reinforcement learning training with TD3 and SAC algorithms.

## 📋 Overview

The F1TENTH Gym provides a realistic simulation environment for autonomous racing research. This setup is optimized for:
- **High-dimensional State Spaces**: 1080-point LiDAR observations
- **Continuous Action Spaces**: Precise steering and speed control
- **Multiple Track Layouts**: Diverse training environments
- **Realistic Physics**: Accurate vehicle dynamics simulation

## 🏗️ Directory Structure

```
f1tenth_gym/
├── gym/                        # Core gymnasium environment
│   └── f110_gym/              # F1TENTH specific implementation
│       ├── envs/              # Environment definitions
│       │   ├── maps/          # Track layouts and configurations
│       │   └── base_classes.py # Core simulation components
│       └── __init__.py        # Package initialization
├── examples/                   # Usage examples and tutorials
├── docs/                      # Documentation and guides
├── setup.py                   # Package installation script
├── LICENSE                    # MIT License
└── README.md                  # Original documentation
```

## 🎯 Key Features for RL Training

### Environment Characteristics
- **Observation Space**: High-dimensional LiDAR + vehicle dynamics
- **Action Space**: Continuous [steering_angle, speed] control
- **Physics Engine**: Realistic tire models and vehicle dynamics
- **Rendering**: Optional real-time visualization for debugging

### Track Variety
Available maps for curriculum learning:
- **Austin**: Beginner-friendly with wide turns
- **Catalunya**: Technical corners and elevation changes
- **Silverstone**: High-speed sections with chicanes
- **Nuerburgring**: Challenging layout with tight corners
- **YasMarina**: Modern F1 circuit design
- **Sepang**: Mix of technical and high-speed sections

### Customization Options
- **Integrator Types**: Euler, RK4 for different simulation fidelity
- **Scan Parameters**: Configurable LiDAR range and resolution
- **Vehicle Parameters**: Adjustable mass, wheelbase, tire properties
- **Map Loading**: Custom track import capabilities

## 🚀 Usage in RL Training

### Environment Creation
```python
import gymnasium as gym
import f110_gym

# Create environment with specific map
env = gym.make(
    'f110_gym:f110-v0',
    map='path/to/map',
    num_agents=1,
    timestep=0.01,
    integrator=Integrator.RK4
)
```

### State Processing
The environment provides rich observations:
```python
obs, _ = env.reset()
print(f"Observation keys: {obs.keys()}")
# Keys: ['scans', 'poses_x', 'poses_y', 'poses_theta', 
#        'linear_vels_x', 'linear_vels_y', 'ang_vels_z']

# Our RL agents use:
# - scans[0]: 1080 LiDAR points
# - linear_vels_x[0]: forward velocity
# - ang_vels_z[0]: yaw rate  
# - previous steering: from action history
```

### Action Execution
```python
# Continuous action space
action = [steering_angle, speed]  # [-1, 1] normalized
obs, reward, done, truncated, info = env.step(action)
```

## ⚙️ Configuration for RL

### Optimized Settings
Our RL training uses these optimized parameters:

#### Simulation Parameters
```python
timestep = 0.01          # 100Hz simulation
integrator = RK4         # High fidelity physics
scan_range = 30.0        # 30 meter LiDAR range
scan_resolution = 0.25   # 0.25 degree resolution (1080 points)
```

#### Vehicle Configuration
```python
wheelbase = 0.33         # F1TENTH standard wheelbase
mass = 3.47              # Vehicle mass (kg)
l_f = 0.15875           # Front axle to CG distance
l_r = 0.17145           # Rear axle to CG distance
```

### Map Integration
Maps are located in `gym/f110_gym/envs/maps/[map_name]/`:
```
map_name/
├── map_name_map.yaml    # Map configuration
├── map_name_map.png     # Occupancy grid image
└── map_name_raceline.csv # Optional racing line (if available)
```

## 🔧 Customization for Research

### Custom Reward Functions
The base environment provides minimal rewards. Our RL implementations add:
- Progress tracking along racing line
- Speed optimization incentives
- Collision penalties with recovery
- Lap time optimization

### State Augmentation
Base observations are augmented with:
- Previous action history
- Relative goal positioning
- Track boundary distances
- Velocity projections

### Action Scaling
Raw environment actions are in physical units:
```python
# Environment expects:
steering_angle: [-0.4189, 0.4189] radians (~24 degrees)
speed: [0.0, 8.0] m/s

# RL agents output normalized [-1, 1]
# Scaling applied in agent action methods
```

## 📊 Performance Considerations

### Computational Efficiency
- **Vectorized Operations**: Optimized LiDAR processing
- **Minimal Rendering**: Disabled during training for speed
- **Efficient Physics**: RK4 integrator balances accuracy and speed
- **Memory Management**: Efficient state representation

### Training Optimization
- **Fast Reset**: Quick environment reinitialization
- **Deterministic Seeds**: Reproducible experiments
- **Parallel Environments**: Multiple instances for data collection
- **GPU Compatibility**: CUDA acceleration support

## 🐛 Common Issues & Solutions

### Installation Issues
```bash
# Missing dependencies
pip install gymnasium pyyaml pillow numpy scipy

# Rendering issues on headless systems
export DISPLAY=:0  # For X11 forwarding
```

### Performance Issues
```bash
# Slow simulation
# Disable rendering during training
env = gym.make('f110_gym:f110-v0', render_mode=None)

# Memory leaks
# Proper environment cleanup
env.close()
```

### Map Loading Errors
```bash
# Invalid map path
# Use absolute paths or relative to working directory
map_path = os.path.abspath('path/to/map')
```

## 🔬 Research Applications

This environment setup supports:
- **Algorithm Comparison**: TD3 vs SAC performance analysis
- **Curriculum Learning**: Progressive difficulty training
- **Transfer Learning**: Cross-track generalization studies
- **Safety Research**: Collision avoidance and boundary detection
- **Multi-agent Systems**: Competitive racing scenarios

## 📚 References

- [F1TENTH Platform](https://f1tenth.org/): Official platform documentation
- [Gymnasium](https://gymnasium.farama.org/): RL environment standard
- [Original Repository](https://github.com/f1tenth/f1tenth_gym): Upstream source
- [F1TENTH Gym Paper](https://arxiv.org/abs/2010.14992): Technical details

## 🚀 Advanced Usage

### Custom Map Creation
1. Create occupancy grid PNG (black=obstacle, white=free)
2. Generate YAML configuration file
3. Add to maps directory
4. Update curriculum configuration

### Multi-agent Training
```python
# Enable multiple vehicles
env = gym.make('f110_gym:f110-v0', num_agents=2)
# Returns observations/actions for all agents
```

### Real-time Visualization
```python
# Enable rendering for debugging
env = gym.make('f110_gym:f110-v0', render_mode='human')
env.render()  # Display current state
```

---

**Powering autonomous racing research! 🏁**
