# SAC Car Deployment

## Overview
This directory contains everything needed to deploy trained SAC models on real F1TENTH vehicles or in Gazebo simulation using ROS2.

## Directory Structure
```
car_deployment/
├── sac_ros_driver.py          # Main ROS2 driver for SAC
├── maps/                      # Track maps for testing
├── ros2_ws/                   # ROS2 workspace
│   ├── src/f1tenth_gym_ros/   # F1TENTH gym bridge
│   ├── build/, install/       # ROS2 build artifacts
│   └── logs/                  # ROS logs
└── README.md                  # This file
```

## Quick Start

### 1. Train SAC model with new architecture first!

> **⚠️ Important:** All existing models were cleared. You need to train a new SAC model with the enhanced 3-channel LiDAR architecture.

```bash
cd /home/ethan/F1Tenth/full_rl/sac
python main.py  # Train with new architecture (matches TD3 improvements)
```

### 2. Copy trained model to deployment
```bash
cp ../models/best_checkpoint.pth ./best_sac_model.pth
```

### 3. Launch Gazebo Simulation
```bash
cd ros2_ws/
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch src/f1tenth_gym_ros/launch/gym_bridge_launch.py
```

### 3. Run SAC Driver (in new terminal)
```bash
cd /home/ethan/F1Tenth/full_rl/sac/car_deployment/ros2_ws
source /opt/ros/jazzy/setup.bash
python3 ../sac_ros_driver.py
```

## SAC Driver Features

### Stochastic Policy Deployment
- **Deterministic Mode**: Uses actor.forward() for consistent deployment
- **State Processing**: Handles 1083-dim state (1080 LiDAR + 3 dynamics)
- **Action Scaling**: Outputs steering [-0.8, 0.8] and speed [1.0, 8.0]

### ROS2 Integration
- **Synchronized Input**: Time-synchronized LiDAR and odometry
- **Safety Handling**: Robust NaN/infinity handling for LiDAR data
- **Real-time Performance**: Optimized for low-latency control

### Model Loading
The driver automatically searches for SAC models in this order:
1. `best_sac_model.pth` (in car_deployment/)
2. `../data/models/best_checkpoint.pth` (fallback)
3. Other `.pth` files in data/models/

## Configuration

### Map Selection
Edit `ros2_ws/src/f1tenth_gym_ros/config/sim.yaml`:
```yaml
map_path: '/path/to/map'  # Change to desired track
```

### SAC Model Path
Edit `sac_ros_driver.py` line 23:
```python
model_path = '/path/to/your/trained/model.pth'
```

## Deployment Comparison: SAC vs TD3

| Feature | SAC | TD3 |
|---------|-----|-----|
| **Policy Type** | Stochastic (entropy regularized) | Deterministic |
| **Deployment Mode** | Deterministic forward pass | Direct action output |
| **Exploration** | Natural via policy entropy | Not applicable (deployment) |
| **Consistency** | High (with deterministic mode) | Very High |
| **Action Space** | Continuous with entropy | Continuous deterministic |

## Testing and Validation

### 1. Test in Simulation
- Use Austin map (configured by default)
- Monitor RViz for vehicle behavior
- Check terminal output for SAC driver logs

### 2. Performance Monitoring
```bash
# Monitor ROS topics
ros2 topic echo /drive
ros2 topic echo /scan
ros2 topic echo /ego_racecar/odom

# Check system performance
htop  # Monitor CPU/memory usage
```

### 3. Compare with TD3
- Run both SAC and TD3 drivers on same track
- Compare lap times and stability
- Analyze driving behavior differences

## Troubleshooting

### Model Loading Issues
```bash
# Check if model file exists
ls -la best_sac_model.pth

# Verify model format
python3 -c "import torch; print(torch.load('best_sac_model.pth', weights_only=True).keys())"
```

### ROS2 Connection Issues
```bash
# Check ROS2 topics
ros2 topic list

# Verify gym bridge is running
ros2 node list | grep gym_bridge
```

### Performance Issues
- Ensure SAC model is in eval() mode
- Check for CUDA/CPU compatibility
- Monitor synchronization tolerance (50ms default)

## Real Vehicle Deployment

For deployment on actual F1TENTH cars:
1. Ensure proper ROS2 hardware drivers
2. Calibrate action scaling for your vehicle
3. Test in safe environment first
4. Monitor for real-time performance constraints

## Advanced Configuration

### Action Scaling Tuning
Modify in `sac_ros_driver.py`:
```python
# Adjust for your vehicle characteristics
steering = float(action[0]) * steering_scale_factor
speed = float(action[1]) * speed_scale_factor
```

### State Preprocessing
Customize LiDAR processing for your setup:
```python
# Adjust range limits, filtering, etc.
lidar_data = np.clip(lidar_data, min_range, max_range)
```

The SAC driver provides robust stochastic policy deployment with the same performance characteristics as your trained models!
