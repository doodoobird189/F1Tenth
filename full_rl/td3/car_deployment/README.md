# F1TENTH Real Car Deployment

Real-world deployment system for trained TD3 agents on physical F1TENTH vehicles using ROS2 Jazzy integration.

## 📋 Overview

This deployment system bridges trained TD3 models with real F1TENTH hardware through:
- **ROS2 Integration**: Real-time communication with car systems
- **Gazebo Simulation**: Safe testing before real deployment
- **State Synchronization**: Consistent state processing between training and deployment
- **Safety Systems**: Built-in collision avoidance and emergency stops

## 🏗️ Directory Structure

```
car_deployment/
├── td3_ros_driver.py           # Main ROS2 deployment node
├── *.pth                       # Trained model checkpoints
├── maps/                       # Custom map files
├── ros2_ws/                    # ROS2 workspace
│   ├── src/                    # ROS2 source packages
│   │   └── f1tenth_gym_ros/    # F1TENTH bridge package
│   └── build/                  # Compiled packages
└── README.md                   # This file
```

## 🚀 Quick Start

### Prerequisites
- ROS2 Jazzy installed and sourced
- F1TENTH gym_ros package
- **⚠️ Need to train new TD3 model with enhanced architecture!**
- Gazebo (for simulation testing)

### 1. Train TD3 model first!

> **Important:** All existing models were cleared. Train a new TD3 model with the enhanced 3-channel LiDAR architecture.

```bash
cd /home/ethan/F1Tenth/full_rl/td3
python main.py  # Train with new architecture (richer LiDAR features)
```

### 2. Environment Setup
```bash
# Source ROS2
source /opt/ros/jazzy/setup.bash

# Build ROS2 workspace
cd ros2_ws
colcon build
source install/setup.bash
```

### 2. Simulation Testing
```bash
# Terminal 1: Launch Gazebo simulation
ros2 launch f1tenth_gym_ros gym_bridge_launch.py

# Terminal 2: Run TD3 driver
python td3_ros_driver.py
```

### 3. Real Car Deployment
```bash
# Ensure car systems are active
# Run TD3 driver with real car topics
python td3_ros_driver.py --real-car
```

## 🎯 Key Features

### State Processing
- **Consistent Pipeline**: Identical to training state processing
- **LiDAR Integration**: 1080-point scan processing
- **Dynamics Sync**: Real-time velocity and pose tracking
- **State Dimension**: 1083 (1080 LiDAR + 3 dynamics)

### Action Execution
- **Continuous Control**: Smooth steering and speed commands
- **Safety Limits**: Configurable speed and steering constraints
- **Real-time Response**: ~50Hz control loop for responsive driving

### Safety Systems
- **Emergency Stop**: Immediate halt on collision detection
- **Speed Limiting**: Maximum speed constraints (default: 2 m/s)
- **Boundary Detection**: Track limit awareness
- **Timeout Protection**: Automatic stop on communication loss

## ⚙️ Configuration

### Model Loading
```python
# In td3_ros_driver.py
MODEL_PATH = "./best_eval_checkpoint.pth"
STATE_DIM = 1083
ACTION_DIM = 2
```

### Safety Parameters
```python
MAX_SPEED = 2.0      # m/s
MAX_STEERING = 0.8   # radians
EMERGENCY_BRAKE_DISTANCE = 0.5  # meters
```

### ROS2 Topics
```python
# Subscriptions
/scan                 # LiDAR data
/odom                # Vehicle odometry
/pose                # Vehicle pose

# Publications  
/drive               # Drive commands (AckermannDriveStamped)
/emergency_brake     # Emergency stop
```

## 🚗 Deployment Process

### 1. Model Preparation
```bash
# Copy trained model to deployment directory
cp ../models/best_checkpoint.pth ./

# Verify model compatibility
python -c "import torch; print(torch.load('best_checkpoint.pth').keys())"
```

### 2. State Verification
```bash
# Test state processing pipeline
python td3_ros_driver.py --test-state

# Should output: "State dimension: 1083"
```

### 3. Simulation Testing
```bash
# Launch simulation environment
ros2 launch f1tenth_gym_ros gym_bridge_launch.py

# In new terminal: run driver
python td3_ros_driver.py --sim

# Verify autonomous driving in simulation
```

### 4. Real Car Testing
```bash
# Ensure car hardware is ready
# Run with real car configuration
python td3_ros_driver.py --real

# Monitor performance and safety systems
```

## 📊 Monitoring & Debugging

### Real-time Monitoring
```bash
# Monitor drive commands
ros2 topic echo /drive

# Check state processing
ros2 topic echo /td3_debug

# View LiDAR data
rviz2 -d config/f1tenth.rviz
```

### Debug Information
- **State Processing**: Real-time state vector logging
- **Action Output**: Steering and speed command logging  
- **Safety Triggers**: Emergency brake activation logging
- **Performance Metrics**: Loop timing and frequency

### Common Debug Commands
```bash
# Check ROS2 topics
ros2 topic list

# Monitor specific topic
ros2 topic echo /scan --once

# Check node status
ros2 node info /td3_driver

# View computational graph
rqt_graph
```

## 🛡️ Safety Features

### Emergency Systems
1. **Collision Avoidance**: Automatic braking when obstacles detected
2. **Speed Limiting**: Configurable maximum speed enforcement
3. **Steering Limits**: Prevents excessive steering angles
4. **Timeout Protection**: Stops car if control signals lost

### Monitoring Systems
1. **Real-time Logging**: All safety events recorded
2. **Performance Tracking**: Control loop timing monitoring
3. **Health Checks**: System status verification
4. **Human Override**: Emergency manual control capability

## 🔧 Hardware Integration

### Required Hardware
- F1TENTH vehicle platform
- LIDAR sensor (compatible with /scan topic)
- Odometry system (wheel encoders/IMU)
- VESC motor controller
- Jetson or similar compute platform

### Hardware Configuration
1. **LIDAR Setup**: Ensure 270° scan range, 1080 points
2. **Odometry Calibration**: Accurate velocity/pose feedback
3. **Motor Limits**: Configure VESC safety parameters
4. **Network Setup**: Reliable ROS2 communication

## 🐛 Troubleshooting

### Common Issues

**Model Loading Errors**
```bash
# Check model file exists and is valid
ls -la *.pth
python -c "import torch; torch.load('model.pth')"
```

**State Dimension Mismatch**
```bash
# Verify LiDAR scan size
ros2 topic echo /scan --once | grep ranges | wc

# Should output 1080 points
```

**ROS2 Communication Issues**
```bash
# Check ROS2 environment
env | grep ROS
source /opt/ros/jazzy/setup.bash
```

**Performance Issues**
```bash
# Monitor CPU/GPU usage
htop
nvidia-smi

# Check control loop frequency
ros2 topic hz /drive
```

### Safety Troubleshooting
- **Emergency Brake Stuck**: Check collision detection thresholds
- **Slow Response**: Verify control loop timing
- **Steering Issues**: Check action scaling parameters
- **Speed Problems**: Verify velocity feedback accuracy

## 📈 Performance Optimization

### Inference Speed
- Model runs on GPU when available
- Optimized state processing pipeline
- Minimal latency from sensor to action

### Real-time Guarantees
- 50Hz control loop target
- Predictable execution timing
- Low-latency safety systems

## 🚀 Advanced Usage

### Custom Maps
```bash
# Add custom map to maps/ directory
# Update launch configuration
# Test in simulation first
```

### Parameter Tuning
```bash
# Edit safety parameters in td3_ros_driver.py
# Adjust for specific track/vehicle characteristics
# Test thoroughly in simulation
```

### Multi-Agent Setup
```bash
# Configure unique ROS2 namespaces
# Deploy multiple TD3 agents
# Implement coordination protocols
```

## 📚 References

- [F1TENTH](https://f1tenth.org/): Platform documentation
- [ROS2 Jazzy](https://docs.ros.org/): ROS2 documentation
- [f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros): Bridge package

---

**Ready for real-world autonomous racing! 🏁**