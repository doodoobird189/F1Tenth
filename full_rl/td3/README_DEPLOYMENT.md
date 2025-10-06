# 🏎️ F1TENTH TD3 Autonomous Racing System

## Overview

This repository contains a **Twin Delayed Deep Deterministic Policy Gradient (TD3)** reinforcement learning system for autonomous F1TENTH racing. The agent has been trained for **1500 episodes** on the Nürburgring track and is ready for deployment on both simulation and physical F1TENTH cars.

## 🎯 Quick Start

### Training Results
- **Episodes Trained**: 1500
- **Track**: Nürburgring (complex racing circuit)
- **Performance**: 8.0 m/s with intelligent steering
- **Model**: `models/checkpoint_ep_1500.pth`

### Test Your Trained Agent (Simulation)
```bash
# Activate environment
source venv/bin/activate

# Test TD3 agent with gymnasium visualization
python3 main.py --test --render

# Test with ROS integration (2D visualization)
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
ros2 run f1tenth_td3 td3_f1tenth_direct
```

## 📁 Repository Structure

```
├── 🧠 CORE TRAINING FILES
│   ├── main.py                    # Main training script
│   ├── td3.py                     # TD3 algorithm implementation
│   ├── model.py                   # Neural network architectures
│   ├── config.py                  # Training configuration
│   ├── buffer.py                  # Experience replay buffer
│   └── prioritized_buffer.py      # Prioritized experience replay
│
├── 📊 TRAINING OUTPUTS
│   ├── models/                    # Saved checkpoints
│   │   ├── checkpoint_ep_1500.pth # MAIN MODEL (Episode 1500)
│   │   ├── best_eval_checkpoint.pth
│   │   └── checkpoint_ep_*.pth    # Training checkpoints
│   ├── logs/                      # TensorBoard logs
│   └── plots/                     # Training curves
│
├── 🚗 ROS INTEGRATION
│   └── ros2_ws/                   # ROS 2 workspace
│       └── src/f1tenth_td3/
│           ├── f1tenth_td3/
│           │   ├── td3_f1tenth_direct.py    # Simulation node
│           │   └── td3_physical_car.py      # Physical car node
│           ├── launch/
│           │   ├── td3_driver.launch.py     # Simulation launch
│           │   └── td3_physical_car.launch.py # Physical car launch
│           ├── package.xml
│           └── setup.py
│
├── 🎮 SIMULATION ENVIRONMENT
│   └── f1tenth_gym/               # F1TENTH gymnasium environment
│
├── 🚀 DEPLOYMENT
│   ├── car_deployment/            # Physical car deployment files
│   └── td3_f1tenth_deployment_ep1500.tar.gz # Ready-to-deploy package
│
└── 📚 DOCUMENTATION
    ├── README.md                  # This file
    ├── requirements.txt           # Python dependencies
    └── MAP_CURRICULUM.md          # Training curriculum notes
```

## 🔧 Installation & Setup

### 1. Python Environment
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. ROS 2 Setup (for physical car deployment)
```bash
# Install ROS 2 Jazzy (Ubuntu 24.04)
sudo apt update
sudo apt install ros-jazzy-desktop-full

# Build ROS workspace
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select f1tenth_td3
source install/setup.bash
```

## 🏁 Usage

### Simulation Testing

#### Basic Gymnasium Test
```bash
source venv/bin/activate
python3 main.py --test --render
```

#### ROS Simulation Node
```bash
source venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash

# Run TD3 with ROS topics (publishes /scan, /odom, /drive)
ros2 run f1tenth_td3 td3_f1tenth_direct

# Or with launch file
ros2 launch f1tenth_td3 td3_driver.launch.py
```

### Physical Car Deployment

#### 1. Prepare Deployment Package
The deployment package is already created: `td3_f1tenth_deployment_ep1500.tar.gz`

#### 2. Transfer to Physical Car
```bash
# Transfer to F1TENTH car (replace with actual IP)
scp td3_f1tenth_deployment_ep1500.tar.gz racecar@[CAR_IP]:~/
```

#### 3. Setup on Physical Car
```bash
# SSH into car
ssh racecar@[CAR_IP]

# Extract and setup
tar -xzf td3_f1tenth_deployment_ep1500.tar.gz
cd td3_deployment

# Install dependencies
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip3 install numpy

# Build ROS workspace
cd ros2_ws
source /opt/ros/[ROS_DISTRO]/setup.bash
colcon build --packages-select f1tenth_td3
source install/setup.bash
```

#### 4. Run on Physical Car
```bash
# Launch TD3 autonomous driving
ros2 launch f1tenth_td3 td3_physical_car.launch.py

# With custom speed limit (safer for testing)
ros2 launch f1tenth_td3 td3_physical_car.launch.py max_speed:=2.0
```

## 🎛️ Configuration

### Training Parameters (config.py)
- **State dimension**: 1084 (1080 LiDAR + 4 dynamics)
- **Action dimension**: 2 (steering, speed)
- **Max speed**: 8.0 m/s (training), 3.0 m/s (physical car)
- **Max steering**: 0.8 radians

### ROS Topics

#### Published (by TD3 agent)
- `/drive` (ackermann_msgs/AckermannDriveStamped) - Steering and speed commands

#### Subscribed (physical car only)
- `/scan` (sensor_msgs/LaserScan) - LiDAR data
- `/odom` (nav_msgs/Odometry) - Position and velocity

#### Published (simulation only)
- `/scan` (sensor_msgs/LaserScan) - Simulated LiDAR
- `/odom` (nav_msgs/Odometry) - Simulated odometry

## 🛡️ Safety Notes

### Physical Car Deployment
- **Start with low speeds** (max_speed:=1.0 or 2.0)
- **Test in open area** without obstacles
- **Have emergency stop ready**
- **Monitor car behavior closely**
- **Ensure all sensors are working** (`ros2 topic list`, `ros2 topic echo /scan`)

### Expected Behavior
- TD3 agent makes decisions at 50Hz
- Speed typically 2-3 m/s on physical car
- Steering angles vary based on track perception
- Should avoid obstacles and navigate smoothly

## 🔍 Troubleshooting

### Common Issues

#### Model Loading Errors
```bash
# Check if model file exists
ls -la models/checkpoint_ep_1500.pth

# Verify model loads correctly
python3 -c "import torch; print(torch.load('models/checkpoint_ep_1500.pth', map_location='cpu')['episode'])"
```

#### ROS Topic Issues
```bash
# Check running topics
ros2 topic list

# Monitor sensor data
ros2 topic echo /scan --no-arr
ros2 topic echo /odom

# Check drive commands
ros2 topic echo /drive
```

#### Performance Issues
- Physical car uses CPU (normal, model still works)
- If very slow, check Python dependencies
- Ensure only necessary processes running

## 📊 Training Details

### Training Environment
- **Simulator**: F1TENTH Gym
- **Track**: Nürburgring (complex racing circuit)
- **Algorithm**: TD3 (Twin Delayed DDPG)
- **Training Episodes**: 1500
- **Replay Buffer**: Standard experience replay
- **Sensor**: 1080-point LiDAR (-135° to +135°)

### Performance Metrics
- Successfully completes Nürburgring track
- Average speed: 8.0 m/s in simulation
- Intelligent steering responses to track features
- Collision avoidance through LiDAR processing

## 🏆 Results

The TD3 agent demonstrates:
- **Autonomous navigation** of complex racing circuits
- **Speed optimization** (8.0 m/s sustained racing speed)
- **Obstacle avoidance** through LiDAR interpretation
- **Smooth driving** with coordinated steering and throttle
- **ROS compatibility** for physical car deployment

## 📝 Files Explained

### Core Training Files
- **`main.py`**: Main training loop, handles environment interaction and model saving
- **`td3.py`**: TD3 algorithm implementation with actor-critic networks
- **`model.py`**: Neural network architectures (actor and critic)
- **`config.py`**: Hyperparameters and training configuration

### ROS Integration
- **`td3_f1tenth_direct.py`**: Simulation node (runs gym internally, publishes ROS topics)
- **`td3_physical_car.py`**: Physical car node (subscribes to real sensors)
- **Launch files**: Easy startup for different configurations

### Model Checkpoints
- **`checkpoint_ep_1500.pth`**: **MAIN MODEL** - Use this for deployment
- **`best_eval_checkpoint.pth`**: Best performing model during training
- Other checkpoints: Saved every 50 episodes during training

## 🚀 Next Steps

1. **Test in simulation** to verify behavior
2. **Deploy to physical car** using provided package
3. **Monitor performance** and adjust speed limits as needed
4. **Fine-tune parameters** for specific track conditions
5. **Extend training** for more complex scenarios if desired

---

**Your TD3 F1TENTH racing agent is ready for autonomous racing! 🏁**
