# F1TENTH TD3 ROS 2 Integration

This package provides a ROS 2 interface for deploying trained TD3 (Twin Delayed Deep Deterministic Policy Gradient) policies on the F1TENTH simulator in Gazebo.

## 🚀 Quick Start

### 1. Automated Setup (Recommended)

Run the automated setup script:

```bash
cd /home/ethan/F1Tenth/full_rl/ros_integration
./setup_ros2.sh
```

This will install:
- ROS 2 Jazzy
- F1TENTH simulator
- Required dependencies
- Build the TD3 driver package

### 2. Manual Setup

If you prefer manual installation:

#### Install ROS 2 Jazzy

```bash
# Add ROS 2 repository
sudo apt update
sudo apt install software-properties-common curl -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# Install ROS 2
sudo apt update
sudo apt install ros-jazzy-desktop -y

# Install additional packages
sudo apt install -y \
    python3-colcon-common-extensions \
    ros-jazzy-gazebo-ros-pkgs \
    ros-jazzy-ackermann-msgs
```

#### Setup Workspace

```bash
# Create workspace
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src

# Clone F1TENTH simulator
git clone https://github.com/f1tenth/f1tenth_simulator.git

# Copy TD3 package
cp -r /home/ethan/F1Tenth/full_rl/ros_integration ~/ros2_ws/src/f1tenth_td3

# Build
cd ~/ros2_ws
colcon build --packages-select f1tenth_td3

# Source
echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

## 🏁 Usage

### Start the Simulator

In Terminal 1:
```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch f1tenth_simulator simulator.launch.py
```

This launches Gazebo with the F1TENTH car. You should see:
- Gazebo window with racecar
- RViz window for visualization

### Run TD3 Driver

In Terminal 2:
```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash

# Use default model path
ros2 launch f1tenth_td3 td3_driver.launch.py

# Or specify custom model
ros2 launch f1tenth_td3 td3_driver.launch.py model_path:=/path/to/your/model.pth
```

### Launch Parameters

You can customize the driver behavior:

```bash
ros2 launch f1tenth_td3 td3_driver.launch.py \
    model_path:=/home/ethan/F1Tenth/full_rl/car_deployment/checkpoint_ep_1500.pth \
    device:=cuda \
    max_speed:=6.0 \
    max_steering:=0.6
```

Parameters:
- `model_path`: Path to your trained `.pth` file
- `device`: `cuda` or `cpu`
- `max_speed`: Maximum speed in m/s (default: 8.0)
- `max_steering`: Maximum steering angle in rad (default: 0.8)

## 📊 Monitoring

### View Topics

```bash
# List all active topics
ros2 topic list

# Monitor control commands
ros2 topic echo /drive

# Monitor LiDAR data
ros2 topic echo /scan

# Monitor odometry
ros2 topic echo /odom
```

### Visualization with RViz

If RViz doesn't start automatically:

```bash
rviz2
```

Add these displays:
- **LaserScan** → Topic: `/scan`
- **Path** → Topic: `/drive` (for control visualization)
- **RobotModel** → For car visualization

## 🔧 Configuration

### Modify Parameters

Edit the configuration file:

```bash
nano ~/ros2_ws/src/f1tenth_td3/config/td3_driver_params.yaml
```

Key parameters:
```yaml
td3_driver:
  ros__parameters:
    max_speed: 8.0
    max_steering: 0.8
    emergency_brake_distance: 1.0
    control_frequency: 50.0
```

### Model Compatibility

Your TD3 model must expect:
- **State**: 1084 dimensions (1080 LiDAR + 4 dynamics)
  - LiDAR: Normalized [0,1] range data
  - Dynamics: vx, vy, yaw_rate, steering (all normalized [-1,1])
- **Action**: 2 dimensions (steering, speed) normalized [-1,1]

The driver automatically handles:
- Observation preprocessing (matching training format)
- Action denormalization to physical units
- ROS message conversion

## 🚨 Troubleshooting

### Common Issues

**1. "Model file not found"**
```bash
# Check if model exists
ls -la /home/ethan/F1Tenth/full_rl/models/

# Use absolute path
ros2 launch f1tenth_td3 td3_driver.launch.py \
    model_path:=/full/path/to/model.pth
```

**2. "CUDA not available"**
```bash
# Force CPU usage
ros2 launch f1tenth_td3 td3_driver.launch.py device:=cpu
```

**3. "No /scan topic"**
```bash
# Check if simulator is running
ros2 topic list | grep scan

# Restart simulator
ros2 launch f1tenth_simulator simulator.launch.py
```

**4. Car not moving**
```bash
# Check drive commands are published
ros2 topic echo /drive

# Check for error messages
ros2 node list
ros2 log show td3_driver
```

**5. Import errors (TD3 modules)**
```bash
# Make sure you're in the correct directory structure
cd /home/ethan/F1Tenth/full_rl
python3 -c "import td3; print('TD3 import successful')"
```

### Performance Tips

- **GPU Usage**: Ensure CUDA is available for best performance
- **Control Frequency**: Default 50Hz works well, but you can adjust in config
- **Emergency Braking**: Enable for safety during testing

### Debugging

Enable verbose logging:

```bash
# Set log level to DEBUG
ros2 launch f1tenth_td3 td3_driver.launch.py --ros-args --log-level td3_driver:=DEBUG
```

Monitor system resources:
```bash
# Check GPU usage
nvidia-smi

# Check CPU/memory
htop
```

## 🎯 Next Steps

1. **Test Different Models**: Try various checkpoints to see performance differences
2. **Tune Parameters**: Adjust max speed/steering for different track conditions  
3. **Add Safety Features**: Implement collision detection, track boundaries
4. **Multi-Agent**: Run multiple TD3 cars for racing scenarios
5. **Real Hardware**: Port to physical F1TENTH car

## 📝 File Structure

```
ros_integration/
├── f1tenth_td3/
│   ├── __init__.py
│   └── td3_driver_node.py      # Main driver node
├── launch/
│   └── td3_driver.launch.py    # Launch configuration
├── config/
│   └── td3_driver_params.yaml  # Parameters
├── setup.py                    # Package setup
├── package.xml                 # ROS 2 package info
└── README.md                   # This file
```

## 🤝 Contributing

Feel free to improve this integration:
- Add more safety features
- Optimize performance
- Support additional sensors
- Better visualization tools

Happy racing! 🏁
