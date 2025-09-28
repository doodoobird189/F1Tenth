# 🚗 TD3 F1TENTH Physical Car Deployment Guide

## Prerequisites on Physical Car

1. **Ubuntu 20.04/22.04** with ROS 2 (Foxy/Humble/Jazzy)
2. **F1TENTH car with standard sensors:**
   - LiDAR publishing to `/scan` topic
   - Odometry publishing to `/odom` topic
   - Drive system subscribing to `/drive` topic

## Deployment Steps

### 1. Transfer Files to Physical Car

```bash
# On your development machine, create deployment package
cd /home/ethan/F1Tenth/full_rl
tar -czf td3_deployment.tar.gz car_deployment/

# Transfer to physical car (replace with actual car IP)
scp td3_deployment.tar.gz racecar@[CAR_IP_ADDRESS]:~/
```

### 2. Setup on Physical Car

```bash
# SSH into the physical car
ssh racecar@[CAR_IP_ADDRESS]

# Extract files
cd ~
tar -xzf td3_deployment.tar.gz
mv car_deployment td3_deployment

# Install Python dependencies
cd td3_deployment
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip3 install numpy

# Setup ROS workspace
cd ros2_ws
source /opt/ros/[ROS_DISTRO]/setup.bash  # Replace [ROS_DISTRO] with foxy/humble/jazzy
colcon build --packages-select f1tenth_td3
source install/setup.bash
```

### 3. Run TD3 on Physical Car

```bash
# Method 1: Using launch file (recommended)
cd ~/td3_deployment/ros2_ws
source /opt/ros/[ROS_DISTRO]/setup.bash
source install/setup.bash
ros2 launch f1tenth_td3 td3_physical_car.launch.py

# Method 2: Direct node execution
ros2 run f1tenth_td3 td3_physical_car

# Method 3: With custom parameters
ros2 launch f1tenth_td3 td3_physical_car.launch.py \
    model_path:=/home/racecar/td3_deployment/checkpoint_ep_1500.pth \
    max_speed:=2.0 \
    max_steering:=0.6
```

### 4. Verify Topics

```bash
# Check that your TD3 node is publishing drive commands
ros2 topic echo /drive

# Check that sensor data is being received
ros2 topic echo /scan --no-arr
ros2 topic echo /odom
```

## Safety Notes

- **Start with low speeds** (max_speed:=1.0)
- **Test in open area** first
- **Have emergency stop ready**
- **Monitor the car closely** during first runs

## File Structure on Car

```
~/td3_deployment/
├── checkpoint_ep_1500.pth      # Your trained TD3 model (episode 1500)
├── td3.py                      # TD3 algorithm
├── model.py                    # Neural network models
├── config.py                   # Configuration
├── buffer.py                   # Replay buffer
└── ros2_ws/                    # ROS workspace
    └── src/f1tenth_td3/
        ├── td3_physical_car.py # Main physical car node
        └── launch/
            └── td3_physical_car.launch.py
```

## Troubleshooting

1. **Model not found**: Check path in launch file matches actual location
2. **No sensor data**: Verify `/scan` and `/odom` topics are publishing
3. **Import errors**: Install missing Python packages with pip3
4. **Slow performance**: Normal on CPU, model should still work

## Expected Behavior

- TD3 agent receives LiDAR scans (1080 points)
- Makes steering/speed decisions based on trained policy
- Publishes Ackermann drive commands at 50Hz
- Car should navigate autonomously using learned behaviors
