#!/bin/bash

# SAC Gazebo Test Script
# Quick launcher for testing SAC in Gazebo simulation

echo "🚀 SAC Gazebo Test Setup"
echo "========================"

# Check if we're in the right directory
if [[ ! -f "../sac_ros_driver.py" ]]; then
    echo "❌ Error: Run this script from sac/car_deployment/ros2_ws/"
    exit 1
fi

# Check if SAC model exists
if [[ ! -f "../best_sac_model.pth" ]]; then
    echo "❌ Error: SAC model not found. Copy a trained model to ../best_sac_model.pth"
    exit 1
fi

# Source ROS2
echo "📡 Sourcing ROS2 environment..."
source /opt/ros/jazzy/setup.bash

# Build workspace if needed
if [[ ! -d "install" ]]; then
    echo "🔨 Building ROS2 workspace..."
    colcon build --packages-select f1tenth_gym_ros
    if [[ $? -ne 0 ]]; then
        echo "❌ Build failed"
        exit 1
    fi
fi

# Source workspace
source install/setup.bash

echo ""
echo "🎯 Ready to launch SAC Gazebo test!"
echo ""
echo "To test SAC:"
echo "1. Launch Gazebo:  ros2 launch src/f1tenth_gym_ros/launch/gym_bridge_launch.py"
echo "2. Run SAC driver: python3 ../sac_ros_driver.py"
echo ""
echo "Current map: Austin (modify sim.yaml to change)"
echo "SAC model: best_sac_model.pth"
echo ""
echo "Happy racing! 🏁"
