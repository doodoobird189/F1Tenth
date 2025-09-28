#!/bin/bash
# F1TENTH TD3 ROS 2 Setup Script
# This script sets up ROS 2 Jazzy and the F1TENTH simulator on Ubuntu 24.04

set -e

echo "🚀 Setting up F1TENTH TD3 ROS 2 Environment..."

# Check Ubuntu version
if [ "$(lsb_release -rs)" != "24.04" ]; then
    echo "⚠️  Warning: This script is designed for Ubuntu 24.04. You may need to adjust package versions."
fi

# Update system
echo "📦 Updating system packages..."
sudo apt update && sudo apt upgrade -y

# Install ROS 2 Jazzy
echo "🤖 Installing ROS 2 Jazzy..."
sudo apt install software-properties-common -y
sudo add-apt-repository universe -y

sudo apt update && sudo apt install curl -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install ros-jazzy-desktop -y

# Install additional ROS 2 packages
echo "🔧 Installing ROS 2 development tools..."
sudo apt install -y \
    python3-flake8-docstrings \
    python3-pip \
    python3-pytest-cov \
    ros-dev-tools \
    python3-colcon-common-extensions \
    ros-jazzy-gazebo-ros-pkgs \
    ros-jazzy-ackermann-msgs \
    ros-jazzy-nav2-map-server \
    ros-jazzy-nav2-lifecycle-manager

# Source ROS 2 (add to bashrc if not already there)
echo "📝 Setting up ROS 2 environment..."
if ! grep -q "source /opt/ros/jazzy/setup.bash" ~/.bashrc; then
    echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
fi

source /opt/ros/jazzy/setup.bash

# Create ROS 2 workspace
echo "🏗️  Creating ROS 2 workspace..."
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws

# Clone F1TENTH simulator
echo "🏎️  Cloning F1TENTH simulator..."
cd src
if [ ! -d "f1tenth_simulator" ]; then
    git clone https://github.com/f1tenth/f1tenth_simulator.git
else
    echo "F1TENTH simulator already exists, skipping..."
fi

# Copy TD3 package to workspace
echo "📋 Copying TD3 package..."
if [ -d "/home/ethan/F1Tenth/full_rl/ros_integration" ]; then
    cp -r /home/ethan/F1Tenth/full_rl/ros_integration ~/ros2_ws/src/f1tenth_td3
    echo "✅ TD3 package copied successfully"
else
    echo "❌ TD3 integration package not found at /home/ethan/F1Tenth/full_rl/ros_integration"
    exit 1
fi

# Install Python dependencies for TD3
echo "🐍 Installing Python dependencies..."
cd /home/ethan/F1Tenth/full_rl
pip3 install torch torchvision numpy

# Build the workspace
echo "🔨 Building ROS 2 workspace..."
cd ~/ros2_ws
colcon build --packages-select f1tenth_td3

# Source the workspace
if ! grep -q "source ~/ros2_ws/install/setup.bash" ~/.bashrc; then
    echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
fi

source install/setup.bash

echo ""
echo "🎉 Setup complete!"
echo ""
echo "To use the TD3 driver:"
echo "1. Start the F1TENTH simulator:"
echo "   ros2 launch f1tenth_simulator simulator.launch.py"
echo ""
echo "2. In a new terminal, run the TD3 driver:"
echo "   ros2 launch f1tenth_td3 td3_driver.launch.py"
echo ""
echo "3. Or run with custom model:"
echo "   ros2 launch f1tenth_td3 td3_driver.launch.py model_path:=/path/to/your/model.pth"
echo ""
echo "🔍 To monitor topics:"
echo "   ros2 topic list"
echo "   ros2 topic echo /drive"
echo "   rviz2"
echo ""
echo "Remember to source ROS 2 in each new terminal:"
echo "   source /opt/ros/jazzy/setup.bash"
echo "   source ~/ros2_ws/install/setup.bash"
