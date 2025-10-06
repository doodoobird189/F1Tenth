#!/bin/bash

# F1TENTH TD3 ROS 2 System Check
# Verifies that all components are ready for deployment

echo "🔍 F1TENTH TD3 System Check"
echo "================================"

# Check ROS 2 installation
echo -n "Checking ROS 2 installation... "
if command -v ros2 >/dev/null 2>&1; then
    echo "✅ Found"
    echo "   Version: $(ros2 --version 2>/dev/null || echo 'Unknown')"
else
    echo "❌ ROS 2 not found"
    echo "   Run: sudo apt install ros-jazzy-desktop"
    exit 1
fi

# Check if ROS 2 is sourced
echo -n "Checking ROS 2 environment... "
if [ -n "$ROS_DISTRO" ]; then
    echo "✅ ROS_DISTRO=$ROS_DISTRO"
else
    echo "⚠️  ROS 2 not sourced"
    echo "   Run: source /opt/ros/jazzy/setup.bash"
fi

# Check workspace
echo -n "Checking ROS 2 workspace... "
if [ -d "$HOME/ros2_ws" ]; then
    echo "✅ Found at ~/ros2_ws"
    if [ -d "$HOME/ros2_ws/src/f1tenth_td3" ]; then
        echo "   ✅ TD3 package found"
    else
        echo "   ❌ TD3 package not found"
    fi
else
    echo "❌ Workspace not found"
    echo "   Create with: mkdir -p ~/ros2_ws/src"
fi

# Check Python dependencies
echo -n "Checking PyTorch... "
if python3 -c "import torch; print(f'PyTorch {torch.__version__}')" 2>/dev/null; then
    echo "✅"
    echo -n "   CUDA available: "
    if python3 -c "import torch; print('Yes' if torch.cuda.is_available() else 'No')" 2>/dev/null; then
        echo ""
    fi
else
    echo "❌ PyTorch not found"
    echo "   Install with: pip3 install torch"
fi

echo -n "Checking NumPy... "
if python3 -c "import numpy; print(f'NumPy {numpy.__version__}')" 2>/dev/null; then
    echo "✅"
else
    echo "❌ NumPy not found"
    echo "   Install with: pip3 install numpy"
fi

# Check TD3 modules
echo -n "Checking TD3 modules... "
cd /home/ethan/F1Tenth/full_rl 2>/dev/null || { echo "❌ Cannot access TD3 directory"; exit 1; }
if python3 -c "import td3, config, model" 2>/dev/null; then
    echo "✅ TD3 modules importable"
else
    echo "❌ TD3 modules not found"
    echo "   Ensure you're in the correct directory"
fi

# Check trained models
echo "Checking trained models:"
MODEL_DIR="/home/ethan/F1Tenth/full_rl/models"
if [ -d "$MODEL_DIR" ]; then
    for model in best_eval_checkpoint.pth best_checkpoint.pth; do
        if [ -f "$MODEL_DIR/$model" ]; then
            size=$(du -h "$MODEL_DIR/$model" | cut -f1)
            echo "   ✅ $model ($size)"
        else
            echo "   ❌ $model not found"
        fi
    done
else
    echo "   ❌ Models directory not found"
fi

# Check if workspace is built
echo -n "Checking if workspace is built... "
if [ -d "$HOME/ros2_ws/install/f1tenth_td3" ]; then
    echo "✅ Built"
else
    echo "⚠️  Not built"
    echo "   Build with: cd ~/ros2_ws && colcon build --packages-select f1tenth_td3"
fi

# Check required ROS packages
echo "Checking ROS 2 packages:"
packages=("ackermann_msgs" "sensor_msgs" "nav_msgs" "geometry_msgs")
for pkg in "${packages[@]}"; do
    echo -n "   $pkg... "
    if ros2 pkg list | grep -q "^$pkg$" 2>/dev/null; then
        echo "✅"
    else
        echo "❌"
    fi
done

# Test model loading
echo -n "Testing TD3 model loading... "
if cd /home/ethan/F1Tenth/full_rl && python3 ros_integration/test_td3_model.py >/dev/null 2>&1; then
    echo "✅ Model loads successfully"
else
    echo "❌ Model loading failed"
    echo "   Run: python3 ros_integration/test_td3_model.py"
fi

echo ""
echo "🎯 Deployment Commands:"
echo "================================"

if [ -n "$ROS_DISTRO" ] && [ -d "$HOME/ros2_ws/install/f1tenth_td3" ]; then
    echo "System appears ready! 🎉"
    echo ""
    echo "Start F1TENTH simulator:"
    echo "  ros2 launch f1tenth_simulator simulator.launch.py"
    echo ""
    echo "Start TD3 driver (in new terminal):"
    echo "  ros2 launch f1tenth_td3 td3_driver.launch.py"
    echo ""
    echo "Or start everything together:"
    echo "  ros2 launch f1tenth_td3 complete_system.launch.py"
else
    echo "❌ System not ready. Please fix the issues above."
    echo ""
    echo "Quick setup:"
    echo "  cd /home/ethan/F1Tenth/full_rl/ros_integration"
    echo "  ./setup_ros2.sh"
fi
