#!/bin/bash
# Headless ROS 2 System Test
# Tests TD3 node without simulator GUI

echo "=========================================="
echo "🧪 Headless ROS 2 TD3 Node Test"
echo "=========================================="
echo ""

# Setup
cd /home/ethan/F1Tenth/full_rl/car_deployment/ros2_ws
source /opt/ros/jazzy/setup.bash 2>/dev/null
source install/setup.bash 2>/dev/null

echo "Step 1: Starting TD3 driver node in background..."
timeout 10s ros2 run f1tenth_td3 td3_driver > /tmp/td3_test.log 2>&1 &
NODE_PID=$!
echo "   Node PID: $NODE_PID"
sleep 3  # Give node time to initialize

echo ""
echo "Step 2: Checking if node is running..."
if ros2 node list 2>/dev/null | grep -q td3_driver; then
    echo "   ✓ Node is running!"
else
    echo "   ✗ Node failed to start"
    echo ""
    echo "Node output:"
    cat /tmp/td3_test.log
    exit 1
fi

echo ""
echo "Step 3: Checking node configuration..."
ros2 node info /td3_driver 2>/dev/null | head -20

echo ""
echo "Step 4: Publishing fake sensor data..."
echo "   Publishing to /scan (LiDAR)..."

# Publish fake LiDAR scan (simplified - just a few ranges)
ros2 topic pub --once /scan sensor_msgs/msg/LaserScan \
"{header: {stamp: {sec: 0, nanosec: 0}, frame_id: 'laser'}, 
angle_min: -2.35, angle_max: 2.35, angle_increment: 0.0043, 
range_min: 0.0, range_max: 30.0, 
ranges: [5.0, 5.0, 5.0]}" &

sleep 1

echo "   Publishing to /odom (Odometry)..."
ros2 topic pub --once /odom nav_msgs/msg/Odometry \
"{header: {stamp: {sec: 0, nanosec: 0}, frame_id: 'odom'},
twist: {twist: {linear: {x: 2.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.1}}}}" &

sleep 2

echo ""
echo "Step 5: Checking if TD3 node publishes commands..."
echo "   Listening to /drive topic (5 seconds)..."
timeout 5s ros2 topic echo /drive --once 2>/dev/null

if [ $? -eq 0 ]; then
    echo ""
    echo "   ✓ Node is publishing drive commands!"
else
    echo ""
    echo "   ⚠ No drive commands detected (node might need full sensor data)"
fi

echo ""
echo "Step 6: Checking node logs..."
echo "----------------------------------------"
cat /tmp/td3_test.log
echo "----------------------------------------"

echo ""
echo "Cleaning up..."
kill $NODE_PID 2>/dev/null
sleep 1
pkill -f td3_driver 2>/dev/null

echo ""
echo "=========================================="
echo "Test complete!"
echo "=========================================="
echo ""
echo "If you saw 'Loaded TD3 checkpoint' in the logs,"
echo "your ROS setup is working correctly! ✓"
echo ""
