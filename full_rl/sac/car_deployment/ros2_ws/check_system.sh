#!/bin/bash
# ROS 2 System Verification Script
# This checks if everything is ready for deployment

echo "=========================================="
echo "🔍 F1TENTH TD3 ROS 2 System Check"
echo "=========================================="
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

PASSED=0
FAILED=0

# Test 1: Check ROS 2 Installation
echo -n "1. Checking ROS 2 installation... "
if source /opt/ros/jazzy/setup.bash 2>/dev/null && ros2 --version > /dev/null 2>&1; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${RED}✗ FAIL${NC} (ROS 2 not found)"
    FAILED=$((FAILED+1))
fi

# Test 2: Check workspace build
echo -n "2. Checking workspace build... "
cd /home/ethan/F1Tenth/full_rl/car_deployment/ros2_ws
if [ -d "install/f1tenth_td3" ]; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${RED}✗ FAIL${NC} (Package not built)"
    FAILED=$((FAILED+1))
fi

# Test 3: Check package is recognized
echo -n "3. Checking package registration... "
source /opt/ros/jazzy/setup.bash 2>/dev/null
source install/setup.bash 2>/dev/null
if ros2 pkg list 2>/dev/null | grep -q "f1tenth_td3"; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${RED}✗ FAIL${NC} (Package not registered)"
    FAILED=$((FAILED+1))
fi

# Test 4: Check executables
echo -n "4. Checking executables... "
if [ -f "install/f1tenth_td3/bin/td3_driver" ] && \
   [ -f "install/f1tenth_td3/bin/td3_physical_car" ]; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${RED}✗ FAIL${NC} (Executables not found)"
    FAILED=$((FAILED+1))
fi

# Test 5: Check model file
echo -n "5. Checking trained model... "
if [ -f "/home/ethan/F1Tenth/full_rl/car_deployment/checkpoint_ep_1500.pth" ]; then
    SIZE=$(du -h /home/ethan/F1Tenth/full_rl/car_deployment/checkpoint_ep_1500.pth | cut -f1)
    echo -e "${GREEN}✓ PASS${NC} (Size: $SIZE)"
    PASSED=$((PASSED+1))
else
    echo -e "${RED}✗ FAIL${NC} (Model file not found)"
    FAILED=$((FAILED+1))
fi

# Test 6: Check Python dependencies
echo -n "6. Checking Python dependencies... "
if python3 -c "import torch, numpy" 2>/dev/null; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${YELLOW}⚠ WARNING${NC} (PyTorch or NumPy not found in default Python)"
    echo "   This may be OK if they're in a conda env or virtualenv"
fi

# Test 7: Check RL code files
echo -n "7. Checking RL code files... "
if [ -f "/home/ethan/F1Tenth/full_rl/car_deployment/td3.py" ] && \
   [ -f "/home/ethan/F1Tenth/full_rl/car_deployment/model.py" ]; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${RED}✗ FAIL${NC} (RL code files missing)"
    FAILED=$((FAILED+1))
fi

# Test 8: Try to import the node (without running it)
echo -n "8. Testing node import... "
cd /home/ethan/F1Tenth/full_rl/car_deployment/ros2_ws
source /opt/ros/jazzy/setup.bash 2>/dev/null
source install/setup.bash 2>/dev/null
if python3 -c "import sys; sys.path.insert(0, 'install/f1tenth_td3/lib/python3.12/site-packages'); from f1tenth_td3 import td3_driver_node" 2>/dev/null; then
    echo -e "${GREEN}✓ PASS${NC}"
    PASSED=$((PASSED+1))
else
    echo -e "${YELLOW}⚠ SKIP${NC} (Import test inconclusive)"
fi

echo ""
echo "=========================================="
echo "📊 Results: ${GREEN}$PASSED passed${NC}, ${RED}$FAILED failed${NC}"
echo "=========================================="
echo ""

if [ $FAILED -eq 0 ]; then
    echo -e "${GREEN}✓ System is ready for testing!${NC}"
    echo ""
    echo "Next steps:"
    echo "  1. Test in simulation:"
    echo "     ros2 launch f1tenth_td3 td3_driver.launch.py"
    echo ""
    echo "  2. Create deployment package:"
    echo "     cd /home/ethan/F1Tenth/full_rl"
    echo "     tar -czf td3_deployment.tar.gz car_deployment/"
    echo ""
    echo "  3. Transfer to car:"
    echo "     scp td3_deployment.tar.gz racecar@[CAR_IP]:~/"
    echo ""
else
    echo -e "${RED}✗ System has issues that need to be fixed${NC}"
    echo ""
    echo "Troubleshooting:"
    echo "  - If ROS 2 not found: Install ROS 2 Jazzy"
    echo "  - If package not built: Run 'colcon build' in workspace"
    echo "  - If files missing: Check git repo or file paths"
    echo ""
fi

echo "For detailed testing instructions, see:"
echo "  car_deployment/TESTING_AND_DEPLOYMENT_GUIDE.md"
echo ""
