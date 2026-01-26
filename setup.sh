#!/bin/bash

# F1TENTH Autonomous Racing Setup Script
# Comprehensive installation for Deep Reinforcement Learning Racing System

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Progress indicators
STEP=0
TOTAL_STEPS=12

print_step() {
    ((STEP++))
    echo -e "${BLUE}[${STEP}/${TOTAL_STEPS}] $1${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Header
echo -e "${BLUE}"
echo "======================================"
echo "🏁 F1TENTH Autonomous Racing Setup 🏁"
echo "======================================"
echo -e "${NC}"

print_step "Checking system requirements..."

# Check Python version
PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
REQUIRED_VERSION="3.8"

if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
    print_success "Python ${PYTHON_VERSION} detected (>= ${REQUIRED_VERSION} required)"
else
    print_error "Python ${REQUIRED_VERSION}+ required. Current: ${PYTHON_VERSION}"
    exit 1
fi

# Check if GPU is available
if command -v nvidia-smi &> /dev/null; then
    print_success "NVIDIA GPU detected"
    GPU_AVAILABLE=true
else
    print_warning "No NVIDIA GPU detected - will use CPU training"
    GPU_AVAILABLE=false
fi

print_step "Setting up Python virtual environment..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    python3 -m venv venv
    print_success "Virtual environment created"
else
    print_success "Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate
print_success "Virtual environment activated"

print_step "Upgrading pip and installing basic tools..."

pip install --upgrade pip setuptools wheel
print_success "Basic Python tools upgraded"

print_step "Installing PyTorch with appropriate backend..."

if [ "$GPU_AVAILABLE" = true ]; then
    # Install PyTorch with CUDA support
    echo "Installing PyTorch with CUDA support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    # Install CPU-only PyTorch
    echo "Installing CPU-only PyTorch..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

print_success "PyTorch installed"

print_step "Installing F1TENTH Gym environment..."

# Clone and install F1TENTH Gym if not present
if [ ! -d "full_rl/f1tenth_gym" ]; then
    cd full_rl
    git clone https://github.com/f1tenth/f1tenth_gym.git
    cd f1tenth_gym
    pip install -e .
    cd ../..
    print_success "F1TENTH Gym cloned and installed"
else
    cd full_rl/f1tenth_gym
    pip install -e .
    cd ../..
    print_success "F1TENTH Gym already present, updated installation"
fi

print_step "Installing core project dependencies..."

# Install from requirements files
if [ -f "full_rl/requirements.txt" ]; then
    pip install -r full_rl/requirements.txt
    print_success "Core dependencies installed from requirements.txt"
fi

# Install additional dependencies
pip install gymnasium matplotlib seaborn pandas numpy scipy scikit-learn tensorboard wandb tqdm

print_success "Additional dependencies installed"

print_step "Installing ROS2 dependencies (if ROS2 is available)..."

# Check if ROS2 is installed
if command -v ros2 &> /dev/null; then
    print_success "ROS2 detected - installing ROS dependencies"
    
    # Install ROS2 Python packages
    pip install rclpy sensor-msgs-py nav-msgs-py ackermann-msgs-py geometry-msgs-py
    
    # Build ROS2 workspaces if they exist
    if [ -d "full_rl/td3/car_deployment/ros2_ws" ]; then
        cd full_rl/td3/car_deployment/ros2_ws
        colcon build --packages-select f1tenth_td3
        cd ../../../..
        print_success "TD3 ROS2 package built"
    fi
    
    if [ -d "full_rl/sac/car_deployment/ros2_ws" ]; then
        cd full_rl/sac/car_deployment/ros2_ws
        colcon build --packages-select f1tenth_td3
        cd ../../../..
        print_success "SAC ROS2 package built"
    fi
else
    print_warning "ROS2 not detected - skipping ROS dependencies"
fi

print_step "Setting up directory structure and permissions..."

# Create necessary directories
mkdir -p full_rl/data/logs
mkdir -p full_rl/data/plots  
mkdir -p full_rl/data/models
mkdir -p full_rl/comprehensive_evaluation/results
mkdir -p full_rl/comprehensive_evaluation/plots
mkdir -p full_rl/trajectory_logs
mkdir -p full_rl/trajectory_plots

# Set execute permissions on scripts
find . -name "*.sh" -exec chmod +x {} \;
find . -name "*.py" -exec chmod +r {} \;

print_success "Directory structure and permissions set"

print_step "Downloading pre-trained models (if available)..."

# Note: In a real setup, you might want to download pre-trained models
# For now, we'll just create placeholder directories
mkdir -p full_rl/td3/data/models
mkdir -p full_rl/sac/data/models

print_success "Model directories prepared"

print_step "Running system verification tests..."

# Test PyTorch GPU availability
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name()}')
    print(f'CUDA version: {torch.version.cuda}')
"

# Test F1TENTH Gym installation
python3 -c "
try:
    import gymnasium as gym
    import f110_gym
    env = gym.make('f110_gym:f110-v0', map='Spielberg', num_agents=1)
    print('F1TENTH Gym: ✅ Working')
    env.close()
except Exception as e:
    print(f'F1TENTH Gym: ❌ Error - {e}')
"

# Test core dependencies
python3 -c "
packages = ['numpy', 'matplotlib', 'pandas', 'scipy', 'sklearn', 'tensorboard']
for pkg in packages:
    try:
        __import__(pkg)
        print(f'{pkg}: ✅')
    except ImportError:
        print(f'{pkg}: ❌')
"

print_success "System verification completed"

print_step "Creating configuration files and shortcuts..."

# Create a convenient activation script
cat > activate_racing_env.sh << 'EOF'
#!/bin/bash
# F1TENTH Racing Environment Activation Script

echo "🏁 Activating F1TENTH Racing Environment..."
source venv/bin/activate

# Set CUDA device if available
if nvidia-smi &> /dev/null; then
    export CUDA_VISIBLE_DEVICES=0
    echo "🚀 GPU acceleration enabled"
fi

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/full_rl"

echo "✅ Environment ready! You can now:"
echo "   • Train TD3: cd full_rl/td3 && python main.py"
echo "   • Train SAC: cd full_rl/sac && python main.py"  
echo "   • Run evaluation: cd full_rl/comprehensive_evaluation && python run_all_tests.py"
echo "   • Deploy to ROS2: ros2 launch f1tenth_td3 td3_driver.launch.py"
EOF

chmod +x activate_racing_env.sh

# Create quick test script
cat > quick_test.sh << 'EOF'
#!/bin/bash
# Quick functionality test

echo "🧪 Running quick functionality tests..."

source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:$(pwd)/full_rl"

cd full_rl/td3
echo "Testing TD3 training (10 episodes)..."
python main.py --episodes 10 --map Spielberg --device cpu --no_gui

cd ../sac  
echo "Testing SAC training (10 episodes)..."
python main.py --episodes 10 --map Spielberg --device cpu --no_gui

cd ../comprehensive_evaluation
echo "Testing evaluation system..."
python test1_performance.py --algorithm Pure_Pursuit --track Spielberg --episodes 5

echo "✅ Quick tests completed!"
EOF

chmod +x quick_test.sh

print_success "Configuration files and shortcuts created"

print_step "Final setup and summary..."

# Create a comprehensive README for setup
cat > SETUP_COMPLETE.md << 'EOF'
# 🏁 F1TENTH Racing Setup Complete!

## ✅ Installation Summary

Your F1TENTH autonomous racing environment is now ready! Here's what has been installed:

### 🐍 Python Environment
- Python virtual environment in `venv/`
- PyTorch with GPU/CPU support as appropriate
- All required dependencies

### 🏎️ Racing Components  
- F1TENTH Gym simulation environment
- TD3 and SAC reinforcement learning algorithms
- Pure Pursuit and Follow-the-Gap baselines
- Comprehensive evaluation system

### 🚗 ROS2 Integration (if available)
- ROS2 packages for real-world deployment  
- Launch files for autonomous racing
- Hardware integration capabilities

## 🚀 Quick Start Commands

### Activate Environment
```bash
./activate_racing_env.sh
```

### Train Your First Agent
```bash
# Activate environment first
source venv/bin/activate

# Train TD3 (fastest lap times)
cd full_rl/td3
python main.py --map BrandsHatch --episodes 2000

# Train SAC (most robust)
cd full_rl/sac  
python main.py --map BrandsHatch --episodes 2000
```

### Run Quick Test
```bash
./quick_test.sh
```

### Evaluate Performance
```bash
source venv/bin/activate
cd full_rl/comprehensive_evaluation
python run_all_tests.py
```

### Deploy to ROS2 (if available)
```bash
source venv/bin/activate
ros2 launch f1tenth_td3 td3_driver.launch.py
```

## 📁 Key Directories

- `full_rl/td3/` - TD3 implementation and models
- `full_rl/sac/` - SAC implementation and models  
- `full_rl/comprehensive_evaluation/` - Performance benchmarking
- `full_rl/data/` - Training logs and results
- `full_rl/report/` - Academic documentation

## 🆘 Troubleshooting

If you encounter issues:

1. **Import Errors**: Ensure virtual environment is activated
2. **CUDA Issues**: Check GPU availability with `nvidia-smi`
3. **Training Slow**: Use GPU if available, reduce batch size if needed
4. **Environment Errors**: Verify F1TENTH Gym installation

## 🎓 Next Steps

1. Read the main README.md for project overview
2. Explore algorithm-specific READMEs in td3/ and sac/ directories  
3. Run the comprehensive evaluation to see baseline performance
4. Start training your own racing agents!

Happy Racing! 🏁
EOF

print_success "Setup documentation created"

# Final summary
echo -e "${GREEN}"
echo "======================================"
echo "🎉 SETUP COMPLETE! 🎉"
echo "======================================"
echo -e "${NC}"

echo "🏁 Your F1TENTH autonomous racing environment is ready!"
echo ""
echo "📋 What's been installed:"
echo "   ✅ Python virtual environment with all dependencies"
echo "   ✅ F1TENTH Gym simulation environment"  
echo "   ✅ TD3 and SAC deep reinforcement learning algorithms"
echo "   ✅ Classical baseline controllers (Pure Pursuit, Follow-the-Gap)"
echo "   ✅ Comprehensive evaluation and benchmarking system"
if [ "$GPU_AVAILABLE" = true ]; then
echo "   ✅ GPU acceleration support"
fi
echo ""
echo "🚀 To get started:"
echo "   1. Run: ./activate_racing_env.sh"
echo "   2. Test: ./quick_test.sh" 
echo "   3. Train: cd full_rl/td3 && python main.py"
echo "   4. Evaluate: cd full_rl/comprehensive_evaluation && python run_all_tests.py"
echo ""
echo "📖 Check SETUP_COMPLETE.md for detailed instructions"
echo ""
echo -e "${BLUE}Ready to race into the future of autonomous systems! 🏁${NC}"
