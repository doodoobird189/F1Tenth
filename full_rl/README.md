# F1TENTH Reinforcement Learning

## Overview
Complete reinforcement learning implementations for F1TENTH autonomous racing featuring enhanced neural architectures, advanced LiDAR processing, and real-world ROS deployment capabilities.

## Algorithms Implemented

### 🎭 SAC (Soft Actor-Critic)
- **Stochastic Policy**: Entropy-regularized continuous control
- **Exploration**: Natural exploration through policy entropy
- **Sample Efficiency**: Off-policy learning with experience replay
- **Stability**: Automatic temperature tuning

### 🎯 TD3 (Twin Delayed Deep Deterministic)
- **Deterministic Policy**: Stable continuous control
- **Robustness**: Twin critics + delayed updates + target smoothing
- **Performance**: Fast inference for real-time racing
- **Deployment**: ROS2 integration for F1TENTH vehicles

## Enhanced Architecture Features

Both implementations share identical enhanced neural architectures:

- **🔍 3-Channel LiDAR Processing**: Distance + angle + gradient channels
- **📡 Rich Spatial Features**: 2048 conv features (4x baseline improvement)
- **⚙️ Advanced Dynamics**: 48-dim processing with LayerNorm
- **🧠 Robust Networks**: 256→128 fusion layers with Dropout
- **📊 Model Scale**: ~1.7M parameters, ~6.7MB memory footprint

## Quick Start

### Training
```bash
# SAC training
cd sac/
python main.py

# TD3 training  
cd td3/
python main.py
```

### Testing
```bash
# Test trained models
cd sac/ && python test.py
cd td3/ && python test.py
```

### Monitoring
```bash
# Monitor training progress
python utils/learning_curve.py

# Export TensorBoard plots
python utils/export_tensorboard_plots.py
```

### Visualization
```bash
# Generate network architecture diagrams
cd sac/visualization/ && python visualize_architecture.py
cd td3/visualization/ && python visualize_architecture.py
```

## Project Structure
```
F1Tenth/full_rl/
├── README.md                    # This file
├── convert_to_pgm.py           # Map conversion utility
├── f1tenth_gym/               # F1TENTH gym environment
├── sac/                       # SAC implementation
│   ├── main.py, test.py, sac.py, model.py
│   ├── utils/                 # Utilities (learning_curve, plots)
│   ├── visualization/         # Architecture visualization
│   └── data/                  # Training logs, models, plots
└── td3/                       # TD3 implementation
    ├── main.py, test.py, td3.py, model.py
    ├── utils/                 # Utilities (learning_curve, plots)
    ├── visualization/         # Architecture visualization
    └── data/                  # Training logs, models, deployment
```

## Environment Configuration
- **State Space**: 1083 dimensions (1080 LiDAR + 3 vehicle dynamics)
- **Action Space**: 2 dimensions (steering: [-0.8, 0.8], speed: [1.0, 8.0])
- **Maps**: Austin, Berlin, Columbia, Levine, and more
- **Physics**: Realistic vehicle dynamics and tire models

## Key Improvements

### Spatial Processing
- **Previous**: 1-channel LiDAR, 512 features, aggressive pooling
- **Enhanced**: 3-channel LiDAR, 2048 features, moderate pooling
- **Result**: 4x richer spatial understanding for complex track geometry

### Vehicle Dynamics
- **Previous**: 32-dim processing, no normalization
- **Enhanced**: 48-dim processing with LayerNorm stabilization
- **Result**: Better vehicle control and training stability

### Network Architecture
- **Previous**: 128→64 fusion layers
- **Enhanced**: 256→128 fusion with Dropout regularization
- **Result**: Improved learning capacity and generalization

## ROS2 Deployment (TD3)
Deploy trained TD3 models on real F1TENTH vehicles:
```bash
cd td3/data/car_deployment/ros2_ws/
source /opt/ros/jazzy/setup.bash
ros2 launch src/f1tenth_gym_ros/launch/gym_bridge_launch.py
```

## Performance Comparison

| Algorithm | Policy Type | Exploration | Inference Speed | Training Stability |
|-----------|-------------|-------------|-----------------|-------------------|
| **SAC**   | Stochastic  | Natural     | Moderate        | High              |
| **TD3**   | Deterministic| Noise-based | Fast           | High              |

Both algorithms achieve competitive performance on F1TENTH racing tasks with the enhanced architecture providing significant improvements in spatial reasoning and vehicle control.

## Requirements
- Python 3.8+
- PyTorch 1.9+
- f1tenth_gym
- TensorBoard
- NumPy, Matplotlib
- ROS2 Jazzy (for deployment)

## Getting Started
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Choose SAC or TD3 based on your needs
4. Follow algorithm-specific README in respective folders
5. Train, evaluate, and deploy models
