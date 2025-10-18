# TD3 (Twin Delayed Deep Deterministic) Implementation

## Overview
Enhanced TD3 implementation for F1TENTH autonomous racing with advanced LiDAR processing and improved vehicle dynamics modeling.

## Architecture Features
- **3-Channel LiDAR Processing**: Distance + angle + gradient for rich spatial awareness
- **Enhanced Convolutional Layers**: 24→48→64 channels with moderate pooling (128→64→32)
- **Rich Spatial Features**: 2048 conv features (4x improvement over baseline)
- **Advanced Dynamics**: 48-dimensional processing with LayerNorm
- **Robust Networks**: 256→128 fusion layers with Dropout regularization
- **Deterministic Policy**: Stable continuous control with exploration noise

## Quick Start
```bash
# Training
python main.py

# Testing trained model
python test.py

# Monitor training progress
python utils/learning_curve.py

# Export TensorBoard plots
python utils/export_tensorboard_plots.py

# Visualize network architecture
python visualization/visualize_architecture.py
```

## Project Structure
```
td3/
├── main.py              # Main training script
├── test.py              # Model testing
├── td3.py               # TD3 algorithm implementation
├── model.py             # Actor/Critic neural networks
├── buffer.py            # Experience replay buffer
├── prioritized_buffer.py # Prioritized experience replay
├── config.py            # Training configuration
├── utils/               # Utility scripts
│   ├── learning_curve.py
│   └── export_tensorboard_plots.py
├── visualization/       # Network visualization tools
│   └── visualize_architecture.py
└── data/                # Training data and results
    ├── logs/            # TensorBoard logs
    ├── models/          # Saved model checkpoints
    ├── plots/           # Generated plots
    ├── sep2_logs/       # Legacy training logs
    ├── sep2_models/     # Legacy model checkpoints
    ├── sep2_plots/      # Legacy plots
    └── car_deployment/  # ROS deployment files
```

## Key Components

### TD3 Algorithm (`td3.py`)
- Twin critic networks to reduce Q-value overestimation
- Delayed policy updates for stability
- Target policy smoothing with noise regularization

### Neural Networks (`model.py`)
- **Actor**: Deterministic policy with tanh activation and custom scaling
- **Critic**: Twin Q-networks for value estimation
- Enhanced architecture with 3-channel LiDAR and rich spatial features

### Experience Replay (`buffer.py`, `prioritized_buffer.py`)
- Standard uniform sampling replay buffer
- Prioritized experience replay for improved sample efficiency

## Training Configuration
- State: 1083 dimensions (1080 LiDAR + 3 dynamics)
- Actions: 2 dimensions (steering: [-0.8, 0.8], speed: [1.0, 8.0])
- Enhanced spatial processing with 2048 conv features
- Exploration noise for deterministic policy

## Model Performance
- **Parameters**: ~1.7M total (similar to SAC)
- **Model Size**: ~6.7 MB
- **Inference**: Optimized for real-time F1TENTH racing

## ROS Deployment
TD3 models can be deployed on F1TENTH vehicles using ROS2:
```bash
cd data/car_deployment/ros2_ws/
# See car_deployment/README.md for detailed instructions
```

## Visualization
Generate network architecture diagrams:
```bash
cd visualization/
python visualize_architecture.py  # Creates detailed network graphs
```

## TD3 vs SAC
- **TD3**: Deterministic policy, faster inference, stable training
- **SAC**: Stochastic policy, better exploration, entropy regularization
- **Both**: Share identical network architectures and spatial processing
