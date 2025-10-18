# SAC (Soft Actor-Critic) Implementation

## Overview
Enhanced SAC implementation for F1TENTH autonomous racing with advanced LiDAR processing and improved vehicle dynamics modeling.

## Architecture Features
- **3-Channel LiDAR Processing**: Distance + angle + gradient for rich spatial awareness
- **Enhanced Convolutional Layers**: 24→48→64 channels with moderate pooling (128→64→32)
- **Rich Spatial Features**: 2048 conv features (4x improvement over baseline)
- **Advanced Dynamics**: 48-dimensional processing with LayerNorm
- **Robust Networks**: 256→128 fusion layers with Dropout regularization
- **Stochastic Policy**: Entropy-regularized continuous control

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
sac/
├── main.py              # Main training script
├── test.py              # Model testing
├── sac.py               # SAC algorithm implementation
├── model.py             # Actor/Critic neural networks
├── buffer.py            # Experience replay buffer
├── prioritized_buffer.py # Prioritized experience replay
├── config.py            # Training configuration
├── utils/               # Utility scripts
│   ├── learning_curve.py
│   └── export_tensorboard_plots.py
├── visualization/       # Network visualization tools
│   ├── visualize_architecture.py
│   ├── view_diagrams.py
│   └── create_comparison.py
└── data/                # Training data and results
    ├── logs/            # TensorBoard logs
    ├── models/          # Saved model checkpoints
    └── plots/           # Generated plots
```

## Key Components

### SAC Algorithm (`sac.py`)
- Entropy-regularized actor-critic with automatic temperature tuning
- Twin critic networks to reduce Q-value overestimation
- Stochastic policy with reparameterization trick

### Neural Networks (`model.py`)
- **Actor**: Stochastic policy with tanh-squashed Gaussian distributions
- **Critic**: Twin Q-networks for value estimation
- Enhanced architecture with 3-channel LiDAR and rich spatial features

### Experience Replay (`buffer.py`, `prioritized_buffer.py`)
- Standard uniform sampling replay buffer
- Prioritized experience replay for improved sample efficiency

## Training Configuration
- State: 1083 dimensions (1080 LiDAR + 3 dynamics)
- Actions: 2 dimensions (steering: [-0.8, 0.8], speed: [1.0, 8.0])
- Enhanced spatial processing with 2048 conv features
- Entropy regularization for exploration

## Model Performance
- **Parameters**: ~1.7M total (587K actor + 1.16M critic)
- **Model Size**: ~6.7 MB
- **Inference**: Optimized for real-time F1TENTH racing

## Visualization
Generate network architecture diagrams:
```bash
cd visualization/
python visualize_architecture.py  # Creates detailed network graphs
python view_diagrams.py          # Opens generated diagrams
python create_comparison.py       # Shows architecture improvements
```
