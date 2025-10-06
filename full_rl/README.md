# F1TENTH Full Reinforcement Learning Suite

A comprehensive reinforcement learning framework for autonomous F1TENTH racing, featuring TD3 (Twin Delayed Deep Deterministic Policy Gradient) and SAC (Soft Actor-Critic) implementations with advanced training features.

## 📋 Overview

This project implements state-of-the-art deep reinforcement learning algorithms for autonomous racing in the F1TENTH simulator. The suite includes:

- **TD3 Algorithm**: Twin Delayed DDPG for deterministic policy learning
- **SAC Algorithm**: Soft Actor-Critic for stochastic policy learning
- **Advanced Features**: Prioritized experience replay, curriculum learning, professional visualization
- **Deployment Ready**: ROS2 integration for real-world testing

## 🏗️ Project Structure

```
full_rl/
├── td3/                    # TD3 implementation and training
├── sac/                    # SAC implementation and training  
├── f1tenth_gym/          # F1TENTH simulation environment
├── venv/                  # Python virtual environment
└── *.md                   # Documentation and summaries
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- ROS2 Jazzy (for deployment)

### Installation
```bash
# Clone the repository
cd /home/ethan/F1Tenth/full_rl

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install torch gymnasium f110-gym seaborn tensorboard matplotlib numpy
```

### Training
```bash
# Train TD3 agent
cd td3 && python main.py

# Train SAC agent  
cd sac && python main.py
```

### Monitoring
```bash
# Launch TensorBoard
tensorboard --logdir=./logs

# Export publication-quality plots
python export_tensorboard_plots.py
```

## 🎯 Key Features

### Advanced Training
- **Curriculum Learning**: Progressive map difficulty (Austin → Multi-map → Random)
- **State Processing**: 1083-dimensional state (1080 LiDAR + 3 dynamics)
- **Action Space**: Continuous steering and speed control
- **Experience Replay**: Optional prioritized replay for improved learning

### Professional Visualization
- **Real-time Monitoring**: TensorBoard integration with episode rewards
- **Publication Plots**: Seaborn-styled, high-DPI exports for papers
- **Learning Curves**: 50-episode smoothing with statistical confidence bands

### Deployment Ready
- **ROS2 Integration**: Real-time deployment nodes
- **Model Checkpointing**: Automatic best model saving
- **Performance Evaluation**: Comprehensive testing framework

## 📊 Training Progress

Both algorithms log comprehensive metrics:
- Episode rewards and rolling averages
- Training steps and episode lengths
- Map curriculum progression
- Model performance statistics

## 🔧 Configuration

Key training parameters are configurable in each algorithm's `config.py`:
- Episode limits and step counts
- Map curriculum settings
- Hyperparameters (learning rates, replay buffer size, etc.)
- Network architectures

## 📚 Documentation

Detailed documentation available in subdirectories:
- `td3/README.md` - TD3-specific implementation details
- `sac/README.md` - SAC-specific implementation details
- `f1tenth_gym/README.md` - Environment setup and usage

## 🎨 Recent Updates

- ✅ Removed lateral velocity (vy) from state vectors for improved performance
- ✅ Updated map curriculum (removed IMS, extended Austin training to 300 episodes)
- ✅ Enhanced learning curve smoothing (20→50 episode window)
- ✅ Publication-quality plot exports with professional styling
- ✅ Comprehensive TensorBoard logging for real-time monitoring

## 🏆 Performance

Both algorithms achieve competitive performance on F1TENTH racing tasks:
- Successful autonomous navigation on multiple track layouts
- Robust collision avoidance and racing line optimization
- Transferable policies across different track configurations

## 📄 License

This project is part of academic research. Please cite appropriately if used in publications.

## 🤝 Contributing

This is a research project. For questions or collaboration opportunities, please contact the maintainer.

---

**Happy Racing! 🏁**
