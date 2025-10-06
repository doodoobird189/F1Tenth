# TD3 (Twin Delayed Deep Deterministic Policy Gradient) for F1TENTH Racing

A complete implementation of the TD3 algorithm optimized for autonomous F1TENTH racing with advanced features including curriculum learning, prioritized experience replay, and real-world deployment capabilities.

## 📋 Overview

TD3 is an actor-critic algorithm that addresses the overestimation bias in DDPG through:
- **Twin Critics**: Two Q-networks to reduce overestimation
- **Delayed Policy Updates**: Less frequent actor updates for stability
- **Target Policy Smoothing**: Noise injection for robust learning

This implementation is specifically tailored for high-dimensional LiDAR-based racing environments.

## 🏗️ Directory Structure

```
td3/
├── main.py                     # Main training script
├── td3.py                      # TD3 algorithm implementation
├── model.py                    # Neural network architectures
├── config.py                   # Training configuration
├── buffer.py                   # Standard experience replay
├── prioritized_buffer.py       # Prioritized experience replay
├── learning_curve.py          # Real-time learning visualization
├── export_tensorboard_plots.py # Publication-quality plot export
├── test.py                     # Model testing utilities
├── car_deployment/             # ROS2 deployment for real car
├── models/                     # Saved model checkpoints
├── logs/                       # TensorBoard training logs
├── plots/                      # Generated visualizations
└── requirements.txt            # Python dependencies
```

## 🎯 Key Features

### Advanced State Processing
- **State Dimension**: 1083 (1080 LiDAR + 3 dynamics)
- **LiDAR Processing**: 1D convolution for local feature extraction
- **Dynamics Integration**: Vehicle velocity, yaw rate, steering angle
- **State Normalization**: Optimized for racing performance

### Neural Network Architecture
```python
# Actor Network
LiDAR Conv1D: 1080 → 64 features
Dynamics MLP: 3 → 32 features  
Combined: [64, 32] → 128 → 64 → 2 actions

# Critic Networks (Twin)
State + Action → Q-value estimation
Shared architecture with twin outputs
```

### Curriculum Learning
- **Phase 1**: Austin track only (300 episodes)
- **Phase 2**: Multi-track rotation (600 episodes)
- **Phase 3**: Random track selection (unlimited)

### Professional Monitoring
- **TensorBoard**: Real-time training metrics
- **Learning Curves**: 50-episode smoothing
- **Publication Plots**: High-DPI, seaborn-styled exports

## 🚀 Usage

### Training
```bash
# Basic training
python main.py

# With custom configuration
# Edit config.py parameters first
python main.py
```

### Monitoring
```bash
# Launch TensorBoard
tensorboard --logdir=./logs

# Export plots for papers
python export_tensorboard_plots.py
```

### Testing
```bash
# Test trained model
python test.py --model ./models/best_checkpoint.pth
```

### Deployment
```bash
# Deploy to real F1TENTH car
cd car_deployment
# See car_deployment/README.md for details
```

## ⚙️ Configuration

Key parameters in `config.py`:

### Training Settings
```python
MAX_EPISODES = 1000
MAX_STEPS = 3_000_000
START_TIMESTEPS = 25000  # Exploration before training
```

### Map Curriculum
```python
MAP_CURRICULUM = {
    'phase1_episodes': 300,     # Austin only
    'phase1_maps': ["Austin"],
    'phase2_episodes': 600,     # Multi-track rotation  
    'phase2_maps': ["Austin", "Nuerburgring", "Silverstone"],
    'phase3_episodes': float('inf'),  # Random sampling
    'phase3_maps': [all available maps]
}
```

### Hyperparameters
```python
ACTOR_LR = 3e-4
CRITIC_LR = 3e-4  
GAMMA = 0.99
TAU = 0.005
EXPLORATION_NOISE = 0.1
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_FREQ = 2
```

## 📊 Training Metrics

Logged to TensorBoard:
- **Episode/Reward**: Raw episode rewards
- **Episode/Average_Reward_10**: Rolling 10-episode average
- **Episode/Steps**: Episode length tracking
- **Training/Episode**: Post-warmup training episodes
- **Training/Map**: Current map in curriculum

## 🎨 Visualization

### Learning Curves
- Real-time plotting during training
- 50-episode moving average smoothing
- Statistical confidence bands
- Publication-ready styling

### TensorBoard Exports
- High-resolution (400 DPI) plots
- Professional color schemes
- Clean typography for papers
- White backgrounds for documents

## 🚗 Deployment

The `car_deployment/` directory contains:
- ROS2 nodes for real-time inference
- F1TENTH gym bridge integration
- Gazebo simulation compatibility
- Real car deployment scripts

## 📈 Performance

Typical training performance:
- **Convergence**: ~500-800 episodes on Austin
- **Final Performance**: Consistent lap completion
- **Transfer Learning**: Good generalization across tracks
- **Real-world**: Successful deployment on physical F1TENTH

## 🔧 Model Architecture Details

### Actor Network
- **Input**: 1083-dimensional state vector
- **LiDAR Encoder**: Conv1D → AdaptiveAvgPool → 64 features
- **Dynamics MLP**: 3 inputs → 32 features
- **Output**: Continuous actions [steering, speed]
- **Activation**: Tanh output with environment scaling

### Critic Network  
- **Twin Architecture**: Two identical Q-networks
- **Input**: State + action concatenation
- **Output**: Q-value estimation
- **Loss**: MSE between current and target Q-values

### Training Process
1. **Exploration Phase**: Random actions for 25k steps
2. **Learning Phase**: TD3 updates with experience replay
3. **Evaluation**: Periodic model assessment
4. **Checkpointing**: Save best performing models

## 🐛 Troubleshooting

Common issues and solutions:

### Training Instability
- Reduce learning rates in `config.py`
- Increase exploration noise
- Check GPU memory usage

### Poor Performance
- Verify state processing (1083 dimensions)
- Ensure proper action scaling
- Check curriculum progression

### Deployment Issues
- See `car_deployment/README.md`
- Verify ROS2 environment setup
- Check model checkpoint loading

## 📚 References

- [TD3 Paper](https://arxiv.org/abs/1802.09477): Original algorithm description
- [F1TENTH](https://f1tenth.org/): Racing platform documentation
- [PyTorch](https://pytorch.org/): Deep learning framework

## 🎯 Future Improvements

- [ ] Multi-agent racing scenarios
- [ ] Domain randomization for robustness  
- [ ] Advanced reward shaping
- [ ] Model compression for deployment
- [ ] Real-time optimization techniques

---

**Ready to race with TD3! 🏁**

## Configuration

Edit `config.py` to modify training parameters:

- `MAX_EPISODES`: Number of training episodes
- `MAX_STEPS`: Maximum steps per episode
- `BATCH_SIZE`: Training batch size
- `ACTOR_LR`, `CRITIC_LR`: Learning rates
- `MAP_NAME`: Racing track ("austin", "spa", etc.)

## Key Features

### TD3 Algorithm
- **Twin Critics**: Two Q-networks to reduce overestimation bias
- **Delayed Policy Updates**: Updates actor less frequently than critic
- **Target Policy Smoothing**: Adds noise to target actions

### F1TENTH Environment
- **LiDAR Observations**: 1080-dimensional scan data
- **Continuous Actions**: [steering_angle, speed]
- **Racing Tracks**: Multiple track options available

### Training Features
- **Exploration Noise**: Gaussian noise for action exploration
- **Experience Replay**: Efficient learning from past experiences
- **Progress Visualization**: Real-time plots and metrics
- **Model Persistence**: Regular checkpointing

## Troubleshooting

### Rendering Issues
If rendering doesn't work:
- Ensure you have a display available
- For headless servers, use X11 forwarding: `ssh -X username@server`
- Or disable rendering by commenting out `env.render()` in `main.py`

### CUDA Issues
- The code automatically detects and uses CUDA if available
- For CPU-only training, PyTorch will fall back automatically

### Import Errors
- Make sure you've run `./setup.sh` successfully
- Activate the virtual environment: `source venv/bin/activate`
- Check that f1tenth_gym is installed: `pip list | grep f110-gym`

## Customization

### Reward Function
Modify the reward calculation in `main.py` around line 85:
```python
if terminated:  # Collision or out of bounds
    reward = -100.0
else:
    # Customize your reward function here
    speed_reward = action[1] * 10.0
    reward = speed_reward
```

### Network Architecture
Modify the Actor and Critic networks in `model.py` to experiment with different architectures.

### Hyperparameters
Adjust training parameters in `config.py` based on your requirements.

## Model Output

Trained models are saved in the `models/` directory with the format:
- `td3_f1tenth_episode_X_actor.pth`: Actor network weights
- `td3_f1tenth_episode_X_critic.pth`: Critic network weights

## Monitoring Training

The script automatically:
- Prints episode statistics to console
- Saves training progress plots every 100 episodes
- Saves model checkpoints every 50 episodes

## Performance Tips

1. **GPU Usage**: Ensure CUDA is available for faster training
2. **Batch Size**: Larger batches (256-512) often work better
3. **Exploration**: Start with more exploration noise, reduce over time
4. **Episode Length**: Longer episodes allow for more learning but slower training

## Citation

If you use this code, please cite:
- [TD3 Paper](https://arxiv.org/abs/1802.09477)
- [F1TENTH](https://f1tenth.org/)
