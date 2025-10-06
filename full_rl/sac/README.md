# SAC (Soft Actor-Critic) for F1TENTH Racing

A complete implementation of the SAC algorithm optimized for autonomous F1TENTH racing with advanced features including curriculum learning, prioritized experience replay, and comprehensive monitoring capabilities.

## 📋 Overview

SAC is a maximum entropy reinforcement learning algorithm that:
- **Balances Exploration & Exploitation**: Through entropy regularization
- **Sample Efficiency**: Off-policy learning with replay buffer
- **Stability**: Automatic temperature tuning for consistent performance
- **Stochastic Policies**: Better exploration than deterministic methods

This implementation is specifically designed for high-dimensional LiDAR-based racing with continuous action spaces.

## 🏗️ Directory Structure

```
sac/
├── main.py                     # Main training script
├── sac.py                      # SAC algorithm implementation
├── model.py                    # Neural network architectures
├── config.py                   # Training configuration
├── buffer.py                   # Standard experience replay
├── prioritized_buffer.py       # Prioritized experience replay
├── learning_curve.py          # Real-time learning visualization
├── export_tensorboard_plots.py # Publication-quality plot export
├── test.py                     # Model testing utilities
├── models/                     # Saved model checkpoints
├── logs/                       # TensorBoard training logs
├── plots/                      # Generated visualizations
└── SAC_IMPLEMENTATION_SUMMARY.md # Algorithm details
```

## 🎯 Key Features

### Entropy-Regularized Learning
- **Maximum Entropy**: Encourages exploration through policy entropy
- **Automatic Temperature Tuning**: Adaptive α parameter for optimal exploration
- **Stochastic Policy**: Gaussian policy with learned variance
- **Stable Learning**: Consistent performance across different environments

### Advanced State Processing
- **State Dimension**: 1083 (1080 LiDAR + 3 dynamics)
- **LiDAR Encoder**: 1D convolution for spatial feature extraction
- **Dynamics Integration**: Velocity (vx), yaw rate, steering angle
- **Normalization**: Environment-specific scaling for optimal learning

### Neural Network Architecture
```python
# Actor Network (Stochastic)
LiDAR Conv1D: 1080 → 64 features
Dynamics MLP: 3 → 32 features
Combined: [64, 32] → mean & log_std outputs
Output: Gaussian policy π(a|s)

# Twin Critic Networks
State + Action → Q-value estimation
Shared encoder, twin Q-heads for stability
```

### Curriculum Learning
- **Phase 1**: Austin track mastery (300 episodes)
- **Phase 2**: Multi-track adaptation (600 episodes)  
- **Phase 3**: Random track generalization (unlimited)

### Professional Monitoring
- **TensorBoard**: Comprehensive training metrics
- **Learning Curves**: 50-episode smoothing with confidence bands
- **Publication Plots**: High-DPI exports with professional styling

## 🚀 Usage

### Training
```bash
# Start SAC training
python main.py

# Monitor progress in real-time
tensorboard --logdir=./logs
```

### Configuration
```bash
# Edit training parameters
nano config.py

# Key settings: learning rates, buffer size, curriculum
```

### Visualization
```bash
# Export publication-quality plots
python export_tensorboard_plots.py

# Plots saved to: ./plots/tensorboard_exports/
```

### Testing
```bash
# Test trained model
python test.py

# Evaluate specific checkpoint
python test.py --checkpoint ./models/best_checkpoint.pth
```

## ⚙️ Configuration

Key parameters in `config.py`:

### SAC-Specific Settings
```python
ACTOR_LR = 3e-4
CRITIC_LR = 3e-4
ALPHA_LR = 3e-4          # Temperature parameter learning rate
TARGET_ENTROPY = -2      # Target entropy for exploration
TAU = 0.005              # Soft update coefficient
```

### Training Configuration
```python
MAX_EPISODES = 1500
MAX_STEPS = 3_000_000
START_TIMESTEPS = 25000
BATCH_SIZE = 256
BUFFER_SIZE = 1_000_000
```

### Map Curriculum
```python
MAP_CURRICULUM = {
    'phase1_episodes': 300,     # Austin mastery
    'phase1_maps': ["Austin"],
    'phase2_episodes': 600,     # Multi-track learning
    'phase2_maps': ["Austin", "Nuerburgring", "Silverstone"],
    'phase3_episodes': float('inf'),  # Full generalization
    'phase3_maps': ["Austin", "Catalunya", "Silverstone", 
                    "Nuerburgring", "YasMarina", "Sepang"]
}
```

## 📊 Training Metrics

Comprehensive TensorBoard logging:

### Episode Metrics
- **Episode/Reward**: Raw episode rewards
- **Episode/Average_Reward_10**: Rolling 10-episode average
- **Episode/Steps**: Episode length tracking

### Training Metrics
- **Training/Episode**: Post-warmup episode count
- **Training/Map**: Current curriculum map
- **SAC/Alpha**: Entropy temperature parameter
- **SAC/Actor_Loss**: Policy gradient loss
- **SAC/Critic_Loss**: Q-function learning loss

## 🎨 Algorithm Details

### SAC Core Components

1. **Stochastic Actor**: 
   - Outputs mean and log_std for Gaussian policy
   - Tanh-squashed actions for bounded control
   - Entropy bonus for exploration

2. **Twin Critics**:
   - Two Q-networks to prevent overestimation
   - Soft updates to target networks
   - Bellman backup with entropy term

3. **Temperature Parameter**:
   - Automatically tuned α for exploration control
   - Learned via gradient descent on entropy objective
   - Balances exploitation vs exploration

### Learning Process
```python
# SAC Update Step
1. Sample batch from replay buffer
2. Update critics with entropy-augmented targets
3. Update actor to maximize Q + α*entropy  
4. Update temperature parameter α
5. Soft update target networks
```

## 🏁 Racing Performance

### Training Characteristics
- **Sample Efficiency**: Faster convergence than TD3
- **Exploration**: Better track boundary discovery
- **Stability**: Consistent lap times after convergence
- **Robustness**: Good performance across track variations

### Typical Performance
- **Austin Track**: Convergence in ~400-600 episodes
- **Multi-Track**: Successful adaptation within 200 episodes
- **Lap Times**: Competitive autonomous racing performance
- **Collision Rate**: Low collision rate after training

## 🔧 Advanced Features

### Prioritized Experience Replay
- Optional PER implementation available
- Importance sampling for critical experiences
- Configurable prioritization parameters
- Can improve sample efficiency

### Custom Reward Shaping
- Racing-specific reward function
- Progress tracking along racing line
- Collision penalties with recovery incentives
- Speed optimization rewards

### State Processing
```python
def get_state(obs):
    # Extract 1080 LiDAR points
    scan = obs['scans'][0]
    
    # Extract dynamics (vx, yaw_rate, steering)
    # Note: vy removed for improved performance
    dynamics = [
        obs['linear_vels_x'][0],    # forward velocity
        obs['ang_vels_z'][0],       # yaw rate  
        previous_action[0]          # steering input
    ]
    
    return np.concatenate([scan, dynamics])
```

## 📈 Monitoring & Visualization

### Real-time Monitoring
- Live learning curves during training
- Episode reward tracking with statistics
- Training progress indicators
- Performance metric visualization

### Publication-Ready Exports
- Seaborn-styled plots with professional appearance
- High-resolution (400 DPI) for papers
- Customizable color schemes and layouts
- Statistical confidence bands and annotations

## 🐛 Troubleshooting

### Common Issues

**Training Instability**
```bash
# Reduce learning rates
ACTOR_LR = 1e-4
CRITIC_LR = 1e-4
ALPHA_LR = 1e-4
```

**Poor Exploration**
```bash
# Increase target entropy magnitude
TARGET_ENTROPY = -4  # More exploration
```

**Memory Issues**
```bash
# Reduce buffer size
BUFFER_SIZE = 500_000
BATCH_SIZE = 128
```

**Slow Convergence**
```bash
# Check state preprocessing
# Verify reward function
# Monitor entropy coefficient α
```

## 📚 References

- [SAC Paper](https://arxiv.org/abs/1801.01290): Original Soft Actor-Critic
- [SAC v2](https://arxiv.org/abs/1812.05905): Automatic temperature tuning
- [F1TENTH](https://f1tenth.org/): Racing platform documentation
- [PyTorch](https://pytorch.org/): Deep learning framework

## 🚀 Future Enhancements

- [ ] Multi-agent racing with SAC
- [ ] Distributional Q-learning integration
- [ ] Model-based planning components
- [ ] Advanced exploration strategies
- [ ] Real-time deployment optimization

## 📊 Comparison with TD3

| Aspect | SAC | TD3 |
|--------|-----|-----|
| Policy Type | Stochastic | Deterministic |
| Exploration | Entropy-based | Noise-based |
| Sample Efficiency | Higher | Moderate |
| Stability | High | High |
| Racing Performance | Excellent exploration | Precise control |

---

**Race with intelligence and entropy! 🏁**
