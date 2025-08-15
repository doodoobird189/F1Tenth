# F1TENTH TD3 Training

This project implements Twin Delayed Deep Deterministic Policy Gradient (TD3) for training an autonomous racing agent in the F1TENTH simulator.

## Features

- **TD3 Implementation**: State-of-the-art off-policy reinforcement learning algorithm
- **F1TENTH Integration**: Uses the official F1TENTH Gym environment
- **Real-time Rendering**: Visual feedback during training with `env.render()`
- **Custom Reward Shaping**: Optimized for racing performance
- **Progress Monitoring**: Episode rewards and training plots
- **Model Checkpointing**: Automatic model saving during training

## Quick Start

### 1. Setup
```bash
# Run the setup script
./setup.sh
```

### 2. Test Installation
```bash
# Activate virtual environment
source venv/bin/activate

# Test the setup
python test_setup.py
```

### 3. Start Training
```bash
# Start training with rendering
python main.py
```

## Project Structure

```
├── main.py           # Main training script with rendering
├── td3.py           # TD3 algorithm implementation
├── model.py         # Actor and Critic network architectures
├── buffer.py        # Experience replay buffer
├── config.py        # Hyperparameters and configuration
├── test_setup.py    # Setup verification script
├── setup.sh         # Automated setup script
├── requirements.txt # Python dependencies
├── models/          # Saved model checkpoints
└── f1tenth_gym/     # F1TENTH Gym environment
```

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
