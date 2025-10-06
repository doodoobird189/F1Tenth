# SAC Implementation Summary

## Overview
Created a complete Soft Actor-Critic (SAC) implementation for F1TENTH racing, modeled after the existing TD3 implementation.

## Files Created/Modified

### New Files Created:
1. **`sac/sac.py`** - Complete SAC agent implementation
2. **`sac/learning_curve.py`** - Learning curve monitoring utilities (SAC-specific)

### Files Modified:
1. **`sac/config.py`** - Updated with SAC-specific hyperparameters
2. **`sac/main.py`** - Updated to use SAC agent instead of TD3

## Key Differences: SAC vs TD3

### Architecture Differences:
- **SAC**: No actor target network (only critic target)
- **TD3**: Has both actor and critic target networks
- **SAC**: Updates actor and critic every step
- **TD3**: Delayed policy updates (actor updated every N critic updates)

### Training Differences:
- **SAC**: Stochastic policy with entropy regularization
- **SAC**: Automatic temperature (alpha) tuning
- **SAC**: No target policy smoothing
- **TD3**: Deterministic policy with exploration noise
- **TD3**: Target policy smoothing for robustness

## SAC Hyperparameters (config.py)

```python
ACTOR_LR = 3e-4      # Higher than TD3 (was 1e-4)
CRITIC_LR = 3e-4     # Higher than TD3 (was 5e-4)
ALPHA_LR = 3e-4      # Temperature parameter learning rate (new)
```

Removed TD3-specific parameter:
- `POLICY_FREQ` (SAC updates every step, no delayed updates)

## TensorBoard Logging

The SAC implementation logs the same metrics as TD3:

### Training Metrics:
- `Training/Critic_Loss`
- `Training/Critic_Grad_Norm`
- `Training/Actor_Loss`
- `Training/Actor_Grad_Norm`
- `Training/Reward_Mean`
- `Training/Reward_Std`
- `Training/Episode_Done_Rate`

### Critic Metrics:
- `Critic/Q1_Mean`, `Critic/Q2_Mean`
- `Critic/Q1_Std`, `Critic/Q2_Std`
- `Critic/Target_Q_Mean`, `Critic/Target_Q_Std`
- `Critic/TD_Error`
- `Critic/Q1_Distribution` (histogram)
- `Critic/Q2_Distribution` (histogram)
- `Critic/Target_Q_Distribution` (histogram)

### Policy Metrics:
- `Policy/Steering_Mean`, `Policy/Steering_Std`
- `Policy/Speed_Mean`, `Policy/Speed_Std`
- `Policy/Steering_Distribution` (histogram)
- `Policy/Speed_Distribution` (histogram)

### SAC-Specific Metrics:
- `SAC/Alpha` - Temperature parameter value

### Episode Metrics:
- `Episode/Reward`
- `Episode/Length`
- `Episode/Average_Reward_Per_Step`
- `Episode/Success_Rate` (when available)

### Evaluation Metrics:
- `Evaluation/Mean_Reward`
- `Evaluation/Std_Reward`
- `Evaluation/Mean_Episode_Length`
- `Evaluation/Reward_Distribution` (histogram)

### PER Metrics (if using prioritized replay):
- `PER/Beta`
- `PER/Max_Priority`
- `PER/Elite_Count`
- `PER/Buffer_Size`
- `PER/TD_Error_Mean`
- `PER/TD_Error_Max`
- `PER/Weight_Range_Min`
- `PER/Weight_Range_Max`

## Log Directory Structure

Each algorithm has its own separate log directory:
- **TD3 logs**: `td3/logs/`
- **SAC logs**: `sac/logs/`

This ensures TensorBoard events are kept separate for easy comparison.

## Model Checkpoints

SAC checkpoint structure (slightly different from TD3):
```python
{
    'episode': episode,
    'actor_state_dict': agent.actor.state_dict(),
    'critic_state_dict': agent.critic.state_dict(),
    'critic_target_state_dict': agent.critic_target.state_dict(),  # No actor_target
    'actor_optimizer_state_dict': agent.actor_optimizer.state_dict(),
    'critic_optimizer_state_dict': agent.critic_optimizer.state_dict(),
    'alpha_optimizer_state_dict': agent.alpha_optimizer.state_dict(),  # New
    'log_alpha': agent.log_alpha,  # Temperature parameter
    'reward': reward,
    'total_steps': total_steps
}
```

## Running the Code

### Train SAC:
```bash
cd sac
python main.py
```

### Train TD3:
```bash
cd td3
python main.py
```

### View TensorBoard Logs:
```bash
# SAC logs
tensorboard --logdir=sac/logs

# TD3 logs
tensorboard --logdir=td3/logs

# Both (for comparison)
tensorboard --logdir=. --reload_multifile=true
```

## Plot Outputs

Both algorithms save learning curves to their respective `plots/` folders:
- **TD3**: `td3/plots/learning_curve6.png`, `td3/plots/raw_rewards6.png`
- **SAC**: `sac/plots/learning_curve_sac.png`, `sac/plots/raw_rewards_sac.png`

## Expected Behavior Differences

### SAC Advantages:
- More sample efficient (entropy regularization encourages exploration)
- More stable training (temperature tuning helps balance exploration/exploitation)
- Better for stochastic environments

### TD3 Advantages:
- Simpler implementation (deterministic policy)
- More compute efficient (delayed policy updates)
- Better for continuous control tasks with clear goals

## Notes

- Both implementations use the same model architecture (`model.py`)
- Both use the same replay buffer (`buffer.py`, `prioritized_buffer.py`)
- Both use the same reward functions and environment setup
- SAC uses slightly higher learning rates (3e-4 vs 1e-4/5e-4 for TD3)
- SAC updates policy every step, TD3 updates every 2 steps (POLICY_FREQ=2)
