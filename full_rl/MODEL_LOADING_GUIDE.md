# Model Loading Guide - Resume Training from Checkpoints

## Overview

Both SAC and TD3 now support loading existing models to resume training. This is useful when:
- Training was interrupted
- You want to continue training from a previous best checkpoint
- You want to fine-tune a model with different hyperparameters

## How to Use

### 1. **Edit the Config File**

#### For SAC (`sac/config.py`):
```python
# Set LOAD_MODEL to the checkpoint path
LOAD_MODEL = "./data/models/best_checkpoint.pth"  # Resume from best checkpoint
# OR
LOAD_MODEL = "./data/models/checkpoint_ep_250.pth"  # Resume from specific episode
# OR
LOAD_MODEL = None  # Start fresh (default)
```

#### For TD3 (`td3/config.py`):
```python
# Set LOAD_MODEL to the checkpoint path
LOAD_MODEL = "./data/models/best_checkpoint.pth"  # Resume from best checkpoint
# OR
LOAD_MODEL = "./data/models/checkpoint_ep_250.pth"  # Resume from specific episode
# OR
LOAD_MODEL = None  # Start fresh (default)
```

### 2. **Run Training Normally**

```bash
# For SAC
cd sac
python3 main.py

# For TD3
cd td3
python3 main.py
```

The system will automatically:
- ✅ Load the checkpoint (networks, optimizers, training progress)
- ✅ Resume from the correct episode number
- ✅ Continue with the total step count
- ✅ Preserve the best reward tracking

## Available Checkpoint Files

Your training automatically saves checkpoints in `./data/models/`:

1. **`best_checkpoint.pth`** - Saved whenever episode reward exceeds previous best
   - Use this to resume from your best training performance
   
2. **`best_eval_checkpoint.pth`** - Saved when deterministic evaluation scores are best
   - Use this for your best policy (without exploration noise)
   
3. **`checkpoint_ep_50.pth`**, **`checkpoint_ep_100.pth`**, etc.
   - Regular checkpoints saved every 50 episodes (after episode 250)
   - Use these to resume from specific training milestones

4. **`sac_final`** or **`td3_final`** - Saved at the end of training
   - Final model after completing all training steps

## What Gets Loaded

When you load a checkpoint, the system restores:

### SAC:
- ✅ Actor network weights
- ✅ Critic network weights  
- ✅ Target critic network weights
- ✅ All optimizer states (actor, critic, alpha)
- ✅ Log alpha (temperature parameter)
- ✅ Episode number
- ✅ Total training steps
- ✅ Best reward achieved

### TD3:
- ✅ Actor network weights
- ✅ Critic network weights
- ✅ Target actor network weights
- ✅ Target critic network weights
- ✅ All optimizer states (actor, critic)
- ✅ Episode number
- ✅ Total training steps
- ✅ Best reward achieved

## Example Use Cases

### Case 1: Training Interrupted
```python
# Your training crashed at 500k steps (episode 2000)
# Last checkpoint was checkpoint_ep_2000.pth

# In config.py:
LOAD_MODEL = "./data/models/checkpoint_ep_2000.pth"

# Run main.py - training continues from episode 2000
```

### Case 2: Fine-Tune From Best Model
```python
# You want to continue training your best model with different hyperparameters

# Step 1: Copy best model to a safe location
# cp ./data/models/best_checkpoint.pth ./data/models/finetune_start.pth

# Step 2: Modify hyperparameters in config.py (e.g., reduce learning rate)
ACTOR_LR = 5e-5  # Reduced from 1e-4
LOAD_MODEL = "./data/models/finetune_start.pth"

# Step 3: Run training - will continue from the loaded checkpoint
```

### Case 3: Resume After Reward Function Changes
```python
# You modified the reward function and want to continue training

# In config.py:
REWARD_FUNCTION = "balanced"  # Changed from paper_style
LOAD_MODEL = "./data/models/checkpoint_ep_1000.pth"  # Load previous training

# The agent will continue learning with the NEW reward function
# (useful for transfer learning / curriculum approaches)
```

## Console Output

When loading a checkpoint, you'll see:
```
🔄 Loading checkpoint from: ./data/models/best_checkpoint.pth
📂 Checkpoint loaded: ./data/models/best_checkpoint.pth (reward: 45.3)
✅ Resumed from episode 1523, total steps: 380750
   Previous best reward: 45.3
```

When starting fresh:
```
🆕 Starting training from scratch
```

## Important Notes

### ⚠️ Replay Buffer Not Saved
The replay buffer is **NOT** saved in checkpoints to keep file sizes small. When you resume:
- The networks and optimizers are restored
- The replay buffer starts empty
- You'll need ~25k steps to refill the buffer (same as START_TIMESTEPS)

This is actually GOOD for:
- Fine-tuning (fresh experiences with new policy)
- Switching reward functions (old experiences may be misleading)

### ⚠️ Episode Count Estimation
The `training_episode` counter (for map curriculum) is estimated based on:
```python
training_episode = (total_steps - START_TIMESTEPS) // 250
```
This assumes ~250 steps per episode on average. It may be slightly off but shouldn't affect training significantly.

### ⚠️ Checkpoint Compatibility
Checkpoints are compatible as long as:
- ✅ Network architecture is unchanged (state_dim, action_dim, hidden layers)
- ✅ Algorithm is the same (SAC checkpoint → SAC, TD3 → TD3)
- ❌ **NOT** compatible between SAC ↔ TD3 (different network structures)

## Troubleshooting

### "Checkpoint file not found"
```
⚠️ Checkpoint file not found: ./data/models/best_checkpoint.pth
   Starting training from scratch...
```
**Solution**: Check the file path is correct. Use `ls ./data/models/` to see available checkpoints.

### "KeyError" or "RuntimeError" when loading
**Cause**: Checkpoint was saved with different network architecture.
**Solution**: 
1. Start training from scratch with current architecture
2. Or restore the old network architecture in model.py

### Training seems to forget learned behavior
**Cause**: Replay buffer is empty after loading checkpoint.
**Solution**: Wait for ~25k steps for buffer to refill. Behavior will stabilize.

## Best Practices

1. **Always keep backups** of your best checkpoints before experimenting
2. **Use `best_eval_checkpoint.pth`** for deployment (deterministic policy)
3. **Use `best_checkpoint.pth`** to resume training (highest training reward)
4. **Regular checkpoints** (every 50 episodes) let you go back if training diverges
5. **Start fresh** when changing major hyperparameters (learning rates, network size)

## Summary

```python
# To resume training:
# 1. Set in config.py
LOAD_MODEL = "./data/models/best_checkpoint.pth"

# 2. Run training
python3 main.py

# To start fresh:
LOAD_MODEL = None
```

That's it! The system handles everything else automatically. 🚀
