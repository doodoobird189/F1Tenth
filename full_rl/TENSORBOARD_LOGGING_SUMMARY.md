# TensorBoard Episode Reward Logging Implementation

## ✅ **Added to Both TD3 and SAC:**

### **Import Added:**
```python
from torch.utils.tensorboard import SummaryWriter
```

### **Initialization:**
```python
# Initialize TensorBoard logging
log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)
writer = SummaryWriter(log_dir)
print(f"📊 TensorBoard logging initialized: {log_dir}")
```

### **Episode Logging:**
```python
# TensorBoard logging (after each episode)
writer.add_scalar('Episode/Reward', episode_reward, episode)
writer.add_scalar('Episode/Average_Reward_10', avg_reward, episode)
writer.add_scalar('Episode/Steps', episode_steps, episode)
if total_steps >= Config.START_TIMESTEPS:
    writer.add_scalar('Training/Episode', training_episode, episode)
    writer.add_scalar('Training/Map', hash(current_map) % 100, episode)
```

### **Cleanup:**
```python
# Close TensorBoard writer
writer.close()
print("📊 TensorBoard logging finished")
```

## 📊 **Logged Metrics:**

1. **Episode/Reward**: Raw reward per episode
2. **Episode/Average_Reward_10**: Rolling average of last 10 episodes
3. **Episode/Steps**: Number of steps per episode
4. **Training/Episode**: Training episode number (after warmup)
5. **Training/Map**: Encoded map identifier for curriculum tracking

## 🔧 **Usage:**

1. **Start Training**: Run your TD3 or SAC training
2. **View Logs**: `tensorboard --logdir=./logs`
3. **Monitor Progress**: Real-time episode reward tracking
4. **Export Plots**: Use the enhanced `export_tensorboard_plots.py`

## 📁 **File Locations:**
- **TD3 Logs**: `td3/logs/`
- **SAC Logs**: `sac/logs/`

Both algorithms now automatically log episode rewards to TensorBoard for real-time monitoring and analysis!
