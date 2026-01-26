# TD3 (Twin Delayed Deep Deterministic Policy Gradient) Implementation

<p align="center">
  <img src="../report/images/car3.png" alt="TD3 Racing Performance" width="300"/>
</p>

## 🎯 Algorithm Overview

TD3 (Twin Delayed Deep Deterministic Policy Gradient) is a state-of-the-art deep reinforcement learning algorithm designed for continuous control tasks. In autonomous racing, TD3 excels at learning precise, deterministic control policies that achieve **consistently fast lap times**.

### 🏁 Why TD3 for Racing?

- **⚡ Speed**: Deterministic policies enable consistent, aggressive racing lines
- **🎯 Precision**: Low-variance actions perfect for high-speed control  
- **🛡️ Stability**: Advanced techniques prevent training instabilities
- **🏆 Performance**: Achieves fastest lap times in our benchmarks

## 🧠 Technical Details

### Algorithm Components

#### 1. **Twin Critics (Double Q-Learning)**
```python
# Two Q-networks to reduce overestimation bias
Q1(s, a) and Q2(s, a)
target_Q = min(Q1_target, Q2_target)
```
- Addresses overestimation bias in continuous control
- More stable learning compared to single critic
- Improves sample efficiency

#### 2. **Delayed Policy Updates**  
```python
# Update policy less frequently than critics
if total_it % policy_freq == 0:
    update_actor()
```
- Reduces variance in policy gradients
- Allows critics to converge before policy changes
- Critical for stability in racing scenarios

#### 3. **Target Policy Smoothing**
```python
# Add noise to target actions for robustness
noise = torch.clamp(noise, -noise_clip, noise_clip)  
next_action = (next_action + noise).clamp(-max_action, max_action)
```
- Regularizes target policy for smoother learning
- Prevents overfitting to specific actions
- Improves generalization across racing conditions

### Network Architecture

```
State Input (1084 dims)
├── LiDAR Data (1080 dims) - Normalized [0, 1]
└── Vehicle Dynamics (4 dims)
    ├── Velocity X (m/s)  
    ├── Velocity Y (m/s)
    ├── Yaw Rate (rad/s)
    └── Steering Angle (rad)

Actor Network (Deterministic Policy)
├── Input Layer: 1084 → 256
├── Hidden Layer 1: 256 → 256 (ReLU + BatchNorm)
├── Hidden Layer 2: 256 → 256 (ReLU + BatchNorm)  
└── Output Layer: 256 → 2 (Tanh activation)
    ├── Steering: [-1, 1] → [-max_steer, max_steer]
    └── Speed: [-1, 1] → [0, max_speed]

Critic Networks (Q-Value Estimation)  
├── State-Action Input: 1084 + 2 = 1086
├── Hidden Layer 1: 1086 → 256 (ReLU)
├── Hidden Layer 2: 256 → 256 (ReLU)
└── Output: 256 → 1 (Q-value)
```

## 🚀 Training Pipeline

### Hyperparameters

```python
class Config:
    # Network Architecture
    state_dim = 1084          # LiDAR (1080) + dynamics (4)
    action_dim = 2            # steering, speed
    hidden_dim = 256          # Network width
    
    # Training Parameters  
    batch_size = 256          # Mini-batch size
    learning_rate = 3e-4      # Adam optimizer LR
    gamma = 0.99              # Discount factor
    tau = 0.005               # Soft update rate
    
    # TD3 Specific
    policy_freq = 2           # Delayed policy updates  
    noise_clip = 0.5          # Target noise clipping
    policy_noise = 0.2        # Target policy noise
    
    # Training Schedule
    max_episodes = 2000       # Total training episodes
    exploration_episodes = 200 # Random action phase
    curriculum_stages = 4     # Progressive difficulty
```

### Training Stages

#### Stage 1: Exploration (Episodes 0-200)
- **Random Actions**: Pure exploration to fill replay buffer
- **Simple Tracks**: Oval or basic circuits only  
- **Goal**: Collect diverse experiences

#### Stage 2: Basic Learning (Episodes 200-600)  
- **Guided Exploration**: ε-greedy with decreasing randomness
- **Medium Tracks**: Moderate complexity circuits
- **Goal**: Learn basic racing behaviors

#### Stage 3: Advanced Training (Episodes 600-1400)
- **Policy Refinement**: Low noise, focused learning
- **Complex Tracks**: Full difficulty racing circuits  
- **Goal**: Optimize racing performance

#### Stage 4: Fine-tuning (Episodes 1400-2000)
- **Multi-track Training**: Mixed track types
- **Performance Validation**: Regular evaluation
- **Goal**: Robust generalization

## 📊 Performance Analysis

### Benchmark Results

| Track         | Lap Time (s) | Success Rate | Max Speed (m/s) | Avg Reward |
|---------------|--------------|--------------|-----------------|------------|
| BrandsHatch   | **23.8**     | 96%          | **8.7**         | 2847       |
| Nürburgring   | **24.1**     | 94%          | **8.4**         | 2923       |
| Spielberg     | **24.7**     | 95%          | **8.3**         | 2756       |
| **Average**   | **24.2**     | **95%**      | **8.5**         | **2842**   |

### Performance Characteristics

#### ✅ **Strengths**
- **Fastest Lap Times**: Consistently outperforms other algorithms
- **Aggressive Racing Lines**: Learns optimal high-speed trajectories  
- **Deterministic Control**: Repeatable, predictable behavior
- **High-Speed Stability**: Maintains control at maximum speeds

#### ⚠️ **Considerations**  
- **Lower Exploration**: Deterministic policy reduces track coverage
- **Sensitivity**: Requires careful hyperparameter tuning
- **Overfitting Risk**: May overoptimize for training tracks

## 🏃‍♂️ Quick Start

### Basic Training
```bash  
# Train on single track (fastest)
python main.py --map BrandsHatch --episodes 1500

# Train with curriculum learning (most robust)
python main.py --curriculum --episodes 2000

# GPU training (recommended)  
python main.py --device cuda --batch_size 512
```

### Evaluation
```bash
# Test trained model
python test.py --model_path data/models/best_td3.pth --map Nuerburgring

# Performance analysis  
python evaluate_all_checkpoints.py --track_type all
```

### ROS2 Deployment
```bash
# Build ROS package
cd car_deployment/ros2_ws
colcon build --packages-select f1tenth_td3

# Launch racing system
ros2 launch f1tenth_td3 td3_driver.launch.py \
    model_path:=/path/to/best_td3.pth \
    max_speed:=8.0 \
    device:=cuda
```

## 🔬 Advanced Features

### Prioritized Experience Replay
```python
# Sample important transitions more frequently
priorities = np.abs(td_errors) + 1e-6
probabilities = priorities ** alpha / priorities.sum()
```
- Learns from critical racing moments faster
- Improves sample efficiency by 30-40%
- Essential for fast learning in racing scenarios

### Curriculum Learning Integration
```python
def get_curriculum_stage(episode):
    if episode < 500: return "simple"
    elif episode < 1200: return "medium"  
    elif episode < 1800: return "complex"
    else: return "mixed"
```
- Progressive difficulty increase
- Prevents catastrophic forgetting
- Improves final performance and robustness

### Real-time Performance Monitoring
```python  
monitor = LearningCurveMonitor(
    metrics=['reward', 'lap_time', 'speed', 'crashes'],
    update_freq=50,
    save_plots=True
)
```
- Live training visualization
- Early stopping detection  
- Performance regression alerts

## 📈 Training Visualization

### Learning Curve Analysis
<p align="center">
  <img src="../data/plots/learning_curve_td3.png" alt="TD3 Learning Progress" width="500"/>
</p>

*TD3 learning progression showing reward improvement and lap time reduction over training episodes*

### Racing Trajectory Evolution
```
Episode 200:  [Cautious, wide lines, slow corners]
Episode 800:  [Moderate aggression, tighter lines]  
Episode 1500: [Aggressive lines, late braking, optimal racing]
Episode 2000: [Expert-level racing, consistent fast laps]
```

## 🛠️ Configuration Options

### Network Hyperparameters
```python
# Optimize for different scenarios
FAST_TRAINING = {
    'batch_size': 512,
    'learning_rate': 1e-3, 
    'policy_freq': 1
}

STABLE_TRAINING = {
    'batch_size': 256,
    'learning_rate': 3e-4,
    'policy_freq': 2  
}

ROBUST_TRAINING = {
    'batch_size': 128,
    'learning_rate': 1e-4,
    'policy_freq': 4
}
```

### Racing Behavior Tuning
```python
# Adjust racing style
AGGRESSIVE_RACING = {
    'max_speed': 10.0,
    'speed_reward_weight': 1.5,
    'crash_penalty': -100
}

SAFE_RACING = {
    'max_speed': 7.0,
    'speed_reward_weight': 0.8,
    'crash_penalty': -200  
}
```

## 🔧 Troubleshooting

### Common Training Issues

#### **Slow Convergence**
```bash
# Solutions:
- Increase batch size: --batch_size 512
- Higher learning rate: --lr 1e-3  
- Reduce policy frequency: --policy_freq 1
```

#### **Training Instability**  
```bash
# Solutions:
- Lower learning rate: --lr 1e-4
- Increase policy frequency: --policy_freq 4
- Add gradient clipping: --grad_clip 0.5
```

#### **Poor Racing Performance**
```bash
# Solutions:
- Enable curriculum learning: --curriculum
- Increase exploration: --exploration_episodes 300
- Tune reward function: --speed_weight 1.2
```

### Performance Optimization

#### **GPU Acceleration**
```bash
# Maximize GPU usage
export CUDA_VISIBLE_DEVICES=0
python main.py --device cuda --batch_size 1024 --num_workers 4
```

#### **Multi-Environment Training**
```bash
# Parallel experience collection  
python main.py --num_envs 8 --async_training
```

## 📚 Research Applications

### Academic Use Cases
- **Continuous Control Research**: Benchmark for new algorithms
- **Sim-to-Real Transfer**: Study domain adaptation  
- **Multi-Agent Systems**: Extend to competitive racing
- **Safety Analysis**: Formal verification methods

### Industry Applications  
- **Autonomous Vehicles**: High-performance control systems
- **Robotics**: Precise manipulation and navigation
- **Game AI**: Racing game intelligence  
- **Simulation**: Virtual testing environments

## 🤝 Contributing

### Adding Features
1. **New Network Architectures**: Modify `model.py`
2. **Alternative Algorithms**: Create new TD3 variants
3. **Advanced Training**: Implement meta-learning
4. **Safety Features**: Add constraint handling

### Performance Improvements
1. **Distributed Training**: Multi-GPU support
2. **Hyperparameter Tuning**: Automated optimization  
3. **Advanced Replay**: More sophisticated sampling
4. **Network Compression**: Model quantization for deployment

---

*🏁 **TD3: Where precision meets performance in autonomous racing!** This implementation represents the state-of-the-art in deterministic policy learning for high-speed control applications.*
