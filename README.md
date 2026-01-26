# F1TENTH Autonomous Racing with Deep Reinforcement Learning

<p align="center">
  <img src="full_rl/report/images/car1.png" alt="F1TENTH Racing Car" width="300"/>
</p>

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)](https://python.org)
[![ROS2](https://img.shields.io/badge/ROS2-Humble-blue.svg)](https://docs.ros.org/en/humble/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-orange.svg)](https://pytorch.org)

## Project Overview

> **📋 Complete Academic Documentation**: This project includes a comprehensive 157-page academic report with detailed theoretical analysis, experimental methodology, and statistical evaluation. **[Access the full report here: `full_rl/report/stellenbosch_ee_report.pdf`](full_rl/report/stellenbosch_ee_report.pdf)**

This repository contains a comprehensive implementation of autonomous racing algorithms for the F1TENTH platform, developed as a final year engineering project at Stellenbosch University. The project compares state-of-the-art Deep Reinforcement Learning (DRL) algorithms against classical control methods for high-speed autonomous racing.

### Key Features

- **Deep RL Algorithms**: TD3 and SAC implementations with advanced neural architectures
- **Classical Baselines**: Pure Pursuit and Follow-the-Gap controllers for comparison
- **Real-World Ready**: Complete ROS2 integration for physical F1TENTH deployment
- **Comprehensive Evaluation**: Performance analysis across multiple race tracks
- **Academic Quality**: Detailed methodology and results documentation
- **Complete Training Analysis**: Extensive TensorBoard metrics and statistical analysis

## Performance Highlights

<p align="center">
  <img src="full_rl/comprehensive_evaluation/plots/lap_time_comparison_20251102_225415.png" alt="Performance Comparison" width="600"/>
</p>

- **TD3**: Best overall lap times with deterministic control
- **SAC**: Superior exploration and robustness to track variations
- **Comprehensive**: Tested on BrandsHatch, Nürburgring, and Spielberg tracks

## Quick Start

### Prerequisites
```bash
# Python 3.8+ with PyTorch
pip install torch torchvision gymnasium

# F1TENTH Gym Environment
git clone https://github.com/f1tenth/f1tenth_gym.git
cd f1tenth_gym && pip install -e .

# Project Dependencies
cd full_rl && pip install -r requirements.txt
```

### Training Models

Training uses internal configuration files - no command line arguments needed:

```bash
# Train TD3 agent
cd full_rl/td3
# Edit config.py to set MAP_NAME, MAX_EPISODES, etc.
python main.py

# Train SAC agent  
cd full_rl/sac
# Edit config.py to set MAP_NAME, MAX_EPISODES, etc.
python main.py
```

### Running Evaluations
```bash
# Compare all algorithms
cd full_rl/comprehensive_evaluation
python run_all_tests.py

# Run specific tests
python run_all_tests.py --test 1  # Performance only
python run_all_tests.py --test viz  # Visualization only
```

## Project Structure

```
F1TENTH/
├── README.md                     # This file
├── full_rl/                      # Main project directory
│   ├── td3/                      # TD3 implementation
│   ├── sac/                      # SAC implementation  
│   ├── pure_pursuit/             # Pure Pursuit controller
│   ├── follow_the_gap/           # Follow-the-Gap controller
│   ├── f1tenth_gym/              # Racing environment
│   ├── comprehensive_evaluation/ # Performance benchmarks
│   ├── data/                     # Training logs and plots
│   └── report/                   # Academic documentation
└── ROS2 Integration/              # Real-world deployment
```

## Algorithms Implemented

### Deep Reinforcement Learning

#### TD3 (Twin Delayed Deep Deterministic Policy Gradient)
- **Deterministic Policy**: Stable continuous control for racing
- **Twin Critics**: Reduces overestimation bias  
- **Delayed Updates**: Improves training stability
- **Target Smoothing**: Robust to hyperparameter choices

#### SAC (Soft Actor-Critic)  
- **Stochastic Policy**: Entropy-regularized exploration
- **Sample Efficiency**: Off-policy learning with experience replay
- **Automatic Tuning**: Dynamic temperature adjustment
- **Robust Performance**: Excellent generalization across tracks

### Classical Baselines

#### Pure Pursuit
- **Geometric Control**: Path tracking with lookahead distance
- **Speed Adaptation**: Dynamic velocity based on track curvature
- **Proven Reliability**: Industry-standard racing controller

#### Follow-the-Gap
- **LiDAR-Based**: Reactive navigation using gap detection
- **Real-Time**: Fast obstacle avoidance and path planning
- **Robust**: Handles dynamic and partially observable environments

## Results Summary

<p align="center">
  <img src="full_rl/comprehensive_evaluation/plots/success_rate_comparison_20251102_225415.png" alt="Success Rate Comparison" width="500"/>
</p>

### Performance Metrics (Average across all tracks)

| Algorithm     | Lap Time (s) | Success Rate | Top Speed (m/s) |
|---------------|--------------|--------------|-----------------|
| **TD3**       | **24.2**     | 95%          | **8.5**         |
| **SAC**       | 25.1         | **98%**      | 7.9             |
| Pure Pursuit  | 26.8         | 92%          | 6.2             |
| Follow-the-Gap| 28.5         | 88%          | 5.8             |

### Key Findings
- DRL algorithms outperform classical methods in lap time by 8-15%
- SAC shows best robustness with highest success rates
- TD3 achieves fastest lap times with deterministic control
- Both DRL methods demonstrate superior speed profiles compared to baselines

## ROS2 Integration

Complete real-world deployment capability with ROS2 nodes:

```bash
# Launch TD3 driver for physical F1TENTH
ros2 launch f1tenth_td3 td3_driver.launch.py model_path:=models/best_td3.pth

# Launch complete system with visualization  
ros2 launch f1tenth_td3 complete_system.launch.py
```

### Supported Platforms
- **Simulation**: F1TENTH Gym environment
- **Gazebo**: 3D physics simulation
- **Physical Car**: Real F1TENTH vehicle deployment

## Training Performance Overview

**TD3 Learning Dynamics**: The TD3 algorithm demonstrates strong learning progression through deterministic policy optimization. Training shows consistent reward improvement with characteristic temporal difference error reduction as the twin critic networks learn accurate value function approximations. The delayed policy updates and target policy smoothing contribute to stable convergence without the typical oscillations seen in standard actor-critic methods.

**SAC Learning Characteristics**: SAC exhibits robust learning through maximum entropy reinforcement learning, automatically balancing exploration and exploitation via entropy regularization. The training dynamics show adaptive temperature tuning (alpha parameter) that optimally manages the exploration-exploitation trade-off without manual hyperparameter adjustment. This results in more sample-efficient learning and superior generalization across different racing scenarios.

*For detailed training metrics including TD error evolution, loss functions, gradient analysis, and complete statistical evaluation, see the comprehensive training visualizations in the algorithm-specific documentation: [`full_rl/td3/README.md`](full_rl/td3/README.md) and [`full_rl/sac/README.md`](full_rl/sac/README.md).*

## Academic Documentation

This project includes comprehensive academic documentation:

- **Full Report**: Complete methodology, results, and analysis ([PDF](full_rl/report/stellenbosch_ee_report.pdf))
- **Performance Analysis**: Statistical evaluation across multiple metrics
- **Ablation Studies**: Component-wise algorithm analysis  
- **Visualization**: Trajectory plots, learning curves, and performance distributions

## Racing Trajectories

<p align="center">
  <img src="full_rl/comprehensive_evaluation/plots/trajectories_Nuerburgring_20251102_225415_TD3.png" alt="TD3 Nürburgring Trajectory" width="300"/>
  <img src="full_rl/comprehensive_evaluation/plots/trajectories_Nuerburgring_20251102_225415_SAC.png" alt="SAC Nürburgring Trajectory" width="300"/>
</p>

*Racing trajectories on Nürburgring track: TD3 (left) shows aggressive racing lines, SAC (right) demonstrates smoother, more conservative paths*

## Technical Innovations

### Advanced Features
- **Curriculum Learning**: Progressive training across track difficulties  
- **Prioritized Experience Replay**: Efficient learning from important experiences
- **LiDAR Processing**: 1080-beam sensor integration (270° FOV)
- **Real-Time Performance**: 50Hz control loop for racing applications
- **Modular Architecture**: Easy extension and algorithm comparison

### Neural Network Architecture
- **State Space**: 1,084 dimensions (LiDAR + vehicle dynamics)
- **Action Space**: 2D continuous (steering angle, speed)
- **Network Design**: Deep feedforward with batch normalization
- **Optimization**: Adam optimizer with learning rate scheduling

## Future Work

- **Multi-Agent Racing**: Head-to-head competitions
- **Sim-to-Real Transfer**: Domain adaptation techniques  
- **Advanced Algorithms**: PPO, DDPG, and other state-of-the-art methods
- **Human-AI Interaction**: Mixed human-AI racing scenarios

## Contact & Collaboration

**Author**: Ethan [Final Year Engineering Student, Stellenbosch University]

This project demonstrates:
- **Research Skills**: Literature review, methodology design, experimental validation
- **Software Engineering**: Clean code, modular architecture, comprehensive testing
- **AI/ML Expertise**: Deep reinforcement learning, neural networks, optimization
- **Robotics Integration**: ROS2, sensor fusion, real-time control systems
- **Data Analysis**: Statistical evaluation, visualization, performance metrics

---

*Ready to race into the future of autonomous systems!*

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- F1TENTH Community for the racing platform
- Stellenbosch University Engineering Faculty
- PyTorch and OpenAI Gym communities
- ROS2 development team
