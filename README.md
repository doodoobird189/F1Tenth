# F1TENTH Autonomous Racing with Deep Reinforcement Learning

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)](https://python.org)
[![ROS2](https://img.shields.io/badge/ROS2-Humble-blue.svg)](https://docs.ros.org/en/humble/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-orange.svg)](https://pytorch.org)

> [!WARNING]
> **Status: being rewritten. The results below are not reliable.**
>
> A review of this code found problems that undermine the headline results:
>
> - **The TD3 column can't be verified.** The committed evaluation config loads SAC checkpoint 1000 and labels it "TD3" (`full_rl/comprehensive_evaluation/config_eval.py`). The result tables were committed in that same change, so the repository can't show which model produced the TD3 numbers.
> - **Each number is one run.** The simulator is deterministic and every evaluation lap starts from the same pose, so the repeated episodes are identical copies (hence `± 0.00` in the tables). Each algorithm was trained with one seed. Differences of 1–2% are not statistically established.
> - **Agents were evaluated on the tracks they were trained on,** and checkpoints were selected on those same tracks. The results say nothing about generalisation.
> - **The setup isn't like-for-like.** TD3 and SAC were trained with different reward functions and hyperparameters. The reward pays distance moved in any direction, not progress along the track.
> - **The ROS2 code does not run as committed.** No model weights are in the repository, the packaged nodes expect an outdated observation, and the SAC driver publishes empty drive commands. There is no emergency stop.
>
> The original code and results are archived at the git tag [`v1-thesis`](../../tree/v1-thesis). A rewrite with a corrected environment, Stable-Baselines3 agents and a held-out-track evaluation over multiple seeds is in progress; see [`docs/decisions/`](docs/decisions/) and [`docs/development.md`](docs/development.md).

## Project Overview

> **Complete Academic Documentation**: This project includes a comprehensive 106-page academic report with detailed theoretical analysis, experimental methodology, and statistical evaluation. **[Access the full report here: `full_rl/report/stellenbosch_ee_report.pdf`](full_rl/report/stellenbosch_ee_report.pdf)**

This repository contains a comprehensive implementation of autonomous racing algorithms for the F1TENTH platform, developed as a final year engineering project at Stellenbosch University. The project compares state-of-the-art Deep Reinforcement Learning (DRL) algorithms against classical control methods for high-speed autonomous racing.

### Key Features

- **Deep RL Algorithms**: TD3 and SAC implementations with advanced neural architectures
- **Classical Baselines**: Pure Pursuit and Follow-the-Gap controllers for comparison
- **ROS2 Integration**: Driver nodes targeting physical F1TENTH deployment (results so far are from simulation)
- **Comprehensive Evaluation**: Performance analysis across multiple race tracks
- **Academic Quality**: Detailed methodology and results documentation
- **Complete Training Analysis**: Extensive TensorBoard metrics and statistical analysis

## Performance Highlights

- **Fastest lap on every track** went to a deep RL agent: SAC on Brands Hatch, TD3 on Spielberg and Nürburgring
- **1–6% faster laps** than the classical baselines (0.9–2.1% vs Pure Pursuit, 4.4–5.6% vs Follow-the-Gap)
- **100% lap completion with zero collisions** for every controller on all three tracks
- **SAC** converged faster and more smoothly in training; **TD3** set the faster laps on two of three tracks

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

> **Unverified:** see the status note at the top. These figures are single deterministic laps on training tracks, and the TD3 column may come from a SAC checkpoint.

### Lap time comparison (report Table 4.1)

One deterministic evaluation lap per controller and track, in simulation. Fastest lap per track in bold.

| Track | TD3 | SAC | Pure Pursuit | Follow-the-Gap |
|---|---:|---:|---:|---:|
| Brands Hatch (356 m) | 47.93 s | **47.84 s** | 48.39 s | 49.93 s |
| Spielberg (345 m) | **46.12 s** | 46.32 s | 46.52 s | 48.48 s |
| Nürburgring (446 m) | **59.98 s** | 60.44 s | 61.25 s | 63.36 s |

| | TD3 | SAC | Pure Pursuit | Follow-the-Gap |
|---|---:|---:|---:|---:|
| Average speed | 7.64 m/s | 7.63–7.65 m/s | 7.48–7.57 m/s | 7.14–7.24 m/s |
| Lap completion | 100% | 100% | 100% | 100% |

Raw output: [`full_rl/comprehensive_evaluation/tables/`](full_rl/comprehensive_evaluation/tables/).

### Key Findings
- The deep RL agents set the fastest lap on every track, 1–6% quicker than the classical baselines
- The margin over a well-tuned Pure Pursuit is small (0.9–2.1%); over Follow-the-Gap it is 4.4–5.6%
- RL agents take more aggressive racing lines with later apexes and higher cornering speeds
- RL agents oscillate on straights, where the classical controllers are smoother; an action-rate penalty or smoothing filter is a likely fix

## ROS2 Integration

> **Not working as committed:** see the status note at the top. The commands below describe what was intended. They have not been run end to end, and no model weights are included.

Intended ROS2 nodes:

```bash
# Launch TD3 driver for physical F1TENTH
ros2 launch f1tenth_td3 td3_driver.launch.py model_path:=models/best_td3.pth

# Launch complete system with visualization  
ros2 launch f1tenth_td3 complete_system.launch.py
```

### Supported Platforms
- **Simulation**: F1TENTH Gym environment
- **Gazebo**: 3D physics simulation
- **Physical Car**: F1TENTH vehicle deployment (targeted; not yet tested on hardware)

## Training Performance Overview

All training plots below are exported directly from TensorBoard logs (`full_rl/td3/data/plots/tensorboard_exports/` and `full_rl/sac/data/plots/tensorboard_exports/`) and reflect real training runs, not illustrative examples.

### TD3 Training Summary

<p align="center">
  <img src="full_rl/td3/data/plots/tensorboard_exports/training_summary.png" alt="TD3 Training Summary" width="700"/>
</p>

TD3's twin critics converge to a stable Q-value estimate (final Q1/Q2 mean ≈ 67.4, up from a near-zero start), while the TD error drops from an early peak of ~0.99 down to a final 10-checkpoint mean of ~0.18. Average episode reward rises from a minimum of ~6 to a final 10-checkpoint mean of ~2,465, with episode length growing from 45 steps to the full 4,000-step cap as the policy learns to avoid crashes. Critic gradient norms shrink from a max of ~233 to ~11 by the end of training, indicating a stabilizing value function.

### SAC Training Summary

<p align="center">
  <img src="full_rl/sac/data/plots/tensorboard_exports/training_summary.png" alt="SAC Training Summary" width="700"/>
</p>

SAC shows a similar convergence pattern: Q1/Q2 mean values settle around 68.1 and the TD error falls from a peak of ~0.84 to a final 10-checkpoint mean of ~0.18. Reward mean per step improves from as low as 0.15 to a final 10-checkpoint mean of ~0.72, and critic gradient norms fall from a max of ~354 to ~19. Speed policy std shrinks from ~0.94 on average to a final value of ~0.38, showing the stochastic policy becoming more confident as training progresses.

*For the complete set of per-metric plots (critic losses, gradient norms, policy statistics, curriculum progression, etc.), see [`full_rl/td3/README.md`](full_rl/td3/README.md) and [`full_rl/sac/README.md`](full_rl/sac/README.md).*

## Academic Documentation

This project includes comprehensive academic documentation:

- **Full Report**: Complete methodology, results, and analysis ([PDF](full_rl/report/stellenbosch_ee_report.pdf))
- **Performance Analysis**: Statistical evaluation across multiple metrics
- **Ablation Studies**: Component-wise algorithm analysis  
- **Visualization**: TensorBoard training curves and statistical summaries

## Technical Innovations

### Advanced Features
- **Curriculum Learning**: Progressive training across track difficulties  
- **Prioritized Experience Replay**: Efficient learning from important experiences
- **LiDAR Processing**: 1080-beam sensor (270° FOV), downsampled to 720 beams
- **Real-Time Performance**: 100 Hz control (0.01 s timestep) in simulation
- **Modular Architecture**: Easy extension and algorithm comparison

### Neural Network Architecture
- **State Space**: 728 dimensions (720 LiDAR beams + vehicle dynamics + previous actions)
- **Action Space**: 2D continuous (steering angle, speed)
- **Network Design**: Conv1D LiDAR encoder (512 features) + MLP for dynamics, fused with layer-normalised fully connected heads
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
