
# SAC Neural Network Architecture Summary

## Overview
This SAC (Soft Actor-Critic) implementation features an enhanced architecture optimized for F1TENTH autonomous racing with rich LiDAR processing and robust vehicle dynamics modeling.

## Input Processing

### State Vector (1083 dimensions)
- **LiDAR Data (1080 dims)**: 360° laser scan readings
- **Vehicle Dynamics (3 dims)**: 
  - vx: longitudinal velocity
  - yaw_rate: angular velocity
  - steering: current steering angle

### Multi-Channel LiDAR Enhancement
The raw LiDAR data is enhanced into 3 channels:
1. **Distance Channel**: Raw LiDAR readings [0, max_range]
2. **Angle Channel**: Positional encoding [-1, +1] for spatial awareness
3. **Gradient Channel**: Edge detection via differences for obstacle boundaries

## Actor Network Architecture

### LiDAR Convolutional Encoder
```
Input: [B, 3, 1080] (3-channel enhanced LiDAR)
├── Conv1d(3→24, kernel=8, stride=2) + ReLU
├── AdaptiveAvgPool1d(128)
├── Conv1d(24→48, kernel=4, stride=2) + ReLU  
├── AdaptiveAvgPool1d(64)
├── Conv1d(48→64, kernel=3, stride=1) + ReLU
└── AdaptiveAvgPool1d(32)
Output: [B, 2048] (64×32 flattened features)
```

### Dynamics Encoder  
```
Input: [B, 3] (vehicle dynamics)
├── LayerNorm(3)
├── Linear(3→48) + ReLU
└── Linear(48→48) + ReLU
Output: [B, 48] (enhanced dynamics features)
```

### Stochastic Policy Head
```
Input: [B, 2096] (2048 LiDAR + 48 dynamics)
├── Linear(2096→256) + ReLU + Dropout(0.1)
├── Linear(256→128) + ReLU
└── Linear(128→4) (mean + logstd for 2 actions)
Output: Gaussian policy π(a|s) with tanh squashing
```

### Action Scaling
- **Steering**: tanh(μ) × 0.8 → [-0.8, 0.8] radians
- **Speed**: 4.5 + 3.5 × tanh(μ) → [1.0, 8.0] m/s

## Critic Network Architecture

### Shared LiDAR + Dynamics Encoder
Same as Actor for consistency and feature sharing.

### Twin Q-Networks (Q1, Q2)
```
Input: [B, 2098] (2048 LiDAR + 48 dynamics + 2 actions)
├── Linear(2098→256) + ReLU + Dropout(0.1)
├── Linear(256→128) + ReLU  
└── Linear(128→1)
Output: Q-value estimates
```

## Key Architecture Innovations

### 1. Multi-Channel LiDAR Processing
- **Distance**: Raw sensor readings for obstacle detection
- **Angle**: Spatial positioning for track geometry understanding
- **Gradient**: Edge detection for precise wall/barrier identification

### 2. Progressive Spatial Preservation
- Moderate pooling (128→64→32) vs aggressive (64→32→16)
- Preserves fine-grained track details crucial for racing
- 4x more spatial features (2048 vs 512) for complex geometry

### 3. Enhanced Dynamics Integration
- LayerNorm for training stability
- Larger capacity (48 vs 32 dims) for vehicle modeling
- Better fusion with spatial features

### 4. Robust Training Features
- Dropout regularization for generalization
- Twin critics for reduced Q-value overestimation
- Stochastic policy with entropy regularization

## Performance Characteristics

### Model Complexity
- **Actor**: ~X million parameters
- **Critic**: ~Y million parameters  
- **Total**: ~Z million parameters
- **Memory**: ~W MB (float32)

### Computational Efficiency
- Optimized conv operations with adaptive pooling
- Efficient feature fusion minimizing redundant computations
- GPU-friendly architecture for fast training/inference

## Usage in F1TENTH Racing

This architecture is specifically designed for:
- **High-speed racing**: Rapid inference for real-time control
- **Complex tracks**: Rich spatial understanding for tight corners
- **Robust control**: Enhanced dynamics modeling for stability
- **Adaptive behavior**: Stochastic policy for exploration/exploitation

The enhanced spatial processing enables precise navigation through tight racing circuits while the robust dynamics modeling ensures stable high-speed control.
