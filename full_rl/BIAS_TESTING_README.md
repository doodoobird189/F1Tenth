# TD3 Bias Testing Scripts

This repository contains three specialized scripts to analyze bias and action range coverage in your TD3 F1TENTH agent.

## Scripts Overview

### 1. `test_bias.py` - Comprehensive Bias Analysis
**Most comprehensive analysis** - Tests for various types of bias and provides detailed reports.

**Features:**
- Action distribution analysis across diverse scenarios
- Left-right symmetry bias detection
- Action range coverage analysis
- Statistical bias tests
- Comprehensive visualizations
- Detailed text reports with recommendations

**Usage:**
```bash
python test_bias.py
```

**What it tests:**
- ✅ Steering bias (left/right preference)
- ✅ Speed bias (high/low preference) 
- ✅ Range utilization (how much of action space is used)
- ✅ Symmetry (does mirrored input produce mirrored output?)
- ✅ Statistical significance of biases

### 2. `quick_range_test.py` - Fast Action Range Check
**Quick and simple** - Provides immediate feedback on action ranges.

**Features:**
- Fast action range analysis
- Basic bias detection
- Simple visualizations
- Immediate results

**Usage:**
```bash
python quick_range_test.py
```

**What it shows:**
- Actual vs expected action ranges
- Basic bias indicators
- Range utilization percentages
- Quick visual overview

### 3. `actor_analysis.py` - Network-Level Analysis
**Deep network analysis** - Examines the actor network behavior directly.

**Features:**
- Direct actor network testing
- Input-output response curves
- Internal network parameter analysis
- Extreme case testing
- Symmetry analysis at network level

**Usage:**
```bash
python actor_analysis.py
```

**What it analyzes:**
- How the network responds to different input patterns
- Front/side obstacle response curves
- Network weight and bias analysis
- Extreme input handling

## Expected Action Ranges

Based on your actor model implementation:

- **Steering**: `[-1.0, 1.0]` (tanh activation scaled by max_action)
- **Speed**: `[0.1, 1.0]` (sigmoid with minimum speed constraint)

## Interpreting Results

### 🟢 Good Signs
- **Range Utilization > 80%**: Network uses most of available action space
- **Low Symmetry Bias**: Mirrored inputs produce appropriately mirrored outputs
- **Centered Distributions**: Action means close to expected centers
- **Smooth Response Curves**: Gradual action changes for gradual input changes

### 🟡 Warning Signs
- **Range Utilization 60-80%**: Moderate underutilization of action space
- **Small Steering Bias**: |mean| < 0.1 but > 0.05
- **Moderate Speed Bias**: Mean significantly off from 0.55

### 🔴 Problem Signs
- **Range Utilization < 60%**: Severe underutilization
- **Significant Steering Bias**: |mean| > 0.1
- **Extreme Speed Bias**: Mean < 0.3 or > 0.8
- **Asymmetry**: p-value < 0.05 in symmetry test

## Model Loading

All scripts will automatically try to load a trained model from:
- `td3_model_actor.pth`

If no trained model is found, they'll use a randomly initialized network to test the architecture itself.

To test with your trained model, make sure you have saved it using:
```python
agent.save("td3_model")  # This creates td3_model_actor.pth
```

Or modify the `model_path` variable in each script to point to your model location.

## Dependencies

Make sure you have installed:
```bash
pip install torch numpy matplotlib seaborn scipy pandas gymnasium
```

Plus your F1TENTH gym environment.

## Output Files

### test_bias.py
- `bias_test_results/bias_analysis_comprehensive.png` - Complete analysis plots
- `bias_test_results/bias_test_data.npz` - Raw data for further analysis

### quick_range_test.py  
- `quick_action_range_test.png` - Simple overview plots

### actor_analysis.py
- `actor_network_analysis.png` - Detailed network behavior plots

## Troubleshooting

### "No trained model found"
- Normal if you haven't trained a model yet
- Scripts will test the network architecture with random weights
- To test a trained model, ensure the path is correct

### Import errors
- Make sure all dependencies are installed
- Check that f110_gym is properly installed
- Some import warnings are normal in development environments

### Environment errors
- Ensure f110_gym is installed and maps are available
- Check that the Austin map path exists in your f1tenth_gym installation

## Quick Start

1. **For immediate results:**
   ```bash
   python quick_range_test.py
   ```

2. **For thorough analysis:**
   ```bash
   python test_bias.py
   ```

3. **For network-level insights:**
   ```bash
   python actor_analysis.py
   ```

## Understanding Your Results

The bias testing will help you identify:

1. **Training Issues**: If your agent has strong biases, you may need to:
   - Increase exploration during training
   - Balance your training data
   - Adjust reward functions
   - Modify network initialization

2. **Architecture Issues**: If the network can't reach full ranges:
   - Check activation functions
   - Verify weight initialization
   - Consider network depth/width

3. **Learning Progress**: Compare results before/after training to see if the agent learned appropriate behaviors.

Run these tests periodically during training to monitor for bias development!
