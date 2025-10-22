# Comprehensive F1TENTH Evaluation Suite

This directory contains a comprehensive testing framework for evaluating TD3, SAC, Follow-the-Gap, and Pure Pursuit algorithms on F1TENTH racing tasks.

## 🎯 Overview

This evaluation suite implements the following tests from your final-year engineering report requirements:

### Test 1: Quantitative Performance Metrics
- **Lap completion and track performance**: Success rates, lap times, collision counts
- **Velocity and steering behavior**: Speed/steering distributions, smoothness metrics
- **Path following accuracy**: Deviation from centerline

### Test 2: Robustness and Generalization Tests
- **Sensor noise robustness**: Testing with varying LiDAR noise levels
- **Actuator noise robustness**: Testing with steering and speed noise
- **Starting position variation**: Random starting positions on track

### Test 3: Comprehensive Visualization and Analysis
- Trajectory comparisons
- Statistical significance tests (t-tests)
- Performance comparison tables (CSV and LaTeX)
- Distribution plots for speed and steering
- Robustness plots

---

## 📁 Directory Structure

```
comprehensive_evaluation/
├── config_eval.py              # Main configuration (EDIT MODEL PATHS HERE)
├── utils_eval.py               # Utility functions
├── test1_performance.py        # Test 1: Performance metrics
├── test2_robustness.py         # Test 2: Robustness tests
├── test3_visualization.py      # Test 3: Visualization and analysis
├── run_all_tests.py            # Master script to run everything
├── README.md                   # This file
├── results/                    # JSON results (auto-created)
├── plots/                      # Generated plots (auto-created)
├── tables/                     # CSV and LaTeX tables (auto-created)
└── logs/                       # Execution logs (auto-created)
```

---

## 🚀 Quick Start

### 1. Edit Configuration

Open `config_eval.py` and update the model paths:

```python
# Edit these paths to use your checkpoints
TD3_MODEL_PATH = "../td3/data/models/checkpoint_ep_1150.pth"
SAC_MODEL_PATH = "../sac/data/models/checkpoint_ep_600.pth"
```

You can also adjust:
- `EPISODES_PER_MAP`: Number of episodes per map (default: 10)
- Noise levels for robustness tests
- Output directory paths

### 2. Run All Tests

```bash
# Run all tests
python run_all_tests.py

# Run specific test only
python run_all_tests.py --test 1     # Performance metrics only
python run_all_tests.py --test 2     # Robustness tests only
python run_all_tests.py --test 3     # Visualization only

# Override episodes per map
python run_all_tests.py --episodes 20
```

### 3. Run Individual Tests

You can also run tests individually:

```bash
# Test 1: Performance metrics
python test1_performance.py

# Test 2: Robustness
python test2_robustness.py

# Test 3: Visualization (requires Test 1 results file)
python test3_visualization.py results/test1_performance_YYYYMMDD_HHMMSS.json
```

---

## 📊 Output Files

### Results (JSON)
- `results/test1_performance_<timestamp>.json`: Raw performance data
- `results/test2a_lidar_noise_<timestamp>.json`: LiDAR noise test results
- `results/test2b_actuator_noise_<timestamp>.json`: Actuator noise test results
- `results/test2c_start_variation_<timestamp>.json`: Starting position results

### Plots (PNG)
- `plots/lap_time_comparison_<timestamp>.png`: Lap time bar chart
- `plots/success_rate_comparison_<timestamp>.png`: Success rate bar chart
- `plots/speed_dist_<map>_<timestamp>.png`: Speed distributions per map
- `plots/steering_dist_<map>_<timestamp>.png`: Steering distributions per map
- `plots/trajectories_<map>_<timestamp>.png`: Trajectory overlays per map
- `plots/robustness_lidar_<timestamp>.png`: Robustness to noise plot

### Tables (CSV + LaTeX)
- `tables/test1_summary_<timestamp>.csv`: Summary statistics table
- `tables/statistical_comparison_<timestamp>.csv`: Detailed comparison table
- `tables/significance_tests_<timestamp>.csv`: Statistical significance tests

---

## 🔧 Configuration Options

### Maps Tested
By default, tests run on Phase 1 and Phase 2 curriculum maps:
- **Phase 1**: Austin
- **Phase 2**: Austin, Nuerburgring, Silverstone, Catalunya

Edit `ALL_TEST_MAPS` in `config_eval.py` to change.

### Episodes Per Map
Default: 10 episodes per map per algorithm (40 total per map)

Increase for better statistical significance:
```python
EPISODES_PER_MAP = 20  # In config_eval.py
```

### Noise Levels
LiDAR noise (percentage of range):
```python
LIDAR_NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05]  # 0%, 1%, 2%, 5%
```

Actuator noise (standard deviation):
```python
STEERING_NOISE_LEVELS = [0.0, 0.02, 0.05, 0.1]
SPEED_NOISE_LEVELS = [0.0, 0.1, 0.2, 0.5]
```

---

## 📈 Metrics Collected

### Performance Metrics
- ✅ Lap time (seconds)
- ✅ Success rate (% completion without collision)
- ✅ Number of collisions
- ✅ Average speed (m/s)
- ✅ Speed standard deviation
- ✅ Average steering angle magnitude (rad)
- ✅ Steering standard deviation
- ✅ Path deviation from centerline (m)

### Robustness Metrics
- ✅ Success rate under noise
- ✅ Collision rate under noise
- ✅ Lap time degradation under noise

---

## 🎓 Report Integration

### Tables for Report
All tables are automatically generated in both **CSV** and **LaTeX** formats:
- Copy LaTeX files directly into your report
- Or import CSV into Excel/Google Sheets for formatting

### Figures for Report
All plots are saved as **high-resolution PNG** (300 DPI):
- Ready to insert into LaTeX, Word, or PowerPoint
- Professional formatting with clear labels and legends

### Statistical Tests
T-tests are automatically performed:
- TD3 vs SAC, FTG, PP
- Results include t-statistic and p-value
- Significance level α = 0.05

---

## 🔄 Repeating Tests with New Models

To test new checkpoint files:

1. Edit `config_eval.py`:
```python
TD3_MODEL_PATH = "../td3/data/models/checkpoint_ep_XXXX.pth"
SAC_MODEL_PATH = "../sac/data/models/checkpoint_ep_YYYY.pth"
```

2. Run tests again:
```bash
python run_all_tests.py
```

3. Results are timestamped - no overwriting!

---

## ⚙️ Dependencies

Ensure you have these installed (should already be in your environment):
- `numpy`
- `torch`
- `pandas`
- `matplotlib`
- `seaborn`
- `scipy`
- `gymnasium`
- `f110_gym`

---

## 🐛 Troubleshooting

### Import Errors
Make sure you're in the `comprehensive_evaluation` directory:
```bash
cd /home/ethan/F1Tenth/full_rl/comprehensive_evaluation
```

### Model Loading Errors
Check that your checkpoint paths are correct and the files exist:
```bash
ls -lh ../td3/data/models/
ls -lh ../sac/data/models/
```

### Out of Memory
Reduce `EPISODES_PER_MAP` or run tests individually:
```python
EPISODES_PER_MAP = 5  # Reduce from 10
```

---

## 📝 Citation for Report

You can cite this evaluation framework in your report:

> "We developed a comprehensive evaluation suite testing TD3 and SAC against classical baselines 
> (Follow-the-Gap and Pure Pursuit) across multiple tracks with varying noise conditions. 
> Statistical significance was assessed using independent t-tests (α = 0.05)."

---

## ✨ Example Output

After running all tests, you'll see:

```
================================================================================
🎉 ALL TESTS COMPLETE!
================================================================================

Total execution time: 0:45:32

Results saved to:
  - Results: ./results
  - Plots: ./plots
  - Tables: ./tables

================================================================================
```

Check the directories for:
- 📊 10+ publication-ready plots
- 📋 3+ statistical tables (CSV + LaTeX)
- 📁 Complete JSON data for custom analysis

---

## 🎯 Report Sections

Use these outputs for your report sections:

1. **Results Section**
   - Use `lap_time_comparison.png` and `success_rate_comparison.png`
   - Reference `statistical_comparison.csv` table

2. **Robustness Analysis**
   - Use `robustness_lidar.png`
   - Reference noise test JSON files

3. **Discussion**
   - Use trajectory plots to show qualitative differences
   - Reference `significance_tests.csv` for statistical claims

4. **Appendix**
   - Include all distribution plots
   - Include raw data tables

---

## 📧 Support

If you encounter issues:
1. Check configuration paths in `config_eval.py`
2. Verify all dependencies are installed
3. Run individual tests to isolate problems
4. Check console output for error messages

---

**Good luck with your final-year report! 🎓🏁**
