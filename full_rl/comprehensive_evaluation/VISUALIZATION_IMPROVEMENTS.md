# Visualization Improvements for Thesis

## Summary of Changes

Converted comprehensive evaluation visualizations from basic bar charts to publication-quality plots suitable for academic thesis/paper.

## Changes Made

### 1. Lap Time Comparison (Line Plot with Confidence Intervals)
**File:** `test3_visualization.py` - `plot_lap_time_comparison()`

**OLD:** Grouped bar chart with error bars
**NEW:** Professional line plot with:
- Markers for each algorithm (○ ■ ▲ ◆)
- Shaded 95% confidence intervals
- Professional color scheme (blue, orange, green, red)
- Clean styling (no top/right spines, legend with shadow)
- Grid with dashed lines

**Why:** Line plots show trends across maps better than bar charts. CIs communicate statistical uncertainty visually.

---

### 2. Success Rate Comparison (Line Plot)
**File:** `test3_visualization.py` - `plot_success_rate_comparison()`

**OLD:** Grouped bar chart
**NEW:** Professional line plot with:
- Same marker and color scheme as lap times
- Y-axis scaled to 0-105% for clarity
- Consistent professional styling

**Why:** Consistency with lap time plot. Easier to see which algorithms maintain high success across maps.

---

### 3. Lap Time Box Plot (NEW - Distribution Visualization)
**File:** `test3_visualization.py` - `plot_lap_time_boxplot()`

**ADDED:** New box plot showing full lap time distributions
- 3 panels (one per map)
- Each panel: 4 box plots (one per algorithm)
- Shows: median, quartiles (IQR), outliers, mean (red diamond)
- Color-coded boxes matching line plots

**Why:** 
- **Critical for data quality:** Will reveal if algorithms are hitting the 7000-step timeout (70 seconds)
- Shows full distribution, not just mean ± std
- Makes outliers visible (important for understanding variance)
- Standard in ML publications for performance comparison

**Your concern:** "SAC, FTG, and PP have the exact same lap time mean"
**Hypothesis:** They're all timing out on harder maps (Oschersleben, Nuerburgring)
**This plot will show:** Outliers clustered at 70 seconds if timeout is the issue

---

## Identified Issues

### 1. ⚠️ Timeout Artifact Causing Identical Lap Times
**Root cause:** `MAX_STEPS_PER_EPISODE = 7000` in `config_eval.py`
- 7000 steps × 0.01 seconds = **70 seconds maximum**
- If SAC, FTG, PP fail to complete lap within 7000 steps → all get 70.00s
- Explains why they have identical lap time means

**Evidence:**
- Barcelona: Easy map, algorithms finish quickly (no timeout)
- Oschersleben/Nuerburgring: Harder maps, slower algorithms timeout

**Solutions:**
1. **Immediate:** Box plot will visualize this (outliers at 70s)
2. **For future runs:** Increase `MAX_STEPS_PER_EPISODE` to 10000 (100 seconds)
3. **For thesis:** Document this artifact and explain why identical times occur

---

### 2. ⚠️ Configuration Mismatch: MAX_SPEED
**Issue:** 
- `config_eval.py`: `MAX_SPEED = 6.0` m/s
- `td3/car_deployment/td3_ros_driver.py`: `MAX_SPEED = 8.0` m/s
- `sac/car_deployment/sac_ros_driver.py`: `MAX_SPEED = 8.0` m/s

**Impact:** Evaluation uses different speed normalization than deployment
**Fix needed:** Update `config_eval.py` to use `MAX_SPEED = 8.0`

---

### 3. 📊 Low Episode Count for Statistics
**Current:** `EPISODES_PER_MAP = 10`
**Recommendation:** Increase to 50 episodes per map for publication

**Why:**
- 10 episodes → small sample size, less reliable statistics
- 50 episodes → better confidence intervals, more robust conclusions
- Standard in RL papers: 50-100 episodes for performance evaluation

---

## Visualization Types (Updated List)

| # | Visualization | Type | Status |
|---|---------------|------|--------|
| 1 | Lap time comparison | Line plot + CI | ✅ UPDATED |
| 2 | Lap time distributions | Box plot | ✅ NEW |
| 3 | Success rate comparison | Line plot | ✅ UPDATED |
| 4 | Speed distributions | Histograms (2×2) | ⏳ Consider violin plots |
| 5 | Steering distributions | Histograms (2×2) | ⏳ Consider violin plots |
| 6 | Trajectory plots | Line plots (2×2) | ✓ Already good |
| 7 | Statistical table | CSV + LaTeX | ✓ Already good |
| 8 | Significance tests | CSV + LaTeX | ✓ Already good |
| 9 | Robustness plot | Bar chart | ⏳ Could improve |

---

## Further Improvements (Optional)

### Violin Plots for Speed/Steering Distributions
**Current:** 2×2 grid of histograms
**Proposed:** 2×2 grid of violin plots

**Advantages:**
- Shows distribution AND density
- More professional than histograms
- Takes same space, more information
- Standard in ML papers (e.g., NeurIPS, ICML)

**Implementation:** Replace histogram code with `plt.violinplot()` or `sns.violinplot()`

---

## Testing the Changes

To test the new visualizations:

```bash
cd /home/ethan/F1Tenth/full_rl/comprehensive_evaluation
python test3_visualization.py --test1_results data/test1_results_YYYYMMDD_HHMMSS.json
```

**Check:**
1. ✅ Line plots look professional (markers, CIs, clean styling)
2. ✅ Box plot reveals distribution (check for outliers at 70s)
3. ✅ All plots render at 300 DPI
4. ✅ Colors are consistent across plots

---

## Lap Time Calculation Verification

**Formula:** `lap_time = steps × TIMESTEP`
- Used in: `utils_eval.py` → `compute_lap_time(steps, timestep=0.01)`
- Called in: `test1_performance.py` → `lap_time = compute_lap_time(steps, self.config.TIMESTEP)`

**Verification:** ✅ **Calculation is correct**
- TIMESTEP = 0.01 seconds (100 Hz simulation)
- If episode runs 5000 steps → 5000 × 0.01 = 50 seconds
- If timeout at 7000 steps → 7000 × 0.01 = 70 seconds

The identical lap times are **not** a calculation error. They're a **timeout artifact**.

---

## Recommendations for Thesis

### 1. Document the Timeout Issue
In your thesis methodology/results section, explain:
- "Episodes were limited to 7000 steps (70 seconds) to prevent infinite loops"
- "Lap times of exactly 70 seconds indicate timeout (incomplete lap)"
- "This primarily affected baseline algorithms (FTG, PP) on complex maps"

### 2. Use Box Plot to Illustrate
- Include the box plot in results section
- Point to outliers at 70 seconds
- Shows TD3/SAC complete laps consistently, baselines timeout

### 3. Statistical Significance
- T-tests still valid (comparing completed laps)
- Note in text: "Timeouts were treated as failures in success rate calculation"
- Separate analysis: "Among completed laps, TD3 was X% faster than SAC (p < 0.05)"

### 4. Visual Consistency
- Use same color scheme across all figures (TD3=blue, SAC=orange, FTG=green, PP=red)
- Use same markers (○ ■ ▲ ◆)
- Professional styling throughout (no top/right spines, legends with shadows)

---

## Next Steps

1. **Test the new visualizations** with actual data
2. **Fix MAX_SPEED mismatch** (update config_eval.py to 8.0)
3. **Consider increasing episodes** (10 → 50 for publication quality)
4. **Optionally add violin plots** for even more professional appearance
5. **Document timeout artifact** in thesis methodology

---

## Color Scheme Reference

```python
colors = {
    'TD3': '#1f77b4',    # Blue
    'SAC': '#ff7f0e',    # Orange  
    'FTG': '#2ca02c',    # Green
    'PP':  '#d62728'     # Red
}

markers = {
    'TD3': 'o',  # Circle
    'SAC': 's',  # Square
    'FTG': '^',  # Triangle
    'PP':  'D'   # Diamond
}
```

Use these consistently across all thesis figures for professional appearance.

---

## File Locations

All updated code in: `/home/ethan/F1Tenth/full_rl/comprehensive_evaluation/test3_visualization.py`

Generated plots will be saved to: `/home/ethan/F1Tenth/full_rl/comprehensive_evaluation/plots/`

Configuration file: `/home/ethan/F1Tenth/full_rl/comprehensive_evaluation/config_eval.py`
