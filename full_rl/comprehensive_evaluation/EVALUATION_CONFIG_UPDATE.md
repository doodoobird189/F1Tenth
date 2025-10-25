# Comprehensive Evaluation Configuration Updates

## Date: October 25, 2025

### Changes Made

#### 1. **MAX_SPEED Updated to 6.0 m/s**
   - **File**: `config_eval.py` (line 30)
   - **Change**: `MAX_SPEED = 8.0` → `MAX_SPEED = 6.0`
   - **Reason**: Match training configuration after physics analysis showed 8 m/s is impossible (requires 6.5m turn radius > track hairpins)
   - **Impact**: All evaluation episodes will now clip actions to 6.0 m/s max speed

#### 2. **Maps Updated to Match Training Curriculum**
   - **File**: `config_eval.py` (lines 18-25)
   - **Changes**:
     - Phase 1 maps: `["Austin"]` → `["BrandsHatch"]`
     - Phase 2 maps: `["Austin", "Nuerburgring", "Silverstone", "Catalunya"]` → `["BrandsHatch", "Oschersleben", "Nuerburgring"]`
     - ALL_TEST_MAPS: `["Austin", "Nuerburgring", "Silverstone", "Catalunya"]` → `["BrandsHatch", "Oschersleben", "Nuerburgring"]`
   - **Reason**: Align evaluation maps with actual training curriculum from `td3/config.py` and `sac/config.py`
   - **Impact**: Evaluation will now test on the same maps used during training

#### 3. **Path Deviation Now Measured Against Raceline**
   - **Files Modified**:
     - `utils_eval.py`: Added `load_raceline()` function (lines 44-52)
     - `utils_eval.py`: Updated `compute_path_deviation()` to use raceline instead of centerline (line 128)
     - `test1_performance.py`: All 4 evaluation functions updated (TD3, SAC, FTG, PP)
   
   - **Changes in `utils_eval.py`**:
     ```python
     # NEW FUNCTION
     def load_raceline(map_name: str) -> pd.DataFrame:
         """Load raceline CSV for the specified map"""
         raceline_path = f'../f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_raceline.csv'
         return pd.read_csv(
             raceline_path,
             skiprows=3,  # Skip header comments
             sep=';',
             names=['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2']
         )
     
     # UPDATED FUNCTION
     def compute_path_deviation(trajectory: np.ndarray, raceline: pd.DataFrame):
         # Now computes deviation from raceline (optimal racing line)
         # instead of centerline
     ```
   
   - **Changes in `test1_performance.py`**:
     - All evaluation functions now load BOTH centerline and raceline:
       ```python
       centerline = load_centerline(map_name)  # For starting position
       raceline = load_raceline(map_name)      # For path deviation metric
       ```
     - Path deviation computed against raceline:
       ```python
       mean_dev, std_dev, _ = compute_path_deviation(trajectory, raceline)
       ```
   
   - **Reason**: 
     - Centerline is geometric center of track (not optimal)
     - Raceline is the optimal racing line (minimum curvature path)
     - Path deviation should measure how well agent follows optimal line, not just stays centered
   
   - **Impact**: 
     - More accurate racing performance metric
     - Rewards agents that take racing lines through corners
     - Better reflection of actual racing skill vs just staying centered

#### 4. **Raceline File Format**
   - **Location**: `f1tenth_gym/gym/f110_gym/envs/maps/{map_name}/{map_name}_raceline.csv`
   - **Format**: Semicolon-separated (`;`)
   - **Columns**: `s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2`
   - **Header**: 3 comment lines (skipped during load)
   - **Available for**: BrandsHatch, Oschersleben, Nuerburgring (all evaluation maps)

---

## Summary of Impacts

### Before Changes:
- ✗ Evaluated at 8 m/s (physics impossible)
- ✗ Evaluated on maps not used in training (Austin, Silverstone, Catalunya)
- ✗ Path deviation measured against centerline (not optimal racing line)

### After Changes:
- ✅ Evaluates at 6 m/s (physics-safe speed matching training)
- ✅ Evaluates on actual training maps (BrandsHatch, Oschersleben, Nuerburgring)
- ✅ Path deviation measured against raceline (optimal racing line)

---

## Next Steps

1. **Update Model Checkpoints** in `config_eval.py`:
   ```python
   TD3_MODEL_PATH = "../td3/data/models/checkpoint_ep_XXXX.pth"
   SAC_MODEL_PATH = "../sac/data/models/checkpoint_ep_YYYY.pth"
   ```

2. **Train New Models** at 6 m/s with updated configuration

3. **Run Evaluation**:
   ```bash
   cd comprehensive_evaluation
   python run_all_tests.py --episodes 20
   ```

4. **Collect Results** from:
   - `results/*.json` - Raw data
   - `plots/*.png` - Figures for report
   - `tables/*.csv` and `tables/*.tex` - Statistical tables

---

## Files Modified

1. `comprehensive_evaluation/config_eval.py`
2. `comprehensive_evaluation/utils_eval.py`
3. `comprehensive_evaluation/test1_performance.py`

No changes needed for:
- `test2_robustness.py` (doesn't compute path deviation)
- `test3_visualization.py` (uses centerline only for visual reference, which is appropriate)

---

## Verification

All changes tested for syntax errors - no issues found.
Import warnings are expected (packages not in VS Code environment, but available at runtime).
