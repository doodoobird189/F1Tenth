# 📋 Pre-Flight Checklist

Before running the comprehensive evaluation, make sure you complete these steps:

## ✅ Setup Checklist

### 1. Model Paths Configuration
- [ ] Open `config_eval.py`
- [ ] Update `TD3_MODEL_PATH` to your latest TD3 checkpoint
- [ ] Update `SAC_MODEL_PATH` to your latest SAC checkpoint
- [ ] Verify the paths exist:
  ```bash
  ls -lh ../td3/data/models/checkpoint_ep_*.pth
  ls -lh ../sac/data/models/checkpoint_ep_*.pth
  ```

### 2. Environment Check
- [ ] You're in the `comprehensive_evaluation` directory
  ```bash
  pwd  # Should show: .../full_rl/comprehensive_evaluation
  ```
- [ ] Python environment is activated (if using venv)
- [ ] Dependencies are installed (torch, numpy, pandas, matplotlib, scipy)

### 3. Map Files Available
- [ ] Phase 1 map (Austin) exists
- [ ] Phase 2 maps (Nuerburgring, Silverstone, Catalunya) exist
- [ ] Check: `ls -lh ../f1tenth_gym/gym/f110_gym/envs/maps/`

### 4. Test Configuration (Optional)
- [ ] Reviewed `EPISODES_PER_MAP` in `config_eval.py` (default: 10)
- [ ] Reviewed `ALL_TEST_MAPS` (default: Austin, Nuerburgring, Silverstone, Catalunya)
- [ ] Reviewed noise levels for robustness tests

---

## 🚀 Running Tests

### Quick Test (Recommended First)
```bash
python3 demo.py
```
This runs a 2-episode test to verify everything works.

### Full Evaluation
```bash
python3 run_all_tests.py
```
This runs the complete evaluation suite.

---

## 📊 After Running

### Check Output Directories
- [ ] `results/` - Contains JSON files with raw data
- [ ] `plots/` - Contains PNG figures for your report
- [ ] `tables/` - Contains CSV and LaTeX tables

### Verify Results
- [ ] Open a plot: `eog plots/lap_time_comparison_*.png`
- [ ] Check table: `cat tables/statistical_comparison_*.csv`
- [ ] Review JSON: `python3 -m json.tool results/test1_performance_*.json | less`

---

## 🔄 Testing Different Models

To test different checkpoints:

1. [ ] Edit `config_eval.py` with new model paths
2. [ ] Run tests again: `python3 run_all_tests.py`
3. [ ] Compare results (files are timestamped)

---

## ⚠️ Common Issues

### Issue: "Import Error: td3.td3"
**Fix**: Make sure you're in the comprehensive_evaluation directory

### Issue: "Model checkpoint not found"
**Fix**: Check your paths in `config_eval.py` match actual file locations

### Issue: "CUDA out of memory"
**Fix**: Reduce `EPISODES_PER_MAP` in `config_eval.py`

### Issue: "Map not found"
**Fix**: Verify map files exist in `../f1tenth_gym/gym/f110_gym/envs/maps/`

---

## 📝 Notes

- **Runtime**: Full evaluation takes ~30-60 minutes
- **Storage**: Results take ~10-50 MB depending on episodes
- **Parallelization**: Tests run sequentially (one at a time)
- **Repeatability**: Results are deterministic if you set random seeds

---

## ✨ You're Ready!

Once all checkboxes are complete, you're ready to run:

```bash
python3 run_all_tests.py
```

Good luck! 🎓🏁
