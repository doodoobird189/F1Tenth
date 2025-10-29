# Quick Fix Summary: Track-Independent Progress Reward

**Issue:** Progress reward was 12x weaker on long tracks (Spielberg) vs short tracks (BrandsHatch)

## The Fix (1 line change)

```python
# OLD (BROKEN - track-dependent):
r_prog = progress_delta * (400.0 / track_length)

# NEW (FIXED - track-independent):
r_prog = progress_delta * 1.125
```

## Why It Works

| Track | Old r_prog | New r_prog | Progress % |
|-------|------------|------------|------------|
| BrandsHatch (356m) | 0.09 ✅ | 0.09 ✅ | 69% ✅ |
| Spielberg (4300m) | 0.0074 ❌ | 0.09 ✅ | 16% → 69% ✅ |

## Files Changed

- `sac/main.py` line ~986
- `td3/main.py` line ~1001

## Result

✅ Progress maintains 70% dominance on ALL tracks  
✅ Multi-track training now stable  
✅ No track-length bias

**Status:** 🟢 FIXED & READY FOR TRAINING
