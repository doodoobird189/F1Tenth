# Learning Curve Smoothing Update Summary

## Changes Made:

### ✅ TD3 Learning Curve (`td3/learning_curve.py`):
- **Updated**: Smoothing window from 20 → 50 episodes
- **Changed**: 
  - `window = 20` → `window = 50`
  - Plot label: `"Smoothed Reward (window=20)"` → `"Smoothed Reward (window=50)"`
  - Title: `"TD3 Learning Curve (Smoothed, Shaded Half Std, window=20)"` → `"TD3 Learning Curve (Smoothed, Shaded Half Std, window=50)"`

### ✅ SAC Learning Curve (`sac/learning_curve.py`):
- **Updated**: Smoothing window from 20 → 50 episodes
- **Changed**: 
  - `window = 20` → `window = 50`
  - Plot label: `"Smoothed Reward (window=20)"` → `"Smoothed Reward (window=50)"`
  - Title: `"SAC Learning Curve (Smoothed, Shaded Half Std, window=20)"` → `"SAC Learning Curve (Smoothed, Shaded Half Std, window=50)"`

## Impact:
- **Smoother Curves**: Learning curves will now average over 50 episodes instead of 20
- **Better Trend Visibility**: Reduces noise and provides clearer long-term trends
- **Consistent Monitoring**: Both TD3 and SAC now use identical smoothing parameters
- **Statistical Confidence**: Standard deviation bands calculated over larger window for better accuracy

## Technical Details:
- **Convolution**: `np.convolve(rewards, np.ones(window)/window, mode='valid')`
- **Std Calculation**: Rolling standard deviation over 50-episode windows
- **Plot Start**: Smoothed curves begin after episode 50 (when window is full)
- **Labels Updated**: Plot legends and titles reflect new window size
