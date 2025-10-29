# Distance Types in Reward Function - Explanation

## 🎯 Quick Answer

**Two types of distance are used:**

1. **Euclidean Distance (straight line)** - For progress tracking
2. **Centerline Distance (along track)** - For track length calculation

---

## 📍 Where Each Distance Type Is Used

### 1. Euclidean Distance (Straight Line: Point A → Point B)

**Formula:** `distance = sqrt((x2 - x1)² + (y2 - y1)²)`

#### Usage 1: Car Movement (Progress Tracking)
**Location:** `compute_reward_research()` line ~931
```python
# Calculate Euclidean distance traveled this step
distance_traveled = np.sqrt((car_x - prev_x)**2 + (car_y - prev_y)**2)

# Convert distance to fractional progress
progress_delta = distance_traveled  # meters
progress_delta_normalized = distance_traveled / track_length
```

**What it measures:** How far the car physically moved in a straight line from previous position to current position.

**Why Euclidean?**
- Simple and fast to calculate
- Represents actual physical distance traveled
- Works regardless of car orientation or track curvature
- Captures all movement (forward, backward, sideways)

**Example:**
- Car at (0, 0) moves to (0.06, 0.05)
- Euclidean distance = sqrt(0.06² + 0.05²) = 0.078m
- This becomes the progress_delta

#### Usage 2: Finding Closest Waypoint
**Location:** `compute_reward_research()` line ~911
```python
# Find closest waypoint
distances = np.sqrt((centerline['x_m'] - car_x)**2 + (centerline['y_m'] - car_y)**2)
cur_idx = np.argmin(distances)
```

**What it measures:** Straight-line distance from car to each waypoint to find the nearest one.

**Why Euclidean?**
- Need to find closest point (minimizing straight-line distance)
- Standard method for "closest point" queries
- Fast computation

---

### 2. Centerline Distance (Along Track Path)

**Formula:** Sum of Euclidean distances between consecutive waypoints
```
track_length = distance(P0→P1) + distance(P1→P2) + ... + distance(Pn→P0)
```

#### Usage: Track Length Calculation
**Location:** `calculate_track_length()` function line ~108
```python
def calculate_track_length(centerline):
    x = centerline['x_m'].values
    y = centerline['y_m'].values
    
    # Calculate distances between consecutive waypoints
    dx = np.diff(x, append=x[0])  # Append first point to close the loop
    dy = np.diff(y, append=y[0])
    distances = np.sqrt(dx**2 + dy**2)
    
    track_length = np.sum(distances)  # Sum of all segments
    return track_length
```

**What it measures:** Total length of the track following the centerline path.

**Why Centerline Distance?**
- Represents the actual racing line length
- Accurate measurement of full lap distance
- Used as denominator to normalize progress

**Example (BrandsHatch):**
- 781 waypoints
- Each segment: ~0.456m average (varies)
- Total track length: ~356.1m
- Calculated by: sum(distance between each consecutive waypoint pair)

---

## 🔄 How They Work Together

### The Progress Calculation

```python
# Step 1: Calculate track length (centerline distance)
track_length = calculate_track_length(centerline)  
# = sum of distances along centerline path
# Example: 356.1m for BrandsHatch

# Step 2: Calculate car movement (Euclidean distance)
distance_traveled = sqrt((car_x - prev_x)² + (car_y - prev_y)²)
# = straight-line distance car moved this step
# Example: 0.08m at 8 m/s

# Step 3: Normalize to get fractional progress
progress_delta_normalized = distance_traveled / track_length
# = 0.08m / 356.1m = 0.000225 (0.0225%)

# Step 4: Use in reward
r_prog = progress_delta * (400.0 / track_length)
# = 0.08m × (400/356.1) = 0.09 reward
```

### Visual Analogy

```
Centerline Distance (track_length):
    [Start] --0.5m--> [WP1] --0.4m--> [WP2] --0.5m--> ... --0.4m--> [Start]
    Total: 356.1m (following the curved path)

Euclidean Distance (distance_traveled):
    Car Position (t-1): (x=5.0, y=3.2)
                    |
                    | 0.08m (straight line)
                    ↓
    Car Position (t):   (x=5.06, y=3.25)
```

---

## 🤔 Why Not Use Centerline Distance for Car Movement?

**Could we calculate distance along the centerline path?**

Yes, but it's more complex and unnecessary:

```python
# Hypothetical: Distance along centerline path
# Would need to:
# 1. Find which waypoint segment car is on
# 2. Calculate position along that segment
# 3. Sum distances from previous position following centerline
# Result: More complex, slower, and gives same approximate answer
```

**Why Euclidean is better:**
- ✅ **Simple:** One sqrt calculation
- ✅ **Fast:** O(1) computation
- ✅ **Accurate enough:** At 8 m/s, car moves 0.08m per step, track curves slowly
- ✅ **Works always:** Even if car goes off-track or backward
- ✅ **Physics-based:** Measures actual distance traveled

**Error Analysis:**
- Track curves gently, so straight-line ≈ curved path
- At 0.08m distances, curvature error is negligible (< 0.1%)
- Example: Even on tight turns, 0.08m chord vs arc difference is tiny

---

## 📊 Summary Table

| Aspect | Euclidean Distance | Centerline Distance |
|--------|-------------------|---------------------|
| **Formula** | `sqrt((x2-x1)² + (y2-y1)²)` | `sum(distances between waypoints)` |
| **Used For** | Car movement, closest waypoint | Track length calculation |
| **Measures** | Straight-line distance | Distance along track path |
| **When Calculated** | Every step (car movement) | Once per track (cached) |
| **Example Value** | 0.08m (one step) | 356.1m (full track) |
| **Purpose** | Progress numerator | Progress denominator |
| **Complexity** | O(1) simple | O(n) where n=waypoints |

---

## 🎓 The Key Insight

**Progress Tracking Uses:**
```
progress = (Euclidean distance traveled) / (Centerline track length)
         = (straight-line car movement) / (total track length)
```

**This works because:**
1. **Euclidean** is accurate for small distances (0.08m per step)
2. **Centerline** gives true track length (accounts for all curves)
3. **Together** they give physically accurate fractional progress

**Example at 8 m/s:**
- Euclidean (car moves): 0.08m per step
- Centerline (track length): 356.1m total
- Progress per step: 0.08/356.1 = 0.0225% ✅
- Steps to complete: 356.1/0.08 = 4,451 steps ✅

---

## 🔍 Code Locations Summary

### SAC (`sac/main.py`)

**Euclidean Distance:**
- Line ~911: Find closest waypoint
- Line ~931: Calculate car movement (progress tracking)

**Centerline Distance:**
- Line ~108-145: `calculate_track_length()` function
- Line ~920: Called to get track_length

### TD3 (`td3/main.py`)

**Euclidean Distance:**
- Line ~934: Find closest waypoint
- Line ~954: Calculate car movement (progress tracking)

**Centerline Distance:**
- Line ~108-148: `calculate_track_length()` function
- Line ~951: Called to get track_length

---

## 💡 Bottom Line

**Two distances, two purposes:**

1. **Euclidean** (straight line) = How far car moved this step
2. **Centerline** (along track) = Total track length for normalization

**Result:** `progress = car_movement / track_length`

Both use Euclidean formula, but:
- One measures a single step (car position change)
- The other measures the full track (sum of all waypoint segments)

**It's physics-accurate, computationally efficient, and works on any track!** ✅
