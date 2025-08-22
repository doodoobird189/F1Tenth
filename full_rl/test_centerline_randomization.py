import numpy as np
import pandas as pd
import os
import random

def test_centerline_randomization(centerline_path, num_samples=10):
    centerline = pd.read_csv(centerline_path, comment="#", header=None, sep=',')
    print(f"Loaded centerline with {len(centerline)} points and shape {centerline.shape}.")
    print(centerline.head())
    for i in range(num_samples):
        idx = random.randint(0, len(centerline) - 1)
        x = centerline.iloc[idx, 0]
        y = centerline.iloc[idx, 1]
        idx_next = (idx + 1) % len(centerline)
        x_next = centerline.iloc[idx_next, 0]
        y_next = centerline.iloc[idx_next, 1]
        dx = x_next - x
        dy = y_next - y
        yaw = np.arctan2(dy, dx)
        print(f"Sample {i+1}: idx={idx}, x={x:.3f}, y={y:.3f}, yaw={yaw:.3f} rad ({np.degrees(yaw):.1f} deg)")

if __name__ == "__main__":
    centerline_path = os.path.join(
        os.path.dirname(__file__),
        'f1tenth_gym/gym/f110_gym/envs/maps/Austin/Austin_centerline.csv'
    )
    test_centerline_randomization(centerline_path, num_samples=10)
