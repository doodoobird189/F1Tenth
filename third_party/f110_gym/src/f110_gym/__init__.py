"""Vendored F1TENTH simulator core (physics, LiDAR, collisions). See VENDORED.md.

Upstream's package also registered a gym environment here. That wrapper depended on the
unmaintained ``gym==0.19`` and is intentionally not vendored: ``f1tenth_rl`` provides its own
Gymnasium environment around ``f110_gym.envs.base_classes.Simulator``.
"""
