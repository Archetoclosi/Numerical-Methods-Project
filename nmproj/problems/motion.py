"""Synthetic head motions sampled at the frame times measured on the Sigillum sessions."""
import numpy as np

from . import synthetic

DT_RANGE = (0.048, 0.079)  # s, 5th and 95th percentile of the Sigillum frame interval


def trajectory(rng, peak_speed, frames=100, yaw_amplitude=40.0):
    """Times and poses of a smooth motion with the given peak yaw speed (deg/s)."""
    t = np.cumsum(rng.uniform(*DT_RANGE, frames))
    f = peak_speed / (2 * np.pi * yaw_amplitude)
    a, b = rng.uniform(0, 2 * np.pi, 2)
    yaw = yaw_amplitude * np.sin(2 * np.pi * f * t + a)
    pitch = 10 * np.sin(2 * np.pi * 0.7 * f * t + b)
    roll = 5 * np.sin(2 * np.pi * 0.5 * f * t)
    z = 60 + 5 * np.sin(2 * np.pi * 0.2 * t + a)
    poses = [np.r_[synthetic.euler_to_rotvec(*e), 2 * np.sin(t_), 0.0, d]
             for e, d, t_ in zip(zip(yaw, pitch, roll), z, t)]
    return t, np.array(poses), yaw
