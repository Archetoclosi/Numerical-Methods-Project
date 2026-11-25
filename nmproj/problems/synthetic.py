"""Synthetic PnP problems with known pose, noise and outliers.

Yaw > 0 turns the nose to the image right, pitch > 0 turns it down.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import camera

OUTLIER_MODES = ("scattered", "clustered")


@dataclass(frozen=True)
class Problem:
    theta: np.ndarray       # true pose
    X: np.ndarray           # model points (n, 3)
    u: np.ndarray           # observed points (n, 2)
    K: np.ndarray
    ids: np.ndarray         # model vertex of each point
    is_outlier: np.ndarray


def euler_to_rotvec(yaw, pitch, roll):
    """Degrees. R = Rz(roll) Ry(-yaw) Rx(pitch)."""
    return Rotation.from_euler("xyz", [pitch, -yaw, roll], degrees=True).as_rotvec()


def rotvec_to_euler(w):
    pitch, yaw, roll = Rotation.from_rotvec(w).as_euler("xyz", degrees=True)
    return -yaw, pitch, roll


def sample_pose(rng, yaw=90.0, pitch=40.0, roll=30.0, distance=(40.0, 100.0)):
    """Uniform angles in +-range (degrees), distance in cm, face near the image center."""
    w = euler_to_rotvec(*(rng.uniform(-a, a) for a in (yaw, pitch, roll)))
    z = rng.uniform(*distance)
    return np.r_[w, z * rng.uniform(-0.15, 0.15), z * rng.uniform(-0.1, 0.1), z]


def generate(model, K, rng, theta=None, subset="medium", only_visible=False,
             sigma=0.0, outlier_fraction=0.0, outlier_mode="scattered"):
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if not 0 <= outlier_fraction <= 1:
        raise ValueError("outlier_fraction must be in [0, 1]")
    if outlier_mode not in OUTLIER_MODES:
        raise ValueError(f"outlier_mode must be one of {OUTLIER_MODES}")

    theta = sample_pose(rng) if theta is None else np.asarray(theta, float)
    ids = np.array(model.landmark_sets[subset])
    if only_visible:
        ids = ids[model.visible(theta)[ids]]
    X = model.vertices[ids]
    clean = camera.project(theta, X, K)
    u = clean + sigma * rng.standard_normal(clean.shape)

    n, m = len(ids), round(outlier_fraction * len(ids))
    bad = np.zeros(n, bool)
    if m:
        if outlier_mode == "scattered":
            idx = rng.choice(n, m, replace=False)
            size, ang = rng.uniform(20, 80, m), rng.uniform(0, 2 * np.pi, m)
            shift = np.column_stack([size * np.cos(ang), size * np.sin(ang)])
        else:  # a hand drags one region in a common direction
            center = clean[rng.integers(n)]
            idx = np.argsort(np.linalg.norm(clean - center, axis=1), kind="stable")[:m]
            size, ang = rng.uniform(25, 60), rng.uniform(0, 2 * np.pi)
            shift = size * np.array([np.cos(ang), np.sin(ang)]) + rng.uniform(-5, 5, (m, 2))
        u[idx] += shift
        bad[idx] = True
    return Problem(theta, X, u, K, ids, bad)


def telephoto(model, rng, subset="medium", depth=1.0, distance=60.0, sigma=0.0):
    """Frontal face seen from a growing distance with a focal length that keeps
    its size in the image. depth scales the relief of the face (0 is flat)."""
    X = model.points(subset).copy()
    X[:, 2] = (X[:, 2] - X[:, 2].mean()) * depth
    K = camera.default_intrinsics(focal=10.0 * distance)
    theta = np.r_[np.zeros(3), 0.0, 0.0, distance]
    u = camera.project(theta, X, K)
    u = u + sigma * rng.standard_normal(u.shape)
    ids = np.array(model.landmark_sets[subset])
    return Problem(theta, X, u, K, ids, np.zeros(len(ids), bool))


def collinear(model, rng, subset="medium", width=1.0, distance=60.0, sigma=0.0):
    """Landmarks squeezed towards an oblique line: width 1 keeps the face, 0 is a line."""
    X = model.points(subset) - model.points(subset).mean(axis=0)
    X = X * [width, 1.0, width]
    c, s = np.cos(0.7), np.sin(0.7)
    X = X @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T
    # Tilt the line out of the image plane as well, so no column is special.
    X = X @ camera.rodrigues(np.array([0.5, 0.3, 0.0])).T
    K = camera.default_intrinsics()
    theta = np.r_[0.0, 0.0, 0.0, 0.0, 0.0, distance]
    u = camera.project(theta, X, K)
    u = u + sigma * rng.standard_normal(u.shape)
    ids = np.array(model.landmark_sets[subset])
    return Problem(theta, X, u, K, ids, np.zeros(len(ids), bool))
