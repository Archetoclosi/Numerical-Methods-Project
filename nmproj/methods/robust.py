"""Robust pose by iteratively reweighted least squares (IRLS), one weight per landmark."""
from dataclasses import dataclass

import numpy as np

from ..problems import camera
from . import solvers

SCALE_FLOOR = 0.05  # px: keeps the weights defined on noise-free data


def mad_scale(r):
    """Robust standard deviation of the residual components."""
    return max(1.4826 * float(np.median(np.abs(r))), SCALE_FLOOR)


HUBER_C, TUKEY_C = 1.345, 4.685  # usual one-dimensional constants, applied to 2D norms; A5 varies them


def weights(loss, d, s, factor=1.0):
    """d: residual norm of each landmark, s: scale, factor: multiplies the constant."""
    if loss == "ls":
        return np.ones(len(d))
    if loss == "huber":
        return np.minimum(1.0, factor * HUBER_C * s / np.maximum(d, 1e-300))
    if loss == "tukey":
        return np.maximum(0.0, 1 - (d / (factor * TUKEY_C * s)) ** 2) ** 2
    raise ValueError("loss must be ls, huber or tukey")


@dataclass
class RobustResult:
    theta: np.ndarray
    weights: np.ndarray
    scale: float
    passes: int
    iterations: int
    converged: bool


def solve(loss, X, u, K, theta0, max_pass=100, tol=1e-7, factor=1.0):
    theta, total = np.array(theta0, float), 0
    if loss == "ls":
        r = solvers.solve("lm", X, u, K, theta)
        res = camera.residuals(r.theta, X, u, K)
        return RobustResult(r.theta, np.ones(len(X)), mad_scale(res), 1, r.iterations, r.status == "converged")
    w, s = np.ones(len(X)), 1.0
    for k in range(1, max_pass + 1):
        res = camera.residuals(theta, X, u, K)
        s = mad_scale(res)
        w = weights(loss, np.linalg.norm(res.reshape(-1, 2), axis=1), s, factor)
        if (w > 1e-6).sum() < 4:  # too few points left for a pose
            return RobustResult(theta, w, s, k, total, False)
        r = solvers.solve("lm", X, u, K, theta, weights=w, tol=1e-6, max_iter=5)
        total += r.iterations
        if r.status in ("diverged", "stalled"):
            return RobustResult(theta, w, s, k, total, False)
        change = np.linalg.norm(r.theta[:3] - theta[:3]) + np.linalg.norm(r.theta[3:] - theta[3:]) / abs(theta[5])
        theta = r.theta
        if change < tol:
            return RobustResult(theta, w, s, k, total, True)
    return RobustResult(theta, w, s, max_pass, total, False)
