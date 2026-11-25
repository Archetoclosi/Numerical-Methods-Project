"""Pinhole projection, residuals and analytic Jacobian of the PnP problem.

theta = (omega, t): Rodrigues vector in radians and translation in cm.
Camera frame follows OpenCV: x right, y down, z forward.
"""
import numpy as np


def default_intrinsics(focal=600.0, width=640, height=480):
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])


def skew(w):
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])


def _coefficients(w):
    """a = sin(t)/t, b = (1-cos t)/t^2, c = (t-sin t)/t^3, for t = |w|.

    b uses the half-angle form and c a Taylor series below 0.3, because the
    textbook expressions suffer cancellation for small t.
    """
    t = np.linalg.norm(w)
    a = np.sinc(t / np.pi)
    b = 0.5 * np.sinc(t / (2 * np.pi)) ** 2
    if t < 0.3:
        s = t * t
        c = 1/6 - s * (1/120 - s * (1/5040 - s * (1/362880 - s / 39916800)))
    else:
        c = (t - np.sin(t)) / t**3
    return a, b, c


def rodrigues(w):
    a, b, _ = _coefficients(w)
    W = skew(w)
    return np.eye(3) + a * W + b * (W @ W)


def transform(theta, X):
    return X @ rodrigues(theta[:3]).T + theta[3:]


def project(theta, X, K):
    P = transform(theta, X)
    q = P @ K.T
    return q[:, :2] / q[:, 2:]


def residuals(theta, X, u, K):
    """r = u - projection, flattened as (x0, y0, x1, y1, ...)."""
    return (u - project(theta, X, K)).ravel()


def jacobian(theta, X, K):
    """dr/dtheta, shape (2n, 6), for an upper triangular K."""
    w = theta[:3]
    R = rodrigues(w)
    _, b, c = _coefficients(w)
    W = skew(w)
    right = np.eye(3) - b * W + c * (W @ W)
    P = X @ R.T + theta[3:]
    z = P[:, 2]

    d_point = np.zeros((len(X), 2, 3))
    d_point[:, 0, 0] = K[0, 0] / z
    d_point[:, 0, 1] = K[0, 1] / z
    d_point[:, 0, 2] = -(K[0, 0] * P[:, 0] + K[0, 1] * P[:, 1]) / z**2
    d_point[:, 1, 1] = K[1, 1] / z
    d_point[:, 1, 2] = -K[1, 1] * P[:, 1] / z**2

    # d(R X)/dw = -R [X]x right, where [X]x is stacked over the points.
    Xs = np.zeros((len(X), 3, 3))
    Xs[:, 0, 1], Xs[:, 0, 2] = -X[:, 2], X[:, 1]
    Xs[:, 1, 0], Xs[:, 1, 2] = X[:, 2], -X[:, 0]
    Xs[:, 2, 0], Xs[:, 2, 1] = -X[:, 1], X[:, 0]
    d_rot = -(R @ Xs @ right)

    return -np.concatenate([d_point @ d_rot, d_point], axis=2).reshape(-1, 6)
