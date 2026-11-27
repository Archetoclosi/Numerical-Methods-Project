"""Camera calibration from views of a planar chessboard (Zhang's method), written from scratch.

1. A homography per view by normalized DLT.  2. Closed-form intrinsics from the homographies.  3. Pose of each view.
4. Refinement of everything, with radial and tangential distortion (the model of OpenCV), by Levenberg-Marquardt.
"""
from dataclasses import dataclass

import numpy as np

from ..problems import camera
from . import dlt, linalg


def homography(X, x):
    """H with x ~ H [X; 1], for plane points X (n, 2) and image points x (n, 2), by DLT with Hartley normalization."""
    T, S = dlt.hartley(x), dlt.hartley(X)
    xn = x @ T[:2, :2].T + T[:2, 2]
    Xn = X @ S[:2, :2].T + S[:2, 2]
    A = np.zeros((2 * len(X), 9))
    A[0::2, 0:2], A[0::2, 2] = Xn, 1
    A[0::2, 6:8], A[0::2, 8] = -xn[:, :1] * Xn, -xn[:, 0]
    A[1::2, 3:5], A[1::2, 5] = Xn, 1
    A[1::2, 6:8], A[1::2, 8] = -xn[:, 1:] * Xn, -xn[:, 1]
    H = np.linalg.solve(T, linalg.svd(A)[2][-1].reshape(3, 3) @ S)
    return H / H[2, 2]


def _v(H, i, j):
    h = H.T
    return np.array([h[i, 0] * h[j, 0], h[i, 0] * h[j, 1] + h[i, 1] * h[j, 0], h[i, 1] * h[j, 1],
                     h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2], h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2], h[i, 2] * h[j, 2]])


def intrinsics(Hs):
    """Zhang's closed form: B = K^-T K^-1 from the orthonormality of the first two rotation columns."""
    V = np.vstack([np.vstack([_v(H, 0, 1), _v(H, 0, 0) - _v(H, 1, 1)]) for H in Hs])
    b = linalg.svd(V)[2][-1]
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    a = np.sqrt(lam / B11)
    bb = np.sqrt(lam * B11 / (B11 * B22 - B12**2))
    g = -B12 * a**2 * bb / lam
    u0 = g * v0 / bb - B13 * a**2 / lam
    return np.array([[a, g, u0], [0, bb, v0], [0, 0, 1.0]])


def extrinsics(H, K):
    """Rotation vector and translation of a view, projected onto the rotations."""
    M = np.linalg.solve(K, H)
    s = 1 / np.linalg.norm(M[:, 0])
    r1, r2, t = s * M[:, 0], s * M[:, 1], s * M[:, 2]
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Wt = linalg.svd(R)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Wt)]) @ Wt
    from scipy.spatial.transform import Rotation
    return np.r_[Rotation.from_matrix(R).as_rotvec(), t]


def distort(xn, d):
    """OpenCV model on normalized coordinates: d = (k1, k2, p1, p2, k3)."""
    k1, k2, p1, p2, k3 = d
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], axis=-1)


def undistort(u, K, d, iterations=20):
    """Pixels to undistorted pixels, by fixed-point iteration on the normalized coordinates (as OpenCV does)."""
    Kinv = np.linalg.inv(K)
    xd = (u @ Kinv[:2, :2].T + Kinv[:2, 2])
    x = xd.copy()
    for _ in range(iterations):
        x = x + (xd - distort(x, d))
    return x @ K[:2, :2].T + K[:2, 2]


@dataclass
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    poses: np.ndarray        # one (omega, t) per view
    rms: float
    per_view: np.ndarray     # RMS reprojection error of each view (px)
    iterations: int
    initial_K: np.ndarray


def _project(K, d, pose, X3):
    P = camera.transform(pose, X3)
    return distort(P[:, :2] / P[:, 2:], d) @ K[:2, :2].T + K[:2, 2]


def _unpack(p, n):
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
    return K, p[4:9], p[9:].reshape(n, 6)


def _residuals(p, X3, images):
    K, d, poses = _unpack(p, len(images))
    return np.concatenate([(_project(K, d, pose, X3) - x).ravel() for pose, x in zip(poses, images)])


def _jacobian(p, X3, images, h=1e-7):
    """Forward differences, exploiting that a pose moves only its own view's residuals."""
    n, m = len(images), 2 * len(X3)
    r0 = _residuals(p, X3, images)
    J = np.zeros((len(r0), len(p)))
    for j in range(9):
        q = p.copy()
        step = h * max(1.0, abs(p[j]))
        q[j] += step
        J[:, j] = (_residuals(q, X3, images) - r0) / step
    K, d, poses = _unpack(p, n)
    for v in range(n):
        base = _project(K, d, poses[v], X3).ravel()
        for k in range(6):
            pose = poses[v].copy()
            step = h * max(1.0, abs(pose[k]))
            pose[k] += step
            J[v * m:(v + 1) * m, 9 + 6 * v + k] = (_project(K, d, pose, X3).ravel() - base) / step
    return r0, J


def calibrate(board, images, max_iter=100, tol=1e-10, tol_step=1e-12):
    """board: (n, 2) corner positions on the plane (mm); images: list of (n, 2) detected corners (px).

    LM stops when the cost falls by under tol of itself, when a step is below tol_step of the parameters, when the cost reaches rounding
    level, or when the damping grows past any useful size (no step can be accepted any more)."""
    Hs = [homography(board, x) for x in images]
    K0 = intrinsics(Hs)
    K0[0, 1] = 0.0  # zero skew, as OpenCV assumes
    poses = np.array([extrinsics(H, K0) for H in Hs])
    X3 = np.column_stack([board, np.zeros(len(board))])
    p = np.r_[K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], np.zeros(5), poses.ravel()]
    lam, nu = 1e-3, 2.0
    r, J = _jacobian(p, X3, images)
    F = 0.5 * r @ r
    k = 0
    floor = 1e-24 * len(r)  # cost at rounding level: squared residuals of about 1e-12 px
    for k in range(1, max_iter + 1):
        if F <= floor or lam > 1e16:
            break
        A, g = J.T @ J, J.T @ r
        D = np.diag(A).copy()
        try:
            step = np.linalg.solve(A + lam * np.diag(D), -g)
        except np.linalg.LinAlgError:
            lam *= nu
            continue
        rn = _residuals(p + step, X3, images)
        Fn = 0.5 * rn @ rn
        pred = 0.5 * step @ (lam * D * step - g)
        if Fn < F and pred > 0:
            rho = (F - Fn) / pred
            p = p + step
            done = (F - Fn) <= tol * F or np.linalg.norm(step) <= tol_step * (np.linalg.norm(p) + tol_step)
            F = Fn
            r, J = _jacobian(p, X3, images)
            lam *= max(1 / 3, 1 - (2 * rho - 1) ** 3)
            nu = 2.0
            if done:
                break
        else:
            lam *= nu
            nu = min(2 * nu, 2.0**10)
    K, d, poses = _unpack(p, len(images))
    per = np.sqrt(np.mean(r.reshape(len(images), -1) ** 2, axis=1) * 2)
    return Calibration(K, d, poses, float(np.sqrt(np.mean(r**2) * 2)), per, k, K0)


def chessboard(cols=9, rows=6, square=25.0):
    """Inner corner positions in the order OpenCV detects them (row by row)."""
    return np.array([(i * square, j * square) for j in range(rows) for i in range(cols)], float)
