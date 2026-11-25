"""Direct Linear Transform for the pose, with and without data normalization."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import linalg

# name: (remove K from the pixels first, Hartley normalization)
VARIANTS = {"pixel": (False, False), "pixel_hartley": (False, True),
            "calibrated": (True, False), "calibrated_hartley": (True, True)}


@dataclass(frozen=True)
class Estimate:
    theta: np.ndarray
    A: np.ndarray
    singular_values: np.ndarray

    @property
    def kappa(self):
        """sigma_1 / sigma_11, not the ordinary condition number sigma_1 / sigma_12.

        sigma_12 belongs to the solution: zero for exact data, small with noise. The sensitivity of
        the solution vector also depends on the gap between sigma_11 and sigma_12."""
        return self.singular_values[0] / self.singular_values[10]


def hartley(P):
    """Similarity that centers the points and sets their mean norm to sqrt(dim)."""
    d = P.shape[1]
    c = P.mean(axis=0)
    s = np.sqrt(d) / np.linalg.norm(P - c, axis=1).mean()
    T = np.eye(d + 1)
    T[:d, :d] *= s
    T[:d, d] = -s * c
    return T


def design_matrix(X, x):
    n = len(X)
    H = np.column_stack([X, np.ones(n)])
    A = np.zeros((2 * n, 12))
    A[0::2, 0:4] = H
    A[0::2, 8:12] = -x[:, :1] * H
    A[1::2, 4:8] = H
    A[1::2, 8:12] = -x[:, 1:] * H
    return A


def solve(X, u, K, variant):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {tuple(VARIANTS)}")
    if len(X) < 6:
        raise ValueError("DLT needs at least 6 points")
    use_k, normalize = VARIANTS[variant]
    Kinv = np.linalg.inv(K)
    x = u @ Kinv[:2, :2].T + Kinv[:2, 2] if use_k else u
    T, S = np.eye(3), np.eye(4)
    Xn, xn = X, x
    if normalize:
        T, S = hartley(x), hartley(X)
        xn = x @ T[:2, :2].T + T[:2, 2]
        Xn = X @ S[:3, :3].T + S[:3, 3]

    A = design_matrix(Xn, xn)
    _, s, Vt = linalg.svd(A)
    P = np.linalg.solve(T, Vt[-1].reshape(3, 4) @ S)
    M = P if use_k else Kinv @ P

    # M = scale * [R | t]. The sign must put the points in front of the camera;
    # using det(M) instead flips the face behind it when noise changes the sign of det.
    if (X @ M[2, :3] + M[2, 3]).mean() < 0:
        M = -M
    U, sv, Wt = linalg.svd(M[:, :3])
    R = U @ np.diag([1, 1, np.linalg.det(U @ Wt)]) @ Wt
    t = M[:, 3] / sv.mean()
    return Estimate(np.r_[Rotation.from_matrix(R).as_rotvec(), t], A, s)
