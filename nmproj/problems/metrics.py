import numpy as np

from .camera import rodrigues


def rotation_error_deg(w_est, w_true):
    """Angle of R_est R_true^T, accurate for tiny angles too (atan2, not acos)."""
    D = rodrigues(np.asarray(w_est)) @ rodrigues(np.asarray(w_true)).T
    v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
    return float(np.degrees(np.arctan2(np.linalg.norm(v), np.trace(D) - 1)))


def translation_error(t_est, t_true):
    return float(np.linalg.norm(t_est - t_true) / np.linalg.norm(t_true))
