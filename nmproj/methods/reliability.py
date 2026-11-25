"""How much can a pose be trusted? Scores from the Jacobian and the residuals at the solution."""
import numpy as np

from ..problems import camera
from . import linalg, lsq


def gershgorin(S):
    """Interval that contains all eigenvalues of a symmetric matrix."""
    d = np.diag(S)
    radius = np.abs(S).sum(axis=1) - np.abs(d)
    return float((d - radius).min()), float((d + radius).max())


def inverse_power(S, tol=1e-6, max_iter=500, starts=2, seed=0):
    """Smallest eigenvalue of a symmetric positive definite matrix, by inverse iteration with Cholesky.

    Returns (eigenvalue, iterations of all starts, converged). A start stops when ||S x - lam x|| <= tol lam,
    so some eigenvalue is within tol lam of the result. That alone cannot tell the first from a close second
    one, hence several random starts and their minimum.
    """
    L = lsq.cholesky(S)
    rng = np.random.default_rng(seed)
    best, total, ok = np.inf, 0, True
    for _ in range(starts):
        x = rng.standard_normal(len(S))
        x /= np.linalg.norm(x)
        for k in range(1, max_iter + 1):
            x = lsq.backward(L.T, lsq.forward(L, x))
            x /= np.linalg.norm(x)
            Sx = S @ x
            lam = float(x @ Sx)
            done = np.linalg.norm(Sx - lam * x) <= tol * lam
            if done:
                break
        total += k
        ok = ok and done
        best = min(best, lam)
    return best, total, ok


def _inverse(S):
    Linv = np.column_stack([lsq.forward(lsq.cholesky(S), e) for e in np.eye(len(S))])
    return Linv.T @ Linv


def huber_covariance(J, r, c):
    """Covariance of the Huber estimate with threshold c (px) on landmark residual norms.

    Sandwich M^-1 B M^-1. The estimate solves sum J_i^T psi_i = 0 with psi_i = min(1, c/d_i) r_i, so M is the derivative
    of that equation, and B = s^2 J^T J with s^2 the mean square of the components of psi (6 unknowns
    removed). The threshold is treated as fixed although it is estimated. For c = infinity this is the least squares covariance.
    """
    R, Ji = r.reshape(-1, 2), J.reshape(-1, 2, 6)
    d = np.maximum(np.linalg.norm(R, axis=1), 1e-300)
    out = d > c
    w = np.where(out, c / d, 1.0)
    blocks = w[:, None, None] * np.eye(2) - np.where(out, w, 0.0)[:, None, None] * (R[:, :, None] * R[:, None, :]) / (d**2)[:, None, None]
    M = np.einsum("nki,nkl,nlj->ij", Ji, blocks, Ji)
    s2 = float(((w[:, None] * R) ** 2).sum()) / max(len(r) - 6, 1)
    Mi = _inverse((M + M.T) / 2)
    return Mi @ (s2 * J.T @ J) @ Mi


def irls_covariance(J, r, c):
    """The former score, s^2 (J^T W J)^-1 with the MAD scale: kept for comparison, not a covariance of the estimate."""
    w = np.minimum(1.0, c / np.maximum(np.linalg.norm(r.reshape(-1, 2), axis=1), 1e-300))
    s = 1.4826 * float(np.median(np.abs(r)))
    return s * s * _inverse((J * np.repeat(w, 2)[:, None]).T @ J)


def rotation_angle(theta, cov):
    """Root mean square rotation angle, in degrees, of a covariance of (omega, t).

    omega is a Rodrigues vector: the right Jacobian turns its change into a rotation angle.
    """
    _, b, c = camera._coefficients(theta[:3])
    K = camera.skew(theta[:3])
    Jr = np.eye(3) - b * K + c * (K @ K)
    return float(np.degrees(np.sqrt(np.trace(Jr @ cov[:3, :3] @ Jr.T))))


def scores(theta, J, r):
    """Scores of a least squares fit. Larger means less reliable, except sigma_min."""
    D = np.linalg.norm(J, axis=0)
    s = linalg.svd(J / D)[1]
    noise = float(np.sqrt(r @ r / max(len(r) - 6, 1)))
    return {"kappa_raw": lsq.kappa(J), "kappa_scaled": s[0] / s[-1], "sigma_min": s[-1], "noise": noise,
            "covariance": rotation_angle(theta, noise**2 * _inverse(J.T @ J))}


def auc(score, bad):
    """Area under the ROC curve: chance that a bad case scores above a good one (ties count half)."""
    score, bad = np.asarray(score, float), np.asarray(bad, bool)
    if bad.all() or not bad.any():
        return np.nan
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1, n0 = bad.sum(), (~bad).sum()
    return float((rank[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc(score, bad):
    order = np.argsort(-np.asarray(score, float), kind="stable")
    b, s = np.asarray(bad, bool)[order], np.asarray(score, float)[order]
    last = np.r_[s[1:] != s[:-1], True]
    return np.r_[0, np.cumsum(~b)[last] / (~b).sum()], np.r_[0, np.cumsum(b)[last] / b.sum()]
