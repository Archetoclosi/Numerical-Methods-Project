"""How much can a pose be trusted? Scores from the Jacobian and the residuals at the solution."""
import numpy as np

from . import linalg, lsq


def gershgorin(S):
    """Interval that contains all eigenvalues of a symmetric matrix."""
    d = np.diag(S)
    radius = np.abs(S).sum(axis=1) - np.abs(d)
    return float((d - radius).min()), float((d + radius).max())


def inverse_power(S, tol=1e-8, max_iter=500, seed=0):
    """Smallest eigenvalue of a symmetric positive definite matrix, by inverse iteration with Cholesky.

    Returns (eigenvalue, iterations). Stops on the relative change of the Rayleigh quotient of S^-1.
    """
    L = lsq.cholesky(S)
    x = np.random.default_rng(seed).standard_normal(len(S))
    x /= np.linalg.norm(x)
    mu = 0.0
    for k in range(1, max_iter + 1):
        y = lsq.backward(L.T, lsq.forward(L, x))
        new = float(x @ y)
        x = y / np.linalg.norm(y)
        if abs(new - mu) <= tol * abs(new):
            return 1 / new, k
        mu = new
    return 1 / mu, max_iter


def scores(J, r):
    """Larger means less reliable, except sigma_min."""
    D = np.linalg.norm(J, axis=0)
    s = linalg.svd(J / D)[1]
    dof = max(len(r) - 6, 1)
    noise = float(np.sqrt(r @ r / dof))
    L = lsq.cholesky(J.T @ J)
    Linv = np.column_stack([lsq.forward(L, e) for e in np.eye(6)])
    cov = Linv.T @ Linv
    return {"kappa_raw": lsq.kappa(J), "kappa_scaled": s[0] / s[-1], "sigma_min": s[-1], "noise": noise,
            "covariance": float(np.degrees(noise * np.sqrt(np.trace(cov[:3, :3]))))}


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
