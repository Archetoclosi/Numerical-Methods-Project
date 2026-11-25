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


def scores(theta, J, r, weights=None):
    """Larger means less reliable, except sigma_min.

    J and r are unweighted. With landmark weights (robust fit) the noise is the MAD scale and the
    covariance uses the weighted normal matrix.
    """
    D = np.linalg.norm(J, axis=0)
    s = linalg.svd(J / D)[1]
    if weights is None:
        noise = float(np.sqrt(r @ r / max(len(r) - 6, 1)))
        W = np.ones(len(r))
    else:
        noise = 1.4826 * float(np.median(np.abs(r)))
        W = np.repeat(weights, 2)
    L = lsq.cholesky((J * W[:, None]).T @ J)
    Linv = np.column_stack([lsq.forward(L, e) for e in np.eye(6)])
    cov = Linv.T @ Linv
    # omega is a Rodrigues vector: the right Jacobian turns its change into a rotation angle.
    _, b, c = camera._coefficients(theta[:3])
    K = camera.skew(theta[:3])
    Jr = np.eye(3) - b * K + c * (K @ K)
    return {"kappa_raw": lsq.kappa(J), "kappa_scaled": s[0] / s[-1], "sigma_min": s[-1], "noise": noise,
            "covariance": float(np.degrees(noise * np.sqrt(np.trace(Jr @ cov[:3, :3] @ Jr.T))))}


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
