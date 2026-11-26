"""Cubic spline moments and four ways to solve their tridiagonal system.

A tridiagonal system is given by sub-diagonal a (a[0] unused), diagonal b, super-diagonal c (c[-1] unused) and right side d.
"""
from dataclasses import dataclass

import numpy as np


def spline_system(t, y, ends="natural"):
    """System for the inner moments M_1..M_(n-1) of the cubic spline through (t, y)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    h = np.diff(t)
    if len(h) < 3 or (h <= 0).any():
        raise ValueError("need at least 4 increasing nodes")
    a, b, c = h[:-1].copy(), 2 * (h[:-1] + h[1:]), h[1:].copy()
    s = np.diff(y) / h
    d = 6 * np.diff(s)
    if ends == "not-a-knot":
        # M_0 = M_1 (1 + h0/h1) - M_2 h0/h1, and symmetrically at the end.
        b[0] += h[0] * (1 + h[0] / h[1])
        c[0] -= h[0] ** 2 / h[1]
        b[-1] += h[-1] * (1 + h[-1] / h[-2])
        a[-1] -= h[-1] ** 2 / h[-2]
    elif ends != "natural":
        raise ValueError("ends must be natural or not-a-knot")
    a[0] = c[-1] = 0.0
    return a, b, c, d


def moments(t, inner, ends="natural"):
    """All moments from the inner ones."""
    h = np.diff(t)
    if ends == "natural":
        return np.r_[0.0, inner, 0.0]
    m0 = inner[0] * (1 + h[0] / h[1]) - inner[1] * h[0] / h[1]
    mn = inner[-1] * (1 + h[-1] / h[-2]) - inner[-2] * h[-1] / h[-2]
    return np.r_[m0, inner, mn]


def evaluate(t, y, M, x):
    """Value of the spline with moments M at points x (inside [t_0, t_n])."""
    t, y, x = np.asarray(t, float), np.asarray(y, float), np.asarray(x, float)
    i = np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2)
    h, p, q = t[i + 1] - t[i], t[i + 1] - x, x - t[i]
    return (M[i] * p**3 + M[i + 1] * q**3) / (6 * h) + (y[i] / h - M[i] * h / 6) * p + (y[i + 1] / h - M[i + 1] * h / 6) * q


def multiply(a, b, c, x):
    r = b * x
    r[1:] += a[1:] * x[:-1]
    r[:-1] += c[:-1] * x[1:]
    return r


def thomas(a, b, c, d):
    """Direct solution: LU elimination and back substitution, two O(n) passes, without pivoting.

    Safe for the spline system, which is strictly diagonally dominant; not for any tridiagonal matrix."""
    n = len(b)
    cp, dp = np.zeros(n), np.zeros(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass
class Iterative:
    x: np.ndarray
    iterations: int
    converged: bool
    residuals: list


def _iterate(step, a, b, c, d, tol, max_iter, x0):
    x = np.zeros(len(b)) if x0 is None else np.array(x0, float)
    # Relative to |d|, or to the size of the matrix times x when d = 0 (a constant or straight signal).
    scale = lambda x: np.linalg.norm(d) or max(np.linalg.norm(multiply(np.abs(a), np.abs(b), np.abs(c), np.abs(x))), np.finfo(float).tiny)
    r0 = np.linalg.norm(multiply(a, b, c, x) - d)
    if r0 == 0 or r0 / scale(x) <= tol:
        return Iterative(x, 0, True, [r0 / scale(x)])
    res = []
    for k in range(1, max_iter + 1):
        x = step(x)
        res.append(np.linalg.norm(multiply(a, b, c, x) - d) / scale(x))
        if res[-1] <= tol or not np.any(multiply(a, b, c, x) - d):
            return Iterative(x, k, True, res)
    return Iterative(x, max_iter, False, res)


def jacobi(a, b, c, d, tol=1e-12, max_iter=10000, x0=None):
    def step(x):
        s = d.copy()
        s[1:] -= a[1:] * x[:-1]
        s[:-1] -= c[:-1] * x[1:]
        return s / b
    return _iterate(step, a, b, c, d, tol, max_iter, x0)


def sor(a, b, c, d, omega=1.0, tol=1e-12, max_iter=10000, x0=None):
    """Successive over-relaxation; omega = 1 is Gauss-Seidel."""
    if not 0 < omega < 2:
        raise ValueError("omega must be in (0, 2)")
    n = len(b)

    def step(x):
        x = x.copy()
        for i in range(n):
            s = d[i] - (a[i] * x[i - 1] if i else 0.0) - (c[i] * x[i + 1] if i < n - 1 else 0.0)
            x[i] += omega * (s / b[i] - x[i])
        return x
    return _iterate(step, a, b, c, d, tol, max_iter, x0)


def gauss_seidel(a, b, c, d, **kw):
    return sor(a, b, c, d, 1.0, **kw)


def dense(a, b, c):
    return np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)


def radii(a, b, c, omega=None):
    """Spectral radii of the Jacobi, Gauss-Seidel and SOR iteration matrices (dense, for checks)."""
    A = dense(a, b, c)
    D, L, U = np.diag(np.diag(A)), np.tril(A, -1), np.triu(A, 1)
    rho = lambda G: float(np.abs(np.linalg.eigvals(G)).max())
    out = {"jacobi": rho(np.linalg.solve(D, -(L + U))), "gauss_seidel": rho(np.linalg.solve(D + L, -U))}
    if omega is not None:
        out["sor"] = rho(np.linalg.solve(D + omega * L, (1 - omega) * D - omega * U))
    return out


def optimal_omega(rho_jacobi):
    """Young's formula. Optimal for the asymptotic rate when the matrix is consistently ordered and the Jacobi
    eigenvalues are real with rho_J < 1, as for natural ends. Not-a-knot ends can give imaginary Jacobi eigenvalues:
    there it is only a candidate."""
    return 2 / (1 + np.sqrt(1 - rho_jacobi**2))


def gershgorin_jacobi(a, b, c):
    """Bound on the Jacobi radius: largest row sum of |off-diagonal| / |diagonal|."""
    return float(((np.abs(a) + np.abs(c)) / np.abs(b)).max())


def gauss_seidel_bound(a, b, c):
    """Upper bound on the infinity norm of the Gauss-Seidel iteration matrix, max beta_i / (1 - alpha_i).

    alpha_i, beta_i: |sub-diagonal| and |super-diagonal| over |diagonal|. It bounds the error reduction per step in the
    infinity norm. How fast a given error actually shrinks early on depends on the error: the matrix is not normal,
    so the radius describes only the long run.
    """
    al, be = np.abs(a) / np.abs(b), np.abs(c) / np.abs(b)
    return float((be / (1 - al)).max())
