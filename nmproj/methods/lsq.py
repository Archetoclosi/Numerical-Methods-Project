"""Three ways to solve the Gauss-Newton step min ||J d + r||, plus an exact reference."""
from fractions import Fraction

import numpy as np

from . import linalg


def cholesky(S):
    """Lower triangular L with L L^T = S; fails on a non-positive pivot."""
    n = len(S)
    L = np.zeros((n, n))
    for j in range(n):
        p = S[j, j] - L[j, :j] @ L[j, :j]
        if not p > 0:
            raise np.linalg.LinAlgError("non-positive pivot")
        L[j, j] = np.sqrt(p)
        L[j + 1:, j] = (S[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


def forward(L, b):
    x = np.zeros(len(b))
    for i in range(len(b)):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
    return x


def backward(R, b):
    x = np.zeros(len(b))
    for i in range(len(b) - 1, -1, -1):
        x[i] = (b[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def step_cholesky(J, r):
    L = cholesky(J.T @ J)
    return backward(L.T, forward(L, -(J.T @ r)))


def step_qr(J, r):
    Q, R = linalg.householder_qr(J)
    return backward(R, -(Q.T @ r))


def step_svd(J, r):
    U, s, Vt = linalg.svd(J)
    return Vt.T @ (-(U.T @ r) / s)


METHODS = {"cholesky": step_cholesky, "qr": step_qr, "svd": step_svd}


def exact(J, r):
    """Least squares solution in rational arithmetic, rounded only at the end."""
    m, n = J.shape
    F = [[Fraction(float(v)) for v in row] for row in J]
    b = [Fraction(float(v)) for v in r]
    M = [[sum(F[k][i] * F[k][j] for k in range(m)) for j in range(n)]
         + [-sum(F[k][i] * b[k] for k in range(m))] for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[p] = M[p], M[c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            M[i] = [a - f * d for a, d in zip(M[i], M[c])]
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return np.array([float(v) for v in x])


def kappa(J):
    s = linalg.svd(J)[1]
    return s[0] / s[-1]


def scaled_kappa(J):
    """Condition number after giving every column unit norm."""
    return kappa(J / np.linalg.norm(J, axis=0))


def random_problem(rng, m, cond, residual_ratio, n=6):
    """Matrix with the given condition number; ||residual|| = ratio * ||J d||."""
    U = np.linalg.qr(rng.standard_normal((m, n + 1)))[0]
    V = np.linalg.qr(rng.standard_normal((n, n)))[0]
    J = (U[:, :n] * np.logspace(0, -np.log10(cond), n)) @ V.T
    d = rng.standard_normal(n)
    b = J @ d
    return J, -(b + residual_ratio * np.linalg.norm(b) * U[:, n])
