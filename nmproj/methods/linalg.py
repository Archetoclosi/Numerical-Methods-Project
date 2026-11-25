"""Linear algebra written from scratch; LAPACK is only used in the tests."""
import numpy as np


def householder_qr(A):
    """Thin QR of an (m, n) matrix, m >= n."""
    R = np.array(A, float)
    m, n = R.shape
    if m < n:
        raise ValueError("need at least as many rows as columns")
    vs = []
    for k in range(n):
        v = R[k:, k].copy()
        alpha = np.linalg.norm(v)
        v[0] += alpha if v[0] >= 0 else -alpha  # sign chosen to avoid cancellation
        nv = np.linalg.norm(v)
        if nv > 0:
            v /= nv
        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:])
        R[k + 1:, k] = 0
        vs.append(v)
    Q = np.eye(m, n)
    for k in range(n - 1, -1, -1):
        Q[k:] -= 2 * np.outer(vs[k], vs[k] @ Q[k:])
    return Q, R[:n]


def svd(A, tol=1e-15, max_sweeps=60):
    """Thin SVD by one-sided Jacobi (Hestenes), after a QR reduction if m > n.

    Columns are made mutually orthogonal by plane rotations; their norms are
    the singular values. Singular values come in decreasing order.
    """
    A = np.asarray(A, float)
    m, n = A.shape
    if m > n:
        Q, R = householder_qr(A)
        U, s, Vt = svd(R, tol, max_sweeps)
        return Q @ U, s, Vt
    W = A.T.copy()  # rows are the columns of A
    V = np.eye(n)
    tiny = np.finfo(float).eps * np.linalg.norm(A)
    for _ in range(max_sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                a, b, c = W[p] @ W[p], W[q] @ W[q], W[p] @ W[q]
                na, nb = np.sqrt(a), np.sqrt(b)
                # Columns at rounding level cannot be orthogonalized further.
                if abs(c) <= max(tol * n * na * nb, tiny * tiny):
                    continue
                rotated = True
                z = (b - a) / (2 * c)
                t = (1.0 if z >= 0 else -1.0) / (abs(z) + np.hypot(1.0, z))
                cs = 1 / np.hypot(1.0, t)
                sn = cs * t
                G = np.array([[cs, -sn], [sn, cs]])
                W[[p, q]] = G @ W[[p, q]]
                V[[p, q]] = G @ V[[p, q]]
        if not rotated:
            break
    else:
        raise np.linalg.LinAlgError("Jacobi SVD did not converge")
    s = np.linalg.norm(W, axis=1)
    order = np.argsort(-s, kind="stable")
    s, W, V = s[order], W[order], V[order]
    U = np.zeros((n, n))
    for i in range(n):
        u = W[i] / s[i] if s[i] > tiny else None
        if u is None:  # complete the basis for zero singular values
            for e in np.eye(n):
                u = e - U[:, :i] @ (U[:, :i].T @ e)
                u = u - U[:, :i] @ (U[:, :i].T @ u)
                if np.linalg.norm(u) > 0.5 / np.sqrt(n):
                    break
            u = u / np.linalg.norm(u)
        U[:, i] = u
    return U, s, V
