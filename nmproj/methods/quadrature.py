"""Quadrature on samples (trapezoid, Simpson on irregular steps) and on functions (Romberg, adaptive Simpson)."""
import numpy as np


def trapezoid(t, f):
    t, f = np.asarray(t, float), np.asarray(f, float)
    return float(np.sum(np.diff(t) * (f[1:] + f[:-1]) / 2))


def simpson(t, f):
    """Composite Simpson on irregular samples: the parabola through each pair of intervals, integrated exactly.

    With an odd number of intervals the last one uses the parabola through the last three samples.
    """
    t, f = np.asarray(t, float), np.asarray(f, float)
    n = len(t) - 1
    if n < 2:
        return trapezoid(t, f)
    h = np.diff(t)
    m = n - n % 2
    h0, h1 = h[0:m:2], h[1:m:2]
    f0, f1, f2 = f[0:m:2], f[1:m + 1:2], f[2:m + 1:2]
    s = (h0 + h1) / 6 * ((2 - h1 / h0) * f0 + (h0 + h1) ** 2 / (h0 * h1) * f1 + (2 - h0 / h1) * f2)
    total = float(np.sum(s))
    if n % 2:
        a, b = h[-2], h[-1]
        total += float(f[-1] * (2 * b * b + 3 * a * b) / (6 * (a + b)) + f[-2] * (b * b + 3 * a * b) / (6 * a) - f[-3] * b**3 / (6 * a * (a + b)))
    return total


class Counted:
    """Wraps a function and counts its evaluations (vectorized calls count every point)."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        x = np.asarray(x, float)
        self.n += x.size
        return self.f(x)


def romberg(f, a, b, levels=12, tol=0.0, min_level=1):
    """Romberg table from trapezoids on 1, 2, 4, ... intervals. Returns (estimate, table rows of the diagonal, evaluations).

    The tolerance is tested only from level min_level on: two coarse levels can agree while both miss what lies between their points."""
    f = Counted(f)
    h = b - a
    R = [[h / 2 * float(f(a) + f(b))]]
    for k in range(1, levels):
        h /= 2
        x = a + h * np.arange(1, 2**k, 2)
        row = [R[-1][0] / 2 + h * float(np.sum(f(x)))]
        for j in range(1, k + 1):
            row.append(row[j - 1] + (row[j - 1] - R[-1][j - 1]) / (4**j - 1))
        R.append(row)
        if tol and k >= min_level and abs(R[-1][-1] - R[-2][-1]) <= tol * max(abs(R[-1][-1]), 1e-300):
            break
    return R[-1][-1], [r[-1] for r in R], f.n


def adaptive_simpson(f, a, b, tol=1e-8, max_depth=50, breaks=None):
    """Adaptive Simpson with Richardson correction; tol is absolute. Returns (estimate, evaluations).

    The local test only sees the points it has sampled, so a feature between them can go unnoticed. breaks (increasing, from a to b)
    starts one adaptive integration per piece, each with a share of tol proportional to its length; for a spline, its knots."""
    if breaks is not None:
        breaks = np.asarray(breaks, float)
        parts = [adaptive_simpson(f, x, y, tol * (y - x) / (b - a), max_depth) for x, y in zip(breaks, breaks[1:])]
        return float(sum(p[0] for p in parts)), int(sum(p[1] for p in parts))
    f = Counted(f)

    def simp(a, fa, b, fb):
        m = (a + b) / 2
        fm = float(f(m))
        return m, fm, (b - a) / 6 * (fa + 4 * fm + fb)

    def go(a, fa, b, fb, m, fm, whole, tol, depth):
        lm, flm, left = simp(a, fa, m, fm)
        rm, frm, right = simp(m, fm, b, fb)
        if depth >= max_depth or abs(left + right - whole) <= 15 * tol:
            return left + right + (left + right - whole) / 15
        return go(a, fa, m, fm, lm, flm, left, tol / 2, depth + 1) + go(m, fm, b, fb, rm, frm, right, tol / 2, depth + 1)

    fa, fb = float(f(a)), float(f(b))
    m, fm, whole = simp(a, fa, b, fb)
    return go(a, fa, b, fb, m, fm, whole, tol, 0), f.n
