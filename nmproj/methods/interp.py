"""Polynomial interpolation in the Lagrange and Newton forms, and gap filling."""
import numpy as np

from . import tridiag


def lagrange(xn, yn, x):
    """Classical Lagrange form: sum of y_j l_j(x)."""
    xn, yn, x = (np.asarray(v, float) for v in (xn, yn, x))
    out = np.zeros(x.shape)
    for j in range(len(xn)):
        others = np.delete(xn, j)
        out += yn[j] * np.prod((x[..., None] - others) / (xn[j] - others), axis=-1)
    return out


def divided_differences(xn, yn):
    """Newton coefficients f[x0], f[x0,x1], ..., in O(n^2)."""
    c = np.array(yn, float)
    xn = np.asarray(xn, float)
    for k in range(1, len(xn)):
        c[k:] = (c[k:] - c[k - 1:-1]) / (xn[k:] - xn[:-k])
    return c


def newton(xn, c, x):
    """Nested evaluation of the Newton form."""
    x = np.asarray(x, float)
    out = np.full(x.shape, c[-1])
    for k in range(len(c) - 2, -1, -1):
        out = out * (x - xn[k]) + c[k]
    return out


def add_node(xn, c, x_new, y_new):
    """New coefficient for one more node, in O(n): the old ones do not change."""
    # f[x0..xn, x_new] = (y_new - p_n(x_new)) / prod (x_new - x_k).
    p = newton(xn, c, x_new)
    w = np.prod(x_new - np.asarray(xn, float))
    return np.r_[xn, x_new], np.r_[c, (y_new - p) / w]


def chebyshev_nodes(a, b, n):
    k = np.arange(n)
    return (a + b) / 2 + (b - a) / 2 * np.cos((2 * k + 1) * np.pi / (2 * n))


def error_estimate(xn, c, x_extra, y_extra, x):
    """|f(x) - p(x)| estimated with the next divided difference: f[x0..xn, x_extra] prod (x - x_k)."""
    _, c2 = add_node(xn, c, x_extra, y_extra)
    return np.abs(c2[-1] * np.prod(np.asarray(x, float)[..., None] - np.asarray(xn, float), axis=-1))


METHODS = ("hold", "linear", "cubic", "quintic", "septic", "natural spline", "not-a-knot spline")


def fill(t, x, valid, method, context=2.0):
    """Values at the missing samples, using valid samples around each hole.

    Polynomials use k = 2, 3, 4 samples on each side (degree 2k - 1). Splines use the valid samples within
    `context` seconds of the hole. Holes at the ends are left missing.
    """
    t, x, valid = np.asarray(t, float), np.asarray(x, float), np.asarray(valid, bool)
    out = np.where(valid, x, np.nan)
    k = np.flatnonzero(valid)
    for j in np.flatnonzero(np.diff(k) > 1):
        lo, hi = k[j], k[j + 1]
        tq = t[lo + 1:hi]
        if method == "hold":
            out[lo + 1:hi] = x[lo]
        elif method == "linear":
            out[lo + 1:hi] = x[lo] + (x[hi] - x[lo]) * (tq - t[lo]) / (t[hi] - t[lo])
        elif method in ("cubic", "quintic", "septic"):
            m = {"cubic": 2, "quintic": 3, "septic": 4}[method]
            left, right = k[max(0, j - m + 1):j + 1], k[j + 1:j + 1 + m]
            idx = np.r_[left, right]
            out[lo + 1:hi] = newton(t[idx], divided_differences(t[idx], x[idx]), tq)
        else:
            idx = k[(t[k] >= t[lo] - context) & (t[k] <= t[hi] + context)]
            if len(idx) < 4:
                idx = k[max(0, j - 1):j + 3]
            ends = "natural" if method == "natural spline" else "not-a-knot"
            a, b, c, d = tridiag.spline_system(t[idx], x[idx], ends)
            M = tridiag.moments(t[idx], tridiag.thomas(a, b, c, d), ends)
            out[lo + 1:hi] = tridiag.evaluate(t[idx], x[idx], M, tq)
    return out
