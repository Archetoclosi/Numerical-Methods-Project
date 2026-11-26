"""The exponential filter as the ODE tau y' = x(t) - y, integrated on irregular sample times.

Every method returns y at the sample times. x is known at the samples; methods that need x between samples use
linear interpolation, unless the true function is given (for order tests). Missing samples (NaN) are skipped:
the next step spans the hole, or the filter restarts if `restart_after` is exceeded.
"""
import numpy as np

METHODS = ("explicit Euler", "implicit Euler", "Heun", "RK4", "AB2", "exact, held input", "exact, linear input", "fixed alpha")


def stability(method, z):
    """Amplification factor R(z) for y' = lambda y, z = lambda h (for AB2 the largest root modulus)."""
    z = np.asarray(z, complex)
    if method == "explicit Euler":
        return np.abs(1 + z)
    if method == "implicit Euler":
        return np.abs(1 / (1 - z))
    if method == "Heun":
        return np.abs(1 + z + z**2 / 2)
    if method == "RK4":
        return np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
    if method == "AB2":  # r^2 - (1 + 3z/2) r + z/2 = 0
        b, c = 1 + 1.5 * z, 0.5 * z
        disc = np.sqrt(b * b - 4 * c)
        return np.maximum(np.abs((b + disc) / 2), np.abs((b - disc) / 2))
    if method.startswith("exact"):
        return np.abs(np.exp(z))
    raise ValueError(method)


def run(method, t, x, tau, true_x=None, alpha=0.5, restart_after=None):
    t, x = np.asarray(t, float), np.asarray(x, float)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    X = true_x if true_x is not None else (lambda s, a, b, xa, xb: xa + (xb - xa) * (s - a) / (b - a))
    f = lambda y, xv: (xv - y) / tau
    y, out, prev = None, np.full(len(t), np.nan), None   # prev: (t, x, f) of the step before, for AB2
    last = None
    for k in range(len(t)):
        if not np.isfinite(x[k]):
            continue
        if y is None or (restart_after is not None and t[k] - t[last] > restart_after):
            y, prev = x[k], None
        else:
            a, b, xa, xb = t[last], t[k], x[last], x[k]
            h = b - a
            xm = (lambda s: true_x(s)) if true_x is not None else (lambda s: X(s, a, b, xa, xb))
            if true_x is not None:
                xa, xb = true_x(a), true_x(b)
            if method == "explicit Euler":
                y = y + h * f(y, xa)
            elif method == "implicit Euler":
                y = (y + h / tau * xb) / (1 + h / tau)
            elif method == "Heun":
                p = y + h * f(y, xa)
                y = y + h / 2 * (f(y, xa) + f(p, xb))
            elif method == "RK4":
                xc = xm(a + h / 2)
                k1 = f(y, xa)
                k2 = f(y + h / 2 * k1, xc)
                k3 = f(y + h / 2 * k2, xc)
                k4 = f(y + h * k3, xb)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            elif method == "AB2":
                fa = f(y, xa)
                if prev is None:  # start with one Heun step
                    p = y + h * fa
                    y_new = y + h / 2 * (fa + f(p, xb))
                else:
                    r = h / (a - prev[0])
                    y_new = y + h * ((1 + r / 2) * fa - r / 2 * prev[1])
                prev = (a, fa)
                y = y_new
            elif method == "exact, held input":
                y = xb + (y - xb) * np.exp(-h / tau)
            elif method == "exact, linear input":
                # Same as x_b - s tau + (y - x_a + s tau) e^(-z), rewritten without cancellation for small z = h / tau.
                z = h / tau
                e = np.exp(-z)
                phi = z * z / 2 * (1 - z / 3 * (1 - z / 4 * (1 - z / 5))) if z < 1e-2 else z + np.expm1(-z)
                y = y * e + xa * (1 - e) + (xb - xa) / h * tau * phi
            else:
                y = y + alpha * (xb - y)
        out[k], last = y, k
    return out


def sine_response(t, tau, freq):
    """Exact y(t) for x = sin(2 pi f t), y(0) = 0."""
    w = 2 * np.pi * freq
    phi = np.arctan(w * tau)
    A = 1 / np.sqrt(1 + (w * tau) ** 2)
    return A * np.sin(w * np.asarray(t) - phi) + A * np.sin(phi) * np.exp(-np.asarray(t) / tau)
