"""The distraction index: time spent looking away, from the yaw over time."""
import numpy as np

from . import interp, quadrature, tridiag

THRESHOLD, WIDTH, ROUNDING = 20.0, 3.0, 1.0  # degrees


def away(theta, threshold=THRESHOLD, width=WIDTH, rounding=ROUNDING):
    """Smooth 0-to-1 measure of looking away: a logistic of |yaw|.

    |yaw| has a corner at 0, which costs high-order quadrature its order (B5); sqrt(yaw^2 + rounding^2) removes it.
    rounding = 0 gives the plain |yaw|.
    """
    th = np.asarray(theta, float)
    z = (np.sqrt(th * th + rounding * rounding) - threshold) / width
    return 0.5 * (1 + np.tanh(z / 2))


def spline_function(t, x):
    """The natural cubic spline through the samples, as a function."""
    a, b, c, d = tridiag.spline_system(t, x)
    M = tridiag.moments(t, tridiag.thomas(a, b, c, d))
    return lambda s: tridiag.evaluate(t, x, M, s)


def rate(t, theta, rule="trapezoid", gaps="ignore", valid=None, tol=1e-6):
    """D / T: integral of away(theta) over the time covered, divided by that time.

    gaps: "ignore" integrates only over intervals between consecutive valid samples; "linear" fills inner holes by linear
    interpolation (holes at the ends stay missing); "away" counts holes as looking away (g = 1 inside them), including
    those at the start and end of the window, which spans t[0] to t[-1]. rule: trapezoid, simpson, romberg or
    adaptive (the last two on the spline through the samples, one piece per run of valid samples; adaptive Simpson
    starts at every knot and Romberg tests its tolerance only once its step is below the mean knot spacing).
    """
    t, theta = np.asarray(t, float), np.asarray(theta, float)
    valid = np.isfinite(theta) if valid is None else np.asarray(valid, bool) & np.isfinite(theta)
    if gaps == "linear":
        theta = interp.fill(t, theta, valid, "linear")
        valid = np.isfinite(theta)
    total, covered = 0.0, 0.0
    k = np.flatnonzero(valid)
    runs = np.split(k, np.flatnonzero(np.diff(k) > 1) + 1)
    for r in runs:
        if len(r) < 2:
            continue
        tt, gg = t[r], away(theta[r])
        if rule == "trapezoid":
            total += quadrature.trapezoid(tt, gg)
        elif rule == "simpson":
            total += quadrature.simpson(tt, gg)
        elif len(r) >= 4:
            S = spline_function(tt, theta[r])
            fn = lambda s: away(S(s))
            if rule == "romberg":
                total += quadrature.romberg(fn, tt[0], tt[-1], 18, tol, min_level=int(np.ceil(np.log2(len(r) - 1))) + 1)[0]
            else:
                total += quadrature.adaptive_simpson(fn, tt[0], tt[-1], tol * (tt[-1] - tt[0]), breaks=tt)[0]
        else:
            total += quadrature.trapezoid(tt, gg)
        covered += tt[-1] - tt[0]
    if gaps == "away":
        if len(k) == 0:
            return 1.0 if len(t) > 1 and t[-1] > t[0] else np.nan
        holes = sum(t[b[0]] - t[a[-1]] for a, b in zip(runs, runs[1:])) + (t[k[0]] - t[0]) + (t[-1] - t[k[-1]])
        total, covered = total + holes, covered + holes
    return total / covered if covered > 0 else np.nan
