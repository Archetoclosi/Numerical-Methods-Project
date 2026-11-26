"""Local least squares smoothing (Savitzky-Golay type) on irregular sample times."""
import numpy as np

from . import linalg, lsq


def local_fit(t, x, t0, degree, solver="qr", center=True):
    """Value at t0 of the polynomial of the given degree fitted to (t, x) by least squares.

    center=True uses (t - t0) / half-width as variable; False uses t as it is (seconds since the start),
    to show the conditioning problem.
    """
    t, x = np.asarray(t, float), np.asarray(x, float)
    if center:
        s = max(np.abs(t - t0).max(), 1e-12)
        u, u0 = (t - t0) / s, 0.0
    else:
        u, u0 = t, float(t0)
    V = np.vander(u, degree + 1, increasing=True)
    if solver == "normal":
        L = lsq.cholesky(V.T @ V)
        c = lsq.backward(L.T, lsq.forward(L, V.T @ x))
    elif solver == "qr":
        Q, R = linalg.householder_qr(V)
        c = lsq.backward(R, Q.T @ x)
    else:
        raise ValueError("solver must be normal or qr")
    return float(np.polyval(c[::-1], u0))


def smooth(t, x, width, degree=2, causal=False, solver="qr", center=True):
    """Smoothed series: at each sample, the local fit over the samples within the window.

    Centered windows use [t - w/2, t + w/2] and need to wait w/2; causal ones use [t - w, t] and evaluate the fit at the edge of their data.
    Missing samples are skipped and get no value. Windows with too few samples give NaN.
    """
    t, x = np.asarray(t, float), np.asarray(x, float)
    ok = np.isfinite(x)
    out = np.full(len(t), np.nan)
    for k in np.flatnonzero(ok):
        lo, hi = (t[k] - width, t[k]) if causal else (t[k] - width / 2, t[k] + width / 2)
        m = ok & (t >= lo) & (t <= hi)
        if m.sum() > degree + 1:
            try:
                out[k] = local_fit(t[m], x[m], t[k], degree, solver, center)
            except np.linalg.LinAlgError:
                pass
    return out


def delay(t, truth, series, max_lag=0.4, step=0.001):
    """Shift d (s) that minimizes the RMS of series(t) - truth(t - d) over the samples; positive means series lags.

    Uses only the samples of series, so the result is not tied to the sampling grid. NaN if fewer than 10 samples are finite,
    or if the best shift is at the edge of the search (the delay may be larger). A best alignment, which can confuse a change
    of gain with a shift; not the waiting time of a centered window.
    """
    t, series = np.asarray(t, float), np.asarray(series, float)
    ok = np.isfinite(series) & (t > t[0] + max_lag)
    if ok.sum() < 10:
        return np.nan
    shifts = np.arange(-max_lag, max_lag + step / 2, step)
    cost = [np.mean((series[ok] - truth(t[ok] - d)) ** 2) for d in shifts]
    k = int(np.argmin(cost))
    return np.nan if k in (0, len(shifts) - 1) else float(shifts[k])


def window_weights(t, width, degree=2, causal=False):
    """Rows of the linear map x -> smoothed x: for each sample k with output, (indices, weights). Uses centered time."""
    t = np.asarray(t, float)
    out = {}
    for k in range(len(t)):
        lo, hi = (t[k] - width, t[k]) if causal else (t[k] - width / 2, t[k] + width / 2)
        idx = np.flatnonzero((t >= lo) & (t <= hi))
        if len(idx) > degree + 1:
            u = (t[idx] - t[k]) / max(np.abs(t[idx] - t[k]).max(), 1e-12)
            V = np.vander(u, degree + 1, increasing=True)
            out[k] = (idx, np.linalg.pinv(V)[0])
    return out
