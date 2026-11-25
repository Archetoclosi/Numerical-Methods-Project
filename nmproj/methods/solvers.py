"""Nonlinear least squares solvers for the pose, with one common interface.

solve(name, problem, theta0) returns a Result with the history of the iterates.
Evaluations of F (residuals) and J are counted by the Objective.
"""
from dataclasses import dataclass, field

import numpy as np

from ..problems import camera
from . import lsq

TOL, MAX_ITER, MIN_DEPTH = 1e-8, 1000, 1.0
ADAM_RATE = 10.0  # px, in scaled variables; tuned by experiments/a4_tune.py on separate problems


class Objective:
    """F(theta) = 1/2 sum w_i r_i^2. Counts evaluations. F is infinite if a point is closer than MIN_DEPTH."""

    def __init__(self, X, u, K, weights=None):
        self.X, self.u, self.K = X, u, K
        self.sw = None if weights is None else np.sqrt(np.repeat(weights, 2))
        self.n_f = self.n_j = 0

    def r(self, theta):
        self.n_f += 1
        if not np.isfinite(theta).all() or np.linalg.norm(theta[:3]) > 1e3:
            return None
        if camera.transform(theta, self.X)[:, 2].min() < MIN_DEPTH:
            return None
        r = camera.residuals(theta, self.X, self.u, self.K)
        return r if self.sw is None else self.sw * r

    def jac(self, theta):
        self.n_j += 1
        J = camera.jacobian(theta, self.X, self.K)
        return J if self.sw is None else self.sw[:, None] * J

    def value(self, theta):
        r = self.r(theta)
        return np.inf if r is None else 0.5 * float(r @ r)


@dataclass
class Result:
    theta: np.ndarray
    status: str                      # converged, max_iter, diverged, stalled
    iterations: int
    n_f: int
    n_j: int
    history: dict = field(repr=False, default_factory=dict)
    wolfe_missed: int = 0            # steps that only satisfy the decrease condition


class _Log:
    def __init__(self, D):
        self.D = D
        self.h = {"theta": [], "F": [], "grad": [], "step": []}

    def add(self, theta, F, g, step):
        gn = float(np.linalg.norm(g / self.D))
        for k, v in (("theta", theta.copy()), ("F", float(F)), ("grad", gn),
                     ("step", float(np.linalg.norm(self.D * step)))):
            self.h[k].append(v)
        return gn


def _finish(obj, theta, status, k, log, missed=0):
    return Result(theta, status, k, obj.n_f, obj.n_j, log.h, missed)


def _prepare(obj, theta0):
    theta = np.array(theta0, float)
    r = obj.r(theta)
    if r is None:
        return theta, None, None, None, None
    J = obj.jac(theta)
    D = np.maximum(np.linalg.norm(J, axis=0), 1e-12)
    return theta, r, J, D, _Log(D)


def gauss_newton(obj, theta0, tol=TOL, max_iter=MAX_ITER):
    """Full steps, no safeguard."""
    theta, r, J, D, log = _prepare(obj, theta0)
    if r is None:
        return Result(theta, "diverged", 0, obj.n_f, obj.n_j, {})
    step = np.zeros(6)
    for k in range(max_iter + 1):
        g = J.T @ r
        if log.add(theta, 0.5 * r @ r, g, step) <= tol:
            return _finish(obj, theta, "converged", k, log)
        if k == max_iter:
            break
        try:
            step = lsq.step_cholesky(J, r)
        except np.linalg.LinAlgError:
            return _finish(obj, theta, "diverged", k, log)
        theta = theta + step
        r = obj.r(theta)
        if r is None:
            return _finish(obj, theta, "diverged", k + 1, log)
        J = obj.jac(theta)
    return _finish(obj, theta, "max_iter", max_iter, log)


def levenberg_marquardt(obj, theta0, tol=TOL, max_iter=MAX_ITER, shrink=None):
    """Marquardt scaling, Nielsen's update of the damping (or a fixed factor on success, if given)."""
    theta, r, J, D, log = _prepare(obj, theta0)
    if r is None:
        return Result(theta, "diverged", 0, obj.n_f, obj.n_j, {})
    lam, nu, F, step, moved = 1e-3, 2.0, 0.5 * r @ r, np.zeros(6), True
    for k in range(max_iter + 1):
        g = J.T @ r
        if log.add(theta, F, g, step) <= tol:
            return _finish(obj, theta, "converged", k, log)
        if k == max_iter:
            break
        d = np.sqrt(lam) * np.linalg.norm(J, axis=0)
        try:
            h = lsq.step_cholesky(np.vstack([J, np.diag(d)]), np.r_[r, np.zeros(6)])
        except np.linalg.LinAlgError:
            lam, nu, step = lam * nu, 2 * nu, np.zeros(6)
            continue
        rn = obj.r(theta + h)
        Fn = np.inf if rn is None else 0.5 * rn @ rn
        predicted = 0.5 * float(h @ (d * d * h - g))
        # Near the minimum F is flat to rounding: accept steps that do not raise it beyond that.
        slack = 1000 * np.finfo(float).eps * F
        if Fn <= F + slack and predicted > 0:
            rho = (F - Fn) / predicted
            theta, r, F, step = theta + h, rn, Fn, h
            J = obj.jac(theta)
            if shrink is not None:
                lam *= shrink
            else:
                lam *= max(1 / 3, 1 - (2 * min(rho, 1.0) - 1) ** 3) if rho > 0 else 1.0
            nu = 2.0
        else:
            lam, nu, step = lam * nu, 2 * nu, np.zeros(6)
            if lam > 1e20:
                return _finish(obj, theta, "stalled", k, log)
    return _finish(obj, theta, "max_iter", max_iter, log)


class _Scaled:
    """F along scaled variables phi = D theta; the gradient is computed only when asked for."""

    def __init__(self, obj, D):
        self.obj, self.D = obj, D

    def f(self, phi):
        theta = phi / self.D
        r = self.obj.r(theta)
        return (np.inf, None) if r is None else (0.5 * float(r @ r), r)

    def grad(self, phi, r):
        return (self.obj.jac(phi / self.D).T @ r) / self.D


def wolfe(s, phi, F, g, p, a0, c1=1e-4, c2=0.1, max_eval=25):
    """Strong Wolfe line search by bracketing and safeguarded interpolation.

    Returns (step, F, gradient, satisfied) or None. satisfied is False for a fallback step that
    lowers F enough but misses the curvature condition. Near the minimum F carries no information
    below the slack, and the slope decides.
    """
    d0 = float(g @ p)
    lo, Flo, dlo, hi, Fhi = 0.0, F, d0, None, None
    a, best = a0, None
    slack = 1000 * np.finfo(float).eps * abs(F)
    for _ in range(max_eval):
        Fa, r = s.f(phi + a * p)
        if not np.isfinite(Fa) or Fa > F + c1 * a * d0 + slack or (hi is not None and Fa > Flo + slack):
            hi, Fhi = a, Fa
        else:
            ga = s.grad(phi + a * p, r)
            da = float(ga @ p)
            if abs(da) <= -c2 * d0:
                return a, Fa, ga, True
            best = (a, Fa, ga, False)
            if da >= 0:
                hi, Fhi = a, Fa
            else:
                lo, Flo, dlo = a, Fa, da
        if hi is None:
            a = 4 * a
            continue
        w = hi - lo
        a = lo + 0.5 * w
        if Fhi is not None and np.isfinite(Fhi):
            denom = 2 * (Fhi - Flo - dlo * w)
            if denom > 0:
                a = lo + np.clip(-dlo * w * w / denom, 0.1 * w, 0.9 * w)
        if abs(w) < 1e-14 * max(1.0, hi):
            break
    return best


def beta_fr(g, g_old):
    return float(g @ g) / float(g_old @ g_old)


def beta_pr(g, g_old):
    return max(0.0, float(g @ (g - g_old)) / float(g_old @ g_old))


def _first_order(beta, restart=None):
    """beta None is gradient descent; restart: steps between forced restarts."""
    def run(obj, theta0, tol=TOL, max_iter=MAX_ITER, scaled=True, restart=restart, c2=0.1):
        theta, r, J, D, log = _prepare(obj, theta0)
        if r is None:
            return Result(theta, "diverged", 0, obj.n_f, obj.n_j, {})
        S = D if scaled else np.ones(6)
        s = _Scaled(obj, S)
        phi, F, g = S * theta, 0.5 * float(r @ r), (J.T @ r) / S
        p_old = g_old = None
        step, a, missed = np.zeros(6), None, 0
        for k in range(max_iter + 1):
            if log.add(phi / S, F, g * S, step) <= tol:
                return _finish(obj, phi / S, "converged", k, log, missed)
            if k == max_iter:
                break
            p = -g
            if beta is not None and g_old is not None and not (restart and k % restart == 0):
                p = p + beta(g, g_old) * p_old
                if g @ p >= -1e-3 * np.linalg.norm(g) * np.linalg.norm(p):  # not a descent direction
                    p = -g
            if a is None:
                a0 = min(1.0, 2 * F / max(float(g @ g), 1e-300))
            else:  # same first-order decrease as the last step
                a0 = min(a * slope / float(g @ p), 10 * a)
            res = wolfe(s, phi, F, g, p, a0, c2=c2)
            if (res is None or not res[3]) and not np.array_equal(p, -g):
                again = wolfe(s, phi, F, g, -g, a0, c2=c2)
                if again is not None:
                    p, res = -g, again
            if res is None:
                return _finish(obj, phi / S, "stalled", k, log, missed)
            a, Fn, gn, satisfied = res
            missed += not satisfied
            slope = float(g @ p)
            step = a * p / S
            p_old, g_old = p, g
            phi, F, g = phi + a * p, Fn, gn
        return _finish(obj, phi / S, "max_iter", max_iter, log, missed)
    return run


RESTART = 6  # the number of unknowns
gradient_descent = _first_order(None)
cg_fr = _first_order(beta_fr, RESTART)
cg_pr = _first_order(beta_pr, RESTART)


def adam(obj, theta0, tol=TOL, max_iter=MAX_ITER, rate=None, scaled=True, b1=0.9, b2=0.999, eps=1e-8):
    rate = ADAM_RATE if rate is None else rate
    theta, r, J, D, log = _prepare(obj, theta0)
    if r is None:
        return Result(theta, "diverged", 0, obj.n_f, obj.n_j, {})
    S = D if scaled else np.ones(6)
    phi, m, v, step = S * theta, np.zeros(6), np.zeros(6), np.zeros(6)
    for k in range(max_iter + 1):
        g = (J.T @ r) / S
        if log.add(phi / S, 0.5 * r @ r, g * S, step) <= tol:
            return _finish(obj, phi / S, "converged", k, log)
        if k == max_iter:
            break
        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g
        d = -rate * (m / (1 - b1 ** (k + 1))) / (np.sqrt(v / (1 - b2 ** (k + 1))) + eps)
        step, phi = d / S, phi + d
        r = obj.r(phi / S)
        if r is None:
            return _finish(obj, phi / S, "diverged", k + 1, log)
        J = obj.jac(phi / S)
    return _finish(obj, phi / S, "max_iter", max_iter, log)


SOLVERS = {"gn": gauss_newton, "lm": levenberg_marquardt, "gd": gradient_descent,
           "fr": cg_fr, "pr": cg_pr, "adam": adam}


def solve(name, X, u, K, theta0, weights=None, **kw):
    return SOLVERS[name](Objective(X, u, K, weights), theta0, **kw)


def perturb(theta, rng, degrees, translation=0.1):
    """Start at a given rotation angle from theta, translation off by up to a fraction of the distance."""
    from scipy.spatial.transform import Rotation
    a = rng.standard_normal(3)
    R = Rotation.from_rotvec(np.radians(degrees) * a / np.linalg.norm(a)) * Rotation.from_rotvec(theta[:3])
    b = rng.standard_normal(3)
    t = theta[3:] + translation * rng.uniform() * theta[5] * b / np.linalg.norm(b)
    return np.r_[R.as_rotvec(), t]
