"""Tests added after the reviews: each one pins down what a method is, not only that it works."""
from fractions import Fraction
from math import factorial

import cv2
import numpy as np
import pytest
from scipy.optimize import least_squares, minimize

from nmproj.methods import dlt, linalg, lsq, reliability as rel, robust, solvers
from nmproj.problems import camera, face_model, synthetic
from nmproj.problems.metrics import rotation_error_deg

MODEL, K = face_model.load(), camera.default_intrinsics()


def make(seed, start=15, **kw):
    rng = np.random.default_rng(seed)
    p = synthetic.generate(MODEL, K, rng, synthetic.sample_pose(rng, yaw=45), **kw)
    return p, solvers.perturb(p.theta, rng, start)


# --- geometry

@pytest.mark.parametrize("t", [1e-6, 0.1, 0.25, 0.299, 0.301, 1.0])
def test_rodrigues_coefficients_are_accurate(t):
    c = float(sum(Fraction((-1) ** k) * Fraction(t) ** (2 * k) / factorial(2 * k + 3) for k in range(25)))
    b = float(sum(Fraction((-1) ** k) * Fraction(t) ** (2 * k) / factorial(2 * k + 2) for k in range(25)))
    _, b2, c2 = camera._coefficients(np.array([t, 0, 0]))
    assert abs(b2 / b - 1) < 1e-14 and abs(c2 / c - 1) < 1e-13


def test_jacobian_with_skew():
    Ks = K.copy()
    Ks[0, 1] = 17.0
    th, X = np.r_[0.3, -0.5, 0.2, 2, -1, 60], MODEL.points("medium")
    f = lambda t: camera.residuals(t, X, np.zeros((30, 2)), Ks)
    D = np.column_stack([(f(th + 1e-6 * e) - f(th - 1e-6 * e)) / 2e-6 for e in np.eye(6)])
    assert np.linalg.norm(D - camera.jacobian(th, X, Ks)) / np.linalg.norm(D) < 1e-8


def test_outliers_have_the_declared_size_and_place():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        p = synthetic.generate(MODEL, K, rng, subset="large", outlier_fraction=0.2)
        d = np.linalg.norm(camera.residuals(p.theta, p.X, p.u, K).reshape(-1, 2), axis=1)[p.is_outlier]
        assert d.min() > 19.9 and d.max() < 80.1 and np.ptp(d) > 10
        p = synthetic.generate(MODEL, K, rng, subset="large", outlier_fraction=0.2, outlier_mode="clustered")
        clean = camera.project(p.theta, p.X, K)
        center = clean[p.is_outlier].mean(axis=0)
        dist = np.linalg.norm(clean - center, axis=1)
        assert dist[p.is_outlier].mean() < 0.75 * dist[~p.is_outlier].mean()
        shift = (p.u - clean)[p.is_outlier]
        assert np.abs(shift - shift.mean(axis=0)).max() < 10


def test_perturb_moves_the_translation_within_bounds():
    p, _ = make(0)
    d = [np.linalg.norm(solvers.perturb(p.theta, np.random.default_rng(s), 10, 0.5)[3:] - p.theta[3:]) / p.theta[5] for s in range(200)]
    assert max(d) <= 0.5 and max(d) > 0.4 and np.median(d) > 0.15


# --- linear algebra

def test_qr_and_svd_steps_keep_the_digits_that_cholesky_loses():
    rng = np.random.default_rng(0)
    J, r = lsq.random_problem(rng, 60, 1e6, 0.0)
    ref = lsq.exact(J, r)
    e = {m: np.linalg.norm(f(J, r) - ref) / np.linalg.norm(ref) for m, f in lsq.METHODS.items()}
    assert e["qr"] < 1e-9 and e["svd"] < 1e-9 and e["cholesky"] > 1e-7


def test_svd_reports_a_zero_singular_value():
    # A zero column: QR divides by zero, SVD must report the zero singular value.
    J = np.random.default_rng(0).standard_normal((20, 6))
    J[:, 3] = 0
    assert linalg.svd(J)[1][-1] < 1e-14


def test_step_methods_use_their_own_factorization(monkeypatch):
    J, r = lsq.random_problem(np.random.default_rng(0), 20, 10, 0.1)
    for method, module, name in (("qr", linalg, "householder_qr"), ("svd", linalg, "svd"), ("cholesky", lsq, "cholesky")):
        calls = []
        original = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, _o=original, **k: (calls.append(1), _o(*a, **k))[1])
        lsq.METHODS[method](J, r)
        monkeypatch.undo()
        assert calls, method


def test_householder_avoids_cancellation():
    A = np.array([[1.0, 1.0], [1e-9, 1.0], [1e-9, 2.0]])
    Q, R = linalg.householder_qr(A)
    assert np.linalg.norm(Q.T @ Q - np.eye(2)) < 1e-14
    assert np.linalg.norm(Q @ R - A) < 1e-15 * 10


# --- DLT, against an independent implementation with LAPACK

def reference_dlt(X, x, K):
    """Textbook DLT on calibrated coordinates, no normalization."""
    y = (np.linalg.inv(K) @ np.column_stack([x, np.ones(len(x))]).T).T[:, :2]
    rows = []
    for (a, b, c), (u, v) in zip(X, y):
        h = [a, b, c, 1]
        rows += [h + [0] * 4 + [-u * t for t in h], [0] * 4 + h + [-v * t for t in h]]
    P = np.linalg.svd(np.array(rows, float))[2][-1].reshape(3, 4)
    if (np.column_stack([X, np.ones(len(X))]) @ P[2]).mean() < 0:
        P = -P
    U, s, Vt = np.linalg.svd(P[:, :3])
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt, P[:, 3] / s.mean()


def test_dlt_matches_an_independent_implementation_with_noise():
    for seed in range(10):
        p, _ = make(seed, sigma=1.0)
        R, t = reference_dlt(p.X, p.u, K)
        e = dlt.solve(p.X, p.u, K, "calibrated").theta
        assert np.allclose(camera.rodrigues(e[:3]), R, atol=1e-8) and np.allclose(e[3:], t, rtol=1e-7)


def test_dlt_matrix_is_built_from_the_declared_coordinates():
    p, _ = make(3)
    for v, (use_k, norm) in dlt.VARIANTS.items():
        assert v == ("calibrated" if use_k else "pixel") + ("_hartley" if norm else "")
        A = dlt.solve(p.X, p.u, K, v).A
        H = A[0::2, :3]
        assert np.allclose(A[0::2, 3], 1)
        if norm:
            assert np.allclose(H.mean(axis=0), 0, atol=1e-12)
            assert np.isclose(np.linalg.norm(H, axis=1).mean(), np.sqrt(3))
        else:
            assert np.allclose(H, p.X)
        x = -A[0::2, 11]
        assert np.allclose(x, p.u[:, 0]) if v == "pixel" else np.abs(x).max() < 5


def test_kappa_is_first_over_eleventh():
    e = dlt.solve(*(lambda p: (p.X, p.u))(make(4, sigma=1.0)[0]), K, "pixel_hartley")
    s = np.linalg.svd(e.A, compute_uv=False)
    assert np.isclose(e.kappa, s[0] / s[10])


# --- solvers

def test_objective_weights_and_counts():
    p, t0 = make(5, sigma=1.0)
    w = np.linspace(0.1, 2, len(p.X))
    o = solvers.Objective(p.X, p.u, K, w)
    r = camera.residuals(t0, p.X, p.u, K).reshape(-1, 2)
    assert np.isclose(o.value(t0), 0.5 * (w * (r**2).sum(axis=1)).sum())
    J = o.jac(t0)
    f = lambda t: o.r(t)
    D = np.column_stack([(f(t0 + 1e-6 * e) - f(t0 - 1e-6 * e)) / 2e-6 for e in np.eye(6)])
    assert np.allclose(J, D, rtol=1e-5, atol=1e-4)
    assert (o.n_f, o.n_j) == (13, 1)


def test_recorded_gradient_is_the_scaled_one():
    p, t0 = make(6, sigma=1.0)
    J, r = camera.jacobian(t0, p.X, K), camera.residuals(t0, p.X, p.u, K)
    g = np.linalg.norm(J.T @ r / np.linalg.norm(J, axis=0))
    for n in solvers.SOLVERS:
        assert np.isclose(solvers.solve(n, p.X, p.u, K, t0).history["grad"][0], g)


def test_gn_step_is_the_least_squares_step():
    p, t0 = make(7, sigma=1.0)
    T = solvers.solve("gn", p.X, p.u, K, t0).history["theta"]
    J, r = camera.jacobian(t0, p.X, K), camera.residuals(t0, p.X, p.u, K)
    assert np.allclose(T[1] - T[0], np.linalg.lstsq(J, -r, rcond=None)[0], rtol=1e-9)


def reference_lm(p, theta, steps):
    """Accepted LM iterates written independently: scaled damping 1e-3 and Nielsen's update."""
    lam, nu, out = 1e-3, 2.0, [theta]
    cost = lambda t: 0.5 * np.sum(camera.residuals(t, p.X, p.u, K) ** 2)
    for _ in range(steps):
        J, r = camera.jacobian(theta, p.X, K), camera.residuals(theta, p.X, p.u, K)
        A = J.T @ J
        h = np.linalg.solve(A + lam * np.diag(np.diag(A)), -J.T @ r)
        gain = 0.5 * r @ r - 0.5 * np.sum((r + J @ h) ** 2)
        F, Fn = cost(theta), cost(theta + h)
        if Fn < F:
            theta = theta + h
            out.append(theta)
            lam, nu = lam * max(1 / 3, 1 - (2 * min((F - Fn) / gain, 1) - 1) ** 3), 2.0
        else:
            lam, nu = lam * nu, nu * 2
    return out


@pytest.mark.parametrize("start", [15, 100, 140])
def test_lm_matches_an_independent_implementation(start):
    for seed in range(4):
        p, t0 = make(seed, start, sigma=1.0)
        ref = reference_lm(p, t0, 12)
        T = [t for i, t in enumerate(solvers.solve("lm", p.X, p.u, K, t0).history["theta"]) if i == 0 or solvers.solve("lm", p.X, p.u, K, t0).history["step"][i] > 0]
        n = min(len(ref), len(T), 5)
        assert n >= 2
        for a, b in zip(ref[:n], T[:n]):
            assert np.allclose(a, b, rtol=1e-6, atol=1e-6)


def test_lm_is_invariant_to_units():
    p, t0 = make(8, 60, sigma=1.0)
    a = solvers.solve("lm", p.X, p.u, K, t0)
    S = np.r_[1, 1, 1, 10, 10, 10]
    b = solvers.solve("lm", 10 * p.X, p.u, K, S * t0)
    assert a.iterations == b.iterations and np.allclose(S * a.theta, b.theta, rtol=1e-7)


def test_lm_recovers_from_starts_where_gn_diverges():
    gn = lm = 0
    for seed in range(20):
        p, t0 = make(seed, 140)
        gn += solvers.solve("gn", p.X, p.u, K, t0).status == "converged"
        lm += rotation_error_deg(solvers.solve("lm", p.X, p.u, K, t0).theta[:3], p.theta[:3]) < 1e-3
    assert lm >= 18 and gn <= 15


class Quadratic:
    """Stands in for _Scaled on F = 1/2 x^T A x."""

    def __init__(self, A):
        self.A = A

    def f(self, x):
        return 0.5 * float(x @ self.A @ x), x

    def grad(self, x, r):
        return self.A @ x


@pytest.mark.parametrize("a0", [1e-6, 0.01, 1.0, 100.0])
@pytest.mark.parametrize("c2", [0.1, 0.4])
def test_line_search_satisfies_strong_wolfe(a0, c2):
    A = np.diag([1.0, 30.0])
    s, x = Quadratic(A), np.array([1.0, 1.0])
    g = A @ x
    a, F, gn, ok = solvers.wolfe(s, x, s.f(x)[0], g, -g, a0, c2=c2)
    assert ok and F <= s.f(x)[0] - 1e-4 * a * g @ g + 1e-12
    assert abs(gn @ -g) <= c2 * g @ g and np.allclose(gn, A @ (x - a * g))


def test_default_curvature_constant_is_strict():
    A = np.diag([1.0, 1.0])
    s, x = Quadratic(A), np.array([1.0, 0.0])
    a, _, gn, ok = solvers.wolfe(s, x, 0.5, x, -x, 0.5)  # a = 0.5 leaves half of the slope
    assert ok and abs(gn @ x) <= 0.1


def test_line_search_says_when_it_fails():
    s, x = Quadratic(np.eye(1)), np.ones(1)
    a, F, g, ok = solvers.wolfe(s, x, 0.5, x, -x, 1e-8, max_eval=1)
    assert not ok


def test_published_runs_never_miss_wolfe():
    for seed in range(10):
        p, t0 = make(seed, 60, sigma=1.0)
        for n in ("gd", "fr", "pr"):
            assert solvers.solve(n, p.X, p.u, K, t0).wolfe_missed == 0


def test_cg_betas():
    g, h = np.array([1.0, 2.0]), np.array([3.0, -1.0])
    assert np.isclose(solvers.beta_fr(g, h), 5 / 10)
    assert np.isclose(solvers.beta_pr(g, h), (1 * -2 + 2 * 3) / 10)
    assert solvers.beta_pr(h, 2 * h) == 0


@pytest.mark.parametrize("name,beta", [("gd", lambda g, h: 0.0), ("fr", lambda g, h: g @ g / (h @ h)),
                                       ("pr", lambda g, h: max(0.0, g @ (g - h) / (h @ h)))])
def test_directions_follow_the_recurrence(name, beta):
    p, t0 = make(9, sigma=1.0)
    T = solvers.solve(name, p.X, p.u, K, t0).history["theta"]
    D = np.linalg.norm(camera.jacobian(t0, p.X, K), axis=0)
    G = [camera.jacobian(t, p.X, K).T @ camera.residuals(t, p.X, p.u, K) / D for t in T[:12]]
    d = -G[0]
    for k in range(10):
        step = D * (T[k + 1] - T[k])
        cos = step @ d / np.linalg.norm(step) / np.linalg.norm(d)
        assert cos > 1 - 1e-6, (name, k)
        new = -G[k + 1]
        if (k + 1) % solvers.RESTART:
            new = new + beta(G[k + 1], G[k]) * d
        d = new if G[k + 1] @ new < -1e-3 * np.linalg.norm(G[k + 1]) * np.linalg.norm(new) else -G[k + 1]


def test_adam_matches_the_published_recurrence():
    p, t0 = make(10, sigma=1.0)
    T = solvers.solve("adam", p.X, p.u, K, t0, rate=2.0, max_iter=15).history["theta"]
    D = np.linalg.norm(camera.jacobian(t0, p.X, K), axis=0)
    phi, m, v = D * t0, np.zeros(6), np.zeros(6)
    for t in range(1, 16):
        g = camera.jacobian(phi / D, p.X, K).T @ camera.residuals(phi / D, p.X, p.u, K) / D
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        phi = phi - 2.0 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        assert np.allclose(T[t], phi / D, rtol=1e-9)


def test_raw_variables_are_really_raw():
    p, t0 = make(11)
    T = solvers.solve("gd", p.X, p.u, K, t0, scaled=False, max_iter=3).history["theta"]
    g = camera.jacobian(t0, p.X, K).T @ camera.residuals(t0, p.X, p.u, K)
    s = T[1] - T[0]
    assert -s @ g / np.linalg.norm(s) / np.linalg.norm(g) > 1 - 1e-9


def test_lm_against_scipy():
    for seed in range(10):
        p, t0 = make(seed, 40, sigma=2.0)
        ref = least_squares(lambda t: camera.residuals(t, p.X, p.u, K), t0, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
        assert rotation_error_deg(solvers.solve("lm", p.X, p.u, K, t0).theta[:3], ref.x[:3]) < 1e-5


# --- robust

@pytest.mark.parametrize("loss", ["huber", "tukey"])
def test_irls_reaches_a_stationary_point_of_the_loss(loss):
    for seed in range(6):
        p, t0 = make(seed, 5, sigma=1.0, outlier_fraction=0.15)
        r = robust.solve(loss, p.X, p.u, K, t0)
        assert r.converged
        c = {"huber": 1.345, "tukey": 4.685}[loss] * r.scale
        D = np.linalg.norm(camera.jacobian(r.theta, p.X, K), axis=0)

        def rho(x):
            d = np.linalg.norm(camera.residuals(x / D, p.X, p.u, K).reshape(-1, 2), axis=1)
            if loss == "huber":
                return np.where(d <= c, d * d / 2, c * d - c * c / 2).sum()
            return (c * c / 6 * (1 - np.maximum(0, 1 - (d / c) ** 2) ** 3)).sum()
        ref = minimize(rho, D * r.theta, method="BFGS", options=dict(gtol=1e-7))
        assert rotation_error_deg(ref.x[:3] / D[:3], r.theta[:3]) < 1e-3
        assert np.isclose(r.scale, 1.4826 * np.median(np.abs(camera.residuals(r.theta, p.X, p.u, K))), rtol=1e-4)


def test_irls_does_not_call_a_failed_solve_converged():
    p, _ = make(3)
    bad = p.theta.copy()
    bad[3:] = 0, 0, -60
    for loss in ("ls", "huber", "tukey"):
        assert not robust.solve(loss, p.X, p.u, K, bad).converged


def test_constant_factor():
    d = np.array([1.0, 2.0])
    assert np.allclose(robust.weights("huber", d, 1.0, factor=0.5), [0.6725, 0.33625])
    assert np.allclose(robust.weights("tukey", d, 1.0, factor=0.5), (1 - (d / 2.3425) ** 2) ** 2)


# --- reliability

def test_scores_against_numpy():
    p, _ = make(12, sigma=1.0)
    J, r = camera.jacobian(p.theta, p.X, K), camera.residuals(p.theta, p.X, p.u, K)
    s = rel.scores(p.theta, J, r)
    Js = J / np.linalg.norm(J, axis=0)
    sv = np.linalg.svd(Js, compute_uv=False)
    assert np.isclose(s["kappa_raw"], np.linalg.cond(J)) and np.isclose(s["kappa_scaled"], np.linalg.cond(Js))
    assert np.isclose(s["sigma_min"], sv[-1]) and np.isclose(s["noise"], np.sqrt(r @ r / (len(r) - 6)))


@pytest.mark.parametrize("yaw", [0, 60, 90])
def test_predicted_angle_matches_simulation(yaw):
    th = np.r_[synthetic.euler_to_rotvec(yaw, 10, 0), 5, -3, 60]
    rng, err, pred = np.random.default_rng(yaw), [], []
    for _ in range(1500):
        p = synthetic.generate(MODEL, K, rng, th, sigma=0.3)
        r = solvers.solve("gn", p.X, p.u, K, th, tol=1e-4)
        err.append(rotation_error_deg(r.theta[:3], th[:3]))
    J = camera.jacobian(th, p.X, K)
    res = np.full(60, 0.3 * np.sqrt(54 / 60))
    assert np.isclose(np.sqrt(np.mean(np.square(err))), rel.scores(th, J, res)["covariance"], rtol=0.05)


def reference_huber_covariance(J, r, c):
    """Sandwich by finite differences of the estimating equation, point by point."""
    n = len(r) // 2
    psi = lambda v: v * min(1.0, c / max(np.linalg.norm(v), 1e-300))
    M, s2 = np.zeros((6, 6)), 0.0
    for k in range(n):
        A, v = J[2 * k:2 * k + 2], r[2 * k:2 * k + 2]
        P = np.column_stack([(psi(v + 1e-6 * e) - psi(v - 1e-6 * e)) / 2e-6 for e in np.eye(2)])
        M += A.T @ P @ A
        s2 += psi(v) @ psi(v)
    return np.linalg.inv(M) @ (s2 / (2 * n - 6) * J.T @ J) @ np.linalg.inv(M)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_huber_covariance_against_finite_differences(c):
    p, _ = make(13, sigma=1.0, outlier_fraction=0.1)
    J, r = camera.jacobian(p.theta, p.X, K), camera.residuals(p.theta, p.X, p.u, K)
    C, ref = rel.huber_covariance(J, r, c), reference_huber_covariance(J, r, c)
    assert np.allclose(C, ref, rtol=1e-4, atol=1e-7 * np.abs(ref).max())


def test_huber_covariance_is_least_squares_without_outliers():
    p, _ = make(13, sigma=1.0)
    J, r = camera.jacobian(p.theta, p.X, K), camera.residuals(p.theta, p.X, p.u, K)
    ref = r @ r / 54 * np.linalg.inv(J.T @ J)
    assert np.allclose(rel.huber_covariance(J, r, np.inf), ref, rtol=1e-7)
    assert np.isclose(rel.scores(p.theta, J, r)["covariance"], rel.rotation_angle(p.theta, ref), rtol=1e-9)


@pytest.mark.parametrize("fraction", [0.0, 0.2])
def test_huber_covariance_matches_simulation(fraction):
    th = np.r_[synthetic.euler_to_rotvec(60, 10, 0), 5, -3, 60]
    rng, err, pred = np.random.default_rng(1), [], []
    for _ in range(400):
        p = synthetic.generate(MODEL, K, rng, th, sigma=1.0, outlier_fraction=fraction)
        h = robust.solve("huber", p.X, p.u, K, th)
        J, r = camera.jacobian(h.theta, p.X, K), camera.residuals(h.theta, p.X, p.u, K)
        err.append(rotation_error_deg(h.theta[:3], th[:3]))
        pred.append(rel.rotation_angle(h.theta, rel.huber_covariance(J, r, robust.HUBER_C * h.scale)))
    assert 0.85 < np.sqrt(np.mean(np.square(err)) / np.mean(np.square(pred))) < 1.12


def test_former_score_is_the_one_documented():
    p, _ = make(14, sigma=1.0, outlier_fraction=0.1)
    J, r = camera.jacobian(p.theta, p.X, K), camera.residuals(p.theta, p.X, p.u, K)
    w = np.repeat(np.minimum(1, 1.5 / np.linalg.norm(r.reshape(-1, 2), axis=1)), 2)
    ref = (1.4826 * np.median(np.abs(r))) ** 2 * np.linalg.inv(J.T @ np.diag(w) @ J)
    assert np.allclose(rel.irls_covariance(J, r, 1.5), ref, rtol=1e-7)


def test_rotation_angle_uses_the_whole_block():
    th = np.r_[0.4, -0.7, 0.3, 0, 0, 60]
    B = np.random.default_rng(0).standard_normal((6, 6))
    C = 1e-6 * B @ B.T
    rng = np.random.default_rng(1)
    d = rng.multivariate_normal(np.zeros(3), C[:3, :3], 20000)
    ang = [rotation_error_deg(th[:3] + x, th[:3]) for x in d]
    assert np.isclose(np.sqrt(np.mean(np.square(ang))), rel.rotation_angle(th, C), rtol=0.02)


def test_gershgorin_by_hand():
    S = np.array([[4.0, -1, 2], [-1, 5, 0], [2, 0, 9]])
    assert rel.gershgorin(S) == (1.0, 11.0)


def test_inverse_power_finds_the_first_of_two_close_eigenvalues():
    rng = np.random.default_rng(0)
    for _ in range(30):
        Q = np.linalg.qr(rng.standard_normal((6, 6)))[0]
        S = (Q * [0.2, 0.21, 1, 1, 1.5, 2]) @ Q.T
        lam, k, ok = rel.inverse_power(S)
        assert ok and abs(lam / 0.2 - 1) < 1e-6


def test_inverse_power_meets_its_residual_contract():
    rng = np.random.default_rng(5)
    for tol in (1e-3, 1e-6):
        seen = []
        for _ in range(40):
            B = rng.standard_normal((12, 6))
            S = B.T @ B
            lam, _, ok = rel.inverse_power(S, tol=tol)
            e = np.linalg.eigvalsh(S)
            # ||S x - lam x|| <= tol lam bounds the Rayleigh quotient error by (tol lam)^2 / gap.
            assert ok and abs(lam - e[0]) <= 1.01 * (tol * lam) ** 2 / (e[1] - lam) + 1e-12
            seen.append(abs(lam - e[0]))
        assert max(seen) > 0


def test_inverse_power_reports_failure():
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((6, 6)))[0]
    S = (Q * [0.2, 0.2001, 1, 1, 1.5, 2]) @ Q.T
    assert not rel.inverse_power(S, max_iter=5)[2]


def test_line_search_rejects_a_flat_point_that_is_higher():
    class Hill:
        # Minimum near x = 1, then a higher flat top at x = 3.
        def f(self, x):
            t = float(x[0])
            return np.cos(np.pi * t / 2 + np.pi / 2) if t < 1 else -np.cos(np.pi * (t - 1) / 2) * 3 + 2, x

        def grad(self, x, r):
            return np.array([(self.f(x + 1e-7)[0] - self.f(x - 1e-7)[0]) / 2e-7])
    s, x = Hill(), np.array([0.0])
    F, g = s.f(x)[0], s.grad(x, x)
    a, Fa, _, ok = solvers.wolfe(s, x, F, g, np.array([1.0]), 3.0)
    assert Fa < F and a < 2
