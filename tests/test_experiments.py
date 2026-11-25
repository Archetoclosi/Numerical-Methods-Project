"""The experiments themselves: scoring, orientation, failure flags."""
import numpy as np

from nmproj.experiments import a4, a6, a7
from nmproj.methods import reliability as rel, solvers
from nmproj.problems import camera, face_model, synthetic

MODEL, K = face_model.load(), camera.default_intrinsics()


def test_first_hit():
    assert a4.first_hit([5, 3, 1, 0.5], 1) == 2
    assert a4.first_hit([5, 3], 1) == -1


def test_stopping_criteria_fire_at_their_tolerance():
    rows = a4.criteria_job(0)
    rng = np.random.default_rng([a4.SEED + 2, 0])
    p = synthetic.generate(MODEL, K, rng, sigma=1.0)
    h = solvers.solve("gd", p.X, p.u, K, solvers.perturb(p.theta, rng, 15), tol=0.0).history
    k = next(r[4] for r in rows if r[1] == "gd" and r[2] == "gradient")
    assert h["grad"][k] <= 1e-6 < h["grad"][k - 1]


def test_tracking_flags_a_wrong_pose():
    rng = np.random.default_rng(0)
    th = np.r_[synthetic.euler_to_rotvec(10, 0, 0), 0, 0, 60]
    p = synthetic.generate(MODEL, K, rng, th)
    wrong = np.r_[synthetic.euler_to_rotvec(12, 0, 0), 0, 0, 60]
    assert a6.track("fixed", [p], [th], np.array([True]))[0][3] == 0
    assert a6.track("fixed", [p], [wrong], np.array([True]))[0][3] == 1


def test_scores_are_oriented_so_that_larger_is_worse():
    assert list(a7.oriented("eye", [1, 2])) == [-1, -2] and list(a7.oriented("sigma_min", [1])) == [-1]
    assert list(a7.oriented("covariance", [1, 2])) == [1, 2] and list(a7.oriented("kappa_raw", [3])) == [3]


def test_threshold_catches_the_requested_share():
    s, bad = np.arange(1000.0), np.arange(1000) >= 500
    t = a7.threshold(s, bad, 0.95)
    assert abs((s[bad] > t).mean() - 0.95) < 0.01


def test_widened_face_changes_the_data_not_the_fit_model():
    a = dict(zip(a7.NAMES, a7.job((False, 60, False, 0.5, "none", 0.0, 1))))
    b = dict(zip(a7.NAMES, a7.job((False, 60, False, 0.5, "none", 0.10, 1))))
    assert b["ls_err"] > 2 * a["ls_err"] and b["ls_err"] > b["ls_cov"]


def test_bootstrap_resamples_whole_trials():
    trial = np.repeat(np.arange(20), 50)
    x = np.repeat(np.random.default_rng(0).standard_normal(20), 50)
    lo, hi = a7.bootstrap(lambda i: x[i].mean(), trial)
    assert hi - lo > 0.4  # independent rows would give about 0.12


def test_defaults_of_the_published_line_search():
    for seed in range(3):
        rng = np.random.default_rng(seed)
        p = synthetic.generate(MODEL, K, rng, sigma=1.0)
        t0 = solvers.perturb(p.theta, rng, 30)
        T = solvers.solve("gd", p.X, p.u, K, t0, max_iter=20).history["theta"]
        D = np.linalg.norm(camera.jacobian(t0, p.X, K), axis=0)
        G = [camera.jacobian(t, p.X, K).T @ camera.residuals(t, p.X, p.u, K) / D for t in T]
        for a, b in zip(G, G[1:]):
            assert abs(b @ a) <= 0.1001 * (a @ a)


def test_inverse_power_default_uses_several_starts(monkeypatch):
    # The first random start is replaced by the second eigenvector: one start would miss the smallest eigenvalue.
    Q = np.linalg.qr(np.random.default_rng(1).standard_normal((6, 6)))[0]
    S = (Q * [0.2, 0.3, 1, 1, 1.5, 2]) @ Q.T

    class Fake:
        def __init__(self):
            self.n, self.r = 0, np.random.Generator(np.random.PCG64(0))

        def standard_normal(self, n):
            self.n += 1
            return Q[:, 1].copy() if self.n == 1 else self.r.standard_normal(n)
    monkeypatch.setattr(rel.np.random, "default_rng", lambda seed=None: Fake())
    assert abs(rel.inverse_power(S)[0] / 0.2 - 1) < 1e-6
