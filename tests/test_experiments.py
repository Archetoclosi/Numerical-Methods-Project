"""The experiments themselves: scoring, orientation, failure flags."""
import numpy as np
import pytest

from nmproj.experiments import a4, a6, a7
from nmproj.methods import reliability as rel, robust, solvers
from nmproj.problems import camera, face_model, synthetic
from nmproj.problems.metrics import rotation_error_deg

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


def test_success_means_a_thousandth_of_a_degree():
    a = np.zeros(6)
    w = lambda deg: np.r_[np.radians(deg), np.zeros(5)]
    assert a4.reached(w(0.0005), a) and not a4.reached(w(0.002), a)


def test_relative_changes():
    r = a4.relative_changes([8.0, 4.0, 3.0, 3.0], [0, 1, 1, 0])
    assert np.isinf(r[0]) and np.allclose(r[1:3], [0.5, 0.25]) and np.isinf(r[3])


def test_bad_means_over_five_degrees():
    assert list(a7.is_bad([4.9, 5.1, 9.0])) == [False, True, True]


def test_tuning_and_test_rows_are_different_problems():
    a, b = (a7.problem((t, 30, False, 1.0, "none", 0.0, 3))[0] for t in (False, True))
    assert not np.allclose(a.theta, b.theta)


def test_widened_subject_is_wider_only_in_x():
    X, Y = a7.subject(0.1).vertices, MODEL.vertices
    assert np.allclose(X[:, 0], 1.1 * Y[:, 0]) and np.array_equal(X[:, 1:], Y[:, 1:])
    p, Xfit, _, _ = a7.problem((False, 0, False, 1.0, "none", 0.1, 0))
    assert np.array_equal(Xfit, Y[p.ids]) and np.allclose(p.X[:, 0], 1.1 * Xfit[:, 0])


def fake_rows():
    n = 60
    c = {k: np.zeros(n) for k in a7.NAMES}
    c["tune"] = np.repeat([1, 0], 30)
    c["outliers"] = np.tile([0, 1, 2], 20)
    c["sigma"] = np.tile([0.5, 4.0], 30)
    c["widen"][50:] = 0.10
    return c


def test_groups_hold_what_they_say():
    c = fake_rows()
    G = a7.groups(c)
    for name, code in (("no outliers", 0), ("20% scattered", 1), ("20% clustered", 2)):
        m = G[name]
        assert m.any() and (c["outliers"][m] == code).all() and (c["tune"][m] == 0).all() and (c["widen"][m] == 0).all()
    assert list(np.flatnonzero(G["face 10% wider"])) == list(range(50, 60))
    assert (c["sigma"][G["no outliers, 4 px"]] == 4).all() and G["no outliers, 4 px"].any()
    assert [a7.OUTLIERS[k] for k in a7.OUTLIERS] == [(0.0, "scattered"), (0.2, "scattered"), (0.2, "clustered")]


def test_threshold_uses_only_tuning_rows():
    c = fake_rows()
    c["hu_err"] = np.where(np.arange(60) % 2, 9.0, 1.0)
    c["hu_cov"] = np.where(c["tune"] == 1, 2.0, 50.0)
    assert a7.tuned_threshold(c, "hu") == 2.0


def test_each_error_belongs_to_its_fit():
    j = (False, 20, False, 1.0, "scattered", 0.0, 2)
    row = dict(zip(a7.NAMES, a7.job(j)))
    p, X, t0, _ = a7.problem(j)
    ls, hu = solvers.solve("lm", X, p.u, K, t0), robust.solve("huber", X, p.u, K, t0)
    assert np.isclose(row["ls_err"], rotation_error_deg(ls.theta[:3], p.theta[:3]))
    assert np.isclose(row["hu_err"], rotation_error_deg(hu.theta[:3], p.theta[:3])) and row["hu_err"] < row["ls_err"]
    J, r = camera.jacobian(hu.theta, X, K), camera.residuals(hu.theta, X, p.u, K)
    assert np.isclose(row["hu_cov"], rel.rotation_angle(hu.theta, rel.huber_covariance(J, r, 1.345 * hu.scale)))


def test_calibration():
    assert a7.calibration([2.0, 2.0], [1.0, 1.0]) == 2.0
    assert np.isclose(a7.calibration([3.0, 4.0], [5.0, 5.0]), np.sqrt(0.5))


@pytest.mark.parametrize("start", ["dlt", "warm", "fixed"])
def test_tracking_starts_where_it_says(start, monkeypatch):
    rng = np.random.default_rng(0)
    th = [np.r_[synthetic.euler_to_rotvec(y, 0, 0), 0, 0, 60] for y in (10, 14, 18)]
    probs = [synthetic.generate(MODEL, K, rng, t, sigma=1.0) for t in th]
    starts, ends, original = [], [], solvers.solve

    def spy(name, X, u, K_, t0, **kw):
        r = original(name, X, u, K_, t0, **kw)
        starts.append(np.array(t0))
        ends.append(r.theta)
        return r
    monkeypatch.setattr(a6.solvers, "solve", spy)
    rec = a6.track(start, probs, th, np.ones(3, bool))
    if start == "warm":
        assert np.array_equal(starts[1], ends[0]) and np.array_equal(starts[2], ends[1])
    elif start == "fixed":
        assert all(np.array_equal(s, a6.FIXED) for s in starts)
    else:
        assert not np.array_equal(starts[1], ends[0]) and not np.array_equal(starts[1], a6.FIXED)
        assert all(r[5] > r[4] > 0.3 for r in rec)  # the total includes our slow DLT
