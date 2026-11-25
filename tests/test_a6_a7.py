import numpy as np
import pytest
from fastapi.testclient import TestClient

from nmproj.methods import reliability as rel
from nmproj.problems import camera, face_model, motion, synthetic


def spd(seed, n=6):
    B = np.random.default_rng(seed).standard_normal((12, n))
    return B.T @ B


def test_inverse_power_matches_lapack():
    for seed in range(20):
        S = spd(seed)
        lam, k, ok = rel.inverse_power(S, tol=1e-8, max_iter=5000)
        assert np.isclose(lam, np.linalg.eigvalsh(S)[0], rtol=1e-8)


def test_gershgorin_contains_the_spectrum():
    for seed in range(20):
        S = spd(seed)
        lo, hi = rel.gershgorin(S)
        e = np.linalg.eigvalsh(S)
        assert lo <= e[0] + 1e-12 and e[-1] <= hi + 1e-12
    assert rel.gershgorin(np.diag([2.0, 5.0])) == (2.0, 5.0)


def test_auc_by_hand():
    assert rel.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert rel.auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0
    assert rel.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert rel.auc([1, 2, 3], [1, 0, 1]) == 0.5
    rng = np.random.default_rng(0)
    s, b = rng.integers(0, 5, 200), rng.random(200) < 0.4
    brute = np.mean([(x > y) + 0.5 * (x == y) for x in s[b] for y in s[~b]])
    assert np.isclose(rel.auc(s, b), brute)
    fx, fy = rel.roc(s, b)
    assert np.isclose(np.trapezoid(fy, fx), rel.auc(s, b))


def test_covariance_predicts_the_spread_of_the_error():
    from nmproj.methods import solvers
    from nmproj.problems.metrics import rotation_error_deg
    M, K = face_model.load(), camera.default_intrinsics()
    th = np.r_[synthetic.euler_to_rotvec(20, 5, 0), 0, 0, 60]
    rng, err, pred = np.random.default_rng(0), [], []
    for _ in range(150):
        p = synthetic.generate(M, K, rng, th, sigma=1.0)
        r = solvers.solve("lm", p.X, p.u, K, th)
        err.append(rotation_error_deg(r.theta[:3], th[:3]))
        pred.append(rel.scores(r.theta, camera.jacobian(r.theta, p.X, K), camera.residuals(r.theta, p.X, p.u, K))["covariance"])
    assert 0.8 < np.sqrt(np.mean(np.square(err))) / np.median(pred) < 1.2


def test_trajectory_speed_and_sampling():
    t, poses, yaw = motion.trajectory(np.random.default_rng(0), 200, frames=2000)
    v = np.abs(np.diff(yaw) / np.diff(t)).max()
    assert 180 < v <= 200 and poses.shape == (2000, 6)
    dt = np.diff(t)
    assert dt.min() >= 0.048 and dt.max() <= 0.079


@pytest.mark.parametrize("path", ["a6?speed=300&gap=true&subset=small", "a7?yaw=70&only_visible=true&sigma=2&outliers=0.2"])
def test_api(path):
    from app.server import app
    assert TestClient(app).get("/api/" + path).status_code == 200
