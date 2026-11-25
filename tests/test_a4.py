import cv2
import numpy as np
import pytest

from nmproj.methods import solvers
from nmproj.problems import camera, face_model, synthetic
from nmproj.problems.metrics import rotation_error_deg

MODEL, K = face_model.load(), camera.default_intrinsics()


def problem(seed, **kw):
    rng = np.random.default_rng(seed)
    p = synthetic.generate(MODEL, K, rng, theta=synthetic.sample_pose(rng, yaw=45), **kw)
    return p, solvers.perturb(p.theta, rng, 15)


@pytest.mark.parametrize("name", list(solvers.SOLVERS))
def test_reaches_the_true_pose_without_noise(name):
    tol = 1.0 if name == "adam" else 1e-4
    for seed in range(5):
        p, t0 = problem(seed)
        res = solvers.solve(name, p.X, p.u, K, t0)
        assert rotation_error_deg(res.theta[:3], p.theta[:3]) < tol, (seed, res.status)


@pytest.mark.parametrize("name", ["lm", "gd", "fr", "pr"])
def test_cost_never_increases(name):
    p, t0 = problem(11, sigma=2)
    F = np.array(solvers.solve(name, p.X, p.u, K, t0).history["F"])
    assert (np.diff(F) <= 1e-12 * F[:-1]).all()


@pytest.mark.parametrize("name", ["gn", "lm", "pr"])
def test_agrees_with_opencv_iterative(name):
    for seed in range(5):
        p, t0 = problem(seed, sigma=1)
        res = solvers.solve(name, p.X, p.u, K, t0)
        _, w, t = cv2.solvePnP(p.X, p.u, K, None, p.theta[:3].copy(), p.theta[3:].copy(), True,
                               cv2.SOLVEPNP_ITERATIVE)
        assert rotation_error_deg(res.theta[:3], w[:, 0]) < 1e-2


def test_history_and_counts():
    p, t0 = problem(1, sigma=1)
    r = solvers.solve("gn", p.X, p.u, K, t0)
    assert len(r.history["F"]) == r.iterations + 1 == r.n_f == r.n_j
    assert r.status == "converged" and r.history["grad"][-1] <= solvers.TOL


def test_point_behind_camera_is_infinite_cost():
    p, _ = problem(0)
    o = solvers.Objective(p.X, p.u, K)
    assert o.value(np.r_[p.theta[:3], 0, 0, -50]) == np.inf
    assert solvers.solve("lm", p.X, p.u, K, np.r_[p.theta[:3], 0, 0, -50]).status == "diverged"


def test_perturb_has_requested_angle():
    p, _ = problem(0)
    t = solvers.perturb(p.theta, np.random.default_rng(0), 40)
    assert np.isclose(rotation_error_deg(t[:3], p.theta[:3]), 40)


def test_weights_ignore_a_point():
    p, t0 = problem(2)
    u = p.u.copy()
    u[4] += 200
    w = np.ones(len(u))
    w[4] = 0
    assert rotation_error_deg(solvers.solve("lm", p.X, u, K, t0, weights=w).theta[:3], p.theta[:3]) < 1e-6


def test_api():
    from fastapi.testclient import TestClient
    from app.server import app
    d = TestClient(app).get("/api/a4", params=dict(start=20)).json()
    assert [s["id"] for s in d["solvers"]] == list(solvers.SOLVERS)
    assert d["solvers"][0]["final_error"] < 1e-6
    assert TestClient(app).get("/api/a4", params=dict(start=160, sigma=2, outliers=0.5, subset="small")).status_code == 200
