import numpy as np
import pytest

from nmproj.methods import robust, solvers
from nmproj.problems import camera, face_model, synthetic
from nmproj.problems.metrics import rotation_error_deg

MODEL, K = face_model.load(), camera.default_intrinsics()


def test_weights():
    d = np.array([0.0, 1.0, 1.345, 2.69, 100.0])
    assert np.allclose(robust.weights("huber", d, 1.0), [1, 1, 1, 0.5, 0.01345])
    w = robust.weights("tukey", d, 1.0)
    assert w[0] == 1 and w[-1] == 0 and (np.diff(w) <= 0).all()
    with pytest.raises(ValueError):
        robust.weights("x", d, 1.0)


def test_mad_scale_ignores_outliers():
    r = np.random.default_rng(0).normal(0, 2, 10001)
    r[:2000] += 500
    assert 1.8 < robust.mad_scale(r) < 3.0


@pytest.mark.parametrize("loss", ["huber", "tukey"])
def test_robust_beats_least_squares_with_outliers(loss):
    wins = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        p = synthetic.generate(MODEL, K, rng, synthetic.sample_pose(rng, yaw=45), sigma=1.0, outlier_fraction=0.15)
        t0 = solvers.perturb(p.theta, rng, 5)
        e = {l: rotation_error_deg(robust.solve(l, p.X, p.u, K, t0).theta[:3], p.theta[:3]) for l in ("ls", loss)}
        wins += e[loss] < e["ls"]
    assert wins >= 18


def test_equals_least_squares_without_noise():
    rng = np.random.default_rng(3)
    p = synthetic.generate(MODEL, K, rng)
    r = robust.solve("huber", p.X, p.u, K, solvers.perturb(p.theta, rng, 10))
    assert r.converged and rotation_error_deg(r.theta[:3], p.theta[:3]) < 1e-5
