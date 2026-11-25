import numpy as np
import pytest
from fastapi.testclient import TestClient

from nmproj.methods import lsq
from nmproj.problems import camera, face_model, synthetic

MODEL = face_model.load()


def test_cholesky_matches_lapack_and_rejects_indefinite():
    B = np.random.default_rng(0).standard_normal((9, 6))
    S = B.T @ B
    assert np.allclose(lsq.cholesky(S), np.linalg.cholesky(S))
    with pytest.raises(np.linalg.LinAlgError):
        lsq.cholesky(np.diag([1.0, -1.0]))


def test_triangular_solves():
    L = np.tril(np.random.default_rng(1).standard_normal((6, 6))) + 5 * np.eye(6)
    b = np.arange(6.0)
    assert np.allclose(L @ lsq.forward(L, b), b)
    assert np.allclose(L.T @ lsq.backward(L.T, b), b)


@pytest.mark.parametrize("method", list(lsq.METHODS))
@pytest.mark.parametrize("m", [12, 60, 200])
def test_step_matches_lapack(method, m):
    rng = np.random.default_rng(2)
    J, r = rng.standard_normal((m, 6)), rng.standard_normal(m)
    ref = np.linalg.lstsq(J, -r, rcond=None)[0]
    assert np.allclose(lsq.METHODS[method](J, r), ref, rtol=1e-11)


def test_exact_reference_is_exact():
    # Integer data with a known rational solution.
    J = np.array([[1.0, 0], [0, 2], [1, 1]])
    d = lsq.exact(J, np.array([-1.0, -2, -2]))
    assert np.array_equal(d, [1.0, 1.0])
    rng = np.random.default_rng(3)
    J, r = rng.standard_normal((60, 6)), rng.standard_normal(60)
    assert np.allclose(lsq.exact(J, r), np.linalg.lstsq(J, -r, rcond=None)[0], rtol=1e-12)


def test_prescribed_condition_number():
    J, r = lsq.random_problem(np.random.default_rng(4), 60, 1e5, 0.0)
    s = np.linalg.svd(J, compute_uv=False)
    assert np.isclose(s[0] / s[-1], 1e5, rtol=1e-6)
    d = np.linalg.lstsq(J, -r, rcond=None)[0]
    assert np.linalg.norm(J @ d + r) < 1e-12 * np.linalg.norm(r)
    J, r = lsq.random_problem(np.random.default_rng(4), 60, 1e2, 1.0)
    d = np.linalg.lstsq(J, -r, rcond=None)[0]
    assert np.isclose(np.linalg.norm(J @ d + r) / np.linalg.norm(J @ d), 1.0)


def test_telephoto_keeps_image_size_and_flat_depth():
    kw = dict(subset="medium", depth=0.0)
    near = synthetic.telephoto(MODEL, np.random.default_rng(0), distance=60, **kw)
    far = synthetic.telephoto(MODEL, np.random.default_rng(0), distance=6000, **kw)
    assert np.allclose(near.X[:, 2], 0)
    assert np.allclose(np.ptp(near.u, axis=0), np.ptp(far.u, axis=0), rtol=1e-6)
    J = camera.jacobian(near.theta, near.X, near.K)
    J2 = camera.jacobian(far.theta, far.X, far.K)
    # Only the units of the columns degrade: the scaled condition number does not.
    assert lsq.kappa(J2) > 50 * lsq.kappa(J)
    assert lsq.scaled_kappa(J2) < 2 * lsq.scaled_kappa(J)


def test_collinear_family_is_really_degenerate():
    k = [lsq.scaled_kappa(camera.jacobian(p.theta, p.X, p.K)) for p in (
        synthetic.collinear(MODEL, np.random.default_rng(0), width=w) for w in (1, 1e-2, 1e-4))]
    assert k[1] > 10 * k[0] and 50 < k[2] / k[1] < 200


def test_api():
    from app.server import app
    d = TestClient(app).get("/api/a3", params=dict(log_distance=3, depth=0)).json()
    assert {m["id"] for m in d["methods"]} == set(lsq.METHODS)
    assert d["kappa_scaled"] > 1
