import numpy as np
import pytest
from fastapi.testclient import TestClient

from nmproj.methods import dlt, linalg
from nmproj.problems import camera, face_model, synthetic
from nmproj.problems.metrics import rotation_error_deg

MODEL, K = face_model.load(), camera.default_intrinsics()


@pytest.mark.parametrize("shape", [(3, 3), (12, 12), (60, 12), (200, 12)])
def test_qr_and_svd_match_lapack(shape):
    A = np.random.default_rng(0).standard_normal(shape) * np.logspace(0, -6, shape[1])
    Q, R = linalg.householder_qr(A)
    assert np.allclose(Q @ R, A, atol=1e-13) and np.allclose(Q.T @ Q, np.eye(shape[1]), atol=1e-13)
    assert np.allclose(R, np.triu(R))
    U, s, Vt = linalg.svd(A)
    assert np.allclose((U * s) @ Vt, A, atol=1e-13)
    assert np.allclose(U.T @ U, np.eye(shape[1]), atol=1e-12)
    assert np.allclose(Vt @ Vt.T, np.eye(shape[1]), atol=1e-12)
    assert np.allclose(s, np.linalg.svd(A, compute_uv=False), rtol=1e-8)


def test_svd_of_rank_deficient_matrix():
    B = np.random.default_rng(1).standard_normal((20, 4))
    A = np.column_stack([B, B @ [1, 2, 3, 4]])
    U, s, Vt = linalg.svd(A)
    assert s[-1] < 1e-13 * s[0]
    assert np.linalg.norm(A @ Vt[-1]) < 1e-13 * s[0]
    assert np.allclose((U * s) @ Vt, A)


def test_hartley_transform_centers_and_scales():
    P = np.random.default_rng(2).uniform(0, 600, (40, 2))
    T = dlt.hartley(P)
    Q = P * np.diag(T)[:2] + T[:2, 2]
    assert np.allclose(Q.mean(0), 0)
    assert np.isclose(np.linalg.norm(Q, axis=1).mean(), np.sqrt(2))


@pytest.mark.parametrize("variant", list(dlt.VARIANTS))
@pytest.mark.parametrize("subset", ["medium", "large"])
def test_dlt_recovers_exact_pose_without_noise(variant, subset):
    rng = np.random.default_rng(5)
    for _ in range(20):
        p = synthetic.generate(MODEL, K, rng, subset=subset)
        e = dlt.solve(p.X, p.u, K, variant)
        assert rotation_error_deg(e.theta[:3], p.theta[:3]) < 1e-4
        assert np.linalg.norm(e.theta[3:] - p.theta[3:]) / p.theta[5] < 1e-5


def test_variants_agree_with_lapack_null_vector():
    p = synthetic.generate(MODEL, K, np.random.default_rng(8), sigma=1)
    A = dlt.solve(p.X, p.u, K, "pixel_hartley").A
    _, s, Vt = np.linalg.svd(A)
    _, s2, Vt2 = linalg.svd(A)
    assert np.allclose(s, s2, rtol=1e-9)
    assert abs(abs(Vt[-1] @ Vt2[-1]) - 1) < 1e-9


def test_result_is_a_rotation_in_front_of_the_camera_with_noise():
    rng = np.random.default_rng(9)
    for _ in range(20):
        p = synthetic.generate(MODEL, K, rng, sigma=2)
        e = dlt.solve(p.X, p.u, K, "pixel_hartley")
        assert np.isfinite(e.theta).all()
        assert e.theta[5] > 0


def test_noisy_pose_stays_in_front_of_the_camera():
    # The sign of det(M) put the face behind the camera in over 10% of these cases.
    # With 6 noisy points no sign rule guarantees it, so they are not tested.
    rng = np.random.default_rng(999)
    for _ in range(60):
        p = synthetic.generate(MODEL, K, rng, subset="medium", sigma=4)
        for v in dlt.VARIANTS:
            assert camera.transform(dlt.solve(p.X, p.u, K, v).theta, p.X)[:, 2].mean() > 0


def test_needs_six_points():
    with pytest.raises(ValueError):
        dlt.solve(np.zeros((5, 3)), np.zeros((5, 2)), K, "pixel")
    with pytest.raises(ValueError):
        dlt.solve(np.ones((8, 3)), np.ones((8, 2)), K, "nope")


def test_rotation_error():
    a = synthetic.euler_to_rotvec(10, 0, 0)
    assert np.isclose(rotation_error_deg(a, np.zeros(3)), 10)
    assert rotation_error_deg(a, a) < 1e-12
    assert np.isclose(rotation_error_deg(np.array([1e-9, 0, 0]), np.zeros(3)), np.degrees(1e-9))


def test_api():
    from app.server import app
    d = TestClient(app).get("/api/a2", params=dict(yaw=20, sigma=1)).json()
    assert {v["id"] for v in d["variants"]} == set(dlt.VARIANTS)
    assert all(len(v["singular_values"]) == 12 for v in d["variants"])
