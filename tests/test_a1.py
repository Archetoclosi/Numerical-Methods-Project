import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nmproj.problems import camera, face_model, synthetic

MODEL = face_model.load()
K = camera.default_intrinsics()


def test_model_frame_and_landmark_sets():
    X = MODEL.vertices
    assert X.shape == (468, 3)
    # Camera-like frame: nose tip points towards the camera (-z), chin below (+y).
    assert X[1, 2] < X[33, 2] and X[152, 1] > X[10, 1]
    sets = MODEL.landmark_sets
    assert [len(sets[n]) for n in ("small", "medium", "large")] == [6, 30, 100]
    assert set(sets["small"]) <= set(sets["medium"]) <= set(sets["large"])
    for ids in sets.values():
        assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-8, 1e-3, 0.29, 0.31, 1.0, 3.0])
def test_rotation_is_proper_and_matches_opencv(angle):
    w = angle * np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    R = camera.rodrigues(w)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-14)
    assert np.allclose(R, cv2.Rodrigues(w)[0], atol=1e-12)


def test_projection_matches_opencv():
    rng = np.random.default_rng(0)
    for _ in range(50):
        theta = synthetic.sample_pose(rng)
        ref = cv2.projectPoints(MODEL.vertices, theta[:3], theta[3:], K, None)[0][:, 0]
        assert np.allclose(camera.project(theta, MODEL.vertices, K), ref, atol=1e-9)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-4, 0.1, 0.299, 0.301, 1.5, 3.0])
def test_jacobian_matches_central_differences(angle):
    theta = np.r_[angle * np.array([2.0, 1.0, -2.0]) / 3.0, 3.0, -2.0, 60.0]
    X = MODEL.points("medium")
    J = camera.jacobian(theta, X, K)
    h = 1e-6
    D = np.column_stack([
        (camera.residuals(theta + h * e, X, np.zeros((len(X), 2)), K)
         - camera.residuals(theta - h * e, X, np.zeros((len(X), 2)), K)) / (2 * h)
        for e in np.eye(6)])
    assert J.shape == (60, 6)
    assert np.linalg.norm(J - D) / np.linalg.norm(J) < 1e-7


def test_euler_round_trip():
    w = synthetic.euler_to_rotvec(25, -10, 5)
    assert np.allclose(synthetic.rotvec_to_euler(w), (25, -10, 5))


def test_positive_yaw_moves_nose_right_positive_pitch_moves_it_down():
    def nose(yaw, pitch):
        th = np.r_[synthetic.euler_to_rotvec(yaw, pitch, 0), 0, 0, 60]
        return camera.project(th, MODEL.vertices[[1]], K)[0]
    assert nose(20, 0)[0] > nose(0, 0)[0]
    assert nose(0, 20)[1] > nose(0, 0)[1]


def test_generator_is_reproducible_and_noise_free_at_zero():
    make = lambda: synthetic.generate(MODEL, K, np.random.default_rng(7), sigma=1.5,
                                      outlier_fraction=0.2, outlier_mode="clustered")
    a, b = make(), make()
    assert np.array_equal(a.u, b.u) and np.array_equal(a.theta, b.theta)
    clean = synthetic.generate(MODEL, K, np.random.default_rng(7))
    assert np.allclose(camera.residuals(clean.theta, clean.X, clean.u, K), 0)


def test_noise_has_requested_standard_deviation():
    rng = np.random.default_rng(1)
    r = np.concatenate([camera.residuals(p.theta, p.X, p.u, K) for p in (
        synthetic.generate(MODEL, K, rng, subset="large", sigma=2.0) for _ in range(100))])
    assert abs(r.std() - 2.0) < 0.05


@pytest.mark.parametrize("mode", ["scattered", "clustered"])
@pytest.mark.parametrize("fraction", [0.0, 0.1, 0.5])
def test_outlier_count_and_size(mode, fraction):
    p = synthetic.generate(MODEL, K, np.random.default_rng(3), subset="large",
                           outlier_fraction=fraction, outlier_mode=mode)
    moved = np.linalg.norm(camera.residuals(p.theta, p.X, p.u, K).reshape(-1, 2), axis=1) > 5
    assert p.is_outlier.sum() == round(fraction * len(p.X))
    assert np.array_equal(moved, p.is_outlier)


def test_visibility_drops_the_far_side_under_yaw():
    front = np.r_[synthetic.euler_to_rotvec(0, 0, 0), 0, 0, 60]
    turned = np.r_[synthetic.euler_to_rotvec(60, 0, 0), 0, 0, 60]
    ids = MODEL.landmark_sets["large"]
    vis0, vis1 = MODEL.visible(front)[ids], MODEL.visible(turned)[ids]
    assert vis0.mean() > 0.95
    assert vis1.sum() < vis0.sum()
    # Nose to the image right: the image-right cheek turns away.
    x = MODEL.vertices[ids, 0]
    assert vis1[x > 3].mean() < vis1[x < -3].mean()


def test_rejects_bad_input():
    rng = np.random.default_rng(0)
    for kw in ({"sigma": -1}, {"outlier_fraction": 1.2}, {"outlier_mode": "x"}):
        with pytest.raises(ValueError):
            synthetic.generate(MODEL, K, rng, **kw)


def test_api_agrees_with_library():
    from app.server import app
    r = TestClient(app).get("/api/a1", params=dict(yaw=20, pitch=5, roll=-3, distance=60, seed=4))
    d = r.json()
    th = np.r_[synthetic.euler_to_rotvec(20, 5, -3), 0, 0, 60]
    assert r.status_code == 200
    assert np.allclose(d["theta"], th)
    assert np.allclose(d["observed"], camera.project(th, MODEL.points("medium"), K))
    assert TestClient(app).get("/api/a1", params=dict(sigma=-1)).status_code == 422
