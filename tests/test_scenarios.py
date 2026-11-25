"""The scenarios are what the report says: landmarks, pose ranges, motions, degenerate families."""
import numpy as np
import pytest

from nmproj.methods import linalg
from nmproj.problems import camera, face_model, motion, synthetic

MODEL, K = face_model.load(), camera.default_intrinsics()


@pytest.mark.parametrize("sign", [1, -1])
def test_householder_avoids_cancellation_for_both_signs(sign):
    A = np.array([[sign * 1.0, 1.0], [1e-8, 1.0], [1e-8, 2.0]])
    Q, R = linalg.householder_qr(A)
    assert np.linalg.norm(Q.T @ Q - np.eye(2)) < 1e-14 and np.linalg.norm(Q @ R - A) < 1e-14
    assert np.sign(R[0, 0]) == -sign  # the reflection that adds, not subtracts


def test_moving_parts_are_not_landmarks():
    ids = MODEL.landmark_sets["large"]
    X = MODEL.vertices
    assert X[ids, 1].max() < 2.2 and {33, 263, 133, 362, 168, 1} == set(MODEL.landmark_sets["small"])
    # Known MediaPipe indices: eyelids, brows, face oval.
    lids = {159, 145, 386, 374, 160, 144, 385, 380, 158, 153, 387, 373, 161, 163, 384, 381, 157, 154, 388, 390, 246, 7, 466, 249, 173, 155, 398, 382}
    brows = {70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285}
    oval = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 127, 162, 21, 54, 103, 67, 109, 234, 93, 152, 132, 58, 172, 136, 361, 288, 397, 365}
    assert set(face_model._EYELIDS) == lids and set(face_model._BROWS) == brows and oval <= set(face_model._OVAL)
    assert not set(ids) & (lids | brows | oval)
    assert max(face_model._EYELIDS + face_model._BROWS + face_model._OVAL) < 468


def test_sampled_poses_fill_their_ranges():
    rng = np.random.default_rng(0)
    P = [synthetic.sample_pose(rng) for _ in range(4000)]
    E = np.abs([synthetic.rotvec_to_euler(p[:3]) for p in P]).max(axis=0)
    assert 88 < E[0] <= 90 and 38 < E[1] <= 40 and 29 < E[2] <= 30
    z = np.array([p[5] for p in P])
    assert 40 <= z.min() < 41 and 99 < z.max() <= 100
    r = np.abs([p[3:5] / p[5] for p in P]).max(axis=0)
    assert 0.14 < r[0] <= 0.15 and 0.095 < r[1] <= 0.1


def test_motion_ranges():
    _, P, yaw = motion.trajectory(np.random.default_rng(1), 60, 4000)
    E = np.array([synthetic.rotvec_to_euler(p[:3]) for p in P])
    assert np.isclose(np.abs(yaw).max(), 40, atol=0.2) and np.allclose(E[:, 0], yaw)
    assert 9.5 < np.abs(E[:, 1]).max() <= 10.01 and 4.7 < np.abs(E[:, 2]).max() <= 5.01
    assert 54.9 < P[:, 5].min() < 55.5 and 64.5 < P[:, 5].max() < 65.1 and np.abs(P[:, 3]).max() <= 2


def test_degenerate_families_are_centered_and_noise_free_by_default():
    for p in (synthetic.telephoto(MODEL, np.random.default_rng(0), distance=80), synthetic.collinear(MODEL, np.random.default_rng(0), width=0.1)):
        assert np.allclose(camera.residuals(p.theta, p.X, p.u, p.K), 0, atol=1e-9)
    X = synthetic.telephoto(MODEL, np.random.default_rng(0), depth=0.5).X
    Y = MODEL.points("medium")
    assert abs(X[:, 2].mean()) < 1e-12 and np.isclose(np.ptp(X[:, 2]), 0.5 * np.ptp(Y[:, 2]))
    Z = synthetic.collinear(MODEL, np.random.default_rng(0), width=1e-6).X
    s = np.linalg.svd(Z - Z.mean(axis=0), compute_uv=False)
    assert s[1] < 1e-4 * s[0]
