import cv2
import numpy as np
import pytest

from nmproj.methods import calibration as cal
from nmproj.problems import camera, synthetic

K_TRUE = np.array([[1450.0, 0, 966], [0, 1445, 538], [0, 0, 1]])
D_TRUE = np.array([-0.02, 0.05, -0.0008, -0.0006, -0.07])


def views(n=15, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    board = cal.chessboard()
    X3 = np.column_stack([board - board.mean(axis=0), np.zeros(len(board))])
    out, poses = [], []
    for _ in range(n):
        w = synthetic.euler_to_rotvec(rng.uniform(-35, 35), rng.uniform(-35, 35), rng.uniform(-20, 20))
        pose = np.r_[w, rng.uniform(-100, 100), rng.uniform(-60, 60), rng.uniform(350, 550)]
        P = camera.transform(pose, X3)
        x = cal.distort(P[:, :2] / P[:, 2:], D_TRUE) @ K_TRUE[:2, :2].T + K_TRUE[:2, 2]
        out.append(x + noise * rng.standard_normal(x.shape))
        poses.append(pose)
    return board - board.mean(axis=0), out


def test_homography_exact():
    rng = np.random.default_rng(1)
    H = np.array([[1.1, 0.1, 20], [-0.05, 0.9, 10], [1e-4, 2e-4, 1]])
    X = rng.uniform(0, 200, (30, 2))
    x = np.c_[X, np.ones(30)] @ H.T
    x = x[:, :2] / x[:, 2:]
    assert np.allclose(cal.homography(X, x), H / H[2, 2], rtol=1e-8)


def test_distort_matches_opencv_and_undistort_inverts_it():
    rng = np.random.default_rng(2)
    u = rng.uniform([0, 0], [1920, 1080], (200, 2))
    und = cal.undistort(u, K_TRUE, D_TRUE)
    ref = cv2.undistortPoints(u.reshape(-1, 1, 2), K_TRUE, D_TRUE, P=K_TRUE).reshape(-1, 2)
    assert np.abs(und - ref).max() < 1e-3
    xn = (und - K_TRUE[:2, 2]) / np.diag(K_TRUE)[:2]
    back = cal.distort(xn, D_TRUE) * np.diag(K_TRUE)[:2] + K_TRUE[:2, 2]
    assert np.abs(back - u).max() < 1e-6
    pts = np.c_[xn, np.ones(200)]
    proj = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K_TRUE, D_TRUE)[0].reshape(-1, 2)
    assert np.abs(proj - u).max() < 1e-6


def test_closed_form_without_noise_or_distortion():
    rng = np.random.default_rng(3)
    board = cal.chessboard()
    Hs = []
    for _ in range(6):
        pose = np.r_[synthetic.euler_to_rotvec(rng.uniform(-30, 30), rng.uniform(-30, 30), 5), 0, 0, 500]
        P = camera.transform(pose, np.c_[board, np.zeros(len(board))])
        Hs.append(cal.homography(board, P[:, :2] / P[:, 2:] @ K_TRUE[:2, :2].T + K_TRUE[:2, 2]))
    assert np.allclose(cal.intrinsics(Hs), K_TRUE, rtol=1e-5, atol=1e-3)


def test_full_calibration_recovers_the_camera_and_matches_opencv():
    board, imgs = views()
    c = cal.calibrate(board, imgs)
    assert abs(c.K[0, 0] / 1450 - 1) < 0.005 and abs(c.K[0, 2] - 966) < 3
    assert 0.2 < c.rms < 0.32  # per-point distance: about 0.2 * sqrt(2), less the fitted parameters
    obj = [np.c_[board, np.zeros(len(board))].astype(np.float32)] * len(imgs)
    rms, K, d, *_ = cv2.calibrateCamera(obj, [x.astype(np.float32).reshape(-1, 1, 2) for x in imgs], (1920, 1080), None, None)
    assert abs(c.K[0, 0] - K[0, 0]) < 1 and abs(c.rms - rms) < 1e-3
    assert np.allclose(c.dist[:2], d.ravel()[:2], atol=0.01)


def test_refinement_stops_on_exact_views():
    # Review finding A8-2: without noise the residual reaches rounding level and LM ran to max_iter, overflowing its damping.
    import warnings
    board, imgs = views(noise=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = cal.calibrate(board, imgs)
    assert c.iterations < 50 and c.rms < 1e-8
