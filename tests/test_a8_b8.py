import numpy as np

from nmproj.experiments import b8
from nmproj.problems import recordings as rec, synthetic


def test_mediapipe_rotation_in_our_frame():
    from scipy.spatial.transform import Rotation
    R_cv = Rotation.from_rotvec(synthetic.euler_to_rotvec(20, -10, 5)).as_matrix()
    M = np.eye(4)
    M[:3, :3] = 1.7 * (rec.FLIP @ R_cv @ rec.FLIP)  # MediaPipe's matrix may carry a scale
    assert np.allclose(rec.mediapipe_rotation(M), R_cv)


def test_iris_ratios():
    u = np.zeros((1, 478, 2))
    for a, b, top, bot, ir in ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473)):
        u[0, a], u[0, b], u[0, top], u[0, bot] = (0, 5), (10, 5), (5, 0), (5, 10)
        u[0, ir] = (7.5, 2.5)
    h, v = b8.iris(u)
    assert np.isclose(h[0], 0.75) and np.isclose(v[0], 0.25)


def test_segment_scores_skip_the_start():
    t = np.arange(0, 20, 0.1)
    T = {"t": t, "events": [("natural", 0, 10, None), ("phone_look", 10, 20, None)]}
    s = np.where(t < 11.5, 0.0, 1.0)
    out = b8.segment_scores(T, s)
    assert out == [(False, 0.0), (True, 1.0)]


def test_take_mask_respects_exclusions():
    t = np.arange(0, 30, 0.5)
    tk = rec.Take("X_1", {}, t, None, None, None, np.ones(len(t), bool), [("still", 0, 10, None), ("yaw", 10, 20, None), ("still", 20, 30, None)], [("still", 0)])
    m = tk.mask("still", skip=1.0)
    assert not m[t < 20].any() and m[(t >= 21) & (t < 30)].all()
