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


def ideal_take(seed=0):
    """A take with an ideal eye sensor: iris ratios linear in the eye angle (200 and 100 degrees per unit), with the head moving too."""
    rng = np.random.default_rng(seed)
    W, H, dist = 300.0, 190.0, 60.0
    targets = [(x, y) for x in (0.08, 0.5, 0.92) for y in (0.08, 0.5, 0.92)] * 2
    t, h, v, ang, ev = [], [], [], [], []
    for i, (x, y) in enumerate(targets):
        yaw, pitch = rng.uniform(-6, 6), rng.uniform(-6, 6)  # independent and different
        ax = np.degrees(np.arctan((x - 0.5) * W / (10 * dist)))
        ay = np.degrees(np.arctan((y * H + 7) / (10 * dist)))
        ex, ey = -ax - yaw, ay - pitch
        tt = i * 2.5 + np.arange(0, 2.5, 0.1)
        ev.append(("gaze_dot", tt[0], tt[-1] + 0.1, (x, y)))
        t += list(tt)
        h += [0.5 + ex / 200] * len(tt)
        v += [0.4 + ey / 100] * len(tt)
        ang += [[yaw, pitch, 0.0]] * len(tt)
    n = len(t)
    return dict(t=np.array(t), events=ev, found=np.ones(n, bool), h=np.array(h), v=np.array(v), ang=np.array(ang), dist=np.full(n, dist), screen_mm=(W, H))


def test_eye_fit_recovers_an_ideal_sensor():
    # Review finding B8-1: yaw and pitch were subtracted from the wrong axes.
    T = ideal_take()
    ex, ey, info = b8.eye_angles(T)
    assert np.isclose(info["slope_h"], 200, rtol=1e-6) and np.isclose(info["slope_v"], 100, rtol=1e-6)
    assert info["held_out_h"] < 1e-6 and info["held_out_v"] < 1e-6
    gaze = T["ang"][:, 0] + ex
    assert np.unique(np.round(gaze, 6)).size == 3  # head plus eyes points at the three columns of targets, whatever the head does


def test_excluded_instructions_are_left_out_everywhere():
    t = np.arange(0, 30, 0.5)
    tk = rec.Take("X_1", {}, t, None, None, None, np.ones(len(t), bool), [("natural", 0, 10, None), ("phone_look", 10, 20, None), ("natural", 20, 30, None)], [("natural", 0)])
    assert [e[0] for e in tk.kept_events()] == ["phone_look", "natural"]
    T = {"t": t, "events": tk.kept_events()}
    assert len(b8.segment_scores(T, np.ones(len(t)))) == 2


def test_ar1_jitter():
    from nmproj.experiments import a8
    ac, f = a8.ar1_jitter(0.0, 100000)
    assert abs(ac + 2 / 3) < 0.01 and abs(f - 1) < 0.02  # independent noise: the textbook values
    ac, f = a8.ar1_jitter(0.9, 100000)
    assert ac < -0.45 and f > 3
