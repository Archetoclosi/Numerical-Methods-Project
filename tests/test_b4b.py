import numpy as np
import pytest

from nmproj.methods import smooth


def test_local_fit_reproduces_polynomials_of_its_degree():
    t = np.sort(np.random.default_rng(0).uniform(0, 1, 15))
    for degree in (2, 3):
        x = np.polyval(np.arange(1, degree + 2), t)
        for solver in ("normal", "qr"):
            assert np.isclose(smooth.local_fit(t, x, 0.4, degree, solver), np.polyval(np.arange(1, degree + 2), 0.4))


def test_local_fit_matches_numpy_polyfit():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 1, 20))
    x = np.sin(4 * t) + rng.normal(0, .1, 20)
    ref = np.polyval(np.polyfit(t, x, 2), 0.5)
    assert np.isclose(smooth.local_fit(t, x, 0.5, 2, "qr"), ref) and np.isclose(smooth.local_fit(t, x, 0.5, 2, "normal"), ref)


def test_uncentered_normal_equations_lose_digits_far_from_zero():
    rng = np.random.default_rng(2)
    t = 3600 + np.sort(rng.uniform(0, 0.5, 12))
    x = np.cos(5 * t)
    ref = smooth.local_fit(t, x, t[6], 3, "qr", center=True)
    try:
        bad = smooth.local_fit(t, x, t[6], 3, "normal", center=False)
        assert abs(bad - ref) > 1e-3
    except np.linalg.LinAlgError:
        pass  # breaking down is also losing the digits
    # Without centering QR loses digits too: the Vandermonde matrix itself is ill-conditioned.
    assert 1e-8 < abs(smooth.local_fit(t, x, t[6], 3, "qr", center=False) - ref) < 1e-2 and abs(smooth.local_fit(t, x, t[6], 3, "normal", center=True) - ref) < 1e-10


def test_window_and_causality():
    t = np.arange(50) * 0.05
    x = np.where(t >= 1.25, 1.0, 0.0)
    c = smooth.smooth(t, x, 0.4, 0, causal=True)
    assert np.all(c[(t < 1.25) & np.isfinite(c)] == 0) and np.isfinite(c[1:]).all()  # a causal fit never sees the future
    x2 = x.copy()
    x2[10] = np.nan
    assert np.isnan(smooth.smooth(t, x2, 0.4, 2)[10])
    assert np.isnan(smooth.smooth(t, x, 0.06, 2)).all()  # too few samples


def test_delay():
    from nmproj.problems import signal
    t = np.arange(0, 20, 0.05)
    f = signal.make_truth(np.random.default_rng(0), 20)
    assert abs(smooth.delay(t, f, f(t - 0.12)) - 0.12) < 0.005
    assert abs(smooth.delay(t, f, f(t + 0.08)) + 0.08) < 0.005


def test_rejects_unknown_solver():
    with pytest.raises(ValueError):
        smooth.local_fit([0, 1, 2], [0, 1, 2], 1, 1, "svd")


def test_delay_of_the_exponential_filter_is_its_time_constant_for_slow_signals():
    from nmproj.methods import ode
    t = np.arange(0, 60, 0.02)
    f = lambda s: np.sin(0.3 * s) + 0.6 * np.sin(0.5 * s + 1)
    y = ode.run("exact, linear input", t, f(t), 0.1)
    assert abs(smooth.delay(t, f, y) - 0.1) < 0.005


@pytest.mark.parametrize("path", ["b2?nodes=gap%20at%20the%20end&ends=not-a-knot&n=50", "b3?duration=2&sigma=1", "b4?hole=true&restart=true&causal=true&degree=3"])
def test_api(path):
    from fastapi.testclient import TestClient
    from app.server import app
    assert TestClient(app).get("/api/" + path).status_code == 200


def test_window_weights_reproduce_the_fit():
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.04, 0.09, 80))
    x = np.sin(3 * t) + rng.normal(0, .3, 80)
    W = smooth.window_weights(t, 0.4, 2)
    y = smooth.smooth(t, x, 0.4, 2)
    for k, (idx, w) in W.items():
        assert np.isclose(w @ x[idx], y[k])
    assert set(W) == set(np.flatnonzero(np.isfinite(y)))


def test_delay_beyond_the_search_is_flagged():
    t = np.arange(0, 20, 0.02)
    f = lambda s: np.sin(0.7 * s) + 0.4 * np.sin(1.9 * s)
    assert abs(smooth.delay(t, f, f(t - 0.25)) - 0.25) < 0.003
    assert np.isnan(smooth.delay(t, f, f(t - 0.6)))


def test_noise_from_weights_matches_theory_for_the_ema():
    from nmproj.experiments import b4b
    t = np.arange(400) * 0.064
    v = b4b.noise_from_weights(t, None, t > 2)
    assert abs(v - 1 / np.sqrt(3)) < 0.005
