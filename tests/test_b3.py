import numpy as np
import pytest
from scipy.interpolate import BarycentricInterpolator, CubicSpline

from nmproj.methods import interp


def test_lagrange_and_newton_agree_with_scipy():
    rng = np.random.default_rng(0)
    xn = np.sort(rng.uniform(-1, 1, 8))
    yn = np.cos(3 * xn)
    x = np.linspace(-1, 1, 101)
    ref = BarycentricInterpolator(xn, yn)(x)
    assert np.allclose(interp.lagrange(xn, yn, x), ref, atol=1e-10)
    assert np.allclose(interp.newton(xn, interp.divided_differences(xn, yn), x), ref, atol=1e-10)
    assert np.allclose(interp.lagrange(xn, yn, xn), yn)


def test_divided_differences_by_hand():
    assert np.allclose(interp.divided_differences([0, 1, 3], [1, 3, 13]), [1, 2, 1])  # x^2 + x + 1
    assert interp.divided_differences(np.arange(5.0), np.arange(5.0) ** 4)[-1] == pytest.approx(1)


def test_add_node_equals_recomputing():
    xn, yn = np.array([0.0, 0.4, 1.1, 1.5]), np.array([1.0, -2, 0.5, 3])
    x2, c2 = interp.add_node(xn, interp.divided_differences(xn, yn), 0.7, 2.0)
    assert np.allclose(c2, interp.divided_differences(x2, np.r_[yn, 2.0]))


def test_chebyshev_nodes():
    x = interp.chebyshev_nodes(2, 6, 9)
    assert x.min() > 2 and x.max() < 6 and np.isclose(x.mean(), 4)
    assert np.allclose(np.cos(9 * np.arccos((x - 4) / 2)), 0, atol=1e-12)


def test_error_estimate_on_a_polynomial():
    xn = np.array([0.0, 1, 2, 3])
    f = lambda x: x**4
    c = interp.divided_differences(xn, f(xn))
    x = np.array([1.5, 2.5])
    # For x^4 the next divided difference is exactly 1, whatever the extra node.
    assert np.allclose(interp.error_estimate(xn, c, 7.0, f(7.0), x), np.abs(f(x) - interp.newton(xn, c, x)))


@pytest.mark.parametrize("method", interp.METHODS)
def test_fill_keeps_valid_samples_and_is_exact_where_it_should_be(method):
    t = np.cumsum(np.random.default_rng(1).uniform(0.04, 0.09, 80))
    valid = np.ones(80, bool)
    valid[30:36] = valid[60:62] = False
    for f, exact in ((lambda s: 2 + 0 * s, ("hold", "linear", "cubic", "quintic", "septic", "natural spline", "not-a-knot spline")),
                     (lambda s: 3 * s - 1, ("linear", "cubic", "quintic", "septic", "natural spline", "not-a-knot spline")),
                     (lambda s: s**3 - s, ("cubic", "quintic", "septic", "not-a-knot spline"))):
        x = np.where(valid, f(t), 99.0)
        out = interp.fill(t, x, valid, method)
        assert np.array_equal(out[valid], f(t)[valid])
        if method in exact:
            assert np.allclose(out[~valid], f(t)[~valid], atol=1e-9), (method, f(1.0))


def test_fill_spline_matches_scipy_inside_its_window():
    t = np.cumsum(np.random.default_rng(2).uniform(0.04, 0.09, 200))
    x = np.sin(2 * t)
    valid = np.ones(200, bool)
    valid[100:110] = False
    idx = np.flatnonzero(valid & (t >= t[99] - 2) & (t <= t[110] + 2))
    ref = CubicSpline(t[idx], x[idx], bc_type="not-a-knot")(t[100:110])
    assert np.allclose(interp.fill(t, x, valid, "not-a-knot spline")[100:110], ref, atol=1e-10)


def test_ends_stay_missing():
    t, valid = np.arange(10.0), np.r_[False, [True] * 8, False]
    out = interp.fill(t, t, valid, "linear")
    assert np.isnan(out[0]) and np.isnan(out[-1])


def test_hold_uses_the_last_sample_before_the_gap():
    t = np.arange(10.0)
    valid = np.ones(10, bool)
    valid[4:6] = False
    assert np.allclose(interp.fill(t, t, valid, "hold")[4:6], [3, 3])


def test_api_values_sit_exactly_on_the_removed_samples():
    from fastapi.testclient import TestClient
    from app.server import app
    for dur in (0.4, 2.0):
        d = TestClient(app).get("/api/b3", params=dict(duration=dur, seed=0)).json()
        removed = [v is not None for v in d["removed"]]
        for m in d["methods"].values():
            assert [v is not None for v in m["values"]] == removed
