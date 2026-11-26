import numpy as np
import pytest
from scipy.integrate import quad, simpson as sp_simpson

from nmproj.methods import index, quadrature as q


def grid(seed, n=41):
    rng = np.random.default_rng(seed)
    return np.r_[0, np.cumsum(rng.uniform(0.05, 0.15, n - 1))]


def test_trapezoid_and_simpson_are_exact_where_they_should_be():
    for n in (10, 11):
        t = grid(n, n)
        assert np.isclose(q.trapezoid(t, 3 * t + 1), 1.5 * t[-1] ** 2 + t[-1])
        assert np.isclose(q.simpson(t, t**2 - t), t[-1] ** 3 / 3 - t[-1] ** 2 / 2)


def test_simpson_matches_scipy_on_irregular_samples():
    t = grid(3, 30)
    f = np.sin(3 * t)
    assert abs(q.simpson(t, f) - sp_simpson(f, x=t)) < 5e-4 * abs(sp_simpson(f, x=t)) + 1e-6
    assert abs(q.simpson(t, f) - (1 - np.cos(3 * t[-1])) / 3) < 1e-4


def test_romberg_and_adaptive():
    f = lambda x: np.exp(np.sin(x))
    ref = quad(f, 0, 2, epsabs=1e-14)[0]
    est, diag, n = q.romberg(f, 0, 2, 8)
    assert abs(est - ref) < 1e-12 and n == 2**7 + 1 and len(diag) == 8
    est, n = q.adaptive_simpson(f, 0, 2, 1e-10)
    assert abs(est - ref) < 1e-9 and n > 5
    assert q.romberg(lambda x: x**3, 0, 1, 2)[0] == pytest.approx(0.25)


def test_away_and_rate():
    assert index.away(20, rounding=0) == pytest.approx(0.5) and abs(index.away(20) - 0.5) < 0.01 and index.away(-40) > 0.99 and index.away(0) < 0.01
    t = np.arange(0, 10.001, 0.05)
    th = np.where(t < 5, 0.0, 40.0)
    assert index.rate(t, th) == pytest.approx(0.5, abs=0.01)
    for rule in ("simpson", "romberg", "adaptive"):
        assert index.rate(t, 40 + 0 * t, rule) == pytest.approx(index.away(40), rel=1e-6)


def test_gap_policies():
    t = np.arange(0, 10.001, 0.1)
    th = np.zeros_like(t)
    th[(t > 4) & (t < 6)] = np.nan
    ign, lin, aw = (index.rate(t, th, gaps=g) for g in ("ignore", "linear", "away"))
    assert ign == pytest.approx(index.away(0)) and lin == pytest.approx(index.away(0))
    assert aw == pytest.approx(index.away(0) + (1 - index.away(0)) * 2.0 / 10, rel=1e-6)


def test_counted():
    c = q.Counted(np.sin)
    c(np.zeros(5))
    c(1.0)
    assert c.n == 6


def test_rounding_removes_the_corner():
    th = np.linspace(-2, 2, 4001)
    g0, g1 = index.away(th, rounding=0), index.away(th)
    d0, d1 = np.diff(g0, 2), np.diff(g1, 2)
    assert np.abs(d0).max() > 50 * np.abs(d1).max()


def test_romberg_on_a_shifted_interval_and_its_stopping_rule():
    f = lambda x: np.cos(x)
    est, diag, n = q.romberg(f, 1.0, 3.0, 10)
    assert abs(est - (np.sin(3) - np.sin(1))) < 1e-12
    est, diag, n = q.romberg(f, 1.0, 3.0, 20, tol=1e-6)
    assert abs(est - (np.sin(3) - np.sin(1))) < 1e-6 and len(diag) < 10
    assert abs(diag[-1] - diag[-2]) <= 1e-6 * abs(diag[-1])


def test_adaptive_simpson_tolerance_is_absolute():
    f = lambda x: np.exp(3 * x)
    ref = (np.exp(6) - 1) / 3
    for tol in (1e-3, 1e-7):
        est, n = q.adaptive_simpson(f, 0, 2, tol)
        assert abs(est - ref) < 10 * tol
    assert q.adaptive_simpson(f, 0, 2, 1e-9)[1] > q.adaptive_simpson(f, 0, 2, 1e-3)[1]


def test_rate_rules_are_the_ones_named():
    t = np.linspace(0, 4, 9)
    th = 30 * np.sin(t)
    g = index.away(th)
    assert index.rate(t, th, "trapezoid") == pytest.approx(q.trapezoid(t, g) / 4)
    assert index.rate(t, th, "simpson") == pytest.approx(q.simpson(t, g) / 4)
    assert q.trapezoid(t, g) != pytest.approx(q.simpson(t, g), rel=1e-3)
    S = index.spline_function(t, th)
    ref = q.adaptive_simpson(lambda s: index.away(S(s)), 0, 4, 1e-12)[0] / 4
    assert index.rate(t, th, "adaptive", tol=1e-10) == pytest.approx(ref, abs=1e-8)
    assert index.rate(t, th, "romberg", tol=1e-10) == pytest.approx(ref, abs=1e-8)


def test_simpson_with_two_samples_is_the_trapezoid():
    assert q.simpson([0, 2], [1, 3]) == 4.0
