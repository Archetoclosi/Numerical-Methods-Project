import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

from nmproj.methods import tridiag as tri


def nodes(seed, n=40):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.03, 0.12, n))
    return t, np.sin(3 * t) + rng.normal(0, .1, n)


def banded(a, b, c):
    return np.vstack([np.r_[0, c[:-1]], b, np.r_[a[1:], 0]])


@pytest.mark.parametrize("ends", ["natural", "not-a-knot"])
def test_spline_matches_scipy(ends):
    t, y = nodes(0)
    a, b, c, d = tri.spline_system(t, y, ends)
    M = tri.moments(t, tri.thomas(a, b, c, d), ends)
    x = np.linspace(t[0], t[-1], 777)
    ref = CubicSpline(t, y, bc_type=ends)
    assert np.allclose(tri.evaluate(t, y, M, x), ref(x), atol=1e-11)
    assert np.allclose(M, ref(t, 2), atol=1e-9)
    assert np.allclose(tri.evaluate(t, y, M, t), y)


def test_thomas_matches_lapack():
    for seed in range(5):
        t, y = nodes(seed, 300)
        a, b, c, d = tri.spline_system(t, y, "not-a-knot")
        assert np.allclose(tri.thomas(a, b, c, d), solve_banded((1, 1), banded(a, b, c), d), rtol=1e-12, atol=1e-10)
    rng = np.random.default_rng(1)
    a, c, b = rng.normal(size=30), rng.normal(size=30), 5 + rng.random(30)
    a[0] = c[-1] = 0
    d = rng.normal(size=30)
    assert np.allclose(tri.dense(a, b, c) @ tri.thomas(a, b, c, d), d)


@pytest.mark.parametrize("method", ["jacobi", "gauss_seidel", "sor"])
def test_iterative_methods_reach_the_thomas_solution(method):
    t, y = nodes(2, 200)
    a, b, c, d = tri.spline_system(t, y)
    kw = {"omega": 1.07} if method == "sor" else {}
    r = getattr(tri, method)(a, b, c, d, **kw)
    ref = tri.thomas(a, b, c, d)
    assert r.converged and r.residuals[-1] <= 1e-12 and np.linalg.norm(r.x - ref) / np.linalg.norm(ref) < 1e-11
    assert r.iterations == len(r.residuals)


def test_one_step_by_hand():
    a, b, c, d = np.array([0, 1., 1.]), np.array([4., 4., 4.]), np.array([1., 1., 0]), np.array([5., 6., 5.])
    assert np.allclose(tri.jacobi(a, b, c, d, max_iter=1).x, d / 4)
    gs = tri.gauss_seidel(a, b, c, d, max_iter=1).x
    assert np.allclose(gs, [5 / 4, (6 - 5 / 4) / 4, (5 - (6 - 5 / 4) / 4) / 4])
    s = tri.sor(a, b, c, d, 1.5, max_iter=1).x
    x0 = 1.5 * 5 / 4
    x1 = 1.5 * (6 - x0) / 4
    assert np.allclose(s, [x0, x1, 1.5 * (5 - x1) / 4])


def test_radii_and_young():
    t = np.arange(30) * .064
    a, b, c, _ = tri.spline_system(t, np.zeros(30))
    r = tri.radii(a, b, c)
    n = len(b)
    assert np.isclose(r["jacobi"], np.cos(np.pi / (n + 1)) / 2, rtol=1e-6)
    assert np.isclose(r["gauss_seidel"], r["jacobi"] ** 2, rtol=1e-6)
    w = tri.optimal_omega(r["jacobi"])
    assert np.isclose(tri.radii(a, b, c, w)["sor"], w - 1, rtol=1e-3)
    assert np.isclose(tri.gershgorin_jacobi(a, b, c), 0.5)


def test_observed_rate_matches_radius():
    t, y = nodes(3, 120)
    a, b, c, d = tri.spline_system(t, y)
    r = tri.radii(a, b, c)
    for name, key in (("jacobi", "jacobi"), ("gauss_seidel", "gauss_seidel")):
        res = np.array(getattr(tri, name)(a, b, c, d, tol=1e-15, max_iter=200).residuals)
        k = np.flatnonzero((res < 1e-3) & (res > 1e-13))
        rate = (res[k[-1]] / res[k[0]]) ** (1 / (k[-1] - k[0]))
        if name == "jacobi":
            assert abs(rate / r[key] - 1) < 0.15
        else:
            # Gauss-Seidel is not normal: before the asymptotic radius 1/4 it follows the infinity-norm bound
            # max beta/(1 - alpha) = (1/4)/(3/4) = 1/3 for about n steps.
            assert r[key] < rate <= 1 / 3 + 0.01, (rate, r[key])


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        tri.spline_system([0, 1, 2], [0, 0, 0])
    with pytest.raises(ValueError):
        tri.spline_system([0, 1, 1, 2], [0] * 4)
    with pytest.raises(ValueError):
        tri.spline_system([0, 1, 2, 3], [0] * 4, "clamped")
    with pytest.raises(ValueError):
        tri.sor(*tri.spline_system([0, 1, 2, 3, 4], [0] * 5), omega=2.0)


def test_gauss_seidel_infinity_norm_bound():
    t = np.arange(60) * .064
    a, b, c, _ = tri.spline_system(t, np.zeros(60))
    A = tri.dense(a, b, c)
    G = np.linalg.solve(np.tril(A), -np.triu(A, 1))
    assert np.abs(G).sum(axis=1).max() <= 1 / 3 + 1e-12
    assert np.isclose(tri.gauss_seidel_bound(a, b, c), 1 / 3)
