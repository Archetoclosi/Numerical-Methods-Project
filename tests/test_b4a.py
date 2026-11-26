import numpy as np
import pytest
from scipy.integrate import solve_ivp

from nmproj.methods import ode


def test_sine_response_solves_the_ode():
    tau, fr = .1, 1.3
    t = np.linspace(0, 2, 400)
    ref = solve_ivp(lambda s, y: (np.sin(2 * np.pi * fr * s) - y) / tau, (0, 2), [0], t_eval=t, rtol=1e-11, atol=1e-13).y[0]
    assert np.allclose(ode.sine_response(t, tau, fr), ref, atol=1e-8)


@pytest.mark.parametrize("method,order", [("explicit Euler", 1), ("implicit Euler", 1), ("Heun", 2), ("RK4", 4), ("AB2", 2), ("exact, linear input", 2), ("exact, held input", 1)])
def test_orders_with_the_true_input(method, order):
    tau, fr, err = .1, 1.0, []
    fn = (lambda s: np.sin(2 * np.pi * fr * s)) if not method.startswith("exact") else None
    for n in (100, 200, 400):
        t = np.linspace(0, 1, n + 1)
        x = np.sin(2 * np.pi * fr * t)
        x[0] = 0.0
        y = ode.run(method, t, x, tau, true_x=fn)
        err.append(np.abs(y - ode.sine_response(t, tau, fr)).max())
    p = np.log2(err[1] / err[2])
    assert abs(p - order) < 0.25, p


def test_rk4_falls_to_order_two_with_sampled_input():
    tau, fr, err = .1, 1.0, []
    for n in (100, 200, 400):
        t = np.linspace(0, 1, n + 1)
        y = ode.run("RK4", t, np.sin(2 * np.pi * fr * t), tau)
        err.append(np.abs(y - ode.sine_response(t, tau, fr)).max())
    assert abs(np.log2(err[1] / err[2]) - 2) < 0.25


def test_steps_by_hand():
    t, x = np.array([0, .1, .3]), np.array([0, 1, 1.0])
    tau = .2
    assert np.allclose(ode.run("explicit Euler", t, x, tau), [0, 0, 0 + .2 * (1 - 0) / .2])
    y1 = .5 / 1.5
    assert np.allclose(ode.run("implicit Euler", t, x, tau), [0, y1, (y1 + 1 * 1) / 2])
    assert np.allclose(ode.run("fixed alpha", t, x, tau), [0, .5, .75])
    assert np.allclose(ode.run("exact, held input", t, x, tau)[1], 1 - np.exp(-.5))


def test_stability_functions():
    for m, edge in (("explicit Euler", -2), ("Heun", -2), ("RK4", -2.785), ("AB2", -1)):
        assert ode.stability(m, edge + 0.01) < 1 + 1e-9 and ode.stability(m, edge - 0.02) > 1
    assert ode.stability("implicit Euler", -1e6) < 1 and ode.stability("exact, linear input", -50) < 1


def test_observed_growth_matches_the_stability_function():
    for m in ("explicit Euler", "Heun", "RK4", "implicit Euler"):
        for z in (-1.5, -2.5):
            t = np.arange(60) * (-z * .1)
            x = np.zeros(60)
            x[0] = 1.0
            y = ode.run(m, t, x, .1)
            assert np.isclose(abs(y[-1] / y[-2]), ode.stability(m, z), rtol=1e-6)


def test_missing_samples_and_restart():
    t = np.arange(10) * .1
    x = np.ones(10)
    x[3:6] = np.nan
    y = ode.run("implicit Euler", t, x, .1)
    assert np.isnan(y[3:6]).all() and np.isfinite(y[6])
    x2 = np.r_[np.zeros(3), np.nan, np.nan, np.ones(5)]
    assert ode.run("explicit Euler", t, x2, .1, restart_after=0.25)[5] == 1.0


def test_rejects_unknown_method():
    with pytest.raises(ValueError):
        ode.run("RK5", [0, 1], [0, 1], 1)
