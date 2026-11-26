import numpy as np
import pytest
from scipy.stats import qmc

from nmproj.methods import montecarlo as mc


def test_primes_and_radical_inverse():
    assert list(mc.primes(6)) == [2, 3, 5, 7, 11, 13]
    assert np.allclose(mc.radical_inverse(np.arange(1, 8), 2), [.5, .25, .75, .125, .625, .375, .875])
    assert np.allclose(mc.radical_inverse(np.arange(1, 5), 3), [1 / 3, 2 / 3, 1 / 9, 4 / 9])


def test_halton_matches_scipy_unscrambled():
    ref = qmc.Halton(d=5, scramble=False).random(65)[1:]
    assert np.allclose(mc.halton(64, 5), ref)


def test_shift_keeps_points_in_the_cube_and_is_uniform_in_mean():
    rng = np.random.default_rng(0)
    m = np.mean([mc.halton(32, 3, rng).mean(axis=0) for _ in range(400)], axis=0)
    assert np.allclose(m, 0.5, atol=0.02)
    P = mc.halton(100, 4, rng)
    assert P.min() >= 0 and P.max() < 1


def test_normals():
    rng = np.random.default_rng(1)
    for kind in ("plain", "antithetic", "halton"):
        z = mc.normals(kind, 4096, 3, rng)
        assert z.shape == (4096, 3) and abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05
    z = mc.normals("antithetic", 10, 2, rng)
    assert np.allclose(z[:5], -z[5:])
    with pytest.raises(ValueError):
        mc.normals("sobol", 4, 2, rng)


def test_halton_integrates_smooth_functions_faster_than_plain():
    f = lambda u: np.prod(1 + 0.5 * (u - 0.5), axis=1)  # exact integral 1
    rng = np.random.default_rng(2)
    eh = np.sqrt(np.mean([(f(mc.halton(4096, 4, rng)).mean() - 1) ** 2 for _ in range(30)]))
    ep = np.sqrt(np.mean([(f(rng.uniform(size=(4096, 4))).mean() - 1) ** 2 for _ in range(30)]))
    assert eh < ep / 10


def test_halton_does_not_change_its_input():
    i = np.arange(1, 9)
    mc.radical_inverse(i, 2)
    assert list(i) == list(range(1, 9))


def test_primes_longer():
    p = mc.primes(30)
    assert p[-1] == 113 and all(all(x % d for d in range(2, int(x**0.5) + 1)) for x in p)
