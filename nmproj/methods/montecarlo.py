"""Monte Carlo, antithetic variates and randomized Halton points."""
import numpy as np
from scipy.special import ndtri


def primes(n):
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return np.array(out)


def radical_inverse(i, base):
    """Van der Corput: digits of i in the given base, mirrored after the point."""
    i = np.array(i, np.int64)  # a copy: the loop below divides it in place
    out, f = np.zeros(i.shape), 1.0 / base
    while np.any(i > 0):
        out += f * (i % base)
        i //= base
        f /= base
    return out


def halton(n, d, rng=None, skip=1):
    """n points in [0,1)^d; with rng, shifted at random modulo 1 (Cranley-Patterson), which makes them unbiased."""
    idx = np.arange(skip, n + skip)
    P = np.column_stack([radical_inverse(idx, b) for b in primes(d)])
    if rng is not None:
        P = (P + rng.uniform(size=d)) % 1.0
    return P


def normals(kind, n, d, rng):
    """n standard normal vectors of dimension d: plain, antithetic pairs (n even) or randomized Halton."""
    if kind == "plain":
        return rng.standard_normal((n, d))
    if kind == "antithetic":
        z = rng.standard_normal((n // 2, d))
        return np.vstack([z, -z])
    if kind == "halton":
        u = np.clip(halton(n, d, rng), 1e-12, 1 - 1e-12)
        return ndtri(u)
    raise ValueError("kind must be plain, antithetic or halton")
