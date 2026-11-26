"""Synthetic head angle over time with known truth: fixations, transitions, sway, noise, jitter, gaps."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

# Measured on the Sigillum sessions by experiment B1 (results/B1/distributions.json): quantiles in seconds at LEVELS,
# and the correlation of consecutive frame intervals.
LEVELS = np.array([0, .01, .05, .25, .5, .75, .95, .99, 1.0])
DT_QUANTILES = np.array([.030, .045, .048, .057, .064, .070, .079, .097, .267])
GAP_QUANTILES = np.array([.09, .096, .111, .13, .19, .402, 3.147, 13.799, 70.506])
DT_CORRELATION = 0.45   # Pearson correlation of consecutive intervals, as measured
LATENT_CORRELATION = None  # normal-scale parameter that gives it, set below


@dataclass(frozen=True)
class Truth:
    """Angle (degrees) as a smooth function of time, with derivative."""
    centers: np.ndarray     # transition times
    widths: np.ndarray
    levels: np.ndarray      # fixation angles, one more than transitions
    sway: tuple             # amplitude, frequency (Hz), phase

    def __call__(self, t):
        t = np.asarray(t, float)
        y = np.full(t.shape, self.levels[0])
        for c, w, d in zip(self.centers, self.widths, np.diff(self.levels)):
            y = y + d * 0.5 * (1 + np.tanh((t - c) / w))
        a, f, p = self.sway
        return y + a * np.sin(2 * np.pi * f * t + p)

    def derivative(self, t):
        t = np.asarray(t, float)
        y = np.zeros(t.shape)
        for c, w, d in zip(self.centers, self.widths, np.diff(self.levels)):
            y = y + d * 0.5 / w / np.cosh(np.clip((t - c) / w, -300, 300)) ** 2
        a, f, p = self.sway
        return y + a * 2 * np.pi * f * np.cos(2 * np.pi * f * t + p)


@dataclass(frozen=True)
class Recording:
    t: np.ndarray
    x: np.ndarray           # measured, NaN where missing
    truth: Truth
    valid: np.ndarray


def make_truth(rng, duration=30.0, spread=25.0, hold=(0.8, 3.0), width=(0.08, 0.25), sway=1.0):
    times, t = [], rng.uniform(*hold)
    while t < duration:
        times.append(t)
        t += rng.uniform(*hold)
    n = len(times)
    levels = np.r_[0.0, rng.uniform(-spread, spread, n)]
    levels[2::2] *= 0.15  # come back near the road every other fixation
    return Truth(np.array(times), rng.uniform(*width, n), levels, (sway, rng.uniform(0.2, 0.5), rng.uniform(0, 2 * np.pi)))


def draw(quantiles, rng, n, correlation=0.0):
    """Samples from a distribution given by its quantiles at LEVELS (log interpolation).

    correlation: of consecutive samples on the underlying normal scale (Gaussian copula). The Pearson
    correlation of the samples is smaller; latent_for() finds the parameter for a wanted one.
    """
    z = rng.standard_normal(n)
    for k in range(1, n):
        z[k] = correlation * z[k - 1] + np.sqrt(1 - correlation**2) * z[k]
    return np.exp(np.interp(ndtr(z), LEVELS, np.log(quantiles)))


def latent_for(pearson, quantiles, n=200000, seed=0):
    """Latent correlation whose samples have the given Pearson correlation of consecutive values (bisection)."""
    lo, hi = 0.0, 0.999
    for _ in range(30):
        mid = (lo + hi) / 2
        d = draw(quantiles, np.random.default_rng(seed), n, mid)
        lo, hi = (mid, hi) if np.corrcoef(d[:-1], d[1:])[0, 1] < pearson else (lo, mid)
    return (lo + hi) / 2


LATENT_CORRELATION = 0.576  # latent_for(DT_CORRELATION, DT_QUANTILES), checked by a test


def record(rng, truth, duration=30.0, sigma=0.5, gap_rate=0.1, max_gap=None, jitter=True):
    """Sample a truth. gap_rate: gaps per second, with measured durations (capped at max_gap)."""
    if sigma < 0 or gap_rate < 0:
        raise ValueError("sigma and gap_rate must be >= 0")
    n = int(duration / np.min(DT_QUANTILES)) + 2
    dt = draw(DT_QUANTILES, rng, n, LATENT_CORRELATION) if jitter else np.full(n, np.interp(0.5, LEVELS, DT_QUANTILES))
    t = np.r_[0.0, np.cumsum(dt)]
    t = t[t <= duration]
    x = truth(t) + sigma * rng.standard_normal(len(t))
    valid = np.ones(len(t), bool)
    # A gap is measured from the last valid sample to the next one (as in B1): start at a sample, end at the sample
    # nearest to start + duration, removing at least one sample in between.
    for s in rng.uniform(0, duration, rng.poisson(gap_rate * duration)):
        d = draw(GAP_QUANTILES, rng, 1)[0]
        d = min(d, max_gap) if max_gap else d
        i = int(np.searchsorted(t, s))
        if i >= len(t) - 2:
            continue
        e = max(int(np.argmin(np.abs(t - t[i] - d))), i + 2)
        valid[i + 1:e] = False
    valid[[0, -1]] = True
    return Recording(t, np.where(valid, x, np.nan), truth, valid)
