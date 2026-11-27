"""B6: how uncertain is the index? Monte Carlo, antithetic variates and randomized Halton."""
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from ..methods import index, montecarlo as mc, solvers
from ..problems import camera, face_model, signal, synthetic
from ..problems.metrics import rotation_error_deg
from . import report

SEED, REPEATS = 20261206, 100
SIGMA, NS = 0.4, tuple(2**k for k in range(4, 15))
KINDS = {"plain": ("Plain Monte Carlo", "#3987e5", "-"), "antithetic": ("Antithetic variates", "#d95926", "--"), "halton": ("Randomized Halton (shifted)", "#199e70", ":"),
         "halton scrambled": ("Scrambled Halton, SciPy", "#8d98a8", "-."), "sobol scrambled": ("Scrambled Sobol, SciPy", "#c98500", (0, (4, 2)))}
LIBRARY = ("halton scrambled", "sobol scrambled")  # library constructions, added after the review as references: not methods of ours
PREDICTION = ("Plain Monte Carlo error falls like N^-1/2 for the mean of D and for the probability of a false alarm. Antithetic variates cut the variance of the mean "
              "by over 2 times but help little for the probability. Randomized Halton in about 160 dimensions has a slope between -0.5 and -0.8. The yaw noise "
              "from Project A at 1 px with 30 landmarks is between 0.4 and 1 degree.")


def normals(kind, n, d, rng):
    """Our generators, or a scrambled library sequence mapped to normals like ours."""
    if kind not in LIBRARY:
        return mc.normals(kind, n, d, rng)
    seed = int(rng.integers(2**31))
    u = (qmc.Halton(d, scramble=True, seed=seed) if kind == "halton scrambled" else qmc.Sobol(d, scramble=True, seed=seed)).random(n)
    return ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def exceed_level(samples, q=0.9):
    """The level that noise alone crosses with probability 1 - q, and that probability measured on the samples (1 - q by construction)."""
    level = float(np.quantile(samples, q))
    return level, float(np.mean(samples > level))


def rates(t, theta, Z, sigma):
    """D/T for every row of noise Z (trapezoid), vectorized."""
    g = index.away(theta[None, :] + sigma * Z)
    h = np.diff(t)
    return (g[:, 1:] + g[:, :-1]) @ h / 2 / (t[-1] - t[0])


def run(out=Path("results/B6")):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # A 10 s window whose index sits near a threshold: the case where noise decides alarms.
    for _ in range(200):
        truth = signal.make_truth(rng, 10, spread=30)
        r = signal.record(rng, truth, 10, 0.0, 0)
        base = rates(r.t, truth(r.t), np.zeros((1, len(r.t))), 0)[0]
        if 0.1 < base < 0.3:
            break
    t, theta, d = r.t, truth(r.t), len(r.t)
    big = np.concatenate([rates(t, theta, rng.standard_normal((2**15, d)), SIGMA) for _ in range(32)])
    # The mean comes from antithetic pairs: plain samples would leave a reference error larger than the antithetic errors measured.
    mean_ref = float(np.mean([rates(t, theta, mc.normals("antithetic", 2**15, d, rng), SIGMA).mean() for _ in range(32)]))
    threshold, p_ref = exceed_level(big)  # a level that noise alone crosses 10% of the time: a benchmark, not the false alarm rate of a real alarm
    sd = float(big.std())
    # Sensitivity: the same marginal noise, but one error shared by the whole window instead of independent per frame.
    sd_common = float(rates(t, theta, np.repeat(rng.standard_normal((2**15, 1)), d, axis=1), SIGMA).std())
    err = {(k, q): [] for k in KINDS for q in ("mean", "prob")}
    for k in KINDS:
        for n in NS:
            em, ep = [], []
            for _ in range(REPEATS):
                v = rates(t, theta, normals(k, n, d, rng), SIGMA)
                em.append(v.mean() - mean_ref)
                ep.append(np.mean(v > threshold) - p_ref)
            err[k, "mean"].append(float(np.sqrt(np.mean(np.square(em)))))
            err[k, "prob"].append(float(np.sqrt(np.mean(np.square(ep)))))
    slope = lambda k, q: float(np.polyfit(np.log(NS), np.log(err[k, q]), 1)[0])
    gain = lambda k, q: float(np.median(np.array(err["plain", q]) ** 2 / np.array(err[k, q]) ** 2))

    # Yaw noise produced by Project A: landmarks with 1 px noise, LM from the true pose.
    model, K = face_model.load(), camera.default_intrinsics()
    yaw_sd = {}
    for yaw in (0, 20, 40):
        th = np.r_[synthetic.euler_to_rotvec(yaw, 0, 0), 0, 0, 60]
        e = []
        for _ in range(300):
            p = synthetic.generate(model, K, rng, th, sigma=1.0)
            fit = solvers.solve("lm", p.X, p.u, K, th)
            e.append(synthetic.rotvec_to_euler(fit.theta[:3])[0] - yaw)
        yaw_sd[yaw] = float(np.std(e))

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for ax, qq, title in zip(axs, ("mean", "prob"), ("mean of D/T", "probability over the 90th percentile")):
            for k, (label, color, dash) in KINDS.items():
                ax.loglog(NS, err[k, qq], color=color, ls=dash, lw=2, label=label)
            ax.loglog(NS, err["plain", qq][0] * np.sqrt(NS[0] / np.array(NS)), color="#8d98a8", lw=1, label="N^-1/2")
            ax.set(title=title, xlabel="samples N", ylabel="RMS error")
        axs[0].legend(frameon=False, fontsize=8)
        return fig

    names = {k: v[0] for k, v in KINDS.items()}
    tabs = [report.table("Convergence", ["Method", "Slope, mean", "Slope, probability", "Variance reduction, mean", "Variance reduction, probability"],
                         [[names[k], f"{slope(k, 'mean'):.2f}", f"{slope(k, 'prob'):.2f}", f"{gain(k, 'mean'):.1f}", f"{gain(k, 'prob'):.1f}"] for k in KINDS],
                         f"{REPEATS} repetitions per N, N from 16 to 16384; {d} noise values per window (the dimension). References from 2^20 samples (antithetic for the mean, plain for the probability). Variance reduction: plain mean squared error over method mean squared error against those references, median over N. The scrambled sequences are SciPy's, as references."),
            report.table("The window", ["Quantity", "Value"],
                         [["D/T without noise", f"{100 * base:.2f}%"], ["Mean D/T with noise 0.4°", f"{100 * mean_ref:.2f}%"], ["Its standard deviation", f"{100 * sd:.2f} points"],
                          ["Level crossed by noise 10% of the time (90th percentile)", f"{100 * threshold:.2f}%"], ["Probability over that level (fixed by its definition)", f"{p_ref:.3f}"],
                          ["Standard deviation if the error is shared by the whole window", f"{100 * sd_common:.2f} points"]]),
            report.table("Yaw noise from Project A, 1 px on 30 landmarks, 60 cm", ["Yaw", "Standard deviation of the estimated yaw"], [[f"{y}°", f"{v:.2f}°"] for y, v in yaw_sd.items()],
                         "300 fits per yaw.")]
    for tb in tabs:
        print("\n##", tb["title"], tb["note"])
        for x in tb["rows"]:
            print("  ".join(map(str, x)))
    dd = dict(slope=slope, gain=gain, yaw_sd=yaw_sd, base=base, mean_ref=mean_ref, sd=sd, sd_common=sd_common, d=d)
    report.save(out, SEED, REPEATS, PREDICTION, claims(dd), tables=tabs,
                recommendation="For this window: antithetic pairs for means of the index, or a scrambled Sobol sequence; plain sampling for the probability over a level. Our shifted Halton does not pay in this many dimensions, but scrambled sequences do: the dimension alone does not rule out quasi-random points. One window and one noise model: not a general ranking.",
                figures=[report.figure(out, "convergence", "Error against the number of samples", "One 10 s window whose index sits near a threshold, noise 0.4°.", draw)])


def claims(d):
    sl, g, y = d["slope"], d["gain"], d["yaw_sd"]
    return [
        ("Plain Monte Carlo errors fall with slope {a:.2f} for the mean and {b:.2f} for the probability over the 90th percentile, as predicted (-1/2).",
         {"a": sl("plain", "mean"), "b": sl("plain", "prob")}, abs(sl("plain", "mean") + 0.5) < 0.07 and abs(sl("plain", "prob") + 0.5) < 0.07),
        ("Antithetic variates cut the mean squared error of the mean by {a:.0f} times, far beyond the predicted 2; a hypothesis consistent with this: at 0.4 degrees D is almost linear in the noise, and opposite samples cancel the linear term. For the probability the gain is {b:.1f}, as predicted. The gain is not automatic: for an even integrand the pairs would double the variance.",
         {"a": g("antithetic", "mean"), "b": g("antithetic", "prob")}, g("antithetic", "mean") > 10 and g("antithetic", "prob") < 1.5),
        ("Our randomized Halton (one random shift) in {d} dimensions reaches slope {a:.2f} for the mean, within the predicted -0.5 to -0.8, but from far behind: its median mean squared error is {b:.1f} times that of plain Monte Carlo. For the probability, an indicator with a jump, its slope is {c:.2f}.",
         {"d": d["d"], "a": sl("halton", "mean"), "b": 1 / g("halton", "mean"), "c": sl("halton", "prob")}, -0.8 <= sl("halton", "mean") <= -0.5 and g("halton", "mean") < 1),
        ("The dimension alone is not the reason: scrambled sequences from SciPy, in the same {d} dimensions, cut the mean squared error of the mean by {h:.0f} times (Halton) and {s:.0f} times (Sobol), with slopes {hs:.2f} and {ss:.2f}. At the largest N their errors approach that of the reference (about 1e-7), so these gains are if anything too low. A hypothesis for why they do well: the mean of D is a weighted sum of functions of one coordinate each, an easy case for quasi-random points.",
         {"d": d["d"], "h": g("halton scrambled", "mean"), "s": g("sobol scrambled", "mean"), "hs": sl("halton scrambled", "mean"), "ss": sl("sobol scrambled", "mean")},
         g("halton scrambled", "mean") > 1 and g("sobol scrambled", "mean") > 10),
        ("The yaw noise produced by Project A with 1 px on 30 landmarks, from the true pose with the right face, is {a:.2f} to {b:.2f} degrees: at the low end of the predicted 0.4 to 1 and close to the 0.4 measured on Sigillum. In this synthetic setting 0.4 degrees is not optimistic; real bias and correlated errors are not covered.",
         {"a": min(y.values()), "b": max(y.values())}, 0.3 <= min(y.values()) and max(y.values()) <= 0.5),
        ("At this noise the index barely moves: D/T is {a:.2f}% without noise and {b:.2f}% on average with it, with a spread of {c:.2f} points when the noise is independent per frame. If the same error is shared by the whole window, the spread is {e:.2f} points, {r:.1f} times larger: the conclusion depends on the noise model, and over one 10 s window both stay small next to the gaps of B5.",
         {"a": 100 * d["base"], "b": 100 * d["mean_ref"], "c": 100 * d["sd"], "e": 100 * d["sd_common"], "r": d["sd_common"] / d["sd"]}, d["sd"] < 0.01 and d["sd_common"] > d["sd"] and d["sd_common"] < 0.02)]
