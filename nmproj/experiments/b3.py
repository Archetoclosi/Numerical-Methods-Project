"""B3: filling the holes left by frames without a head."""
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from ..methods import interp
from ..problems import signal
from . import report
from .a4 import _csv, _flat

SEED, TRIALS = 20261202, 300
DURATIONS = (0.1, 0.2, 0.4, 0.7, 1.0, 2.0, 4.0)
SIGMAS = (0.0, 0.4)
STYLE = {"hold": ("Hold last value", "#8d98a8", (0, (1, 1))), "linear": ("Linear", "#9085e9", (0, (8, 3))), "cubic": ("Cubic, 2+2 samples", "#3987e5", "-"),
         "quintic": ("Degree 5, 3+3", "#d95926", "--"), "septic": ("Degree 7, 4+4", "#c98500", "-."), "natural spline": ("Natural spline", "#199e70", ":"),
         "not-a-knot spline": ("Not-a-knot spline", "#d55181", (0, (4, 2)))}
PREDICTION = ("Lagrange and Newton agree to rounding and Newton adds a node in O(n). Equally spaced high degree shows Runge growth, Chebyshev nodes do not. "
              "With noise the cubic beats degree 5 and 7 on short gaps. Splines and the local cubic are within 20% up to 0.5 s; beyond 1 s all err by "
              "several degrees and linear is no worse than splines. The divided-difference estimate is within a factor 10 without noise and useless with it.")


def runge(x):
    return 1 / (1 + 25 * x**2)


def ar1(rng, n, sigma, rho):
    """Correlated noise with marginal standard deviation sigma."""
    e = np.zeros(n)
    e[0] = rng.standard_normal()
    for k in range(1, n):
        e[k] = rho * e[k - 1] + np.sqrt(1 - rho**2) * rng.standard_normal()
    return sigma * e


def gap_job(j):
    dur, sigma, trial = j[:3]
    kind = j[3] if len(j) > 3 else "white"
    rng = np.random.default_rng([SEED, trial])
    truth = signal.make_truth(rng, 20)
    r = signal.record(rng, truth, 20, sigma if kind == "white" else 0.0, gap_rate=0)
    if kind != "white":
        r = signal.Recording(r.t, r.x + ar1(rng, len(r.t), sigma, 0.8), truth, r.valid)
    s = rng.uniform(6, 14 - dur)
    valid = ~((r.t > s) & (r.t < s + dur))
    if valid.all():  # a short window can fall between two samples: remove the nearest one
        valid[np.argmin(np.abs(r.t - s - dur / 2))] = False
    miss = ~valid
    out = []
    for m in STYLE:
        f = interp.fill(r.t, r.x, valid, m)
        out.append((dur, sigma if kind == "white" else -sigma, trial, m, float(np.sqrt(np.mean((f[miss] - truth(r.t[miss])) ** 2)))))
    if sigma == 0 and dur <= 0.4 and kind == "white":
        k = np.flatnonzero(valid)
        j0 = np.searchsorted(k, np.flatnonzero(miss)[0]) - 1
        idx = k[j0 - 1:j0 + 3]
        c = interp.divided_differences(r.t[idx], r.x[idx])
        mid = r.t[miss][len(r.t[miss]) // 2]
        e = float(interp.error_estimate(r.t[idx], c, r.t[k[j0 + 3]], r.x[k[j0 + 3]], mid))
        out.append((dur, sigma, trial, "estimate", e / max(abs(interp.newton(r.t[idx], c, mid) - truth(mid)), 1e-300)))
    return out


def run(out=Path("results/B3")):
    out.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        rows = _flat(pool.map(gap_job, [(d, s, t) for d in DURATIONS for s in SIGMAS + (0.05,) for t in range(TRIALS)], chunksize=20))
        rows += _flat(pool.map(gap_job, [(d, 0.4, t, "ar1") for d in (0.4, 1.0, 2.0) for t in range(TRIALS)], chunksize=20))
    _csv(out / "gaps.csv", ["duration", "sigma", "trial", "method", "rmse_deg"], rows)
    med = lambda d, s, m: float(np.median([r[4] for r in rows if r[0] == d and r[1] == s and r[3] == m]))
    q95 = lambda d, s, m: float(np.quantile([r[4] for r in rows if r[0] == d and r[1] == s and r[3] == m], 0.95))
    wins = lambda d, s, a, b: float(np.mean([x[4] < y[4] for x, y in zip(*([r for r in rows if r[0] == d and r[1] == s and r[3] == m] for m in (a, b)))]))
    est = np.array([r[4] for r in rows if r[3] == "estimate"])

    # Lagrange against Newton: agreement, cost of evaluation and of one more node.
    agree, cost = [], []
    for n in (4, 8, 16, 32, 64):
        xn = np.linspace(-1, 1, n)
        yn = runge(xn)
        x = np.linspace(-1, 1, 1001)
        c = interp.divided_differences(xn, yn)
        a, b = interp.lagrange(xn, yn, x), interp.newton(xn, c, x)
        agree.append((n, float(np.max(np.abs(a - b)) / np.max(np.abs(b)))))
        tl = []
        for f in (lambda: interp.lagrange(np.r_[xn, 1.5], np.r_[yn, 0.0], x[:50]), lambda: interp.divided_differences(np.r_[xn, 1.5], np.r_[yn, 0.0]),
                  lambda: interp.add_node(xn, c, 1.5, 0.0)):
            t0 = perf_counter()
            for _ in range(20):
                f()
            tl.append(1e6 * (perf_counter() - t0) / 20)
        cost.append((n, *tl))

    # Runge: equally spaced against Chebyshev nodes, for the Runge function and for 4 s of a head signal.
    rng = np.random.default_rng(SEED)
    tr = signal.make_truth(rng, 8)
    runge_rows = []
    for n in (5, 9, 13, 17, 21, 31):
        for name, f, a, b in (("Runge function", runge, -1.0, 1.0), ("head signal, 4 s", tr, 2.0, 6.0)):
            x = np.linspace(a, b, 2001)
            for nodes, xn in (("equally spaced", np.linspace(a, b, n)), ("Chebyshev", interp.chebyshev_nodes(a, b, n))):
                p = interp.newton(xn, interp.divided_differences(xn, f(xn)), x)
                runge_rows.append((name, n, nodes, float(np.max(np.abs(p - f(x))))))
    rg = lambda name, n, nodes: next(r[3] for r in runge_rows if r[:3] == (name, n, nodes))

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
        for ax, s in zip(axs, SIGMAS):
            for m, (label, color, dash) in STYLE.items():
                ax.loglog(DURATIONS, [med(d, s, m) for d in DURATIONS], ls=dash, color=color, label=label, lw=2)
            ax.set(title=f"noise {s:g}°", xlabel="gap duration (s)")
            ax.set_xticks(DURATIONS, [f"{d:g}" for d in DURATIONS])
            ax.minorticks_off()
        axs[0].set_ylabel("median RMS error in the gap (deg)")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        return fig

    names = {m: v[0] for m, v in STYLE.items()}
    tabs = [report.table("Error in the gap, median over trials", ["Gap", "Noise", *names.values()],
                         [[f"{d:g} s", f"{s:g}°", *(f"{med(d, s, m):.2f}" for m in STYLE)] for d in DURATIONS for s in SIGMAS], f"Degrees, {TRIALS} synthetic signals per case, one gap each."),
            report.table("Other noise and the tails", ["Gap", "Noise", *names.values()],
                         [[f"{d:g} s", "white 0.05°", *(f"{med(d, 0.05, m):.2f}" for m in STYLE)] for d in (0.4, 1.0)] +
                         [[f"{d:g} s", "correlated 0.4° (AR, 0.8)", *(f"{med(d, -0.4, m):.2f}" for m in STYLE)] for d in (0.4, 1.0, 2.0)] +
                         [[f"{d:g} s", "white 0.4°, 95th percentile", *(f"{q95(d, 0.4, m):.2f}" for m in STYLE)] for d in (0.4, 1.0, 2.0)],
                         "Medians unless stated. Correlated noise is a sensitivity test, not a measured property of the recordings."),
            report.table("Runge: largest error of one polynomial through n nodes", ["Function", "Nodes", "Equally spaced", "Chebyshev"],
                         [[name, n, f"{rg(name, n, 'equally spaced'):.2g}", f"{rg(name, n, 'Chebyshev'):.2g}"] for name in ("Runge function", "head signal, 4 s") for n in (5, 9, 13, 17, 21, 31)],
                         "Chebyshev nodes need samples at chosen times: possible only after resampling, not on the recorded samples."),
            report.table("Lagrange against Newton", ["Nodes", "Largest relative difference", "Lagrange, 50 points with one more node (µs)", "Newton, coefficients from scratch (µs)", "Newton, adding the node (µs)"],
                         [[n, f"{a:.0e}", f"{c[1]:.0f}", f"{c[2]:.0f}", f"{c[3]:.0f}"] for (n, a), c in zip(agree, cost)], "Equally spaced nodes on the Runge function."),
            report.table("Error estimate from the next divided difference", ["Quantity", "Value"],
                         [["Median of estimated over actual error", f"{np.median(est):.2f}"], ["Within a factor 10", f"{np.mean((est > 0.1) & (est < 10)):.0%}"], ["Cases", len(est)]],
                         "Cubic through 2+2 samples, no noise, gaps up to 0.4 s, at the middle of the gap.")]
    for tb in tabs:
        print("\n##", tb["title"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(med=med, q95=q95, wins=wins, est=est, agree=agree, cost=cost, rg=rg)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="On synthetic signals with white noise near 0.4 degrees, linear interpolation for the typical case and a cubic if the worst cases matter; with smaller noise, a cubic or spline. Gaps of about 1 s or more give errors of degrees: whether to leave them unknown depends on the error the index can accept.",
                figures=[report.figure(out, "gaps", "Error against gap duration", "Synthetic head signals; noise only on the samples used.", draw)])


def claims(d):
    m, ag, rg = d["med"], dict(d["agree"]), d["rg"]
    cost = {c[0]: c for c in d["cost"]}
    sp = "natural spline"
    return [
        ("Lagrange and Newton agree to {a:.0e} with 8 nodes, but only to {b:.0e} with 64: on equally spaced nodes both are unstable at high degree.",
         {"a": ag[8], "b": ag[64]}, ag[8] < 1e-12 and ag[64] > 1e-6),
        ("Adding a node costs Newton {a:.0f} µs against {b:.0f} for recomputing its coefficients (64 nodes). Our classical Lagrange form has to start again; a barycentric form would not.",
         {"a": cost[64][3], "b": cost[64][2]}, cost[64][3] < cost[64][2]),
        ("Runge, as predicted: with 21 equally spaced nodes the error is {a:.0f} on the Runge function and {b:.0f} degrees on 4 s of head signal; Chebyshev nodes give {c:.3f} and {e:.2f}.",
         {"a": rg("Runge function", 21, "equally spaced"), "b": rg("head signal, 4 s", 21, "equally spaced"), "c": rg("Runge function", 21, "Chebyshev"), "e": rg("head signal, 4 s", 21, "Chebyshev")},
         rg("Runge function", 21, "equally spaced") > 10 and rg("Runge function", 21, "Chebyshev") < 0.1 and rg("head signal, 4 s", 21, "Chebyshev") < rg("head signal, 4 s", 21, "equally spaced") / 10),
        ("With 0.4 degrees of noise higher degree hurts, as predicted: on 0.4 s gaps the cubic errs by {a:.2f}, degree 5 by {b:.2f} and degree 7 by {c:.2f}; on 2 s gaps degree 7 reaches {e:.0f} degrees.",
         {"a": m(.4, .4, "cubic"), "b": m(.4, .4, "quintic"), "c": m(.4, .4, "septic"), "e": m(2, .4, "septic")},
         m(.4, .4, "cubic") < m(.4, .4, "quintic") < m(.4, .4, "septic") and m(2, .4, "septic") > 20),
        ("Not predicted: with white noise of 0.4 degrees linear interpolation has the lowest median error at every duration tried ({a:.2f} against {b:.2f} for the spline at 0.4 s, {c:.2f} against {e:.2f} at 2 s). Medians only: at 1 s it beats the cubic in {w:.0%} of the trials.",
         {"a": m(.4, .4, "linear"), "b": m(.4, .4, sp), "c": m(2, .4, "linear"), "e": m(2, .4, sp), "w": d["wins"](1.0, .4, "linear", "cubic")},
         all(m(d_, .4, "linear") <= min(m(d_, .4, x) for x in STYLE if x != "linear") for d_ in DURATIONS)),
        ("The ranking depends on the noise: with white noise of 0.05 degrees the cubic wins at 0.4 s ({c:.2f} against {e:.2f}). With correlated noise of 0.4 degrees it wins at 2 s ({a:.2f} against {b:.2f}) but not at 1 s ({g:.2f} against {h:.2f}): the review found it ahead at 1 s with its own generator, so this part of the prediction holds only partly.",
         {"a": m(2, -.4, "cubic"), "b": m(2, -.4, "linear"), "c": m(.4, .05, "cubic"), "e": m(.4, .05, "linear"), "g": m(1, -.4, "cubic"), "h": m(1, -.4, "linear")},
         m(2, -.4, "cubic") < m(2, -.4, "linear") and m(.4, .05, "cubic") < m(.4, .05, "linear") and m(1, -.4, "cubic") > m(1, -.4, "linear")),
        ("Medians hide the tails: with white noise of 0.4 degrees the 95th percentile is lower for the cubic than for linear at 0.4 s ({a:.1f} against {b:.1f}) and at 1 s ({c:.1f} against {e:.1f}).",
         {"a": d["q95"](.4, .4, "cubic"), "b": d["q95"](.4, .4, "linear"), "c": d["q95"](1, .4, "cubic"), "e": d["q95"](1, .4, "linear")},
         d["q95"](.4, .4, "cubic") < d["q95"](.4, .4, "linear") and d["q95"](1, .4, "cubic") < d["q95"](1, .4, "linear")),
        ("Without noise the higher-order methods do win on short gaps (0.4 s: cubic {a:.2f}, spline {b:.2f}, linear {c:.2f}); the spline is not within 20% of the cubic there, against the prediction.",
         {"a": m(.4, 0, "cubic"), "b": m(.4, 0, sp), "c": m(.4, 0, "linear")}, max(m(.4, 0, "cubic"), m(.4, 0, sp)) < m(.4, 0, "linear") / 2 and abs(m(.4, 0, sp) / m(.4, 0, "cubic") - 1) > 0.2),
        ("Beyond 1 s every method errs by degrees (2 s: best {a:.1f}, without noise), because the transitions inside the gap leave no trace in the samples.",
         {"a": min(m(2, 0, x) for x in STYLE)}, min(m(2, 0, x) for x in STYLE) > 2),
        ("The two spline ends give negligible differences here (median errors {a:.2f} and {b:.2f} at 1 s): the gap is far from the ends of the 2 s context.",
         {"a": m(1, .4, sp), "b": m(1, .4, "not-a-knot spline")}, abs(m(1, .4, sp) - m(1, .4, "not-a-knot spline")) < 0.01),
        ("Without noise the divided-difference estimate is within a factor 10 of the actual error in {a:.0%} of short gaps (median ratio {b:.2f}), as predicted. The prediction that it is useless with noise was not tested.",
         {"a": float(np.mean((d["est"] > .1) & (d["est"] < 10))), "b": float(np.median(d["est"]))}, np.mean((d["est"] > .1) & (d["est"] < 10)) > 0.9)]
