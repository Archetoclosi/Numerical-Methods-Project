"""B5: the distraction index as an integral."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from ..methods import index, quadrature as q
from ..problems import signal
from . import report
from .a4 import _csv, _flat

SEED, TRIALS = 20261205, 200
RULES = ("trapezoid", "simpson", "romberg", "adaptive")
PREDICTION = ("Trapezoid order 2 and Simpson 4 on uniform steps, Simpson order 3 on irregular ones. Romberg on the spline stalls near order 4, and adaptive Simpson "
              "reaches 1e-8 with fewer evaluations. On noisy samples all rules agree within 1% of D while noise changes D by more. Gaps that depend on behavior, "
              "if ignored, make D over 20% too small; linear filling removes at most half of that bias.")


def truth_rate(truth, a, b):
    f = lambda s: index.away(truth(s))
    pts = np.linspace(a, b, 61)
    return sum(quad(f, x, y, epsabs=1e-13, epsrel=1e-13, limit=200)[0] for x, y in zip(pts, pts[1:])) / (b - a)


def behavior_gaps(rng, theta, p_on=0.15, p_off=0.08):
    """Frames go missing in runs, mostly while the head is turned: a two-state chain whose switch-on chance rises with |yaw|."""
    lost, out = False, np.zeros(len(theta), bool)
    for k, a in enumerate(np.abs(theta)):
        on = p_on * index.away(a, 22, 3)
        lost = (rng.uniform() > p_off) if lost else (rng.uniform() < on)
        out[k] = lost
    out[[0, -1]] = False
    return out


def data_job(trial):
    rng = np.random.default_rng([SEED, trial])
    truth = signal.make_truth(rng, 30, spread=35)
    r = signal.record(rng, truth, 30, 0.0, 0)
    ref = truth_rate(truth, r.t[0], r.t[-1])
    out = []
    for sigma in (0.0, 0.4, 1.0):
        x = truth(r.t) + sigma * rng.standard_normal(len(r.t))
        for rule in RULES:
            out.append(("no gaps", sigma, trial, rule, index.rate(r.t, x, rule) - ref, ref))
    lost = behavior_gaps(rng, truth(r.t))
    x = truth(r.t) + 0.4 * rng.standard_normal(len(r.t))
    for g in ("ignore", "linear", "away"):
        out.append(("behavior gaps", 0.4, trial, g, index.rate(r.t, np.where(lost, np.nan, x), "trapezoid", g) - ref, ref))
    out.append(("missing share", 0.4, trial, "lost", float(lost.mean()), ref))
    return out


def run(out=Path("results/B5")):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    truth = signal.make_truth(rng, 10, spread=35)
    f = lambda s: index.away(truth(s))
    ref10 = truth_rate(truth, 0, 10) * 10

    # Order on a smooth function: uniform and random irregular steps, on two intervals.
    fp = lambda s: (f(s + 1e-6) - f(s - 1e-6)) / 2e-6
    order_rows, Ns = [], (80, 160, 320, 640, 1280, 2560)
    intervals = {"0 to 10 s, flat ends": (0.0, 10.0), "2.3 to 7.9 s": (2.3, 7.9)}
    refs = {k: sum(quad(f, x, y, epsabs=1e-15, epsrel=1e-15, limit=400)[0] for x, y in zip(np.linspace(a, b, 61), np.linspace(a, b, 61)[1:])) for k, (a, b) in intervals.items()}
    for name, (a, b) in intervals.items():
        for kind in ("uniform", "irregular"):
            for n in Ns:
                if kind == "uniform":
                    t = np.linspace(a, b, n + 1)
                else:
                    h = np.random.default_rng(n).uniform(0.5, 1.5, n)
                    t = a + (b - a) * np.r_[0, np.cumsum(h)] / h.sum()
                for rule in ("trapezoid", "simpson"):
                    order_rows.append((name, kind, n, rule, abs(getattr(q, rule)(t, f(t)) - refs[name])))
    err = lambda name, kind, n, rule: next(r[4] for r in order_rows if r[:4] == (name, kind, n, rule))
    # Order from the last halving (the first ones are still before the asymptotic regime); for random grids, a fit over all.
    slope = lambda name, kind, rule: (float(np.log2(err(name, kind, Ns[-2], rule) / err(name, kind, Ns[-1], rule))) if kind == "uniform"
                                      else float(-np.polyfit(np.log(Ns), np.log([err(name, kind, n, rule) for n in Ns]), 1)[0]))
    G = "2.3 to 7.9 s"
    corner = lambda s: index.away(truth(s), rounding=0.0)
    pts = np.linspace(2.3, 7.9, 57)
    ref_c = sum(quad(corner, a, b, epsabs=1e-15, epsrel=1e-15, limit=400)[0] for a, b in zip(pts, pts[1:]))
    ref_s = sum(quad(f, a, b, epsabs=1e-15, epsrel=1e-15, limit=400)[0] for a, b in zip(pts, pts[1:]))
    kink = {n: (abs(q.simpson(np.linspace(2.3, 7.9, n + 1), corner(np.linspace(2.3, 7.9, n + 1))) - ref_c),
                abs(q.simpson(np.linspace(2.3, 7.9, n + 1), f(np.linspace(2.3, 7.9, n + 1))) - ref_s)) for n in (80, 160, 320, 640, 1280, 2560)}
    crossings = int(np.sum(np.diff(np.sign(truth(np.linspace(2.3, 7.9, 100001)))) != 0))
    em = float(np.median([(7.9 - 2.3) ** 2 / 12 / n**2 * abs(fp(7.9) - fp(2.3)) / err(G, "uniform", n, "trapezoid") for n in Ns]))
    flat = (abs(fp(0.0)), abs(fp(10.0)), abs(fp(2.3)), abs(fp(7.9)))

    # Romberg against adaptive Simpson on the spline through noisy samples.
    r = signal.record(rng, truth, 10, 0.4, 0)
    S = index.spline_function(r.t, r.x)
    g = lambda s: index.away(S(s))
    ref_spline = q.adaptive_simpson(g, r.t[0], r.t[-1], 1e-13)[0]
    _, diag, _ = q.romberg(g, r.t[0], r.t[-1], 16)
    rom = [(2**k + 1, abs(v - ref_spline)) for k, v in enumerate(diag)]
    ada = [(q.adaptive_simpson(g, r.t[0], r.t[-1], tol)[1], abs(q.adaptive_simpson(g, r.t[0], r.t[-1], tol)[0] - ref_spline)) for tol in (1e-4, 1e-6, 1e-8, 1e-10)]
    rom_slope = [float(np.log2(rom[k][1] / rom[k + 1][1])) for k in range(6, 12) if rom[k + 1][1] > 0]
    evals_to = lambda pairs, e: min((n for n, x in pairs if x <= e), default=np.inf)

    with Pool() as pool:
        rows = _flat(pool.map(data_job, range(TRIALS), chunksize=10))
    _csv(out / "trials.csv", ["case", "sigma", "trial", "method", "error", "true_rate"], rows)
    E = lambda case, s, m, fn=np.median: float(fn([x[4] for x in rows if x[0] == case and x[1] == s and x[3] == m]))
    spread = float(np.median([np.ptp([x[4] for x in rows if x[0] == "no gaps" and x[1] == s and x[2] == t]) for s in (0.4,) for t in range(TRIALS)]))
    mean_rate = float(np.mean([x[5] for x in rows if x[3] == "trapezoid" and x[1] == 0.0]))

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for kind, dash in (("uniform", "-"), ("irregular", "--")):
            for rule, color in (("trapezoid", "#3987e5"), ("simpson", "#d95926")):
                axs[0].loglog(Ns, [err(G, kind, n, rule) for n in Ns], color=color, ls=dash, lw=2, label=f"{rule}, {kind}")
        axs[0].set(xlabel="intervals over 5.6 s", ylabel="error of the integral (s)")
        axs[0].legend(frameon=False, fontsize=8)
        axs[1].loglog(*zip(*[(n, max(e, 1e-17)) for n, e in rom]), color="#199e70", lw=2, marker="o", ms=3, label="Romberg on the spline")
        axs[1].loglog(*zip(*[(n, max(e, 1e-17)) for n, e in ada]), color="#c98500", lw=2, ls="-.", marker="s", ms=3, label="adaptive Simpson")
        axs[1].set(xlabel="evaluations", ylabel="error against the spline integral (s)")
        axs[1].legend(frameon=False, fontsize=8)
        return fig

    pct = lambda v: f"{100 * v:+.2f} points"
    tabs = [report.table("Observed order on a smooth function", ["Interval", "Steps", "Trapezoid", "Simpson"],
                         [[nm, k, f"{slope(nm, k, 'trapezoid'):.2f}", f"{slope(nm, k, 'simpson'):.2f}"] for nm in intervals for k in ("uniform", "irregular")],
                         f"Uniform steps: order from the last halving, 1280 to 2560 intervals; irregular: fitted slope over 80 to 2560. Irregular steps vary at random by up to 50%. |g'| at 0 and 10 s: {flat[0]:.4f} and {flat[1]:.4f}; at 2.3 and 7.9 s: {flat[2]:.3f} and {flat[3]:.3f}."),
            report.table("A corner in the integrand: Simpson with |yaw| against sqrt(yaw² + 1)", ["Intervals", "With |yaw|", "With the rounded |yaw|"],
                         [[n, f"{a:.1e}", f"{b:.1e}"] for n, (a, b) in kink.items()], f"Error of the integral over 2.3 to 7.9 s, where the yaw crosses zero {crossings} time(s). The index uses the rounded form."),
            report.table("Romberg against adaptive Simpson, on the spline", ["Method", "Evaluations to 1e-6", "Evaluations to 1e-8", "Evaluations to 1e-10"],
                         [["Romberg", *(str(evals_to(rom, e)) for e in (1e-6, 1e-8, 1e-10))], ["Adaptive Simpson", *(str(evals_to(ada, e)) for e in (1e-6, 1e-8, 1e-10))]],
                         f"Observed Romberg order between successive levels 6 to 12: {', '.join(f'{v:.1f}' for v in rom_slope)}."),
            report.table("Error of D/T on samples, no gaps", ["Noise", *RULES], [[f"{s:g}°", *(pct(E("no gaps", s, m)) for m in RULES)] for s in (0.0, 0.4, 1.0)],
                         f"Median signed error in percentage points; true D/T averages {100 * mean_rate:.1f}%. Median spread among the four rules in one trial, 0.4°: {100 * spread:.3f} points."),
            report.table("Gaps that depend on behavior", ["Policy", "Median error of D/T", "5% to 95%"],
                         [[g, pct(E("behavior gaps", 0.4, g)), f"{100 * E('behavior gaps', 0.4, g, lambda v: np.quantile(v, .05)):+.1f} to {100 * E('behavior gaps', 0.4, g, lambda v: np.quantile(v, .95)):+.1f}"] for g in ("ignore", "linear", "away")],
                         f"Trapezoid, noise 0.4°. Frames missing: {100 * E('missing share', 0.4, 'lost'):.0f}% in the median trial, mostly while the head is turned.")]
    for tb in tabs:
        print("\n##", tb["title"], tb["note"])
        for x in tb["rows"]:
            print("  ".join(map(str, x)))
    d = dict(err=err, kink=kink, em=em, flat=flat, G=G, slope=slope, rom_slope=rom_slope, rom=rom, ada=ada, evals_to=evals_to, E=E, spread=spread, mean_rate=mean_rate)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="Any rule on the samples is accurate enough for the index; the trapezoid is the simplest. Effort belongs to the gaps: fill short ones linearly and model the long ones, which in these synthetic signals hide the head turned away.",
                figures=[report.figure(out, "quadrature", "Order and cost", "Left: rules on samples of a smooth function. Right: rules on the spline through noisy samples.", draw)])


def claims(d):
    sl, E, G, F = d["slope"], d["E"], d["G"], "0 to 10 s, flat ends"
    rel = lambda g: -E("behavior gaps", 0.4, g) / d["mean_rate"]
    return [
        ("On 2.3 to 7.9 s the trapezoid has order {a:.2f} and Simpson {b:.2f} with uniform steps, as predicted; the h^2 term of Euler-Maclaurin, (b-a)^2/(12 n^2) |f'(b) - f'(a)|, predicts the trapezoid error within {c:.1%}.",
         {"a": sl(G, "uniform", "trapezoid"), "b": sl(G, "uniform", "simpson"), "c": abs(d["em"] - 1)},
         abs(sl(G, "uniform", "trapezoid") - 2) < 0.15 and abs(sl(G, "uniform", "simpson") - 4) < 0.3 and abs(d["em"] - 1) < 0.1),
        ("With the plain |yaw| Simpson stalls near {a:.0e} however many intervals are used, because |yaw| has a corner where the yaw crosses zero; with sqrt(yaw² + 1) it goes on to {b:.0e}. This is why the index rounds |yaw| by 1 degree.",
         {"a": d["kink"][2560][0], "b": d["kink"][2560][1]}, d["kink"][2560][0] > 0.5 * d["kink"][1280][0] and d["kink"][2560][1] < 1e-11),
        ("On 0 to 10 s, where g is flat at both ends (|g'| about {f:.3f}), the trapezoid error falls {e:.0f} times from 80 to 160 intervals, as if of order 4, and reaches order 2 only at the finest grids ({a:.2f}): the h^2 term is tiny there and the h^4 term dominates first.",
         {"f": max(d["flat"][:2]), "e": d["err"](F, "uniform", 80, "trapezoid") / d["err"](F, "uniform", 160, "trapezoid"), "a": sl(F, "uniform", "trapezoid")},
         max(d["flat"][:2]) < 0.01 and d["err"](F, "uniform", 80, "trapezoid") / d["err"](F, "uniform", 160, "trapezoid") > 8 and abs(sl(F, "uniform", "trapezoid") - 2) < 0.2),
        ("With random irregular steps Simpson has a fitted order of {a:.2f} on 2.3 to 7.9 s (predicted 3) and the trapezoid {b:.2f}; each grid is drawn anew, so these slopes are noisy.",
         {"a": sl(G, "irregular", "simpson"), "b": sl(G, "irregular", "trapezoid")}, 2.7 < sl(G, "irregular", "simpson") < 3.7 and 1.8 < sl(G, "irregular", "trapezoid") < 2.8),
        ("Romberg on the spline gains order about 4 to 5 per level once the steps are small (levels 8 to 12: {r}), not more: the spline is only C2 at its knots. Adaptive Simpson needs fewer evaluations, as predicted, but only slightly: {a:.0f} against {b:.0f} for 1e-8, {c:.0f} against {e:.0f} for 1e-10.",
         {"r": ", ".join(f"{v:.1f}" for v in d["rom_slope"][2:]), "a": d["evals_to"](d["ada"], 1e-8), "b": d["evals_to"](d["rom"], 1e-8), "c": d["evals_to"](d["ada"], 1e-10), "e": d["evals_to"](d["rom"], 1e-10)},
         max(d["rom_slope"][2:]) < 6 and d["evals_to"](d["ada"], 1e-8) < d["evals_to"](d["rom"], 1e-8) and d["evals_to"](d["ada"], 1e-10) < d["evals_to"](d["rom"], 1e-10)),
        ("On samples all four rules agree: the median spread among them in one trial is {a:.3f} percentage points of D/T. Noise of 0.4 degrees moves D/T by about {b:+.3f} points in the median, also tiny: the prediction that noise matters more than 1% of D was wrong at this noise level.",
         {"a": 100 * d["spread"], "b": 100 * E("no gaps", 0.4, "trapezoid")}, d["spread"] < 0.001 and abs(E("no gaps", 0.4, "trapezoid")) < 0.002),
        ("Gaps that depend on behavior matter far more: ignoring them makes D/T {a:.1f} points too small ({r:.0%} of its average), as predicted. Linear filling leaves {b:+.1f} points, removing {c:.0%} of the bias, much more than the predicted half. Counting them as looking away overshoots by {e:+.1f}.",
         {"a": -100 * E("behavior gaps", 0.4, "ignore"), "r": rel("ignore"), "b": 100 * E("behavior gaps", 0.4, "linear"), "c": 1 - E("behavior gaps", 0.4, "linear") / E("behavior gaps", 0.4, "ignore"),
          "e": 100 * E("behavior gaps", 0.4, "away")},
         rel("ignore") > 0.2 and abs(E("behavior gaps", 0.4, "linear")) < 0.5 * abs(E("behavior gaps", 0.4, "ignore")) and E("behavior gaps", 0.4, "away") > 0)]
