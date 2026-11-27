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
KINK_NS = (80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960)
PREDICTION = ("Trapezoid order 2 and Simpson 4 on uniform steps, Simpson order 3 on irregular ones. Romberg on the spline stalls near order 4, and adaptive Simpson "
              "reaches 1e-8 with fewer evaluations. On noisy samples all rules agree within 1% of D while noise changes D by more. Gaps that depend on behavior, "
              "if ignored, make D over 20% too small; linear filling removes at most half of that bias.")


def truth_rate(truth, a, b):
    f = lambda s: index.away(truth(s))
    pts = np.linspace(a, b, 61)
    return sum(quad(f, x, y, epsabs=1e-13, epsrel=1e-13, limit=200)[0] for x, y in zip(pts, pts[1:])) / (b - a)


GAP_LAWS = {"behavior": "more likely with the head turned", "independent": "independent of the yaw", "near zero": "more likely with the head near zero"}


def behavior_gaps(rng, theta, p_on=0.15, p_off=0.08, law="behavior"):
    """Frames go missing in runs: a two-state chain. Its switch-on chance rises with |yaw| ("behavior", the main case), is constant
    ("independent") or falls with |yaw| ("near zero"); the last two are a sensitivity check, with constants chosen for a similar share of missing frames."""
    lost, out = False, np.zeros(len(theta), bool)
    for k, a in enumerate(np.abs(theta)):
        on = p_on * {"behavior": index.away(a, 22, 3), "independent": 0.095, "near zero": 0.17 * (1 - index.away(a, 12, 3))}[law]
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
    for law in ("independent", "near zero"):  # drawn after the main case, which keeps its numbers
        lost = behavior_gaps(rng, truth(r.t), law=law)
        for g in ("ignore", "linear", "away"):
            out.append((f"{law} gaps", 0.4, trial, g, index.rate(r.t, np.where(lost, np.nan, x), "trapezoid", g) - ref, ref))
        out.append((f"{law} missing share", 0.4, trial, "lost", float(lost.mean()), ref))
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
                abs(q.simpson(np.linspace(2.3, 7.9, n + 1), f(np.linspace(2.3, 7.9, n + 1))) - ref_s)) for n in KINK_NS}
    kink_slope = [float(-np.polyfit(np.log(KINK_NS), np.log([kink[n][i] for n in KINK_NS]), 1)[0]) for i in (0, 1)]
    crossings = int(np.sum(np.diff(np.sign(truth(np.linspace(2.3, 7.9, 100001)))) != 0))
    em = float(np.median([(7.9 - 2.3) ** 2 / 12 / n**2 * abs(fp(7.9) - fp(2.3)) / err(G, "uniform", n, "trapezoid") for n in Ns]))
    flat = (abs(fp(0.0)), abs(fp(10.0)), abs(fp(2.3)), abs(fp(7.9)))
    em80 = (10.0 / 80) ** 2 / 12 * abs(fp(10.0) - fp(0.0))  # the h^2 endpoint term of Euler-Maclaurin at 80 intervals on 0 to 10 s

    # Romberg against adaptive Simpson on the spline through noisy samples.
    r = signal.record(rng, truth, 10, 0.4, 0)
    S = index.spline_function(r.t, r.x)
    g = lambda s: index.away(S(s))
    ref_spline = q.adaptive_simpson(g, r.t[0], r.t[-1], 1e-13, breaks=r.t)[0]
    _, diag, _ = q.romberg(g, r.t[0], r.t[-1], 16)
    rom = [(2**k + 1, abs(v - ref_spline)) for k, v in enumerate(diag)]
    ada = [(q.adaptive_simpson(g, r.t[0], r.t[-1], tol, breaks=r.t)[1], abs(q.adaptive_simpson(g, r.t[0], r.t[-1], tol, breaks=r.t)[0] - ref_spline)) for tol in (1e-4, 1e-6, 1e-8, 1e-10)]
    rom_slope = [float(np.log2(rom[k][1] / rom[k + 1][1])) for k in range(6, 12) if rom[k + 1][1] > 0]
    evals_to = lambda pairs, e: min((n for n, x in pairs if x <= e), default=np.inf)

    with Pool() as pool:
        rows = _flat(pool.map(data_job, range(TRIALS), chunksize=10))
    _csv(out / "trials.csv", ["case", "sigma", "trial", "method", "error", "true_rate"], rows)
    E = lambda case, s, m, fn=np.median: float(fn([x[4] for x in rows if x[0] == case and x[1] == s and x[3] == m]))
    spread = float(np.median([np.ptp([x[4] for x in rows if x[0] == "no gaps" and x[1] == s and x[2] == t]) for s in (0.4,) for t in range(TRIALS)]))
    mean_rate = float(np.mean([x[5] for x in rows if x[3] == "trapezoid" and x[1] == 0.0]))
    spreads = {s: np.array([np.ptp([x[4] for x in rows if x[0] == "no gaps" and x[1] == s and x[2] == t]) for t in range(TRIALS)]) for s in (0.0, 0.4, 1.0)}
    by = lambda s, m: {x[2]: x[4] for x in rows if x[0] == "no gaps" and x[1] == s and x[3] == m}
    noise_abs = float(np.median(np.abs([by(0.4, "trapezoid")[t] - by(0.0, "trapezoid")[t] for t in range(TRIALS)])))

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
            report.table("Tails: the worst trials", ["Noise", *(f"Largest |error|, {m}" for m in RULES), "Largest spread among rules", "Trials with spread over 0.1 points"],
                         [[f"{s:g}°", *(f"{100 * E('no gaps', s, m, lambda v: np.max(np.abs(v))):.3f}" for m in RULES), f"{100 * spreads[s].max():.3f}", str(int((spreads[s] > 0.001).sum()))] for s in (0.0, 0.4, 1.0)],
                         f"Percentage points over {TRIALS} trials. Before the review, adaptive Simpson started from the two ends of a run and missed whole peaks (one trial off by 19 points); it now starts at every knot."),
            report.table("Gaps that depend on behavior", ["Policy", "Median error of D/T", "5% to 95%"],
                         [[g, pct(E("behavior gaps", 0.4, g)), f"{100 * E('behavior gaps', 0.4, g, lambda v: np.quantile(v, .05)):+.1f} to {100 * E('behavior gaps', 0.4, g, lambda v: np.quantile(v, .95)):+.1f}"] for g in ("ignore", "linear", "away")],
                         f"Trapezoid, noise 0.4°. Frames missing: {100 * E('missing share', 0.4, 'lost'):.0f}% in the median trial, mostly while the head is turned."),
            report.table("Sensitivity: other laws for the gaps", ["Gaps", "Frames missing, median", "Ignore", "Linear", "Away"],
                         [[GAP_LAWS[k], f"{100 * E('missing share' if k == 'behavior' else f'{k} missing share', 0.4, 'lost'):.0f}%",
                           *(pct(E(f"{k} gaps", 0.4, g)) for g in ("ignore", "linear", "away"))] for k in GAP_LAWS],
                         "Median signed error of D/T, trapezoid, noise 0.4°. The sign and size of the error of each policy follow from the law of the gaps, not from their amount.")]
    for tb in tabs:
        print("\n##", tb["title"], tb["note"])
        for x in tb["rows"]:
            print("  ".join(map(str, x)))
    d = dict(kink_slope=kink_slope, em80=em80, spreads=spreads, noise_abs=noise_abs, err=err, kink=kink, em=em, flat=flat, G=G, slope=slope, rom_slope=rom_slope, rom=rom, ada=ada, evals_to=evals_to, E=E, spread=spread, mean_rate=mean_rate)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="On these synthetic signals, with adaptive Simpson started at the knots, every rule on the samples agrees well within the effect of the gaps; the trapezoid is the simplest. An adaptive rule needs a start that sees every piece: its local test is not a global guarantee. Effort belongs to the gaps: short ones filled linearly were the best policy here, but which policy is right depends on why frames go missing, which these tests assume rather than measure.",
                figures=[report.figure(out, "quadrature", "Order and cost", "Left: rules on samples of a smooth function. Right: rules on the spline through noisy samples.", draw)])


def claims(d):
    sl, E, G, F = d["slope"], d["E"], d["G"], "0 to 10 s, flat ends"
    rel = lambda g: -E("behavior gaps", 0.4, g) / d["mean_rate"]
    k = d["kink"]
    ratio80 = d["err"](F, "uniform", 80, "trapezoid") / d["err"](F, "uniform", 160, "trapezoid")
    return [
        ("On 2.3 to 7.9 s the trapezoid has order {a:.2f} and Simpson {b:.2f} with uniform steps, as predicted; the h^2 term of Euler-Maclaurin, (b-a)^2/(12 n^2) |f'(b) - f'(a)|, predicts the trapezoid error within {c:.1%}.",
         {"a": sl(G, "uniform", "trapezoid"), "b": sl(G, "uniform", "simpson"), "c": abs(d["em"] - 1)},
         abs(sl(G, "uniform", "trapezoid") - 2) < 0.15 and abs(sl(G, "uniform", "simpson") - 4) < 0.3 and abs(d["em"] - 1) < 0.1),
        ("With the plain |yaw| Simpson loses its order: from 80 to 40960 intervals its error falls with a fitted slope of {a:.1f} against {b:.1f} for sqrt(yaw² + 1), irregularly (it barely moves from 1280 to 2560 intervals, {c:.1e} to {e:.1e}, then drops 200 times), because the corner where the yaw crosses zero falls at a different place in each grid. It still converges ({f:.0e} at 40960). Rounding |yaw| by 1 degree is a choice of model that restores a smooth integrand.",
         {"a": d["kink_slope"][0], "b": d["kink_slope"][1], "c": k[1280][0], "e": k[2560][0], "f": k[40960][0]},
         d["kink_slope"][0] < 0.7 * d["kink_slope"][1] and k[40960][0] < 1e-2 * k[1280][0] and k[2560][0] > 0.5 * k[1280][0]),
        ("On 0 to 10 s, where g is flat at both ends (|g'| about {f:.3f}), the trapezoid error falls {e:.0f} times from 80 to 160 intervals (apparent order {o:.1f}) and reaches order 2 only at the finest grids ({a:.2f}). At 80 intervals the h^2 endpoint term of Euler-Maclaurin is {t:.1e}, far below the actual error {x:.1e}: the coarse grids do not yet resolve the narrow turns of the head, and no single term of the expansion explains them.",
         {"f": max(d["flat"][:2]), "e": ratio80, "o": np.log2(ratio80), "a": sl(F, "uniform", "trapezoid"), "t": d["em80"], "x": d["err"](F, "uniform", 80, "trapezoid")},
         max(d["flat"][:2]) < 0.01 and ratio80 > 8 and abs(sl(F, "uniform", "trapezoid") - 2) < 0.2 and d["err"](F, "uniform", 80, "trapezoid") > 10 * d["em80"]),
        ("With random irregular steps Simpson has a fitted order of {a:.2f} on 2.3 to 7.9 s (predicted 3) and the trapezoid {b:.2f}; each grid is drawn anew, so these slopes are noisy.",
         {"a": sl(G, "irregular", "simpson"), "b": sl(G, "irregular", "trapezoid")}, 2.7 < sl(G, "irregular", "simpson") < 3.7 and 1.8 < sl(G, "irregular", "trapezoid") < 2.8),
        ("Romberg on the spline gains order {r} per level from level 8 to 12, falling, not the growing order of a smooth integrand: the spline is only C2 at its knots. Adaptive Simpson started at every knot needs fewer evaluations, as predicted, but only slightly: {a:.0f} against {b:.0f} for 1e-8, {c:.0f} against {e:.0f} for 1e-10.",
         {"r": ", ".join(f"{v:.1f}" for v in d["rom_slope"][2:]), "a": d["evals_to"](d["ada"], 1e-8), "b": d["evals_to"](d["rom"], 1e-8), "c": d["evals_to"](d["ada"], 1e-10), "e": d["evals_to"](d["rom"], 1e-10)},
         max(d["rom_slope"][2:]) < 6 and d["evals_to"](d["ada"], 1e-8) < d["evals_to"](d["rom"], 1e-8) and d["evals_to"](d["ada"], 1e-10) < d["evals_to"](d["rom"], 1e-10)),
        ("On samples the four rules agree closely: the spread among them in one trial is {a:.3f} percentage points of D/T in the median and {m:.2f} at worst over {n} trials at 0.4 degrees ({m1:.2f} at 1 degree). Noise of 0.4 degrees moves D/T by {b:.3f} points in the median (absolute change), also small: the prediction that noise matters more than 1% of D was wrong at this noise level.",
         {"a": 100 * d["spread"], "m": 100 * d["spreads"][0.4].max(), "n": len(d["spreads"][0.4]), "m1": 100 * d["spreads"][1.0].max(), "b": 100 * d["noise_abs"]},
         d["spread"] < 0.001 and d["spreads"][1.0].max() < 0.005 and d["noise_abs"] < 0.002),
        ("Gaps that depend on behavior matter far more: ignoring them makes D/T {a:.1f} points too small in the median trial ({r:.0%} of its average), as predicted. Linear filling brings the median signed error to {b:+.1f} points, much better than the predicted half. Counting them as looking away overshoots by {e:+.1f}.",
         {"a": -100 * E("behavior gaps", 0.4, "ignore"), "r": rel("ignore"), "b": 100 * E("behavior gaps", 0.4, "linear"), "e": 100 * E("behavior gaps", 0.4, "away")},
         rel("ignore") > 0.2 and abs(E("behavior gaps", 0.4, "linear")) < 0.5 * abs(E("behavior gaps", 0.4, "ignore")) and E("behavior gaps", 0.4, "away") > 0),
        ("That result belongs to the assumed law of the gaps. With a similar share of missing frames but gaps independent of the yaw, ignoring them is almost unbiased ({i:+.2f} points); with gaps more likely near zero yaw it overshoots ({z:+.2f}). Linear filling stays within {l:.2f} points in all three laws.",
         {"i": 100 * E("independent gaps", 0.4, "ignore"), "z": 100 * E("near zero gaps", 0.4, "ignore"), "l": 100 * max(abs(E(c, 0.4, "linear")) for c in ("behavior gaps", "independent gaps", "near zero gaps"))},
         abs(E("independent gaps", 0.4, "ignore")) < 0.01 and E("near zero gaps", 0.4, "ignore") > 0 and max(abs(E(c, 0.4, "linear")) for c in ("behavior gaps", "independent gaps", "near zero gaps")) < 0.015)]
