"""A4, main comparison: GN, LM, gradient descent, CG-FR, CG-PR, ADAM."""
import csv
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..methods import solvers
from ..problems import camera, face_model, synthetic
from ..problems.metrics import rotation_error_deg
from . import report

SEED, TRIALS = 20261128, 100
ANGLES, SIGMAS = (5, 15, 30, 45, 60, 90, 120, 150), (0.0, 1.0)
OK_DEG = 1e-3
STYLE = {"gn": ("Gauss-Newton", "#3987e5", "-"), "lm": ("Levenberg-Marquardt", "#d95926", "--"),
         "gd": ("Gradient descent", "#199e70", ":"), "fr": ("CG Fletcher-Reeves", "#c98500", "-."),
         "pr": ("CG Polak-Ribiere", "#d55181", (0, (4, 2))), "adam": ("ADAM", "#9085e9", (0, (8, 3)))}
CRITERIA = {"gradient": 1e-6, "step": 1e-6, "relative F": 1e-6}
MODEL, K = face_model.load(), camera.default_intrinsics()
PREDICTION = (
    "With zero residual GN and LM have order about 2 and the others are linear; with noise GN becomes linear with a small ratio. "
    "Gradient descent needs a few hundred iterations with scaled variables and fails within 1000 without. CG takes a few tens, PR+ "
    "no more than FR. ADAM does not reach 1e-8 px. LM has a basin at least as large as GN beyond 45 degrees; nobody is reliable "
    "beyond 90. Stopping on the relative change of F is worst for gradient descent. GN and LM use at least 10 times fewer evaluations.")


def _minimizer(p):
    return solvers.solve("lm", p.X, p.u, K, p.theta, tol=1e-9)


def reached(theta, ref):
    """The run ended at the minimizer."""
    return rotation_error_deg(theta[:3], ref[:3]) < OK_DEG


def relative_changes(F, step):
    """|F_k - F_(k-1)| / F_(k-1); infinite at the start and where the step was rejected."""
    F, step = np.asarray(F, float), np.asarray(step, float)
    rel = np.r_[np.inf, np.abs(np.diff(F)) / F[:-1]]
    rel[step == 0] = np.inf
    return rel


def basin_job(job):
    sigma, angle, trial = job
    rng = np.random.default_rng([SEED, trial])  # same pose and axis at every angle and noise
    p = synthetic.generate(MODEL, K, rng, sigma=sigma)
    t0 = solvers.perturb(p.theta, rng, angle)
    ref = _minimizer(p)
    out = []
    for name in STYLE:
        r = solvers.solve(name, p.X, p.u, K, t0)
        ok = reached(r.theta, ref.theta)
        out.append((sigma, angle, trial, name, r.status, int(ok), r.iterations, r.n_f, r.n_j))
    return out


def order_job(job):
    kind, trial = job
    rng = np.random.default_rng([SEED + 1, trial])
    kw = {"zero": {}, "noise 1 px": {"sigma": 1.0}, "noise 4 px": {"sigma": 4.0},
          "20% outliers": {"sigma": 1.0, "outlier_fraction": 0.2}}[kind]
    p = synthetic.generate(MODEL, K, rng, **kw)
    t0 = solvers.perturb(p.theta, rng, 15)
    ref = solvers.solve("lm", p.X, p.u, K, p.theta, tol=1e-11)
    out = []
    for name in STYLE:
        r = solvers.solve(name, p.X, p.u, K, t0, tol=1e-11)
        e = np.array([rotation_error_deg(t[:3], ref.theta[:3]) for t in r.history["theta"]])
        e = e[:np.argmax(e < 1e-11)] if (e < 1e-11).any() else e
        if len(e) < 3 or e[-1] > 0.1:
            continue
        # Order from the best-resolved final triple, ratio as geometric mean over the last 5 steps.
        l = np.log(e)
        den = l[1:-1] - l[:-2]
        q = [(l[i + 2] - l[i + 1]) / den[i] for i in range(len(e) - 2) if den[i] < 0 and e[i + 1] < 1]
        tail = e[-6:]
        out.append((kind, trial, name, q[-1] if q else np.nan, (tail[-1] / tail[0]) ** (1 / (len(tail) - 1))))
    return out


def shrink_job(job):
    shrink, trial = job
    rng = np.random.default_rng([SEED + 5, trial])
    p = synthetic.generate(MODEL, K, rng)
    r = solvers.solve("lm", p.X, p.u, K, solvers.perturb(p.theta, rng, 15), tol=1e-11, shrink=shrink)
    e = np.array([rotation_error_deg(t[:3], p.theta[:3]) for t in r.history["theta"]])
    l = np.log(e[e > 1e-11])
    return shrink, (l[-1] - l[-2]) / (l[-2] - l[-3]) if len(l) >= 3 else np.nan


def first_hit(series, tol):
    """Index of the first value within the tolerance, or -1."""
    hit = np.asarray(series) <= tol
    return int(np.argmax(hit)) if hit.any() else -1


def translation_job(job):
    angle, trans, trial = job
    rng = np.random.default_rng([SEED + 6, trial])
    p = synthetic.generate(MODEL, K, rng, sigma=1.0)
    t0, ref = solvers.perturb(p.theta, rng, angle, trans), _minimizer(p)
    out = []
    for name in ("gn", "lm", "pr"):
        r = solvers.solve(name, p.X, p.u, K, t0)
        out.append((angle, trans, trial, name, int(reached(r.theta, ref.theta)), r.iterations))
    return out


def restart_job(job):
    angle, trial = job
    rng = np.random.default_rng([SEED + 7, trial])
    p = synthetic.generate(MODEL, K, rng, sigma=1.0)
    t0, ref = solvers.perturb(p.theta, rng, angle), _minimizer(p)
    out = []
    for name in ("fr", "pr"):
        for restart in (None, solvers.RESTART):
            r = solvers.solve(name, p.X, p.u, K, t0, restart=restart)
            out.append((angle, name, restart, int(reached(r.theta, ref.theta)), r.iterations))
    for c2 in (0.1, 0.4, 0.9):
        for name in ("gd", "fr", "pr"):
            r = solvers.solve(name, p.X, p.u, K, t0, c2=c2)
            out.append((angle, name, f"c2={c2}", int(reached(r.theta, ref.theta)), r.n_f + r.n_j))
    return out


def criteria_job(trial):
    rng = np.random.default_rng([SEED + 2, trial])
    p = synthetic.generate(MODEL, K, rng, sigma=1.0)
    t0 = solvers.perturb(p.theta, rng, 15)
    ref, out = _minimizer(p), []
    for name in STYLE:
        h = solvers.solve(name, p.X, p.u, K, t0, tol=0.0, max_iter=1000 if name != "gn" and name != "lm" else 30).history
        F = np.array(h["F"])
        rel = relative_changes(F, h["step"])
        step = np.array(h["step"])
        step[0] = np.inf
        step[step == 0] = np.inf  # rejected LM trials are not small steps
        for crit, series in (("gradient", np.array(h["grad"])), ("step", step), ("relative F", rel)):
            k = first_hit(series, CRITERIA[crit])
            e = rotation_error_deg(h["theta"][k][:3], ref.theta[:3])
            out.append((trial, name, crit, int(k >= 0), len(F) - 1 if k < 0 else k, e))
    return out


def ablation_job(trial):
    rng = np.random.default_rng([SEED + 3, trial])
    p = synthetic.generate(MODEL, K, rng, sigma=1.0)
    t0 = solvers.perturb(p.theta, rng, 15)
    ref, out = _minimizer(p), []
    for name in ("gd", "fr", "pr", "adam"):
        for scaled in (True, False):
            kw = {"rate": 0.3} if name == "adam" and not scaled else {}
            r = solvers.solve(name, p.X, p.u, K, t0, scaled=scaled, **kw)
            ok = reached(r.theta, ref.theta)
            out.append((trial, name, scaled, r.status, int(ok), r.iterations))
    return out


def _flat(it):
    return [x for part in it for x in part]


def _csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def run(out=Path("results/A4")):
    out.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        basin = _flat(pool.map(basin_job, [(s, a, t) for s in SIGMAS for a in ANGLES for t in range(TRIALS)], chunksize=10))
        kinds = ("zero", "noise 1 px", "noise 4 px", "20% outliers")
        order = _flat(pool.map(order_job, [(k, t) for k in kinds for t in range(TRIALS)], chunksize=10))
        crit = _flat(pool.map(criteria_job, range(TRIALS), chunksize=5))
        shr = pool.map(shrink_job, [(s, t) for s in (None, 0.1, 0.01) for t in range(TRIALS)], chunksize=20)
        trn = _flat(pool.map(translation_job, [(a, t, i) for a in (15, 90, 150) for t in (0.1, 0.3, 0.5) for i in range(300)], chunksize=20))
        rst = _flat(pool.map(restart_job, [(a, i) for a in (15, 150) for i in range(TRIALS)], chunksize=5))
        abl = _flat(pool.map(ablation_job, range(TRIALS), chunksize=5))

    _csv(out / "basin.csv", ["sigma", "angle", "trial", "solver", "status", "success", "iterations", "n_f", "n_j"], basin)
    _csv(out / "order.csv", ["kind", "trial", "solver", "order", "ratio"], order)
    _csv(out / "criteria.csv", ["trial", "solver", "criterion", "fired", "iterations", "error_deg"], crit)
    _csv(out / "ablation.csv", ["trial", "solver", "scaled", "status", "success", "iterations"], abl)

    # Wall time, one process, start at 15 degrees, noise 1 px, plus the OpenCV references.
    T = {m: [] for m in (*STYLE, "opencv")}
    agree = []
    for trial in range(40):
        rng = np.random.default_rng([SEED + 4, trial])
        p = synthetic.generate(MODEL, K, rng, sigma=1.0)
        t0 = solvers.perturb(p.theta, rng, 15)
        for m in STYLE:
            a = perf_counter()
            r = solvers.solve(m, p.X, p.u, K, t0)
            T[m].append(1e3 * (perf_counter() - a))
            lm = r if m == "lm" else (lm if m != "gn" else None)
        a = perf_counter()
        _, w, _ = cv2.solvePnP(p.X, p.u, K, None, t0[:3].copy(), t0[3:].copy(), True, cv2.SOLVEPNP_ITERATIVE)
        T["opencv"].append(1e3 * (perf_counter() - a))
        agree.append(rotation_error_deg(w[:, 0], lm.theta[:3]))

    def sel(sigma, angle, m):
        return [r for r in basin if r[0] == sigma and r[1] == angle and r[3] == m]

    succ = lambda s, a, m: float(np.mean([r[5] for r in sel(s, a, m)]))
    med = lambda s, a, m, c: float(np.median([r[c] for r in sel(s, a, m) if r[5]])) if any(r[5] for r in sel(s, a, m)) else np.nan
    conv = lambda s, a, m: float(np.mean([r[4] == "converged" for r in sel(s, a, m)]))
    od = lambda k, m, c: float(np.nanmedian([r[c] for r in order if r[0] == k and r[2] == m] or [np.nan]))
    cr = lambda m, c, i: float(np.median([r[i] for r in crit if r[1] == m and r[2] == c]))
    ab = lambda m, sc, i: float(np.mean([r[i] for r in abl if r[1] == m and r[2] == sc]))
    abit = lambda m, sc: float(np.median([r[5] for r in abl if r[1] == m and r[2] == sc]))
    abconv = lambda m, sc: float(np.mean([r[3] == "converged" for r in abl if r[1] == m and r[2] == sc]))

    sh = lambda s: float(np.nanmedian([r[1] for r in shr if r[0] == s]))
    status = lambda m, a, st: float(np.mean([r[4] == st for s in SIGMAS for r in sel(s, a, m) if not r[5]] or [np.nan]))

    def draw_basin(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
        for ax, s in zip(axs, SIGMAS):
            for m, (label, color, dash) in STYLE.items():
                ax.plot(ANGLES, [100 * succ(s, a, m) for a in ANGLES], ls=dash, color=color, label=label, lw=2)
            ax.set(title=f"noise {s:g} px", xlabel="starting error (deg)", ylim=(-3, 103))
        axs[0].set_ylabel("success (%)")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        return fig

    rng = np.random.default_rng([SEED, 3])
    demo = synthetic.generate(MODEL, K, rng)
    dt0 = solvers.perturb(demo.theta, rng, 30)

    def draw_conv(plt):
        fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
        for m, (label, color, dash) in STYLE.items():
            e = [rotation_error_deg(t[:3], demo.theta[:3]) for t in solvers.solve(m, demo.X, demo.u, K, dt0).history["theta"]]
            ax.semilogy(np.maximum(e[:201], 1e-14), ls=dash, color=color, label=label, lw=2)
        ax.set(xlabel="iteration", ylabel="rotation error (deg)")
        ax.legend(frameon=False, ncol=2)
        return fig

    figs = [report.figure(out, "convergence", "One run, as an example", "Zero noise, starting error 30 degrees. First 200 iterations.", draw_conv),
            report.figure(out, "basin", "How far can each solver start?", "Share of runs that reach the minimizer within 0.001 degrees.", draw_basin)]
    N = {m: v[0] for m, v in STYLE.items()}
    f = lambda x, d=0: "–" if np.isnan(x) else f"{x:.{d}f}"
    tabs = [
        report.table("Cost at a starting error of 15°, noise 1 px", ["Solver", "Success", "Stopped by the rule", "Iterations", "F evaluations", "J evaluations", "Time"],
                     [[N[m], f"{succ(1.0, 15, m):.0%}", f"{conv(1.0, 15, m):.0%}", f(med(1.0, 15, m, 6)), f(med(1.0, 15, m, 7)), f(med(1.0, 15, m, 8)), f"{np.median(T[m]):.2f} ms"] for m in STYLE],
                     f"Medians over successful runs. Time is for our Python code. OpenCV ITERATIVE in C++: {np.median(T['opencv']):.2f} ms; median difference from LM {np.median(agree):.1e} degrees."),
        report.table("Order and ratio of convergence", ["Problem", "Solver", "Observed order", "Error ratio per step"],
                     [[k, N[m], f(od(k, m, 3), 2) if m in ("gn", "lm") else "–", f"{od(k, m, 4):.3g}"] for k in kinds for m in STYLE],
                     "Ratio: geometric mean over the last steps before rounding. The order is shown only for GN and LM: for the linear methods the ratio is the meaningful number, and at zero residual the order is."),
        report.table("Order of LM at zero residual, by damping rule", ["Damping multiplied on success by", "Observed order"],
                     [["1/3 at most (default)" if s is None else f"{s:g}", f(sh(s), 2)] for s in (None, 0.1, 0.01)]),
        report.table("Stopping criteria, all at tolerance 1e-6", ["Solver", "Criterion", "Fired", "Iterations", "Distance from the minimizer"],
                     [[N[m], c, f"{np.mean([r[3] for r in crit if r[1] == m and r[2] == c]):.0%}", f(cr(m, c, 4)), f"{cr(m, c, 5):.1e}°"] for m in STYLE for c in CRITERIA]),
        report.table("Scaled against raw variables, start 15°, noise 1 px", ["Solver", "Variables", "Success", "Stopped by the rule", "Iterations"],
                     [[N[m], "scaled" if sc else "raw", f"{ab(m, sc, 4):.0%}", f"{abconv(m, sc):.0%}", f(abit(m, sc))] for m in ("gd", "fr", "pr", "adam") for sc in (True, False)]),
    ]
    ts = lambda a, t, m: float(np.mean([r[4] for r in trn if r[:2] == (a, t) and r[3] == m]))
    rs = lambda a, m, k, i: float((np.mean if i == 3 else np.median)([r[i] for r in rst if r[0] == a and r[1] == m and r[2] == k]))
    tabs += [report.table("Translation of the start off by up to a fraction of the distance", ["Starting angle", "Fraction", "Gauss-Newton", "LM", "CG-PR"],
                          [[a, f"{t:.0%}", *(f"{ts(a, t, m):.1%}" for m in ("gn", "lm", "pr"))] for a in (15, 90, 150) for t in (0.1, 0.3, 0.5)], "Success over 300 cases, noise 1 px."),
             report.table("Periodic restart of CG", ["Starting angle", "Method", "Restart", "Success", "Iterations"],
                          [[a, N[m], "never" if k is None else f"every {k}", f"{rs(a, m, k, 3):.0%}", f(rs(a, m, k, 4))] for a in (15, 150) for m in ("fr", "pr") for k in (None, solvers.RESTART)]),
             report.table("Line search strictness, start 15°", ["Method", "c2 = 0.1", "c2 = 0.4", "c2 = 0.9"],
                          [[N[m], *(f(rs(15, m, f"c2={c}", 4)) for c in (0.1, 0.4, 0.9))] for m in ("gd", "fr", "pr")], "Median F and J evaluations together.")]
    data = dict(ts=ts, rs=rs, succ=succ, med=med, conv=conv, od=od, cr=cr, abconv=abconv, ab=ab, abit=abit, T=T, agree=agree, sh=sh, status=status)
    for t in tabs:
        print("\n##", t["title"], "|", t["note"])
        for r in t["rows"]:
            print("  ".join(r))
    print("\nsuccess")
    for s in SIGMAS:
        for m in STYLE:
            print(s, m, [round(succ(s, a, m), 2) for a in ANGLES])
    report.save(out, SEED, TRIALS, PREDICTION, claims(data), figures=figs, tables=tabs,
                recommendation="LM: nearly the cost of GN from a good start and much wider reach. CG-PR is as robust, at many times the evaluations.")


def claims(d):
    succ, med, od, cr, conv = d["succ"], d["med"], d["od"], d["cr"], d["conv"]
    ev = lambda m: med(1.0, 15, m, 7) + med(1.0, 15, m, 8)
    worst_fo = min(ev(m) for m in ("gd", "fr", "pr", "adam"))
    ts, rs, R = d["ts"], d["rs"], solvers.RESTART
    loose = min(rs(15, m, f"c2={c}", 4) for m in ("gd", "fr", "pr") for c in (0.1, 0.4, 0.9))
    return [
        ("At zero residual GN has median observed order {a:.2f}, as predicted; LM has only {b:.2f}. Its damping shrinks by at most 3 per step: "
         "dividing it by 100 gives {c:.2f}.", {"a": od("zero", "gn", 3), "b": d["sh"](None), "c": d["sh"](0.01)},
         abs(od("zero", "gn", 3) - 2) < 0.15 and d["sh"](None) < 1.4 and abs(d["sh"](0.01) - 2) < 0.15),
        ("With noise GN becomes linear, with ratio {a:.3f} at 1 px, {b:.3f} at 4 px and {c:.3f} with outliers.",
         {"a": od("noise 1 px", "gn", 4), "b": od("noise 4 px", "gn", 4), "c": od("20% outliers", "gn", 4)},
         od("noise 1 px", "gn", 4) < od("noise 4 px", "gn", 4) < od("20% outliers", "gn", 4) and all(abs(od(k, "gn", 3) - 1) < 0.1 for k in ("noise 1 px", "noise 4 px", "20% outliers"))),
        ("From 15 degrees, GN and LM need {g:.0f} evaluations, the best first-order method {w:.0f} ({r:.0f} times more); with the best line search setting tried it is {l:.0f}. F and J evaluations do not cost the same, so this is a count, not a time.",
         {"g": ev("gn"), "w": worst_fo, "r": worst_fo / ev("gn"), "l": loose}, loose > 5 * ev("gn") and ev("lm") == ev("gn")),
        ("The prediction of at least 10 times holds for the default line search.", {}, worst_fo > 10 * ev("gn")),
        ("Gradient descent takes {a:.0f} iterations, FR {b:.0f}, PR {c:.0f}, ADAM {e:.0f}; ADAM stops by the rule in {f:.0%} of runs, against the prediction.",
         {"a": med(1.0, 15, "gd", 6), "b": med(1.0, 15, "fr", 6), "c": med(1.0, 15, "pr", 6), "e": med(1.0, 15, "adam", 6), "f": conv(1.0, 15, "adam")},
         med(1.0, 15, "pr", 6) < med(1.0, 15, "gd", 6) and med(1.0, 15, "fr", 6) < med(1.0, 15, "gd", 6) and conv(1.0, 15, "adam") > 0.8),
        ("FR needs the restart: from 150 degrees it succeeds in {a:.0%} of runs without it and {b:.0%} with it; PR in {c:.0%} and {e:.0%}.",
         {"a": rs(150, "fr", None, 3), "b": rs(150, "fr", R, 3), "c": rs(150, "pr", None, 3), "e": rs(150, "pr", R, 3)},
         rs(150, "fr", None, 3) < 0.6 < 0.9 < rs(150, "fr", R, 3)),
        ("Without scaling the variables, gradient descent succeeds in {a:.0%} of runs and the CG methods need {b:.1f} (FR) and {c:.1f} (PR) times more iterations.",
         {"a": d["ab"]("gd", False, 4), "b": d["abit"]("fr", False) / d["abit"]("fr", True), "c": d["abit"]("pr", False) / d["abit"]("pr", True)}, d["ab"]("gd", False, 4) < 0.1 and all(d["abit"](x, False) > 3 * d["abit"](x, True) for x in ("fr", "pr"))),
        ("The basin prediction was wrong: from 150 degrees LM still succeeds in {a:.0%}, PR in {b:.0%} and FR with restart in {e:.0%}, while GN falls to {c:.0%}; {g:.0%} of its failures are divergence.",
         {"a": succ(1.0, 150, "lm"), "b": succ(1.0, 150, "pr"), "c": succ(1.0, 150, "gn"), "e": succ(1.0, 150, "fr"), "g": d["status"]("gn", 150, "diverged")},
         min(succ(1.0, 150, x) for x in ("lm", "pr", "fr")) > 0.95 and succ(1.0, 150, "gn") < 0.4 and d["status"]("gn", 150, "diverged") > 0.9),
        ("With the translation also off by up to 50%, LM succeeds in {a:.1%} from 150 degrees and PR in {b:.1%} (300 cases); from 15 and 90 degrees LM succeeds in {c:.1%} and {e:.1%}.",
         {"a": ts(150, 0.5, "lm"), "b": ts(150, 0.5, "pr"), "c": ts(15, 0.5, "lm"), "e": ts(90, 0.5, "lm")},
         ts(150, 0.5, "lm") > 0.85 and min(ts(15, 0.5, "lm"), ts(90, 0.5, "lm")) > 0.99 and ts(150, 0.5, "pr") >= ts(150, 0.5, "lm") - 0.02),
        ("Stopping on the relative change of F is the worst choice for the first-order methods: gradient descent stops {a:.0e} degrees away, against {b:.0e} with the gradient rule.",
         {"a": cr("gd", "relative F", 5), "b": cr("gd", "gradient", 5)}, all(cr(m, "relative F", 5) > 10 * max(cr(m, "gradient", 5), cr(m, "step", 5)) for m in ("gd", "fr", "pr", "adam"))),
        ("From 15 degrees LM takes {a:.0f} iterations and GN {b:.0f}; from 120 degrees LM succeeds in {c:.0%}.",
         {"a": med(1.0, 15, "lm", 6), "b": med(1.0, 15, "gn", 6), "c": succ(1.0, 120, "lm")}, med(1.0, 15, "lm", 6) <= med(1.0, 15, "gn", 6) + 1 and succ(1.0, 120, "lm") > 0.95)]
