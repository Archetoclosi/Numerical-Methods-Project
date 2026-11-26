"""B4b: local least squares smoothing against the exponential filter."""
from pathlib import Path

import numpy as np

from ..methods import ode, smooth
from ..problems import signal
from . import report
from .b4a import TAU

SEED, TRIALS = 20261204, 40
WIDTHS = (0.2, 0.4, 0.6, 1.0)
PREDICTION = ("With raw times the normal equations lose digits after a few minutes; centering fixes it and QR does not need it. Centered windows have no "
              "delay but wait half a window; causal ones lag. At equal noise reduction a causal degree-2 fit lags less than the EMA. Degree 3 removes less "
              "noise than degree 2 at equal window, with less bias on fast transitions.")


def noise_from_weights(t, spec, inside):
    """Expected RMS of the output for unit white noise, from the weights of the linear map (no simulation)."""
    n = len(t)
    if spec is None or isinstance(spec, float):  # recursive filters: impulse responses, one column per input sample
        W = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n)
            e[j] = 1.0
            W[:, j] = ode.run("fixed alpha", t, e, TAU) if spec is None else ode.run("exact, linear input", t, e, spec)
        rows = W[inside]
        return float(np.sqrt(np.mean((rows**2).sum(axis=1))))
    w = smooth.window_weights(t, *spec)
    vals = [float((w[k][1] ** 2).sum()) for k in np.flatnonzero(inside) if k in w]
    return float(np.sqrt(np.mean(vals))) if vals else np.nan


def run(out=Path("results/B4b")):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # Conditioning: one window of 0.5 s at growing absolute time, degree 3.
    cond = []
    for start in (0.0, 10.0, 60.0, 600.0, 3600.0):
        errs = {k: [] for k in ("normal, raw time", "QR, raw time", "normal, centered", "QR, centered")}
        for _ in range(50):
            t = start + np.sort(rng.uniform(0, 0.5, 9))
            x = np.cos(5 * t) + 0.1 * rng.standard_normal(9)
            ref = np.polyval(np.polyfit(t - t[4], x, 3), 0.0)
            for k in errs:
                try:
                    v = smooth.local_fit(t, x, t[4], 3, "normal" if k.startswith("normal") else "qr", "centered" in k)
                    errs[k].append(abs(v - ref))
                except np.linalg.LinAlgError:
                    errs[k].append(np.inf)
        V = np.vander(t, 4, increasing=True)
        cond.append((start, float(np.linalg.cond(V)), {k: (float(np.median(v)), float(np.mean(np.isinf(v)))) for k, v in errs.items()}))

    # Noise left, delay and error against the truth.
    rows, outputs, common_rows = {}, {}, {}
    methods = [("EMA, fixed alpha 0.5", None)] + [(f"exact filter, tau {int(1e3 * tau)} ms", tau) for tau in (TAU, 2 * TAU, 4 * TAU)]
    methods += [(f"{'causal' if c else 'centered'}, degree {p}, {w:g} s", (w, p, c)) for c in (False, True) for p in (2, 3) for w in WIDTHS]
    analytic = {}
    for trial in range(TRIALS):
        truth = signal.make_truth(rng, 30)
        r = signal.record(rng, truth, 30, 0.4, 0)
        clean = signal.record(np.random.default_rng(0), truth, 30, 0.0, 0)
        for name, spec in methods:
            if spec is None:
                y = ode.run("fixed alpha", r.t, r.x, TAU)
            elif isinstance(spec, float):
                y = ode.run("exact, linear input", r.t, r.x, spec)
            else:
                y = smooth.smooth(r.t, r.x, *spec)
            m = (r.t > 2) & (r.t < 28) & np.isfinite(y)
            # Noise left: the same method on pure noise of 1 degree, fresh in every trial and shared by the methods of a trial.
            noise = np.random.default_rng([SEED, trial, 1]).standard_normal(len(r.t))
            if spec is None:
                yn = ode.run("fixed alpha", r.t, noise, TAU)
            elif isinstance(spec, float):
                yn = ode.run("exact, linear input", r.t, noise, spec)
            else:
                yn = smooth.smooth(r.t, noise, *spec)
            inside = (r.t > 2) & (r.t < 28)
            coverage = float(np.isfinite(y[inside]).mean())
            outputs.setdefault(trial, {})[name] = y
            if trial < 5 or not (spec is None or isinstance(spec, float)):  # recursive filters cost n^2: 5 trials
                analytic.setdefault(name, []).append(noise_from_weights(r.t, spec, inside))
            if m.sum() < 10:  # window too short for the degree: no output
                rows.setdefault(name, []).append((np.nan,) * 5)
                continue
            rows.setdefault(name, []).append((float(np.sqrt(np.nanmean((y[m] - truth(r.t[m])) ** 2))), float(np.sqrt(np.nanmean(yn[m] ** 2))),
                                             smooth.delay(r.t, truth, y), float(np.nanmax(np.abs(y[m] - truth(r.t[m])))), coverage))
        # Error on the samples where every method has an output, so that coverage cannot help anyone.
        common = inside & np.all([np.isfinite(v) for v in outputs[trial].values() if np.isfinite(v).mean() > 0.9], axis=0)
        for name, y in outputs[trial].items():
            common_rows.setdefault(name, []).append(float(np.sqrt(np.mean((y[common] - truth(r.t[common])) ** 2))) if np.isfinite(y[common]).all() else np.nan)
    S = {k: np.median(np.array(v), axis=0) for k, v in rows.items() if np.isfinite(np.array(v)[:, :4]).all()}
    spread = {k: np.quantile(np.array(v)[:, 1], [0.05, 0.95]) for k, v in rows.items() if k in S}
    C = {k: float(np.median(v)) for k, v in common_rows.items() if np.isfinite(v).all()}
    analytic = {k: float(np.nanmedian(v)) for k, v in analytic.items()}
    empty = [k for k in rows if k not in S]

    def draw(plt):
        fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
        for name, (rmse, nl, dl, mx, cov) in S.items():
            kind = "EMA" if name.startswith("EMA") else "exact" if name.startswith("exact") else name.split(",")[0] + name.split(",")[1]
            style = {"EMA": ("#8d98a8", "s"), "exact": ("#e9e7df", "o"), "centered degree 2": ("#3987e5", "^"), "centered degree 3": ("#199e70", "v"),
                     "causal degree 2": ("#d95926", "^"), "causal degree 3": ("#c98500", "v")}[kind.replace(" ", " ", 1)]
            ax.scatter(1e3 * dl, nl, color=style[0], marker=style[1], s=40, label=kind)
        h, l = ax.get_legend_handles_labels()
        u = dict(zip(l, h))
        ax.legend(u.values(), u.keys(), frameon=False, fontsize=8)
        ax.set(xlabel="delay behind the truth (ms)", ylabel="noise left, for 1 degree of input noise (deg)")
        return fig

    keys = ("normal, raw time", "QR, raw time", "normal, centered", "QR, centered")
    tabs = [report.table("Losing digits with raw time, degree 3 on a 0.5 s window", ["Window starts at", "cond(Vandermonde), raw time", *keys],
                         [[f"{s:g} s", f"{c:.1e}", *(("breaks down" if e[k][1] > 0.5 else f"{e[k][0]:.0e}") for k in keys)] for s, c, e in cond],
                         "Median difference from NumPy's fit on centered time, 50 windows. 'Breaks down': Cholesky met a non-positive pivot in most windows."),
            report.table("Noise, delay and error", ["Method", "RMS error against the truth", "Same, on samples common to all", "Noise left (1° in)", "5% to 95%", "From the weights", "Delay", "Largest error", "Output on"],
                         [[k, f"{v[0]:.2f}°", f"{C[k]:.2f}°" if k in C else "–", f"{v[1]:.3f}", f"{spread[k][0]:.3f} to {spread[k][1]:.3f}", f"{analytic.get(k, np.nan):.3f}",
                           f"{abs(1e3 * v[2]) if abs(v[2]) < 5e-4 else 1e3 * v[2]:.0f} ms", f"{v[3]:.1f}°", f"{v[4]:.0%}"] for k, v in S.items()],
                         f"Medians over {TRIALS} synthetic signals with 0.4° noise. Centered windows have no delay in the output but are known only half a window later. No output (too few samples per window): {', '.join(empty) or 'none'}. Noise left: RMS output for unit white noise, fresh in every trial; 'from the weights' is its expected value, median over the trials (5 trials for the recursive filters). Common samples: those where every method with output on over 90% of samples has a value.")]
    for tb in tabs:
        print("\n##", tb["title"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(S=S, cond=cond, empty=empty, analytic=analytic, C=C)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="A candidate, not validated on real data: offline, centered degree-2 fits of about 0.4 s; online, a short exponential filter.",
                figures=[report.figure(out, "tradeoff", "Noise against delay", "Each point is one method and setting. Lower left is better.", draw)])


def claims(d):
    S, cond, A, C = d["S"], {c[0]: c for c in d["cond"]}, d["analytic"], d["C"]
    E, c2, k2 = "EMA, fixed alpha 0.5", "centered, degree 2, 0.4 s", "causal, degree 2, 1 s"
    ema, cen, cau = S[E], S[c2], S[k2]
    best_causal = min(v[1] for k, v in S.items() if k.startswith("causal"))
    worst_gap = max(abs(S[k][1] / A[k] - 1) for k in S if np.isfinite(A.get(k, np.nan)))
    return [
        ("With raw time the normal equations break down from 60 s on and already lose digits at 10 s ({a:.0e}); with centered time they agree with NumPy to {b:.0e}.",
         {"a": cond[10.0][2]["normal, raw time"][0], "b": max(c[2]["normal, centered"][0] for c in d["cond"])},
         cond[60.0][2]["normal, raw time"][1] > 0.5 and cond[10.0][2]["normal, raw time"][0] > 1e-8 and max(c[2]["normal, centered"][0] for c in d["cond"]) < 1e-13),
        ("Against the prediction, QR needs centering too: with raw time it reaches {a:.0e} after an hour, where the Vandermonde matrix has condition number {b:.0e}.",
         {"a": cond[3600.0][2]["QR, raw time"][0], "b": cond[3600.0][1]}, cond[3600.0][2]["QR, raw time"][0] > 1e-6),
        ("With fresh noise in every trial the noise left matches the value expected from the weights within {g:.1%} for every method, slightly more than the 3% predicted; the median of a root mean square sits a little below its expected value.",
         {"g": worst_gap}, 0.03 < worst_gap < 0.05),
        ("The EMA leaves {a:.2f} of the noise (theory 0.577) and the centered degree-2 fit over 0.4 s leaves {b:.2f}: the EMA removes more noise. Earlier figures of 0.47 for both came from one lucky noise realization reused in every trial.",
         {"a": ema[1], "b": cen[1]}, abs(ema[1] - 0.577) < 0.02 and cen[1] > ema[1]),
        ("Yet the fit is much closer to the truth: {a:.2f} degrees against {b:.2f}, also on the samples where every method has an output ({c:.2f} against {e:.2f}). The EMA lags {f:.0f} ms; the fit has no lag but is known 0.2 s later.",
         {"a": cen[0], "b": ema[0], "c": C[c2], "e": C[E], "f": 1e3 * ema[2]}, cen[0] < ema[0] / 2 and C[c2] < C[E] / 2 and abs(cen[2]) < 0.005),
        ("Causal fits lag little (degree 2 over 1 s: {a:.0f} ms) because they fit up to the newest sample, and none of those tried removes as much noise as the EMA (best {b:.2f}). The comparison at equal noise could not be made.",
         {"a": 1e3 * cau[2], "b": best_causal}, cau[2] < ema[2] and best_causal > ema[1]),
        ("Degree 3 leaves more noise than degree 2 at equal window in every setting with output ({n} of {m}).",
         {"n": sum(S[k.replace("degree 2", "degree 3")][1] > S[k][1] for k in S if "degree 2" in k and k.replace("degree 2", "degree 3") in S),
          "m": sum(1 for k in S if "degree 2" in k and k.replace("degree 2", "degree 3") in S)},
         all(S[k.replace("degree 2", "degree 3")][1] > S[k][1] for k in S if "degree 2" in k and k.replace("degree 2", "degree 3") in S)),
        ("Longer exact filters trade noise for delay: tau 92, 184 and 369 ms lag {a:.0f}, {b:.0f} and {c:.0f} ms and leave {e:.2f}, {f:.2f} and {g:.2f} of the noise.",
         {"a": 1e3 * S["exact filter, tau 92 ms"][2], "b": 1e3 * S["exact filter, tau 184 ms"][2], "c": 1e3 * S["exact filter, tau 369 ms"][2],
          "e": S["exact filter, tau 92 ms"][1], "f": S["exact filter, tau 184 ms"][1], "g": S["exact filter, tau 369 ms"][1]},
         S["exact filter, tau 92 ms"][2] < S["exact filter, tau 184 ms"][2] < S["exact filter, tau 369 ms"][2] and S["exact filter, tau 92 ms"][1] > S["exact filter, tau 184 ms"][1] > S["exact filter, tau 369 ms"][1])]
