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
    rows = {}
    methods = [("EMA, fixed alpha 0.5", None)] + [(f"exact filter, tau {int(1e3 * tau)} ms", tau) for tau in (TAU, 2 * TAU, 4 * TAU)]
    methods += [(f"{'causal' if c else 'centered'}, degree {p}, {w:g} s", (w, p, c)) for c in (False, True) for p in (2, 3) for w in WIDTHS]
    for _ in range(TRIALS):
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
            # noise left: smoothing pure noise of 1 degree
            noise = (np.random.default_rng(1).standard_normal(len(r.t)))
            if spec is None:
                yn = ode.run("fixed alpha", r.t, noise, TAU)
            elif isinstance(spec, float):
                yn = ode.run("exact, linear input", r.t, noise, spec)
            else:
                yn = smooth.smooth(r.t, noise, *spec)
            if m.sum() < 10:  # window too short for the degree: no output
                rows.setdefault(name, []).append((np.nan,) * 4)
                continue
            rows.setdefault(name, []).append((float(np.sqrt(np.nanmean((y[m] - truth(r.t[m])) ** 2))), float(np.nanstd(yn[m])),
                                             smooth.delay(r.t, truth, y), float(np.nanmax(np.abs(y[m] - truth(r.t[m]))))))
    S = {k: np.median(np.array(v), axis=0) for k, v in rows.items() if np.isfinite(np.array(v)).all()}
    empty = [k for k in rows if k not in S]

    def draw(plt):
        fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
        for name, (rmse, nl, dl, mx) in S.items():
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
            report.table("Noise, delay and error", ["Method", "RMS error against the truth", "Noise left (1° in)", "Delay", "Largest error"],
                         [[k, f"{v[0]:.2f}°", f"{v[1]:.2f}°", f"{abs(1e3 * v[2]) if abs(v[2]) < 5e-4 else 1e3 * v[2]:.0f} ms", f"{v[3]:.1f}°"] for k, v in S.items()],
                         f"Medians over {TRIALS} synthetic signals with 0.4° noise. Centered windows have no delay in the output but are known only half a window later. No output (too few samples per window): {', '.join(empty) or 'none'}.")]
    for tb in tabs:
        print("\n##", tb["title"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(S=S, cond=cond, empty=empty)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="Offline (computing the index after the fact): centered degree-2 fits of about 0.4 s. Online: a short exponential filter; causal polynomial fits only if low lag matters more than noise.",
                figures=[report.figure(out, "tradeoff", "Noise against delay", "Each point is one method and setting. Lower left is better.", draw)])


def claims(d):
    S, cond = d["S"], {c[0]: c for c in d["cond"]}
    ema, c2, k2 = S["EMA, fixed alpha 0.5"], S["centered, degree 2, 0.4 s"], S["causal, degree 2, 1 s"]
    best_causal = min(v[1] for k, v in S.items() if k.startswith("causal"))
    return [
        ("With raw time the normal equations break down from 60 s on and already lose digits at 10 s ({a:.0e}); with centered time they are exact to {b:.0e}.",
         {"a": cond[10.0][2]["normal, raw time"][0], "b": max(c[2]["normal, centered"][0] for c in d["cond"])},
         cond[60.0][2]["normal, raw time"][1] > 0.5 and cond[10.0][2]["normal, raw time"][0] > 1e-8 and max(c[2]["normal, centered"][0] for c in d["cond"]) < 1e-13),
        ("Against the prediction, QR needs centering too: with raw time it reaches {a:.0e} after an hour, because the Vandermonde matrix itself has condition number {b:.0e}. QR loses digits like cond(V), the normal equations like its square.",
         {"a": cond[3600.0][2]["QR, raw time"][0], "b": cond[3600.0][1]}, cond[3600.0][2]["QR, raw time"][0] > 1e-6),
        ("The fixed-alpha EMA lags {a:.0f} ms and leaves {b:.2f} of 1 degree of noise; a centered degree-2 fit over 0.4 s leaves {c:.2f} with no lag in its output, but it is known 0.2 s later. Its error against the truth is {e:.2f} degrees against {f:.2f}.",
         {"a": 1e3 * ema[2], "b": ema[1], "c": c2[1], "e": c2[0], "f": ema[0]}, abs(c2[2]) < 0.005 and c2[0] < ema[0] / 2),
        ("Causal fits lag little (degree 2 over 1 s: {a:.0f} ms) but extrapolate, and no causal setting tried removes as much noise as the EMA (best {b:.2f} against {c:.2f}). The predicted comparison at equal noise could not be made.",
         {"a": 1e3 * k2[2], "b": best_causal, "c": ema[1]}, k2[2] < ema[2] and best_causal > ema[1]),
        ("Degree 3 leaves more noise than degree 2 in causal windows ({a:.2f} against {b:.2f} over 0.4 s), as predicted; centered, the two are within {c:.2f}.",
         {"a": S["causal, degree 3, 0.4 s"][1], "b": S["causal, degree 2, 0.4 s"][1], "c": max(abs(S[f"centered, degree 3, {w:g} s"][1] - S[f"centered, degree 2, {w:g} s"][1]) for w in (0.4, 0.6, 1.0))},
         S["causal, degree 3, 0.4 s"][1] > S["causal, degree 2, 0.4 s"][1]),
        ("Longer exact filters trade noise for delay as the theory says: tau 92, 184 and 369 ms lag {a:.0f}, {b:.0f} and {c:.0f} ms.",
         {"a": 1e3 * S["exact filter, tau 92 ms"][2], "b": 1e3 * S["exact filter, tau 184 ms"][2], "c": 1e3 * S["exact filter, tau 369 ms"][2]},
         S["exact filter, tau 92 ms"][2] < S["exact filter, tau 184 ms"][2] < S["exact filter, tau 369 ms"][2])]
