"""A5: least squares against Huber and Tukey (IRLS) with landmark outliers."""
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ..methods import dlt, robust, solvers
from ..problems import camera, face_model, synthetic
from ..problems.metrics import rotation_error_deg
from . import report
from .a4 import _csv, _flat

SEED, TRIALS = 20261129, 150
FRACTIONS, MODES, STARTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5), ("scattered", "clustered"), ("near", "dlt")
STYLE = {"ls": ("Least squares", "#3987e5", "-"), "huber": ("Huber", "#d95926", "--"), "tukey": ("Tukey", "#199e70", ":")}
BAD = 5.0
MODEL, K = face_model.load(), camera.default_intrinsics()
PREDICTION = ("Without outliers Huber loses at most 10%. With scattered outliers least squares degrades at once, while Huber stays below "
              "2 degrees up to 20 or 30% and then fails. Clustered outliers break it earlier. Tukey does better at high fractions but depends "
              "on the start. IRLS costs 3 to 6 times the iterations.")


def job(j):
    mode, frac, trial = j
    rng = np.random.default_rng([SEED, trial])
    theta = synthetic.sample_pose(rng, yaw=60)
    p = synthetic.generate(MODEL, K, rng, theta, sigma=1.0, outlier_fraction=frac, outlier_mode=mode)
    starts = {"near": solvers.perturb(theta, rng, 10), "dlt": dlt.solve(p.X, p.u, K, "calibrated_hartley").theta}
    if camera.transform(starts["dlt"], p.X)[:, 2].min() < 5:  # unusable DLT: generic frontal start
        starts["dlt"] = np.r_[np.zeros(5), 60.0]
    out = []
    for sname, t0 in starts.items():
        for loss in STYLE:
            r = robust.solve(loss, p.X, p.u, K, t0)
            out.append((mode, frac, trial, sname, loss, rotation_error_deg(r.theta[:3], theta[:3]), r.passes, r.iterations,
                        int(r.converged), float(r.weights[p.is_outlier].mean()) if p.is_outlier.any() else np.nan))
    cv2.setRNGSeed(trial + 1)
    ok, w, t, _ = cv2.solvePnPRansac(p.X, p.u, K, None, reprojectionError=4.0, iterationsCount=300)
    e = rotation_error_deg(w[:, 0], theta[:3]) if ok else 180.0
    out.append((mode, frac, trial, "none", "ransac", e, 0, 0, int(ok), np.nan))
    return out


def run(out=Path("results/A5")):
    out.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        rows = _flat(pool.map(job, [(m, f, t) for m in MODES for f in FRACTIONS for t in range(TRIALS)], chunksize=10))
    _csv(out / "trials.csv", ["mode", "fraction", "trial", "start", "loss", "rot_deg", "passes", "iterations", "converged", "outlier_weight"], rows)
    sel = lambda m, f, s, l: np.array([r[5:] for r in rows if r[0] == m and r[1] == f and r[3] == s and r[4] == l], float)
    med = lambda m, f, s, l: float(np.median(sel(m, f, s, l)[:, 0]))
    bad = lambda m, f, s, l: float(np.mean(sel(m, f, s, l)[:, 0] > BAD))
    its = lambda m, f, s, l: float(np.median(sel(m, f, s, l)[:, 2]))

    def draw(plt):
        fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey="row", constrained_layout=True)
        for j, mode in enumerate(MODES):
            for i, fn in enumerate((med, bad)):
                ax = axs[i, j]
                for l, (label, color, dash) in STYLE.items():
                    y = [fn(mode, f, "near", l) for f in FRACTIONS]
                    ax.plot([100 * f for f in FRACTIONS], y if i == 0 else [100 * v for v in y], ls=dash, color=color, label=label, lw=2)
                y = [fn(mode, f, "none", "ransac") for f in FRACTIONS]
                ax.plot([100 * f for f in FRACTIONS], y if i == 0 else [100 * v for v in y], ls=(0, (1, 1)), color="#8d98a8", label="OpenCV RANSAC (reference)", lw=2)
                if i == 0:
                    ax.set_yscale("log")
                    ax.set_title(f"{mode} outliers")
                else:
                    ax.set_xlabel("outliers (%)")
        axs[0, 0].set_ylabel("median rotation error (deg)")
        axs[1, 0].set_ylabel(f"errors over {BAD:g} deg (%)")
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
        return fig

    names = {**{l: v[0] for l, v in STYLE.items()}, "ransac": "OpenCV RANSAC (reference)"}
    T = []
    for m in MODES:
        for f in FRACTIONS:
            for l in STYLE:
                T.append([m, f"{f:.0%}", names[l], f"{med(m, f, 'near', l):.2f}°", f"{bad(m, f, 'near', l):.0%}", f"{med(m, f, 'dlt', l):.2f}°", f"{bad(m, f, 'dlt', l):.0%}", f"{its(m, f, 'near', l):.0f}"])
            T.append([m, f"{f:.0%}", names["ransac"], f"{med(m, f, 'none', 'ransac'):.2f}°", f"{bad(m, f, 'none', 'ransac'):.0%}", "–", "–", "–"])
    tab = report.table("Every case", ["Outliers", "Fraction", "Method", "Median, start 10° away", "Over 5°", "Median, DLT start", "Over 5°", "Iterations"], T,
                       "30 landmarks, noise 1 px. The DLT start has seen the outliers.")
    for r in T:
        print("  ".join(r))
    N = "near"
    eff = med("scattered", 0.0, N, "huber") / med("scattered", 0.0, N, "ls")
    cost = its("scattered", 0.2, N, "huber") / its("scattered", 0.2, N, "ls")
    d = dict(med=med, bad=bad, eff=eff, cost=cost, its=its)
    print({k: v for k, v in d.items() if isinstance(v, float)})
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=[tab],
                figures=[report.figure(out, "outliers", "Error against the share of outliers", "Start 10 degrees from the truth.", draw)])


def claims(d):
    med, bad, its, N = d["med"], d["bad"], d["its"], "near"
    S, C = "scattered", "clustered"
    return [
        ("Without outliers Huber loses {a:.1%} against least squares, as predicted.", {"a": d["eff"] - 1}, abs(d["eff"] - 1) < 0.1),
        ("Least squares is already at {a:.1f} degrees with 5% scattered outliers; Huber stays at {b:.1f} with 30% and {c:.1f} with 40%, then fails at 50% ({e:.0%} of errors over 5 degrees).",
         {"a": med(S, .05, N, "ls"), "b": med(S, .3, N, "huber"), "c": med(S, .4, N, "huber"), "e": bad(S, .5, N, "huber")},
         med(S, .05, N, "ls") > 3 and med(S, .3, N, "huber") < 2 and bad(S, .5, N, "huber") > 0.4),
        ("Clustered outliers are harder: at 30% Huber has {a:.0%} of errors over 5 degrees, against {b:.0%} with scattered ones.",
         {"a": bad(C, .3, N, "huber"), "b": bad(S, .3, N, "huber")}, bad(C, .3, N, "huber") > bad(S, .3, N, "huber") + 0.3),
        ("Tukey is better at high fractions but depends on the start: clustered 30%, {a:.1f} degrees near the truth and {b:.1f} from the DLT.",
         {"a": med(C, .3, N, "tukey"), "b": med(C, .3, "dlt", "tukey")}, med(C, .3, "dlt", "tukey") > 3 * med(C, .3, N, "tukey")),
        ("Huber costs {a:.1f} times the LM iterations of least squares (20% scattered).", {"a": d["cost"]}, 2 < d["cost"] < 8),
        ("No IRLS method handles 40% clustered outliers: OpenCV RANSAC stays at {a:.1f} degrees there, against {b:.1f} for Tukey.",
         {"a": med(C, .4, "none", "ransac"), "b": med(C, .4, N, "tukey")}, med(C, .4, "none", "ransac") < 2 < med(C, .4, N, "tukey")),
        ("Huber for moderate occlusions; Tukey refined from Huber is worth trying, not tested here.", {}, True)]
