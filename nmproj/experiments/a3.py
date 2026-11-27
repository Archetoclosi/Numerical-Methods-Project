"""A3: Cholesky, QR and SVD for the Gauss-Newton step, against exact rational arithmetic."""
import csv
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..methods import lsq
from ..problems import camera, face_model, synthetic
from . import report

SEED, TRIALS = 20261127, 60
STYLE = {"cholesky": ("Cholesky", "#3987e5", "-"), "qr": ("Householder QR", "#d95926", "--"),
         "svd": ("Jacobi SVD", "#199e70", ":")}
EPS = np.finfo(float).eps

PREDICTION = ("Cholesky errors grow like kappa squared, QR and SVD like kappa, when the residual is small. With a large residual "
              "all three grow like kappa squared. Cholesky fails near kappa 1e8. Scaling the columns changes kappa but not the errors. "
              "At realistic poses Cholesky is accurate enough and cheapest.")


def errors(J, r):
    """Error of each method in the scaled norm; NaN if it breaks down."""
    ref, D = lsq.exact(J, r), np.linalg.norm(J, axis=0)
    out = {}
    for name, f in lsq.METHODS.items():
        try:
            out[name] = np.linalg.norm(D * (f(J, r) - ref)) / np.linalg.norm(D * ref)
        except np.linalg.LinAlgError:
            out[name] = np.nan
    return out


def _start(p, rng, degrees=2.0):
    w = rng.standard_normal(3)
    return p.theta + np.r_[np.radians(degrees) * w / np.linalg.norm(w), 0, 0, 0]


def run(out=Path("results/A3")):
    out.mkdir(parents=True, exist_ok=True)
    model, rows = face_model.load(), []

    def record(family, level, J, r, rng, trial):
        e = errors(J, r)
        rows.append((family, level, trial, lsq.kappa(J), lsq.scaled_kappa(J), *(e[m] for m in STYLE)))

    levels = {"matrix_consistent": np.logspace(0, 14, 15), "matrix_residual": np.logspace(0, 14, 15),
              "collinear": np.logspace(0, -8, 9), "telephoto": np.logspace(1.8, 8, 7), "poses": [0.0, 1.0, 4.0]}
    for family, vals in levels.items():
        rng = np.random.default_rng(SEED)
        for level in vals:
            for trial in range(TRIALS):
                if family.startswith("matrix"):
                    J, r = lsq.random_problem(rng, 60, level, 0.0 if family == "matrix_consistent" else 1.0)
                else:
                    if family == "collinear":
                        p = synthetic.collinear(model, rng, width=level)
                    elif family == "telephoto":
                        p = synthetic.telephoto(model, rng, depth=0.0, distance=level)
                    else:  # realistic poses, level is the noise
                        p = synthetic.generate(model, camera.default_intrinsics(), rng, sigma=level)
                    th = _start(p, rng)
                    J, r = camera.jacobian(th, p.X, p.K), camera.residuals(th, p.X, p.u, p.K)
                record(family, level, J, r, rng, trial)

    # Same realistic problems, columns scaled explicitly before each solver.
    scale_ratio = {m: [] for m in STYLE}
    rng = np.random.default_rng(SEED + 1)
    for _ in range(TRIALS):
        p = synthetic.telephoto(model, rng, depth=0.0, distance=1e6)
        th = _start(p, rng)
        J, r = camera.jacobian(th, p.X, p.K), camera.residuals(th, p.X, p.u, p.K)
        D = np.linalg.norm(J, axis=0)
        a, b = errors(J, r), errors(J / D, r)
        for m in STYLE:
            scale_ratio[m].append((a[m], b[m]))

    times = []
    rng = np.random.default_rng(SEED)
    for m_rows in (12, 60, 200):
        J, r = lsq.random_problem(rng, m_rows, 100, 0.1)
        for name, f in lsq.METHODS.items():
            t = []
            for _ in range(300):
                t0 = perf_counter()
                f(J, r)
                t.append(perf_counter() - t0)
            times.append((m_rows, name, 1e6 * np.median(t)))

    ratios = []
    for ratio in (1e-6, 1e-4, 1e-2, 1.0, 10.0):
        rng, acc = np.random.default_rng(SEED + 2), {m: [] for m in STYLE}
        for _ in range(TRIALS):
            e = errors(*lsq.random_problem(rng, 60, 1e6, ratio))
            for m in STYLE:
                acc[m].append(e[m])
        ratios.append((ratio, *(float(np.median(acc[m])) for m in STYLE)))
    rng = np.random.default_rng(SEED)
    J, r = lsq.random_problem(rng, 60, 100, 0.1)
    lapack = {}
    for name, f in (("cholesky", lambda: np.linalg.solve(J.T @ J, -J.T @ r)), ("qr", lambda: (lambda q: np.linalg.solve(q[1], -q[0].T @ r))(np.linalg.qr(J))),
                    ("svd", lambda: (lambda q: q[2].T @ (-(q[0].T @ r) / q[1]))(np.linalg.svd(J, full_matrices=False)))):
        t = []
        for _ in range(300):
            t0 = perf_counter()
            f()
            t.append(perf_counter() - t0)
        lapack[name] = 1e6 * float(np.median(t))

    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "level", "trial", "kappa", "kappa_scaled", *STYLE])
        w.writerows(rows)
    T = {f: np.array([r[1:] for r in rows if r[0] == f], float) for f in levels}

    def summary(f, level, m):  # median error with breakdowns counted as infinite, breakdown fraction
        a = T[f][np.isclose(T[f][:, 0], level, rtol=1e-9, atol=0)] if level else T[f][T[f][:, 0] == 0]
        e = a[:, 4 + list(STYLE).index(m)]
        return float(np.median(np.where(np.isnan(e), np.inf, e))), float(np.isnan(e).mean()), a

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "level", "kappa", "kappa_scaled", "method", "error", "breakdowns"])
        for f, vals in levels.items():
            for lv in vals:
                for m in STYLE:
                    e, bd, a = summary(f, lv, m)
                    w.writerow([f, f"{lv:.3g}", f"{np.median(a[:, 2]):.3g}", f"{np.median(a[:, 3]):.3g}", m, f"{e:.3g}", f"{bd:.2f}"])
    with open(out / "times.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rows", "method", "microseconds"])
        w.writerows((a, b, f"{c:.1f}") for a, b, c in times)
    adv = [a / b for _, a, b, _ in ratios]

    titles = {"matrix_consistent": "Random matrices, zero residual", "matrix_residual": "Random matrices, large residual",
              "collinear": "Face squeezed to a line", "telephoto": "Flat face moving away"}
    for suffix, style, face in (("", "default", "white"), ("_dark", "dark_background", "#131924")):
        with plt.style.context(style):
            fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True, facecolor=face)
            for ax, (f, title) in zip(axs.flat, titles.items()):
                ax.set_facecolor(face)
                col = 3 if f == "collinear" else 2
                for m, (label, color, dash) in STYLE.items():
                    pts = [(np.median(summary(f, lv, m)[2][:, col]), summary(f, lv, m)[0]) for lv in levels[f]]
                    x, y = np.array([q for q in pts if np.isfinite(q[1])]).T
                    ax.loglog(x, np.minimum(np.maximum(y, 1e-17), 1e3), ls=dash, color=color, label=label, lw=2)
                ax.set(title=title, xlabel="scaled condition number" if col == 3 else "condition number",
                       ylabel="relative error of the step", ylim=(1e-17, 1e4))
            fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
            fig.savefig(out / f"errors{suffix}.png", dpi=160, facecolor=face)
            plt.close(fig)

    def slope(f, m, lo=1e2, hi=1e6):
        x, y = np.array([(lv, summary(f, lv, m)[0]) for lv in levels[f] if lo <= lv <= hi]).T
        return float(np.polyfit(np.log(x), np.log(y), 1)[0])

    S = {(f, m): slope(f, m) for f in ("matrix_consistent", "matrix_residual") for m in STYLE}
    E = lambda f, lv, m: summary(f, lv, m)[0]
    tm = {(a, b): c for a, b, c in times}
    sr = {m: np.median(v, axis=0) for m, v in scale_ratio.items()}
    pose_k = float(np.median(summary("poses", 1.0, "qr")[2][:, 3]))
    pose_e = max(E("poses", lv, m) for lv in levels["poses"] for m in STYLE)
    bd = lambda lv: summary("matrix_consistent", lv, "cholesky")[1]
    C, Q, V = "cholesky", "qr", "svd"
    mc, mr = "matrix_consistent", "matrix_residual"
    tel = summary("telephoto", levels["telephoto"][-1], C)
    report.save(out, SEED, TRIALS, PREDICTION, [
        ("Confirmed with zero residual: the error slopes against kappa are {a:.2f} for Cholesky, {b:.2f} for QR and {c:.2f} for SVD.",
         {"a": S[mc, C], "b": S[mc, Q], "c": S[mc, V]},
         abs(S[mc, C] - 2) < 0.15 and abs(S[mc, Q] - 1) < 0.15 and abs(S[mc, V] - 1) < 0.15),
        ("With a large residual QR and SVD also rise to {b:.2f} and {c:.2f}, but they stay {k:.0f} times more accurate than Cholesky at kappa 1e6 when the residual equals ||J d||.",
         {"b": S[mr, Q], "c": S[mr, V], "k": E(mr, 1e6, C) / E(mr, 1e6, Q)},
         S[mr, Q] > 1.75 and S[mr, V] > 1.75 and E(mr, 1e6, C) > 10 * max(E(mr, 1e6, Q), E(mr, 1e6, V))),
        ("That factor is set by the residual: at kappa 1e6 it goes from {a:.0e} (ratio 1e-6) to {b:.1f} (ratio 10).",
         {"a": adv[0], "b": adv[-1]}, adv[0] > 1e4 and adv[-1] < 10),
        ("Cholesky breaks down later than predicted: never at kappa 1e8, where its error is already {e:.0%}, and in {b:.0%} of cases at 1e9.",
         {"e": E(mc, 1e8, C), "b": bd(1e9)}, bd(1e8) == 0 and bd(1e9) > 0.2 and E(mc, 1e8, C) > 0.05),
        ("Different units are harmless in this family: for a flat face moving away kappa reaches {k:.0e}, but the scaled one stays {s:.1f} and Cholesky keeps an error of {e:.0e}.",
         {"k": np.median(tel[2][:, 2]), "s": np.median(tel[2][:, 3]), "e": tel[0]},
         np.median(tel[2][:, 2]) > 1e7 and np.median(tel[2][:, 3]) < 10 and tel[0] < 1e-14),
        ("Explicit scaling leaves Cholesky and QR unchanged, and improves Jacobi SVD by a factor of {r:.1f}.",
         {"r": sr[V][0] / sr[V][1]},
         all(0.5 < sr[m][0] / sr[m][1] < 2 for m in (C, Q)) and sr[V][0] / sr[V][1] > 1.5),
        ("Squeezing the face to a line is a real degeneracy: there the scaled kappa grows and Cholesky loses twice the digits.", {},
         E("collinear", 1e-6, C) > 1e4 * E("collinear", 1e-6, Q)),
        ("At realistic poses the scaled kappa is about {k:.0f} and every median error is within {e:.0e}, and at 60 rows Cholesky takes "
         "{a:.0f} microseconds against {b:.0f} for QR and {c:.0f} for SVD, in our Python code; with NumPy's LAPACK calls the three take {l0:.0f}, {l1:.0f} and {l2:.0f}.",
         {"k": pose_k, "e": pose_e, "a": tm[60, C], "b": tm[60, Q], "c": tm[60, V], "l0": lapack["cholesky"], "l1": lapack["qr"], "l2": lapack["svd"]},
         pose_k < 20 and pose_e < 1e-13 and tm[60, C] < tm[60, Q] < tm[60, V])],
        recommendation="Cholesky at realistic poses, QR near degeneracy.",
        figures=[{"title": "Error of the step against the condition number", "note": "Relative error of the Gauss-Newton step by Cholesky, QR and SVD, on random matrices and on two degenerate faces.", "file": "errors_dark.png"}])
