"""A2: DLT with and without normalization, same data for every variant."""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..methods import dlt, linalg
from ..problems import camera, face_model, synthetic
from . import report
from ..problems.metrics import rotation_error_deg, translation_error

SEED, TRIALS = 20261126, 300
SIGMAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
SUBSETS = ("small", "medium", "large")
FAIL_DEG = 30.0
STYLE = {"pixel": ("Pixels", "#3987e5", "-"), "pixel_hartley": ("Pixels + Hartley", "#d95926", "--"),
         "calibrated": ("K removed", "#199e70", ":"), "calibrated_hartley": ("K removed + Hartley", "#c98500", "-."),
         "sqpnp": ("OpenCV SQPnP (reference)", "#8d98a8", (0, (1, 1)))}


def _sqpnp(p):
    ok, w, t = cv2.solvePnP(p.X, p.u, K, None, flags=cv2.SOLVEPNP_SQPNP)
    return np.r_[w[:, 0], t[:, 0]]


K = camera.default_intrinsics()


def _lapack_svd(A):
    return np.linalg.svd(A, full_matrices=False)


def run(out=Path("results/A2")):
    out.mkdir(parents=True, exist_ok=True)
    model = face_model.load()
    rows = []
    for subset in SUBSETS:
        for sigma in SIGMAS:
            rng = np.random.default_rng(SEED)  # same poses at every noise level
            for trial in range(TRIALS):
                p = synthetic.generate(model, K, rng, subset=subset, sigma=sigma)
                for name in STYLE:
                    if name == "sqpnp":
                        th, kappa = _sqpnp(p), np.nan
                    else:
                        e = dlt.solve(p.X, p.u, K, name)
                        th, kappa = e.theta, e.kappa
                    rows.append((subset, sigma, trial, name, kappa,
                                 rotation_error_deg(th[:3], p.theta[:3]),
                                 translation_error(th[3:], p.theta[3:])))
    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subset", "sigma", "trial", "variant", "kappa", "rot_deg", "t_rel"])
        w.writerows(rows)

    tab = {}
    for r in rows:
        tab.setdefault((r[0], r[1], r[3]), []).append(r[4:])
    tab = {k: np.array(v) for k, v in tab.items()}
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subset", "sigma", "variant", "kappa_median", "rot_q05", "rot_median", "rot_q95",
                    "t_median", "failures", "better_than_pixel"])
        for (sub, sg, v), a in tab.items():
            q = np.quantile(a[:, 1], [.05, .5, .95])
            base = tab[(sub, sg, "pixel")][:, 1]
            w.writerow([sub, sg, v, f"{np.median(a[:, 0]):.3g}", *(f"{x:.3g}" for x in q),
                        f"{np.median(a[:, 2]):.3g}", f"{np.mean(a[:, 1] > FAIL_DEG):.3f}",
                        "" if v == "pixel" else f"{np.mean(a[:, 1] < base):.3f}"])

    # Noise-free accuracy: our Jacobi SVD against LAPACK, same matrices.
    svd_rows = []
    ours = linalg.svd
    for label, fn in (("Jacobi (ours)", ours), ("LAPACK", _lapack_svd)):
        dlt.linalg.svd = fn
        try:
            for subset in SUBSETS:
                for name in dlt.VARIANTS:
                    rng = np.random.default_rng(SEED)
                    e = [rotation_error_deg(dlt.solve(p.X, p.u, K, name).theta[:3], p.theta[:3])
                         for p in (synthetic.generate(model, K, rng, subset=subset) for _ in range(TRIALS))]
                    svd_rows.append((label, subset, name, np.median(e), np.max(e)))
        finally:
            dlt.linalg.svd = ours
    with open(out / "noise_free.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["svd", "subset", "variant", "rot_median", "rot_max"])
        w.writerows((a, b, c, f"{d:.3g}", f"{e:.3g}") for a, b, c, d, e in svd_rows)

    for suffix, style, face in (("", "default", "white"), ("_dark", "dark_background", "#131924")):
        with plt.style.context(style):
            fig, axs = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, constrained_layout=True, facecolor=face)
            for ax, sub in zip(axs, SUBSETS):
                ax.set_facecolor(face)
                for name, (label, color, dash) in STYLE.items():
                    ax.loglog(SIGMAS[1:], [np.median(tab[(sub, s, name)][:, 1]) for s in SIGMAS[1:]],
                              ls=dash, color=color, label=label, lw=2)
                ax.set(title=f"{len(model.landmark_sets[sub])} points", xlabel="noise (px)")
                ax.set_xticks(SIGMAS[1:], [f"{x:g}" for x in SIGMAS[1:]])
                ax.minorticks_off()
            axs[0].set_ylabel("median rotation error (deg)")
            fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, fontsize=9)
            fig.savefig(out / f"noise{suffix}.png", dpi=160, facecolor=face)
            plt.close(fig)

    tmed = lambda sub, sg, v: float(np.median(tab[(sub, sg, v)][:, 2]))
    med = lambda sub, sg, v: float(np.median(tab[(sub, sg, v)][:, 1]))
    kap = lambda sub, v: float(np.median(tab[(sub, 1.0, v)][:, 0]))
    fail = lambda sub, sg, v: float(np.mean(tab[(sub, sg, v)][:, 1] > FAIL_DEG))
    free = {(a, b, c): d for a, b, c, d, _ in svd_rows}
    lp, lh = free["LAPACK", "medium", "pixel"], free["LAPACK", "medium", "pixel_hartley"]
    jp, jh = free["Jacobi (ours)", "medium", "pixel"], free["Jacobi (ours)", "medium", "pixel_hartley"]
    P, H, C = "pixel", "pixel_hartley", "calibrated"
    report.save(out, SEED, TRIALS,
        "Normalization lowers the condition number by orders of magnitude, so rounding errors shrink. "
        "A common expectation is that the pose also becomes less sensitive to noise.",
        [("With 30 points Hartley lowers sigma_1/sigma_11 from {a:.1e} to {b:.1f}.",
          {"a": kap("medium", P), "b": kap("medium", H)}, kap("medium", P) > 100 * kap("medium", H)),
         ("Without noise, LAPACK errors fall from {a:.1e} to {b:.1e} degrees; our Jacobi SVD, "
          "less sensitive to column scaling in these cases, goes only from {c:.1e} to {d:.1e}.",
          {"a": lp, "b": lh, "c": jp, "d": jh}, lp > 50 * lh and jp < 10 * jh),
         ("With noise the median rotation error does not improve at 30 points ({a:.2f} and {b:.2f} degrees at 1 px).",
          {"a": med("medium", 1.0, P), "b": med("medium", 1.0, H)},
          abs(med("medium", 1.0, P) / med("medium", 1.0, H) - 1) < 0.1),
         ("The translation does: at 4 px, 30 points, its median error falls from {a:.3f} to {b:.3f} of the distance.",
          {"a": tmed("medium", 4.0, P), "b": tmed("medium", 4.0, H)}, tmed("medium", 4.0, H) < 0.7 * tmed("medium", 4.0, P)),
         ("There is a clear gain at 100 points ({a:.1f} to {b:.1f} degrees at 2 px).",
          {"a": med("large", 2.0, P), "b": med("large", 2.0, H)},
          med("large", 2.0, H) < 0.75 * med("large", 2.0, P)),
         ("Removing K alone does not reduce the noise error ({a:.1f} degrees, 100 points, 2 px).",
          {"a": med("large", 2.0, C)}, med("large", 2.0, C) > 0.95 * med("large", 2.0, P)),
         ("With 6 points at 1 px, {a:.0%} of the Hartley errors exceed 30 degrees, against {b:.0%} for SQPnP.",
          {"a": fail("small", 1.0, H), "b": fail("small", 1.0, "sqpnp")},
          fail("small", 1.0, H) > 0.5 and fail("small", 1.0, "sqpnp") < 0.05)],
        predicted_in_advance=False,
        recommendation="Hartley costs little and helps conditioning; the linear pose is only a starting point.",
        figures=[{"title": "Rotation error against noise", "note": "Median rotation error of the DLT variants against landmark noise, for 6, 30 and 100 points.", "file": "noise_dark.png"}])
