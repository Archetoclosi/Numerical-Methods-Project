"""A1: check of the analytic Jacobian against finite differences.

Truncation error falls with h, rounding error grows as 1/h: the total has a
minimum near eps^(1/2) (forward) and eps^(1/3) (central).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..problems import camera, face_model, synthetic

SEED, TRIALS = 20261125, 200
STEPS = np.logspace(-14, -1, 53)


def _difference(f, theta, h, central):
    cols = []
    for e in np.eye(6):
        if central:
            cols.append((f(theta + h * e) - f(theta - h * e)) / (2 * h))
        else:
            cols.append((f(theta + h * e) - f(theta)) / h)
    return np.column_stack(cols)


def run(out=Path("results/A1")):
    out.mkdir(parents=True, exist_ok=True)
    model, K = face_model.load(), camera.default_intrinsics()
    rng = np.random.default_rng(SEED)
    err = {"forward": np.zeros((TRIALS, len(STEPS))), "central": np.zeros((TRIALS, len(STEPS)))}
    for i in range(TRIALS):
        p = synthetic.generate(model, K, rng)
        f = lambda th: camera.residuals(th, p.X, p.u, K)
        J = camera.jacobian(p.theta, p.X, K)
        for j, h in enumerate(STEPS):
            for name in err:
                D = _difference(f, p.theta, h, name == "central")
                err[name][i, j] = np.linalg.norm(D - J) / np.linalg.norm(J)

    with open(out / "jacobian_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scheme", "h", "q05", "median", "q95"])
        for name, e in err.items():
            for h, q in zip(STEPS, np.quantile(e, [0.05, 0.5, 0.95], axis=0).T):
                w.writerow([name, f"{h:.6e}", *(f"{v:.6e}" for v in q)])

    # Light figure for the report, dark one for the UI.
    for suffix, style, face in (("", "default", "white"), ("_dark", "dark_background", "#131924")):
        with plt.style.context(style):
            fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True, facecolor=face)
            ax.set_facecolor(face)
            for (name, e), color, dash in zip(err.items(), ("#3987e5", "#d95926"), ("-", "--")):
                q = np.quantile(e, [0.05, 0.5, 0.95], axis=0)
                ax.loglog(STEPS, q[1], dash, color=color, label=f"{name} differences")
                ax.fill_between(STEPS, q[0], q[2], color=color, alpha=0.2, lw=0)
            ax.set(xlabel="step h", ylabel="relative difference from analytic J",
                   title=f"Jacobian check, median and 5-95% over {TRIALS} poses")
            ax.legend(frameon=False)
            fig.savefig(out / f"jacobian_check{suffix}.png", dpi=160, facecolor=face)
            plt.close(fig)

    for name, e in err.items():
        med = np.median(e, axis=0)
        j = int(med.argmin())
        band = (STEPS > 1e-4) & (STEPS < 1e-2) if name == "central" else (STEPS > 1e-6) & (STEPS < 1e-2)
        slope = np.polyfit(np.log(STEPS[band]), np.log(med[band]), 1)[0]
        print(f"{name:8s} best median {med[j]:.2e} at h = {STEPS[j]:.1e}, slope {slope:.3f}")
