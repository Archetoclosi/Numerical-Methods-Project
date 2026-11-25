"""A7: which number tells in advance that a pose is wrong?"""
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from ..methods import linalg, reliability as rel, solvers
from ..problems import camera, face_model, synthetic
from ..problems.metrics import rotation_error_deg
from . import report
from .a4 import _csv

SEED, TRIALS, BAD = 20261201, 40, 5.0
YAWS, SIGMAS, OUTLIERS = tuple(range(0, 91, 10)), (0.5, 1.0, 2.0, 4.0), (0.0, 0.2)
MODEL, K = face_model.load(), camera.default_intrinsics()
SCORES = {"covariance": ("Covariance angle", "#3987e5", "-"), "noise": ("Residual scale", "#d95926", "--"),
          "kappa_scaled": ("Scaled kappa", "#199e70", ":"), "kappa_raw": ("Raw kappa", "#c98500", "-."),
          "eye": ("Eye width (current idea)", "#d55181", (0, (4, 2))), "sigma_min": ("Sigma min, scaled", "#9085e9", (0, (8, 3)))}
SIGN = {"sigma_min": -1, "eye": -1}
PREDICTION = ("The covariance angle is the best score, because it uses geometry and residuals. Raw kappa is worse than scaled kappa. Eye width has an AUC "
              "near 0.5 to 0.6. Yaw alone hardly changes the scaled kappa; hidden points do. Inverse power needs under 20 iterations in most cases. "
              "Gershgorin's lower bound is positive in under 20% of cases.")


def eye_width(theta, sigma, rng):
    """Half width of the wider eye as a fraction of the image, as in Sigillum."""
    u = camera.project(theta, MODEL.vertices[[33, 133, 263, 362]], K)[:, 0] + sigma * rng.standard_normal(4)
    return max(abs(u[0] - u[1]), abs(u[2] - u[3])) / 2 / 640


def job(j):
    yaw, vis, sigma, frac, trial = j
    rng = np.random.default_rng([SEED, yaw, trial])
    th = np.r_[synthetic.euler_to_rotvec(yaw * rng.choice([-1, 1]), rng.uniform(-30, 30), rng.uniform(-20, 20)), 0, 0, rng.uniform(40, 100)]
    p = synthetic.generate(MODEL, K, rng, th, "medium", vis, sigma, frac)
    r = solvers.solve("lm", p.X, p.u, K, solvers.perturb(th, rng, 10))
    J, res = camera.jacobian(r.theta, p.X, K), camera.residuals(r.theta, p.X, p.u, K)
    s = rel.scores(J, res)
    s["eye"] = eye_width(th, sigma, rng)
    Js = J / np.linalg.norm(J, axis=0)
    S = Js.T @ Js
    lo, _ = rel.gershgorin(S)
    lam, k = rel.inverse_power(S)
    return (yaw, int(vis), sigma, frac, trial, len(p.X), rotation_error_deg(r.theta[:3], th[:3]),
            *(s[n] for n in SCORES), lo, lam, s["sigma_min"] ** 2, k)


def run(out=Path("results/A7")):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(y, v, s, f, t) for y in YAWS for v in (False, True) for s in SIGMAS for f in OUTLIERS for t in range(TRIALS)]
    with Pool() as pool:
        rows = pool.map(job, jobs, chunksize=40)
    names = ["yaw", "visible_only", "sigma", "outliers", "trial", "points", "rot_deg", *SCORES, "gershgorin_low", "inverse_power", "svd_squared", "iterations"]
    _csv(out / "trials.csv", names, rows)
    R = np.array(rows, float)
    col = {n: R[:, i] for i, n in enumerate(names)}
    bad = col["rot_deg"] > BAD
    val = lambda n: SIGN.get(n, 1) * col[n]
    groups = {"all cases": np.ones(len(R), bool), "no outliers": col["outliers"] == 0,
              "noise 2 px, no outliers": (col["outliers"] == 0) & (col["sigma"] == 2),
              "noise 4 px, no outliers": (col["outliers"] == 0) & (col["sigma"] == 4),
              "with outliers": col["outliers"] > 0}
    A = {(g, n): rel.auc(val(n)[m], bad[m]) for g, m in groups.items() for n in SCORES}

    def draw_roc(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
        for ax, g in zip(axs, ("all cases", "noise 4 px, no outliers")):
            m = groups[g]
            for n, (label, color, dash) in SCORES.items():
                fx, fy = rel.roc(val(n)[m], bad[m])
                ax.plot(100 * fx, 100 * fy, ls=dash, color=color, label=label, lw=2)
            ax.plot([0, 100], [0, 100], color="#8d98a8", lw=1)
            ax.set(title=g, xlabel="good poses rejected (%)")
        axs[0].set_ylabel("bad poses caught (%)")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        return fig

    kv = lambda y, v: float(np.median(col["kappa_scaled"][(col["yaw"] == y) & (col["visible_only"] == v) & (col["outliers"] == 0)]))
    kr = lambda y, v: float(np.median(col["kappa_raw"][(col["yaw"] == y) & (col["visible_only"] == v) & (col["outliers"] == 0)]))
    er = lambda y, v: float(np.median(col["rot_deg"][(col["yaw"] == y) & (col["visible_only"] == v) & (col["outliers"] == 0) & (col["sigma"] == 2)]))

    def draw_yaw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for v, (label, color, dash) in enumerate((("all points", "#3987e5", "-"), ("visible points only", "#d95926", "--"))):
            axs[0].plot(YAWS, [kv(y, v) for y in YAWS], ls=dash, color=color, label=label, lw=2)
            axs[1].plot(YAWS, [er(y, v) for y in YAWS], ls=dash, color=color, label=label, lw=2)
        axs[0].set(xlabel="yaw (deg)", ylabel="scaled kappa, median")
        axs[1].set(xlabel="yaw (deg)", ylabel="rotation error, median (deg), 2 px", ylim=(0, None))
        axs[0].set_ylim(0, None)
        axs[0].legend(frameon=False)
        return fig

    rng = np.random.default_rng(SEED)
    clean = groups["no outliers"]
    cal = col["rot_deg"][clean] / col["covariance"][clean]
    rms_ratio = float(np.sqrt(np.mean(cal**2)))
    err_ip = np.abs(col["inverse_power"] / col["svd_squared"] - 1)
    p = synthetic.generate(MODEL, K, rng, sigma=1.0)
    J = camera.jacobian(p.theta, p.X, K)
    Js = J / np.linalg.norm(J, axis=0)
    S = Js.T @ Js
    T = {}
    for n, f in (("Gershgorin", lambda: rel.gershgorin(S)), ("Inverse power", lambda: rel.inverse_power(S)), ("Jacobi SVD", lambda: linalg.svd(Js))):
        t = []
        for _ in range(200):
            a = perf_counter()
            f()
            t.append(1e6 * (perf_counter() - a))
        T[n] = float(np.median(t))
    g_pos = float(np.mean(col["gershgorin_low"] > 0))
    it50, it95 = np.percentile(col["iterations"], [50, 95])
    under20 = float(np.mean(col["iterations"] < 20))

    t1 = [[SCORES[n][0], *(f"{A[g, n]:.3f}" for g in groups)] for n in SCORES]
    t1.append(["Bad poses in the group", *(f"{bad[m].sum()} of {m.sum()}" for m in groups.values())])
    t2 = [["Gershgorin", f"{g_pos:.1%} of cases give a positive bound", "–", f"{T['Gershgorin']:.0f} µs"],
          ["Inverse power", f"median error {np.median(err_ip):.1e}, 95% below {np.percentile(err_ip, 95):.1e}", f"median {it50:.0f}, 95% below {it95:.0f}", f"{T['Inverse power']:.0f} µs"],
          ["Jacobi SVD", "reference", "–", f"{T['Jacobi SVD']:.0f} µs"]]
    t3 = [[y, f"{kv(y, 0):.1f}", f"{kv(y, 1):.1f}", f"{kr(y, 0):.0f}", f"{kr(y, 1):.0f}", f"{er(y, 0):.2f}°", f"{er(y, 1):.2f}°", f"{np.median(col['points'][(col['yaw'] == y) & (col['visible_only'] == 1)]):.0f}"] for y in YAWS]
    t4 = []
    for n in ("covariance", "eye"):
        m = groups["all cases"]
        if n == "eye":
            flag, rule = col["eye"] < 0.01, "eye half width < 0.01 (Sigillum threshold)"
        else:
            flag, rule = col["covariance"] > 2.5, "covariance angle > 2.5°"
        t4.append([rule, f"{np.mean(flag[m & bad]):.0%}", f"{np.mean(flag[m & ~bad]):.0%}"])
    tabs = [report.table(f"Area under the ROC curve (bad: error over {BAD:g}°)", ["Score", *groups], t1, f"1 is perfect, 0.5 is chance. Bad poses: {bad.mean():.0%} of all cases."),
            report.table("Two fixed thresholds", ["Rule", "Bad poses caught", "Good poses rejected"], t4, "2.5 degrees is half of the error called bad, a choice made before looking at the curve."),
            report.table("Yaw and hidden points", ["Yaw", "Scaled kappa, all", "Scaled kappa, visible", "Raw kappa, all", "Raw kappa, visible", "Error at 2 px, all", "Error at 2 px, visible", "Visible points"], t3, "Medians without outliers."),
            report.table("Smallest eigenvalue of the scaled JᵀJ", ["Method", "Accuracy", "Iterations", "Time"], t2, f"Root mean square of actual over predicted error, without outliers: {rms_ratio:.2f} (1 is perfectly calibrated).")]
    for t in tabs:
        print("\n##", t["title"], t["note"])
        for r in t["rows"]:
            print("  ".join(r))
    nb = {g: int(bad[m].sum()) for g, m in groups.items()}
    c_caught, c_rej = np.mean((col["covariance"] > 2.5)[bad]), np.mean((col["covariance"] > 2.5)[~bad])
    e_caught, e_rej = np.mean((col["eye"] < 0.01)[bad]), np.mean((col["eye"] < 0.01)[~bad])
    d = dict(nb=nb, it50=it50, cc=c_caught, cr=c_rej, ec=e_caught, er_=e_rej, A=A, g_pos=g_pos, under20=under20, kv=kv, er=er, rms=rms_ratio, T=T, t4=t4)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                figures=[report.figure(out, "roc", "Catching bad poses", "Higher and further left is better.", draw_roc),
                         report.figure(out, "yaw", "What turning the head does", "No outliers.", draw_yaw)])


def claims(d):
    A, kv, g = d["A"], d["kv"], "all cases"
    g2, g4 = "noise 2 px, no outliers", "noise 4 px, no outliers"
    return [
        ("The covariance angle is the best score over all cases (AUC {a:.3f}); without outliers its average size matches the error (ratio {r:.2f}).",
         {"a": A[g, "covariance"], "r": d["rms"]}, all(A[g, "covariance"] >= A[g, n] for n in SCORES) and 0.8 < d["rms"] < 1.25),
        ("It is weaker with outliers (AUC {a:.3f}), where the model of independent noise is wrong.",
         {"a": A["with outliers", "covariance"]}, A["with outliers", "covariance"] < 0.85),
        ("Condition numbers alone are near chance over all cases ({a:.2f} scaled, {b:.2f} raw): they see the geometry, not the noise.",
         {"a": A[g, "kappa_scaled"], "b": A[g, "kappa_raw"]}, A[g, "kappa_scaled"] < 0.65 and A[g, "kappa_raw"] < 0.65),
        ("At fixed noise they do work, and the predicted advantage of the scaled kappa is not clear: raw is ahead at 2 px ({a:.3f} against {b:.3f}, only {n} bad poses), scaled at 4 px ({e:.3f} against {c:.3f}).",
         {"a": A[g2, "kappa_raw"], "b": A[g2, "kappa_scaled"], "n": d["nb"][g2], "c": A[g4, "kappa_raw"], "e": A[g4, "kappa_scaled"]},
         A[g2, "kappa_raw"] > A[g2, "kappa_scaled"] and A[g4, "kappa_scaled"] > A[g4, "kappa_raw"]),
        ("Eye width, which Sigillum uses for gaze and not for pose, is near chance over all cases ({a:.2f}). Its threshold catches {b:.0%} of bad poses and rejects {c:.0%} of good ones; covariance above 2.5 degrees catches {e:.1%} and rejects {f:.0%}.",
         {"a": A[g, "eye"], "b": d["ec"], "c": d["er_"], "e": d["cc"], "f": d["cr"]}, A[g, "eye"] < 0.65 and d["cc"] > 0.9),
        ("Yaw alone does not degrade the problem: with all points the scaled kappa goes from {a:.1f} at 0 to {b:.1f} at 90 degrees. Hidden points do: it reaches {c:.1f}.",
         {"a": kv(0, 0), "b": kv(90, 0), "c": kv(90, 1)}, kv(90, 0) <= kv(0, 0) and kv(90, 1) > 1.5 * kv(0, 1)),
        ("Inverse power needs a median of {a:.0f} iterations, against a prediction of under 20, and it is still {b:.0f} times faster than our SVD.",
         {"a": d["it50"], "b": d["T"]["Jacobi SVD"] / d["T"]["Inverse power"]}, d["it50"] > 20 and d["T"]["Inverse power"] < d["T"]["Jacobi SVD"]),
        ("Gershgorin's lower bound is positive in {a:.0%} of cases: as a preliminary check it says nothing here.", {"a": d["g_pos"]}, d["g_pos"] < 0.05),
        ("Covariance angle for the reliability test, with a threshold in degrees.", {}, True)]
