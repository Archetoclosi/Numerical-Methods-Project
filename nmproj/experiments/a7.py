"""A7, redone after the reviews: which number tells that a pose is wrong, and where it fails."""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from ..methods import linalg, reliability as rel, robust, solvers
from ..problems import camera, face_model, synthetic
from ..problems.metrics import rotation_error_deg
from . import report
from .a4 import _csv

SEED, TRIALS, TUNE_TRIALS, BAD, CATCH = 20261215, 30, 15, 5.0, 0.95
YAWS, SIGMAS = tuple(range(0, 91, 10)), (0.5, 1.0, 2.0, 4.0)
OUTLIERS = {"none": (0.0, "scattered"), "scattered": (0.2, "scattered"), "clustered": (0.2, "clustered")}
WIDEN = (0.05, 0.10)
MODEL, K = face_model.load(), camera.default_intrinsics()
SCORES = {"covariance": ("Covariance angle", "#3987e5", "-"), "noise": ("Residual scale", "#d95926", "--"),
          "kappa_scaled": ("Scaled kappa", "#199e70", ":"), "kappa_raw": ("Raw kappa", "#c98500", "-."),
          "eye": ("Eye width", "#d55181", (0, (4, 2))), "sigma_min": ("Sigma min, scaled", "#9085e9", (0, (8, 3)))}
SIGN = {"sigma_min": -1, "eye": -1}
PREDICTION = ("With Huber the covariance reaches AUC at least 0.85 with outliers. One threshold does not transfer: in at least one group it rejects over "
              "half of the good poses. With a face 10% wider than the model the AUC drops below 0.8. Off axis the inverse power has a median under "
              "20 iterations, and it is less than 5 times faster than our SVD.")
NAMES = ["tune", "yaw", "visible_only", "sigma", "outliers", "widen", "trial", "points", "eye", "ls_err", "hu_err", "ls_cov", "hu_cov",
         "noise", "kappa_scaled", "kappa_raw", "sigma_min", "gershgorin_low", "ip", "ip_iterations", "ip_ok"]


def oriented(name, values):
    """Scores where a larger value means less reliable."""
    return SIGN.get(name, 1) * np.asarray(values, float)


def eye_width(p, theta, sigma, rng):
    """Half width of the wider eye over the image width, from the observed corners when they are there."""
    ids = (33, 133, 263, 362)
    u = camera.project(theta, MODEL.vertices[list(ids)], K) + sigma * rng.standard_normal((4, 2))
    for i, v in enumerate(ids):
        hit = np.flatnonzero(p.ids == v)
        if len(hit):
            u[i] = p.u[hit[0]]
    return max(abs(u[0, 0] - u[1, 0]), abs(u[2, 0] - u[3, 0])) / 2 / 640


def job(j):
    tune, yaw, vis, sigma, out, widen, trial = j
    rng = np.random.default_rng([SEED, int(tune), yaw, trial])
    z = rng.uniform(40, 100)
    th = np.r_[synthetic.euler_to_rotvec(yaw * rng.choice([-1, 1]), rng.uniform(-30, 30), rng.uniform(-20, 20)),
               z * rng.uniform(-0.15, 0.15), z * rng.uniform(-0.1, 0.1), z]
    frac, mode = OUTLIERS[out]
    subject = replace(MODEL, vertices=MODEL.vertices * [1 + widen, 1, 1])
    p = synthetic.generate(subject, K, rng, th, "medium", vis, sigma, frac, mode)
    X = MODEL.vertices[p.ids]  # the fit always uses the canonical face
    t0 = solvers.perturb(th, rng, 10)
    r = solvers.solve("lm", X, p.u, K, t0)
    J, res = camera.jacobian(r.theta, X, K), camera.residuals(r.theta, X, p.u, K)
    s = rel.scores(r.theta, J, res)
    h = robust.solve("huber", X, p.u, K, t0)
    hs = rel.scores(h.theta, camera.jacobian(h.theta, X, K), camera.residuals(h.theta, X, p.u, K), h.weights)
    Js = J / np.linalg.norm(J, axis=0)
    S = Js.T @ Js
    lam, k, ok = rel.inverse_power(S)
    return (int(tune), yaw, int(vis), sigma, list(OUTLIERS).index(out), widen, trial, len(X), eye_width(p, th, sigma, rng),
            rotation_error_deg(r.theta[:3], th[:3]), rotation_error_deg(h.theta[:3], th[:3]), s["covariance"], hs["covariance"],
            s["noise"], s["kappa_scaled"], s["kappa_raw"], s["sigma_min"], rel.gershgorin(S)[0], lam, k, int(ok))


def threshold(score, bad, catch=CATCH):
    """Smallest threshold that still catches the given share of bad cases."""
    return float(np.quantile(np.asarray(score)[np.asarray(bad)], 1 - catch))


def bootstrap(fn, trial, n=400, seed=0):
    """95% interval, resampling whole trials because rows of a trial share the pose."""
    rng, ids, out = np.random.default_rng(seed), np.unique(trial), []
    rows = {t: np.flatnonzero(trial == t) for t in ids}
    for _ in range(n):
        v = fn(np.concatenate([rows[t] for t in rng.choice(ids, len(ids))]))
        if np.isfinite(v):
            out.append(v)
    return np.quantile(out, [0.025, 0.975]) if len(out) > n / 2 else (np.nan, np.nan)


def run(out=Path("results/A7")):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(tune, y, v, s, o, 0.0, t) for tune in (False, True) for y in YAWS for v in (False, True) for s in SIGMAS for o in OUTLIERS
            for t in range(TUNE_TRIALS if tune else TRIALS)]
    jobs += [(False, y, v, s, "none", w, t) for y in YAWS for v in (False, True) for s in SIGMAS[:3] for w in WIDEN for t in range(TRIALS)]
    with Pool() as pool:
        rows = pool.map(job, jobs, chunksize=40)
    _csv(out / "trials.csv", NAMES, rows)
    R = np.array(rows, float)
    c = {n: R[:, i] for i, n in enumerate(NAMES)}
    test, exact = c["tune"] == 0, c["widen"] == 0
    o = c["outliers"]
    G = {"no outliers": test & exact & (o == 0), "20% scattered": test & exact & (o == 1), "20% clustered": test & exact & (o == 2),
         "face 5% wider": test & (c["widen"] == 0.05), "face 10% wider": test & (c["widen"] == 0.10)}
    for s in SIGMAS:
        G[f"no outliers, {s:g} px"] = G["no outliers"] & (c["sigma"] == s)
    bad = {"ls": c["ls_err"] > BAD, "hu": c["hu_err"] > BAD}
    cov = {"ls": c["ls_cov"], "hu": c["hu_cov"]}
    tune = c["tune"] == 1
    thr = {f: threshold(cov[f][tune], bad[f][tune]) for f in ("ls", "hu")}
    FN = {"ls": "Least squares", "hu": "Huber"}

    def stats(f, g):
        m = np.flatnonzero(G[g])
        b, v = bad[f][m], cov[f][m]
        a = rel.auc(v, b)
        ci = bootstrap(lambda i: rel.auc(v[i], b[i]), c["trial"][m]) if 10 <= b.sum() <= len(b) - 10 else (np.nan, np.nan)
        flag = v > thr[f]
        return dict(n=len(m), bad=int(b.sum()), auc=a, lo=ci[0], hi=ci[1], caught=float(flag[b].mean()) if b.any() else np.nan,
                    rejected=float(flag[~b].mean()) if (~b).any() else np.nan, median=float(np.median(c[f + "_err"][m])), predicted=float(np.median(v)))

    ST = {(f, g): stats(f, g) for f in FN for g in G}
    num = lambda x, d=2: "–" if not np.isfinite(x) else f"{x:.{d}f}"
    pct = lambda x: "–" if not np.isfinite(x) else f"{x:.1%}"
    t1 = [[g, FN[f], f"{s['bad']} of {s['n']}", f"{s['median']:.2f}°", f"{s['predicted']:.2f}°", num(s["auc"], 3),
           f"{num(s['lo'])} to {num(s['hi'])}", pct(s["caught"]), pct(s["rejected"])] for g in G for f in FN for s in [ST[f, g]]]

    single = {}
    main = ("no outliers", "20% scattered", "20% clustered")
    for g in main + ("no outliers, 2 px", "no outliers, 4 px"):
        m = G[g]
        for n in SCORES:
            v = c["ls_cov"] if n == "covariance" else c[n]
            single[g, n] = rel.auc(oriented(n, v)[m], bad["ls"][m])
    t2 = [[SCORES[n][0], *(num(single[g, n], 3) for g in main + ("no outliers, 2 px", "no outliers, 4 px"))] for n in SCORES]

    def diff(g):
        m = np.flatnonzero(G[g])
        fn = lambda i: rel.auc(c["kappa_raw"][m][i], bad["ls"][m][i]) - rel.auc(c["kappa_scaled"][m][i], bad["ls"][m][i])
        return fn(np.arange(len(m))), bootstrap(fn, c["trial"][m])
    kd = {g: diff(g) for g in ("no outliers, 2 px", "no outliers, 4 px")}

    # Smallest eigenvalue: accuracy on every matrix, time on a sample of the same matrices.
    err = np.abs(c["ip"] / c["sigma_min"] ** 2 - 1)
    rng = np.random.default_rng(SEED)
    T = {k: [] for k in ("Gershgorin", "Inverse power, 2 starts", "Our Jacobi SVD", "LAPACK eigvalsh (reference)")}
    for _ in range(100):
        p = synthetic.generate(MODEL, K, rng, only_visible=bool(rng.integers(2)), sigma=1.0)
        J = camera.jacobian(p.theta, p.X, K)
        Js = J / np.linalg.norm(J, axis=0)
        for k, f in (("Gershgorin", lambda: rel.gershgorin(Js.T @ Js)), ("Inverse power, 2 starts", lambda: rel.inverse_power(Js.T @ Js)),
                     ("Our Jacobi SVD", lambda: linalg.svd(Js)), ("LAPACK eigvalsh (reference)", lambda: np.linalg.eigvalsh(Js.T @ Js))):
            a = perf_counter()
            for _ in range(3):
                f()
            T[k].append(1e6 * (perf_counter() - a) / 3)
    T = {k: float(np.median(v)) for k, v in T.items()}
    it = float(np.median(c["ip_iterations"]) / 2)
    t3 = [["Gershgorin", f"positive bound in {np.mean(c['gershgorin_low'] > 0):.1%} of cases", "–", f"{T['Gershgorin']:.0f} µs"],
          ["Inverse power, 2 starts", f"relative error: median {np.median(err):.0e}, worst {err.max():.0e}; not converged {np.mean(c['ip_ok'] == 0):.2%}",
           f"median {it:.0f} per start", f"{T['Inverse power, 2 starts']:.0f} µs"],
          ["Our Jacobi SVD", "reference for the error", "–", f"{T['Our Jacobi SVD']:.0f} µs"],
          ["LAPACK eigvalsh (reference)", "–", "–", f"{T['LAPACK eigvalsh (reference)']:.0f} µs"]]

    med = lambda n, y, v, s=None: float(np.median(c[n][G["no outliers"] & (c["yaw"] == y) & (c["visible_only"] == v) & ((c["sigma"] == s) if s else True)]))
    t4 = [[y, *(f"{med('kappa_scaled', y, v):.1f}" for v in (0, 1)), *(f"{med('ls_err', y, v, 2.0):.2f}°" for v in (0, 1)), f"{med('points', y, 1):.0f}"] for y in YAWS]

    clean = G["no outliers"]
    cal = {f: float(np.sqrt(np.mean((c[f + "_err"][clean] / cov[f][clean]) ** 2))) for f in FN}

    def draw_roc(plt):
        fig, axs = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True, constrained_layout=True)
        for ax, g in zip(axs, main):
            for f, color, dash in (("ls", "#3987e5", "-"), ("hu", "#d95926", "--")):
                if bad[f][G[g]].any():
                    fx, fy = rel.roc(cov[f][G[g]], bad[f][G[g]])
                    ax.plot(100 * fx, 100 * fy, color=color, ls=dash, lw=2, label=f"{FN[f]}, covariance angle")
            ax.plot([0, 100], [0, 100], color="#8d98a8", lw=1)
            ax.set(title=g, xlabel="good poses rejected (%)")
        axs[0].set_ylabel("bad poses caught (%)")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
        return fig

    def draw_yaw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for v, (label, color, dash) in enumerate((("all points", "#3987e5", "-"), ("visible points only", "#d95926", "--"))):
            axs[0].plot(YAWS, [med("kappa_scaled", y, v) for y in YAWS], ls=dash, color=color, label=label, lw=2)
            axs[1].plot(YAWS, [med("ls_err", y, v, 2.0) for y in YAWS], ls=dash, color=color, label=label, lw=2)
        axs[0].set(xlabel="yaw (deg)", ylabel="scaled kappa, median")
        axs[1].set(xlabel="yaw (deg)", ylabel="rotation error, median (deg), 2 px")
        for ax in axs:
            ax.set_ylim(0, None)
        axs[0].legend(frameon=False)
        return fig

    tabs = [report.table("Covariance angle, group by group", ["Group", "Fit", "Bad poses", "Median error", "Median predicted", "AUC", "95% interval", "Bad caught", "Good rejected"], t1,
                         f"Bad: error over {BAD:g}°. The threshold catches {CATCH:.0%} of the bad poses of a separate tuning set with equal shares of no, scattered and clustered outliers and no wrong face: "
                         f"{thr['ls']:.2f}° for least squares, {thr['hu']:.2f}° for Huber. Intervals resample whole trials and are left out with fewer than 10 bad or good poses."),
            report.table("Single scores, least squares, area under the ROC curve", ["Score", *main, "No outliers, 2 px", "No outliers, 4 px"], t2, "0.5 is chance. Outlier groups have few good poses for least squares."),
            report.table("Smallest eigenvalue of the scaled JᵀJ", ["Method", "Accuracy", "Iterations", "Time"], t3, "Times over 100 matrices like those of the experiment, with the cost of forming JᵀJ."),
            report.table("Yaw and hidden points", ["Yaw", "Scaled kappa, all", "Scaled kappa, visible", "Error at 2 px, all", "Error at 2 px, visible", "Visible points"], t4, "Medians without outliers.")]
    for t in tabs:
        print("\n##", t["title"], t["note"])
        for r in t["rows"]:
            print("  ".join(r))
    print("calibration", cal, "kappa raw - scaled", kd, "thr", thr)
    d = dict(ST=ST, single=single, thr=thr, T=T, it=it, err=err, gpos=float(np.mean(c["gershgorin_low"] > 0)), cal=cal, kd=kd, med=med, G=G)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs, recommendation=RECOMMENDATION,
                figures=[report.figure(out, "roc", "Catching bad poses with the covariance angle", "Each fit is judged on its own errors.", draw_roc),
                         report.figure(out, "yaw", "What turning the head does", "No outliers.", draw_yaw)])


RECOMMENDATION = ("Huber with the covariance angle is the better pair, to be read as a local uncertainty that assumes the right face, camera and noise. "
                  "Its ranking of poses is good, but no fixed threshold is safe: it must be tuned on the conditions of use.")


def claims(d):
    ST, sg = d["ST"], d["single"]
    s, k = "20% scattered", "20% clustered"
    n, w = "no outliers", "face 10% wider"
    n4 = "no outliers, 4 px"
    return [
        ("With outliers the covariance of a Huber fit ranks poses well (AUC {a:.3f} scattered, {b:.3f} clustered), that of least squares poorly ({c:.3f}, {e:.3f}), as predicted.",
         {"a": ST["hu", s]["auc"], "b": ST["hu", k]["auc"], "c": ST["ls", s]["auc"], "e": ST["ls", k]["auc"]},
         min(ST["hu", s]["auc"], ST["hu", k]["auc"]) > 0.85 and max(ST["ls", s]["auc"], ST["ls", k]["auc"]) < 0.85),
        ("Huber also leaves fewer bad poses: {a} against {b} of {t} (scattered), {c} against {e} (clustered); without outliers it has slightly more, {f} against {g}.",
         {"a": ST["hu", s]["bad"], "b": ST["ls", s]["bad"], "t": ST["hu", s]["n"], "c": ST["hu", k]["bad"], "e": ST["ls", k]["bad"], "f": ST["hu", n]["bad"], "g": ST["ls", n]["bad"]},
         ST["hu", s]["bad"] < ST["ls", s]["bad"] / 3 and ST["hu", k]["bad"] < ST["ls", k]["bad"] and ST["hu", n]["bad"] >= ST["ls", n]["bad"]),
        ("One threshold does not transfer, as predicted: tuned to catch 95% of bad poses, it rejects {a:.0%} of good least squares poses with scattered outliers, and {b:.0%} of good Huber poses at 4 px against {c:.0%} over all clean poses.",
         {"a": ST["ls", s]["rejected"], "b": ST["hu", n4]["rejected"], "c": ST["hu", n]["rejected"]}, ST["ls", s]["rejected"] > 0.5 and ST["hu", n4]["rejected"] > 0.5),
        ("A wrong face breaks the threshold rather than the ranking, against the prediction: with a face 10% wider the AUC stays {a:.3f} (least squares) and {b:.3f} (Huber), but the threshold catches {c:.0%} and {e:.0%} of only {f} and {g} bad poses.",
         {"a": ST["ls", w]["auc"], "b": ST["hu", w]["auc"], "c": ST["ls", w]["caught"], "e": ST["hu", w]["caught"], "f": ST["ls", w]["bad"], "g": ST["hu", w]["bad"]},
         min(ST["ls", w]["auc"], ST["hu", w]["auc"]) > 0.8 and ST["hu", w]["caught"] < 0.7 and ST["ls", w]["caught"] < 0.3),
        ("The median predicted angle barely reflects the wrong face: {a:.2f} degrees predicted against {b:.2f} actual (Huber, 10% wider).",
         {"a": ST["hu", w]["predicted"], "b": ST["hu", w]["median"]}, ST["hu", w]["median"] > 1.8 * ST["hu", w]["predicted"]),
        ("Without outliers the covariance angle (AUC {a:.3f}) is ahead of residual scale ({b:.3f}), scaled kappa ({c:.3f}), raw kappa ({e:.3f}) and eye width ({f:.3f}).",
         {"a": sg[n, "covariance"], "b": sg[n, "noise"], "c": sg[n, "kappa_scaled"], "e": sg[n, "kappa_raw"], "f": sg[n, "eye"]},
         all(sg[n, "covariance"] > sg[n, x] for x in SCORES if x != "covariance")),
        ("At 4 px raw and scaled kappa cannot be told apart (AUC difference {a:.3f}, 95% interval {b:.3f} to {c:.3f}); at 2 px only {e} poses are bad, too few to compare.",
         {"a": d["kd"][n4][0], "b": d["kd"][n4][1][0], "c": d["kd"][n4][1][1], "e": ST["ls", "no outliers, 2 px"]["bad"]},
         d["kd"][n4][1][0] < 0 < d["kd"][n4][1][1] and ST["ls", "no outliers, 2 px"]["bad"] < 10),
        ("With all points the median scaled kappa stays near {a:.1f} (yaw 0) and {b:.1f} (yaw 90); with visible points only it reaches {c:.1f}.",
         {"a": d["med"]("kappa_scaled", 0, 0), "b": d["med"]("kappa_scaled", 90, 0), "c": d["med"]("kappa_scaled", 90, 1)},
         d["med"]("kappa_scaled", 90, 1) > 1.3 * d["med"]("kappa_scaled", 90, 0)),
        ("Inverse power takes a median of {a:.0f} iterations per start, slightly over the predicted 20, and is only {b:.1f} times faster than our SVD; LAPACK is far faster than both. Worst relative error {c:.0e}.",
         {"a": d["it"], "b": d["T"]["Our Jacobi SVD"] / d["T"]["Inverse power, 2 starts"], "c": d["err"].max()}, 15 < d["it"] < 30 and d["T"]["LAPACK eigvalsh (reference)"] < 0.2 * d["T"]["Inverse power, 2 starts"] and d["err"].max() < 1e-4),
        ("Gershgorin's lower bound is positive in {a:.0%} of cases.", {"a": d["gpos"]}, d["gpos"] < 0.05)]
