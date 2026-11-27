"""Local UI. All the math stays in nmproj. Start: uvicorn app.server:app"""
import os
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles

from nmproj.experiments import a6 as a6exp, a7 as a7exp
from nmproj.methods import dlt, index, interp, lsq, montecarlo, ode, reliability, robust, smooth, solvers, tridiag
from nmproj.problems import camera, face_model, motion, sigillum, signal, synthetic

# The Sigillum sessions hold behavioral data of real people (angles and labels, no names). The app serves them only when asked
# explicitly, so that a demonstration or a shared screen uses synthetic data by default.
PRIVATE = os.environ.get("NMPROJ_PRIVATE") == "1"


def _sessions():
    """The session files, or a reason why they are not served."""
    if not PRIVATE:
        return None, {"private_off": True}
    files = sigillum.session_files()
    return (files, None) if files else (None, {"missing_data": True})
from nmproj.problems.metrics import rotation_error_deg, translation_error

ROOT = Path(__file__).parents[1]
(ROOT / "results").mkdir(exist_ok=True)
app = FastAPI()
MODEL, K = face_model.load(), camera.default_intrinsics()


@app.get("/api/model")
def model():
    return {"vertices": MODEL.vertices.tolist(), "faces": MODEL.faces.tolist()}


@app.get("/api/a1")
def a1(yaw: float = Query(0, ge=-90, le=90), pitch: float = Query(0, ge=-40, le=40),
       roll: float = Query(0, ge=-30, le=30), distance: float = Query(60, ge=40, le=100),
       sigma: float = Query(0, ge=0, le=4), outliers: float = Query(0, ge=0, le=0.5),
       mode: Literal["scattered", "clustered"] = "scattered",
       subset: Literal["small", "medium", "large"] = "medium",
       only_visible: bool = False, seed: int = Query(0, ge=0)):
    theta = np.r_[synthetic.euler_to_rotvec(yaw, pitch, roll), 0, 0, distance]
    p = synthetic.generate(MODEL, K, np.random.default_rng(seed), theta, subset, only_visible,
                           sigma, outliers, mode)
    P = camera.transform(theta, MODEL.vertices)
    r = camera.residuals(theta, p.X, p.u, K)
    return {"theta": theta.tolist(), "pose_vertices": P.tolist(),
            "mesh2d": camera.project(theta, MODEL.vertices, K).tolist(),
            "observed": p.u.tolist(), "exact": camera.project(theta, p.X, K).tolist(),
            "points3d": camera.transform(theta, p.X).tolist(),
            "outlier": p.is_outlier.tolist(), "n": len(p.ids),
            "cost": 0.5 * float(r @ r), "width": 640, "height": 480, "focal": float(K[0, 0]),
            "center": [float(K[0, 2]), float(K[1, 2])]}


@app.get("/api/a2")
def a2(yaw: float = Query(0, ge=-90, le=90), pitch: float = Query(0, ge=-40, le=40),
       roll: float = Query(0, ge=-30, le=30), distance: float = Query(60, ge=40, le=100),
       sigma: float = Query(0, ge=0, le=4),
       subset: Literal["small", "medium", "large"] = "medium",
       seed: int = Query(0, ge=0)):
    theta = np.r_[synthetic.euler_to_rotvec(yaw, pitch, roll), 0, 0, distance]
    p = synthetic.generate(MODEL, K, np.random.default_rng(seed), theta, subset, sigma=sigma)
    out = []
    for name in dlt.VARIANTS:
        e = dlt.solve(p.X, p.u, K, name)
        in_front = bool((camera.transform(e.theta, MODEL.vertices)[:, 2] > 1).all())
        out.append({"id": name, "kappa": float(e.kappa),
                    "singular_values": e.singular_values.tolist(),
                    "rotation_error": rotation_error_deg(e.theta[:3], theta[:3]),
                    "translation_error": translation_error(e.theta[3:], theta[3:]),
                    "mesh2d": camera.project(e.theta, MODEL.vertices, K).tolist() if in_front else None})
    return {"variants": out, "observed": p.u.tolist(), "width": 640, "height": 480}


@app.get("/api/a3")
def a3(family: Literal["telephoto", "collinear"] = "collinear",
       log_distance: float = Query(1.8, ge=1.6, le=8), log_width: float = Query(0, ge=-8, le=0),
       depth: float = Query(0, ge=0, le=1),
       start: float = Query(2, ge=0.1, le=10), sigma: float = Query(0, ge=0, le=4),
       subset: Literal["small", "medium", "large"] = "medium", seed: int = Query(0, ge=0)):
    rng = np.random.default_rng(seed)
    if family == "telephoto":
        p = synthetic.telephoto(MODEL, rng, subset, depth, 10.0**log_distance, sigma)
    else:
        p = synthetic.collinear(MODEL, rng, subset, 10.0**log_width, sigma=sigma)
    w = rng.standard_normal(3)
    th = p.theta + np.r_[np.radians(start) * w / np.linalg.norm(w), 0, 0, 0]
    J, r = camera.jacobian(th, p.X, p.K), camera.residuals(th, p.X, p.u, p.K)
    D = np.linalg.norm(J, axis=0)
    ref = lsq.exact(J, r)
    out = []
    for name, f in lsq.METHODS.items():
        try:
            err = float(np.linalg.norm(D * (f(J, r) - ref)) / np.linalg.norm(D * ref))
        except np.linalg.LinAlgError:
            err = None
        out.append({"id": name, "error": err})
    return {"methods": out, "kappa": lsq.kappa(J), "kappa_scaled": lsq.scaled_kappa(J),
            "residual_ratio": float(np.linalg.norm(J @ ref + r) / np.linalg.norm(J @ ref)),
            "observed": p.u.tolist(), "width": 640, "height": 480}


def _mesh(theta):
    if not np.isfinite(theta).all() or camera.transform(theta, MODEL.vertices)[:, 2].min() < 1:
        return None
    return np.round(camera.project(theta, MODEL.vertices, K), 1).tolist()


@app.get("/api/a4")
def a4(yaw: float = Query(0, ge=-90, le=90), distance: float = Query(60, ge=40, le=100),
       start: float = Query(30, ge=1, le=170), sigma: float = Query(0, ge=0, le=4),
       outliers: float = Query(0, ge=0, le=0.5), subset: Literal["small", "medium", "large"] = "medium",
       seed: int = Query(0, ge=0)):
    rng = np.random.default_rng(seed)
    theta = np.r_[synthetic.euler_to_rotvec(yaw, 0, 0), 0, 0, distance]
    p = synthetic.generate(MODEL, K, rng, theta, subset, sigma=sigma, outlier_fraction=outliers)
    t0, N, out = solvers.perturb(theta, rng, start), 60, []
    for name in solvers.SOLVERS:
        r = solvers.solve(name, p.X, p.u, K, t0)
        T = r.history["theta"]
        frames = [_mesh(T[k]) for k in range(min(N, len(T) - 1) + 1)]
        if r.status == "diverged":
            frames.append(None)
        out.append({"id": name, "status": r.status, "iterations": r.iterations, "n_f": r.n_f, "n_j": r.n_j,
                    "final_error": rotation_error_deg(r.theta[:3], theta[:3]) if np.isfinite(r.theta).all() else None,
                    "error": [rotation_error_deg(t[:3], theta[:3]) for t in T[:201]],
                    "grad": r.history["grad"][:201], "F": r.history["F"][:201], "frames": frames})
    return {"solvers": out, "observed": p.u.tolist(), "outlier": p.is_outlier.tolist(), "frames": N}


@app.get("/api/a5")
def a5(yaw: float = Query(0, ge=-90, le=90), outliers: float = Query(0.2, ge=0, le=0.5),
       mode: Literal["scattered", "clustered"] = "scattered", sigma: float = Query(1, ge=0, le=4),
       start: float = Query(10, ge=0, le=60), subset: Literal["small", "medium", "large"] = "medium",
       seed: int = Query(0, ge=0)):
    rng = np.random.default_rng(seed)
    theta = np.r_[synthetic.euler_to_rotvec(yaw, 0, 0), 0, 0, 60.0]
    p = synthetic.generate(MODEL, K, rng, theta, subset, sigma=sigma, outlier_fraction=outliers, outlier_mode=mode)
    t0, out = solvers.perturb(theta, rng, start), []
    for loss in ("ls", "huber", "tukey"):
        r = robust.solve(loss, p.X, p.u, K, t0)
        out.append({"id": loss, "mesh2d": _mesh(r.theta), "weights": r.weights.tolist(), "scale": r.scale,
                    "error": rotation_error_deg(r.theta[:3], theta[:3]), "iterations": r.iterations, "passes": r.passes,
                    "converged": r.converged})
    return {"losses": out, "observed": p.u.tolist(), "outlier": p.is_outlier.tolist()}


@app.get("/api/a6")
def a6(speed: float = Query(60, ge=5, le=800), sigma: float = Query(1, ge=0, le=4), gap: bool = False,
       subset: Literal["small", "medium", "large"] = "medium", seed: int = Query(0, ge=0)):
    rng = np.random.default_rng(seed)
    t, poses, yaw = motion.trajectory(rng, speed, 80)
    probs = [synthetic.generate(MODEL, K, rng, th, subset, sigma=sigma) for th in poses]
    refs = [solvers.solve("lm", p.X, p.u, K, p.theta).theta for p in probs]
    keep = np.ones(80, bool)
    if gap:
        keep[35:35 + a6exp.GAP] = False
    out = []
    for start in a6exp.STYLE:
        it, failed = [None] * 80, [None] * 80
        for rec in a6exp.track(start, probs, refs, keep):
            it[rec[0]], failed[rec[0]] = rec[1], rec[3]
        ok = [v for v in it if v is not None]
        out.append({"id": start, "iterations": it, "failures": int(sum(f for f in failed if f)),
                    "mean": float(np.mean(ok)), "max": int(max(ok))})
    return {"t": t.tolist(), "yaw": [y if k else None for y, k in zip(yaw.tolist(), keep)], "starts": out}


@app.get("/api/a7")
def a7(yaw: float = Query(0, ge=-90, le=90), distance: float = Query(60, ge=40, le=100), only_visible: bool = False,
       sigma: float = Query(1, ge=0, le=4), outliers: float = Query(0, ge=0, le=0.5),
       subset: Literal["small", "medium", "large"] = "medium", seed: int = Query(0, ge=0)):
    """One pose, repeated with fresh noise, plus the scores along the yaw axis."""
    def fit(angle, rng):
        th = np.r_[synthetic.euler_to_rotvec(angle, 0, 0), 0, 0, distance]
        p = synthetic.generate(MODEL, K, rng, th, subset, only_visible, sigma, outliers)
        if len(p.X) < 4:
            return None
        r = solvers.solve("lm", p.X, p.u, K, th)
        J, res = camera.jacobian(r.theta, p.X, K), camera.residuals(r.theta, p.X, p.u, K)
        try:
            s = reliability.scores(r.theta, J, res)
        except np.linalg.LinAlgError:
            return None
        return r, p, J, s, rotation_error_deg(r.theta[:3], th[:3]), a7exp.eye_width(p, th, sigma, rng)

    rng = np.random.default_rng(seed)
    f = fit(yaw, rng)
    if f is None:
        return {"enough": False}
    r, p, J, s, e, eye = f
    reps = [x for x in (fit(yaw, rng) for _ in range(60)) if x is not None]
    Js = J / np.linalg.norm(J, axis=0)
    S = Js.T @ Js
    lam, k, _ = reliability.inverse_power(S)
    sweep = []
    for a in range(-90, 91, 6):
        g = fit(a, np.random.default_rng([seed, a + 90]))
        sweep.append(None if g is None else {"kappa_scaled": g[3]["kappa_scaled"], "kappa_raw": g[3]["kappa_raw"],
                                             "covariance": g[3]["covariance"], "error": g[4], "eye": g[5], "n": len(g[1].X)})
    return {"enough": True, "n": len(p.X), "error": e, "eye": eye, "scores": s, "mesh2d": _mesh(r.theta),
            "observed": p.u.tolist(), "outlier": p.is_outlier.tolist(),
            "errors": [x[4] for x in reps], "predicted": [x[3]["covariance"] for x in reps],
            "gershgorin": reliability.gershgorin(S)[0], "lambda_min": lam, "iterations": k,
            "yaws": list(range(-90, 91, 6)), "sweep": sweep}


def _series(a):
    return [None if not np.isfinite(v) else float(v) for v in a]


@app.get("/api/b1")
def b1(source: Literal["synthetic", "sigillum"] = "synthetic", duration: float = Query(30, ge=5, le=60),
       sigma: float = Query(0.4, ge=0, le=4), gap_rate: float = Query(0.1, ge=0, le=1), max_gap: float = Query(1, ge=0.1, le=10),
       session: int = Query(0, ge=0, le=200), start: float = Query(0, ge=0), seed: int = Query(0, ge=0)):
    if source == "synthetic":
        rng = np.random.default_rng(seed)
        r = signal.record(rng, signal.make_truth(rng, duration), duration, sigma, gap_rate, max_gap)
        return {"t": r.t.tolist(), "x": _series(r.x), "truth": r.truth(r.t).tolist(), "stored": None, "missing": float(1 - r.valid.mean())}
    files, why = _sessions()
    if why:
        return why
    try:
        segs = sigillum.load(session % len(files))
    except sigillum.SessionError as e:
        return {"unreadable": str(e)}
    seg = max(segs, key=lambda g: len(g.t))
    m = (seg.t >= start) & (seg.t <= start + duration)
    if m.sum() < 2:
        return {"empty": True, "length": float(seg.t[-1]), "sessions": len(files)}
    return {"t": seg.t[m].tolist(), "x": _series(sigillum.undo_ema(seg)[m]), "truth": None, "stored": _series(seg.yaw[m]),
            "missing": float(1 - seg.valid[m].mean()), "labels": seg.label[m].tolist(), "length": float(seg.t[-1]), "sessions": len(files)}


@app.get("/api/b2")
def b2(nodes: Literal["uniform", "jitter", "gap in the middle", "gap at the end"] = "jitter", ends: Literal["natural", "not-a-knot"] = "natural",
       n: int = Query(100, ge=6, le=400), omega: float = Query(1.07, gt=0, lt=2), seed: int = Query(0, ge=0)):
    from nmproj.experiments.b2 import times
    rng = np.random.default_rng(seed)
    t = times(nodes, n, rng)
    y = signal.make_truth(rng, t[-1])(t) + 0.4 * rng.standard_normal(n)
    a, b, c, d = tridiag.spline_system(t, y, ends)
    M = tridiag.moments(t, tridiag.thomas(a, b, c, d), ends)
    tt = np.linspace(t[0], t[-1], 800)
    res = {k: f(a, b, c, d, tol=1e-15, max_iter=200).residuals for k, f in (("jacobi", tridiag.jacobi), ("gauss_seidel", tridiag.gauss_seidel),
                                                                          ("sor", lambda *z, **kw: tridiag.sor(*z, omega=omega, **kw)))}
    rad = tridiag.radii(a, b, c, omega) if len(b) <= 400 else {}
    return {"t": t.tolist(), "y": y.tolist(), "tt": tt.tolist(), "spline": tridiag.evaluate(t, y, M, tt).tolist(), "residuals": res,
            "rho_jacobi": rad.get("jacobi"), "rho_sor_numpy": rad.get("sor"), "young": float(tridiag.optimal_omega(rad["jacobi"])) if rad else None,
            "gershgorin": tridiag.gershgorin_jacobi(a, b, c), "gs_bound": tridiag.gauss_seidel_bound(a, b, c)}


@app.get("/api/b3")
def b3(duration: float = Query(0.7, ge=0.05, le=5), sigma: float = Query(0.4, ge=0, le=4), seed: int = Query(0, ge=0)):
    rng = np.random.default_rng(seed)
    truth = signal.make_truth(rng, 12)
    r = signal.record(rng, truth, 12, sigma, 0)
    s = 6 - duration / 2
    valid = ~((r.t > s) & (r.t < s + duration))
    if valid.all():
        valid[np.argmin(np.abs(r.t - 6))] = False
    m = (r.t > s - 1.5) & (r.t < s + duration + 1.5)
    tt = np.linspace(r.t[m][0], r.t[m][-1], 600)
    out = {}
    for meth in interp.METHODS:
        f = interp.fill(r.t, r.x, valid, meth)
        e = f[~valid] - truth(r.t[~valid])
        out[meth] = {"values": [float(v) if not ok else None for v, ok in zip(f[m], valid[m])], "rmse": float(np.sqrt(np.mean(e**2)))}
    return {"t": r.t[m].tolist(), "x": [float(v) if ok else None for v, ok in zip(r.x[m], valid[m])], "removed": [float(v) if not ok else None for v, ok in zip(r.x[m], valid[m])],
            "tt": tt.tolist(), "truth": truth(tt).tolist(), "methods": out}


@app.get("/api/b4")
def b4(tau: float = Query(0.092, ge=0.01, le=1), sigma: float = Query(0.4, ge=0, le=4), hole: bool = False, restart: bool = False,
       width: float = Query(0.4, ge=0.15, le=2), degree: int = Query(2, ge=1, le=4), causal: bool = False, seed: int = Query(0, ge=0)):
    rng = np.random.default_rng(seed)
    truth = signal.make_truth(rng, 12)
    r = signal.record(rng, truth, 12, sigma, 0)
    x = r.x.copy()
    if hole:
        x[(r.t > 5.5) & (r.t < 6.5)] = np.nan
    ys = {m: ode.run(m, r.t, x, tau, restart_after=0.5 if restart else None) for m in ode.METHODS}
    ys["smoothing"] = smooth.smooth(r.t, x, width, degree, causal)
    clip = lambda a: [None if not np.isfinite(v) else float(np.clip(v, -90, 90)) for v in a]
    stats = {}
    for k, y in ys.items():
        ok = np.isfinite(y) & (r.t > 1)
        stats[k] = {"rmse": float(np.sqrt(np.mean((y[ok] - truth(r.t[ok])) ** 2))) if ok.any() else None,
                    "delay": smooth.delay(r.t, truth, np.where(r.t > 1, y, np.nan)) if ok.sum() > 10 else None}
    return {"t": r.t.tolist(), "x": clip(x), "truth": truth(r.t).tolist(), "y": {k: clip(v) for k, v in ys.items()}, "stats": stats,
            "z": [float(v) for v in np.linspace(0, 4, 200)], "R": {m: ode.stability(m, -np.linspace(0, 4, 200)).tolist() for m in ode.METHODS[:-1]},
            "h_over_tau": float(np.median(np.diff(r.t)) / tau)}


@app.get("/api/b5")
def b5(sigma: float = Query(0.4, ge=0, le=4), lost: float = Query(0.15, ge=0, le=0.5), seed: int = Query(0, ge=0)):
    from nmproj.experiments.b5 import behavior_gaps, truth_rate
    rng = np.random.default_rng(seed)
    truth = signal.make_truth(rng, 30, spread=35)
    r = signal.record(rng, truth, 30, 0.0, 0)
    gaps = behavior_gaps(rng, truth(r.t), p_on=lost) if lost > 0 else np.zeros(len(r.t), bool)
    x = truth(r.t) + sigma * rng.standard_normal(len(r.t))
    xg = np.where(gaps, np.nan, x)
    rates = {f"{rule}": index.rate(r.t, x, rule) for rule in ("trapezoid", "simpson", "romberg", "adaptive")}
    rates.update({f"gaps {g}": index.rate(r.t, xg, "trapezoid", g) for g in ("ignore", "linear", "away")})
    return {"t": r.t.tolist(), "x": [None if not np.isfinite(v) else float(v) for v in xg], "truth": truth(r.t).tolist(),
            "away": index.away(truth(r.t)).tolist(), "true_rate": truth_rate(truth, r.t[0], r.t[-1]), "rates": rates, "missing": float(gaps.mean())}


@app.get("/api/b6")
def b6(sigma: float = Query(0.4, ge=0.05, le=4), n: int = Query(1024, ge=16, le=16384), kind: Literal["plain", "antithetic", "halton"] = "plain",
       seed: int = Query(0, ge=0)):
    from nmproj.experiments.b6 import rates
    rng = np.random.default_rng(seed)
    truth = signal.make_truth(np.random.default_rng(7), 10, spread=30)
    r = signal.record(np.random.default_rng(7), truth, 10, 0.0, 0)
    v = rates(r.t, truth(r.t), montecarlo.normals(kind, n, len(r.t), rng), sigma)
    ref = rates(r.t, truth(r.t), montecarlo.normals("antithetic", 2**15, len(r.t), np.random.default_rng(1)), sigma)
    hist, edges = np.histogram(100 * v, bins=30)
    return {"estimate": float(v.mean()), "reference": float(ref.mean()), "sd": float(v.std()), "dimension": len(r.t),
            "hist": hist.tolist(), "edges": edges.tolist(), "noise_free": float(rates(r.t, truth(r.t), np.zeros((1, len(r.t))), 0)[0])}


@app.get("/api/b7")
def b7(session: int = Query(0, ge=0, le=500)):
    from nmproj.experiments import b7 as b7exp
    files, why = _sessions()
    if why:
        return why
    try:
        segs = sigillum.load(session % len(files))
    except sigillum.SessionError as e:
        return {"unreadable": str(e)}
    seg = max(segs, key=lambda g: len(g.t))
    rest = float(np.nanmedian(np.concatenate([g.pitch for g in segs])))
    raw, pdev = sigillum.undo_ema(seg), sigillum.undo_ema(seg, "pitch") - rest
    runs = []
    for lab, a, b in sigillum.label_runs(seg):
        t = seg.t[a:b]
        s = b7exp.scores(t, seg.yaw[a:b], raw[a:b], pdev[a:b]) if np.isfinite(seg.yaw[a:b]).sum() >= 4 else {k: None for k in ("a", "b", "c", "d", "e")}
        runs.append({"label": lab, "start": float(t[0]), "end": float(t[-1]), **{k: (None if s[k] is None or not np.isfinite(s[k]) else float(s[k])) for k in ("a", "b", "c", "d", "e")}})
    step = max(1, len(seg.t) // 3000)
    sl = slice(None, None, step)
    return {"sessions": len(files), "t": seg.t[sl].tolist(), "yaw": _series(raw[sl]), "pitch": _series(pdev[sl]), "labels": seg.label[sl].tolist(), "runs": runs}


app.mount("/results", StaticFiles(directory=ROOT / "results"), name="results")
app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="static")
