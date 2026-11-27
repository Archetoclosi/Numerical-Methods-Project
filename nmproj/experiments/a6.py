"""A6: where LM starts from on a video: DLT, previous pose, fixed frontal pose."""
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from ..methods import dlt, solvers
from ..problems import camera, face_model, motion, synthetic
from ..problems.metrics import rotation_error_deg
from . import report
from .a4 import _csv, _flat

SEED, TRIALS, FRAMES = 20261130, 20, 100
SPEEDS = (20, 60, 200, 400, 600)
STYLE = {"dlt": ("DLT", "#3987e5", "-"), "warm": ("Previous pose", "#d95926", "--"), "fixed": ("Fixed frontal pose", "#199e70", ":")}
FIXED = np.r_[np.zeros(5), 60.0]
FAIL_DEG = 0.1
GAP = 8  # frames, about 0.5 s
MODEL, K = face_model.load(), camera.default_intrinsics()
PREDICTION = ("Warm start needs fewer LM iterations than the DLT only for slow motion. It always wins on total time, because the DLT costs much more "
              "than LM. The fixed start works with more iterations. With 6 points the DLT fails often and the warm start does not. After 0.5 s of "
              "lost frames the warm start needs more iterations but does not fail.")


def track(start, problems, refs, keep):
    """One pass over the frames; returns per-frame (frame, iterations, evaluations, failed, start ms, total ms)."""
    prev, out = None, []
    for k, p in enumerate(problems):
        if not keep[k]:
            continue
        a = perf_counter()
        if start == "dlt" or (start == "warm" and prev is None):
            t0 = dlt.solve(p.X, p.u, K, "calibrated_hartley").theta
            if camera.transform(t0, p.X)[:, 2].min() < 5:
                t0 = FIXED
        else:
            t0 = prev if start == "warm" else FIXED
        b = perf_counter()
        r = solvers.solve("lm", p.X, p.u, K, t0)
        c = perf_counter()
        prev = r.theta if r.status != "diverged" else None
        failed = rotation_error_deg(r.theta[:3], refs[k][:3]) > FAIL_DEG
        out.append((k, r.iterations, r.n_f + r.n_j, int(failed), 1e3 * (b - a), 1e3 * (c - a)))
    return out


def job(j):
    subset, speed, gap, trial = j
    rng = np.random.default_rng([SEED, trial])
    _, poses, _ = motion.trajectory(rng, speed, FRAMES)
    probs = [synthetic.generate(MODEL, K, rng, th, subset, sigma=1.0) for th in poses]
    refs = [solvers.solve("lm", p.X, p.u, K, p.theta).theta for p in probs]
    keep = np.ones(FRAMES, bool)
    if gap:
        for s in (30, 60, 85):
            keep[s:s + GAP] = False
    out = []
    for start in STYLE:
        prev_k = None
        for rec in track(start, probs, refs, keep):
            after = prev_k is not None and rec[0] - prev_k > 1
            out.append((subset, speed, int(gap), trial, start, int(after), *rec))
            prev_k = rec[0]
    return out


def hard_job(j):
    """Independent frames far from the fixed start: wide yaw, any distance, off axis."""
    subset, trial = j
    rng = np.random.default_rng([SEED + 1, trial])
    z = rng.uniform(40, 100)
    th = np.r_[synthetic.euler_to_rotvec(rng.uniform(-85, 85), rng.uniform(-40, 40), rng.uniform(-30, 30)), z * rng.uniform(-.2, .2), z * rng.uniform(-.15, .15), z]
    p = synthetic.generate(MODEL, K, rng, th, subset, sigma=1.0)
    ref = solvers.solve("lm", p.X, p.u, K, th)
    r = solvers.solve("lm", p.X, p.u, K, FIXED)
    return subset, int(rotation_error_deg(r.theta[:3], ref.theta[:3]) > FAIL_DEG), r.iterations


def dlt_lapack(p):
    """Our DLT with the SVD of LAPACK, for timing only."""
    ours = dlt.linalg.svd
    dlt.linalg.svd = lambda A: np.linalg.svd(A, full_matrices=False)
    try:
        return dlt.solve(p.X, p.u, K, "calibrated_hartley").theta
    finally:
        dlt.linalg.svd = ours


def run(out=Path("results/A6")):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, v, g, t) for s in ("medium", "small") for v in SPEEDS for g in (False, True) for t in range(TRIALS)]
    with Pool() as pool:
        rows = _flat(pool.map(job, jobs, chunksize=4))
    # Times again in one process: parallel runs disturb each other.
    timing = {s: [] for s in STYLE}
    part = {s: [] for s in STYLE}
    for trial in range(3):
        for r in job(("medium", 60, False, 1000 + trial)):
            timing[r[4]].append(r[-1])
            part[r[4]].append(r[-2])
    with Pool() as pool:
        hard = pool.map(hard_job, [(sub, t) for sub in ("medium", "small") for t in range(2000)], chunksize=50)
    hf = lambda sub: float(np.mean([r[1] for r in hard if r[0] == sub]))
    hi = lambda sub: float(np.mean([r[2] for r in hard if r[0] == sub]))
    lap = []
    for trial in range(3):
        rng = np.random.default_rng([SEED, 1000 + trial])
        for th in motion.trajectory(rng, 60, FRAMES)[1]:
            p = synthetic.generate(MODEL, K, rng, th, "medium", sigma=1.0)
            a = perf_counter()
            t0 = dlt_lapack(p)
            b = perf_counter()
            solvers.solve("lm", p.X, p.u, K, t0)
            lap.append((1e3 * (b - a), 1e3 * (perf_counter() - a)))
    lap = np.median(lap, axis=0)
    _csv(out / "frames.csv", ["subset", "speed", "gaps", "trial", "start", "after_gap", "frame", "iterations", "evaluations", "failed", "start_ms", "total_ms"], rows)
    A = {}
    for r in rows:
        A.setdefault((r[0], r[1], r[2], r[4], r[5]), []).append(r[6:])
    A = {k: np.array(v, float) for k, v in A.items()}
    it = lambda sub, v, s, g=0, a=0: float(np.mean(A[sub, v, g, s, a][:, 1]))
    fail = lambda sub, v, s, g=0, a=0: float(np.mean(A[sub, v, g, s, a][:, 3]))

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for ax, sub in zip(axs, ("medium", "small")):
            for s, (label, color, dash) in STYLE.items():
                ax.semilogx(SPEEDS, [it(sub, v, s) for v in SPEEDS], ls=dash, color=color, label=label, lw=2)
            ax.set(title=f"{len(MODEL.landmark_sets[sub])} points", xlabel="peak speed (deg/s)")
            ax.set_xticks(SPEEDS, [str(v) for v in SPEEDS])
            ax.minorticks_off()
        axs[0].set_ylabel("LM iterations per frame, mean")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        return fig

    N = {s: v[0] for s, v in STYLE.items()}
    t1 = [[len(MODEL.landmark_sets[sub]), v, N[s], f"{it(sub, v, s):.2f}", f"{fail(sub, v, s):.2%}", f"{it(sub, v, s, 1, 1):.2f}", f"{fail(sub, v, s, 1, 1):.2%}"]
          for sub in ("medium", "small") for v in SPEEDS for s in STYLE]
    t2 = [[N[s], f"{np.median(part[s]):.2f} ms", f"{np.median(timing[s]):.2f} ms"] for s in STYLE]
    t2.append(["DLT with LAPACK SVD (reference)", f"{lap[0]:.2f} ms", f"{lap[1]:.2f} ms"])
    t3 = [[len(MODEL.landmark_sets[sub]), f"{hf(sub):.2%}", f"{hi(sub):.1f}"] for sub in ("medium", "small")]
    for r in t1 + t2 + t3:
        print("  ".join(map(str, r)))
    tabs = [report.table("Iterations and failures", ["Points", "Peak speed, deg/s", "Start", "Iterations", "Failures", "Iterations after a 0.5 s gap", "Failures after it"], t1,
                         f"{TRIALS} motions of {FRAMES} frames per case, noise 1 px. Failure: more than {FAIL_DEG:g} degrees from the minimizer."),
            report.table("Time per frame, 30 points", ["Start", "Computing the start", "Total with LM"], t2, "Median, one process, our Python code.")]
    tabs.append(report.table("Fixed start on hard independent frames", ["Points", "Failures", "Iterations"], t3, "2000 frames: yaw up to 85 degrees, 40 to 100 cm, off axis, noise 1 px."))
    tm = {s: float(np.median(timing[s])) for s in STYLE}
    report.save(out, SEED, TRIALS, PREDICTION, claims(it, fail, tm, hf, lap), tables=tabs,
                recommendation="Previous pose; when there is none (the first frame, or after a lost one), the DLT of the frame, falling back to the fixed frontal pose only when the DLT is unusable. This is the path measured here.",
                figures=[report.figure(out, "iterations", "Iterations against head speed", "", draw)])


def claims(it, fail, tm, hf, lap):
    m, s = "medium", "small"
    return [
        ("With 30 points the warm start needs fewer iterations than the DLT only for slow motion ({a:.2f} against {b:.2f} at 20 deg/s), and more at high speed ({c:.2f} against {e:.2f} at 600 deg/s), where equality was predicted.",
         {"a": it(m, 20, "warm"), "b": it(m, 20, "dlt"), "c": it(m, 600, "warm"), "e": it(m, 600, "dlt")},
         it(m, 20, "warm") < it(m, 20, "dlt") and it(m, 600, "warm") > it(m, 600, "dlt") + 0.5),
        ("Most of its time advantage comes from our slow SVD: {a:.2f} ms per frame against {b:.2f} with our DLT, but {c:.2f} if the DLT uses LAPACK.",
         {"a": tm["warm"], "b": tm["dlt"], "c": float(lap[1])}, tm["warm"] < 0.5 * tm["dlt"] and tm["warm"] < lap[1] < 2 * tm["warm"] and lap[1] < 0.5 * tm["dlt"]),
        ("The fixed frontal start had no failures on these smooth motions near 60 cm (about {a:.1f} iterations). On hard frames it fails in {b:.2%} (30 points) and {c:.2%} (6 points).",
         {"a": it(m, 200, "fixed"), "b": hf(m), "c": hf(s)}, all(fail(x, v, "fixed") == 0 for x in (m, s) for v in SPEEDS) and hf(m) < 0.05),
        ("With 6 points the DLT start fails in {a:.1%} of frames, less than predicted: LM recovers from most of its bad starts, at the price of {b:.0f} iterations.",
         {"a": fail(s, 60, "dlt"), "b": it(s, 60, "dlt")}, 0 < fail(s, 60, "dlt") < 0.05 and it(s, 60, "dlt") > 1.5 * it(s, 60, "warm")),
        ("After a 0.5 s gap the warm start takes more iterations ({a:.1f} against {b:.1f} at 200 deg/s), without failures in the 60 gaps of each case.",
         {"a": it(m, 200, "warm", 1, 1), "b": it(m, 200, "warm")},
         it(m, 200, "warm", 1, 1) > it(m, 200, "warm") and all(fail(x, v, "warm", 1, 1) == 0 for x in (m, s) for v in SPEEDS))]
