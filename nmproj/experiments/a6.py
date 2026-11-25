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
    for r in t1 + t2:
        print("  ".join(map(str, r)))
    tabs = [report.table("Iterations and failures", ["Points", "Peak speed, deg/s", "Start", "Iterations", "Failures", "Iterations after a 0.5 s gap", "Failures after it"], t1,
                         f"{TRIALS} motions of {FRAMES} frames per case, noise 1 px. Failure: more than {FAIL_DEG:g} degrees from the minimizer."),
            report.table("Time per frame, 30 points", ["Start", "Computing the start", "Total with LM"], t2, "Median, one process, our Python code.")]
    tm = {s: float(np.median(timing[s])) for s in STYLE}
    report.save(out, SEED, TRIALS, PREDICTION, claims(it, fail, tm), tables=tabs,
                figures=[report.figure(out, "iterations", "Iterations against head speed", "", draw)])


def claims(it, fail, tm):
    m, s = "medium", "small"
    return [
        ("With 30 points the warm start needs fewer iterations than the DLT only for slow motion ({a:.2f} against {b:.2f} at 20 deg/s), and more at high speed ({c:.2f} against {e:.2f} at 600 deg/s), where equality was predicted.",
         {"a": it(m, 20, "warm"), "b": it(m, 20, "dlt"), "c": it(m, 600, "warm"), "e": it(m, 600, "dlt")},
         it(m, 20, "warm") < it(m, 20, "dlt") and it(m, 600, "warm") > it(m, 600, "dlt") + 0.5),
        ("It wins anyway on time: {a:.2f} ms per frame against {b:.2f}, because our DLT costs more than LM.",
         {"a": tm["warm"], "b": tm["dlt"]}, tm["warm"] < 0.5 * tm["dlt"]),
        ("The fixed frontal start never fails here and takes about {a:.1f} iterations at any speed.",
         {"a": it(m, 200, "fixed")}, all(fail(x, v, "fixed") == 0 for x in (m, s) for v in SPEEDS)),
        ("With 6 points the DLT start fails in {a:.1%} of frames, less than predicted: LM recovers from most of its bad starts, at the price of {b:.0f} iterations.",
         {"a": fail(s, 60, "dlt"), "b": it(s, 60, "dlt")}, 0 < fail(s, 60, "dlt") < 0.05 and it(s, 60, "dlt") > 1.5 * it(s, 60, "warm")),
        ("After a 0.5 s gap the warm start takes more iterations ({a:.1f} against {b:.1f} at 200 deg/s) and never fails.",
         {"a": it(m, 200, "warm", 1, 1), "b": it(m, 200, "warm")},
         it(m, 200, "warm", 1, 1) > it(m, 200, "warm") and all(fail(x, v, "warm", 1, 1) == 0 for x in (m, s) for v in SPEEDS)),
        ("Warm start, with the fixed frontal pose as a fallback when there is no previous frame.", {}, tm["fixed"] < tm["dlt"])]
