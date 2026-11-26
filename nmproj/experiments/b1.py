"""B1: what the recorded signal looks like; numbers used by the synthetic generator."""
import json
from pathlib import Path

import numpy as np

from ..problems import sigillum, signal
from . import report

PREDICTION = ("Over half of the gaps last under 0.25 s, but over half of the missing time is in gaps longer than 1 s. The noise of the recovered yaw is under 0.5 degrees "
              "in safe frames and 2 to 4 times that of the stored yaw (2.68 for ideal white noise). Consecutive frame intervals are almost uncorrelated.")
LABELS = ("safe", "distracted", "photographing", "multi_viewer", "none")


def run(out=Path("results/B1")):
    out.mkdir(parents=True, exist_ok=True)
    files = sigillum.session_files()
    if not files:
        raise SystemExit("No Sigillum sessions: set SIGILLUM_RESULTS or write their folder in sigillum_path.txt")
    dts, gaps, corr, stored, raw, nseg, total, invalid = [], [], [], [], [], 0, 0, {}
    for i in range(len(files)):
        s_dt, s_y, s_x = [], [], []
        for seg in sigillum.load(i):
            nseg += 1
            total += len(seg.t)
            s_dt.append(np.diff(seg.t))
            gaps.append(sigillum.gaps(seg)[:, 1])
            for lab in LABELS:
                m = seg.label == lab
                a, b = invalid.get(lab, (0, 0))
                invalid[lab] = (a + int(m.sum()), b + int((m & ~seg.valid).sum()))
            m = (seg.label == "safe") & seg.valid
            y, x = np.where(m, seg.yaw, np.nan), np.where(m, sigillum.undo_ema(seg), np.nan)
            s_y.append(np.r_[y, np.nan, np.nan])
            s_x.append(np.r_[x, np.nan, np.nan])
        d = np.concatenate(s_dt)
        dts.append(d)
        pairs = [(v[:-1], v[1:]) for v in s_dt if len(v) > 2]
        a, b = (np.concatenate([p[k] for p in pairs]) for k in (0, 1))
        corr.append(np.corrcoef(a, b)[0, 1])
        stored.append(sigillum.noise(np.concatenate(s_y)))
        raw.append(sigillum.noise(np.concatenate(s_x)))
    med_dt = np.array([np.median(d) for d in dts])
    pooled, gaps = np.concatenate(dts), np.concatenate(gaps)
    dq, gq = np.quantile(pooled, signal.LEVELS), np.quantile(gaps, signal.LEVELS)
    edges = (0, 0.25, 1, 5, np.inf)
    share = [(float(np.mean((gaps > a) & (gaps <= b))), float(gaps[(gaps > a) & (gaps <= b)].sum() / gaps.sum())) for a, b in zip(edges, edges[1:])]
    stored, raw, corr = (np.array(v) for v in (stored, raw, corr))
    ratio = float(np.nanmedian(raw / stored))
    (out / "distributions.json").write_text(json.dumps({"levels": signal.LEVELS.tolist(), "dt": np.round(dq, 4).tolist(), "gap": np.round(gq, 3).tolist()}, indent=1) + "\n")

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axs[0].hist(1e3 * pooled, bins=np.arange(30, 130, 1), color="#3987e5")
        axs[0].set(xlabel="frame interval (ms)", ylabel="frames")
        axs[1].hist(gaps, bins=np.logspace(np.log10(gaps.min()), np.log10(gaps.max()), 50), color="#3987e5")
        axs[1].set(xscale="log", xlabel="gap duration (s)", ylabel="gaps")
        return fig

    def rows(q, scale, unit):
        return [[f"{l:.0%}", f"{scale * v:.3g} {unit}"] for l, v in zip(signal.LEVELS, q)]
    names = ("up to 0.25 s", "0.25 to 1 s", "1 to 5 s", "over 5 s")
    tabs = [report.table("Gaps inside segments", ["Duration", "Share of the gaps", "Share of the missing time"], [[n, f"{a:.0%}", f"{b:.0%}"] for n, (a, b) in zip(names, share)], f"{len(gaps)} gaps in {nseg} segments of {len(files)} sessions, {total} frames."),
            report.table("Frames without head, by scenario", ["Scenario", "Frames", "Without head"], [[l, invalid[l][0], f"{invalid[l][1] / invalid[l][0]:.1%}"] for l in LABELS], "Gaps are not random: they depend on what the person does."),
            report.table("Noise of the yaw in safe frames", ["Signal", "Median over sessions", "5% to 95%"],
                         [[n, f"{np.nanmedian(v):.3f}°", f"{np.nanquantile(v, .05):.3f} to {np.nanquantile(v, .95):.3f}"] for n, v in (("as stored", stored), ("before the EMA, recovered", raw))],
                         f"From second differences. Median ratio {ratio:.2f}; ideal white noise would give 2.68."),
            report.table("Frame interval", ["Quantile", "Value"], rows(dq, 1e3, "ms"), f"Session medians from {1e3 * med_dt.min():.0f} to {1e3 * med_dt.max():.0f} ms. Correlation of consecutive intervals: median {np.median(corr):.2f}, 5% to 95% {np.quantile(corr, .05):.2f} to {np.quantile(corr, .95):.2f}."),
            report.table("Gap duration", ["Quantile", "Value"], rows(gq, 1, "s"))]
    for t in tabs:
        print("\n##", t["title"], t["note"])
        for r in t["rows"]:
            print("  ".join(map(str, r)))
    d = dict(share=share, raw=float(np.nanmedian(raw)), stored=float(np.nanmedian(stored)), ratio=ratio, corr=float(np.median(corr)), invalid=invalid)
    report.save(out, 0, len(files), PREDICTION, claims(d), tables=tabs, figures=[report.figure(out, "distributions", "Frame intervals and gaps", "All sessions together.", draw)])


def claims(d):
    s, inv = d["share"], d["invalid"]
    rate = lambda l: inv[l][1] / inv[l][0]
    return [
        ("{a:.0%} of the gaps last up to 0.25 s, but {b:.0%} of the missing time is in gaps over 1 s, as predicted.",
         {"a": s[0][0], "b": s[2][1] + s[3][1]}, s[0][0] > 0.5 and s[2][1] + s[3][1] > 0.5),
        ("The recovered yaw has noise {a:.2f} degrees in safe frames, {b:.2f} times the stored one; ideal white noise would give 2.68.",
         {"a": d["raw"], "b": d["ratio"]}, d["raw"] < 0.5 and 2 < d["ratio"] < 4),
        ("Consecutive frame intervals are correlated ({a:.2f} in the median session), against the prediction: the jitter is not independent from frame to frame.",
         {"a": d["corr"]}, d["corr"] > 0.3),
        ("Frames without head are {a:.1%} in distracted and {b:.1%} in safe: gaps depend on behavior, so an index that ignores them would undercount distraction unless its rule for gaps accounts for this.",
         {"a": rate("distracted"), "b": rate("safe")}, rate("distracted") > 2 * rate("safe"))]
