"""B7: the index on the recorded sessions. Which choices separate distracted from safe?"""
from pathlib import Path

import numpy as np

from ..methods import index, interp, reliability, smooth
from ..problems import sigillum
from . import report

SEED, MAX_FILL = 0, 0.5
PIPELINES = {"a": "Stored yaw, trapezoid, gaps ignored", "b": "Recovered yaw, short gaps filled, trapezoid",
             "c": "As (b), smoothed (0.4 s, degree 2), Simpson", "d": "As (b), missing frames counted as looking away",
             "e": "Exploratory, not predicted: as (d) on the larger of |yaw| and |pitch - session median|"}
PREDICTION = ("With yaw alone the AUC is between 0.6 and 0.75; counting missing frames as looking away raises it above 0.8; the quadrature rule changes D/T by "
              "under 1% and the AUC by under 0.01.")


def fill_short(t, x, max_gap=MAX_FILL):
    """Linear fill of holes up to max_gap seconds (last valid to next valid); longer ones stay missing."""
    valid = np.isfinite(x)
    f = interp.fill(t, x, valid, "linear")
    k = np.flatnonzero(valid)
    for j in np.flatnonzero(np.diff(k) > 1):
        if t[k[j + 1]] - t[k[j]] > max_gap:
            f[k[j] + 1:k[j + 1]] = np.nan
    return f


def scores(t, stored, raw, pitch_dev=None):
    b = fill_short(t, raw)
    c = smooth.smooth(t, b, 0.4, 2)
    out = {"a": index.rate(t, stored), "b": index.rate(t, b), "c": index.rate(t, c, "simpson"), "d": index.rate(t, b, gaps="away")}
    out.update({"b simpson": index.rate(t, b, "simpson"), "b romberg": index.rate(t, b, "romberg", tol=1e-8)})
    if pitch_dev is not None:
        p = fill_short(t, pitch_dev)  # both filled first, then one common mask: (e) and (d) see the same holes
        both = np.where(np.isfinite(b) & np.isfinite(p), np.maximum(np.abs(b), np.abs(p)), np.nan)
        out["e"] = index.rate(t, both, gaps="away")
    return out


def score_run(t, stored, raw, pitch_dev):
    """Scores of one labeled run. With under four head samples only (d) and (e) are defined: the head is almost always missing, which counts as away."""
    if np.isfinite(stored).sum() < 4:
        s = {k: np.nan for k in ("a", "b", "c", "b simpson", "b romberg")}
        s["d"] = s["e"] = 1.0
        return s
    return scores(t, stored, raw, pitch_dev)


def evaluate(v, lab, sub):
    """AUC over all runs, and balanced accuracy and AUC per subject with the threshold chosen on the other subjects only. lab: True = distracted."""
    ok = np.isfinite(v)
    held = []
    for s in np.unique(sub):
        tr, te = ok & (sub != s), ok & (sub == s)
        c = youden(v[tr], lab[tr])
        held.append(((np.mean(v[te & lab] >= c) + np.mean(v[te & ~lab] < c)) / 2, reliability.auc(v[te], lab[te])))
    return dict(auc=reliability.auc(v[ok], lab[ok]), scored=float(ok.mean()), bal=float(np.mean([h[0] for h in held])), held_auc=[h[1] for h in held])


def is_distracted(label):
    """The positive class: the scenario with the phone."""
    return label == "distracted"


def youden(score, bad):
    """Threshold with the best balanced accuracy."""
    cand = np.unique(score)
    acc = [(np.mean(score[bad] >= c) + np.mean(score[~bad] < c)) / 2 for c in cand]
    return float(cand[int(np.argmax(acc))])


def run(out=Path("results/B7")):
    out.mkdir(parents=True, exist_ok=True)
    files = sigillum.session_files()
    if not files:
        raise SystemExit("No Sigillum sessions: set SIGILLUM_RESULTS or write their folder in sigillum_path.txt")
    subj = sigillum.subjects()
    rows = []
    for i in range(len(files)):
        segs = sigillum.load(i)
        rest = float(np.nanmedian(np.concatenate([g.pitch for g in segs])))
        for seg in segs:
            raw = sigillum.undo_ema(seg)
            pdev = sigillum.undo_ema(seg, "pitch") - rest
            for lab, a, b in sigillum.label_runs(seg):
                t = seg.t[a:b]
                s = score_run(t, seg.yaw[a:b], raw[a:b], pdev[a:b])
                rows.append(dict(subject=subj[i], label=lab, duration=float(t[-1] - t[0]), missing=float(1 - seg.valid[a:b].mean()), **s))
    lab = np.array([is_distracted(r["label"]) for r in rows])
    sub = np.array([r["subject"] for r in rows])
    col = lambda k: np.array([r[k] for r in rows], float)
    res = {k: evaluate(col(k), lab, sub) for k in PIPELINES}
    common = np.all([np.isfinite(col(k)) for k in PIPELINES], axis=0)  # runs scored by every pipeline: paired comparisons
    for k in PIPELINES:
        res[k]["auc_common"] = reliability.auc(col(k)[common], lab[common])
    miss_auc = reliability.auc(col("missing"), lab)
    miss_auc_common = reliability.auc(col("missing")[common], lab[common])
    rel_diff = lambda x: float(np.nanmedian(np.abs(col(x) - col("b")) / np.maximum(col("b"), 1e-3)))
    abs_diff = lambda x: float(np.nanmax(np.abs(col(x) - col("b"))))
    auc_diff = max(abs(reliability.auc(col(x)[np.isfinite(col(x))], lab[np.isfinite(col(x))]) - res["b"]["auc"]) for x in ("b simpson", "b romberg"))
    med = lambda k, l: float(np.nanmedian(col(k)[lab == (l == "distracted")]))

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for name, color, dash in (("a", "#8d98a8", ":"), ("b", "#3987e5", "-"), ("c", "#199e70", "-."), ("d", "#d95926", "--"), ("e", "#c98500", (0, (4, 2)))):
            v = col(name)
            ok = np.isfinite(v)
            fx, fy = reliability.roc(v[ok], lab[ok])
            axs[0].plot(100 * fx, 100 * fy, color=color, ls=dash, lw=2, label=f"({name})")
        axs[0].plot([0, 100], [0, 100], color="#8d98a8", lw=1)
        axs[0].set(xlabel="safe runs flagged (%)", ylabel="distracted runs flagged (%)")
        axs[0].legend(frameon=False)
        for l, color in (("safe", "#3987e5"), ("distracted", "#d95926")):
            axs[1].hist(100 * col("d")[lab == (l == "distracted")], bins=np.linspace(0, 100, 26), alpha=0.6, color=color, label=l)
        axs[1].set(xlabel="D/T with missing frames counted (%)", ylabel="runs")
        axs[1].legend(frameon=False)
        return fig

    n_d, n_s = int(lab.sum()), int((~lab).sum())
    tabs = [report.table("Separating distracted from safe runs", ["Pipeline", "AUC", "AUC on the runs scored by all", "Balanced accuracy, threshold from the other subjects", "AUC per held-out subject", "Runs scored", "Median D/T, safe", "Median D/T, distracted"],
                         [[f"({k}) {PIPELINES[k]}", f"{res[k]['auc']:.3f}", f"{res[k]['auc_common']:.3f}", f"{res[k]['bal']:.3f}", ", ".join(f"{x:.2f}" for x in res[k]["held_auc"]), f"{res[k]['scored']:.0%}",
                           f"{100 * med(k, 'safe'):.1f}%", f"{100 * med(k, 'distracted'):.1f}%"] for k in PIPELINES],
                         f"{n_s} safe and {n_d} distracted runs of at least 5 s, {len(set(sub))} subjects. Runs with too few head samples score only in (d) and (e); {int(common.sum())} runs are scored by all. D/T is a smooth index (a logistic of |yaw|), not the share of time over 20 degrees. Share of missing frames alone: AUC {miss_auc:.3f} ({miss_auc_common:.3f} on the common runs)."),
            report.table("Does the quadrature rule matter?", ["Rule on pipeline (b)", "Largest change of D/T, points", "Median relative change"],
                         [[x.split()[1], f"{100 * abs_diff(x):.4f}", f"{rel_diff(x):.2%}"] for x in ("b simpson", "b romberg")], f"Largest change of the AUC: {auc_diff:.4f}.")]
    for tb in tabs:
        print("\n##", tb["title"], tb["note"])
        for x in tb["rows"]:
            print("  ".join(map(str, x)))
    d = dict(res=res, miss_auc=miss_auc, miss_auc_common=miss_auc_common, abs_diff=abs_diff, rel_diff=rel_diff, auc_diff=auc_diff, med=med)
    report.save(out, SEED, len(rows), PREDICTION, claims(d), tables=tabs,
                recommendation="On these sessions the variants tried here (recovered or stored yaw, one smoothing, three quadrature rules) do not decide anything: what is measured does. Before refining the numerics, the index needs pitch and an explicit rule for missing frames, tested on more subjects. Pitch centered on the median of the whole session is an offline choice.",
                figures=[report.figure(out, "sessions", "Distracted against safe runs", "Left: ROC of the four pipelines. Right: D/T of pipeline (d).", draw)])


def claims(d):
    r, med = d["res"], d["med"]
    return [
        ("With yaw alone the runs are barely separated: AUC {a:.3f} for the stored yaw and {b:.3f} for the recovered one, below the predicted 0.6 to 0.75. In distracted runs the median index is only {c:.1f}% (a smooth score of |yaw| against 20 degrees, not a share of time).",
         {"a": r["a"]["auc"], "b": r["b"]["auc"], "c": 100 * med("b", "distracted")}, max(r["a"]["auc"], r["b"]["auc"]) < 0.6),
        ("Counting missing frames as looking away, at the edges of a run too, raises the AUC to {a:.3f}, not above 0.8 as predicted; the share of missing frames alone does better ({m:.3f}). On the runs scored by every pipeline the gain over (b) shrinks to {c:.3f} against {e:.3f}: most of it comes from runs where the head is almost never seen.",
         {"a": r["d"]["auc"], "m": d["miss_auc"], "c": r["d"]["auc_common"], "e": r["b"]["auc_common"]},
         r["b"]["auc"] < r["d"]["auc"] < 0.8 and d["miss_auc"] > r["d"]["auc"] and r["d"]["auc_common"] - r["b"]["auc_common"] < 0.5 * (r["d"]["auc"] - r["b"]["auc"])),
        ("Smoothing with Simpson changes nothing that matters here (AUC {a:.3f} against {b:.3f}).", {"a": r["c"]["auc"], "b": r["b"]["auc"]}, abs(r["c"]["auc"] - r["b"]["auc"]) < 0.01),
        ("The quadrature rule does not matter, as predicted: Simpson instead of the trapezoid changes D/T by {a:.2%} in the median run (at most {b:.2f} points), Romberg by {c:.2%} (at most {e:.2f}); the AUC moves by at most {f:.4f}. These are agreements between rules, not errors against a known truth.",
         {"a": d["rel_diff"]("b simpson"), "b": 100 * d["abs_diff"]("b simpson"), "c": d["rel_diff"]("b romberg"), "e": 100 * d["abs_diff"]("b romberg"), "f": d["auc_diff"]},
         max(d["rel_diff"]("b simpson"), d["rel_diff"]("b romberg")) < 0.01 and d["auc_diff"] < 0.01),
        ("Exploratory, not predicted: adding the pitch raises the AUC to {a:.3f} ({c:.3f} on the runs scored by all, against {e:.3f} for (d)). A hypothesis from labels and angles, not checked on video: people here look down at the phone more than aside, which a yaw-only index cannot see.",
         {"a": r["e"]["auc"], "c": r["e"]["auc_common"], "e": r["d"]["auc_common"]}, r["e"]["auc"] > r["d"]["auc"] and r["e"]["auc_common"] > r["d"]["auc_common"]),
        ("Thresholds chosen on two subjects and applied to the third give a mean balanced accuracy of {a:.2f} to {b:.2f} across pipelines: with three subjects this is a weak test, and the index is far from a reliable alarm.",
         {"a": min(v["bal"] for v in r.values()), "b": max(v["bal"] for v in r.values())}, max(v["bal"] for v in r.values()) < 0.75)]
