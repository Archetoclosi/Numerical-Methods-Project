"""B8: head pose and gaze on our recordings. Does adding the eyes help to see when someone looks at the phone?"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..methods import dlt, index, reliability as rel, solvers
from ..problems import recordings as rec, synthetic
from . import report

SEED, SKIP, SKIPS = 0, 1.5, (1.0, 1.5, 2.5)  # seconds skipped at the start of each instruction: the voice speaks first (a fixed cut, not a measured delay)
CALIBRATION_DOTS = 9  # the first nine targets come before the phone cues; the last nine, at the end, measure the error
PREDICTION = ("From A8: adding pitch separates the phone cues from natural use with AUC over 0.8, yaw alone stays under 0.7. Gaze: the horizontal iris ratio follows "
              "the targets with correlation over 0.9, the vertical one 0.5 to 0.8; with the eyes only the head pitch changes by under 10 degrees while the vertical "
              "iris ratio moves by over 3 standard deviations, with the head it changes by over 20; head plus gaze gains at least 0.1 of AUC over head alone.")
DISCLOSURE = ("Gaze predictions 1 and 2 were partly seen before this evaluation, while checking the quality of the takes (A_1) and the compliance of all takes; "
              "prediction 3 (the AUC gain) and A8 prediction 7 were not. No method or threshold was changed after those looks. After the final review, the eye fit "
              "was corrected (yaw and pitch had been subtracted from the wrong axes) and the analysis extended (horizontal and vertical eyes apart, held-out targets, "
              "common segments, per-take results, start cut); the numbers here are those after the correction.")
SCORES = ("yaw only", "yaw and pitch", "head and horizontal eyes", "head and vertical eyes", "head and eyes")


def iris(u):
    """Iris position between the eye corners (horizontal) and between the lids (vertical), mean of the two eyes."""
    h = ((u[:, 468, 0] - u[:, 33, 0]) / (u[:, 133, 0] - u[:, 33, 0]) + (u[:, 473, 0] - u[:, 362, 0]) / (u[:, 263, 0] - u[:, 362, 0])) / 2
    v = ((u[:, 468, 1] - u[:, 159, 1]) / (u[:, 145, 1] - u[:, 159, 1]) + (u[:, 473, 1] - u[:, 386, 1]) / (u[:, 374, 1] - u[:, 386, 1])) / 2
    return h, v


def take_job(folder):
    tk = rec.load(folder)
    K, _ = rec.camera()
    X, ids = rec.model_points()
    n = len(tk.t)
    ang, dist, prev = np.full((n, 3), np.nan), np.full(n, np.nan), None
    for k in np.flatnonzero(tk.found):
        u = tk.u[k, ids]
        r = solvers.solve("lm", X, u, K, prev if prev is not None else dlt.solve(X, u, K, "calibrated_hartley").theta)
        prev = r.theta if r.status != "diverged" else None
        ang[k] = synthetic.rotvec_to_euler(r.theta[:3])
        dist[k] = r.theta[5]
    h, v = iris(tk.u)
    return dict(name=tk.name, glasses=tk.meta["glasses"], t=tk.t, events=tk.kept_events(), found=tk.found, ang=ang, dist=dist, h=h, v=v,
                screen_mm=tk.meta.get("screen_mm"), masks={lab: tk.mask(lab, SKIP) for lab in ("still", "natural", "phone_look", "phone_eyes", "phone_head", "back")})


def dots(T):
    """Per screen target: target x, y, median horizontal and vertical iris ratio, yaw, pitch, distance (cm)."""
    out = []
    for lab, a, b, tgt in T["events"]:
        if lab == "gaze_dot":
            m = (T["t"] >= a + 0.6) & (T["t"] < b) & T["found"]
            out.append((*tgt, np.nanmedian(T["h"][m]), np.nanmedian(T["v"][m]), np.nanmedian(T["ang"][m, 0]), np.nanmedian(T["ang"][m, 1]), np.nanmedian(T["dist"][m])))
    return np.array(out)


def target_angles(D, screen_mm):
    """Directions of the targets from the eyes, in degrees, in the sign convention of yaw and pitch.

    Approximations: the camera sits at the top center of the screen, 7 mm above its top edge; the eyes are on the camera axis at the distance of the head
    pose (canonical face); head translation and roll are ignored and angles add. The image is not mirrored: the person's right is the image left."""
    W, H = screen_mm
    z = 10 * np.nanmedian(D[:, 6])
    ax = np.degrees(np.arctan((D[:, 0] - 0.5) * W / z))
    ay = np.degrees(np.arctan((D[:, 1] * H + 7) / z))
    return -ax, ay


def eye_angles(T, n_fit=CALIBRATION_DOTS):
    """Eye rotation in degrees from the iris ratios: a straight line per axis, fitted on the first n_fit targets.

    The eye angle is the target direction minus the head angle: yaw for the horizontal axis, pitch for the vertical one. The remaining targets give a
    held-out error of head plus eyes against the target direction. Returns (horizontal, vertical, info)."""
    D = dots(T)
    gx, gy = target_angles(D, T["screen_mm"])
    ex, ey = gx - D[:, 4], gy - D[:, 5]
    f, held = slice(0, n_fit), slice(n_fit, None)
    fx, fy = np.polyfit(D[f, 2], ex[f], 1), np.polyfit(D[f, 3], ey[f], 1)
    rms = lambda e: float(np.sqrt(np.mean(np.square(e)))) if len(e) else np.nan
    info = dict(slope_h=fx[0], slope_v=fy[0], corr_h=np.corrcoef(D[:, 2], gx)[0, 1], corr_v=np.corrcoef(D[:, 3], gy)[0, 1],
                held_out_h=rms(D[held, 4] + np.polyval(fx, D[held, 2]) - gx[held]), held_out_v=rms(D[held, 5] + np.polyval(fy, D[held, 3]) - gy[held]),
                head_only_h=rms(D[held, 4] - gx[held]), head_only_v=rms(D[held, 5] - gy[held]))
    return np.polyval(fx, T["h"]), np.polyval(fy, T["v"]), info


def segment_scores(T, score, skip=SKIP):
    """Mean of a per-frame score over each natural and phone-look instruction (skipping its start); None where under 10 frames are finite."""
    out = []
    for lab, a, b, _ in T["events"]:
        if lab in ("natural", "phone_look"):
            m = (T["t"] >= a + skip) & (T["t"] < b) & np.isfinite(score)
            out.append((lab == "phone_look", float(np.mean(score[m])) if m.sum() > 10 else None))
    return out


def take_scores(T):
    pitch0 = np.nanmedian(T["ang"][T["masks"]["still"], 1])
    ex, ey, info = eye_angles(T)
    yaw, pitch = T["ang"][:, 0], T["ang"][:, 1] - pitch0
    gy, gp = yaw + ex, pitch + ey
    gp = gp - np.nanmedian(gp[T["masks"]["still"]])
    s = {"yaw only": index.away(yaw), "yaw and pitch": index.away(np.hypot(yaw, pitch)), "head and horizontal eyes": index.away(np.hypot(gy, pitch)),
         "head and vertical eyes": index.away(np.hypot(yaw, gp)), "head and eyes": index.away(np.hypot(gy, gp))}
    return s, info


def common_segments(T, scores, skip):
    """Segments scored by every score, as (is phone, {score: value})."""
    per = {k: segment_scores(T, v, skip) for k, v in scores.items()}
    out = []
    for i in range(len(per[SCORES[0]])):
        if all(per[k][i][1] is not None for k in SCORES):
            out.append((per[SCORES[0]][i][0], {k: per[k][i][1] for k in SCORES}))
    return out


def seg_auc(segs, k):
    return rel.auc(np.array([v[k] for _, v in segs]), np.array([p for p, _ in segs]))


def run(out=Path("results/B8")):
    out.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        Ts = pool.map(take_job, rec.takes())
    segs = {s: [] for s in SKIPS}
    per_take, frames, comply, fits, n_all = [], {k: ([], []) for k in SCORES}, [], [], 0
    for T in Ts:
        sc, info = take_scores(T)
        for s in SKIPS:
            segs[s].extend(common_segments(T, sc, s))
        here = common_segments(T, sc, SKIP)
        n_all += sum(1 for lab, *_ in T["events"] if lab in ("natural", "phone_look"))
        per_take.append((T["name"], {k: seg_auc(here, k) for k in SCORES}))
        m = (T["masks"]["natural"] | T["masks"]["phone_look"]) & np.all([np.isfinite(v) for v in sc.values()], axis=0)
        for k, v in sc.items():
            frames[k][0].extend(v[m])
            frames[k][1].extend(T["masks"]["phone_look"][m])
        fits.append((T["name"], T["glasses"], info))
        sd = np.nanstd(T["v"][T["masks"]["still"] & T["found"]])
        d = lambda lab, arr: float(np.nanmedian(arr[T["masks"][lab]]) - np.nanmedian(arr[T["masks"]["still"]]))
        comply.append((T["name"], d("phone_eyes", T["ang"][:, 1]), d("phone_eyes", T["v"]) / sd, d("phone_head", T["ang"][:, 1])))
    auc_seg = {s: {k: seg_auc(segs[s], k) for k in SCORES} for s in SKIPS}
    auc_frame = {k: rel.auc(np.array(v[0]), np.array(v[1], bool)) for k, v in frames.items()}
    S = segs[SKIP]
    n_seg = (sum(p for p, _ in S), sum(not p for p, _ in S))
    tabs = [report.table("Phone cues against natural use", ["Score", "AUC over instructions", "AUC over frames", *(f"AUC, first {s:g} s skipped" for s in SKIPS if s != SKIP)],
                         [[k, f"{auc_seg[SKIP][k]:.3f}", f"{auc_frame[k]:.3f}", *(f"{auc_seg[s][k]:.3f}" for s in SKIPS if s != SKIP)] for k in SCORES],
                         f"The same {n_seg[0]} phone cues and {n_seg[1]} natural stretches for every score (of {n_all}), six takes of two people; the first {SKIP:g} s of each are "
                         "skipped. Stretches of one take share person, setting and calibration: they are not independent replicates. Eyes calibrated on the first nine targets."),
            report.table("AUC over instructions, per take", ["Take", *SCORES], [[n, *(f"{a[k]:.2f}" for k in SCORES)] for n, a in per_take],
                         "Four phone cues and five natural stretches per take at most: each value rests on twenty pairs or fewer."),
            report.table("Eyes following the screen targets", ["Take", "Glasses", "Correlation, horizontal", "Correlation, vertical", "Degrees per unit, horizontal",
                                                               "Degrees per unit, vertical", "Held-out error, horizontal (head only)", "Held-out error, vertical (head only)"],
                         [[n, "yes" if g else "no", f"{abs(i['corr_h']):.3f}", f"{abs(i['corr_v']):.3f}", f"{i['slope_h']:.0f}", f"{i['slope_v']:.0f}",
                           f"{i['held_out_h']:.1f}° ({i['head_only_h']:.1f}°)", f"{i['held_out_v']:.1f}° ({i['head_only_v']:.1f}°)"] for n, g, i in fits],
                         "Correlations: iris ratio against target direction over all 18 targets (association, magnitudes shown). Lines fitted on the first nine targets; "
                         "held-out error: RMS of head plus eyes against the direction of the last nine, about four minutes later; in brackets, head pose alone."),
            report.table("Phone with the eyes only, and with the head", ["Take", "Pitch change, eyes only", "Vertical iris change, eyes only (standard deviations while still)", "Pitch change, head"],
                         [[n, f"{a:+.1f}°", f"{b:+.1f}", f"{c:+.1f}°"] for n, a, b, c in comply], "Changes of the medians against the still segments (for B 2 only the second, the first being excluded).")]
    for tb in tabs:
        print("\n##", tb["title"], tb["note"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(auc_seg=auc_seg, auc_frame=auc_frame, fits=fits, comply=comply, per_take=per_take)
    def draw(plt):
        fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
        y = np.arange(len(SCORES))[::-1]
        rng = np.random.default_rng(SEED)
        for i, k in enumerate(SCORES):
            pts = np.array([a[k] for _, a in per_take])
            ax.scatter(pts, y[i] + rng.uniform(-0.18, 0.18, len(pts)), s=14, color="#8d98a8", zorder=2, label="one take, over instructions" if i == 0 else None)
            ax.scatter(auc_frame[k], y[i], s=150, facecolors="none", edgecolors="#3987e5", lw=1.5, zorder=5, label="all takes, over frames" if i == 0 else None)
            ax.scatter(auc_seg[SKIP][k], y[i], s=70, color="#3987e5", zorder=4, label="all takes, over instructions" if i == 0 else None)
        ax.axvline(0.5, color="#8d98a8", lw=1, ls=":")
        ax.set_yticks(y, SCORES)
        ax.set(xlabel="AUC, phone cues against natural use", xlim=(0, 1.02))
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        return fig

    report.save(out, SEED, len(Ts), PREDICTION, claims(d), tables=tabs, disclosure=DISCLOSURE,
                figures=[report.figure(out, "scores", "How well each score separates the phone cues",
                                       "Filled: AUC over the 54 instructions of all takes; open: over frames; grey: each take alone (twenty pairs or fewer). Dotted: chance.", draw)],
                recommendation="Candidates for a phone cue on our takes: yaw and pitch, with both eye directions as a candidate addition; the horizontal one alone does not help. "
                               "The vertical iris ratio between the lids tracks the targets poorly; an eyeball fit is a plausible next step, not a tested one. "
                               "Two people and instructed cues: a demonstration, not a validation.")


def claims(d):
    a, f, fits, c = d["auc_seg"][SKIP], d["auc_frame"], d["fits"], d["comply"]
    rh = [abs(i["corr_h"]) for _, _, i in fits]
    rv = [abs(i["corr_v"]) for _, _, i in fits]
    A = [x for x in c if x[0].startswith("A")]
    B = [x for x in c if x[0].startswith("B")]
    gain, gain_f = a["head and eyes"] - a["yaw and pitch"], f["head and eyes"] - f["yaw and pitch"]
    hx = [i["held_out_h"] for n, _, i in fits if n != "B_2"]
    bad = next(i["held_out_h"] for n, _, i in fits if n == "B_2")
    vg = [(i["head_only_v"] - i["held_out_v"], n) for n, _, i in fits]
    return [
        ("Adding pitch to yaw separates the phone cues from natural use with AUC {b:.3f}, over the predicted 0.8; but yaw alone already reaches {y:.3f}, against the predicted under 0.7. Here people turned the head towards the phone, unlike the Sigillum sessions of B7 (0.55); our cues were instructed, not spontaneous.",
         {"b": a["yaw and pitch"], "y": a["yaw only"]}, a["yaw and pitch"] > 0.8 and a["yaw only"] > 0.7),
        ("Adding both eye directions gives AUC {e:.3f} over instructions, a gain of {d:+.3f} on head pose that meets the predicted 0.1, but over frames the gain is {h:+.3f} ({g:.3f}), below it. Per take most scores already reach 1.00; with two people and stretches that are not independent, a gain of this size cannot be told from chance.",
         {"e": a["head and eyes"], "g": f["head and eyes"], "d": gain, "h": gain_f}, gain >= 0.1 and gain_f < 0.1),
        ("Not predicted: the two eye axes act differently. The horizontal eye direction alone lowers the AUC to {h:.3f}, the vertical one alone raises it to {v:.3f}. A hypothesis, not tested: in natural use the eyes move across the screen, which a horizontal angle counts as looking away.",
         {"h": a["head and horizontal eyes"], "v": a["head and vertical eyes"]}, a["head and horizontal eyes"] < a["yaw and pitch"] < a["head and vertical eyes"]),
        ("On the last nine targets, four minutes after the calibration, head plus horizontal eyes points within {lo:.1f} to {hi:.1f} degrees RMS in five takes (head alone {ho:.1f} to {hh:.1f}); in B 2 the horizontal fit fails ({b2:.1f}). Vertically the error stays at {vlo:.1f} to {vhi:.1f} degrees, and the gain over head alone varies by take: from {gmin:.1f} degrees ({nmin}) to {gmax:.1f} ({nmax}).",
         {"lo": min(hx), "hi": max(hx), "ho": min(i["head_only_h"] for _, _, i in fits), "hh": max(i["head_only_h"] for _, _, i in fits), "b2": bad, "vlo": min(i["held_out_v"] for _, _, i in fits), "vhi": max(i["held_out_v"] for _, _, i in fits),
          "gmin": min(vg)[0], "nmin": min(vg)[1].replace("_", " "), "gmax": max(vg)[0], "nmax": max(vg)[1].replace("_", " ")},
         max(hx) < 5 and bad > 10 and min(vg)[0] < 2 < 5 < max(vg)[0]),
        ("The horizontal iris ratio follows the screen targets with correlation {lo:.3f} to {hi:.3f} in every take, as predicted. The vertical one is weaker than predicted: {vlo:.2f} to {vhi:.2f}, under 0.5 in {nv} takes of six; one hypothesis, not tested here, is that the lids move with the eyes.",
         {"lo": min(rh), "hi": max(rh), "vlo": min(rv), "vhi": max(rv), "nv": sum(x < 0.5 for x in rv)}, min(rh) > 0.9 and sum(x < 0.5 for x in rv) >= 4),
        ("Asked to look at the phone with the eyes only, A keeps the head pitch still (change {a1:+.1f} to {a2:+.1f} degrees), B does not ({b1:+.1f} to {b2:+.1f}). Even for A the vertical iris ratio moves by only {v1:+.1f} to {v2:+.1f} standard deviations, not over 3 as predicted: on these takes it does not pick up the eyes looking down.",
         {"a1": min(x[1] for x in A), "a2": max(x[1] for x in A), "b1": min(x[1] for x in B), "b2": max(x[1] for x in B), "v1": min(x[2] for x in A), "v2": max(x[2] for x in A)},
         max(abs(x[1]) for x in A) < 10 and min(x[1] for x in B) > 5 and max(abs(x[2]) for x in A) < 3),
        ("Looking at the phone with the head changes the pitch by {lo:+.1f} to {hi:+.1f} degrees, over 20 in only {n} take(s) of six, against the prediction.",
         {"lo": min(x[3] for x in c), "hi": max(x[3] for x in c), "n": sum(x[3] > 20 for x in c)}, sum(x[3] > 20 for x in c) < 6)]
