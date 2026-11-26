"""B8: head pose and gaze on our recordings. Does adding the eyes help to see when someone looks at the phone?"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..methods import dlt, index, reliability as rel, solvers
from ..problems import recordings as rec, synthetic
from . import report

SEED, SKIP = 0, 1.5  # seconds skipped at the start of each instruction: the voice speaks first
PREDICTION = ("From A8: adding pitch separates the phone cues from natural use with AUC over 0.8, yaw alone stays under 0.7. Gaze: the horizontal iris ratio follows "
              "the targets with correlation over 0.9, the vertical one 0.5 to 0.8; with the eyes only the head pitch changes by under 10 degrees while the vertical "
              "iris ratio moves by over 3 standard deviations, with the head it changes by over 20; head plus gaze gains at least 0.1 of AUC over head alone.")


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
    return dict(name=tk.name, glasses=tk.meta["glasses"], t=tk.t, events=tk.events, excluded=tk.excluded, found=tk.found, ang=ang, dist=dist, h=h, v=v,
                screen_mm=tk.meta.get("screen_mm"), masks={lab: tk.mask(lab, SKIP) for lab in ("still", "natural", "phone_look", "phone_eyes", "phone_head", "back")})


def dots(T):
    """Median iris ratios and head angles for each screen target, with the target position."""
    out = []
    for lab, a, b, tgt in T["events"]:
        if lab == "gaze_dot":
            m = (T["t"] >= a + 0.6) & (T["t"] < b) & T["found"]
            out.append((*tgt, np.nanmedian(T["h"][m]), np.nanmedian(T["v"][m]), np.nanmedian(T["ang"][m, 0]), np.nanmedian(T["ang"][m, 1]), np.nanmedian(T["dist"][m])))
    return np.array(out)


def eye_angles(T):
    """Eye rotation in degrees from the iris ratios, by a straight-line fit to the screen targets of this take.

    Target angles: the camera sits at the top center of the screen; distance from the head pose. Head yaw and pitch during the targets
    are removed from the target angle, so the fit sees only the eyes."""
    D = dots(T)
    W, H = T["screen_mm"]
    z = 10 * np.nanmedian(D[:, 6])                         # cm to mm
    ax = np.degrees(np.arctan((D[:, 0] - 0.5) * W / z))    # to the right of the screen center, as seen by the person
    ay = np.degrees(np.arctan((D[:, 1] * H + 7) / z))      # below the camera
    tx, ty = -ax - D[:, 5], ay - D[:, 4]                   # image not mirrored: the person's right is the image left
    fx, fy = np.polyfit(D[:, 2], tx, 1), np.polyfit(D[:, 3], ty, 1)
    rx, ry = np.corrcoef(D[:, 2], ax)[0, 1], np.corrcoef(D[:, 3], ay)[0, 1]
    return np.polyval(fx, T["h"]), np.polyval(fy, T["v"]), rx, ry, fx[0], fy[0]


def segment_scores(T, score):
    """Mean of a per-frame score over each natural and phone-look instruction (skipping its start)."""
    out = []
    for lab, a, b, _ in T["events"]:
        if lab in ("natural", "phone_look"):
            m = (T["t"] >= a + SKIP) & (T["t"] < b) & np.isfinite(score)
            if m.sum() > 10:
                out.append((lab == "phone_look", float(np.mean(score[m]))))
    return out


def run(out=Path("results/B8")):
    out.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        Ts = pool.map(take_job, rec.takes())
    rows, seg, frames, comply, fits = [], {}, {}, [], []
    for T in Ts:
        pitch0 = np.nanmedian(T["ang"][T["masks"]["still"], 1])
        ex, ey, rx, ry, sx, sy = eye_angles(T)
        yaw, pitch = T["ang"][:, 0], T["ang"][:, 1] - pitch0
        gy, gp = yaw + ex, pitch + ey
        ey0 = np.nanmedian(gp[T["masks"]["still"]])
        scores = {"yaw only": index.away(yaw), "yaw and pitch": index.away(np.hypot(yaw, pitch)),
                  "head and eyes": index.away(np.hypot(gy, gp - ey0))}
        for k, s in scores.items():
            seg.setdefault(k, []).extend(segment_scores(T, s))
            m = (T["masks"]["natural"] | T["masks"]["phone_look"]) & np.isfinite(s)
            frames.setdefault(k, ([], []))
            frames[k][0].extend(s[m])
            frames[k][1].extend(T["masks"]["phone_look"][m])
        fits.append((T["name"], T["glasses"], rx, ry, sx, sy))
        still_v = T["v"][T["masks"]["still"] & T["found"]]
        sd = np.nanstd(still_v)
        d = lambda lab, arr: float(np.nanmedian(arr[T["masks"][lab]]) - np.nanmedian(arr[T["masks"]["still"]]))
        comply.append((T["name"], d("phone_eyes", T["ang"][:, 1]), d("phone_eyes", T["v"]) / sd, d("phone_head", T["ang"][:, 1])))
    auc_seg = {k: rel.auc(np.array([x[1] for x in v]), np.array([x[0] for x in v])) for k, v in seg.items()}
    auc_frame = {k: rel.auc(np.array(v[0]), np.array(v[1], bool)) for k, v in frames.items()}
    n_seg = (sum(x[0] for x in seg["yaw only"]), sum(not x[0] for x in seg["yaw only"]))
    tabs = [report.table("Phone cues against natural use", ["Score", "AUC over instructions", "AUC over frames"],
                         [[k, f"{auc_seg[k]:.4f}", f"{auc_frame[k]:.4f}"] for k in auc_seg],
                         f"{n_seg[0]} phone cues and {n_seg[1]} natural stretches in six takes; the first {SKIP} s of each are skipped. Frames of one take are not independent."),
            report.table("Eyes following the screen targets", ["Take", "Glasses", "Correlation, horizontal", "Correlation, vertical", "Degrees per unit, horizontal", "Degrees per unit, vertical"],
                         [[n, "yes" if g else "no", f"{abs(a):.3f}", f"{abs(b):.3f}", f"{c:.0f}", f"{e:.0f}"] for n, g, a, b, c, e in fits],
                         "Iris ratios against target angles; 18 targets per take. Signs depend on the image not being mirrored, so magnitudes are shown."),
            report.table("Phone with the eyes only, and with the head", ["Take", "Pitch change, eyes only", "Vertical iris change, eyes only (standard deviations while still)", "Pitch change, head"],
                         [[n, f"{a:+.1f}°", f"{b:+.1f}", f"{c:+.1f}°"] for n, a, b, c in comply], "Changes of the medians against the still segments (for B 2 only the second, the first being excluded).")]
    for tb in tabs:
        print("\n##", tb["title"], tb["note"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(auc_seg=auc_seg, auc_frame=auc_frame, fits=fits, comply=comply)
    report.save(out, SEED, len(Ts), PREDICTION, claims(d), tables=tabs,
                recommendation="Use yaw, pitch and the horizontal eye direction; the vertical iris ratio needs a better eye model (an eyeball fit) before it can see eyes looking down. Two people and instructed cues: a demonstration, not a validation.")


def claims(d):
    a, f, fits, c = d["auc_seg"], d["auc_frame"], d["fits"], d["comply"]
    rh = [abs(x[2]) for x in fits]
    rv = [abs(x[3]) for x in fits]
    A = [x for x in c if x[0].startswith("A")]
    B = [x for x in c if x[0].startswith("B")]
    return [
        ("Adding pitch to yaw separates the phone cues from natural use with AUC {b:.3f}, over the predicted 0.8; but yaw alone already reaches {y:.3f}, against the predicted under 0.7. Here people turned the head towards the phone, unlike the Sigillum sessions of B7 (0.55); our cues were instructed, not spontaneous.",
         {"b": a["yaw and pitch"], "y": a["yaw only"]}, a["yaw and pitch"] > 0.8 and a["yaw only"] > 0.7),
        ("Adding the eyes raises the AUC to {e:.3f} over instructions and {g:.3f} over frames, a gain of {d:.3f} and {h:.3f} on head pose: less than the predicted 0.1.",
         {"e": a["head and eyes"], "g": f["head and eyes"], "d": a["head and eyes"] - a["yaw and pitch"], "h": f["head and eyes"] - f["yaw and pitch"]},
         0 < a["head and eyes"] - a["yaw and pitch"] < 0.1),
        ("The horizontal iris ratio follows the screen targets with correlation {lo:.3f} to {hi:.3f} in every take, as predicted. The vertical one is weaker than predicted: {vlo:.2f} to {vhi:.2f}, under 0.5 in five takes of six, because the lids move with the eyes.",
         {"lo": min(rh), "hi": max(rh), "vlo": min(rv), "vhi": max(rv)}, min(rh) > 0.9 and sum(x < 0.5 for x in rv) >= 5),
        ("Asked to look at the phone with the eyes only, A keeps the head still (pitch change {a1:+.1f} to {a2:+.1f} degrees), B does not ({b1:+.1f} to {b2:+.1f}). Even for A the vertical iris ratio barely moves ({v1:+.1f} to {v2:+.1f} standard deviations, not over 3): it does not see eyes looking down.",
         {"a1": min(x[1] for x in A), "a2": max(x[1] for x in A), "b1": min(x[1] for x in B), "b2": max(x[1] for x in B), "v1": min(x[2] for x in A), "v2": max(x[2] for x in A)},
         max(abs(x[1]) for x in A) < 10 and min(x[1] for x in B) > 5 and max(abs(x[2]) for x in A) < 3),
        ("Looking at the phone with the head changes the pitch by {lo:+.1f} to {hi:+.1f} degrees, over 20 in only {n} take(s) of six, against the prediction.",
         {"lo": min(x[3] for x in c), "hi": max(x[3] for x in c), "n": sum(x[3] > 20 for x in c)}, sum(x[3] > 20 for x in c) < 6)]
