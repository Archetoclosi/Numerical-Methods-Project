"""A8: the methods of A on our recordings. No ground truth: methods are compared with each other, with MediaPipe and with the instructions."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..methods import dlt, reliability as rel, robust, solvers
from ..problems import camera, recordings as rec, synthetic
from ..problems.metrics import rotation_error_deg
from . import report
from .a8_calibration import run as calibrate

SEED = 0
CLEAN = ("still", "gaze_dot", "yaw", "pitch", "roll", "natural", "back", "phone_eyes", "phone_head", "phone_look")
OCCLUDED = ("hand", "phone_cover")
PREDICTION = ("Our calibration agrees with OpenCV within 1% on the focal length and reprojects held-out photos within 1 px RMS. LM with 30 landmarks and the "
              "calibrated camera agrees with the MediaPipe matrix within 5 degrees in yaw for |yaw| under 45, worse near the profile. The default camera changes "
              "yaw by under 2 degrees but distance by over 20%. Residuals are 3 to 10 px and the covariance angle is too small. With the hand or phone over the face, "
              "Huber or Tukey move the pose by over 5 degrees from least squares in at least a third of the frames. The previous-pose start needs fewer "
              "iterations than the DLT start.")


def labels_of(tk):
    lab = np.full(len(tk.t), "", object)
    for name, a, b, _ in tk.kept_events():
        lab[(tk.t >= a + 0.6) & (tk.t < b)] = name
    return lab


def euler(w):
    return np.array(synthetic.rotvec_to_euler(w))


def yaw_sd(theta, J, r):
    """Standard deviation of the yaw predicted by the least squares covariance (degrees), through a numerical gradient of yaw in the rotation vector."""
    noise2 = float(r @ r / max(len(r) - 6, 1))
    C = noise2 * np.linalg.inv(J.T @ J)[:3, :3]
    g = np.array([(euler(theta[:3] + e)[0] - euler(theta[:3] - e)[0]) / 2e-6 for e in 1e-6 * np.eye(3)])
    return float(np.sqrt(g @ C @ g))


def ar1_jitter(rho, n=200000, seed=0):
    """For AR(1) noise of unit variance: lag-1 autocorrelation of its second differences, and the true standard deviation over the jitter estimate."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    e = np.empty(n)
    e[0] = w[0]
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho * rho) * w[i]
    d = e[2:] - 2 * e[1:-1] + e[:-2]
    return float(np.corrcoef(d[1:], d[:-1])[0, 1]), float(1 / (1.4826 * np.median(np.abs(d)) / np.sqrt(6)))


def take_job(folder):
    tk = rec.load(folder)
    K, _ = rec.camera()
    K_default = camera.default_intrinsics(focal=600 * tk.meta["width"] / 640, width=tk.meta["width"], height=tk.meta["height"])
    X, ids = rec.model_points()
    lab = labels_of(tk)
    rows, prev = [], None
    frames = np.flatnonzero(tk.found)
    for j, k in enumerate(frames):
        u = tk.u[k, ids]
        start = prev if prev is not None else dlt.solve(X, u, K, "calibrated_hartley").theta
        r = solvers.solve("lm", X, u, K, start)
        if r.status == "diverged":
            r = solvers.solve("lm", X, u, K, dlt.solve(X, u, K, "calibrated_hartley").theta)
        th = r.theta
        prev = th if r.status != "diverged" else None
        res = camera.residuals(th, X, u, K)
        J = camera.jacobian(th, X, K)
        mp = Rotation.from_matrix(rec.mediapipe_rotation(tk.matrix[k])).as_rotvec()
        row = dict(take=tk.name, frame=int(k), t=float(tk.t[k]), label=lab[k], it_warm=r.iterations, rms=float(np.sqrt(np.mean(res.reshape(-1, 2) ** 2) * 2)),
                   cov=rel.scores(th, J, res)["covariance"], mp_angle=rotation_error_deg(th[:3], mp), dist=float(np.linalg.norm(th[3:])),
                   **dict(zip(("yaw", "pitch", "roll"), euler(th[:3]))), **dict(zip(("mp_yaw", "mp_pitch", "mp_roll"), euler(mp))))
        if j % 10 == 0:  # costlier comparisons on every tenth frame
            d0 = dlt.solve(X, u, K, "calibrated_hartley").theta
            rd = solvers.solve("lm", X, u, K, d0)
            rk = solvers.solve("lm", X, u, K_default, th)
            rw = solvers.solve("lm", X, tk.raw[k, ids], K_default, th)  # no calibration at all: default camera on the distorted landmarks
            row.update(it_dlt=rd.iterations, dlt_same=float(rotation_error_deg(rd.theta[:3], th[:3])),
                       yaw_default=euler(rk.theta[:3])[0], dist_default=float(np.linalg.norm(rk.theta[3:])),
                       yaw_raw=euler(rw.theta[:3])[0], dist_raw=float(np.linalg.norm(rw.theta[3:])))
        if lab[k] in OCCLUDED or j % 10 == 0:
            for loss in ("huber", "tukey"):
                rr = robust.solve(loss, X, u, K, th)
                row[f"{loss}_angle"] = rotation_error_deg(rr.theta[:3], th[:3])
        rows.append(row)
    # Frame-by-frame landmarks (no tracking) on still segments: are VIDEO-mode landmarks smoothed?
    img = rec.load(folder, image=True)
    jit = {}
    for name, src in (("video", tk), ("image", img)):
        m = src.mask("still", skip=1.0) & src.found & img.found
        P = src.u[m][:, ids]
        d2 = P[2:] - 2 * P[1:-1] + P[:-2]
        ok = np.diff(np.flatnonzero(m), 2) == 0 if m.sum() > 3 else np.array([], bool)
        jit[name] = float(1.4826 * np.median(np.abs(d2[np.r_[ok, False, False][:len(d2)]])) / np.sqrt(6)) if ok.any() else np.nan
        angles, covs, cov_yaw, prev = [], [], [], None
        for k in np.flatnonzero(m):
            r = solvers.solve("lm", X, src.u[k, ids], K, prev if prev is not None else np.r_[0, 0, 0, 0, 0, 60.0])
            prev = r.theta
            angles.append(euler(r.theta[:3]))
            res = camera.residuals(r.theta, X, src.u[k, ids], K)
            Jk = camera.jacobian(r.theta, X, K)
            covs.append(rel.scores(r.theta, Jk, res)["covariance"])
            cov_yaw.append(yaw_sd(r.theta, Jk, res))
        A = np.array(angles)
        d2a = A[2:] - 2 * A[1:-1] + A[:-2]
        jit[name + "_yaw_noise"] = float(1.4826 * np.median(np.abs(d2a[:, 0])) / np.sqrt(6)) if len(A) > 3 else np.nan
        # Second differences of independent noise have lag-1 autocorrelation -2/3; a value far from it means the jitter estimate's assumption fails.
        jit[name + "_ac1"] = float(np.corrcoef(d2a[1:, 0], d2a[:-1, 0])[0, 1]) if len(A) > 5 else np.nan
        jit[name + "_cov"] = float(np.median(covs)) if covs else np.nan
        jit[name + "_cov_yaw"] = float(np.median(cov_yaw)) if cov_yaw else np.nan
    return rows, dict(take=tk.name, events=[(e[0], e[1], e[2]) for e in tk.kept_events()], **jit)


def run(out=Path("results/A8")):
    out.mkdir(parents=True, exist_ok=True)
    cal = calibrate(out)
    folders = rec.takes()
    with Pool(min(len(folders), 6)) as pool:
        parts = pool.map(take_job, folders)
    rows = [r for p in parts for r in p[0]]
    jit = [p[1] for p in parts]
    col = lambda k, rows_=rows: np.array([r.get(k, np.nan) for r in rows_], float)
    lab = np.array([r["label"] for r in rows])
    clean, occl = np.isin(lab, CLEAN), np.isin(lab, OCCLUDED)
    yaw, mpyaw = col("yaw"), col("mp_yaw")
    dy = np.abs(yaw - mpyaw)
    bins = [(0, 15), (15, 30), (30, 45), (45, 90)]
    by_bin = [(a, b, float(np.median(dy[clean & (np.abs(mpyaw) >= a) & (np.abs(mpyaw) < b)])), int(np.sum(clean & (np.abs(mpyaw) >= a) & (np.abs(mpyaw) < b))),
               float(np.median(col("mp_angle")[clean & (np.abs(mpyaw) >= a) & (np.abs(mpyaw) < b)]))) for a, b in bins]
    under45 = clean & (np.abs(mpyaw) < 45)
    within5 = float(np.mean(dy[under45] < 5))
    sub = ~np.isnan(col("it_dlt"))
    yd = np.abs(col("yaw_default") - yaw)[sub]
    dr = (col("dist_default") / col("dist"))[sub]
    ydr = np.abs(col("yaw_raw") - yaw)[sub]
    drr = (col("dist_raw") / col("dist"))[sub]
    hub, tuk = col("huber_angle"), col("tukey_angle")
    frac = lambda a, m: float(np.mean(a[m & ~np.isnan(a)] > 5))
    takes = sorted({r["take"] for r in rows})
    per = [[t, int(np.sum(np.array([r["take"] for r in rows]) == t)),
            f"{np.median(col('rms')[np.array([r['take'] for r in rows]) == t]):.1f}",
            f"{np.median(dy[(np.array([r['take'] for r in rows]) == t) & under45]):.1f}°"] for t in takes]
    J = {k: np.array([j[k] for j in jit]) for k in jit[0] if k not in ("take", "events")}
    rms_clean = float(np.median(col("rms")[clean]))
    tabs = [cal["table"],
            report.table("Our pose against MediaPipe's, frames without occlusion", ["|yaw| (MediaPipe)", "Frames", "Median |yaw difference|", "Median angle between the rotations"],
                         [[f"{a} to {b}°", n, f"{m:.1f}°", f"{g:.1f}°"] for a, b, m, n, g in by_bin], f"LM, 30 landmarks, calibrated camera. Within 5° in yaw for |yaw| under 45: {within5:.0%} of frames."),
            report.table("Each take", ["Take", "Frames with a face", "Median residual (px)", "Median |yaw difference| from MediaPipe, |yaw| < 45"], per),
            report.table("Default camera instead of the calibrated one", ["Quantity", "Median", "5% to 95%"],
                         [["|yaw change|", f"{np.median(yd):.2f}°", f"{np.quantile(yd, .05):.2f} to {np.quantile(yd, .95):.2f}°"],
                          ["Distance, default over calibrated", f"{np.median(dr):.3f}", f"{np.quantile(dr, .05):.3f} to {np.quantile(dr, .95):.3f}"],
                          ["|yaw change|, landmarks not undistorted either", f"{np.median(ydr):.2f}°", f"{np.quantile(ydr, .05):.2f} to {np.quantile(ydr, .95):.2f}°"],
                          ["Distance ratio, landmarks not undistorted either", f"{np.median(drr):.3f}", f"{np.quantile(drr, .05):.3f} to {np.quantile(drr, .95):.3f}"]],
                         "Default: focal 600 px at 640 px wide, scaled to 1920 (1800 px), principal point at the center. First two rows: the default camera on landmarks undistorted with the calibration "
                         "(the change of K alone); last two: no calibration at all. Every tenth frame. Distances come from a canonical face, not a measured one."),
            report.table("Residuals and the predicted error", ["Quantity", "Value"],
                         [["Median residual per landmark, clean frames", f"{rms_clean:.1f} px"], ["Same, with hand or phone over the face", f"{np.median(col('rms')[occl]):.1f} px"],
                          ["Median covariance angle, clean frames", f"{np.median(col('cov')[clean]):.2f}°"],
                          ["Landmark jitter while still, VIDEO mode (tracking)", f"{np.nanmedian(J['video']):.2f} px"], ["Same, IMAGE mode (frame by frame)", f"{np.nanmedian(J['image']):.2f} px"],
                          ["Yaw jitter while still, VIDEO / IMAGE mode", f"{np.nanmedian(J['video_yaw_noise']):.2f}° / {np.nanmedian(J['image_yaw_noise']):.2f}°"],
                          ["Covariance angle while still, VIDEO / IMAGE mode", f"{np.nanmedian(J['video_cov']):.2f}° / {np.nanmedian(J['image_cov']):.2f}°"],
                          ["Yaw standard deviation from the covariance while still, VIDEO / IMAGE mode", f"{np.nanmedian(J['video_cov_yaw']):.2f}° / {np.nanmedian(J['image_cov_yaw']):.2f}°"],
                          ["Lag-1 autocorrelation of the yaw second differences, VIDEO / IMAGE (independent noise: -0.67)", f"{np.nanmedian(J['video_ac1']):.2f} / {np.nanmedian(J['image_ac1']):.2f}"]],
                         "Jitter: noise from second differences while the person is still, divided by sqrt(6); this assumes independent noise on a locally smooth signal. Head micro-movements add to it; "
                         "correlated noise or slow errors are not seen by it. Medians over takes."),
            report.table("Robust fits with the hand or phone over the face", ["Fit", "Frames over 5° from least squares, occluded", "Same, other frames (every tenth)"],
                         [["Huber", f"{frac(hub, occl):.0%}", f"{frac(hub, clean):.1%}"], ["Tukey", f"{frac(tuk, occl):.0%}", f"{frac(tuk, clean):.1%}"]]),
            report.table("Where LM starts", ["Start", "Median iterations", "Mean iterations"],
                         [["Previous frame", f"{np.median(col('it_warm')[sub]):.0f}", f"{np.mean(col('it_warm')[sub]):.2f}"],
                          ["DLT of the frame", f"{np.median(col('it_dlt')[sub]):.0f}", f"{np.mean(col('it_dlt')[sub]):.2f}"]],
                         f"Same frames (every tenth). Both reach the same pose within 0.01° in {np.mean(col('dlt_same')[sub] < 0.01):.1%} of them.")]
    for tb in tabs[1:]:
        print("\n##", tb["title"], tb["note"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    ar = ar1_jitter(0.9)
    d = dict(ar=ar, med_under45=float(np.median(dy[under45])), ydr=ydr, drr=drr, cal=cal, by_bin=by_bin, within5=within5, yd=yd, dr=dr, rms=rms_clean, J=J, cov=float(np.median(col("cov")[clean])), hub=frac(hub, occl), tuk=frac(tuk, occl),
             itw=float(np.mean(col("it_warm")[sub])), itd=float(np.mean(col("it_dlt")[sub])))
    show = takes[0]
    T = np.array([r["take"] == show for r in rows])
    ev = next(j["events"] for j in jit if j["take"] == show)

    def draw(plt):
        fig, axs = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, constrained_layout=True, gridspec_kw={"height_ratios": [3, 1.3]})
        bands = {"yaw": "#3987e5", "pitch": "#c98500", "hand": "#d95926", "phone_cover": "#d95926", "phone_look": "#199e70"}
        for ax in axs:
            for lab_, a, b in ev:
                if lab_ in bands:
                    ax.axvspan(a, b, color=bands[lab_], alpha=0.12, lw=0)
        t = col("t")[T]
        axs[0].plot(t, col("mp_yaw")[T], color="#8d98a8", lw=2.5, label="MediaPipe matrix")
        axs[0].plot(t, yaw[T], color="#3987e5", lw=1, label="LM, 30 landmarks, calibrated camera")
        axs[0].set(ylabel="yaw (degrees)")
        axs[0].legend(frameon=False, fontsize=8, loc="upper right")
        axs[1].plot(t, yaw[T] - mpyaw[T], color="#3987e5", lw=0.8)
        axs[1].axhline(0, color="#8d98a8", lw=0.8)
        axs[1].set(ylabel="difference (degrees)", xlabel="time (s)", ylim=(-8, 8))
        span = lambda lab_: next(((x[1], x[2]) for x in ev if x[0] == lab_), None)
        marks = [("turns", span("yaw")), ("nods", span("pitch")), ("phone looks", span("phone_look"))]
        if span("hand") and span("phone_cover"):
            marks.append(("hand, phone over face", (span("hand")[0], span("phone_cover")[1])))
        for name, ab in marks:
            if ab:
                axs[0].text((ab[0] + ab[1]) / 2, axs[0].get_ylim()[1], name, ha="center", va="bottom", fontsize=8)
        return fig

    report.save(out, SEED, len(rows), PREDICTION, claims(d), tables=tabs,
                figures=[report.figure(out, "take", f"One take, {show}: our yaw against MediaPipe's",
                                       "Shaded: head turns (blue), pitch (amber), hand or phone over the face (red), looks at the phone (green). Not a validation: both fit the same landmarks to the same face.", draw)],
                recommendation="On real MediaPipe landmarks: LM from the previous frame with the calibrated camera. The calibration matters for distance, hardly for angles. "
                               "Robust losses and the covariance angle, useful on the synthetic problems, did not show their use here; without a true pose we cannot say whether they would help, "
                               "only that the covariance does not describe the frame-to-frame variation, which points to a slow or systematic error.")
    return d


def claims(d):
    c, J, bb = d["cal"], d["J"], d["by_bin"]
    return [
        ("Our calibration matches OpenCV (focal {a:.1f} against {b:.1f} px, RMS {c:.3f} px both), as predicted; held-out photos reproject with median {e:.2f} px but up to {f:.2f}, so the 1 px bound holds for most photos, not all. The held-out test leaves each photo out of the camera fit but refits its own pose.",
         {"a": c["ours"].K[0, 0], "b": c["K_cv"][0, 0], "c": c["ours"].rms, "e": float(np.median(c["held"])), "f": float(np.max(c["held"]))},
         np.max(np.abs(c["ours"].K[[0, 1, 0, 1], [0, 1, 2, 2]] / c["K_cv"][[0, 1, 0, 1], [0, 1, 2, 2]] - 1)) < 0.01 and np.median(c["held"]) < 1 and abs(c["ours"].rms - c["rms_cv"]) < 1e-3),
        ("LM agrees with MediaPipe's matrix within 5 degrees in yaw on {a:.0%} of clean frames with |yaw| under 45 (median difference {b:.1f} degrees), and a little less near the profile ({e:.1f}). This is not a validation: both fit the same landmarks to the same canonical face, and neither is checked against a true pose.",
         {"a": d["within5"], "b": d["med_under45"], "e": bb[3][2]}, d["within5"] > 0.95 and bb[3][2] > bb[0][2]),
        ("The default camera on the undistorted landmarks changes yaw by only {a:.2f} degrees in the median, but puts the head {b:.0%} farther away, as predicted. Skipping the calibration altogether (no undistortion either) gives {c:.2f} degrees and {e:+.0%}.",
         {"a": float(np.median(d["yd"])), "b": float(np.median(d["dr"]) - 1), "c": float(np.median(d["ydr"])), "e": float(np.median(d["drr"]) - 1)},
         np.median(d["yd"]) < 2 and np.median(d["dr"]) > 1.2),
        ("Residuals are {a:.1f} px per landmark, inside the predicted 3 to 10. A hypothesis, not tested here: MediaPipe's landmarks do not follow a rigid canonical face.",
         {"a": d["rms"]}, 3 < d["rms"] < 10),
        ("The covariance does not describe the frame-to-frame variation, against the prediction that it would be too small: on still frames processed one by one it predicts a yaw standard deviation of {a:.2f} degrees, while the yaw jitters by {b:.2f}. The second differences have lag-1 autocorrelation {c:.2f} instead of the -0.67 of independent noise, so the jitter estimate is low. Noise correlated from frame to frame like an AR(1) process cannot explain this: even at correlation 0.9 it gives {ar:.2f} and an estimate low by only {f:.1f} times, short of the gap of {r:.0f} times (a simulation). A slow or systematic error would explain the rest; the data cannot say which.",
         {"a": float(np.nanmedian(J["image_cov_yaw"])), "b": float(np.nanmedian(J["image_yaw_noise"])), "c": float(np.nanmedian(J["image_ac1"])),
          "r": float(np.nanmedian(J["image_cov_yaw"]) / np.nanmedian(J["image_yaw_noise"])), "ar": d["ar"][0], "f": d["ar"][1]},
         np.nanmedian(J["image_cov_yaw"]) > 2 * d["ar"][1] * np.nanmedian(J["image_yaw_noise"]) and np.nanmedian(J["image_ac1"]) > d["ar"][0]),
        ("MediaPipe's tracking smooths its landmarks: while still they jitter by {a:.2f} px in VIDEO mode and {b:.2f} px frame by frame, so consecutive frames are not independent.",
         {"a": float(np.nanmedian(J["video"])), "b": float(np.nanmedian(J["image"]))}, np.nanmedian(J["image"]) > 3 * np.nanmedian(J["video"])),
        ("With the hand or the phone over the face, Huber and Tukey move the pose by over 5 degrees in {a:.0%} and {b:.0%} of frames, against the prediction of a third: the robust fits find no outliers of the kind simulated in A5. A hypothesis, not checked: MediaPipe draws a plausible whole face even when part of it is covered. Which pose is right cannot be told without a true pose.",
         {"a": d["hub"], "b": d["tuk"]}, max(d["hub"], d["tuk"]) < 0.05),
        ("Starting from the previous frame takes {a:.2f} LM iterations on average against {b:.2f} from the DLT, as predicted.", {"a": d["itw"], "b": d["itd"]}, d["itw"] < d["itd"])]
