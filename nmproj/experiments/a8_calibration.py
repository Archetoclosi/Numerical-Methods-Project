"""A8, part 1: our calibration of the Mac webcam against OpenCV, and on photos left out."""
import json
from pathlib import Path

import cv2
import numpy as np

from ..methods import calibration as cal
from . import report

PHOTOS = Path(__file__).parents[2] / "recordings" / "calibration"
SEED, FOLDS = 20261126, 7


def corners():
    out = []
    for f in sorted(PHOTOS.glob("board_*.png")):
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        ok, c = cv2.findChessboardCorners(g, (9, 6))
        if ok:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
            out.append(c.reshape(-1, 2).astype(float))
    return out


def held_out_error(c, board, x):
    """Reprojection error on a photo not used for the calibration: its pose is fitted with K and distortion fixed."""
    und = cal.undistort(x, c.K, c.dist)
    H = cal.homography(board, und)
    pose = cal.extrinsics(H, c.K)
    from ..methods import solvers
    X3 = np.c_[board, np.zeros(len(board))]
    fit = solvers.solve("lm", X3, und, c.K, pose)
    P = (X3 @ cv2.Rodrigues(fit.theta[:3])[0].T + fit.theta[3:])
    proj = cal.distort(P[:, :2] / P[:, 2:], c.dist) @ c.K[:2, :2].T + c.K[:2, 2]
    return float(np.sqrt(np.mean(np.sum((proj - x) ** 2, axis=1))))


def run(out=Path("results/A8")):
    out.mkdir(parents=True, exist_ok=True)
    w, h = map(int, (PHOTOS / "size.txt").read_text().split())
    imgs = corners()
    board = cal.chessboard()
    ours = cal.calibrate(board, imgs)
    obj = [np.c_[board, np.zeros(len(board))].astype(np.float32)] * len(imgs)
    rms_cv, K_cv, d_cv, *_ = cv2.calibrateCamera(obj, [x.astype(np.float32).reshape(-1, 1, 2) for x in imgs], (w, h), None, None)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(imgs))
    held, focal = [], []
    for fold in np.array_split(order, FOLDS):
        train = [imgs[i] for i in order if i not in fold]
        c = cal.calibrate(board, train)
        focal.append(c.K[0, 0])
        held += [held_out_error(c, board, imgs[i]) for i in fold]
    (out / "camera.json").write_text(json.dumps({"width": w, "height": h, "K": ours.K.tolist(), "dist": ours.dist.tolist(), "rms": ours.rms,
                                                 "views": len(imgs)}, indent=1) + "\n")
    rel = abs(ours.K[0, 0] / K_cv[0, 0] - 1)
    tab = report.table("Calibration of the Mac webcam", ["Quantity", "Ours", "OpenCV"],
                       [["fx, fy (px)", f"{ours.K[0, 0]:.1f}, {ours.K[1, 1]:.1f}", f"{K_cv[0, 0]:.1f}, {K_cv[1, 1]:.1f}"],
                        ["cx, cy (px)", f"{ours.K[0, 2]:.1f}, {ours.K[1, 2]:.1f}", f"{K_cv[0, 2]:.1f}, {K_cv[1, 2]:.1f}"],
                        ["k1, k2, p1, p2, k3", ", ".join(f"{v:.4f}" for v in ours.dist), ", ".join(f"{v:.4f}" for v in d_cv.ravel())],
                        ["RMS reprojection error (px)", f"{ours.rms:.3f}", f"{rms_cv:.3f}"],
                        ["Closed-form start, fx (px)", f"{ours.initial_K[0, 0]:.1f}", "–"],
                        ["Held-out photos, RMS error (px)", f"median {np.median(held):.2f}, worst {np.max(held):.2f}", "–"],
                        ["fx over 7 folds (px)", f"{np.min(focal):.1f} to {np.max(focal):.1f}", "–"]],
                       f"{len(imgs)} photos at {w} x {h}, 9 x 6 corners of 25 mm. Held out: 7 folds; each photo's pose is fitted with the camera of the other folds.")
    for r in tab["rows"]:
        print("  ".join(r))
    return dict(ours=ours, K_cv=K_cv, rms_cv=rms_cv, rel=rel, held=held, focal=focal, table=tab)


if __name__ == "__main__":
    run()
