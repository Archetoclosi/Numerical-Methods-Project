"""Photos of the printed chessboard with the Mac webcam, opened as Sigillum opens it, with a live window.

Usage:  .venv-capture/bin/python tools/calibration_capture.py [total photos, default 25]
        (.venv-capture has OpenCV with windows; create it with
         uv venv --python 3.11 .venv-capture && uv pip install --python .venv-capture/bin/python -r tools/requirements-capture.lock.txt)

The window shows the found corners and, in green, the parts of the image already covered by saved photos.
Space saves a photo when the board is found (or turn on automatic saving with a). q quits.
Photos go to recordings/calibration/, which git ignores; the camera size is in size.txt.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PATTERN, TARGET = (9, 6), 25
OUT = Path(__file__).parents[1] / "recordings" / "calibration"


def pose_key(corners, w, h):
    """Where the board is, how big and how tilted, roughly, to tell new views from repeated ones."""
    c = corners.reshape(-1, 2)
    top, bottom = np.linalg.norm(c[8] - c[0]), np.linalg.norm(c[-1] - c[-9])
    left, right = np.linalg.norm(c[-9] - c[0]), np.linalg.norm(c[-1] - c[8])
    return np.r_[c.mean(axis=0) / [w, h], np.ptp(c, axis=0) / [w, h], top / bottom, left / right]


def main(index=0, target=TARGET):
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(index)  # no size requested: same default as Sigillum
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera not available: allow the terminal in System Settings > Privacy & Security > Camera.")
    h, w = frame.shape[:2]
    (OUT / "size.txt").write_text(f"{w} {h}\n")
    coverage = np.zeros((h, w), np.uint8)
    keys, auto, last, note = [], False, 0.0, ""
    for p in sorted(OUT.glob("board_*.png")):  # continue an earlier session
        g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
        f, c = cv2.findChessboardCorners(g, PATTERN)
        if f:
            keys.append(pose_key(c, w, h))
            cv2.fillConvexPoly(coverage, cv2.convexHull(c.reshape(-1, 2).astype(np.int32)), 255)
    print(f"Camera gives {w} x {h}. First turn off Control Center > Video Effects (Center Stage, Portrait, Studio Light, Reactions).")
    print("Space: save, a: automatic saving on/off, q: quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        green = np.zeros_like(view)
        green[:, :, 1] = coverage
        view = cv2.addWeighted(view, 1.0, green, 0.35, 0)
        new = sharp = False
        if found:
            cv2.drawChessboardCorners(view, PATTERN, corners, found)
            k = pose_key(corners, w, h)
            new = not keys or min(np.abs(np.array(keys) - k).max(axis=1)) >= 0.08
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var() >= 50
        key = cv2.waitKey(1) & 0xFF
        want = key == ord(" ") or (auto and new and time.time() - last > 1.0)
        if want and found and sharp:
            cv2.imwrite(str(OUT / f"board_{len(keys):02d}.png"), frame)
            keys.append(k)
            cv2.fillConvexPoly(coverage, cv2.convexHull(corners.reshape(-1, 2).astype(np.int32)), 255)
            last, note = time.time(), "saved" if new else "saved (similar to an earlier photo)"
        elif want and found:
            note = "blurred: hold the board still"
        if key == ord("a"):
            auto = not auto
        if key == ord("q") or len(keys) >= target:
            break
        state = "no board" if not found else ("new position" if new else "position already taken")
        lines = [f"photos {len(keys)}/{target}   {state}   automatic {'on' if auto else 'off'} (a)",
                 f"image covered: {np.mean(coverage > 0):.0%}   {note if time.time() - last < 1.5 else ''}",
                 "space: save   q: quit"]
        for i, text in enumerate(lines):
            cv2.putText(view, text, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(view, text, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255) if not found else (80, 255, 80), 2)
        cv2.imshow("Calibration", view)
    cap.release()
    cv2.destroyAllWindows()
    print(f"{len(keys)} photos in {OUT}; image covered {np.mean(coverage > 0):.0%}")


if __name__ == "__main__":
    main(target=int(sys.argv[1]) if len(sys.argv) > 1 else TARGET)
