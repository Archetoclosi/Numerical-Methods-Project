"""Photos of the printed chessboard with the Mac webcam, opened as Sigillum opens it. No window needed.

Usage: python tools/calibration_capture.py
It saves a photo whenever the board is found in a new position (moved or tilted since the last photo), up to 25,
and prints its progress. Photos go to recordings/calibration/, which git ignores; the camera size is in size.txt.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PATTERN, TARGET = (9, 6), 25
OUT = Path(__file__).parents[1] / "recordings" / "calibration"


def pose_key(corners, w, h):
    """Where the board is and how it is tilted, roughly, to tell new views from repeated ones."""
    c = corners.reshape(-1, 2)
    center = c.mean(axis=0) / [w, h]
    span = np.ptp(c, axis=0) / [w, h]
    top, bottom = np.linalg.norm(c[8] - c[0]), np.linalg.norm(c[-1] - c[-9])  # perspective along the board
    return np.r_[center, span, top / bottom]


def main(index=0):
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(index)  # no size requested: same default as Sigillum
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera not available: allow the terminal in System Settings > Privacy & Security > Camera.")
    h, w = frame.shape[:2]
    (OUT / "size.txt").write_text(f"{w} {h}\n")
    keys, last = [], 0.0
    print(f"Camera gives {w} x {h}. Show the board to the camera and move it slowly: near, far, left, right, corners, tilted.")
    while len(keys) < TARGET:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)
        if not found or time.time() - last < 1.0:
            continue
        k = pose_key(corners, w, h)
        if keys and min(np.abs(np.array(keys) - k).max(axis=1)) < 0.08:
            continue  # too similar to a photo already taken
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharp < 50:
            print("  board found but blurred: hold it still")
            continue
        cv2.imwrite(str(OUT / f"board_{len(keys):02d}.png"), frame)
        keys.append(k)
        last = time.time()
        print(f"  photo {len(keys)}/{TARGET}  (center {k[0]:.2f}, {k[1]:.2f}; size {k[2]:.2f}; tilt {k[4]:.2f})")
    cap.release()
    print(f"Done: {len(keys)} photos in {OUT}")


if __name__ == "__main__":
    main()
