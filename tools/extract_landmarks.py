"""Landmarks of every frame of a recorded session, with MediaPipe FaceLandmarker (offline, after the recording).

Usage:  .venv-capture/bin/python tools/extract_landmarks.py recordings/sessions/<session folder> [image]
With "image", each frame is processed on its own (no tracking across frames) and saved as landmarks_image.npz; only the
segments labelled still and gaze_dot are processed, to measure how much the tracking of VIDEO mode smooths the landmarks.
Writes landmarks.npz in the same folder: u (frames x 478 x 2, pixels, NaN without a face), matrix (frames x 4 x 4, MediaPipe's
facial transformation, NaN without a face), found (frames). The model file is recordings/models/face_landmarker.task (from Sigillum, Apache 2.0).
"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = Path(__file__).parents[1] / "recordings" / "models" / "face_landmarker.task"


def main(folder, image=False):
    folder = Path(folder)
    import csv
    keep = None
    if image:
        ev = list(csv.reader(open(folder / "events.csv")))[1:]
        spans = [(float(r[3]), float(r[4])) for r in ev if r[1] in ("still", "gaze_dot")]
    if not MODEL.exists():
        sys.exit(f"Missing {MODEL}: copy face_landmarker.task there.")
    times = np.loadtxt(folder / "frames.csv", delimiter=",", skiprows=1)[:, 1]
    options = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.IMAGE if image else vision.RunningMode.VIDEO,
                                           num_faces=1, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if image:
        keep = np.zeros(n, bool)
        for a, b in spans:
            keep |= (times[:n] >= a) & (times[:n] < b)
    U, Mtx, found = np.full((n, 478, 2), np.nan, np.float32), np.full((n, 4, 4), np.nan), np.zeros(n, bool)
    with vision.FaceLandmarker.create_from_options(options) as lm:
        for k in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            if keep is not None and not keep[k]:
                continue
            h, w = frame.shape[:2]
            picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame[:, :, ::-1]))
            res = lm.detect(picture) if image else lm.detect_for_video(picture, int(1000 * times[min(k, len(times) - 1)]))
            if res.face_landmarks:
                U[k] = [(p.x * w, p.y * h) for p in res.face_landmarks[0]]
                Mtx[k] = np.array(res.facial_transformation_matrixes[0])
                found[k] = True
            if k % 300 == 0:
                print(f"  frame {k}/{n}")
    name = "landmarks_image.npz" if image else "landmarks.npz"
    np.savez_compressed(folder / name, u=U, matrix=Mtx, found=found, seconds=times[:n], processed=keep if keep is not None else np.ones(n, bool))
    print(f"Face found in {found.mean():.0%} of {n} frames; saved {folder / name}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "image"):
        sys.exit(__doc__)
    main(sys.argv[1], len(sys.argv) == 3)
