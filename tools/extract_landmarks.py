"""Landmarks of every frame of a recorded session, with MediaPipe FaceLandmarker (offline, after the recording).

Usage:  .venv-capture/bin/python tools/extract_landmarks.py recordings/sessions/<session folder>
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


def main(folder):
    folder = Path(folder)
    if not MODEL.exists():
        sys.exit(f"Missing {MODEL}: copy face_landmarker.task there.")
    times = np.loadtxt(folder / "frames.csv", delimiter=",", skiprows=1)[:, 1]
    options = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO,
                                           num_faces=1, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    U, Mtx, found = np.full((n, 478, 2), np.nan, np.float32), np.full((n, 4, 4), np.nan), np.zeros(n, bool)
    with vision.FaceLandmarker.create_from_options(options) as lm:
        for k in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame[:, :, ::-1]))
            res = lm.detect_for_video(image, int(1000 * times[min(k, len(times) - 1)]))
            if res.face_landmarks:
                U[k] = [(p.x * w, p.y * h) for p in res.face_landmarks[0]]
                Mtx[k] = np.array(res.facial_transformation_matrixes[0])
                found[k] = True
            if k % 300 == 0:
                print(f"  frame {k}/{n}")
    np.savez_compressed(folder / "landmarks.npz", u=U, matrix=Mtx, found=found, seconds=times[:n])
    print(f"Face found in {found.mean():.0%} of {n} frames; saved {folder / 'landmarks.npz'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
