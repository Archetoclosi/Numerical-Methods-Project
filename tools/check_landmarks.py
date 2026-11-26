"""Is a recorded session good in terms of landmarks? Numbers, plus pictures for a person to look at.

Usage:  .venv-capture/bin/python tools/check_landmarks.py recordings/sessions/<folder>
Writes <folder>/check/: contact_sheet.jpg (one frame per instruction, landmarks drawn) and overlay.mp4 (the first 40 s and the phone part, landmarks drawn).
These pictures show faces: they stay in recordings/, like the videos.
"""
import csv
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

RIGID = [1, 4, 6, 33, 133, 263, 362, 168, 197, 195, 5, 2]
EYES = {"left": (33, 133, 159, 145, 468), "right": (263, 362, 386, 374, 473)}


def numbers(u, found, t, events):
    out = {}
    ok = np.flatnonzero(found)
    # Sudden jumps: a rigid landmark moving more than 8% of the eye-corner distance between consecutive frames, when the frames are 1/30 s apart.
    scale = np.linalg.norm(u[:, 33] - u[:, 263], axis=1)
    with np.errstate(all="ignore"):
        step = np.nanmax(np.linalg.norm(np.diff(u[:, RIGID], axis=0), axis=2), axis=1) / scale[1:]
    both = found[1:] & found[:-1] & (np.diff(t) < 0.05)
    out["jumps"] = int(np.sum(step[both] > 0.08))
    out["jump_frames"] = (np.flatnonzero(both & (step > 0.08)) + 1)[:10].tolist()
    # Iris inside the eye: between the corners and between the lids.
    inside = []
    for a, b, top, bot, iris in EYES.values():
        x = (u[ok, iris, 0] - np.minimum(u[ok, a, 0], u[ok, b, 0])) / np.abs(u[ok, a, 0] - u[ok, b, 0])
        y = (u[ok, iris, 1] - u[ok, top, 1]) / (u[ok, bot, 1] - u[ok, top, 1])
        inside.append((x > 0) & (x < 1) & (y > -0.6) & (y < 1.6))
    out["iris_inside"] = float(np.mean(inside[0] & inside[1]))
    # Shape over time: ratio of two rigid distances (nose length over eye-corner distance), on frontal frames only.
    nose = np.linalg.norm(u[ok, 168] - u[ok, 4], axis=1) / scale[ok]
    out["shape_spread"] = float(np.nanstd(nose[:300]) / np.nanmean(nose[:300])) if len(nose) > 50 else np.nan
    per = {}
    for r in events:
        m = (t >= float(r[3])) & (t < float(r[4]))
        per.setdefault(r[1], []).append(found[m].mean() if m.any() else np.nan)
    out["found_by_part"] = {k: float(np.nanmean(v)) for k, v in per.items()}
    return out


def draw(frame, pts, color=(0, 255, 0)):
    for x, y in pts[~np.isnan(pts[:, 0])].astype(int):
        cv2.circle(frame, (x, y), 1, color, -1)
    for k in (468, 473):
        if not np.isnan(pts[k, 0]):
            cv2.circle(frame, tuple(pts[k].astype(int)), 4, (0, 0, 255), -1)
    for k in RIGID:
        if not np.isnan(pts[k, 0]):
            cv2.circle(frame, tuple(pts[k].astype(int)), 3, (255, 200, 0), -1)
    return frame


def main(folder):
    folder = Path(folder)
    z = np.load(folder / "landmarks.npz")
    u, found, t = z["u"].astype(float), z["found"], z["seconds"]
    events = list(csv.reader(open(folder / "events.csv")))[1:]
    n = numbers(u, found, t, events)
    print(f"Face found: {found.mean():.0%}")
    print(f"Sudden jumps of the landmarks: {n['jumps']} (first frames: {n['jump_frames']})")
    print(f"Iris inside both eyes: {n['iris_inside']:.1%} of the frames with a face")
    print(f"Face shape change while still: {n['shape_spread']:.1%}")
    for k, v in n["found_by_part"].items():
        print(f"  {k:12s} face found {v:.0%}")
    out = folder / "check"
    out.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    tiles = []
    seen = set()
    for r in events:
        if r[1] in seen or r[1] == "end":
            continue
        seen.add(r[1])
        mid = (float(r[3]) + float(r[4])) / 2
        k = int(np.argmin(np.abs(t - mid)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, fr = cap.read()
        if not ok:
            continue
        fr = draw(fr, u[k]) if found[k] else fr
        cv2.putText(fr, f"{r[1]}  {'' if found[k] else 'NO FACE'}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
        tiles.append(cv2.resize(fr, (640, 360)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(out / "contact_sheet.jpg"), sheet)
    phone = [float(r[3]) for r in events if r[1] == "phone_cover"]
    spans = [(0.0, 40.0)] + ([(phone[0], phone[0] + 40)] if phone else [])
    wr = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for a, b in spans:
        for k in np.flatnonzero((t >= a) & (t < b)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, fr = cap.read()
            if ok:
                wr.write(cv2.resize(draw(fr, u[k]) if found[k] else fr, (960, 540)))
    wr.release()
    print(f"Pictures to look at: {out / 'contact_sheet.jpg'} and {out / 'overlay.mp4'}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames without a face
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
