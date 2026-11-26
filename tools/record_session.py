"""Guided recording for A8: voice and on-screen instructions, raw video with the time of every frame, instruction times.

Usage:  .venv-capture/bin/python tools/record_session.py A 1 glasses      (person letter, take number, glasses or no-glasses)
Keys in the window: e confirms that macOS video effects are off, then space starts; q stops early (what was recorded is kept).

Output in recordings/sessions/<person>_<take>_<date-time>/: video.mp4 (raw frames, no overlay), frames.csv (frame, seconds),
events.csv (segment, label, instruction, start, end, target on the screen for gaze dots), meta.json.
The window is full screen: gaze targets appear as dots at known places. Faces: never commit or share this folder.
"""
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parents[1]
AUDIO = ROOT / "recordings" / "audio"
VOICE = "Alice"
VERSION = 2


DOTS = [(0.5, 0.5), (0.08, 0.1), (0.5, 0.1), (0.92, 0.1), (0.92, 0.5), (0.92, 0.9), (0.5, 0.9), (0.08, 0.9), (0.08, 0.5)]
DOT_TEXT = "Segui il punto con gli occhi, senza muovere la testa."
BACK = "Riponi il telefono e guarda lo schermo."


def script(seed):
    """(label, instruction, seconds, target) with target = (x, y) on the screen in [0, 1] for gaze dots, else None.

    Version 2. Phone cues in the natural part fall at random times, fixed by the seed, and do not say how to look.
    """
    dots = [("gaze_dot", DOT_TEXT, 2.5, d) for d in DOTS]
    s = [("still", "Guarda dritto lo schermo e resta fermo.", 10, None), *dots,
         ("yaw", "Gira lentamente la testa verso sinistra fino al profilo, poi verso destra fino al profilo. Ripeti due volte.", 25, None),
         ("pitch", "Alza lentamente la testa verso l'alto, poi abbassala verso il basso. Ripeti due volte.", 15, None),
         ("roll", "Inclina la testa verso la spalla sinistra, poi verso la destra, senza girarla: il naso resta verso lo schermo. Ripeti due volte.", 18, None),
         ("hand", "Passa lentamente una mano davanti al viso, coprendo occhi, naso e bocca a turno.", 15, None),
         ("phone_cover", "Tieni il telefono a pochi centimetri dal viso: copri prima un occhio, poi la bocca.", 15, None),
         ("still", "Torna a guardare lo schermo, fermo.", 5, None),
         ("phone_eyes", "Prendi il telefono, tienilo in basso sotto lo schermo e guardalo abbassando solo gli occhi.", 8, None),
         ("back", BACK, 5, None),
         ("phone_head", "Ora guarda il telefono in basso abbassando la testa.", 8, None),
         ("back", BACK, 5, None)]
    rng = random.Random(seed)
    for _ in range(4):
        s.append(("natural", "Guarda lo schermo con naturalezza.", rng.randint(8, 16), None))
        s.append(("phone_look", "Prendi il telefono e leggilo.", rng.randint(5, 8), None))
    s += [("natural", "Guarda lo schermo con naturalezza.", 8, None), *dots, ("end", "Fine della registrazione. Grazie.", 3, None)]
    return s


def screen():
    """Size of the main display in points and in millimeters (for converting targets into angles later)."""
    try:
        import AppKit
        import Quartz
        f = AppKit.NSScreen.mainScreen().frame()
        mm = Quartz.CGDisplayScreenSize(Quartz.CGMainDisplayID())
        return int(f.size.width), int(f.size.height), round(mm.width, 1), round(mm.height, 1)
    except Exception:
        return 1728, 1117, None, None


def audio_for(text):
    """Speech file for a sentence, made once with macOS say."""
    AUDIO.mkdir(parents=True, exist_ok=True)
    f = AUDIO / f"{hashlib.sha1((VOICE + text).encode()).hexdigest()[:12]}.aiff"
    if not f.exists():
        subprocess.run(["say", "-v", VOICE, "-o", str(f), text], check=True)
    return f


def overlay(img, lines, color=(255, 255, 255)):
    for i, text in enumerate(lines):
        y = 50 + 48 * i
        cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)


def wrap(text, n=60):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


def compose(frame, W, H, lines, color, target=None):
    """What the screen shows: the mirrored camera scaled to the screen, or a dark screen with the target dot."""
    if target is not None:
        view = np.full((H, W, 3), 25, np.uint8)
        x, y = int(target[0] * W), int(target[1] * H)
        cv2.circle(view, (x, y), 22, (255, 255, 255), -1)
        cv2.circle(view, (x, y), 5, (0, 0, 255), -1)
    else:
        f = cv2.flip(frame, 1)
        sc = min(W / f.shape[1], H / f.shape[0])
        small = cv2.resize(f, (int(f.shape[1] * sc), int(f.shape[0] * sc)))
        view = np.zeros((H, W, 3), np.uint8)
        y0, x0 = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
        view[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    overlay(view, lines, color)
    return view


def main():
    if len(sys.argv) != 4 or not sys.argv[1].isalpha() or len(sys.argv[1]) != 1 or sys.argv[3] not in ("glasses", "no-glasses"):
        sys.exit("Usage: record_session.py <person letter> <take number> glasses|no-glasses, for example: record_session.py A 1 glasses")
    person, take, glasses = sys.argv[1].upper(), int(sys.argv[2]), sys.argv[3] == "glasses"
    seed = ord(person) * 100 + take
    steps = script(seed)
    print("Preparing the voice...")
    files = [audio_for(text) for _, text, _, _ in steps]
    W, H, mm_w, mm_h = screen()
    cv2.namedWindow("Recording", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Recording", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cap = cv2.VideoCapture(0)  # default size, as in the calibration
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera not available: allow the terminal in System Settings > Privacy & Security > Camera.")
    h, w = frame.shape[:2]
    size = (ROOT / "recordings" / "calibration" / "size.txt")
    if size.exists() and size.read_text().split() != [str(w), str(h)]:
        sys.exit(f"The camera gives {w} x {h}, but it was calibrated at {size.read_text().strip()}: stop and check.")
    # Camera check: the person sees themselves before starting.
    confirmed = False
    while True:
        ok, frame = cap.read()
        if not confirmed:
            lines = [f"Persona {person}, ripresa {take}.", "Centro di controllo > Effetti video: spegni Inquadratura automatica,",
                     "Ritratto, Luce studio, Reazioni. Poi premi E per confermare."]
        else:
            lines = ["Effetti video spenti.", "Viso al centro, a circa 50 cm. Spazio per iniziare, q per uscire."]
        cv2.imshow("Recording", compose(frame, W, H, lines, (80, 255, 80) if confirmed else (255, 255, 255)))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            return
        if k == ord("e"):
            confirmed = True
        if k == ord(" ") and confirmed:
            break
    out = ROOT / "recordings" / "sessions" / f"{person}_{take}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    # Measure the frame rate for the container; the true time of every frame goes to frames.csv.
    t0, n = time.time(), 0
    while n < 30:
        cap.read()
        n += 1
    fps = n / (time.time() - t0)
    writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), round(fps), (w, h))
    frames, events = [], []
    start = time.perf_counter()
    stopped = False
    previous = None
    for (label, text, dur, target), f in zip(steps, files):
        if text != previous:  # the dot sequence is announced once
            subprocess.Popen(["afplay", str(f)])
        previous = text
        a = time.perf_counter() - start
        while time.perf_counter() - start - a < dur:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.perf_counter() - start
            writer.write(frame)
            frames.append((len(frames), round(t, 4)))
            left = dur - (t - a)
            lines = [text] if target is not None else wrap(text) + [f"{left:4.0f} s"]
            cv2.imshow("Recording", compose(frame, W, H, lines, (80, 255, 80) if label.startswith("phone") and label != "phone_cover" else (255, 255, 255), target))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stopped = True
                break
        events.append((len(events), label, text, round(a, 4), round(time.perf_counter() - start, 4), *(target if target else ("", ""))))
        if stopped:
            break
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    with open(out / "frames.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("frame", "seconds"), *frames])
    with open(out / "events.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("segment", "label", "instruction", "start", "end", "target_x", "target_y"), *events])
    (out / "meta.json").write_text(json.dumps({"person": person, "take": take, "glasses": glasses, "seed": seed, "script_version": VERSION, "width": w, "height": h,
                                               "nominal_fps": round(fps, 2), "video_effects_off_confirmed": True,
                                               "screen_points": [W, H], "screen_mm": [mm_w, mm_h], "targets_in": "fractions of the screen, from the top left", "frames": len(frames), "stopped_early": stopped,
                                               "duration": frames[-1][1] if frames else 0}, indent=1) + "\n")
    print(f"Saved {len(frames)} frames ({frames[-1][1] if frames else 0:.0f} s) in {out}" + ("  (stopped early)" if stopped else ""))


if __name__ == "__main__":
    main()
