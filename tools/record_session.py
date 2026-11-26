"""Guided recording for A8: voice and on-screen instructions, raw video with the time of every frame, instruction times.

Usage:  .venv-capture/bin/python tools/record_session.py A 1      (person letter, take number)
Keys in the window: e confirms that macOS video effects are off, then space starts; q stops early (what was recorded is kept).

Output in recordings/sessions/<person>_<take>_<date-time>/: video.mp4 (raw frames, no overlay), frames.csv (frame, seconds),
events.csv (segment, label, instruction, start, end), meta.json. Faces: never commit or share this folder.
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

ROOT = Path(__file__).parents[1]
AUDIO = ROOT / "recordings" / "audio"
VOICE = "Alice"
VERSION = 1


def script(seed):
    """(label, instruction, seconds). Phone cues in the natural part fall at random times, fixed by the seed."""
    s = [("still", "Guarda dritto lo schermo e resta fermo.", 15),
         ("yaw", "Gira lentamente la testa verso sinistra fino al profilo, poi verso destra fino al profilo. Ripeti due volte.", 25),
         ("pitch", "Alza lentamente la testa verso l'alto, poi abbassala verso il basso. Ripeti due volte.", 15),
         ("roll", "Inclina la testa verso la spalla sinistra, poi verso la spalla destra. Ripeti due volte.", 15),
         ("hand", "Passa lentamente una mano davanti al viso, coprendo occhi, naso e bocca a turno.", 15),
         ("phone", "Tieni il telefono davanti a una parte del viso, spostandolo lentamente.", 15),
         ("still", "Torna a guardare lo schermo, fermo.", 5)]
    rng = random.Random(seed)
    for _ in range(4):
        s.append(("natural", "Guarda lo schermo con naturalezza.", rng.randint(8, 16)))
        s.append(("phone_look", "Guarda il telefono, come per leggere un messaggio.", rng.randint(4, 8)))
    s.append(("natural", "Guarda lo schermo con naturalezza.", 8))
    s.append(("end", "Fine della registrazione. Grazie.", 3))
    return s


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


def main():
    if len(sys.argv) < 3 or not sys.argv[1].isalpha() or len(sys.argv[1]) != 1:
        sys.exit("Usage: record_session.py <person letter> <take number>, for example: record_session.py A 1")
    person, take = sys.argv[1].upper(), int(sys.argv[2])
    seed = ord(person) * 100 + take
    steps = script(seed)
    print("Preparing the voice...")
    files = [audio_for(text) for _, text, _ in steps]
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
        view = cv2.flip(frame, 1)
        if not confirmed:
            lines = [f"Persona {person}, ripresa {take}.", "Centro di controllo > Effetti video: spegni Inquadratura automatica,",
                     "Ritratto, Luce studio, Reazioni. Poi premi E per confermare."]
        else:
            lines = ["Effetti video spenti.", "Viso al centro, a circa 50 cm. Spazio per iniziare, q per uscire."]
        overlay(view, lines, (80, 255, 80) if confirmed else (255, 255, 255))
        cv2.imshow("Recording", view)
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
    for (label, text, dur), f in zip(steps, files):
        subprocess.Popen(["afplay", str(f)])
        a = time.perf_counter() - start
        while time.perf_counter() - start - a < dur:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.perf_counter() - start
            writer.write(frame)
            frames.append((len(frames), round(t, 4)))
            view = cv2.flip(frame, 1)
            left = dur - (t - a)
            overlay(view, wrap(text) + [f"{left:4.0f} s"], (80, 255, 80) if label == "phone_look" else (255, 255, 255))
            cv2.imshow("Recording", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stopped = True
                break
        events.append((len(events), label, text, round(a, 4), round(time.perf_counter() - start, 4)))
        if stopped:
            break
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    with open(out / "frames.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("frame", "seconds"), *frames])
    with open(out / "events.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("segment", "label", "instruction", "start", "end"), *events])
    (out / "meta.json").write_text(json.dumps({"person": person, "take": take, "seed": seed, "script_version": VERSION, "width": w, "height": h,
                                               "nominal_fps": round(fps, 2), "video_effects_off_confirmed": True, "frames": len(frames), "stopped_early": stopped,
                                               "duration": frames[-1][1] if frames else 0}, indent=1) + "\n")
    print(f"Saved {len(frames)} frames ({frames[-1][1] if frames else 0:.0f} s) in {out}" + ("  (stopped early)" if stopped else ""))


if __name__ == "__main__":
    main()
