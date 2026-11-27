"""Our own recordings for A8: landmarks, instructions and camera. Takes are named by a letter and a number only."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..methods import calibration as cal
from . import face_model

ROOT = Path(__file__).parents[2] / "recordings" / "sessions"
CAMERA = Path(__file__).parents[2] / "results" / "A8" / "camera.json"


@dataclass
class Take:
    name: str            # for example "A_1"
    meta: dict
    t: np.ndarray        # seconds of each frame
    u: np.ndarray        # landmarks (frames, 478, 2), undistorted pixels, NaN without a face
    raw: np.ndarray      # landmarks as detected
    matrix: np.ndarray   # MediaPipe's transformation per frame
    found: np.ndarray
    events: list         # (label, start, end, target or None)
    excluded: list       # (label, occurrence) from notes.json

    def kept_events(self):
        """The instructions without the excluded ones; every analysis takes its segments from here."""
        out, seen = [], {}
        for e in self.events:
            n = seen.get(e[0], 0)
            seen[e[0]] = n + 1
            if (e[0], n) not in self.excluded:
                out.append(e)
        return out

    def mask(self, label, skip=0.0, occurrences=None):
        """Frames inside the instructions with this label, skipping the first seconds of each and the excluded ones."""
        m = np.zeros(len(self.t), bool)
        seen = 0
        for lab, a, b, _ in self.events:
            if lab != label:
                continue
            if (lab, seen) not in self.excluded and (occurrences is None or seen in occurrences):
                m |= (self.t >= a + skip) & (self.t < b)
            seen += 1
        return m


def camera():
    c = json.loads(CAMERA.read_text())
    return np.array(c["K"]), np.array(c["dist"])


def takes():
    """Usable takes in name order; the pilot and folders without landmarks are skipped."""
    return sorted(p for p in ROOT.glob("[A-Z]_*") if (p / "landmarks.npz").exists()) if ROOT.exists() else []


def load(folder, image=False):
    folder = Path(folder)
    z = np.load(folder / ("landmarks_image.npz" if image else "landmarks.npz"))
    K, d = camera()
    raw = z["u"].astype(float)
    u = raw.copy()
    ok = z["found"]
    u[ok] = cal.undistort(raw[ok].reshape(-1, 2), K, d).reshape(-1, raw.shape[1], 2)
    ev = [(r[1], float(r[3]), float(r[4]), (float(r[5]), float(r[6])) if len(r) > 6 and r[5] else None) for r in list(csv.reader(open(folder / "events.csv")))[1:]]
    notes = json.loads((folder / "notes.json").read_text()) if (folder / "notes.json").exists() else {}
    excluded = [(e["label"], e["occurrence"]) for e in notes.get("exclude", [])]
    meta = json.loads((folder / "meta.json").read_text())
    return Take(f"{meta['person']}_{meta['take']}", meta, z["seconds"], u, raw, z["matrix"], ok, ev, excluded)


def model_points(subset="medium"):
    """Canonical face points and their landmark indices (MediaPipe landmarks share the canonical vertex numbering)."""
    m = face_model.load()
    ids = np.array(m.landmark_sets[subset])
    return m.vertices[ids], ids


FLIP = np.diag([1.0, -1.0, -1.0])


def mediapipe_rotation(M):
    """MediaPipe's rotation expressed in our camera frame (x right, y down, z forward): R = C R_mp C."""
    R = M[:3, :3] / np.cbrt(np.linalg.det(M[:3, :3]))
    return FLIP @ R @ FLIP
