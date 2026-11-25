"""Read-only access to the Sigillum sessions: features over time, no images, no names.

Sessions are numbered in path order; subject folders are never returned or stored.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALPHA = 0.5          # EMA already applied to the stored angles
MAX_STEP = 1.0       # s: a longer pause between records splits the segment


def root():
    return Path(os.environ.get("SIGILLUM_RESULTS", Path(__file__).parents[2].parent / "adaptive-visual-privacy" / "results"))


@dataclass(frozen=True)
class Segment:
    t: np.ndarray        # s, from the start of the segment
    yaw: np.ndarray      # degrees, EMA-filtered as stored; NaN without head
    pitch: np.ndarray
    gaze: np.ndarray     # scalar score, EMA-filtered; NaN without head
    valid: np.ndarray    # head present
    label: np.ndarray


def split(records):
    """records: parsed JSON lines in file order. Returns the list of Segments."""
    groups, cur, last = [], [], None
    for d in records:
        if "feature" not in d:
            if cur:
                groups.append(cur)
            cur, last = [], None
            continue
        ts = d["timestamp"] / 1000
        if last is not None and not 0 < ts - last <= MAX_STEP:
            groups.append(cur)
            cur = []
        cur.append(d)
        last = ts
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        f = [d["feature"] for d in g]
        valid = np.array([bool(x["head_present"]) for x in f])
        val = lambda k: np.where(valid, [float(x[k]) for x in f], np.nan)
        ts = np.array([d["timestamp"] for d in g]) / 1000
        out.append(Segment(ts - ts[0], val("yaw"), val("pitch"), val("gaze_score"), valid, np.array([d["scenario_label"] for d in g])))
    return out


def session_files():
    return sorted(root().glob("**/SESS_*.jsonl"))


def load(index):
    with open(session_files()[index]) as fh:
        return split(json.loads(line) for line in fh if line.strip())


def gaps(seg):
    """(start, duration) of the holes between two valid samples of a segment, in seconds."""
    k = np.flatnonzero(seg.valid)
    j = np.flatnonzero(np.diff(k) > 1)
    return np.column_stack([seg.t[k[j]], seg.t[k[j + 1]] - seg.t[k[j]]])


def undo_ema(seg, name="yaw"):
    """Angles before the EMA: x_k = (y_k - (1 - a) y_(k-1)) / a, restarting after each hole.

    Wrong where the recorder dropped a frame that the EMA had seen, which cannot be detected.
    """
    y = getattr(seg, name)
    x = y.copy()
    c = seg.valid[1:] & seg.valid[:-1]
    x[1:][c] = (y[1:][c] - (1 - ALPHA) * y[:-1][c]) / ALPHA
    return x


def noise(x):
    """Standard deviation of white noise on a smooth signal, from second differences of consecutive samples."""
    d = x[2:] - 2 * x[1:-1] + x[:-2]
    d = d[np.isfinite(d)]
    return 1.4826 * float(np.median(np.abs(d))) / np.sqrt(6) if len(d) > 20 else np.nan
