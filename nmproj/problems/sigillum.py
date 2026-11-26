"""Read-only access to the Sigillum sessions: features over time, no images, no names.

Sessions are numbered in path order; subject folders are never returned or stored.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABELS = ("none", "safe", "distracted", "photographing", "multi_viewer")  # anything else becomes "unknown"
ALPHA = 0.5          # EMA already applied to the stored angles
MAX_STEP = 1.0       # s: a longer pause between records splits the segment


CONFIG = Path(__file__).parents[2] / "sigillum_path.txt"  # local, never committed or copied


def root():
    """Folder of the sessions: SIGILLUM_RESULTS, else the path written in sigillum_path.txt, else none.

    There is no default location, so a copy of the project cannot find the private sessions by accident.
    """
    if os.environ.get("SIGILLUM_RESULTS"):
        return Path(os.environ["SIGILLUM_RESULTS"])
    if CONFIG.exists():
        return Path(CONFIG.read_text().strip())
    return None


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
        out.append(Segment(ts - ts[0], val("yaw"), val("pitch"), val("gaze_score"), valid, np.array([d["scenario_label"] if d.get("scenario_label") in LABELS else "unknown" for d in g])))
    return out


def session_files():
    r = root()
    return sorted(p for p in r.glob("**/SESS_*.jsonl") if p.is_file()) if r is not None and r.is_dir() else []


class SessionError(Exception):
    """A session could not be read. The message names the session number only, never its path or content."""


def load(index):
    try:
        with open(session_files()[index]) as fh:
            return split(json.loads(line) for line in fh if line.strip())
    except (OSError, ValueError, KeyError, TypeError):
        raise SessionError(f"session {index} could not be read") from None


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


def subjects():
    """Subject number of every session (0, 1, ...), from the first folder under the root. Names never leave this function."""
    r = root()
    names = [p.relative_to(r).parts[0] for p in session_files()]
    order = {n: i for i, n in enumerate(sorted(set(names)))}
    return [order[n] for n in names]


def label_runs(seg, labels=("safe", "distracted"), min_duration=5.0):
    """(label, start index, end index) of contiguous runs of one label lasting at least min_duration seconds."""
    out, k = [], 0
    while k < len(seg.label):
        j = k
        while j + 1 < len(seg.label) and seg.label[j + 1] == seg.label[k]:
            j += 1
        if seg.label[k] in labels and seg.t[j] - seg.t[k] >= min_duration:
            out.append((str(seg.label[k]), k, j + 1))
        k = j + 1
    return out
