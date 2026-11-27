import numpy as np
import pytest

from nmproj.experiments import b7
from nmproj.problems import sigillum


def seg(labels, dt=0.1):
    n = len(labels)
    t = np.arange(n) * dt
    return sigillum.Segment(t, np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n, bool), np.array(labels))


def test_label_runs():
    s = seg(["safe"] * 60 + ["none"] * 5 + ["distracted"] * 40 + ["safe"] * 70)
    assert sigillum.label_runs(s) == [("safe", 0, 60), ("safe", 105, 175)]
    assert sigillum.label_runs(s, min_duration=3.9) == [("safe", 0, 60), ("distracted", 65, 105), ("safe", 105, 175)]


def test_fill_short():
    t = np.arange(20) * 0.1
    x = t.copy()
    x[3:5] = np.nan     # hole of 0.3 s: filled
    x[10:17] = np.nan   # hole of 0.8 s: stays
    f = b7.fill_short(t, x)
    assert np.allclose(f[3:5], t[3:5]) and np.isnan(f[10:17]).all()


def test_youden():
    s, bad = np.array([1, 2, 3, 4, 5, 6.0]), np.array([0, 0, 0, 1, 1, 1], bool)
    assert b7.youden(s, bad) == 4.0


def test_subjects_are_numbers(monkeypatch, tmp_path):
    for name in ("Zed", "Amy"):
        d = tmp_path / name / "results"
        d.mkdir(parents=True)
        (d / "SESS_A.jsonl").write_text("")
    monkeypatch.setenv("SIGILLUM_RESULTS", str(tmp_path))
    assert sigillum.subjects() == [0, 1]


@pytest.mark.parametrize("path", ["b5?lost=0.3", "b6?kind=halton&n=256", "b6?kind=antithetic", "b7?session=3"])
def test_api(path):
    from fastapi.testclient import TestClient
    from app.server import app
    r = TestClient(app).get("/api/" + path)
    assert r.status_code == 200
    root = sigillum.root()  # subject folder names, read here and never written in the code
    names = {p.relative_to(root).parts[0] for p in sigillum.session_files()} if root else set()
    for name in names:
        assert name not in r.text


def test_pitch_adds_nothing_when_it_equals_the_yaw():
    # Review finding B7-2: (e) treated short holes differently from (d).
    t = np.arange(0, 10.01, 0.1)
    yaw = np.zeros_like(t)
    yaw[50:52] = np.nan  # a short hole that fill_short fills
    s = b7.scores(t, yaw, yaw, yaw.copy())
    assert s["e"] == pytest.approx(s["d"], abs=1e-12)


def test_threshold_comes_from_the_other_subjects_only():
    # Subject 0 alone would want a threshold of 0.55; the others want 0.15. Held-out balanced accuracy for subject 0 must use 0.15.
    v = np.array([0.5, 0.6, 0.5, 0.6, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2])
    lab = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], bool)
    sub = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    r = b7.evaluate(v, lab, sub)
    assert r["bal"] == pytest.approx((0.5 + 1 + 1) / 3)  # subject 0 flags everything: 0.5
    assert r["auc"] > 0.5 and r["held_auc"] == [1.0, 1.0, 1.0]


def test_distracted_is_the_positive_class():
    v = np.r_[np.full(5, 0.1), np.full(5, 0.9)]
    lab = np.r_[np.zeros(5, bool), np.ones(5, bool)]
    assert b7.evaluate(v, lab, np.arange(10) % 2)["auc"] == 1.0


def test_run_without_the_head_counts_as_away():
    t = np.arange(0, 6, 0.1)
    yaw = np.full_like(t, np.nan)
    yaw[[3, 30]] = 0.0
    s = b7.score_run(t, yaw, yaw, yaw)
    assert s["d"] == 1.0 and s["e"] == 1.0 and np.isnan(s["b"])


def test_positive_class():
    assert b7.is_distracted("distracted") and not b7.is_distracted("safe")
    assert {"safe", "distracted"} <= set(sigillum.LABELS)


def fake_sessions(monkeypatch, tmp_path):
    import json
    d = tmp_path / "PRIVATE_SUBJECT" / "results"
    d.mkdir(parents=True)
    rec = [{"timestamp": 1000 * (100 + 0.1 * i), "scenario_label": "safe" if i < 100 else "distracted",
            "feature": {"head_present": True, "yaw": 1.0 * (i % 7), "pitch": 0.5, "gaze_score": 0.1}} for i in range(200)]
    (d / "SESS_2026.jsonl").write_text("\n".join(json.dumps(r) for r in rec))
    monkeypatch.setenv("SIGILLUM_RESULTS", str(tmp_path))


@pytest.mark.parametrize("path", ["b1?source=sigillum", "b7?session=0"])
def test_private_sessions_are_off_by_default(monkeypatch, tmp_path, path):
    # Review finding PRIV-1: the app served angles and labels of real sessions to anyone who could reach it.
    from fastapi.testclient import TestClient
    import app.server as server
    fake_sessions(monkeypatch, tmp_path)
    monkeypatch.setattr(server, "PRIVATE", False)
    r = TestClient(server.app).get("/api/" + path)
    assert r.json() == {"private_off": True}
    monkeypatch.setattr(server, "PRIVATE", True)
    r = TestClient(server.app).get("/api/" + path)
    assert r.status_code == 200 and "private_off" not in r.json() and "missing_data" not in r.json()
    assert "PRIVATE_SUBJECT" not in r.text and "SESS_2026" not in r.text
