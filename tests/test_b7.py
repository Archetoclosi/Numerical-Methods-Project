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
