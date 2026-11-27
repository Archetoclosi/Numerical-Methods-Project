import json

import numpy as np
import pytest

from nmproj.problems import sigillum, signal


def rec(t, yaw=0.0, head=True, label="safe", pitch=1.0):
    return {"timestamp": round(1000 * t), "scenario_label": label, "feature": {"head_present": head, "yaw": yaw, "pitch": pitch, "gaze_score": 0.1}}


def test_split_at_resume_negative_and_long_steps():
    R = [rec(0), rec(.1), {"event": "resume", "timestamp": 200}, rec(.2), rec(.3), rec(.25), rec(.35), rec(1.35), rec(2.36), rec(2.4)]
    assert [len(s.t) for s in sigillum.split(R)] == [2, 2, 3, 2]
    s = sigillum.split(R)[2]
    assert np.allclose(s.t, [0, .1, 1.1])  # exactly 1 s is still inside


def test_placeholders_are_not_measurements():
    s, = sigillum.split([rec(0, 5), rec(.1, 0, head=False), rec(.2, 7)])
    assert np.isnan(s.yaw[1]) and np.isnan(s.pitch[1]) and np.isnan(s.gaze[1]) and list(s.valid) == [True, False, True]


def test_gap_runs_from_last_to_next_valid_sample():
    s, = sigillum.split([rec(0, head=False), rec(.1), rec(.2, head=False), rec(.3, head=False), rec(.4), rec(.5), rec(.6, head=False)])
    assert np.allclose(sigillum.gaps(s), [[.1, .3]])


def test_undo_ema_inverts_and_restarts_after_a_hole():
    rng = np.random.default_rng(0)
    x, head = rng.normal(0, 5, 60), np.ones(60, bool)
    head[[0, 20, 21, 40]] = False
    y, prev = np.zeros(60), None
    for k in range(60):
        if not head[k]:
            prev = None
            continue
        prev = x[k] if prev is None else .5 * x[k] + .5 * prev
        y[k] = prev
    s, = sigillum.split([rec(.05 * k, y[k], bool(head[k])) for k in range(60)])
    u = sigillum.undo_ema(s)
    assert np.allclose(u[head], x[head]) and np.isnan(u[~head]).all()


def test_noise_estimate():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 60, 20000)
    x = 20 * np.sin(t) + .4 * rng.standard_normal(20000)
    assert abs(sigillum.noise(x) - .4) < .02
    x[::10] = np.nan
    assert abs(sigillum.noise(x) - .4) < .02 and np.isnan(sigillum.noise(x[:5]))


def test_truth_derivative_and_levels():
    tr = signal.make_truth(np.random.default_rng(2), 20)
    t = np.linspace(0, 20, 400)
    assert np.allclose(tr.derivative(t), (tr(t + 1e-6) - tr(t - 1e-6)) / 2e-6, atol=1e-5)
    flat = signal.Truth(np.array([5.0]), np.array([.1]), np.array([0., 20.]), (0., 1., 0.))
    assert np.allclose(flat([0, 5, 10]), [0, 10, 20])


def test_draw_matches_quantiles_and_correlation():
    rng = np.random.default_rng(3)
    d = signal.draw(signal.DT_QUANTILES, rng, 40000, .45)
    assert np.allclose(np.quantile(d, signal.LEVELS[2:7]), signal.DT_QUANTILES[2:7], rtol=.02)
    assert d.min() >= signal.DT_QUANTILES[0] and d.max() <= signal.DT_QUANTILES[-1]
    z = np.argsort(np.argsort(d))
    assert .38 < np.corrcoef(z[:-1], z[1:])[0, 1] < .48  # rank correlation of the latent .45; Pearson is checked below
    i = signal.draw(signal.DT_QUANTILES, rng, 40000)
    assert abs(np.corrcoef(i[:-1], i[1:])[0, 1]) < .03


def test_record():
    rng = np.random.default_rng(4)
    tr = signal.make_truth(rng, 60)
    r = signal.record(rng, tr, 60, sigma=.5, gap_rate=0)
    assert r.valid.all() and abs((r.x - tr(r.t)).std() - .5) < .05 and (np.diff(r.t) > 0).all() and 59 < r.t[-1] <= 60
    g = signal.record(np.random.default_rng(5), tr, 60, 0, .5, max_gap=.3)
    assert (np.isnan(g.x) == ~g.valid).all() and np.allclose(g.x[g.valid], tr(g.t[g.valid])) and not g.valid.all()
    k = np.flatnonzero(~g.valid)
    assert g.valid[0] and g.valid[-1] and len(k) > 5
    u = signal.record(rng, tr, 10, jitter=False)
    assert np.allclose(np.diff(u.t), .064)
    for kw in ({"sigma": -1}, {"gap_rate": -1}):
        with pytest.raises(ValueError):
            signal.record(rng, tr, 10, **kw)


def test_constants_match_the_experiment():
    from pathlib import Path
    d = json.loads((Path(__file__).parents[1] / "results/B1/distributions.json").read_text()) if (Path(__file__).parents[1] / "results/B1/distributions.json").exists() else None
    if d is None:
        pytest.skip("results not here")
    assert np.allclose(d["levels"], signal.LEVELS) and np.allclose(d["dt"], signal.DT_QUANTILES, atol=5e-4) and np.allclose(d["gap"], signal.GAP_QUANTILES, atol=5e-4)


@pytest.mark.parametrize("q", ["", "?source=sigillum&session=3", "?source=sigillum&start=100000"])
def test_api(q):
    from fastapi.testclient import TestClient
    from app.server import app
    assert TestClient(app).get("/api/b1" + q).status_code == 200


def test_sessions_do_not_leak_names(monkeypatch, tmp_path):
    d = tmp_path / "Subject"
    d.mkdir()
    (d / "SESS_X.jsonl").write_text("\n".join(json.dumps(rec(.06 * k, k)) for k in range(30)))
    monkeypatch.setenv("SIGILLUM_RESULTS", str(tmp_path))
    from fastapi.testclient import TestClient
    import app.server as server
    monkeypatch.setattr(server, "PRIVATE", True)
    app = server.app
    text = TestClient(app).get("/api/b1?source=sigillum").text
    assert "Subject" not in text and "SESS_X" not in text and len(json.loads(text)["t"]) == 30


def test_gap_lengths_and_fixations():
    rng = np.random.default_rng(6)
    lengths = []
    for _ in range(60):
        r = signal.record(rng, signal.make_truth(rng, 30), 30, 0, 1 / 30, max_gap=2.0)
        k = np.flatnonzero(r.valid)
        j = np.flatnonzero(np.diff(k) > 1)
        lengths += list(r.t[k[j + 1]] - r.t[k[j]])
    assert 20 < len(lengths) < 80 and max(lengths) < 2.0 + 2 * 0.267 and np.median(lengths) < 0.6
    L = np.concatenate([signal.make_truth(rng, 60).levels for _ in range(40)])
    assert L.min() < -20 and L.max() > 20 and np.abs(L).max() <= 25
    tr = signal.make_truth(rng)
    assert tr.levels[0] == 0 and tr.centers[-1] > 24 and 0.2 <= tr.sway[1] <= 0.5 and signal.DT_CORRELATION == 0.45


def test_no_default_location(monkeypatch, tmp_path):
    monkeypatch.delenv("SIGILLUM_RESULTS", raising=False)
    monkeypatch.setattr(sigillum, "CONFIG", tmp_path / "missing.txt")
    assert sigillum.root() is None and sigillum.session_files() == []
    (tmp_path / "p.txt").write_text(str(tmp_path) + "\n")
    monkeypatch.setattr(sigillum, "CONFIG", tmp_path / "p.txt")
    assert sigillum.root() == tmp_path


def test_labels_are_a_closed_list_and_errors_name_no_path(monkeypatch, tmp_path):
    s, = sigillum.split([rec(0, label="safe"), rec(.1, label="NAME_OF_SOMEONE")])
    assert list(s.label) == ["safe", "unknown"]
    d = tmp_path / "PRIVATE_PERSON"
    d.mkdir()
    (d / "SESS_A.jsonl").mkdir()            # a folder with a session name is skipped
    (d / "SESS_B.jsonl").write_text("{not json")
    monkeypatch.setenv("SIGILLUM_RESULTS", str(tmp_path))
    assert [p.name for p in sigillum.session_files()] == ["SESS_B.jsonl"]
    with pytest.raises(sigillum.SessionError) as e:
        sigillum.load(0)
    assert "PRIVATE" not in str(e.value) and "SESS" not in str(e.value) and e.value.__cause__ is None
    from fastapi.testclient import TestClient
    import app.server as server
    monkeypatch.setattr(server, "PRIVATE", True)
    text = TestClient(server.app).get("/api/b1?source=sigillum").text
    assert "PRIVATE" not in text and "unreadable" in text


def test_latent_correlation_gives_the_measured_pearson():
    d = signal.draw(signal.DT_QUANTILES, np.random.default_rng(8), 200000, signal.LATENT_CORRELATION)
    assert abs(np.corrcoef(d[:-1], d[1:])[0, 1] - signal.DT_CORRELATION) < 0.01


def test_generated_gaps_follow_the_measured_definition():
    rng = np.random.default_rng(9)
    L = []
    for _ in range(80):
        r = signal.record(rng, signal.make_truth(rng, 60), 60, 0, 0.2)
        k = np.flatnonzero(r.valid)
        j = np.flatnonzero(np.diff(k) > 1)
        L += list(r.t[k[j + 1]] - r.t[k[j]])
    assert abs(np.median(L) / signal.GAP_QUANTILES[4] - 1) < 0.1
