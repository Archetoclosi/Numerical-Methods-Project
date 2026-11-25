import json

from nmproj.experiments import report


def test_verdict_fills_numbers_and_flags_false_claims(tmp_path, capsys):
    report.save(tmp_path, 1, 2, "p", [("a is {a:.1f}.", {"a": 2}, True)])
    d = json.loads((tmp_path / "report.json").read_text())
    assert d["valid"] and d["verdict"] == "a is 2.0."
    report.save(tmp_path, 1, 2, "p", [("a is {a}.", {"a": 2}, False)])
    d = json.loads((tmp_path / "report.json").read_text())
    assert not d["valid"] and d["failed"] == ["a is 2."]
    assert "NO LONGER VALID" in capsys.readouterr().out
