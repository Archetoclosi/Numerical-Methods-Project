"""The recorder saves what it is told; checked on its source, since it needs a camera to run."""
import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "tools" / "record_session.py"


def meta_keys():
    tree = ast.parse(SRC.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "dumps" and node.args and isinstance(node.args[0], ast.Dict):
            return {k.value for k in node.args[0].keys if isinstance(k, ast.Constant)}
    return set()


def test_meta_records_every_command_line_choice():
    keys = meta_keys()
    for k in ("person", "take", "glasses", "seed", "script_version", "width", "height", "video_effects_off_confirmed", "screen_mm"):
        assert k in keys, k


def test_script_versions_and_targets():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rs", SRC)
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    s = rs.script(6501)
    assert rs.VERSION == 2 and all(len(x) == 4 for x in s)
    dots = [x[3] for x in s if x[0] == "gaze_dot"]
    assert len(dots) == 18 and all(0 < a < 1 and 0 < b < 1 for a, b in dots)
    assert rs.script(6501) == s and rs.script(6502) != s
