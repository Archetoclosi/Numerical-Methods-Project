"""Random errors in methods and problems: an estimate of what the tests miss that nobody chose by hand.

Usage: python tools/random_mutations.py [count] [seed] [file names]. Some survivors change nothing that matters.
"""
import ast
import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
FILES = sorted(p for d in ("methods", "problems") for p in (ROOT / "nmproj" / d).glob("*.py") if p.name != "__init__.py")
BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.Pow: ast.Mult}
CMP = {ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def sites(tree):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and type(n.op) in BIN:
            out.append((n, "op"))
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in CMP:
            out.append((n, "cmp"))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            out.append((n, "neg"))
        elif isinstance(n, ast.Constant) and type(n.value) in (int, float):
            out.append((n, "const"))
    return out


def mutate(path, index):
    tree = ast.parse(path.read_text())
    n, kind = sites(tree)[index]
    before = ast.unparse(n)
    if kind == "op":
        n.op = BIN[type(n.op)]()
    elif kind == "cmp":
        n.ops[0] = CMP[type(n.ops[0])]()
    elif kind == "neg":
        n.op = ast.UAdd()
    else:
        n.value = n.value * 2 if n.value else 1
    return ast.unparse(tree), f"{path.name}:{n.lineno}  {before}  ->  {ast.unparse(n)}"


def check(job):
    path, index = job
    code, label = mutate(path, index)
    with tempfile.TemporaryDirectory() as d:
        for x in ("nmproj", "app", "tests", "pytest.ini"):
            s = ROOT / x
            shutil.copytree(s, Path(d) / x, ignore=shutil.ignore_patterns("__pycache__")) if s.is_dir() else shutil.copy(s, d)
        (Path(d) / "results/B1").mkdir(parents=True)
        shutil.copy(ROOT / "results/B1/distributions.json", Path(d) / "results/B1")
        (Path(d) / path.relative_to(ROOT)).write_text(code)
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=d, capture_output=True, timeout=200)
            return r.returncode != 0, label
        except subprocess.TimeoutExpired:
            return True, label


if __name__ == "__main__":
    count, seed = (int(a) for a in (sys.argv[1:3] + ["100", "1"][len(sys.argv[1:3]):]))
    FILES = [p for p in FILES if not sys.argv[3:] or p.name in sys.argv[3:]]
    every = [(p, i) for p in FILES for i in range(len(sites(ast.parse(p.read_text()))))]
    jobs = random.Random(seed).sample(every, count)
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(check, jobs))
    for caught, label in res:
        if not caught:
            print("SURVIVED ", label)
    print(f"{sum(c for c, _ in res)} caught of {count} ({len(every)} possible sites), seed {seed}")
