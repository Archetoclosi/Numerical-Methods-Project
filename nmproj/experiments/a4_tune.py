"""ADAM learning rate, tuned on problems that the A4 experiment never sees."""
import csv
from pathlib import Path

import numpy as np

from ..methods import solvers
from ..problems import camera, face_model, synthetic
from ..problems.metrics import rotation_error_deg

SEED, TRIALS = 4040, 60
RATES = (0.1, 0.3, 1, 3, 10, 30, 100)


def run(out=Path("results/A4")):
    out.mkdir(parents=True, exist_ok=True)
    model, K = face_model.load(), camera.default_intrinsics()
    rows = []
    for scaled, rates in ((True, RATES), (False, tuple(r / 100 for r in RATES))):
        for rate in rates:
            rng, err = np.random.default_rng(SEED), []
            for i in range(TRIALS):
                p = synthetic.generate(model, K, rng, sigma=i % 2)
                t0 = solvers.perturb(p.theta, rng, 30)
                ref = solvers.solve("lm", p.X, p.u, K, p.theta)
                r = solvers.solve("adam", p.X, p.u, K, t0, rate=rate, scaled=scaled)
                err.append(rotation_error_deg(r.theta[:3], ref.theta[:3]))
            rows.append(("scaled" if scaled else "raw", rate, np.median(err), np.mean(np.array(err) < 1e-3)))
            print(*rows[-1])
    with open(out / "adam_tuning.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variables", "rate", "median_error_deg", "success"])
        w.writerows(rows)
