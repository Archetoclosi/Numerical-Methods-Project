"""Put known errors into a copy of the code and check that the tests notice.

Usage: python tools/mutations.py. Errors from reviews 1, 2 and 3 (R3), adapted to the current code.
"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
EQUIVALENT = {'gersh useless upper': 'identical expression'}  # cannot be caught: same behavior
MUTATIONS = [
    ('camera.py c wrong Taylor', 'problems/camera.py', 'c = 1/6 - s * (1/120', 'c = 1/6 - s * (1/130'),
    ('camera jac sign', 'problems/camera.py', 'd_point[:, 0, 1] = K[0, 1] / z', 'd_point[:, 0, 1] = 0 / z'),
    ('skew K column', 'problems/camera.py', '-(K[0, 0] * P[:, 0] + K[0, 1] * P[:, 1]) / z**2', '-(K[0, 0] * P[:, 0]) / z**2'),
    ('hartley scale wrong (sqrt d ->1)', 'methods/dlt.py', 's = np.sqrt(d) /', 's = 1.0 /'),
    ('dlt: Hartley ignored', 'methods/dlt.py', '        T, S = hartley(x), hartley(X)', '        T, S = np.eye(3), np.eye(4)'),
    ('dlt: kappa uses sigma12', 'methods/dlt.py', 'self.singular_values[10]', 'self.singular_values[11]'),
    ('dlt: K variants swapped', 'methods/dlt.py', '"pixel": (False, False), "pixel_hartley": (False, True)', '"pixel": (False, True), "pixel_hartley": (False, False)'),
    ('dlt det sign', 'methods/dlt.py', 'if (X @ M[2, :3] + M[2, 3]).mean() < 0:', 'if np.linalg.det(M[:,:3]) < 0:'),
    ('dlt t scale', 'methods/dlt.py', 't = M[:, 3] / sv.mean()', 't = M[:, 3] / sv.max()'),
    ('step_svd via normal eq', 'methods/lsq.py', '    U, s, Vt = linalg.svd(J)\n    return Vt.T @ (-(U.T @ r) / s)', '    return step_cholesky(J, r)'),
    ('step_qr via normal eq', 'methods/lsq.py', '    Q, R = linalg.householder_qr(J)\n    return backward(R, -(Q.T @ r))', '    return step_cholesky(J, r)'),
    ('householder sign cancellation', 'methods/linalg.py', 'v[0] += alpha if v[0] >= 0 else -alpha', 'v[0] -= alpha if v[0] >= 0 else -alpha'),
    ('LM never shrinks much', 'methods/solvers.py', 'lam *= max(1 / 3,', 'lam *= max(0.9,'),
    ('LM predicted factor 1', 'methods/solvers.py', 'predicted = 0.5 * float', 'predicted = 1.0 * float'),
    ('LM no scaling', 'methods/solvers.py', 'd = np.sqrt(lam) * np.linalg.norm(J, axis=0)', 'd = np.sqrt(lam) * np.ones(6)*100'),
    ('LM accepts all (=GN)', 'methods/solvers.py', 'if Fn <= F + slack and predicted > 0:', 'if np.isfinite(Fn) and predicted > 0:'),
    ('CG-FR -> GD', 'methods/solvers.py', 'cg_fr = _first_order(beta_fr, RESTART)', 'cg_fr = _first_order(None)'),
    ('CG-PR -> GD', 'methods/solvers.py', 'cg_pr = _first_order(beta_pr, RESTART)', 'cg_pr = _first_order(None)'),
    ('PR denominators wrong', 'methods/solvers.py', 'float(g @ (g - g_old)) / float(g_old @ g_old)', 'float(g @ (g - g_old)) / float(g @ g)'),
    ('wolfe c2 ->0.99', 'methods/solvers.py', 'restart=restart, c2=0.1', 'restart=restart, c2=0.99'),
    ('wolfe: no curvature', 'methods/solvers.py', 'if abs(da) <= -c2 * d0:', 'if True:'),
    ('Adam no bias correction', 'methods/solvers.py', 'd = -rate * (m / (1 - b1 ** (k + 1))) / (np.sqrt(v / (1 - b2 ** (k + 1))) + eps)', 'd = -rate * m / (np.sqrt(v) + eps)'),
    ('Adam b2', 'methods/solvers.py', 'b2=0.999', 'b2=0.9'),
    ('n_f not counted', 'methods/solvers.py', '        self.n_f += 1', '        self.n_f += 0'),
    ('stopping criterion unscaled', 'methods/solvers.py', 'gn = float(np.linalg.norm(g / self.D))', 'gn = float(np.linalg.norm(g))*1e-3'),
    ('scaled flag ignored', 'methods/solvers.py', 'S = D if scaled else np.ones(6)', 'S = D'),
    ('weights not sqrt', 'methods/solvers.py', 'np.sqrt(np.repeat(weights, 2))', 'np.repeat(weights, 2)'),
    ('huber const 3', 'methods/robust.py', 'HUBER_C, TUKEY_C = 1.345', 'HUBER_C, TUKEY_C = 3.0'),
    ('tukey const 9', 'methods/robust.py', '1.345, 4.685', '1.345, 9.0'),
    ('mad w/o 1.4826', 'methods/robust.py', '1.4826 * float', '1.0 * float'),
    ('irls 1 pass', 'methods/robust.py', 'max_pass=100', 'max_pass=3'),
    ('gersh lo wrong (2x radius)', 'methods/reliability.py', '(d - radius).min()', '(d - 2*radius).min()'),
    ('gersh useless upper', 'methods/reliability.py', '(d + radius).max()', '(d + radius).max()+0*d[0]'),
    ('cov uses full trace', 'methods/reliability.py', 'np.trace(Jr @ cov[:3, :3] @ Jr.T)', 'np.trace(Jr @ cov[:3, :3] @ Jr.T) * 1.21'),
    ('cov translation block', 'methods/reliability.py', 'cov[:3, :3]', 'cov[3:, 3:]'),
    ('noise dof 0', 'methods/reliability.py', 'noise = float(np.sqrt(r @ r / max(len(r) - 6, 1)))', 'noise = float(np.sqrt(r @ r / len(r)))'),
    ('kappa_scaled = raw', 'methods/reliability.py', 's = linalg.svd(J / D)[1]', 's = linalg.svd(J)[1]'),
    ('sigma_min wrong', 'methods/reliability.py', '"sigma_min": s[-1]', '"sigma_min": s[0]'),
    ('inverse power maxit', 'methods/reliability.py', 'max_iter=500', 'max_iter=3'),
    ('synthetic scattered outliers tiny', 'problems/synthetic.py', 'rng.uniform(20, 80, m)', 'rng.uniform(6, 8, m)'),
    ('clustered -> random (not clustered)', 'problems/synthetic.py', 'idx = np.argsort(np.linalg.norm(clean - center, axis=1), kind="stable")[:m]', 'idx = rng.permutation(n)[:m]'),
    ('perturb without translation', 'methods/solvers.py', 't = theta[3:] + translation', 't = theta[3:] + 0*translation'),
    ('a6 exp: failed always False', 'experiments/a6.py', 'rotation_error_deg(r.theta[:3], refs[k][:3]) > FAIL_DEG', 'False'),
    ('a7 exp: sign of eye', 'experiments/a7.py', 'SIGN = {"sigma_min": -1, "eye": -1}', 'SIGN = {"sigma_min": -1}'),
    ('a4 exp: criteria', 'experiments/a4.py', 'hit = np.asarray(series) <= tol', 'hit = np.asarray(series) <= 1e6 * tol'),
    ('cov without right Jacobian', 'methods/reliability.py', 'np.trace(Jr @ cov[:3, :3] @ Jr.T)', 'np.trace(cov[:3, :3])'),
    ('AUC max rank for ties', 'methods/reliability.py', 'np.cumsum(cnt) - (cnt - 1) / 2', 'np.cumsum(cnt)'),
    ('Jacobian sign', 'problems/camera.py', 'return -np.concatenate', 'return np.concatenate'),
    ('IRLS ignores failures', 'methods/robust.py', 'if r.status in ("diverged", "stalled"):', 'if False:'),
    ('no CG restart', 'methods/solvers.py', 'RESTART = 6', 'RESTART = None'),
    ('inverse power one start', 'methods/reliability.py', 'starts=2', 'starts=1'),
    ('R3 H01 squared weights', 'methods/reliability.py', '(J * np.repeat(w, 2)[:, None]).T @ J', '(J * np.repeat(w * w, 2)[:, None]).T @ J'),
    ('R3 H01b sandwich psi squared', 'methods/reliability.py', '((w[:, None] * R) ** 2).sum()', '((w[:, None] ** 2 * R) ** 2).sum()'),
    ("R3 H02 sandwich ignores psi'", 'methods/reliability.py', 'np.where(out, w, 0.0)[:, None, None]', '0.0 * w[:, None, None]'),
    ('R3 H02b sandwich ignores weights', 'methods/reliability.py', 'w = np.where(out, c / d, 1.0)', 'w = np.ones(len(d))'),
    ('R3 H03 scale', 'methods/reliability.py', 's = 1.4826 * float', 's = 1.2 * 1.4826 * float'),
    ('R3 H03b sandwich scale', 'methods/reliability.py', 'return Mi @ (s2 *', 'return Mi @ (1.44 * s2 *'),
    ('R3 H04 no correlations', 'methods/reliability.py', 'return Linv.T @ Linv', 'return np.diag(np.diag(Linv.T @ Linv))'),
    ('R3 E01', 'methods/reliability.py', 'return best, total, ok', 'return best, total, True'),
    ('R3 E02', 'methods/reliability.py', 'np.linalg.norm(Sx - lam * x) <= tol * lam', 'np.linalg.norm(Sx - lam * x) <= 100 * tol * lam'),
    ('R3 X01', 'experiments/a7.py', '[SEED, int(tune), yaw, trial]', '[SEED, 0, yaw, trial]'),
    ('R3 X02', 'experiments/a7.py', 'np.asarray(score)[np.asarray(bad)]', 'np.asarray(score)[~np.asarray(bad)]'),
    ('R3 X03', 'experiments/a7.py', 'rng.choice(ids, len(ids))', 'rng.choice(ids, len(ids), replace=False)'),
    ('R3 X04', 'experiments/a7.py', '[1 + widen, 1, 1]', '[1 - widen, 1, 1]'),
    ('R3 X05', 'experiments/a7.py', 't = c["tune"] == 1', 't = c["tune"] == 0'),
    ('R3 X06', 'experiments/a7.py', '30, 15, 5.0, 0.95', '30, 15, 10.0, 0.95'),
    ('R3 X07', 'experiments/a7.py', 'rotation_error_deg(h.theta[:3], th[:3]), s["covariance"]', 'rotation_error_deg(r.theta[:3], th[:3]), s["covariance"]'),
    ('R3 X08', 'experiments/a7.py', '"20% clustered": test & exact & (o == 2)', '"20% clustered": test & exact & (o == 1)'),
    ('R3 T01', 'experiments/a6.py', 'prev = r.theta if r.status', 'prev = FIXED if r.status'),
    ('R3 T02', 'experiments/a6.py', '1e3 * (c - a)', '1e3 * (c - b)'),
    ('R3 C01', 'experiments/a4.py', 'OK_DEG = 1e-3', 'OK_DEG = 1.0'),
    ('R3 C02', 'experiments/a4.py', 'np.abs(np.diff(F)) / F[:-1]', 'np.abs(np.diff(F)) / F[0]'),
    ('R3 R01', 'methods/robust.py', 'd / (factor * TUKEY_C * s)', 'd / (TUKEY_C * s)'),
    ('R3 D01', 'methods/dlt.py', 'P = np.linalg.solve(T, Vt[-1].reshape(3, 4) @ S)', 'P = T @ Vt[-1].reshape(3, 4) @ S'),
]


def check(m):
    name, file, old, new = m
    with tempfile.TemporaryDirectory() as d:
        for x in ("nmproj", "app", "tests", "pytest.ini"):
            src = ROOT / x
            shutil.copytree(src, Path(d) / x, ignore=shutil.ignore_patterns("__pycache__")) if src.is_dir() else shutil.copy(src, d)
        p = Path(d) / "nmproj" / file
        s = p.read_text()
        if old not in s:
            return name, "NOT FOUND", ""
        p.write_text(s.replace(old, new))
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=d, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return name, "caught", "timeout"
        why = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
        return name, "SURVIVED" if r.returncode == 0 else "caught", why[0][:90] if why else ""


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(check, MUTATIONS))
    for name, state, why in res:
        note = "equivalent: " + EQUIVALENT[name] if name in EQUIVALENT else why
        if state != "caught" or "-v" in sys.argv:
            print(f"{state:10s} {name}  {note}")
    print(f"{sum(s == 'caught' for _, s, _ in res)} caught of {len(res)}, {len(EQUIVALENT)} equivalent")
