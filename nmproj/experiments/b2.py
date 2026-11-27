"""B2: Thomas, Jacobi, Gauss-Seidel and SOR on the spline system."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_banded

from ..methods import tridiag as tri
from ..problems import signal
from . import report

SEED, TRIALS = 20261201, 5
SIZES = (10, 30, 100, 300, 1000, 3000, 10000)
STYLE = {"thomas": ("Thomas", "#3987e5", "-"), "jacobi": ("Jacobi", "#d95926", "--"), "gauss_seidel": ("Gauss-Seidel", "#199e70", ":"),
         "sor": ("SOR, Young's omega", "#c98500", "-.")}
PREDICTION = ("Gershgorin bounds the Jacobi radius by 1/2 for any spacing; with uniform nodes Gauss-Seidel has radius 1/4 and SOR with omega near 1.07 about 0.07. "
              "Iterations to 1e-12: about 40, 20 and 11 to 13. SOR halves the iterations of Gauss-Seidel; Thomas wins. Not-a-knot ends with a long end gap "
              "lose dominance and slow Jacobi down. Iterative solutions agree with Thomas within 1e-11.")


def times(kind, n, rng):
    if kind == "uniform":
        return np.arange(n) * 0.064
    t = np.r_[0.0, np.cumsum(signal.draw(signal.DT_QUANTILES, rng, n - 1, signal.LATENT_CORRELATION))]
    if kind == "gap in the middle":
        t[n // 2:] += 2.0
    elif kind == "gap at the end":
        t[-1] += 2.0
    return t


def banded(a, b, c):
    return np.vstack([np.r_[0, c[:-1]], b, np.r_[a[1:], 0]])


def clock(f, repeat):
    out = []
    for _ in range(repeat):
        t0 = perf_counter()
        f()
        out.append(perf_counter() - t0)
    return 1e6 * float(np.median(out))


def run(out=Path("results/B2")):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for kind in ("uniform", "jitter", "gap in the middle", "gap at the end"):
        for ends in ("natural", "not-a-knot"):
            for n in (30, 300):
                for _ in range(TRIALS):
                    t = times(kind, n, rng)
                    y = signal.make_truth(rng, t[-1])(t) + 0.4 * rng.standard_normal(n)
                    a, b, c, d = tri.spline_system(t, y, ends)
                    ref = tri.thomas(a, b, c, d)
                    rad = tri.radii(a, b, c) if n <= 300 else {}
                    w = tri.optimal_omega(rad["jacobi"]) if rad["jacobi"] < 1 else 1.0
                    rec = {}
                    for name, f in (("jacobi", lambda: tri.jacobi(a, b, c, d)), ("gauss_seidel", lambda: tri.gauss_seidel(a, b, c, d)),
                                    ("sor", lambda: tri.sor(a, b, c, d, w))):
                        r = f()
                        rec[name] = (r.iterations, int(r.converged), float(np.linalg.norm(r.x - ref) / np.linalg.norm(ref)))
                    scan = {om: tri.sor(a, b, c, d, om).iterations for om in np.round(np.arange(0.9, 1.31, 0.02), 2)}
                    best = min(scan, key=lambda o: (scan[o], abs(o - 1)))
                    lap = solve_banded((1, 1), banded(a, b, c), d)
                    gr = np.array(tri.gauss_seidel(a, b, c, d, tol=1e-15, max_iter=200).residuals)
                    kk = np.flatnonzero((gr < 1e-3) & (gr > 1e-13))
                    gs_rate = float((gr[kk[-1]] / gr[kk[0]]) ** (1 / (kk[-1] - kk[0])))
                    rows.append(dict(gs_rate=gs_rate, kind=kind, ends=ends, n=n, rho_j=rad["jacobi"], rho_gs=rad["jacobi"] ** 2, rho_gs_numpy=rad["gauss_seidel"], omega=w, best_omega=best, best_it=scan[best],
                                     gersh=tri.gershgorin_jacobi(a, b, c), gs_bound=tri.gauss_seidel_bound(a, b, c),
                                     thomas_vs_lapack=float(np.linalg.norm(ref - lap) / np.linalg.norm(lap)), **{f"{k}_{i}": v[j] for k, v in rec.items() for j, i in enumerate(("it", "ok", "err"))}))
    T = {}
    for n in SIZES:
        t = times("jitter", n, rng)
        a, b, c, d = tri.spline_system(t, signal.make_truth(rng, t[-1])(t))
        rep = 5 if n <= 1000 else 1
        w = tri.optimal_omega(0.5)
        T[n] = {"thomas": clock(lambda: tri.thomas(a, b, c, d), rep), "jacobi": clock(lambda: tri.jacobi(a, b, c, d), rep),
                "gauss_seidel": clock(lambda: tri.gauss_seidel(a, b, c, d), rep) if n <= 3000 else np.nan,
                "sor": clock(lambda: tri.sor(a, b, c, d, w), rep) if n <= 3000 else np.nan,
                "lapack": clock(lambda: solve_banded((1, 1), banded(a, b, c), d), 20)}

    def agg(kind, ends, n, key, fn=np.median):
        return float(fn([r[key] for r in rows if r["kind"] == kind and r["ends"] == ends and r["n"] == n]))
    cases = [(k, e) for k in ("uniform", "jitter", "gap in the middle", "gap at the end") for e in ("natural", "not-a-knot")]
    t1 = [[k, e, n - 2, f"{agg(k, e, n, 'rho_j'):.3f}", f"{agg(k, e, n, 'gersh'):.3f}", f"{agg(k, e, n, 'rho_gs'):.3f}", f"{agg(k, e, n, 'rho_gs_numpy'):.3f}", f"{agg(k, e, n, 'gs_bound'):.3f}",
           f"{agg(k, e, n, 'omega'):.3f}", f"{agg(k, e, n, 'best_omega'):.2f}", f"{agg(k, e, n, 'gs_rate'):.3f}"] for k, e in cases for n in (30, 300)]
    t2 = [[k, e, n - 2, *(f"{agg(k, e, n, m + '_it'):.0f}" for m in ("jacobi", "gauss_seidel", "sor")), f"{agg(k, e, n, 'best_it'):.0f}",
           f"{max(agg(k, e, n, m + '_err', np.max) for m in ('jacobi', 'gauss_seidel', 'sor')):.0e}", f"{agg(k, e, n, 'thomas_vs_lapack', np.max):.0e}"] for k, e in cases for n in (30, 300)]
    t3 = [[n, *(("–" if not np.isfinite(T[n][m]) else f"{T[n][m]:.0f}") for m in ("thomas", "jacobi", "gauss_seidel", "sor", "lapack"))] for n in SIZES]

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        t = times("jitter", 300, np.random.default_rng(1))
        a, b, c, d = tri.spline_system(t, signal.make_truth(np.random.default_rng(1), t[-1])(t))
        for name, color, dash, r in (("Jacobi", "#d95926", "--", tri.jacobi(a, b, c, d, tol=1e-15)), ("Gauss-Seidel", "#199e70", ":", tri.gauss_seidel(a, b, c, d, tol=1e-15)),
                                     ("SOR", "#c98500", "-.", tri.sor(a, b, c, d, tri.optimal_omega(tri.radii(a, b, c)["jacobi"]), tol=1e-15))):
            axs[0].semilogy(np.arange(1, len(r.residuals) + 1), r.residuals, ls=dash, color=color, label=name, lw=2)
        k = np.arange(1, 60)
        for rate, label in ((0.5, "0.5^k"), (1 / 3, "(1/3)^k"), (0.25, "0.25^k")):
            axs[0].semilogy(k, rate**k, color="#8d98a8", lw=1)
            axs[0].text(k[-1], rate ** k[-1], label, fontsize=8, color="#8d98a8")
        axs[0].set(xlabel="iteration", ylabel="relative residual", ylim=(1e-16, 2))
        axs[0].legend(frameon=False)
        for m, (label, color, dash) in STYLE.items():
            axs[1].loglog(SIZES, [T[n][m] for n in SIZES], ls=dash, color=color, label=label, lw=2)
        axs[1].loglog(SIZES, [T[n]["lapack"] for n in SIZES], color="#8d98a8", ls=(0, (1, 1)), label="LAPACK (reference)", lw=2)
        axs[1].set(xlabel="unknowns", ylabel="time (µs), our Python code")
        axs[1].legend(frameon=False, fontsize=8)
        return fig

    tabs = [report.table("Spectral radii and their bounds", ["Nodes", "Ends", "Unknowns", "Jacobi radius", "Gershgorin bound", "Gauss-Seidel radius, rho_J²", "Same, NumPy eigenvalues", "Its infinity-norm bound", "Young's omega (a candidate for not-a-knot ends)", "Best omega in a scan", "Gauss-Seidel residual ratio, measured"], t1,
                         "Medians over trials. For tridiagonal matrices the Gauss-Seidel radius is exactly the square of the Jacobi one; NumPy's eigenvalues of the non-normal iteration matrix drift from it. The scan tries omega from 0.90 to 1.30 in steps of 0.02. Measured ratio: geometric mean of the residual reduction between 1e-3 and 1e-13, for the right sides of this experiment."),
            report.table("Iterations to a relative residual of 1e-12", ["Nodes", "Ends", "Unknowns", "Jacobi", "Gauss-Seidel", "SOR", "SOR, best omega", "Worst error against Thomas", "Thomas against LAPACK"], t2),
            report.table("Time per solve, jittered nodes", ["Unknowns", "Thomas", "Jacobi", "Gauss-Seidel", "SOR", "LAPACK solve_banded"], t3, "Microseconds. Our methods run in Python loops (Jacobi vectorized); LAPACK is compiled.")]
    for tb in tabs:
        print("\n##", tb["title"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(agg=agg, T=T, rows=rows)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="Thomas for the spline system: a direct O(n) solution, safe because the system is strictly diagonally dominant with both end conditions. Iterative methods only as a lesson on non-normal convergence.",
                figures=[report.figure(out, "convergence", "Convergence and cost", "Left: one system with 300 jittered nodes, natural ends. Right: time against size.", draw)])


def claims(d):
    a, T = d["agg"], d["T"]
    U, J, N, E = "uniform", "jitter", "natural", "not-a-knot"
    worst = max(r[m + "_err"] for r in d["rows"] for m in ("jacobi", "gauss_seidel", "sor"))
    lap = max(r["thomas_vs_lapack"] for r in d["rows"])
    return [
        ("Gershgorin bounds the Jacobi radius by {a:.3f} with natural ends at any spacing, and the radius is {b:.3f} (uniform) to {c:.3f} (gap), as predicted.",
         {"a": max(a(k, N, n, "gersh", np.max) for k in ("uniform", "jitter", "gap in the middle") for n in (30, 300)), "b": a(U, N, 300, "rho_j"), "c": a("gap in the middle", N, 300, "rho_j")},
         max(a(k, N, n, "gersh", np.max) for k in ("uniform", "jitter", "gap in the middle") for n in (30, 300)) <= 0.5 + 1e-12),
        ("Jacobi needs {a:.0f} iterations as predicted, but Gauss-Seidel {b:.0f} and SOR {c:.0f} instead of about 20 and 12 (300 nodes, 298 unknowns, uniform).",
         {"a": a(U, N, 300, "jacobi_it"), "b": a(U, N, 300, "gauss_seidel_it"), "c": a(U, N, 300, "sor_it")},
         abs(a(U, N, 300, "jacobi_it") - 40) <= 3 and a(U, N, 300, "gauss_seidel_it") > 22 and a(U, N, 300, "sor_it") > 15),
        ("On the right sides of this experiment Gauss-Seidel shrinks the residual by {m:.3f} per step, close to its infinity-norm bound 1/3 and above its radius {r:.3f}. How fast an error shrinks early on depends on the error: the iteration matrix is not normal, and NumPy itself reports {q:.3f} for that radius at 298 unknowns.",
         {"m": a(U, N, 300, "gs_rate"), "r": a(U, N, 300, "rho_gs"), "q": a(U, E, 300, "rho_gs_numpy")},
         0.3 < a(U, N, 300, "gs_rate") <= 1 / 3 + 0.01 and abs(a(U, N, 300, "gs_bound") - 1 / 3) < 1e-9 and a(U, E, 300, "rho_gs_numpy") > 1.1 * a(U, E, 300, "rho_gs")),
        ("So SOR saves {p:.0%} of the Gauss-Seidel iterations, not half; even the best omega of a scan gives {b:.0f} against {c:.0f} with Young's omega.",
         {"p": 1 - a(U, N, 300, "sor_it") / a(U, N, 300, "gauss_seidel_it"), "b": a(U, N, 300, "best_it"), "c": a(U, N, 300, "sor_it")},
         0.05 < 1 - a(U, N, 300, "sor_it") / a(U, N, 300, "gauss_seidel_it") < 0.3 and a(U, N, 300, "best_it") >= a(U, N, 300, "sor_it") - 1),
        ("A long gap next to a not-a-knot end raises the Gershgorin bound to {g:.2f}, yet the Jacobi radius stays {r:.3f} and Jacobi takes {j:.0f} iterations; SOR suffers instead, {s:.0f} against {t:.0f}.",
         {"g": a("gap at the end", E, 300, "gersh"), "r": a("gap at the end", E, 300, "rho_j"), "j": a("gap at the end", E, 300, "jacobi_it"), "s": a("gap at the end", E, 300, "sor_it"), "t": a("gap at the end", N, 300, "sor_it")},
         a("gap at the end", E, 300, "gersh") > 0.8 and a("gap at the end", E, 300, "jacobi_it") <= 41 and a("gap at the end", E, 300, "sor_it") > a("gap at the end", N, 300, "sor_it") + 3),
        ("All iterative solutions are within {w:.0e} of Thomas, and Thomas within {l:.0e} of LAPACK.", {"w": worst, "l": lap}, worst < 1e-11 and lap < 1e-13),
        ("Thomas gives the direct solution, to rounding, in two O(n) passes and is the cheapest of our sequential codes. Our vectorized Jacobi is slower up to 300 unknowns and "
         "about as fast from 1000 up ({j1:.0f} against {t1:.0f} µs at 1000, {j3:.0f} against {t3:.0f} at 3000, {j10:.0f} against {t10:.0f} at 10000): no lasting advantage. LAPACK beats both ({l:.0f} µs at 1000).",
         {"j1": T[1000]["jacobi"], "t1": T[1000]["thomas"], "j3": T[3000]["jacobi"], "t3": T[3000]["thomas"], "j10": T[10000]["jacobi"], "t10": T[10000]["thomas"], "l": T[1000]["lapack"]},
         T[1000]["thomas"] < T[1000]["gauss_seidel"] and all(T[n]["jacobi"] > T[n]["thomas"] for n in (10, 30, 100, 300))
         and all(0.7 < T[n]["jacobi"] / T[n]["thomas"] < 1.5 for n in (1000, 3000, 10000)) and T[1000]["lapack"] < T[1000]["thomas"])]
