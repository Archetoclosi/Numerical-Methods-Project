"""B4a: the exponential filter as an ODE: order, stability, irregular steps, holes."""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from ..methods import ode
from ..problems import signal
from . import report

SEED, TRIALS = 20261203, 100
TAU = 0.064 / np.log(2)   # the exact time constant of alpha = 0.5 at the median step
STYLE = {m: s for m, s in zip(ode.METHODS, (("#d95926", "--"), ("#3987e5", "-"), ("#199e70", ":"), ("#c98500", "-."), ("#d55181", (0, (4, 2))),
                                            ("#9085e9", (0, (8, 3))), ("#e9e7df", "-"), ("#8d98a8", (0, (1, 1)))))}
PREDICTION = ("Orders 1, 1, 2, 4, 2 with the true input; RK4 falls to 2 with sampled input. Explicit Euler and Heun are stable for h/tau below 2, RK4 below 2.79, "
              "AB2 below 1, implicit and exact always; a 1 s hole with tau = 92 ms makes explicit methods blow up unless the filter restarts. The fixed-alpha "
              "EMA is implicit Euler with tau = h, so its time constant varies by about 25% with the jitter. With jitter the exact solution with linear input is "
              "closest to the continuous filter, implicit Euler the furthest among stable ones.")


def continuous(truth, t, tau):
    """The filter applied to the noise-free signal, integrated very accurately."""
    sol = solve_ivp(lambda s, y: (truth(s) - y) / tau, (t[0], t[-1]), [truth(t[0])], t_eval=t, rtol=1e-10, atol=1e-10, max_step=0.01)
    return sol.y[0]


def run(out=Path("results/B4a")):
    out.mkdir(parents=True, exist_ok=True)
    tau, fr = 0.1, 1.0
    order = {}
    for m in ode.METHODS[:-1]:
        for kind in ("true input", "sampled input"):
            err = []
            for n in (50, 100, 200, 400, 800):
                t = np.linspace(0, 1, n + 1)
                x = np.sin(2 * np.pi * fr * t)
                fn = (lambda s: np.sin(2 * np.pi * fr * s)) if kind == "true input" and not m.startswith("exact") else None
                err.append(np.abs(ode.run(m, t, x, tau, true_x=fn) - ode.sine_response(t, tau, fr)).max())
            order[m, kind] = float(np.log2(err[-2] / err[-1]))

    # Stability edges on the negative real axis.
    z = -np.linspace(0, 5, 50001)
    edge = {m: float(-z[np.argmax(ode.stability(m, z) > 1 + 1e-12)]) if (ode.stability(m, z) > 1 + 1e-12).any() else np.inf for m in ode.METHODS[:-1]}

    # Synthetic signals with measured jitter: error against the continuous filter, with and without a 1 s hole.
    rng = np.random.default_rng(SEED)
    errs = {(m, g, rs): [] for m in ode.METHODS for g in (False, True) for rs in (False, True)}
    spike = {(m, rs): [] for m in ode.METHODS for rs in (False, True)}
    spike_ref = {(m, rs): [] for m in ode.METHODS for rs in (False, True)}
    for _ in range(TRIALS):
        truth = signal.make_truth(rng, 20)
        r = signal.record(rng, truth, 20, 0.0, 0)
        ref = continuous(truth, r.t, TAU)
        for g in (False, True):
            x = r.x.copy()
            if g:
                x[(r.t > 9) & (r.t < 10)] = np.nan
            after = r.t > 11 if g else r.t > 1
            for m in ode.METHODS:
                for rs in (False, True):
                    y = ode.run(m, r.t, x, TAU, restart_after=0.5 if rs else None)
                    e = y[after] - ref[after]
                    errs[m, g, rs].append(float(np.sqrt(np.mean(e**2))) if np.isfinite(e).all() else np.inf)
                    if g:
                        first = np.flatnonzero(r.t >= 10)[0]
                        spike[m, rs].append(abs(y[first] - truth(r.t[first])))
                        spike_ref[m, rs].append(abs(y[first] - ref[first]))
    E = lambda m, g=False, rs=False: float(np.median(errs[m, g, rs]))
    SP = lambda m, rs=False: float(np.median(spike[m, rs]))
    SR = lambda m, rs=False: float(np.median(spike_ref[m, rs]))
    q = signal.draw(signal.DT_QUANTILES, np.random.default_rng(1), 100000, signal.LATENT_CORRELATION)
    eff = {"implicit Euler reading, tau = h": np.quantile(q, [.05, .5, .95]), "exact reading, tau = -h / ln(1 - alpha)": np.quantile(q / np.log(2), [.05, .5, .95])}

    def draw(plt):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        zz = -np.linspace(0, 4, 400)
        for m in ode.METHODS[:-2]:
            c, d = STYLE[m]
            axs[0].plot(-zz, ode.stability(m, zz), color=c, ls=d, lw=2, label=m)
        axs[0].axhline(1, color="#8d98a8", lw=1)
        axs[0].set(xlabel="h / tau", ylabel="|amplification per step|", ylim=(0, 3))
        axs[0].legend(frameon=False, fontsize=8)
        rr = np.random.default_rng(7)
        tr = signal.make_truth(rr, 14)
        rec = signal.record(rr, tr, 14, 0.4, 0)
        x = rec.x.copy()
        x[(rec.t > 6) & (rec.t < 7)] = np.nan
        axs[1].plot(rec.t, x, color="#3987e5", lw=1, alpha=0.6, label="samples, 1 s hole")
        for m in ("explicit Euler", "implicit Euler", "fixed alpha"):
            c, d = STYLE[m]
            axs[1].plot(rec.t, np.clip(ode.run(m, rec.t, x, TAU), -60, 60), color=c, ls=d, lw=2, label=m)
        axs[1].set(xlabel="time (s)", ylabel="yaw (deg), clipped at 60", xlim=(4, 10))
        axs[1].legend(frameon=False, fontsize=8)
        return fig

    f = lambda v: "inf" if not np.isfinite(v) else f"{v:.3g}"
    tabs = [report.table("Observed order, x = sin(2 pi t), tau = 0.1 s", ["Method", "True input between samples", "Linear input between samples"],
                         [[m, f"{order[m, 'true input']:.2f}", f"{order[m, 'sampled input']:.2f}"] for m in ode.METHODS[:-1]], "From the last halving of the step. Exact methods always use the samples."),
            report.table("Stability on the negative real axis", ["Method", "Stable for h/tau up to"], [[m, f(edge[m])] for m in ode.METHODS[:-1]]),
            report.table("Error against the continuous filter, jittered steps", ["Method", "No hole", "1 s hole", "1 s hole, restart after 0.5 s", "First sample after the hole, against the signal", "Same, with restart", "First sample after the hole, against the continuous filter", "Same, with restart"],
                         [[m, f(E(m)), f(E(m, True)), f(E(m, True, True)), f(SP(m)), f(SP(m, True)), f(SR(m)), f(SR(m, True))] for m in ode.METHODS],
                         f"Median RMS (degrees) over {TRIALS} noise-free synthetic signals, tau = {1e3 * TAU:.0f} ms. With a hole the RMS covers the time from 1 s after it, against a filter that never stopped; the last four columns show the first output after the hole, against the noise-free signal (a restart copies the sample, so zero by construction) and against the continuous filter."),
            report.table("Time constant hidden in the fixed alpha = 0.5", ["Reading", "5%", "Median", "95%"], [[k, *(f"{1e3 * v:.0f} ms" for v in val)] for k, val in eff.items()], "From the measured frame intervals.")]
    for tb in tabs:
        print("\n##", tb["title"])
        for r in tb["rows"]:
            print("  ".join(map(str, r)))
    d = dict(order=order, edge=edge, E=E, SP=SP, SR=SR, eff=eff)
    report.save(out, SEED, TRIALS, PREDICTION, claims(d), tables=tabs,
                recommendation="The exact formula for linear input with a chosen tau: stable at any step and second order for a smooth input. Restarting after long holes removes the spike but forgets the past; it was not tested with noise.",
                figures=[report.figure(out, "stability", "Stability and a hole in the data", "Left: amplification for y' = -y / tau. Right: one signal with a 1 s hole.", draw)])


def claims(d):
    o, e, E, SP, SR, eff = d["order"], d["edge"], d["E"], d["SP"], d["SR"], d["eff"]
    T, S = "true input", "sampled input"
    k = "implicit Euler reading, tau = h"
    return [
        ("Orders with the true input are {a:.2f}, {b:.2f}, {c:.2f}, {g:.2f} and {h:.2f} (explicit and implicit Euler, Heun, RK4, AB2), as predicted; with x linear between samples RK4 falls to {i:.2f}.",
         {"a": o["explicit Euler", T], "b": o["implicit Euler", T], "c": o["Heun", T], "g": o["RK4", T], "h": o["AB2", T], "i": o["RK4", S]},
         all(abs(o[m, T] - p) < 0.1 for m, p in (("explicit Euler", 1), ("implicit Euler", 1), ("Heun", 2), ("RK4", 4), ("AB2", 2))) and abs(o["RK4", S] - 2) < 0.1),
        ("Stability limits for h/tau at constant step: {a:.2f} (explicit Euler), {b:.2f} (Heun), {c:.2f} (RK4), {g:.2f} (AB2); implicit Euler and the exact formulas have none.",
         {"a": e["explicit Euler"], "b": e["Heun"], "c": e["RK4"], "g": e["AB2"]},
         abs(e["explicit Euler"] - 2) < .01 and abs(e["Heun"] - 2) < .01 and abs(e["RK4"] - 2.785) < .01 and abs(e["AB2"] - 1) < .01 and np.isinf(e["implicit Euler"])),
        ("A 1 s hole is one step with h/tau near 11, not a sequence: explicit Euler errs by {a:.0f} degrees on the first sample after it, Heun by {h:.0f} and RK4 by {r:.0f}, as their amplification at that h/tau predicts (implicit Euler {b:.1f}); the error then decays.",
         {"a": SP("explicit Euler"), "b": SP("implicit Euler"), "h": SP("Heun"), "r": SP("RK4")}, SP("RK4") > SP("Heun") > SP("explicit Euler") > 5 * SP("implicit Euler") and SP("explicit Euler", True) < SP("implicit Euler")),
        ("Restarting copies the sample: against the continuous filter the first output then errs by {a:.1f} degrees, against {b:.0f} for explicit Euler without restart and {c:.1f} for implicit Euler without it.",
         {"a": SR("explicit Euler", True), "b": SR("explicit Euler"), "c": SR("implicit Euler")}, 0.1 <= SR("explicit Euler", True) <= 2 and SR("explicit Euler", True) < SR("explicit Euler")),
        ("The prediction that explicit methods blow up was wrong: the RMS error over the time from 1 s after the hole is back to {a:.2f} degrees (explicit Euler).", {"a": E("explicit Euler", True)}, np.isfinite(E("explicit Euler", True)) and E("explicit Euler", True) < 1),
        ("The fixed alpha = 0.5 hides a time constant that follows the step: {a:.0f} to {b:.0f} ms (5% to 95%) read as implicit Euler, as predicted.",
         {"a": 1e3 * eff[k][0], "b": 1e3 * eff[k][2]}, 0.7 < eff[k][0] / eff[k][1] < 0.8 and 1.15 < eff[k][2] / eff[k][1] < 1.3),
        ("With jitter the exact solution with linear input is closest to the continuous filter ({a:.3f} degrees), then RK4 ({b:.3f}). The worst are not implicit Euler ({c:.3f}) but the held input and the fixed alpha ({g:.3f} and {h:.3f}), against the prediction.",
         {"a": E("exact, linear input"), "b": E("RK4"), "c": E("implicit Euler"), "g": E("exact, held input"), "h": E("fixed alpha")},
         E("exact, linear input") == min(E(m) for m in ode.METHODS) and min(E("exact, held input"), E("fixed alpha")) > E("implicit Euler") and E("RK4") == sorted(E(m) for m in ode.METHODS)[1])]
