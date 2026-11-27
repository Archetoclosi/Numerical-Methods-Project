"""Metadata and verdicts saved next to the results.

A verdict is a list of claims. Each claim has a hand-written sentence with
placeholders, the measured values that fill them, and whether the data support it.
The recommendation is an opinion and has no check.
"""
import datetime
import json


def save(out, seed, trials, prediction, claims, predicted_in_advance=True, figures=(), tables=(), recommendation="", disclosure=""):
    """claims: list of (template, values, holds). disclosure: what was seen before the evaluation, or changed after it."""
    failed = [t.format(**v) for t, v, ok in claims if not ok]
    data = {"date": datetime.date.today().isoformat(), "seed": seed, "trials": trials,
            "prediction": prediction, "predicted_in_advance": predicted_in_advance, "disclosure": disclosure,
            "figures": list(figures), "tables": list(tables),
            "recommendation": recommendation,
            "valid": not failed, "failed": failed,
            "claims": [t.format(**v) for t, v, _ in claims],
            "verdict": " ".join(t.format(**v) for t, v, _ in claims)}
    (out / "report.json").write_text(json.dumps(data, indent=1) + "\n")
    for f in failed:
        print("VERDICT NO LONGER VALID, rewrite this claim:", f)
    if not failed:
        print("verdict: all claims hold")


def table(title, columns, rows, note=""):
    return {"title": title, "note": note, "columns": list(columns), "rows": [[str(c) for c in r] for r in rows]}


def figure(out, name, title, note, draw):
    """Save a light version for the report and a dark one for the UI; draw(plt) returns a figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for suffix, style, face in (("", "default", "white"), ("_dark", "dark_background", "#131924")):
        with plt.style.context(style):
            fig = draw(plt)
            fig.set_facecolor(face)
            for ax in fig.axes:
                ax.set_facecolor(face)
            fig.savefig(out / f"{name}{suffix}.png", dpi=160, facecolor=face)
            plt.close(fig)
    return {"title": title, "note": note, "file": f"{name}_dark.png"}
