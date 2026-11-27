"""Draws the pipeline diagram of the report: report/figures/pipeline.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, AMBER, GREY, INK = "#3987e5", "#c98500", "#8d98a8", "#1f2937"
ROWS = [
    ("Project A: one frame", BLUE, [
        ("Camera frame", "calibrated K (A8)"),
        ("Landmarks", "MediaPipe, 478 points"),
        ("Linear start", "DLT, Hartley (A2)"),
        ("Least squares", "GN, LM, CG, ADAM (A4)\ninner step (A3)\nrobust losses (A5)"),
        ("Pose", "warm start (A6)\nreliability (A7)"),
    ]),
    ("Project B: the series", AMBER, [
        ("Angles over time", "irregular steps\nand gaps (B1)"),
        ("Fill short gaps", "interpolation (B3)\nspline system (B2)"),
        ("Filter", "EMA as an ODE (B4a)\nlocal fits (B4b)"),
        ("Index D/T", "quadrature (B5)\nMonte Carlo (B6)"),
        ("Real data", "Sigillum sessions (B7)\nour recordings (B8)"),
    ]),
]


def main(out=Path("report/figures/pipeline.png")):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.set(xlim=(0, 12), ylim=(0, 5.0))
    ax.axis("off")
    w, h, gap = 2.0, 1.25, 0.4
    ys = (3.3, 1.0)
    X = lambda i: 0.15 + i * (w + gap)
    for (title, color, boxes), y, ty in zip(ROWS, ys, (ys[0] + h + 0.15, ys[1] - 0.4)):
        ax.text(0.15, ty, title, fontsize=11, fontweight="bold", color=color)
        for i, (head, sub) in enumerate(boxes):
            ax.add_patch(FancyBboxPatch((X(i), y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=1.6))
            ax.text(X(i) + w / 2, y + h - 0.24, head, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
            ax.text(X(i) + w / 2, y + 0.42, sub, ha="center", va="center", fontsize=8, color=INK, linespacing=1.3)
            if i:
                ax.add_patch(FancyArrowPatch((X(i) - gap + 0.04, y + h / 2), (X(i) - 0.04, y + h / 2), arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.4))
    # every pose feeds the series: down from the last box of A, left along the channel, down into the first box of B
    mid = (ys[0] + ys[1] + h) / 2
    xa, xb = X(4) + w / 2, X(0) + w / 2
    ax.plot([xa, xa, xb], [ys[0] - 0.04, mid, mid], color=GREY, lw=1.4)
    ax.add_patch(FancyArrowPatch((xb, mid), (xb, ys[1] + h + 0.04), arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.4))
    ax.text((xa + xb) / 2, mid + 0.08, "one pose per frame", ha="center", va="bottom", fontsize=8, color=GREY)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
