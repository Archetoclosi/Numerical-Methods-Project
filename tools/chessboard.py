"""A4 chessboard for camera calibration: 10 x 7 squares of 25 mm (9 x 6 inner corners), with a 100 mm check line."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

COLS, ROWS, SQUARE = 10, 7, 25.0  # squares, mm
W, H = 297.0, 210.0                # A4 landscape, mm


def main(path="calibration/chessboard_A4.pdf"):
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    x0, y0 = (W - COLS * SQUARE) / 2, (H - ROWS * SQUARE) / 2 + 6
    for i in range(COLS):
        for j in range(ROWS):
            if (i + j) % 2 == 0:
                ax.add_patch(Rectangle((x0 + i * SQUARE, y0 + j * SQUARE), SQUARE, SQUARE, color="black", lw=0))
    ax.plot([x0, x0 + 100], [y0 - 9, y0 - 9], color="black", lw=1)
    for x in (x0, x0 + 100):
        ax.plot([x, x], [y0 - 11, y0 - 7], color="black", lw=1)
    ax.text(x0 + 104, y0 - 9, "this line must measure 100 mm; squares 25 mm; 9 x 6 inner corners; print at 100%, no fit to page",
            va="center", fontsize=7)
    fig.savefig(path)
    print("saved", path)


if __name__ == "__main__":
    main()
