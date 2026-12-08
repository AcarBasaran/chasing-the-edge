"""Slide 3 figure: the paper's fixed band, op 11-14, held for every training step. One visual element for the
PowerPoint slide (no title, subtitle or footnote; the slide carries those and the example problem as text).

Data: the fixed band's sampler log (column B, seed 0; the sampler is the same in column A), as the share of each
step's 1,024-problem batch at each level. Marked: the easy / medium / hard test ranges (op 2-10 / 11-14 / 15-20).
Sized for half a 13.33 in slide (6.0 x 5.4 in), so 14 pt text stays 14 pt when placed at that width.

    $EDGE_PY eval/deck_s03_the_paper.py   ->  results/deck/s03_the_paper.{png,pdf}
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import deck_style as ds


def band_shares(col: str = "B") -> np.ndarray:
    """levels 2-20 x steps: share of each step's batch at each level."""
    steps = ds.sampler_steps(col, "fixed_band")
    m = np.zeros((19, len(steps)))
    for j, s in enumerate(steps):
        n = sum(s["chosen"].values())
        assert n == 1024, n
        for k, v in s["chosen"].items():
            m[int(k) - 2, j] = v / n
    return m


def main():
    shares = band_shares()
    n_steps = shares.shape[1]
    assert n_steps == 100 and shares[:9].sum() == 0 and shares[13:].sum() == 0, "band is not op 11-14 only"

    W, H = 6.0, 5.4
    fig, ax = ds.figure(w=W, h=H)
    ax.set_position([0.98 / W, 0.88 / H, 2.95 / W, 4.32 / H])     # inches: room for the y label and the brackets
    cmap = LinearSegmentedColormap.from_list("band", [ds.SURF, ds.COLOR["fixed_band"]])
    ax.imshow(shares, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=0.25, interpolation="nearest",
              extent=(0.5, n_steps + 0.5, 1.5, 20.5))
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(1.5, 20.5)
    ax.set_xticks([1, 25, 50, 75, 100])
    ax.set_yticks([2, 5, 8, 11, 14, 17, 20])
    ax.set_xlabel("training step", labelpad=8)
    ax.set_ylabel("difficulty (op)", labelpad=8)
    for yy in (10.5, 14.5):
        ax.axhline(yy, color=ds.GRID, lw=1.0, zorder=0)
    ax.text(n_steps / 2 + 0.5, 12.5, "op 11–14\nevery step", fontsize=17, fontweight="bold", color="white",
            ha="center", va="center", linespacing=1.15)

    # test ranges, bracketed to the right of the plot
    tx = n_steps + 9
    for a, b, text in [(2, 10, "easy test\nop 2–10"), (11, 14, "medium test\nop 11–14"),
                       (15, 20, "hard test\nop 15–20:\nnever trained;\nbase model\nsolves none")]:
        ax.plot([tx, tx], [a - 0.38, b + 0.38], color=ds.INK2, lw=2.2, clip_on=False, solid_capstyle="butt")
        ax.text(tx + 5, (a + b) / 2, text, fontsize=15, color=ds.INK, ha="left", va="center", clip_on=False,
                linespacing=1.15)

    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s03_the_paper.{ext}", facecolor=ds.SURF)
    lo, hi = shares[9:13].min(), shares[9:13].max()
    print(ds.OUT / "s03_the_paper.png", f"band share per level {lo:.3f}-{hi:.3f}")


if __name__ == "__main__":
    main()
