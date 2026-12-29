"""Report version of slide 9: where each sampler went, column B, seed 0, sized for ONE column of the course
template (3.3 in wide, 7 pt text at print size).

Decluttered for the report (Acar, 2026-12-08): column B only (column A's levels are in Table 1), no title, subtitle
or footnote; the end-of-line labels and the shaded band stay on the figure. The window is drawn at its centre level
k (it trains k-1, k, k+1 at 25/50/25 %); the caption says so. Small fixed vertical offsets keep coinciding segments
visible, as on the slide (eval/deck_s09_staircase.py).

    $EDGE_PY eval/report_s09_staircase.py   ->  results/deck/s09_staircase_column.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
from deck_s09_staircase import ARMS, OFFSET, levels, lvname  # noqa: E402

FS = 7.0


def main():
    data = {("B", a): levels("B", a) for a in ARMS}
    ends = {k: v[1][-1] for k, v in data.items()}
    sets = {k: v[2] for k, v in data.items()}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})
    W, H = 3.3, 2.15
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.36 / W, 0.36 / H, 1.82 / W, 1.72 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)

    ax.axhspan(10.5, 14.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(97, 11.0, "paper's fixed band", ha="right", va="center", fontsize=FS, color=ds.INK)
    for arm in ARMS:
        st, top, _ = data[("B", arm)]
        x = np.append(st, st[-1] + 1)
        y = np.append(top, top[-1]) + OFFSET[arm]
        ax.step(x, y, where="post", color=ds.COLOR[arm], lw=1.4, solid_capstyle="butt", zorder=3)
        ax.text(103, ends[("B", arm)] + OFFSET[arm], f"{ds.LABEL[arm]} → {lvname('B', arm, ends, sets)}",
                ha="left", va="center", fontsize=FS, color=ds.INK, fontweight="bold", clip_on=False)
    ax.set_xlim(0, 101)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(10.4, 20.6)
    ax.set_yticks(range(11, 21))
    ax.grid(axis="y", color=ds.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("training step", labelpad=2)
    ax.set_ylabel("level trained (op)", labelpad=3)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s09_staircase_column.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s09_staircase_column.png")


if __name__ == "__main__":
    main()
