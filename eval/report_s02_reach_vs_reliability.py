"""Report version of slide 2: reach against reliability, column B, seed 0, one dot per arm, sized for ONE column of
the course template (3.3 in wide, 7 pt text at print size). Same numbers as the slide (results/deck/s02_points.csv,
written by eval/deck_s02_reach_vs_reliability.py).

Decluttered for the report (Acar, 2026-12-08): only the dots and the arm names stay on the figure, plus "hindsight"
on the range control, which the reader must not miss. The slide's arrows and their deltas, the value labels, the
seed-spread bracket and the "better on both" cue are said in the caption and the text instead.
Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/report_s02_reach_vs_reliability.py  ->  results/deck/s02_reach_vs_reliability_column.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

FS = 7.0
# arm: label, offset in points, ha, va, bold
PLACE = {"fixed_band": ("paper's fixed band", (6, 0), "left", "center", True),
         "tau5": ("τ = 0.5", (0, -5), "center", "top", False),
         "tau3": ("τ = 0.3", (-5, 0), "right", "center", False),
         "uniform": ("uniform 2–20", (0, -5), "center", "top", False),
         "control": ("range control\n(hindsight)", (0, 5), "center", "bottom", True),
         "tau1": ("τ = 0.1", (-5, 0), "right", "center", True),
         "window": ("window", (0, -5), "center", "top", False)}


def main():
    t = pd.read_csv(ds.OUT / "s02_points.csv").set_index("arm")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})
    W, H = 3.3, 2.15
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.42 / W, 0.36 / H, 2.8 / W, 1.72 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)

    for arm, (name, off, ha, va, bold) in PLACE.items():
        x, y = t.loc[arm, "newly"], 100 * t.loc[arm, "med_p1"]
        c = ds.COLOR[arm]
        if arm == "fixed_band":
            ax.scatter(x, y, s=34, marker="s", facecolor=ds.SURF, edgecolor=c, linewidth=1.4, zorder=4)
            ax.scatter(x, y, s=7, marker="s", color=c, zorder=5)
        else:
            ax.scatter(x, y, s=26, color=c, edgecolor=ds.SURF, linewidth=0.7, zorder=4)
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=FS, color=ds.INK,
                    fontweight="bold" if bold else "normal", linespacing=1.05, zorder=6)
    ax.set_xlim(52, 130)
    ax.set_ylim(63.6, 76.0)
    ax.set_xticks([60, 80, 100, 120])
    ax.set_yticks([64, 68, 72, 76])
    ax.set_xlabel("reach: hard problems newly solved", labelpad=2)
    ax.set_ylabel("reliability: medium pass@1 (%)", labelpad=3)
    ax.grid(color=ds.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s02_reach_vs_reliability_column.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s02_reach_vs_reliability_column.png")


if __name__ == "__main__":
    main()
