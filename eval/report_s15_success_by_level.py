"""Report version of slide 15: success rate by difficulty, column B, seed 0, sized for ONE column of the course
template (3.25 in wide, 7 pt text at print size). Same data as the slide (results/deck/s15_points.csv, written by
eval/deck_s15_success_by_level.py); only the canvas, fonts and legend placement differ.

x = op 11-20 (medium test set op 11-14, hard op 15-20); y = pass@128 on NORMAL test problems, which both graders
score identically. Hollow marker = the arm trained on that level, filled = it never did (said in the caption).
Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/report_s15_success_by_level.py   ->  results/deck/s15_success_by_level_column.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

ARMS = ["fixed_band", "tau5", "tau3", "tau1", "window", "control", "uniform"]
NAME = {"fixed_band": "fixed band (paper)", "tau5": "τ = 0.5", "tau3": "τ = 0.3", "tau1": "τ = 0.1",
        "window": "window", "control": "range control", "uniform": "uniform 2–20"}
BAND = (11, 14)
FS = 7.0


def main():
    t = pd.read_csv(ds.OUT / "s15_points.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})
    W, H = 3.3, 2.0
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.42 / W, 0.36 / H, 2.8 / W, 1.57 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)

    ax.axvspan(BAND[0] - 0.5, BAND[1] + 0.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(sum(BAND) / 2, 109, "paper's band", ha="center", va="top", fontsize=FS, color=ds.INK)
    for a in ARMS[::-1]:                       # fixed band drawn last, on top
        s = t[t.arm == a].sort_values("op")
        c, lw = ds.COLOR[a], (1.6 if a == "fixed_band" else 1.0)
        z = 3 if a == "fixed_band" else 2
        ax.plot(s.op, s.pass128, color=c, lw=lw, zorder=z, solid_capstyle="round")
        for _, r in s.iterrows():
            ax.plot(r.op, r.pass128, marker="o", ms=3.2, mew=0.9, mec=c, mfc=ds.SURF if r.trained else c,
                    zorder=z + 1)
    ax.set_xlim(10.5, 20.5)
    ax.set_ylim(-3, 110)
    ax.set_xticks(range(11, 21))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("difficulty (op)", labelpad=2)
    ax.set_ylabel("pass@128, normal problems (%)", labelpad=3)
    ax.grid(axis="y", color=ds.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Legend in the empty lower left (op 11-15 below 80 %): every line there is above 80 %.
    handles = [Line2D([], [], color=ds.COLOR[a], lw=1.6 if a == "fixed_band" else 1.0, marker="o", ms=3.2,
                      mew=0.9, mec=ds.COLOR[a], mfc=ds.COLOR[a], label=NAME[a]) for a in ARMS]
    leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=False, fontsize=FS - 0.5,
                    handlelength=1.6, handletextpad=0.5, labelspacing=0.3, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s15_success_by_level_column.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s15_success_by_level_column.png")


if __name__ == "__main__":
    main()
