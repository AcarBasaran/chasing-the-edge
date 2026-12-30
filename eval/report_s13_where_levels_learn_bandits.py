"""Final report version of "where a level learns fastest" (column B) with the capped bandit's own curves, sized for ONE
column of the course template (3.3 in wide, 7 pt text at print size). Column version of
eval/deck_s13_where_levels_learn_bandits.py: same data, same conventions, only the canvas, fonts and legend differ.

x = a level's current batch success p (training reward, T = 1, 5-step mean); y = its rise in p per 10 steps (change
over +-5 steps), method eval/scurve.py (`curves`, `rates`), unchanged.
  * Fixed band, op 13 and op 14 (seed 0), solid: results/s13_fixed_band_B_curves.csv (recovered from the committed
    figure's vector paths by eval/s13_recover.py; the logs were lost with scratch).
  * Capped bandit, op 13 and op 14 (seed 0), dashed: its sampler log (results/stage1/), drawn up to the first step
    where the level stops rising (rise <= 0), as in the slide; past that the bandit trains it with 12-54 prompts a
    step and the estimate is sampling noise. The cap itself withdraws reward above p = 0.3, so these curves are shaped
    by the cap and are not an independent measurement of where a level learns fastest.
  * Dots: each curve's fastest rise. Shading: the tau = 0.1 and tau = 0.3 target bands. Dotted line: the cap, p = 0.3.
Before drawing, the per-curve summary is recomputed and checked against the committed results/deck/s13_points_bandits.csv.
Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/report_s13_where_levels_learn_bandits.py
      -> results/deck/s13_where_levels_learn_bandits_column.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
import deck_s13_where_levels_learn_bandits as src  # noqa: E402
from scurve import curves, rates  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CAP = src.CAP
FS = 7.0
DASH = (0, (3.5, 1.8))


def main():
    fb = src.fixed_band()
    cb = {L: rates(c) for L, c in curves(REPO / src.LOGS["capped bandit s0"]).items() if L in (13, 14)}

    # the curves must give the committed summary (fastest rise and the p there)
    ref = pd.read_csv(ds.OUT / "s13_points_bandits.csv").set_index(["arm", "level"])
    for arm, d in (("fixed band s0", fb), ("capped bandit s0", cb)):
        for L in (13, 14):
            s, p, r = max(d[L], key=lambda x: x[2])
            row = ref.loc[(arm, L)]
            assert (round(r, 3), round(p, 3), s) == (row.fastest_rise, row.p_at_fastest, row.step), (arm, L, s, p, r)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})
    W, H = 3.3, 2.5
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.45 / W, 0.36 / H, 2.77 / W, 1.74 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)

    for lo, hi, arm in ((0.05, 0.2, "tau1"), (0.2, 0.4, "tau3")):
        ax.axvspan(lo, hi, color=ds.COLOR[arm], alpha=0.13, lw=0, zorder=0)
        ax.text((lo + hi) / 2, -0.078, f"{ds.LABEL[arm]}\nband", ha="center", va="bottom", fontsize=FS - 0.5,
                color=ds.INK, linespacing=1.1)
    ax.axhline(0, color=ds.INK2, lw=0.6, zorder=1)
    ax.axvline(CAP, ymin=0.16, ymax=0.97, color=ds.INK, lw=0.9, ls=(0, (1.2, 1.8)), zorder=2)
    ax.text(CAP + 0.006, 0.548, "cap 0.3", ha="left", va="top", fontsize=FS, color=ds.INK, fontweight="bold")

    for L in (13, 14):
        stop = next(i for i, (_, _, r) in enumerate(cb[L]) if r <= 0)
        cb[L] = cb[L][:stop + 1]
        print(f"capped bandit op {L}: drawn to step {cb[L][-1][0]} (first rise <= 0)")
        for rs, c, ls in ((fb[L], src.FB_COLOR[L], "-"), (cb[L], src.CB_COLOR[L], DASH)):
            ax.plot([p for _, p, _ in rs], [r for _, _, r in rs], color=c, lw=1.1, ls=ls, zorder=3,
                    solid_joinstyle="round", dash_joinstyle="round")
            s, p, r = max(rs, key=lambda x: x[2])
            ax.plot([p], [r], "o", ms=4.2, color=c, mec=ds.SURF, mew=0.8, zorder=5)

    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.085, 0.56)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_xticklabels(["0", ".1", ".2", ".3", ".4", ".5", ".6", ".7"])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticklabels(["0", "+.1", "+.2", "+.3", "+.4", "+.5"])
    ax.grid(axis="y", color=ds.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("current success rate p", labelpad=2)
    ax.set_ylabel("rise in p per 10 steps", labelpad=3)

    pk = lambda rs: max(rs, key=lambda x: x[2])[1]  # noqa: E731
    handles = [Line2D([], [], color=src.FB_COLOR[13], lw=1.1, label=f"fixed band, op 13   {pk(fb[13]):.2f}"),
               Line2D([], [], color=src.FB_COLOR[14], lw=1.1, label=f"fixed band, op 14   {pk(fb[14]):.2f}"),
               Line2D([], [], ls="none", marker="o", ms=4.2, color=ds.INK2, mec=ds.SURF, mew=0.8,
                      label="dot: fastest rise, at p"),
               Line2D([], [], color=src.CB_COLOR[13], lw=1.1, ls=DASH,
                      label=f"capped bandit, op 13   {pk(cb[13]):.2f}"),
               Line2D([], [], color=src.CB_COLOR[14], lw=1.1, ls=DASH,
                      label=f"capped bandit, op 14   {pk(cb[14]):.2f}")]
    # legend above the axes (inside them it covers the curve tops and the cap label at column width)
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.45 / W, (H - 0.03) / H), ncol=2,
                     frameon=False, fontsize=FS - 0.8, handlelength=2.2, handletextpad=0.5, labelspacing=0.3,
                     columnspacing=1.0, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    ds.assert_inside(fig)
    for ext in ("png", "pdf"):
        fig.savefig(ds.OUT / f"s13_where_levels_learn_bandits_column.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s13_where_levels_learn_bandits_column.png")


if __name__ == "__main__":
    main()
