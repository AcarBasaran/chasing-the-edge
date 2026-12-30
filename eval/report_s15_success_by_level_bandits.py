"""Final report version of Figure 2 (success by difficulty, column B, seed 0) with the capped bandit added, sized for
ONE column of the course template (3.3 in wide, 7 pt text at print size), as eval/report_s15_success_by_level.py.

Data: the points of eval/deck_s15_success_by_level_bandits.py, recomputed here through its `points()` (which asserts
the seven original arms against results/deck/s15_points.csv and that every bandit trains every level 11-20 from step
0) and checked against the committed results/deck/s15_points_bandits.csv.

x = op 11-20 (medium test set op 11-14, hard op 15-20); y = pass@128 on NORMAL test problems, which both graders
score identically. The seven original arms keep their markers (hollow = trained on that level, filled = never). The
capped bandit (seed 0) is drawn thick, in the bandit colour, with NO markers: its 1% floor trains every level from
step 0, so hollow/filled says nothing for it (docs/bandit_v2.md section 9 item 4). `--bandits all` adds the old and
uncapped bandits (dotted / dashed) for comparison; the report uses the default (capped only: with ten lines the
op 16-18 region does not stay legible at column width). Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/report_s15_success_by_level_bandits.py [--bandits cap|all] [--out PNG]
      -> results/deck/s15_success_by_level_bandits_column.{png,pdf}            (Figure 2, body)
    ... --bandits all --out results/deck/s15_success_by_level_bandits_all_column.png   (Figure 6, Appendix C)
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
import deck_s15_success_by_level_bandits as src  # noqa: E402

OLD = ["fixed_band", "tau5", "tau3", "tau1", "window", "control", "uniform"]
NAME = {"fixed_band": "fixed band (paper)", "tau5": "τ = 0.5", "tau3": "τ = 0.3", "tau1": "τ = 0.1",
        "window": "window", "control": "range control", "uniform": "uniform 2–20",
        "bandit_cap": "capped bandit", "bandit_exp3": "uncapped bandit", "bandit_old": "old bandit"}
BCOLOR = ds.COLOR["bandit"]
LS = {"bandit_old": (0, (1, 1.4)), "bandit_exp3": (0, (3.5, 1.8)), "bandit_cap": "-"}
LW = {"bandit_old": 1.0, "bandit_exp3": 1.0, "bandit_cap": 2.0}
BAND = (11, 14)
FS = 7.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bandits", choices=["cap", "all"], default="cap")
    ap.add_argument("--out", default=str(ds.OUT / "s15_success_by_level_bandits_column.png"))
    args = ap.parse_args()
    bandits = ["bandit_cap"] if args.bandits == "cap" else ["bandit_old", "bandit_exp3", "bandit_cap"]

    t = src.points()
    ref = pd.read_csv(ds.OUT / "s15_points_bandits.csv")
    m = ref.merge(t, on=["arm", "op"], suffixes=("_ref", ""), validate="1:1")
    assert len(m) == 100
    for c in ("n_problems", "solved_any", "pass1", "pass128"):
        assert (m[f"{c}_ref"] - m[c]).abs().max() < 0.0051, c

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})
    W, H = 3.3, 2.1
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.42 / W, 0.36 / H, 2.8 / W, 1.67 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)

    ax.axvspan(BAND[0] - 0.5, BAND[1] + 0.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(sum(BAND) / 2, 109, "paper's band", ha="center", va="top", fontsize=FS, color=ds.INK)
    for a in OLD[::-1]:                       # fixed band drawn last of the seven, as in Figure 2
        s = t[t.arm == a].sort_values("op")
        c, lw = ds.COLOR[a], (1.6 if a == "fixed_band" else 1.0)
        z = 3 if a == "fixed_band" else 2
        ax.plot(s.op, s.pass128, color=c, lw=lw, zorder=z, solid_capstyle="round")
        for _, r in s.iterrows():
            ax.plot(r.op, r.pass128, marker="o", ms=3.2, mew=0.9, mec=c, mfc=ds.SURF if r.trained else c,
                    zorder=z + 1)
    for b in bandits:                         # on top, no markers
        s = t[t.arm == b].sort_values("op")
        ax.plot(s.op, s.pass128, color=BCOLOR, lw=LW[b], ls=LS[b], zorder=6, solid_capstyle="round",
                dash_capstyle="round")
    ax.set_xlim(10.5, 20.5)
    ax.set_ylim(-3, 110)
    ax.set_xticks(range(11, 21))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("difficulty (op)", labelpad=2)
    ax.set_ylabel("pass@128, normal problems (%)", labelpad=3)
    ax.grid(axis="y", color=ds.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Legend in the empty lower left (op 11-15 below 80 %): every line there is above 80 %.
    handles = [Line2D([], [], color=BCOLOR, lw=LW[b], ls=LS[b], label=NAME[b]) for b in bandits[::-1]]
    handles += [Line2D([], [], color=ds.COLOR[a], lw=1.6 if a == "fixed_band" else 1.0, marker="o", ms=3.2,
                       mew=0.9, mec=ds.COLOR[a], mfc=ds.COLOR[a], label=NAME[a]) for a in OLD]
    leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=False, fontsize=FS - 0.5,
                    handlelength=1.6, handletextpad=0.5, labelspacing=0.28, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    ds.assert_inside(fig)
    out = Path(args.out)
    for ext in ["png", "pdf"]:
        fig.savefig(out.with_suffix(f".{ext}"), facecolor=ds.SURF)
    print(out)
    print(t[t.arm.isin(["bandit_cap", "tau1", "fixed_band", "control"]) & (t.op >= 15)]
          .pivot(index="arm", columns="op", values="pass128").round(1).to_string())


if __name__ == "__main__":
    main()
