"""PROTOTYPE (not a report figure): the report's Figure 2 (success by difficulty, column B, seed 0) with the three Stage 1
bandit arms added, and the hollow/filled markers replaced (docs/bandit_v2.md section 9 item 4).

Problem: "hollow = the arm trained on that level, filled = it never did" carries no information for the bandit arms,
whose 1% floor trains every level from op 11 to 20 at every step. Proposal: marker AREA proportional to the share of
the run's prompts at that level (eval/mechanism_prompt_share.py::allocation: sampler logs for the bandits, the
recovered level schedule for tau and the window, construction for the fixed arms); a small open ring where the arm
put no prompt on that level at all. For one-level arms the area is steps on that level / 100, so it keeps the old
information (trained or not) and adds how much.

y = pass@128 on NORMAL test problems (op 11-14 medium set, op 15-20 hard set), as in the report. The seven original
arms are checked against results/deck/s15_points.csv (the report figure's data) before drawing.
Single visual, report-column width (3.3 in, 7 pt): no title, subtitle or footnote.

    $EDGE_PY eval/proto_success_by_level_share.py  ->  docs/figures/prototypes/success_by_level_share.{png,pdf}, _points.csv
"""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
import mechanism_prompt_share as mp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs/figures/prototypes"
FS = 7.0
ARMS = ["fixed_band", "tau5", "tau3", "tau1", "window", "control", "uniform", "bandit_old", "bandit_exp3", "bandit_cap"]
NAME = {"fixed_band": "fixed band (paper)", "tau5": "τ = 0.5", "tau3": "τ = 0.3", "tau1": "τ = 0.1",
        "window": "window", "control": "range control", "uniform": "uniform 2–20", "bandit_old": "old bandit",
        "bandit_exp3": "uncapped bandit", "bandit_cap": "capped bandit"}
MP_KEY = {"fixed_band": "band"}
STYLE = {"bandit_old": ":", "bandit_exp3": "--", "bandit_cap": "-"}
K = 1.6           # marker diameter (pt) = K * sqrt(share in %): area proportional to the share


def pass128_by_level(run: str, table: Path) -> pd.DataFrame:
    d = pd.read_csv(table)
    d = d[d.split.str.startswith("test_")].copy()
    d["mode"] = d.uid.map(ds.modes())
    d = d[(d["mode"] == "NF") & d.op.between(11, 20)]
    assert (d.n == 128).all(), run
    return d.groupby("op").apply(lambda g: 100 * (g.c_eval > 0).mean()).rename("pass128").reset_index()


def points() -> pd.DataFrame:
    s15 = pd.read_csv(ds.OUT / "s15_points.csv")
    rows = []
    for arm in ARMS:
        if arm.startswith("bandit"):
            run = mp.RUN[arm]
            pt = pass128_by_level(run, REPO / "results/stage1" / run / f"{run}.csv")
        else:
            run = ds.RUN[("B", arm)]
            pt = pass128_by_level(run, ds.b_dir(run) / f"{run}.csv")
            ref = s15[s15.arm == arm].set_index("op").pass128
            assert (abs(pt.set_index("op").pass128 - ref) < 0.006).all(), arm   # the report figure's numbers
        a = mp.allocation(MP_KEY.get(arm, arm))
        for _, r in pt.iterrows():
            L = int(r.op)
            rows.append({"arm": arm, "op": L, "pass128": r.pass128, "share": 100 * a[:, L - 2].sum() / a.sum()})
    return pd.DataFrame(rows)


def main():
    t = points()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK, "axes.labelsize": FS})
    W, H = 3.3, 3.0
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.42 / W, 0.36 / H, 2.8 / W, 2.58 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.axvspan(10.5, 14.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(12.5, 109, "paper's band", ha="center", va="top", fontsize=FS, color=ds.INK)
    color = {a: ds.COLOR.get(a, ds.COLOR["bandit"]) for a in ARMS}
    for a in ARMS[::-1]:
        s = t[t.arm == a].sort_values("op")
        c, z = color[a], (3 if a == "fixed_band" else 2)
        lw = 1.6 if a == "fixed_band" else 1.0
        ax.plot(s.op, s.pass128, color=c, lw=lw, ls=STYLE.get(a, "-"), zorder=z, solid_capstyle="round")
        for _, r in s.iterrows():
            if r.share > 0:
                ax.plot(r.op, r.pass128, marker="o", ms=K * math.sqrt(r.share), mew=0.5, mec=ds.SURF, mfc=c,
                        alpha=0.9, zorder=z + 1)
            else:
                ax.plot(r.op, r.pass128, marker="o", ms=2.6, mew=0.7, mec=c, mfc=ds.SURF, zorder=z + 1)
    ax.set_xlim(10.5, 20.5)
    ax.set_ylim(-3, 127)
    ax.set_xticks(range(11, 21))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("difficulty (op)", labelpad=2)
    ax.set_ylabel("pass@128, normal problems (%)", labelpad=3)
    ax.grid(axis="y", color=ds.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    arms_h = [Line2D([], [], color=color[a], lw=1.6 if a == "fixed_band" else 1.0, ls=STYLE.get(a, "-"),
                     label=NAME[a]) for a in ARMS]
    leg = ax.legend(handles=arms_h, loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=False, fontsize=FS - 0.5,
                    handlelength=2.0, handletextpad=0.5, labelspacing=0.25, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    ax.add_artist(leg)
    size_h = [Line2D([], [], ls="", marker="o", ms=K * math.sqrt(v), mfc=ds.INK2, mec=ds.SURF, mew=0.5,
                     label=f"{v}%") for v in (1, 10, 40)]
    size_h.append(Line2D([], [], ls="", marker="o", ms=2.6, mfc=ds.SURF, mec=ds.INK2, mew=0.7, label="none"))
    leg2 = ax.legend(handles=size_h, loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=FS - 0.5,
                     ncol=4, handletextpad=0.15, columnspacing=0.8, borderaxespad=0,
                     title="marker area: prompts on the level, % of the run", title_fontsize=FS - 0.5,
                     alignment="left")
    for txt in leg2.get_texts():
        txt.set_color(ds.INK)
    leg2.get_title().set_color(ds.INK)
    ds.assert_inside(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"success_by_level_share.{ext}", facecolor=ds.SURF)
    t.round(3).to_csv(OUT / "success_by_level_share_points.csv", index=False)
    print(t.pivot(index="op", columns="arm", values="share").round(1)[ARMS].to_string())
    print(OUT / "success_by_level_share.png")


if __name__ == "__main__":
    main()
