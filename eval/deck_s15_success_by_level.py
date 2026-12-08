"""Slide 15 figure: success rate by difficulty, column B at the end of training (seed 0), one line per arm.

x = op 11-20 (medium test set op 11-14, hard op 15-20); y = pass@1 (or pass@128) on NORMAL test problems only, which
both graders score identically. Marker: hollow = the arm trained on that level (from its sampler log), filled = it
never did, as in results/hard_by_level.png. The paper's band (op 11-14) is shaded as in s04.
One visual element for the PowerPoint slide: no title, subtitle or footnote; axis labels, legend and in-figure
annotations only. 12.5 x 5.8 in, so 14 pt stays 14 pt at slide width.

pass@128 is the slide version (Acar, 2026-11-30); pass@1 is kept in s15_points.csv but not drawn.

    $EDGE_PY eval/deck_s15_success_by_level.py   ->  results/deck/s15_success_by_level.{png,pdf}  (pass@128),
                                                     results/deck/s15_points.csv (pass@1 and pass@128)
"""
import pandas as pd
from matplotlib.lines import Line2D

import deck_style as ds

ARMS = ["fixed_band", "tau5", "tau3", "tau1", "window", "control", "uniform"]
NAME = {"fixed_band": "fixed band (paper)", "tau5": "τ = 0.5", "tau3": "τ = 0.3", "tau1": "τ = 0.1", "window": "window",
        "control": "range control (op 11–19)", "uniform": "uniform 2–20"}
OPS = list(range(11, 21))
BAND = (11, 14)


def points() -> pd.DataFrame:
    rows = []
    for a in ARMS:
        trained = {int(k) for s in ds.sampler_steps("B", a) for k in s["chosen"]}
        d = ds.per_problem("B", a)
        d = d[(d["mode"] == "NF") & d.op.between(11, 20)]
        assert (d.n == 128).all()
        for op, g in d.groupby("op"):
            rows.append({"arm": a, "op": op, "n_problems": len(g), "trained": op in trained,
                         "pass1": 100 * (g.c_eval / g.n).mean(), "pass128": 100 * (g.c_eval > 0).mean()})
    return pd.DataFrame(rows)


def draw(t: pd.DataFrame, metric: str, name: str, ylabel: str) -> None:
    W, H = 12.5, 5.8
    fig, ax = ds.figure(w=W, h=H)
    ax.set_position([1.05 / W, 0.85 / H, 7.85 / W, 4.8 / H])
    ax.axvspan(BAND[0] - 0.5, BAND[1] + 0.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(sum(BAND) / 2, 109, "paper's band (op 11–14)", ha="center", va="top", fontsize=17, color=ds.INK)
    for a in ARMS[::-1]:                       # fixed band drawn last, on top
        s = t[t.arm == a].sort_values("op")
        c, lw = ds.COLOR[a], (3.6 if a == "fixed_band" else 2.4)
        ax.plot(s.op, s[metric], color=c, lw=lw, zorder=3 if a == "fixed_band" else 2, solid_capstyle="round")
        for _, r in s.iterrows():
            ax.plot(r.op, r[metric], marker="o", ms=10, mew=2.2, mec=c, mfc=ds.SURF if r.trained else c,
                    zorder=4 if a == "fixed_band" else 3)
    # problems behind each point: ~100 per medium level, 15-20 per hard level (hard points move in steps of 5-7 %)
    n = t.groupby("op").n_problems.first()
    for (a, b), x in [((11, 14), 12.5), ((15, 20), 15.1)]:
        lo, hi = n.loc[a:b].min(), n.loc[a:b].max()
        ax.text(x, 8, f"{lo}–{hi} problems\nper level", fontsize=14, color=ds.INK2, ha="center" if a == 11 else "left",
                va="center", linespacing=1.15)
    ax.set_xlim(10.5, 20.5)
    ax.set_ylim(-3, 110)
    ax.set_xticks(OPS)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("difficulty (op)   ·   medium test op 11–14, hard test op 15–20", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.grid(axis="y", color=ds.GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)

    handles = [Line2D([], [], color=ds.COLOR[a], lw=3.6 if a == "fixed_band" else 2.4, marker="o", ms=9, mew=2,
                      mec=ds.COLOR[a], mfc=ds.COLOR[a], label=NAME[a]) for a in ARMS]
    handles += [Line2D([], [], ls="none", label=" "),
                Line2D([], [], ls="none", marker="o", ms=10, mew=2.2, mec=ds.INK2, mfc=ds.SURF,
                       label="trained on this level"),
                Line2D([], [], ls="none", marker="o", ms=10, mew=2.2, mec=ds.INK2, mfc=ds.INK2,
                       label="never trained on it")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(9.15 / W, 5.7 / H), frameon=False, fontsize=15,
                     handlelength=1.8, labelspacing=0.55, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"{name}.{ext}", facecolor=ds.SURF)
    print(ds.OUT / f"{name}.png")


def main():
    t = points()
    t.round(2).to_csv(ds.OUT / "s15_points.csv", index=False)
    print(t.groupby("op").n_problems.first().to_dict())
    draw(t, "pass128", "s15_success_by_level", "pass@128, normal test problems (%)")


if __name__ == "__main__":
    main()
