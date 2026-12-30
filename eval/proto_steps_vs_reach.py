"""PROTOTYPE (not a report figure): training at op >= 15 against hard newly solved, column B, seed 0, with the three
Stage 1 bandit arms added. For docs/bandit_v2.md section 9 item 4 (the depth correlation weakens: +0.93 -> +0.84).

x = share of the run's prompts at op >= 15 (%), which equals "steps at op >= 15 of 100" for one-level arms and is the
only definition that works for mixed batches (the floor arms train every level at every step). The seven original
points are the deck's (results/deck/s11_points.csv, steps by batch share from the original logs); the bandits come
from their sampler logs through eval/mechanism_prompt_share.py::allocation. y = hard newly solved (fixed grader).
Checks before drawing: the seven reproduce the report's +0.93 (p 0.003) and highest-level +0.71; with the bandits
+0.84 (p 0.002) and +0.50 (p 0.14), the numbers in docs section 9 item 4.
Single visual, report-column size (3.3 x 2.15 in, 7 pt): no title, subtitle or footnote.

    $EDGE_PY eval/proto_steps_vs_reach.py  ->  docs/figures/prototypes/steps_vs_reach_bandits.{png,pdf}, _points.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
import mechanism_prompt_share as mp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs/figures/prototypes"
FS = 7.0
S11 = {"fixed_band": "fixed_band", "tau5": "tau5", "uniform": "uniform", "control": "control", "tau3": "tau3",
       "window": "window", "tau1": "tau1"}                     # s11 arm -> mechanism_prompt_share arm
MP_KEY = {"fixed_band": "band"}
NEWLY_BANDIT = {"bandit_old": 66, "bandit_exp3": 114, "bandit_cap": 121}   # docs 8.1, checked against s02_points_bandits
# label, offset (points), ha, va
PLACE = {"fixed_band": ("paper's fixed band", (4, 0), "left", "center"),
         "tau5": ("τ = 0.5", (4, -1), "left", "center"),
         "uniform": ("uniform 2–20", (4, -2), "left", "center"),
         "control": ("range control", (5, 0), "left", "center"),
         "tau3": ("τ = 0.3", (0, -5), "center", "top"),
         "window": ("window", (0, 5), "center", "bottom"),
         "tau1": ("τ = 0.1", (4, 0), "left", "center"),
         "bandit_old": ("old bandit", (4, 0), "left", "center"),
         "bandit_exp3": ("uncapped bandit", (-5, 0), "right", "center"),
         "bandit_cap": ("capped bandit", (-5, 0), "right", "center")}


def points() -> pd.DataFrame:
    s11 = pd.read_csv(ds.OUT / "s11_points.csv")
    s11 = s11[s11.col == "B"].set_index("arm")
    rows = []
    for arm in S11:
        a = mp.allocation(MP_KEY.get(arm, arm))
        top = max(L for L in mp.LEVELS if a[:, L - 2].sum() > 0)
        x_alloc = 100 * mp.share(a, 15, 20)
        assert abs(x_alloc - s11.loc[arm, "steps"]) < 1.0, (arm, x_alloc, s11.loc[arm, "steps"])  # logs vs schedule
        rows.append({"arm": arm, "x": s11.loc[arm, "steps"], "x_from_schedule": x_alloc, "top_level": top,
                     "newly": int(s11.loc[arm, "newly"])})
    pub = pd.read_csv(ds.OUT / "s02_points_bandits.csv").set_index("arm")
    for arm, newly in NEWLY_BANDIT.items():
        assert pub.loc[arm, "newly"] == newly, arm
        a = mp.allocation(arm)
        top = max(L for L in mp.LEVELS if a[:, L - 2].sum() > 0)
        rows.append({"arm": arm, "x": 100 * mp.share(a, 15, 20), "x_from_schedule": 100 * mp.share(a, 15, 20),
                     "top_level": top, "newly": newly})
    return pd.DataFrame(rows).set_index("arm")


def main():
    t = points()
    seven, ten = t.loc[list(S11)], t
    r7, p7 = spearmanr(seven.x, seven.newly)
    h7, hp7 = spearmanr(seven.top_level, seven.newly)
    r10, p10 = spearmanr(ten.x, ten.newly)
    h10, hp10 = spearmanr(ten.top_level, ten.newly)
    print(t.round(2).to_string())
    print(f"seven: share {r7:+.3f} (p {p7:.4f}), top level {h7:+.3f} (p {hp7:.3f})")
    print(f"ten:   share {r10:+.3f} (p {p10:.4f}), top level {h10:+.3f} (p {hp10:.3f})")
    assert (round(r7, 2), round(p7, 3)) == (0.93, 0.003) and round(h7, 2) == 0.71
    assert (round(r10, 2), round(p10, 3)) == (0.84, 0.002) and (round(h10, 2), round(hp10, 2)) == (0.50, 0.14)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK, "axes.labelsize": FS})
    W, H = 3.3, 2.15
    fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    ax.set_position([0.42 / W, 0.36 / H, 2.8 / W, 1.72 / H])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)
    color = {**ds.COLOR, "bandit_old": ds.COLOR["bandit"], "bandit_exp3": ds.COLOR["bandit"],
             "bandit_cap": ds.COLOR["bandit"]}
    for arm, (name, off, ha, va) in PLACE.items():
        x, y, c = t.loc[arm, "x"], t.loc[arm, "newly"], color[arm]
        if arm == "fixed_band":
            ax.scatter(x, y, s=34, marker="s", facecolor=ds.SURF, edgecolor=c, linewidth=1.4, zorder=4)
            ax.scatter(x, y, s=7, marker="s", color=c, zorder=5)
        else:
            ax.scatter(x, y, s=26, color=c, edgecolor=ds.SURF, linewidth=0.7, zorder=4)
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=FS, color=ds.INK,
                    fontweight="bold" if arm.startswith("bandit") else "normal", zorder=6)
    ax.text(102, 98, f"rank correlation {r10:+.2f}\nover ten arms ({r7:+.2f} over\nthe seven without bandits)",
            ha="right", va="top", fontsize=FS, color=ds.INK, linespacing=1.15)
    ax.set_xlim(-4, 104)
    ax.set_ylim(50, 130)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([60, 80, 100, 120])
    ax.set_xlabel("prompts at op 15 and above (% of the run)", labelpad=2)
    ax.set_ylabel("hard problems newly solved", labelpad=3)
    ax.grid(color=ds.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ds.assert_inside(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"steps_vs_reach_bandits.{ext}", facecolor=ds.SURF)
    t.round(3).to_csv(OUT / "steps_vs_reach_bandits_points.csv")
    print(OUT / "steps_vs_reach_bandits.png")


if __name__ == "__main__":
    main()
