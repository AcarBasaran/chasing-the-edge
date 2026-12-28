"""Report Figure 4 (reach against reliability, column B, seed 0) with the three Stage 1 bandit arms added.

Same size and style as the submitted report's figure (eval/report_s02_reach_vs_reliability.py on
scorer/fixed-canonical, 3.3 in wide, 7 pt text): one dot per arm, arm names on the figure, "hindsight" on the range
control. Single visual: no title, subtitle or footnote. The three bandit arms share the bandit colour and are told
apart by their labels.

Every point is recomputed here from the per-problem tables (the formula of eval/deck_style.py::metrics), and the
seven original arms are first checked against results/deck/s02_points.csv, the numbers the report printed.
  x = hard problems newly solved (base 0/128 with the fixed grader, > 0/128 after; 204 problems)
  y = medium pass@1 (op 11-14, 800 problems, fixed grader), in %

    $EDGE_PY eval/report_s02_reach_vs_reliability_bandits.py
      -> results/deck/s02_reach_vs_reliability_bandits_column.{png,pdf}   (report, 3.3 x 2.15 in)
         results/deck/s02_reach_vs_reliability_bandits_slide.{png,pdf}    (deck, the same figure scaled x2.94 to
                                                                          9.7 x 6.3 in, 20.6 pt text)
         results/deck/s02_points_bandits.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FS = 7.0
RUNS = {"fixed_band": "fixed_band_fixedreward_s0", "tau5": "threshold_tau5_s0_fixedreward",
        "tau3": "threshold_tau3_s0_fixedreward", "uniform": "uniform_s0_fixedreward",
        "control": "uniform_11_19_fixedreward_s0", "tau1": "threshold_tau1_fixedreward_s0",
        "window": "window_next_fixedreward_s0", "bandit_old": "bandit_fixedreward_s0",
        "bandit_exp3": "bandit_exp3_fixedreward_s0", "bandit_cap": "bandit_exp3_cap_fixedreward_s0"}
# arm: label, offset in points, ha, va, bold. Offsets differ from the submitted figure where a bandit dot sits
# close: the band's name moves above its dot (the old bandit is 7 to its right) and the control's to its left
# (the uncapped bandit sits just above-right of it).
PLACE = {"fixed_band": ("paper's fixed band", (-4, 5), "left", "bottom", True),
         "tau5": ("τ = 0.5", (0, -5), "center", "top", False),
         "tau3": ("τ = 0.3", (-5, 0), "right", "center", False),
         "uniform": ("uniform 2–20", (0, -5), "center", "top", False),
         "control": ("range control\n(hindsight)", (-5, -1), "right", "center", True),
         "tau1": ("τ = 0.1", (-5, 0), "right", "center", True),
         "window": ("window", (0, -5), "center", "top", False),
         "bandit_old": ("old bandit", (0, -5), "center", "top", False),
         "bandit_exp3": ("uncapped bandit", (0, 5), "center", "bottom", False),
         "bandit_cap": ("capped bandit", (0, -5), "center", "top", True)}


def per_problem(run: str) -> pd.DataFrame:
    f = REPO / "results/per_problem_fixed" / f"{run}.csv"
    if not f.exists():
        f = REPO / "results/stage1" / run / f"{run}.csv"
    base = pd.read_csv(REPO / "results/per_problem_fixed/base.csv")
    base = base[base.split.str.startswith("test_")][["split", "uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    d = pd.read_csv(f)
    return d[d.split.str.startswith("test_")].merge(base, on=["split", "uid"], how="left", validate="1:1")


def points() -> pd.DataFrame:
    rows = []
    for arm, run in RUNS.items():
        d = per_problem(run)
        h, m = d[d.split == "test_hard"], d[d.split == "test_medium"]
        assert len(h) == 204 and len(m) == 800 and (h.n == 128).all() and (m.n == 128).all(), run
        rows.append({"arm": arm, "run": run, "newly": int(((h.c_base == 0) & (h.c_eval > 0)).sum()),
                     "med_p1": (m.c_eval / m.n).mean()})
    t = pd.DataFrame(rows).set_index("arm")
    pub = pd.read_csv(ds.OUT / "s02_points.csv").set_index("arm")
    for arm in pub.index:   # the report's printed numbers must come out unchanged
        assert t.loc[arm, "newly"] == pub.loc[arm, "newly"], arm
        assert abs(t.loc[arm, "med_p1"] - pub.loc[arm, "med_p1"]) < 1e-9, arm
    t["med_vs_band_pts"] = 100 * (t.med_p1 - t.loc["fixed_band", "med_p1"])
    return t


def draw(t: pd.DataFrame, k: float, out_name: str, dpi: int) -> Path:
    """The report figure at scale k (k = 1: one report column). Every size scales with k, so the layout is
    identical at any k."""
    color = {**ds.COLOR, "bandit_old": ds.COLOR["bandit"], "bandit_exp3": ds.COLOR["bandit"],
             "bandit_cap": ds.COLOR["bandit"]}
    fs = FS * k
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6 * k, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": fs, "ytick.labelsize": fs, "axes.labelcolor": ds.INK,
                         "axes.labelsize": fs})
    W, H = 3.3 * k, 2.15 * k
    fig, ax = plt.subplots(figsize=(W, H), dpi=dpi, facecolor=ds.SURF)
    ax.set_position([0.42 / 3.3, 0.36 / 2.15, 2.8 / 3.3, 1.72 / 2.15])
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3 * k)

    for arm, (name, off, ha, va, bold) in PLACE.items():
        x, y = t.loc[arm, "newly"], 100 * t.loc[arm, "med_p1"]
        c = color[arm]
        if arm == "fixed_band":
            ax.scatter(x, y, s=34 * k * k, marker="s", facecolor=ds.SURF, edgecolor=c, linewidth=1.4 * k, zorder=4)
            ax.scatter(x, y, s=7 * k * k, marker="s", color=c, zorder=5)
        else:
            ax.scatter(x, y, s=26 * k * k, color=c, edgecolor=ds.SURF, linewidth=0.7 * k, zorder=4)
        ax.annotate(name, (x, y), xytext=(off[0] * k, off[1] * k), textcoords="offset points", ha=ha, va=va,
                    fontsize=fs, color=ds.INK,
                    fontweight="bold" if bold else "normal", linespacing=1.05, zorder=6)
    ax.set_xlim(52, 130)
    ax.set_ylim(63.6, 76.0)
    ax.set_xticks([60, 80, 100, 120])
    ax.set_yticks([64, 68, 72, 76])
    ax.set_xlabel("reach: hard problems newly solved", labelpad=2 * k)
    ax.set_ylabel("reliability: medium pass@1 (%)", labelpad=3 * k)
    ax.grid(color=ds.GRID, lw=0.6 * k, zorder=0)
    ax.set_axisbelow(True)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"{out_name}.{ext}", facecolor=ds.SURF)
    plt.close(fig)
    return ds.OUT / f"{out_name}.png"


def main():
    t = points()
    t.round(6).to_csv(ds.OUT / "s02_points_bandits.csv")
    print(t.assign(med_p1=(100 * t.med_p1).round(4), med_vs_band_pts=t.med_vs_band_pts.round(2)).to_string())
    print(draw(t, 1.0, "s02_reach_vs_reliability_bandits_column", 300))
    print(draw(t, 9.7 / 3.3, "s02_reach_vs_reliability_bandits_slide", 200))


if __name__ == "__main__":
    main()
