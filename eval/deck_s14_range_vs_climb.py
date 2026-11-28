"""Slide 14: where tau=0.1's gain over the fixed band comes from (range vs climb), columns A and B, plus what the
climb costs in medium reliability.

Split of tau=0.1's hard newly-solved gain over the fixed band:
  harder problems at all = uniform 2-20 - fixed band; the right range = range control - uniform; the climb = tau=0.1 -
  range control. Column A: seed 0 and the 3-seed means; column B: seed 0 (one seed per arm).

    $EDGE_PY eval/deck_s14_range_vs_climb.py   ->  results/deck/s14_range_vs_climb.{png,pdf}, s14_split.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import binomtest

import deck_style as ds

SEEDS_A = {"fixed_band": [0, 1], "uniform": [0, 1, 2], "control": [0, 1, 2], "tau1": [0, 1, 2]}
RUN_A = {"fixed_band": "fixed_band", "uniform": "uniform", "control": "uniform_11_17", "tau1": "threshold_tau1"}


def newly_a(arm, seed):
    key = ("A", f"{arm}_s{seed}")
    ds.RUN[key] = f"{RUN_A[arm]}_s{seed}"
    return ds.metrics("A", key[1])["newly"]


def solved(col, arm):
    d = ds.per_problem(col, arm)
    h = d[d.split == "test_hard"]
    return set(h[(h.c_base == 0) & (h.c_eval > 0)].uid)


def main():
    rows = []
    for col, label in [("B", "column B\nseed 0"), ("A", "column A\nseed 0")]:
        n = {a: ds.metrics(col, a)["newly"] for a in ["fixed_band", "uniform", "control", "tau1"]}
        st, sc = solved(col, "tau1"), solved(col, "control")
        x, y = len(st - sc), len(sc - st)
        rows.append({"row": label, "band": n["fixed_band"], "harder": n["uniform"] - n["fixed_band"],
                     "range": n["control"] - n["uniform"], "climb": n["tau1"] - n["control"],
                     "test": f"τ = 0.1 vs control: {x} vs {y}, p = {binomtest(x, x + y).pvalue:.2f}"})
    m = {a: np.mean([newly_a(a, s) for s in SEEDS_A[a]]) for a in SEEDS_A}
    rows.append({"row": "column A\n3 seeds", "band": m["fixed_band"], "harder": m["uniform"] - m["fixed_band"],
                 "range": m["control"] - m["uniform"], "climb": m["tau1"] - m["control"],
                 "test": "τ = 0.1 vs control, pooled: 17 vs 5, p = 0.02"})
    t = pd.DataFrame(rows)
    t["gain"] = t.harder + t.range + t.climb

    # medium pass@1 against the same column's fixed band (points), per row
    def med(col, arm, seeds=None):
        if seeds is None:
            return ds.metrics(col, arm)["med_p1"]
        vals = []
        for sd in seeds:
            key = f"{arm}_s{sd}"
            ds.RUN[("A", key)] = f"{RUN_A[arm]}_s{sd}"
            vals.append(ds.metrics("A", key)["med_p1"])
        return float(np.mean(vals))
    cost = [{a: 100 * (med("B", a) - med("B", "fixed_band")) for a in ["control", "tau1"]},
            {a: 100 * (med("A", a) - med("A", "fixed_band")) for a in ["control", "tau1"]},
            {a: 100 * (med("A", a, SEEDS_A[a]) - med("A", "fixed_band", SEEDS_A["fixed_band"])) for a in ["control", "tau1"]}]

    fig, (ax, bx) = ds.figure(gridspec_kw={"width_ratios": [2.3, 1]}, ncols=2, sharey=True)
    seg = [("harder", "harder problems\nat all", ds.COLOR["uniform"]),
           ("range", "the right\nrange", ds.COLOR["control"]),
           ("climb", "the\nclimb", ds.COLOR["tau1"])]
    ys = np.arange(len(t))[::-1].astype(float)
    for i, (y, r) in enumerate(zip(ys, t.itertuples())):
        left = 0.0
        for key, name, colr in seg:
            w = getattr(r, key)
            ax.barh(y, w, left=left, height=0.52, color=colr, edgecolor=ds.SURF, linewidth=2, zorder=2)
            pct = 100 * w / r.gain
            if w >= 7:
                ax.text(left + w / 2, y, f"{pct:.0f}%", ha="center", va="center", fontsize=18, color="white",
                        fontweight="bold", zorder=3)
            else:
                ax.text(left + w + 0.8, y, f"{pct:.0f}%", ha="left", va="center", fontsize=18,
                        color=ds.INK, fontweight="bold", zorder=3)
            if i == 0:   # segment names above the top bar
                ax.text(left + (w / 2 if w >= 7 else 0), y + 0.34, name, ha="center" if w >= 7 else "left",
                        va="bottom", fontsize=16, color=ds.INK, linespacing=1.05)
            left += w
        ax.text(0, y - 0.4, f"gain {r.gain:+.0f}  ·  {r.test}", ha="left", va="center", fontsize=14, color=ds.INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(t.row, fontsize=18, color=ds.INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.7, len(t) - 0.05)
    ax.set_xlabel("hard problems newly solved above the fixed band", labelpad=8)
    ax.grid(axis="x", color=ds.GRID, lw=1.0, zorder=0)
    ax.spines["left"].set_visible(False)

    for i, (y, c) in enumerate(zip(ys, cost)):
        for a, dy, lab in [("control", 0.14, "range control"), ("tau1", -0.14, "τ = 0.1")]:
            v = c[a]
            bx.barh(y + dy, v, height=0.24, color=ds.COLOR[a], zorder=2)
            bx.text(v - 0.25, y + dy, f"{v:.1f}".replace("-", "−"), ha="right", va="center", fontsize=16,
                    color=ds.INK, fontweight="bold" if i == 0 else "normal")
            if i == 0:
                bx.text(0.3, y + dy, lab, ha="left", va="center", fontsize=15, color=ds.INK)
    bx.axvline(0, color=ds.INK2, lw=1.2)
    bx.set_xlim(-11.5, 4.6)
    bx.set_xticks([-8, -4, 0])
    bx.set_xticklabels(["−8", "−4", "0"])
    bx.set_xlabel("medium pass@1 vs band", labelpad=8)
    bx.grid(axis="x", color=ds.GRID, lw=1.0, zorder=0)
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0, labelleft=False)
    bx.text(-11.3, len(t) - 0.22, "what it costs", fontsize=17, color=ds.INK, ha="left", va="bottom",
            fontweight="bold")

    ds.title(ax, "Where τ = 0.1's gain comes from", "A and B",
             sub="The range control uses τ = 0.1's levels, picked after its run: a measurement, not a method")
    for txt in ax.texts:                      # the subtitle spans both panels; keep it out of the layout
        if txt.get_position() == (0, 1.02):
            txt.set_in_layout(False)
    ax._left_title.set_in_layout(False)
    ds.footer(fig, "Range control = uniform from step 0 over the levels τ = 0.1 visited (A: op 11–17, B: op 11–19), "
                   "chosen in hindsight.\n\"9 vs 7\" = problems only one of the two solves. Costs in points of medium "
                   "pass@1 against the same column's fixed band.")
    out = ds.save(fig, "s14_range_vs_climb", footer_room=0.075)
    t.assign(cost_control=[c["control"] for c in cost], cost_tau1=[c["tau1"] for c in cost]).to_csv(
        ds.OUT / "s14_split.csv", index=False)
    print(out)
    print(t.drop(columns="test").round(1).to_string(index=False), cost)


if __name__ == "__main__":
    main()
