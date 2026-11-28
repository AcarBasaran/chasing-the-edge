"""Slide 11: training steps spent on op >= 15 against hard newly solved. Column B solid, column A faded.

    $EDGE_PY eval/deck_s11_steps_vs_reach.py   ->  results/deck/s11_steps_vs_reach.{png,pdf}, s11_points.csv
"""
import pandas as pd
from scipy.stats import spearmanr

import deck_style as ds

ARMS_B = ["fixed_band", "tau5", "uniform", "control", "tau3", "window", "tau1"]
ARMS_A = ["fixed_band", "tau3", "tau5", "bandit", "uniform", "control", "window", "tau1"]
# column-B labels: where the text sits (data coords) so the 85-88-step cluster reads in order
LAB_B = {"fixed_band": (4, 59, "left"), "tau5": (15, 88, "right"), "uniform": (27, 106, "right"),
         "control": (51, 118, "right"), "tau3": (93, 104, "left"), "tau1": (93, 114, "left"),
         "window": (93, 124, "left")}
# column-A labels (faded): text, position
LAB_A = [("fixed band, τ = 0.3", (3, 49)), ("τ = 0.5 (0)", (4, 5)), ("bandit", (12, 41)),
         ("uniform 2–20", (34, 77)), ("range control", (46, 83)), ("τ = 0.1, window", (70, 86))]


def main():
    rows = []
    for col, arms in [("B", ARMS_B), ("A", ARMS_A)]:
        for a in arms:
            if ds.available(col, a):
                rows.append({"col": col, "arm": a, "steps": ds.steps_at_or_above(col, a),
                             "newly": ds.metrics(col, a)["newly"]})
    t = pd.DataFrame(rows)
    b, a = t[t.col == "B"].set_index("arm"), t[t.col == "A"].set_index("arm")
    rb, ra = spearmanr(b.steps, b.newly)[0], spearmanr(a.steps, a.newly)[0]

    fig, ax = ds.figure()
    for arm, r in a.iterrows():
        ax.scatter(r.steps, r.newly, s=150, color=ds.COLOR[arm], alpha=ds.A_ALPHA, edgecolor="none", zorder=3)
    for text, (x, y) in LAB_A:
        ax.text(x, y, text + " (A)" if not text.endswith(")") else text.replace(" (0)", " (A): 0"), fontsize=14,
                color=ds.MUTED, ha="left", va="center", zorder=5)
    for arm, r in b.iterrows():
        if arm == "fixed_band":
            ax.scatter(r.steps, r.newly, s=380, marker="s", facecolor=ds.SURF, edgecolor=ds.COLOR[arm], lw=3.2, zorder=4)
            ax.scatter(r.steps, r.newly, s=80, marker="s", color=ds.COLOR[arm], zorder=5)
        else:
            ax.scatter(r.steps, r.newly, s=260, color=ds.COLOR[arm], edgecolor=ds.SURF, lw=2, zorder=4)
        x, y, ha = LAB_B[arm]
        lab = {"fixed_band": "paper's fixed band"}.get(arm, ds.LABEL[arm])
        ax.annotate(f"{lab}  {r.newly}", (r.steps, r.newly), xytext=(x, y), textcoords="data", ha=ha, va="center",
                    fontsize=18, color=ds.INK, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=ds.MUTED, lw=1.0, shrinkA=4, shrinkB=9)
                    if abs(y - r.newly) > 4 or abs(x - r.steps) > 4 else None)

    # the two phases, column B
    b0, b31 = b.loc["fixed_band"], b.loc["uniform"]
    top = b.loc[["tau3", "window", "tau1"]]
    lo, hi = top.newly.min() - b31.newly, top.newly.max() - b31.newly
    for x0, x1, text in [(b0.steps, b31.steps, f"first {b31.steps:.0f} steps: {b31.newly - b0.newly:+d}"),
                         (b31.steps, top.steps.max(), f"next {top.steps.max() - b31.steps:.0f} steps: {lo:+d} to {hi:+d}")]:
        ax.annotate("", xy=(x1, 133), xytext=(x0, 133),
                    arrowprops=dict(arrowstyle="<->", color=ds.INK2, lw=1.6, shrinkA=1, shrinkB=1))
        ax.text((x0 + x1) / 2, 136, text, fontsize=17, color=ds.INK, ha="center", va="bottom")

    ax.set_xlim(-3, 118)
    ax.set_ylim(-4, 146)
    ax.set_xlabel("training steps spent on op 15 and above (of 100)", labelpad=10)
    ax.set_ylabel("hard problems newly solved (of 204)", labelpad=10)
    ax.grid(color=ds.GRID, lw=1.0, zorder=0)
    ds.title(ax, "Training time on hard levels predicts reach", "A and B",
             sub="Column B solid, column A faded. Rank correlation: "
                 f"B {rb:+.2f} over {len(b)} arms, A {ra:+.2f} over {len(a)}.")
    ds.footer(fig, "Seed 0. Steps count by the share of each batch on op ≥ 15. The highest level trained "
                   "predicts worse.")
    out = ds.save(fig, "s11_steps_vs_reach")
    t.to_csv(ds.OUT / "s11_points.csv", index=False)
    print(out, f"rho B {rb:.2f} A {ra:.2f}")


if __name__ == "__main__":
    main()
