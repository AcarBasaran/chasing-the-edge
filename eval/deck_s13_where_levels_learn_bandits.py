"""Mid-demo slide 13 ("where a level learns fastest", column B) redrawn with the capped bandit's own curves and its
cap at p = 0.3.

x = a level's current batch success p (training reward, T = 1, 5-step mean); y = its rise in p per 10 steps (change
over +-5 steps). Method = eval/scurve.py (`curves`, `rates`), unchanged.
  * Fixed band, op 13 and op 14 (seed 0): results/s13_fixed_band_B_curves.csv, read back from the committed figure's
    vector paths by eval/s13_recover.py (the logs were lost with scratch; the recovered peaks equal the values
    recorded from the logs in docs/progress_report.md section 6.6).
  * Capped bandit, op 13 and op 14 (seed 0): its sampler log in results/stage1/, through scurve.curves/rates.
    Unlike the fixed band (256 prompts per level every step), the bandit's prompts per level change every step
    (from 12 to 842 in the seed-0 log), and the cap itself withdraws reward above 0.3 (op 13's prompts peak at step 9
    and fall after it), so its curves are not an independent measurement of where a level learns fastest. Drawn
    dashed, for comparison, up to the step where the level first stops rising (rise <= 0: op 13 step 18, op 14 step
    28); past that the bandit trains it with 12-54 prompts a step and the estimate is sampling noise.
The tau bands are shaded as in the original. Single visual: no title, subtitle or footnote.

Also writes results/deck/s13_points_bandits.csv: fastest rise and p there for op 13-15 in every surviving log
(capped bandit seeds 0-2, uncapped bandit seed 0, old bandit seed 0) plus the fixed band, the rise at the first
step with p >= 0.3 as a share of the fastest, and the p range where the rise is >= 90% of the fastest.

    $EDGE_PY eval/deck_s13_where_levels_learn_bandits.py
      -> results/deck/s13_where_levels_learn_bandits.{png,pdf}, results/deck/s13_points_bandits.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
from scurve import curves, rates  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CAP = 0.3
LOGS = {"capped bandit s0": "results/stage1/bandit_exp3_cap_fixedreward_s0",
        "capped bandit s1": "results/seeds_B/bandit_exp3_cap_fixedreward_s1",
        "capped bandit s2": "results/seeds_B/bandit_exp3_cap_fixedreward_s2",
        "uncapped bandit s0": "results/stage1/bandit_exp3_fixedreward_s0",
        "old bandit s0": "results/stage1/bandit_fixedreward_s0"}
FB_COLOR = {13: ds.COLOR["fixed_band"], 14: "#104281"}       # the original's blue ramp
CB_COLOR = {13: ds.COLOR["bandit"], 14: "#3b2f8f"}           # bandit colour, darker = harder


def fixed_band() -> dict[int, list[tuple[int, float, float]]]:
    t = pd.read_csv(REPO / "results/s13_fixed_band_B_curves.csv")
    t = t[t.step >= 0]
    return {L: [(int(r.step), r.p, r.rate_per_10_steps) for r in g.itertuples()] for L, g in t.groupby("level")}


def summary(arm: str, L: int, rs: list[tuple[int, float, float]], first_measurable: int, steps: int) -> dict:
    s, p, r = max(rs, key=lambda x: x[2])
    cross = next(((s_, r_) for s_, p_, r_ in rs if p_ >= CAP), (None, np.nan))
    fast = [p_ for _, p_, r_ in rs if r_ >= 0.9 * r]
    return {"arm": arm, "level": L, "steps_measured": steps, "fastest_rise": round(r, 3), "step": s, "p_at_fastest": round(p, 3),
            "fastest_at_first_measurable_step": s == first_measurable,
            "rise_at_first_p_ge_0.3_pct_of_fastest": round(100 * cross[1] / r, 1), "step_first_p_ge_0.3": cross[0],
            "p_range_rise_ge_90pct": f"{min(fast):.3f}-{max(fast):.3f}"}


def main():
    fb = fixed_band()
    rows = [summary("fixed band s0", L, rs, 5, 100) for L, rs in fb.items()]
    cb = {}
    for arm, d in LOGS.items():
        cs = curves(REPO / d)
        for L in (13, 14, 15):
            if L not in cs:
                rows.append({"arm": arm, "level": L, "steps_measured": 0})
                continue
            rs = rates(cs[L])
            rows.append(summary(arm, L, rs, rs[0][0] if rs else None, len(cs[L])))
            if arm == "capped bandit s0":
                cb[L] = rs
    t = pd.DataFrame(rows)
    t.to_csv(ds.OUT / "s13_points_bandits.csv", index=False)
    print(t.to_string(index=False))

    W, H = 13.33, 7.5
    fig, ax = ds.figure(w=W, h=H)
    ax.set_position([1.25 / W, 1.05 / H, 11.85 / W, 6.25 / H])
    for lo, hi, arm in ((0.05, 0.2, "tau1"), (0.2, 0.4, "tau3")):
        ax.axvspan(lo, hi, color=ds.COLOR[arm], alpha=0.13, lw=0, zorder=0)
        ax.text((lo + hi) / 2, -0.075, f"{ds.LABEL[arm]} band\n[{lo:g}, {hi:g}]", ha="center", va="bottom",
                fontsize=16, color=ds.INK, linespacing=1.15)
    ax.axhline(0, color=ds.INK2, lw=1.0, zorder=1)
    ax.axvline(CAP, ymin=0.135, ymax=0.97, color=ds.INK, lw=1.6, ls=(0, (1.5, 2.5)), zorder=2)
    ax.text(CAP + 0.006, 0.545, "the cap: 0.3", ha="left", va="top", fontsize=17, color=ds.INK, fontweight="bold")

    for L in (13, 14):
        stop = next(i for i, (_, _, r) in enumerate(cb[L]) if r <= 0)
        cb[L] = cb[L][:stop + 1]
        print(f"capped bandit op {L}: drawn to step {cb[L][-1][0]} (first rise <= 0)")
        for rs, c, ls in ((fb[L], FB_COLOR[L], "-"), (cb[L], CB_COLOR[L], (0, (5, 2.5)))):
            ax.plot([p for _, p, _ in rs], [r for _, _, r in rs], color=c, lw=2.6, ls=ls, zorder=3,
                    solid_joinstyle="round", dash_joinstyle="round")
            s, p, r = max(rs, key=lambda x: x[2])
            ax.plot([p], [r], "o", ms=13, color=c, mec=ds.SURF, mew=2.5, zorder=5)

    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.085, 0.56)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticklabels(["0", "+0.1", "+0.2", "+0.3", "+0.4", "+0.5"])
    ax.grid(axis="y", color=ds.GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.set_xlabel("current success rate p", labelpad=8)
    ax.set_ylabel("rise in success per 10 steps", labelpad=8)

    pk = lambda rs: max(rs, key=lambda x: x[2])[1]  # noqa: E731
    handles = [Line2D([], [], color=FB_COLOR[13], lw=2.6, label=f"fixed band, op 13    {pk(fb[13]):.2f}"),
               Line2D([], [], color=FB_COLOR[14], lw=2.6, label=f"fixed band, op 14    {pk(fb[14]):.2f}"),
               Line2D([], [], color=CB_COLOR[13], lw=2.6, ls=(0, (5, 2.5)),
                      label=f"capped bandit, op 13    {pk(cb[13]):.2f}"),
               Line2D([], [], color=CB_COLOR[14], lw=2.6, ls=(0, (5, 2.5)),
                      label=f"capped bandit, op 14    {pk(cb[14]):.2f}"),
               Line2D([], [], ls="none", marker="o", ms=12, color=ds.INK2, mec=ds.SURF, mew=2,
                      label="fastest rise, at the p shown")]
    leg = ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=16,
                    handlelength=2.4, labelspacing=0.5, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    ds.assert_inside(fig)
    for ext in ("png", "pdf"):
        fig.savefig(ds.OUT / f"s13_where_levels_learn_bandits.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s13_where_levels_learn_bandits.png")


if __name__ == "__main__":
    main()
