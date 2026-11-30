"""Column-B version of the Nov 23 timeline table (results/timeline_table_slide.png, eval/plot_timeline_table.py):
hard problems newly solved at steps 25/50/75/100 for tau=0.1, the range control (uniform op 11-19) and the fixed band,
plus tau=0.1 - control with a paired sign test. Seed 0, fixed reward and fixed grader.

Same layout as the Nov 23 table; one visual element for the PowerPoint slide: no title, takeaway line or footnote
(the slide carries those). Highlighted: tau=0.1's first checkpoint above the fixed band's final score, and that final.

Inputs: step 25/50/75 per-problem files in results/per_problem_ckpt_fixed/ (graded in the d7ab4b5 pin: tau=0.1 on
2026-11-28, fixed band and control on 2026-11-30, hard set, T = 0.7, 128 samples), step 100 from deck_style.per_problem,
base model from the column-B base.csv. "What tau=0.1 was doing" comes from its sampler log.

    $EDGE_PY eval/deck_timeline_table_B.py   ->  results/deck/timeline_table_B.{png,pdf}, timeline_table_B.csv
"""
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.stats import binomtest

import deck_style as ds

CKPT = ds.REPO / "results/per_problem_ckpt_fixed"
STEPS = (25, 50, 75, 100)
ARMS = ("tau1", "control", "fixed_band")
RULE = "#d0d7de"


def newly(col_arm: str, step: int) -> set:
    base = pd.read_csv(ds.b_dir(ds.RUN[("B", "fixed_band")]) / "base.csv")
    base = base[base.split == "test_hard"][["uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    if step == 100:
        d = ds.per_problem("B", col_arm)
        d = d[d.split == "test_hard"]
    else:
        d = pd.read_csv(CKPT / f"{ds.RUN[('B', col_arm)]}_step{step}.csv")
        d = d[d.split == "test_hard"].merge(base, on="uid", validate="1:1")
    assert len(d) == 204 and (d.n == 128).all()
    return set(d[(d.c_base == 0) & (d.c_eval > 0)].uid)


def phases() -> dict:
    """tau=0.1's level at each checkpoint, and whether it had stopped moving."""
    lv = [int(next(iter(s["chosen"]))) for s in ds.sampler_steps("B", "tau1")]   # one level per step
    top_step = lv.index(max(lv)) + 1
    out, prev = {}, 0
    for s in STEPS:
        L = lv[s - 1]
        out[s] = (f"climbing, at op {L}" if s < top_step else
                  f"reached op {L} at step {top_step}" if prev < top_step else f"stalled at op {L}")
        prev = s
    return out, top_step


def main():
    sets = {(a, s): newly(a, s) for a in ARMS for s in STEPS}
    n = {k: len(v) for k, v in sets.items()}
    ph, top_step = phases()
    rows = []
    for s in STEPS:
        t, c = sets[("tau1", s)], sets[("control", s)]
        x, y = len(t - c), len(c - t)
        rows.append({"step": s, **{a: n[(a, s)] for a in ARMS}, "tau1_minus_control": n[("tau1", s)] - n[("control", s)],
                     "only_tau1": x, "only_control": y, "sign_p": binomtest(x, x + y).pvalue, "phase": ph[s]})
    t = pd.DataFrame(rows)
    t.to_csv(ds.OUT / "timeline_table_B.csv", index=False)
    print(t.to_string(index=False), "| tau=0.1 reaches its top level at step", top_step)
    fb_final = n[("fixed_band", 100)]
    first_above = next(s for s in STEPS if n[("tau1", s)] > fb_final)

    W, H = 13.3, 4.45
    fig, ax = ds.figure(w=W, h=H)
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    X_STEP, X_PHASE, X_TAU, X_CTRL, X_FB, X_GAP = 0.35, 2.35, 5.75, 7.45, 9.4, 11.45
    head_y, row_h = 3.85, 0.74
    ax.text(X_STEP, head_y, "step\n(budget)", fontsize=16, color=ds.INK2, ha="left", va="center", linespacing=1.1)
    ax.text(X_PHASE, head_y, "what τ = 0.1\nwas doing", fontsize=16, color=ds.INK2, ha="left", va="center",
            linespacing=1.1)
    for x, h, a in ((X_TAU, "τ = 0.1", "tau1"), (X_CTRL, "range control\n11–19", "control"),
                    (X_FB, "fixed band\n(paper)", "fixed_band")):
        ax.text(x, head_y + 0.05, h, fontsize=17, color=ds.INK, ha="center", va="center", weight="bold",
                linespacing=1.05)
        ax.plot([x - 0.6, x + 0.6], [head_y - 0.47] * 2, color=ds.COLOR[a], lw=5, solid_capstyle="round")
    ax.text(X_GAP + 0.45, head_y, "τ = 0.1 − control\n(paired)", fontsize=16, color=ds.INK2, ha="center", va="center",
            linespacing=1.1)
    ax.plot([0.3, 13.0], [head_y - 0.62] * 2, color=RULE, lw=1.2)
    ys = {}
    for i, r in t.iterrows():
        s = int(r.step)
        y = head_y - 0.62 - row_h * (i + 0.62)
        ys[s] = y
        ax.text(X_STEP, y, f"{s} ({s}%)", fontsize=17, color=ds.INK, ha="left", va="center")
        ax.text(X_PHASE, y, r.phase, fontsize=15, color=ds.INK2, ha="left", va="center", style="italic")
        for x, a in ((X_TAU, "tau1"), (X_CTRL, "control"), (X_FB, "fixed_band")):
            bold = (a == "tau1" and s == first_above) or (a == "fixed_band" and s == 100)
            ax.text(x, y, f"{int(r[a])}", fontsize=22, color=ds.INK, ha="center", va="center",
                    weight="bold" if bold else "normal")
        p = r.sign_p
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"
        ax.text(X_GAP - 0.1, y, f"{int(r.tau1_minus_control):+d}", fontsize=20, color=ds.INK, ha="right", va="center")
        ax.text(X_GAP + 0.1, y, ptxt, fontsize=15, color=ds.INK2, ha="left", va="center")
    for x, s, a in ((X_TAU, first_above, "tau1"), (X_FB, 100, "fixed_band")):
        ax.add_patch(FancyBboxPatch((x - 0.62, ys[s] - 0.3), 1.24, 0.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=ds.COLOR[a], alpha=0.16, ec="none", zorder=0))
    ax.plot([0.3, 13.0], [ys[100] - 0.45] * 2, color=RULE, lw=1.2)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"timeline_table_B.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "timeline_table_B.png")


if __name__ == "__main__":
    main()
