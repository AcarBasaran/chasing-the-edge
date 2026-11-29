"""Slide 8: what we built. The sampler is the one component we replace; verl's GRPO step is untouched.
Columns A and B (the same loop; the columns differ only in the grader inside the reward).

Facts drawn (checked against the code and configs, 2026-11-29):
  * samplers/verl_adapter.py: plugs into verl's data.sampler hook (AbstractCurriculumSampler), no patching; every
    arm, the paper's fixed band included, draws through it (configs/rl_base.yaml).
  * The "probe" of the threshold, window and uniform arms is the batch just trained: update() gets the training
    reward of every answer, grouped by level (probe_every: 0). Only the bandit (column A, backup slide) adds a
    scheduled probe: 4 problems per level every 25 steps, inside the same 1,024-problem batch.
  * p_hat pooled until >= 64 answers (min_samples); every move needs 2 measurements in a row (patience).
  * Threshold (samplers/core.py): whole batch at one level; up if p > tau + 0.1, down if p < max(tau - 0.1, tau/2).
    Window ("next"): k-1, k, k+1 at 25/50/25 %; up if p at k+1 >= 0.05, down if p at k < 0.05.
  * rl_base.yaml: 1,024 problems x 6 answers (rollout.n) per step, T = 1.0, vLLM; GRPO advantage; actor update.

    $EDGE_PY eval/deck_s08_what_we_built.py   ->  results/deck/s08_what_we_built.{png,pdf}
"""
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path

import deck_style as ds

W, H = 13.33, 7.5
HILITE = "#fff4c2"           # highlighter behind the one changed component
GREY_BG, GREY_BOX = "#f3f4f6", "#eaecef"
PHAT = r"$\hat{p}$"


def main():
    fig = ds.figure()[0]
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    r = fig.canvas.get_renderer()

    def width(s, size, bold=False):
        fp = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
        return r.get_text_width_height_descent(s, fp, ismath=False)[0] / fig.dpi

    def box(x, y, w, h, fc, ec, lw, ls="-", z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", fc=fc, ec=ec, lw=lw,
                                    ls=ls, zorder=z))

    def arrow(pts, color, lw=2.0, z=4):
        path = Path(pts, [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=20, color=color, lw=lw,
                                     joinstyle="miter", zorder=z))

    ax.text(0.35, 7.25, "We change one thing: the batch sampler · columns A and B", fontsize=24, fontweight="bold",
            color=ds.INK, va="top")
    ax.text(0.35, 6.76, "Grey is verl's GRPO step, untouched. Within a column, two arms differ only in the level "
                        "choice ③.", fontsize=16, color=ds.INK2, va="top")

    B0, T0 = 0.95, 6.35
    # ---- left: the sampler ------------------------------------------------------------------------------------
    L0, L1 = 0.35, 7.3
    box(L0, B0, L1 - L0, T0 - B0, HILITE, ds.INK, 2.8, z=0)
    ax.text(L0 + 0.25, T0 - 0.17, "Ours: the only thing we changed", fontsize=19, fontweight="bold", color=ds.INK,
            va="top")
    ax.text(L0 + 0.25, T0 - 0.56, "Plugs into verl's sampler hook; the fixed band uses it too.", fontsize=14,
            color=ds.INK2, va="top")
    bx0, bx1 = L0 + 0.25, L1 - 0.25
    bw = bx1 - bx0
    tx = bx0 + 0.2

    def stage(y_top, h, name, body=None, right=None, inline=None):
        box(bx0, y_top - h, bw, h, ds.SURF, ds.INK, 1.6, z=1)
        ax.text(tx, y_top - 0.13, name, fontsize=17, fontweight="bold", color=ds.INK, va="top", zorder=3)
        if right:
            ax.text(bx1 - 0.2, y_top - 0.16, right, fontsize=14, color=ds.INK2, va="top", ha="right", zorder=3)
        if inline:
            ax.text(tx + width(name, 17, True) + 0.22, y_top - 0.15, inline, fontsize=15, color=ds.INK, va="top",
                    zorder=3)
        if body:
            ax.text(tx, y_top - 0.49, body, fontsize=15, color=ds.INK, va="top", zorder=3)
        return y_top - h

    gap = 0.22
    y1 = T0 - 0.95
    b1 = stage(y1, 0.74, "① Probe", "the batch just trained: its 6,144 rewards, by level", right="no extra rollouts")
    y2 = b1 - gap
    b2 = stage(y2, 0.74, f"② Success rate per level, {PHAT}" + r"$_L$",
               "share of answers at level L with reward 1 (≥ 64 pooled)")
    y3 = b2 - gap
    b3 = stage(y3, 1.58, "③ Level choice")
    ax.text(tx + width("③ Level choice", 17, True) + 0.22, y3 - 0.16, "the only part that differs between arms",
            fontsize=14, color=ds.INK2, va="top", zorder=3)
    rules = [(["fixed_band"], "fixed band (paper): op 11–14, never moves"),
             (["tau1", "tau3", "tau5"], f"τ = 0.1, 0.3, 0.5: one level; up if {PHAT} > τ + 0.1"),
             (["window"], f"window: k−1, k, k+1 at 25/50/25%; up if {PHAT}" + r"$_{k+1}$" + " ≥ 0.05"),
             (["uniform", "control"], "uniform: op 2–20, or τ = 0.1's range (hindsight)")]
    ry = y3 - 0.6
    for arms, text in rules:
        for i, a in enumerate(arms):
            ax.scatter(tx + 0.1 + 0.18 * i, ry, s=100, color=ds.COLOR[a], edgecolor=ds.SURF, lw=1.0, zorder=4)
        ax.text(tx + 0.6, ry, text, fontsize=15, color=ds.INK, va="center", zorder=3)
        ry -= 0.27
    y4 = b3 - gap
    b4 = stage(y4, 0.5, "④ Batch", inline="1,024 problems from the chosen level(s)")
    xc = bx0 + bw / 2
    for ya, yb in [(b1, y2), (b2, y3), (b3, y4)]:
        arrow([(xc, ya), (xc, yb)], ds.INK, lw=2.0)

    # ---- right: verl, unchanged ---------------------------------------------------------------------------------
    R0, R1 = 8.3, 13.0
    box(R0, B0, R1 - R0, T0 - B0, GREY_BG, ds.MUTED, 1.4, ls=(0, (5, 3)), z=0)
    ax.text(R0 + 0.25, T0 - 0.17, "verl's GRPO step: unchanged", fontsize=19, fontweight="bold", color=ds.INK2,
            va="top")
    ax.text(R0 + 0.25, T0 - 0.56, "identical in every arm", fontsize=14, color=ds.INK2, va="top")
    vx0, vx1 = R0 + 0.25, R1 - 0.62
    vw = vx1 - vx0

    def vstage(y_bot, h, name, body):
        box(vx0, y_bot, vw, h, GREY_BOX, ds.MUTED, 1.2, z=1)
        ax.text(vx0 + 0.2, y_bot + h - 0.13, name, fontsize=17, fontweight="bold", color=ds.INK2, va="top", zorder=3)
        ax.text(vx0 + 0.2, y_bot + h - 0.46, body, fontsize=14, color=ds.INK2, va="top", zorder=3, linespacing=1.3)
        return y_bot + h

    vgap = 0.2
    g_bot = b4 - 0.08
    g_top = vstage(g_bot, 0.76, "Generate", "6 answers per problem (vLLM)")
    r_bot = g_top + vgap
    r_top = vstage(r_bot, 1.27, "Reward: 1 or 0", "1 only if every step and the\nanswer are right. Grader: the\n"
                   "paper's (A) or the fixed one (B)")
    a_top = vstage(r_top + vgap, 1.01, "Group advantage", "A = (r − mean r) / std r;\nall 6 equal → no gradient")
    u_bot = a_top + vgap
    u_top = vstage(u_bot, 0.76, "Policy update", "actor step; new weights")
    xv = vx0 + vw / 2
    for ya, yb in [(g_top, r_bot), (r_top, r_top + vgap), (a_top, u_bot)]:
        arrow([(xv, ya), (xv, yb)], ds.MUTED, lw=1.8)
    # new weights: from the update back down to generation, along the right edge
    xr = vx1 + 0.24
    arrow([(vx1, (u_bot + u_top) / 2), (xr, (u_bot + u_top) / 2), (xr, (g_bot + g_top) / 2), (vx1, (g_bot + g_top) / 2)],
          ds.MUTED, lw=1.8)
    ax.text(xr + 0.2, (u_top + g_bot) / 2, "new weights", rotation=90, fontsize=14, color=ds.INK2, ha="center",
            va="center")

    # ---- the two connections between them ----------------------------------------------------------------------
    y_batch = (y4 + b4) / 2
    arrow([(bx1, y_batch), (vx0, y_batch)], ds.INK, lw=2.6)
    ax.text((L1 + vx0) / 2, y_batch + 0.1, "next\nbatch", fontsize=14, color=ds.INK, ha="center", va="bottom",
            linespacing=1.1)
    y_rew, y_probe = (r_bot + r_top) / 2, (y1 + b1) / 2
    xm = (L1 + R0) / 2 + 0.05
    arrow([(vx0, y_rew), (xm, y_rew), (xm, y_probe), (bx1, y_probe)], ds.INK, lw=2.6)
    ax.text(xm + 0.22, (y_rew + y_probe) / 2, "rewards, by level", rotation=90, fontsize=14, color=ds.INK,
            ha="center", va="center")

    ds.footer(fig, "Same in every arm: model, problem pool, reward, and 100 steps × 1,024 problems × 6 answers."
                   "\nMoves need two measurements in a row; τ arms go down "
                   "if p̂ < max(τ − 0.1, τ/2), the window if p̂ at k < 0.05.\nThe bandit (column A, backup) also probes "
                   "every level, 4 problems each, every 25 steps, inside the same 1,024.")
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s08_what_we_built.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s08_what_we_built.png")


if __name__ == "__main__":
    main()
