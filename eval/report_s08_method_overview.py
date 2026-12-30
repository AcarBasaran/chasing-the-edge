"""Final report, method figure (replaces the progress report's s08_what_we_built, which predates the bandits and drew
the two graders as columns A/B). One column of the course template (3.3 in wide, 6-7 pt text at print size).

Top: the training loop. The sampler is the one component we replace; generation, reward and the GRPO update are
verl's, unchanged, and identical in every arm (the paper's fixed band also draws through our sampler hook).
Bottom: the five sampler families we compare, one row each: a strip over op 2-20 shows how the family splits a batch
over levels, and one line gives its rule. The strips are schematic (one representative moment), except the capped
bandit's, which is its measured second-half allocation (seed 0, steps 50-99; docs/bandit_v2.md section 11.1:
op 11-14 4.9%, op 15-16 6.8%, op 17 37.6%, op 18 25.4%, op 19 13.5%, op 20 11.8%). The cap is marked where it acts:
levels whose pooled success has passed 0.3 earn no reward and keep only the 1% floor.

Facts drawn, checked against the code and configs on 2026-12-30:
  * configs/rl_base.yaml: 1,024 problems x 6 answers per step, vLLM generation, GRPO advantage, actor update.
  * samplers/core.py Threshold: up if p > tau + 0.1, down if p < max(tau - 0.1, tau / 2); two measurements in a row,
    >= 64 answers pooled. Window: 25/50/25% on k-1, k, k+1, up once p at k+1 >= 0.05.
  * samplers/core.py Exp3Bandit: arms op 11-20, pi = 0.9 softmax(w) + 0.1 / 10 (1% floor per level), raw reward
    |slope| of the level's batch success over 5 steps, capped: 0 once the pooled success >= 0.3; Hedge with fixed
    share. The old bandit (epsilon-greedy over op 2-20) is described in the text, not drawn.
Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/report_s08_method_overview.py   ->  results/deck/s08_method_overview_column.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

OUT = ds.OUT
W, H = 3.3, 3.62
INK, INK2, MUTED = "#1f2328", "#57606a", "#8c959f"
HILITE, GREY_BG, GREY_EC = "#fff4c2", "#f3f4f6", "#b8bec6"
PH = r"$\hat p$"

CAP_SECOND_HALF = {11: 1.225, 12: 1.225, 13: 1.225, 14: 1.225, 15: 3.4, 16: 3.4, 17: 37.6, 18: 25.4, 19: 13.5,
                   20: 11.8}   # percent of prompts, steps 50-99, seed 0 (docs/bandit_v2.md 11.1; op 11-14 and 15-16
#                                split evenly within their published group totals 4.9% and 6.8%)

FAMILIES = [
    # name, colour key, {level: share}, rule (mathtext allowed)
    ("fixed band (paper)", "fixed_band", {l: 25 for l in range(11, 15)}, "op 11–14 for the whole run"),
    ("uniform", "uniform", {l: 100 / 19 for l in range(2, 21)},
     "op 2–20 throughout; range control: op 11–19, chosen in hindsight"),
    ("threshold $\\tau$", "tau1", {16: 100},
     "whole batch on one level; up if " + PH + r"$>\tau{+}0.1$, down if " + PH + r"$<\max(\tau{-}0.1,\tau/2)$"),
    ("look-ahead window", "window", {15: 25, 16: 50, 17: 25},
     "25/50/25% on $k{-}1,k,k{+}1$; up once " + PH + r"$_{k+1}\geq0.05$"),
    ("capped bandit", "bandit", CAP_SECOND_HALF,
     "Hedge over op 11–20, 1% floor each; reward |slope of " + PH + "|; cap: 0 once " + PH + r"$\geq0.3$"),
]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=0.8, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=lw,
                                    ls=ls, zorder=1))

    def arrow(pts, color=INK, lw=0.9):
        path = MPath(pts, [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                     joinstyle="miter", zorder=4))

    # ---------------------------------------------------------------- top: the loop
    top = H - 0.04
    # sampler (ours)
    sx0, sx1, sy0, sy1 = 0.04, 1.26, 2.30, top
    box(sx0, sy0, sx1 - sx0, sy1 - sy0, HILITE, INK, lw=1.1)
    ax.text(sx0 + 0.07, sy1 - 0.07, "Sampler (ours)", fontsize=7, fontweight="bold", color=INK, va="top")
    lines = ["the only part we change", "", "reads " + PH + "$_L$, the success", "rate per level in the",
             "batch just trained", "", "sets $q_t$, the share of", "the next batch at", "each level"]
    for i, t in enumerate(lines):
        ax.text(sx0 + 0.07, sy1 - 0.25 - i * 0.1, t, fontsize=5.6, color=INK2 if i == 0 else INK, va="top",
                style="italic" if i == 0 else "normal")
    # verl's step (unchanged)
    vx0, vx1 = 1.66, W - 0.04
    box(vx0 - 0.05, sy0, vx1 - vx0 + 0.05, sy1 - sy0, GREY_BG, GREY_EC, lw=0.8, ls=(0, (3, 2)))
    ax.text(vx0 + 0.01, sy1 - 0.06, "verl's GRPO step, unchanged", fontsize=6.0, fontweight="bold", color=INK2,
            va="top")
    steps = [("generate", "1,024 problems × 6 answers"),
             ("reward", "1 only if every step and\nthe answer are right"),
             ("update", "groups whose 6 rewards\nagree give no gradient")]
    hs = [0.24, 0.32, 0.32]
    ys = [3.17, 2.78, 2.38]
    for (head, body), y, h in zip(steps, ys, hs):
        box(vx0 + 0.02, y, vx1 - vx0 - 0.07, h, "#ffffff", GREY_EC, lw=0.7)
        ax.text(vx0 + 0.07, y + h - 0.03, head, fontsize=5.7, fontweight="bold", color=INK, va="top")
        ax.text(vx0 + 0.07, y + h - 0.125, body, fontsize=5.3, color=INK, va="top", linespacing=1.1)
    # arrows: sampler -> generate (batch), down the chain, reward -> sampler (rewards by level)
    arrow([(sx1, 3.29), (vx0 + 0.02, 3.29)])
    ax.text((sx1 + vx0) / 2 + 0.01, 3.32, "batch", fontsize=5.0, color=INK, ha="center", va="bottom")
    xa = vx0 + 1.20
    arrow([(xa, ys[0]), (xa, ys[1] + hs[1])], color=MUTED, lw=0.7)
    arrow([(xa, ys[1]), (xa, ys[2] + hs[2])], color=MUTED, lw=0.7)
    arrow([(vx0 + 0.02, 2.94), (sx1, 2.94)])
    ax.text((sx1 + vx0) / 2 + 0.01, 2.91, "rewards\nby level", fontsize=5.0, color=INK, ha="center", va="top",
            linespacing=1.0)

    # ---------------------------------------------------------------- bottom: the five families
    ax.text(0.04, 2.17, "Samplers compared: share of a batch at each level", fontsize=6.3, fontweight="bold",
            color=INK, va="top")
    cx0, cw = 1.12, 0.113          # strip: op 2..20, one cell per level
    levels = list(range(2, 21))

    def cell_x(l):
        return cx0 + (l - 2) * cw

    # level axis
    ya = 1.93
    for l in (2, 5, 10, 11, 14, 15, 20):
        ax.text(cell_x(l) + cw / 2, ya, str(l), fontsize=5.0, color=INK2, ha="center", va="bottom")
    ax.text(cx0 - 0.06, ya, "op", fontsize=5.0, color=INK2, ha="right", va="bottom")
    # the paper's band, faint, across all rows
    row_h, y0 = 0.365, 1.90
    ax.add_patch(Rectangle((cell_x(11), y0 - 5 * row_h + 0.02), 4 * cw, 5 * row_h - 0.04, fc="#2a78d6", alpha=0.07,
                           lw=0, zorder=0))
    for i, (name, key, share, rule) in enumerate(FAMILIES):
        yt = y0 - i * row_h
        col = ds.COLOR[key]
        ax.text(0.04, yt - 0.03, name, fontsize=6.0, fontweight="bold", color=col, va="top")
        smax = 100.0 if key != "uniform" else 100.0
        for l in levels:
            v = share.get(l, 0.0)
            x = cell_x(l)
            ax.add_patch(Rectangle((x + 0.006, yt - 0.165), cw - 0.012, 0.13, fc="#ffffff", ec=GREY_EC, lw=0.4,
                                   zorder=2))
            if v > 0:
                a = min(1.0, 0.12 + 0.88 * (v / 50.0) ** 0.6)     # perceptual ramp; 50% and up = full colour
                ax.add_patch(Rectangle((x + 0.006, yt - 0.165), cw - 0.012, 0.13, fc=col, alpha=a, lw=0, zorder=3))
        ax.text(0.04, yt - 0.205, rule, fontsize=5.3, color=INK, va="top")
        if key == "bandit":   # where the cap acts
            xa, xb = cell_x(11) + 0.01, cell_x(15) - 0.01
            yb = yt - 0.012
            ax.plot([xa, xa, xb, xb], [yb - 0.012, yb, yb, yb - 0.012], color=col, lw=0.7, zorder=4)
            ax.text((xa + xb) / 2 - 0.62, yb + 0.004, "past the cap: floor only", fontsize=5.0, color=col,
                    ha="center", va="bottom", style="italic")
        if key == "tau1":
            ax.annotate("", xy=(cell_x(18) + cw / 2, yt - 0.10), xytext=(cell_x(16) + cw * 1.05, yt - 0.10),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=6), zorder=4)
        if key == "window":
            ax.annotate("", xy=(cell_x(19) + cw / 2, yt - 0.10), xytext=(cell_x(17) + cw * 1.05, yt - 0.10),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=6), zorder=4)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"s08_method_overview_column.{ext}", dpi=300)
    print("wrote", OUT / "s08_method_overview_column.png")


if __name__ == "__main__":
    main()
