"""Backup slide: every arm, columns A and B side by side, hard set only (replaces results/method_comparison.png).

Hard problems newly solved per arm; column A faded on the left of each pair, column B solid on the right. Each bar
is split into normal problems (solid part, the only part that compares across columns) and equation problems
(lighter tint). Includes uniform 2-20, the range control (A: op 11-17, B: op 11-19 once its per-problem file
exists) and the bandit (column A only).

    cd eval && $EDGE_PY deck_backup_every_arm.py      -> results/deck/backup_every_arm.png/.pdf
"""
from __future__ import annotations

import sys

import numpy as np
from matplotlib.colors import to_rgb

import deck_style as ds

ARMS = ds.ARMS + ["bandit"]
NAME = {**ds.LABEL, "fixed_band": "fixed band", "uniform": "uniform\n2–20", "control": "range\ncontrol",
        "window": "window"}


def blend(c, w: float) -> tuple:
    """Mix colour c with white (w = share of white). Opaque, so faded bars and their parts stay distinct."""
    return tuple((1 - w) * np.array(to_rgb(c)) + w)


def ink_on(c) -> str:
    r, g, b = to_rgb(c)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else ds.INK


def main() -> None:
    m = {}
    for col in "AB":
        for a in ARMS:
            if ds.available(col, a):
                m[(col, a)] = ds.metrics(col, a)
                print(f"{col} {a:11s} newly {m[(col, a)]['newly']:4d}  normal {m[(col, a)]['newly_nf']:3d}")
    if ("B", "control") not in m:
        print("NOTE: range control column B (uniform op 11-19) not available yet -> slot marked 'pending'. Re-run "
              "when uniform_11_19_fixedreward_s0.csv lands.", file=sys.stderr)

    W, GAP = 0.37, 0.03
    fig, ax = ds.figure()
    for i, a in enumerate(ARMS):
        c = ds.COLOR[a]
        for col, dx in (("A", -(W + GAP) / 2), ("B", (W + GAP) / 2)):
            x = i + dx
            ax.text(x, -4, col, ha="center", va="top", fontsize=15, color=ds.INK2 if col == "A" else ds.INK,
                    weight="bold" if col == "B" else "normal")
            if (col, a) not in m:
                why = "not run" if a == "bandit" else "running"
                ax.text(x, 3, why, ha="center", va="bottom", fontsize=14, color=ds.MUTED, rotation=90)
                continue
            n_all, n_nf = m[(col, a)]["newly"], m[(col, a)]["newly_nf"]
            # column A: the same colour mixed with white to A_ALPHA's strength (opaque, so the split stays visible)
            nf_c = c if col == "B" else blend(c, 1 - ds.A_ALPHA)
            eq_c = blend(c, 0.55) if col == "B" else blend(c, 1 - ds.A_ALPHA * 0.45)
            ax.bar(x, n_nf, W, color=nf_c, lw=0, zorder=2)
            ax.bar(x, n_all - n_nf, W, bottom=n_nf, color=eq_c, lw=0, zorder=2)
            ax.plot([x - W / 2, x + W / 2], [n_nf] * 2, color="white", lw=1.8, zorder=3)
            ax.text(x, n_all + 1.5, f"{n_all}", ha="center", va="bottom", fontsize=16,
                    color=ds.INK if col == "B" else ds.INK2, weight="bold" if col == "B" else "normal")
            if n_nf >= 12:
                ax.text(x, n_nf / 2, f"{n_nf}", ha="center", va="center", fontsize=14,
                        color=ink_on(nf_c) if col == "B" else ds.INK, zorder=4)
        ax.text(i, -12, NAME[a], ha="center", va="top", fontsize=16, color=ds.INK, linespacing=1.05)

    # key: the two parts of a bar (neutral swatches, ink text)
    kx, ky = -0.45, 135
    for fc, lab in ((ds.INK2, "normal problems"), (blend(ds.INK2, 0.6), "equation problems")):
        ax.scatter([kx + 0.08], [ky], marker="s", s=240, color=fc, lw=0, clip_on=False)
        ax.text(kx + 0.25, ky, lab, fontsize=16, color=ds.INK, va="center", ha="left")
        kx += 2.3

    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    ax.set_ylim(0, 140)
    ax.set_xticks([])
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.yaxis.grid(True, color=ds.GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("hard problems newly solved (of 204)")
    ds.title(ax, "Every arm: hard problems newly solved", "A and B",
             sub="Only the solid normal-problem part compares across columns; each column against its own base model")
    ds.footer(fig, "A = paper's reward and grader, B = fixed reward and grader. Hard = op 15–20 (105 normal, 99 "
                   "equation problems).\nNewly solved = base 0 of 128 tries, trained at least 1 of 128. Seed 0. "
                   "Range control: uniform over op 11–17 (A), op 11–19 (B).")
    print("wrote", ds.save(fig, "backup_every_arm", footer_room=0.075))


if __name__ == "__main__":
    main()
