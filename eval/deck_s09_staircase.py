"""Slide 9 figure: where each sampler went (columns A and B, seed 0).

Level trained at every training step for threshold tau = 0.1 / 0.3 / 0.5 and the look-ahead window. Column B solid,
column A faded in the same colour. A threshold batch is one level. The window trains k-1, k, k+1 (25/50/25 % of the
batch; at k = 20 only op 19-20); we draw its centre k, which is also the level holding most of every batch. Small
fixed vertical offsets per arm keep coinciding segments visible. The paper's fixed band (op 11-14) is shaded.

    $EDGE_PY eval/deck_s09_staircase.py        (run from eval/)
Writes results/deck/s09_staircase.png/.pdf and prints when each arm reached its final level.
"""
from __future__ import annotations

import numpy as np

import deck_style as ds

ARMS = ["window", "tau1", "tau3", "tau5"]                      # label order, top to bottom at the right edge
OFFSET = {"window": 0.15, "tau1": 0.05, "tau3": -0.05, "tau5": -0.15}


def levels(col: str, arm: str) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Per step: the level holding most of the batch (= the window's centre k) and the set of levels trained."""
    steps, top, sets = [], [], []
    for s in ds.sampler_steps(col, arm):
        c = {int(k): v for k, v in s["chosen"].items()}
        steps.append(s["step"])
        top.append(max(c, key=c.get))
        sets.append(sorted(c))
    return np.array(steps), np.array(top, dtype=float), sets


def lvname(col: str, arm: str, ends: dict, sets: dict) -> str:
    """Final level(s) trained: one level for a threshold arm, the levels of the last batch for the window."""
    lv = sets[(col, arm)][-1]
    return f"op {lv[0]}–{lv[-1]}" if len(lv) > 1 else f"op {int(ends[(col, arm)])}"


def main() -> None:
    data = {(c, a): levels(c, a) for c in "AB" for a in ARMS}
    ends = {k: v[1][-1] for k, v in data.items()}
    sets = {k: v[2] for k, v in data.items()}
    for (c, a), (st, top, _) in sorted(data.items()):
        final = top[-1]
        arrive = int(st[np.where(top != final)[0][-1] + 1]) if (top != final).any() else 0
        print(f"{c} {a:7s} final level {int(final)} (batch levels {sets[(c, a)][-1]}) from step {arrive}")

    fig, ax = ds.figure()
    ax.axhspan(10.5, 14.5, color=ds.COLOR["fixed_band"], alpha=0.08, lw=0, zorder=0)
    ax.text(97, 12.45, "the paper's fixed band\nop 11–14", ha="right", va="center", fontsize=17, color=ds.INK,
            linespacing=1.25)
    for col, alpha, lw, z in (("A", ds.A_ALPHA, 3.2, 2), ("B", 1.0, 3.6, 3)):
        for arm in ARMS:
            st, top, _ = data[(col, arm)]
            x = np.append(st, st[-1] + 1)
            y = np.append(top, top[-1]) + OFFSET[arm]
            ax.step(x, y, where="post", color=ds.COLOR[arm], alpha=alpha, lw=lw, solid_capstyle="butt", zorder=z)

    # End labels in ink at each line's own end: column B bold, column A (faded lines) in secondary ink.
    for arm in ARMS:
        y = ends[("B", arm)] + OFFSET[arm]
        ax.text(102, y, f"{ds.LABEL[arm]} → {lvname('B', arm, ends, sets)}", ha="left", va="center", fontsize=18,
                color=ds.INK, fontweight="bold", clip_on=False)
        if ends[("A", arm)] == ends[("B", arm)]:        # faded line hidden under the solid one at the end
            ax.text(102, y - 0.3, "A: same", ha="left", va="top", fontsize=15, color=ds.INK2, clip_on=False)
        else:
            ax.text(102, ends[("A", arm)] + OFFSET[arm], f"{ds.LABEL[arm]}, A → {lvname('A', arm, ends, sets)}",
                    ha="left", va="center", fontsize=16, color=ds.INK2, clip_on=False)

    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(10.4, 20.6)
    ax.set_yticks(range(11, 21))
    ax.grid(axis="y", color=ds.GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.set_xlabel("training step")
    ax.set_ylabel("level trained (op)")
    ds.title(ax, "Where each sampler went", "A and B",
             sub="Solid: column B, correctly graded. Faded: column A, the paper's grader. Seed 0.")
    ds.footer(fig, "Window drawn at its centre level k (it trains k−1, k, k+1 at 25 / 50 / 25 %).\n"
                   "Lines are offset slightly where arms coincide.")
    print("wrote", ds.save(fig, "s09_staircase", footer_room=0.075))


if __name__ == "__main__":
    main()
