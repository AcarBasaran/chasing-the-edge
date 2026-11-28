"""Backup slide figure: share of GRPO groups that teach something, per level, over training (fixed band, column B).

Redo of the left panel of results/informative_over_training.png for column B. That panel re-evaluated saved
checkpoints of column A's fixed band (eval_T1.0, levels 9-17); column B has no such re-evaluation (it would need GPU
generation), so this uses what column B logged: the groups GRPO actually trained, every step (sampler_log.jsonl
informative_frac, ~256 groups x 6 answers per level, training reward, T = 1). The fixed band trains only op 11-14,
so only those levels exist. Thin = per step, thick = 5-step centred mean. End labels = mean of the last 10 steps.

    $EDGE_PY eval/deck_backup_informative_over_training.py        (run from eval/)
Writes results/deck/backup_informative_over_training.png/.pdf and prints the numbers.
"""
from __future__ import annotations

import numpy as np
from matplotlib.ticker import PercentFormatter

import deck_style as ds

LEVELS = [11, 12, 13, 14]
LEVEL_COLOR = {11: "#9cc3f2", 12: "#5c9be6", 13: ds.COLOR["fixed_band"], 14: "#104281"}   # light = easier
MIN_GAP = 0.03          # minimum vertical distance between end labels, in data units


def smooth(y: np.ndarray, k: int = 5) -> np.ndarray:
    h = k // 2
    return np.array([y[max(0, i - h):i + h + 1].mean() for i in range(len(y))])


def spread(ys: list[float], gap: float) -> list[float]:
    """Label positions in the same order as ys, at least `gap` apart, each cluster centred on its lines."""
    order = np.argsort(ys)
    pos = [ys[i] for i in order]
    for _ in range(50):
        moved = False
        for j in range(1, len(pos)):
            if pos[j] - pos[j - 1] < gap - 1e-9:
                mid = (pos[j] + pos[j - 1]) / 2
                pos[j - 1], pos[j] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def main() -> None:
    S = ds.sampler_steps("B", "fixed_band")
    steps = np.array([s["step"] for s in S])
    data = {}
    for L in LEVELS:
        f = np.array([s["informative_frac"][str(L)] for s in S])
        sm = smooth(f)
        data[L] = dict(f=f, sm=sm, end=f[-10:].mean(), peak=sm.max(), peak_step=int(steps[sm.argmax()]),
                       first=f[:5].mean())
        print(f"op{L}: first 5 steps {data[L]['first']:.1%}, peak (5-step mean) {data[L]['peak']:.1%} at step "
              f"{data[L]['peak_step']}, last 10 steps {data[L]['end']:.1%}")

    fig, ax = ds.figure()
    ax.grid(axis="y", color=ds.GRID, lw=1.0)
    ax.set_axisbelow(True)
    for L in LEVELS:
        c = LEVEL_COLOR[L]
        ax.plot(steps, data[L]["f"], color=c, lw=0.9, alpha=0.22, zorder=2)
        ax.plot(steps, data[L]["sm"], color=c, lw=3.6, zorder=3, solid_capstyle="round")
    ys = spread([data[L]["sm"][-1] for L in LEVELS], MIN_GAP)
    for L, y in zip(LEVELS, ys):
        ax.text(steps[-1] + 2.5, y, f"op {L}", ha="left", va="center", fontsize=18, color=ds.INK,
                fontweight="bold", clip_on=False)
        ax.text(steps[-1] + 13, y, f"{data[L]['end']:.0%}", ha="left", va="center", fontsize=18, color=ds.INK,
                clip_on=False)

    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 0.55)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("training step")
    ax.set_ylabel("groups that teach something")
    ds.title(ax, "The band teaches less as it trains", "B",
             sub="Fixed band. After step 25 every level teaches less; op 11–12 end near 1 group in 4.")
    ds.footer(fig, "Teaches something = the group's 6 answers are not all equal (nonzero gradient); ~256 trained groups "
                   "per level per step.\nThin: per step; thick: 5-step mean; labels: last 10 steps. op 15+ are never "
                   "trained and have no column-B re-evaluation. Seed 0.")
    print("wrote", ds.save(fig, "backup_informative_over_training", footer_room=0.07))


if __name__ == "__main__":
    main()
