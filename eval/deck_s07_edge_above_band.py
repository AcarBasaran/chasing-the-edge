"""Slide 7 figure: the paper's band ends up too easy (fixed band, columns A and B).

One small panel per level of the fixed band (op 11-14): success rate on the training batch every step (training
reward, T = 1, all ~256 groups x 6 answers of that level), 5-step centred mean. Column B solid, column A faded.
End labels = mean of the last 10 steps (raw, not smoothed). In each panel: share of that level's column-B groups in
the last 10 steps whose 6 answers all agree (1 - informative_frac: the gradient is exactly zero).

    $EDGE_PY eval/deck_s07_edge_above_band.py        (run from eval/)
Writes results/deck/s07_edge_above_band.png/.pdf and prints the numbers.
"""
from __future__ import annotations

import numpy as np

import deck_style as ds

LEVELS = [11, 12, 13, 14]
ARM = "fixed_band"


def smooth(y: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred k-step mean, truncated at the ends (same as eval/scurve.py)."""
    h = k // 2
    return np.array([y[max(0, i - h):i + h + 1].mean() for i in range(len(y))])


def series(col: str) -> dict:
    S = ds.sampler_steps(col, ARM)
    steps = np.array([s["step"] for s in S])
    out = {}
    for L in LEVELS:
        k = str(L)
        p = np.array([s["p"][k] for s in S])
        inf = np.array([s["informative_frac"][k] for s in S])
        out[L] = dict(steps=steps, p=p, sm=smooth(p), end=p[-10:].mean(), nothing=1 - inf[-10:].mean(),
                      start=p[:5].mean())
    return out


def panels(n: int):
    """A full-width header cell (holds the title, so tight_layout can fit it) over n panels sharing y."""
    fig, hdr = ds.figure()
    gs = fig.add_gridspec(2, n, height_ratios=[0.001, 1])
    hdr.set_subplotspec(gs[0, :])
    hdr.axis("off")
    axes = []
    for i in range(n):
        ax = fig.add_subplot(gs[1, i], sharey=axes[0] if axes else None)
        ax.set_facecolor(ds.SURF)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=0, pad=8)
        if i:
            ax.tick_params(labelleft=False)
        axes.append(ax)
    return fig, hdr, axes


def main() -> None:
    data = {c: series(c) for c in "AB"}
    print("level | B: p first 5 -> last 10, teach nothing (last 10) | A: last 10, teach nothing")
    for L in LEVELS:
        b, a = data["B"][L], data["A"][L]
        print(f"op{L} | {b['start']:.3f} -> {b['end']:.4f}, {b['nothing']:.1%} | {a['end']:.4f}, {a['nothing']:.1%}")

    fig, hdr, axes = panels(len(LEVELS))
    c = ds.COLOR[ARM]
    for i, (ax, L) in enumerate(zip(axes, LEVELS)):
        a, b = data["A"][L], data["B"][L]
        ax.grid(axis="y", color=ds.GRID, lw=1.0)
        ax.set_axisbelow(True)
        ax.plot(a["steps"], a["sm"], color=c, alpha=ds.A_ALPHA, lw=3.2, solid_capstyle="round")
        ax.plot(b["steps"], b["sm"], color=c, lw=3.6, solid_capstyle="round")
        x_end = b["steps"][-1]
        ax.text(x_end + 4, b["sm"][-1], f"{b['end']:.2f}", ha="left", va="center", fontsize=19, color=ds.INK,
                fontweight="bold")
        ax.text(x_end + 4, a["sm"][-1], f"A {a['end']:.2f}", ha="left", va="center", fontsize=16, color=ds.INK2)
        ax.text(0.04, 1.0, f"op {L}", transform=ax.transAxes, ha="left", va="top", fontsize=21, color=ds.INK,
                fontweight="bold")
        strong = L in (11, 12)
        ax.text(0.97, 0.03, f"{b['nothing']:.0%} of groups\nteach nothing", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=17 if strong else 16, color=ds.INK if strong else ds.INK2,
                fontweight="bold" if strong else "normal", linespacing=1.2)
        ax.set_xlim(0, 136)
        ax.set_xticks([0, 50, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_xlabel("training step")
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axes[0].set_ylabel("success rate on the training batch")
    ds.title(hdr, "The paper's band ends up too easy", "A and B",
             sub="Fixed band, op 11–14. Solid: column B, correctly graded. Faded: column A, the paper's grader.")
    ds.footer(fig, "Training reward, T = 1, 5-step mean. End labels and \"teach nothing\" (column B): last 10 steps. "
                   "Teach nothing = all 6 answers\nin a group agree, so the group's gradient is zero. Seed 0.")
    print("wrote", ds.save(fig, "s07_edge_above_band", footer_room=0.085))


if __name__ == "__main__":
    main()
