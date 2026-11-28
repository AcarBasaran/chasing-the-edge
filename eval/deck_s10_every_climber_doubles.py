"""Slide 10: "Every climber doubles the band; none is best" (column B).

Hard problems newly solved per arm, each bar split into normal problems (solid) and equation problems (lighter tint
of the arm colour). Reference lines at the fixed band's count and twice it; a seed-noise marker the height of
column A's tau=0.1 seed spread (3 seeds). The range control (B: uniform over op 11-19) is drawn when its
per-problem file exists (deck_style searches the pinned 62470e3 copy), and left out with a note until then.

    cd eval && $EDGE_PY deck_s10_every_climber_doubles.py      -> results/deck/s10_every_climber_doubles.png/.pdf
"""
from __future__ import annotations

import sys

import numpy as np
from matplotlib.colors import to_rgb

import deck_style as ds

TINT = 0.55          # share of white mixed into the arm colour for the equation-problem part
SEED_RUNS = ["threshold_tau1_s0", "threshold_tau1_s1", "threshold_tau1_s2"]   # column A, tau=0.1, 3 seeds


def tint(c: str, w: float = TINT) -> tuple:
    return tuple((1 - w) * np.array(to_rgb(c)) + w)


def ink_on(c) -> str:
    r, g, b = to_rgb(c)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else ds.INK


def level_text(col: str, arm: str) -> str:
    """Where the arm trained, from its sampler log: the range for the fixed samplers, the end level for climbers."""
    st = ds.sampler_steps(col, arm)
    if arm in ("fixed_band", "uniform", "control"):
        lv = sorted({int(k) for s in st for k in s["chosen"]})
        return f"op {lv[0]}–{lv[-1]}"
    last = sorted(int(k) for k in st[-1]["chosen"])
    return f"to op {last[0]}" if len(last) == 1 else f"to op {last[0]}–{last[-1]}"


def seed_spread() -> tuple[int, int]:
    import pandas as pd
    vals = []
    for run in SEED_RUNS:
        df = pd.read_csv(ds.A_DIR / f"{run}.csv")
        base = pd.read_csv(ds.A_BASE)
        df = df[df.split == "test_hard"].merge(base[base.split == "test_hard"][["uid", "c_eval"]]
                                               .rename(columns={"c_eval": "c_base"}), on="uid", validate="1:1")
        vals.append(int(((df.c_base == 0) & (df.c_eval > 0)).sum()))
    print("column A tau=0.1 seeds, newly solved:", vals)
    return min(vals), max(vals)


def main() -> None:
    arms = [a for a in ds.ARMS if ds.available("B", a)]
    if "control" not in arms:
        print("NOTE: range control (column B, uniform op 11-19) not available yet -> left out. Re-run this script "
              "when uniform_11_19_fixedreward_s0.csv lands.", file=sys.stderr)
    m = {a: ds.metrics("B", a) for a in arms}
    for a in arms:
        print(f"{a:11s} newly {m[a]['newly']:4d}  normal {m[a]['newly_nf']:3d}  equation {m[a]['newly'] - m[a]['newly_nf']:3d}")
    band = m["fixed_band"]["newly"]
    lo, hi = seed_spread()

    # climbers then the two uniform controls, with a gap between
    xs, x = {}, 0.0
    for a in arms:
        if a == "uniform":
            x += 0.55
        if a == "control":
            x += 0.15          # its name is the widest
        xs[a] = x
        x += 1.0
    W = 0.66

    fig, ax = ds.figure()
    for a in arms:
        c, n_all, n_nf = ds.COLOR[a], m[a]["newly"], m[a]["newly_nf"]
        n_eq = n_all - n_nf
        ax.bar(xs[a], n_nf, W, color=c, lw=0, zorder=2)
        ax.bar(xs[a], n_eq, W, bottom=n_nf, color=tint(c), lw=0, zorder=2)
        ax.plot([xs[a] - W / 2, xs[a] + W / 2], [n_nf] * 2, color="white", lw=2, zorder=3)
        ax.text(xs[a], n_all + 2.5, f"{n_all}", ha="center", va="bottom", fontsize=22, color=ds.INK, weight="bold",
                zorder=5, bbox=dict(fc=ds.SURF, ec="none", pad=1.0))
        ax.text(xs[a], n_nf / 2, f"{n_nf}", ha="center", va="center", fontsize=16, color=ink_on(c), zorder=4)
        ax.text(xs[a], n_nf + n_eq / 2, f"{n_eq}", ha="center", va="center", fontsize=16, color=ds.INK, zorder=4)
        name = {"fixed_band": "fixed band", "uniform": "uniform"}.get(a, ds.LABEL[a])   # range is on the next line
        ax.text(xs[a], -7, name, ha="center", va="top", fontsize=17, color=ds.INK)
        ax.text(xs[a], -17, level_text("B", a), ha="center", va="top", fontsize=15, color=ds.INK2)

    x_end = max(xs.values()) + 0.5
    for y in (band, 2 * band):
        ax.plot([-0.5, x_end + 0.15], [y, y], color=ds.INK2, lw=1.6, ls=(0, (5, 4)), zorder=1)
    ax.text(x_end + 0.2, band, f"fixed band: {band}", ha="left", va="center", fontsize=16, color=ds.INK2)
    ax.text(-0.42, 2 * band + 1.5, f"2 × fixed band: {2 * band}", ha="left", va="bottom", fontsize=16, color=ds.INK2)

    # seed-noise marker: a bracket as tall as column A's tau=0.1 seed spread, in the free column right of the bars
    # at the height of the three tied arms, so the eye can hold it against their tops
    h = hi - lo
    xm, ym = x_end + 0.3, 110
    ax.plot([xm, xm], [ym - h / 2, ym + h / 2], color=ds.INK, lw=2.5, solid_capstyle="butt", zorder=4)
    for yy in (ym - h / 2, ym + h / 2):
        ax.plot([xm - 0.05, xm + 0.05], [yy, yy], color=ds.INK, lw=2.5, zorder=4)
    ax.text(xm + 0.14, ym, f"seed-to-seed spread:\nτ = 0.1 in column A\nsolves {lo}–{hi}", fontsize=15,
            color=ds.INK, ha="left", va="center", linespacing=1.15)

    # key for the two parts of a bar (neutral swatches, ink text)
    kx, ky = -0.42, 137
    for fc, lab in ((ds.INK2, "normal problems"), (tint(ds.INK2, 0.6), "equation problems")):
        ax.scatter([kx + 0.1], [ky], marker="s", s=260, color=fc, lw=0, clip_on=False)
        ax.text(kx + 0.27, ky, lab, fontsize=16, color=ds.INK, va="center", ha="left")
        kx += 2.25

    ax.set_xlim(-0.5, x_end + 1.75)
    ax.set_ylim(0, 142)
    ax.set_xticks([])
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.yaxis.grid(True, color=ds.GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_color(ds.MUTED)
    ax.set_ylabel(f"hard problems newly solved (of {204})")

    ds.title(ax, "Every sampler that reaches op 16 roughly doubles the band", "B",
             sub="The three are close and one seed cannot order them")
    ax._left_title.set_fontsize(21)   # set_title(loc="left") lives in _left_title
    ds.footer(fig, "The window's lead over τ = 0.3 (16 vs 5 problems only one of them solves) is significant before "
                   "correction (p = 0.03), not after.\nHard = op 15–20, 204 problems; the base model solves none. "
                   "One seed per arm; same compute for every arm.")
    print("wrote", ds.save(fig, "s10_every_climber_doubles", footer_room=0.075))


if __name__ == "__main__":
    main()
