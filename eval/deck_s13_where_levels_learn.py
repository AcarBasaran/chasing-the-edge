"""Slide 13 figure: where a level learns fastest (fixed band, column B).

Improvement rate (rise in success per 10 steps) against the level's current success rate p, for the fixed band's
levels that start near p = 0 (op 13, op 14), so the whole rise is visible. Method = eval/scurve.py (`curves`,
`rates`): batch success under the training reward at T = 1 every step, 5-step mean; rate = change over +-5 steps.
Peak = the step with the largest rate; plateau = mean of the last 20 smoothed values. Shaded: the success-rate
bands that threshold tau = 0.1 ([0.05, 0.2]) and tau = 0.3 ([0.2, 0.4]) aim for.

    $EDGE_PY eval/deck_s13_where_levels_learn.py        (run from eval/)
Writes results/deck/s13_where_levels_learn.png/.pdf and prints peak / plateau per level for columns B and A.
"""
from __future__ import annotations

import deck_style as ds
from scurve import curves, rates

LEVELS = (13, 14)
LEVEL_COLOR = {13: ds.COLOR["fixed_band"], 14: "#104281"}     # one blue ramp: darker = harder


def peaks(col: str) -> dict:
    cs = curves(ds.RUNS / ds.RUN[(col, "fixed_band")])
    out = {}
    for L, ser in cs.items():
        rs = rates(ser)
        s, p, r = max(rs, key=lambda t: t[2])
        out[L] = dict(ser=ser, rs=rs, step=s, p=p, rate=r, plateau=sum(v for _, v in ser[-20:]) / 20,
                      first=rs[0][0])
    return out


def main() -> None:
    allp = {c: peaks(c) for c in "BA"}
    for c, pk in allp.items():
        for L, d in sorted(pk.items()):
            edge = "  (peak at the first measurable step)" if d["step"] == d["first"] else ""
            print(f"{c} op{L}: start p {d['ser'][0][1]:.3f}; fastest {d['rate']:+.3f}/10 steps at step {d['step']}, "
                  f"p = {d['p']:.3f}; plateau {d['plateau']:.3f}; ratio {d['p'] / d['plateau']:.0%}{edge}")
    pk = allp["B"]

    fig, ax = ds.figure()
    for lo, hi, arm in ((0.05, 0.2, "tau1"), (0.2, 0.4, "tau3")):
        ax.axvspan(lo, hi, color=ds.COLOR[arm], alpha=0.13, lw=0, zorder=0)
        ax.text((lo + hi) / 2, -0.075, f"{ds.LABEL[arm]} band\n[{lo:g}, {hi:g}]", ha="center", va="bottom",
                fontsize=16, color=ds.INK, linespacing=1.15)
    ax.axhline(0, color=ds.INK2, lw=1.0, zorder=1)

    for L in LEVELS:
        d, c = pk[L], LEVEL_COLOR[L]
        ax.plot([p for _, p, _ in d["rs"]], [r for _, _, r in d["rs"]], color=c, lw=2.6, zorder=3,
                solid_joinstyle="round")
        ax.plot([d["p"]], [d["rate"]], "o", ms=13, color=c, mec=ds.SURF, mew=2.5, zorder=5)
        ax.plot([d["plateau"]] * 2, [0, 0.20 if L == 14 else 0.31], color=c, lw=2.2, ls=(0, (4, 3)), zorder=2)

    # Peak labels: op 13 above its peak (its trace runs right and down from there), op 14 left of its peak,
    # above its own rising trace.
    d13, d14 = pk[13], pk[14]
    ax.text(d13["p"] + 0.012, d13["rate"] + 0.03, f"op 13: fastest at p = {d13['p']:.2f}", ha="left", va="bottom",
            fontsize=18, color=ds.INK, fontweight="bold")
    ax.text(d14["p"] - 0.015, d14["rate"] + 0.035, f"op 14: fastest\nat p = {d14['p']:.2f}", ha="right",
            va="bottom", fontsize=18, color=ds.INK, fontweight="bold", linespacing=1.15)
    # Plateau labels on top of the dashed lines.
    for L, top in ((14, 0.20), (13, 0.31)):
        d = pk[L]
        ax.text(d["plateau"], top + 0.012, f"op {L} levels\noff at {d['plateau']:.2f}", ha="center", va="bottom",
                fontsize=16, color=ds.INK, linespacing=1.15)

    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.085, 0.56)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticklabels(["0", "+0.1", "+0.2", "+0.3", "+0.4", "+0.5"])
    ax.grid(axis="y", color=ds.GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.set_xlabel("current success rate p")
    ax.set_ylabel("rise in success per 10 steps")
    r13, r14 = d13["p"] / d13["plateau"], d14["p"] / d14["plateau"]
    ratio = f"{r13:.0%}" if round(r13, 2) == round(r14, 2) else f"{min(r13, r14):.0%}–{max(r13, r14):.0%}"
    ds.title(ax, "Where a level learns fastest", "B",
             sub=f"Fixed band: each level rises fastest at {ratio} of where it levels off, inside τ = 0.3's band.")
    ds.footer(fig, "Training reward, T = 1. p = batch success, 5-step mean; rise = change over ±5 steps; levels off = "
                   "mean of the last 20 steps. Seed 0.\nop 13 is fastest at its first measurable step (step "
                   f"{d13['step']}): the ±5-step window cannot see its rise from p ≈ {d13['ser'][0][1]:.2f}.")
    print("wrote", ds.save(fig, "s13_where_levels_learn", footer_room=0.07))


if __name__ == "__main__":
    main()
