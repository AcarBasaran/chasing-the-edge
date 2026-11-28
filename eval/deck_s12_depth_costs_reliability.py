"""Slide 12: "tau=0.3 vs tau=0.1: depth alone costs reliability" (columns A and B).

Normal-problem pass@1 gain over the same column's fixed band, in points, on medium (op 11-14 together) and on each
hard level op 15..20. tau=0.3 B and tau=0.1 B solid, tau=0.1 A faded. Normal problems only, because both graders
score them identically. Training steps per level range come from each run's sampler_log.jsonl.

    cd eval && $EDGE_PY deck_s12_depth_costs_reliability.py      -> results/deck/s12_depth_costs_reliability.png/.pdf
"""
from __future__ import annotations

import deck_style as ds

SERIES = [("B", "tau3"), ("B", "tau1"), ("A", "tau1")]
GROUPS = ["med", 15, 16, 17, 18, 19, 20]


def nf_pass1(col: str, arm: str) -> dict:
    df = ds.per_problem(col, arm)
    df = df[df["mode"] == "NF"]
    p1 = lambda x: (x.c_eval / x.n).mean()  # noqa: E731
    out = {"med": p1(df[df.split == "test_medium"])}
    h = df[df.split == "test_hard"]
    for op in range(15, 21):
        out[op] = p1(h[h.op == op])
    out["n_med"] = int((df.split == "test_medium").sum())
    out["n_hard"] = [int((h.op == op).sum()) for op in range(15, 21)]
    return out


def steps_by_range(col: str, arm: str) -> dict:
    out = {"11-14": 0.0, "15-17": 0.0, "18-20": 0.0}
    for s in ds.sampler_steps(col, arm):
        n = sum(s["chosen"].values())
        for k, v in s["chosen"].items():
            k = int(k)
            if k >= 11:
                out["11-14" if k <= 14 else "15-17" if k <= 17 else "18-20"] += v / n
    return {k: round(v) for k, v in out.items()}


def main() -> None:
    fb = {c: nf_pass1(c, "fixed_band") for c in "AB"}
    gain, steps = {}, {}
    for col, arm in SERIES:
        d = nf_pass1(col, arm)
        gain[(col, arm)] = {g: 100 * (d[g] - fb[col][g]) for g in GROUPS}
        steps[(col, arm)] = steps_by_range(col, arm)
        print(col, arm, {g: round(v, 1) for g, v in gain[(col, arm)].items()}, steps[(col, arm)])
    print("normal problems: medium", fb["B"]["n_med"], "hard per level", fb["B"]["n_hard"])
    newly = {k: ds.metrics(*k)["newly"] for k in SERIES}
    print("newly solved", newly)

    xs = {g: (0 if g == "med" else 0.35 + (g - 14)) for g in GROUPS}
    W = 0.27
    off = {SERIES[0]: -W, SERIES[1]: 0.0, SERIES[2]: W}

    fig, ax = ds.figure()
    # op 15-17: where tau=0.3 B (and tau=0.1 A) spent their training; tau=0.1 B passed through
    ax.axvspan(xs[15] - 0.5, xs[17] + 0.5, color="#f3f5f7", zorder=0, lw=0)
    ax.text(xs[16], -19.5, "op 15–17: where τ = 0.3 trained", ha="center", va="center", fontsize=15,
            color=ds.INK2)
    for key in SERIES:
        col, arm = key
        alpha = ds.A_ALPHA if col == "A" else 1.0
        for g in GROUPS:
            v = gain[key][g]
            x = xs[g] + off[key] * (1.4 if g == "med" else 1.0)   # medium labels carry a decimal: more room
            ax.bar(x, v, W * 0.92, color=ds.COLOR[arm], alpha=alpha, lw=0, zorder=2)
            nd = 1 if g == "med" else 0          # medium has 417 problems; a hard level has 15-20
            lab = f"{abs(v):.{nd}f}" if v >= -0.5 else f"−{abs(v):.{nd}f}"   # no '+': the axis says gain
            ax.text(x, v + (1.2 if v >= 0 else -1.2), lab, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=14, color=ds.INK if col == "B" else ds.INK2,
                    zorder=4)
    ax.axhline(0, color=ds.INK, lw=1.4, zorder=3)

    ax.set_xticks([xs[g] for g in GROUPS])
    ax.set_xticklabels(["medium\nop 11–14"] + [f"op {g}" for g in GROUPS[1:]])
    ax.set_xlim(-0.7, xs[20] + 0.55)
    ax.set_ylim(-24, 80)
    ax.set_yticks([-20, 0, 20, 40, 60])
    ax.yaxis.grid(True, color=ds.GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("pass@1 gain over the fixed band (points)")

    # key: three rows top-left, above the low medium / op 15 bars
    rows = [
        (("B", "tau3"), f"τ = 0.3, column B · {steps[('B', 'tau3')]['15-17']} steps on op 15–17, stops at op 16 · "
                        f"{newly[('B', 'tau3')]} newly solved"),
        (("B", "tau1"), f"τ = 0.1, column B · {steps[('B', 'tau1')]['15-17']} steps on op 15–17, "
                        f"{steps[('B', 'tau1')]['18-20']} on op 18–19 · {newly[('B', 'tau1')]} newly solved"),
        (("A", "tau1"), f"τ = 0.1, column A · {steps[('A', 'tau1')]['15-17']} steps on op 15–17, stops at op 17 · "
                        f"{newly[('A', 'tau1')]} newly solved"),
    ]
    for i, (key, lab) in enumerate(rows):
        y = 75 - 6.5 * i
        ax.scatter([-0.55], [y], marker="s", s=240, color=ds.COLOR[key[1]],
                   alpha=ds.A_ALPHA if key[0] == "A" else 1.0, lw=0, zorder=5)
        ax.text(-0.43, y, lab, fontsize=16, color=ds.INK, va="center", ha="left", zorder=5)

    ds.title(ax, "τ = 0.3 vs 0.1: climbing deeper costs reliability", "A and B",
             sub="Normal problems. Same reward and compute; only the move-up point differs")
    ax._left_title.set_fontsize(21)   # set_title(loc="left") lives in _left_title
    ds.footer(fig, f"Normal problems only (both graders score them identically): {fb['B']['n_med']} medium, "
                   f"{min(fb['B']['n_hard'])}–{max(fb['B']['n_hard'])} per hard level. One seed per arm.\n"
                   "Fixed band, normal-problem pass@1 on medium: "
                   f"{fb['B']['med']:.3f} (B), {fb['A']['med']:.3f} (A).")
    print("wrote", ds.save(fig, "s12_depth_costs_reliability", footer_room=0.075))


if __name__ == "__main__":
    main()
