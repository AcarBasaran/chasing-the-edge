"""Backup slide: why the bandit stays on op 13 (column A only; the bandit was not run in column B).

Projector redo of results/bandit_q.png (eval/bandit_q.py): one run (bandit_s0), the per-probe "greedy opNN" notes
moved into a strip above the plot, end labels spread with leader lines.
Data: $EDGE_SCRATCH/outputs/runs/bandit_s0/sampler_log.jsonl (read with eval/bandit_q.py's loaders):
  Q_L after each probe (steps 0, 25, 50, 75; Q only changes at probes), the greedy level after each probe, and the
  share of each interval's training prompts on that level. Newly solved: deck_style.metrics("A", "bandit").

    cd eval && $EDGE_PY deck_backup_bandit_q.py      -> results/deck/backup_bandit_q.png / .pdf
"""
from __future__ import annotations

import json

import matplotlib.patches as mpatches

import deck_style as ds
from bandit_q import load, probes

RUN = ds.RUN[("A", "bandit")]
TRAINED, NEAR, HARD = "#6250d6", "#a49bea", "#e8590c"     # bandit purple; its neighbours; never-chosen op 15-16
STYLE = {13: (TRAINED, 4.0), 12: (NEAR, 2.8), 14: (NEAR, 2.8), 15: (HARD, 2.8), 16: (HARD, 2.8)}
GREY = "#c4c8cd"


def main() -> None:
    run = load(ds.RUNS / RUN)
    with open(ds.RUNS / RUN / "sampler_log.jsonl") as fh:
        q_alpha = next(json.loads(l) for l in fh if '"init"' in l)["kwargs"]["alpha"]
    pr = probes(run)
    T, m = run["total"], run["m"]
    assert [p["step"] for p in pr] == [0, 25, 50, 75] and m == 25

    # what each interval trained: greedy level after the probe that opens it, and its share of training prompts
    intervals = []
    for i, p in enumerate(pr):
        lo, hi = p["step"], pr[i + 1]["step"] if i + 1 < len(pr) else T
        rows = [r for r in run["steps"] if not r["probe"] and lo < r["step"] < hi]
        n = sum(sum(r["chosen"].values()) for r in rows)
        g = p["greedy"]
        share = sum(r["chosen"].get(str(g), 0) for r in rows) / n
        hard = sum(v for r in rows for k, v in r["chosen"].items() if int(k) >= 15) / n
        intervals.append({"lo": lo, "hi": hi, "greedy": g, "share": share, "hard": hard,
                          "all_zero": all(q == 0 for q in p["Q"].values())})
    trained = [iv for iv in intervals if not iv["all_zero"]]
    assert {iv["greedy"] for iv in trained} == {13}, "the figure's text assumes op 13 after step 25"
    share_lo = min(iv["share"] for iv in trained)
    hard_hi = max(iv["hard"] for iv in trained)
    met = ds.metrics("A", "bandit")
    band = ds.metrics("A", "fixed_band")

    fig, (ax0, ax) = ds.figure(nrows=2, sharex=True, gridspec_kw={"height_ratios": [0.85, 4.6]})

    # strip: what the bandit trained between probes
    ax0.set_ylim(0, 1)
    ax0.set_yticks([])
    ax0.spines["left"].set_visible(False)
    ax0.spines["bottom"].set_visible(False)
    ax0.tick_params(axis="x", labelbottom=False)
    for iv in intervals:
        fc, alpha = (GREY, 0.45) if iv["all_zero"] else (TRAINED, 0.16)
        ax0.add_patch(mpatches.Rectangle((iv["lo"] + 0.4, 0.06), iv["hi"] - iv["lo"] - 0.8, 0.88, fc=fc, alpha=alpha,
                                         lw=0))
        mid = (iv["lo"] + iv["hi"]) / 2
        if iv["all_zero"]:
            ax0.text(mid, 0.5, "all levels\nat random", ha="center", va="center", fontsize=15, color=ds.INK2,
                     linespacing=1.1)
        else:
            ax0.text(mid, 0.5, f"op {iv['greedy']}", ha="center", va="center", fontsize=20, fontweight="bold",
                     color=ds.INK)
    ax0.text(101.5, 0.5, "level it\ntrains", ha="left", va="center", fontsize=15, color=ds.INK2, linespacing=1.1)

    # Q per level, held between probes
    ax.axhline(0, color=ds.MUTED, lw=1.0, zorder=1)
    ax.grid(axis="y", color=ds.GRID, lw=1.0, zorder=0)
    ends = []
    for L in sorted(run["levels"], key=lambda l: (l in STYLE, l == 13)):      # grey first, op 13 on top
        xs, ys = [pr[1]["step"]], [0.0]          # before the first update every Q is 0 (the zero line)
        for i, p in enumerate(pr):
            if i == 0:
                continue
            x1 = pr[i + 1]["step"] if i + 1 < len(pr) else T
            xs += [p["step"], x1]
            ys += [p["Q"][L], p["Q"][L]]
        c, lw = STYLE.get(L, (GREY, 1.4))
        ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="butt", zorder=4 if L == 13 else 3 if L in STYLE else 2)
        if L in STYLE:
            ends.append([ys[-1], ys[-1], f"op {L}"])
    # spread end labels top-down so none overlap (17 pt at this axis scale ~ 0.0125 in Q), then draw leaders
    ends.sort(key=lambda e: -e[0])
    gap = 0.0125
    for i in range(1, len(ends)):
        ends[i][1] = min(ends[i][1], ends[i - 1][1] - gap)
    for y, ylab, lab in ends:
        ax.plot([T, T + 2.2, T + 3.6], [y, ylab, ylab], color=ds.MUTED, lw=1.0, zorder=1, clip_on=False)
        ax.text(T + 4.2, ylab, lab, ha="left", va="center", fontsize=17, color=ds.INK,
                fontweight="bold" if lab == "op 13" else "normal")
    ax.text(T + 4.2, -0.050, "other\nlevels", ha="left", va="center", fontsize=15, color=ds.INK2, linespacing=1.1)

    ax.set_xlim(0, T + 13)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.08, 0.115)
    ax.set_yticks([-0.05, 0, 0.05, 0.10])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.2f}" if v else "0")
    ax.set_xlabel("training step (a probe every 25 steps updates the values)")
    ax.set_ylabel("arm value Q\n(smoothed rise in success rate)", linespacing=1.2)

    ds.title(ax0, "The bandit pays the level it trains, so it stays", "A",
             sub="Each level's value is how much its success rate rose since the last probe. Seed 0.")
    p50 = pr[2]
    ds.footer(fig,
             f"After step 25, {share_lo:.0%} of every batch is op 13 and {hard_hi:.0%} is op 15–20 (exploration only). "
             f"Newly solved: {met['newly']} (fixed band: {band['newly']}).\n"
             f"At step 50, op 15 came close ({p50['Q'][15]:.3f} vs {p50['Q'][13]:.3f}) on {p50['n'][15]} answers; "
             f"op 13's value rests on {p50['n'][13]:,}. α = {q_alpha}, ε = {run['eps']}.")
    out = ds.save(fig, "backup_bandit_q", footer_room=0.085)
    for iv in intervals:
        print(iv)
    print("end Q:", [(lab, round(y, 4)) for y, _, lab in ends], "newly", met["newly"], "band", band["newly"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
