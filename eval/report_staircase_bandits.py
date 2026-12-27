"""Staircase with the bandit arms (Stage 1): where each sampler trained, column B, seed 0, one column of the course
template. Extends report Figure 3 (eval/report_s09_staircase.py), whose input sampler logs were deleted with scratch
on 2026-12-23.

Old arms come from what survived in home:
  * threshold tau=0.1 / 0.3 / 0.5: results/stall_law_segments_fixed.csv (level, first step, steps per segment);
  * window: results/staircase_B_levels.csv, recovered from the vector paths of the published Figure 3 PDF by
    eval/staircase_recover.py (which also re-derives the three threshold lines and checks them against the segments).
Bandit arms come from the Stage 1 sampler logs copied to home (results/stage1/<run>/sampler_log.jsonl).

Encoding. A sampler that spreads its batch has no single "level trained", so each step is drawn as the batch's
median level (step line) and its interquartile range (band). For one-level samplers (thresholds), for the window
(50% at its centre k) and for the old bandit's greedy phase (90% at the argmax) the median IS the level Figure 3
draws, so the old lines are unchanged.

    $EDGE_PY eval/report_staircase_bandits.py [--layout panels|single] [--placeholder DIR] [--out PNG]
--placeholder DIR reads DIR/{bandit_old,bandit_exp3,bandit_exp3_cap}.jsonl (mock logs, for layout only) and stamps
the figure PLACEHOLDER.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

FS = 7.0
REPO = Path(__file__).resolve().parents[1]
THR = {"tau1": "threshold_tau1_fixedreward_s0", "tau3": "threshold_tau3_s0_fixedreward"}
BANDITS = {"bandit_old": ("bandit_fixedreward_s0", "old bandit"),
           "bandit_exp3": ("bandit_exp3_fixedreward_s0", "bandit-exp3"),
           "bandit_exp3_cap": ("bandit_exp3_cap_fixedreward_s0", "bandit-exp3-cap")}
PURPLE = ds.COLOR["bandit"]
DASH = {"bandit_old": "-", "bandit_exp3": (0, (4, 1.6)), "bandit_exp3_cap": (0, (1.2, 1.2))}


def threshold_levels(run: str) -> np.ndarray:
    seg = pd.read_csv(REPO / "results/stall_law_segments_fixed.csv")
    lv = np.full(100, np.nan)
    for r in seg[seg.run == run].itertuples():
        lv[r.first_step:r.first_step + r.steps] = r.level
    assert not np.isnan(lv).any(), run
    return lv


def batch_quantiles(log: Path) -> pd.DataFrame:
    rows = []
    for line in open(log):
        r = json.loads(line)
        if r.get("event") != "step":
            continue
        c = {int(k): v for k, v in r["chosen"].items()}
        L = np.array(sorted(c)); w = np.array([c[l] for l in L], dtype=float); cw = np.cumsum(w) / w.sum()
        q = lambda f: L[np.searchsorted(cw, f - 1e-12)]
        rows.append({"step": r["step"], "median": q(0.5), "q25": q(0.25), "q75": q(0.75),
                     "op15": w[L >= 15].sum() / w.sum()})
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})


def base_axes(ax, yticks):
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.axhspan(10.5, 14.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.set_xlim(0, 101); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(10.4, 20.6); ax.set_yticks(yticks)
    ax.grid(axis="y", color=ds.GRID, lw=0.6); ax.set_axisbelow(True)


def step(ax, y, **kw):
    x = np.arange(len(y) + 1)
    ax.step(x, np.append(y, y[-1]), where="post", solid_capstyle="butt", **kw)


def spread_labels(items, gap=0.95):
    """items: [(y, text)] -> y positions nudged apart by >= gap (levels), order kept."""
    items = sorted(items, key=lambda t: t[0]); ys = [t[0] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - 20.6
    if over > 0:
        ys = [y - over for y in ys]
    return [(y, t) for y, (_, t) in zip(ys, items)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["panels", "single"], default="panels")
    ap.add_argument("--placeholder", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    thr = {arm: threshold_levels(run) for arm, run in THR.items()}
    logs = {k: (a.placeholder / f"{k}.jsonl" if a.placeholder else REPO / f"results/stage1/{run}/sampler_log.jsonl")
            for k, (run, _) in BANDITS.items()}
    bq = {k: batch_quantiles(p) for k, p in logs.items() if p.exists()}
    style()
    W = 3.3
    if a.layout == "single":
        H = 2.15
        fig, ax = plt.subplots(figsize=(W, H), dpi=300, facecolor=ds.SURF)
        ax.set_position([0.36 / W, 0.36 / H, 1.62 / W, 1.72 / H])
        base_axes(ax, range(11, 21))
        labels = []
        for arm, off in (("tau1", 0.05), ("tau3", -0.05)):
            step(ax, thr[arm] + off, color=ds.COLOR[arm], lw=1.3, zorder=3)
            labels.append((thr[arm][-1], (f"{ds.LABEL[arm]} → op {int(thr[arm][-1])}", ds.INK)))
        for k, d in bq.items():
            step(ax, d["median"].to_numpy(float), color=PURPLE, lw=1.3, ls=DASH[k], zorder=4)
            labels.append((d["median"].iloc[-1], (f"{BANDITS[k][1]} → op {int(d['median'].iloc[-1])}", ds.INK)))
        for y, (t, c) in spread_labels(labels):
            ax.text(103, y, t, ha="left", va="center", fontsize=FS - 0.5, color=c, fontweight="bold", clip_on=False)
        ax.set_xlabel("training step", labelpad=2); ax.set_ylabel("level trained (op)", labelpad=3)
        axes = [ax]
    else:
        H = 3.9
        fig = plt.figure(figsize=(W, H), dpi=300, facecolor=ds.SURF)
        left, width, top, ph, gap = 0.36, 1.86, 0.08, 1.02, 0.14
        axes = []
        for i, (k, (run, name)) in enumerate(BANDITS.items()):
            ax = fig.add_axes([left / W, (H - top - ph - i * (ph + gap)) / H, width / W, ph / H])
            base_axes(ax, [11, 14, 17, 20]); axes.append(ax)
            for arm, off in (("tau1", 0.05), ("tau3", -0.05)):
                step(ax, thr[arm] + off, color=ds.COLOR[arm], lw=1.0, zorder=3)
            ax.text(2, 19.9, name, ha="left", va="center", fontsize=FS, color=ds.INK, fontweight="bold")
            labels = [(thr["tau1"][-1], ds.LABEL["tau1"]), (thr["tau3"][-1], ds.LABEL["tau3"])]
            if k in bq:
                d = bq[k]; x = np.arange(len(d) + 1)
                ax.fill_between(x, np.append(d.q25, d.q25.iloc[-1]) - 0.5, np.append(d.q75, d.q75.iloc[-1]) + 0.5,
                                step="post", color=PURPLE, alpha=0.16, lw=0, zorder=2)
                med = d["median"].to_numpy(float).copy()
                below = (d.q25 < 11).to_numpy()            # > 1/4 of the batch under op 11: median not on this axis
                med[below] = np.nan
                step(ax, med, color=PURPLE, lw=1.6, zorder=4)
                if below[:25].all():
                    ax.text(2, 18.6, "steps 0–24: uniform over op 2–20", ha="left", va="center", fontsize=FS - 1,
                            color=ds.INK2)
                end = d.iloc[-10:]
                labels.append((d["median"].iloc[-1], f"op {int(end.q25.min())}–{int(end.q75.max())}"
                               if end.q75.max() > end.q25.min() else f"op {int(d['median'].iloc[-1])}"))
            for y, t in spread_labels(labels, gap=1.25):
                bold = not t.startswith("τ")
                ax.text(103, y, t, ha="left", va="center", fontsize=FS - 0.5, clip_on=False,
                        color=ds.INK if bold else ds.INK2, fontweight="bold" if bold else "normal")
            if i < len(BANDITS) - 1:
                ax.set_xticklabels([])
        axes[-1].set_xlabel("training step", labelpad=2)
        fig.text(0.08 / W, (H - top - 1.5 * ph - gap) / H, "level trained (op)", rotation=90, ha="center",
                 va="center", fontsize=FS, color=ds.INK)
    if a.placeholder:
        fig.text(0.5, 0.5, "PLACEHOLDER (mock logs)", ha="center", va="center", fontsize=14, color="#d1242f",
                 alpha=0.35, rotation=20)
    ds.assert_inside(fig)
    out = a.out or ds.OUT / f"staircase_bandits_{a.layout}.png"
    fig.savefig(out, facecolor=ds.SURF)
    if not a.placeholder:
        fig.savefig(out.with_suffix(".pdf"), facecolor=ds.SURF)
    print(out)


if __name__ == "__main__":
    main()
