"""Final report version of Figure 3 with the bandit panels: where each sampler trained, column B, seed 0, ONE column
of the course template (3.3 in wide, 7 pt text at print size). New script; eval/report_s09_staircase.py (top panel's
original, whose sampler logs were lost with scratch) and eval/report_staircase_bandits.py (bandit panels, prototype
names "bandit-exp3(-cap)") are left as they are.

Top panel: the submitted Figure 3, redrawn from results/staircase_B_levels.csv (recovered from the published PDF's
vector paths by eval/staircase_recover.py); the three threshold lines are first checked step by step against
results/stall_law_segments_fixed.csv. The window is drawn at its centre level k (it trains k-1, k, k+1 at
25/50/25 %), with the submitted figure's small vertical offsets and end labels.
Bandit panels (old, uncapped, capped bandit, from results/stage1/<run>/sampler_log.jsonl): a sampler that spreads its
batch has no single level trained, so each step shows the batch's median level (thick step line) and interquartile
range (band, +-0.5 level). Where more than a quarter of the batch is below op 11 (the old bandit's uniform first
quarter) the median is off this axis and is not drawn. tau=0.1 and tau=0.3 are repeated thin for reference. End
label: the levels between the lowest lower quartile and the highest upper quartile over steps 90-99.
Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/report_s09_staircase_bandits.py   ->  results/deck/s09_staircase_bandits_column.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

FS = 7.0
REPO = Path(__file__).resolve().parents[1]
T = 100
ONE_LEVEL = ["tau5", "tau3", "tau1", "window"]
RUN = {"tau1": "threshold_tau1_fixedreward_s0", "tau3": "threshold_tau3_s0_fixedreward",
       "tau5": "threshold_tau5_s0_fixedreward", "window": "window_next_fixedreward_s0"}
OFFSET = {"window": 0.15, "tau1": 0.05, "tau3": -0.05, "tau5": -0.15}      # as eval/deck_s09_staircase.py
BANDITS = [("bandit_fixedreward_s0", "old bandit"), ("bandit_exp3_fixedreward_s0", "uncapped bandit"),
           ("bandit_exp3_cap_fixedreward_s0", "capped bandit")]
PURPLE = ds.COLOR["bandit"]


def one_level() -> dict[str, np.ndarray]:
    s = pd.read_csv(REPO / "results/staircase_B_levels.csv")
    seg = pd.read_csv(REPO / "results/stall_law_segments_fixed.csv")
    out = {}
    for arm, run in RUN.items():
        x = s[s.run == run].sort_values("step")
        assert x.step.tolist() == list(range(T)), run
        out[arm] = x.level.to_numpy(float)
        if arm != "window":                    # threshold lines must equal the stall-law segments step for step
            lv = np.full(T, np.nan)
            for r in seg[seg.run == run].itertuples():
                lv[r.first_step:r.first_step + r.steps] = r.level
            assert np.array_equal(lv, out[arm]), run
    return out


def batch_quantiles(run: str) -> pd.DataFrame:
    rows = []
    for line in open(REPO / "results/stage1" / run / "sampler_log.jsonl"):
        r = json.loads(line)
        if r.get("event") != "step":            # every step is a 1,024-prompt batch (old bandit's probes inside it)
            continue
        c = {int(k): v for k, v in r["chosen"].items()}
        L = np.array(sorted(c))
        w = np.array([c[l] for l in L], dtype=float)
        cw = np.cumsum(w) / w.sum()
        q = lambda f: L[np.searchsorted(cw, f - 1e-12)]  # noqa: E731
        rows.append({"step": r["step"], "median": q(0.5), "q25": q(0.25), "q75": q(0.75)})
    d = pd.DataFrame(rows)
    assert d.step.tolist() == list(range(T)), run
    return d


def step(ax, y, **kw):
    x = np.arange(len(y) + 1)
    ax.step(x, np.append(y, y[-1]), where="post", solid_capstyle="butt", **kw)


def base_axes(ax, yticks):
    ax.set_facecolor(ds.SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=2.5)
    ax.axhspan(10.5, 14.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.set_xlim(0, 101)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(10.4, 20.6)
    ax.set_yticks(yticks)
    ax.grid(axis="y", color=ds.GRID, lw=0.6)
    ax.set_axisbelow(True)


def spread(items, gap):
    """[(y, text, bold)] -> y nudged apart by >= gap, kept inside 10.6-20.6."""
    items = sorted(items, key=lambda t: t[0])
    ys = [t[0] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - 20.6
    if over > 0:
        ys = [y - over for y in ys]
    return [(y, t, b) for y, (_, t, b) in zip(ys, items)]


def main():
    lv = one_level()
    bq = {run: batch_quantiles(run) for run, _ in BANDITS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": ds.MUTED,
                         "axes.linewidth": 0.6, "xtick.color": ds.INK2, "ytick.color": ds.INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": ds.INK,
                         "axes.labelsize": FS})
    W, H = 3.3, 4.05
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor=ds.SURF)
    left, width = 0.36, 1.80
    top_h, bh, gap, bgap, bottom = 1.42, 0.62, 0.17, 0.09, 0.33

    # top panel: the four one-level arms (the submitted Figure 3)
    y0 = H - 0.05 - top_h
    ax = fig.add_axes([left / W, y0 / H, width / W, top_h / H])
    base_axes(ax, range(11, 21))
    ax.text(97, 11.0, "paper's fixed band", ha="right", va="center", fontsize=FS, color=ds.INK)
    for arm in ONE_LEVEL:
        step(ax, lv[arm] + OFFSET[arm], color=ds.COLOR[arm], lw=1.3, zorder=3)
        end = int(lv[arm][-1])
        name = f"op {end - 1}–{end}" if arm == "window" and end == 20 else f"op {end}"
        ax.text(103, end + OFFSET[arm], f"{ds.LABEL[arm]} → {name}", ha="left", va="center", fontsize=FS,
                color=ds.INK, fontweight="bold", clip_on=False)
    ax.set_xticklabels([])
    axes = [ax]

    # bandit panels
    for i, (run, name) in enumerate(BANDITS):
        yb = y0 - gap - bh - i * (bh + bgap)
        ax = fig.add_axes([left / W, yb / H, width / W, bh / H])
        base_axes(ax, [11, 14, 17, 20])
        axes.append(ax)
        for arm in ("tau1", "tau3"):
            step(ax, lv[arm] + OFFSET[arm], color=ds.COLOR[arm], lw=0.8, zorder=3)
        ax.text(2, 19.7, name, ha="left", va="center", fontsize=FS, color=ds.INK, fontweight="bold")
        d = bq[run]
        x = np.arange(T + 1)
        ax.fill_between(x, np.append(d.q25, d.q25.iloc[-1]) - 0.5, np.append(d.q75, d.q75.iloc[-1]) + 0.5,
                        step="post", color=PURPLE, alpha=0.16, lw=0, zorder=2)
        med = d["median"].to_numpy(float).copy()
        below = (d.q25 < 11).to_numpy()
        med[below] = np.nan
        step(ax, med, color=PURPLE, lw=1.5, zorder=4)
        if below[:25].all():
            # in the free strip between the median (op 13-14 + band) and tau=0.3 (op 16)
            ax.text(28, 15.25, "steps 0–24: uniform over op 2–20", ha="left", va="center", fontsize=FS - 1.5,
                    color=ds.INK2)
        e = d.iloc[-10:]
        lo, hi = int(e.q25.min()), int(e.q75.max())
        labels = [(lv["tau1"][-1], ds.LABEL["tau1"], False), (lv["tau3"][-1], ds.LABEL["tau3"], False),
                  (float(d["median"].iloc[-1]), f"op {lo}–{hi}" if hi > lo else f"op {lo}", True)]
        for y, t, b in spread(labels, gap=1.9):
            ax.text(103, y, t, ha="left", va="center", fontsize=FS - 0.5, clip_on=False,
                    color=ds.INK if b else ds.INK2, fontweight="bold" if b else "normal")
        if i < len(BANDITS) - 1:
            ax.set_xticklabels([])
    axes[-1].set_xlabel("training step", labelpad=2)
    fig.text(0.07 / W, (bottom + (H - 0.05 - bottom) / 2) / H, "level trained (op)", rotation=90, ha="center",
             va="center", fontsize=FS, color=ds.INK)
    ds.assert_inside(fig)
    for ext in ("png", "pdf"):
        fig.savefig(ds.OUT / f"s09_staircase_bandits_column.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s09_staircase_bandits_column.png")
    for run, name in BANDITS:
        e = bq[run].iloc[-10:]
        print(f"{name}: end median op {bq[run]['median'].iloc[-1]}, IQR over steps 90-99 op {e.q25.min()}-{e.q75.max()}")


if __name__ == "__main__":
    main()
