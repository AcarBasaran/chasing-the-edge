"""Deck figure: reach vs reliability, column B (fixed reward + fixed grader), one dot per arm.

x = hard newly solved (problems the base model solved 0/128 times; it solves none of the 204 hard problems)
y = medium pass@1 (op 11-14, fixed grader)
Seed-noise yardstick = the widest 3-seed spread of any column-A arm (column B has one seed per arm).
Arms whose results are not in yet are skipped, so this can be rerun when the matched control lands.

    $EDGE_PY eval/plot_tradeoff.py   ->  results/tradeoff_slide.{png,pdf}, results/tradeoff_points.csv
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PINS = [Path("/scratch/ebasaran22/chasing-the-edge/code/d7ab4b5/results/per_problem_fixed"),
        Path("/scratch/ebasaran22/chasing-the-edge/code/62470e3/results/per_problem_fixed"),
        REPO / "results/per_problem_fixed"]
A_DIR, A_BASE = REPO / "results/per_problem", REPO / "results/base_per_problem.csv"

INK, INK2, MUTED = "#1f2328", "#57606a", "#8c959f"
GRID, SURF = "#e6e8eb", "#ffffff"
BAND = "#2a78d6"   # the fixed band's colour everywhere in the deck (eval/runs_io.py METHOD_COLOR)

# label, run, (name dx, dy), (value dx, dy) in points, ha. dy > 0: text above the dot; dy < 0: below.
ARMS = [("paper's fixed band\n(op 11–14)", "fixed_band_fixedreward_s0", (18, 4), (18, -6), "left"),
        ("τ = 0.5", "threshold_tau5_s0_fixedreward", (0, 38), (0, 16), "center"),
        ("τ = 0.3", "threshold_tau3_s0_fixedreward", (0, 38), (0, 16), "center"),
        ("uniform 2–20", "uniform_s0_fixedreward", (0, -18), (0, -50), "center"),
        ("control (uniform 11–19)", "uniform_11_19_fixedreward_s0", (-18, 4), (-18, -6), "right"),
        ("τ = 0.1", "threshold_tau1_fixedreward_s0", (-18, 4), (-18, -6), "right"),
        ("window", "window_next_fixedreward_s0", (0, -18), (0, -50), "center")]


def find(run):
    for d in PINS:
        if (d / f"{run}.csv").exists():
            return d
    return None


def point(d, run):
    df = pd.read_csv(d / f"{run}.csv")
    base = pd.read_csv(d / "base.csv")[["split", "uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    df = df.merge(base, on=["split", "uid"], how="left", validate="1:1")
    h, m = df[df.split == "test_hard"], df[df.split == "test_medium"]
    assert (h.c_base == 0).all(), "base solves a hard problem: newly solved != pass@128"
    return int((h.c_eval > 0).sum()), 100 * (m.c_eval / m.n).mean(), len(h)


def seed_spread():
    """Widest newly-solved and medium-pass@1 spread across seeds of any column-A arm with 3 seeds."""
    base = pd.read_csv(A_BASE)[["split", "uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    dx = dy = 0.0
    for arm in ["threshold_tau1", "uniform_11_17", "uniform"]:
        xs, ys = [], []
        for s in range(3):
            df = pd.read_csv(A_DIR / f"{arm}_s{s}.csv").merge(base, on=["split", "uid"], how="left")
            h, m = df[df.split == "test_hard"], df[df.split == "test_medium"]
            xs.append(int(((h.c_base == 0) & (h.c_eval > 0)).sum())); ys.append(100 * (m.c_eval / m.n).mean())
        dx, dy = max(dx, max(xs) - min(xs)), max(dy, max(ys) - min(ys))
    return dx, dy


def main():
    rows = []
    for label, run, off, voff, ha in ARMS:
        d = find(run)
        if d is None:
            print(f"skip (not in yet): {run}")
            continue
        x, y, n = point(d, run)
        rows.append(dict(label=label, run=run, newly=x, med_p1=y, n_hard=n, off=off, voff=voff, ha=ha))
    t = pd.DataFrame(rows)
    sx, sy = seed_spread()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.edgecolor": MUTED,
                         "axes.linewidth": 1.0, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150, facecolor=SURF)
    ax.set_facecolor(SURF)

    for r in t.itertuples():
        band = r.run.startswith("fixed_band")
        if band:
            ax.scatter(r.newly, r.med_p1, s=420, marker="s", facecolor=SURF, edgecolor=BAND, linewidth=3.5, zorder=4)
            ax.scatter(r.newly, r.med_p1, s=90, marker="s", color=BAND, zorder=5)
        else:
            ax.scatter(r.newly, r.med_p1, s=220, color=INK, edgecolor=SURF, linewidth=2, zorder=4)
        ax.annotate(r.label, (r.newly, r.med_p1), xytext=r.off, textcoords="offset points", ha=r.ha,
                    va="bottom" if r.off[1] > 0 else "top", fontsize=21, color=INK,
                    fontweight="bold" if band else "normal", linespacing=1.1, zorder=6)
        ax.annotate(f"{r.newly} solved · {r.med_p1:.1f}%", (r.newly, r.med_p1), xytext=r.voff,
                    textcoords="offset points", ha=r.ha, va="bottom" if r.voff[1] > 0 else "top",
                    fontsize=15, color=INK2, zorder=6)

    # the two trades that make the knee: tau=0.5 -> 0.3 and tau=0.3 -> 0.1 (only when all three are in)
    P = {r.run: (r.newly, r.med_p1) for r in t.itertuples()}
    t5, t3, t1 = (P.get(k) for k in ["threshold_tau5_s0_fixedreward", "threshold_tau3_s0_fixedreward",
                                      "threshold_tau1_fixedreward_s0"])
    if t5 and t3 and t1:
        for (xa, ya), (xb, yb), dx, dy, ha, va in [(t5, t3, -20, -12, "center", "top"),
                                                   (t3, t1, 14, 0, "left", "center")]:
            ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6,
                        linestyle=(0, (4, 3)), shrinkA=11, shrinkB=11), zorder=3)
            ax.annotate(f"{xb - xa:+d} problems\n{yb - ya:+.1f} points".replace("-", "\u2212"), ((xa + xb) / 2, (ya + yb) / 2),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=15,
                        color=INK2, linespacing=1.15, zorder=6)

    # "better" corner cue
    ax.annotate("", xy=(129.3, 75.9), xytext=(124.0, 74.9),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text(123.4, 74.9, "better on both", fontsize=16, color=INK2, ha="right", va="center")

    # seed-noise yardstick (column A spread; column B has one seed per arm)
    x0, y0 = 62, 64.0
    ax.plot([x0, x0 + sx], [y0, y0], color=INK2, lw=2.2, solid_capstyle="butt")
    ax.plot([x0, x0], [y0, y0 + sy], color=INK2, lw=2.2, solid_capstyle="butt")
    ax.text(x0 + sx + 1.2, y0 + 0.05, f"seed spread in column A (3 seeds):\n{sx:.0f} problems wide, "
            f"{sy:.1f} points tall", fontsize=14, color=INK2, va="bottom", ha="left", linespacing=1.2)

    ax.set_xlim(52, 130)
    ax.set_ylim(63.0, 76.2)
    ax.set_xlabel("reach: hard problems newly solved (of 204; the base model solves none)", fontsize=18,
                  color=INK, labelpad=10)
    ax.set_ylabel("reliability: medium pass@1 (%)", fontsize=18, color=INK, labelpad=10)
    ax.tick_params(labelsize=17, length=0, pad=8)
    ax.grid(color=GRID, lw=1.0, zorder=0)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    ax.set_title("Reach against reliability, column B", fontsize=24, color=INK, loc="left", pad=14,
                 fontweight="bold")
    fig.text(0.012, 0.012, "Column B = fixed reward + fixed grader. One seed per arm. τ = 0.3 was the best "
             "balance in this run; we picked it after seeing the results.", fontsize=13, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = REPO / "results"
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"tradeoff_slide.{ext}", facecolor=SURF)
    t.drop(columns=["off", "voff", "ha"]).assign(seed_spread_x=sx, seed_spread_y=round(sy, 2)).to_csv(
        out / "tradeoff_points.csv", index=False)
    print(t[["run", "newly", "med_p1"]].to_string(index=False), f"\nyardstick {sx} problems, {sy:.2f} pts")


if __name__ == "__main__":
    main()
