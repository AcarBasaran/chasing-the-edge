"""Slide 4, "Why the edge matters": at step 0, which levels give GRPO anything to learn from (column B, A faded).

A group of 6 answers teaches nothing when all 6 get the same reward. Per level: the per-problem unbiased estimate of
1 - p^6 - (1-p)^6 (C(c,6)/C(n,6) for p^6), averaged over problems, from the base model's per-problem counts under
the TRAINING reward (c_train). Same estimator as eval/informative_fraction.py (whose T=0.7 column-A numbers this
reproduces exactly).
  column B: results/per_problem_fixed/base.csv   (fixed grader)
  column A: results/base_per_problem.csv          (paper's grader)
Both are the SAME base-model answers (Gate-1 eval: T=0.7, 128 answers per problem, split "val" = 200 problems per
level, op 2-20; configs/gate1_base_eval.yaml), graded two ways: c_answer agrees on all 3,800 rows (checked below).

    cd eval && $EDGE_PY deck_s04_why_the_edge_matters.py   -> results/deck/s04_why_the_edge_matters.png / .pdf
"""
from __future__ import annotations

import pandas as pd

import deck_style as ds
from informative_fraction import per_problem_frac

G = 6
BAND = (11, 14)
LINE = ds.INK


def by_level(path) -> tuple[pd.DataFrame, pd.Series]:
    d = pd.read_csv(path)
    d = d[d.split == "val"].copy()
    d["f"] = [per_problem_frac(n, c, G) for n, c in zip(d.n, d.c_train)]
    return d, d.groupby("op").f.mean() * 100


def main() -> None:
    db, fb = by_level(ds.REPO / "results/per_problem_fixed/base.csv")
    da, fa = by_level(ds.A_BASE)
    m = db.merge(da, on="uid", suffixes=("_b", "_a"), validate="1:1")
    assert len(m) == len(db) == 3800 and (m.c_answer_b == m.c_answer_a).all() and (m.n_b == 128).all(), \
        "column A and B base files are not the same answers"
    assert db.groupby("op").size().eq(200).all()

    fig, ax = ds.figure()
    ax.axvspan(BAND[0] - 0.5, BAND[1] + 0.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(sum(BAND) / 2, 49, "paper's band (op 11–14)", ha="center", va="top", fontsize=17, color=ds.INK)
    ax.grid(axis="y", color=ds.GRID, lw=1.0, zorder=0)
    ax.plot(fa.index, fa.values, color=LINE, alpha=ds.A_ALPHA, lw=2.5, marker="o", ms=7, zorder=2)
    ax.plot(fb.index, fb.values, color=LINE, lw=3.5, marker="o", ms=9, zorder=3,
            markeredgecolor=ds.SURF, markeredgewidth=1.5)

    # direct labels: the two curves, then column B's values on and next to the band
    ax.text(5.3, 34, "column A (paper's grader)", ha="center", va="bottom", fontsize=17, color=ds.MUTED)
    ax.text(8.4, 18.5, "column B\n(fixed grader)", ha="center", va="bottom", fontsize=18, color=ds.INK,
            fontweight="bold", linespacing=1.2)
    for op, dx, dy, ha, va in [(10, 8, -6, "left", "top"), (11, 8, -6, "left", "top"), (12, 0, 10, "center", "bottom"),
                               (13, 9, 6, "left", "bottom"), (14, 6, 8, "left", "bottom")]:
        v = fb[op]
        ax.annotate(f"{v:.0f}%", (op, v), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=19, fontweight="bold", color=ds.INK)

    ax.set_xlim(1.5, 20.5)
    ax.set_ylim(-2, 50)
    ax.set_xticks(range(2, 21, 2))
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("difficulty (operations)")
    ax.set_ylabel("groups of 6 that teach something (%)")
    ds.title(ax, "At step 0, only a few levels teach much", "A and B",
             sub="Share of groups of 6 answers that are not all equal (all right or all wrong teaches nothing)")
    ds.footer(fig,
             "Base model before RL at T = 0.7 (evaluation setting; RL samples at T = 1.0), 200 problems per level, "
             "128 answers each,\ngraded with the training reward. Per-problem estimate of 1 − p⁶ − (1 − p)⁶, averaged "
             "over problems. Column A faded.")
    out = ds.save(fig, "s04_why_the_edge_matters", footer_room=0.085)
    print("level | B % | A % | B p_train | A p_train")
    for op in fb.index:
        pb = db[db.op == op].c_train.sum() / db[db.op == op].n.sum()
        pa = da[da.op == op].c_train.sum() / da[da.op == op].n.sum()
        print(f"{op:>5} | {fb[op]:5.1f} | {fa[op]:5.1f} | {pb:.4f} | {pa:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
