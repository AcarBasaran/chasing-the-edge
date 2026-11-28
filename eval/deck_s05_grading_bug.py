"""Slide 5, "The grading bug": the paper's grader rejects correct equation answers; the fixed grader does not.

Data: results/deck/relabel_check.csv, written by
    sbatch --wait slurm/run_cpu.sbatch '$EDGE_PY eval/relabel_check.py --out results/deck/relabel_check.csv'
Every gold test solution gets its variable letters renamed consistently (4 copies each; still fully correct) and is
graded with the paper's (upstream) parser and the fixed one (eval/parser_fix.py). Plotted: share accepted under the
EVAL criterion (relabelled_eval_ok; the training criterion gives identical numbers in this check).
Footnote numbers (2 of 200 / 194, training reward): docs/results_fixed_reward.md §5, docs/progress_report.md §5.2.

    cd eval && $EDGE_PY deck_s05_grading_bug.py        -> results/deck/s05_grading_bug.png / .pdf
"""
from __future__ import annotations

import pandas as pd

import deck_style as ds

NF_C, EQ_C = "#57606a", "#d9480f"   # normal = neutral reference, equation = accent (CVD dE 12.3 protan, 23.7 normal)


def keep_title_out_of_wspace(ax) -> None:
    """The deck title (ds.title) belongs to the left panel but spans both; without this, tight_layout widens the
    gap between the panels to fit it. An invisible right-hand title of the same size keeps the vertical room."""
    ax._left_title.set_in_layout(False)
    for t in ax.texts:
        if t.get_position() == (0, 1.02):       # ds.title's subtitle
            t.set_in_layout(False)
    ax.set_title("Ag", loc="right", fontsize=24, fontweight="bold", pad=40, alpha=0)


def main() -> None:
    d = pd.read_csv(ds.OUT / "relabel_check.csv")
    assert (d.gold_ok == 1.0).all(), "a gold solution failed its own grading"
    assert (d.relabelled_eval_ok == d.relabelled_train_ok).all()
    acc = {(p, m): g.set_index("op").relabelled_eval_ok * 100 for (p, m), g in d.groupby(["parser", "mode"])}
    eq_up = acc[("upstream", "forwardreverse")]
    for k in [("upstream", "normalforward"), ("fixed", "normalforward"), ("fixed", "forwardreverse")]:
        assert (acc[k] == 100).all(), k
    n_problems = len(ds.modes())   # unique test problems (the medium-50 subset is graded twice by the script)

    fig, (axl, axr) = ds.figure(ncols=2, sharey=True, gridspec_kw={"width_ratios": [2.1, 1.1]})
    ops = list(eq_up.index)
    for ax in (axl, axr):
        ax.set_ylim(-4, 122)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=ds.GRID, lw=1.0, zorder=0)
        ax.set_xlim(1.3, 20.7)
    axl.set_xlabel("difficulty (operations)")
    axl.set_ylabel("correct solutions accepted (%)")
    axl.set_xticks([2, 5, 8, 11, 14, 17, 20])
    axr.set_xticks([2, 11, 20])

    # left: the paper's grader (column A)
    axl.plot(ops, acc[("upstream", "normalforward")], color=NF_C, lw=3, zorder=3, solid_capstyle="round")
    axl.plot(ops, eq_up, color=EQ_C, lw=3.5, marker="o", ms=8, zorder=4, solid_capstyle="round",
             markeredgecolor=ds.SURF, markeredgewidth=1.5)
    axl.text(20.5, 95, "normal problems", ha="right", va="top", fontsize=18, color=ds.INK)
    axl.text(10.45, 33, "equation problems", ha="left", va="bottom", fontsize=18, color=ds.INK)
    for op, dx, dy, ha in [(8, -12, -6, "right"), (17, 0, 40, "center")]:
        v = eq_up[op]
        axl.annotate(f"{v:.0f}%", (op, v), xytext=(dx, dy), textcoords="offset points", ha=ha,
                     va="top" if dy < 0 else "bottom", fontsize=20, fontweight="bold", color=ds.INK)
    axl.text(1.5, 116, "Paper's grader (column A)", fontsize=19, fontweight="bold", color=ds.INK, va="top")

    # right: the fixed grader (column B); both lines sit at 100%, drawn dashed over solid so both show
    axr.plot(ops, acc[("fixed", "normalforward")], color=NF_C, lw=3.5, zorder=3, solid_capstyle="butt")
    axr.plot(ops, acc[("fixed", "forwardreverse")], color=EQ_C, lw=3.5, ls=(0, (2.2, 2.2)), zorder=4)
    axr.text(11, 92, "normal and equation:\n100% at every level", ha="center", va="top", fontsize=18,
             color=ds.INK, linespacing=1.25)
    axr.text(1.5, 116, "Fixed grader (column B)", fontsize=19, fontweight="bold", color=ds.INK, va="top")
    axr.tick_params(axis="y", labelleft=False)

    ds.title(axl, "The paper's grader fails correct equations", "A and B",
             sub="Every correct test solution, its variable letters renamed consistently: share each grader accepts")
    keep_title_out_of_wspace(axl)
    ds.footer(fig,
             f"{n_problems:,} gold test solutions, about half of them equation problems; letters renamed 4–8 times "
             "each.\nIn training, the paper's reward credited 2 of 200 correct equation answers; the fixed reward, 194.")
    out = ds.save(fig, "s05_grading_bug", footer_room=0.085)
    print("equation, paper's grader:", " ".join(f"op{o} {v:.1f}" for o, v in eq_up.items()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
