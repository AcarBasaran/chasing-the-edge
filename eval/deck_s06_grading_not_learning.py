"""Slide 6: "Fixing it changes the grading, not the learning" (columns A and B, fixed band only).

Paired dots per measure on one 0-100% scale: column A (paper's reward + grader) faded, column B (fixed reward +
grader) solid. Top group = grader-independent measures (normal problems, which both graders score identically,
and final-answer accuracy on equation problems, which uses no grader); bottom group = what the grade says.

    cd eval && $EDGE_PY deck_s06_grading_not_learning.py      -> results/deck/s06_grading_not_learning.png/.pdf
"""
from __future__ import annotations

import deck_style as ds


def measures() -> list[tuple]:
    """(group, label, sublabel, x_A %, x_B %, text_A, text_B), computed from the per-problem files."""
    out = {}
    for col in "AB":
        df = ds.per_problem(col, "fixed_band")
        h, m, e = (df[df.split == s] for s in ["test_hard", "test_medium", "test_easy"])
        new = (h.c_base == 0) & (h.c_eval > 0)
        nf, eq = h["mode"] == "NF", h["mode"] == "EQ"
        out[col] = {
            "nf_new": (int((new & nf).sum()), int(nf.sum())),
            "eq_ans": (h[eq].c_answer / h[eq].n).mean(),
            "new": (int(new.sum()), len(h)),
            "med": (m.c_eval / m.n).mean(),
            "easy": (e.c_eval / e.n).mean(),
        }
    a, b = out["A"], out["B"]
    pct = lambda c: 100 * c[0] / c[1]  # noqa: E731
    rows = [
        ("learned", "Normal problems newly solved", f"hard; graders agree on these (of {a['nf_new'][1]})",
         pct(a["nf_new"]), pct(b["nf_new"]), f"{a['nf_new'][0]}", f"{b['nf_new'][0]}"),
        ("learned", "Equation problems: final answer right", "hard; pass@1 of the answer alone, no grader",
         100 * a["eq_ans"], 100 * b["eq_ans"], f"{a['eq_ans']:.3f}", f"{b['eq_ans']:.3f}"),
        ("grade", "All problems newly solved", f"hard (op 15–20, of {a['new'][1]})",
         pct(a["new"]), pct(b["new"]), f"{a['new'][0]}", f"{b['new'][0]}"),
        ("grade", "Medium pass@1", "op 11–14, the band's own levels",
         100 * a["med"], 100 * b["med"], f"{a['med']:.3f}", f"{b['med']:.3f}"),
        ("grade", "Easy pass@1", "op 2–10",
         100 * a["easy"], 100 * b["easy"], f"{a['easy']:.3f}", f"{b['easy']:.3f}"),
    ]
    return rows


def main() -> None:
    rows = measures()
    for r in rows:
        print(f"{r[1]:40s} A {r[5]:>6s}  B {r[6]:>6s}   ({r[3]:.1f}% -> {r[4]:.1f}%)")

    c = ds.COLOR["fixed_band"]
    fig, ax = ds.figure()
    X0, XV = -82, 130           # left edge of row labels; centre of the "A -> B" value column (dots on 0-100)
    ax.set_xlim(X0 - 1, 156)

    # y layout (top to bottom): header, 2 rows, gap, header, 3 rows
    y_head = {"learned": 0.0, "grade": 3.2}
    y_row = [1.0, 2.05, 4.15, 5.2, 6.25]
    ax.set_ylim(7.05, -0.75)

    # recessive vertical grid over the dot region only, with its own tick labels
    for x in (0, 25, 50, 75, 100):
        ax.plot([x, x], [0.45, 6.7], color=ds.GRID, lw=1.0, zorder=0)
        ax.text(x, 6.95, f"{x}%", ha="center", va="center", fontsize=16, color=ds.INK2)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)

    # group headers + the background band that sets the grader-independent group apart
    ax.axhspan(-0.55, 2.6, xmin=0, xmax=1, color="#f3f5f7", zorder=-1, lw=0)
    ax.text(X0, y_head["learned"], "What the model learned: graded the same in both columns", fontsize=19,
            color=ds.INK, weight="bold", va="center", ha="left")
    ax.text(X0, y_head["grade"], "What the grade says", fontsize=19, color=ds.INK, weight="bold", va="center",
            ha="left")
    ax.text(XV, y_head["learned"], "A → B", fontsize=18, color=ds.INK2, va="center", ha="center")

    for (grp, lab, sub, xa, xb, ta, tb), y in zip(rows, y_row):
        ax.text(X0 + 2, y - 0.17, lab, fontsize=18, color=ds.INK, va="center", ha="left")
        ax.text(X0 + 2, y + 0.25, sub, fontsize=14, color=ds.INK2, va="center", ha="left")
        ax.plot([xa, xb], [y, y], color=ds.MUTED, lw=2.5, zorder=1, solid_capstyle="butt")
        ax.scatter([xa], [y], s=330, color=c, alpha=ds.A_ALPHA, zorder=2, lw=0)
        ax.scatter([xb], [y], s=330, color=c, zorder=3, lw=0)
        big = grp == "grade"
        ax.text(XV, y, f"{ta} → {tb}", fontsize=19, color=ds.INK, va="center", ha="center",
                weight="bold" if big else "normal")

    # direct labels for the two columns, beside the dots on the row where they sit far apart
    ym, xa, xb = y_row[3], rows[3][3], rows[3][4]
    ax.text(xa - 3.8, ym, "column A", fontsize=16, color=ds.INK2, ha="right", va="center")
    ax.text(xb + 3.8, ym, "column B", fontsize=16, color=ds.INK, ha="left", va="center", weight="bold")

    ds.title(ax, "Fixing it changes the grading, not the learning", "A and B",
             sub="The paper's fixed band (op 11–14), trained and graded with the paper's grader (A) or the fixed one (B)")
    ds.footer(fig, "Hard = op 15–20 (204 problems: 105 normal, 99 equation). Newly solved = base model 0 of 128 tries, "
                   "trained model at least 1 of 128.\nOne seed per column. Column A's 48 matches the paper's released "
                   "model (48 newly solved).")
    print("wrote", ds.save(fig, "s06_grading_not_learning", footer_room=0.075))


if __name__ == "__main__":
    main()
