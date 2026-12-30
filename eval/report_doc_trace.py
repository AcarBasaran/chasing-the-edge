"""Trace to result files the final report's numbers that PROVENANCE.md (2026-12-30) could trace only to a doc.

1. Appendix A, "0.8% / 47% / 19.9%": the hard-set answers of column A's tau=0.1 (seed 0) on EQUATION problems; share
   of all answers (sum c / sum n) that pass the paper's parser (results/per_problem/, the column-A grader), that have
   the right final answer (c_answer), and that pass the fixed parser (results/per_problem_hybrid/: the same answers
   re-graded with the fixed scorer, commit ceff819). Problem type from data/testsets (deck_style.modes()).
2. Section 5.2, the fixed band's (column B) training success over its last 10 steps at op 11-14 and the share of its
   groups there that give no gradient: the sampler log they came from was deleted with scratch on 2026-12-23, but
   the committed figure results/deck/s07_edge_above_band.pdf (eval/deck_s07_edge_above_band.py) prints them as text
   (end labels: mean of the last 10 steps, two decimals; "x% of groups teach nothing"). Read back here from the PDF.

Not traceable to a result file: "2 of 200 vs 194" (training reward on 200 equation answers with the right final
answer, threshold_tau1_s0 step-100 hard generations; recorded in commit 468cd62's message on 2026-11-27; the
generations were on scratch and are gone).

    $EDGE_PY eval/report_doc_trace.py  ->  results/final_report/doc_trace.csv   (CPU, seconds)
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/final_report"


def appendix_a() -> list[dict]:
    paper = pd.read_csv(REPO / "results/per_problem/threshold_tau1_s0.csv")
    fixed = pd.read_csv(REPO / "results/per_problem_hybrid/threshold_tau1_s0.csv")
    rows = []
    m = ds.modes()
    for name, df in (("paper", paper), ("fixed", fixed)):
        h = df[df.split == "test_hard"].copy()
        assert len(h) == 204, (name, len(h))
        h["mode"] = h.uid.map(m)
        eq = h[h["mode"] == "EQ"]
        rows.append({"quantity": f"col A tau=0.1 s0, hard EQ answers passing the {name} parser (%)",
                     "value": round(100 * eq.c_eval.sum() / eq.n.sum(), 2),
                     "source": f"results/per_problem{'' if name == 'paper' else '_hybrid'}/threshold_tau1_s0.csv",
                     "n_problems": len(eq), "n_answers": int(eq.n.sum())})
        if name == "paper":
            rows.append({"quantity": "col A tau=0.1 s0, hard EQ answers with the right final answer (%)",
                         "value": round(100 * eq.c_answer.sum() / eq.n.sum(), 2),
                         "source": "results/per_problem/threshold_tau1_s0.csv", "n_problems": len(eq),
                         "n_answers": int(eq.n.sum())})
    # the two files must hold the same answers: identical final-answer counts
    a = paper.set_index(["split", "uid"]).c_answer
    b = fixed.set_index(["split", "uid"]).c_answer
    assert a.sort_index().equals(b.sort_index())
    return rows


def band_labels() -> list[dict]:
    pdf = REPO / "results/deck/s07_edge_above_band.pdf"
    words = [w for p in pymupdf.open(pdf) for w in p.get_text("words")]
    # panels left to right = op 11..14; the B end label is the bare decimal right of each panel's curve, above the
    # "A x.xx" label; the "teach nothing" share is the NN% word in the panel
    panels = sorted({round(w[0]) for w in words if w[4] == "op" and 80 < w[1] < 110})   # panel titles, not the header
    assert len(panels) == 4, panels
    rows = []
    for i, L in enumerate(range(11, 15)):
        x0 = panels[i]
        x1 = panels[i + 1] if i < 3 else 10_000
        inside = [w for w in words if x0 - 60 <= w[0] < x1 - 60 and 80 < w[1] < 420]   # plot area, not title/footer
        # end labels sit right of the plot (x0+100 .. x0+220); this excludes the y-axis tick labels (0.25, 0.5, ...)
        bare = [w for w in inside if re.fullmatch(r"0\.\d\d", w[4]) and x0 + 100 <= w[0] < x0 + 220]
        a_tags = [w for w in inside if w[4] == "A"]
        assert len(a_tags) == 1, (L, a_tags)
        a_val = min(bare, key=lambda w: abs(w[0] - a_tags[0][2]) + abs(w[1] - a_tags[0][1]))  # the "A x.xx" value
        b_end = [w for w in bare if w is not a_val]
        assert len(b_end) == 1, (L, [w[4] for w in b_end])
        pct = [w for w in inside if re.fullmatch(r"\d\d%", w[4])]
        assert len(pct) == 1, (L, pct)
        rows.append({"quantity": f"fixed band B, op {L}: training success, mean of the last 10 steps",
                     "value": float(b_end[0][4]), "source": str(pdf.relative_to(REPO)) + " (end label)"})
        rows.append({"quantity": f"fixed band B, op {L}: groups with no gradient, last 10 steps (%)",
                     "value": float(pct[0][4][:-1]), "source": str(pdf.relative_to(REPO)) + " (panel label)"})
        rows.append({"quantity": f"fixed band A, op {L}: training success, mean of the last 10 steps",
                     "value": float(a_val[4]), "source": str(pdf.relative_to(REPO)) + " (faded end label)"})
    return rows


def appendix_a_bands() -> list[dict]:
    """Appendix A, 'The bug hurt the grading more than the learning' and 'The fix is incomplete': the fixed band
    trained and graded with the paper's parser (column A, fixed_band_s0) against the fixed parser (column B,
    fixed_band_fixedreward_s0), each graded with its own column's grader; newly solved = 0 of 128 for the base model
    under that grader, more than 0 after."""
    rows = []
    src = {"A": "results/per_problem/fixed_band_s0.csv + results/base_per_problem.csv",
           "B": "results/per_problem_fixed/fixed_band_fixedreward_s0.csv + results/per_problem_fixed/base.csv"}
    for col in ("A", "B"):
        d = ds.per_problem(col, "fixed_band")
        h, m, e = (d[d.split == f"test_{s}"] for s in ("hard", "medium", "easy"))
        assert (len(h), len(m), len(e)) == (204, 800, 225), (col, len(h), len(m), len(e))
        p1 = lambda x: (x.c_eval / x.n).mean()  # noqa: E731
        new = (h.c_base == 0) & (h.c_eval > 0)
        vals = {"hard newly solved, normal problems": int((new & (h["mode"] == "NF")).sum()),
                "hard newly solved, all problems": int(new.sum()),
                "hard equation final-answer accuracy": (h[h["mode"] == "EQ"].c_answer / h[h["mode"] == "EQ"].n).mean(),
                "hard equation pass@1": p1(h[h["mode"] == "EQ"]),
                "medium pass@1, normal problems": p1(m[m["mode"] == "NF"]),
                "medium pass@1, all problems": p1(m),
                "easy pass@1, all problems": p1(e)}
        for k, v in vals.items():
            rows.append({"quantity": f"fixed band, column {col}: {k}", "value": round(v, 4), "source": src[col]})
    return rows


def main():
    t = pd.DataFrame(appendix_a() + appendix_a_bands() + band_labels())
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "doc_trace.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
