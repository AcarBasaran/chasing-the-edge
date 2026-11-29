"""Shared style and data access for the Dec 3 deck figures (docs/slides_outline_v2.md).

Quality bar: results/staircase_slide.png and results/timeline_table_slide.png. 16:9 at slide width (13.33 x 7.5 in,
150 dpi), DejaVu Sans, nothing smaller than 14 pt, axis labels 18 pt, title 24 pt bold left-aligned, one message
per figure, direct labels in ink (never in the series colour), recessive grid, no top/right spines.
Every title states its column: "column B", "column A", or "columns A and B".
Outputs go to results/deck/ (new path; the older figures in results/ stay as they are).

FROM 2026-11-29 (Acar builds the slides in PowerPoint): a new figure is ONE visual element. No figure title, no
subtitle, no footnote paragraph (do not call title() or footer()); axis labels and in-figure annotations only. The
slide carries the title, the column and the notes. Size the canvas to its place on the slide so 14 pt stays 14 pt,
and call assert_inside(fig) before saving so no text clips at the edge. (s03_the_paper, s08_what_we_built.)

    import deck_style as ds          (with eval/ on sys.path)
    fig, ax = ds.figure();  ds.title(ax, "Where each sampler trained", "B");  ds.save(fig, "s09_staircase")
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "deck"
SCRATCH = Path("/scratch/ebasaran22/chasing-the-edge")
RUNS = SCRATCH / "outputs" / "runs"                      # <run_id>/sampler_log.jsonl, edge_speed.csv
B_DIRS = [REPO / "results/per_problem_fixed",            # column B per-problem results (+ base.csv)
          SCRATCH / "code/d7ab4b5/results/per_problem_fixed",
          SCRATCH / "code/62470e3/results/per_problem_fixed"]
A_DIR, A_BASE = REPO / "results/per_problem", REPO / "results/base_per_problem.csv"

INK, INK2, MUTED, GRID, SURF = "#1f2328", "#57606a", "#8c959f", "#e6e8eb", "#ffffff"
A_ALPHA = 0.35   # column A drawn faded beside column B

# Colour follows the arm in every figure (eval/runs_io.py METHOD_COLOR; window added 2026-11-28, CVD-checked
# against all of them: worst colour-blind dE 13.0, normal-vision 17.2).
COLOR = {"fixed_band": "#2a78d6", "uniform": "#eb6834", "control": "#9a3b12", "tau1": "#1baf7a",
         "tau3": "#eda100", "tau5": "#e87ba4", "bandit": "#6250d6", "window": "#0f5f6f", "base": "#b5b4ad"}
LABEL = {"fixed_band": "fixed band (paper)", "uniform": "uniform 2–20", "control": "range control",
         "tau1": "τ = 0.1", "tau3": "τ = 0.3", "tau5": "τ = 0.5", "bandit": "bandit", "window": "window"}
ARMS = ["fixed_band", "tau5", "tau3", "tau1", "window", "uniform", "control"]   # display order
RUN = {  # (column, arm) -> run_id, seed 0. The control is op 11-17 in A and op 11-19 in B (tau=0.1's range in each).
    ("A", "fixed_band"): "fixed_band_s0", ("B", "fixed_band"): "fixed_band_fixedreward_s0",
    ("A", "tau1"): "threshold_tau1_s0", ("B", "tau1"): "threshold_tau1_fixedreward_s0",
    ("A", "tau3"): "threshold_tau3_s0", ("B", "tau3"): "threshold_tau3_s0_fixedreward",
    ("A", "tau5"): "threshold_tau5_s0", ("B", "tau5"): "threshold_tau5_s0_fixedreward",
    ("A", "uniform"): "uniform_s0", ("B", "uniform"): "uniform_s0_fixedreward",
    ("A", "control"): "uniform_11_17_s0", ("B", "control"): "uniform_11_19_fixedreward_s0",
    ("A", "window"): "window_next_s0", ("B", "window"): "window_next_fixedreward_s0",
    ("A", "bandit"): "bandit_s0",
}

_modes: dict[str, str] = {}


def modes() -> dict[str, str]:
    """uid -> 'NF' (normal problem) or 'EQ' (equation problem), from the test sets."""
    if not _modes:
        for f in glob.glob(str(REPO / "data/testsets/*/*.jsonl")):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                _modes[r["uid"]] = "NF" if r["mode"] == "normalforward" else "EQ"
    return _modes


def b_dir(run: str) -> Path | None:
    for d in B_DIRS:
        if (d / f"{run}.csv").exists():
            return d
    return None


def available(col: str, arm: str) -> bool:
    run = RUN.get((col, arm))
    return run is not None and ((A_DIR / f"{run}.csv").exists() if col == "A" else b_dir(run) is not None)


def per_problem(col: str, arm: str) -> pd.DataFrame:
    """Test-set rows for one run with the base model's count (c_base) and mode (NF/EQ). Columns: split, uid, op,
    n, c_eval (graded with the column's grader), c_answer (final answer right), c_base, mode."""
    run = RUN[(col, arm)]
    if col == "A":
        df, base = pd.read_csv(A_DIR / f"{run}.csv"), pd.read_csv(A_BASE)
    else:
        d = b_dir(run)
        df, base = pd.read_csv(d / f"{run}.csv"), pd.read_csv(d / "base.csv")
    df = df[df.split.str.startswith("test_")]
    base = base[base.split.str.startswith("test_")][["split", "uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    df = df.merge(base, on=["split", "uid"], how="left", validate="1:1")
    df["mode"] = df.uid.map(modes())
    return df


def metrics(col: str, arm: str) -> dict:
    """The numbers the deck uses, for one arm in one column (pass@1 as fractions)."""
    df = per_problem(col, arm)
    h, m, e = (df[df.split == s] for s in ["test_hard", "test_medium", "test_easy"])
    new = (h.c_base == 0) & (h.c_eval > 0)
    nf = h["mode"] == "NF"
    p1 = lambda x: (x.c_eval / x.n).mean()  # noqa: E731
    return {"newly": int(new.sum()), "newly_nf": int((new & nf).sum()), "newly_18_20": int((new & (h.op >= 18)).sum()),
            "hard_p128": (h.c_eval > 0).mean(), "hard_p1": p1(h), "hard_nf_p1": p1(h[nf]), "med_p1": p1(m),
            "med_nf_p1": p1(m[m["mode"] == "NF"]), "easy_p1": p1(e)}


def sampler_steps(col: str, arm: str) -> list[dict]:
    """Training steps (probe steps excluded) from sampler_log.jsonl: step, chosen {level: n}, p {level: batch
    success}, informative_frac {level: share of groups with a nonzero gradient}."""
    out = []
    for line in open(RUNS / RUN[(col, arm)] / "sampler_log.jsonl"):
        if '"event": "step"' not in line:
            continue
        s = json.loads(line)
        if not s.get("probe"):
            out.append(s)
    return out


def steps_at_or_above(col: str, arm: str, level: int = 15) -> float:
    """Training steps spent on op >= level (each step split by the share of its batch on each level)."""
    tot = 0.0
    for s in sampler_steps(col, arm):
        n = sum(s["chosen"].values())
        tot += sum(v for k, v in s["chosen"].items() if int(k) >= level) / n
    return tot


def tracking(col: str, arm: str) -> pd.DataFrame:
    """Tracking-set success rate of every level every 10 steps (edge_speed.csv: step, p_op2 .. p_op20)."""
    return pd.read_csv(RUNS / RUN[(col, arm)] / "edge_speed.csv")


def figure(w: float = 13.33, h: float = 7.5, **kw):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.edgecolor": MUTED,
                         "axes.linewidth": 1.0, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": 17, "ytick.labelsize": 17, "axes.labelcolor": INK, "axes.labelsize": 18})
    fig, ax = plt.subplots(figsize=(w, h), dpi=150, facecolor=SURF, **kw)
    for a in (ax.flat if hasattr(ax, "flat") else [ax]):
        a.set_facecolor(SURF)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.tick_params(length=0, pad=8)
    return fig, ax


def title(ax, text: str, column: str, sub: str | None = None) -> None:
    """column in {'A', 'B', 'A and B'}; the title always names it."""
    col = {"A": "column A", "B": "column B", "A and B": "columns A and B"}[column]
    ax.set_title(f"{text} · {col}", fontsize=24, color=INK, loc="left", pad=14 if not sub else 40,
                 fontweight="bold")
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=16, color=INK2, ha="left", va="bottom")


def footer(fig, text: str) -> None:
    fig.text(0.012, 0.012, text, fontsize=14, color=INK2, ha="left", va="bottom")


def assert_inside(fig, tol_px: float = 1.0) -> None:
    """Fail if any visible text sticks out of the canvas (it would be clipped in the PNG and on the slide)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(r)
        if b.x0 < -tol_px or b.y0 < -tol_px or b.x1 > W + tol_px or b.y1 > H + tol_px:
            bad.append(f"{t.get_text()[:40]!r} at x {b.x0:.0f}-{b.x1:.0f}, y {b.y0:.0f}-{b.y1:.0f} (canvas {W:.0f}x{H:.0f})")
    assert not bad, "text outside the canvas:\n  " + "\n  ".join(bad)


def save(fig, name: str, footer_room: float = 0.04) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, footer_room, 1, 1))
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", facecolor=SURF)
    plt.close(fig)
    return OUT / f"{name}.png"
