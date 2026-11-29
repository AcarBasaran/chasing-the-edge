"""Slide 3: the paper's method. One real training problem in the format the model sees, with its op count marked,
next to the fixed band (op 11-14) held for every training step. Columns A and B (the sampler is the same in both).

Left: the shortest normal (non-equation) op-11 problem in our training pool (data/pool_50k, drawn from the paper's
dataset), composed by upstream's own utils/text_preprocess.py::compose_text, i.e. exactly the string the model is
trained on:  <question> {problem} {question} </question> <solution> Define ... </solution> <answer> 95 </answer>.
Line breaks are added before <solution> and each "Define"; the text is unchanged (asserted). op is counted as the
generator does (gsm-infinite forward_generator.py::num_op: the dependency edges into every solution variable,
constants included), i.e. each step counts the values it reads; the per-step counts must sum to the problem's op
field (asserted).
Right: the fixed band's sampler log (column B, seed 0): share of each step's batch at each level.

    $EDGE_PY eval/deck_s03_the_paper.py   ->  results/deck/s03_the_paper.{png,pdf}
"""
import json
import os
import re
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import ConnectionPatch, FancyBboxPatch

import deck_style as ds

sys.path.insert(0, os.environ.get("UPSTREAM", "/home/ebasaran22/Interplay-LM-Reasoning"))
from utils.text_preprocess import compose_text  # noqa: E402

POOL = ds.SCRATCH / "data/pool_50k/op{}-50k.jsonl"
OP = 11
FS = 14
SANS = FontProperties(family="DejaVu Sans", size=FS)
TAG = FontProperties(family="DejaVu Sans Mono", size=FS, weight="bold")


def pick(op: int = OP) -> tuple[dict, int]:
    """Shortest normal problem at this op (ties broken by text), and the median length at this op."""
    rows = [json.loads(line) for line in open(str(POOL).format(op))]
    lens = [len(r["problem"]) + len(r["question"]) + len(r["solution"]) for r in rows]
    nf = [(n, r["problem"] + r["question"], r) for n, r in zip(lens, rows) if r["mode"] == "normalforward"]
    return min(nf, key=lambda t: (t[0], t[1]))[2], int(np.median(lens))


def ops_per_step(solution: str) -> list[int]:
    """Values each Define step reads (constants and earlier variables), as num_op counts them."""
    body = solution.split("Answer:")[0].strip()
    out = []
    for clause in [c.strip() for c in re.split(r"(?=Define )", body) if c.strip()]:
        parts = [p.strip().rstrip(".").removeprefix("so ").strip() for p in clause.split(";")[1:]]
        assigns = [p.split("=") for p in parts if "=" in p]
        reads = sum(len(re.findall(r"\b[A-Za-z]\b|\d+", a[1])) for a in assigns)
        out.append(reads - (len(assigns) - 1))               # each intermediate is read once more
    return out


def band_shares(col: str = "B") -> np.ndarray:
    """levels 2-20 x steps: share of each step's batch at each level."""
    steps = ds.sampler_steps(col, "fixed_band")
    m = np.zeros((19, len(steps)))
    for j, s in enumerate(steps):
        n = sum(s["chosen"].values())
        assert n == 1024, n
        for k, v in s["chosen"].items():
            m[int(k) - 2, j] = v / n
    return m


def layout(text: str, width_in: float, renderer, dpi: float) -> list[list[tuple[str, bool, float]]]:
    """Greedy word wrap by measured width. Tags (<question> ...) in mono bold, prose in sans. Forced breaks before
    <solution> and before every 'Define'. Returns lines of (token, is_tag, x offset in inches)."""
    def w(s, prop):
        return renderer.get_text_width_height_descent(s, prop, ismath=False)[0] / dpi
    space = w("a a", SANS) - w("aa", SANS)
    lines, cur, x = [], [], 0.0
    toks = text.split(" ")
    for i, t in enumerate(toks):
        is_tag = bool(re.fullmatch(r"</?\w+>", t))
        forced = cur and (t == "<solution>" or (t == "Define" and toks[i - 1] != "<solution>"))
        tw = w(t, TAG if is_tag else SANS)
        if cur and (forced or x + space + tw > width_in):
            lines.append(cur)
            cur, x = [], 0.0
        if cur:
            x += space + (0.05 if cur[-1][1] else 0.0)     # a little air after a mono tag (PDF sets it tighter)
        cur.append((t, is_tag, x))
        x += tw
    lines.append(cur)
    return lines


def main():
    prob, med_len = pick()
    counts = ops_per_step(prob["solution"])
    assert sum(counts) == prob["op"] == OP, (counts, prob["op"])
    text = compose_text(prob)
    shares = band_shares()
    n_steps = shares.shape[1]
    lo, hi = shares[9:13].min(), shares[9:13].max()

    fig = ds.figure()[0]
    fig.clf()
    W, H = 13.33, 7.5
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    renderer = fig.canvas.get_renderer()

    ax.text(0.35, 7.25, "The paper: train on one fixed band of difficulty · columns A and B", fontsize=24,
            fontweight="bold", color=ds.INK, va="top")
    ax.text(0.35, 6.76, "Difficulty is op, the number of operations. The paper fixes the band at op 11–14 for the "
                        "whole run.", fontsize=16, color=ds.INK2, va="top")

    # ---- left: the problem card ------------------------------------------------------------------------------
    x0, x1, y_top, y_bot = 0.35, 8.95, 6.3, 0.95
    ax.add_patch(FancyBboxPatch((x0, y_bot), x1 - x0, y_top - y_bot, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#f6f8fa", ec=ds.GRID, lw=1.2, zorder=0))
    ax.text(x0 + 0.22, y_top - 0.17, f"One training problem at op {OP}, exactly as the model sees it", fontsize=17,
            fontweight="bold", color=ds.INK, va="top")
    xt, xb = x0 + 0.22, x1 - 0.2            # text start, op-badge column (right edge)
    lines = layout(text, xb - 0.62 - xt, renderer, fig.dpi)
    rebuilt = " ".join(t for line in lines for t, _, _ in line)   # the layout only adds line breaks
    assert rebuilt == text, "layout changed the text"
    lh, y = 0.25, y_top - 0.74
    step, sol_top = 0, None
    for line in lines:
        for t, is_tag, dx in line:
            ax.text(xt + dx, y, t, fontproperties=TAG if is_tag else SANS, color=ds.INK2 if is_tag else ds.INK,
                    va="baseline")
        first = line[0][0] if line[0][0] != "<solution>" else line[1][0]
        if first == "Define":
            if sol_top is None:
                sol_top = y
            ax.text(xb, y, f"+{counts[step]}", fontsize=15, fontweight="bold", color=ds.COLOR["fixed_band"],
                    ha="right", va="baseline")
            step += 1
        y -= lh
    assert step == len(counts)
    y_last = y + lh
    ax.text(xb, sol_top + lh * 1.05, "values read", fontsize=14, color=ds.INK2, ha="right", va="baseline")
    y_sum = y_last - 0.47
    ax.plot([xb - 4.1, xb + 0.02], [y_sum + 0.29, y_sum + 0.29], color=ds.COLOR["fixed_band"], lw=1.4)
    ax.text(xb, y_sum, f"op = {' + '.join(map(str, counts))} = {OP}", fontsize=18, fontweight="bold",
            color=ds.COLOR["fixed_band"], ha="right", va="baseline")
    ax.text(xt, y_bot + 0.13, "op counts every value a step reads: a constant or an earlier result.\n"
            "The prompt ends at <solution>; the model writes the rest.\n"
            "Reward 1 only if every step and the answer are right.",
            fontsize=14, color=ds.INK2, va="bottom", linespacing=1.3)

    # ---- right: the band, every step ----------------------------------------------------------------------------
    bx = fig.add_axes([9.7 / W, 1.62 / H, 1.85 / W, 4.32 / H])
    cmap = LinearSegmentedColormap.from_list("band", [ds.SURF, ds.COLOR["fixed_band"]])
    bx.imshow(shares, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=0.25, interpolation="nearest",
              extent=(0.5, n_steps + 0.5, 1.5, 20.5))
    for s in ["top", "right"]:
        bx.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        bx.spines[s].set_color(ds.MUTED)
    bx.tick_params(length=0, pad=6, labelsize=16, colors=ds.INK2)
    bx.set_yticks([2, 5, 11, 14, 17, 20])
    bx.set_xticks([1, 50, 100])
    bx.set_xlim(0.5, n_steps + 0.5)
    bx.set_ylim(1.5, 20.5)
    bx.set_xlabel("training step", fontsize=17, color=ds.INK, labelpad=6)
    bx.set_ylabel("difficulty (op)", fontsize=17, color=ds.INK, labelpad=4)
    for yy in (10.5, 14.5):
        bx.axhline(yy, color=ds.GRID, lw=1.0, zorder=0)
    bx.text(n_steps / 2 + 0.5, 12.5, "op 11–14\nevery step", fontsize=16, fontweight="bold", color="white",
            ha="center", va="center", linespacing=1.15)
    bx.text(-0.62, 1.035, "What every batch trains on", transform=bx.transAxes, fontsize=17, fontweight="bold",
            color=ds.INK, ha="left", va="bottom")
    tx = n_steps + 8
    for (a, b, name, note) in [(2, 10, "easy test", "op 2–10"), (11, 14, "medium test", "op 11–14"),
                               (15, 20, "hard test", "op 15–20:\nnever trained;\nbase model\nsolves none")]:
        bx.plot([tx, tx], [a - 0.35, b + 0.35], color=ds.INK2, lw=2.0, clip_on=False, solid_capstyle="butt")
        bx.text(tx + 7, (a + b) / 2, f"{name}\n{note}", fontsize=14, color=ds.INK, ha="left", va="center",
                clip_on=False, linespacing=1.15)
    # the example problem is an op-11 problem: point from its op sum to that row of the band
    fig.add_artist(ConnectionPatch(xyA=(xb + 0.08, y_sum + 0.08), coordsA=ax.transData, xyB=(0.5, 11),
                                   coordsB=bx.transData, arrowstyle="-|>", mutation_scale=18,
                                   color=ds.COLOR["fixed_band"], lw=1.8, shrinkA=2, shrinkB=3,
                                   connectionstyle="arc3,rad=0.25"))

    n_chars = sum(len(prob[k]) for k in ("problem", "question", "solution"))
    ds.footer(fig, f"Problem: the shortest normal (non-equation) op-11 problem in our pool, from the paper's "
                   f"dataset; verbatim, line breaks added.\nA median op-11 problem has {med_len:,} characters, this one "
                   f"{n_chars}. Band: the fixed band's sampler log, column B seed 0 (same in A).\nEach level gets "
                   f"{lo:.0%}–{hi:.0%} of a batch. The paper trains 195 steps; our runs 100, each 1,024 problems × 6 "
                   "answers.")
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s03_the_paper.{ext}", facecolor=ds.SURF)
    print(ds.OUT / "s03_the_paper.png", prob["id"], counts, "median len", med_len, f"band share {lo:.3f}-{hi:.3f}",
          f"{len(lines)} lines")


if __name__ == "__main__":
    main()
