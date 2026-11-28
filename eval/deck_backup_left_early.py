"""Backup slide: "Left early, not forgotten" (column B). Table figure in the style of eval/plot_timeline_table.py.

tau=0.1 B graded at its step 25 / 50 / 75 / 100 checkpoints: the level it was training, training steps spent on
op 15-17 so far (first N entries of sampler_log.jsonl), normal-problem pass@1 on medium (op 11-14) and on op 15,
16, 17, and hard problems newly solved. Reference rows: tau=0.3 B and the fixed band B at step 100.

Inputs: results/per_problem_ckpt_fixed/threshold_tau1_fixedreward_s0_step{25,50,75}.csv (test_medium + test_hard,
fixed grader), base = results/per_problem_fixed/base.csv; step 100 and the reference rows via deck_style.

    cd eval && $EDGE_PY deck_backup_left_early.py      -> results/deck/backup_left_early.png/.pdf
"""
from __future__ import annotations

import math

import pandas as pd
from matplotlib.patches import FancyBboxPatch

import deck_style as ds

CKPT = str(ds.REPO / "results/per_problem_ckpt_fixed/threshold_tau1_fixedreward_s0_step{}.csv")
RULE = "#d0d7de"
MEAS = ["med", 15, 16, 17]


def ckpt_frame(step: int) -> pd.DataFrame:
    df = pd.read_csv(CKPT.format(step))
    df = df[df.split.str.startswith("test_")]
    base = pd.read_csv(ds.B_DIRS[0] / "base.csv")
    base = base[base.split.str.startswith("test_")][["split", "uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    df = df.merge(base, on=["split", "uid"], how="left", validate="1:1")
    df["mode"] = df.uid.map(ds.modes())
    assert df.c_base.notna().all() and df["mode"].notna().all()
    return df


def summarise(df: pd.DataFrame) -> dict:
    nf = df[df["mode"] == "NF"]
    p1 = lambda x: (x.c_eval / x.n).mean()  # noqa: E731
    out = {"med": p1(nf[nf.split == "test_medium"])}
    for op in (15, 16, 17):
        out[op] = p1(nf[(nf.split == "test_hard") & (nf.op == op)])
    h = df[df.split == "test_hard"]
    out["newly"] = int(((h.c_base == 0) & (h.c_eval > 0)).sum())
    return out


def training_at(col: str, arm: str, n_steps: int) -> tuple[str, int]:
    """Level(s) trained at the last of the first n_steps training steps, and steps on op 15-17 among them."""
    st = ds.sampler_steps(col, arm)[:n_steps]
    lv = sorted(int(k) for k in st[-1]["chosen"])
    on1517 = sum(sum(v for k, v in s["chosen"].items() if 15 <= int(k) <= 17) / sum(s["chosen"].values())
                 for s in st)
    return (f"op {lv[0]}" if len(lv) == 1 else f"op {lv[0]}–{lv[-1]}"), round(on1517)


def main() -> None:
    rows = []
    for step in (25, 50, 75, 100):
        df = ckpt_frame(step) if step < 100 else ds.per_problem("B", "tau1")
        lvl, s1517 = training_at("B", "tau1", step)
        rows.append({"label": f"step {step}", "lvl": lvl, "s1517": s1517, **summarise(df)})
    refs = []
    for arm, lab in (("tau3", "τ = 0.3, step 100"), ("fixed_band", "fixed band, step 100")):
        lvl, s1517 = training_at("B", arm, 100)
        refs.append({"label": lab, "arm": arm, "lvl": lvl, "s1517": s1517, **summarise(ds.per_problem("B", arm))})
    for r in rows + refs:
        print(f"{r['label']:22s} {r['lvl']:9s} op15-17 steps {r['s1517']:3d}  " +
              "  ".join(f"{m}: {r[m]:.3f}" for m in MEAS) + f"  newly {r['newly']}")
    best = {m: max(range(4), key=lambda i: rows[i][m]) for m in MEAS + ["newly"]}
    within = {m: rows[best[m]][m] - rows[3][m] for m in MEAS}
    print("best tau=0.1 step per column:", {m: (25, 50, 75, 100)[i] for m, i in best.items()},
          "| step-100 shortfall from best:", {m: round(v, 3) for m, v in within.items()})

    fig, ax = ds.figure()
    ax.axis("off")
    ax.set_xlim(0, 13.1)
    ax.set_ylim(0.55, 6.45)

    X_ROW, X_LVL, X_STP = 0.55, 4.3, 5.8
    X_M = {"med": 7.3, 15: 8.65, 16: 9.85, 17: 11.05}
    X_NEW = 12.4
    head_y, sub_y = 6.2, 5.6
    ax.text((X_M["med"] + X_M[17]) / 2, head_y, "pass@1 on normal problems", fontsize=17, color=ds.INK,
            ha="center", va="center", weight="bold")
    ax.plot([X_M["med"] - 0.6, X_M[17] + 0.5], [head_y - 0.27] * 2, color=RULE, lw=1.2)
    for x, t in ((X_ROW, "τ = 0.1, column B"), ):
        ax.text(x - 0.25, sub_y, t, fontsize=18, color=ds.INK, ha="left", va="center", weight="bold")
        ax.plot([x - 0.25, x + 2.0], [sub_y - 0.36] * 2, color=ds.COLOR["tau1"], lw=5, solid_capstyle="round")
    for x, t in ((X_LVL, "level it was\ntraining"), (X_STP, "steps on\nop 15–17"), (X_M["med"], "medium\nop 11–14"),
                 (X_M[15], "op 15"), (X_M[16], "op 16"), (X_M[17], "op 17"), (X_NEW, "hard newly\nsolved")):
        ax.text(x, sub_y, t, fontsize=16, color=ds.INK2, ha="center", va="center", linespacing=1.1)
    ax.plot([0.25, 13.05], [sub_y - 0.55] * 2, color=RULE, lw=1.2)

    row_h = 0.6
    ys = [sub_y - 0.55 - row_h * (i + 0.6) for i in range(4)]
    y_mid = ys[-1] - 0.42
    ys_ref = [y_mid - 0.4 - row_h * i for i in range(2)]
    ax.plot([0.25, 13.05], [y_mid] * 2, color=RULE, lw=1.2)

    def cells(r: dict, y: float, ink: str, ref: bool) -> None:
        ax.text(X_LVL, y, r["lvl"], fontsize=17, color=ds.INK2, ha="center", va="center", style="italic")
        ax.text(X_STP, y, f"{r['s1517']}", fontsize=19, color=ink, ha="center", va="center")
        for m in MEAS:
            ax.text(X_M[m], y, f"{r[m]:.2f}", fontsize=20, color=ink, ha="center", va="center")
        ax.text(X_NEW, y, f"{r['newly']}", fontsize=20, color=ink, ha="center", va="center")

    for i, (r, y) in enumerate(zip(rows, ys)):
        ax.text(X_ROW, y, r["label"], fontsize=18, color=ds.INK, ha="left", va="center")
        cells(r, y, ds.INK, False)
    # the best value tau=0.1 ever reached in each column: the step-100 row holds it, or is within 0.02 of it
    for m, i in best.items():
        x = X_NEW if m == "newly" else X_M[m]
        ax.add_patch(FancyBboxPatch((x - 0.48, ys[i] - 0.24), 0.96, 0.48, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=ds.COLOR["tau1"], alpha=0.18, ec="none", zorder=0))
    for r, y in zip(refs, ys_ref):
        ax.add_patch(FancyBboxPatch((X_ROW - 0.27, y - 0.09), 0.18, 0.18, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc=ds.COLOR[r["arm"]], ec="none"))
        ax.text(X_ROW, y, r["label"], fontsize=17, color=ds.INK2, ha="left", va="center")
        cells(r, y, ds.INK2, True)
    y_bot = ys_ref[-1] - 0.38
    ax.plot([0.25, 13.05], [y_bot] * 2, color=RULE, lw=1.2)

    short = math.ceil(100 * max(within.values()) - 1e-9) / 100   # 0.013 -> "within 0.02"
    t3, fb = refs[0], refs[1]
    higher = all(t3[m] > rows[3][m] for m in MEAS)
    ax.text(0.3, y_bot - 0.42,
            f"Nothing was lost: every score ends at its best, or within {short:.2f} of it (shaded = best).",
            fontsize=17, color=ds.INK, ha="left", va="center", weight="bold")
    ax.text(0.3, y_bot - 0.92,
            f"It left too early: {rows[3]['s1517']} steps on op 15–17 against τ = 0.3's {t3['s1517']}"
            + (", which ends higher on all four." if higher else "."),
            fontsize=17, color=ds.INK, ha="left", va="center", weight="bold")
    print(f"tau=0.3 higher than tau=0.1 step 100 on all four pass@1 columns: {higher}; "
          f"tau=0.1 at step 25 newly solves {rows[0]['newly']} vs fixed band final {fb['newly']}")

    ds.title(ax, "τ = 0.1 left levels early; it did not forget them", "B",
             sub="τ = 0.1 graded at four checkpoints, with τ = 0.3 and the fixed band at the end of training")
    ds.footer(fig, "Normal problems: 417 medium, 18–20 per level at op 15–17, 128 tries each. Hard newly solved: of "
                   "204, base model 0 of 128 tries,\ntrained model at least 1 of 128. Steps = training steps (of 100). "
                   "One seed (seed 0).")
    print("wrote", ds.save(fig, "backup_left_early", footer_room=0.075))


if __name__ == "__main__":
    main()
