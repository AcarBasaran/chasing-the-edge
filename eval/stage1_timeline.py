"""Stage 1 timeline (docs/bandit_v2.md section 5.5): hard problems newly solved at steps 25/50/75/100 for the three
Stage 1 runs, next to the column-B arms that have a step 25/50/75 evaluation (tau=0.1, range control, fixed band).
Counting as in eval/deck_timeline_table_B.py (the progress report's speed table): hard set (op 15-20, 204 problems),
fixed grader (c_eval), base model at 0/128 in the column-B base.csv and > 0/128 after. Also per level, op 15-20.
Before writing, it reproduces the speed table's published numbers for the three reference arms.
    $EDGE_PY eval/stage1_timeline.py <out.csv>
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CKPT, FINAL = REPO / "results/per_problem_ckpt_fixed", REPO / "results/per_problem_fixed"
STEPS = (25, 50, 75, 100)
RUNS = {"bandit_exp3": "bandit_exp3_fixedreward_s0", "bandit_exp3_cap": "bandit_exp3_cap_fixedreward_s0",
        "bandit_old": "bandit_fixedreward_s0", "tau1": "threshold_tau1_fixedreward_s0",
        "control": "uniform_11_19_fixedreward_s0", "fixed_band": "fixed_band_fixedreward_s0"}
PUBLISHED = {"tau1": (73, 106, 111, 115), "control": (47, 96, 109, 113), "fixed_band": (37, 47, 54, 59)}  # timeline_table_B.csv

base = pd.read_csv(FINAL / "base.csv")
base = base[base.split == "test_hard"][["uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
rows = []
for arm, run in RUNS.items():
    for step in STEPS:
        f = FINAL / f"{run}.csv" if step == 100 else CKPT / f"{run}_step{step}.csv"
        row = {"arm": arm, "run": run, "step": step, "file": f.name}
        if f.exists():
            d = pd.read_csv(f)
            d = d[d.split == "test_hard"].merge(base, on="uid", validate="1:1")
            assert len(d) == 204 and (d.n == 128).all(), (f, len(d))
            new = (d.c_base == 0) & (d.c_eval > 0)
            row["newly_solved"] = int(new.sum())
            row.update({f"op{L}": int((new & (d.op == L)).sum()) for L in range(15, 21)})
        rows.append(row)
out = pd.DataFrame(rows)
for arm, want in PUBLISHED.items():
    got = tuple(out[out.arm == arm].sort_values("step").newly_solved.astype(int))
    assert got == want, (arm, got, want)
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results/stage1/timeline_hard_B.csv"
dest.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dest, index=False)
print(out.pivot(index="step", columns="arm", values="newly_solved").to_string())
print("reference arms reproduce results/deck/timeline_table_B.csv; wrote", dest)
