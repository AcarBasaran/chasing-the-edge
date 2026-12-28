"""The capped bandit's medium pass@1 over training, next to tau=0.1's, and the reading fixed in docs/bandit_v2.md 11.5.

g(s) = cap medium pass@1 - tau=0.1 medium pass@1 at step s (800 medium problems, fixed grader, pass@128 at T=0.7),
with a 95% bootstrap interval paired over problems (within seed). Branches (fixed before the eval, section 11.5):
  built early            g(25) >= 2/3 g(100)
  built in second half   g(50) <= 1/3 g(100)
  gradual                neither;   non-monotone: both.
Inputs (per-problem tables, export_base_per_problem.py):
  cap    results/stage1/bandit_exp3_cap_fixedreward_s0/bandit_exp3_cap_fixedreward_s0_step{25,50,75}_medium.csv, step 100
         results/stage1/bandit_exp3_cap_fixedreward_s0/bandit_exp3_cap_fixedreward_s0.csv
  tau1   results/per_problem_ckpt_fixed/threshold_tau1_fixedreward_s0_step{25,50,75}.csv, step 100
         results/per_problem_fixed/threshold_tau1_fixedreward_s0.csv
    $EDGE_PY eval/cap_medium_curve.py [--repo <worktree>]  ->  results/mechanism/cap_vs_tau1_medium_curve{,_by_level}.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CAP, TAU = "bandit_exp3_cap_fixedreward_s0", "threshold_tau1_fixedreward_s0"
STEPS = (25, 50, 75, 100)


def medium(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    m = df[df.split == "test_medium"].copy()
    assert len(m) == 800 and m.uid.is_unique, (path, len(m))
    m["p1"] = m.c_eval / m.n
    return m.set_index("uid")[["op", "p1"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--cap-step-file", default="results/stage1/{run}/{run}_step{s}_medium.csv",
                    help="pattern for the cap's step-25/50/75 tables (a test can point it at other tables)")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    R = a.repo
    cap = {s: R / a.cap_step_file.format(run=CAP, s=s) for s in STEPS[:-1]}
    cap[100] = R / f"results/stage1/{CAP}/{CAP}.csv"
    tau = {s: R / f"results/per_problem_ckpt_fixed/{TAU}_step{s}.csv" for s in STEPS[:-1]}
    tau[100] = R / f"results/per_problem_fixed/{TAU}.csv"
    rng = np.random.default_rng(0)
    rows, lvl = [], []
    for s in STEPS:
        c, t = medium(cap[s]), medium(tau[s])
        assert set(c.index) == set(t.index), s
        d = c.p1 - t.loc[c.index].p1
        bs = np.array([d.values[rng.integers(0, len(d), len(d))].mean() for _ in range(a.boot)])
        rows.append({"step": s, "cap_medium_p1": 100 * c.p1.mean(), "tau1_medium_p1": 100 * t.p1.mean(),
                     "g": 100 * d.mean(), "g_lo95": 100 * np.quantile(bs, 0.025), "g_hi95": 100 * np.quantile(bs, 0.975)})
        for L in range(11, 15):
            ix = c.index[c.op == L]
            lvl.append({"step": s, "level": L, "cap": 100 * c.loc[ix].p1.mean(), "tau1": 100 * t.loc[ix].p1.mean(),
                        "g": 100 * (c.loc[ix].p1 - t.loc[ix].p1).mean()})
    out = pd.DataFrame(rows)
    by = pd.DataFrame(lvl)
    (R / "results/mechanism").mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(R / "results/mechanism/cap_vs_tau1_medium_curve.csv", index=False)
    by.round(4).to_csv(R / "results/mechanism/cap_vs_tau1_medium_curve_by_level.csv", index=False)
    print(out.round(2).to_string(index=False))
    print(by.pivot(index="level", columns="step", values="g").round(2).to_string())
    g = dict(zip(out.step, out.g))
    early, late = g[25] >= 2 / 3 * g[100], g[50] <= 1 / 3 * g[100]
    branch = ("non-monotone (no branch)" if early and late else "built early" if early
              else "built in the second half" if late else "gradual")
    print(f"g(100) = {g[100]:+.2f}; thresholds: early g(25) >= {2 / 3 * g[100]:.2f}, second half g(50) <= "
          f"{1 / 3 * g[100]:.2f}; g(25) = {g[25]:+.2f}, g(50) = {g[50]:+.2f}  ->  {branch}")
    cap_curve = out.cap_medium_p1.round(2).tolist()
    print("cap's own curve (steps 25/50/75/100):", cap_curve)


if __name__ == "__main__":
    main()
