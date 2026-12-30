"""Final report, Tables 1 and 2: the numbers the submitted tables lack for the bandit arms and the seeds (E5, E6 in
docs/bandit_v2.md section 13.3). Column B (fixed grader) only, from the per-problem tables kept in home.

Definitions are those of the submitted tables (eval/deck_style.py `metrics`, eval/deck_s12_depth_costs_reliability.py):
pass@1 = mean over problems of c_eval / n; "normal" (NF) = normalforward test problems; newly solved = hard problems
the base model never solved (c_base = 0 of 128) with c_eval > 0. Reliability = pass@1 against the fixed band of
column B (fixed_band_fixedreward_s0), in points.

"Steps" on op 11-14 / 15-17 / 18-20 = the prompt-share equivalent: each training step's batch split by the share of
its prompts on each range, summed over the 100 steps (eval/deck_s12_depth_costs_reliability.py `steps_by_range`).
Sources: the sampler log where it survives (Stage 1 and seed runs); tau=0.1 seed 0, tau=0.3 and the window from
results/staircase_B_levels.csv (one level per step; the window at its centre k with 25/50/25% on k-1, k, k+1).

FIRST the script reproduces the submitted numbers and stops if any differs:
  * Table 1, column-B hard pass@1 of the seven arms (report/main.tex Table 1);
  * Table 2 / docs/results_fixed_reward.md l. 143-148, column B tau=0.3, tau=0.1 and window: medium, medium NF, easy,
    hard NF, hard NF at op 15 / 16 / 17 (points vs the band, one decimal), and the steps of tau=0.3 / tau=0.1. The
    published cells are differences of pass@1 values rounded to 3 decimals (as fractions) first; all 21 match that
    exactly, and the exact differences are within 0.1 of them. Both versions are written (*_vs_band, *_vs_band_pub);
  * docs/bandit_v2.md section 8.1 (Stage 1 outcomes) and section 12.1 (six seed runs).

    $EDGE_PY eval/report_final_tables.py
      -> results/final_report/table1_rows.csv, results/final_report/table2_columns.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/final_report"
T = 100
BAND = "fixed_band_fixedreward_s0"

RUNS = {  # label -> run id (column B)
    "window": "window_next_fixedreward_s0", "tau1_s0": "threshold_tau1_fixedreward_s0",
    "tau3": "threshold_tau3_s0_fixedreward", "tau5": "threshold_tau5_s0_fixedreward", "band": BAND,
    "uniform": "uniform_s0_fixedreward", "control": "uniform_11_19_fixedreward_s0",
    "old_bandit": "bandit_fixedreward_s0", "uncapped": "bandit_exp3_fixedreward_s0",
    "cap_s0": "bandit_exp3_cap_fixedreward_s0", "cap_s1": "bandit_exp3_cap_fixedreward_s1",
    "cap_s2": "bandit_exp3_cap_fixedreward_s2", "tau1_s1": "threshold_tau1_fixedreward_s1",
    "tau1_s2": "threshold_tau1_fixedreward_s2",
}


def table_path(run: str) -> Path:
    for p in (REPO / "results/per_problem_fixed" / f"{run}.csv", REPO / "results/stage1" / run / f"{run}.csv",
              REPO / "results/seeds_B" / run / f"{run}.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(run)


_modes: dict = {}


def modes() -> dict:
    if not _modes:
        for f in (REPO / "data/testsets").glob("*/*.jsonl"):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                _modes[r["uid"]] = "NF" if r["mode"] == "normalforward" else "EQ"
    return _modes


def per_problem(run: str) -> pd.DataFrame:
    base = pd.read_csv(REPO / "results/per_problem_fixed/base.csv")
    base = base[base.split.str.startswith("test_")][["split", "uid", "c_eval"]].rename(columns={"c_eval": "c_base"})
    d = pd.read_csv(table_path(run))
    d = d[d.split.str.startswith("test_")].merge(base, on=["split", "uid"], how="left", validate="1:1")
    d["mode"] = d.uid.map(modes())
    assert d["mode"].notna().all() and d.c_base.notna().all(), run
    return d


def p1(x: pd.DataFrame) -> float:
    return 100 * (x.c_eval / x.n).mean()


def metrics(run: str) -> dict:
    d = per_problem(run)
    h, m, e = (d[d.split == s] for s in ("test_hard", "test_medium", "test_easy"))
    assert len(h) == 204 and len(m) == 800 and len(e) == 225, (run, len(h), len(m), len(e))
    assert (d.n == 128).all(), run
    new = (h.c_base == 0) & (h.c_eval > 0)
    nf_h, nf_m = h[h["mode"] == "NF"], m[m["mode"] == "NF"]
    row = {"newly": int(new.sum()), "newly_nf": int((new & (h["mode"] == "NF")).sum()),
           "newly_18_20": int((new & (h.op >= 18)).sum()), "hard_p128": 100 * (h.c_eval > 0).mean(),
           "hard_p1": p1(h), "med_p1": p1(m), "med_nf_p1": p1(nf_m), "easy_p1": p1(e), "hard_nf_p1": p1(nf_h)}
    for op in range(15, 21):
        row[f"hard_nf_p1_op{op}"] = p1(nf_h[nf_h.op == op])
    return row


def allocation(run: str) -> np.ndarray | None:
    """prompts[step, level 0..20] for training steps 0-99; None if no source survives."""
    a = np.zeros((T, 21))
    for d in ("results/seeds_B", "results/stage1"):
        f = REPO / d / run / "sampler_log.jsonl"
        if f.exists():
            # every step event is a 1,024-prompt training batch: the old bandit's probe prompts sit inside its
            # batch at steps 0/25/50/75 (docs/bandit_v2.md section 1), so probe steps are training steps too
            steps = [r for r in map(json.loads, open(f)) if r.get("event") == "step"]
            assert all(sum(r["chosen"].values()) == 1024 for r in steps), run
            assert [r["step"] for r in steps] == list(range(T)), run
            for r in steps:
                for L, c in r["chosen"].items():
                    a[r["step"], int(L)] = c
            return a
    s = pd.read_csv(REPO / "results/staircase_B_levels.csv")
    s = s[s.run == run].sort_values("step")
    if s.empty:
        return None
    assert s.step.tolist() == list(range(T)), run
    window = s.arm.iloc[0] == "window"
    for t, k in zip(s.step, s.level):
        if window:
            for L, w in ((k - 1, 0.25), (k, 0.5), (k + 1, 0.25)):
                if L <= 20:
                    a[t, L] += w
        else:
            a[t, k] = 1.0
    return a


def steps_by_range(a: np.ndarray) -> dict:
    share = a / a.sum(axis=1, keepdims=True)
    return {"steps_11_14": share[:, 11:15].sum(), "steps_15_17": share[:, 15:18].sum(),
            "steps_18_20": share[:, 18:21].sum()}


def end_level(a: np.ndarray) -> float:
    top = np.argmax(a, axis=1)   # first = lower level on ties
    return float(np.median(top[90:100]))


def main():
    m = {k: metrics(r) for k, r in RUNS.items()}
    band = m["band"]
    VS = ["med_p1", "med_nf_p1", "easy_p1", "hard_nf_p1"] + [f"hard_nf_p1_op{o}" for o in range(15, 21)]
    vs = {k: {f"{c}_vs_band": v[c] - band[c] for c in VS} for k, v in m.items()}
    # The submitted Table 2 subtracted pass@1 values each rounded to 3 decimals as fractions (found 2026-12-30: all
    # 21 published cells match this, while the exact difference differs by 0.1 in 4 of them, e.g. tau=0.1 hard NF
    # 13.59 exact vs 13.5 published). Both are written: *_vs_band exact, *_vs_band_pub in the published convention.
    pub = lambda x: round(x / 100, 3) * 100  # noqa: E731
    for k, v in m.items():
        vs[k].update({f"{c}_vs_band_pub": round(pub(v[c]) - pub(band[c]), 1) for c in VS})
    alloc = {k: allocation(r) for k, r in RUNS.items()}

    # ---- reproduction checks (stop on any mismatch) ----
    t1 = {"window": 0.284, "tau1_s0": 0.278, "tau3": 0.321, "tau5": 0.260, "band": 0.167, "uniform": 0.271,
          "control": 0.314}
    for k, v in t1.items():
        assert round(m[k]["hard_p1"] / 100, 3) == v, (k, m[k]["hard_p1"], v)
    t2 = {  # docs/results_fixed_reward.md l. 143-147, column B
        "tau3": {"med_p1": -2.6, "med_nf_p1": -2.5, "easy_p1": -1.1, "hard_nf_p1": 22.3,
                 "hard_nf_p1_op15": 10.7, "hard_nf_p1_op16": 28.6, "hard_nf_p1_op17": 45.1},
        "tau1_s0": {"med_p1": -8.3, "med_nf_p1": -8.6, "easy_p1": -2.4, "hard_nf_p1": 13.5,
                    "hard_nf_p1_op15": -3.4, "hard_nf_p1_op16": 4.8, "hard_nf_p1_op17": 32.7},
        "window": {"med_p1": -8.9, "med_nf_p1": -9.5, "easy_p1": -2.6, "hard_nf_p1": 14.7,
                   "hard_nf_p1_op15": -8.2, "hard_nf_p1_op16": 6.1, "hard_nf_p1_op17": 38.9},
    }
    for k, d in t2.items():
        for c, v in d.items():
            assert vs[k][f"{c}_vs_band_pub"] == v, (k, c, vs[k][f"{c}_vs_band_pub"], v)
            assert abs(vs[k][f"{c}_vs_band"] - v) < 0.1, (k, c, vs[k][f"{c}_vs_band"], v)   # exact within 0.1
    for k, want in (("tau3", (15, 85, 0)), ("tau1_s0", (12, 31, 57))):
        got = tuple(round(x) for x in steps_by_range(alloc[k]).values())
        assert got == want, (k, got, want)
    s81 = {  # docs/bandit_v2.md 8.1: newly, op 18-20, normal newly, medium vs band (1 dp), easy (1 dp)
        "old_bandit": (66, 10, 40, -0.4, 96.4), "uncapped": (114, 39, 70, -0.4, 96.2),
        "cap_s0": (121, 48, 73, -2.8, 95.7)}
    for k, (n, n18, nnf, mv, e) in s81.items():
        got = (m[k]["newly"], m[k]["newly_18_20"], m[k]["newly_nf"], round(vs[k]["med_p1_vs_band"], 1))
        assert got == (n, n18, nnf, mv), (k, got)
        # 8.1 printed easy at 1 dp from a 2-dp value (cap: 95.646 -> 95.65 -> 95.7), so allow the double rounding
        assert abs(m[k]["easy_p1"] - e) <= 0.06, (k, m[k]["easy_p1"], e)
    s121 = {  # docs/bandit_v2.md 12.1: R, op 18-20, normal newly, M (2 dp), easy (2 dp)
        "cap_s0": (121, 48, 73, 71.18, 95.65), "cap_s1": (117, 42, 72, 70.90, 95.40),
        "cap_s2": (115, 43, 71, 70.84, 95.19), "tau1_s0": (115, 44, 70, 65.67, 94.22),
        "tau1_s1": (120, 45, 73, 66.90, 94.53), "tau1_s2": (118, 45, 72, 65.80, 94.07)}
    for k, (R, n18, nnf, M, e) in s121.items():
        got = (m[k]["newly"], m[k]["newly_18_20"], m[k]["newly_nf"], round(m[k]["med_p1"], 2),
               round(m[k]["easy_p1"], 2))
        assert got == (R, n18, nnf, M, e), (k, got)
    assert round(band["med_p1"], 4) == 74.0098, band["med_p1"]
    print("reproduction checks: all passed")

    # ---- Table 1 rows (E6 + cross-checks) ----
    rows = []
    for k, r in RUNS.items():
        rows.append({"label": k, "run": r, **{c: m[k][c] for c in
                     ("newly", "newly_nf", "newly_18_20", "hard_p128", "hard_p1", "med_p1", "easy_p1")},
                     "med_vs_band": vs[k]["med_p1_vs_band"]})
    t1df = pd.DataFrame(rows)
    for arm in ("cap", "tau1"):
        g = t1df[t1df.label.isin([f"{arm}_s{s}" for s in range(3)])]
        mean = g.drop(columns=["label", "run"]).mean()
        t1df = pd.concat([t1df, pd.DataFrame([{"label": f"{arm}_mean3", "run": "mean of seeds 0-2", **mean}])],
                         ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t1df.round(4).to_csv(OUT / "table1_rows.csv", index=False)

    # ---- Table 2 columns (E5) ----
    cols = []
    for k in ("tau3", "tau1_s0", "tau1_s1", "tau1_s2", "window", "cap_s0", "cap_s1", "cap_s2", "old_bandit",
              "uncapped", "control"):
        a = alloc[k]
        st = steps_by_range(a) if a is not None else {}
        el = end_level(a) if (a is not None and k.startswith(("cap", "old", "uncapped"))) else np.nan
        cols.append({"label": k, "run": RUNS[k], **st, "end_level": el, **vs[k]})
    t2df = pd.DataFrame(cols)
    for arm in ("cap", "tau1"):
        g = t2df[t2df.label.isin([f"{arm}_s{s}" for s in range(3)])]
        mean = g.drop(columns=["label", "run"]).mean()
        # the published rounding convention is defined per run, not for a mean: leave it empty on mean rows
        mean[[c for c in mean.index if c.endswith("_pub")]] = np.nan
        t2df = pd.concat([t2df, pd.DataFrame([{"label": f"{arm}_mean3", "run": "mean of seeds 0-2", **mean}])],
                         ignore_index=True)
    t2df.round(3).to_csv(OUT / "table2_columns.csv", index=False)

    pd.set_option("display.width", 250)
    print(t1df.round(3).to_string(index=False))
    print()
    print(t2df.round(2).T.to_string())


if __name__ == "__main__":
    main()
