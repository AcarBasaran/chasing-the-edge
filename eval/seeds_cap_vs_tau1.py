"""Seeds of the capped bandit and tau=0.1 (fixed grader), read with the rule fixed in docs/bandit_v2.md section 10.

Three seeds per arm: seed 0 (Stage 1 / column B) plus seeds 1-2 (slurm/seeds_chain.sh). Measures as in section 10.1,
computed as in eval/report_s02_reach_vs_reliability_bandits.py from the per-problem tables:
  R = hard-set problems newly solved (base 0/128, run > 0/128; 204 problems)
  M = medium pass@1 (800 problems, mean of correct/128), in %
  C = 74.0098 - M (the fixed band's medium pass@1, column B seed 0), in points
Rule 1 (10.2): d = mean R(cap) - mean R(tau1); |d| <= 8 matches, 9-15 suggestive, > 15 likely real.
Rule 2 (10.3): all 9 cap-vs-tau1 pairs have M(cap) > M(tau1); if so r = mean C(cap) / mean C(tau1), one decimal,
  "about a third" only if 0.29 <= r < 0.42. If not: ranges, "suggestive"; if mean C(cap) >= mean C(tau1): "no
  reliability advantage".
Descriptive only (10.5): op 18-20 newly solved, normal newly, easy pass@1, medium pass@1 by level, behaviour by the
section 5.1 rule, prompt share by level, problem-level overlap.

Seed 0 is first checked against the numbers the docs printed (section 10.1 table; section 8.1 behaviour of the cap).
    $EDGE_PY eval/seeds_cap_vs_tau1.py  ->  results/seeds_B/seeds_{per_seed,behaviour,prompt_share,overlap}.csv,
                                            results/seeds_B/seeds_rule.txt
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/seeds_B"
BAND_M = 74.0098
ARMS = {"cap": "bandit_exp3_cap_fixedreward_s{}", "tau1": "threshold_tau1_fixedreward_s{}"}
SEEDS = (0, 1, 2)
T, LEVELS = 100, list(range(2, 21))


def table_path(run: str) -> Path:
    for p in (REPO / "results/seeds_B" / run / f"{run}.csv", REPO / "results/stage1" / run / f"{run}.csv",
              REPO / "results/per_problem_fixed" / f"{run}.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(run)


_modes: dict[str, str] = {}


def modes() -> dict[str, str]:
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
    assert d["mode"].notna().all(), run
    return d


def outcomes(run: str) -> tuple[dict, set]:
    d = per_problem(run)
    h, m, e = (d[d.split == s] for s in ("test_hard", "test_medium", "test_easy"))
    assert len(h) == 204 and len(m) == 800 and (h.n == 128).all() and (m.n == 128).all() and (e.n == 128).all(), run
    new = (h.c_base == 0) & (h.c_eval > 0)
    M = 100 * (m.c_eval / m.n).mean()
    row = {"R": int(new.sum()), "M": M, "C": BAND_M - M, "op18_20": int((new & (h.op >= 18)).sum()),
           "normal_newly": int((new & (h["mode"] == "NF")).sum()), "easy_p1": 100 * (e.c_eval / e.n).mean()}
    for L in range(11, 15):
        x = m[m.op == L]
        row[f"med_op{L}"] = 100 * (x.c_eval / x.n).mean()
    return row, set(h.uid[new])


def allocation(run: str) -> np.ndarray | None:
    """prompts[step, level] for training steps 0-99 from the run's sampler log; tau=0.1 seed 0's log was lost in the
    scratch reset, so its single level per step comes from results/staircase_B_levels.csv."""
    a = np.zeros((T, len(LEVELS)))
    for d in ("results/seeds_B", "results/stage1"):
        f = REPO / d / run / "sampler_log.jsonl"
        if f.exists():
            steps = [r for r in map(json.loads, open(f)) if r.get("event") == "step" and not r.get("probe")]
            assert [r["step"] for r in steps] == list(range(T)), run
            for r in steps:
                for L, c in r["chosen"].items():
                    a[r["step"], int(L) - 2] = c
            return a
    s = pd.read_csv(REPO / "results/staircase_B_levels.csv")
    s = s[s.run == run].sort_values("step")
    if s.step.tolist() != list(range(T)):
        return None
    for t, k in zip(s.step, s.level):
        a[t, k - 2] = 1024
    return a


def behaviour(a: np.ndarray) -> dict:
    """Section 5.1: top level = most prompts (ties to the lower level)."""
    top = np.array([LEVELS[int(np.argmax(a[t]))] for t in range(T)])   # argmax returns the first = lower level
    s15 = a[50:100, 15 - 2:].sum() / a[50:100].sum()
    end = float(np.median(top[90:100]))
    in_med = float(np.mean((top[25:100] >= 11) & (top[25:100] <= 14)))
    run_len, longest, longest_end = 0, 0, -1
    for t in range(T):
        run_len = run_len + 1 if top[t] >= 15 else 0
        if run_len > longest:
            longest, longest_end = run_len, t
    locked = in_med >= 0.8 and s15 < 0.2
    if locked:
        cls = "locked"
    elif end >= 15:
        cls = "climbed"
    elif longest >= 5 and end <= 13:
        cls = "drifted back"
    else:
        cls = "wandered"
    return {"op15_share_50_99": 100 * s15, "end_level": end, "top_in_11_14_25_99": 100 * in_med,
            "longest_run_ge15": longest,
            "longest_run_steps": f"{longest_end - longest + 1}-{longest_end}" if longest else "", "class": cls}


def main():
    per, sets, beh, share = [], {}, [], []
    for arm, pat in ARMS.items():
        for s in SEEDS:
            run = pat.format(s)
            row, newset = outcomes(run)
            per.append({"arm": arm, "seed": s, "run": run, **row})
            sets[(arm, s)] = newset
            a = allocation(run)
            if a is not None:
                beh.append({"arm": arm, "seed": s, "run": run, **behaviour(a)})
                tot = a.sum()
                for L in LEVELS:
                    share.append({"arm": arm, "seed": s, "level": L, "share_run": 100 * a[:, L - 2].sum() / tot,
                                  "share_50_99": 100 * a[50:, L - 2].sum() / a[50:].sum()})
    per, beh, share = pd.DataFrame(per), pd.DataFrame(beh), pd.DataFrame(share)

    # seed 0 must reproduce the printed numbers (docs 10.1; 8.1 for the cap's behaviour)
    p0 = per[per.seed == 0].set_index("arm")
    assert p0.loc["cap", "R"] == 121 and abs(p0.loc["cap", "M"] - 71.1807) < 5e-4, p0.loc["cap"]
    assert p0.loc["tau1", "R"] == 115 and abs(p0.loc["tau1", "M"] - 65.6719) < 5e-4, p0.loc["tau1"]
    assert (p0.loc["cap", "op18_20"], p0.loc["cap", "normal_newly"]) == (48, 73)
    assert (p0.loc["tau1", "op18_20"], p0.loc["tau1", "normal_newly"]) == (44, 70)
    b0 = beh[(beh.arm == "cap") & (beh.seed == 0)].iloc[0]
    assert round(b0.op15_share_50_99, 1) == 95.1 and b0.end_level == 18 and b0.longest_run_ge15 == 77, b0

    # overlap of the hard newly-solved sets: Jaccard for every pair of the six runs
    ov = []
    for (k1, s1), (k2, s2) in itertools.combinations(sets, 2):
        A, B = sets[(k1, s1)], sets[(k2, s2)]
        kind = "within " + k1 if k1 == k2 else "between"
        ov.append({"run_a": f"{k1}_s{s1}", "run_b": f"{k2}_s{s2}", "kind": kind, "both": len(A & B),
                   "only_a": len(A - B), "only_b": len(B - A), "jaccard": len(A & B) / len(A | B)})
    ov = pd.DataFrame(ov)

    OUT.mkdir(parents=True, exist_ok=True)
    per.round(4).to_csv(OUT / "seeds_per_seed.csv", index=False)
    beh.round(2).to_csv(OUT / "seeds_behaviour.csv", index=False)
    share.round(3).to_csv(OUT / "seeds_prompt_share.csv", index=False)
    ov.round(4).to_csv(OUT / "seeds_overlap.csv", index=False)

    # the rule (sections 10.2-10.4)
    g = {k: per[per.arm == k].sort_values("seed") for k in ARMS}
    mR = {k: g[k].R.mean() for k in ARMS}
    mM = {k: g[k].M.mean() for k in ARMS}
    mC = {k: g[k].C.mean() for k in ARMS}
    d = mR["cap"] - mR["tau1"]
    band = lambda x: "no difference" if abs(x) <= 8 else ("suggestive" if abs(x) <= 15 else "likely real")  # noqa
    reach = "matches" if abs(d) <= 8 else ("cap lower" if d < 0 else "cap higher")
    pairs = [(a, b) for a in g["cap"].M for b in g["tau1"].M]
    wins = sum(a > b for a, b in pairs)
    holds = wins == 9
    r = mC["cap"] / mC["tau1"]
    if holds:
        rel = "holds"
    elif mC["cap"] >= mC["tau1"]:
        rel = "means reverse"
    else:
        rel = "fails, cap mean better"
    third = 0.29 <= r < 0.42
    sd = lambda x: float(np.std(x, ddof=1))  # noqa: E731
    # Acar, 2026-12-29: whether every cap seed lands in the same section-5.1 class goes first, ahead of the rule.
    capb = beh[beh.arm == "cap"].sort_values("seed")
    classes = dict(zip(capb.seed, capb["class"]))
    same = len(set(classes.values())) == 1 and len(classes) == len(SEEDS)
    head = (f"CAP BEHAVIOUR: all {len(classes)} seeds '{next(iter(classes.values()))}'" if same else
            "CAP BEHAVIOUR DIFFERS BETWEEN SEEDS: " + ", ".join(f"seed {s} {c}" for s, c in classes.items()))
    lines = [
        "Seeds: capped bandit vs tau=0.1, fixed grader, three seeds each (docs/bandit_v2.md section 10)",
        "",
        head + "  (section 5.1 classes; " + "; ".join(
            f"seed {r.seed}: op15+ {r.op15_share_50_99:.1f}%, end op {r.end_level:g}" for r in capb.itertuples()) + ")",
        "",
        per[["arm", "seed", "R", "M", "C", "op18_20", "normal_newly", "easy_p1", "med_op11", "med_op12",
             "med_op13", "med_op14"]].round(2).to_string(index=False),
        "",
        *(f"{k:5s} R {'/'.join(map(str, g[k].R))} mean {mR[k]:.2f} (sd {sd(g[k].R):.2f}) | "
          f"M {'/'.join(f'{x:.2f}' for x in g[k].M)} mean {mM[k]:.2f} (sd {sd(g[k].M):.2f}) | "
          f"C {'/'.join(f'{x:.2f}' for x in g[k].C)} mean {mC[k]:.2f}" for k in ARMS),
        "",
        f"Rule 1 (10.2): d = {d:+.2f} -> |d| {'<=' if abs(d) <= 8 else '>'} 8: {reach} ({band(d)})",
        f"Rule 2 (10.3): cap M > tau1 M in {wins} of 9 pairs -> {rel}",
        f"  ranges: M cap {g['cap'].M.min():.2f}-{g['cap'].M.max():.2f}, tau1 {g['tau1'].M.min():.2f}-"
        f"{g['tau1'].M.max():.2f}; C cap {g['cap'].C.min():.2f}-{g['cap'].C.max():.2f}, tau1 "
        f"{g['tau1'].C.min():.2f}-{g['tau1'].C.max():.2f}",
        f"  r = mean C(cap) / mean C(tau1) = {mC['cap']:.3f} / {mC['tau1']:.3f} = {r:.3f} -> quoted {r:.1f}; "
        f"'about a third' {'allowed' if third else 'NOT allowed'} (0.29 <= r < 0.42)",
        f"  (1/C(6,3) = {1 / math.comb(6, 3):.2f}: the one-sided chance of 9/9 if the arms do not differ)",
        f"Row of 10.4: reach {reach}, reliability {rel}",
        "",
        "Behaviour (section 5.1 rule):",
        beh.round(1).to_string(index=False),
        "",
        "Overlap of hard newly-solved sets (Jaccard), mean by kind:",
        ov.groupby("kind").jaccard.agg(["mean", "min", "max", "count"]).round(3).to_string(),
    ]
    txt = "\n".join(lines)
    (OUT / "seeds_rule.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
