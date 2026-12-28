"""Why does the capped bandit keep its reliability? Prompt budget by level, from the logs we have (no GPU).

Hypothesis tested (2026-12-28), NOT SUPPORTED (docs/bandit_v2.md section 11.3): that the cap arm keeps its reliability
because its 1% floor keeps it practising op 11-14 while it trains at the top, where tau=0.1 never returns. Measured for
every column-B seed-0 arm:
  1. share of the 100 x 1,024-prompt budget at op 11-14 and at op 18-20, over the run, steps 50-99 and 75-99;
  2. prompts per medium level (op 11, 12, 13, 14) against each arm's medium pass@1 per level (fixed grader);
  3. the cap arm's own training success on op 11-14 over the run (from its floor prompts), and tau=0.1's medium pass@1
     at steps 25/50/75/100 (the only arm with medium-set checkpoints).

Per-step prompts per level, by source:
  * bandits (Stage 1): sampler_log.jsonl "chosen" (exact counts, probes included for the old bandit);
  * tau=0.1/0.3/0.5: one level per step (results/staircase_B_levels.csv, = the logs' stall_law_segments_fixed.csv),
    all 1,024 prompts on it;
  * window: centre per step (results/staircase_B_levels.csv, recovered from the report PDF); prompts drawn
    25/50/25 over k-1, k, k+1 (renormalised at op 20), so its counts are expectations (sd of a share over the run
    ~0.1 points);
  * fixed band, range control, uniform: by construction (uniform over op 11-14, 11-19, 2-20), also expectations.
    $EDGE_PY eval/mechanism_prompt_share.py   ->  results/mechanism/*.csv
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=FutureWarning)       # pandas groupby.apply
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/mechanism"
B, T = 1024, 100
RUN = {"band": "fixed_band_fixedreward_s0", "control": "uniform_11_19_fixedreward_s0",
       "uniform": "uniform_s0_fixedreward", "tau5": "threshold_tau5_s0_fixedreward",
       "tau3": "threshold_tau3_s0_fixedreward", "tau1": "threshold_tau1_fixedreward_s0",
       "window": "window_next_fixedreward_s0", "bandit_old": "bandit_fixedreward_s0",
       "bandit_exp3": "bandit_exp3_fixedreward_s0", "bandit_cap": "bandit_exp3_cap_fixedreward_s0"}
LEVELS = list(range(2, 21))


def table(run: str) -> pd.DataFrame:
    p = REPO / "results/per_problem_fixed" / f"{run}.csv"
    if not p.exists():
        p = REPO / "results/stage1" / run / f"{run}.csv"
    return pd.read_csv(p)


def allocation(arm: str) -> np.ndarray:
    """prompts[step, level] for steps 0-99, levels 2-20 (column index = level - 2)."""
    a = np.zeros((T, len(LEVELS)))
    if arm.startswith("bandit"):
        steps = [json.loads(l) for l in open(REPO / "results/stage1" / RUN[arm] / "sampler_log.jsonl")]
        steps = [r for r in steps if r["event"] == "step"]
        assert [r["step"] for r in steps] == list(range(T)), arm
        for r in steps:
            for L, c in r["chosen"].items():
                a[r["step"], int(L) - 2] = c
    elif arm in ("tau1", "tau3", "tau5", "window"):
        s = pd.read_csv(REPO / "results/staircase_B_levels.csv")
        s = s[s.arm == arm].sort_values("step")
        assert s.step.tolist() == list(range(T)), arm
        for t, k in zip(s.step, s.level):
            if arm == "window":
                lv = {L: w for L, w in ((k - 1, .25), (k, .5), (k + 1, .25)) if L in LEVELS}
                tot = sum(lv.values())
                for L, w in lv.items():
                    a[t, L - 2] = B * w / tot
            else:
                a[t, k - 2] = B
    else:
        lv = {"band": range(11, 15), "control": range(11, 20), "uniform": range(2, 21)}[arm]
        for L in lv:
            a[:, L - 2] = B / len(lv)
    assert np.allclose(a.sum(1), B), (arm, a.sum(1)[:5])
    return a


def share(a, lo, hi, t0=0, t1=T):
    return a[t0:t1, lo - 2:hi - 1].sum() / a[t0:t1].sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    band_med = table(RUN["band"])
    band_med = band_med[band_med.split == "test_medium"]
    band_lvl = band_med.groupby("op").apply(lambda g: (g.c_eval / g.n).mean())
    rows, lvl_rows = [], []
    alloc = {}
    for arm, run in RUN.items():
        a = alloc[arm] = allocation(arm)
        df = table(run)
        med = df[df.split == "test_medium"]
        m_lvl = med.groupby("op").apply(lambda g: (g.c_eval / g.n).mean())
        last_low = max([t for t in range(T) if a[t, 9:13].sum() > 0], default=-1)   # op 11-14 = columns 9..12
        rows.append({"arm": arm, "run": run,
                     "op11_14_share_run": share(a, 11, 14), "op11_14_share_50_99": share(a, 11, 14, 50),
                     "op11_14_share_75_99": share(a, 11, 14, 75),
                     "op11_14_prompts_per_step_50_99": a[50:, 9:13].sum() / 50,
                     "op18_20_share_run": share(a, 18, 20), "op18_20_share_50_99": share(a, 18, 20, 50),
                     "last_step_with_op11_14": last_low,
                     "medium_p1": 100 * (med.c_eval / med.n).mean(),
                     "medium_vs_band": 100 * ((med.c_eval / med.n).mean() - (band_med.c_eval / band_med.n).mean())})
        for L in range(11, 15):
            lvl_rows.append({"arm": arm, "level": L, "prompts_run": a[:, L - 2].sum(),
                             "prompts_0_24": a[:25, L - 2].sum(), "prompts_25_49": a[25:50, L - 2].sum(),
                             "prompts_50_99": a[50:, L - 2].sum(), "medium_p1": 100 * m_lvl[L],
                             "medium_vs_band": 100 * (m_lvl[L] - band_lvl[L])})
    t = pd.DataFrame(rows).set_index("arm")
    lv = pd.DataFrame(lvl_rows)
    t.round(4).to_csv(OUT / "prompt_share_by_arm.csv")
    lv.round(4).to_csv(OUT / "medium_level_prompts.csv", index=False)

    pd.set_option("display.width", 220)
    print(t[["op11_14_share_run", "op11_14_share_50_99", "op11_14_share_75_99", "op11_14_prompts_per_step_50_99",
             "op18_20_share_run", "op18_20_share_50_99", "last_step_with_op11_14", "medium_p1",
             "medium_vs_band"]].round(4).to_string())
    print()
    piv = lv.pivot(index="level", columns="arm")
    print("prompts per medium level, whole run / steps 50-99:")
    print(piv["prompts_run"][["bandit_cap", "tau1", "window", "bandit_exp3", "control", "band"]].round(0).to_string())
    print(piv["prompts_50_99"][["bandit_cap", "tau1", "window"]].round(0).to_string())
    print("medium pass@1 vs band, by level (points):")
    print(piv["medium_vs_band"][["bandit_cap", "tau1", "window", "bandit_exp3", "control"]].round(2).to_string())
    adv = pd.DataFrame({f"cap_minus_{o}": piv["medium_p1"]["bandit_cap"] - piv["medium_p1"][o] for o in ("tau1", "window")})
    print("cap advantage by level (points):"); print(adv.round(2).to_string())

    # 3a. the cap arm's own training success at op 11-14 (floor prompts), pooled per 10 steps
    steps = [json.loads(l) for l in open(REPO / "results/stage1" / RUN["bandit_cap"] / "sampler_log.jsonl")]
    steps = [r for r in steps if r["event"] == "step"]
    tr = []
    for t0 in range(0, T, 10):
        row = {"steps": f"{t0}-{t0 + 9}"}
        for L in range(11, 15):
            k = n = 0
            for r in steps[t0:t0 + 10]:
                if str(L) in r["n"]:
                    n += r["n"][str(L)]; k += r["p"][str(L)] * r["n"][str(L)]
            row[f"op{L}_p"] = k / n if n else np.nan
            row[f"op{L}_n"] = n
        tr.append(row)
    tr = pd.DataFrame(tr)
    tr.round(4).to_csv(OUT / "cap_training_success_op11_14.csv", index=False)
    print("cap arm, training success on op 11-14 (training reward, T=1.0), per 10 steps:")
    print(tr.round(3).to_string(index=False))

    # 3b. medium pass@1 at steps 25/50/75/100. Only tau=0.1 B's checkpoints were evaluated on the medium set (the
    #     band's and the control's are hard-set only; the cap's step-25/50/75 models are kept but not evaluated).
    ck = []
    for arm in ("tau1",):
        for s in (25, 50, 75, 100):
            p = (REPO / "results/per_problem_ckpt_fixed" / f"{RUN[arm]}_step{s}.csv") if s < 100 else None
            df = pd.read_csv(p) if p is not None else table(RUN[arm])
            med = df[df.split == "test_medium"]
            row = {"arm": arm, "step": s, "medium_p1": 100 * (med.c_eval / med.n).mean()}
            for L in range(11, 15):
                g = med[med.op == L]
                row[f"op{L}"] = 100 * (g.c_eval / g.n).mean()
            ck.append(row)
    ck = pd.DataFrame(ck)
    ck.round(3).to_csv(OUT / "medium_over_training.csv", index=False)
    print("tau=0.1 B, medium pass@1 over training (fixed grader; last op 11-14 prompt at step 11):")
    print(ck.round(2).to_string(index=False))

    # 4. exploratory: shares of op 15-16 / 17 / 18-20 per arm, and the rank correlation of the medium cost with each
    sh = pd.DataFrame({arm: {"op15_16_run": share(a, 15, 16), "op17_run": share(a, 17, 17),
                             "op15_16_50_99": share(a, 15, 16, 50), "op17_50_99": share(a, 17, 17, 50)}
                       for arm, a in alloc.items()}).T
    sh.round(4).to_csv(OUT / "upper_level_share_by_arm.csv")
    cost = -t.medium_vs_band
    for col in ("op11_14_share_run", "op18_20_share_run", "op18_20_share_50_99"):
        r, p = spearmanr(t[col], cost)
        print(f"Spearman(medium cost, {col}) over {len(t)} arms: {r:+.2f} (p {p:.3f})")


if __name__ == "__main__":
    main()
