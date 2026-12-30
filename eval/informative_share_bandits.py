"""Share of informative GRPO groups for the bandit arms, with the definition the report used (main.tex l. 404-407).

Definition (settled 2026-12-29). The report's number is the share of all training groups, over the whole run (every
"step" event of sampler_log.jsonl, steps 0-99, probe prompts included), whose 6 answers were neither all right nor
all wrong under the arm's own training reward. Every group (= prompt) is weighted equally:
    share = sum_t sum_L chosen_t[L] * informative_frac_t[L]  /  sum_t sum_L chosen_t[L]
This is eval/untrained_levels.py::exposure, aggregated by eval/aggregate_seeds.py into
results/seeds_gradient_budget.csv (informative_frac_mean), which report/tables/main_results.tex printed. The per-level
field informative_frac_t[L] is written by samplers/verl_adapter.py (l. 191-201): groups at level L with
0 < (answers with score >= success_threshold) < 6, over groups at level L. docs/results_fixed_reward.md section 6
states the same definition for the column-B values the report quotes (tau=0.5 42.3%, window 22.9%).

Reproduction check: the column-B runs' sampler logs were lost in the 2026-12-23 scratch reset, so the column-B values
cannot be recomputed. The column-A values can, from results/sampler_levels.csv (the per-step share of informative
groups, written by eval/plot_sampler_levels.py from the same logs before the reset). They must reproduce
  * results/seeds_gradient_budget.csv (3-seed means, via exposure), and
  * docs/results_fixed_reward.md section 6, column A, seed 0 (the table that holds the quoted column-B values).
The per-step table drops the old bandit's probe prompts at its 4 probe steps, so the bandit is compared loosely.

    $EDGE_PY eval/informative_share_bandits.py  ->  results/mechanism/informative_share_bandits.csv
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/mechanism"

# column-A seed-0 values, docs/results_fixed_reward.md section 6 (%)
PUB_A_S0 = {"fixed_band_s0": 35.4, "threshold_tau1_s0": 25.0, "threshold_tau3_s0": 33.9, "threshold_tau5_s0": 40.1,
            "uniform_s0": 18.8, "uniform_11_17_s0": 28.6}
# column-B values the report quotes or rests on (docs/results_fixed_reward.md section 6 = docs/progress_report.md 6.5),
# with hard newly solved (report Table 1, column B)
PUB_B = {"fixed band": (31.9, 59), "tau=0.5": (42.3, 88), "tau=0.3": (41.2, 109), "tau=0.1": (25.8, 115),
         "window": (22.9, 120), "uniform 2-20": (16.3, 101), "range control": (27.9, 113)}
BANDITS = {"old bandit (B)": ("results/stage1", "bandit_fixedreward_s0", 66),
           "uncapped bandit": ("results/stage1", "bandit_exp3_fixedreward_s0", 114),
           "capped bandit": ("results/stage1", "bandit_exp3_cap_fixedreward_s0", 121)}
SEEDS = {"capped bandit s1": "bandit_exp3_cap_fixedreward_s1", "capped bandit s2": "bandit_exp3_cap_fixedreward_s2",
         "tau=0.1 s1": "threshold_tau1_fixedreward_s1", "tau=0.1 s2": "threshold_tau1_fixedreward_s2"}


def exposure_share(log: Path) -> dict:
    """The report's definition, plus the share by level band and the per-step mean for comparison."""
    g = inf = 0.0
    band = {k: [0.0, 0.0] for k in ("op2-10", "op11-14", "op15-17", "op18-20")}
    per_step, steps, probes = [], 0, 0
    for line in open(log):
        d = json.loads(line) if line.strip() else {}
        if d.get("event") != "step":
            continue
        steps += 1
        probes += bool(d.get("probe"))
        fr = d.get("informative_frac", {})
        sg = si = 0.0
        for L, c in d["chosen"].items():
            x = c * float(fr.get(L, 0.0))
            g, inf, sg, si = g + c, inf + x, sg + c, si + x
            k = "op2-10" if int(L) <= 10 else "op11-14" if int(L) <= 14 else "op15-17" if int(L) <= 17 else "op18-20"
            band[k][0] += c
            band[k][1] += x
        per_step.append(si / sg)
    assert steps == 100, (log, steps)
    out = {"share": 100 * inf / g, "per_step_mean": 100 * sum(per_step) / len(per_step), "groups": int(g),
           "probe_steps": probes}
    for k, (c, x) in band.items():
        out[f"informative_{k}_pct_of_all_groups"] = 100 * x / g
        out[f"groups_{k}_pct"] = 100 * c / g
    return out


def main():
    # 1. reproduction, column A, from the per-step table
    sl = pd.read_csv(REPO / "results/sampler_levels.csv")
    per_run = sl.groupby("run").informative_trained.mean() * 100
    for run, v in PUB_A_S0.items():
        assert round(per_run[run], 1) == v, (run, per_run[run], v)
    gb = pd.read_csv(REPO / "results/seeds_gradient_budget.csv").set_index("method")
    by_m = per_run.groupby(per_run.index.str.replace(r"_s\d+$", "", regex=True)).mean()   # method = run id minus seed
    rep = []
    for m, v in by_m.items():
        pub = 100 * gb.loc[m, "informative_frac_mean"]
        if m != "bandit":
            assert abs(v - pub) < 0.06, (m, v, pub)
        rep.append({"method": m, "per_step_mean_from_sampler_levels": round(v, 2), "published_exposure": round(pub, 2)})
    print("Reproduction, column A (3-seed means; seed-0 values of docs/results_fixed_reward.md 6 also asserted):")
    print(pd.DataFrame(rep).to_string(index=False))

    # 2. the bandits (Stage 1, seed 0) and the seed runs
    rows = []
    for name, (d, run, newly) in BANDITS.items():
        rows.append({"arm": name, "run": run, "newly_solved": newly, **exposure_share(REPO / d / run / "sampler_log.jsonl")})
    for name, run in SEEDS.items():
        rows.append({"arm": name, "run": run, "newly_solved": None,
                     **exposure_share(REPO / "results/seeds_B" / run / "sampler_log.jsonl")})
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(OUT / "informative_share_bandits.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nBandits and seeds (report definition = 'share'):")
    print(t[["arm", "share", "per_step_mean", "probe_steps", "informative_op11-14_pct_of_all_groups",
             "informative_op15-17_pct_of_all_groups", "informative_op18-20_pct_of_all_groups",
             "groups_op15-17_pct", "groups_op18-20_pct"]].round(1).to_string(index=False))

    # 3. does the share predict reach? column B, seed 0 (published values) with and without the bandits
    b = pd.DataFrame([{"arm": k, "share": v[0], "newly": v[1]} for k, v in PUB_B.items()])
    b10 = pd.concat([b, t[t.newly_solved.notna()][["arm", "share", "newly_solved"]]
                     .rename(columns={"newly_solved": "newly"})], ignore_index=True)
    for lab, x in (("seven column-B arms", b), ("ten (with the bandits)", b10)):
        r, p = spearmanr(x.share, x.newly)
        print(f"Spearman(informative share, newly solved), {lab}: {r:+.2f} (p {p:.2f})")
    print(b10.sort_values("share", ascending=False).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
