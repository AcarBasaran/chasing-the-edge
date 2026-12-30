# Where every number in report/main.tex comes from (final report, started 2026-12-30)

One row per number or group of numbers, in report order. "Doc" is the place the number was first recorded, with the
check that produced it; "file" is the table in the repo it is computed from. Abbreviations: BV2 = docs/bandit_v2.md,
RFR = docs/results_fixed_reward.md, RS = docs/results_seeds.md, PR = docs/progress_report.md (archived Dec 12 prose).
Column B = the fixed parser in reward and evaluation (the body); column A = the paper's (Appendix B).

Run ids used below: band = `fixed_band_fixedreward_s0`; τ=0.1 = `threshold_tau1_fixedreward_s{0,1,2}`; τ=0.3 =
`threshold_tau3_s0_fixedreward`; τ=0.5 = `threshold_tau5_s0_fixedreward`; window = `window_next_fixedreward_s0`;
uniform = `uniform_s0_fixedreward`; range control = `uniform_11_19_fixedreward_s0`; old bandit =
`bandit_fixedreward_s0`; uncapped = `bandit_exp3_fixedreward_s0`; capped = `bandit_exp3_cap_fixedreward_s{0,1,2}`.
Per-problem tables: `results/per_problem_fixed/<run>.csv` (seven original arms), `results/stage1/<run>/<run>.csv`
(three bandits, seed 0), `results/seeds_B/<run>/<run>.csv` (seeds 1-2).

## Abstract and introduction

| number | file | doc |
|---|---|---|
| op 2-20, op 11-14, 100M parameters | the paper; CLAUDE.md | |
| cap 0.3, Hedge | `configs/rl_bandit_exp3_cap_fixedreward.yaml`, `samplers/core.py::Exp3Bandit` | BV2 §3 |
| climbs to op 17-19 (end levels 18 / 17 / 19) | `results/seeds_B/seeds_behaviour.csv` | BV2 §12 |
| 204 hard problems; base solves none | `results/per_problem_fixed/base.csv` (c=0 for all 204 hard) | RFR |
| 117.7 vs 117.7 (121/117/115 vs 115/120/118) | `results/seeds_B/seeds_per_seed.csv`, `seeds_rule.txt` | BV2 §12.1-12.2 |
| 59 for the band | `results/deck/s02_points.csv` | RFR |
| 9 seed pairs; 3.0 vs 7.9 (3.03, 7.88); "about a third" (r = 0.385) | `results/seeds_B/seeds_rule.txt` | BV2 §12.3 |
| ten samplers | Table 1 rows | |
| correlation +0.84 | `docs/figures/prototypes/steps_vs_reach_bandits_points.csv`; asserted in `eval/proto_steps_vs_reach.py` | BV2 §9 item 4, §13.5 |

## Approach

| number | file | doc |
|---|---|---|
| 1,024 problems, G = 6, 100 steps | `configs/rl_base.yaml` | CLAUDE.md |
| φ below 6% at p = 0.01, above 80% for 0.3 ≤ p ≤ 0.7 | Eq. 2 with G = 6 (5.85%; 88.2% at 0.3, 96.9% at 0.5) | arithmetic |
| δ = 0.1, clamp τ/2, two measurements, ≥ 64 answers | `samplers/core.py::Threshold`, `configs/rl_threshold_*.yaml` | CLAUDE.md |
| window 25/50/25, p̂ ≥ 0.05 | `samplers/core.py::Window`, `configs/rl_window_next_fixedreward.yaml` | PR §4 |
| old bandit: levels 2-20, m = 25, α = 0.3, ε = 0.1; probes 0.3% (304 of 102,400); 3 updates | `configs/rl_bandit.yaml`, `results/bandit_q.csv`, `results/bandit_phases.csv`, `results/sampler_levels.csv` | BV2 §1 |
| rebuilt bandit: op 11-20, K = 10, γ = 0.1 (1% floor), 5-step slope, ≥ 64 answers, 20th-80th percentile, η = 0.43, α = 0.01, cap 0.3 | `samplers/core.py::Exp3Bandit` (docstring and defaults), `configs/rl_bandit_exp3*_fixedreward.yaml` | BV2 §3, §6 |
| earlier runs' fastest improvement at p = 0.10-0.21 | `results/scurve.csv` | docs/results_seed0.md l. 123; docs/bandit_analysis.md §6 |
| about 375 GPU-hours for the whole project (330.6 to 2026-12-28 by sacct, plus 44.68 since) | sacct | BV2 §13.1 C16, §9 item 3 |
| 8-10 GPU-hours per run (timings survive only for the bandit and seed runs; the original arms' come from the submitted report) | `results/stage1/<run>/timing.csv`, `results/seeds_B/<run>/timing.csv` (9.1 / 9.7 / 7.9 h Stage 1; 9.9-10.1 h seeds) | BV2 §8, §12 |
| grader: l. 374 at ab728f0, `re.findall(r"[A-Za-z]", expr)` | upstream `utils/solution_dependency_graph.py` at ab728f0 (checked 2026-12-30) | BV2 §13.0 item 3 |
| "from the variables it uses" | the paper's camera-ready (PMLR 306), Appendix D | |
| 49 of 59 RL configurations (49 reward_fn / 4 dataset.py / 6 dataset_context.py) | upstream `scripts/**/*rl*` YAMLs at ab728f0 (checked 2026-12-30) | BV2 §13.0 item 3 |
| upstream status (repo, arXiv v1 only, camera-ready unchanged), PR #6 | checked 2026-12-30 | memory note; BV2 §13.0 P2 |

## Experimental setup

| number | file | doc |
|---|---|---|
| ~50k per level, 946k pool (946,492 = sum of `kept`: the 1,024-token filter only; test-set collisions were dropped from the test sets) | `results/heldout_prompt_filter_by_level.csv` | PR l. 265-268 |
| test sets 225 / 800 / 204 (105 normal, 99 equation) | `eval/build_testsets.py`; per-problem tables | PR §5 |
| all 32 within six points (largest gap 5.12) | `results/gate1_paper_comparison.csv` (`within_tol` True on every row) | docs/gate1.md l. 217 (PR l. 317's "31 of 32" predates the 200-per-level medium set) |
| within one point of the released checkpoint (seed 0 and the two-seed mean; seed 1's hard pass@1 is 1.26 off) | `results/gate3_released_rl_comparison.csv`, `results/seeds_by_set.csv` | docs/gate3.md l. 16 |
| n = 128, T = 0.7 | `eval/` harness configs | CLAUDE.md |
| band medium pass@1 74.0% (74.0098) | `results/deck/s02_points_bandits.csv` | BV2 §8.7, §10.1 |
| seed rule: ±8, 9 of 9, 1/20, [0.29, 0.42) | — | BV2 §10.2-10.3 |
| noise rule from column A spread (7) | `results/seeds_by_set.csv` | BV2 §5.1 |

## Results 5.1 (Table 1, Figure 2)

| number | file | doc |
|---|---|---|
| Table 1, seven original arms: reach, normal, op 18-20, cost | `results/deck/s02_points.csv`, `results/newly_solved_fixed.csv`, `results/hard_by_level.csv` | RFR §1 table; submitted Table 1 |
| Table 1, hard pass@1 of the seven arms (0.284 ... 0.167) | per-problem tables; reproduced by `eval/report_final_tables.py` | RFR l. 75-78 |
| Table 1, bandit rows: 66/40/10/0.4, 114/70/39/0.4, 121/73/48/2.8 | `results/stage1/<run>/newly_solved_fixed.csv`, `results/deck/s02_points_bandits.csv`; cross-checked in `results/final_report/table1_rows.csv` | BV2 §8.1 |
| Table 1, three-seed rows (means and ranges; normal 71.7 / 72.0; op 18-20 44.7 / 44.3) | `results/seeds_B/seeds_per_seed.csv`; `results/final_report/table1_rows.csv` | BV2 §12.1, §12.4 |
| Table 1, hard pass@1 of the bandit rows: 0.187 / 0.318 / 0.334; three-seed means 0.290 (τ=0.1: 27.79 / 29.63 / 29.54%) and 0.337 (capped: 33.40 / 34.08 / 33.65%) | `results/final_report/table1_rows.csv` (`eval/report_final_tables.py`, job 2430397, which first reproduced the seven published values) | E6, 2026-12-30 |
| "where it trained" / end levels | `results/stage1/<run>/sampler_log.jsonl`; `results/seeds_B/seeds_behaviour.csv`; `results/stall_law_segments_fixed.csv` | BV2 §8.1, §12 |
| Figure 2 (s15, capped bandit only; `eval/report_s15_success_by_level_bandits.py`): pass@128 by level | `results/deck/s15_points_bandits.csv` | |
| Figure 2 caption, the op-16 dip: 6 of 20 normal problems at op 16 pass through a value above 100 in the gold solution, no arm of Table 1 solves 5 of them, 3 of 18 at op 17; without them the ten arms average 83.6% (op 16) and 84.0% (op 17) | `results/final_report/op16_dip_count.csv`, `op16_dip_problems.csv`, `op16_dip_by_arm.csv` (`eval/op16_dip_count.py`, 2026-12-31, approved by Acar; same definition as the 2026-12-08 analysis) | submitted caption |
| Stage 1: 95.1%, end level 18, 121; 8 steps, end 13, 45%, 114; op 13 then 14, 3.3%, 66 | `results/stage1/<run>/sampler_log.jsonl` (§5.1 rules) | BV2 §8.1-8.4 |
| cap vs uncapped: 95% vs 45% at op 15+, 121 vs 114, +2.4 points of medium cost | `results/stage1/<run>/sampler_log.jsonl`, `results/deck/s02_points_bandits.csv` | BV2 §8.3 item 4 |
| step 25 / 50: 61 vs 73, 108 vs 106 | `results/stage1/timeline_hard_B.csv`, `results/deck/timeline_table_B.csv` | BV2 §8.1 |
| seeds: never top in op 11-14 after step 25 | `results/seeds_B/seeds_behaviour.csv` | BV2 §12 |
| M 70.84-71.18 vs 65.67-66.90; 3.03 / 7.88; 0.385 | `results/seeds_B/seeds_per_seed.csv`, `seeds_rule.txt` | BV2 §12.1, §12.3 |
| easy 95.2-95.6 vs 94.1-94.5 (capped 95.646 / 95.403 / 95.191; BV2 l. 1214 prints 95.7, a double rounding); every medium level | `results/seeds_B/seeds_per_seed.csv` | BV2 §12.4 |
| hard pass@1 0.337 vs 0.290, every capped seed above every τ=0.1 seed | `results/final_report/table1_rows.csv` | E6 |
| Jaccard 0.905 / 0.919; 103 solved by all six | `results/seeds_B/seeds_overlap.csv` | BV2 §12.4 |

## Results 5.2 (Figure 3: `eval/report_s09_staircase_bandits.py`, from `results/staircase_B_levels.csv` and the Stage 1 sampler logs)

| number | file | doc |
|---|---|---|
| band last-10-step success 0.86 / 0.79 / 0.66 / 0.57; 76-78% no gradient | `results/final_report/doc_trace.csv` (`eval/report_doc_trace.py`), read from the text labels of the committed figure `results/deck/s07_edge_above_band.pdf` (`eval/deck_s07_edge_above_band.py`, computed from the band's sampler log before it was lost on 2026-12-23). Op 13 is 0.66 there; RFR's table prints 0.67 (its averaging is not recorded), so the report changed to 0.66 on 2026-12-31 | RFR l. 224-236 |
| highest levels 14/15/16/19/20 and reach 59/88/109/115/120 | `results/stall_law_segments_fixed.csv`, `results/deck/s02_points.csv` | submitted §5.4 |
| 53-89% vs 24-40% at op 16-18 | `results/deck/s15_points_bandits.csv` (checked 2026-12-30 with the bandits: capped 75.0/83.3/76.5, uncapped 75.0/88.9/70.6; the old bandit does not leave the band) | submitted §5.4 |
| top five 113-121 | Table 1 | |
| +0.93 (p 0.003), +0.71 (p 0.07); +0.84 (p 0.002), +0.50 (p 0.14); 37.6% | `docs/figures/prototypes/steps_vs_reach_bandits_points.csv`, asserted by `eval/proto_steps_vs_reach.py` | BV2 §9 item 4, §13.5 |
| informative share: −0.50 (p 0.25), −0.30 (p 0.40); 42.3%; 29.3 / 31.5%; 0.3 vs 24.2% | `results/mechanism/informative_share_bandits.csv` (`eval/informative_share_bandits.py`); τ=0.5's 42.3% is **doc-only** (RFR; τ=0.5's column-B sampler log was lost, and no committed figure prints it) | BV2 §9 item 4 |
| step 25: 73 / 47 / 37; 28 vs 2, p < 0.001; +10 (p 0.06), +2; 9 vs 7, p 0.80 | `results/deck/timeline_table_B.csv` | RFR; submitted §5.6 |
| steps between successive arms 42 / 12 / 2 | Table 1 reach: 101 − 59, 113 − 101, 115 − 113 | arithmetic |
| capped: 61 at step 25, cost 2.8 | `results/stage1/timeline_hard_B.csv` | BV2 §8.1 |

## Results 5.3 (Table 2, Figure 4: `eval/report_s02_reach_vs_reliability_bandits.py`)

| number | file | doc |
|---|---|---|
| τ=0.3 / τ=0.1 / window columns of Table 2; easy −1.1 / −2.4 / −2.6 | per-problem tables; reproduced by `eval/report_final_tables.py` | RFR l. 143-148 |
| capped column of Table 2 (seed 0): −2.8, −2.8, +22.4, +6.8 / +24.0 / +47.1, easy −1.0 | `results/final_report/table2_columns.csv`, columns `*_vs_band_pub` (pass@1 rounded to three decimals before differencing, the submitted table's convention; all 21 published cells reproduce that way) | E5, 2026-12-30 |
| three-seed hard-normal gain +22.9 (capped) vs +15.5 (τ=0.1; seeds +13.59 / +16.70 / +16.19) | `results/final_report/table2_columns.csv`, exact columns `*_vs_band` | E5, 2026-12-30 |
| capped steps 20/50/30 (prompt share ×100) | `results/stage1/bandit_exp3_cap_fixedreward_s0/sampler_log.jsonl`; `results/mechanism/prompt_share_by_arm.csv` | BV2 §9 item 4 |
| 85 steps, 31 + 57 steps | `results/stall_law_segments_fixed.csv` | submitted §5.5 |
| 0.53 / 0.64 / 0.68 / 0.73 | `results/per_problem_ckpt_fixed/` (τ=0.1 B step-25/50/75 checkpoints) | RFR l. 170-186 |
| 44.3 vs 44.7; 2.8 vs 2.6; 6 for 5.8, 12 for 0.3 | `results/seeds_B/seeds_per_seed.csv`, `results/deck/s02_points_bandits.csv` | BV2 §9 item 4, §12.4 |
| +4.1 / +4.2 / +6.3 / +7.4; 1.9 points, 8 fewer | `results/mechanism/medium_level_prompts.csv`, per-problem tables | BV2 §8.7, §11.2 |
| Figure 4 points | `results/deck/s02_points_bandits.csv` | BV2 §8.7 |

## Results 5.4 (Figure 5: `eval/report_s13_where_levels_learn_bandits.py`)

| number | file | doc |
|---|---|---|
| 12.2 (10.4-14.0), 9.3, 7.2, 5.5; rule "two thirds" | `results/mechanism/cap_vs_tau1_medium_curve.csv` (`eval/cap_medium_curve.py`) | BV2 §11.5-11.6 |
| 12.6 prompts per level per step; step 11; ~630 per level | `results/mechanism/prompt_share_by_arm.csv`, `medium_level_prompts.csv` | BV2 §11.1-11.3 |
| 55.7 → 65.7% | `results/mechanism/medium_over_training.csv`, `results/per_problem_ckpt_fixed/` | BV2 §11.3 |
| τ=0.3 left at step 14; 2.6 vs 2.8 | `results/stall_law_segments_fixed.csv`, `results/deck/s02_points_bandits.csv` | BV2 §11.3 |
| only arms above 4.2 | `results/mechanism/upper_level_share_by_arm.csv`, `s02_points_bandits.csv` | BV2 §11.4 |
| 65% (16,655 of 25,600) vs 48% (12,288); +21.4; 1,072 vs 2,048 | `results/mechanism/medium_level_prompts.csv`, `cap_vs_tau1_medium_curve_by_level.csv` | BV2 §11.6-11.7 |
| Figure 4: fastest rise at p 0.27 / 0.23 (fixed band op 13 / 14); 256 prompts per level per step for the band | `results/deck/s13_points_bandits.csv`, `results/s13_fixed_band_B_curves.csv` | BV2 §13.0 item 8 |
| cap fixed before runs; the column-B peaks (0.27 / 0.23) and the column-A peaks (0.10-0.21) were both in our notes before it; no record of how 0.3 was set | BV2 §3 (2026-12-13, before Stage 1 on 2026-12-27); docs/progress_report.md §6.6 l. 505-520 (commit 4bc4246, 2026-11-28); docs/results_seed0.md l. 123 | BV2 §13.0 item 8 and its 2026-12-30 correction |
| op 13's fastest point is its first measurable step | `results/deck/s13_points_bandits.csv` (`fastest_at_first_measurable_step` True) | |

## Results 5.5

| number | file | doc |
|---|---|---|
| 40.7 vs 48 (column A) | `results/seeds_by_set.csv` | RS |
| 3 updates, first quarter uniform, ~90% to argmax, gaps ~0.01 vs ±0.06-0.09 | `results/bandit_q.csv`, `bandit_phases.csv`, `sampler_levels.csv` | BV2 §1 |
| +0.52 (steps 10-49), −0.11 (50-99) | `results/stage1/bandit_exp3_fixedreward_s0/sampler_log.jsonl` | BV2 §8.5 |

## Limitations, future work

| number | file | doc |
|---|---|---|
| 100 steps = half the paper's length (~195 steps) | — | docs/budget.md l. 13 |
| replay variants, ~11 GPU-h per variant per seed | — | BV2 §11.8 |
| rebuilt pool: same script, 946,492 problems, contents not compared | `samplers/build_pool.py` (unchanged since 2026-11-15), `slurm/stage1_gate.sh` l. 54-63 (row count and levels only) | memory note on the 2026-12-23 scratch reset |

## Acknowledgements

| number | file | doc |
|---|---|---|
| Turan's 4 commits (07256bf window; 8cdea1f grader fix; b07f0bf tables; 27194f2 tests) | `git log --no-merges origin/main` | |
| AI disclosure ("as our commit history records"; no number in the text): on 2026-12-31, 93 of Acar's 95 non-merge commits on main carry a `Co-Authored-By: Claude` line (the two without are the initial commit and the project brief, 2026-11-15); Turan's 4 carry none | `git log origin/main --no-merges --author=... --grep='Co-Authored-By: Claude'` | |

## Appendix A

| number | file | doc |
|---|---|---|
| 5,716 renamed solutions; per-op pass rates (Table A1) | `results/deck/relabel_check.csv` (`eval/relabel_check.py`; 5,716 rows' n per parser) | |
| 49 / 4 / 6 configurations | upstream at ab728f0 | BV2 §13.0 item 3 |
| 2 vs 194 of 200 | **doc-only.** The check ran on 200 equation answers with the right final answer from `threshold_tau1_s0`'s step-100 hard generations; its record is the message of commit 468cd62 (2026-11-27). The generations were on scratch and are gone, so no file in the repo recomputes it | commit 468cd62; RFR l. 218; submitted §5.2 |
| 0.7%, 47%, 19.8% (exact 0.72 / 47.21 / 19.78% of 12,672 answers to 99 equation problems) | `results/final_report/doc_trace.csv` (`eval/report_doc_trace.py`): `results/per_problem/threshold_tau1_s0.csv` (paper's parser, final answer) and `results/per_problem_hybrid/threshold_tau1_s0.csv` (the same answers re-graded with the fixed parser; identical final-answer counts asserted). The progress report printed 0.8% and 19.9% from the quick check of commit 468cd62, whose denominator is not recorded; changed on 2026-12-31 to the traced values | PR l. 343; submitted §5.2 |
| 36 vs 35; 0.417 → 0.439; 0.806 vs 0.813; 48 → 59; 0.492 → 0.740; 0.855 → 0.966 | `results/final_report/doc_trace.csv` (`eval/report_doc_trace.py`, recomputed 2026-12-31 from the two fixed bands' per-problem tables: 36/35, 0.4170/0.4385, 0.8060/0.8133, 48/59, 0.4920/0.7401, 0.8552/0.9660) | RFR l. 160-166; submitted §5.2 |
| 0.124 vs 0.439 | `results/final_report/doc_trace.csv` (0.1240, 0.4385) | RFR l. 406 |

## Appendix B

| number | file | doc |
|---|---|---|
| all 32; 95% under 440 tokens (p95 ≤ 439.45; maximum 463) | `results/gate1_paper_comparison.csv`, `results/base_model_correct_token_lengths_by_level.csv` | docs/gate1.md |
| 49.2 vs 49.4; 23.5 vs 23.5; 48 and 48 | `results/gate3_released_rl_comparison.csv` | docs/gate3.md |
| Table B1 | `results/seeds_by_set.csv`, `results/newly_solved.csv`, `results/per_problem/` | RS; submitted Table 1 |
| +36 / +35, +38 / +39 | `results/newly_solved.csv`, `results/newly_solved_fixed.csv` | submitted §5.3 |
| 64/18/18%, 17 vs 5 (p 0.017), 54 vs 33 | `results/ckpt_timeline.csv`, `results/ckpt_timeline_paired.csv` | RS; submitted §5.6 |
| −2.3, −3.4, −1.5, +24.6, +13.7/+23.4/+52.7; 16/84/0; 17 | per-problem tables (column A); `results/sampler_levels.csv` | RFR l. 143-148 |
| five conclusions | — | docs/claims_changelog.md; submitted §5.7 |

## Appendix C

| number | file | doc |
|---|---|---|
| Figure 6 in Appendix C (`eval/report_s15_success_by_level_bandits.py --bandits all` -> `results/deck/s15_success_by_level_bandits_all_column.{png,pdf}`); old bandit 40.0 / 44.4 / 29.4 / 6.7 / 0% at op 16-20, within 12 points of the band (40.0 / 33.3 / 23.5 / 0 / 0); uncapped within 6 points of capped at op 15-18, 13 below at op 19, 6 below at op 20 | `results/deck/s15_points_bandits.csv` | |

## Traced only to a doc, not to a result table (first listed 2026-12-30; re-checked 2026-12-31)

Closed on 2026-12-31: Appendix A's 0.8 / 47 / 19.9% (now 0.7 / 47 / 19.8%, traced), Appendix A's band comparisons
(36 vs 35 ... 0.124), the band's last-10-step success (now 0.86 / 0.79 / 0.66 / 0.57, traced to the figure's
labels) and the op-16 dip (recomputed). Still doc-only:

- Appendix A: 2 vs 194 of 200 (commit 468cd62's message; the generations are gone).
- §5.2: τ=0.5's informative share, 42.3% (RFR; the sampler log is gone).

- Quotes from the paper, "from the variables it uses" (camera-ready App. D) and "a natural, self-paced curriculum"
  (arXiv v1 l. 352 and camera-ready l. 499 of the extracted text), checked against the PDFs' text on 2026-12-30.
- External: Cai et al.'s "7-8B models" (submitted report; bib entry verified 2026-12-08); Goal GAN's 0.1 / 0.9
  (arXiv v5 §4.1, see refs.bib).

## Removed as untraceable

- Figure 2's old caption: "6 of its 20 problems [at op 16] involve numbers above 100 ... against 3 of 18 at op 17".
  No repo file computed it on 2026-12-30, so the caption carried a red GAP. Restored on 2026-12-31 with its source
  (`eval/op16_dip_count.py`, see §5.1 above); the counts reproduce exactly.
