# Column B: fixed reward + fixed scorer (2026-11-28)

The paper's parser (upstream `utils/solution_dependency_graph.py`) reads letters inside English words as
variables. Correct forward-reverse ("equation") solutions therefore fail whenever their variable letters differ
from the gold solution's (PR #32, `eval/parser_fix.py`). The bug sits in both the training reward and the eval
scorer. We report two clean columns and never mix them:

* **Column A** = the paper reproduced and extended: the paper's reward and the paper's scorer. These are the runs in
  `docs/results_seeds.md` (`results/per_problem/`, base model `results/base_per_problem.csv`).
* **Column B** = the bug fixed in both training and scoring: `reward/reward_fn_fixed.py` and the fixed scorer
  (`results/per_problem_fixed/`, base model `results/per_problem_fixed/base.csv`).

Each column is measured against its own base-model grading. Two slices are scorer-independent, so they can be
compared across columns directly:
* **Normal-forward (NF) problems.** Both parsers give identical verdicts on them (checked on 36 files).
* **Final-answer accuracy** (`c_answer`). No parser is involved.

Seeds: one per arm in column B (seed 0); more seeds are January work. Column A has 1–3 seeds; we compare seed 0
with seed 0 and use column A's seed spread as the noise yardstick (τ=0.1 s0/s1/s2: 94 / 94 / 97 hard newly
solved, 72 / 70 / 73 on NF). All column-B runs are pinned to commit d7ab4b5, the matched control to 62470e3
(`slurm/pin.sh`). Their configs differ from the column-A runs only in `custom_reward_function.path` (resolved
configs diffed). Hard set = 204 problems at op 15–20, 105 NF and 99 equation.

## Headline

**Every sampler that climbs past the paper's band roughly doubles it, and climbing deeper trades reliability for
reach.** With the bug fixed (column B), three samplers that reach op 16 or beyond newly solve 109–120 of the 204 hard
problems, against 59 for the paper's fixed band. They are τ=0.3, τ=0.1 and Turan's look-ahead window, and they tie.
How many problems an arm newly solves rises with how far it climbs, steeply up to op 16 and barely beyond (§3). The
two arms that climb to op 19–20 pay about 9 points of medium-set reliability against the fixed band. τ=0.3, which
stops at op 16, pays under 3 (§4). The core comparison does not depend on the bug (§1).

## 1. The result that survives the bug

**On normal problems, which both scorers grade identically, τ=0.1 newly solves 36 more hard problems than the
fixed band in column A (72 vs 36) and 35 more in column B (70 vs 35).** Our core finding does not depend on the bug.

Hard set, newly solved (base 0/128 → >0/128), each column against its own base:

| arm | A: NF | B: NF | A: all | B: all |
|---|---|---|---|---|
| fixed band (paper) | 36 | 35 | 48 | 59 |
| **τ=0.1** | **72** | **70** | 94 | 115 |
| τ=0.3 | 35 | 68 | 51 | 109 |
| τ=0.5 | 0 | 56 | 0 | 88 |
| window (Turan) | 74 | 74 | 96 | 120 |
| uniform 2–20 | 59 | 62 | 77 | 101 |
| uniform over τ=0.1's range | 67 (op 11–17) | (19:00, op 11–19) | 88 | (19:00) |
| bandit | 29 | not run | 41 | not run |

* **The adaptive arms' lead over the fixed band on NF is the same in both columns:** τ=0.1 +36 / +35, window +38 /
  +39. The fixed band itself gives 36 vs 35, so neither arm's normal-problem learning depended on the reward bug.
* **τ=0.3 and τ=0.5 do depend on it.** In column A they stopped early, at op 14 and op 11 (§7). In column B they
  climb further: τ=0.3 roughly doubles (51 → 109) and τ=0.5 goes from 0 to 88.
* "All" counts move across columns mostly through equation problems that the fixed scorer can now pass, so only
  the NF columns compare across A and B.

## 2. Every climber doubles the band; none is best

| column B, seed 0 | climbed to | newly solved | NF newly | op 18–20 newly | pass@128 | pass@1 |
|---|---|---|---|---|---|---|
| window (Turan) | op 19–20 | 120 | 74 | 46 | 0.588 | 0.284 |
| τ=0.1 | op 19 | 115 | 70 | 44 | 0.564 | 0.278 |
| τ=0.3 | op 16 | 109 | 68 | 32 | 0.534 | 0.321 |
| τ=0.5 | op 15 | 88 | 56 | 16 | 0.431 | 0.260 |
| fixed band | op 14 | 59 | 35 | 8 | 0.289 | 0.167 |

* **Window, τ=0.1 and τ=0.3 tie.** Their totals span 11 problems and their NF counts span 6. Column A's three τ=0.1
  seeds span 3 (94 / 94 / 97). The window and τ=0.1 share 112 newly solved problems: 8 are solved only by the
  window, 3 only by τ=0.1. Our sampler does not win. Every sampler that reaches op 16 or beyond roughly doubles the paper's
  band.
* **The tie holds in column A too:** window A 96, τ=0.1 A 94 (87 shared; 9 vs 7 unique, McNemar p = 0.80).
* **τ=0.5 is clearly behind** (88; 21–32 below the three). It climbs least of the adaptive arms.
* **Uniform 2–20 B, which does not climb, newly solves 101** (NF 62, op 18–20 33): below the three tied climbers,
  above τ=0.5. In column A it was 77, also below τ=0.1 (94).

## 3. Depth predicts reach, with steep diminishing returns

Does how far an arm climbs predict how much it newly solves? Depth = the highest level with any share of a training
batch, or the batch-weighted mean level per step averaged over the run (both from `sampler_log.jsonl`):

| column B | highest level | mean level | newly solved | gain per level climbed | NF newly | op 18–20 newly | hard NF pass@1 vs band | medium pass@1 vs band |
|---|---|---|---|---|---|---|---|---|
| fixed band | 14 | 12.5 | 59 | – | 35 | 8 | – | – |
| τ=0.5 | 15 | 13.9 | 88 | +29 | 56 | 16 | +12.6 pts | −1.9 pts |
| τ=0.3 | 16 | 15.5 | 109 | +21 | 68 | 32 | **+22.3** | −2.6 |
| τ=0.1 | 19 | 17.4 | 115 | +2 per level | 70 | 44 | +13.5 | −8.3 |
| window | 20 | 17.9 | 120 | +5 | 74 | 46 | +14.7 | −8.9 |

* **Depth predicts reach, but the relationship is not linear.** Across the five arms, newly solved rises with
  depth at every step: rank correlation +1.0 with either depth measure, for the total, NF and op 18–20. But it is
  strongly saturating. The first two levels past the band (op 14 → 16) add 50 problems. The next four (op 16 → 20)
  add 11, within seed noise. The three-way tie is this plateau, not a reversal.
* **Reliability does not follow depth.** Hard-NF reliability peaks at op 16 (τ=0.3) and falls for deeper arms. The
  medium-set cost grows with every level of depth (rank correlation −1.0).
* **So in column B, going past op 16 buys op 18–20 problems (32 → 44–46) and little else, and it costs reliability.**
* **Caveats.** Five arms, one seed each, so each depth is one run. The rank correlation of +1.0 over five points
  has p ≈ 0.02 and says nothing about the shape. "Highest level" fails for arms that touch a level without
  training on it. In column A, uniform 2–20 and the bandit both reach op 20 but solve 77 and 41. There, steps
  spent at op ≥ 15 predicts better (rank correlation +0.82 over seven arms).
* **Uniform 2–20 B breaks "highest level" the same way.** It touches op 20 but newly solves 101, fewer than τ=0.3 at
  op 16 (109). Over six arms the rank correlation with highest level drops to +0.75; with steps at op ≥ 15 it is
  +0.94, and its only inversion is inside the τ=0.1 / window tie. In both columns, then, reach follows training
  time on hard levels, not the highest level touched. For the five samplers that climb, the two move together, so
  the op 14 → 16 → 20 curve above stands for them. Time saturates too: 31 steps at op ≥ 15 (uniform) buy 101,
  85–88 steps buy 109–120.

## 4. τ=0.3 vs τ=0.1: depth alone costs reliability

**The best-controlled comparison in the project:** same fixed reward and same compute, one arm stops at op 16
and the other climbs to op 19. τ=0.3 B spent 85 steps on op 15–17, the same as τ=0.1 in column A (84). It keeps
that reliability; τ=0.1 B does not. Every number is against the same column's fixed band:

| vs own fixed band | A τ=0.1 | A window | B τ=0.3 | B τ=0.1 | B window | B τ=0.5 |
|---|---|---|---|---|---|---|
| highest level | op 17 | op 19–20 | op 16 | op 19 | op 19–20 | op 15 |
| steps on op 11–14 / 15–17 / 18–20 | 16 / 84 / 0 | 16 / 22 / 62 | 15 / 85 / 0 | 12 / **31** / **57** | 14 / 17 / 69 | 82 / 18 / 0 |
| medium pass@1 | −2.3 pts | −5.2 | −2.6 | **−8.3** | −8.9 | −1.9 |
| medium NF pass@1 | −3.4 | −8.3 | −2.5 | **−8.6** | −9.5 | −1.6 |
| easy pass@1 | −1.5 | −2.7 | −1.1 | −2.4 | −2.6 | −1.9 |
| hard NF pass@1 | +24.6 | +18.4 | +22.3 | **+13.5** | +14.7 | +12.6 |
| hard NF pass@1 at op 15 / 16 / 17 | +13.7 / +23.4 / +52.7 | −0.8 / +13.3 / +45.6 | +10.7 / +28.6 / +45.1 | **−3.4** / +4.8 / +32.7 | −8.2 / +6.1 / +38.9 | +9.2 / +14.8 / +29.9 |
| hard NF pass@1 at op 18 / 19 / 20 | +42.2 / +11.6 / +0.9 | +40.5 / +9.1 / +1.6 | +36.6 / +9.2 / +0.1 | +37.2 / +10.8 / +0.7 | +41.5 / +10.4 / +1.3 | +14.9 / +4.6 / 0.0 |
| newly solved (op 18–20) | 94 (27) | 96 (30) | 109 (32) | 115 (44) | 120 (46) | 88 (16) |

* **Depth alone costs reliability.** τ=0.3 B and τ=0.1 B have the same reward. τ=0.3 B keeps τ=0.1 A's cost profile
  (medium −2.6 vs −2.3, hard-NF gain +22.3 vs +24.6). τ=0.1 B passes op 15–17 in 31 steps and spends 57 at op 18–19.
  It ends 8.3 points down on medium, and its hard-NF gain shrinks to +13.5. At op 15 it is now *below* the fixed
  band. The window, which climbs as deep, has the same profile.
* **It replicates under the paper's grader.** Window A climbs to op 19–20 too (62 steps at op 18–20). Against τ=0.1 A,
  same reward, it ties on reach (96 vs 94 newly solved; 87 shared, 9 vs 7 unique, McNemar p = 0.80) and pays the same
  deep-climb cost: medium NF −8.3 vs −3.4, hard-NF gain +18.4 vs +24.6. Medium pass@1 over all problems is −5.2, smaller
  only because the paper's grader passes almost no equation answers on either arm.
* **It is not the reward.** The fixed bands train the same levels under the two rewards and end equally reliable
  on NF problems (medium 0.806 vs 0.813, hard 0.192 vs 0.208).
* **What the deep steps bought.** 57 steps at op 18–19 buy new problems there (op 18–20 newly 44 vs 32; on NF 24 vs
  19), but no reliability there. τ=0.1 B's NF gain at op 18 / 19 / 20 is the same as τ=0.3 B's, which never trained
  there.
* **Why the same rule climbs deeper in B.** The fixed reward counts correct equation answers, so each level crosses
  τ=0.1's trigger (0.2) sooner. Steps per level, A vs B: op 14 8 → 5, op 15 7 → 3, op 16 29 → 11, op 17 48 → 17.
* **The trade, τ=0.1 B vs τ=0.3 B:** +6 newly solved (NF +2) and +12 on op 18–20, for −8.8 points of hard-NF pass@1
  and −5.7 points of medium pass@1. One seed each.

**Left early, not forgotten.** τ=0.1 B's step-25/50/75 checkpoints, graded on the hard and medium sets
(`results/per_problem_ckpt_fixed/`), normal-problem pass@1:

| τ=0.1 B checkpoint (level trained then) | medium, op 11–14 | op 15 | op 16 | op 17 | op 18 | hard newly solved |
|---|---|---|---|---|---|---|
| step 25 (op 16) | 0.528 | 0.496 | 0.186 | 0.273 | 0.220 | 73 |
| step 50 (op 18) | 0.638 | 0.400 | 0.245 | 0.460 | 0.459 | 106 |
| step 75 (op 19) | 0.684 | 0.549 | 0.151 | 0.343 | 0.405 | 111 |
| step 100 (op 19) | 0.727 | 0.643 | 0.232 | 0.513 | 0.483 | 115 |
| *τ=0.3 B, step 100* | *0.788* | *0.784* | *0.470* | *0.637* | *0.477* | *109* |
| *fixed band B, step 100* | *0.813* | *0.677* | *0.184* | *0.186* | *0.111* | *59* |

* **Nothing it learned was lost.** Medium reliability rises at every checkpoint after τ=0.1 left op 11–14 at step 12
  (0.53 → 0.64 → 0.68 → 0.73), through transfer from the harder levels it trains. At op 15–17 the final values are
  the highest of the run or within 0.02 of it. Two dips (op 15 at step 50, op 16–17 at step 75) recover by step 100.
* **It never built the reliability in the first place.** τ=0.1 B left each level after a few steps (31 on op 15–17
  in total), and transfer from above closes only part of the gap. τ=0.3, with 85 steps there, ends far higher at
  op 15–17. The cost of depth is reliability not built, not reliability lost. That matters for the fix: replaying
  earlier levels helps only as extra training on them, not as protection against forgetting.
* **The climb's speed replicates.** At step 25, a quarter of the compute, τ=0.1 B has newly solved 73 hard
  problems, more than the fixed band's 59 after all 100 steps (column A: 56 vs 48).

**Reach against reliability in one picture** (`results/tradeoff_slide.png`, from `eval/plot_tradeoff.py`).
Column B, hard newly solved against medium pass@1. From the fixed band, τ=0.5 adds 29 problems for −1.9 points
and τ=0.3 another 21 for −0.6. Past that, τ=0.1 adds 6 more for −5.8 and the window 11 for −6.3. Uniform 2–20
sits inside the curve: τ=0.3 beats it on both axes (109 vs 101, 71.4% vs 69.8%). On hard pass@1 the order flips:
every arm beats the band, and τ=0.3 is highest (0.321 vs 0.167).

* **τ=0.3 was the best balance in this run, not a clean win.** We picked it after seeing these results; column B
  has one seed per arm; and its reach ties τ=0.1 and the window within seed noise.
* **What the gaps are worth.** The medium-reliability gaps behind the bend (5.8–6.3 points) are about eight
  times column A's widest 3-seed spread (0.7 points). The reach gaps among the top three (6–11) are 1.5–3 times
  its widest spread (4 problems). Column A's spread may not carry over to column B.

## 5. The bug mainly hurt the grading, not the learning (fixed band, seed 0)

* **Normal problems.** Here the two columns are graded identically, and fixing the reward changed nothing. On the
  hard set, 36 normal problems are newly solved with the paper's reward and 35 with the fixed one. Pass@1 is
  0.192 vs 0.208; on medium it is 0.806 vs 0.813.
* **Equation problems.** Final-answer accuracy, which no parser touches, moves only from 0.417 to 0.439 on hard
  (0.794 to 0.815 on medium). The paper's reward paid for almost none of these answers (2 of 200 correct equation
  answers got reward), yet the model learned to answer equation problems about as well.
* **What moved: the grading.** The headline numbers move a lot: hard newly solved 48 → 59, pass@128 0.235 → 0.289,
  easy pass@1 0.855 → 0.966. All of that comes from equation problems, where the fixed scorer now sees correct
  answers the paper's scorer threw away.

**Under correct scoring, the paper's band sits much further below the edge.** Training success over the last 10
steps (each run under its own training reward), and the share of GRPO groups that carry any gradient (not all 6
answers equal; measured per problem, sampler log):

| level | success, paper reward | success, fixed reward | informative groups, paper | informative groups, fixed |
|---|---|---|---|---|
| op 11 | 0.57 | **0.86** | 0.40 | 0.22 |
| op 12 | 0.55 | 0.80 | 0.35 | 0.24 |
| op 13 | 0.46 | 0.67 | 0.36 | 0.33 |
| op 14 | 0.35 | **0.57** | 0.31 | 0.38 |
| whole batch | | | 0.35 | 0.29 |

* **The band is mostly past the edge.** With the fixed reward, op 11–12 end the run mostly solved: 76–78% of
  their groups give zero gradient.
* **Why this matters.** The paper picked op 11–14 as the edge of competence, but that band was measured through a
  scorer that hid about half of the model's correct answers. Correctly scored, the model's edge is higher than
  the paper's band. That makes the moving-edge argument stronger, not weaker.

| set | measure | A paper | B fixed |
|---|---|---|---|
| hard (204) | pass@1 | 0.102 | 0.167 |
| | pass@128 | 0.235 | 0.289 |
| | newly solved | 48 | 59 |
| hard, NF (105) | newly solved | 36 | 35 |
| | pass@1 | 0.192 | 0.208 |
| hard, equation (99) | newly solved | 12 | 24 |
| | final-answer accuracy | 0.417 | 0.439 |
| medium (800) | pass@1 | 0.492 | 0.740 |
| | pass@128 | 0.848 | 0.875 |
| easy (225) | pass@1 | 0.855 | 0.966 |

Hard newly solved by level (equation / NF), each column against its own base:

| op | A equation | A NF | B equation | B NF |
|---|---|---|---|---|
| 15 | 5/15 | 19/19 | 11/15 | 17/19 |
| 16 | 3/14 | 8/20 | 6/14 | 8/20 |
| 17 | 2/16 | 5/18 | 3/16 | 6/18 |
| 18 | 2/17 | 3/17 | 3/17 | 4/17 |
| 19 | 0/19 | 1/15 | 1/19 | 0/15 |
| 20 | 0/18 | 0/16 | 0/18 | 0/16 |

Source: `/scratch/ebasaran22/chasing-the-edge/watch/compare_fixed_band.py`, which writes `fixed_band_A_vs_B.csv`.

## 6. Every arm, paper vs fixed (seed 0)

Hard set, each column against its own base. Share of informative groups = share of training groups whose 6
answers were not all equal, whole run, under the arm's own training reward.

| arm | column | levels trained | newly solved | op 18–20 newly | NF newly | pass@128 | pass@1 | NF pass@1 | EQ answer acc | medium pass@1 | informative groups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed band | A | 11–14 | 48 | 6 | 36 | 0.235 | 0.102 | 0.192 | 0.417 | 0.492 | 35.4% |
| fixed band | B | 11–14 | 59 | 8 | 35 | 0.289 | 0.167 | 0.208 | 0.439 | 0.740 | 31.9% |
| τ=0.1 | A | 11 → 17 | 94 | 27 | 72 | 0.461 | 0.229 | 0.438 | 0.472 | 0.469 | 25.0% |
| τ=0.1 | B | 11 → 19 | 115 | 44 | 70 | 0.564 | 0.278 | 0.343 | 0.486 | 0.657 | 25.8% |
| τ=0.3 | A | 11 → 14 | 51 | 5 | 35 | 0.250 | 0.114 | 0.214 | 0.433 | 0.493 | 33.9% |
| τ=0.3 | B | 11 → 16 | 109 | 32 | 68 | 0.534 | 0.321 | 0.431 | 0.509 | 0.714 | 41.2% |
| τ=0.5 | A | 11 only | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.343 | 0.332 | 40.1% |
| τ=0.5 | B | 11 → 15 | 88 | 16 | 56 | 0.431 | 0.260 | 0.334 | 0.461 | 0.721 | 42.3% |
| window | A | 10–12 → 19–20 | 96 | 30 | 74 | 0.471 | 0.197 | 0.376 | 0.410 | 0.440 | 17.3% |
| window | B | 10–12 → 19–20 | 120 | 46 | 74 | 0.588 | 0.284 | 0.355 | 0.473 | 0.651 | 22.9% |
| uniform 2–20 | A | 2–20 | 77 | 19 | 59 | 0.377 | 0.163 | 0.310 | 0.464 | 0.473 | 18.8% |
| uniform 2–20 | B | 2–20 | 101 | 33 | 62 | 0.495 | 0.271 | 0.351 | 0.470 | 0.698 | 16.3% |
| range control | A | 11–17 | 88 | 24 | 67 | 0.431 | 0.203 | 0.388 | 0.452 | 0.491 | 28.6% |
| range control | B | 11–19 | PENDING | | | | | | | | |

* **More usable signal still does not mean more new ability, but the dramatic version is gone.** In A, τ=0.5 had
  the most informative groups (40%) and solved nothing new. In B, τ=0.5 (42%) solves 88, below τ=0.1 (26%, 115) and
  the window (23%, 120). τ=0.3 has 41% and solves 109. The share of informative groups does not predict the outcome
  in either column; which levels the signal lands on does.
* **Lower target, more new ability, holds as an ordering:** τ=0.1 115 ≥ τ=0.3 109 > τ=0.5 88 > fixed band 59. The
  τ=0.1 vs τ=0.3 gap (6) is within seed noise; τ=0.5's deficit (21–27) is not.

## 7. Stall law, column B

Law (column A, `results/stall_law.csv`): a threshold arm climbs while the trained level can reach its trigger
h = τ + δ and stops at the first level whose plateau is below h. Column B: `results/stall_law_fixed*.csv`
(`eval/stall_law.py --column fixed`). Success = batch p at the trained level under the arm's own training reward.

| arm | trigger | A: final level (arrival step) | A: success there, last 20 | B: final level (arrival step) | B: success there, last 20 | B: slope per 10 steps | B: steps above trigger |
|---|---|---|---|---|---|---|---|
| τ=0.1 | 0.2 | op 17 (52) | 0.178 | **op 19** (53) | 0.105 ± 0.006 | +0.005 | 0 of 47 |
| τ=0.3 | 0.4 | op 14 (25) | 0.369 | **op 16** (23) | 0.388 ± 0.016 | +0.018 | 5 of 77; move to op 17 earned at step 99 |
| τ=0.5 | 0.6 | op 11 (never moved) | 0.588 | **op 15** (82) | 0.554 ± 0.018 | +0.028 | 0 of 18 |

Fixed-band plateaus (last 20 steps): A op 11–14 = 0.57 / 0.54 / 0.44 / 0.35; B = 0.87 / 0.79 / 0.66 / 0.57.

**Still holds**
* **The shape of the climb.** Levels already above the trigger pass in 2–3 steps. Then the arm slows at the first
  level that needs training. In B every arm reaches op 13 by step 4–6; in A, τ=0.1 and τ=0.3 did so by step 4–5.
* **Lower τ climbs higher:** op 19 > 16 > 15 in B, as op 17 > 14 > 11 in A.
* **τ=0.1 stalls.** At op 19 it spent 47 steps at 0.105, never above 0.116. At the measured slope it would need
  about 180 more steps to reach 0.2. That is the cleanest stall in either column.

**Artefacts of the buggy scorer**
* **The stall levels.** Op 17 / 14 / 11 become op 19 / 16 / 15. Under the paper's reward, every arm stopped
  0.01–0.03 below its trigger. With correct equation answers counted, each passes two to four more levels.
* **"τ=0.5 never moves" and "τ=0.5 learns nothing."** In B it climbs to op 15 and solves 88 new hard problems.
* **"τ=0.3 is no better than the fixed band"** (A: 51 vs 48). In B it climbs to op 16 and solves 109.
* **"A level's p plateaus at ~0.35–0.58, so p=0.5 is the ceiling"** (CLAUDE.md, 2026-11-20). Under the fixed
  reward op 11 plateaus at 0.87 and op 12 at 0.79 (§8).

**Not settled by these runs**
* **Whether τ=0.3 and τ=0.5 stall at all in B.** τ=0.3 crawled from 0.20 to 0.40 at op 16 and earned a move to
  op 17 on its last two steps. τ=0.5 reached op 15 only 18 steps before the end and was still rising. Their final
  levels are set by the 100-step budget, not by a plateau. (In A, the τ=0.3 and τ=0.5 "stalls" were also only
  0.01–0.03 below the trigger with p still creeping up.)
* **The law's prediction from independent plateaus.** With only op 11–14 measured (fixed band B), the law predicts
  that τ=0.5 stops at op 14 (plateau 0.571 < 0.6). It passed op 14 after 59 steps trained alone (0.60–0.62). A
  level trained alone ends a little higher than as a quarter of a band: A op 14 0.369 alone vs 0.351 in the band,
  B 0.60 vs 0.57. In A that gap never flipped a prediction; in B it flips this one. The op 11–19 control (graded
  ~19:00) gives op 15–19 plateaus for the τ=0.1 and τ=0.3 predictions.

## 8. Where a level learns fastest, column B (redo of the S-curve, `docs/bandit_analysis.md` §6)

Same method as `eval/scurve.py`: per-step batch p of each level that starts at p ≈ 0, 5-step mean, rate over
±5 steps, plateau = mean of the last 20 steps. Numbers only; the figure is not rebuilt yet.

| run | level | steepest rise (Δp per 10 steps) | at step | **p there** | plateau | p there / plateau |
|---|---|---|---|---|---|---|
| A fixed band s0 | op 13 | +0.29 | 5 | **0.19** | 0.46 | 41% |
| A fixed band s0 | op 14 | +0.20 | 12 | **0.11** | 0.35 | 31% |
| B fixed band | op 13 | +0.43 | 5 | **0.27** | 0.66 | 41% |
| B fixed band | op 14 | +0.36 | 12 | **0.23** | 0.57 | 40% |
| B uniform 2–20 (step 52 of 100) | op 13 / 14 / 15 | +0.29 / +0.26 / +0.24 | 8 / 23 / 26 | 0.19 / 0.26 / 0.13 | not yet flat | – |

* **Where improvement peaks now: p ≈ 0.23–0.27** at op 13–14 (A: 0.11–0.21). As a share of where the level ends
  up, it is the same in both columns: **about 40% of the plateau** (A 31–41%, B 40–41%). That is the statement that
  survives the fix. The absolute p does not.
* **Where levels plateau (fixed band B, last 20 steps, flat):** op 11 0.86, op 12 0.79, op 13 0.66, op 14 0.57
  (A: 0.57 / 0.54 / 0.46 / 0.35). Above op 14 we have only lower bounds from arms trained on one level: op 15
  ≥ 0.57 (τ=0.5, still rising), op 16 ≥ 0.40 (τ=0.3, still rising), op 19 ≈ 0.105 (τ=0.1, flat). Real plateaus for
  op 15–20 come from uniform 2–20 B (in) and the control (~20:15, op 11–19).
* **Harder levels still learn slower at the same p.** At p ≈ 0.1–0.2 in τ=0.1 B: op 14 +0.72 per 10 steps,
  op 16 +0.12, op 17 +0.04, op 18 +0.05, op 19 +0.008.
* **What it means for τ.** In A the steep part sat in τ=0.1's band [0.05, 0.2]; in B it sits in τ=0.3's band
  [0.2, 0.4]. In B, τ=0.3 has the best hard-set reliability of any arm (pass@1 0.321, NF 0.431) and τ=0.1's reach
  on NF problems (§2, §4). That fits the curve, but it is one seed. τ=0.5's band [0.4, 0.6] is mid-curve for op 11–13 in B and at the top only for op 14:
  τ=0.5 B spent 59 steps at op 14 going from 0.45 to 0.60 (+0.027 per 10 steps). So "τ=0.5 trains at the ceiling"
  holds at op 14, not in general.

## 9. Range vs climb, column B (19:00)

Column A's split of τ=0.1's gain over the fixed band (3-seed means, `docs/results_seeds.md` §3): 64% from
training on harder problems at all (uniform 2–20), 18% from the right range (uniform op 11–17), 18% from the climb.
Uniform 2–20 B is in (101 newly solved, vs fixed band 59 and τ=0.1 115). The split needs uniform op 11–19 B
(~20:15). Pending.

## Caveats

* **One seed per arm in column B.** Column A's seed spread (τ=0.1: 94 / 94 / 97) is the only noise yardstick.
* **The fix is incomplete.** Under the fixed scorer, equation pass@1 on hard (0.124 for the fixed band) is still
  far below final-answer accuracy (0.439). The fix does not recover everything; this is open.
* **Budget-limited endpoints.** τ=0.3 B earned its move to op 17 on its last step, and τ=0.5 B was still rising at
  op 15. With more steps both would have climbed further. That would shift §3's reliability trade.
