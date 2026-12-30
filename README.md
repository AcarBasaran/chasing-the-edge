# chasing-the-edge

Adaptive difficulty sampling for GRPO: does training at a model's *moving* edge of competence create new
reasoning ability? A COMP550 project by Eren Acar Basaran and Turan Berke Yakarer.

**Status, 2026-11-28, 20:30.** Every run is in, including the column-B range control (uniform over op 11–19),
which landed at 20:17. Every number below
comes from [docs/results_fixed_reward.md](docs/results_fixed_reward.md) (column B) and
[docs/results_seeds.md](docs/results_seeds.md) (column A). The slide list is
[docs/slides_outline_v2.md](docs/slides_outline_v2.md).

## What changed today, and which old claims are dead

The paper's grader has a bug (next section; an earlier, independent report of it is the unmerged upstream pull
request #6, opened Oct 29, whose fix differs from ours). It rejects almost every correct answer to
"equation-style" problems, and it sits in both the training reward and the test scoring. We fixed it, reran
every arm with the fix (we call that **column B**), and kept the original runs as **column A**. Column B
finished today. It overturns four things we said before:

| old claim (column A) | what is true with the fixed grader (column B) | why it changed |
|---|---|---|
| **τ=0.5 learns nothing new** (0 hard problems newly solved) | τ=0.5 climbs to op 15 and newly solves **88** | Under the buggy grader op 11's success rate never reached τ=0.5's move-up point (0.6), so it trained op 11 all run. Correctly graded, op 11 starts at 0.74–0.78 and it moves up at step 2 |
| **Levels top out at a success rate of 0.35–0.58, so 0.5 is the "ceiling" and τ=0.5 trains at the ceiling** (the S-curve plateau framing) | Correctly graded, op 11–14 level off at **0.86 / 0.79 / 0.66 / 0.57** | The bug hid about half the correct answers, which pushed every level's ceiling down. What survives: a level improves fastest at about 40% of where it levels off (column B both levels; column A op 13, but op 14 is 32%) |
| **Where the threshold samplers stop:** τ=0.1 at op 17, τ=0.3 at op 14, τ=0.5 at op 11 | **op 19, op 16, op 15** | Each level now crosses the move-up point sooner, so each arm passes 2–4 more levels. The *rule* for where they stop still holds (see "Smaller findings"); the levels do not. The old staircase figure, with τ=0.1 flat at op 17, is column A and is being rebuilt |
| **"Our sampler wins" / "headroom wins": τ=0.1 is the best sampler** | τ=0.1 (115), τ=0.3 (109) and your look-ahead window (120) are **close, and one seed per arm cannot order them** (details under Reach) | What wins is training on hard levels past the paper's band, not one particular sampler |

Two smaller ones: "τ=0.3 is no better than the fixed band" (51 vs 48) is dead too, since it newly solves 109 in
column B. "The range control gets 81% of τ=0.1's gain" was column A only. In column B the range control gets
**96%** of it by step 100, and the climb itself adds almost nothing at the end, though it gets there much sooner
(see Range vs climb).

**What survived the bug:** on *normal* problems, which both graders score identically, τ=0.1 newly solves 36
more hard problems than the fixed band with the bug and **35 more without it**. Your window: +38 and +39.

**New headline: an adaptive sampler finds the right range of difficulty without being told. Once you know the
range, sampling it uniformly from step 0 does as well by the end of training and keeps reliability, but the climb
gets there much sooner.** By step 100 the climb itself adds 4% of τ=0.1's gain over the fixed band in column B
(+2 problems, p = 0.80), against 18% in column A. At step 25 it is worth +26 (τ=0.1 73, range control 47,
p < 0.001), at step 50 +10, by step 75 nothing. The range control
(uniform over op 11–19, the levels τ=0.1 found) newly solves 113 vs τ=0.1's 115, and loses 0.9 points of medium
reliability against the band where τ=0.1 loses 8.3. Every sampler that reaches op 16 roughly doubles the band.

## The grading bug, and why there are two columns

The paper's grader does not only check the final answer. It rebuilds which quantity the model computed from
which (a small dependency graph) and requires every step to be right. To find what a step depends on, it reads
**every letter after an "="** as a variable name.

There are two kinds of problems. **Normal problems** compute forward ("Define X as t; so t = 4 ..."). **Equation
problems** (the paper calls them "forward-reverse") work backwards from a given result and end with an English
sentence inside the last step. The grader reads the letters inside those English words as variables. Which
letters end up there depends on the letters the solution picked for its variables. So a fully correct equation
solution fails whenever its letter choices differ from the reference solution's.

How big it is:
* The paper's **training reward** gave credit to **2 of 200** correct equation answers; the fixed one gives 194.
* Correct solutions with consistently renamed variables score 100% on normal problems, but **50%** on equation
  problems at op 8 and **2%** at op 17.
* About **half of every test set** is equation problems (hard set: 99 of 204).

The fix (`eval/parser_fix.py`, PR #32) counts only standalone single letters as variables.

**Why two columns and never a mix.** Training with one grader and scoring with the other would measure the
grader, not the sampler. So:
* **Column A** = the paper's reward + the paper's grader. This is the **reproduction**: our fixed band matches the
  paper's released model (48 of 204 hard problems newly solved for both).
* **Column B** = the fixed reward + the fixed grader. This is the **main result**.

Each column is scored against its own grading of the base model, and **every reliability cost is measured
against the fixed band of the same column**. Two things are graded identically in both columns, so only they can
be compared *across* columns: **normal problems** (the two graders agree on every answer, checked on 36 result
files) and **final-answer accuracy** (no grader involved).

**Seeds.** Column B has one seed per arm (seed 0); more seeds are January work. Column A has 1–3 seeds; side by
side we always use seed 0. Our noise yardstick is column A's τ=0.1, whose three seeds newly solve 94, 94 and 97.

## Words used below

* **op N** = a problem with N operations (difficulty level). Easy test set = op 2–10 (225 problems), medium =
  op 11–14 (800), hard = op 15–20 (204: 105 normal, 99 equation).
* **Newly solved** = a hard problem the base model never solved (0 of 128 tries) that the trained model solves at
  least once in 128 tries. The base model solves **none** of the 204 hard problems in either column, so on the
  hard set every solved problem is newly solved. This is the paper's headline metric.
* **pass@128** = share of problems solved at least once in 128 tries ("can it reach it at all"). On the hard set
  it is just newly solved ÷ 204.
* **pass@1** = average chance one try is right ("how reliably does it do what it can do").
* **Move-up point** of a threshold sampler = τ + 0.1 (0.2 for τ=0.1, 0.4 for τ=0.3, 0.6 for τ=0.5).
* **Steps** = training steps; every run gets 100 steps of 1,024 problems × 6 answers.

## What each arm does, and where it went

| arm | what it does | column A | column B |
|---|---|---|---|
| **fixed band** (the paper's method) | samples op 11–14 evenly, all run | op 11–14 | op 11–14 |
| **threshold τ=0.1** | trains one level at a time from op 11; moves up when the success rate on it stays above 0.2 for two steps | climbs to **op 17** (by step 45–54) and stays | climbs to **op 19** (step 53), stuck there at 0.105 |
| **threshold τ=0.3** | same, moves up above 0.4 | stops at **op 14** (step 23–25) | stops at **op 16** (step 23); earned its move to op 17 at step 99, too late |
| **threshold τ=0.5** | same, moves up above 0.6 | **never leaves op 11** | reaches **op 15** at step 82, still rising |
| **look-ahead window** (yours) | 25/50/25% of each batch on levels k−1, k, k+1; moves k up once the next level's success rate reaches 0.05 twice | climbs to **op 19–20** | climbs to **op 19–20** |
| **uniform 2–20** | every level equally, all run ("do harder problems help at all?") | op 2–20 | op 2–20 |
| **range control** | uniform from step 0 over the levels τ=0.1 visited ("is it the range or the climb?") | op 11–17 | op 11–19 |
| **bandit** | treats each level as a slot machine paid by how much its success rate rose; column A only | stuck on op 12–14 | not run |

Training steps on op 11–14 / 15–17 / 18–20: fixed band 100 / 0 / 0 in both columns; τ=0.1 A 16 / 84 / 0;
window A 16 / 22 / 62; τ=0.3 B 15 / 85 / 0; τ=0.1 B 12 / 31 / 57; window B 14 / 17 / 69; τ=0.5 B 82 / 18 / 0.

## Reach: how many new hard problems each arm can solve

Hard set, seed 0 in both columns, each column against its own base model.

| arm | newly solved, A | newly solved, B | pass@128, A | pass@128, B | normal problems newly solved, A / B | op 18–20 newly solved, A / B |
|---|---|---|---|---|---|---|
| fixed band | 48 | 59 | 0.235 | 0.289 | 36 / 35 | 6 / 8 |
| τ=0.1 | 94 | 115 | 0.461 | 0.564 | 72 / 70 | 27 / 44 |
| τ=0.3 | 51 | 109 | 0.250 | 0.534 | 35 / 68 | 5 / 32 |
| τ=0.5 | 0 | 88 | 0.000 | 0.431 | 0 / 56 | 0 / 16 |
| uniform 2–20 | 77 | 101 | 0.377 | 0.495 | 59 / 62 | 19 / 33 |
| range control (A: op 11–17, B: op 11–19) | 88 | 113 | 0.431 | 0.554 | 67 / 69 | 24 / 44 |
| window | 96 | 120 | 0.471 | 0.588 | 74 / 74 | 30 / 46 |

* **Every arm that climbs to op 16 or beyond roughly doubles the fixed band** in column B (109–120 vs 59).
* **Window, τ=0.1 and τ=0.3 are close, and one seed per arm cannot order them.** They span 11 problems; column
  A's τ=0.1 seeds span 3. Comparing problem by problem (counting problems only one of the two solves):
  window vs τ=0.1, 8 vs 3 (not significant, p = 0.23); τ=0.1 vs τ=0.3, 14 vs 8 (p = 0.29); **window vs τ=0.3,
  16 vs 5 (p = 0.03 before correcting for the three comparisons, about 0.08 after)**. So the window may be ahead of
  τ=0.3; more seeds will tell. In column A window and τ=0.1 tie too: 96 vs 94, 9 vs 7 (p = 0.80).
* **The range control is in the same group** (113): vs τ=0.1, 7 vs 9 (p = 0.80); vs the window, 5 vs 12 (p = 0.14);
  vs τ=0.3, 13 vs 9 (p = 0.52). It is clearly ahead of uniform 2–20 (16 vs 4, p = 0.01).
* **τ=0.5 is clearly behind** (88; τ=0.3 solves 23 problems it doesn't, it solves 2 τ=0.3 doesn't): it climbs least.
* "All problems" counts are higher in B mostly because the fixed grader passes equation answers; only the normal
  problems column compares across A and B.

## Reliability: pass@1 on medium and on hard

In brackets: points against the fixed band of the **same** column.

| arm | medium, A | medium, B | hard, A | hard, B |
|---|---|---|---|---|
| fixed band | 0.492 | **0.740** | 0.102 | 0.167 |
| τ=0.1 | 0.469 (−2.3) | 0.657 (−8.3) | 0.229 (+12.8) | 0.278 (+11.1) |
| τ=0.3 | 0.493 (+0.1) | 0.714 (−2.6) | 0.114 (+1.2) | **0.321 (+15.4)** |
| τ=0.5 | 0.332 (−16.0) | 0.721 (−1.9) | 0.000 (−10.2) | 0.260 (+9.3) |
| uniform 2–20 | 0.473 (−1.9) | 0.698 (−4.2) | 0.163 (+6.2) | 0.271 (+10.4) |
| range control | 0.491 (−0.1) | **0.731 (−0.9)** | 0.203 (+10.1) | 0.314 (+14.7) |
| window | 0.440 (−5.2) | 0.651 (−8.9) | 0.197 (+9.6) | 0.284 (+11.7) |

* **The tradeoff flips between the two sets.** In column B every arm is *less* reliable than the fixed band on
  medium (op 11–14, the band's own levels) and *more* reliable on hard. τ=0.3 is the most reliable on hard
  (0.321), the range control a close second (0.314) while losing only 0.9 points on medium.
* **Never compare these across columns.** Column A's numbers are low because its grader rejects correct equation
  answers (fixed band medium 0.492 in A vs 0.740 in B is the grader, not the model).
* Easy set (op 2–10) moves little: within 3 points of the band in both columns (B: band 0.966, τ=0.1 0.942,
  τ=0.3 0.955, τ=0.5 0.947, uniform 0.975, window 0.940, control 0.965).

## Depth vs reach: training time on hard levels is what counts

How far an arm got in training can be measured two ways: the **highest level it trained**, or the **number of
training steps it spent on op 15 and above**. The second one predicts reach; the first one does not.

| column B | steps on op ≥ 15 | newly solved | | column A | steps on op ≥ 15 | newly solved |
|---|---|---|---|---|---|---|
| fixed band | 0 | 59 | | fixed band | 0 | 48 |
| τ=0.5 | 18 | 88 | | τ=0.3 | 0 | 51 |
| uniform 2–20 | 31 | 101 | | τ=0.5 | 0 | 0 |
| range control | 55 | 113 | | bandit | 10 | 41 |
| τ=0.3 | 85 | 109 | | uniform 2–20 | 31 | 77 |
| window | 86 | 120 | | range control | 43 | 88 |
| τ=0.1 | 88 | 115 | | window | 83 | 96 |
| | | | | τ=0.1 | 84 | 94 |

* **The first ~30 steps on hard levels buy most of the gain; after that it flattens.** In column B, 0 → 31 steps
  adds 42 problems (59 → 101); 55 steps (the range control) reach 113; 85–88 steps give 109–120. The top four
  arms sit on the flat part. This is slide 11.
* **It holds in both columns and for every arm**: rank correlation +0.93 over all seven arms in B, +0.85 over
  eight in A. (Rank correlation: +1 means "more steps always means more problems", 0 means no relation.)
* **"Highest level trained" fails**: uniform 2–20 touches op 20 in both columns but solves 101 in B, fewer than
  τ=0.3 which stopped at op 16 (rank correlation drops to +0.71 in B, +0.49 in A). For the five arms that climb, the
  two measures move together, which is why the old version of this slide used levels.
* **Depth past op 16 still buys op 18–20 problems** (32 at op 16 → 44–46 at op 19–20), and little else.

## The tradeoff: τ=0.3 vs τ=0.1, and the scatter

**τ=0.3 vs τ=0.1 in column B is our best-controlled comparison.** Same fixed reward, same compute, same rule; only
the move-up point differs. τ=0.3 stops at op 16 after 85 steps on op 15–17, the same amount of training there as
τ=0.1 got in column A (84). τ=0.1 B rushes through op 15–17 in 31 steps and spends 57 at op 18–19. Against each
column's own fixed band (points of pass@1):

| | τ=0.1, A | window, A | τ=0.3, B | τ=0.1, B | window, B |
|---|---|---|---|---|---|
| highest level | op 17 | op 19–20 | op 16 | op 19 | op 19–20 |
| medium, all problems | −2.3 | −5.2 | −2.6 | **−8.3** | −8.9 |
| medium, normal problems | −3.4 | −8.3 | −2.5 | **−8.6** | −9.5 |
| hard, normal problems | +24.6 | +18.4 | +22.3 | **+13.5** | +14.7 |
| newly solved (of which op 18–20) | 94 (27) | 96 (30) | 109 (32) | 115 (44) | 120 (46) |

* **Depth alone costs reliability.** τ=0.3 B keeps the cost profile of τ=0.1 A (medium −2.6 vs −2.3). τ=0.1 B loses
  8.3 points of medium reliability and gains less on hard normal problems; at op 15 it ends *below* the fixed
  band. The window, which climbs as deep, looks the same. What the deep steps bought: +6 newly solved (+12 at
  op 18–20) for −5.7 points of medium pass@1.
* **It replicates under the paper's grader**: window A (op 19–20) vs τ=0.1 A (op 17), same reward, same reach
  (96 vs 94), medium normal-problem cost −8.3 vs −3.4.
* **It is not the reward**: the two fixed bands end equally reliable on normal problems (medium 0.806 vs 0.813,
  hard 0.192 vs 0.208).

**Left early, not forgotten.** We graded τ=0.1 B's checkpoints at steps 25, 50 and 75 to see whether it *forgot*
the lower levels after leaving them or never *learned* them well. Normal-problem pass@1:

| τ=0.1 B at step (level it was training) | medium, op 11–14 | op 15 | op 16 | op 17 | op 18 | hard newly solved |
|---|---|---|---|---|---|---|
| 25 (op 16) | 0.528 | 0.496 | 0.186 | 0.273 | 0.220 | 73 |
| 50 (op 18) | 0.638 | 0.400 | 0.245 | 0.460 | 0.459 | 106 |
| 75 (op 19) | 0.684 | 0.549 | 0.151 | 0.343 | 0.405 | 111 |
| 100 (op 19) | 0.727 | 0.643 | 0.232 | 0.513 | 0.483 | 115 |
| *τ=0.3 B, step 100* | *0.788* | *0.784* | *0.470* | *0.637* | *0.477* | *109* |
| *fixed band B, step 100* | *0.813* | *0.677* | *0.184* | *0.186* | *0.111* | *59* |

Nothing was lost: medium keeps rising after τ=0.1 left op 11–14 at step 12, and op 15–17 end at their best or
within 0.02 of it. It just never spent enough steps there. So the January fix is "train earlier levels longer",
not "protect against forgetting". The climb is also fast: at step 25, τ=0.1 B already beats the fixed band's
final 59 (73; column A: 56 vs 48).

**The scatter** (`results/deck/s02_reach_vs_reliability.png`, made by `eval/deck_s02_reach_vs_reliability.py`; slide 2): column B, x = hard newly
solved, y = medium pass@1. Walking from the fixed band (59, 74.0%):

| step | newly solved | medium pass@1 |
|---|---|---|
| fixed band → τ=0.5 | +29 (59 → 88) | −1.9 (74.0 → 72.1) |
| τ=0.5 → τ=0.3 | +21 (→ 109) | −0.6 (→ 71.4) |
| τ=0.3 → τ=0.1 | +6 (→ 115) | −5.8 (→ 65.7) |
| τ=0.3 → window | +11 (→ 120) | −6.3 (→ 65.1) |
| uniform 2–20 | 101 | 69.8 (τ=0.3 beats it on both) |
| range control (op 11–19 from step 0) | 113 | 73.1 (beats τ=0.3 on both) |

**τ=0.3 is the best balance among the samplers, not overall, and not a clean win.** The range control beats it on
both axes (113 vs 109 problems; 73.1% vs 71.4%), but its levels were chosen after seeing τ=0.1's run, so it is not
something you could run first. We picked τ=0.3 after seeing these results; column B has one seed per arm; its reach
is not distinguishable from τ=0.1's, and the window may be ahead of it (p = 0.03 before correction). The medium gaps
behind the bend (5.8–6.3 points) are about 8 times column A's widest seed-to-seed spread (0.7 points); the reach
gaps among the top arms (2–11 problems) are at most 3 times its widest spread (4 problems).

## Range vs climb

τ=0.1 differs from the fixed band in two ways: it trains on harder levels, and it gets there step by step. We
split its gain over the fixed band into three parts: harder problems at all (uniform 2–20 minus fixed band), the
right range (range control minus uniform), and the climb itself (τ=0.1 minus range control).

| | harder problems at all | the right range | the climb |
|---|---|---|---|
| column A, 3 seeds (gain of 47) | 64% | 18% | 18% |
| column A, seed 0 (gain of 46) | 63% | 24% | 13% |
| **column B, seed 0 (gain of 56)** | **75%** (+42) | **21%** (+12) | **4%** (+2) |

Column B on normal problems only: 77 / 20 / 3%; on op 18–20: 69 / 31 / 0%.

* **In column B the climb adds nothing measurable at step 100.** τ=0.1 and the range control train the same levels
  with the same compute; only the order differs. They solve 115 vs 113 (9 vs 7 problems only one of them solves,
  p = 0.80) and exactly 44 vs 44 at op 18–20.
* **But the order costs reliability.** The control keeps op 11–14 in every batch (45 of its 100 steps' worth) and
  ends 0.9 points below the band on medium; τ=0.1 left op 11–14 at step 12 and ends 8.3 points below. Hard pass@1:
  control 0.314, τ=0.1 0.278. This fits "left early, not forgotten" above.
* **In column A the climb did more:** a small but consistent edge over the control (17 vs 5 problems only one of
  them solves, 3 seeds pooled, p = 0.02), and it got there faster (at step 25: 54 vs 33 newly solved).
* **In column B the climb is faster too:** at step 25 τ=0.1 has newly solved 73 against the control's 47 (28 vs 2
  problems only one of them solves, p < 0.001) and the fixed band's 37, so it passes the band's final 59 by step 25;
  +10 at step 50 (p = 0.06), +2 at step 75 (`results/deck/timeline_table_B.png`).
* **Caveat:** the control's range was chosen after seeing τ=0.1's run, so 96% is an optimistic estimate of what a range
  picked in advance would get. One seed in column B.

## Smaller findings

* **The bug hurt the grading, not the learning.** The fixed band trained with either reward learns normal problems
  equally (36 vs 35 newly solved) and equation final answers almost equally (accuracy 0.417 vs 0.439). What moved
  is the grade: newly solved 48 → 59, medium pass@1 0.492 → 0.740.
* **Correctly graded, the paper's band sits below the edge.** By the end of the fixed-band run in column B, op 11
  and op 12 succeed 0.86 and 0.79 of the time, and 76–78% of their groups teach nothing (all 6 answers agree).
* **More gradient does not mean more learning.** Share of training groups that teach something (not all 6
  answers the same), column B: τ=0.5 42.3% → 88 newly solved, τ=0.3 41.2% → 109, fixed band 31.9% → 59, τ=0.1
  25.8% → 115, window 22.9% → 120, uniform 16.3% → 101, range control 27.9% → 113. Where the training lands matters, not how much
  gradient it gives.
* **Where a level learns fastest.** A level improves fastest when its success rate is about 40% of where it
  eventually levels off: column B op 13 fastest at 0.27 (levels off at 0.66, 41%), op 14 at 0.23 (0.57, 41%);
  column A op 13 at 0.19 (0.46, 41%), but op 14 at 0.11 (0.35, only 32%). Op 13's peak falls on the first step
  the rate can be measured, so its true peak may be a little lower. That puts the fastest part inside τ=0.3's band in column B and
  inside τ=0.1's band in column A. Where op 15–19 end up in the range control (training success, last 10 steps;
  nearly flat by then): op 15 0.56, op 16 0.33, op 17 0.27, op 18 0.23, op 19 0.09 (op 11–14: 0.86 / 0.76 / 0.65 /
  0.58).
* **Harder levels learn slower at the same success rate.** At a success rate of 0.1–0.2, τ=0.1 B rose +0.72 per 10
  steps at op 14, +0.12 at op 16, +0.008 at op 19.
* **Where the threshold samplers stop.** Rule: a threshold sampler climbs while the level it trains can still
  reach its move-up point, and stops at the first level whose success rate stays below it.

  | arm | move-up point | column A: stops at (success rate there) | column B: stops at (success rate there) |
  |---|---|---|---|
  | τ=0.1 | 0.2 | op 17 (0.174–0.178) | op 19 (0.105; would need ~180 more steps) |
  | τ=0.3 | 0.4 | op 14 (0.369–0.373) | op 16 (0.388; earned op 17 at step 99) |
  | τ=0.5 | 0.6 | op 11 (0.588) | op 15 (0.554, still rising at step 100) |

  τ=0.3 and τ=0.5 in column B were stopped by the 100-step budget, not by the rule. The range control's end
  values predict the stops: the first level below 0.2 is op 19 (τ=0.1 stopped there) and the first below 0.4 is
  op 16 (τ=0.3 stopped there). For τ=0.5 the first level below 0.6 is op 14 (0.58), one level short of where it got;
  op 14 trained alone reaches 0.60–0.62, so this one is borderline.
* **The bandit pays itself (column A only).** Its reward is how much a level improved, and the level it trains
  improves *because* it trains it. So it keeps choosing the same level (90% of every batch on op 12–14) and newly
  solves 41, below the fixed band. Not rerun in column B.
* **The grader fix is incomplete.** Equation pass@1 on the hard set (0.124 for the fixed band) is still far below
  final-answer accuracy (0.439); we have not found why.

## Slides and report

* **Deck (Dec 3):** [docs/slides_outline_v2.md](docs/slides_outline_v2.md), 15 slides built on column B with
  column A as the reproduction. Figures are rebuilt in one pass once the control lands; the old figures in
  `results/` (staircase, hard_by_level, timeline table, S-curve) are column A.
* **Report (due Dec 12):** [report/main.tex](report/main.tex), in the course template (`comp550.sty`), build with
  `report/build.sbatch`. 6 pages plus references. Figures are slots for PNGs from `results/deck/` (see the comment
  at the top of main.tex).
* **Longer write-ups:** [docs/progress_report.md](docs/progress_report.md) (the report in Markdown),
  [docs/claims_changelog.md](docs/claims_changelog.md) (every claim we changed and why).

## How to run

Everything runs through SLURM on the `ai` partition, never on the login node. Heavy files live on scratch.

1. **Paths.** `source slurm/env.sh` sets `EDGE_SCRATCH`, `EDGE_REPO`, `UPSTREAM` (the paper's code, cloned
   next to this repo), `HF_HOME` on scratch, and `EDGE_PY` (the Python env). The defaults point at Eren's
   directories. Export your own `EDGE_SCRATCH` / `EDGE_REPO` / `UPSTREAM` before sourcing, and note that the
   `#SBATCH --output` lines and the `source` line in each script use Eren's paths.
2. **Environment.** Exact versions we use:

   | component | version |
   |---|---|
   | paper's code ([Interplay-LM-Reasoning](https://github.com/Interplay-LM-Reasoning/Interplay-LM-Reasoning)) | commit **`ab728f05d81de9af38d0ca155a84166b037e355a`** (2026-06-08), unmodified |
   | verl | **0.5.0.dev**, the copy inside that commit (`verl/`), used through `PYTHONPATH`, not pip-installed |
   | Python | 3.12 (conda env at `$EDGE_SCRATCH/envs/edge`) |
   | torch / CUDA | 2.7.1 / cu126 |
   | vLLM | 0.10.1.1 |
   | transformers | **4.55.4** (pip otherwise picks 5.x, which breaks loading) |
   | flash-attn | 2.8.3, built from source for A40/A6000 (`sm_80`) |
   | ray / tensordict / numpy / uvloop | 2.60.0 / 0.10.0 / 2.2.6 / **0.21.0** |
   | everything else | `requirements-lock.txt` (full `pip freeze`, 223 packages) |

   We never change the paper's code: our samplers plug into verl's existing curriculum-sampler hook
   (`data.sampler.class_path` in the YAML).

   To rebuild from scratch (clones the paper's code at that commit, creates the env, installs verl's
   dependencies, compiles flash-attn, downloads the model and data, then checks the result against the lock file):
   ```bash
   git clone https://github.com/AcarBasaran/chasing-the-edge && cd chasing-the-edge
   export EDGE_SCRATCH=/scratch/$USER/chasing-the-edge EDGE_REPO=$PWD UPSTREAM=$(dirname $PWD)/Interplay-LM-Reasoning
   sbatch --wait --cpus-per-task=32 --mem=160G --time=03:00:00 slurm/run_cpu.sbatch 'bash slurm/setup_env.sh'
   sbatch --wait slurm/run_cpu.sbatch '$EDGE_PY -m pytest -q tests'
   ```
   `slurm/setup_env.sh` chains the exact steps used on 2026-11-15. Known traps it handles: the prebuilt
   flash-attn wheel needs a newer glibc than VALAR's; uvloop ≥ 0.22 breaks verl's worker startup; verl pins
   numpy < 2, which breaks pandas and scipy, so we keep numpy 2.2.6. Two traps are handled in the job scripts
   instead: SLURM sets `ROCR_VISIBLE_DEVICES`, which verl rejects, and Ray's sockets can't live on scratch.
3. **Column B runs.** They differ from column A only in the reward: `reward/reward_fn_fixed.py`, set through
   `custom_reward_function.path` (the `rl_*_fixedreward.yaml` configs, or a command-line override). Their test
   scores use the fixed grader. Every column-B job runs from a **pinned copy** of the repo: `slurm/pin.sh` checks a
   commit out as a separate folder on scratch, so editing the live repo cannot change a queued job (column B
   runs: commit d7ab4b5; range control: 62470e3).
4. **Jobs.**

   | script | what it does |
   |---|---|
   | `slurm/run_cpu.sbatch '<cmd>'` | any CPU-only command from the repo root (tests, tables, plots) |
   | `slurm/rl_run.sbatch <arm> <seed>` | a full GRPO run (we use 1 GPU: `--gres=gpu:1 --cpus-per-task=12 --mem=40G`). Arms = `configs/rl_<arm>.yaml` |
   | `slurm/post_run.sh <run_id> <train_jobid>` | queue merge → pass@128 eval → analysis behind a training job |
   | `slurm/gate1_eval.sbatch` | pass@k evaluation. Array tasks 19–21 = easy/medium/hard. Set `MODEL=`, `RUN_DIR=` |
   | `slurm/merge_ckpt.sh <run_id> <step>` | turn a training checkpoint into a model folder the evaluator can load |
   | `slurm/stall_watchdog.sh` | cancels any training or eval job whose log or step counter stops moving for 30 minutes |
   | `slurm/pin.sh [commit]` | make a pinned copy of the repo for queued jobs |

5. **Where things land** (all under `/scratch/ebasaran22/chasing-the-edge/`): `outputs/runs/<run_id>/` holds
   `train.log`, `sampler_log.jsonl` (the sampler's choice every step), `resolved_config.yaml`, `git.txt` and
   checkpoints; `logs/` holds every job's output; `code/<commit>/` holds the pinned copies.

## Where things are

| folder | contents |
|---|---|
| `samplers/` | the samplers (`core.py`, including the window), the verl hook (`verl_adapter.py`), the simulated-model harness (`mock.py`) |
| `reward/` | the fixed training reward (column B) |
| `eval/` | pass@k, scoring, the fixed parser (`parser_fix.py`), every table and plot script |
| `configs/` | one YAML per run (`rl_<arm>.yaml`; `*_fixedreward.yaml` for column B) |
| `slurm/` | job scripts, environment setup, pinning |
| `data/` | test sets (`testsets/`) and the tracking set (`track32/`) |
| `results/` | per-problem results: column A in `per_problem/` (base model: `base_per_problem.csv`), column B in `per_problem_fixed/` (base model: `per_problem_fixed/base.csv`); τ=0.1 B checkpoints in `per_problem_ckpt_fixed/`; CSVs and plots |
| `docs/` | results (`results_fixed_reward.md` = column B, `results_seeds.md` = column A), slide outlines, report draft, claims changelog, gate reports |
| `report/` | the progress report in LaTeX (ACL style) |
| `tests/` | unit tests |

Project brief for Claude Code sessions: [CLAUDE.md](CLAUDE.md).
