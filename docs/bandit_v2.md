# Bandit v2: corrected account of the old bandit, design of the new arms (2026-12-13)

Branch `sampler/bandit-v2`. Status: design approved by Acar 2026-12-13; mock done 2026-12-13 (section 4);
**Stage 1 approved 2026-12-27**: one seed each of bandit-exp3, bandit-exp3-cap and the old bandit under the
fixed grader (section 5, whose reading was written and committed before the jobs started). Seeds only after
Acar has seen Stage 1. **Stage 1 ran 2026-12-27/28; results read against section 5 in section 8.** **Seeds (two more each of bandit-exp3-cap and τ=0.1, fixed grader) approved 2026-12-28; decision rule in section 10, committed before launch.** The old bandit (`method: bandit`, `configs/rl_bandit.yaml`) stays unchanged as its
own arm.

## 1. What actually happened to the old bandit (correction for the final report)

The submitted progress report (§5.7 and "Changes since the proposal") says the bandit spends rollouts on probes
that the threshold sampler no longer needs. **That overstates the probe cost.** From the three paper-grader run
logs (`outputs/runs/bandit_s{0,1,2}/sampler_log.jsonl`, deleted in the 2026-12-23 scratch reset; the same numbers
follow from the derived tables kept in home: `results/bandit_q.csv`, `results/bandit_phases.csv`,
`results/sampler_levels.csv`):

* **Probes cost 0.30% of the budget, and were trained on.** 4 probe steps (0, 25, 50, 75) x 4 prompts x 19 levels
  = 304 of 102,400 prompts. Probe prompts are ordinary members of the training batch
  (`samplers/verl_adapter.py`), so they are trained on like any other prompt.
* **Only 3 value updates in 100 steps.** Q changes only at probe steps; the first probe (step 0) only sets the
  baseline, so Q is updated at steps 25, 50 and 75. Steps 75-99 run on the step-75 decision.
* **The first quarter of the run is uniform over op 2-20.** All Q = 0 until step 25 and ties are broken at
  random for every prompt, so steps 0-24 sample uniformly; 47% of those prompts went to op 2-10 (base success
  >= 0.59), about 12% of the whole run's budget.
* **Argmax is winner-take-all.** From step 26 the greedy level gets ~90% of every batch (900-957 of 1,024 prompts
  across the three seeds; 909-951 in seed 2).
  op 15+ gets 3.2% of prompts after the first update, exactly the epsilon floor; the greedy choice was never
  op 15+ (0 of 72 steps, all seeds).
* **The decisions were inside the measurement noise.** At a probe step, levels other than the greedy one are
  measured on 24-54 answers (+/-0.06-0.09 at p ~ 0.3); the top Q values differ by ~0.01 (seed 0, step 50: op 13
  +0.102 vs op 15 +0.094).
* **Lock-in.** Step 25: op 13 has the largest rise in all three seeds (Q = 0.085 / 0.098 / 0.081), op 12-14 next;
  op 15-17 had success 0.00-0.02 so Q ~ 0. The greedy level then stays in op 12-14 for the rest of the run
  (seed 0: 13/13/13; seed 1: 13/12/13; seed 2: 13/14/12 after the updates at 25/50/75).
* **Self-reward was real but small.** Training lifted the greedy level (seed 0: op 13 0.28 -> 0.42 over steps
  25-50), but spill-over lifted op 15 by a similar amount with almost no training (0.00 -> 0.31). What kept op 15
  out was argmax with a 0.008 margin, not a large self-reward.

Suggested wording for the final report: "The old bandit's failure was mostly mechanical: it updated its values
only three times in 100 steps, spent its first quarter sampling uniformly over op 2-20 (12% of the budget on
levels the base model already solves), and gave 90% of every batch to the argmax level on value gaps of about
0.01, well inside the +/-0.06-0.09 noise of its probes. Its probes cost only 0.3% of the budget."

## 2. Literature behind the design (for the final report's related work)

* **Graves et al. (2017), Automated Curriculum Learning for Neural Networks** (arXiv 1704.03003, ICML 2017,
  `graves2017automated` in refs.bib). Reward = learning progress on the sample just trained ("prediction gain",
  a per-step self-progress signal). Bandit = Exp3.S (softmax with importance weighting and fixed-share mixing),
  rewards rescaled by clipping to the 20th-80th percentile of past rewards and mapping to [-1, 1]. They define
  "target prediction gain" (progress on the target task) and set it aside: it "tends to suffer from high
  variance, and also runs counter to the premise that, early in training, the model cannot improve on the
  difficult target task" (§3.1). On bAbI only prediction gain and self-prediction gain beat uniform sampling;
  "the other gains were either roughly equal to or worse than uniform" (§5).
  -> justifies not paying a level by the next level's rise (our Fix 1), and the Exp3.S mechanics of bandit-exp3.
* **Matiisen et al. (2020), Teacher-Student Curriculum Learning** (arXiv 1707.00183, IEEE TNNLS 31(9),
  `matiisen2019teacher`). Reward = slope of the task's learning curve; tasks are sampled by the **absolute
  value** of the slope, because "if the change in scores is negative, this must mean that unlearning occurred and
  this task should be practiced more". Window teacher: regression slope over recent scores.
  -> justifies |slope| over a short window.
* **Chen et al. (2025/2026), Self-Evolving Curriculum (SEC)** (arXiv 2505.14970, COLM 2026, `chen2025sec`).
  Each problem category (e.g. difficulty level) is an arm; reward = batch mean of |advantage|, "a proxy measure
  for immediate learning gain"; arms sampled from a Boltzmann distribution to fill each batch. |advantage| peaks
  at p = 0.5 and measures current informativeness, not progress. Our own result that the informative share does
  not predict new ability (tau=0.5 has the largest share, 42.3%, and newly solves 88) is the reason we do not
  copy SEC's reward.
* **Florensa et al. (2018), Goal GAN** (`florensa2018goalgan`): trains on goals with success in [0.1, 0.9].
  The nearest published relative of the cap in bandit-exp3-cap.

## 3. The two new arms (both `method: bandit_exp3`, `samplers/core.py::Exp3Bandit`)

| | bandit-exp3 | bandit-exp3-cap |
|---|---|---|
| arms | op 11-20 | op 11-20 |
| policy | pi = 0.9 softmax(w) + 0.1/10 (1% floor per arm, deterministic allocation) | same |
| measurement | success read from the trained batch; n-weighted LS slope over the last 5 steps, >= 64 answers | same |
| raw reward | \|slope\| | \|slope\|, but 0 once the window's pooled success >= 0.3 |
| rescaling | 20th-80th percentile of past raw rewards -> [-1, 1] (Graves) | same |
| update | Hedge with fixed share = Exp3.S under full feedback; eta = sqrt(8 ln K / T) = 0.43, alpha = 1/T = 0.01 | same |
| probes | none (probe_every 0); extra measurement rollouts: 0% of budget | same |

Why "Exp3.S under full feedback": Exp3.S observes one arm per round and importance-weights it by 1/pi. Here every
arm is in every batch (the 1% floor) and is measured every step, so the importance weight is 1 and the update
reduces to Hedge with fixed share. eta and alpha are the textbook values for K = 10, T = 100, not tuned.

Budget: identical to every arm (100 steps x 1,024 prompts x 6 answers); the floor prompts are trained on.

## 4. Mock (samplers/mock_spill.py), 2026-12-13

**Model.** Each level has its own success logit a_L, moving toward a level-specific ceiling at a rate set by
the GRPO signal (informative groups) it receives from training on itself and its neighbours:
a_L += eta * min(1, sum_j q_j phi_j K(L-j)) * (A_L - a_L), K(d) = k_up^d for the levels above the trained one,
k_dn^d below. Two earlier forms (one shared ceiling, unbounded growth) could not fit the data (RMSE 0.10-0.19).

**Fit** (`results/mock_spill/fit_params.json`), differential evolution on the seven column-B runs (no bandit run):
(a) every logged per-step training success at op 11-20, and (b) end-of-training test pass@1 per level, each arm
MINUS the fixed band (differences cancel test-set difficulty and the T=0.7/1.0 gap, and they see levels an arm
never trained, which the logs cannot). RMSE 0.069 on the logs, 0.054 on the differences. Fitted transfer:
eta 0.96, **k_up 0.27** (training op L lifts op L+1 by 27% of its own gain), k_dn ~1.0 (training a level
fully helps easier ones), ceilings A_L = 2.07 - 0.535 (L - 11).

**Replay** (closed loop through the real verl adapter, 1,024 prompts x 6 answers, 100 steps, 5 seeds;
`results/mock_spill/replay*.csv`, `replay_shares*.png`). "Reach" in the mock = true success averaged over op
15-20 at the end (the mock has no test set).

| arm | op 15+ share, last 50 steps | top level's share | batch entropy (nats) | locked on op 12-14 | top level at step 99 | mock reach (op 15-20) |
|---|---|---|---|---|---|---|
| fixed band | 0% | 0.27 | 1.38 | - | 11-14 | 0.117 |
| threshold tau=0.3 | 100% | 1.00 | 0 | 0/5 | 16 | 0.214 |
| threshold tau=0.1 | 100% | 1.00 | 0 | 0/5 | 18 | 0.237 |
| **old bandit** | 12% | 0.69 | 1.01 | **4/5 (from step 26)** | 13,14,14,14,15 | 0.129 |
| **bandit-exp3** | 58% | 0.42 | 1.63 | 0/5 | 16,14,14,15,15 | 0.214 |
| **bandit-exp3-cap** | 95% | 0.53 | 1.26 | 0/5 | 17,17,18,17,17 | 0.236 |

Sensitivity to the one parameter that sets the self-reward strength (k_up; 5 seeds each):

| k_up | old bandit: locked / op 15+ share | bandit-exp3: op 15+ / top at step 99 / reach | bandit-exp3-cap: op 15+ / top at 99 / reach |
|---|---|---|---|
| 0.1 (strong self-reward) | 5/5 / 3.3% | 58% / 13,13,12,17,13 / 0.159 (tau=0.3: 0.180) | 95% / 18,18,17,19,18 / 0.217 (tau=0.1: 0.224) |
| 0.27 (fitted) | 4/5 / 12% | 58% / 16,14,14,15,15 / 0.214 | 95% / 17,17,18,17,17 / 0.236 |
| 0.5 (weak) | 3/5 / 21% | 56% / 14,15,17,15,14 / 0.238 | 95% / 17,19,19,18,19 / 0.239 |

Reading:
* The old bandit reproduces its real behaviour: lock-in on op 12-14 from step 26. At k_up = 0.1 it matches
  the real runs closely (5/5 locked, op 15+ share 3.3% vs 3.2% real).
* bandit-exp3 never locks and spreads its batch (entropy 1.4-1.9 vs 1.0), but it does not climb steadily: its
  top level wanders between op 13 and 17, and with strong self-reward (k_up 0.1) it drifts back to op 12-13 in
  4 of 5 seeds and reaches less than tau=0.3. The self-reward pull is still there; softmax only dilutes it.
* bandit-exp3-cap moves up in every seed and setting (top level op 17-19 at the end, 95% of the batch at op 15+)
  and matches tau=0.1's mock reach. It behaves like a softened threshold sampler.
* Mock limits: it cannot show the reliability cost (op 11-14 reach their ceilings in every arm, because
  training harder levels fully helps easier ones, k_dn ~1), and its reach is a success rate, not newly-solved
  counts. It is fitted to the same seven runs, so it can only say what follows from their dynamics.

## 5. Stage 1: pre-registered reading (written 2026-12-27, committed before any Stage 1 job started)

Approved by Acar 2026-12-27. One seed (0) per arm, fixed grader, the same budget as every arm (100 steps x 1,024
prompts x 6 answers, probes inside the batch), one pinned commit, one A40 per run, about 27 GPU-h with evals.
Seeds come only after Acar has seen what the arms do.

| run id | config | differs from |
|---|---|---|
| `bandit_fixedreward_s0` | `rl_bandit_fixedreward.yaml` | column-A `bandit_s0` in the reward only |
| `bandit_exp3_fixedreward_s0` | `rl_bandit_exp3_fixedreward.yaml` | the old bandit under B in the design (mechanics) |
| `bandit_exp3_cap_fixedreward_s0` | `rl_bandit_exp3_cap_fixedreward.yaml` | bandit-exp3 in the cap only |

### 5.1 Measures, fixed now

Behaviour, from `sampler_log.jsonl` (`chosen` = prompts per level each step; the **top level** of a step is the
level with the most prompts, ties going to the lower level):
* **op 15+ share**: share of prompts at op >= 15 over steps 50-99. The floors are 3.2% for the old bandit
  (epsilon spread over 19 levels) and 6% for the new arms (1% x 6 arms).
* **End level**: median top level over steps 90-99.
* **Locked**: top level in op 11-14 at >= 80% of steps 25-99, and op 15+ share < 20%.
* **Drifted back**: not locked; the top level was >= 15 for >= 5 consecutive steps at some point; end level <= 13.
* **Climbed**: not locked; end level >= 15.
* **Wandered**: anything else (described, not classified further).

Outcomes, from pass@128 with the fixed grader, the columns of the report's main table (column B):
* **Newly solved**: hard-set problems (op 15-20, 204 problems) at 0/128 for the base model and > 0/128 after.
* **op 18-20 newly solved**: how far up the gain reaches.
* **Medium pass@1 vs the fixed band (B)**, in points: the reliability cost.
* The grader-independent "normal newly" count, as a check.

References (column B, seed 0; newly solved / op 18-20 / medium vs band): fixed band 59 / 8 / -; tau=0.5
88 / 16 / -1.9; uniform op 2-20 101 / 33 / -4.2; tau=0.3 109 / 32 / -2.6; range control 113 / 44 / -0.9;
tau=0.1 115 / 44 / -8.3; window 120 / 46 / -8.9. The old bandit under the paper grader (column A): 41
(3 seeds 40.7 +/- 3.5), against the band's 48.

**Noise rule.** Stage 1 is one seed per arm, and the column-B references are also one seed each. In column A's
three-seed arms the hard newly-solved count varies by at most 7 between seeds (tau=0.1 94/94/97, old bandit
41/37/44, uniform 77/78/79, range control 88/84/87). So a difference of **<= 8 counts as no difference, 9-15 as
suggestive (needs seeds), > 15 as likely real (still to be confirmed with seeds)**. tau=0.1 and tau=0.3 differ by
6 in column B, so they are one group: **"close to tau=0.1/0.3" means 101-123 newly solved.** "Nearer the band"
means <= 80 (the midpoint between the band's 59 and the group's 101).

### 5.2 bandit-exp3-cap

Prediction (mock): it climbs to op 17-19 with about 95% of its prompts at op 15+, and its mock reach equals
tau=0.1's. On the real model: newly solved in the tau group (101-123), medium cost between tau=0.3's and
tau=0.1's.

| outcome | what we conclude |
|---|---|
| **Climbs, newly solved 101-123: close to tau=0.1/0.3** (the prediction) | The cap does the work. "Stop paying a level once its success passes 0.3" is a threshold rule in bandit form, and a learning-progress bandit with it lands where the threshold samplers land. For the report: the edge-tracking result does not depend on the sampler family, and the bandit adds machinery, not reach. We do not claim the bandit beats the threshold. If its medium cost is >= 3 points smaller than tau=0.1's ~~(it keeps a 1% floor on op 11-14 and spreads its batch)~~ *[struck 2026-12-28: this rationale was measured in section 11 and not supported; the 3-point rule itself is unchanged]*, add "same reach, smaller reliability cost" as suggestive, pending seeds. |
| **Beats them: newly solved >= 124** (more than 8 above tau=0.1; would also top the window's 120) | Suggestive at 124-130, likely real from 131, but one seed against one seed either way. The candidate explanation: spreading the batch over several hard levels in proportion to progress beats concentrating on one level. Before claiming it we need seeds of this arm and of tau=0.1 under the fixed grader (tau=0.1's B number is also one seed). First check that the gain sits at op 15-20 and not in one level. |
| **Stuck anyway: locked, or newly solved <= 80** | The mock got the real dynamics wrong, and a progress bandit with correct mechanics and a cap still does not find the edge in 100 steps. The log says which mechanism: (i) the higher levels show no measurable slope (their success stays near 0 on the 60 floor answers a step until spill-over arrives) while the trained level stays below 0.3, so the cap never fires; or (ii) the slope estimates are noise-dominated and the weights random-walk. Either way the report says the threshold sampler's success-rate signal is more robust than a learning-progress signal at this budget, and names the measured reason. That is a negative result about the bandit family, not a bug. |
| In between (81-100, not locked) | Partial. Describe where it trained; no claim either way until seeds. |

### 5.3 bandit-exp3

Prediction (mock): it never fully locks and spreads its batch (about 58% at op 15+), with the top level
wandering over op 13-17 and newly solved near tau=0.3 under the fitted transfer. If self-reward is strong (mock
k_up 0.1), it drifts back to op 12-13 (4 of 5 seeds) and falls below tau=0.3.

| outcome | what we conclude |
|---|---|
| **Climbs or spreads without drifting back, newly solved 101-123** | The old bandit's failure was mechanical (section 1): three updates per run, argmax, 12% of the budget on op 2-10. Fixing those is enough; the self-reward bias exists but softmax dilutes it on the real model. The cap is then not needed for reach, and exp3 vs cap is compared on medium cost and op 18-20 depth. |
| **Drifts back to op 12-13** (as in the strong-self-reward mock), newly solved between the band and the tau group (about 60-100) | The self-reward pull is real: a level rises because it is trained, so a learning-progress reward keeps paying the level being trained. Graves's prediction gain is also a self-progress signal, and on a moving edge such a signal favours whatever is being trained. If the cap arm climbs at the same time, the cap is the ingredient that matters (a one-variable comparison, like tau=0.3 vs tau=0.1). That is the cleanest bandit result we could get, and the first to confirm with seeds. |
| **Locks on op 12-14 like the old bandit** (locked; op 15+ share near the 6% floor) | Fixing the mechanics does not fix the bandit: the self-reward dominates. Then section 1's "mostly mechanical" wording is wrong, and the final report must say "both the mechanics and the reward": the old bandit would have locked in with any update rule. |
| **Beats the tau group (>= 124)** | As for the cap: suggestive, and needs seeds of exp3 and of tau=0.1 under B. |
| Wanders, newly solved 81-100 | Partial, like tau=0.5 (88). Describe; no claim until seeds. |

### 5.4 The old bandit under the fixed grader

Prediction: the same as its paper-grader runs. Uniform over op 2-20 until step 25, then argmax on op 12-14 for
the rest of the run, op 15+ share about 3%, newly solved at or below the fixed band's 59 (it spends 12% of the
budget on op 2-10).

| outcome | what we conclude |
|---|---|
| **Locks on op 12-14, newly solved <= 70** | The lock-in is the design, not the grader. Old vs new compare cleanly within column B. |
| **Does not lock: the top level reaches op 15+** | The grader contributed to the old lock-in: the paper grader zeroes some correct solutions (the parser bug behind column B), so progress at op 15+ may have been invisible to it. Section 1 then needs that caveat, the column-A bandit result cannot be called a design failure alone, and old vs new are compared only within column B. |

### 5.5 What the runs record (decided 2026-12-27, before launch)

Checkpoints live on scratch, which was wiped once already, so everything a later question could need is produced
by the chain (`slurm/stage1_chain.sh`) and copied to home, instead of planning to go back:

| what | why | where it ends up |
|---|---|---|
| hard-set pass@128 at steps 25, 50, 75 (plus the step-100 easy/medium/hard eval) | the speed table of the progress report (`results/deck/timeline_table_B.csv`) for the bandit arms; `eval/stage1_timeline.py` builds it and first reproduces the published tau=0.1 / control / band numbers | `results/stage1/timeline_hard_B.csv`; per-problem tables `results/stage1/<run>/` |
| merged models at steps 25, 50, 75, 100 (0.4 GB each) | any evaluation we have not thought of (another test set, temperature, k > 128, easy/medium timelines, informative share on a common probe set) stays possible, at GPU cost | `../chasing-the-edge-artifacts/stage1/<run>/hf/` (outside git) |
| every eval's generations, gzipped | re-grading on CPU with any scorer (paper grader, answer-only, a future parser fix), output-length and truncation checks, error analysis | `../chasing-the-edge-artifacts/stage1/<run>/eval*/` |
| sampler log, train log (incl. the per-level tracking sweep), resolved config, git.txt, timing, edge speed | level trajectories, per-level success and informative share per step, Exp3 weights and rewards, provenance | `results/stage1/<run>/` |

Not kept: the FSDP training checkpoints (optimizer state). Training past step 100 would not be a faithful resume
anyway, because verl's checkpoint does not carry our sampler's state (Exp3 weights and windows, the old bandit's
Q values), so it would be a new run either way.

GPU cost: training 3 x ~9 GPU-h, step-100 evals 3 x 0.5, timeline evals 9 hard-set evals at ~0.12-0.15 each:
about 30 GPU-h, up from about 28.5 without the timeline (+1.1-1.4). Evaluating easy and medium at steps 25/50/75
as well would add about 3.4 more; the saved models keep that possible later.

### 5.6 What Stage 1 cannot settle

One seed per arm, against one-seed references. Any reach difference of 15 newly solved or less is a hypothesis
for Stage 2, not a result. Stage 1 settles behaviour (locked, drifted back, climbed) more firmly than outcome
counts, because the sampler log shows it step by step.

## 6. Notes for the final report

* **Untuned rates.** eta = sqrt(8 ln K / T) = 0.43 and fixed share alpha = 1/T = 0.01 (K = 10, T = 100) are
  standard choices, fixed before any data and never tuned. Keep them untuned and say so: every other arm runs
  with one setting, and tuning the bandit on our runs would make it the only arm fitted to the data. One
  precision for the write-up: sqrt(8 ln K / T) is the standard Hedge rate for rewards in [0, 1], while our
  rescaled rewards lie in [-1, 1] (scaling by the range would give 0.21). Call it "the standard Hedge rate"; do
  not claim it is optimal for our reward range.
* **Methodology sentence (draft):** "Because the 1% floor puts every level in every batch, every arm is
  observed at every step, so the importance weight of Exp3.S (one over the probability of observing an arm) is 1
  and its update reduces to its full-information form, Hedge with fixed share (Freund and Schapire, 1997;
  Herbster and Warmuth, 1998), run with the standard rates eta = sqrt(8 ln K / T) = 0.43 and alpha = 1/T = 0.01
  for K = 10 levels and T = 100 steps, untuned." Needs bib entries for Freund & Schapire 1997, Herbster &
  Warmuth 1998 and Auer et al. 2002 (Exp3 / Exp3.S).
* **Sources after the scratch reset (2026-12-23).** The raw sampler logs and checkpoints of every run before
  Stage 1 were deleted with `outputs/`. Section 1's numbers follow from the derived tables in home (checked
  2026-12-27). The mock (section 4) can no longer be re-fitted, because its fit read the column-B sampler logs;
  its numbers stand as recorded on 2026-12-13.

## 7. What the 2026-12-23 scratch reset made impossible (do not plan these)

Gone: every earlier run's checkpoints and merged models, eval generations, sampler logs, train logs, edge-speed
and timing logs, resolved configs. What survives is in home: the per-problem tables (`results/per_problem*`, with
n, c_eval, c_train, c_answer per problem) and the derived CSVs in `results/`. Still possible: anything computed
from those tables (pass@k for any k <= 128, newly solved by level, normal-problem counts, seed statistics, McNemar
and sign tests), the base model and the released RL checkpoint (re-downloaded from HuggingFace, test split
byte-identical), and new runs of any arm. Permanently impossible for the earlier runs:

1. **Any new evaluation of an earlier model**: another or bigger test set, another temperature, k > 128, the
   informative share on a fixed probe set at other steps, a second look at any checkpoint.
2. **Timelines beyond the ones already evaluated.** Step 25/50/75 results exist only for column-B tau=0.1, range
   control and fixed band, and column-A tau=0.1 and op 11-17 control (3 seeds each), all hard set only. No
   timeline for tau=0.3, tau=0.5, window, uniform or the old bandit, and no easy/medium timeline for any run.
3. **Re-grading earlier outputs**: no other scorer or criterion beyond the three stored per problem (eval, train,
   answer-only), no future parser fix, no output-length or truncation check on RL checkpoints, no error analysis or
   example outputs.
4. **Per-step training detail not already tabulated.** Column A keeps per-step level shares and the trained
   batch's mean success and informative share (`sampler_levels.csv`), the old bandit's Q per probe step
   (`bandit_q.csv`), and per-level S-curves for fixed band and uniform (`scurve.csv`). Column B keeps only the
   threshold runs' level segments (`stall_law_*_fixed.csv`). Gone for every run: per-level success and n at each
   step, the per-level tracking-sweep curves from train.log, the samplers' internal state; and for column B the
   per-step batches of the window (its centre level was recovered, item 5), uniform and control.
5. **Figures that read sampler logs** (`eval/deck_style.py` reads `outputs/runs/*/sampler_log.jsonl`) can no longer
   be regenerated by their scripts. **Correction (2026-12-27): the staircase (report Figure 3) is NOT lost.** All
   four of its lines were recovered exactly: `eval/staircase_recover.py` reads them from the vector paths of the
   published PDF, the three threshold lines match `stall_law_segments_fixed.csv` step for step (residual 0), which
   validates the window line from the same file; per-step levels in `results/staircase_B_levels.csv`. So Figure 3
   can be redrawn with the bandit arms beside it (`eval/report_staircase_bandits.py`, prototyped on placeholder
   logs). What stays lost is everything else those logs held for column B (item 4).
6. **Run-level provenance files** (`resolved_config.yaml`, `git.txt`, job host and GPU). The configs and the
   pinned commits (d7ab4b5, 62470e3) are in git, so what each run used can still be stated.

## 8. Stage 1 results, read against section 5 (written 2026-12-28, after the runs; section 5 is unchanged)

**Provenance.**
- Commit 93881db (pinned copy), seed 0, fixed grader, 100 steps x 1,024 prompts x 6 answers per arm.
- All three trainings completed (9.1 / 9.7 / 7.9 h), and none needed a Ray-start retry.
- Four of the nine step-100 eval tasks crashed while vLLM was starting. Several eval jobs filled the empty
  torch.compile cache at once (it was empty after the scratch reset), and one read a file another had not
  finished writing. Those tasks were re-run unchanged.
- Total 30.9 GPU-h, including about 0.3 for the crashed tasks.
- `eval/stage1_timeline.py` reproduced the published τ=0.1, control and band timelines before writing. The
  outcome metrics reproduce `results/deck/s02_points.csv` for the band, τ=0.1 and the control.
- Data:
  - `results/stage1/timeline_hard_B.csv` and `results/stage1/<run>/`;
  - models and generations in `../chasing-the-edge-artifacts/stage1/`;
  - figure `docs/figures/staircase_bandits_stage1.png`.

### 8.1 Numbers

Behaviour (section 5.1 rules, from `sampler_log.jsonl`):

| arm | op 15+ share, steps 50-99 | end level | top level in op 11-14, steps 25-99 | longest run with top level >= 15 | branch |
|---|---|---|---|---|---|
| bandit-exp3-cap | 95.1% | 18 | 0% | 77 steps | **Climbed** |
| bandit-exp3 | 44.8% | 13 | 75% | 8 steps (85-92) | **Drifted back** (borderline, see 8.3) |
| old bandit (B) | 3.3% | 14 | 99% | 2 steps | **Locked** (op 13 at steps 26-79, op 14 at 80-99) |

Outcomes (column B, step 100):

| arm | hard newly solved | op 18-20 | normal problems only | medium pass@1 vs band (points) | easy pass@1 |
|---|---|---|---|---|---|
| fixed band | 59 | 8 | 35 | 0 (74.0%) | 96.6 |
| τ=0.1 | 115 | 44 | 70 | -8.3 | 94.2 |
| range control | 113 | 44 | 69 | -0.9 | 96.5 |
| **bandit-exp3** | **114** | 39 | 70 | **-0.4** | 96.2 |
| **bandit-exp3-cap** | **121** | 48 | 73 | **-2.8** | 95.7 |
| **old bandit (B)** | **66** | 10 | 40 | -0.4 | 96.4 |

Hard newly solved at steps 25 / 50 / 75 / 100:

| arm | 25 | 50 | 75 | 100 |
|---|---|---|---|---|
| bandit-exp3-cap | 61 | 108 | 116 | 121 |
| bandit-exp3 | 36 | 85 | 104 | 114 |
| old bandit (B) | 15 | 36 | 41 | 66 |
| τ=0.1 | 73 | 106 | 111 | 115 |
| range control | 47 | 96 | 109 | 113 |
| fixed band | 37 | 47 | 54 | 59 |

### 8.2 bandit-exp3-cap: "Climbs, newly solved 101-123: close to τ=0.1/0.3" (the predicted branch)

- **Behaviour matched the mock.** It climbed exactly as the mock predicted (95% of prompts at op 15+; end level 18, against op 17-19
predicted). It newly solves 121: 6 above τ=0.1 and 1 above the window, which is no difference under the noise rule.
- **Conclusion, as pre-registered.** The cap does the work. A learning-progress bandit that stops paying a level once its
success passes 0.3 lands where the threshold samplers land. The edge-tracking result does not depend on the
sampler family, and the bandit adds machinery, not reach. We do not claim it beats the threshold sampler.
- **Medium cost.** It costs 2.8 points, 5.5 points less than τ=0.1's 8.3. That clears the pre-registered 3-point bar, so we
add **"same reach, smaller reliability cost" as suggestive, pending seeds**. The cost lies within the predicted
range, between τ=0.3's 2.6 and τ=0.1's 8.3, at the τ=0.3 end.
- **Speed.** It is slower than τ=0.1 at step 25 (61 vs 73) and level with it from step 50.

### 8.3 bandit-exp3: between two pre-registered rows

**What the rule says.** By the section 5.1 rule it **drifted back**: it was not locked (75% < 80%), its top level was >= 15 for 8
consecutive steps (85-92), and its end level is 13. Its reach, though, is **114, in the τ group (101-123)**.

**Which row it fits.** The drift-back row predicted reach "between the band and the τ group (about 60-100)", so the arm matches
that row in behaviour but not in outcome. It matches the "climbs or spreads without drifting back, 101-123" row
in outcome but not in behaviour. The pre-registration did not foresee a drift-back with τ-group reach, so no
row applies cleanly. What can be read off:

1. **It did not lock** (row 3 ruled out). Fixing the mechanics does fix the lock-in. Section 1's "mostly
   mechanical" stands, and the report does not need "both the mechanics and the reward".
2. **The drift-back is borderline and late.** The end level sits exactly at the cutoff. The top level fell to 13
   only at steps 93-99, by which time 104 of the 114 were already solved (step 75). Even then the batch kept
   30-39% of its prompts at op 15+, and 45% over steps 50-99.
3. **It looks more like an oscillation than a one-way drift.** The top level ran 13 (steps 10-31), 14-16
   (32-64), 11-13 (65-70), 14 (71-75), 12-14 (76-81), 14-18 (82-92, mostly 16-18) and 13 again (93-99). "Wandered" describes it
   better than the rule's label, but the rule was fixed in advance, so the label stays and this is the description.
4. **exp3 vs cap (one variable).** The cap changes where the bandit trains (95% vs 45% at op 15+) but not how
   much it solves at this budget: 121 vs 114, which is no difference. On depth, op 18-20 is 48 vs 39. That is
   a 9-problem gap on a subset; the noise rule was set for the total, so read it as suggestive at most. On
   reliability, the cap costs 2.4 more medium points.

The drift-back row's mechanism reading ("the self-reward pull is real") is taken up in 8.5.

### 8.4 Old bandit under the fixed grader: "Locks on op 12-14, newly solved <= 70" (the predicted branch)

- **Behaviour.** As predicted: uniform over op 2-20 to step 25, then argmax on op 13, and on op 14 after the step-75 update.
  op 15+ share 3.3% (the epsilon floor is 3.2%). op 2-10 took 15.9% of the run: the uniform first quarter plus the
  epsilon spread.
- **Reach.** Newly solved 66: 7 above the band's 59, which is no difference under the noise rule (the prediction was "at or
  below 59").
- **Conclusion, as pre-registered.** The lock-in is the design, not the grader, and old vs new compare cleanly within
  column B. exp3 newly solves 48 more than the old bandit (114 vs 66), and the cap 55 more. Both gaps are above
  the "likely real" bar, though each is one seed against one seed.
- Exploratory: 25 of its 66 came in the last 25 steps, when it switched to op 14.

### 8.5 The report's self-reward paragraph (main.tex l. 409-411)

**What the report claims.** The report says the bandit "rewards itself": the level it trains improves because it is trained, so its
learning-progress reward keeps paying for the greedy choice and it stays on op 12-14. Stage 1 bears on this as follows.

- **The observation survives.** The old bandit locks on op 13-14 under the fixed grader too (8.4).
- **The causal explanation does not survive as the reason for the lock-in.**
  - exp3 keeps a learning-progress reward. It uses the absolute 5-step slope where the old bandit used the
    25-step rise, so the two rewards are not identical.
  - What exp3 changes is the mechanics: per-step updates and a softmax policy with a 1% floor.
  - With those, it does not stay on op 12-14. It puts 45% of its prompts at op 15+ and newly solves 114.
  - If the self-reward pull were strong enough to cause the lock-in, it should have held exp3 too (the
    "locks like the old bandit" row). It did not.
- **A self-reward effect exists but is small.** This is exploratory, not pre-registered. Within each step, levels that got more prompts in the 5-step
  window had larger slopes over steps 10-49 (mean Spearman +0.52 across levels). Over steps 50-99, when the late
  fall-back happened, the correlation is gone (-0.11, and -0.18 over 80-99).
- **The late fall-back looks like noise rather than self-reward.** By then every level's slope is near zero
  (median |slope| 0.007 per step over steps 80-99). The 20/80-percentile rescaling stretches those tiny
  differences to full ±1 rewards, so the weights follow noise: the mechanism section 5.2 names under (ii) for
  the cap arm.
  - The cap arm's correlation is not comparable, because the cap zeroes the reward of the low-allocation easy
    levels by construction.
- **For the report.** Section 1's account ("mostly mechanical", with "self-reward was real but small") is what Stage 1 supports.
  The heading "The bandit rewards itself" and the "so ... it stays on op 12-14" clause overstate the self-reward
  part. Rewording is Acar's decision. The supporting facts are the three rows above, with the caveat that each arm
  is one seed.

### 8.6 What Stage 1 leaves open (one seed per arm; section 5.6)

- **The cap's smaller reliability cost.** Is it real? The seeds test that (section 10). Why it happens is open:
  section 11 rules out the explanation that its late practice on op 11-14 keeps it, and 11.4-11.5 give what is
  left and how it will be tested.
- **exp3's oscillation.** Does it recur in other seeds, and at the same steps?
- **exp3 vs the range control.** exp3 lands on the range control's numbers (114 vs 113 newly solved, -0.4 vs
  -0.9 medium) with a similar spread over op 11-18. Exploratory: no row predicted it.
- **Whether any arm differs from the τ group.** It would need seeds of the arm and of τ=0.1 under the fixed grader;
  every difference above is within 8.

### 8.7 Reach against reliability, with the bandit arms (added 2026-12-28, after 8.1-8.6)

**Figure and script.**
- `eval/report_s02_reach_vs_reliability_bandits.py` redraws the report's Figure 4 with the three bandit arms
  added.
- Outputs:
  - `results/deck/s02_reach_vs_reliability_bandits_column.{png,pdf}`, the report size;
  - `results/deck/s02_reach_vs_reliability_bandits_slide.{png,pdf}`, the same figure ×2.94 with no title or
    footer;
  - the points in `results/deck/s02_points_bandits.csv`.
- It recomputes every point from the per-problem tables and first checks the seven original arms against the
  report's `s02_points.csv`. All seven match exactly.

**Medium pass@1, exact** (800 problems x 128 answers, fixed grader):

| arm | medium pass@1 | correct answers | vs band |
|---|---|---|---|
| fixed band | 74.0098% | 75,786 / 102,400 | 0 |
| bandit-exp3 | 73.6279% | 75,395 | -0.38 |
| range control | 73.0791% | 74,833 | -0.93 |
| **bandit-exp3-cap** | **71.1807%** | 72,889 | **-2.83** |
| τ=0.1 | 65.6719% | 67,248 | -8.34 |
| **window** | **65.1191%** | 66,682 | **-8.89** |

**Does the cap arm dominate τ=0.1 and the window?** Paired, problem by problem, seed 0. The answer is no:
it ties them on reach and beats them on reliability.

| cap vs | hard newly solved: both / only cap / only other | McNemar p | medium pass@1 difference (95% bootstrap over problems) | medium problems cap better / worse | by level, op 11 / 12 / 13 / 14 |
|---|---|---|---|---|---|
| τ=0.1 | 112 / 9 / 3 | 0.15 | +5.51 points (+4.48 to +6.56) | 415 / 131 | +4.1 / +4.2 / +6.3 / +7.4 |
| window | 114 / 7 / 6 | 1.00 | +6.06 points (+4.98 to +7.19) | 432 / 128 | +4.5 / +4.6 / +6.8 / +8.3 |
| range control | 112 / 9 / 1 | 0.02 | -1.90 points (-2.70 to -1.15) | 208 / 291 | |
| bandit-exp3 | 111 / 10 / 3 | 0.09 | -2.45 points (-3.37 to -1.58) | 187 / 320 | |

- **Reach: a tie.** The cap arm solves 6 more than τ=0.1 and 1 more than the window, within the noise rule.
  Most of the problems are common to both arms.
- **Reliability: better.** The cap is 5.5 and 6.1 points better, and better at every medium level, most at
  op 13-14.
- **What the bootstrap covers.** It covers problems and sampling within one seed, not seed-to-seed variation.
  In column A, the widest 3-seed spread of medium pass@1 was 0.69 points (τ=0.1; 0.28 for the op 11-17 control).
  So the gap is 8x that yardstick, but it is borrowed from column A.
- **Where the claim stands.** "Matches the deepest climbers' reach at about a third of their reliability cost"
  (2.83 / 8.34 = 0.34; 2.83 / 8.89 = 0.32) is what one seed shows. It is not established.

## 9. main.tex changes the final report needs (recorded 2026-12-28; main.tex untouched until Acar says)

Line numbers refer to `report/main.tex` as submitted (scorer/fixed-canonical, 3e925ff). Each item gives the
current text, what is wrong with it, and the evidence. Drafts are candidates only; Acar decides the wording.

1. **Probe-cost sentence, l. 199-200** ("Changes since the proposal").
   - **Current text:** "The threshold rule reads $\hat p$ from the rewards of the batch it just trained instead of
     from periodic probes, so it spends no extra rollouts; only the bandit probes."
   - **What is wrong:** It implies the bandit loses budget to probes. In fact the probes were 304 of 102,400
     prompts (0.30%), ordinary members of the training batch, and were trained on.
   - **Evidence:** §1, from `results/bandit_q.csv`, `bandit_phases.csv` and `sampler_levels.csv`.
   - **Draft:** "... instead of from periodic probes. (The bandit's probes are ordinary members of its batch,
     0.3% of its prompts.)"
2. **Self-reward heading and clause, l. 409-411** (§ other findings).
   - **Current text:** heading "The bandit rewards itself (column A)." and the clause "The level it trains
     improves *because* it is trained, so its learning-progress reward pays for the greedy choice and it stays on
     op 12--14 (op 15+ gets 3.2\% of prompts)".
   - **What is wrong:** The observation stands, but the cause is overstated. The evidence supports §1's
     "mostly mechanical, self-reward real but small".
   - **Evidence, Stage 1 (seed 0, fixed grader; §8):**
     * The old bandit locks under the fixed grader too: its top level is in op 11-14 at 99% of steps 25-99, and
       op 15+ gets 3.3%. So the observation survives.
     * bandit-exp3 keeps a learning-progress reward (the absolute 5-step slope) but updates every step with a
       softmax and a 1% floor. It does not lock: 45% of prompts at op 15+ over steps 50-99, and 114 newly solved
       against the old bandit's 66.
     * The rank-correlation numbers, exploratory and not pre-registered: for exp3, the mean per-step Spearman
       between a level's prompts in the 5-step window and its slope reward is **+0.52 over steps 10-49**,
       **-0.11 over steps 50-99** and **-0.18 over steps 80-99**. Median |slope| is 0.007 per step over steps
       80-99.
     * So self-reward is visible early and absent late, and it did not hold the bandit on op 12-14.
   - **Evidence, column A (§1):**
     * 3 value updates in 100 steps.
     * argmax gives 900-957 of 1,024 prompts to the greedy level.
     * The Q gaps are about 0.01, against probe noise of ±0.06-0.09.
     * Over steps 25-50 (seed 0), spill-over lifted op 15 more than training lifted op 13: +0.31 from 0.00,
       against +0.14 from 0.28 to 0.42.
   - **Draft heading:** "The old bandit locks in, for mechanical reasons (columns A and B)." The draft clause
     would name the three updates, argmax on gaps inside the noise, and the uniform first quarter. It would then
     say a per-step softmax bandit on the same kind of signal does not lock (one seed).
3. **Related lines the same facts touch** (flagged, not requested):
   - **l. 112-113**, "our results identify a failure mode specific to it under GRPO (§other)". The failure mode
     meant is self-reward. With Stage 1, the old bandit's failure is mechanical, and a learning-progress bandit
     with per-step updates reaches the τ group.
   - **l. 175**, "The bandit (the proposal's Method B; column A only)". It now has a column-B run. The two new
     arms need the methodology sentence in §6, and the bib entries listed there.
   - **l. 290**, the table row "bandit (column A only) ... not run". Column B now has a value for the old bandit,
     and the new arms would be added as rows:

     | arm | newly solved (B) | normal newly | op 18-20 | medium vs band |
     |---|---|---|---|---|
     | old bandit | 66 | 40 | 10 | -0.4 |
     | bandit-exp3 | 114 | 70 | 39 | -0.4 |
     | bandit-exp3-cap | 121 | 73 | 48 | -2.8 |

     All are one seed. The table's informative-share column is not yet computed for them.
   - **l. 429 and l. 431, plan items (3) and (6).**
     * (6), "the bandit in column B, without its self-reward loop", is done. The phrase "self-reward loop"
       presumes the explanation in item 2.
     * (3), "a climb that keeps training earlier levels, to keep reliability without losing reach". The cap arm
       is a climb that keeps reliability (one seed, 8.7), and it does keep training earlier levels: 12.6 prompts
       per level per step on op 11-14 over steps 50-99. But §11 finds no support for the second causing the
       first, so the report should not present the cap as the answer to (3) on those grounds.
   - **l. 432**, "about 300 GPU-hours so far". sacct gives 330.6 GPU-h for this project's jobs to 2026-12-28:
     299.7 before Stage 1 and 30.9 for Stage 1, including the 48 lost to the November Ray hang.
4. **Found with the prompt-share measurement (§11, 2026-12-28)**, flagged:
   - **THE BIG ONE. l. 63-64 (abstract), l. 332 (subsection title) and l. 361: "Climbing deeper costs
     reliability".** The full treatment is in §11.4: the corrected sentence, whether Acar's reading holds as
     written (it does not: two facts and a causal step), the weaker versions for each place, and what would confirm
     the mechanism. In short:
     * the cap (one seed) newly solves as many op 18-20 problems as τ=0.1 (48 vs. 44) at τ=0.3's cost (2.8 vs.
       2.6), with 51% of its second half at op 18-20 against τ=0.1's 100%;
     * it *trained* one to two levels below τ=0.1 in the second half (mostly op 17-18 against op 19), so "reached
       as deep" holds for outcomes, not for the level trained.
   - **l. 382-384**, "past it, τ=0.1 adds 6 more for $-5.8$". The cap adds 12 over τ=0.3 for -0.3 (one seed).
   - **l. 364-365**, the range control "keeps op 11--14 in every batch". This is right as a description, since
     44% of every batch is there. It does not carry over to the cap, whose share is 5% (§11).
   - **l. 366-367**, "left op 11--14 early rather than forgetting it". This is correct, and it now carries
     weight: it is the measurement that rules out the retention story for the cap. Keep it.
   - **l. 59-61 (abstract, bold).** "An adaptive sampler finds the right range ... Once you know the range,
     sampling it uniformly ... keeps reliability, but the climb gets there much sooner."
     * The sentence is not wrong. But it sets up a trade (the climb is fast and costly, uniform is slow and
       reliable), and the cap sits in between: 61 newly solved at step 25 (control 47, τ=0.1 73) at a cost of
       -2.8 (control -0.9, τ=0.1 -8.3).
     * If the seeds hold, the abstract should not imply that every climb pays τ=0.1's price.
   - **l. 121-122 (related work) and l. 328-330 (§depth).** "How much training lands on hard levels" predicts new
     ability: "over the seven column-B arms the rank correlation of reach with steps at op $\ge15$ is $+0.93$
     ($p=0.003$), with the highest level touched only $+0.71$".
     * Both reproduce from the logs, using prompt share at op 15+ (+0.93, p 0.003; +0.71, p 0.07).
     * With the three bandits added (ten arms) they are **+0.84 (p 0.002)** and **+0.50 (p 0.14)**.
     * exp3 is the outlier: 114 newly solved with only 37.6% of its prompts at op 15+.
     * "Steps at op $\ge15$" must become prompt share for mixed batches. "Highest level touched" means nothing
       for the new arms: their floor touches op 20 at every step from step 0.
   - **l. 323**, "the highest level trained is 14 ..., then 15, 16, 19 and 20". There is no single highest level for
     a floor-based sampler (see the previous item). Use the end level (§5.1) or the op 15+ share.
   - **l. 266-269, Figure 2 caption** ("Hollow markers: the arm trained on that level; filled: it never did"). If the
     bandits join Figure 2, every level from 11 to 20 is "trained" by their floor, and the hollow/filled distinction
     carries no information for them.
   - **l. 305-307, Figure 3 caption** ("every adaptive arm leaves it, and lower $\tau$ climbs higher"). If the
     bandit panels (`docs/figures/staircase_bandits_stage1.png`) join, the old bandit does not leave op 11-14: it
     locks on op 13-14, with op 15+ at 3.3%.
   - **l. 343-354, Table 2.** If the cap is added as a column, its training is the prompt-share equivalent of
     20 / 50 / 30 steps on op 11-14 / 15-17 / 18-20, against τ=0.1's 12 / 31 / 57. It is the column that breaks
     the table's title (§11.4). Its medium-normal and hard-normal rows are not yet computed.
   - **l. 374-378, Figure 4 caption**, if the figure is swapped for `s02_reach_vs_reliability_bandits_column.png`.
     * "Every sampler that climbs past the band ... loses some reliability" stays true: exp3 is at -0.4.
     * The caption should then name the cap: as far as τ=0.1 for -2.8.
   - **l. 404-407, "More informative gradient did not mean more learning".** The bandits' informative shares can
     be computed from their logs without GPU: cap 31.5%, exp3 33.6%, old bandit 29.3% of groups over the run.
     Check that the definition matches the threshold arms' (τ=0.5 42.3%, window 22.9%) before using them.
     They fit the paragraph: the cap's 31.5% sits below τ=0.5's 42.3%, yet it newly solves 121.
   - **l. 413-416, Corrections.** "the top three arms are too close to order" becomes the top four (the cap at 121),
     or five with exp3 at 114.
   - **l. 228-231, Seeds and statistics.** "Column B: the seven arms of Table 1, one seed each". After §10, two arms
     have three seeds, and column B gets its own seed spread for τ=0.1 and the cap. That spread replaces or
     supplements column A's 94/94/97 as the noise yardstick for those two arms.
   - **l. 293-296, Table 1 caption** ("Column B is one seed"). This changes with the seeds; the τ=0.1 row becomes a
     three-seed mean.
   - **l. 421-424, Limitations.** "Column B has one seed per arm" is no longer true for two arms. "Depth and sampler
     identity are confounded" needs a companion: depth and second-half allocation are confounded too (§11.4).
   - **l. 426-431, the plan list**, item by item for the final report's "what we did":
     * (1) three seeds per arm: done for two arms only, at about 10.5 GPU-h per run, not 9;
     * (2) τ=0.15/0.2: not done;
     * (3) a climb that keeps training earlier levels: see §9 item 3, and keep the floor explanation out;
     * (4) 200-step runs: not done;
     * (5) range-finding: not done;
     * (6) the bandit in column B: done;
     * (7) the grader fix: its status is not tracked in this doc.
   - **docs/progress_report.md l. 648** (the archived Dec 12 report): plan item 3 "A climb that keeps training
     earlier levels" is a plan, not a finding, so it is left as archived.
5. **Already recorded in §6**, to apply in the same pass:
   - the 900-957 correction;
   - "the standard Hedge rate", not "optimal";
   - untuned rates;
   - the methodology sentence;
   - the missing bib entries (Freund & Schapire 1997, Herbster & Warmuth 1998, Auer et al. 2002, Florensa et al.
     2018).

## 10. Seeds: pre-registered decision rule (written 2026-12-28, committed before any seed job started)

Approved by Acar 2026-12-28. Two more seeds each of bandit-exp3-cap and τ=0.1, both with the fixed grader: four
runs, about 42 GPU-h. No window or control seeds. This section is fixed before any of the four jobs exists, as
section 5 was for Stage 1, and is not edited once the runs start; the reading goes in a later section.

| run id | config |
|---|---|
| `bandit_exp3_cap_fixedreward_s1`, `_s2` | `rl_bandit_exp3_cap_fixedreward.yaml` |
| `threshold_tau1_fixedreward_s1`, `_s2` | `rl_threshold_tau1_fixedreward.yaml` |

**What already exists and counts.** Seed 0 of each arm is one of the three seeds; neither is re-run.
- Cap seed 0: Stage 1, commit 93881db (2026-12-27).
- τ=0.1 seed 0: commit d7ab4b5 (2026-11-28). From d7ab4b5 to now, τ=0.1's training path changed only in
  `slurm/rl_run.sbatch`'s Ray start (stagger and retry, 93881db).
  - `samplers/core.py` only gained the `Exp3Bandit` class.
  - The three changes in `samplers/verl_adapter.py` run only for `bandit_exp3`.
  - The reward and `configs/rl_base.yaml` are unchanged.
  - The env was rebuilt after the scratch reset to the same lock, which the gate checks.
- The seed sets `data.seed`, which seeds the sampler's RNG and the data order, as for every earlier seed.

**What runs.**
- 100 training steps per run.
- At step 100: pass@128 on the easy, medium and hard test sets, T = 0.7, scored with the fixed grader, as for
  every arm.
- The step-25/50/75 checkpoints are merged and kept in home, but not evaluated.

**The claim under test:** "the capped bandit matches τ=0.1's reach at a fraction of its reliability cost".

### 10.1 Measures, fixed now (per seed)

They are computed as in `eval/report_s02_reach_vs_reliability_bandits.py`, from the per-problem tables.
- **Reach, R**: hard-set problems newly solved (base 0/128, run > 0/128; 204 problems), as in section 5.1.
- **Medium pass@1, M**: the mean over the 800 medium problems of correct / 128.
- **Reliability cost, C** = 74.0098 − M, in points. 74.0098% is the fixed band's medium pass@1 (column B,
  seed 0).
  - The band is the zero point and is not re-run: in column A its two seeds differed by 0.04 points.
- **Seed 0 values:**

  | arm | R | M | C |
  |---|---|---|---|
  | cap | 121 | 71.1807% | 2.83 |
  | τ=0.1 | 115 | 65.6719% | 8.34 |

### 10.2 Rule 1, reach

d = mean R(cap) − mean R(τ=0.1), over three seeds each. The bands are the noise rule of section 5.

- **|d| <= 8:** "matches τ=0.1's reach".
- **d < −8:** the reach half fails. We say the cap reaches less far, by d (9-15 suggestive, > 15 likely real).
- **d > 8:** we say the cap reaches further, worded by the same bands, and "at least matches" replaces "matches".

Each arm's three values are reported with the mean.

### 10.3 Rule 2, reliability

The rule holds if **each of the three cap seeds has a higher M than each of the three τ=0.1 seeds** (9 of 9
pairs).
- If the arms do not differ, the chance of this is 1/C(6,3) = 1/20 = 0.05, one-sided. That is the strongest
  result a 3-vs-3 comparison can give.

**If it holds:** we say "a smaller reliability cost" and report the ratio of mean costs, r = mean C(cap) / mean
C(τ=0.1).
- r is quoted to one decimal.
- The words "about a third" are used only if 0.29 <= r < 0.42, i.e. r is nearer 1/3 than 1/4 or 1/2.

**If it fails (Acar, 2026-12-28):** we do not drop the claim quietly. We report the range of M and of C for both
arms over the three seeds, and call the reliability advantage suggestive.

**If the means reverse** (mean C(cap) >= mean C(τ=0.1)): we still report both ranges, but say the seeds show no
reliability advantage, since "suggestive" would overstate it. *(Added by Claude; kept by Acar
2026-12-28, before any seed result.)*

### 10.4 What we say, by outcome

| reach (10.2) | reliability (10.3) | statement |
|---|---|---|
| matches | holds | "Over three seeds the capped bandit matches τ=0.1's reach (R a vs b) at r of its reliability cost (C c vs d points)." |
| matches | fails, cap mean better | "It matches τ=0.1's reach; its smaller reliability cost is suggestive (medium pass@1 cap x-y%, τ=0.1 u-v%, three seeds)." |
| matches | means reverse | "It matches τ=0.1's reach; the seeds show no reliability advantage." |
| cap lower | any | "The capped bandit trades reach for reliability": d and both costs. It is not one of the deepest climbers. |
| cap higher | any | As in the first three rows, with "at least matches" and d worded by the noise rule. |

### 10.5 Scope and conduct, fixed now

**Scope.**
- The comparison is with τ=0.1 only.
- The window (120, one seed) stays a one-seed reference, and the headline names τ=0.1, not "the deepest
  climbers". 121 vs 120 is a tie by the noise rule either way.
- The control and the band are not part of the claim. The cap-vs-control comparison (8 more solved, 1.9 points
  lower medium pass@1) stays a one-seed description.

**Conduct.**
- No seed is dropped or replaced. A run that completes 100 steps counts, whatever it does.
- If a training job fails for a technical reason (Ray start, crash, node), the run is redone with the same seed and
  config. The failure is recorded, and GPU time beyond the approved 42 GPU-h needs Acar's OK.
- Each new seed's behaviour is classified with section 5.1's rule (op 15+ share, end level, class) and reported.
  A cap seed that does not climb still counts in both rules.

**Descriptive only, not part of either rule:**
- op 18-20 newly solved, normal newly, easy pass@1, medium pass@1 by level;
- each seed's prompt share by level, from its sampler log;
- the problem-level overlap of the cap and τ=0.1 seeds.

## 11. Why does the cap arm keep its reliability? Prompt budget by level (2026-12-28, logs only, no GPU)

**The explanation tested** (Acar's, 2026-12-28). **Not supported (11.3); it is kept here only as the hypothesis
that was tested, and stated nowhere else as a finding.**
- the cap arm spreads each batch and never drops a level below its 1% floor;
- so it keeps practising op 11-14 while it trains at the top;
- τ=0.1, by contrast, puts the whole batch on one level and never returns.

This is exploratory: seed 0 of every arm, measured after seeing the results.
- Script: `eval/mechanism_prompt_share.py`. Tables: `results/mechanism/`.
- Prompts per level per step, by source:
  - bandits: the sampler logs, exact;
  - τ arms: one level per step, from `staircase_B_levels.csv`, which equals the logs' stall-law tables;
  - window: its centre per step, with the fixed 25/50/25 weights, so expected counts;
  - band, control and uniform: by construction.

### 11.1 Budget shares (100 steps x 1,024 prompts)

| arm | op 11-14, run | op 11-14, steps 50-99 | last step with op 11-14 | op 18-20, run | op 18-20, steps 50-99 | medium vs band |
|---|---|---|---|---|---|---|
| **cap** | 20.0% | 4.9% (50.6 prompts/step, 12.6 per level) | 99 | 30.2% | 50.6% | -2.83 |
| **τ=0.1** | 12.0% | 0 | 11 | 57.0% | 100% | -8.34 |
| **window** | 13.5% | 0 | 17 | 68.8% | 100% | -8.89 |
| τ=0.3 | 15.0% | 0 | 14 | 0 | 0 | -2.57 |
| range control | 44.4% | 44.4% | 99 | 22.2% | 22.2% | -0.93 |
| bandit-exp3 | 62.4% | 55.2% | 99 | 11.2% | 14.3% | -0.38 |
| fixed band | 100% | 100% | 99 | 0 | 0 | 0 |

The cap's second-half batch: 4.9% at op 11-14, 6.8% at op 15-16, 37.6% at op 17 and 50.6% at op 18-20.

### 11.2 By medium level

| level | cap prompts, steps 0-24 / 25-49 / 50-99 (total) | τ=0.1 prompts (all before step 12) | cap vs band | τ=0.1 vs band | τ=0.3 vs band | cap minus τ=0.1 |
|---|---|---|---|---|---|---|
| op 11 | 1,075 / 304 / 626 (2,005) | 2,048 | -3.48 | -7.59 | -4.34 | +4.10 |
| op 12 | 1,072 / 302 / 625 (1,999) | 2,048 | -3.75 | -7.96 | -4.04 | +4.21 |
| op 13 | 3,058 / 311 / 634 (4,003) | 3,072 | -3.93 | -10.21 | -2.69 | +6.28 |
| op 14 | 11,450 / 410 / 644 (12,504) | 5,120 | -0.15 | -7.59 | +0.79 | +7.44 |

### 11.3 Reading

**The description holds.**
- The cap arm keeps practising op 11-14 to the end, at 12.6 prompts per level per step.
- Its own training success on those levels kept rising while it trained at the top. Per 10-step pool, from
  steps 0-9 to steps 90-99:
  - op 13: 0.27 to 0.66;
  - op 14: 0.02 to 0.58;
  - op 12: 0.56 to 0.76;
  - op 11: about 0.8 throughout.
- τ=0.1 and the window stop at steps 11 and 17 and never return.

**The mechanism does not hold.** Three measurements contradict it:
1. **τ=0.1 did not lose medium reliability after it left op 11-14.** Its medium pass@1 was 55.7, 59.4, 62.5
   and 65.7% at steps 25, 50, 75 and 100: op 11 flat at 81-84, op 12-14 rising.
   - main.tex l. 366-367 already says this: "left op 11--14 early rather than forgetting it".
   - Its cost is reliability it never built, not reliability it lost. So practice that *keeps* reliability has
     nothing to explain in τ=0.1.
2. **τ=0.3 also left op 11-14 for good**, at step 14, with 15% of its budget there (τ=0.1 12%, cap 20%).
   - Its medium cost is 2.57 points, the same as the cap's 2.83 within column A's seed spread (0.69).
   - Its profile by level is the same shape, small only at op 14: -4.3 / -4.0 / -2.7 / +0.8, against the cap's
     -3.5 / -3.75 / -3.9 / -0.15.
   - So a cap-sized cost needs no late practice.
3. **The floor cannot make the advantage uneven by level.** It gives every medium level the same ~630 prompts
   over steps 50-99.
   - The advantage over τ=0.1 is largest at op 14 and op 13. That is where the cap spent most of its medium-level
     prompts: 11,450 at op 14 and 3,058 at op 13 in steps 0-24, while they were its edge. By then it had already
     zeroed op 11-12's reward.
   - So the level pattern does match where it spent its prompts, but those prompts are its early climb, not the
     floor.

**What separates the two high-cost arms.**
- τ=0.1 and the window put the whole batch on op 18-20 for the entire second half (the window on op 19-20).
- The two low-cost climbers did not: τ=0.3 trained at op 16, and the cap put half its prompts at op 18-20.
- Across the 10 arms, the medium cost correlates with the op 18-20 share at Spearman +0.71 (p 0.02).
- It correlates with the op 11-14 share at -0.87 (p 0.001). But that share does not separate the four climbers:
  all have 12-20% at op 11-14, and their costs run from 2.6 to 8.9.
- Exploratory: one seed per arm, 10 arms, and several predictors tried after seeing the data.

**What the data do support** is in 11.4: a corrected sentence for the report, how far it can go, and what would
confirm it. The cap's medium curve (11.5, approved 2026-12-28) tests when its advantage over τ=0.1 opened.

### 11.4 The depth claim: "Climbing deeper costs reliability" (main.tex l. 63-64 abstract, l. 332, l. 361)

**Exploratory throughout:** one seed per arm, ten arms, several predictors tried after seeing the results.

**Acar's reading (2026-12-28), as given:** "What costs reliability is spending the whole second half exclusively
at the top, not the depth reached: the cap reaches op 18, the same as τ=0.1, at 51% of its second-half prompts
there instead of 100%, and pays τ=0.3's cost rather than τ=0.1's."

**Is it supportable as written? No, for three reasons.**
1. **Two facts need correcting.**
   - τ=0.1 did not stop at op 18. It trained op 18 at steps 43-52 and op 19 from step 53 to the end.
   - The cap's top level over steps 50-99 was op 17 at 24 steps, op 18 at 18, op 16 at 4 and op 19-20 at 4. Its
     end level is 18. So by the level trained, the cap sat one to two levels *below* τ=0.1 in the second half.
   - The 51% is the cap's share at op 18-20 together (op 18 25.4%, op 19 13.5%, op 20 11.8%), not at op 18.
   - By outcome, though, the cap reached as deep: it newly solved 48 op 18-20 problems, against τ=0.1's 44 and the
     window's 46.
2. **It is causal, and the evidence is two arms.** τ=0.1 and the window are the only arms that spent the whole
   second half at op 18-20, and the only arms with a cost above 4.2 points. That is an association over ten
   single-seed arms, found after trying the op 11-14 share (whole run, steps 50-99, steps 75-99) and the op 15-16,
   op 17 and op 18-20 shares.
3. **These data cannot separate it from its rivals.**
   - *Exclusivity or difficulty.* The two high-cost arms also trained at the lowest success rates. τ=0.1's plateau
     at op 19 was p = 0.105. The cap's second half was mostly op 17-18 at p = 0.28 / 0.24, with op 19-20 at 0.10.
     "The whole batch at the top" and "the batch at p ~0.1" pick out the same two arms.
   - *Exclusivity or dose.* The second-half shares at op 18-20 are 0 (τ=0.3, τ=0.5, band), 22% or less (the other
     arms), 51% (cap) and 100% (τ=0.1, window). Nothing lies between 51% and 100%, so a threshold
     ("exclusively") cannot be told apart from a smooth dose.
   - *Not lost, only less built.* The cost is reliability not built relative to the band. τ=0.1 *gained* 6.3
     points of medium pass@1 during its second half at op 18-19 (59.4 to 65.7). Its time at the top slowed the
     building; as measured, it destroyed nothing.
   - *A second source of cost exists.* Uniform op 2-20 costs 4.2 points without ever concentrating at the top
     (47% of its budget went to op 2-10).
   - *Shared ancestry.* The window was designed from τ=0.1's run, so the two high-cost arms are not independent.

**Corrected claim** (supportable as a description, one seed):

> Reaching the deepest levels did not require τ=0.1's reliability cost. The capped bandit newly solved as many
> op 18–20 problems as τ=0.1 (48 vs. 44) at τ=0.3's medium cost (−2.8 vs. −2.6 points, against τ=0.1's −8.3).
> It spread its second half over op 17–20, with 51% of prompts at op 18–20, where τ=0.1 and the window put their
> whole batch there.

**Weaker versions, for the places that now say "Climbing deeper costs reliability":**
- **Abstract, if section 10's rules hold** (three seeds; an existence claim with no mechanism): "Climbing as deep
  as τ=0.1 need not cost its reliability: a bandit that spreads its batch reaches as far at about a third of the
  cost." ("About a third" only if 10.3's ratio rule allows it.)
- **Abstract, if the rules fail or only one seed counts:** "Climbing deeper cost τ=0.1 reliability; one bandit
  run reached as far at a third of the cost."
- **The mechanism goes in the body only, never the abstract:** "The two arms with large costs are the two that
  spent their whole second half at op 18–20 (one seed per arm; exploratory)."
- **The τ=0.3 vs. τ=0.1 comparison itself (l. 358-367) stands:** within the threshold family, the lower trigger
  climbed deeper and cost more. The section title at l. 332 keeps its scope by naming the pair, e.g. "τ=0.3 vs.
  τ=0.1: the deeper threshold run costs reliability".

**What would confirm the mechanism.** The seeds (section 10) test whether the cap's reliability gap over τ=0.1
is real, not why it exists.
- **The approved medium curve (11.5)** tests *when* the gap opens.
  - A gap already in place at step 25, before either arm's second half, counts against the second-half reading.
  - A gap that opens after step 50 fits it, but still does not show cause.
- **A direct test** holds the climb fixed and varies only the second half. Replay τ=0.1's exact level schedule for
  steps 0-49 from its log, then give steps 50-99 one of three batches:
  - (a) the cap's second-half mix: 5% op 11-14, 7% op 15-16, 38% op 17, 51% op 18-20. If the medium cost falls
    toward 2.8, the second-half allocation is causal.
  - (b) the whole batch at op 17: exclusive, but at the cap's depth and p ~0.28. A low cost here would point to
    difficulty, not exclusivity.
  - (c) the cap's mix shifted up to op 19-20: spread, but at τ=0.1's depth. This is the converse of (b).
- **Scale.** Each variant is compared against τ=0.1's three seeds (after section 10). One seed per variant,
  about 10.5 GPU-h each, gives a first read if the effect is near the 5.5-point gap, which is 8 times column A's
  0.69-point seed spread. Three seeds would be needed to state it.
- **Code.** It needs a schedule-replay sampler, new code that would be mock-tested first.
- **Status.** Not proposed now; listed so the report can name what would settle the question.

### 11.5 The cap's medium curve: reading fixed before the eval (approved 2026-12-28, about 1.1 GPU-h)

**What runs.**
- The cap's kept step-25/50/75 models (seed 0) on the medium set: pass@128, T = 0.7, fixed grader. This is the
  same protocol as τ=0.1 B's checkpoint evals (2026-11-28) and every step-100 eval.
- The three evals run one after another, behind the seed runs: `slurm/cap_medium_ckpt.sh`, export
  `slurm/cap_medium_export.sh`.
- Outputs:
  - per-problem tables, `results/stage1/bandit_exp3_cap_fixedreward_s0/bandit_exp3_cap_fixedreward_s0_step{25,50,75}_medium.csv`;
  - the curve, `results/mechanism/cap_vs_tau1_medium_curve.csv` (`eval/cap_medium_curve.py`, which also applies
    the rule below).

**Measure.** g(s) = the cap's medium pass@1 minus τ=0.1's at step s, over the 800 problems.
- τ=0.1's values are 55.69 / 59.40 / 62.51 / 65.67 at steps 25 / 50 / 75 / 100, and g(100) = +5.51.
- Each g(s) gets a 95% bootstrap interval, paired over problems within the seed.

**Reading, fixed now:**
- **Built early: g(25) >= 3.7**, two thirds of g(100). By step 25 the cap had spent 11,450 prompts on op 14, and
  τ=0.1 had finished all its op 11-14 training (at step 11). The gap would then come from the first quarter,
  before either arm's second half. The second-half reading of 11.4 is then not needed to explain the gap: it may
  slow τ=0.1's building, but it did not create the gap.
- **Built in the second half: g(50) <= 1.8**, one third of g(100). The gap would have opened while τ=0.1 had its
  whole batch at op 18-19 and the cap about half of its own. The timing fits 11.4's reading but does not show
  cause.
- **Gradual: neither** (g(25) < 3.7 and g(50) > 1.8). The gap grows over the run, and neither account explains it
  alone.
- **Non-monotone: both conditions hold.** This is reported as is, with no branch.
- **Also reported:** the cap's own curve (rising, flat or falling) and g by level, op 11-14, at each step.
- One seed of each arm; the interval covers problems, not seeds.
