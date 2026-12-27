# Bandit v2: corrected account of the old bandit, design of the new arms (2026-12-13)

Branch `sampler/bandit-v2`. Status: design approved by Acar 2026-12-13; mock first; **no GPU run until Acar
approves after the mock.** The old bandit (`method: bandit`, `configs/rl_bandit.yaml`) stays unchanged as its
own arm.

## 1. What actually happened to the old bandit (correction for the final report)

The submitted progress report (§5.7 and "Changes since the proposal") says the bandit spends rollouts on probes
that the threshold sampler no longer needs. **That overstates the probe cost.** From the three paper-grader run
logs (`outputs/runs/bandit_s{0,1,2}/sampler_log.jsonl`):

* **Probes cost 0.30% of the budget, and were trained on.** 4 probe steps (0, 25, 50, 75) x 4 prompts x 19 levels
  = 304 of 102,400 prompts. Probe prompts are ordinary members of the training batch
  (`samplers/verl_adapter.py`), so they are trained on like any other prompt.
* **Only 3 value updates in 100 steps.** Q changes only at probe steps; the first probe (step 0) only sets the
  baseline, so Q is updated at steps 25, 50 and 75. Steps 75-99 run on the step-75 decision.
* **The first quarter of the run is uniform over op 2-20.** All Q = 0 until step 25 and ties are broken at
  random for every prompt, so steps 0-24 sample uniformly; 47% of those prompts went to op 2-10 (base success
  >= 0.59), about 12% of the whole run's budget.
* **Argmax is winner-take-all.** From step 26 the greedy level gets ~90% of every batch (909-951 of 1,024 prompts).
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
