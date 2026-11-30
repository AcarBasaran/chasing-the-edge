# Chasing the Edge: Adaptive Difficulty for GRPO

> Working draft in Markdown. Sections follow the course's required structure (Abstract, Problem, Related work,
> Methodology, Experimental evaluation, Preliminary results, overview figure). Conversion to the LaTeX template and
> trimming to 4–6 pages come after the prose edits.

**COMP550 progress report** · Eren Acar Basaran, Turan Berke Yakarer · draft of 2026-11-28, due Dec 12

*Two columns (§3). Column B, the paper's setup with its grading bug fixed in both the training reward and the
evaluation, is the main result: one seed per arm. Column A, the paper's setup as published, is the reproduction:
1–3 seeds per arm, compared at seed 0 whenever it sits beside column B. Reliability costs are always measured
against the fixed band of the same column. Paired tests use the problem as the unit and are not corrected for
multiple comparisons. Source tables: docs/results_fixed_reward.md (column B), docs/results_seeds.md (column A).*

## Abstract

Zhang, Neubig and Yue (2025) show that reinforcement learning gives a small language model genuinely new
reasoning ability only when it trains at its *edge of competence*, and they fix that edge at one band of
difficulty (op 11–14) for the whole run. We replace the fixed band with samplers that choose the difficulty of
every batch as the model learns, keeping everything else identical. Reproducing the paper, we found that its
grader rejects almost every correct answer to equation-style problems, about half of every test set, in both the
training reward and the evaluation: it reads letters inside words as variables. We fixed it and ran every arm
both ways. **An adaptive sampler finds the right range of difficulty without being told. Once you know the
range, sampling it uniformly from step 0 does as well by the end of training and keeps reliability, but the climb
gets there much sooner.** With the fixed grader, a threshold
sampler with target success rate 0.1 climbs to op 19 and newly solves 115 of 204 hard problems the base model never
solved, against 59 for the paper's band. A control that samples the same levels (op 11–19) uniformly from step 0
newly solves 113: by the end the climb adds only 4% of the gain (+2 problems, p = 0.80; 18% with the paper's
grader). It gets there much sooner: at step 25 the climbing sampler has newly solved 73 against the control's 47
(p < 0.001), already more than the paper's band after all 100 steps; the gap is +10 at step 50 and gone by step 75.
Same levels and compute, only the order differs, and the order costs reliability: against the fixed band the
control loses 0.9 points of medium-set pass@1 and the climbing sampler 8.3. The control's range was chosen after
seeing the climbing run, so finding the range is the sampler's contribution. Every sampler that reaches op 16 or
beyond roughly doubles the band (109–120 newly solved); the three are close and one seed cannot order them. On
normal problems, which both graders score identically, the τ=0.1 sampler's lead over the fixed band is the same
with and without the bug (+36 and +35 problems), so the core result does not depend on it. Two conclusions we drew
with the paper's grader were artefacts. The sampler with the most informative gradient (τ=0.5) does learn new
problems (88, not 0). And levels do not top out near a success rate of 0.5 (op 11 reaches 0.86). An
improvement-rate bandit, run with the paper's grader only, fails because the level it trains rewards itself. One
seed per arm with the fixed grader.

**Contributions.**

1. **A grading bug in the paper's setup, and a two-column design around it.** The paper's parser reads letters
   inside English words as variables, so it rejects almost every correct answer to equation-style problems,
   about half of every test set, in the training reward and in the evaluation. We fixed it and ran every arm
   twice: as published (column A, the reproduction) and fixed (column B, the main result). Normal problems,
   which both graders score identically, compare the two directly.
2. **An adaptive sampler finds the right range; uniform over that range ends as well and keeps reliability, but
   the climb gets there much sooner.** With the fixed grader, uniform sampling over τ=0.1's levels (op 11–19) from
   step 0 newly solves 113 hard problems against τ=0.1's 115: at the end the climb adds 4% of τ=0.1's gain over the
   fixed band (18% with the paper's grader). At step 25 it is worth +26 (73 vs 47, p < 0.001), at step 50 +10, by
   step 75 nothing. The control loses 0.9 points of medium reliability against the fixed band; τ=0.1 loses 8.3.
3. **Every sampler that reaches op 16 roughly doubles the band.** τ=0.3, τ=0.1 and the window newly solve 109–120
   of 204 hard problems against the fixed band's 59; the three are close and one seed cannot order them. The τ=0.1
   sampler's lead on normal problems is the same with and without the bug (+36 and +35).
4. **Reach follows training time on hard levels, and saturates.** Across seven compute-matched arms, newly solved
   follows the steps spent on op ≥ 15 (rank correlation +0.93); the first ~30 steps buy most of the gain.
5. **Climbing deeper costs reliability.** τ=0.3 (stops at op 16) costs 2.6 points of
   medium reliability against the fixed band and τ=0.1 (op 19) 8.3; the range control, which trains up to op 19 in
   no order, costs 0.9.
6. **Learning curves, measured per level.** A level improves fastest at about 40% of where it levels off (column B;
   looser in column A), and at the same success rate harder levels learn far more slowly. Two claims we made with
   the paper's grader do not survive the fix: that levels top out near p = 0.5, and that the arm with the most
   informative gradient learns nothing.
7. **A stall law for threshold curricula, tested under both graders.** Its shape holds; the levels it stopped
   at under the paper's grader were artefacts.
8. **A structural failure mode of learning-progress curricula under GRPO** (column A): the trained level
   generates its own reward. An ablation with 2.5× faster probes rules out measurement lag as the main cause.
9. **A reusable pipeline**: samplers that plug into verl's curriculum hook without modifying it, a
   simulated-model harness, every job pinned to a commit, and 25 completed runs with every sampler decision
   logged.

## 1. Problem: background and question

Group Relative Policy Optimisation (GRPO) samples G completions per problem and computes each completion's
advantage relative to its group. If all G completions are right, or all are wrong, every advantage is zero
and the problem contributes no gradient. With per-problem success rate p, the expected fraction of
informative groups is 1 − pᴳ − (1 − p)ᴳ. With G = 6, this is under 6% at p = 0.01 and above 80% for
p between 0.3 and 0.7.

The paper trains a 100M-parameter model on synthetic arithmetic problems whose difficulty is the number of
operations (op 2–20), with a strict process-verified reward that requires every reasoning step and the final
answer to be correct. Its central finding is that RL produces genuinely new ability only on problems near the
model's edge, and it trains on a fixed band, op 11–14, chosen once.

The edge moves as the model learns: a band that is informative at step 0 becomes easy, and levels above it
become learnable. **Our question is whether a sampler that moves the training difficulty up as the model
learns creates more new ability than the fixed band, or only more reliability on what the model can already
do, and what that costs.** Reproducing the paper, we found that its grader hides about half of the model's
correct answers. Where the edge sits depends on the grader, so we answer the question under both.

**Why this is interesting.** Three reasons.

* **Compute.** In GRPO every all-right or all-wrong group is generated, scored and then contributes nothing.
  Where the difficulty sits decides how much of the rollout budget turns into gradient. At step 0 the paper's
  own band gives an informative group only 1.5% of the time at op 13 and 0.02% at op 14 (§7).
* **New ability versus reliability.** Whether RL teaches a model anything new or only sharpens what it can
  already do is an open question (Yue et al., 2025; Zhang et al., 2025). If new ability appears only at the
  edge, then *how the training distribution follows the edge* is a direct lever on the answer, and the
  paper's controlled setting lets us count new ability problem by problem.
* **The paper asks for it.** The authors recommend re-evaluating the pool of edge-of-competence tasks
  periodically, so that "previously out-of-distribution tasks will drift into the solvability gap, creating a
  natural, self-paced curriculum" (Zhang et al., 2025, §3). They do not test it. Our samplers are that
  curriculum.

## 2. Related work

**RL for reasoning and the question of new ability.** GRPO (Shao et al., 2024) replaces PPO's value function
with a group baseline and is the standard recipe for RL on reasoning models (DeepSeek-AI, 2025). Yue et al.
(2025) compare pass@k of base and RL-trained models and argue that RL mostly sharpens what the base model can
already do: at large k the base model catches up. Zhang et al. (2025) revisit the question in a fully
controlled synthetic setting (data from the GSM-Infinite generator; Zhou et al., 2025), and find that RL does
create new ability, but only when RL data sits at the model's edge of competence and pre-training has left
room for it. We use their model, data, reward and headline metric, and change only how the RL data is chosen
over time.

**Difficulty-aware data selection for RL on LLMs.** Several methods react to the zero-gradient problem. DAPO
(Yu et al., 2025) over-samples and discards groups whose rewards are all equal ("dynamic sampling"). Online
difficulty filtering keeps problems of intermediate measured accuracy for each batch (Bae et al., 2025), and
adaptive curricula move a target difficulty with the reward signal (Shi et al., 2025). These methods mostly aim
at gradient efficiency, i.e. at p near 0.5. We compare target success rates at equal compute, with measurement
rollouts charged to the budget. In this setting, the share of informative gradient an arm receives does not
predict how much new ability it gains; how far it climbs does (§6.3, §6.5).

**Curriculum learning and learning progress.** Training from easy to hard goes back to Bengio et al. (2009);
self-paced learning lets the learner pick examples by its current loss (Kumar et al., 2010). Automatic
curriculum learning treats the choice of task as a non-stationary bandit whose reward is *learning progress*,
the recent change in performance on a task (Graves et al., 2017; Matiisen et al., 2020; survey: Portelas et
al., 2020), usually with ε-greedy or softmax selection (Sutton and Barto, 2018). Our bandit arm is a direct
instance. We find a failure mode that is specific to using it as a GRPO data sampler: the task it trains on is
the task that improves, so the progress signal rewards its own choice (§6.10).

**Infrastructure and evaluation.** Training runs in verl (Sheng et al., 2025) with vLLM generation (Kwon et
al., 2023). pass@k uses the unbiased estimator of Chen et al. (2021).

## 3. Methodology

We keep the paper's model, data and GRPO settings. We change only which difficulty level each training batch
is drawn from, through verl's existing curriculum-sampler hook. Every run uses the same budget: 100 steps of
1,024 prompts × 6 rollouts on one GPU (8–10 GPU-hours). Probe rollouts used by the adaptive samplers to
measure success rates count against the budget.

| arm | rule | idea |
|---|---|---|
| fixed band | uniform over op 11–14 | the paper's method |
| uniform | uniform over op 2–20 | control: do harder problems help at all? |
| **range control** | uniform over the levels τ=0.1 visited, from step 0: op 11–17 in column A, op 11–19 in column B | control: the range without the climb (§6.8) |
| threshold τ=0.5 | one active level; move up when its success rate p stays above τ+δ for 2 steps, down when below τ−δ (δ = 0.1, lower bound clamped at τ/2) | stay where p ≈ 0.5, the most informative groups |
| threshold τ=0.3 | same, τ = 0.3: move up when p > 0.4 | intermediate |
| threshold τ=0.1 | same, τ = 0.1: move up when p > 0.2 | train where the model mostly fails |
| look-ahead window (Turan) | 25 / 50 / 25% of each batch on levels k−1, k, k+1; move k up as soon as level k+1 reaches p ≥ 0.05 | move up when the next level becomes learnable, not when the current one is mastered |
| bandit (column A only) | each level is an arm; reward = change in p between probes every m = 25 steps; ε-greedy (α = 0.3, ε = 0.1) | train where the model improves fastest |

**Two columns.** The paper's parser builds each answer's dependency graph by reading every letter after an
"=" as a variable. Equation-style ("forward-reverse") solutions end with an English sentence inside the last
step, so letters inside its words become fake dependencies. Which fake dependencies appear depends on which
letters the solution chose for its variables, so a fully correct solution fails whenever its letters differ
from the reference's. Correct solutions with consistently renamed variables still score 100% on normal
problems, but on equation problems they score 50% at op 8 and 2% at op 17. The same parser computes the
training reward and the evaluation. Our fix counts only standalone single letters as variables
(`eval/parser_fix.py`). We report two columns and never mix them:

* **Column A, the reproduction:** the paper's reward and the paper's grader.
* **Column B, the main result:** the fixed parser in both the training reward and the grader.

Each column is scored against its own grading of the base model. Two slices of the test sets are independent
of the grader and compare across columns directly: **normal problems**, where the two graders agree on every
answer (checked on 36 result files), and **final-answer accuracy**, which uses no parser.

A simulated model (success logistic in skill minus level, skill rising over time) was used to test every
sampler before any GPU time was spent. It caught an oscillation in the threshold rule: adjacent levels
straddle any band, so the sampler ping-ponged. We added a memory that never moves into a neighbour freshly
measured on the wrong side.

![Overview of the approach](../results/overview.png)

**Figure 1. Overview.** The GRPO training step (right, grey) is verl's, unchanged and identical in every arm.
The sampler (left, dashed) is the only component we replace. ① On probe steps the batch includes a few
problems from every level (bandit only). ② The rewards of each step give a success rate per level. ③ The
arm's rule turns those success rates into the level(s) of the next batch. ④ The batch is drawn from the pool
bucket of each chosen level. (`eval/plot_overview.py`; vector version `results/overview.pdf`.)

### 3.1 Formal statement

**Training loop.** Let $\mathcal{L} = \{2, \dots, 20\}$ be the difficulty levels (number of operations) and
$\mathcal{D} = \bigcup_{L \in \mathcal{L}} \mathcal{D}_L$ the training pool, bucketed by level. At each step
$t = 0, \dots, T-1$ ($T = 100$) the sampler outputs levels $\ell_{t,1}, \dots, \ell_{t,B}$ ($B = 1024$), and
problem $x_{t,j}$ is drawn from $\mathcal{D}_{\ell_{t,j}}$ without replacement (a bucket is reshuffled when it is
used up). The policy $\pi_\theta$ samples $G = 6$ answers $y_{j,1}, \dots, y_{j,G}$ per problem at temperature 1,
each scored by the strict process reward $r_{j,i} \in \{0, 1\}$ (the paper's parser in column A, the fixed parser
in column B). GRPO's advantage is

$$A_{j,i} = \frac{r_{j,i} - \operatorname{mean}_k r_{j,k}}{\operatorname{std}_k r_{j,k} + \epsilon},$$

so problem $j$ contributes gradient only if $0 < \sum_i r_{j,i} < G$. For a problem with success probability
$p$ this happens with probability $1 - p^G - (1-p)^G$. After the update, the sampler receives the per-level
success rate of the step,

$$\hat{p}_L(t) = \frac{1}{n_L(t)} \sum_{j:\, \ell_{t,j} = L} \sum_{i=1}^{G} r_{j,i}, \qquad n_L(t) = G \cdot |\{j : \ell_{t,j} = L\}|,$$

computed with the training reward, and chooses the next step's levels. The arms differ only in this map from
$\{\hat{p}_L(s)\}_{s \le t}$ to $\ell_{t+1,\cdot}$. Every arm generates exactly $T \cdot B \cdot G = 614{,}400$
answers; probe problems are part of the $B$, so measurement is paid for out of the same budget.

**Non-adaptive arms.** Fixed band: $\ell_{t,j} \sim \mathrm{Unif}\{11, \dots, 14\}$. Uniform:
$\mathrm{Unif}\{2, \dots, 20\}$. Range control: $\mathrm{Unif}\{11, \dots, 17\}$ (column A) or
$\mathrm{Unif}\{11, \dots, 19\}$ (column B). All i.i.d. over $j$ and $t$.

**Threshold($\tau$).** One active level $L_t$, with $\ell_{t,j} = L_t$ for all $j$ and $L_0 = 11$. With
$\delta = 0.1$ the band is

$$h = \min(\tau + \delta,\ 1), \qquad l = \max(\tau - \delta,\ \tau / 2),$$

i.e. $[0.05, 0.2]$, $[0.2, 0.4]$ and $[0.4, 0.6]$ for $\tau = 0.1, 0.3, 0.5$ (the clamp $\tau/2$ makes the lower
bound reachable at $\tau = 0.1$). A measurement $\hat{p}(t) = \hat{p}_{L_t}(t)$ is pooled over steps until it rests
on at least 64 answers; at $B \cdot G = 6{,}144$ answers per step, every step is one measurement. Streak
counters

$$u_t = (u_{t-1} + 1)\,\mathbb{1}[\hat{p}(t) > h], \qquad d_t = (d_{t-1} + 1)\,\mathbb{1}[\hat{p}(t) < l]$$

give the move rule, with patience $k = 2$:

$$L_{t+1} = \begin{cases} L_t + 1 & \text{if } u_t \ge k \text{ and not } \mathrm{hard}(L_t + 1), \\ L_t - 1 & \text{if } d_t \ge k \text{ and not } \mathrm{easy}(L_t - 1), \\ L_t & \text{otherwise.} \end{cases}$$

Both counters reset after a move; a move refused by the memory resets its own counter. **Known-side memory**
stores each level's last measurement $M[L] = (\hat{p}, s)$ with its measurement index $s$: $\mathrm{hard}(L')$
holds if $L'$ was measured within the last 50 measurements with $\hat{p} < l$, and $\mathrm{easy}(L')$ if it was
measured with $\hat{p} > h$. Without it, adjacent levels that straddle the band make the rule move back and forth
every $k$ steps (the simulated model showed 60+ reversals in 500 steps; with it, 0).

**Look-ahead window.** A centre level $k_t$ ($k_0 = 11$); each slot draws $\ell_{t,j} = k_t + o$ with
$o \in \{-1, 0, +1\}$ at probabilities $0.25, 0.5, 0.25$ (renormalised at the ends of $\mathcal{L}$, so $k = 20$
trains op 19 and op 20 at 1/3 and 2/3). Because the window always trains level $k+1$, it measures it every step
at no extra cost. It moves up after $k = 2$ consecutive measurements with $\hat{p}_{k_t+1} \ge 0.05$, i.e. as
soon as the next level has become learnable, and down after 2 with $\hat{p}_{k_t} < 0.025$ unless level $k_t - 1$
is already above 0.2. Measurements are pooled to at least 64 answers, as above.

**Bandit.** Probe steps are $t \in \{0, m, 2m, \dots\}$ with $m = 25$: the batch then contains $k_p = 4$ problems
from every level (76 problems, 456 answers) and the rest from the policy below. Only probe steps update the
values: with $\hat{p}_L(t)$ computed from all answers at level $L$ in the probe step's batch,

$$r_L(t) = \hat{p}_L(t) - \hat{p}_L(t - m), \qquad Q_L \leftarrow (1 - \alpha)\,Q_L + \alpha\, r_L(t),$$

with $\alpha = 0.3$ and $Q_L = 0$ initially, so the first update is at $t = 25$. Each non-probe slot of every
batch draws its level independently:

$$\ell_{t,j} = \begin{cases} \text{a level uniform on } \mathcal{L} & \text{with probability } \varepsilon = 0.1, \\ \arg\max_L Q_L \ (\text{ties broken uniformly}) & \text{otherwise.} \end{cases}$$

The greedy level therefore receives $1 - \varepsilon + \varepsilon / |\mathcal{L}| \approx 90.5\%$ of the batch,
and levels 15–20 together receive at least the $\varepsilon$ floor $\varepsilon \cdot 6 / 19 = 3.16\%$.

**Evaluation.** Held-out test sets of 225 easy (op 2–10), 800 medium (op 11–14) and 204 hard (op 15–20)
problems, 128 samples each at T = 0.7, scored with the evaluation criterion of the column's grader. pass@k uses
the unbiased estimator. **The headline metric is the paper's own: problems the base model never solved (0 of
128) that the trained model solves at least once.** Under either grader, the base model solves none of the 204
hard problems, so on the hard set every solved problem is new.

## 4. Experimental evaluation

The evaluation paragraph in §3 summarises the protocol. This section gives the datasets, metrics and statistics in
full.

**Datasets.** All data come from the paper's released synthetic dataset (`Interplay-LM-Reasoning/composition`,
built with the GSM-Infinite generator; Zhou et al., 2025). Each problem is a dependency graph of arithmetic
operations wrapped in a story; its level is its number of operations. The release has four splits per level:
`train/` (pre-training only, never used), `heldout/` (50,000 per level, the RL pool), `val/` (200 per level)
and `test/` (1,000 per level). About half of the problems at every level are equation-style ("forward-reverse");
the rest are normal ("normal-forward"). The hard set has 105 normal and 99 equation problems.

| set | source | per level | levels | total | use |
|---|---|---|---|---|---|
| RL training pool | `heldout/` | ≈ 49,800 | op 2–20 | 946,492 | every arm's training batches and the bandit's probes |
| tracking set | `val/` | 32 | op 2–20 | 608 | success rate per level every 10 steps, 8 answers at T = 1; measurement only, no sampler sees it |
| easy test set | `test/` | 25 | op 2–10 | 225 | evaluation |
| medium test set | `test/` | 200 | op 11–14 | 800 | evaluation |
| hard test set | `test/` | 34 | op 15–20 | 204 | evaluation (main result) |

Test problems are checked for (problem, question) collisions against `val/`, `heldout/` and duplicates
inside `test/`, and colliding problems are dropped before sampling, so the test sets are disjoint from
everything RL can see. Problems are keyed by a content hash because the dataset's `id` is not unique. Prompts
longer than 1,024 tokens are removed from the pool and the tracking set beforehand, so that verl's silent
length filter never changes what a sampler draws (`samplers/build_pool.py`; `data/testsets/manifest.json`).

**Protocol.** Every run is evaluated at its final checkpoint (step 100). For each test problem we draw $n = 128$
answers at $T = 0.7$ with vLLM (answers capped at 1,024 tokens) and score them with the paper's evaluation
criterion: every gold node of the dependency graph and the final answer must be right, extra nodes are
allowed. The parser is the paper's in column A and the fixed one in column B. The training reward is stricter
(extra nodes also give 0); the two agree to within 0.9 points at op ≤ 10 and exactly at op ≥ 11. The base model
is graded once with each parser, and its per-problem counts are saved before any RL.

**Metrics.** With $c$ correct answers out of $n$, the unbiased estimator (Chen et al., 2021) is

$$\text{pass@}k = 1 - \binom{n - c}{k} \Big/ \binom{n}{k}.$$

pass@1 measures reliability, pass@128 reachability. The headline metric is the number of problems that are
**newly solved**: never solved by the base model and solved at least once after training,

$$N_{\text{new}}(S) = \sum_{x \in S} \mathbb{1}[c_{\text{base}}(x) = 0]\ \mathbb{1}[c(x) > 0].$$

On the hard set $c_{\text{base}}(x) = 0$ for all 204 problems, so $N_{\text{new}}$ counts every solved problem.
**Reliability costs are always measured against the fixed band of the same column**, never across columns. From
the training logs we also report the share of groups with a nonzero gradient, the levels each sampler chose at
every step, and success rates on the tracking set.

**Arms and seeds.** Column B: seven arms, one seed each (seed 0): the fixed band, τ = 0.1 / 0.3 / 0.5, the
window, uniform 2–20 and the range control. The bandit was run in column A only. Column A: 18 runs, with 3 seeds
for τ=0.1, uniform, the range control and the bandit, 2 for the fixed band and τ=0.3, and 1 for τ=0.5 and the
window. Every column-B job runs from a git worktree pinned to its commit (`slurm/pin.sh`). Resolved configs of
the two columns differ only in the reward function's path. The seed (`data.seed`, passed on to the sampler)
sets the order in which each pool bucket is drawn and the sampler's own random choices.

**Statistics.** Column B has one seed per arm, so we compare arms problem by problem within that seed (McNemar's
test, an exact sign test on the discordant problems) and use column A's seed spread as the noise yardstick:
τ=0.1's three column-A seeds newly solve 94, 94 and 97 hard problems. Column-A-only results with several seeds
use the pooled paired test of our earlier draft. For arms A and B with seed sets $S_A$ and $S_B$, each problem
gets a paired difference

$$d_x = \frac{1}{|S_A|} \sum_{s \in S_A} \mathbb{1}[x \text{ newly solved by } A_s] - \frac{1}{|S_B|} \sum_{s \in S_B} \mathbb{1}[x \text{ newly solved by } B_s],$$

and we report $\sum_x d_x$ with a 95% bootstrap CI over problems (10,000 resamples) and an exact two-sided sign
test over the problems with $d_x \ne 0$. Across columns we compare only the grader-independent slices. Nothing
is corrected for multiple comparisons.

## 5. Preliminary results I: reproduction and the grading bug

### 5.1 Baseline performance (column A, the reproduction)

The pretrained checkpoint reproduces the paper's base-model numbers: 31 of 32 comparisons are within six
points, for example op 11–14 pass@128 41.8 against about 42 in the paper's Figure 9. The 1024-token answer
limit is not binding: correct solutions stay under 440 tokens.

Our fixed-band run matches the paper's released RL checkpoint within one point on every test set: medium
pass@1 49.2 vs 49.4, hard pass@128 23.5 vs 23.5, and 48 of 204 hard problems newly solved for both. The
released checkpoint was probably trained with an answer-only reward rather than the strict one we use; the
close match suggests this matters little at 100 steps.

**Baseline performance** (pass@1 / pass@128, T = 0.7, n = 128, the paper's grader; our fixed band is the mean
of 2 seeds; paper values read off its Figure 3, ± 2 points):

| set | base model | **fixed band, ours** | released RL checkpoint | paper, Fig. 3 | newly solved: ours / released |
|---|---|---|---|---|---|
| easy, op 2–10 (225) | 85.5 / 98.7 | **85.4 / 98.7** | 85.2 / 98.7 | 87.0 / 99.0 | 0 / 0 of 3 |
| medium, op 11–14 (800) | 17.5 / 38.4 | **49.2 / 84.3** | 49.4 / 83.9 | 51.0 / 85.5 | 369 / 368 of 493 |
| hard, op 15–20 (204) | 0 / 0 | **9.9 / 23.5** | 10.8 / 23.5 | 9.5 / 26.0 | 48 / 48 of 204 |

("of N" = problems the base model never solved in that set.) The fixed band's two seeds agree to within 0.9
points everywhere and newly solve exactly 48 hard problems each. The reproduction is faithful, including the
paper's grader, bug and all.

### 5.2 The grading bug hurt the grading, not the learning

Graded with the paper's parser, a model trained with the paper's reward gets almost no credit on equation
problems: on the hard-set answers of column A's τ=0.1 (seed 0), 0.8% of equation answers pass, while 47% have
the right final answer (the fixed parser passes 19.9%). The paper's training reward gave credit to 2 of 200 correct equation answers;
the fixed reward gives credit to 194.

Retraining the fixed band with the fixed reward (column B) shows what the bug did to the paper's own method:

| hard set (204), each column against its own base | A: paper | B: fixed |
|---|---|---|
| newly solved, normal problems (105) | 36 | 35 |
| pass@1, normal problems | 0.192 | 0.208 |
| final-answer accuracy, equation problems (99) | 0.417 | 0.439 |
| newly solved, all | 48 | 59 |
| pass@128, all | 0.235 | 0.289 |

* **Learning barely changed.** On normal problems, which both graders score identically, fixing the reward
  changed nothing (36 vs 35 newly solved). On equation problems, final-answer accuracy, which no parser touches,
  moved only from 0.417 to 0.439. The paper's reward paid for almost none of those answers, yet the model learned
  them about as well.
* **The grading moved.** Hard newly solved 48 → 59, pass@128 0.235 → 0.289, medium pass@1 0.492 → 0.740, easy
  0.855 → 0.966. All of it is equation problems that the fixed grader now passes.
* **Correctly graded, the paper's band sits below the edge.** Training success over the last 10 steps rises from
  0.57 / 0.55 / 0.46 / 0.35 at op 11–14 to 0.86 / 0.79 / 0.67 / 0.57. Op 11–12 end the run mostly solved: 76–78% of
  their groups give no gradient. The paper chose op 11–14 as the edge through a grader that hid about half of the
  correct answers. That strengthens the case for a sampler that moves.
* **The fix is incomplete.** Under the fixed grader, equation pass@1 on the hard set (0.124 for the fixed band)
  is still far below final-answer accuracy (0.439). We have not found the remaining cause.

## 6. Preliminary results II: adaptive samplers

Column B is the main result, one seed per arm. Column A is the reproduction, at seed 0 for every cross-column
comparison. Every arm is in.

### 6.1 Main results

| arm | levels trained (A → B) | newly solved, A | **newly solved, B** | normal newly, A / B | op 18–20 newly, B | hard pass@1, B | medium pass@1 vs fixed band, B | groups with gradient, B |
|---|---|---|---|---|---|---|---|---|
| look-ahead window | 19–20 / 19–20 at the end | 96 | **120** | 74 / 74 | 46 | 0.284 | −8.9 pts | 22.9% |
| threshold τ=0.1 | 11 → 17 / 11 → 19 | 94 | **115** | 72 / 70 | 44 | 0.278 | −8.3 | 25.8% |
| threshold τ=0.3 | 11 → 14 / 11 → 16 | 51 | **109** | 35 / 68 | 32 | 0.321 | −2.6 | 41.2% |
| threshold τ=0.5 | 11 only / 11 → 15 | 0 | **88** | 0 / 56 | 16 | 0.260 | −1.9 | 42.3% |
| fixed band (paper) | 11–14 | 48 | **59** | 36 / 35 | 8 | 0.167 | – | 31.9% |
| uniform 2–20 | 2–20 | 77 | **101** | 59 / 62 | 33 | 0.271 | −4.2 | 16.3% |
| range control (no climb) | 11–17 / 11–19 | 88 | **113** | 67 / 69 | 44 | 0.314 | −0.9 | 27.9% |
| bandit | 12–14 | 41 | not run | 29 / – | | | | |

(Each column against its own base model. "Normal newly" is the grader-independent count. Column-A values are
seed 0; their 3-seed means are τ=0.1 95.0 ± 1.7, range control 86.3 ± 2.1, uniform 78.0 ± 1.0, bandit 40.7 ± 3.5.)

### 6.2 The result that survives the bug

**On normal problems, which both graders score identically, τ=0.1 newly solves 36 more hard problems than the
fixed band with the paper's grader (72 vs 36) and 35 more with the fixed one (70 vs 35).** The look-ahead window's
lead is the same too (+38 and +39), and so is the range control's (+31 and +34). Neither arm's normal-problem learning depended on the bug, and neither did the
gap between them. The other arms' results
did: in column A, τ=0.3 and τ=0.5 stopped at op 14 and op 11 (§6.7) and did no better than the fixed band.
With the fixed grader they climb further, and τ=0.3 roughly doubles it (109).

### 6.3 Every sampler that reaches op 16 roughly doubles the band; reach saturates

**How many hard problems an arm newly solves rises with how far it climbs, steeply up to op 16 and barely
beyond.** Column B, all five arms with results:

| arm | highest level trained | mean level trained | newly solved | added per level climbed | normal newly | op 18–20 newly |
|---|---|---|---|---|---|---|
| fixed band | 14 | 12.5 | 59 | – | 35 | 8 |
| τ=0.5 | 15 | 13.9 | 88 | +29 | 56 | 16 |
| τ=0.3 | 16 | 15.5 | 109 | +21 | 68 | 32 |
| τ=0.1 | 19 | 17.4 | 115 | +2 | 70 | 44 |
| window | 20 | 17.9 | 120 | +5 | 74 | 46 |

* **Op 14 → 16 adds 50 problems; op 16 → 20 adds 11.** Every deeper arm solves more: rank correlation +1.0
  with either depth measure, for the five climbers, for all problems, normal problems and op 18–20. But the curve
  saturates. Past op 16 the gains (+6 to +11) are not significant after correcting for multiple comparisons.
* **The three are close and one seed cannot order them; the window's lead over τ=0.3 is significant before
  correction, not after.** Window 120, τ=0.1 115 and τ=0.3 109 span 11 problems; on normal problems 74, 70 and 68.
  Counting problems only one arm of a pair solves: window vs τ=0.1 8 vs 3 (p = 0.23), τ=0.1 vs τ=0.3 14 vs 8
  (p = 0.29), window vs τ=0.3 16 vs 5 (p = 0.03 uncorrected, ≈ 0.08 after Bonferroni over the three pairs). In
  column A window and τ=0.1 are close as well (96 vs 94; McNemar p = 0.80). The range control (113) sits in the
  same group: vs τ=0.1 7 vs 9 (p = 0.80), vs the window 5 vs 12 (p = 0.14), vs τ=0.3 13 vs 9 (p = 0.52). Our
  sampler does not win; every sampler that reaches op 16 roughly doubles the band.
* **What depth past op 16 still buys is op 18–20:** 32 problems at op 16, 44–46 at op 19–20.
* **Caveats.** Five arms, one seed each, so each depth is one run. A rank correlation of +1.0 over five points has
  p ≈ 0.02 and says nothing about the shape. "Highest level" fails for arms that touch a level without training
  there: in column A, uniform 2–20 and the bandit reach op 20 but newly solve 77 and 41. There, steps spent at
  op ≥ 15 predicts better (rank correlation +0.82 over seven arms). Uniform 2–20 B breaks "highest level" the
  same way: it touches op 20 but newly solves 101, fewer than τ=0.3 at op 16 (109). Over six arms the rank
  correlation with highest level drops to +0.75; with steps at op ≥ 15 it is +0.94. With the range control, over
  all seven arms: steps at op ≥ 15 +0.93 (p = 0.003), highest level +0.71. In both columns reach follows training
  time on hard levels, not the highest level touched, and it saturates: 31 steps at op ≥ 15 (uniform) buy 101, 55
  (range control) 113, 85–88 (τ=0.3, window, τ=0.1) 109–120. For the five samplers that climb, the two measures
  move together, so the curve above stands for them.

### 6.4 τ=0.3 vs τ=0.1: climbing deeper costs reliability

**The best-controlled comparison in the project.** τ=0.3 and τ=0.1 in column B share the reward, the compute
and the rule; only the trigger differs. τ=0.3 stops at op 16 after 85 steps on op 15–17, the same as τ=0.1 in
column A (84). τ=0.1 passes op 15–17 in 31 steps and spends 57 at op 18–19. The range control trains τ=0.1 B's
levels in no order. Every number is against the same column's fixed band:

| vs own fixed band | A τ=0.1 | B τ=0.3 | B τ=0.1 | B window | B range control |
|---|---|---|---|---|---|
| highest level | op 17 | op 16 | op 19 | op 19–20 | op 11–19 from step 0 |
| steps on op 11–14 / 15–17 / 18–20 | 16 / 84 / 0 | 15 / 85 / 0 | 12 / 31 / 57 | 14 / 17 / 69 | 45 / 33 / 22 |
| medium pass@1 | −2.3 pts | −2.6 | **−8.3** | −8.9 | **−0.9** |
| medium pass@1, normal problems | −3.4 | −2.5 | **−8.6** | −9.5 | −1.0 |
| easy pass@1 | −1.5 | −1.1 | −2.4 | −2.6 | −0.1 |
| hard pass@1, normal problems | +24.6 | +22.3 | **+13.5** | +14.7 | +19.9 |
| same, at op 15 / 16 / 17 | +13.7 / +23.4 / +52.7 | +10.7 / +28.6 / +45.1 | −3.4 / +4.8 / +32.7 | −8.2 / +6.1 / +38.9 | +8.5 / +16.1 / +43.1 |
| newly solved (op 18–20) | 94 (27) | 109 (32) | 115 (44) | 120 (46) | 113 (44) |

* **Climbing deeper costs reliability.** τ=0.3 keeps the cost profile of τ=0.1 in column A: medium −2.6 against
  −2.3, and a hard-normal gain of +22.3 against +24.6. τ=0.1 in column B loses 8.3 points of medium reliability,
  and its hard-normal gain shrinks to +13.5. At op 15 it is below the fixed band. The window, which climbs as
  deep, has the same profile.
* **The order, not the depth, is what costs.** The range control trains the same levels as τ=0.1 B (op 11–19) with
  the same compute, from step 0 and in no order. It ends −0.9 on medium (τ=0.1 −8.3) and +19.9 on hard normal
  problems (τ=0.1 +13.5), and newly solves 113 (τ=0.1 115). It keeps op 11–14 in every batch (45 of its 100
  steps' worth); τ=0.1 left them at step 12.
* **It replicates under the paper's grader.** Window A also climbs to op 19–20 (62 steps at op 18–20). Against
  τ=0.1 A, with the same reward, it ties on reach (96 vs 94 newly solved; 87 shared, 9 vs 7 unique, McNemar
  p = 0.80) and pays the same deep-climb cost: medium normal-problem pass@1 −8.3 vs −3.4, hard-normal gain +18.4 vs
  +24.6. (Its medium pass@1 over all problems is −5.2, smaller only because the paper's grader passes almost no
  equation answers on either arm.)
* **It is not the reward.** The two fixed bands train the same levels under the two rewards and end equally
  reliable on normal problems (medium 0.806 vs 0.813, hard 0.192 vs 0.208).
* **What the deep steps bought:** +6 newly solved for τ=0.1 over τ=0.3 (+2 on normal problems) and +12 on
  op 18–20, for −8.8 points of hard-normal pass@1 and −5.7 points of medium pass@1. On op 18–20 the deep steps
  bought new problems but no reliability: τ=0.1's normal-problem gain there equals τ=0.3's, which never trained
  there.
* **Why the same rule climbs deeper with the fixed grader.** Correct equation answers now count, so each level
  crosses τ=0.1's trigger (0.2) sooner. Steps per level, A → B: op 14 8 → 5, op 15 7 → 3, op 16 29 → 11,
  op 17 48 → 17.

**Left early, not forgotten.** τ=0.1 B's step-25/50/75 checkpoints show nothing lost. Its medium normal-problem
pass@1 rises at every checkpoint after it left op 11–14 at step 12 (0.53 → 0.64 → 0.68 → 0.73), and at op 15–17
the final values are the highest of the run or within 0.02 of it (two dips at steps 50 and 75 recover by step
100). It never built the reliability: 31 steps on op 15–17, against τ=0.3's 85, and transfer from the harder
levels closes only part of the gap. The cost of depth is reliability not built, not reliability lost; the range
control, which never leaves op 11–14, keeps it. The climb's
speed replicates too: at step 25, τ=0.1 B has newly solved 73 hard problems, more than the fixed band's 59 after
100 steps (column A: 56 vs 48).

**Reach against reliability** (`results/deck/s02_reach_vs_reliability.png`). From the fixed band, τ=0.5 adds 29
newly solved problems for −1.9 points of medium pass@1, and τ=0.3 another 21 for −0.6. Past that, τ=0.1 adds 6 for
−5.8 and the window 11 for −6.3. The range control sits above and to the right of τ=0.3 (113, 73.1%). τ=0.3 beats
uniform 2–20 on both (109 vs 101; 71.4% vs 69.8%). On hard pass@1 the order flips: every arm beats the band, τ=0.3
is highest (0.321) and the range control second (0.314). **τ=0.3 is the best balance among the samplers, not
overall, and not a clean win:** the range control beats it on both axes (113 vs 109; 73.1% vs 71.4%), but its range
was chosen after seeing τ=0.1's run. We picked τ=0.3 after seeing the results; column B has one seed per arm; its
reach is not distinguishable from τ=0.1's, and the window's lead over it is significant before correction, not
after. The medium gaps behind the bend (5.8–6.3 points) are about eight times column A's widest seed spread (0.7);
the reach gaps among the top arms (2–11) are at most three times it (4 problems).

### 6.5 More informative gradient did not mean more learning

The share of training groups with a nonzero gradient does not predict new ability in either column. Column A:
τ=0.5 has the most (40.1%) and newly solves 0; τ=0.1 has 25.0% and newly solves 94. Column B: τ=0.5 42.3% → 88,
τ=0.3 41.2% → 109, τ=0.1 25.8% → 115, window 22.9% → 120, fixed band 31.9% → 59, range control 27.9% → 113,
uniform 2–20 16.3% → 101. The dramatic version (most
gradient, nothing learned) was an artefact of the bug: with the fixed grader, τ=0.5's op 11 starts at a success
rate of 0.74–0.78, above its 0.6 trigger, so it moves at step 2 instead of never. What predicts new ability is
where the gradient lands (§6.3).

### 6.6 Where a level learns fastest

Per-step success rates of each level during training trace an S-shaped curve. On every level that starts at
p ≈ 0 and is trained long enough to show its peak (training reward, T = 1.0, 5-step mean, rate over ±5 steps):

| run | level | steepest rise (Δp per 10 steps) | p there | plateau (last 20 steps) | p there / plateau |
|---|---|---|---|---|---|
| A fixed band | op 13 | +0.29 | 0.19 | 0.46 | 41% |
| A fixed band | op 14 | +0.20 | 0.11 | 0.35 | 31% |
| **B fixed band** | op 13 | +0.43 | **0.27** | 0.66 | 41% |
| **B fixed band** | op 14 | +0.36 | **0.23** | 0.57 | 40% |

* **A level improves fastest at about 40% of where it levels off** in column B (40–41%) and for column A's op 13
  (41%); column A's op 14 is lower (31%). The absolute p moves with the grader (0.11–0.21 in A, 0.23–0.27 in B);
  the ratio moves much less.
* **Plateaus are not near 0.5.** With the fixed grader, op 11–14 level off at 0.86 / 0.79 / 0.66 / 0.57 (A:
  0.57 / 0.54 / 0.46 / 0.35). Our earlier claim that levels top out at 0.35–0.58, so that τ=0.5 targets the
  ceiling, was an artefact of the bug. The range control B, which trains op 11–19 together, ends at op 15 0.56,
  op 16 0.33, op 17 0.27, op 18 0.23 and op 19 0.09 (last 10 steps, nearly flat).
* **Implication for τ.** In column A, the steep part sat inside τ=0.1's band [0.05, 0.2]. In column B it sits
  inside τ=0.3's band [0.2, 0.4], and τ=0.3 has the best hard-set reliability of any arm (pass@1 0.321). That fits
  the curve, but it is one seed.

### 6.7 How adaptive are the threshold samplers? The stall law, under both graders

| arm | trigger h = τ + δ | A: stopped at (step) | A: p there, last 20 | B: stopped at (step) | B: p there, last 20 | B: slope per 10 steps | B: steps above h at the end |
|---|---|---|---|---|---|---|---|
| τ=0.1 | 0.2 | op 17 (45–54, 3 seeds) | 0.174–0.178 | op 19 (53) | 0.105 | +0.005 | 0 of 47 |
| τ=0.3 | 0.4 | op 14 (23–25, 2 seeds) | 0.369–0.373 | op 16 (23) | 0.388 | +0.018 | 5 of 77; move earned at step 99 |
| τ=0.5 | 0.6 | op 11 (never moved) | 0.588 | op 15 (82) | 0.554 | +0.028 | 0 of 18 |

**Stall law (column A): a threshold arm climbs while the level it trains can reach its trigger, and stops at the
first level whose success rate stays below it.**

* **What holds with the fixed grader.** The shape of the climb: levels already above the trigger pass in 2–3
  steps, and the arm slows at the first level that needs training. Lower τ climbs higher (op 19 > 16 > 15, as
  op 17 > 14 > 11). τ=0.1 stalls hard: 47 steps at op 19 at p ≈ 0.105, never above 0.116. At its slope it would
  need about 180 more steps to reach 0.2, the cleanest stall in either column.
* **What was an artefact.** The stopping levels. Under the paper's grader every arm stopped 0.01–0.03 below its
  trigger; with correct equation answers counted, each passes two to four more levels. τ=0.5 never moving, and
  τ=0.3 doing no better than the fixed band, were both consequences.
* **What these runs do not settle.** Whether τ=0.3 and τ=0.5 stall at all with the fixed grader: τ=0.3 earned
  its move to op 17 on its last two steps, and τ=0.5 reached op 15 only 18 steps before the end and was still
  rising. Their endpoints are set by the 100-step budget. The law's prediction from independently measured
  plateaus also misses τ=0.5 by one level: the fixed band's op-14 plateau (0.57) predicts a stop at op 14, but
  op 14 trained alone reached 0.60–0.62. The range control's op 15–19 values confirm the other two predictions:
  the first level below 0.2 is op 19 (0.09), where τ=0.1 stopped, and the first below 0.4 is op 16 (0.33), where
  τ=0.3 stopped.

### 6.8 Range or climb?

τ=0.1 differs from the fixed band in two ways: it trains on a different range of levels, and it visits them in
order. To separate the two, the range control samples uniformly over the levels τ=0.1 visited, from the first
step: the same range, without the climb. We chose that range by looking at where τ=0.1 went.

**Column A (3 seeds).** Splitting τ=0.1's gain of 47 hard problems over the fixed band: training on harder
problems at all (uniform op 2–20) accounts for 30 (64%), restricting to the right range (op 11–17) adds 8.3
(18%), and the climb adds 8.7 (18%). The split on op 18–20 is nearly identical (65 / 18 / 17%). The climb's
margin over the control is small but consistent on the whole hard set (17 vs 5 problems, p = 0.017) and not
significant on op 18–20 (8 vs 2, p = 0.11). Checkpoints at steps 25–75 show what the climb buys: at step 25,
a quarter of the compute, τ=0.1 has newly solved 54 hard problems, more than the fixed band's 48 after all 100
steps, while the control has 33. The control catches up by step 50. **In column A the climb buys
compute-efficiency; final quality comes mostly from the range.** Seed 0 alone gives 63 / 24 / 13%.

**Column B (seed 0): the climb adds 4% by step 100, but gets there much sooner.** Splitting τ=0.1's gain of 56 hard problems over the fixed band:
harder problems at all (uniform 2–20) 42 (75%), the right range (op 11–19) 12 (21%), the climb 2 (4%). On normal
problems 77 / 20 / 3%; on op 18–20 69 / 31 / 0%. τ=0.1 and the control newly solve 115 vs 113 (9 vs 7 problems
only one of them solves, p = 0.80) and 44 vs 44 at op 18–20. **An adaptive sampler finds the right range without
being told; once you know the range, uniform over it does as well by step 100 and keeps reliability**: against the fixed band
the control loses 0.9 points of medium pass@1 and τ=0.1 8.3, and hard pass@1 is 0.314 vs 0.278. The right range
matters beyond harder problems at all: control 113 vs uniform 101 (16 vs 4, p = 0.01). Caveats: the control's
range was chosen from τ=0.1's run, so its share is an optimistic estimate; one seed. **The climb is still faster
early on, as in column A:** at step 25 τ=0.1 has newly solved 73 hard problems against the control's 47 (28 vs 2
problems only one of them solves, p < 0.001) and the fixed band's 37; +10 at step 50 (p = 0.06); +2 at step 75.

Column A also tested headroom directly: neither τ=0.1 nor the fixed band trained on op 18–20, but uniform did,
with 16% of its prompts there. τ=0.1 still newly solves 27.7 ± 0.6 of those 102 problems against uniform's
20.0 ± 1.0 (15 vs 2 problems, p = 0.002). 97% of uniform's groups at op 18–20 had no gradient: every rollout
failed, and exposure to a level teaches nothing when it is never solved.

### 6.9 Success rate alone does not predict learning speed

At the same success rate, harder levels learn more slowly, under both graders. In column A, τ=0.1 trained op 13
to op 17 at p ≈ 0.10–0.21; the rise per 10 steps fell from 0.31–0.43 at op 13–14 to 0.12–0.17 at op 15,
0.03–0.05 at op 16 and about 0.01 at op 17. In column B, where τ=0.1 trained each level from p ≈ 0.07–0.17 up to
about 0.2, it fell from +0.72 at op 14 to +0.12 at op 16, +0.04 at op 17, +0.05 at op 18 and +0.008 at op 19. This bears on any curriculum rule that targets a
success rate, including ours and the difficulty filters in §2. A target p chooses the level, but how much that
level teaches also depends on the level itself. It is also why every threshold arm slows as it climbs (§6.7).

### 6.10 The bandit: the level it trains generates its own reward (column A)

The bandit is the weakest trained arm in column A (40.7 ± 3.5 hard problems, below the fixed band's 48) in all
three seeds. Its reward is the improvement in a level's success rate between probes, and the level it trains is
the level that improves, *because* it is trained. The greedy choice therefore pays for itself: it keeps 90% of
every batch and stays on op 12–14 for the whole run. Op 15 became learnable anyway through spill-over and reached
second place in value, but under an argmax second place gets nothing: op 15 and above were sampled only at the
ε floor of 3.2% of prompts, in all three seeds. With probes every 10 steps instead of 25, the bandit locked on
sooner, onto an even easier level (op 12). Measurement lag makes the problem worse but is not its cause;
self-reward is. The mechanism does not depend on the grader, but we have not rerun the bandit in column B.

## 7. Correcting our own motivation and conclusions

Our proposal motivated the project with a step-0 measurement: in the base model, op 13 and op 14 give an
informative group 1.5% and 0.02% of the time (paper's grader), so "half the paper's band is dead weight". That is
a snapshot and it does not last: training on op 11–12 generalises upward, op 13 reaches 37% and op 14 29%
informative groups by step 20. The band's real limitation is the other end. It never moves past op 14 while
op 15–17 become learnable. Correctly graded, it is worse than that: op 11–12 end the run mostly solved (§5.2).

The grading bug also overturned five conclusions of our earlier draft, all reached with the paper's grader:

| earlier claim (column A) | with the fixed grader (column B) |
|---|---|
| "Headroom wins": τ=0.1 is the best sampler | τ=0.1, τ=0.3 and the window are close and one seed cannot order them; reaching op 16 is what matters (§6.3) |
| τ=0.5, with the most informative gradient, learns nothing new | it climbs to op 15 and newly solves 88 (§6.5) |
| a level's success rate tops out near 0.5, so p = 0.5 is the ceiling | op 11 levels off at 0.86 (§6.6) |
| τ=0.3 is no better than the fixed band (51 vs 48) | it newly solves 109 and has the best hard-set reliability (one seed); the best balance among the samplers, not overall (§6.4) |
| the climb itself adds 18% of τ=0.1's gain | 4% at step 100 (+2 problems, p = 0.80), but +26 at step 25 (p < 0.001): uniform over the range ends as well and keeps reliability; the climb gets there sooner (§6.8) |

The comparison that survived, τ=0.1 against the fixed band on normal problems (§6.2), is the one that does not
depend on where the grader puts the edge.

## 8. Limitations

* **One seed per arm in column B.** Column A's seed spread (τ=0.1: 94 / 94 / 97) is our only noise yardstick.
  The order among the top arms, the saturating depth curve, the τ=0.3 vs τ=0.1 reliability gap and the
  range-vs-climb split all rest on single runs.
* **The grader fix is incomplete.** Equation pass@1 on the hard set (0.124 for the fixed band) is far below
  final-answer accuracy (0.439).
* **100 steps.** Half of the paper's run length. τ=0.3 and τ=0.5 were still climbing at step 100 in column B, so
  their endpoints, and the reliability trade of §6.4, are budget-limited.
* **The depth curve has seven points**, each a different sampler, so depth and sampler identity are confounded.
* **The range control's range is chosen in hindsight**, from τ=0.1's own trajectory, so its share of the gain is
  an optimistic estimate of what a range chosen in advance would achieve.
* **The bandit was run with the paper's grader only.**
* **Multiple comparisons** are not corrected.
* **One model and one task family**: the paper's 100M-parameter model on synthetic arithmetic graphs.

## 9. Plan for the final report (January)

1. **Seeds for column B.** Three per arm, starting with τ=0.1, the range control, τ=0.3, the window and the fixed
   band: the order among the top arms, the range-vs-climb split and the depth curve need them before anything else. About 9 GPU-hours per run.
2. **τ = 0.15 and τ = 0.2 with the fixed grader.** Their triggers (0.25, 0.30) should stop them between op 16
   and op 19, filling in the flat part of the depth curve and the reliability trade between τ=0.3 and τ=0.1.
3. **A climb that keeps training earlier levels.** The cost of depth is reliability never built on the levels
   left behind, not reliability forgotten (§6.4). Keeping a share of them in every batch, or a longer stay per
   level, should build it without losing reach. The range control is the extreme case: all levels in every batch,
   and it kept reliability (§6.8).
4. **200-step runs** of τ=0.1, τ=0.3 and the fixed band. With the fixed grader, τ=0.3 and τ=0.5 were still
   climbing at step 100.
5. **Range-finding as a method.** Run a threshold sampler briefly, then train uniformly on the range it found. In
   column B, uniform over τ=0.1's range matched τ=0.1 without its reliability cost (§6.8); the open question is how
   short the finding run can be.
6. **The bandit in column B, and its fixes**: softmax selection instead of argmax, optimistic initialisation,
   and a reward that excludes the improvement an arm receives from its own training.
7. **Learning speed at equal success rate**: test a rule that moves up when the current level's rise has
   flattened rather than when p crosses a fixed trigger (§6.9).
8. **Finish the grader fix**: find why correct equation answers still fail (§5.2).

## 10. Engineering and compute

verl runs unmodified; the samplers plug into its curriculum-sampler hook and log their choice, success-rate
estimates and internal state every step. Training, checkpoint conversion, evaluation and analysis run as
chained SLURM jobs. About four days of wall-clock time and 48 GPU-hours were lost to training jobs that hung
silently at startup; the cause was two jobs on the same node colliding on Ray's default ports and temporary
directory, fixed with a private Ray head and port range per job. Since then a watchdog cancels any job whose
step counter or log has not advanced for 30 minutes. SLURM snapshots only the batch script, so a job that
starts hours after submission would run whatever code is checked out at that moment. Every column-B job
therefore runs from a git worktree pinned to its commit. Column A's 17 runs took 139 GPU-hours (8.2 per run);
column B's seven runs and window A add about 72, at 8.4–10.4 GPU-hours per run. The project total including
evaluation, re-grading with the fixed parser, the bandit ablation and the hang is about 300 GPU-hours.

## References

Sanghwan Bae et al. 2025. Online difficulty filtering for reasoning oriented reinforcement learning.
arXiv:2504.03380. *(Verify against the proposal's bibliography.)*

Yoshua Bengio, Jérôme Louradour, Ronan Collobert, and Jason Weston. 2009. Curriculum learning. In *ICML*.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, et al. 2021. Evaluating large language models trained on
code. arXiv:2107.03374.

DeepSeek-AI. 2025. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning.
arXiv:2501.12948.

Alex Graves, Marc G. Bellemare, Jacob Menick, Rémi Munos, and Koray Kavukcuoglu. 2017. Automated curriculum
learning for neural networks. In *ICML*.

M. Pawan Kumar, Benjamin Packer, and Daphne Koller. 2010. Self-paced learning for latent variable models. In
*NeurIPS*.

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang,
and Ion Stoica. 2023. Efficient memory management for large language model serving with PagedAttention. In
*SOSP*.

Tambet Matiisen, Avital Oliver, Taco Cohen, and John Schulman. 2020. Teacher-student curriculum learning.
*IEEE Transactions on Neural Networks and Learning Systems*, 31(9).

Rémy Portelas, Cédric Colas, Lilian Weng, Katja Hofmann, and Pierre-Yves Oudeyer. 2020. Automatic curriculum
learning for deep RL: A short survey. In *IJCAI*.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li,
Y. Wu, and Daya Guo. 2024. DeepSeekMath: Pushing the limits of mathematical reasoning in open language
models. arXiv:2402.03300.

Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan
Wu. 2025. HybridFlow: A flexible and efficient RLHF framework. In *EuroSys*.

Taiwei Shi et al. 2025. Efficient reinforcement finetuning via adaptive curriculum learning. arXiv:2504.05520.
*(Verify against the proposal's bibliography.)*

Richard S. Sutton and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*, 2nd edition. MIT Press.

Qiying Yu et al. 2025. DAPO: An open-source LLM reinforcement learning system at scale. arXiv:2503.14476.

Yang Yue, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Yang Yue, Shiji Song, and Gao Huang. 2025. Does
reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model? arXiv:2504.13837.

Charlie Zhang, Graham Neubig, and Xiang Yue. 2025. On the interplay of pre-training, mid-training, and RL on
reasoning language models. arXiv:2512.07783.

Yang Zhou, Hongyi Liu, Zhuoming Chen, Yuandong Tian, and Beidi Chen. 2025. GSM-Infinite: How do your LLMs
behave over infinitely increasing context length and reasoning complexity? arXiv:2502.05252.
