# Final presentation, Jan 12-14: outline (drafted 2026-12-30)

**Built 2026-12-31:** `report/talk_jan14/` (`talk_jan14.pptx`, one PNG per slide; `sbatch --wait
report/talk_jan14/build.sbatch`). Changes from this outline, per Acar: the title slide carries the capped bandit's
headline; the grader line left the setup slide and became its own slide, 12 ("grader last" = last in emphasis;
the talk ends on the takeaway, 13, per Acar 2026-12-31); the band's
op-13 success is 0.66 (traced to `results/deck/s07_edge_above_band.pdf`), not 0.67.

**Format** (course rubric, `presentation-rubric.pdf` on the project page, read 2026-12-30): "~10 minutes long + 2
minutes for Q/A". Points: problem and motivation 10, related work 10, **methodology 30**, experimental set-up 10,
**experimental results 20** (comparison with baselines, ablations, limitations), future directions 5, slide
text/visuals 5, delivery and questions 5, time 5. So the method gets the most time, then the results.

**Open:** who presents which slides (Acar / Turan); the exact day in Jan 12-14.

**Figures already made** (all from the report; slide-size versions marked):
- F-method: `results/deck/s08_method_overview_column.png` (column size only; a slide version would be a re-render
  of `eval/report_s08_method_overview.py` at 13.3 in wide, no title).
- F-reach: reach against reliability with the bandits, slide version exists:
  `results/deck/s02_reach_vs_reliability_bandits_slide.png`.
- F-staircase: where each sampler trained, with bandit panels: report version
  `results/deck/s09_staircase_bandits_column.png`; slide-shaped prototype `docs/figures/staircase_bandits_stage1.png`.
- F-fastest: where a level learns fastest, slide version exists: `results/deck/s13_where_levels_learn_bandits.png`.
- F-bylevel (backup): success by level with the bandits, slide version `results/deck/s15_success_by_level_bandits.png`.
- Deck rule (Acar): figures carry no title, subtitle or footnote; the slide carries the message.

| # | slide title (the message) | carries | time |
|---|---|---|---|
| 1 | Chasing the edge: adaptive difficulty for RL on reasoning LMs | title, authors | 0:10 |
| 2 | RL learns only from answers that disagree, so where you train matters | GRPO's group advantage; φ(p) = 1 − p^6 − (1−p)^6 (one small curve or three numbers: 6% at p = 0.01, 88% at 0.3, 6% again at 0.99); the paper's finding: new ability only at the edge of competence, and it fixes the edge at op 11-14 for the whole run | 0:50 |
| 3 | The edge moves: by the end the paper's band is mostly solved | the band's last-10-step training success 0.86 / 0.79 / 0.66 / 0.57 at op 11-14; 76-78% of op 11-12 groups give no gradient; our question: does following the edge create more new ability, or only more reliability, and at what cost? | 0:40 |
| 4 | Related work: learning-progress curricula, difficulty filtering, does RL teach anything new | three short columns: Graves (Exp3.S on learning progress), Matiisen (absolute slope), Goal GAN (train where success is 0.1-0.9); DAPO / online filtering keep intermediate accuracy; Yue et al. (RL sharpens) vs. Zhang et al. (RL teaches at the edge) | 0:45 |
| 5 | We change one thing: the sampler that picks each batch's difficulty | F-method; the five families in one line each: fixed band, uniform (+ range control in hindsight), threshold τ (one level, moves on p̂), look-ahead window, bandit; same model, data, reward, compute | 1:20 |
| 6 | The capped bandit: learning progress, with a stop sign at 30% success | Hedge with fixed share over op 11-20, 1% floor per level, reward = absolute slope of a level's success over 5 steps, 0 once the level's success reaches 0.3; untuned rates, cap fixed before any run; why rebuilt: the proposal's ε-greedy bandit updated 3 times in 100 steps and locked on op 13-14 | 1:20 |
| 7 | Setup: reach and reliability, rules fixed before the runs | reach = hard problems (op 15-20) the base model never solved, solved after; reliability = medium pass@1; budget 100 steps × 1,024 problems × 6 answers; seed rule (reach ±8 = tie; reliability: 9 of 9 seed pairs); one line on the grader: corrected parser, the paper's is in 49 of its 59 RL configs, earlier report PR #6 | 0:50 |
| 8 | Headline: same reach as τ=0.1, about a third of the reliability cost | three seeds: reach 117.7 vs 117.7; cost 3.0 vs 7.9 points, every capped seed above every τ=0.1 seed; op 18-20 44.3 vs 44.7; F-reach (seed 0) | 1:30 |
| 9 | Where the samplers went, and what predicts reach | F-staircase: the capped bandit climbs to op 17-20 in all 3 seeds, the old bandit locks, the uncapped bandit drifts back; reach tracks training at op 15+ (Spearman +0.84 over ten arms), not the share of informative gradient; climbing gets there sooner than the hindsight range (73 vs 47 at step 25) | 1:00 |
| 10 | Why does it keep reliability? Built early; two explanations rejected; one open | the lead over τ=0.1 is 12.2 points at step 25, 5.5 at step 100 (seed 0); rejected: the floor, second-half concentration; open: the early allocation (65% vs 48% on op 11-14 in steps 0-24), which op 12 does not fit; F-fastest with "post hoc" on it. **Do not present the floor or softmax share as the reason.** | 1:00 |
| 11 | Limitations and next step: replay the first quarter | three seeds for two arms only; one model, 100 steps; untuned bandit; the replay design (a / b / c, ~11 GPU-h per variant per seed) | 0:40 |
| 12 | Takeaway | the edge moves and a sampler can follow it; the capped bandit matches τ=0.1's reach at about a third of its reliability cost; why is open | 0:15 |

Total about 10:20; trim slides 4 and 7 if the run-through is long.

**Backup slides** (for questions): grader validation (Table A1, renamed solutions); the reproduction with the paper's
grader (Table B1); the old bandit's mechanics (3 updates, argmax on gaps inside the noise); F-bylevel; Table 2
(reliability by level, hard-normal gains); informative share (old vs capped bandit 29.3 vs 31.5%, reach 66 vs 121).

**Wording rules for the talk** (same as the report): reach is a tie ("matches"), never "beats"; no discovery claim
for the grader bug; the cap's fit to the learning-speed peak is post hoc; the floor/softmax share is a rejected
explanation, not the reason.
