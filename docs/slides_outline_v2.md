# Dec 3 deck, revised for column B: slide list (approved 2026-11-28; τ=0.3 slide added on request)

Replaces the spine of `docs/slides_outline.md`, which stays unchanged as the column-A version. Figures are rebuilt
from this list. Numbers: `docs/results_fixed_reward.md` (§ below). Every reliability number is against the same
column's fixed band, never across columns.

**Spine.** An adaptive sampler finds the right range of difficulty without being told. Once you know the range,
sampling it uniformly from step 0 does as well by the end of training and keeps reliability, but the climb gets
there much sooner. In column B the climb adds 4% of τ=0.1's gain over the fixed band by step 100 (+2 problems,
p = 0.80; 18% in column A), but +26 at step 25 (73 vs 47, p < 0.001) and +10 at step 50. Every sampler that reaches op 16
roughly doubles the band; climbing deeper costs reliability, and the order, not the depth, is the cause. The paper's grader rejected almost every correct answer to equation-style problems, about half of every test set. We fixed it and reran
every arm. The core comparison does not depend on the bug: on normal problems, which both graders score
identically, τ=0.1 newly solves 36 more hard problems than the fixed band with the bug and 35 more without it.

**Columns.** Column B (fixed reward + fixed grader) is the main result. Column A (the paper's reward and grader) is
the reproduction, shown faded or in small print beside B. Every number names its column. One seed per arm in B;
column A's seed spread (τ=0.1: 94 / 94 / 97) is the noise yardstick.

**Status:** every run is in (range control B landed 20:17 on Nov 28); all numbers below are final.

| # | slide | headline | numbers | figure | status |
|---|---|---|---|---|---|
| 1 | Title | *Chasing the Edge* | – | – | ready |
| 2 | **The result in one slide** | An adaptive sampler finds the right range without being told; once you know the range, uniform over it ends as well and keeps reliability, but the climb gets there much sooner | B: τ=0.1 climbs to op 19 and newly solves 115; the range control (uniform over op 11–19 from step 0) 113; fixed band 59. Medium pass@1 vs band: control −0.9, τ=0.1 −8.3. The climb adds 4% of τ=0.1's gain by step 100 (+2, p = 0.80; A: 18%), but +26 at step 25 (73 vs 47, p < 0.001). **On the slide itself (figure subtitle and the control's label):** the control's range was picked after seeing τ=0.1's run, so it is not a method anyone could run from scratch; the sampler is what found it. Footer: same lead with or without the bug on normal problems: τ=0.1 +36 (A) / +35 (B) | reach-vs-reliability scatter, column B, all seven arms (`results/deck/s02_reach_vs_reliability.png`) | numbers final |
| 3 | The paper we build on | RL teaches new problems only at the edge; the paper fixes that band at op 11–14 | old slide 2 | a real op-11 training problem in the model's format with its op count, beside the band held at op 11–14 for all 100 steps (`results/deck/s03_the_paper.png`) | ready |
| 4 | Why the edge matters | If all 6 tries agree, nothing is learned | 1 − p⁶ − (1 − p)⁶ | `informative_fraction_by_level`, rebuilt under the fixed reward | rebuild |
| 5 | **The grading bug and our two columns** | The paper's grader fails correct equation answers whose letters differ from the reference: 2 of 200 correct answers rewarded. We run everything twice | parser audit, PR #32; NF verdicts identical in 36 files | one equation solution graded both ways | new |
| 6 | Fixing it changes the grading, not the learning | Fixed band A vs B: NF newly solved 36 vs 35; equation final-answer accuracy 0.417 vs 0.439. Our A baseline reproduces the paper (48 newly solved, as their released model) | §5, `gate3.md` | small table | ready |
| 7 | The edge is higher than the paper's band | Correctly graded, op 11–12 end the fixed-band run mostly solved: success 0.86 / 0.79, and 76–78% of their problems teach nothing | §5 | success per level over training, B solid, A faded | new |
| 8 | What we built | Threshold τ ∈ {0.1, 0.3, 0.5}; look-ahead window (Turan); controls: uniform 2–20 and uniform over τ=0.1's range. Same compute for all | – | the sampler (probe → p̂ per level → level choice → batch) as the one changed part, verl's GRPO step greyed out as unchanged (`results/deck/s08_what_we_built.png`) | ready |
| 9 | Where each sampler went | τ=0.1 → op 19, τ=0.3 → 16, τ=0.5 → 15, window → 19–20 (A: 17 / 14 / 11). The rule's shape survives the fix; where it stops does not | §7 | staircase, B solid, A faded | rebuild |
| 10 | **Every sampler that reaches op 16 roughly doubles the band** | Window 120, τ=0.1 115, range control 113, τ=0.3 109 vs fixed band 59; τ=0.5 88. The three samplers are close and one seed cannot order them; the window's lead over τ=0.3 is significant before correction, not after (16 vs 5 problems only one solves, p = 0.03; ≈ 0.08 corrected). A: window 96 vs τ=0.1 94 (p = 0.80). Our sampler does not win; reaching op 16 does | §2 | bars per arm, NF part marked | numbers final |
| 11 | **Reach comes from the first ~30 training steps on hard levels; after that it flattens** | x = training steps spent on op ≥ 15. Column B: 0 steps (fixed band) → 59 newly solved; 18 (τ=0.5) → 88; 31 (uniform 2–20) → 101; 55 (range control) → 113; 85–88 (τ=0.3, window, τ=0.1) → 109–120. The first 31 steps add 42 problems; the rest add 8 to 19. The close top group on slide 10 is the flat part. Holds in both columns and for every arm (rank correlation +0.93 over 7 arms in B, +0.85 over 8 in A). "Highest level trained" does not (+0.71 in B): uniform touches op 20 and solves 101. Column A: 0 → 48, 10 (bandit) → 41, 31 (uniform) → 77, 43 (control) → 88, 83–84 (window, τ=0.1) → 94–96 | §3 | newly solved vs steps at op ≥ 15, B solid and A faded, the top arms labelled on the flat part | numbers final |
| 12 | **τ=0.3 vs τ=0.1: climbing deeper costs reliability** | Same reward, same compute. τ=0.3 stops at op 16 and spends 85 steps on op 15–17 (like τ=0.1 in A); medium cost −2.6. τ=0.1 climbs to op 19 and spends only 31 steps on op 15–17; medium cost −8.3. τ=0.1 gains +6 problems. The range control trains τ=0.1's levels in no order and costs −0.9: the order, not the depth, is the cause. Replicates in A: window A (op 19–20) vs τ=0.1 A (op 17), same reach (96 vs 94), medium normal-problem cost −8.3 vs −3.4 | §4 | reliability gain per level, τ=0.3 B vs τ=0.1 B (τ=0.1 A faded) | numbers final |
| 13 | **Where a level learns fastest** (replaces old 9) | In column B a level improves fastest at about 40% of where it levels off (op 13 and op 14 both 41%); column A is looser (op 13 41%, op 14 about a third). Correctly graded that is p ≈ 0.23–0.27, inside τ=0.3's band. Levels level off at 0.86 (op 11) down to 0.57 (op 14); the range control gives op 15–19: 0.56 / 0.33 / 0.27 / 0.23 / 0.09 | §8 | rate vs p, B | numbers final |
| 14 | **Range vs climb: the climb adds little at the end, but gets there much sooner** | Split of τ=0.1's gain over the band, column B: harder problems at all 75% (+42) / the right range 21% (+12) / the climb 4% (+2; 9 vs 7 problems only one solves, p = 0.80; 44 vs 44 at op 18–20) at step 100, but +26 at step 25 (73 vs 47; 28 vs 2 problems only one solves, p < 0.001), +10 at step 50, +2 at step 75; τ=0.1 passes the fixed band's final 59 by step 25. Column A: 64 / 18 / 18 (3 seeds). Uniform over the range keeps reliability: medium −0.9 vs τ=0.1's −8.3. **On the slide itself (figure subtitle):** the range was picked after seeing τ=0.1's run, so the control is a measurement, not a method anyone could run from scratch; the sampler is what found it | §9 | stacked bar, B with A beside, `results/deck/s14_range_vs_climb.png`; column-B timeline table, steps 25–100 (`results/deck/timeline_table_B.png`) | numbers final |
| 15 | The cost, and what is next | Climbing past op 16 costs up to 9 points of medium reliability for +6 to +11 hard problems; uniform over the found range costs 0.9. January: more seeds (τ=0.1, range control, τ=0.3, window, band); range-finding as a method (a short threshold run, then uniform over its range); τ = 0.15 / 0.2; longer runs; the bandit fix and the bandit in B | §4, §9 | – | numbers final |

**Backup:** bandit (column A only; old slide 10); "room to improve": τ=0.1 vs uniform 2–20 on op 18–20 (44 vs 33 newly solved);
stall law in both columns, with the range control's op 15–19 values confirming τ=0.1's and τ=0.3's stops (§7); every arm A vs B (§6); the fixed grader is incomplete (equation pass@1 0.124 vs
final-answer accuracy 0.439 on hard); arm parity and pinning; easy-set reliability.

**Cut from the old deck:** old slide 8 (τ=0.5 "40% of problems teach something → 0 new"); old slide 9 (levels
plateau at 0.35–0.58, τ=0.5 targets the ceiling); old slide 12A's column-A decomposition (replaced by slide 14);
old slide 13A's column-A cost numbers.

**Timing.** 15 slides against the old 13, at 10 minutes. To get to 13: merge 6 into 5, and 7 into 9.
