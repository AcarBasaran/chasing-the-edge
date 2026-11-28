# Dec 3 deck, revised for column B: slide list (approved 2026-11-28; τ=0.3 slide added on request)

Replaces the spine of `docs/slides_outline.md`, which stays unchanged as the column-A version. Figures are rebuilt
from this list. Numbers: `docs/results_fixed_reward.md` (§ below). Every reliability number is against the same
column's fixed band, never across columns.

**Spine.** Every sampler that climbs past the paper's band roughly doubles it, and climbing deeper trades
reliability for reach. The paper's grader rejected almost every correct answer to equation-style problems, about half of every test set. We fixed it and reran
every arm. The core comparison does not depend on the bug: on normal problems, which both graders score
identically, τ=0.1 newly solves 36 more hard problems than the fixed band with the bug and 35 more without it.

**Columns.** Column B (fixed reward + fixed grader) is the main result. Column A (the paper's reward and grader) is
the reproduction, shown faded or in small print beside B. Every number names its column. One seed per arm in B;
column A's seed spread (τ=0.1: 94 / 94 / 97) is the noise yardstick.

**Status:** ready = numbers in hand. Uniform 2–20 B is in (101). 20:15 = needs the matched control B.

| # | slide | headline | numbers | figure | status |
|---|---|---|---|---|---|
| 1 | Title | *Chasing the Edge* | – | – | ready |
| 2 | **The result in one slide** | Every sampler that climbs past the paper's band roughly doubles it, and climbing deeper trades reliability for reach | B newly solved: window 120, τ=0.1 115, τ=0.3 109 vs fixed band 59; medium cost −8.3 (op 19) vs −2.6 (op 16). Footer: same lead with or without the bug on normal problems: τ=0.1 +36 (A) / +35 (B), window +38 / +39 | reach-vs-reliability scatter, `results/tradeoff_slide.png` (proposed in place of the bars). Footer on it: one seed per arm; τ=0.3 picked as the balance after seeing the results | built |
| 3 | The paper we build on | RL teaches new problems only at the edge; the paper fixes that band at op 11–14 | old slide 2 | example problem | ready |
| 4 | Why the edge matters | If all 6 tries agree, nothing is learned | 1 − p⁶ − (1 − p)⁶ | `informative_fraction_by_level`, rebuilt under the fixed reward | rebuild |
| 5 | **The grading bug and our two columns** | The paper's grader fails correct equation answers whose letters differ from the reference: 2 of 200 correct answers rewarded. We run everything twice | parser audit, PR #32; NF verdicts identical in 36 files | one equation solution graded both ways | new |
| 6 | Fixing it changes the grading, not the learning | Fixed band A vs B: NF newly solved 36 vs 35; equation final-answer accuracy 0.417 vs 0.439. Our A baseline reproduces the paper (48 newly solved, as their released model) | §5, `gate3.md` | small table | ready |
| 7 | The edge is higher than the paper's band | Correctly graded, op 11–12 end the fixed-band run mostly solved: success 0.86 / 0.80, and 76–78% of their problems teach nothing | §5 | success per level over training, B solid, A faded | new |
| 8 | What we built | Threshold τ ∈ {0.1, 0.3, 0.5}; look-ahead window (Turan); controls: uniform 2–20 and uniform over τ=0.1's range. Same compute for all | – | three-column graphic | ready |
| 9 | Where each sampler went | τ=0.1 → op 19, τ=0.3 → 16, τ=0.5 → 15, window → 19–20 (A: 17 / 14 / 11). The rule's shape survives the fix; where it stops does not | §7 | staircase, B solid, A faded | rebuild |
| 10 | **Every climber doubles the band; none is best** | Window 120, τ=0.1 115, τ=0.3 109: a tie (they span 11; A's τ=0.1 seeds span 3). The tie holds in A too: window 96 vs τ=0.1 94. τ=0.5 88, fixed band 59. Our sampler does not win; climbing to op 16 does | §2 | bars per arm, NF part marked | ready |
| 11 | **Reach comes from the first ~30 training steps on hard levels; after that it flattens** | x = training steps spent on op ≥ 15. Column B: 0 steps (fixed band) → 59 newly solved; 18 (τ=0.5) → 88; 31 (uniform 2–20) → 101; 85–88 (τ=0.3, window, τ=0.1) → 109–120. The first 31 steps add 42 problems; the next ~55 add 8 to 19. The three-way tie on slide 10 is the flat part. Holds in both columns and for every arm, uniform included (rank correlation +0.94 over 6 arms in B, +0.85 over 8 in A). "Highest level trained" does not: uniform touches op 20 and solves 101. Column A: 0 → 48, 10 (bandit) → 41, 31 (uniform) → 77, 43 (control) → 88, 83–84 (window, τ=0.1) → 94–96 | §3 | newly solved vs steps at op ≥ 15, B solid and A faded, the three tied arms labelled on the flat part; control B added at ~20:15 | ready; control at 20:15 |
| 12 | **τ=0.3 vs τ=0.1: depth alone costs reliability** | Same reward, same compute. τ=0.3 stops at op 16 and spends 85 steps on op 15–17 (like τ=0.1 in A); medium cost −2.6. τ=0.1 climbs to op 19 and spends only 31 steps on op 15–17; medium cost −8.3. τ=0.1 gains +6 problems. Replicates in A: window A (op 19–20) vs τ=0.1 A (op 17), same reach (96 vs 94), medium normal-problem cost −8.3 vs −3.4 | §4 | reliability gain per level, τ=0.3 B vs τ=0.1 B (τ=0.1 A faded) | ready; checkpoint trajectory at ~14:00 |
| 13 | **Where a level learns fastest** (replaces old 9) | A level improves fastest at about 40% of where it levels off, in both columns. Correctly graded that is p ≈ 0.23–0.27, inside τ=0.3's band; levels level off at 0.86 (op 11) down to 0.57 (op 14) | §8 | rate vs p, B | op 11–14 ready; op 15+ at 16:30 / 19:00 |
| 14 | Range vs climb | Column-B split of τ=0.1's gain: harder problems at all / the right range / the climb (A: 64 / 18 / 18) | §9 | stacked bar, B with A beside | 19:00 |
| 15 | The cost, and what is next | Climbing past op 16 costs up to 9 points of medium reliability for +6 to +11 hard problems. January: more seeds; τ = 0.15 / 0.2; a climb that keeps earlier levels in the batch; longer runs; the bandit fix and the bandit in B | §4 | – | ready |

**Backup:** bandit (column A only; old slide 10); "room to improve": τ=0.1 vs uniform 2–20 on op 18–20 (44 vs 33 newly solved);
stall law in both columns (§7); every arm A vs B (§6); the fixed grader is incomplete (equation pass@1 0.124 vs
final-answer accuracy 0.439 on hard); arm parity and pinning; easy-set reliability.

**Cut from the old deck:** old slide 8 (τ=0.5 "40% of problems teach something → 0 new"); old slide 9 (levels
plateau at 0.35–0.58, τ=0.5 targets the ceiling); old slide 12A's column-A decomposition (replaced by slide 14);
old slide 13A's column-A cost numbers.

**Timing.** 15 slides against the old 13, at 10 minutes. To get to 13: merge 6 into 5, and 7 into 9.
