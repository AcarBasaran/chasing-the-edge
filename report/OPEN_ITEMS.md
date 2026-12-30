# Open items for Acar and Turan (final report, state of 2026-12-31 morning)

Answer in one pass; each item names the sentence it belongs to. Blue [ACAR] and red [GAP] marks in
`report/final_report.pdf` are items 1-4.

## A. Marked in the PDF

1. **Contributions** (Acknowledgements, page 8). Drafted from `git log` only; work outside the repository (Overleaf
   writing, slides, meetings) is not in it. Confirm or correct:
   > "T. B. Yakarer implemented the look-ahead window sampler and its tests, the grader fix (the corrected parser, the
   > fixed reward, the renamed-solution check and its tests), a generator for the report's result tables, and tests of
   > the headline numbers and per-problem tables. E. A. Başaran built the remaining samplers and the mock harness, the
   > verl integration and the training pipeline, the evaluation harness and the base-model record, ran and analysed
   > the training runs (including the rebuilt bandits and the seeds), and made the commits to the report sources."
   Source: Turan's 4 commits are 07256bf (window), 8cdea1f (grader fix), b07f0bf (table generator), 27194f2 (tests);
   everything else is Acar's.
2. **AI-assistant disclosure** (same paragraph). Fact from the history: on 2026-12-30, 89 of Acar's 91 non-merge
   commits carried a Claude Code co-author line; Turan's 4 carry none. Decide whether and how the report states it,
   per course policy.
3. **"We thank ___."** Instructor/TA names, or delete the clause.
4. **Figure 2 caption, the op-16 dip** (page 4, red GAP). The submitted caption said "6 of its 20 problems involve
   numbers above 100 ... against 3 of 18 at op 17"; no file in the repo computes that, so it is out. Choose: (a)
   approve a CPU count over the test-set problems (minutes) and I put the sentence back with its source; or (b) drop it
   for good.

## B. Decisions that change the text (no mark in the PDF)

5. **Figure 2 shows the capped bandit only.** `eval/report_s15_success_by_level_bandits.py --bandits all` draws all
   three bandits; the uncapped bandit's line is lost among the op 16-20 lines at column width. Keep capped-only?
6. **Table 2 is seed 0 in every column.** Three-seed means for the capped bandit and τ=0.1 exist
   (`results/final_report/table2_columns.csv`); the text quotes the three-seed hard-normal gains (+22.9 vs. +15.5).
   Keep seed 0 (consistent with τ=0.3 and the window, which have one seed), or switch those two columns to means?
7. **Where the cap's 0.3 came from.** The claims check found that the corrected-grader peaks (op 13 at 0.27, op 14 at
   0.23) were in `docs/progress_report.md` §6.6 from 2026-11-28, two weeks before the cap, and that nothing from
   the time records how 0.3 was set. My note in `docs/bandit_v2.md` §13.0 item 8 ("from the column-A peaks, not read off
   this curve", written 2026-12-30) is marked corrected. The report now says the values were in our notes when the
   cap was set, that we have no record either set it, and that the fit is post hoc. If you remember how 0.3 was
   chosen, tell me and I will state it with a source.
8. **Your wording, kept, which a reviewer agent called overstated:**
   - "Rejected: the floor" (§5.4). The floor test is exploratory, seed 0, after the runs, not an ablation; the
     Limitations now say exactly that, and the heading stays "Rejected" as you asked ("do not soften it").
   - "Rejected: second-half concentration" (§5.4). Now scoped to what the timing shows: it cannot explain the capped
     bandit's lead over τ=0.1 (it may still slow τ=0.1).
   - "by itself" for the capped bandit (abstract, introduction, conclusion): supported by §12 for the capped bandit;
     the reviewer suggested "without a schedule", since the cap and the level range are set by hand.
   - "an earlier, independent ... pull request" (§3.1): the number check suggested dropping "independent"; you asked
     for it.
9. **Section title changed** from the plan's "Depth alone does not cost reliability" (C1) to "Reaching the hardest
   levels need not cost τ=0.1's reliability", because the capped bandit still costs 3.0 points and trained one to two
   levels below τ=0.1 in its second half (`docs/bandit_v2.md` §11.4). Same change in the abstract and the
   introduction. Confirm.
10. **References and appendices** (your question to the instructor). Body is 7.3 pages; the appendices are 1.5. If
    appendices count, delete from `\clearpage` / `\appendix` to the end and the body still fits.
11. **Author block** unchanged from the proposal: Turan first, equal contribution, Acar corresponding. Confirm for the
    final.
12. **Docs rounding slip**: `docs/bandit_v2.md` §8.1 and §12.4 print the capped seed 0's easy pass@1 as 95.7 (exact
    95.646). The report uses 95.2-95.6. Fix the doc, or leave the record as written?

## C. What I could not verify

- **Goal GAN (Florensa et al., 2018):** fields from its PMLR page; DBLP refused automated access; the bounds 0.1 / 0.9
  are from the arXiv v5 HTML (§4.1), since the PMLR PDF's text was unreadable to the fetch tool.
- **OpenReview** discussion of the paper: not checked (browser challenge), so "the authors have not acknowledged"
  rests on the repository, arXiv and the camera-ready.
- **Numbers traced only to a doc, not to a result table:** Appendix A's 0.8% / 47% / 19.9% and 2 vs. 194 of 200; the
  band's last-10-step success (0.86 / 0.79 / 0.67 / 0.57, its sampler log lost on 2026-12-23). See
  `report/PROVENANCE.md`, last two sections.
- **The rebuilt training pool** matches the original's size and level range (the gate's check); its contents were not
  compared problem by problem. Now stated in Limitations.

## D. Presentation (Jan 12-14)

- Outline: `docs/slides_jan14_outline.md` (12 slides, about 10 min, built around the rubric's weights: methodology
  30, results 20). Open: who presents which slides.
