# Open items for Acar and Turan (final report; updated 2026-12-31 after Acar's answers)

Blue [ACAR] marks in `report/final_report.pdf` are the items still open. No red [GAP] mark remains.

## Still open (waiting on Acar and Turan)

1. **Contributions** (Acknowledgements, page 8). Placeholder kept, for Acar and Turan to write together. The blue
   note in the PDF says the commit-based draft misses all work outside the repository: the report writing in
   Overleaf, the mid-demo deck, the meetings.
2. **AI-assistant disclosure** (same paragraph). Neither the course's public pages (course page, project page,
   presentations page, lectures page; read 2026-12-31) nor the report template states an AI-use policy; KUHub Learn
   needs a login and was not checked. So, per Acar's instruction, the sentence is drafted, marked [draft, to
   confirm], and waits for Acar:
   > "We wrote most of our code and analysis scripts, and drafted this report, with an AI coding assistant (Claude
   > Code, by Anthropic), as our commit history records; we take full responsibility for the content."
   Basis: on 2026-12-31, 93 of Acar's 95 non-merge commits on main carry a Claude co-author line (the two without are
   the initial commit and the project brief); Turan's 4 carry none.
3. **"We thank ..."** Drafted: "We thank our instructor, Aykut Erdem, and our teaching assistant(s) ... for their
   feedback." The course page lists two TAs, Hakan Capuk and Umut Melanlioglu (spelled there without Turkish
   letters). Confirm which TA(s) and the spelling.
4. **Author block and order** (unchanged from the proposal: Turan first, equal contribution, Acar corresponding).
   Acar decides with Turan.

## Decided 2026-12-31 (done)

- **Op-16 dip** (item 4): approved CPU count run (`eval/op16_dip_count.py`). The old caption's counts reproduce
  exactly: 6 of op 16's 20 normal problems pass through a value above 100 in their gold solution (no arm of Table 1
  solves 5 of them) against 3 of 18 at op 17; without such problems the ten arms average 83.6% at op 16 and 84.0% at
  op 17 (63.5% and 74.4% with them). The sentence is back in Figure 2's caption with its source.
- **Figure 2** (item 5): with all three bandits the old bandit's dotted line reads clearly, but the uncapped bandit's
  dashed line disappears among the op 16-20 lines at column width. So, per Acar's rule, the body keeps the capped
  bandit only and the caption points to the new Appendix C (Figure 6, all three bandits).
- **Table 2** (item 6): seed 0 in every column; the caption now says so ("Every column is seed 0, including the
  capped bandit and τ=0.1, whose three-seed results are in Table 1"). The §5.3 text still quotes the three-seed
  hard-normal gains (+22.9 vs. +15.5), labelled "over three seeds"; delete that clause if it should go too.
- **The cap's 0.3** (item 7): the wording stands (both sets of peaks were in our notes; nothing records the
  reasoning; the fit is post hoc). Not softened.
- **Section title** (item 9): approved.
- **Docs rounding slip** (item 12): `docs/bandit_v2.md` now prints 95.6 (§8.1 table and §12.4).
- **Course page fact**: the project page says the Acknowledgements "do not count within the 8 pages limit". It says
  nothing about references or appendices (Acar's question to the instructor stands).

## Traced on 2026-12-31 (job A)

See `report/PROVENANCE.md`, "Traced only to a doc". Two values changed when traced to result files:
- Appendix A: 0.8% / 47% / 19.9% -> **0.7% / 47% / 19.8%** (exact 0.72 / 47.21 / 19.78% of 12,672 answers;
  `results/final_report/doc_trace.csv`). The old values came from a quick check at the time (commit 468cd62) whose
  denominator is not recorded.
- §5.2: the band's op-13 success 0.67 -> **0.66** (the committed figure `results/deck/s07_edge_above_band.pdf`,
  made from the band's sampler log before it was lost, prints 0.66; `docs/results_fixed_reward.md` printed 0.67).
Still doc-only: "2 of 200 vs 194" (Appendix A; its record is commit 468cd62's message, the generations are gone) and
τ=0.5's informative share 42.3% (§5.2; RFR, the sampler log is gone). OpenReview not checked (Acar: leave it).

## Presentation (Jan 12-14)

- Deck: `report/talk_jan14/talk_jan14.pptx` and `talk_jan14_slideNN.png` (19 slides: 13 for the talk, about 9:50 by
  the speaker notes, then 6 backup slides). Built from `docs/slides_jan14_outline.md` with the capped bandit first
  (title slide headline) and the grader last (slide 13, after the takeaway). Open: who presents which slides.
