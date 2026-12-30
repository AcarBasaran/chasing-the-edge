# Final presentation, 12-14 January 2027 (~10 minutes + 2 for questions). Built from docs/slides_jan14_outline.md
# with Acar's rules of 2026-12-31: capped bandit first, grader last in emphasis (slide 12; the talk ends on the
# takeaway, slide 13), no discovery claim, reach is a tie ("matches").
# Every number on a slide is in report/main.tex (or report/PROVENANCE.md); each slide's seed basis is in its notes.
# Figures: the four existing ones only (results/deck/s08, s02, s09, s13), no new plots.
#
# One layout spec, two renderers (as in report/ta_brief/deck/): this file writes talk_spec.json and draws the PNGs with
# matplotlib (DejaVu Sans, a little wider than Arial, so a PNG that fits means the .pptx fits); build_deck.js writes
# talk_jan14.pptx (Arial, editable) from the same JSON. The cluster has no LibreOffice, so the PNGs are not renders of
# the .pptx itself. This script also checks every text box and table cell for overflow and exits non-zero if any fails.
#   python deck_spec.py     -> talk_spec.json + talk_jan14_slideNN.png
#   node build_deck.js      -> talk_jan14.pptx
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DECK = REPO / "results/deck"
W, H = 13.333, 7.5

INK, MUTED, RULE = "1F2328", "57606A", "D0D7DE"
ACCENT = "6250D6"      # the capped bandit's colour in every figure
TINT = "EEECFB"        # light purple card
CARD = "F3F4F6"        # neutral card
GREEN = "13875F"       # tau=0.1 (darker than the figures' 1BAF7A so white text on it passes contrast)
GREEN_TXT = "0F7A55"
GREEN_LT = "CDEFE1"
BLUE = "2A78D6"        # the fixed band
GAUGE_BG = "E5E7EB"
DARK = "1E1B4B"        # title / takeaway / divider background
DARK_CARD = "312E81"
LAV = "C7C2F5"         # light text on DARK
WHITE = "FFFFFF"
GREY_TAG = "6B7280"


# ---- item constructors ---------------------------------------------------------------------------------------------
def T(x, y, w, h, text, size, bold=False, color=INK, align="left", valign="top", italic=False):
    return dict(type="text", x=x, y=y, w=w, h=h, text=text, size=size, bold=bold, color=color, align=align,
                valign=valign, italic=italic)


def F(x, y, w, h, runs, math, size, color=INK, align="left", valign="top"):
    """A formula: `runs` for PowerPoint (sup/sub/italic per run), `math` (mathtext) for the PNG."""
    return dict(type="formula", x=x, y=y, w=w, h=h, runs=runs, math=math, size=size, color=color, align=align,
                valign=valign)


def R(x, y, w, h, fill, radius=0.0, line=None):
    return dict(type="rect", x=x, y=y, w=w, h=h, fill=fill, radius=radius, line=line)


def E(x, y, w, h, fill):
    return dict(type="ellipse", x=x, y=y, w=w, h=h, fill=fill)


def L(x1, y1, x2, y2, color=MUTED, width=1.5, arrow=True):
    return dict(type="line", x1=x1, y1=y1, x2=x2, y2=y2, color=color, width=width, arrow=arrow)


def I(path, x, y, w=None, h=None):
    from PIL import Image
    pw, ph = Image.open(path).size
    if w is None:
        w = h * pw / ph
    if h is None:
        h = w * ph / pw
    return dict(type="image", path=str(path), x=x, y=y, w=round(w, 3), h=round(h, 3))


def TITLE(s):
    return T(0.6, 0.36, 12.13, 1.0, s, 30, bold=True)


def PILL(x, y, kind, w=None, h=0.34, size=12):
    """Seed / verdict tag: the deck's one repeated motif."""
    spec = {"3": ("3 SEEDS", ACCENT, WHITE, None), "0": ("SEED 0", GAUGE_BG, INK, None),
            "fig0": ("FIGURE: SEED 0", GAUGE_BG, INK, None), "rej": ("REJECTED", GREY_TAG, WHITE, None),
            "open": ("OPEN", ACCENT, WHITE, None), "main": ("MAIN RESULT  ·  3 SEEDS", LAV, DARK, None)}
    if kind in spec:
        text, fill, color, line = spec[kind]
    else:
        text, fill, color, line = kind, GAUGE_BG, INK, None
    w = w or 0.13 + 0.105 * len(text) * size / 12
    return [R(x, y, w, h, fill, radius=h / 2, line=line),
            T(x, y, w, h, text, size, bold=True, color=color, align="center", valign="middle")]


def SQB(x, y, size=0.15, color=ACCENT):
    """Square bullet, vertically centred on a text line whose top is y (20 pt line ~ 0.33 in)."""
    return R(x, y, size, size, color, radius=0.02)


def BULLETS(x, y, w, lines, size=18, gap=0.22, color=INK, bullet=ACCENT):
    """Square-bullet list; each entry may contain '\n'. Returns (items, y_after)."""
    out = []
    line_h = size * 1.2 / 72
    for entry in lines:
        n = entry.count("\n") + 1
        out.append(SQB(x, y + line_h / 2 - 0.07, 0.14, bullet))
        out.append(T(x + 0.35, y, w - 0.35, n * line_h + 0.04, entry, size, color=color))
        y += n * line_h + gap
    return out, y


slides = []


def add(items, notes, section, dark=False, number=True):
    slides.append(dict(items=items, notes=notes, section=section, dark=dark, number=number))


# ==== 1. Title (capped bandit first) =================================================================================
s = [R(0, 0, W, H, DARK)]
s += [T(0.8, 0.75, 11.7, 0.4, "COMP550 final presentation  ·  Koç University  ·  January 2027", 16, color=LAV),
      T(0.8, 1.45, 11.7, 1.0, "Chasing the Edge", 54, bold=True, color=WHITE),
      T(0.8, 2.5, 11.7, 0.6, "Adaptive difficulty for RL on reasoning language models", 26, color=LAV)]
s += [R(0.8, 3.55, 11.73, 1.75, DARK_CARD, radius=0.14)]
s += PILL(1.15, 3.8, "main", w=2.75, size=12)
s += [T(1.15, 4.3, 11.25, 0.9,
        "A capped learning-progress bandit matches τ = 0.1's reach\nat about a third of its reliability cost.",
        24, bold=True, color=WHITE)]
s += [T(0.8, 5.95, 11.7, 0.45, "Turan Berke Yakarer  ·  Eren Acar Başaran   (equal contribution)", 20, color=WHITE),
      T(0.8, 6.45, 11.7, 0.4, "Department of Computer Engineering, Koç University", 16, color=LAV)]
add(s, section="Problem", dark=True, number=False, notes=(
    "[0:10] Open with the answer. We built a sampler that moves the training difficulty as the model learns; "
    "the capped bandit reaches as far as the deepest-climbing threshold sampler, tau = 0.1, and keeps more of its reliability. "
    "The rest of the talk is why that question matters, how we tested it, and what we still do not know.\n"
    "Numbers: none on the slide; the claim is the three-seed result of slide 8."))

# ==== 2. Why difficulty matters ======================================================================================
s = [TITLE("RL learns only from answers that disagree")]
s += [T(0.6, 1.5, 7.3, 0.4, "GRPO grades 6 answers per problem; reward 1 or 0", 18, color=MUTED)]
rows = [("all wrong", "000000", "no signal", MUTED, False), ("mixed", "100101", "learns", ACCENT, True),
        ("all right", "111111", "no signal", MUTED, False)]
for i, (lab, bits, verdict, vcol, vb) in enumerate(rows):
    y = 2.2 + i * 0.95
    s.append(T(0.6, y, 1.55, 0.6, lab, 18, valign="middle"))
    for j, b in enumerate(bits):
        x = 2.25 + j * 0.68
        s.append(R(x, y, 0.58, 0.6, ACCENT if b == "1" else CARD, radius=0.06))
        s.append(T(x, y, 0.58, 0.6, b, 20, bold=True, color=WHITE if b == "1" else MUTED, align="center",
                   valign="middle"))
    s.append(T(6.45, y, 1.5, 0.6, verdict, 20, bold=vb, color=vcol, valign="middle"))
s.append(F(0.6, 5.05, 7.3, 0.5,
           [dict(text="advantage  A"), dict(text="i", sub=True), dict(text=" = (r"), dict(text="i", sub=True),
            dict(text=" − mean r) / std r")],
           r"advantage  $A_i = (r_i - \mathrm{mean}\ r)\ /\ \mathrm{std}\ r$", 20))
s.append(T(0.6, 5.5, 7.3, 0.4, "identical rewards: every A = 0, nothing learned", 18, color=MUTED))
s += [R(8.35, 1.5, 4.38, 4.4, CARD, radius=0.14),
      T(8.7, 1.7, 3.85, 0.4, "Share of groups with signal", 17, bold=True),
      F(8.7, 2.2, 3.8, 0.5, [dict(text="φ(p) = 1 − p"), dict(text="6", sup=True), dict(text=" − (1 − p)"),
                             dict(text="6", sup=True)],
        r"$\varphi(p) = 1 - p^{6} - (1-p)^{6}$", 24),
      T(8.7, 2.85, 3.8, 0.7, "under 6%", 40, bold=True, color=ACCENT),
      T(8.7, 3.6, 3.8, 0.4, "at p = 0.01", 18),
      T(8.7, 4.15, 3.8, 0.7, "over 80%", 40, bold=True, color=ACCENT),
      T(8.7, 4.9, 3.8, 0.4, "for 0.3 ≤ p ≤ 0.7", 18),
      T(8.7, 5.4, 3.8, 0.35, "p: chance one answer is right", 14, color=MUTED)]
s += [R(0.6, 6.12, 12.13, 0.92, TINT, radius=0.12),
      T(0.9, 6.2, 11.6, 0.8,
        "Zhang et al. (2026): RL creates new ability only at the model's edge of competence.\n"
        "They fix that edge once, at op 11–14 (op = operations per problem, 2–20), for the whole run.", 16,
        valign="middle")]
add(s, section="Problem", notes=(
    "[0:45] GRPO normalises rewards within the 6 answers to a problem. If all six agree, every advantage is zero and "
    "the problem teaches nothing. phi(p) is the chance a group carries any signal: below 6% at p = 0.01, above 80% "
    "between 0.3 and 0.7, and symmetric, so problems that are too easy are as useless as problems that are too hard. "
    "That is the paper's finding in one curve: new ability comes only from the edge of competence. They pick op 11-14 "
    "once and train on it for the whole run.\n"
    "Numbers: none tied to a run (arithmetic on Eq. 2 with G = 6)."))

# ==== 3. The edge moves ==============================================================================================
s = [TITLE("The edge moves: half the band ends up past it")]
s += [T(0.6, 1.45, 10.0, 0.4, "The paper's fixed band, our run: training success over its last 10 steps", 18,
        color=MUTED)]
s += PILL(11.6, 1.47, "0", w=1.13)
vals = [("op 11", 0.86), ("op 12", 0.79), ("op 13", 0.66), ("op 14", 0.57)]
for i, (lab, v) in enumerate(vals):
    x = 0.6 + i * (2.86 + 0.23)
    s += [R(x, 2.1, 2.86, 2.45, CARD, radius=0.12),
          T(x + 0.3, 2.28, 2.3, 0.4, lab, 20, bold=True),
          T(x + 0.3, 2.75, 2.3, 0.95, f"{v:.2f}", 54, bold=True, color=BLUE),
          R(x + 0.3, 3.95, 2.26, 0.2, GAUGE_BG, radius=0.1),
          R(x + 0.3, 3.95, 2.26 * v, 0.2, BLUE, radius=0.1)]
s += [L(0.9, 4.78, 6.25, 4.78, color=INK, width=1.5, arrow=False),
      L(0.9, 4.68, 0.9, 4.78, color=INK, width=1.5, arrow=False),
      L(6.25, 4.68, 6.25, 4.78, color=INK, width=1.5, arrow=False),
      T(0.9, 4.88, 7.2, 0.4, "op 11–12: no gradient in 76–78% of their groups", 18, bold=True)]
s += [R(0.6, 5.6, 12.13, 1.3, TINT, radius=0.12),
      E(0.9, 5.83, 0.84, 0.84, ACCENT),
      T(0.9, 5.83, 0.84, 0.84, "?", 30, bold=True, color=WHITE, align="center", valign="middle"),
      T(2.0, 5.68, 10.5, 1.15,
        "Our question: does a sampler that follows the edge create\n"
        "more new ability, or only more reliability on what the model\ncan already do, and at what cost?", 19, bold=True,
        valign="middle")]
add(s, section="Problem", notes=(
    "[0:35] The edge moves. By the end of our fixed-band run (corrected grader), op 11 and 12 are solved most of the "
    "time, and 76-78% of their groups give no gradient: half the band is past the edge, while the levels above it "
    "have become learnable. So we ask: if a sampler follows the edge, does the model gain new ability, or only "
    "reliability on what it could already do, and what does it cost?\n"
    "Numbers: seed 0 (the band's run; values recorded before its sampler log was lost, see PROVENANCE)."))

# ==== 4. Related work ================================================================================================
s = [TITLE("Three lines of work we build on")]
cols = [
    ("Learning-progress\ncurricula", [("Graves et al. 2017", "a bandit over tasks, rewarded\nby learning progress"),
                                      ("Matiisen et al. 2020", "sample tasks by the absolute\nslope of their learning curve"),
                                      ("Florensa et al. 2018", "Goal GAN: train where success\nis between 0.1 and 0.9")],
     "Our bandits belong\nto this family"),
    ("Difficulty filtering\nfor RL on LLMs", [("Yu et al. 2025 (DAPO)", "drop groups whose rewards are\nall equal, then resample"),
                                             ("Bae et al.; Sun et al.", "keep problems of intermediate\naccuracy, online")],
     "Mostly aim at faster,\nsteadier training,\nnot at new ability"),
    ("Does RL teach\nanything new?", [("Yue et al. 2025", "RL mostly sharpens what the\nbase model can already do"),
                                     ("Zhang et al. 2026", "RL can create new ability\nat the edge of competence")],
     "Our setting and metric;\nwe move the difficulty"),
]
for i, (head, entries, foot) in enumerate(cols):
    x = 0.6 + i * (3.88 + 0.245)
    s += [R(x, 1.5, 3.88, 5.4, CARD, radius=0.14),
          E(x + 0.3, 1.75, 0.6, 0.6, ACCENT),
          T(x + 0.3, 1.75, 0.6, 0.6, str(i + 1), 20, bold=True, color=WHITE, align="center", valign="middle"),
          T(x + 1.1, 1.68, 2.65, 0.8, head, 17, bold=True)]
    y = 2.6
    for name, desc in entries:
        s += [T(x + 0.25, y, 3.45, 0.33, name, 16, bold=True),
              T(x + 0.25, y + 0.34, 3.45, 0.62, desc, 15)]
        y += 1.1
    s += [T(x + 0.25, 5.88, 3.45, 0.85, foot, 15, bold=True, color=ACCENT)]
add(s, section="Problem", notes=(
    "[0:35] Three lines of work. Learning-progress curricula: Graves et al. use a bandit rewarded by learning "
    "progress, Matiisen et al. sample by the absolute slope of the learning curve, and Goal GAN trains where success "
    "is between 0.1 and 0.9, the nearest relative of our cap. Difficulty filtering for RL on LLMs (DAPO, online "
    "filtering) keeps intermediate accuracy, but it aims at faster, steadier training, not problems the model could "
    "not solve before. And the debate on whether RL teaches anything new: Yue et al. say it mostly sharpens; Zhang "
    "et al. show it can teach at the edge, in the controlled setting we reuse.\n"
    "Numbers: 0.1 / 0.9 are Goal GAN's (external)."))

# ==== 5. Method: the one change ======================================================================================
s = [TITLE("We change one thing: the sampler")]
s += [I(DECK / "s08_method_overview_column.png", 0.6, 1.4, h=5.6)]
items, y = BULLETS(6.15, 1.55, 6.58, [
    "Same checkpoint, data, reward and GRPO\nsettings as the paper",
    "verl's training step is untouched: the sampler\nonly picks the problems of each batch",
    "Equal budget: 100 steps × 1,024 problems\n× 6 answers, one A40, 8–10 GPU-hours a run",
    "Anything a sampler spends measuring levels\ncomes out of that budget",
], size=18, gap=0.24)
s += items
s += [R(6.15, 5.0, 6.58, 1.95, TINT, radius=0.12),
      T(6.45, 5.12, 6.1, 0.4, "Ten arms, each trained the same way", 18, bold=True),
      T(6.45, 5.55, 6.1, 1.3,
        "fixed band  ·  uniform op 2–20\n"
        "range control (hindsight)  ·  look-ahead window\n"
        "threshold τ = 0.5, 0.3, 0.1\n"
        "old, uncapped and capped bandit", 16)]
add(s, section="Method", notes=(
    "[1:10] We keep everything of the paper's: the pretrained checkpoint, the data, the strict process reward, the "
    "GRPO settings. verl's step (generate, reward, update) is untouched. The only thing we change is the sampler, "
    "which reads the success rate per level from the batch it just trained on and sets the next batch's mix. "
    "The figure shows the five families: the paper's fixed band; uniform over all levels (and a range control, "
    "uniform over op 11-19, chosen in hindsight from tau = 0.1's run); threshold samplers that move one level when "
    "success leaves tau +- 0.1; a look-ahead window that moves as soon as the next level becomes learnable; and "
    "bandits. Every run gets the same budget, and any measuring comes out of it.\n"
    "Numbers: budget only (no seed). The capped bandit's strip in the figure is its measured allocation, steps "
    "50-99, seed 0."))

# ==== 6. The capped bandit ===========================================================================================
s = [TITLE("Capped bandit: learning progress, stop at 30%")]
steps = [("Split the batch", "over op 11–20: 90% by learned weights, 10% uniform,\n"
                             "so every level gets at least 1% of every batch"),
         ("Measure progress", "absolute slope of each level's success over the\n"
                              "last 5 steps (at least 64 answers), rescaled"),
         ("Cap", "reward 0 once a level's success reaches 0.3"),
         ("Update", "Hedge with fixed share, standard rates\nη = 0.43, α = 0.01, never tuned")]
STEP = 1.28
s += [R(0.45, 1.55 + 2 * STEP - 0.14, 7.25, 1.22, TINT, radius=0.12),
      L(0.98, 1.9, 0.98, 1.9 + 3 * STEP, color=RULE, width=3, arrow=False)]
for i, (head, body) in enumerate(steps):
    y = 1.55 + i * STEP
    hl = head == "Cap"
    s += [E(0.63, y, 0.7, 0.7, ACCENT if hl else INK),
          T(0.63, y, 0.7, 0.7, str(i + 1), 20, bold=True, color=WHITE, align="center", valign="middle"),
          T(1.6, y - 0.04, 6.0, 0.4, head, 20, bold=True, color=ACCENT if hl else INK),
          T(1.6, y + 0.36, 6.0, 0.62, body, 16)]
s += [T(1.6, 6.55, 6.0, 0.35, "every step, from the batch it just trained on (no probes)", 14, color=MUTED)]
s += [R(8.05, 1.5, 4.68, 2.45, TINT, radius=0.14),
      T(8.35, 1.65, 4.2, 0.4, "The cap", 20, bold=True, color=ACCENT),
      T(8.35, 2.15, 4.25, 1.7, "Fixed before any bandit run\nand never tuned. Nearest\n"
                              "relative: Goal GAN's 0.1–0.9\nsuccess band.", 18)]
s += [R(8.05, 4.2, 4.68, 2.7, CARD, radius=0.14),
      T(8.35, 4.35, 4.2, 0.4, "Why we rebuilt the bandit", 20, bold=True),
      T(8.35, 4.85, 4.25, 2.0, "Our proposal's ε-greedy bandit\nupdated its values 3 times in\n"
                              "100 steps, then locked on\nop 13–14 (backup slide).", 18)]
add(s, section="Method", notes=(
    "[1:15] The capped bandit, rebuilt after Graves et al. and Matiisen et al. Each step it splits the batch over the "
    "ten levels op 11-20: 90% by its weights, 10% uniform, so every level gets at least 1% and is measured on the "
    "batch it trains on, with no probes. A level's reward is the absolute slope of its success over the last 5 "
    "steps. The cap is one rule: a level whose success has reached 0.3 earns nothing, so the bandit stops paying for "
    "levels it has learned. The update is Hedge with fixed share at the standard rates. The cap and the rates were "
    "fixed before any bandit run and never tuned. Why rebuild: the proposal's epsilon-greedy bandit changed its "
    "values only at probe steps, three times in 100, and then locked on op 13-14.\n"
    "Numbers: design parameters (no seed); the old bandit's lock is seed 0."))

# ==== 7. Setup ===============================================================================================
s = [TITLE("Setup: two metrics, rules fixed in advance")]
for i, (name, body, foot) in enumerate([
        ("Reach", "hard problems (op 15–20, 204 in all) the base\nmodel never solved, solved at least once after",
         "the base model solves none of the 204"),
        ("Reliability", "pass@1 on medium problems (op 11–14, 800),\nthe paper's band",
         "cost = the band's 74.0% minus the arm's, in points")]):
    x = 0.6 + i * (5.94 + 0.25)
    s += [R(x, 1.5, 5.94, 2.3, CARD, radius=0.14),
          T(x + 0.32, 1.65, 5.3, 0.55, name, 28, bold=True, color=ACCENT),
          T(x + 0.32, 2.3, 5.5, 0.8, body, 17),
          T(x + 0.32, 3.2, 5.4, 0.4, foot, 15, color=MUTED)]
s += [T(0.6, 3.92, 12.1, 0.35, "128 samples per test problem at T = 0.7; pass@k with the unbiased estimator", 15,
        color=MUTED)]
s += [R(0.6, 4.42, 12.13, 2.5, TINT, radius=0.14),
      T(0.92, 4.55, 11.5, 0.4, "Decision rule for the seeds, committed before the runs", 20, bold=True)]
rule = [("MATCHES", "reach: the three-seed means differ by at most 8 problems"),
        ("HOLDS", "reliability: every capped seed above every τ = 0.1 seed (9 of 9 pairs; 1 in 20 by chance)"),
        ("ABOUT A THIRD", "the ratio of mean reliability costs lies in [0.29, 0.42)")]
for i, (tag, text) in enumerate(rule):
    y = 5.1 + i * 0.5
    s += PILL(0.92, y, tag, w=1.75, size=12)
    s += [T(2.9, y - 0.02, 9.7, 0.38, text, 16)]
add(s, section="Method", notes=(
    "[0:40] Two metrics, both from the paper. Reach: hard problems, op 15-20, that the base model never solved in 128 "
    "samples and a trained model solves at least once; the base model solves none of the 204, so every hard problem "
    "solved is newly solved. Reliability: pass@1 on medium problems, the paper's band; an arm's cost is how far it "
    "falls below the band's 74.0%. Every arm has seed 0; the capped bandit and tau = 0.1 have three seeds, judged by "
    "a rule we committed before the runs: reach matches within 8 problems; the reliability advantage holds only if "
    "all 9 seed pairs agree; and 'about a third' only inside a fixed window. For one-seed gaps, 8 problems or fewer "
    "is no difference.\n"
    "If asked: every result uses a corrected version of the paper's grader, explained on slide 12.\n"
    "Numbers: 74.0% is the band's seed 0; the rest are rules and test-set sizes (no seed)."))

# ==== 8. Headline (the capped bandit, first result) ==================================================================
s = [TITLE("Same reach as τ = 0.1, at about a third\nof its reliability cost")]
s += [E(0.6, 1.63, 0.2, 0.2, ACCENT), T(0.88, 1.55, 1.75, 0.36, "capped bandit", 15, bold=True, color=ACCENT),
      E(2.72, 1.63, 0.2, 0.2, GREEN), T(3.0, 1.55, 0.95, 0.36, "τ = 0.1", 15, bold=True, color=GREEN_TXT)]
s += PILL(4.05, 1.56, "3", w=1.15)
stats = [("117.7", "117.7", "reach: hard problems newly solved, of 204\n→ matches"),
         ("3.0", "7.9", "reliability cost, points (ratio 0.385)"),
         ("44.3", "44.7", "newly solved at op 18–20, the hardest levels")]
for i, (a, b, lab) in enumerate(stats):
    y = 2.2 + i * 1.22
    s += [T(0.6, y, 1.55, 0.6, a, 32, bold=True, color=ACCENT),
          T(2.15, y + 0.12, 0.55, 0.45, "vs", 18, color=MUTED, align="center"),
          T(2.7, y, 1.55, 0.6, b, 32, bold=True, color=GREEN_TXT),
          T(0.6, y + 0.58, 4.7, 0.62, lab, 15, color=MUTED)]
y = 2.2 + 3 * 1.22
s += [T(0.6, y, 2.0, 0.6, "9 of 9", 32, bold=True, color=ACCENT),
      T(0.6, y + 0.58, 4.6, 0.62, "seed pairs in which the capped bandit\nis more reliable", 15, color=MUTED)]
s += [I(DECK / "s02_reach_vs_reliability_bandits_slide.png", 5.45, 1.62, w=7.28)]
s += PILL(5.45, 6.55, "fig0", w=1.85)
s += [T(7.45, 6.53, 5.3, 0.4, "every arm, one run; up and right is better", 15, color=MUTED)]
add(s, section="Results", notes=(
    "[1:25] The headline, over three seeds. Reach matches exactly: 117.7 hard problems newly solved for both arms "
    "(capped 121 / 117 / 115, tau = 0.1 115 / 120 / 118), against 59 for one run of the paper's band. At the hardest "
    "levels they are level too, 44.3 vs 44.7. But the capped bandit keeps more reliability in every one of the 9 seed "
    "pairs: its cost is 3.0 points against 7.9, a ratio of 0.385, inside our pre-set 'about a third' window. The "
    "scatter shows seed 0 of every arm: the capped bandit sits with tau = 0.1 and the window on reach, but near "
    "tau = 0.3 on reliability. Say 'matches', never 'beats': the reach difference is zero.\n"
    "Numbers: left column three-seed means (rule of slide 7); figure seed 0."))

# ==== 9. Where they trained ==========================================================================================
s = [TITLE("Where samplers trained, and what predicts reach")]
s += [I(DECK / "s09_staircase_bandits_column.png", 0.6, 1.38, h=5.3)]
s += PILL(0.6, 6.72, "fig0", w=1.85)
claims = [("3", "The capped bandit climbed in every seed: end levels\n"
                "op 18 / 17 / 19; its busiest level stayed outside\nop 11–14 after step 25"),
          ("0", "The old bandit locked on op 13–14;\nthe uncapped bandit drifted back to op 13"),
          ("0", "Reach tracks how much training is at op 15+:\nSpearman +0.84 over ten arms"),
          ("0", "Not the informative share: old vs capped bandit\n29.3% vs 31.5% of groups, reach 66 vs 121"),
          ("0", "Climbing gets there sooner: at step 25, τ = 0.1\nhad 73 newly solved, the range control 47")]
for i, (k, text) in enumerate(claims):
    y = 1.55 + i * 1.05 + (0.25 if i else 0)
    s += PILL(5.3, y + 0.08, k, w=1.15)
    s += [T(6.65, y, 6.08, 0.85, text, 16)]
add(s, section="Results", notes=(
    "[0:55] Where they went. Top panel: lower tau climbs higher; the band never leaves op 11-14. Below, the bandits "
    "(median and interquartile range of each batch): the old bandit locks on op 13-14, the uncapped bandit spreads "
    "and drifts back to op 13, the capped bandit climbs to op 17-20. That climb held in all three seeds. Across ten "
    "arms, reach tracks how much training lands at op 15+ (Spearman +0.84), not the share of informative gradient: "
    "the old and capped bandits have nearly the same share and newly solve 66 vs 121. And the climb gets there "
    "sooner than the range alone: at step 25, tau = 0.1 had 73 against the hindsight range control's 47.\n"
    "Numbers: first line three seeds; everything else and the figure seed 0."))

# ==== 10. Mechanism ==================================================================================================
s = [TITLE("Why it keeps reliability: built early, cause open")]
s += [T(0.6, 1.45, 5.0, 0.4, "Built early", 20, bold=True)]
s += PILL(2.5, 1.52, "0", w=1.13)
for i, (stp, v) in enumerate([("step 25", "12.2"), ("step 50", "9.3"), ("step 75", "7.2"), ("step 100", "5.5")]):
    x = 0.6 + i * (1.5 + 0.17)
    s += [R(x, 2.0, 1.5, 1.05, TINT if i == 0 else CARD, radius=0.1),
          T(x, 2.05, 1.5, 0.55, v, 26, bold=True, color=ACCENT if i == 0 else INK, align="center"),
          T(x, 2.6, 1.5, 0.35, stp, 14, color=MUTED, align="center")]
s += [T(0.6, 3.12, 6.6, 0.35, "lead over τ = 0.1 in medium pass@1, points", 15, color=MUTED)]
expl = [("rej", "The floor: τ = 0.1's medium pass@1 rose\n(55.7 → 65.7%) after it left op 11–14;\n"
                "τ = 0.3 left too, same cost (2.6 vs 2.8)"),
        ("rej", "Second-half concentration: the lead\nwas already there at step 25"),
        ("open", "Early allocation: 65% vs 48% of prompts\non op 11–14 in steps 0–24;\nop 12 does not fit")]
y = 3.7
for k, text in expl:
    n = text.count("\n") + 1
    s += PILL(0.6, y + 0.04, k, w=1.3)
    s += [T(2.05, y, 5.45, 0.3 * n + 0.1, text, 16)]
    y += 0.3 * n + 0.32
s += [I(DECK / "s13_where_levels_learn_bandits_column.png", 7.75, 1.5, w=4.98)]
s += PILL(7.75, 5.42, "fig0", w=1.85)
s += [T(7.75, 5.85, 4.98, 0.85, "Where op 13 and 14 learn fastest. Any\nfit between the cap and these peaks\nis post hoc.",
        15, color=MUTED)]
add(s, section="Results", notes=(
    "[1:00] Why does it keep reliability? First, the advantage is built early: in seed 0 the capped bandit's lead "
    "over tau = 0.1 on medium pass@1 was 12.2 points at step 25 and shrank to 5.5 by step 100. Two explanations fail. "
    "The floor: tau = 0.1 left op 11-14 early and its reliability still rose, from 55.7 to 65.7%; tau = 0.3 also left "
    "and costs the same as the capped bandit. Second-half concentration: the lead was there at step 25, before "
    "either arm's second half. Open: the early allocation, 65% vs 48% of prompts on op 11-14 in the first quarter; "
    "op 12 does not fit it. The figure: under the corrected grader the band's op 14 learns fastest at success 0.23, "
    "and op 13's 0.27 is its first measurable step. Those values were in our notes when the cap was set, but nothing "
    "records how 0.3 was chosen, so the fit is post hoc and we draw nothing from it. Do NOT present the floor as "
    "the reason.\n"
    "Numbers: all seed 0."))

# ==== 11. Limitations and next step ==================================================================================
s = [TITLE("Limitations, and the next experiment")]
s += [T(0.6, 1.5, 5.4, 0.45, "Limitations", 22, bold=True)]
items, _ = BULLETS(0.6, 2.1, 5.5, [
    "Three seeds for two arms only; every\nother comparison is one run",
    "One model, one task family, 100-step\nruns (half the paper's length)",
    "Untuned bandit rates: one configuration",
    "Training pool rebuilt after a storage loss:\nsame size, contents not compared",
    "How deep an arm trains is confounded\nwith which sampler it is",
], size=16, gap=0.2, bullet=GREY_TAG)
s += items
s += [R(6.45, 1.5, 6.28, 5.42, CARD, radius=0.14),
      T(6.75, 1.62, 5.8, 0.45, "Next: replay the first quarter", 22, bold=True, color=ACCENT),
      T(6.75, 2.1, 5.8, 0.4, "an open-loop sampler replays logged allocations", 15, color=MUTED),
      T(7.45, 2.55, 2.42, 0.3, "first quarter", 13, color=MUTED, align="center"),
      T(9.95, 2.55, 2.55, 0.3, "steps 26–99", 13, color=MUTED, align="center")]
variants = [("a", ("capped bandit's\nfirst quarter", ACCENT, WHITE), ("τ = 0.1's\nsteps 26–99", GREEN, WHITE)),
            ("b", ("op 11–14 practice,\none level at a time", GREEN_LT, INK), ("τ = 0.1's\nsteps 26–99", GREEN, WHITE)),
            ("c", ("τ = 0.1's\nfirst quarter", GREEN, WHITE), ("capped bandit's\nlater allocation", ACCENT, WHITE))]
for i, (lab, seg1, seg2) in enumerate(variants):
    y = 2.95 + i * 0.95
    s += [E(6.75, y + 0.14, 0.5, 0.5, INK),
          T(6.75, y + 0.14, 0.5, 0.5, lab, 16, bold=True, color=WHITE, align="center", valign="middle"),
          R(7.45, y, 2.42, 0.78, seg1[1], radius=0.06),
          T(7.45, y, 2.42, 0.78, seg1[0], 14, bold=True, color=seg1[2], align="center", valign="middle"),
          R(9.95, y, 2.55, 0.78, seg2[1], radius=0.06),
          T(9.95, y, 2.55, 0.78, seg2[0], 14, bold=True, color=seg2[2], align="center", valign="middle")]
s += [T(6.75, 5.85, 5.8, 0.62, "Is the first quarter sufficient (a)? Does its form\nmatter (b vs a)? Is it necessary (c)?",
        15),
      T(6.75, 6.47, 5.8, 0.36, "≈ 11 GPU-hours per variant per seed; not run", 15, bold=True)]
add(s, section="Wrap-up", notes=(
    "[0:35] Limitations: only the headline pair has three seeds; one model, one task family, 100-step runs; the "
    "bandit is one untuned configuration; the training pool was rebuilt after a storage loss and checked only for "
    "size and levels; and depth is confounded with sampler. The next experiment tests the open candidate: replay "
    "logged allocations open-loop. (a) and (b) hold tau = 0.1's second half fixed and swap in the capped bandit's "
    "first quarter, or the same op 11-14 practice in tau = 0.1's one-level form; (c) is the converse. About 11 "
    "GPU-hours per variant per seed; designed, not run.\n"
    "Numbers: none tied to a run."))

# ==== 12. The grader (last in emphasis; the talk ends on the takeaway) ==================================================
s = [TITLE("A note on the grader")]
boxes = [("The paper's criterion (App. D)", "each step's parents must equal the reference's,\n"
                                            "read “from the variables it uses”", CARD, INK),
         ("Their repository's parser (l. 374, ab728f0)",
          "counts every letter that matches a variable name,\nincluding letters in the English sentence that closes\n"
          "an equation-style solution, so a correct one can fail", CARD, INK),
         ("Our fix: count only standalone single letters",
          "all our main results use it, in reward and evaluation", TINT, ACCENT)]
y = 1.5
for i, (head, body, fill, hc) in enumerate(boxes):
    n = body.count("\n") + 1
    h = 0.55 + 0.3 * n + 0.15
    s += [R(0.6, y, 7.15, h, fill, radius=0.12),
          T(0.9, y + 0.12, 6.7, 0.4, head, 17, bold=True, color=hc),
          T(0.9, y + 0.52, 6.7, 0.3 * n + 0.1, body, 15)]
    if i < 2:
        s += [L(4.17, y + h + 0.03, 4.17, y + h + 0.27, color=MUTED, width=2)]
    y += h + 0.3
s += [R(8.05, 1.5, 4.68, 5.42, CARD, radius=0.14),
      T(8.35, 1.65, 4.2, 0.4, "Why it matters", 18, bold=True),
      T(8.35, 2.08, 4.2, 1.55, "The same parser computes the\ntraining reward in 49 of the paper's\n"
                               "59 RL configs: models trained with\nthe fix differ, not only their grades", 15),
      T(8.35, 3.82, 4.2, 0.4, "An earlier, independent report", 17, bold=True),
      T(8.35, 4.25, 4.2, 1.55, "the unmerged upstream pull\nrequest #6. Its fix differs (it\n"
                               "deletes the closing sentence) and\nits metrics are not comparable", 15),
      T(8.35, 6.0, 4.2, 0.7, "Validation and the reproduction with\nthe paper's grader: backup slides", 14,
        color=MUTED)]
add(s, section="Wrap-up", notes=(
    "[0:30] One note on the grader, because every number in this talk depends on it. The paper's criterion reads a "
    "step's dependencies from the variables it uses, but the parser in their repository counts every letter that "
    "matches a variable name, including letters inside the English sentence that closes equation-style solutions, "
    "so a correct solution can fail when its variable names differ from the reference's. We count only standalone "
    "single letters. The same parser computes the training reward in 49 of their 59 RL configurations, so models "
    "trained with the fix differ from theirs. An earlier, independent report of this is the unmerged upstream pull "
    "request #6; its fix differs and its numbers are not comparable. Never say we found it first.\n"
    "Numbers: none tied to a run (code and configs at commit ab728f0)."))

# ==== 13. Takeaway (the talk ends here) =============================================================================
s = [R(0, 0, W, H, DARK)]
s += [T(0.8, 0.9, 11.7, 0.45, "Takeaway", 20, bold=True, color=LAV),
      T(0.8, 1.5, 11.7, 0.8, "The edge moves, and a sampler can follow it.", 32, bold=True, color=WHITE),
      T(0.8, 2.55, 11.7, 1.0, "A capped learning-progress bandit matches τ = 0.1's reach at about\n"
                              "a third of its reliability cost, over three seeds.", 24, color=WHITE)]
for i, (big, lab) in enumerate([("117.7 vs 117.7", "reach, newly solved"),
                                ("3.0 vs 7.9", "reliability cost, points"),
                                ("9 of 9", "seed pairs in its favour")]):
    x = 0.8 + i * (3.78 + 0.2)
    s += [R(x, 3.95, 3.78, 1.45, DARK_CARD, radius=0.12),
          T(x + 0.3, 4.08, 3.3, 0.6, big, 28, bold=True, color=WHITE),
          T(x + 0.3, 4.75, 3.3, 0.5, lab, 15, color=LAV)]
s += [T(0.8, 5.85, 11.7, 0.9, "Why it keeps reliability is open: built early, two explanations rejected,\n"
                              "and a replay experiment designed to test the third.", 20, color=LAV)]
add(s, section="Wrap-up", dark=True, notes=(
    "[0:15] The edge moves, and a sampler can follow it. The capped bandit finds the hard levels by itself, matches "
    "tau = 0.1's reach and pays about a third of its reliability cost, over three seeds. Why it pays less is open; "
    "the replay would test it.\n"
    "Numbers: three-seed (slide 8)."))

# ==== Backup =========================================================================================================
s = [R(0, 0, W, H, DARK), T(0.8, 2.9, 11.7, 1.0, "Backup", 54, bold=True, color=WHITE),
     T(0.8, 4.0, 11.7, 0.5, "Main results table  ·  reliability by level  ·  the old bandit  ·  the grader", 20,
       color=LAV)]
add(s, section="Backup", dark=True, number=False, notes="Backup slides for questions.")

# B1 main results
s = [TITLE("Backup: main results, every arm")]
head = ["arm", "seeds", "where it trained", "reach", "op 18–20", "hard pass@1", "reliability cost"]
rows = [("fixed band (paper)", "1", "op 11–14, fixed", "59", "8", "0.167", "–"),
        ("uniform", "1", "op 2–20", "101", "33", "0.271", "4.2"),
        ("range control", "1", "op 11–19 (hindsight)", "113", "44", "0.314", "0.9"),
        ("threshold τ = 0.5", "1", "11 → 15", "88", "16", "0.260", "1.9"),
        ("threshold τ = 0.3", "1", "11 → 16", "109", "32", "0.321", "2.6"),
        ("threshold τ = 0.1", "1", "11 → 19", "115", "44", "0.278", "8.3"),
        ("look-ahead window", "1", "11 → 19–20", "120", "46", "0.284", "8.9"),
        ("old bandit", "1", "locks on 13–14", "66", "10", "0.187", "0.4"),
        ("uncapped bandit", "1", "spreads, ends at 13", "114", "39", "0.318", "0.4"),
        ("capped bandit", "1", "climbs, ends at 18", "121", "48", "0.334", "2.8"),
        ("threshold τ = 0.1", "3", "ends at 19 / 19 / 19", "117.7 (115–120)", "44.7", "0.290", "7.9 (7.1–8.3)"),
        ("capped bandit", "3", "ends at 18 / 17 / 19", "117.7 (115–121)", "44.3", "0.337", "3.0 (2.8–3.2)")]
s.append(dict(type="table", x=0.6, y=1.45, colW=[2.55, 0.85, 2.53, 2.05, 1.15, 1.42, 1.58], headH=0.5, rowH=0.36,
              head=head, rows=[list(r) for r in rows], hl=[i for i, r in enumerate(rows) if r[0] == "capped bandit"],
              divider_after=9, size=14, head_size=13))
s += [T(0.6, 6.32, 12.13, 0.62, "Seeds: 1 = seed 0; 3 = mean (range) of three seeds. Reach: hard problems newly "
                                "solved, of 204. Reliability cost: the band's\nmedium pass@1 (74.0%) minus the arm's, "
                                "in points. One-seed reach gaps of 8 or fewer are no difference.", 13, color=MUTED)]
add(s, section="Backup", notes="Report Table 1. Seed 0 rows and three-seed rows as marked in the seeds column.")

# B2 reliability by level
s = [TITLE("Backup: reliability against the band, seed 0")]
head = ["points of pass@1 vs fixed band", "τ = 0.3", "τ = 0.1", "window", "capped"]
rows = [("end level", "16", "19", "19–20", "18"),
        ("training on op 11–14 / 15–17 / 18–20", "15/85/0", "12/31/57", "14/17/69", "20/50/30"),
        ("medium", "−2.6", "−8.3", "−8.9", "−2.8"),
        ("medium, normal problems", "−2.5", "−8.6", "−9.5", "−2.8"),
        ("hard, normal problems", "+22.3", "+13.5", "+14.7", "+22.4"),
        ("    at op 15", "+10.7", "−3.4", "−8.2", "+6.8"),
        ("    at op 16", "+28.6", "+4.8", "+6.1", "+24.0"),
        ("    at op 17", "+45.1", "+32.7", "+38.9", "+47.1"),
        ("easy", "−1.1", "−2.4", "−2.6", "−1.0")]
s.append(dict(type="table", x=0.6, y=1.5, colW=[4.6, 1.85, 1.85, 1.85, 1.85], headH=0.52, rowH=0.44, head=head,
              rows=[list(r) for r in rows], hl=[], hl_col=4, divider_after=1, size=15, head_size=14))
s += [T(0.6, 6.15, 12.13, 0.8, "Training: steps on op 11–14 / 15–17 / 18–20; for the capped bandit, its prompts "
                               "there as a share of the run × 100.\nEvery column is seed 0; the three-seed results are in the "
                               "main table.", 13, color=MUTED)]
add(s, section="Backup", notes="Report Table 2, seed 0 in every column, including the capped bandit and tau=0.1. "
                               "Do not quote three-seed numbers on this slide (Acar, 2026-12-31).")

# B3 old bandit
s = [TITLE("Backup: why the old bandit locked")]
items, _ = BULLETS(0.6, 1.6, 7.4, [
    "Values change only at its probes: 3 updates in 100 steps",
    "Steps 0–24: uniform over op 2–20 (all values start equal)",
    "Then about 90% of every batch to the argmax level,\non value gaps of about 0.01, inside the ±0.06–0.09\n"
    "noise of its probes",
    "Probes were ordinary training prompts, 0.3% of the total",
    "Self-reward, exploratory: in the uncapped bandit, levels with\nmore prompts had larger slopes over steps 10–49 "
    "(+0.52),\nnot over steps 50–99 (−0.11)",
], size=17, gap=0.26)
s += items
s += [R(8.4, 1.5, 4.33, 5.4, CARD, radius=0.14)]
s += PILL(8.7, 1.72, "0", w=1.13)
s += [T(8.7, 2.2, 3.8, 0.6, "3.3%", 36, bold=True, color=ACCENT),
      T(8.7, 2.85, 3.8, 0.62, "of its prompts at op 15+\nover steps 50–99", 15, color=MUTED),
      T(8.7, 3.65, 3.8, 0.6, "66 vs 59", 36, bold=True, color=ACCENT),
      T(8.7, 4.3, 3.8, 0.62, "reach, against the\nfixed band", 15, color=MUTED)]
s += PILL(8.7, 5.15, "PAPER'S GRADER · 3 SEEDS", w=3.05, size=11)
s += [T(8.7, 5.6, 3.8, 1.2, "reach 40.7 vs the band's 48:\nwithin the noise rule", 15, color=MUTED)]
add(s, section="Backup", notes=(
    "Seed 0 for the left column's mechanics and the 3.3% / 66; the 40.7 vs 48 is the old bandit's three-seed mean "
    "with the paper's grader (column A)."))

# B4 grader validation
s = [TITLE("Backup: grader validation")]
s += [T(0.6, 1.45, 12.13, 0.7, "5,716 gold solutions with their variables consistently renamed (still fully correct). "
                               "Pass rate (%) of the\nequation-problem ones, by op; normal problems score 100% under "
                               "both parsers at every op.", 16)]
head = ["op"] + [str(k) for k in range(2, 21)]
paper = ["100", "100", "100", "94.2", "87.5", "68.8", "50.0", "56.2", "29.2", "22.8", "25.8", "26.0", "18.0", "6.7",
         "3.6", "1.6", "8.8", "3.9", "2.8"]
s.append(dict(type="table", x=0.6, y=2.45, colW=[1.79] + [0.543] * 19, headH=0.45, rowH=0.48, head=head,
              rows=[["paper's"] + paper, ["fixed"] + ["100"] * 19], hl=[1], divider_after=-1, size=14,
              head_size=13))
s += [R(0.6, 4.25, 5.9, 2.2, CARD, radius=0.14),
      T(0.9, 4.4, 5.4, 0.7, "2 vs 194", 36, bold=True, color=ACCENT),
      T(0.9, 5.1, 5.4, 1.2, "of 200 correct equation answers given\ncredit by the paper's training reward\n"
                            "vs the fixed reward", 15, color=MUTED),
      R(6.83, 4.25, 5.9, 2.2, CARD, radius=0.14),
      T(7.13, 4.4, 5.4, 0.4, "The fix is incomplete", 18, bold=True),
      T(7.13, 4.88, 5.4, 1.9, "Under the fixed parser the band's\nequation pass@1 on the hard set is 0.124,\n"
                              "against an equation final-answer\naccuracy of 0.439: a gap we have not traced.", 15)]
add(s, section="Backup", notes="Report Appendix A, Table A1 (no seed: gold solutions). 2 vs 194 traces to a doc "
                               "(results_fixed_reward.md), not a table; 0.124 / 0.439 are the band's (seed 0).")

# B5 reproduction
s = [TITLE("Backup: reproduction with the paper's grader")]
items, _ = BULLETS(0.6, 1.6, 12.1, [
    "Base checkpoint: all 32 of the paper's base-model numbers within six points",
    "Our fixed band (seed 0) vs the paper's released RL checkpoint: medium pass@1 49.2 vs 49.4,\n"
    "hard pass@128 23.5 vs 23.5, and 48 of 204 hard problems newly solved for both",
    "The 1,024-token answer limit is not binding: 95% of correct solutions stay under 440 tokens",
    "Leads on normal hard problems survive the fix: τ = 0.1 +36 (paper's grader) and +35 (fixed);\n"
    "the window +38 and +39",
    "What the fix changed: with the paper's grader τ = 0.3 and τ = 0.5 stopped at op 14 and op 11;\n"
    "with the fixed grader τ = 0.3 newly solves 109 against the band's 59",
], size=17, gap=0.3)
s += items
add(s, section="Backup", notes="Report Appendix B. Seed 0 throughout, column A unless marked fixed.")

# ---- write the JSON --------------------------------------------------------------------------------------------------
spec = dict(W=W, H=H, slides=slides, font_pptx="Arial", colors=dict(INK=INK, MUTED=MUTED, ACCENT=ACCENT, TINT=TINT,
                                                                   RULE=RULE, DARK=DARK))
(HERE / "talk_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))

# ---- PNG renderer + overflow check -----------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse
from PIL import Image

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"
DPI = 150
hexc = lambda h: "#" + h
problems = []


def check_fit(fig, art, it, n, what):
    r = fig.canvas.get_renderer()
    bb = art.get_window_extent(renderer=r)
    w_in, h_in = bb.width / DPI, bb.height / DPI
    if w_in > it["w"] + 0.02 or h_in > it["h"] + 0.06:
        problems.append(f"slide {n}: {what} {w_in:.2f}x{h_in:.2f} in > box {it['w']:.2f}x{it['h']:.2f}: "
                        f"{str(it.get('text', it.get('math', '')))[:50]!r}")
    x0 = bb.x0 / DPI
    x1 = bb.x1 / DPI
    if x0 < 0.3 - 1e-6 or x1 > W - 0.3 + 1e-6:
        problems.append(f"slide {n}: {what} outside safe margins x {x0:.2f}-{x1:.2f}")


def anchor(it):
    ha = it["align"]
    x = it["x"] if ha == "left" else it["x"] + it["w"] / 2 if ha == "center" else it["x"] + it["w"]
    va = {"top": "top", "middle": "center", "bottom": "bottom"}[it["valign"]]
    y = it["y"] if va == "top" else it["y"] + it["h"] / 2 if va == "center" else it["y"] + it["h"]
    return x, y, ha, va


def draw(fig, ax, it, n, z):
    t = it["type"]
    if t == "text":
        x, y, ha, va = anchor(it)
        art = ax.text(x, y, it["text"], fontsize=it["size"], fontweight="bold" if it["bold"] else "normal",
                      fontstyle="italic" if it["italic"] else "normal", color=hexc(it["color"]), ha=ha, va=va,
                      linespacing=1.2, multialignment=ha, zorder=z)
        check_fit(fig, art, it, n, "text")
    elif t == "formula":
        x, y, ha, va = anchor(it)
        art = ax.text(x, y, it["math"], fontsize=it["size"], color=hexc(it["color"]), ha=ha, va=va, zorder=z)
        check_fit(fig, art, it, n, "formula")
    elif t == "rect":
        kw = dict(fc=hexc(it["fill"]), ec=hexc(it["line"]) if it["line"] else "none", lw=1, zorder=z)
        if it["radius"] > 0:
            ax.add_patch(FancyBboxPatch((it["x"], it["y"]), it["w"], it["h"],
                                        boxstyle=f"round,pad=0,rounding_size={min(it['radius'], it['h'] / 2, it['w'] / 2)}",
                                        **kw))
        else:
            ax.add_patch(Rectangle((it["x"], it["y"]), it["w"], it["h"], **kw))
    elif t == "ellipse":
        ax.add_patch(Ellipse((it["x"] + it["w"] / 2, it["y"] + it["h"] / 2), it["w"], it["h"], fc=hexc(it["fill"]),
                             ec="none", zorder=z))
    elif t == "line":
        if it["arrow"]:
            ax.annotate("", xy=(it["x2"], it["y2"]), xytext=(it["x1"], it["y1"]),
                        arrowprops=dict(arrowstyle="-|>", color=hexc(it["color"]), lw=it["width"],
                                        mutation_scale=16, shrinkA=0, shrinkB=0), zorder=z)
        else:
            ax.plot([it["x1"], it["x2"]], [it["y1"], it["y2"]], color=hexc(it["color"]), lw=it["width"],
                    solid_capstyle="butt", zorder=z)
    elif t == "image":
        ax.imshow(Image.open(it["path"]).convert("RGBA"), extent=(it["x"], it["x"] + it["w"], it["y"] + it["h"],
                                                                   it["y"]), aspect="auto", zorder=z,
                  interpolation="lanczos")
        if it["x"] + it["w"] > W - 0.5 + 1e-6 or it["y"] + it["h"] > H - 0.3 + 1e-6:
            problems.append(f"slide {n}: image {Path(it['path']).name} past the margin")
    elif t == "table":
        x0, y0 = it["x"], it["y"]
        xs = [x0]
        for c in it["colW"]:
            xs.append(xs[-1] + c)
        r = fig.canvas.get_renderer()
        for j, h in enumerate(it["head"]):
            art = ax.text(xs[j] + (0.1 if j == 0 else it["colW"][j] / 2), y0 + it["headH"] / 2, h,
                          fontsize=it["head_size"], color=hexc(MUTED), fontweight="bold",
                          ha="left" if j == 0 else "center", va="center")
            if art.get_window_extent(renderer=r).width / DPI > it["colW"][j] - 0.06:
                problems.append(f"slide {n}: table head {h!r} wider than its column")
        ax.plot([xs[0], xs[-1]], [y0 + it["headH"]] * 2, color=hexc(INK), lw=1.5)
        for i, row in enumerate(it["rows"]):
            yt = y0 + it["headH"] + i * it["rowH"]
            hl = i in it["hl"]
            if hl:
                ax.add_patch(Rectangle((xs[0], yt), xs[-1] - xs[0], it["rowH"], fc=hexc(TINT), ec="none"))
            if it.get("hl_col") is not None:
                c = it["hl_col"]
                ax.add_patch(Rectangle((xs[c], yt), it["colW"][c], it["rowH"], fc=hexc(TINT), ec="none"))
            for j, v in enumerate(row):
                bold = hl or (it.get("hl_col") == j)
                art = ax.text(xs[j] + (0.1 if j == 0 else it["colW"][j] / 2), yt + it["rowH"] / 2, v,
                              fontsize=it["size"], color=hexc(ACCENT if bold and j > 0 else INK),
                              fontweight="bold" if bold else "normal", ha="left" if j == 0 else "center",
                              va="center")
                if art.get_window_extent(renderer=r).width / DPI > it["colW"][j] - 0.06:
                    problems.append(f"slide {n}: table cell {v!r} wider than its column")
            lw, c = (1.5, INK) if i == it["divider_after"] else (0.6, RULE)
            ax.plot([xs[0], xs[-1]], [yt + it["rowH"]] * 2, color=hexc(c), lw=lw)


for n, sl in enumerate(slides, 1):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    fig.patch.set_facecolor("white")
    for k, it in enumerate(sl["items"]):
        draw(fig, ax, it, n, k + 1)
    if sl["number"]:
        ax.text(W - 0.5, H - 0.28, str(n), fontsize=12, color=hexc(LAV if sl["dark"] else MUTED), ha="right",
                va="center", zorder=10_000)
    out = HERE / f"talk_jan14_slide{n:02d}.png"
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(out.name)

print(f"{len(slides)} slides")
if problems:
    print("FIT PROBLEMS:")
    print("\n".join(problems))
    sys.exit(1)
print("fit check: all text boxes and table cells fit")
