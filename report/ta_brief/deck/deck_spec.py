# 5-slide deck for the TA meeting of 29 Dec 2026 (10 minutes). Existing material only: every number is in
# docs/bandit_v2.md (sections 1, 8, 11.3, 11.6, 11.7, 12) and the two figures are the brief's.
# One layout spec, two renderers: build_deck.js writes the .pptx (Arial, editable); this file draws the PNGs with
# matplotlib (DejaVu Sans, a little wider than Arial, so a PNG that fits means the .pptx fits).
#   python deck_spec.py            -> deck_spec.json + ta_deck_slide{1..5}.png
#   node build_deck.js             -> ta_deck.pptx
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
W, H = 13.333, 7.5
INK, MUTED, ACCENT, TINT, CARD, WHITE, RULE = "1F2937", "6B7280", "5B47C9", "ECEAFB", "F3F4F6", "FFFFFF", "D1D5DB"
GREY_TAG = "6B7280"


def T(x, y, w, h, text, size, bold=False, color=INK, align="left", valign="top", italic=False):
    return dict(type="text", x=x, y=y, w=w, h=h, text=text, size=size, bold=bold, color=color, align=align,
                valign=valign, italic=italic)


def R(x, y, w, h, fill, radius=0.0):
    return dict(type="rect", x=x, y=y, w=w, h=h, fill=fill, radius=radius)


def E(x, y, w, h, fill):
    return dict(type="ellipse", x=x, y=y, w=w, h=h, fill=fill)


def I(path, x, y, w, h):
    return dict(type="image", path=str(path), x=x, y=y, w=w, h=h)


def title(s):
    return T(0.6, 0.4, 12.1, 0.9, s, 40, bold=True, valign="middle")


slides = []

# 1 -------------------------------------------------------------------------------------------------------------
s1 = [title("Since the progress report")]
for i, line in enumerate(["Rebuilt the bandit", "Ran Stage 1", "Ran seeds"]):
    y = 2.0 + i * 1.6
    s1 += [E(0.6, y, 1.0, 1.0, ACCENT), T(0.6, y, 1.0, 1.0, str(i + 1), 32, bold=True, color=WHITE, align="center",
                                          valign="middle"),
           T(2.0, y, 10.5, 1.0, line, 40, valign="middle")]
slides.append(dict(items=s1, notes=(
    "Rebuilt the bandit: two new arms from the curriculum-learning literature (Exp3-style, every level in every "
    "batch, 1% floor), one with a cap at success 0.3. Stage 1: one seed each of the capped and uncapped bandit, "
    "plus the old bandit under the fixed grader (30.9 GPU-h). Seeds: two more seeds each of the capped bandit and "
    "tau=0.1 (43.5 GPU-h), under a decision rule committed before the first job.")))

# 2 -------------------------------------------------------------------------------------------------------------
s2 = [title("Why the old bandit failed")]
for i, line in enumerate(["Updated at 3 steps only", "Argmax: winner takes all", "Decisions inside the noise"]):
    y = 1.75 + i * 1.0
    s2 += [R(0.62, y + 0.4 - 0.11, 0.22, 0.22, ACCENT, radius=0.04), T(1.1, y, 6.2, 0.8, line, 30, valign="middle")]
s2 += [R(0.6, 5.0, 6.6, 1.75, CARD, radius=0.12),
       T(0.95, 5.15, 6.0, 0.5, "Not probe cost.", 26, bold=True),
       T(0.95, 5.75, 6.0, 0.9, "Our report was wrong: probes were\n0.3% of prompts, and trained on.", 22)]
img_h = 5.75
img_w = img_h * 990 / 1170
s2 += [I(REPO / "docs/figures/staircase_bandits_stage1.png", 12.73 - img_w, 1.3, img_w, img_h),
       T(12.73 - img_w, 7.02, img_w, 0.3, "Seed 0.  Top: old  ·  middle: uncapped  ·  bottom: capped", 12,
         color=MUTED)]
slides.append(dict(items=s2, notes=(
    "Values changed only at probes, steps 25, 50 and 75; the step-0 probe only set the baseline. "
    "From step 26 the greedy level got 900-957 of 1,024 prompts; op 15+ only the 3.2% epsilon floor, never greedy. "
    "Top two Q values differed by about 0.01; probes measured non-greedy levels to +-0.06-0.09. "
    "Probes: 304 of 102,400 prompts (0.3%), trained on. Our report blamed probe cost and self-reward; self-reward "
    "is real but small (the uncapped bandit keeps the same kind of reward and does not lock).")))

# 3 -------------------------------------------------------------------------------------------------------------
s3 = [title("The result")]
cols = [3.9, 1.3, 2.3, 2.3, 2.3]
head = ["", "seeds", "hard\nnewly solved", "op 18–20\nnewly solved", "medium vs.\nband (points)"]
rows = [  # name, seeds, hard newly, op18-20, medium vs band ; three-seed rows are means (docs 12.1)
    ("capped bandit", "3", "117.7", "44.3", "−3.0"),
    ("uncapped bandit", "1", "114", "39", "−0.4"),
    ("old bandit", "1", "66", "10", "−0.4"),
    ("fixed band (paper)", "1", "59", "8", "0 (74.0%)"),
    ("τ = 0.1", "3", "117.7", "44.7", "−7.9"),
    ("look-ahead window", "1", "120", "46", "−8.9"),
    ("range control (hindsight)", "1", "113", "44", "−0.9"),
]
s3.append(dict(type="table", x=0.6, y=1.4, colW=cols, headH=0.8, rowH=0.46, head=head, rows=rows,
               divider_after=2, size=20, head_size=16))
table_bottom = 1.4 + 0.8 + 0.46 * len(rows)
s3 += [T(0.6, table_bottom + 0.08, 12.1, 0.3, "3 = mean of three seeds   ·   1 = seed 0 only", 14, color=MUTED),
       T(0.6, table_bottom + 0.5, 12.1, 0.85,
         "Over three seeds, the capped bandit matches τ = 0.1's reach\nat about a third of its reliability cost.",
         24, bold=True),
       T(0.6, table_bottom + 1.4, 12.1, 0.4, "9 of 9 seed pairs  ·  cost ratio 0.385", 22, bold=True,
         color=ACCENT)]
slides.append(dict(items=s3, notes=(
    "Rule committed before the seeds (docs section 10). Reach: mean 117.7 vs 117.7, d = 0, 'matches'. "
    "Reliability: every capped seed above every tau=0.1 seed, 9 of 9 pairs (chance 1/20); medium pass@1 "
    "70.84-71.18 vs 65.67-66.90. Cost ratio 3.03 / 7.88 = 0.385, inside the pre-set 'about a third' window "
    "[0.29, 0.42). op 18-20 is level over three seeds (44.3 vs 44.7); seed 0's 48 was the cap's best seed. "
    "Noise rule for one-seed rows: 8 or fewer newly solved is no difference.")))

# 4 -------------------------------------------------------------------------------------------------------------
fig_h = 6.35
fig_w = fig_h * 1940 / 1263
s4 = [I(REPO / "results/deck/s02_reach_vs_reliability_bandits_slide.png", (W - fig_w) / 2, 0.3, fig_w, fig_h),
      T(0.6, 6.85, 12.1, 0.45, "Seed 0: the capped bandit reaches as far as τ = 0.1, as reliably as τ = 0.3", 20,
        color=INK, align="center", valign="middle")]
slides.append(dict(items=s4, notes=(
    "Seed 0 of every arm, column B. Up and to the right is better. Capped bandit: 121 newly solved, medium -2.8 "
    "vs band; tau=0.1: 115, -8.3; tau=0.3: 109, -2.6. Range control's levels were chosen in hindsight.")))

# 5 -------------------------------------------------------------------------------------------------------------
s5 = [title("What is open")]
s5 += [R(0.6, 1.45, 6.0, 5.45, CARD, radius=0.12), R(6.9, 1.45, 5.83, 5.45, CARD, radius=0.12),
       T(0.95, 1.65, 5.4, 0.5, "Why it is more reliable", 24, bold=True),
       T(0.95, 2.35, 5.4, 0.95, "Built early,\nnot maintained late", 24, bold=True, color=ACCENT)]
for i, (tag, fill, text) in enumerate([("REJECTED", GREY_TAG, "Floor"),
                                       ("REJECTED", GREY_TAG, "Second-half\nconcentration"),
                                       ("OPEN", ACCENT, "Early allocation")]):
    y = 3.6 + i * 1.05
    s5 += [R(0.95, y + 0.2, 1.75, 0.48, fill, radius=0.08),
           T(0.95, y + 0.2, 1.75, 0.48, tag, 14, bold=True, color=WHITE, align="center", valign="middle"),
           T(2.95, y, 3.5, 0.9, text, 22, valign="middle")]
s5 += [T(7.25, 1.65, 5.3, 0.5, "Final-report corrections", 24, bold=True)]
for i, text in enumerate(["Probe cost: wrong", "Self-reward: overstated", "Depth correlation:\n+0.93 → +0.84",
                          "“Climbing deeper costs\nreliability”: not in general"]):
    y = 2.35 + i * 1.12
    s5 += [R(7.27, y + 0.475 - 0.1, 0.2, 0.2, ACCENT, radius=0.04), T(7.7, y, 4.9, 0.95, text, 22, valign="middle")]
slides.append(dict(items=s5, notes=(
    "Built early: the capped bandit's medium lead over tau=0.1 was 12.2 points at step 25 and 5.5 at step 100 "
    "(seed 0; rule fixed before the eval). Floor rejected: tau=0.1's medium rose 55.7 to 65.7 after it left "
    "op 11-14; tau=0.3 left op 11-14 at step 14 yet pays the cap's cost (-2.6 vs -2.8). Second-half concentration "
    "rejected: the gap was there at step 25, before either arm's second half. Open: early allocation, 65% vs 48% "
    "of prompts on op 11-14 in steps 0-24; op 12 does not fit (largest step-25 gap, fewer prompts). Corrections: "
    "probe cost (0.3% of prompts); self-reward real but small; reach vs op 15+ training +0.93 -> +0.84 with the "
    "bandits (highest level +0.71 -> +0.50); depth cost holds only within the threshold family.")))

spec = dict(W=W, H=H, slides=slides, font_pptx="Arial")
(HERE / "deck_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))

# ---- PNG renderer -------------------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse
from PIL import Image

plt.rcParams["font.family"] = "DejaVu Sans"
hexc = lambda h: "#" + h


def draw_text(ax, it):
    ha = {"left": "left", "center": "center", "right": "right"}[it["align"]]
    x = it["x"] if ha == "left" else it["x"] + it["w"] / 2 if ha == "center" else it["x"] + it["w"]
    va = {"top": "top", "middle": "center", "bottom": "bottom"}[it["valign"]]
    y = it["y"] if va == "top" else it["y"] + it["h"] / 2 if va == "center" else it["y"] + it["h"]
    ax.text(x, y, it["text"], fontsize=it["size"], fontweight="bold" if it["bold"] else "normal",
            fontstyle="italic" if it["italic"] else "normal", color=hexc(it["color"]), ha=ha, va=va,
            linespacing=1.15, multialignment=ha)


def draw(ax, it):
    t = it["type"]
    if t == "text":
        draw_text(ax, it)
    elif t == "rect":
        if it["radius"] > 0:
            ax.add_patch(FancyBboxPatch((it["x"], it["y"]), it["w"], it["h"],
                                        boxstyle=f"round,pad=0,rounding_size={it['radius']}",
                                        fc=hexc(it["fill"]), ec="none"))
        else:
            ax.add_patch(Rectangle((it["x"], it["y"]), it["w"], it["h"], fc=hexc(it["fill"]), ec="none"))
    elif t == "ellipse":
        ax.add_patch(Ellipse((it["x"] + it["w"] / 2, it["y"] + it["h"] / 2), it["w"], it["h"], fc=hexc(it["fill"]),
                             ec="none"))
    elif t == "image":
        ax.imshow(Image.open(it["path"]).convert("RGBA"), extent=(it["x"], it["x"] + it["w"], it["y"] + it["h"],
                                                                   it["y"]), aspect="auto", zorder=1,
                  interpolation="lanczos")
    elif t == "table":
        x0, y0 = it["x"], it["y"]
        xs = [x0]
        for c in it["colW"]:
            xs.append(xs[-1] + c)
        # header
        for j, h in enumerate(it["head"]):
            ax.text(xs[j] + (0.15 if j == 0 else it["colW"][j] / 2), y0 + it["headH"] / 2, h,
                    fontsize=it["head_size"], color=hexc(MUTED), fontweight="bold",
                    ha="left" if j == 0 else "center", va="center", linespacing=1.1, multialignment="center")
        ax.plot([xs[0], xs[-1]], [y0 + it["headH"]] * 2, color=hexc(INK), lw=1.5)
        for i, row in enumerate(it["rows"]):
            yt = y0 + it["headH"] + i * it["rowH"]
            three = row[1] == "3"
            if three:
                ax.add_patch(Rectangle((xs[0], yt), xs[-1] - xs[0], it["rowH"], fc=hexc(TINT), ec="none"))
            for j, v in enumerate(row):
                color = ACCENT if (j == 1 and three) else (MUTED if j == 1 else INK)
                ax.text(xs[j] + (0.15 if j == 0 else it["colW"][j] / 2), yt + it["rowH"] / 2, v,
                        fontsize=it["size"], color=hexc(color), fontweight="bold" if three else "normal",
                        ha="left" if j == 0 else "center", va="center")
            lw, c = (1.5, INK) if i == it["divider_after"] else (0.6, RULE)
            ax.plot([xs[0], xs[-1]], [yt + it["rowH"]] * 2, color=hexc(c), lw=lw)


for n, sl in enumerate(slides, 1):
    fig = plt.figure(figsize=(W, H), dpi=170)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    fig.patch.set_facecolor("white")
    for it in sl["items"]:
        draw(ax, it)
    out = HERE / f"ta_deck_slide{n}.png"
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(out)
