"""Mid-demo slide 15 (pass@128 by difficulty, column B, seed 0) with the three Stage 1 bandit arms added.

Same canvas, axes, colours and drawing as eval/deck_s15_success_by_level.py (12.5 x 5.8 in). The seven original lines
are drawn from results/deck/s15_points.csv after every pass@1, pass@128 and problem count in it has been recomputed
from the per-problem tables (asserted below). Their 'trained' flags are taken from that file as committed: the
sampler logs they were computed from were lost in the 2026-12-23 scratch wipe (they agree with
eval/mechanism_prompt_share.allocation for all 70 points).

Markers: hollow = trained on that level, filled = never, as before, for the seven original arms only. The bandit lines
carry no markers: all three train every level 11-20 from step 0 (the capped and uncapped bandits through their 1%
floor, the old bandit through its uniform exploration), so the hollow/filled distinction says nothing for them
(docs/bandit_v2.md section 9 item 4). The three bandits share the bandit colour and differ by line style.
Single visual: no title, subtitle or footnote.

    $EDGE_PY eval/deck_s15_success_by_level_bandits.py
      -> results/deck/s15_success_by_level_bandits.{png,pdf}, results/deck/s15_points_bandits.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OLD = ["fixed_band", "tau5", "tau3", "tau1", "window", "control", "uniform"]
BANDITS = ["bandit_old", "bandit_exp3", "bandit_cap"]
ARMS = OLD + BANDITS
RUN = {"bandit_old": "bandit_fixedreward_s0", "bandit_exp3": "bandit_exp3_fixedreward_s0",
       "bandit_cap": "bandit_exp3_cap_fixedreward_s0"}
NAME = {"fixed_band": "fixed band (paper)", "tau5": "τ = 0.5", "tau3": "τ = 0.3", "tau1": "τ = 0.1", "window": "window",
        "control": "range control (op 11–19)", "uniform": "uniform 2–20", "bandit_old": "old bandit",
        "bandit_exp3": "uncapped bandit", "bandit_cap": "capped bandit"}
COLOR = {**ds.COLOR, **{b: ds.COLOR["bandit"] for b in BANDITS}}
LS = {"bandit_old": (0, (1, 1.6)), "bandit_exp3": (0, (4, 2.2)), "bandit_cap": "-"}
LW = {"fixed_band": 3.6, "bandit_cap": 3.6}
OPS = list(range(11, 21))
BAND = (11, 14)


def level_points(d: pd.DataFrame, arm: str) -> list[dict]:
    d = d[(d["mode"] == "NF") & d.op.between(11, 20)]
    assert (d.n == 128).all(), arm
    return [{"arm": arm, "op": op, "n_problems": len(g), "solved_any": int((g.c_eval > 0).sum()),
             "pass1": 100 * (g.c_eval / g.n).mean(), "pass128": 100 * (g.c_eval > 0).mean()}
            for op, g in d.groupby("op")]


def bandit_table(run: str) -> pd.DataFrame:
    d = pd.read_csv(REPO / "results/stage1" / run / f"{run}.csv")
    d = d[d.split.str.startswith("test_")].copy()
    d["mode"] = d.uid.map(ds.modes())
    return d


def first_step_trained(run: str) -> dict[int, int]:
    """level -> first step with a prompt on it (sampler_log.jsonl). Probe steps count: the old bandit's probe prompts
    are ordinary batch members and are trained on (docs/bandit_v2.md section 1); its step 0 is a probe step."""
    first = {}
    for line in open(REPO / "results/stage1" / run / "sampler_log.jsonl"):
        r = json.loads(line)
        if r.get("event") != "step":
            continue
        for L, c in r["chosen"].items():
            if c > 0:
                first.setdefault(int(L), r["step"])
    return first


def points() -> pd.DataFrame:
    ref = pd.read_csv(ds.OUT / "s15_points.csv")
    rows = []
    for a in OLD:
        rows += level_points(ds.per_problem("B", a), a)
    for b in BANDITS:
        rows += level_points(bandit_table(RUN[b]), b)
        first = first_step_trained(RUN[b])
        assert all(first.get(L) == 0 for L in OPS), (b, {L: first.get(L) for L in OPS})
    t = pd.DataFrame(rows)
    # the seven original lines must be the committed figure's numbers
    m = ref.merge(t, on=["arm", "op"], suffixes=("_ref", ""), validate="1:1")
    assert len(m) == 70
    for c in ("n_problems", "pass1", "pass128"):
        assert (m[f"{c}_ref"] - m[c]).abs().max() < 0.0051, c
    t = t.merge(ref[["arm", "op", "trained"]], on=["arm", "op"], how="left")
    t.loc[t.arm.isin(BANDITS), "trained"] = True        # every level from step 0 (asserted above)
    return t


def draw(t: pd.DataFrame) -> Path:
    W, H = 12.5, 5.8
    fig, ax = ds.figure(w=W, h=H)
    ax.set_position([1.05 / W, 0.85 / H, 7.85 / W, 4.8 / H])
    ax.axvspan(BAND[0] - 0.5, BAND[1] + 0.5, color=ds.COLOR["fixed_band"], alpha=0.09, lw=0, zorder=0)
    ax.text(sum(BAND) / 2, 109, "paper's band (op 11–14)", ha="center", va="top", fontsize=17, color=ds.INK)
    for a in OLD[::-1]:                        # as in the original: fixed band drawn last of the seven
        s = t[t.arm == a].sort_values("op")
        c, lw = COLOR[a], LW.get(a, 2.4)
        ax.plot(s.op, s.pass128, color=c, lw=lw, zorder=3 if a == "fixed_band" else 2, solid_capstyle="round")
        for _, r in s.iterrows():
            ax.plot(r.op, r.pass128, marker="o", ms=10, mew=2.2, mec=c, mfc=ds.SURF if r.trained else c,
                    zorder=4 if a == "fixed_band" else 3)
    for b in BANDITS:                          # on top, no markers
        s = t[t.arm == b].sort_values("op")
        ax.plot(s.op, s.pass128, color=COLOR[b], lw=LW.get(b, 2.4), ls=LS[b], zorder=5,
                solid_capstyle="round", dash_capstyle="round")
    n = t.groupby("op").n_problems.first()
    for (a, b), x in [((11, 14), 12.5), ((15, 20), 15.1)]:
        lo, hi = n.loc[a:b].min(), n.loc[a:b].max()
        ax.text(x, 8, f"{lo}–{hi} problems\nper level", fontsize=14, color=ds.INK2, ha="center" if a == 11 else "left",
                va="center", linespacing=1.15)
    ax.set_xlim(10.5, 20.5)
    ax.set_ylim(-3, 110)
    ax.set_xticks(OPS)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("difficulty (op)   ·   medium test op 11–14, hard test op 15–20", labelpad=8)
    ax.set_ylabel("pass@128, normal test problems (%)", labelpad=8)
    ax.grid(axis="y", color=ds.GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)

    handles = [Line2D([], [], color=COLOR[a], lw=LW.get(a, 2.4), marker="o", ms=9, mew=2, mec=COLOR[a],
                      mfc=COLOR[a], label=NAME[a]) for a in OLD]
    handles += [Line2D([], [], color=COLOR[b], lw=LW.get(b, 2.4), ls=LS[b], label=NAME[b]) for b in BANDITS[::-1]]
    handles += [Line2D([], [], ls="none", label=" "),
                Line2D([], [], ls="none", marker="o", ms=10, mew=2.2, mec=ds.INK2, mfc=ds.SURF,
                       label="trained on this level"),
                Line2D([], [], ls="none", marker="o", ms=10, mew=2.2, mec=ds.INK2, mfc=ds.INK2,
                       label="never trained on it"),
                Line2D([], [], ls="none", label="bandits: no markers,\nthey train every level\nfrom step 0")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(9.15 / W, 5.75 / H), frameon=False,
                     fontsize=14, handlelength=1.8, labelspacing=0.42, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(ds.INK)
    leg.get_texts()[-1].set_color(ds.INK2)
    ds.assert_inside(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(ds.OUT / f"s15_success_by_level_bandits.{ext}", facecolor=ds.SURF)
    return ds.OUT / "s15_success_by_level_bandits.png"


def main():
    t = points()
    t.round(2).to_csv(ds.OUT / "s15_points_bandits.csv", index=False)
    print(draw(t))
    w = t[t.op >= 17].pivot(index="arm", columns="op", values="solved_any").loc[ARMS]
    n = t[t.op >= 17].groupby("op").n_problems.first()
    print("problems with any correct of 128, op 17-20 (n per level: " + ", ".join(f"{k}: {v}" for k, v in n.items()) + ")")
    print(w.to_string())


if __name__ == "__main__":
    main()
