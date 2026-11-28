"""Slide 2: reach against reliability, column B, one dot per arm.

x = hard newly solved (problems the base model solved 0/128 times; it solves none of the 204 hard problems)
y = medium pass@1 (op 11-14, fixed grader)
The two arrows carry the headline: the range control (tau=0.1's levels, uniform from step 0) doubles the band's
reach at nearly the band's reliability; climbing the same levels in order (tau=0.1) adds 2 problems and costs 7 points.
Seed-noise yardstick = the widest 3-seed spread of any column-A arm (column B has one seed per arm).

    $EDGE_PY eval/deck_s02_reach_vs_reliability.py   ->  results/deck/s02_reach_vs_reliability.{png,pdf}, s02_points.csv
"""
import pandas as pd

import deck_style as ds

# arm: label, (name dx, dy), (value dx, dy) in points, ha
PLACE = {"fixed_band": ("paper's fixed band\n(op 11–14)", (18, -14), (18, -66), "left"),
         "tau5": ("τ = 0.5", (0, -18), (0, -50), "center"),
         "tau3": ("τ = 0.3", (-16, 4), (-16, -6), "right"),
         "uniform": ("uniform 2–20", (0, -18), (0, -50), "center"),
         "control": ("range control (hindsight)\nop 11–19, picked from τ = 0.1's run", (0, 16), (16, -8), "center"),
         "tau1": ("τ = 0.1", (-18, 4), (-18, -6), "right"),
         "window": ("window", (0, -18), (0, -50), "center")}


def seed_spread():
    """Widest newly-solved and medium-pass@1 spread across the 3 seeds of any column-A arm that has 3."""
    dx = dy = 0.0
    for run in ["threshold_tau1", "uniform_11_17", "uniform"]:
        xs, ys = [], []
        for s in range(3):
            ds.RUN[("A", f"{run}_s{s}")] = f"{run}_s{s}"
            m = ds.metrics("A", f"{run}_s{s}")
            xs.append(m["newly"]); ys.append(100 * m["med_p1"])
        dx, dy = max(dx, max(xs) - min(xs)), max(dy, max(ys) - min(ys))
    return dx, dy


def main():
    pts = {a: ds.metrics("B", a) for a in PLACE if ds.available("B", a)}
    sx, sy = seed_spread()
    fig, ax = ds.figure()
    xy = {a: (m["newly"], 100 * m["med_p1"]) for a, m in pts.items()}
    for arm, (x, y) in xy.items():
        name, off, voff, ha = PLACE[arm]
        if arm == "fixed_band":
            ax.scatter(x, y, s=430, marker="s", facecolor=ds.SURF, edgecolor=ds.COLOR[arm], linewidth=3.5, zorder=4)
            ax.scatter(x, y, s=95, marker="s", color=ds.COLOR[arm], zorder=5)
        else:
            ax.scatter(x, y, s=260, color=ds.COLOR[arm], edgecolor=ds.SURF, linewidth=2, zorder=4)
        bold = arm in ("fixed_band", "control", "tau1")
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha=ha, va="bottom" if off[1] > 0 else "top",
                    fontsize=20, color=ds.INK, fontweight="bold" if bold else "normal", linespacing=1.1, zorder=6)
        vha = "left" if arm == "control" else ha
        ax.annotate(f"{pts[arm]['newly']} solved · {y:.1f}%", (x, y), xytext=voff, textcoords="offset points", ha=vha,
                    va="bottom" if voff[1] > 0 else "top", fontsize=15, color=ds.INK2, zorder=6)

    def arrow(a, b, text, dx, dy, ha, va):
        (xa, ya), (xb, yb) = xy[a], xy[b]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", color=ds.INK2, lw=2.0,
                    linestyle=(0, (4, 3)), shrinkA=14, shrinkB=14), zorder=3)
        ax.annotate(text.replace("-", "−"), ((xa + xb) / 2, (ya + yb) / 2), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=16, color=ds.INK, linespacing=1.2, zorder=6)

    if "control" in xy:
        (x0, y0), (x1, y1), (x2, y2) = xy["fixed_band"], xy["control"], xy["tau1"]
        arrow("fixed_band", "control", f"if you already knew the levels:\n{x1 - x0:+d} problems, {y1 - y0:+.1f} points",
              -60, 12, "center", "bottom")
        arrow("control", "tau1", f"climb the same\nlevels in order:\n{x2 - x1:+d} problems,\n{y2 - y1:+.1f} points",
              18, 0, "left", "center")

    ax.annotate("", xy=(131.3, 77.3), xytext=(126.2, 76.5),
                arrowprops=dict(arrowstyle="-|>", color=ds.INK2, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text(125.6, 76.5, "better on both", fontsize=16, color=ds.INK2, ha="right", va="center")
    bx, by = 62, 64.0
    ax.plot([bx, bx + sx], [by, by], color=ds.INK2, lw=2.2, solid_capstyle="butt")
    ax.plot([bx, bx], [by, by + sy], color=ds.INK2, lw=2.2, solid_capstyle="butt")
    ax.text(bx + sx + 1.2, by + 0.05, f"seed spread in column A (3 seeds):\n{sx:.0f} problems wide, "
            f"{sy:.1f} points tall", fontsize=15, color=ds.INK2, va="bottom", ha="left", linespacing=1.2)
    ax.set_xlim(52, 132)
    ax.set_ylim(62.2, 77.6)
    ax.set_xlabel("reach: hard problems newly solved (of 204; the base model solves none)", labelpad=10)
    ax.set_ylabel("reliability: medium pass@1 (%)", labelpad=10)
    ax.grid(color=ds.GRID, lw=1.0, zorder=0)
    ds.title(ax, "Reach against reliability", "B",
             sub="The range control is not a method: its levels were picked after seeing where τ = 0.1 went")
    ds.footer(fig, "One seed per arm. Range control = uniform from step 0 over op 11–19, the levels τ = 0.1 "
                   "visited.")
    out = ds.save(fig, "s02_reach_vs_reliability")
    pd.DataFrame([{"arm": a, "newly": m["newly"], "med_p1": m["med_p1"]} for a, m in pts.items()]).assign(
        seed_spread_x=sx, seed_spread_y=round(sy, 2)).to_csv(ds.OUT / "s02_points.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
