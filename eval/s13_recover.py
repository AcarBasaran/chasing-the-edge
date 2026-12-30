"""Recover the fixed band's column-B learning curves (mid-demo slide 13, "where a level learns fastest") from the vector
paths of the committed figure, after the sampler logs they were computed from were deleted with scratch (2026-12-23).
Same approach as eval/staircase_recover.py.

results/deck/s13_where_levels_learn.pdf (eval/deck_s13_where_levels_learn.py) holds, for op 13 and op 14 of
fixed_band_fixedreward_s0, one stroked path per level in the level's colour with one vertex per step: x = the level's
batch success p (5-step mean), y = its rise over +-5 steps per 10 steps (eval/scurve.py). Calibration: the six
horizontal grid lines (y = 0, 0.1, ..., 0.5) for y, the edges of the two shaded tau bands (x = 0.05, 0.2, 0.4) for x.
Checks: both maps are exact lines (residual < 1e-6); each curve has 90 vertices (steps 5-94); the peak marker sits on
the curve's maximum; peak p, peak rise and the "levels off" line equal the values recorded from the logs in
docs/progress_report.md section 6.6 (op 13: +0.43 at p = 0.27, levels off at 0.66; op 14: +0.36 at 0.23, 0.57).

    $EDGE_PY eval/s13_recover.py  ->  results/s13_fixed_band_B_curves.csv  (level, step, p, rate_per_10_steps)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

REPO = Path(__file__).resolve().parents[1]
PDF = REPO / "results/deck/s13_where_levels_learn.pdf"
LEVEL = {"#2a78d6": 13, "#104281": 14}
RECORDED = {13: (0.27, 0.43, 0.66), 14: (0.23, 0.36, 0.57)}   # peak p, peak rise, levels off (progress_report 6.6)
FIRST_STEP = 5                                                # scurve.rates: steps HALF .. 99 - HALF


def hexc(c):
    return "#%02x%02x%02x" % tuple(round(v * 255) for v in c) if c else None


def main():
    pg = pymupdf.open(PDF)[0]
    grid, bands, curve, marker, plateau = [], {}, {}, {}, {}
    for d in pg.get_drawings():
        c, f, items = hexc(d.get("color")), hexc(d.get("fill")), d["items"]
        if c == "#e6e8eb":
            grid.append(items[0][1].y)
        elif f in ("#1baf7a", "#eda100") and items[0][0] == "re":
            bands[f] = d["rect"]
        elif f in LEVEL and items[0][0] == "c":
            marker[LEVEL[f]] = ((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2)
        elif c in LEVEL and len(items) > 1:
            curve[LEVEL[c]] = [(it[1].x, it[1].y) for it in items] + [(items[-1][2].x, items[-1][2].y)]
        elif c in LEVEL and len(items) == 1:
            plateau[LEVEL[c]] = items[0][1].x
    gy = sorted(grid)
    ay = np.polyfit(gy, [0.5, 0.4, 0.3, 0.2, 0.1, 0.0], 1)
    assert len(gy) == 6 and np.abs(np.polyval(ay, gy) - [0.5, 0.4, 0.3, 0.2, 0.1, 0.0]).max() < 1e-6
    t1, t3 = bands["#1baf7a"], bands["#eda100"]
    gx = [t1.x0, t1.x1, t3.x1]
    ax_ = np.polyfit(gx, [0.05, 0.2, 0.4], 1)
    assert abs(t1.x1 - t3.x0) < 1e-6 and np.abs(np.polyval(ax_, gx) - [0.05, 0.2, 0.4]).max() < 1e-6
    X = lambda x: float(np.polyval(ax_, x))  # noqa: E731
    Y = lambda y: float(np.polyval(ay, y))   # noqa: E731

    rows = []
    for L in (13, 14):
        pts = curve[L]
        assert len(pts) == 90, (L, len(pts))
        p = np.array([X(x) for x, _ in pts])
        r = np.array([Y(y) for _, y in pts])
        i = int(np.argmax(r))
        mx, my = X(marker[L][0]), Y(marker[L][1])
        assert abs(mx - p[i]) < 1e-4 and abs(my - r[i]) < 1e-4, (L, mx, p[i], my, r[i])
        pk_p, pk_r, lev = RECORDED[L]
        assert round(p[i], 2) == pk_p and round(r[i], 2) == pk_r and round(X(plateau[L]), 2) == lev, \
            (L, p[i], r[i], X(plateau[L]))
        print(f"op {L}: 90 steps; fastest {r[i]:+.4f} per 10 steps at step {FIRST_STEP + i}, p = {p[i]:.4f}; "
              f"levels off {X(plateau[L]):.4f}  (recorded: +{pk_r} at {pk_p}, {lev})")
        rows += [{"level": L, "step": FIRST_STEP + k, "p": round(p[k], 5), "rate_per_10_steps": round(r[k], 5)}
                 for k in range(90)]
        rows.append({"level": L, "step": -1, "p": round(X(plateau[L]), 5), "rate_per_10_steps": np.nan})
    out = REPO / "results/s13_fixed_band_B_curves.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out, "(step -1 = the 'levels off' value: mean of the last 20 smoothed steps)")


if __name__ == "__main__":
    main()
