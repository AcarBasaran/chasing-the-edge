"""Recover the column-B staircase (report Figure 3) per step from the vector paths of its published PDF, after the
sampler logs it was drawn from were deleted with scratch (2026-12-23).

results/deck/s09_staircase_column.pdf (eval/report_s09_staircase.py) holds each arm's step line as one stroked path
in the arm's colour, drawn at level + a small fixed offset (deck_s09_staircase.OFFSET). The ten horizontal grid lines
(op 11-20) calibrate the y axis, the axes span (x = 0..101) the x axis. The three threshold arms are checked against
results/stall_law_segments_fixed.csv, which was computed from the logs; they must agree exactly (they do: residual 0),
which validates the window line recovered from the same file.
    $EDGE_PY eval/staircase_recover.py <s09_staircase_column.pdf>  ->  results/staircase_B_levels.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

REPO = Path(__file__).resolve().parents[1]
ARM = {"#0f5f6f": "window", "#1baf7a": "tau1", "#eda100": "tau3", "#e87ba4": "tau5"}
OFFSET = {"window": 0.15, "tau1": 0.05, "tau3": -0.05, "tau5": -0.15}
RUN = {"window": "window_next_fixedreward_s0", "tau1": "threshold_tau1_fixedreward_s0",
       "tau3": "threshold_tau3_s0_fixedreward", "tau5": "threshold_tau5_s0_fixedreward"}


def hexc(c):
    return "#%02x%02x%02x" % tuple(round(v * 255) for v in c) if c else None


def main():
    pg = pymupdf.open(sys.argv[1])[0]
    grid, paths = [], {}
    for d in pg.get_drawings():
        c = hexc(d.get("color"))
        if c == "#e6e8eb":
            grid.append(d["items"][0])
        if c in ARM:
            paths[ARM[c]] = d["items"]
    gy = sorted(it[1].y for it in grid)
    a, b = np.polyfit(gy, np.arange(20, 10, -1), 1)
    assert np.abs(np.polyval([a, b], gy) - np.arange(20, 10, -1)).max() < 1e-6
    x0, x1 = min(it[1].x for it in grid), max(it[2].x for it in grid)
    rows = []
    for arm, items in paths.items():
        pts = [(it[1].x, it[1].y) for it in items] + [(items[-1][2].x, items[-1][2].y)]
        lv = np.full(100, np.nan)
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            if abs(ya - yb) > 1e-6:
                continue
            s0, s1 = [(x - x0) / (x1 - x0) * 101 for x in (xa, xb)]
            level = a * ya + b - OFFSET[arm]
            assert abs(s0 - round(s0)) < 1e-3 and abs(level - round(level)) < 1e-3, (arm, s0, level)
            lv[int(round(s0)):min(100, int(round(s1)))] = round(level)
        assert not np.isnan(lv).any(), arm
        rows += [{"arm": arm, "run": RUN[arm], "step": t, "level": int(lv[t])} for t in range(100)]
    df = pd.DataFrame(rows)
    seg = pd.read_csv(REPO / "results/stall_law_segments_fixed.csv")
    for arm in ("tau1", "tau3", "tau5"):
        ref = np.concatenate([[r.level] * r.steps for r in seg[seg.run == RUN[arm]].itertuples()])
        assert (df[df.arm == arm].level.to_numpy() == ref).all(), arm
    df["source"] = np.where(df.arm == "window", "pdf", "pdf = stall_law_segments_fixed.csv")
    df.to_csv(REPO / "results/staircase_B_levels.csv", index=False)
    print(df.set_index("step").groupby("arm")["level"].apply(lambda s: [(int(t), int(l)) for t, l in s[s.diff() != 0].items()]).to_string())


if __name__ == "__main__":
    main()
