"""Slide 2, reach against reliability (column B): kept as an alias of eval/deck_s02_reach_vs_reliability.py.

The first version of this script (2026-11-28, before the range control landed) wrote results/tradeoff_slide.{png,pdf}
with a footer calling tau=0.3 "the best balance in this run". The range control disproved that, so those files
were deleted and this script now only renders the deck version:

    $EDGE_PY eval/plot_tradeoff.py   ->  results/deck/s02_reach_vs_reliability.{png,pdf}, results/deck/s02_points.csv

The original points are kept in results/tradeoff_points.csv (not rewritten by this script).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deck_s02_reach_vs_reliability import main  # noqa: E402

if __name__ == "__main__":
    main()
