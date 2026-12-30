"""Why Figure 2 dips at op 16: count the normal hard-test problems whose gold solution passes through a value above
100, by op, and how many of those the ten seed-0 column-B arms of Figure 2 ever solve.

A problem is "big-number" if any integer in its gold solution text exceeds 100 (the definition of the 2026-12-08
analysis behind the progress report's caption: "6 of its 20 problems involve numbers above 100 ... against 3 of 18 at
op 17"). Solved = c_eval > 0 of 128 (corrected grader); answer-only = c_answer > 0.

Writes results/final_report/op16_dip_count.csv (one row per op) and op16_dip_problems.csv (one row per big-number
problem). CPU only, seconds.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_style as ds  # noqa: E402
import deck_s15_success_by_level_bandits as src  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/final_report"


def test_problems() -> pd.DataFrame:
    rows = []
    for f in sorted((REPO / "data/testsets/hard").glob("op*-34.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            vals = [int(x) for x in re.findall(r"\d+", r["solution"])]
            rows.append({"uid": r["uid"], "op": r["op"], "mode": r["mode"], "max_value": max(vals),
                         "big": max(vals) > 100})
    return pd.DataFrame(rows)


def arm_tables() -> dict[str, pd.DataFrame]:
    t = {a: ds.per_problem("B", a) for a in src.OLD}
    t.update({b: src.bandit_table(src.RUN[b]) for b in src.BANDITS})
    return t


def main():
    p = test_problems()
    assert len(p) == 204 and p.uid.is_unique
    nf = p[p["mode"] == "normalforward"].copy()
    tabs = arm_tables()
    assert len(tabs) == 10
    for a, d in tabs.items():
        h = d[d.split == "test_hard"].set_index("uid")
        assert set(nf.uid) <= set(h.index), a
        assert (h.loc[nf.uid, "n"] == 128).all(), a
        nf[f"eval_{a}"] = h.loc[nf.uid, "c_eval"].to_numpy()
        nf[f"ans_{a}"] = h.loc[nf.uid, "c_answer"].to_numpy()
    ev = [f"eval_{a}" for a in tabs]
    an = [f"ans_{a}" for a in tabs]
    nf["arms_solving"] = (nf[ev] > 0).sum(axis=1)
    nf["arms_solving_answer_only"] = (nf[an] > 0).sum(axis=1)
    rows = []
    for op, g in nf.groupby("op"):
        b = g[g.big]
        rows.append({"op": op, "normal_problems": len(g), "big_number": len(b),
                     "big_never_solved_any_arm": int((b.arms_solving == 0).sum()),
                     "big_never_solved_answer_only": int((b.arms_solving_answer_only == 0).sum()),
                     "small_never_solved_any_arm": int((g[~g.big].arms_solving == 0).sum())})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "op16_dip_count.csv", index=False)
    nf[nf.big][["uid", "op", "max_value", "arms_solving", "arms_solving_answer_only"]].sort_values(
        ["op", "uid"]).to_csv(OUT / "op16_dip_problems.csv", index=False)
    # Does the dip survive without the big-number problems? pass@128 (%) at op 16 and 17 per arm, all vs small only.
    per_arm = []
    for a in tabs:
        r = {"arm": a}
        for op in (16, 17):
            g = nf[nf.op == op]
            r[f"p128_op{op}_all"] = 100 * (g[f"eval_{a}"] > 0).mean()
            r[f"p128_op{op}_small"] = 100 * (g[~g.big][f"eval_{a}"] > 0).mean()
        per_arm.append(r)
    pa = pd.DataFrame(per_arm)
    pa.to_csv(OUT / "op16_dip_by_arm.csv", index=False, float_format="%.1f")
    print(out.to_string(index=False))
    print(nf[nf.big & nf.op.between(16, 17)][["uid", "op", "max_value", "arms_solving",
                                               "arms_solving_answer_only"]].to_string(index=False))
    print(pa.to_string(index=False, float_format="%.1f"))
    for k in ("all", "small"):
        print(k, "arms with op16 < op17:", int((pa[f"p128_op16_{k}"] < pa[f"p128_op17_{k}"]).sum()),
              "| mean op16 %.1f op17 %.1f" % (pa[f"p128_op16_{k}"].mean(), pa[f"p128_op17_{k}"].mean()))


if __name__ == "__main__":
    main()
