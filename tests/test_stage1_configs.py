"""Stage 1 (docs/bandit_v2.md section 5): the three bandit runs differ from the column-B arms only in data.sampler,
and the old bandit under the fixed grader differs from the column-A bandit only in the reward."""
from pathlib import Path

import pytest
import yaml

CFG = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CFG / f"{name}.yaml").read_text())


def test_old_bandit_fixedreward_is_old_bandit_plus_fixed_reward():
    old, new = load("rl_bandit"), load("rl_bandit_fixedreward")
    assert new["data"]["sampler"] == old["data"]["sampler"]
    assert new["defaults"] == old["defaults"] and new["hydra"] == old["hydra"]
    assert "custom_reward_function" not in old
    assert set(new) == set(old) | {"custom_reward_function"}


@pytest.mark.parametrize("name", ["rl_bandit_fixedreward", "rl_bandit_exp3_fixedreward",
                                  "rl_bandit_exp3_cap_fixedreward"])
def test_stage1_runs_use_the_column_b_reward_and_base(name):
    ref, cfg = load("rl_fixed_band_fixedreward"), load(name)
    assert cfg["custom_reward_function"] == ref["custom_reward_function"]
    assert cfg["defaults"] == ref["defaults"] and cfg["hydra"] == ref["hydra"]
    assert set(cfg) == set(ref)              # nothing but data.sampler differs from the fixed-band B config
    assert set(cfg["data"]) == {"sampler"}


def test_canary_accepts_a_real_adapter_log_and_rejects_a_batch_that_differs_from_the_plan(tmp_path):
    """slurm/stage1_canary.sh cancels a GPU run whose check fails, so a false alarm costs a good run: run its exact
    check on a log written by the real adapter (fake batches, 10 steps, both new arms), then on a corrupted copy."""
    import json
    import re
    import subprocess
    import sys

    import numpy as np
    from samplers.mock import FakeBatch, FakePool
    from samplers.verl_adapter import EdgeCurriculumSampler

    script = (CFG.parent / "slurm" / "stage1_canary.sh").read_text()
    check = re.search(r"<<'EOF'\n(.*?)\nEOF\n", script, re.S).group(1)
    (tmp_path / "check.py").write_text(check)
    for cap in (None, 0.3):
        kw = {"gamma": 0.1, "window": 5, "min_samples": 64, **({"cap": cap} if cap else {})}
        log = tmp_path / f"cap{cap}.jsonl"
        pool = FakePool(300, 0.5, np.random.default_rng(0))
        s = EdgeCurriculumSampler(pool, {"train_batch_size": 1024, "sampler": {
            "method": "bandit_exp3", "method_kwargs": kw, "total_steps": 100, "probe_every": 0, "seed": 0,
            "log_path": str(log)}})
        it, rng = iter(s), np.random.default_rng(1)
        for step in range(10):
            lv = pool.levels[np.array([next(it) for _ in range(1024)])]
            p = np.clip(0.05 + 0.03 * step * (lv == 13) + 0.5 * (lv <= 12), 0, 0.9)
            succ = rng.random((1024, 6)) < p[:, None]
            s.update(FakeBatch(succ.reshape(-1).astype(float), np.repeat(lv, 6),
                               np.repeat(np.arange(1024) + step * 1024, 6).astype(str)))
        ok = subprocess.run([sys.executable, str(tmp_path / "check.py"), str(log)], capture_output=True, text=True)
        assert ok.returncode == 0, ok.stdout + ok.stderr
        rows = [json.loads(l) for l in log.open()]
        for r in rows:
            if r.get("event") == "step" and r["step"] == 6:
                r["n"]["15"] += 6                       # the realised batch no longer matches the plan
        bad = tmp_path / "bad.jsonl"
        bad.write_text("".join(json.dumps(r) + "\n" for r in rows))
        no = subprocess.run([sys.executable, str(tmp_path / "check.py"), str(bad)], capture_output=True, text=True)
        assert no.returncode != 0 and "realised batch != plan" in no.stderr
