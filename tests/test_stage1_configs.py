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
