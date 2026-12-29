"""Exp3Bandit (bandit-exp3 / bandit-exp3-cap), 2026-12-13."""
import math
from collections import Counter

import numpy as np
import pytest

from samplers.core import Bandit, Exp3Bandit, make_sampler
from samplers.mock import FakeBatch, FakePool
from samplers.verl_adapter import EdgeCurriculumSampler


def feed(b: Exp3Bandit, rates: dict, n: int = 60):
    for L, p in rates.items():
        b.update(L, p, n=n)
    b.end_step()


def test_defaults_arms_floor_and_hedge_rate():
    b = Exp3Bandit()
    assert b.levels == tuple(range(11, 21))
    assert b.eta == pytest.approx(math.sqrt(8 * math.log(10) / 100))
    assert b.share_alpha == pytest.approx(0.01)
    pi = b.policy()
    assert sum(pi.values()) == pytest.approx(1.0)
    assert all(v == pytest.approx(0.1) for v in pi.values())       # uniform before any reward


def test_plan_batch_exact_size_and_one_percent_floor():
    b = Exp3Bandit(seed=3)
    b.w = {L: (8.0 if L == 13 else 0.0) for L in b.levels}           # extreme preference for op 13
    plan = b.plan_batch(1024)
    c = Counter(plan)
    assert len(plan) == 1024
    assert set(c) == set(range(11, 21))
    assert min(c.values()) >= 10                                     # gamma / K * 1024 = 10.24
    assert c.most_common(1)[0][0] == 13


def test_no_reward_until_window_full_then_rising_arm_wins():
    b = Exp3Bandit(window=5, seed=0)
    for t in range(4):
        feed(b, {L: 0.1 for L in b.levels})
        assert all(v == 0.0 for v in b.w.values())                  # no full window yet
    for t in range(4, 30):
        rates = {L: 0.1 for L in b.levels}
        rates[15] = min(0.05 + 0.02 * t, 0.9)                         # op 15 improves, others flat
        feed(b, rates)
    pi = b.policy()
    assert max(pi, key=pi.get) == 15


def test_absolute_slope_pays_for_forgetting():
    b = Exp3Bandit(window=5, seed=0)
    for t in range(30):
        rates = {L: 0.3 for L in b.levels}
        rates[12] = max(0.8 - 0.02 * t, 0.0)                          # op 12 is being forgotten
        feed(b, rates)
    pi = b.policy()
    assert max(pi, key=pi.get) == 12


def test_cap_stops_paying_above_c():
    rates_fn = lambda t: {**{L: 0.02 for L in range(11, 21)}, 12: min(0.4 + 0.02 * t, 0.9),
                          16: min(0.0 + 0.008 * t, 0.25)}
    plain, capped = Exp3Bandit(seed=0), Exp3Bandit(cap=0.3, seed=0)
    for t in range(20):
        feed(plain, rates_fn(t)); feed(capped, rates_fn(t))
    assert plain.last_raw[12] > 0 and capped.last_raw[12] == 0.0        # op 12 is above 0.3: unpaid
    pc = capped.policy()
    assert max(pc, key=pc.get) == 16
    assert pc[12] < plain.policy()[12]


def test_min_samples_and_level_outside_arms_ignored():
    b = Exp3Bandit(window=3, min_samples=64, seed=0)
    for t in range(5):
        b.update(13, 0.5, n=6)          # 3 x 6 = 18 answers in the window < 64
        b.update(5, 1.0, n=600)         # not an arm
        b.end_step()
    assert 13 not in b.last_raw and 5 not in b.w


def test_rescale_maps_quantiles_to_unit_interval():
    b = Exp3Bandit(seed=0)
    b._res = [float(x) for x in range(101)]       # quantiles: 20 -> -1, 80 -> +1
    assert b._rescale(10.0) == -1.0 and b._rescale(90.0) == 1.0
    assert b._rescale(50.0) == pytest.approx(0.0)


def test_registry_and_old_bandit_unchanged():
    assert isinstance(make_sampler("bandit_exp3", cap=0.3), Exp3Bandit)
    old = make_sampler("bandit", alpha=0.3, epsilon=0.1)
    assert type(old) is Bandit and old.needs_probes and old.levels == tuple(range(2, 21))
    assert not Exp3Bandit.needs_probes


def _adapter(method, kwargs, steps=12, B=1024, probe_every=0):
    pool = FakePool(300, 0.5, np.random.default_rng(0))
    cfg = {"train_batch_size": B, "sampler": {"method": method, "method_kwargs": kwargs, "total_steps": steps,
                                              "probe_every": probe_every, "seed": 0}}
    s = EdgeCurriculumSampler(pool, cfg)
    s._log = lambda rec: None
    return pool, s


def test_adapter_uses_plan_batch_no_probes_and_end_step():
    pool, s = _adapter("bandit_exp3", {}, steps=8)
    assert s.probe_every == 0 and s.core.horizon == 8
    it = iter(s)
    rng = np.random.default_rng(1)
    for step in range(8):
        idx = np.array([next(it) for _ in range(1024)])
        lv = pool.levels[idx]
        c = Counter(lv.tolist())
        assert set(c) == set(range(11, 21)) and min(c.values()) >= 10
        succ = rng.random((1024, 6)) < 0.3
        s.update(FakeBatch(succ.reshape(-1).astype(float), np.repeat(lv, 6),
                           np.repeat(np.arange(1024) + step * 1024, 6).astype(str)))
    assert s.core.t == 8                                   # end_step called once per step
    assert all(len(h) == 5 for h in s.core.hist.values())


def test_adapter_old_bandit_path_unchanged():
    pool, s = _adapter("bandit", {"alpha": 0.3, "epsilon": 0.1}, steps=3, probe_every=25)
    assert s.probe_every == 25 and not hasattr(s.core, "plan_batch") and not hasattr(s.core, "end_step")


@pytest.mark.parametrize("name,cap", [("rl_bandit_exp3_fixedreward", None), ("rl_bandit_exp3_cap_fixedreward", 0.3)])
def test_run_configs_build_the_intended_sampler(name, cap):
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml").read_text())
    s = cfg["data"]["sampler"]
    assert s["method"] == "bandit_exp3" and s["probe_every"] == 0
    b = make_sampler(s["method"], **s["method_kwargs"])
    assert b.cap == cap and b.levels == tuple(range(11, 21)) and b.window == 5 and b.min_samples == 64
    assert "reward_fn_fixed.py" in cfg["custom_reward_function"]["path"]
