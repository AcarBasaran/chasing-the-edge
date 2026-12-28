#!/bin/bash
# Stage 1 gate (docs/bandit_v2.md section 5). The scratch reset of 2026-12-23 deleted the env, the RL pool and the
# gold cache; they were rebuilt by slurm/stage1_chain.sh. This job checks the rebuild and the code before the three
# Stage 1 training jobs, which depend on it (afterok). Any failed check exits non-zero, so no GPU job starts.
#   sbatch slurm/run_cpu.sbatch 'bash slurm/stage1_gate.sh'      (queued by slurm/stage1_chain.sh)
# GATE_CONFIGS (optional, space-separated config names without rl_): the runs whose resolved configs check 6 compares
# with the column-B fixed band. Default: the three Stage 1 arms. slurm/seeds_chain.sh sets it to its two arms.
set -euo pipefail
GATE_CONFIGS="${GATE_CONFIGS:-bandit_fixedreward bandit_exp3_fixedreward bandit_exp3_cap_fixedreward}"
source "${EDGE_REPO:?}/slurm/env.sh"
cd "${EDGE_REPO}"
fail() { echo "[gate] FAIL: $*"; exit 1; }
echo "[gate] repo ${EDGE_REPO} @ $(git rev-parse --short HEAD 2>/dev/null || echo ?)"

# 1. Every package in requirements-lock.txt at its locked version (extra packages are listed, not fatal).
"${EDGE_PY}" -m pip freeze --exclude-editable > "${EDGE_SCRATCH}/outputs/stage1_pip_freeze.txt"
"${EDGE_PY}" - "${EDGE_SCRATCH}/outputs/stage1_pip_freeze.txt" requirements-lock.txt <<'EOF' || fail "env differs from requirements-lock.txt"
import sys
def read(p):
    out = {}
    for l in open(p):
        l = l.strip()
        if l and not l.startswith("#") and "==" in l:
            k, v = l.split("==", 1); out[k.lower().replace("_", "-")] = v
    return out
have, lock = read(sys.argv[1]), read(sys.argv[2])
bad = {k: (v, have.get(k)) for k, v in lock.items() if have.get(k) != v}
extra = sorted(set(have) - set(lock))
print(f"[gate] lock: {len(lock)} packages, mismatched/missing {len(bad)}, extra {len(extra)} {extra[:10]}")
for k, (want, got) in sorted(bad.items()):
    print(f"[gate]   {k}: lock {want}, env {got}")
sys.exit(1 if bad else 0)
EOF
cd "${UPSTREAM}" && PYTHONPATH="${UPSTREAM}" "${EDGE_PY}" -c "
import torch, transformers, vllm, flash_attn, ray, verl.trainer.main_ppo
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
print('[gate] torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__,
      'flash_attn', flash_attn.__version__, 'ray', ray.__version__, '| verl import ok')" || fail "imports"
cd "${EDGE_REPO}"

# 2. The re-downloaded dataset is the one the test sets were drawn from (sha256 in data/testsets/manifest.json).
"${EDGE_PY}" - <<'EOF' || fail "dataset differs from November's (test split sha256)"
import hashlib, json, os, sys
m = json.load(open("data/testsets/manifest.json"))
src = os.path.join(os.environ["EDGE_DATA"], "test")
bad = []
for L, d in m["levels"].items():
    h = hashlib.sha256(open(os.path.join(src, d["source_file"]), "rb").read()).hexdigest()
    if h != d["source_sha256"]: bad.append(L)
print(f"[gate] test split sha256: {len(m['levels']) - len(bad)}/{len(m['levels'])} levels match", bad)
sys.exit(1 if bad else 0)
EOF

# 3. The rebuilt RL pool has the November row count (docs/gate1.md: 946,492 rows, op 2-20, max prompt 1024).
"${EDGE_PY}" - <<'EOF' || fail "pool_50k differs from November's"
import json, os, sys
d = os.path.join(os.environ["EDGE_SCRATCH"], "data", "pool_50k")
m = json.load(open(os.path.join(d, "manifest.json")))
rows = {int(L): sum(1 for l in open(os.path.join(d, v["file"])) if l.strip()) for L, v in m["levels"].items()}
tot = sum(rows.values())
print("[gate] pool_50k rows", tot, "per level", rows)
print("[gate] dropped (test/val/overlong):", {L: (v["test_overlap_dropped"], v["val_overlap_dropped"], v["overlong_dropped"]) for L, v in m["levels"].items()})
sys.exit(0 if (tot == 946492 and sorted(rows) == list(range(2, 21))) else 1)
EOF

# 4. Gold graphs for the test sets (rebuilt here once so the parallel eval tasks never race on them).
bash slurm/build_gold.sh easy medium hard

# 5. Tests: the 12 bandit-exp3 tests and the 5 Stage 1 tests (configs + canary self-test) must pass; in the full suite the only allowed
#    failures are the 4 known ones in test_headline_numbers.py (they fail identically on 00d3c28).
#    (No `tee /dev/stderr` here: in a SLURM job stderr IS the log file, and reopening it truncates the log -- the
#    2026-12-27 gate 2401305 lost everything printed before this step that way.)
out=$("${EDGE_PY}" -m pytest -q tests/test_bandit_exp3.py 2>&1 | tail -3 || true); echo "${out}"
grep -E "^12 passed" <<< "${out}" >/dev/null || fail "test_bandit_exp3.py"
out=$("${EDGE_PY}" -m pytest -q tests/test_stage1_configs.py 2>&1 | tail -3 || true); echo "${out}"
grep -E "^5 passed" <<< "${out}" >/dev/null || fail "test_stage1_configs.py"
"${EDGE_PY}" -m pytest -q -rfE tests > "${EDGE_SCRATCH}/outputs/stage1_pytest_full.txt" 2>&1 || true
tail -8 "${EDGE_SCRATCH}/outputs/stage1_pytest_full.txt"
if grep -E "^(FAILED|ERROR)" "${EDGE_SCRATCH}/outputs/stage1_pytest_full.txt" | grep -v "^FAILED tests/test_headline_numbers.py" | grep . >/dev/null; then
  fail "unexpected test failures (see outputs/stage1_pytest_full.txt)"
fi

# 6. Resolved configs: the three Stage 1 runs equal the column-B fixed band except data.sampler.
export PYTHONPATH="${UPSTREAM}:${EDGE_REPO}:${PYTHONPATH:-}"
OUT="${EDGE_SCRATCH}/outputs/cfgcheck_stage1"; mkdir -p "${OUT}"
cd "${UPSTREAM}"
for c in fixed_band_fixedreward ${GATE_CONFIGS}; do
  "${EDGE_PY}" -m verl.trainer.main_ppo --config-path "${EDGE_REPO}/configs" --config-name "rl_${c}" \
     trainer.experiment_name=cfgcheck trainer.total_training_steps=100 --cfg job --resolve > "${OUT}/${c}.yaml"
done
"${EDGE_PY}" - "${OUT}" ${GATE_CONFIGS} <<'EOF' || fail "resolved configs differ beyond data.sampler"
import sys, yaml
d = sys.argv[1]
def load(c):
    x = yaml.safe_load(open(f"{d}/{c}.yaml")); s = x["data"]["sampler"]
    keep = {k: s.pop(k) for k in ("method", "method_kwargs", "probe_every")}
    return x, keep
ref, _ = load("fixed_band_fixedreward")
ok = True
for c in sys.argv[2:]:
    x, s = load(c)
    same = x == ref
    ok &= same
    print(f"[gate] {c}: sampler {s} | rest identical to fixed_band_fixedreward: {same} | steps",
          x["trainer"]["total_training_steps"], "batch", x["data"]["train_batch_size"],
          "n", x["actor_rollout_ref"]["rollout"]["n"], "reward", x["custom_reward_function"]["path"].split("/")[-1])
    ok &= (x["trainer"]["total_training_steps"] == 100 and x["data"]["train_batch_size"] == 1024
           and x["actor_rollout_ref"]["rollout"]["n"] == 6
           and x["custom_reward_function"]["path"].endswith("reward/reward_fn_fixed.py"))
sys.exit(0 if ok else 1)
EOF
echo "[gate] all checks passed: Stage 1 training may start"
