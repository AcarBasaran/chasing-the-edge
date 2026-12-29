#!/bin/bash
# Stage 1 canary for the two bandit_exp3 runs, the first runs of Exp3Bandit's plan_batch / end_step hooks inside
# real verl. Waits until each run has logged 8 steps, then checks that the realised batch is the planned one and
# the sampler state is sane. A run that fails is cancelled, with the reason in $EDGE_SCRATCH/outputs/watchdog.log.
#   bash slurm/stage1_canary.sh <run_id>=<train_jobid> ...     (queued by slurm/stage1_chain.sh, after: the jobs)
set -uo pipefail
source "${EDGE_REPO:?}/slurm/env.sh"
for pair in "$@"; do
  run="${pair%%=*}"; job="${pair##*=}"
  log="${EDGE_SCRATCH}/outputs/runs/${run}/sampler_log.jsonl"
  for _ in $(seq 1 150); do                      # up to 2.5 h (step 1 normally at ~15 min, a step <= 7 min)
    n=$(grep -c '"event": "step"' "${log}" 2>/dev/null || true)
    (( ${n:-0} >= 8 )) && break
    squeue -h -j "${job}" 2>/dev/null | grep -q . || break
    sleep 60
  done
  if [[ ! -s "${log}" ]] && ! squeue -h -j "${job}" 2>/dev/null | grep -q .; then
    echo "[canary] ${run}: job ${job} is not running and wrote no sampler log -- nothing to check"; continue
  fi
  if "${EDGE_PY}" - "${log}" <<'EOF'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
init = next(r for r in rows if r["event"] == "init")
steps = [r for r in rows if r["event"] == "step"]
assert init["method"] == "bandit_exp3", init["method"]
assert len(steps) >= 8, f"only {len(steps)} steps logged"
B, G = init["batch_size"], 6
for r in steps:
    t, c = r["step"], {int(k): v for k, v in r["chosen"].items()}
    n = {int(k): v for k, v in r["n"].items()}
    assert sum(c.values()) == B, (t, "planned prompts", sum(c.values()))
    assert sorted(c) == list(range(11, 21)), (t, "levels", sorted(c))
    assert min(c.values()) >= math.floor(0.01 * B), (t, "1% floor", c)
    assert n == {L: G * k for L, k in c.items()}, (t, "realised batch != plan", n, c)
    st = r["state"]
    assert abs(st["eta"] - math.sqrt(8 * math.log(10) / 100)) < 1e-9, (t, "eta", st["eta"])
    assert abs(sum(st["pi"].values()) - 1) < 1e-3, (t, "pi sum", sum(st["pi"].values()))
    assert all(math.isfinite(v) for v in st["w"].values()), (t, "w", st["w"])
    if t < 5:
        assert max(c.values()) - min(c.values()) <= 1, (t, "not uniform before the window fills", c)
print(f"[canary] {len(steps)} steps OK; last plan {steps[-1]['chosen']}; cap {steps[-1]['state']['cap']}")
EOF
  then
    echo "[canary] ${run}: OK"
  else
    echo "[canary] ${run}: batch-plan check FAILED -- cancelling job ${job}"
    echo "$(date -Is) CANCEL(canary) ${job} ${run}: Exp3Bandit batch-plan check failed (see canary log)" \
      >> "${EDGE_SCRATCH}/outputs/watchdog.log"
    scancel "${job}"
  fi
done
