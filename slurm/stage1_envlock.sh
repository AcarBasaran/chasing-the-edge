#!/bin/bash
# After slurm/setup_env.sh: bring every package to its requirements-lock.txt version. setup_env.sh pins only the key
# packages (torch, vLLM, transformers, flash-attn, numpy, uvloop) and warns on the rest; a rebuild weeks later pulls
# newer versions of everything unpinned, Ray included, whose flags and token auth slurm/rl_run.sbatch was written
# for (2.60). --no-deps installs exactly the locked set. slurm/stage1_gate.sh then checks the result.
#   sbatch slurm/run_cpu.sbatch 'bash slurm/stage1_envlock.sh'      (queued by slurm/stage1_chain.sh)
set -uo pipefail
source "${EDGE_REPO:?}/slurm/env.sh"
cd "${EDGE_REPO}"
if ! "${EDGE_PY}" -m pip install --no-deps -r requirements-lock.txt 2>&1 | tail -5; then
  echo "[envlock] bulk install failed; installing line by line"
  grep -vE '^\s*(#|$)' requirements-lock.txt | while read -r req; do
    "${EDGE_PY}" -m pip install -q --no-deps "${req}" >/dev/null 2>&1 || echo "[envlock] could not install ${req}"
  done
fi
"${EDGE_PY}" -m pip freeze --exclude-editable | diff - requirements-lock.txt \
  && echo "[envlock] env matches requirements-lock.txt exactly" \
  || echo "[envlock] differences above (slurm/stage1_gate.sh decides: locked packages must match, extras allowed)"
exit 0
