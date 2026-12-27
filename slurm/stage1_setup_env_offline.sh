#!/bin/bash
# Rebuild the env with no network, from a local wheelhouse (2026-12-27, after the 2026-12-23 scratch reset).
# Why: compute nodes download at ~0.2 MB/s (login node: ~45 MB/s), so slurm/setup_env.sh could not even fetch torch
# and the CUDA wheels within its time limit (job 2400225: torch alone took 57 min). Instead:
#   login node (downloads only, as eval/download_assets.py already documents for the model and data):
#     $EDGE_PY -m pip download --no-deps -r <lock minus flash-attn> -d $EDGE_SCRATCH/wheelhouse
#     + the flash-attn 2.8.3 sdist, + eval/download_assets.py --with-rl
#   this job (compute node): install exactly requirements-lock.txt from the wheelhouse (--no-deps, so the versions are
#     the locked ones, not a fresh resolution), then build flash-attn from source with slurm/build_flash_attn.sh.
#   sbatch --cpus-per-task=32 --mem=160G --time=03:00:00 slurm/run_cpu.sbatch 'bash slurm/stage1_setup_env_offline.sh'
set -euo pipefail
source "${EDGE_REPO:?}/slurm/env.sh"
W="${EDGE_SCRATCH}/wheelhouse"
export PIP_NO_INDEX=1 PIP_FIND_LINKS="${W}"
if [[ ! -x "${EDGE_PY}" ]]; then
  export CONDA_PKGS_DIRS="${EDGE_SCRATCH}/conda_pkgs"
  conda create --offline -y -p "${EDGE_SCRATCH}/envs/edge" python=3.12
fi
"${EDGE_PY}" --version
grep -viE '^flash.attn==' "${EDGE_REPO}/requirements-lock.txt" > "${W}/lock-no-flash.txt"
"${EDGE_PY}" -m pip install --no-deps -r "${W}/lock-no-flash.txt" 2>&1 | tail -3

# build_flash_attn.sh reads this constraints file, which slurm/install_verl_deps.sh writes on the online path.
cat > "${EDGE_SCRATCH}/constraints.txt" <<EOF
torch==2.7.1
torchvision==0.22.1
torchaudio==2.7.1
transformers==4.55.4
vllm==0.10.1.1
uvloop==0.21.0
EOF
bash "${EDGE_REPO}/slurm/build_flash_attn.sh"

"${EDGE_PY}" -c "import torch, transformers, vllm, numpy, tensordict, ray; print('torch', torch.__version__, 'tf', transformers.__version__, 'vllm', vllm.__version__, 'numpy', numpy.__version__, 'tensordict', tensordict.__version__, 'ray', ray.__version__)"
"${EDGE_PY}" -m pip freeze --exclude-editable | diff - "${EDGE_REPO}/requirements-lock.txt" \
  && echo "env matches requirements-lock.txt" || echo "WARNING: env differs from the lock file (see diff above)"
