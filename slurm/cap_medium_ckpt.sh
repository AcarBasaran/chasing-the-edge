#!/bin/bash
# The capped bandit's step-25/50/75 models (Stage 1, seed 0) on the MEDIUM set: approved by Acar 2026-12-28,
# about 1.1 GPU-h. Puts its medium curve next to tau=0.1's (docs/bandit_v2.md 11.5, reading fixed before the eval).
# Same protocol as every eval: slurm/gate1_eval.sbatch array task 20 (medium), pass@128, T=0.7; graded by
# eval/export_base_per_problem.py (fixed parser). The models are the copies kept in home, so a scratch reset cannot
# remove them; each eval writes to a new run dir (<run>/eval_ckpt_step<S>_medium), nothing existing is touched.
# The three evals run one after another (no concurrent vLLM starts), queued behind <after_jobid>; then one CPU job
# exports, copies to home and runs eval/cap_medium_curve.py (slurm/cap_medium_export.sh).
#   bash slurm/cap_medium_ckpt.sh <after_jobid>      (login node: only calls sbatch; afterany)
set -euo pipefail
AFTER="${1:?job id to queue behind (afterany)}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
set +u; module load git 2>/dev/null || true; set -u
[[ -z "$(git -C "${HERE}" status --porcelain --untracked-files=no)" ]] || { echo "commit first"; exit 1; }
SHA="$(git -C "${HERE}" rev-parse --short HEAD)"
export EDGE_REPO; EDGE_REPO="$(bash "${HERE}/slurm/pin.sh" "${SHA}")"
RUN=bandit_exp3_cap_fixedreward_s0
ART="$(dirname "${HERE}")/chasing-the-edge-artifacts/stage1/${RUN}"
cd "${EDGE_REPO}"
source slurm/env.sh
R="${EDGE_SCRATCH}/outputs/runs/${RUN}"
for s in 25 50 75; do
  [[ -f "${ART}/hf/step${s}/model.safetensors" ]] || { echo "no model ${ART}/hf/step${s}"; exit 1; }
  [[ ! -e "${R}/eval_ckpt_step${s}_medium" ]] || { echo "${R}/eval_ckpt_step${s}_medium exists: not overwriting"; exit 1; }
done
prev="${AFTER}"; ids=()
for s in 25 50 75; do
  id=$(MODEL="${ART}/hf/step${s}" RUN_DIR="${R}/eval_ckpt_step${s}_medium" sbatch --parsable \
       --dependency="afterany:${prev}" --job-name="eval-capmed-${s}" --array=20 --time=01:00:00 slurm/gate1_eval.sbatch)
  ids+=("${id}"); prev="${id}"
done
ex=$(sbatch --parsable --dependency="afterany:${prev}" --job-name=c-capmed-export --time=01:00:00 \
     slurm/run_cpu.sbatch "bash slurm/cap_medium_export.sh ${HERE}")
echo "== cap medium curve $(date -Is): commit ${SHA}, pinned copy ${EDGE_REPO}; after ${AFTER}: eval ${ids[*]} (steps 25/50/75, medium, sequential) -> export ${ex}" \
  | tee -a "${HERE}/results/mechanism/cap_medium_chain.txt"
