#!/bin/bash
# Seeds 1 and 2 of bandit-exp3-cap and tau=0.1, fixed grader (approved by Acar 2026-12-28; decision rule in
# docs/bandit_v2.md section 10, committed before this chain was first submitted). The Stage 1 chain minus its setup
# and timeline evals, queued as one SLURM chain so it runs without a live session:
#   gate (CPU: env lock, code hashes, pool, tests, resolved configs of both arms vs the column-B fixed band)
#   -> 4 training runs, 1 A40 each, started 75 s apart (START_DELAY_S, read by slurm/rl_run.sbatch)
#   -> per run: slurm/post_run.sh at step 100 (merge, pass@128 easy/medium/hard, column-B analysis)
#               + steps 25/50/75 merged on CPU and kept (not evaluated)
#   -> a logs-only copy to home right after each training job (and, if training did not complete, cancellation of
#      that run's downstream jobs), a canary on the two cap runs, and a full copy of every run to home at the end.
# Every job runs from a pinned copy of this worktree's HEAD (slurm/pin.sh).
#   bash slurm/seeds_chain.sh            (login node: only calls sbatch)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
set +u; module load git 2>/dev/null || true; set -u     # jobs inherit PATH: git.txt records the commit
[[ -z "$(git -C "${HERE}" status --porcelain --untracked-files=no)" ]] || { echo "commit first"; exit 1; }
SHA="$(git -C "${HERE}" rev-parse --short HEAD)"
export EDGE_REPO; EDGE_REPO="$(bash "${HERE}/slurm/pin.sh" "${SHA}")"
export STAGE1_HOME="${HERE}/results/seeds_B"                                       # read by slurm/stage1_copyback.sh
export STAGE1_ARTIFACTS="$(dirname "${HERE}")/chasing-the-edge-artifacts/seeds_B"
mkdir -p "${STAGE1_HOME}" "${STAGE1_ARTIFACTS}"
cd "${EDGE_REPO}"
source slurm/env.sh
[[ -x "${EDGE_PY}" ]] || { echo "no env at ${EDGE_PY}"; exit 1; }
[[ -f "${EDGE_BASE_MODEL}/model.safetensors" && -d "${EDGE_DATA}/heldout" ]] || { echo "no model/data snapshot"; exit 1; }
[[ -s "${EDGE_SCRATCH}/data/pool_50k/manifest.json" ]] || { echo "no pool_50k"; exit 1; }
mkdir -p "${EDGE_SCRATCH}/logs" "${EDGE_SCRATCH}/outputs"
bash slurm/stall_watchdog.sh --submit >/dev/null 2>&1 || true     # second line of defence, as in drain_queue.sh

K=(--kill-on-invalid-dep=yes)
gate=$(GATE_CONFIGS="bandit_exp3_cap_fixedreward threshold_tau1_fixedreward" sbatch --parsable --job-name=c-gate-seeds \
       --time=02:00:00 slurm/run_cpu.sbatch 'bash slurm/stage1_gate.sh')
echo "== Seeds chain $(date -Is): commit ${SHA}, pinned copy ${EDGE_REPO}; gate ${gate} -> training (not held)" \
  | tee -a "${STAGE1_HOME}/chain.txt"

RUN_OPTS=(--gres=gpu:1 --cpus-per-task=12 --mem=40G --time=16:00:00)   # = slurm/stage1_chain.sh
declare -A TRAIN
RUNS=()
FINAL_DEPS=()
i=0
for spec in bandit_exp3_cap_fixedreward:1 threshold_tau1_fixedreward:1 bandit_exp3_cap_fixedreward:2 threshold_tau1_fixedreward:2; do
  arm="${spec%:*}"; seed="${spec#*:}"; run="${arm}_s${seed}"
  j=$(START_DELAY_S=$(( 75 * i )) sbatch --parsable "${K[@]}" --dependency="afterok:${gate}" --job-name="rl-${run}" \
        "${RUN_OPTS[@]}" slurm/rl_run.sbatch "${arm}" "${seed}" trainer.total_training_steps=100)
  TRAIN[${run}]="${j}"; RUNS+=("${run}")
  line="$(bash slurm/post_run.sh "${run}" "${j}" 100)"          # step 100: merge -> eval 19-21 -> analyse
  read -r m100 e100 an <<< "$(sed -E 's/.*merge ([0-9]+) -> eval ([0-9]+) .* analyse ([0-9]+).*/\1 \2 \3/' <<< "${line}")"
  mck=$(sbatch --parsable "${K[@]}" --dependency="afterok:${j}" --job-name="merge-ckpt-${run}" --time=01:00:00 \
        slurm/run_cpu.sbatch "bash slurm/merge_ckpt.sh ${run} 25 && bash slurm/merge_ckpt.sh ${run} 50 && bash slurm/merge_ckpt.sh ${run} 75")
  down="${m100} ${e100} ${an} ${mck}"
  c1=$(sbatch --parsable --dependency="afterany:${j}" --job-name="c-copy-${run}" --time=00:30:00 slurm/run_cpu.sbatch \
       "bash slurm/stage1_copyback.sh ${run} || true; s=\$(sacct -n -X -j ${j} -o State | head -1 | tr -d ' '); if [[ \${s} != COMPLETED ]]; then echo \"training ${j} ended \${s}: cancelling ${down}\"; scancel ${down}; fi")
  FINAL_DEPS+=("${an}" "${mck}")
  echo "${run}: train ${j} (start delay $(( 75 * i )) s) | step 100: merge ${m100} -> eval ${e100} -> analyse ${an} | steps 25/50/75: merge ${mck} (kept, not evaluated) | logs to home ${c1}" \
    | tee -a "${STAGE1_HOME}/chain.txt"
  i=$(( i + 1 ))
done
fin=$(sbatch --parsable --dependency="afterany:$(IFS=:; echo "${FINAL_DEPS[*]}")" --job-name=c-seeds-final --time=03:00:00 \
      slurm/run_cpu.sbatch "for r in ${RUNS[*]}; do bash slurm/stage1_copyback.sh \${r}; done")
can=$(sbatch --parsable --dependency="after:${TRAIN[bandit_exp3_cap_fixedreward_s1]}:${TRAIN[bandit_exp3_cap_fixedreward_s2]}" \
      --job-name=c-canary-seeds --time=03:00:00 slurm/run_cpu.sbatch \
      "bash slurm/stage1_canary.sh bandit_exp3_cap_fixedreward_s1=${TRAIN[bandit_exp3_cap_fixedreward_s1]} bandit_exp3_cap_fixedreward_s2=${TRAIN[bandit_exp3_cap_fixedreward_s2]}")
echo "full copy to home ${fin}; canary (cap runs) ${can}; training jobs: ${TRAIN[*]}" | tee -a "${STAGE1_HOME}/chain.txt"
