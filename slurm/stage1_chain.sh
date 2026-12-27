#!/bin/bash
# Stage 1 (docs/bandit_v2.md section 5), queued as one SLURM chain so it runs without a live session:
#   env lock -> RL pool rebuild -> gate (CPU)  ->  3 training runs, seed 0, 1 A40 each  ->  slurm/post_run.sh each
#   (merge, pass@128 on easy/medium/hard, column-B analysis), plus a canary on the two bandit_exp3 runs and a
#   copy of every run's small outputs to home (after training and after analysis).
# Every job runs from a pinned copy of this worktree's HEAD (slurm/pin.sh), so later edits cannot change a job.
#   bash slurm/stage1_chain.sh <setup_env_jobid | none>      (login node: only calls sbatch)
set -euo pipefail
SETUP_JOB="${1:?setup_env job id to wait for (afterok), or none if the env is built}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
set +u; module load git 2>/dev/null || true; set -u     # jobs inherit PATH: git.txt records the commit
[[ -z "$(git -C "${HERE}" status --porcelain --untracked-files=no)" ]] || { echo "commit first"; exit 1; }
SHA="$(git -C "${HERE}" rev-parse --short HEAD)"
export EDGE_REPO; EDGE_REPO="$(bash "${HERE}/slurm/pin.sh" "${SHA}")"
export STAGE1_HOME="${HERE}/results/stage1"; mkdir -p "${STAGE1_HOME}"
cd "${EDGE_REPO}"
source slurm/env.sh
mkdir -p "${EDGE_SCRATCH}/logs" "${EDGE_SCRATCH}/outputs"
bash slurm/stall_watchdog.sh --submit >/dev/null 2>&1 || true     # second line of defence, as in drain_queue.sh

K=(--kill-on-invalid-dep=yes)
DEP=(); [[ "${SETUP_JOB}" == none ]] || DEP=(--dependency="afterok:${SETUP_JOB}")
lock=$(sbatch --parsable "${K[@]}" "${DEP[@]}" --job-name=c-envlock --time=01:00:00 \
       slurm/run_cpu.sbatch 'bash slurm/stage1_envlock.sh')
pool=$(sbatch --parsable "${K[@]}" --dependency="afterok:${lock}" --job-name=c-pool --time=03:00:00 \
       slurm/run_cpu.sbatch '[[ -s $EDGE_SCRATCH/data/pool_50k/manifest.json ]] && echo "pool_50k exists (the gate checks it)" || $EDGE_PY samplers/build_pool.py --per-level 50000 --filter-max-prompt-len 1024 --drop-val')
gate=$(sbatch --parsable "${K[@]}" --dependency="afterok:${pool}" --job-name=c-gate --time=02:00:00 \
       slurm/run_cpu.sbatch 'bash slurm/stage1_gate.sh')
{ echo "== Stage 1 chain $(date -Is): commit ${SHA}, pinned copy ${EDGE_REPO}"
  echo "setup_env ${SETUP_JOB} -> envlock ${lock} -> pool ${pool} -> gate ${gate} -> training"; } \
  | tee -a "${STAGE1_HOME}/chain.txt"

RUN_OPTS=(--gres=gpu:1 --cpus-per-task=12 --mem=40G --time=16:00:00)   # = slurm/drain_queue.sh (every 1-GPU run)
declare -A TRAIN
for arm in bandit_exp3_fixedreward bandit_exp3_cap_fixedreward bandit_fixedreward; do
  run="${arm}_s0"
  j=$(sbatch --parsable "${K[@]}" --dependency="afterok:${gate}" --job-name="rl-${arm}" "${RUN_OPTS[@]}" \
        slurm/rl_run.sbatch "${arm}" 0 trainer.total_training_steps=100)
  TRAIN[${arm}]="${j}"
  line="$(bash slurm/post_run.sh "${run}" "${j}" 100)"
  an="${line##* }"
  c1=$(sbatch --parsable --dependency="afterany:${j}" --job-name="c-copy-${arm}" --time=00:20:00 \
        slurm/run_cpu.sbatch "bash slurm/stage1_copyback.sh ${run}")
  c2=$(sbatch --parsable --dependency="afterany:${an}" --job-name="c-copy-${arm}" --time=00:20:00 \
        slurm/run_cpu.sbatch "bash slurm/stage1_copyback.sh ${run}")
  echo "${line}; copy to home ${c1} (after training), ${c2} (after analysis)" | tee -a "${STAGE1_HOME}/chain.txt"
done
can=$(sbatch --parsable --dependency="after:${TRAIN[bandit_exp3_fixedreward]}:${TRAIN[bandit_exp3_cap_fixedreward]}" \
      --job-name=c-canary --time=03:00:00 slurm/run_cpu.sbatch \
      "bash slurm/stage1_canary.sh bandit_exp3_fixedreward_s0=${TRAIN[bandit_exp3_fixedreward]} bandit_exp3_cap_fixedreward_s0=${TRAIN[bandit_exp3_cap_fixedreward]}")
echo "canary ${can} (starts with the two bandit_exp3 runs)" | tee -a "${STAGE1_HOME}/chain.txt"
