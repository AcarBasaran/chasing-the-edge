#!/bin/bash
# Stage 1 (docs/bandit_v2.md section 5), queued as one SLURM chain so it runs without a live session:
#   offline env build -> RL pool -> gate (CPU)
#   -> 3 training runs, seed 0, 1 A40 each (submitted HELD: GPU work starts only after `scontrol release`)
#   -> per run: slurm/post_run.sh at step 100 (merge, pass@128 easy/medium/hard, column-B analysis)
#               + the timeline: merge steps 25/50/75 -> hard-set pass@128 at each -> per-problem tables
#   -> timeline table across arms (eval/stage1_timeline.py) and a full copy of every run to home.
#   Also: a canary on the two bandit_exp3 runs, a logs-only copy right after each training job, and, if a training
#   job does not complete, cancellation of that run's downstream jobs (this cluster leaves them pending forever).
# Every job runs from a pinned copy of this worktree's HEAD (slurm/pin.sh), so later edits cannot change a job.
# Prerequisites (login node, downloads only): $EDGE_SCRATCH/wheelhouse (see slurm/stage1_setup_env_offline.sh) and
# the model/data snapshots (eval/download_assets.py --with-rl).
#   bash slurm/stage1_chain.sh [--no-hold] [--skip-setup]      (login node: only calls sbatch)
#   --skip-setup: the env is already built and was verified by a gate (re-running setup rebuilds flash-attn, 23 min).
# The three runs start 75 s apart (START_DELAY_S 0/75/150, read by slurm/rl_run.sbatch): simultaneous Ray head starts
# pushed the dashboard agent past the raylet's wait on 2026-12-27.
set -euo pipefail
HOLD=(--hold); SKIP_SETUP=0
for a in "$@"; do
  case "${a}" in --no-hold) HOLD=() ;; --skip-setup) SKIP_SETUP=1 ;; *) echo "unknown option ${a}"; exit 2 ;; esac
done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
set +u; module load git 2>/dev/null || true; set -u     # jobs inherit PATH: git.txt records the commit
[[ -z "$(git -C "${HERE}" status --porcelain --untracked-files=no)" ]] || { echo "commit first"; exit 1; }
SHA="$(git -C "${HERE}" rev-parse --short HEAD)"
export EDGE_REPO; EDGE_REPO="$(bash "${HERE}/slurm/pin.sh" "${SHA}")"
export STAGE1_HOME="${HERE}/results/stage1"
export STAGE1_ARTIFACTS="$(dirname "${HERE}")/chasing-the-edge-artifacts/stage1"
mkdir -p "${STAGE1_HOME}" "${STAGE1_ARTIFACTS}"
cd "${EDGE_REPO}"
source slurm/env.sh
[[ -f "${EDGE_SCRATCH}/wheelhouse/flash_attn-2.8.3.tar.gz" ]] || { echo "no wheelhouse"; exit 1; }
[[ -f "${EDGE_BASE_MODEL}/model.safetensors" && -d "${EDGE_DATA}/heldout" ]] || { echo "no model/data snapshot"; exit 1; }
mkdir -p "${EDGE_SCRATCH}/logs" "${EDGE_SCRATCH}/outputs"
bash slurm/stall_watchdog.sh --submit >/dev/null 2>&1 || true     # second line of defence, as in drain_queue.sh

K=(--kill-on-invalid-dep=yes)
if (( SKIP_SETUP )); then
  [[ -x "${EDGE_PY}" ]] || { echo "--skip-setup but no env at ${EDGE_PY}"; exit 1; }
  setup="skipped"; PDEP=()
else
  setup=$(sbatch --parsable --job-name=c-setup-offline --cpus-per-task=32 --mem=160G --time=03:00:00 \
          slurm/run_cpu.sbatch 'bash slurm/stage1_setup_env_offline.sh')
  PDEP=(--dependency="afterok:${setup}")
fi
pool=$(sbatch --parsable "${K[@]}" "${PDEP[@]}" --job-name=c-pool --time=03:00:00 \
       slurm/run_cpu.sbatch '[[ -s $EDGE_SCRATCH/data/pool_50k/manifest.json ]] && echo "pool_50k exists (the gate checks it)" || $EDGE_PY samplers/build_pool.py --per-level 50000 --filter-max-prompt-len 1024 --drop-val')
gate=$(sbatch --parsable "${K[@]}" --dependency="afterok:${pool}" --job-name=c-gate --time=02:00:00 \
       slurm/run_cpu.sbatch 'bash slurm/stage1_gate.sh')
{ echo "== Stage 1 chain $(date -Is): commit ${SHA}, pinned copy ${EDGE_REPO}"
  echo "setup (offline) ${setup} -> pool ${pool} -> gate ${gate} -> training (${HOLD[*]:-not held})"; } \
  | tee -a "${STAGE1_HOME}/chain.txt"

RUN_OPTS=(--gres=gpu:1 --cpus-per-task=12 --mem=40G --time=16:00:00)   # = slurm/drain_queue.sh (every 1-GPU run)
declare -A TRAIN
FINAL_DEPS=()
i=0
for arm in bandit_exp3_fixedreward bandit_exp3_cap_fixedreward bandit_fixedreward; do
  run="${arm}_s0"; R="${EDGE_SCRATCH}/outputs/runs/${run}"
  j=$(START_DELAY_S=$(( 75 * i )) sbatch --parsable "${HOLD[@]}" "${K[@]}" --dependency="afterok:${gate}" --job-name="rl-${arm}" "${RUN_OPTS[@]}" \
        slurm/rl_run.sbatch "${arm}" 0 trainer.total_training_steps=100)
  TRAIN[${arm}]="${j}"
  line="$(bash slurm/post_run.sh "${run}" "${j}" 100)"          # step 100: merge -> eval 19-21 -> analyse
  read -r m100 e100 an <<< "$(sed -E 's/.*merge ([0-9]+) -> eval ([0-9]+) .* analyse ([0-9]+).*/\1 \2 \3/' <<< "${line}")"
  # timeline: steps 25/50/75, hard set, same protocol and output layout as slurm/ckpt_eval.sh
  mck=$(sbatch --parsable "${K[@]}" --dependency="afterok:${j}" --job-name="merge-ckpt-${arm}" --time=01:00:00 \
        slurm/run_cpu.sbatch "bash slurm/merge_ckpt.sh ${run} 25 && bash slurm/merge_ckpt.sh ${run} 50 && bash slurm/merge_ckpt.sh ${run} 75")
  ev=()
  for s in 25 50 75; do
    ev+=("$(MODEL="${R}/hf/step${s}" RUN_DIR="${R}/eval_ckpt_step${s}" sbatch --parsable "${K[@]}" \
            --dependency="afterok:${mck}" --job-name="eval-ckpt-${arm}-${s}" --array=21 --time=01:00:00 \
            slurm/gate1_eval.sbatch)")
  done
  xcmd="mkdir -p results/per_problem_ckpt_fixed; rc=0"
  for s in 25 50 75; do
    xcmd+="; \$EDGE_PY eval/export_base_per_problem.py --run-dir ${R}/eval_ckpt_step${s} --ckname step${s} --val-levels none --sets hard --out results/per_problem_ckpt_fixed/${run}_step${s}.csv || rc=1"
  done
  xck=$(sbatch --parsable --dependency="afterany:$(IFS=:; echo "${ev[*]}")" --job-name="export-ckpt-${arm}" \
        slurm/run_cpu.sbatch "${xcmd}; exit \${rc}")
  down="${m100} ${e100} ${an} ${mck} ${ev[*]} ${xck}"
  c1=$(sbatch --parsable --dependency="afterany:${j}" --job-name="c-copy-${arm}" --time=00:30:00 slurm/run_cpu.sbatch \
       "bash slurm/stage1_copyback.sh ${run} || true; s=\$(sacct -n -X -j ${j} -o State | head -1 | tr -d ' '); if [[ \${s} != COMPLETED ]]; then echo \"training ${j} ended \${s}: cancelling ${down}\"; scancel ${down}; fi")
  FINAL_DEPS+=("${an}" "${xck}")
  i=$(( i + 1 ))
  echo "${run}: train ${j} (start delay $(( 75 * (i - 1) )) s) | step 100: merge ${m100} -> eval ${e100} -> analyse ${an} | steps 25/50/75: merge ${mck} -> eval ${ev[*]} -> export ${xck} | logs to home ${c1}" \
    | tee -a "${STAGE1_HOME}/chain.txt"
done
fin=$(sbatch --parsable --dependency="afterany:$(IFS=:; echo "${FINAL_DEPS[*]}")" --job-name=c-stage1-final --time=03:00:00 \
      slurm/run_cpu.sbatch "\$EDGE_PY eval/stage1_timeline.py ${STAGE1_HOME}/timeline_hard_B.csv; for r in bandit_exp3_fixedreward_s0 bandit_exp3_cap_fixedreward_s0 bandit_fixedreward_s0; do bash slurm/stage1_copyback.sh \${r}; done")
can=$(sbatch --parsable --dependency="after:${TRAIN[bandit_exp3_fixedreward]}:${TRAIN[bandit_exp3_cap_fixedreward]}" \
      --job-name=c-canary --time=03:00:00 slurm/run_cpu.sbatch \
      "bash slurm/stage1_canary.sh bandit_exp3_fixedreward_s0=${TRAIN[bandit_exp3_fixedreward]} bandit_exp3_cap_fixedreward_s0=${TRAIN[bandit_exp3_cap_fixedreward]}")
{ echo "timeline table + full copy to home ${fin}; canary ${can}"
  echo "training jobs: ${TRAIN[*]}  (release when approved: scontrol release ${TRAIN[*]})"; } | tee -a "${STAGE1_HOME}/chain.txt"
