#!/bin/bash
# Copy a Stage 1 run's small outputs from scratch to home, so a scratch reset cannot delete them (it did on
# 2026-12-23). Copies whatever exists; queued twice per run (after training, after analysis), afterany.
#   bash slurm/stage1_copyback.sh <run_id>        (STAGE1_HOME = destination, set by slurm/stage1_chain.sh)
set -euo pipefail
source "${EDGE_REPO:?}/slurm/env.sh"
RUN_ID="${1:?run id}"; R="${EDGE_SCRATCH}/outputs/runs/${RUN_ID}"; DEST="${STAGE1_HOME:?}/${RUN_ID}"
mkdir -p "${DEST}"
for f in sampler_log.jsonl train.log git.txt resolved_config.yaml timing.csv edge_speed.csv edge_speed.png; do
  [[ -f "${R}/${f}" ]] && cp -p "${R}/${f}" "${DEST}/"
done
if [[ -d "${R}/eval/graph" ]]; then
  mkdir -p "${DEST}/eval"; find "${R}/eval/graph" -name '*score_report*' -exec cp -p {} "${DEST}/eval/" \;
fi
for f in "results/per_problem_fixed/${RUN_ID}.csv" results/newly_solved_fixed.csv; do
  [[ -f "${EDGE_REPO}/${f}" ]] && cp -p "${EDGE_REPO}/${f}" "${DEST}/"
done
ls -la "${DEST}"
