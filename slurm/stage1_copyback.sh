#!/bin/bash
# Copy everything a later question could need from a Stage 1 run, scratch -> home, so a scratch reset cannot delete it
# (it did on 2026-12-23, taking every earlier run's checkpoints and logs). Copies whatever exists, so it is safe to
# run after training (logs only) and again at the end (everything). Queued by slurm/stage1_chain.sh.
#   STAGE1_HOME      (in the git worktree, small, committable): sampler log, train log (incl. the per-level tracking
#                    sweep), config/provenance, per-problem tables at steps 25/50/75/100, scorer reports
#   STAGE1_ARTIFACTS (outside git, large): merged models hf/step{25,50,75,100}, every eval's generations (gzipped)
#   bash slurm/stage1_copyback.sh <run_id>
set -euo pipefail
source "${EDGE_REPO:?}/slurm/env.sh"
RUN_ID="${1:?run id}"; R="${EDGE_SCRATCH}/outputs/runs/${RUN_ID}"
DEST="${STAGE1_HOME:?}/${RUN_ID}"; ART="${STAGE1_ARTIFACTS:?}/${RUN_ID}"
mkdir -p "${DEST}" "${ART}"
for f in sampler_log.jsonl train.log git.txt resolved_config.yaml timing.csv edge_speed.csv edge_speed.png; do
  [[ -f "${R}/${f}" ]] && cp -p "${R}/${f}" "${DEST}/"
done
for f in "results/per_problem_fixed/${RUN_ID}.csv" results/per_problem_ckpt_fixed/"${RUN_ID}"_step{25,50,75}.csv \
         results/newly_solved_fixed.csv; do
  [[ -f "${EDGE_REPO}/${f}" ]] && cp -p "${EDGE_REPO}/${f}" "${DEST}/"
done
for e in "${R}"/eval "${R}"/eval_ckpt_step*; do
  [[ -d "${e}" ]] || continue
  tag="$(basename "${e}")"
  if [[ -d "${e}/graph" ]]; then
    mkdir -p "${DEST}/${tag}"; find "${e}/graph" -name '*score_report*' -exec cp -p {} "${DEST}/${tag}/" \;
  fi
  while IFS= read -r g; do                       # generations: <eval>/gen/<set>/<ck>_id_generations.jsonl
    out="${ART}/${tag}/$(basename "$(dirname "${g}")")/$(basename "${g}").gz"
    [[ -s "${out}" && "${out}" -nt "${g}" ]] && continue
    mkdir -p "$(dirname "${out}")"; gzip -c "${g}" > "${out}.tmp" && mv "${out}.tmp" "${out}"
  done < <(find "${e}/gen" -name '*_id_generations.jsonl' 2>/dev/null)
done
[[ -d "${R}/hf" ]] && mkdir -p "${ART}/hf" && cp -rpu "${R}/hf/." "${ART}/hf/"
echo "[copyback] ${RUN_ID}: $(du -sh "${DEST}" | cut -f1) in ${DEST}, $(du -sh "${ART}" | cut -f1) in ${ART}"
ls -la "${DEST}" "${ART}" "${ART}/hf" 2>/dev/null | head -40 || true
