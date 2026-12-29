#!/bin/bash
# After slurm/cap_medium_ckpt.sh's three medium evals: per-problem tables (fixed parser) and score reports into the
# worktree (results/stage1/<run>/, new files only), gzipped generations into the home artifacts, then the curve and
# the 11.5 reading (eval/cap_medium_curve.py). Exits non-zero if any step failed; existing files are never replaced.
#   bash slurm/cap_medium_export.sh <worktree>        (queued by slurm/cap_medium_ckpt.sh)
set -euo pipefail
source "${EDGE_REPO:?}/slurm/env.sh"
cd "${EDGE_REPO}"
WT="${1:?worktree}"
RUN=bandit_exp3_cap_fixedreward_s0
R="${EDGE_SCRATCH}/outputs/runs/${RUN}"
DEST="${WT}/results/stage1/${RUN}"
ART="$(dirname "${WT}")/chasing-the-edge-artifacts/stage1/${RUN}"
rc=0
for s in 25 50 75; do
  E="${R}/eval_ckpt_step${s}_medium"; out="${DEST}/${RUN}_step${s}_medium.csv"
  if [[ -e "${out}" ]]; then echo "[capmed] ${out} exists: not replaced"; rc=1; continue; fi
  "${EDGE_PY}" eval/export_base_per_problem.py --run-dir "${E}" --ckname "step${s}" --val-levels none --sets medium \
      --out "${out}" || { echo "[capmed] export step ${s} failed"; rc=1; continue; }
  mkdir -p "${DEST}/eval_ckpt_step${s}_medium"
  find "${E}/graph" -name '*score_report*' -exec cp -pn {} "${DEST}/eval_ckpt_step${s}_medium/" \;
  while IFS= read -r g; do
    o="${ART}/eval_ckpt_step${s}_medium/$(basename "$(dirname "${g}")")/$(basename "${g}").gz"
    [[ -e "${o}" ]] && continue
    mkdir -p "$(dirname "${o}")"; gzip -c "${g}" > "${o}.tmp" && mv "${o}.tmp" "${o}"
  done < <(find "${E}/gen" -name '*_id_generations.jsonl' 2>/dev/null)
done
"${EDGE_PY}" eval/cap_medium_curve.py --repo "${WT}" || rc=1
exit "${rc}"
