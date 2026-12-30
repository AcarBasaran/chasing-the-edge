#!/bin/bash
# Builds the 14 January talk on a compute node (CPU only): PNGs + overflow check, then the .pptx, then validation.
#   sbatch --wait report/talk_jan14/build.sbatch
# NODE_PATH must point at a node_modules holding pptxgenjs; PYVAL at a site dir with lxml / defusedxml / python-pptx
# (validate.py and slide_text.py of the pptx skill need them; the edge env has neither).
#SBATCH --job-name=talk-jan14
#SBATCH --partition=ai
#SBATCH --account=ai
#SBATCH --qos=ai
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/ebasaran22/chasing-the-edge/logs/talk_jan14_%j.out

set -uo pipefail
HERE=/home/ebasaran22/chasing-the-edge/report/talk_jan14
PY=/scratch/ebasaran22/chasing-the-edge/envs/edge/bin/python
# Defaults: copies made on 2026-12-31 outside the session scratchpad (pptxgenjs; lxml, defusedxml, python-pptx).
export NODE_PATH="${NODE_PATH:-/scratch/ebasaran22/chasing-the-edge/envs/deck_tools/node_modules}"
PYVAL="${PYVAL:-/scratch/ebasaran22/chasing-the-edge/envs/deck_tools/pyval312}"
SKILL="${SKILL:-/home/ebasaran22/.claude/skills/synced/5e2acdf0-bd10-4ab0-9135-eb84bf4d39aa_d94e798e-7d86-47ae-bb6d-f67977376ef0/pptx/scripts}"
cd "$HERE"
$PY deck_spec.py; fit=$?
~/.local/bin/node build_deck.js || exit 2
# pptxgenjs writes ZIP folder entries, which cloud services fail to open; rewrite the archive without them
$PY - <<'PYEOF'
import zipfile, shutil
src = "talk_jan14.pptx"; tmp = src + ".tmp"
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for info in zi.infolist():
        if not info.filename.endswith("/"):
            zo.writestr(info, zi.read(info.filename))
shutil.move(tmp, src)
PYEOF
echo "== validate"; PYTHONPATH=$PYVAL $PY "$SKILL/office/validate.py" "$HERE/talk_jan14.pptx"
echo "== text"; PYTHONPATH=$PYVAL $PY "$SKILL/slide_text.py" "$HERE/talk_jan14.pptx" > "${TXT_OUT:-/dev/null}" 2>&1 || true
exit $fit
