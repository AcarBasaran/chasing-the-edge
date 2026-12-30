#!/bin/bash
# Build a TA brief on a compute node: sbatch --wait report/ta_brief/build.sbatch <texname without .tex>
# Same toolchain as report/build.sbatch (course template comp550.sty, pdflatex + bibtex).
#SBATCH --job-name=ta-brief-tex
#SBATCH --partition=ai
#SBATCH --account=ai
#SBATCH --qos=ai
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/ebasaran22/chasing-the-edge/logs/%x-%j.out
set -euo pipefail
NAME="${1:?usage: build.sbatch <texname>}"
module load latex/2025
export TEXMFROOT=/opt/ohpc/pub/apps/latex/2025
cd /home/ebasaran22/chasing-the-edge-bandit-v2/report/ta_brief
pdflatex -interaction=nonstopmode -halt-on-error "${NAME}.tex" >/dev/null || { tail -40 "${NAME}.log"; exit 1; }
bibtex "${NAME}" | tail -5 || echo "(bibtex: nothing to do)"
pdflatex -interaction=nonstopmode -halt-on-error "${NAME}.tex" >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error "${NAME}.tex" >/dev/null
echo "== warnings"; grep -E "Warning|Overfull|undefined" "${NAME}.log" | grep -v "Font shape" | head -30 || true
echo "== pages"; grep -o "Output written on ${NAME}.pdf ([0-9]* pages" "${NAME}.log"
