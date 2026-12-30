#!/bin/bash
# Build the FINAL report on a compute node: sbatch --wait report/build_final.sbatch
# Writes report/final_report.pdf (pdflatex -jobname), so report/main.pdf -- the progress report as submitted on
# Dec 12 -- is never overwritten. Prints warnings, the page count, and the page on which the body ends (the
# references start), for the 8-page check.
#SBATCH --job-name=report-final
#SBATCH --partition=ai
#SBATCH --account=ai
#SBATCH --qos=ai
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/ebasaran22/chasing-the-edge/logs/%x-%j.out
set -euo pipefail
module load latex/2025
# The module puts the binaries in 2025/bin (not 2025/bin/<arch>), so kpathsea derives its tree root one level
# too high (.../latex) and finds neither pdflatex.fmt nor article.cls. Point it at the real root.
export TEXMFROOT=/opt/ohpc/pub/apps/latex/2025
cd /home/ebasaran22/chasing-the-edge/report
J=final_report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=$J main.tex >/dev/null || { tail -40 $J.log; exit 1; }
bibtex $J | tail -5
pdflatex -interaction=nonstopmode -halt-on-error -jobname=$J main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error -jobname=$J main.tex >/dev/null
echo "== warnings"; grep -E "Warning|Overfull|undefined" $J.log | grep -v "Font shape" | head -40 || true
echo "== pages"; grep -o "Output written on $J.pdf ([0-9]* pages" $J.log
# Page of the first reference and of the acknowledgements, from the .aux/.toc-free route: the PDF text.
/scratch/ebasaran22/chasing-the-edge/envs/edge/bin/python -I - "$J.pdf" <<'EOF'
import sys, fitz
d = fitz.open(sys.argv[1])
for i, pg in enumerate(d, 1):
    t = pg.get_text()
    for key in ("Acknowledgements and contributions", "References", "A. Grader validation"):
        if key in t:
            print(f"   '{key}' on page {i}")
EOF
