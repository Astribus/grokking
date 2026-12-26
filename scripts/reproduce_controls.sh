#!/usr/bin/env bash
# Regenerate the December 2026 control results and figures from trained runs (no training).
# Train first with:  for m in embed_scale answer_row nowrap_controls seed_separation; do
#                      scripts/run_batch.sh experiments/$m.json; done
#
#   scripts/reproduce_controls.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${GROKKING_PYTHON:-uv run python}"
OUT=results/controls-2026-12

$PY scripts/export_runs.py --out "$OUT" --manifest experiments/embed_scale.json --manifest experiments/answer_row.json \
    --manifest experiments/nowrap_controls.json --manifest experiments/seed_separation.json
$PY -m grokking.controls all --out "$OUT"
echo "done: figures/controls_*.png and $OUT/"
