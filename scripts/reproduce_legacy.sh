#!/usr/bin/env bash
# Regenerate every figure and result file from the November 2026 runs (no training).
# Needs the original runs/ directory. Takes about a minute on a laptop CPU.
#
#   scripts/reproduce_legacy.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${GROKKING_PYTHON:-uv run python}"
OUT=results/legacy-2026-11

$PY scripts/write_legacy_configs.py              # adds config.json to runs that lack one, then verifies them
$PY scripts/export_runs.py --out "$OUT" --manifest experiments/legacy_structured.json pytorch-init wd0
for run in main pytorch-init wd0; do $PY -m grokking.plot --run "$run"; done
$PY -m grokking.compare --runs main pytorch-init --labels "paper init" "PyTorch default init" --name init \
    --title "Complete init schemes (not an isolated embedding-scale test), seed 0"
$PY -m grokking.compare --runs main wd0 --labels "weight decay 1.0" "weight decay 0" --name wd \
    --title "Weight decay on / off, seed 0"
$PY -m grokking.fourier --run main --out "$OUT"
$PY -m grokking.ablate --run main --out "$OUT"
# Every structured run analysed at the same point: 20,001 updates (the last logged checkpoint of the 20k runs).
$PY -m grokking.ood --manifest experiments/legacy_structured.json --at-updates 20001 --out "$OUT/ood.json"
echo "done: figures/ and $OUT/"
