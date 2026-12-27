#!/usr/bin/env bash
# Train every run listed in an experiment manifest, several at a time.
#
#   scripts/run_batch.sh experiments/structured.json [-j JOBS] [--threads N] [--root DIR] [--overwrite]
#
# A thin wrapper around `python -m grokking.batch` (see that module for the details). The interpreter is
# $GROKKING_PYTHON if set (split into words, e.g. "uv run python"), otherwise `uv run python`.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r -a PY <<< "${GROKKING_PYTHON:-uv run python}"
exec "${PY[@]}" -m grokking.batch "$@"
