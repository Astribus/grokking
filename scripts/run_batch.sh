#!/usr/bin/env bash
# Train every run listed in an experiment manifest, several at a time.
#
#   scripts/run_batch.sh experiments/structured.json [-j JOBS] [--threads N] [--root DIR] [--overwrite]
#
# JOBS defaults to the number of CPU cores (or $GROKKING_JOBS); each run uses --threads CPU threads
# (default 1). Runs go to DIR/<run> if --root is given (else the manifest's root, else runs/); logs go
# to logs/<manifest name>/<run>.log next to DIR (default logs/). The script exits non-zero, and lists the
# failed runs, if any run fails. Existing run directories are never reused unless --overwrite is given.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 1 ]] || usage
MANIFEST="$1"; shift
JOBS="${GROKKING_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}"
THREADS=1
ROOT=""
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --root) ROOT="$2"; shift 2 ;;
    --overwrite) EXTRA+=(--overwrite); shift ;;
    -h|--help) usage ;;
    *) echo "unknown option: $1" >&2; usage ;;
  esac
done
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "jobs must be a positive integer, got '$JOBS'" >&2; exit 2; }
[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "threads must be a positive integer, got '$THREADS'" >&2; exit 2; }
[[ -f "$MANIFEST" ]] || { echo "manifest not found: $MANIFEST" >&2; exit 2; }

PY="${GROKKING_PYTHON:-uv run python}"
NAME="$(basename "$MANIFEST" .json)"
LOGDIR="logs/$NAME"
if [[ -n "$ROOT" ]]; then
  LOGDIR="$(dirname "$ROOT")/logs/$NAME"
  EXTRA+=(--root "$(printf %q "$ROOT")")
fi
mkdir -p "$LOGDIR"

# Validate every run spec before launching anything (exits non-zero on a bad manifest).
CMDS="$($PY -m grokking.experiments commands "$MANIFEST")"
N="$(printf '%s\n' "$CMDS" | grep -c . || true)"
echo "launching $N runs from $MANIFEST, $JOBS at a time, $THREADS thread(s) each; logs in $LOGDIR/"

FAILED="$LOGDIR/.failed"
: > "$FAILED"
export PY LOGDIR THREADS FAILED
EXTRA_STR="${EXTRA[*]:-}"
export EXTRA_STR
printf '%s\n' "$CMDS" | xargs -P "$JOBS" -I{} bash -c '
  set -o pipefail
  args="$1"
  run="$(printf "%s" "$args" | sed -E "s/.*--run ([^ ]+).*/\1/")"
  if eval "$PY -m grokking.train $args --threads $THREADS $EXTRA_STR" > "$LOGDIR/$run.log" 2>&1; then
    echo "ok      $run"
  else
    echo "FAILED  $run (see $LOGDIR/$run.log)"
    echo "$run" >> "$FAILED"
  fi
' _ {} || true

if [[ -s "$FAILED" ]]; then
  echo "$(wc -l < "$FAILED" | tr -d " ") of $N runs FAILED:" >&2
  cat "$FAILED" >&2
  exit 1
fi
echo "all $N runs completed"
