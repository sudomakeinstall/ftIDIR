#!/usr/bin/env bash
# Runs the methods of a study manifest one at a time, in manifest order (or the
# ones given), on every subject, then their consistency evaluation and, with
# --surface, their surface distances, each method only after checking that the
# GPU graphics clock is locked at LOCKED_MHZ (default 1200), as every reported
# timing assumes; stops otherwise. Each subject is trained once the GPU is below
# START_CELSIUS (default 80), with its clock sampled (experiments/timing/gpu_gate.py,
# into GPU_SAMPLES); a subject whose run, including its evaluation, was
# throttled is marked THROTTLED in the output, not rerun. EVAL_MANIFEST, if
# set, is used for the evaluation steps in place of the manifest.
# Lock first: experiments/timing/lock_gpu_clock.sh
# Usage: experiments/timing/run_locked.sh [--surface] <manifest> [method ...]
set -euo pipefail
surface=false
if [ "${1:-}" = "--surface" ]; then
  surface=true
  shift
fi
manifest=$1
shift
evaluation=${EVAL_MANIFEST:-$manifest}
samples=${GPU_SAMPLES:-$HOME/projects/gpu-samples}/$(basename "$manifest" .toml)
mapfile -t subjects < <(
  awk '/^\[\[subjects\]\]/ { inside = 1; next } inside && /^name = / { gsub(/"/, "", $3); print $3; inside = 0 }' "$manifest"
)

if [ $# -gt 0 ]; then
  methods=("$@")
else
  mapfile -t methods < <(
    awk '/^\[\[methods\]\]/ { inside = 1; next } inside && /^name = / { gsub(/"/, "", $3); print $3; inside = 0 }' "$manifest"
  )
fi

for method in "${methods[@]}"; do
  echo "$(date -Is) before $method"
  uv run python -m experiments.timing.gpu_gate check
  mkdir -p "$samples/$method"
  for subject in "${subjects[@]}"; do
    uv run python -m experiments.timing.gpu_gate wait
    code=0
    uv run python -m experiments.timing.gpu_gate run "$samples/$method/$subject.csv" -- \
      uv run ftidir-study "$manifest" --methods "$method" --subjects "$subject" ||
      code=$?
    if [ "$code" -ne 0 ] && [ "$code" -ne 3 ]; then
      exit "$code"
    fi
  done
  uv run ftidir-consistency "$evaluation" --methods "$method"
  if [ "$surface" = true ]; then
    uv run ftidir-surface "$evaluation" --methods "$method"
  fi
done
