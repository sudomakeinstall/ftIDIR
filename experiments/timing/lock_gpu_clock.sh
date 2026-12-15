#!/usr/bin/env bash
# Locks the GPU graphics clock at LOCKED_MHZ (default 1200), which
# experiments/timing/run_locked.sh checks before every timed run, or releases the lock.
# Needs sudo; the lock does not survive a reboot.
# Usage: experiments/timing/lock_gpu_clock.sh [--release]
set -euo pipefail
expected=${LOCKED_MHZ:-1200}

case "${1:-}" in
  "") sudo nvidia-smi -lgc "${expected},${expected}" ;;
  --release) sudo nvidia-smi -rgc ;;
  *)
    echo "Usage: $0 [--release]" >&2
    exit 2
    ;;
esac

nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv
