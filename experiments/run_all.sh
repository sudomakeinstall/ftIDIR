#!/usr/bin/env bash
# The whole study, in the paper's order, resumable: finished runs and
# outputs are skipped, so rerunning picks up where a run stopped.
#   1. The baselines (pairwise IDIR, pairwise ccIDIR, Temporal-IDIR) and their
#      variants (IDIR with bending energy, configs/*_bending.toml; Temporal-IDIR
#      without its chain loss, configs/*_nochain.toml) on DIR-Lab, POPI and
#      cardiac CTA.
#   2. The greedy selection and the tuning on DIR-Lab, and configs/ftidir.toml
#      written from the tuning's final pick (experiments/search/heldout_pick.py).
#   3. ftIDIR before and after tuning on POPI and cardiac CTA.
#   4. Each method's own inference evaluated: Taylor inference where a method
#      uses it, and the cardiac labels' surface distances once tracked.
#   5. The paper's figures, tables and numbers, and the README animations
#      (experiments/make_paper_outputs.sh).
# Training and the first evaluation go through experiments/timing/run_locked.sh,
# which checks the locked GPU clock before each method.
# The cardiac CTA steps need the in-house data's manifests in
# configs/private/ and are skipped without them.
# Before: prepare the data (experiments/prepare/dirlab.py,
# experiments/prepare/popi.py) and lock the clock
# (experiments/timing/lock_gpu_clock.sh).
# Usage: experiments/run_all.sh
set -euo pipefail
logs=${PROJECTS:-$HOME/projects/2027-midl}/logs
mkdir -p "$logs"
baselines=(pairwise_idir pairwise_cc temporal_idir_weighted_taylor)
selection=$(uv run python -c "import experiments.common.design as design; print(design.SELECTION)")
ftidir=("$selection" ftidir)
popi=(configs/popi_study.toml)
variants=(bending nochain)
ccta=configs/private/ccta_heldout_unmasked.toml
ccta_eval=configs/private/ccta_heldout_unmasked_eval.toml
ccta_evals=("$ccta_eval")
for variant in "${variants[@]}"; do
  ccta_evals+=("configs/private/ccta_heldout_unmasked_eval_$variant.toml")
done
if [ ! -f "$ccta" ]; then
  echo "$(date -Is) cardiac CTA skipped: $ccta (in-house data) not found" | tee -a "$logs/run_all.log"
fi

step() {
  echo "$(date -Is) $1" | tee -a "$logs/run_all.log"
}

# Usage: ccta_locked <manifest> <eval_manifest> [method ...]
ccta_locked() {
  EVAL_MANIFEST=$2 experiments/timing/run_locked.sh --surface "$1" "${@:3}"
}

step "1. baselines"
experiments/timing/run_locked.sh configs/dirlab_study.toml >> "$logs/dirlab-baselines.log" 2>&1
for manifest in "${popi[@]}"; do
  experiments/timing/run_locked.sh "$manifest" "${baselines[@]}" >> "$logs/popi-baselines.log" 2>&1
done
for variant in "${variants[@]}"; do
  experiments/timing/run_locked.sh "configs/dirlab_study_$variant.toml" >> "$logs/dirlab-baselines.log" 2>&1
  experiments/timing/run_locked.sh "configs/popi_study_$variant.toml" >> "$logs/popi-baselines.log" 2>&1
done
if [ -f "$ccta" ]; then
  ccta_locked "$ccta" "$ccta_eval" "${baselines[@]}" >> "$logs/ccta-baselines.log" 2>&1
  for variant in "${variants[@]}"; do
    ccta_locked "configs/private/ccta_heldout_unmasked_$variant.toml" \
      "configs/private/ccta_heldout_unmasked_eval_$variant.toml" >> "$logs/ccta-baselines.log" 2>&1
  done
fi

step "2. greedy selection and tuning"
uv run python -m experiments.search.greedy configs/dirlab_greedy.toml >> "$logs/greedy.log" 2>&1
uv run python -m experiments.search.tuning configs/dirlab_tuning.toml >> "$logs/tuning.log" 2>&1
uv run python -m experiments.search.heldout_pick configs/dirlab_tuning.toml |
  tee -a "$logs/run_all.log"

step "3. ftIDIR on the held-out data"
for manifest in "${popi[@]}"; do
  experiments/timing/run_locked.sh "$manifest" "${ftidir[@]}" >> "$logs/popi-ftidir.log" 2>&1
done
if [ -f "$ccta" ]; then
  ccta_locked "$ccta" "$ccta_eval" "${ftidir[@]}" >> "$logs/ccta-ftidir.log" 2>&1
fi

step "4. Taylor inference and tracked surfaces"
# Methods without Taylor inference are skipped by --taylor
for manifest in configs/dirlab_study.toml configs/dirlab_study_nochain.toml \
  configs/dirlab_tuning.toml "${popi[@]}" configs/popi_study_nochain.toml; do
  uv run ftidir-consistency "$manifest" --taylor >> "$logs/evaluation.log" 2>&1
done
if [ -f "$ccta" ]; then
  for manifest in "${ccta_evals[@]}"; do
    uv run ftidir-consistency "$manifest" --taylor >> "$logs/evaluation.log" 2>&1
    uv run ftidir-surface "$manifest" --tracked >> "$logs/evaluation.log" 2>&1
    uv run ftidir-surface "$manifest" --tracked --taylor >> "$logs/evaluation.log" 2>&1
  done
fi

step "5. paper outputs"
experiments/make_paper_outputs.sh >> "$logs/paper-outputs.log" 2>&1
step "run complete"
