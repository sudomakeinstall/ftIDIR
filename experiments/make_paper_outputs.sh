#!/usr/bin/env bash
# Every figure, table and number of the paper, and the README animations,
# from the finished runs of experiments/run_all.sh. The cardiac CTA outputs
# need the in-house data's manifest (CCTA_MANIFEST, default
# configs/private/ccta_heldout_unmasked_eval.toml) and are left as committed
# without it.
# Usage: experiments/make_paper_outputs.sh
set -euo pipefail
projects=${PROJECTS:-$HOME/projects/2027-midl}
popi_data=${POPI_DATA:-$HOME/datasets/POPI/prepared}
ccta=${CCTA_MANIFEST:-configs/private/ccta_heldout_unmasked_eval.toml}
stock_clock=${STOCK_CLOCK:-$projects/stock-clock}

run() {
  echo "$(date -Is) $1"
  uv run python -m "experiments.$1" "${@:2}"
}

run figures.results "$projects" paper/figures/dirlab-results.pdf \
  paper/figures/popi-results.pdf paper/figures/dirlab-stages.pdf
for step in 1 2 3 4; do
  run figures.greedy "$projects/dirlab" "$step" "paper/figures/greedy-step-$step.pdf"
done
run figures.tuning "$projects/dirlab" paper/figures
run tables.landmarks "$projects" paper/tables/lung-landmarks.tex
run figures.readme_animation popi "$projects/popi" "$popi_data" assets/popi.webp
run numbers.stock_clock "$stock_clock" paper/numbers

if [ ! -f "$ccta" ]; then
  echo "$(date -Is) cardiac CTA outputs skipped: $ccta (in-house data) not found"
  run numbers.paper "$projects/dirlab" "$projects/popi" paper/numbers
  exit 0
fi
subject=$(uv run python -c "from ftidir import config; print(config.load_study('$ccta').subjects[0].name)")
run numbers.paper "$projects/dirlab" "$projects/popi" paper/numbers "$ccta"
run figures.ccta_results "$ccta" paper/figures/ccta-results.pdf
run figures.cycle_drift "$ccta" paper/figures/cycle-drift.pdf
run tables.ccta_structures "$ccta" paper/tables/ccta-structures.tex
run tables.smoothness "$projects" "$ccta" paper/tables/smoothness.tex
run figures.tracking "$projects/popi" "$popi_data" "$ccta" "$subject" paper/figures/tracking.pdf
run figures.readme_animation ccta "$ccta" "$subject" assets/ccta.webp
