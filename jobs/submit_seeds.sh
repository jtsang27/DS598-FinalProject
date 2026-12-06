#!/bin/bash
# Step 2b (more seeds): seeds 1 and 2 of settings rows 05 (color helps), 11, 13 and 18 (color
# hurts), through jobs/submit_sweep.sh / jobs/cmnist_sweep.qsub (color phase, then N = 0 and
# N = 16; two rows per array task, one per GPU). Run from /projectnb/ds598ns/projects/Team2project.
#   bash jobs/submit_seeds.sh          print the qsub lines (nothing is submitted)
#   bash jobs/submit_seeds.sh --go     submit them
# ROWS / SEEDS override the defaults, e.g. ROWS="05 11" SEEDS=3 bash jobs/submit_seeds.sh.
# SCHEDULE defaults to sparse here (the ratio needs only epochs 0 and 16 of the color phase);
# SCHEDULE=dense keeps every half epoch like seed 0. Resubmitting is safe: finished runs exit.
set -euo pipefail
case "${1:-}" in
  "") DRY=1 ;;
  --go) DRY= ;;
  *) echo "usage: bash jobs/submit_seeds.sh [--go]" >&2; exit 2 ;;
esac
ROWS=${ROWS:-"05 11 13 18"}
for s in ${SEEDS:-1 2}; do
  DRY=$DRY SEED=$s SCHEDULE=${SCHEDULE:-sparse} bash jobs/submit_sweep.sh rows "$ROWS"
done
