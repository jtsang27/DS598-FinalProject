#!/bin/bash
# Submit rows of the settings table. Run from /projectnb/ds598ns/projects/Team2project.
#   bash jobs/submit_sweep.sh round 1        rows of round 1, seed 0
#   bash jobs/submit_sweep.sh rows "01 13"   chosen rows, seed 0
#   SEED=1 bash jobs/submit_sweep.sh round 2 another seed
#   DRY=1 bash jobs/submit_sweep.sh round 1  print the qsub command only
set -euo pipefail
case "${1:-}" in
  round) ROWS=$(awk -F, -v r="${2:?round number}" 'NR>1 && $2==r {printf "%s%s", s, $1; s=" "}' configs/sweep_rows.csv) ;;
  rows) ROWS=${2:?row ids} ;;
  *) echo 'usage: bash jobs/submit_sweep.sh round N | rows "01 13"' >&2; exit 2 ;;
esac
if [ -z "$ROWS" ]; then echo "no rows for round $2" >&2; exit 2; fi
for r in $ROWS; do
  grep -q "^$r," configs/sweep_rows.csv || { echo "no row $r" >&2; exit 2; }
done
DUP=$(printf '%s\n' $ROWS | sort | uniq -d)
if [ -n "$DUP" ]; then echo "row listed twice: $(echo $DUP)" >&2; exit 2; fi
set -- $ROWS
CMD=(qsub -t "1-$(( ($# + 1) / 2 ))" -v "ROWS=$ROWS,SEED=${SEED:-0},SCHEDULE=${SCHEDULE:-dense}" jobs/cmnist_sweep.qsub)
printf '%q ' "${CMD[@]}"; echo
if [ -z "${DRY:-}" ]; then "${CMD[@]}"; fi
