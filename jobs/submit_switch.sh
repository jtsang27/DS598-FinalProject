#!/bin/bash
# Step 3 (fix at the switch, Ref only): print the qsub lines for every switch run that is not
# finished yet; with --go, also submit them. Run from /projectnb/ds598ns/projects/Team2project.
#   bash jobs/submit_switch.sh          print the qsub lines (nothing is submitted)
#   bash jobs/submit_switch.sh --go     submit them
#   bash jobs/submit_switch.sh --list   one line per run: run id and done / missing
# Changes: lr 0.05 -> 0.1, wd 5e-4 -> 5e-3, lr 0.05 -> 0.01, wd 5e-4 -> 0; seeds 0-2 (SEEDS);
# branch points N = 0, 4, 16 (NS_ALL). N = 0 is the fresh model with the new setting.
# A run counts as done when logs/cmnist/<run_id>/metrics.csv (LOGS) reaches EPOCHS (20)
# Phase-2 epochs. One job per (change, seed) with the missing N values, one GPU per run.
# Branch checkpoints needed: checkpoints/cmnist/<Ref seed s>/step_*.pt at N = 0, 4, 16 epochs.
set -euo pipefail
MODE=print
case "${1:-}" in
  "") ;;
  --go) MODE=go ;;
  --list) MODE=list ;;
  *) echo "usage: bash jobs/submit_switch.sh [--go | --list]" >&2; exit 2 ;;
esac
LOGS=${LOGS:-logs/cmnist}
SEEDS=${SEEDS:-"0 1 2"}
NS_ALL=${NS_ALL:-"0 4 16"}
EPOCHS=${EPOCHS:-20}
REF=resnet18_a1.0_lr0.05_wd0.0005_bs128   # + _seed<s>_color1.00
# qsub variable : run-id suffix (the suffix is Python's float repr, as config.run_id writes it)
CHANGES="P2LR=0.1:_p2lr0.1 P2WD=5e-3:_p2wd0.005 P2LR=0.01:_p2lr0.01 P2WD=0:_p2wd0.0"

finished() {  # metrics.csv -> success if it reaches EPOCHS Phase-2 epochs
  [ -f "$1" ] || return 1
  awk -F, -v need="$EPOCHS" '
    NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
    $col["global_step"] > 0 && $col["epoch"] > 0 {
      e = $col["phase_step"] * $col["epoch"] / $col["global_step"]   # phase_step / steps per epoch
      if (e > best) best = e
    }
    END { exit !(best >= need - 1e-6) }' "$1"
}

for change in $CHANGES; do
  var=${change%%:*}
  suffix=${change#*:}
  for s in $SEEDS; do
    missing=()
    for n in $NS_ALL; do
      rid="${REF}_seed${s}_color1.00${suffix}_N${n}ep"
      if finished "$LOGS/$rid/metrics.csv"; then
        [ "$MODE" = list ] && echo "$rid done"
      else
        [ "$MODE" = list ] && echo "$rid missing"
        missing+=("$n")
      fi
    done
    [ "$MODE" = list ] && continue
    [ "${#missing[@]}" -eq 0 ] && continue
    CMD=(qsub -l "gpus=${#missing[@]}" -v "SEED=$s,$var,NS=${missing[*]},EPOCHS=$EPOCHS"
         jobs/cmnist_intervene.qsub)
    printf '%q ' "${CMD[@]}"; echo
    if [ "$MODE" = go ]; then "${CMD[@]}"; fi
  done
done
