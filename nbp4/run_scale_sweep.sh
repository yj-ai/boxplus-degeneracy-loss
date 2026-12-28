#!/bin/bash
# Loss-scale sweep for NBP4 on the toric code (L = 10).
# Calls train_toric_deg.py and eval_fer_deg.sh; everything except --loss_scale stays at the defaults.
# usage: bash run_scale_sweep.sh <gpu> <boxplus|sine> "<scales>" "<seeds>"     (DRY=1 only prints; FORCE=1 reruns an unfinished folder)
# A finished run (log.json with top-level time_s) is never retrained; a complete evaluation (12 points) is never rerun.
set -u; cd "$(dirname "$0")"
GPU=$1; LOSS=$2; SCALES=$3; SEEDS=$4; ROOT=training_results/deg; [ "${DRY:-0}" = 1 ] || mkdir -p $ROOT
tag() {  # the trainer's default tag has no scale in it, so every run gets an explicit tag
  case "$2" in
    1)    echo "nbp4_L10_m198_it25_${1}_seed$3";;
    0.38) if [ "$1" = boxplus ]; then echo "nbp4_L10_boxplus_scaled_seed$3"; else echo "nbp4_L10_${1}_s0.38_seed$3"; fi;;
    *)    echo "nbp4_L10_${1}_s${2}_seed$3";;
  esac; }
finished() { [ -f "$1/log.json" ] && python -c "import json,sys; sys.exit(0 if 'time_s' in json.load(open(sys.argv[1])) else 1)" "$1/log.json"; }
for SC in $SCALES; do for S in $SEEDS; do
  T=$(tag "$LOSS" "$SC" "$S"); D=$ROOT/$T; F=$D/simdir/fer_it25_ep00.1.txt
  if finished "$D"; then echo "[skip train] $T"
  elif [ -e "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; continue
  else
    CMD="python train_toric_deg.py --L 10 --variant nbp4 --loss $LOSS --loss_scale $SC --seed $S --gpu $GPU --tag $T"
    echo "[train] $CMD"; [ "${DRY:-0}" = 1 ] || $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; continue; }
  fi
  if [ -f "$F" ] && [ "$(grep -c -E '^[0-9]' "$F")" -ge 12 ]; then echo "[skip eval] $T"
  else
    echo "[eval] $T"; [ "${DRY:-0}" = 1 ] || OMP_NUM_THREADS=${EVAL_THREADS:-8} bash eval_fer_deg.sh "$D" 25 0.1 -e 300 -r 0.13 0.01 0.02 > /dev/null
  fi
done; done
echo "[done] gpu $GPU $LOSS scales: $SCALES seeds: $SEEDS"
