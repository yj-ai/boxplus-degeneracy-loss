#!/bin/bash
# NBP4 on the toric code (L = 10) at loss scale 1: row-set ablation and gradient-statistics runs.
# usage: bash run_nbp4.sh rows <gpu> <boxplus|sine> "<row sets: H L>" "<seeds>"    train_toric_deg.py --rows, then eval_fer_deg.sh
#        bash run_nbp4.sh grad <gpu> "<losses>" "<seeds>"                         grad_stats_nbp4.py train (all rows), output in training_results/deg_gradlog
# DRY=1 only prints; FORCE=1 reruns an unfinished folder. A finished run (log.json with top-level time_s) is never retrained;
# a complete evaluation (12 points) is never rerun. The trainer's default tags are used (scale 1 has no scale in the tag).
set -u; cd "$(dirname "$0")"
STAGE=$1; GPU=$2
finished() { [ -f "$1/log.json" ] && python -c "import json,sys; sys.exit(0 if 'time_s' in json.load(open(sys.argv[1])) else 1)" "$1/log.json"; }
if [ "$STAGE" = rows ]; then
  LOSS=$3; SETS=$4; SEEDS=$5; ROOT=training_results/deg; [ "${DRY:-0}" = 1 ] || mkdir -p $ROOT
  for R in $SETS; do for S in $SEEDS; do
    T=nbp4_L10_m198_it25_${LOSS}_rows${R}_seed$S; D=$ROOT/$T; F=$D/simdir/fer_it25_ep00.1.txt
    if finished "$D"; then echo "[skip train] $T"
    elif [ -e "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; continue
    else
      CMD="python train_toric_deg.py --L 10 --variant nbp4 --loss $LOSS --rows $R --loss_scale 1 --seed $S --gpu $GPU"
      echo "[train] $CMD"; [ "${DRY:-0}" = 1 ] || $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; continue; }
    fi
    if [ -f "$F" ] && [ "$(grep -c -E '^[0-9]' "$F")" -ge 12 ]; then echo "[skip eval] $T"
    else
      echo "[eval] $T"; [ "${DRY:-0}" = 1 ] || OMP_NUM_THREADS=${EVAL_THREADS:-8} bash eval_fer_deg.sh "$D" 25 0.1 -e 300 -r 0.13 0.01 0.02 > /dev/null
    fi
  done; done
  echo "[done] rows gpu $GPU $LOSS sets: $SETS seeds: $SEEDS"
elif [ "$STAGE" = grad ]; then
  LOSSES=$3; SEEDS=$4; ROOT=training_results/deg_gradlog; mkdir -p $ROOT
  for LOSS in $LOSSES; do for S in $SEEDS; do
    T=nbp4_L10_m198_it25_${LOSS}_seed$S; D=$ROOT/$T
    if finished "$D"; then echo "[skip] $T"; continue; fi
    if [ -e "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; continue; fi
    CMD="python grad_stats_nbp4.py train --L 10 --variant nbp4 --loss $LOSS --loss_scale 1 --seed $S --gpu $GPU --meas_every ${MEAS_EVERY:-50}"
    echo "[grad] $CMD"; [ "${DRY:-0}" = 1 ] || $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; continue; }
  done; done
  echo "[done] grad gpu $GPU losses: $LOSSES seeds: $SEEDS"
else echo "unknown stage $STAGE"; exit 1; fi
