#!/usr/bin/env bash
# NOBP4 on the toric code (L = 10): training with both losses and FER evaluation, loss scale 1. Settings of Miao et al.:
# 600 check rows, 18 iterations, 200 batches at p = 0.06..0.11, eps0 0.45, w_r 0.15.
#   usage: bash run_nobp4_seeds.sh <gpu> [seed ...]          (default seeds: 0 1 2)
#   per seed: train sine, train boxplus (2 to 4 min each, GPU), then the FER of both with the C++ simulator
#             (CPU only, until 300 frame errors per rate, p = 0.13 .. 0.02; about 1.5 h per decoder)
#   STAGE=all|train|eval   DRY=1 prints the commands only   FORCE=1 reruns an unfinished training folder   EVAL_THREADS=8
#   output : training_results/deg/nobp4_L10_m600_it18_<loss>_seed<S>/{log.json, toric_200_2_600/, simdir/fer_it18_ep00.45.txt}
#            training_results/deg/<tag>.train.log
#   init   : training_results/deg/obp4opt_L10/  (the untrained decoder; the same for every seed; CPU, a few seconds)
#   collect: python ../analysis/nobp4_pool.py
# Finished trainings (log.json with time_s) and complete evaluations (12 rates) are skipped, so the script can be restarted at any time.
set -u
GPU=${1:?usage: bash run_nobp4_seeds.sh <gpu> [seed ...]}; shift
SEEDS=${*:-0 1 2}
cd "$(dirname "$0")" || exit 1
ROOT=training_results/deg; STAGE=${STAGE:-all}; DRY=${DRY:-0}; RC_ALL=0; [ "$DRY" = 1 ] || mkdir -p $ROOT
case "$STAGE" in all|train|eval) ;; *) echo "[error] STAGE=all|train|eval"; exit 1 ;; esac
finished() { [ -f "$1/log.json" ] && python -c "import json,sys; sys.exit(0 if 'time_s' in json.load(open(sys.argv[1])) else 1)" "$1/log.json"; }

if [ "$STAGE" != eval ]; then
  D=$ROOT/obp4opt_L10
  if [ -f "$D/toric_200_2_600/weights_cn.pt" ]; then echo "[skip init] $D"
  else
    CMD="python train_toric_deg.py --L 10 --variant nobp4 --loss sine --n_batches 0 --tag obp4opt_L10 --cpu"
    echo "[init] $CMD"
    [ "$DRY" = 1 ] || $CMD > "$ROOT/obp4opt_L10.train.log" 2>&1 || { echo "[FAILED] init, see $ROOT/obp4opt_L10.train.log"; RC_ALL=1; }
  fi
  for S in $SEEDS; do for LOSS in sine boxplus; do
    T=nobp4_L10_m600_it18_${LOSS}_seed$S; D=$ROOT/$T
    if finished "$D"; then echo "[skip train] $T"; continue; fi
    if [ -d "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; RC_ALL=1; continue; fi
    CMD="python train_toric_deg.py --L 10 --variant nobp4 --loss $LOSS --seed $S --gpu $GPU"
    echo "[train $(date +%H:%M:%S)] $CMD > $ROOT/$T.train.log"
    [ "$DRY" = 1 ] || $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; RC_ALL=1; continue; }
  done; done
fi

if [ "$STAGE" != train ]; then
  for S in $SEEDS; do for LOSS in sine boxplus; do
    T=nobp4_L10_m600_it18_${LOSS}_seed$S; D=$ROOT/$T; F=$D/simdir/fer_it18_ep00.45.txt
    if [ -f "$F" ] && [ "$(grep -c -E '^[0-9]' "$F")" -ge 12 ]; then echo "[skip eval] $T"; continue; fi
    CMD="bash eval_fer_deg.sh $D 18 0.45 -e 300 -r 0.13 0.01 0.02"
    if [ "$DRY" = 1 ]; then echo "[eval] OMP_NUM_THREADS=${EVAL_THREADS:-8} $CMD"; continue; fi
    if ! finished "$D"; then echo "[no finished training] $T"; RC_ALL=1; continue; fi
    echo "[eval $(date +%H:%M:%S)] OMP_NUM_THREADS=${EVAL_THREADS:-8} $CMD"
    OMP_NUM_THREADS=${EVAL_THREADS:-8} $CMD > /dev/null || { echo "[FAILED] eval $T"; RC_ALL=1; continue; }
    echo "[done $(date +%H:%M:%S)] $F: $(grep -c -E '^[0-9]' "$F") rates"
  done; done
fi
[ "$RC_ALL" = 0 ] && echo "ALL_DONE $(date)" || echo "FINISHED WITH ERRORS OR SKIPPED ITEMS (see the lines above)"
exit "$RC_ALL"
