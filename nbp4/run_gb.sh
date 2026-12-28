#!/bin/bash
# NBP4 on the generalized bicycle (GB) code [[126,28,8]], sine against boxplus. Only the row function of the loss differs between
# the two arms; rows = all rows of Gx and Gz (as in the original loss), loss scale 1. Settings from Miao et al.: training of NBP4 as
# in their Table 3 (batch 120 = 6 rates x 20, 2000 batches, rates 0.02 .. 0.07, SGD lr 1 -> 0.1, gradient clip 1e-3), decoder as
# their BP4 on these codes (Fig. 7: 32 iterations, eps0 0.1). Trainer: train_code_deg.py.
# usage: bash run_gb.sh <gpu> ["<losses>"] ["<seeds>"]          defaults: "sine boxplus" "0 1 2"
#   CODE=126_28 (default)  GB-A2 [[126,28,8]], m = 98, training rates 0.02 .. 0.07, evaluation 0.10 .. 0.02 (9 rates)
#   STAGE=all (default) | train | eval | ref      ref = untrained decoder (plain BP4, same iterations and eps0); CPU only
# DRY=1 only prints; FORCE=1 reruns an unfinished folder. A finished run (log.json with top-level time_s) is never retrained and a
# complete evaluation is never rerun. Evaluation: C++ simulator on the CPU, 300 frame errors per rate (at most 4.5e7 words, the
# default limit of the simulator), EVAL_THREADS (8). IT=<n> overrides the number of iterations (both arms and the untrained reference).
# Results: training_results/deg_gb/ ; summary: python ../analysis/gb_pool.py
set -u; cd "$(dirname "$0")"
GPU=${1:?usage: bash run_gb.sh <gpu> [\"<losses>\"] [\"<seeds>\"]}; LOSSES=${2:-"sine boxplus"}; SEEDS=${3:-"0 1 2"}
CODE=${CODE:-126_28}; STAGE=${STAGE:-all}; ROOT=training_results/deg_gb; [ "${DRY:-0}" = 1 ] || mkdir -p $ROOT
case $CODE in
  126_28) N=126; K=28; M=98;  RNG="0.10 0.01 0.02"; NPTS=9;;
  *) echo "unknown CODE $CODE (126_28)"; exit 1;;
esac
IT=${IT:-32}; EPS=0.02,0.03,0.04,0.05,0.06,0.07; MON=0.04,0.06; FER=simdir/fer_it${IT}_ep00.1.txt
finished() { [ -f "$1/log.json" ] && python -c "import json,sys; sys.exit(0 if 'time_s' in json.load(open(sys.argv[1])) else 1)" "$1/log.json"; }
complete() { [ -f "$1" ] && [ "$(grep -c -E '^[0-9]' "$1")" -ge $NPTS ]; }
if [ "$STAGE" = all ] || [ "$STAGE" = ref ]; then
  U=$ROOT/untrained_GB${N}_${K}_m${M}_it$IT
  if complete "$U/$FER"; then echo "[skip ref] $U"
  else echo "[ref] untrained BP4 GB $N $K m $M, $IT iterations"; [ "${DRY:-0}" = 1 ] || OMP_NUM_THREADS=${EVAL_THREADS:-8} bash eval_fer_code.sh --untrained "$U" GB $N $K $M $IT 0.1 -e 300 -r $RNG > /dev/null; fi
fi
[ "$STAGE" = ref ] && { echo "[done] ref $CODE"; exit 0; }
if [ "$STAGE" != eval ] && [ "${DRY:-0}" != 1 ]; then python -c "import torch" 2>/dev/null || { echo "torch not found: activate the environment first"; exit 1; }; fi
for S in $SEEDS; do for LOSS in $LOSSES; do
  T=nbp4_GB${N}_${K}_m${M}_it${IT}_${LOSS}_seed$S; D=$ROOT/$T
  if [ "$STAGE" != eval ]; then
    if finished "$D"; then echo "[skip train] $T"
    elif [ -e "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; continue
    else
      CMD="python train_code_deg.py --code GB --n $N --k $K --iters $IT --loss $LOSS --loss_scale 1 --eps $EPS --eval_eps $MON --seed $S --gpu $GPU --out_root $ROOT"
      echo "[train] $CMD"; [ "${DRY:-0}" = 1 ] || $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; continue; }
    fi
  fi
  if [ "$STAGE" != train ]; then
    if complete "$D/$FER"; then echo "[skip eval] $T"
    elif [ "${DRY:-0}" = 1 ]; then echo "[eval] $T"
    elif finished "$D"; then echo "[eval] $T"; OMP_NUM_THREADS=${EVAL_THREADS:-8} bash eval_fer_code.sh "$D" $IT 0.1 -e 300 -r $RNG > /dev/null
    else echo "[no finished training, eval skipped] $T"; fi
  fi
done; done
echo "[done] $STAGE gpu $GPU code $CODE losses: $LOSSES seeds: $SEEDS"
