#!/bin/bash
# usage: bash run_sine_sparse.sh <gpu> <seed> [seed ...]        (the seeds run one after another on that GPU)
# Astra's sine term on the second row set (sparse): the sine counterpart of the boxplus arm of run_astra.sh rows:sparse:<seed>.
# Same protocol, same seed, same logging and snapshots; the two arms differ in --loss only.
#   training: EPOCHS epochs -> trained_models_deg_shuff/BB_n144_k12_d12_sine_sparse_astra_seed<S>_it30_p0.18_n20000_*
#   test:     <tag>_best.pth (200 iterations, 1e5 blocks per rate) -> results_deg/<tag>_best_200itr.{npy,json}
# environment (defaults): EPOCHS=1000 GLE=100 GLB=32 SNAP=0,1,2,5,10,20,50,100,200,300,500 DRY=0
# The training call uses --resume: repeating the same command continues an interrupted run from its last finished epoch; a finished run and
# an existing test result are skipped. To restart a seed from scratch delete its <tag>_* files. DRY=1 prints the commands without running them.
# OUT / RES set the output folders; EXTRA_TRAIN / EXTRA_TEST append arguments to the trainer / the test.
GPU=${1:-}; [ $# -gt 0 ] && shift
[ -z "$GPU" ] || [ $# -eq 0 ] && { sed -n '2,10p' "$0"; exit 1; }
cd "$(dirname "$0")" || exit 1
EPOCHS=${EPOCHS:-1000}; GLE=${GLE:-100}; GLB=${GLB:-32}; SNAP=${SNAP:-0,1,2,5,10,20,50,100,200,300,500}; DRY=${DRY:-0}
OUT=${OUT:-trained_models_deg_shuff}; RES=${RES:-results_deg}; EXTRA_TRAIN=${EXTRA_TRAIN:-}; EXTRA_TEST=${EXTRA_TEST:-}
PROTO="--d 12 --batch_size 64"

finished() {  # the log holds at least EPOCHS epochs and the final weights exist
  [ -f "$OUT/$1_last.pth" ] && [ -f "$OUT/$1_log.json" ] && python -c "import json, sys; sys.exit(0 if len(json.load(open(sys.argv[1]))['epochs']) >= int(sys.argv[2]) else 1)" "$OUT/$1_log.json" "$EPOCHS"
}

for S in "$@"; do
  TAG="BB_n144_k12_d12_sine_sparse_astra_seed${S}_it30_p0.18_n20000"; LOG="$OUT/run_${TAG}.log"
  CMD="python bb_panq_deg.py $PROTO --epochs $EPOCHS --out_dir $OUT --tag $TAG --resume --loss sine --basis sparse --sine_form astra --seed $S --grad_log_every $GLE --grad_log_blocks $GLB --save_epochs $SNAP $EXTRA_TRAIN"
  M="$OUT/${TAG}_best.pth"; RJ="$RES/${TAG}_best_200itr.json"
  TCMD="python bb_test_deg.py --d 12 --model $M --out_dir $RES $EXTRA_TEST"
  if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$GPU $CMD"; echo "CUDA_VISIBLE_DEVICES=$GPU $TCMD"; continue; fi
  if finished "$TAG"; then echo "[skip] $TAG: $EPOCHS epochs already finished in $OUT/"
  else
    mkdir -p "$OUT"; echo "=== GPU $GPU: $TAG ($EPOCHS epochs)  log: $LOG  start $(date)" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=$GPU $CMD 2>&1 | grep --line-buffered -v "Warning\|warn" | tee -a "$LOG"
    RC=${PIPESTATUS[0]}
    if [ "$RC" != 0 ]; then echo "[error] $TAG: the trainer stopped with exit code $RC (see $LOG)" | tee -a "$LOG"; exit "$RC"; fi
    echo "TRAIN_DONE $TAG $(date)" | tee -a "$LOG"
  fi
  if [ -f "$RJ" ]; then echo "[skip] test: $RJ exists"; continue; fi
  [ -f "$M" ] || { echo "[error] $M not found"; exit 1; }
  mkdir -p "$RES"; TLOG="$RES/run_test_${TAG}_best.log"
  echo "=== GPU $GPU: test of $M  start $(date)" | tee -a "$TLOG"
  CUDA_VISIBLE_DEVICES=$GPU $TCMD 2>&1 | grep --line-buffered -v "Warning\|warn" | tee -a "$TLOG"
  RC=${PIPESTATUS[0]}
  if [ "$RC" != 0 ]; then echo "[error] test of $TAG stopped with exit code $RC" | tee -a "$TLOG"; exit "$RC"; fi
  echo "TEST_DONE $TAG $(date)" | tee -a "$TLOG"
done
[ "$DRY" = 1 ] || echo "ALL_DONE sine sparse seeds: $*  $(date)"
