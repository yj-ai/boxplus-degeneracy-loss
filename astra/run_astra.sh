#!/bin/bash
# usage: bash run_astra.sh <gpu> <job> [job ...]        (the jobs run one after another on that GPU)
#   grad:<sine|boxplus>:<seed>   gradient time series: the dense-row arm of that loss (same protocol and seed) with the statistics of both
#                                losses recorded every GLE_GRAD optimizer steps; EPOCHS_GRAD epochs -> trained_models_deg_gradlog/ (not evaluated)
#   rows:<none|sparse>:<seed>    boxplus on the second row set (sparse), or no degeneracy term (none; statistics on the dense rows);
#                                EPOCHS_ROWS epochs -> trained_models_deg_shuff/, then the test (200 iterations, 1e5 blocks per rate) -> results_deg/
#   test:<model.pth>             the test only
# environment (defaults): EPOCHS_GRAD=300 EPOCHS_ROWS=1000 GLE_GRAD=50 GLE_ROWS=100 GLB=32 SNAP=0,1,2,5,10,20,50,100,200,300,500 DRY=0
# Protocol: the defaults of bb_panq_deg.py ([[144,12,12]], 30 iterations, p ~ U(0, 0.18), 20000 new samples per epoch, batch 64,
# AdamW 1e-4, weight decay 1e-4, StepLR x0.1 after 1e7 samples, dropout 0.05, AMP). The logging does not change the training trajectory.
# Every training call uses --resume: repeating the same command continues an interrupted job from its last finished epoch, a finished job is
# skipped, and a finished grad job is extended by repeating it with a larger EPOCHS_GRAD. To restart a job from scratch delete its <tag>_* files.
# DRY=1 prints the commands without running them. EXTRA / EXTRA_TRAIN / EXTRA_TEST append arguments to all programs / the trainer / the test.
GPU=${1:-}; [ $# -gt 0 ] && shift
[ -z "$GPU" ] || [ $# -eq 0 ] && { sed -n '2,13p' "$0"; exit 1; }
cd "$(dirname "$0")" || exit 1
EPOCHS_GRAD=${EPOCHS_GRAD:-300}; EPOCHS_ROWS=${EPOCHS_ROWS:-1000}; GLE_GRAD=${GLE_GRAD:-50}; GLE_ROWS=${GLE_ROWS:-100}; GLB=${GLB:-32}
SNAP=${SNAP:-0,1,2,5,10,20,50,100,200,300,500}; DRY=${DRY:-0}; EXTRA=${EXTRA:-}; EXTRA_TRAIN=${EXTRA_TRAIN:-}; EXTRA_TEST=${EXTRA_TEST:-}
PROTO="--d 12 --batch_size 64"
tagof() { echo "BB_n144_k12_d12_${1}_seed${2}_it30_p0.18_n20000"; }

finished() {  # finished <out_dir> <tag> <epochs>: the log holds at least <epochs> epochs and the final weights exist
  [ -f "$1/$2_last.pth" ] && [ -f "$1/$2_log.json" ] && python -c "import json, sys; sys.exit(0 if len(json.load(open(sys.argv[1]))['epochs']) >= int(sys.argv[2]) else 1)" "$1/$2_log.json" "$3"
}

train() {  # train <out_dir> <tag> <epochs> <trainer arguments ...>
  local OUT=$1 TAG=$2 EP=$3; shift 3
  local LOG="$OUT/run_${TAG}.log"
  if finished "$OUT" "$TAG" "$EP"; then echo "[skip] $TAG: $EP epochs already finished in $OUT/"; return 0; fi
  local CMD="python bb_panq_deg.py $PROTO --epochs $EP --out_dir $OUT --tag $TAG --resume $* $EXTRA $EXTRA_TRAIN"
  if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$GPU $CMD"; return 0; fi
  mkdir -p "$OUT"
  echo "=== GPU $GPU: $TAG ($EP epochs)  log: $LOG  start $(date)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU $CMD 2>&1 | grep --line-buffered -v "Warning\|warn" | tee -a "$LOG"
  local RC=${PIPESTATUS[0]}
  [ "$RC" = 0 ] && echo "TRAIN_DONE $TAG $(date)" | tee -a "$LOG" || echo "[error] $TAG: the trainer stopped with exit code $RC (see $LOG)" | tee -a "$LOG"
  return "$RC"
}

test_model() {  # test of one model -> results_deg/<model basename>_200itr.{npy,json}
  local M=$1; local BASE; BASE=$(basename "${M%.pth}"); local RES="results_deg/${BASE}_200itr.json"
  case "$M" in *trained_models_deg_gradlog*)
    echo "[refuse] $M: its result file would carry the name of a model of trained_models_deg_shuff/ in results_deg/"; return 1 ;; esac
  [ -f "$RES" ] && { echo "[skip] test: $RES exists"; return 0; }
  local CMD="python bb_test_deg.py --d 12 --model $M $EXTRA $EXTRA_TEST"
  if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$GPU $CMD"; return 0; fi
  [ -f "$M" ] || { echo "[error] $M not found"; return 1; }
  mkdir -p results_deg; local LOG="results_deg/run_test_${BASE}.log"
  echo "=== GPU $GPU: test of $M  start $(date)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU $CMD 2>&1 | grep --line-buffered -v "Warning\|warn" | tee -a "$LOG"
  local RC=${PIPESTATUS[0]}
  [ "$RC" = 0 ] && echo "TEST_DONE $BASE $(date)" | tee -a "$LOG" || echo "[error] test of $BASE stopped with exit code $RC" | tee -a "$LOG"
  return "$RC"
}

RC_ALL=0
for JOB in "$@"; do
  IFS=: read -r KIND A S <<< "$JOB"
  case "$KIND" in
    grad|rows)
      [[ "$S" =~ ^[0-9]+$ ]] || { echo "[error] $JOB: seed missing (e.g. $KIND:$A:0)"; RC_ALL=1; continue; }
      if [ "$KIND" = grad ]; then
        case "$A" in boxplus) DT=boxplus_dense; LA="--loss boxplus --basis dense" ;; sine) DT=sine_dense_astra; LA="--loss sine --basis dense --sine_form astra" ;;
          *) echo "[error] $JOB: grad:<sine|boxplus>:<seed>"; RC_ALL=1; continue ;; esac
        train trained_models_deg_gradlog "$(tagof $DT "$S")" "$EPOCHS_GRAD" $LA --seed "$S" --grad_log_every "$GLE_GRAD" --grad_log_blocks "$GLB" --save_epochs "$SNAP" || RC_ALL=1
      else
        case "$A" in none) DT=noDeg; LA="--loss none --basis dense --grad_log_basis dense" ;; sparse) DT=boxplus_sparse; LA="--loss boxplus --basis sparse" ;;
          *) echo "[error] $JOB: rows:<none|sparse>:<seed>"; RC_ALL=1; continue ;; esac
        TAG=$(tagof $DT "$S")
        { train trained_models_deg_shuff "$TAG" "$EPOCHS_ROWS" $LA --seed "$S" --grad_log_every "$GLE_ROWS" --grad_log_blocks "$GLB" --save_epochs "$SNAP" \
            && test_model "trained_models_deg_shuff/${TAG}_best.pth"; } || RC_ALL=1
      fi ;;
    test) test_model "$A" || RC_ALL=1 ;;
    *) echo "[error] unknown job '$JOB'"; RC_ALL=1 ;;
  esac
done
[ "$DRY" = 1 ] || echo "ALL_JOBS_DONE (status $RC_ALL) $(date)"
exit $RC_ALL
