#!/usr/bin/env bash
# Training time with and without the degeneracy term. Run it on a GPU with no other job.
#   usage: bash run_timing.sh <gpu> <stage> [stage ...]        stages: astra nbp4   (all = astra nbp4)
#   astra : REPS x {none, sine, boxplus}, EPOCHS epochs of the Astra training each (dense rows, batch 64, seed 0, no gradient
#           logging, no resume) -> trained_models_deg_timing/. Seconds per epoch = differences of time_s in <tag>_log.json; the
#           collector drops the first epoch.
#   nbp4  : REPS x {sine, sinevec, boxplus}, NB batches of the NBP4 training each (scale 1, the learning-rate schedule of the
#           2000-batch run, no monitoring evaluation before the last batch) -> ../nbp4/training_results/timing/. sine = the original
#           loss code, which loops over the blocks of a batch in Python; sinevec = the same function vectorized like the boxplus
#           term (train_toric_deg_vecsine.py). Seconds per batch = (t at batch NB - t at batch 10) / (NB - 10) from the printed times.
#   REPS=3  EPOCHS=6  NB=310  DRY=1 (print the commands only)  FORCE=1 (run although the GPU is not free)
#   collect: python ../analysis/timing.py
# Finished items are skipped, so the script can be restarted.
set -u
USAGE="usage: bash run_timing.sh <gpu> <stage> [stage ...]   (stages: astra nbp4 all)"
GPU=${1:?$USAGE}; shift; [ $# -ge 1 ] || { echo "$USAGE"; exit 1; }
cd "$(dirname "$0")" || exit 1
REPS=${REPS:-3}; EPOCHS=${EPOCHS:-6}; NB=${NB:-310}; DRY=${DRY:-0}; FORCE=${FORCE:-0}; RC_ALL=0
ADIR=trained_models_deg_timing
NBPDIR=../nbp4; TROOT=training_results/timing

gpu_free() {  # the times are reported as times on a dedicated GPU: stop when another job is on it
  [ "$DRY" = 1 ] && return 0
  local N M
  N=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPU" 2>/dev/null | grep -c .)
  M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1 | tr -d ' ')
  if [ "$N" != 0 ] || [ "${M:-99999}" -gt 500 ]; then
    echo "[GPU $GPU is not free: $N process(es), ${M:-?} MiB used]"
    [ "$FORCE" = 1 ] && { echo "   FORCE=1: running anyway; the times will not be those of a dedicated GPU"; return 0; }
    return 1
  fi
}

stage_astra() {
  local K LOSS TAG CMD
  for K in $(seq 1 "$REPS"); do for LOSS in none sine boxplus; do
    TAG=timing_${LOSS}_r$K
    if [ -f "$ADIR/${TAG}_log.json" ] && python -c "import json,sys; sys.exit(0 if len(json.load(open(sys.argv[1]))['epochs']) >= int(sys.argv[2]) else 1)" "$ADIR/${TAG}_log.json" "$EPOCHS"; then echo "[skip astra] $TAG"; continue; fi
    CMD="python bb_panq_deg.py --d 12 --batch_size 64 --loss $LOSS --basis dense --seed 0 --epochs $EPOCHS --out_dir $ADIR --tag $TAG"
    if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$GPU $CMD > $ADIR/run_$TAG.log"; continue; fi
    gpu_free || { RC_ALL=1; return 1; }
    mkdir -p "$ADIR"; echo "[astra $(date +%H:%M:%S)] $TAG"
    CUDA_VISIBLE_DEVICES=$GPU $CMD > "$ADIR/run_$TAG.log" 2>&1 || { echo "[FAILED] $TAG, see $ADIR/run_$TAG.log"; RC_ALL=1; continue; }
    python -c "import json,sys; t=[e['time_s'] for e in json.load(open(sys.argv[1]))['epochs']]; d=[t[i]-t[i-1] for i in range(1,len(t))]; print('   seconds per epoch (first epoch %.1f, dropped):' % t[0], ' '.join('%.1f' % x for x in d))" "$ADIR/${TAG}_log.json"
    sleep 3
  done; done
}

stage_nbp4() {
  local K ARM TAG SCRIPT LOSS CMD LOG
  for K in $(seq 1 "$REPS"); do for ARM in sine sinevec boxplus; do
    TAG=t_${ARM}_r$K; LOG=$TROOT/$TAG.train.log
    case "$ARM" in sine) SCRIPT=train_toric_deg.py; LOSS=sine ;; sinevec) SCRIPT=train_toric_deg_vecsine.py; LOSS=sine ;; *) SCRIPT=train_toric_deg.py; LOSS=boxplus ;; esac
    if [ -f "$NBPDIR/$LOG" ] && grep -q "^batch $NB/$NB " "$NBPDIR/$LOG" && [ -f "$NBPDIR/$TROOT/$TAG/log.json" ]; then echo "[skip nbp4] $TAG"; continue; fi
    CMD="python $SCRIPT --L 10 --variant nbp4 --loss $LOSS --loss_scale 1 --seed 0 --n_batches $NB --sched_iters 2000 --eval_every 1000000 --eval_n 100 --eval_eps 0.08 --out_root $TROOT --tag $TAG --gpu $GPU"
    if [ "$DRY" = 1 ]; then echo "(cd $NBPDIR && $CMD > $LOG)"; continue; fi
    gpu_free || { RC_ALL=1; return 1; }
    mkdir -p "$NBPDIR/$TROOT"; echo "[nbp4 $(date +%H:%M:%S)] $TAG"
    ( cd "$NBPDIR" && $CMD > "$LOG" 2>&1 ) || { echo "[FAILED] $TAG, see $NBPDIR/$LOG"; RC_ALL=1; continue; }
    grep -E "^batch (10|$NB)/" "$NBPDIR/$LOG" | cut -c1-110 | sed 's/^/   /'
    sleep 3
  done; done
}

for ST in "$@"; do
  case "$ST" in
    astra) stage_astra ;; nbp4) stage_nbp4 ;;
    all) stage_astra; stage_nbp4 ;;
    *) echo "[error] unknown stage $ST. $USAGE"; RC_ALL=1 ;;
  esac
done
[ "$RC_ALL" = 0 ] && echo "ALL_DONE $(date)   collect: python ../analysis/timing.py" || echo "FINISHED WITH ERRORS OR A BUSY GPU (see the lines above)"
exit "$RC_ALL"
