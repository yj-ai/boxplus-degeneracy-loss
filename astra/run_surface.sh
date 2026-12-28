#!/bin/bash
# Astra on rotated surface codes, sine against boxplus. Only the row function of the degeneracy term differs between the two arms.
# Rows = the dense row set of the original trainer (kernels of Hx and Hz); model, the two cross-entropy terms, AdamW, step schedule
# and rate distribution as in gnn_train.py of the original repository; per-distance settings from Table 1 of Maan and Paler:
#   d = 5: 30 iterations, 2e5 patterns per epoch        d = 7: 45 iterations, 4e5 patterns per epoch        (p_max 0.15, test 1e4 at p 0.05)
# Batch size 64 for both distances (BS=<n> overrides; both arms must use the same value). Budget MAXS = 2e7 patterns (lr 1e-4 for
# 1e7 patterns, then 1e-5). Trainer: gnn_train_surf.py (seeded data, resume).
# usage: bash run_surface.sh <gpu> [<d>] ["<losses>"] ["<seeds>"]          defaults: 7 "sine boxplus" "0"
#   STAGE=train (default)  one run after another on the given GPU; an unfinished run continues from its last finished epoch
#   STAGE=pre              preflight: 2 short epochs per loss (20000 patterns each); prints seconds, peak GPU memory and the projected run time
#   STAGE=eval             paired evaluation of every finished model of this distance (gnn_test_surf.py, same seeded samples for all models)
# DRY=1 only prints. CKPT=best (default) | last selects the checkpoint for STAGE=eval.
# A run that is in progress in another process is skipped (lock file <tag>.lock), so the same command can be started on several GPUs:
# every process takes the next run that is neither finished nor in progress. STAGE=eval refuses to start twice on one result folder.
# Results: trained_models_surface/ , results_surface/d<d>_<ckpt>/ ; summary: python ../analysis/surface_pool.py --d <d>
set -u; cd "$(dirname "$0")"
GPU=${1:?usage: bash run_surface.sh <gpu> [<d>] [\"<losses>\"] [\"<seeds>\"]}; D=${2:-7}; LOSSES=${3:-"sine boxplus"}; SEEDS=${4:-"0"}
STAGE=${STAGE:-train}; DRY=${DRY:-0}; MAXS=${MAXS:-20000000}; CKPT=${CKPT:-best}; OUT=${OUT:-trained_models_surface}; RES=${RESROOT:-results_surface}/d${D}_$CKPT
DEV=$GPU; [ "$GPU" = cpu ] && DEV=""          # <gpu> = cpu: run on the CPU (small checks with TRAIN_ARGS / EVAL_ARGS)
case $D in
  5) IT=30; LTS=200000; BS=${BS:-64};;
  7) IT=45; LTS=400000; BS=${BS:-64};;
  *) echo "d must be 5 or 7"; exit 1;;
esac
tag() { echo "RP_d${D}_DP_${1}_dense_seed${2}_it${IT}_n${LTS}"; }
finished() { [ -f "$OUT/$1_log.json" ] && python3 -c "import json,sys; sys.exit(0 if len(json.load(open(sys.argv[1]))['epochs']) >= int(sys.argv[2]) // int(sys.argv[3]) else 1)" "$OUT/$1_log.json" "$MAXS" "$LTS"; }
if [ "$DRY" != 1 ]; then mkdir -p $OUT; fi
COMMON="--d $D --n_iters $IT --basis dense --batch_size $BS"
HAVE_FLOCK=1; command -v flock > /dev/null || { HAVE_FLOCK=0; echo "[note] flock not found: do not start the same run or the same evaluation twice"; }
if [ "$STAGE" = pre ]; then
  P=$OUT/preflight
  for LOSS in $LOSSES; do
    T=pre_d${D}_$LOSS; CMD="python gnn_train_surf.py $COMMON --loss $LOSS --seed 0 --len_train_set 20000 --max_samples 40000 --len_test_set 1000 --out_dir $P --tag $T ${TRAIN_ARGS:-}"
    echo "[preflight] CUDA_VISIBLE_DEVICES=$DEV $CMD"; [ "$DRY" = 1 ] && continue
    mkdir -p $P; CUDA_VISIBLE_DEVICES=$DEV $CMD > "$P/$T.log" 2>&1 || { echo "[FAILED] see $P/$T.log"; tail -5 "$P/$T.log"; exit 1; }
    python3 - "$P/${T}_log.json" "$LTS" "$MAXS" "$LOSS" <<'PY'
import json, sys
J = json.load(open(sys.argv[1])); lts, maxs, loss = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; e = J["epochs"]
tr = min(x["train_s"] for x in e); ev = min(x["eval_s"] for x in e); mem = max(x["gpu_mem_gb"] for x in e)
ep = tr * lts / 20000 + ev * 10; n = maxs // lts
print(f"  {loss}: {tr:.1f} s per 20000 training patterns, {ev:.1f} s per evaluation of 1000 blocks, peak GPU memory {mem:.1f} GB")
print(f"  {loss}: projected {ep / 60:.1f} min per epoch of {lts} patterns, {n} epochs = {ep * n / 3600:.1f} h per run")
if mem > 19: print(f"  {loss}: peak memory is close to the 24 GB of the card; use a smaller batch for both arms (BS=<n>)")
PY
  done; exit 0
fi
if [ "$STAGE" = train ]; then
  for S in $SEEDS; do for LOSS in $LOSSES; do
    T=$(tag $LOSS $S)
    if finished $T; then echo "[skip, finished] $T"; continue; fi
    if [ "$HAVE_FLOCK" = 1 ]; then
      if [ "$DRY" = 1 ]; then
        if [ -f "$OUT/$T.lock" ] && ! flock -n "$OUT/$T.lock" true; then echo "[skip, in progress in another process] $T"; continue; fi
      else
        exec 9> "$OUT/$T.lock"
        if ! flock -n 9; then echo "[skip, in progress in another process] $T"; exec 9>&-; continue; fi
        if finished $T; then echo "[skip, finished] $T"; exec 9>&-; continue; fi
      fi
    fi
    CMD="python gnn_train_surf.py $COMMON --loss $LOSS --seed $S --len_train_set $LTS --max_samples $MAXS --out_dir $OUT --tag $T --resume ${TRAIN_ARGS:-}"
    echo "[train] CUDA_VISIBLE_DEVICES=$DEV $CMD      $(date)"; [ "$DRY" = 1 ] && continue
    CUDA_VISIBLE_DEVICES=$DEV $CMD >> "$OUT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $OUT/$T.train.log"; exit 1; }
    [ "$HAVE_FLOCK" = 1 ] && exec 9>&-
  done; done
  echo "[done] train d $D gpu $GPU losses: $LOSSES seeds: $SEEDS  $(date)"; exit 0
fi
if [ "$STAGE" = eval ]; then
  MODELS=""
  for S in 0 1 2; do for LOSS in sine boxplus; do T=$(tag $LOSS $S); if finished $T && [ -f "$OUT/${T}_$CKPT.pth" ]; then MODELS="$MODELS $OUT/${T}_$CKPT.pth"; fi; done; done
  [ -n "$MODELS" ] || { echo "no finished model for d $D"; exit 1; }
  CMD="python gnn_test_surf.py --d $D --models $MODELS --out_dir $RES ${EVAL_ARGS:-}"
  echo "[eval] CUDA_VISIBLE_DEVICES=$DEV $CMD"; [ "$DRY" = 1 ] && exit 0
  mkdir -p $RES
  if [ "$HAVE_FLOCK" = 1 ]; then exec 8> "$RES/eval.lock"; flock -n 8 || { echo "an evaluation of $RES is already running in another process"; exit 1; }; fi
  CUDA_VISIBLE_DEVICES=$DEV $CMD 2>&1 | grep --line-buffered -v "Warning\|warn\|load_state_dict\|^Model loaded" | tee -a "$RES/eval.log"; exit ${PIPESTATUS[0]}
fi
echo "unknown STAGE $STAGE (train, pre or eval)"; exit 1
