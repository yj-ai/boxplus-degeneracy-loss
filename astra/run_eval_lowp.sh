#!/bin/bash
# usage: bash run_eval_lowp.sh <gpu> [arms="sine_dense_astra boxplus_dense"] [seeds="0 1 2"]
#   e.g. all four arms:  bash run_eval_lowp.sh 0 "sine_dense_astra boxplus_dense sine_sparse_astra boxplus_sparse"
# Extended low-rate evaluation of the [[144,12,12]] models: every (model, p) point is evaluated until it holds at least TARGET
# failures (total logical error events), with the test of bb_test_deg.py (200 GNN iterations). Each point is evaluated in chunks of
# CHUNK blocks; chunk c of rate p uses the sample seed round(p * 1e4) * 1000 + c, so every model sees the same error samples in the
# same chunk. A point stops after the first chunk that brings its cumulative failures to TARGET or more, or after MAXCHUNKS chunks.
#   output: ROOT/p<p>/c<chunk>/<model>_200itr.{npy,json}        summary: python ../analysis/lowp_pool.py --allp
# environment (defaults): P="0.04 0.05" CHUNK=100000 TARGET=100 MAXCHUNKS=40 ROOT=results_deg_lowp WHICH=best DRY=0
# Finished chunks are skipped, so repeating the same command continues an interrupted run. DRY=1 prints the next command of every point.
# MODELS sets the folder of the models; EXTRA_TEST appends arguments to the test.
GPU=${1:-}; ARMS=${2:-"sine_dense_astra boxplus_dense"}; SEEDS=${3:-"0 1 2"}
[ -z "$GPU" ] && { sed -n '2,11p' "$0"; exit 1; }
cd "$(dirname "$0")" || exit 1
P=${P:-"0.04 0.05"}; CHUNK=${CHUNK:-100000}; TARGET=${TARGET:-100}; MAXCHUNKS=${MAXCHUNKS:-40}; ROOT=${ROOT:-results_deg_lowp}
WHICH=${WHICH:-best}; DRY=${DRY:-0}; MODELS=${MODELS:-trained_models_deg_shuff}; EXTRA_TEST=${EXTRA_TEST:-}
mkdir -p "$ROOT"; LOG="$ROOT/run_gpu${GPU}.log"

count() {  # count <p> <model basename>: cumulative "failures blocks chunks" over the finished chunks of this point
  python - "$ROOT/p$1" "$2" <<'PY'
import glob, json, sys
f = b = c = 0
for fn in sorted(glob.glob(f"{sys.argv[1]}/c*/{sys.argv[2]}_200itr.json")):
    d = json.load(open(fn)); n = d["args"]["n_test"]; f += round(d["rows"][0][3] * n); b += n; c += 1
print(f, b, c)
PY
}

for arm in $ARMS; do for seed in $SEEDS; do
  BASE="BB_n144_k12_d12_${arm}_seed${seed}_it30_p0.18_n20000_${WHICH}"; M="$MODELS/${BASE}.pth"
  [ -f "$M" ] || { echo "[error] $M not found" | tee -a "$LOG"; continue; }
  for p in $P; do
    for c in $(seq 1 "$MAXCHUNKS"); do
      read -r F B C < <(count "$p" "$BASE"); [ "$F" -ge "$TARGET" ] && break
      CD=$(printf "%s/p%s/c%03d" "$ROOT" "$p" "$c"); [ -f "$CD/${BASE}_200itr.json" ] && continue
      SEED=$(python -c "import sys; print(int(round(float(sys.argv[1]) * 1e4)) * 1000 + int(sys.argv[2]))" "$p" "$c")
      CMD="python bb_test_deg.py --d 12 --model $M --p $p --n_test $CHUNK --seed $SEED --out_dir $CD $EXTRA_TEST"
      if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$GPU $CMD      # so far: $F failures in $B blocks"; continue 2; fi
      echo "=== GPU $GPU: $arm seed $seed p=$p chunk $c (seed $SEED; so far $F failures in $B blocks)  $(date)" | tee -a "$LOG"
      CUDA_VISIBLE_DEVICES=$GPU $CMD 2>&1 | grep --line-buffered -v "Warning\|warn\|load_state_dict" | tee -a "$LOG"
      RC=${PIPESTATUS[0]}
      if [ "$RC" != 0 ]; then echo "[error] $arm seed $seed p=$p chunk $c stopped with exit code $RC" | tee -a "$LOG"; exit "$RC"; fi
    done
    read -r F B C < <(count "$p" "$BASE")
    if [ "$F" -ge "$TARGET" ]; then echo "[done] $arm seed $seed p=$p: $F failures in $B blocks ($C chunks)" | tee -a "$LOG"
    else echo "[cap] $arm seed $seed p=$p: only $F failures in $B blocks after $C chunks (MAXCHUNKS=$MAXCHUNKS)" | tee -a "$LOG"; fi
  done
done; done
[ "$DRY" = 1 ] || echo "EVAL_DONE arms: $ARMS  seeds: $SEEDS  $(date)" | tee -a "$LOG"
