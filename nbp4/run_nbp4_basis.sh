#!/bin/bash
# NBP4 on the toric code (L = 10) at loss scale 1: both losses on the second generating set of the normalizer (basis_HL).
# usage: bash run_nbp4_basis.sh <gpu> "<losses: boxplus sine>" "<seeds: 0 1 2>"      train_toric_deg_basis.py, then eval_fer_deg.sh
# DRY=1 only prints; FORCE=1 reruns an unfinished folder. A finished run (log.json with top-level time_s) is never retrained;
# a complete evaluation (12 points) is never rerun. Same protocol as run_nbp4.sh rows (2000 batches, eval -e 300 -r 0.13 0.01 0.02).
set -u; cd "$(dirname "$0")"
GPU=$1; LOSSES=$2; SEEDS=$3; ROOT=training_results/deg; [ "${DRY:-0}" = 1 ] || mkdir -p $ROOT; BASIS=basis_HL
[ -f $BASIS/toric_200_2_Gx_HL.npy ] || { echo "basis missing: run  python basis_HL/make_basis_HL.py  first"; exit 1; }
finished() { [ -f "$1/log.json" ] && python -c "import json,sys; sys.exit(0 if 'time_s' in json.load(open(sys.argv[1])) else 1)" "$1/log.json"; }
for LOSS in $LOSSES; do for S in $SEEDS; do
  T=nbp4_L10_m198_it25_${LOSS}_basisHL_seed$S; D=$ROOT/$T; F=$D/simdir/fer_it25_ep00.1.txt
  if finished "$D"; then echo "[skip train] $T"
  elif [ -e "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; continue
  else
    CMD="python train_toric_deg_basis.py --L 10 --variant nbp4 --loss $LOSS --basis $BASIS --loss_scale 1 --seed $S --gpu $GPU"
    echo "[train] $CMD"; [ "${DRY:-0}" = 1 ] || $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; continue; }
  fi
  if [ -f "$F" ] && [ "$(grep -c -E '^[0-9]' "$F")" -ge 12 ]; then echo "[skip eval] $T"
  else
    echo "[eval] $T"; [ "${DRY:-0}" = 1 ] || OMP_NUM_THREADS=${EVAL_THREADS:-8} bash eval_fer_deg.sh "$D" 25 0.1 -e 300 -r 0.13 0.01 0.02 > /dev/null
  fi
done; done
echo "[done] basis gpu $GPU losses: $LOSSES seeds: $SEEDS"
