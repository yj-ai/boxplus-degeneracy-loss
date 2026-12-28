#!/usr/bin/env bash
# NOBP4: training with gradient records. The training loop is the one of run_nobp4_seeds.sh (same settings, loss scale 1, same
# seeds and error stream), plus a measurement of both losses on the training batch before the step at batch 1, every MEAS_EVERY
# batches and at the last batch.
#   usage: bash run_nobp4_grad.sh <gpu> [seed ...]        (default seeds: 0 1 2; per seed: boxplus, then sine; a few minutes each on GPU)
#   DRY=1 prints the commands only   FORCE=1 reruns an unfinished folder   MEAS_EVERY=10
#   output : training_results/deg_gradlog_nobp4/nobp4_L10_m600_it18_<loss>_seed<S>/{grad.jsonl, log.json, toric_200_2_600/}
#            training_results/deg_gradlog_nobp4/<tag>.train.log
#   collect: python ../analysis/nobp4_cond.py training_results/deg_gradlog_nobp4/nobp4_L10_m600_it18_{boxplus,sine}_seed{0,1,2}
# Finished runs (log.json with time_s and grad.jsonl) are skipped, so the script can be restarted at any time.
set -u
GPU=${1:?usage: bash run_nobp4_grad.sh <gpu> [seed ...]}; shift
SEEDS=${*:-0 1 2}
cd "$(dirname "$0")" || exit 1
ROOT=training_results/deg_gradlog_nobp4; mkdir -p $ROOT; DRY=${DRY:-0}; RC_ALL=0
finished() { [ -f "$1/log.json" ] && [ -f "$1/grad.jsonl" ] && python -c "import json,sys; sys.exit(0 if 'time_s' in json.load(open(sys.argv[1])) else 1)" "$1/log.json"; }
for S in $SEEDS; do for LOSS in boxplus sine; do
  T=nobp4_L10_m600_it18_${LOSS}_seed$S; D=$ROOT/$T
  if finished "$D"; then echo "[skip] $T"; continue; fi
  if [ -d "$D" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip, unfinished folder exists; FORCE=1 to rerun] $T"; RC_ALL=1; continue; fi
  CMD="python grad_stats_nbp4.py train --L 10 --variant nobp4 --loss $LOSS --loss_scale 1 --seed $S --gpu $GPU --meas_every ${MEAS_EVERY:-10} --out_root $ROOT"
  echo "[grad $(date +%H:%M:%S)] $CMD > $ROOT/$T.train.log"
  if [ "$DRY" != 1 ]; then
    [ -d "$D" ] && rm -f "$D/grad.jsonl" "$D/log.json"
    $CMD > "$ROOT/$T.train.log" 2>&1 || { echo "[FAILED] $T, see $ROOT/$T.train.log"; RC_ALL=1; continue; }
  fi
done; done
echo "[done $(date +%H:%M:%S)] gpu $GPU seeds: $SEEDS"; exit $RC_ALL
