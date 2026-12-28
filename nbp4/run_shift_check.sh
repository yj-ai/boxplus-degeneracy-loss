#!/usr/bin/env bash
# Constant-shift check (CPU only, no training): FER of the untrained decoder and of the untrained decoder with one constant
# added to every clipped weight, for NOBP4 and NBP4 on the toric code (L = 10).
#   usage: bash run_shift_check.sh [nobp4|nbp4|all]          (default: all)
#   DRY=1 prints the commands only   EVAL_THREADS=8
#   NOBP4: untrained decoder and shifts 0.01 0.021 0.04, p = 0.11 .. 0.06
#   NBP4 : untrained decoder (shift 0) and shift 0.04, p = 0.10 .. 0.01
#   output : training_results/deg_gradlog_nobp4/{obp4opt_L10,shift_p<delta>}/fer_train6_p0.06-0.11.txt
#            training_results/deg_gradlog_nobp4/nbp4_shift_p<delta>/fer_p0.01-0.10.txt
#   collect: python ../analysis/nobp4_shift_pool.py          (also reads the trained decoders of run_nobp4_seeds.sh and run_scale_sweep.sh)
# Folders that already hold the result file are skipped, so the script can be restarted at any time.
set -u
WHAT=${1:-all}
case "$WHAT" in nobp4|nbp4|all) ;; *) echo "usage: bash run_shift_check.sh [nobp4|nbp4|all]"; exit 1 ;; esac
cd "$(dirname "$0")" || exit 1
ROOT=training_results/deg_gradlog_nobp4; mkdir -p $ROOT; DRY=${DRY:-0}; RC_ALL=0
one() {  # <folder> <command that writes the decoder> <iterations> <eps0> <simulator output> <result file> <rate range>
  local D=$ROOT/$1 MAKE=$2 EVAL="bash eval_fer_deg.sh $ROOT/$1 $3 $4 -e 300 -r $7"
  if [ -f "$D/$6" ]; then echo "[skip] $1"; return; fi
  echo "[make] $MAKE"; echo "[eval] OMP_NUM_THREADS=${EVAL_THREADS:-8} $EVAL"; echo "[copy] $D/simdir/$5 -> $D/$6"
  [ "$DRY" = 1 ] && return
  $MAKE > "$D.make.log" 2>&1 || { echo "[FAILED] $1, see $D.make.log"; RC_ALL=1; return; }
  OMP_NUM_THREADS=${EVAL_THREADS:-8} $EVAL > /dev/null || { echo "[FAILED] eval $1"; RC_ALL=1; return; }
  cp "$D/simdir/$5" "$D/$6"; echo "[done $(date +%H:%M:%S)] $D/$6: $(grep -c -E '^[0-9]' "$D/$6") rates"
}
if [ "$WHAT" != nbp4 ]; then
  one obp4opt_L10 "python train_toric_deg.py --L 10 --variant nobp4 --loss sine --n_batches 0 --out_root $ROOT --tag obp4opt_L10 --cpu" \
      18 0.45 fer_it18_ep00.45.txt fer_train6_p0.06-0.11.txt "0.11 0.01 0.06"
  for DELTA in 0.01 0.021 0.04; do
    one shift_p$DELTA "python nobp4_shift_test.py $DELTA $ROOT/shift_p$DELTA nobp4" 18 0.45 fer_it18_ep00.45.txt fer_train6_p0.06-0.11.txt "0.11 0.01 0.06"
  done
fi
if [ "$WHAT" != nobp4 ]; then
  for DELTA in 0 0.04; do
    one nbp4_shift_p$DELTA "python nobp4_shift_test.py $DELTA $ROOT/nbp4_shift_p$DELTA nbp4" 25 0.1 fer_it25_ep00.1.txt fer_p0.01-0.10.txt "0.1 0.01 0.01"
  done
fi
[ "$RC_ALL" = 0 ] && echo "ALL_DONE $(date)" || echo "FINISHED WITH ERRORS (see the lines above)"
exit "$RC_ALL"
