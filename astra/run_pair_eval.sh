#!/bin/bash
# usage: bash run_pair_eval.sh <gpu> [arms="sine_dense_astra boxplus_dense"] [seeds="0 1 2"]
#   e.g. two GPUs at once:  bash run_pair_eval.sh 0 sine_dense_astra      and      bash run_pair_eval.sh 1 boxplus_dense
# Paired evaluation of the [[144,12,12]] decoders with the test setting of bb_test_deg.py (200 GNN iterations, batch 128), with the
# outcome of every test block stored (bb_test_pair.py). Chunk c of rate p holds CHUNK blocks drawn with the sample seed
# round(p * 1e4) * 1000 + c (the rule of run_eval_lowp.sh), so every decoder sees the same blocks in the same chunk.
#   PLAN lists "rate:number of chunks" (rates on the 1e-4 grid). Chunk 1 of every rate is evaluated first, then chunk 2, and so on.
#   output:  ROOT/p<p>/c<chunk>/<model>_200itr_blocks.{npz,json}
#   logs:    ROOT/run_gpu<gpu>.log (progress and rate lines) and ROOT/run_gpu<gpu>.raw.log (everything the evaluator printed)
#   summary: python ../analysis/pair_eval_an.py
# environment (defaults): PLAN="0.04:3 0.05:2 0.06:1 0.08:1 0.10:1" CHUNK=100000 ROOT=results_pair WHICH=best DRY=0 PRE=1
# A finished (model, rate, chunk) file is skipped after its content has been compared with the request (blocks, seed, iterations, rate),
# so repeating the same command continues an interrupted run, and a larger PLAN adds chunks. A file that does not fit the request
# stops the run. An item that another running instance of this script is evaluating is left to that instance. DRY=1 lists what
# would run and writes nothing.
# PRE=1 first runs bb_test_pair.py --check on 2,600 blocks on this GPU (first seed of every arm, about a minute each): the counts are
# compared with the original logical_error_rate and every stored per-block value is recomputed independently; the run stops if
# anything differs. PRE=0 skips it.
# MODELS / ITERS / PRE_N / EXTRA_TEST set the model folder, the number of iterations, the size of the check and extra arguments of
# the evaluator; CVD sets CUDA_VISIBLE_DEVICES (default: the GPU index).
GPU=${1:-}; ARMS=${2:-"sine_dense_astra boxplus_dense"}; SEEDS=${3:-"0 1 2"}
[ -z "$GPU" ] && { sed -n '2,20p' "$0"; exit 1; }
cd "$(dirname "$0")" || exit 1
PLAN=${PLAN:-"0.04:3 0.05:2 0.06:1 0.08:1 0.10:1"}; CHUNK=${CHUNK:-100000}; ROOT=${ROOT:-results_pair}; WHICH=${WHICH:-best}
DRY=${DRY:-0}; PRE=${PRE:-1}; PRE_N=${PRE_N:-2600}; ITERS=${ITERS:-200}; MODELS=${MODELS:-trained_models_deg_shuff}; EXTRA_TEST=${EXTRA_TEST:-}
CVD=${CVD-$GPU}
case "$DRY" in 0|1) ;; *) echo "[error] DRY must be 0 or 1"; exit 1;; esac
case "$PRE" in 0|1) ;; *) echo "[error] PRE must be 0 or 1"; exit 1;; esac
for v in CHUNK ITERS PRE_N; do
  case "${!v}" in ''|*[!0-9]*|0*) echo "[error] $v must be a positive integer"; exit 1;; esac
done
read -r SEED0 _ <<< "$SEEDS"
[ -n "$SEED0" ] && [ -n "$ARMS" ] || { echo "[error] no arm or no seed given"; exit 1; }

# PLAN -> lines "rate-string chunks seed-base" (the rate string is built from the integer round(p * 1e4), with at least two decimals)
mapfile -t ENT < <(python - $PLAN <<'PY'
import sys
seen = set()
for e in sys.argv[1:]:
    try:
        r, n = e.split(":"); p = float(r); n = int(n)
    except ValueError: sys.exit(f"bad PLAN entry {e}")
    k = int(round(p * 1e4)) if p == p and abs(p) < 10 else -1
    if not (1 <= k <= 9999 and abs(p * 1e4 - k) < 1e-6 and n >= 1): sys.exit(f"bad PLAN entry {e} (a rate on the 1e-4 grid between 0.0001 and 0.9999, and at least one chunk)")
    if k in seen: sys.exit(f"the rate of PLAN entry {e} is listed twice")
    seen.add(k)
    s = "0." + f"{k:04d}".rstrip("0"); s += "0" * max(0, 4 - len(s))
    print(s, n, k * 1000)
PY
)
[ "${#ENT[@]}" -eq "$(echo $PLAN | wc -w)" ] && [ "${#ENT[@]}" -ge 1 ] || { echo "[error] PLAN must be a list of rate:chunks entries, e.g. \"0.06:1 0.08:1\""; exit 1; }
MAXC=0; for line in "${ENT[@]}"; do read -r p n sb <<< "$line"; [ "$n" -gt "$MAXC" ] && MAXC=$n; done

for arm in $ARMS; do for seed in $SEEDS; do
  M="$MODELS/BB_n144_k12_d12_${arm}_seed${seed}_it30_p0.18_n20000_${WHICH}.pth"
  [ -f "$M" ] || { echo "[error] $M not found"; exit 1; }
done; done

LOG="$ROOT/run_gpu${GPU}.log"; RAW="$ROOT/run_gpu${GPU}.raw.log"
SET="settings: GPU $GPU (CUDA_VISIBLE_DEVICES=$CVD), arms: $ARMS, seeds: $SEEDS, PLAN: $PLAN, CHUNK $CHUNK, ITERS $ITERS, WHICH $WHICH, MODELS $MODELS, ROOT $ROOT, PRE $PRE${EXTRA_TEST:+, EXTRA_TEST: $EXTRA_TEST}"
if [ "$DRY" = 1 ]; then echo "# $SET"; else mkdir -p "$ROOT/.locks" || exit 1; echo "=== $SET  $(date)" | tee -a "$LOG"; fi
HAVE_FLOCK=1; command -v flock > /dev/null || { HAVE_FLOCK=0; echo "[note] flock not found: two instances could evaluate the same item"; }

filt() { grep --line-buffered -v "Warning\|warn\|load_state_dict" | tee -a "$LOG"; }
why() { case "$1" in 3) echo "a --check comparison failed (see the [check] lines above)";; 4) echo "no GPU was available to the evaluator";; *) echo "exit code $1";; esac; }

# state of one (model, rate, chunk) item: "done", "absent", or the reason why the existing file does not fit the request
state() { python - "$1" "$2" "$3" "$4" "$5" <<'PY'
import json, os, sys
fj, chunk, seed, iters, p = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
if not os.path.exists(fj): print("absent"); sys.exit(0)
try:
    with open(fj) as f: m = json.load(f)
    got = (int(m["n_test"]), int(m["seed"]), int(m["args"]["n_iters"])); pm = float(m["p"])
except Exception as e: print(f"it cannot be read as a result file ({type(e).__name__})"); sys.exit(0)
if got != (chunk, seed, iters): print(f"it holds (blocks, sample seed, iterations) = {got} and the request is {(chunk, seed, iters)}")
elif abs(pm - p) > 1e-12: print(f"it holds p = {pm} and the request is {p}")
elif not os.path.exists(fj[:-5] + ".npz"): print("its .npz file is missing")
else: print("done")
PY
}

if [ "$PRE" = 1 ]; then
  PD="$ROOT/pre_gpu${GPU}"
  for arm in $ARMS; do
    BASE="BB_n144_k12_d12_${arm}_seed${SEED0}_it30_p0.18_n20000_${WHICH}"
    CMD="python bb_test_pair.py --d 12 --model $MODELS/${BASE}.pth --p 0.10 --n_test $PRE_N --seed 7 --n_iters $ITERS --out_dir $PD --check $EXTRA_TEST"
    if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$CVD $CMD   # check"; continue; fi
    echo "=== GPU $GPU check: $arm seed $SEED0, $PRE_N blocks at p=0.10, per-block values against logical_error_rate and an independent recomputation  $(date)" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=$CVD $CMD 2>&1 | tee -a "$RAW" | filt
    RC=${PIPESTATUS[0]}
    if [ "$RC" != 0 ]; then echo "[error] the check of $arm seed $SEED0 stopped: $(why "$RC")" | tee -a "$LOG"; exit "$RC"; fi
  done
fi

NRUN=0; NSKIP=0; NLEFT=0
for c in $(seq 1 "$MAXC"); do
  for line in "${ENT[@]}"; do
    read -r p n sb <<< "$line"; [ "$c" -le "$n" ] || continue
    CD=$(printf "%s/p%s/c%03d" "$ROOT" "$p" "$c"); SEED=$((sb + c))
    for arm in $ARMS; do for seed in $SEEDS; do
      BASE="BB_n144_k12_d12_${arm}_seed${seed}_it30_p0.18_n20000_${WHICH}"; FJ="$CD/${BASE}_${ITERS}itr_blocks.json"
      ST=$(state "$FJ" "$CHUNK" "$SEED" "$ITERS" "$p")
      if [ "$ST" = done ]; then NSKIP=$((NSKIP + 1)); continue; fi
      if [ "$ST" != absent ]; then
        echo "[error] $FJ exists but does not fit this run: $ST. Move or delete it together with its .npz file, or use another ROOT."; exit 1
      fi
      CMD="python bb_test_pair.py --d 12 --model $MODELS/${BASE}.pth --p $p --n_test $CHUNK --seed $SEED --n_iters $ITERS --out_dir $CD $EXTRA_TEST"
      if [ "$DRY" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$CVD $CMD"; NRUN=$((NRUN + 1)); continue; fi
      if [ "$HAVE_FLOCK" = 1 ]; then
        exec 9> "$ROOT/.locks/p${p}_$(printf "c%03d" "$c")_${BASE}_${ITERS}itr.lock"
        if ! flock -n 9; then
          echo "[left] $arm seed $seed p=$p chunk $c is being evaluated by another instance of this script" | tee -a "$LOG"
          exec 9>&-; NLEFT=$((NLEFT + 1)); continue
        fi
        if [ "$(state "$FJ" "$CHUNK" "$SEED" "$ITERS" "$p")" = done ]; then exec 9>&-; NSKIP=$((NSKIP + 1)); continue; fi
      fi
      echo "=== GPU $GPU: $arm seed $seed p=$p chunk $c (seed $SEED)  $(date)" | tee -a "$LOG"
      CUDA_VISIBLE_DEVICES=$CVD $CMD 2>&1 | tee -a "$RAW" | filt
      RC=${PIPESTATUS[0]}
      [ "$HAVE_FLOCK" = 1 ] && exec 9>&-
      if [ "$RC" != 0 ]; then echo "[error] $arm seed $seed p=$p chunk $c stopped: $(why "$RC")" | tee -a "$LOG"; exit "$RC"; fi
      NRUN=$((NRUN + 1))
    done; done
  done
done
if [ "$DRY" = 1 ]; then echo "# $NRUN runs to do, $NSKIP already finished"; exit 0; fi
if [ "$NLEFT" = 0 ]; then
  echo "PAIR_EVAL_DONE arms: $ARMS  seeds: $SEEDS  plan: $PLAN  ($NRUN runs made now, $NSKIP finished before)  $(date)" | tee -a "$LOG"
else
  echo "PAIR_EVAL_PARTIAL $NLEFT items were left to another instance ($NRUN runs made now, $NSKIP finished before); repeat this command when that instance has ended  $(date)" | tee -a "$LOG"
fi
