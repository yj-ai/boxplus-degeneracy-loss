#!/bin/bash
# usage: bash run_arm.sh <gpu> <loss: boxplus|sine> <basis: dense|sparse> [seed=0] [grad_log_every=0]
# One Astra arm on the [[144,12,12]] code: training (d = 12, 1000 epochs, batch 64, p ~ U(0, 0.18), 20000 new samples per epoch,
# AdamW 1e-4 / weight decay 1e-4, StepLR every 1e7 samples, dropout 0.05, AMP; output in trained_models_deg_shuff/), then the
# evaluation (200 GNN iterations, 1e5 blocks per rate, p = 0.20 ... 0.04) into results_deg/.
# grad_log_every > 0 additionally records, every N optimizer steps, the gradient statistics of both losses at the current weights
# (grad_stats_deg.py); it does not change the training trajectory. 0 = off.
GPU=$1; LOSS=$2; BASIS=$3; SEED=${4:-0}; GLE=${5:-0}
[ -z "$GPU" ] || [ -z "$LOSS" ] || [ -z "$BASIS" ] && { echo "usage: bash run_arm.sh <gpu> <loss> <basis> [seed] [grad_log_every]"; exit 1; }
cd "$(dirname "$0")"
OUT=trained_models_deg_shuff
SUFFIX=""; [ "$LOSS" = sine ] && SUFFIX="_astra"
TAG="BB_n144_k12_d12_${LOSS}_${BASIS}${SUFFIX}_seed${SEED}_it30_p0.18_n20000"
LOG="$OUT/run_${TAG}.log"
[ -f "$OUT/${TAG}_last.pth" ] && { echo "$TAG already finished ($OUT/${TAG}_last.pth exists) - nothing to do"; exit 0; }
mkdir -p "$OUT"
echo "=== GPU $GPU: $TAG  (grad_log_every $GLE)  log: $LOG  start $(date)" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=$GPU python bb_panq_deg.py --d 12 --loss "$LOSS" --basis "$BASIS" --seed "$SEED" --epochs 1000 --batch_size 64 \
    --out_dir "$OUT" --grad_log_every "$GLE" 2>&1 | grep -v "Warning\|warn" | tee -a "$LOG"
echo "=== training done $(date); evaluating ${TAG}_best.pth" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=$GPU python bb_test_deg.py --d 12 --model "$OUT/${TAG}_best.pth" 2>&1 | grep -v "Warning\|warn" | tee -a "$LOG"
echo "ARM_DONE $(date)" | tee -a "$LOG"
