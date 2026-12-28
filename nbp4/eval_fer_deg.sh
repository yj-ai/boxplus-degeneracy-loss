#!/bin/bash
# usage: bash eval_fer_deg.sh <run_dir (training_results/deg/<tag>)> <iters> <eps0> [sim options, e.g. -e 300 -r 0.13 0.01 0.02]
# Runs bin/sim_deg on the trained weights of <run_dir>. The original C++ reader expects ./PCMs and
# ./training_results/toric_<n>_<k>_<m>/ relative to the working directory, so a small sim directory with symlinks is created.
set -e; cd "$(dirname "$0")"; ROOT=$PWD
RUN=$(realpath --relative-to="$ROOT" "$1"); IT=$2; EP0=$3; shift 3
W=$(ls -d "$RUN"/toric_*_2_* | head -1); B=$(basename "$W"); IFS=_ read -r _ N K M <<< "$B"
SIM="$RUN/simdir"; mkdir -p "$SIM/training_results"; ln -sfn "$ROOT/PCMs" "$SIM/PCMs"; ln -sfn "$ROOT/$W" "$SIM/training_results/$B"
[ -x bin/sim_deg ] || bash build_sim.sh
cd "$SIM" && "$ROOT/bin/sim_deg" "$N" "$K" "$M" "$IT" "$EP0" toric 1 "$@" | tee "fer_it${IT}_ep0${EP0}.txt"
