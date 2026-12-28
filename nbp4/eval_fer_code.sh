#!/bin/bash
# usage: bash eval_fer_code.sh <run_dir> <iters> <eps0> [sim options, e.g. -e 300 -r 0.10 0.01 0.02]
# eval_fer_deg.sh for any code type of the simulator: runs bin/sim_deg on the trained weights in <run_dir>/<toric|GB>_<n>_<k>_<m>/.
# The C++ reader expects ./PCMs and ./training_results/<code>_<n>_<k>_<m>/ relative to the working directory, so a small sim
# directory with symlinks is created inside the run folder. Output: <run_dir>/simdir/fer_it<iters>_ep0<eps0>.txt
#   untrained decoder (plain BP4): bash eval_fer_code.sh --untrained <out_dir> <toric|GB> <n> <k> <m> <iters> <eps0> [sim options]
set -e; cd "$(dirname "$0")"; ROOT=$PWD
[ -x bin/sim_deg ] || bash build_sim.sh
if [ "$1" = "--untrained" ]; then
  OUT=$2; CT=$3; N=$4; K=$5; M=$6; IT=$7; EP0=$8; shift 8
  SIM="$OUT/simdir"; mkdir -p "$SIM"; ln -sfn "$ROOT/PCMs" "$SIM/PCMs"
  cd "$SIM" && "$ROOT/bin/sim_deg" "$N" "$K" "$M" "$IT" "$EP0" "$CT" 0 "$@" | tee "fer_it${IT}_ep0${EP0}.txt"
  exit 0
fi
RUN=$(realpath --relative-to="$ROOT" "$1"); IT=$2; EP0=$3; shift 3
W=$(ls -d "$RUN"/toric_*_*_* "$RUN"/GB_*_*_* 2>/dev/null | head -1); [ -n "$W" ] || { echo "no weight folder in $RUN"; exit 1; }
B=$(basename "$W"); IFS=_ read -r CT N K M <<< "$B"
SIM="$RUN/simdir"; mkdir -p "$SIM/training_results"; ln -sfn "$ROOT/PCMs" "$SIM/PCMs"; ln -sfn "$ROOT/$W" "$SIM/training_results/$B"
cd "$SIM" && "$ROOT/bin/sim_deg" "$N" "$K" "$M" "$IT" "$EP0" "$CT" 1 "$@" | tee "fer_it${IT}_ep0${EP0}.txt"
