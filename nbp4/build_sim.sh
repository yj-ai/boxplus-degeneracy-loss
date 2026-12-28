#!/bin/bash
# Builds ./bin/sim_deg from the original C++ sources and simulateFER_deg.cpp.
cd "$(dirname "$0")"; mkdir -p bin
g++ -O2 -std=c++17 -fopenmp -ffast-math simulateFER_deg.cpp stabilizerCodes.cpp fileReader.cpp helpers.cpp -o bin/sim_deg && echo "built bin/sim_deg"
