#!/usr/bin/env bash
set -euo pipefail
cd /home/myungw00/PROJECT/SPADE-Calib
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

CACHE=/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp104_cache
mkdir -p "$CACHE"
g++ -O3 -std=c++17 -I/usr/include/eigen3 scripts/experiments/exp104_plane_extract_cli.cpp -o "$CACHE/exp104_plane_extract_cli"

python3 scripts/experiments/run_exp104_all11.py --workers 4 --skip-existing
python3 scripts/experiments/plot_exp104_all11.py
