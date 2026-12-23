#!/usr/bin/env bash
set -euo pipefail
cd /home/myungw00/PROJECT/SPADE-Calib
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

python3 scripts/experiments/run_exp103_ba_cluster.py --workers 4
python3 scripts/experiments/plot_exp103_all11.py
