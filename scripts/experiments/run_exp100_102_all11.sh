#!/usr/bin/env bash
set -euo pipefail
cd /home/myungw00/PROJECT/SPADE-Calib
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

python3 scripts/experiments/extract_all11_shared_cache.py --workers 4 --skip-existing
python3 scripts/experiments/run_exp100_all11.py --workers 4 --skip-existing
python3 scripts/experiments/run_exp101_all11_complete.py --workers 4
python3 scripts/experiments/run_exp102_all11.py --workers 3 --skip-existing
python3 scripts/experiments/eval_all11_recon_calib.py --workers 4
