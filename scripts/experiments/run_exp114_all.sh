#!/usr/bin/env bash
# SPADE-EXP-114 reproducible end-to-end runner
# Usage: bash scripts/experiments/run_exp114_all.sh [WORKERS=4]
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
PY_SYS="/usr/bin/python3"
WORKERS="${1:-4}"

echo "=== [SPADE-EXP-114] Step 0: Config & Input Manifest ==="
"$PY" scripts/experiments/exp114_common.py
"$PY" scripts/experiments/exp114_perturbations.py

echo "=== [SPADE-EXP-114] Step 1: Motion & Surface Initializations (All-11, sys python for exact 0.0 EXP-111 parity) ==="
"$PY_SYS" scripts/experiments/exp114_motion_surface.py --resume

echo "=== [SPADE-EXP-114] Step 1b: Prepare DT Group Init JSONs ==="
"$PY" scripts/experiments/prepare_exp114_dt_inits.py

echo "=== [SPADE-EXP-114] Step 2: EXP-114A Core Ablation (F384) ==="
"$PY" scripts/experiments/exp114_dt_runner.py --group 114a_f384 --seq all --workers "$WORKERS" --resume

echo "=== [SPADE-EXP-114] Step 3: EXP-114E Ray Interpolation (F384) ==="
"$PY" scripts/experiments/exp114_dt_runner.py --group 114e_rays_f384 --seq all --workers "$WORKERS" --resume

echo "=== [SPADE-EXP-114] Step 4: EXP-114B Axis-wise Perturbations (F384) ==="
"$PY" scripts/experiments/exp114_dt_runner.py --group 114b_axis_f384 --seq all --workers "$WORKERS" --resume

echo "=== [SPADE-EXP-114] Step 5: EXP-114B Joint Perturbations (F384) ==="
"$PY" scripts/experiments/exp114_dt_runner.py --group 114b_joint_f384 --seq all --workers "$WORKERS" --resume

echo "=== [SPADE-EXP-114] Step 6: EXP-114F Frame Budget Interaction (F24/F96/FALL) ==="
"$PY" scripts/experiments/exp114_dt_runner.py --group 114f_F24 --seq all --workers "$WORKERS" --resume
"$PY" scripts/experiments/exp114_dt_runner.py --group 114f_F96 --seq all --workers "$WORKERS" --resume
"$PY" scripts/experiments/exp114_dt_runner.py --group 114f_FALL --seq all --workers 2 --resume

echo "=== [SPADE-EXP-114] Step 7: Basin & Stats Aggregation ==="
"$PY" scripts/experiments/exp114_basin_analysis.py
"$PY" scripts/experiments/exp114_stats_and_tables.py

echo "=== [SPADE-EXP-114] Step 8: Integration Audit ==="
"$PY" scripts/experiments/analyze_exp114.py

echo "=== [SPADE-EXP-114] Complete ==="
