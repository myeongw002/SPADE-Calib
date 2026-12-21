#!/usr/bin/env bash
set -euo pipefail

# Reproducible runner for SPADE-Calib Complementary Scene Selection Study (KITTI 00-10)
# Base commit: a17f88b (branch: feat/cmsc-multiscale-07)
# Output dir : results/complementary_scene_selection_20261221/

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

echo "[1/9] Unit tests (12/12: Jacobians, SE(3), PSD, unit scaling, singular, GT-free)"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest tests/test_complementary_selection.py -v

echo "[2/9] EXP-1: Scene coverage audit across KITTI 00-10"
"$PY" scripts/experiments/audit_scene_coverage.py

echo "[3/9] EXP-2: HE motion-pair & crossing-pair observability audit"
"$PY" scripts/experiments/audit_he_pair_information.py

echo "[4/9] EXP-3: DT sampling ablation (D0-D11 + point-matched)"
"$PY" scripts/experiments/eval_dt_sampling_ablation.py --seqs 00 01 02 03 04 05 06 07 08 09 10

echo "[5/9] EXP-4: DT convergence basin & Seq 01/04/07 root-cause diagnosis"
"$PY" scripts/experiments/diagnose_dt_convergence.py --seqs 01 04 07

echo "[6/9] EXP-5/6/7 precompute: per-frame DT features & 6x6 information (stride=1)"
"$PY" scripts/experiments/compute_dt_information.py --seqs 00 01 02 03 04 05 06 07 08 09 10 --stride 1

echo "[7/9] EXP-5/6/7 select & evaluate (G0-G3, SEL_C0-C5, *_NMS, R0-R3)"
"$PY" scripts/experiments/select_complementary_frames.py --seqs 00 01 02 03 04 05 06 07 08 09 10
"$PY" scripts/experiments/eval_complementary_selection.py --seqs 00 01 02 03 04 05 06 07 08 09 10

echo "[8/9] Independent statistical analysis & hypothesis summary"
"$PY" scripts/experiments/analyze_complementary_results.py

echo "[9/9] Publication figures (Figures 1-11, PNG + PDF)"
"$PY" scripts/experiments/plot_complementary_results.py

echo "Done. Outputs saved under results/complementary_scene_selection_20261221/"
