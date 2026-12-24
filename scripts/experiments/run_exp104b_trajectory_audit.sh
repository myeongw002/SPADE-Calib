#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python3 scripts/experiments/run_exp104b_trajectory_audit.py
python3 scripts/experiments/plot_exp104b_trajectory_audit.py
pytest tests/test_exp104b_trajectory_audit.py -q
