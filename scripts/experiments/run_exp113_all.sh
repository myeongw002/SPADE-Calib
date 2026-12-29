#!/usr/bin/env bash
# SPADE-EXP-113 reproducible end-to-end runner.
# Enforces single-thread BLAS/OMP per worker and shared worker budget <= 4.
# No plots/PNG/PDF are generated.
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
ALL_SEQS_CSV="00,01,02,03,04,05,06,07,08,09,10"
WORKERS_PER_JOB=2
RUN_TESTS=1
ONLY=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-tests)
      RUN_TESTS=0
      shift
      ;;
    --only)
      ONLY="${2:-}"
      shift 2
      ;;
    --workers)
      WORKERS_PER_JOB="${2:-2}"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

should_run() {
  local name="$1"
  if [[ -z "${ONLY}" ]]; then
    return 0
  fi
  [[ ",${ONLY}," == *",${name},"* ]]
}

run_if_present() {
  local script_path="$1"
  shift
  if [[ ! -f "${script_path}" ]]; then
    echo "[EXP-113] WARN: missing script ${script_path}, skipping."
    return 0
  fi
  echo "[EXP-113] Running: ${PYTHON_BIN} ${script_path} $*"
  "${PYTHON_BIN}" "${script_path}" "$@"
}

if [[ "${RUN_TESTS}" -eq 1 ]] && should_run "tests"; then
  echo "[EXP-113] Stage 0: Unit tests"
  "${PYTHON_BIN}" -m pytest tests/test_exp113_unit.py -v
fi

# Stage 1: Agent A (SfM Survival) — workers=2
if should_run "a"; then
  echo "[EXP-113] Stage 1: Agent A (SfM Survival Audit)"
  run_if_present "${SCRIPT_DIR}/exp113_agent_a_colmap_db.py" --workers "${WORKERS_PER_JOB}" --resume "${EXTRA_ARGS[@]}"
fi

# Stage 2: Agent B (Plane Geometry) & Agent C (Multi-View Info) — workers=2 each (total budget <= 4)
if should_run "b" || should_run "c"; then
  echo "[EXP-113] Stage 2: Agent B (Plane Geom self-test) & Agent C (Multi-View Info)"
  if should_run "b" && [[ -f "${SCRIPT_DIR}/exp113_agent_b_plane_geom.py" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/exp113_agent_b_plane_geom.py" --self-test &
    PID_B=$!
  else
    PID_B=""
  fi
  if should_run "c" && [[ -f "${SCRIPT_DIR}/exp113_agent_c_multiview_info.py" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/exp113_agent_c_multiview_info.py" --seq "${ALL_SEQS_CSV}" --workers "${WORKERS_PER_JOB}" --resume "${EXTRA_ARGS[@]}" &
    PID_C=$!
  else
    PID_C=""
  fi
  if [[ -n "${PID_B}" ]]; then
    wait "${PID_B}"
  fi
  if [[ -n "${PID_C}" ]]; then
    wait "${PID_C}"
  fi
fi

# Stage 3: Agent D (DT Scaling) — workers=2
if should_run "d"; then
  echo "[EXP-113] Stage 3: Agent D (DT Frame Budget Scaling)"
  run_if_present "${SCRIPT_DIR}/exp113_agent_d_dt_scaling.py" --workers "${WORKERS_PER_JOB}" "${EXTRA_ARGS[@]}"
fi

# Stage 4: Agent E (Integrator & Statistics)
if should_run "e"; then
  echo "[EXP-113] Stage 4: Agent E (Evaluation & Statistics Integrator)"
  run_if_present "${SCRIPT_DIR}/exp113_agent_e_eval_tests.py"
fi

echo "[EXP-113] Done."
