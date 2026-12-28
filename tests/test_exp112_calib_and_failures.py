#!/usr/bin/env python3
"""Unit and Seq 02/04 smoke tests for SPADE-EXP-112 Agent D (exp112_calib_and_failures.py)."""
from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp112_calib_and_failures import (
    _classify_nfev100_outcome,
    _returned_pose_stage,
    _run_has_failure,
    classify_tr_tradeoff,
    compute_linear_influence,
    run_calib_and_failures,
)
from exp112_common import REF_DT6_EXPECTED


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_classify_tr_tradeoff_all_cases() -> None:
    # A: T down, R down
    assert classify_tr_tradeoff(-1.2, -0.05) == "A"
    # B: T down, R up (or zero R change with T down beyond threshold)
    assert classify_tr_tradeoff(-2.0, 0.08) == "B"
    assert classify_tr_tradeoff(-0.5, 0.0) == "B"
    # C: T up (or zero T change with R down beyond threshold), R down
    assert classify_tr_tradeoff(1.5, -0.04) == "C"
    assert classify_tr_tradeoff(0.0, -0.05) == "C"
    # D: T up, R up
    assert classify_tr_tradeoff(0.8, 0.03) == "D"
    # E: negligible |dT| < 0.1 cm and |dR| < 0.01 deg
    assert classify_tr_tradeoff(0.09, -0.009) == "E"
    assert classify_tr_tradeoff(-0.05, 0.005) == "E"
    assert classify_tr_tradeoff(0.0, 0.0) == "E"
    # F: solver failure / hard-discard overrides metric improvements
    assert classify_tr_tradeoff(-5.0, -0.2, solver_failed=True) == "F"
    assert classify_tr_tradeoff(0.0, 0.0, solver_failed=True) == "F"
    assert classify_tr_tradeoff(float("nan"), 0.0) == "F"


def test_linear_influence_sign_convention() -> None:
    # Symmetric positive-definite 6x6 Hessian with pitch (idx 0) - ty (idx 4) coupling
    rng = np.random.default_rng(42)
    A = rng.standard_normal((6, 6))
    H = A.T @ A + np.diag([5.0, 4.0, 4.0, 10.0, 8.0, 6.0])
    H[0, 4] = H[4, 0] = 2.0  # pitch-ty cross coupling

    # Suppose frame 1 pulls ty positively -> its gradient dC/d(ty) < 0 (descent -g points +ty)
    g1 = np.array([0.0, 0.0, 0.0, 0.0, -2.5, 0.0], dtype=np.float64)
    g2 = np.array([0.2, -0.1, 0.05, 0.3, 1.0, -0.2], dtype=np.float64)
    g_total = g1 + g2

    # Full GN step: dxi_full = -H^{-1} g_total
    dxi_full = -np.linalg.solve(H, g_total)
    # Drop frame 1 (keeping H fixed): dxi_{-1} = -H^{-1} (g_total - g1)
    dxi_drop1 = -np.linalg.solve(H, g_total - g1)
    exact_shift = dxi_drop1 - dxi_full

    infl1 = compute_linear_influence(H, g1)
    infl2 = compute_linear_influence(H, g2)

    np.testing.assert_allclose(infl1, exact_shift, rtol=1e-12, atol=1e-12)
    # Dropping a frame pushing ty positively must shift ty negatively
    assert infl1[4] < 0.0
    # Additivity: sum of frame influences == -dxi_full
    np.testing.assert_allclose(infl1 + infl2, -dxi_full, rtol=1e-12, atol=1e-12)


def test_run_has_failure_partial_iter() -> None:
    diag_partial = {
        "opt_success": False,
        "opt_status": 0,
        "outer_traces": [
            {"iter": 0, "opt_status": 2, "opt_success": True, "accepted": True, "skipped_insufficient": False},
            {"iter": 1, "opt_status": 0, "opt_success": False, "accepted": False, "skipped_insufficient": False},
        ],
    }
    assert _run_has_failure(diag_partial) is True
    assert _returned_pose_stage(diag_partial) == "after_it0"

    diag_ok = {
        "opt_success": True,
        "opt_status": 3,
        "outer_traces": [
            {"iter": 0, "opt_status": 2, "opt_success": True, "accepted": True, "skipped_insufficient": False},
            {"iter": 1, "opt_status": 3, "opt_success": True, "accepted": True, "skipped_insufficient": False},
        ],
    }
    assert _run_has_failure(diag_ok) is False
    assert _returned_pose_stage(diag_ok) == "after_it1"

    assert _classify_nfev100_outcome(diag_partial, {"t_cm": 5.0, "r_deg": 0.2}, {"t_cm": 2.0, "r_deg": 0.1}) == "still_status0"
    assert _classify_nfev100_outcome(diag_ok, {"t_cm": 5.0, "r_deg": 0.2}, {"t_cm": 2.0, "r_deg": 0.1}) == "gt_improved"
    assert _classify_nfev100_outcome(diag_ok, {"t_cm": 5.0, "r_deg": 0.2}, {"t_cm": 7.5, "r_deg": 0.3}) == "gt_worsened_wrong_basin"
    assert _classify_nfev100_outcome(diag_ok, {"t_cm": 5.0, "r_deg": 0.2}, {"t_cm": 5.05, "r_deg": 0.205}) == "unchanged"


def test_smoke_seq02_and_seq04_skip_pool(tmp_path: Path) -> None:
    summary = run_calib_and_failures(
        seqs=["02", "04"],
        include_natural_pool=False,
        out_dir=tmp_path,
    )
    assert summary["seqs"] == ["02", "04"]
    assert summary["pool_summary_counts"]["pool_skipped"] is True

    # 1. Required output files exist
    for fname in (
        "calibration_per_seq.csv",
        "dt_iteration_trace.csv",
        "hard_discard_analysis.csv",
        "natural_xc3_propagation_summary.json",
        "seq02_ty_contribution.csv",
    ):
        assert (tmp_path / fname).is_file(), f"Missing {fname}"

    # 2. Exact 0.00000 cm regression vs unmodified solve_dt_refine_v2
    for seq in ("02", "04"):
        rs = summary["regression_summary"][seq]
        assert rs["max_abs_diff_vs_orig"] == pytest.approx(0.0, abs=1e-12)
        assert rs["dt_cm_vs_orig"] == pytest.approx(0.0, abs=1e-9)
        assert rs["dr_deg_vs_orig"] == pytest.approx(0.0, abs=1e-9)
        ref = REF_DT6_EXPECTED[seq]
        assert abs(rs["c3_t_cm"] - ref["c3_t_cm"]) < 0.02
        assert abs(rs["dt_t_cm"] - ref["dt_t_cm"]) < 0.02
        assert abs(rs["dt_r_deg"] - ref["dt_r_deg"]) < 0.002

    # 3. Seq 02 ty sign flip (-3.88 -> +5.47 cm)
    calib_rows = _read_csv(tmp_path / "calibration_per_seq.csv")
    c3_02 = [r for r in calib_rows if r["seq"] == "02" and r["stage"] == "C3"][0]
    dt_02 = [r for r in calib_rows if r["seq"] == "02" and r["stage"] == "Final_DT6"][0]
    assert float(c3_02["ty_cm"]) == pytest.approx(-3.88, abs=0.05)
    assert float(dt_02["ty_cm"]) == pytest.approx(5.47, abs=0.05)
    assert float(c3_02["ty_cm"]) < 0.0 < float(dt_02["ty_cm"])
    assert dt_02["tr_class"] in {"A", "B", "C", "D", "E", "F"}

    # Check all 6 stages present per sequence
    for seq in ("02", "04"):
        stages = [r["stage"] for r in calib_rows if r["seq"] == seq]
        assert stages == ["HE", "GroundPre", "C3", "DT_it0", "DT_it1", "Final_DT6"]

    # 4. dt_iteration_trace.csv integrity
    trace_rows = _read_csv(tmp_path / "dt_iteration_trace.csv")
    assert len(trace_rows) == 4  # 2 seqs x 2 outer iters
    for r in trace_rows:
        assert r["opt_status"] != ""
        assert int(r["nfev"]) > 0
        assert float(r["cost_before"]) > 0.0

    # 5. seq02_ty_contribution.csv integrity including nonlinear LOFO & additivity
    s2_rows = _read_csv(tmp_path / "seq02_ty_contribution.csv")
    group_types = {r["group_type"] for r in s2_rows}
    assert group_types == {"frame", "orientation", "depth_bin", "image_half_v", "ground_prox", "fixed_support_check"}

    for pose_name in ("X_C3", "after_it0", "X_GT"):
        fr = [r for r in s2_rows if r["eval_pose"] == pose_name and r["group_type"] == "frame"]
        assert len(fr) == 24

    lofo_rows = [
        r for r in s2_rows
        if r["eval_pose"] == "X_C3" and r["group_type"] == "frame" and r["lofo_selected"] == "1"
    ]
    assert 6 <= len(lofo_rows) <= 12
    for r in lofo_rows:
        assert np.isfinite(float(r["actual_lofo_dty_cm"]))
        assert np.isfinite(float(r["actual_lofo_dt_cm"]))
        assert np.isfinite(float(r["actual_lofo_dr_deg"]))
        assert np.isfinite(float(r["actual_lofo_dt_error_cm"]))

    # Additive check: sum of 24 frame linear_influence_y_cm == sum of orientation == dynamic_full_dt6
    fr_c3 = [r for r in s2_rows if r["eval_pose"] == "X_C3" and r["group_type"] == "frame"]
    or_c3 = [r for r in s2_rows if r["eval_pose"] == "X_C3" and r["group_type"] == "orientation"]
    tot_c3 = [r for r in s2_rows if r["group_type"] == "fixed_support_check" and r["group_id"] == "dynamic_full_dt6"][0]
    sum_fr = sum(float(r["linear_influence_y_cm"]) for r in fr_c3)
    sum_or = sum(float(r["linear_influence_y_cm"]) for r in or_c3)
    tot_val = float(tot_c3["linear_influence_y_cm"])
    assert sum_fr == pytest.approx(tot_val, abs=1e-6)
    assert sum_or == pytest.approx(tot_val, abs=1e-6)

    # 6. hard_discard_analysis.csv & summary json
    hd_rows = _read_csv(tmp_path / "hard_discard_analysis.csv")
    assert len(hd_rows) == 2
    assert {r["seq"] for r in hd_rows} == {"02", "04"}
    pool_json = json.loads((tmp_path / "natural_xc3_propagation_summary.json").read_text(encoding="utf-8"))
    assert pool_json["pool_skipped"] is True
