#!/usr/bin/env python3
"""Unit tests and Seq 04 smoke tests for SPADE-EXP-112 Agent C diagnostics."""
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

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]
os.chdir(ROOT)

from exp112_common import (
    DT_GATE_PX,
    collect_dt_active,
    eval_dt_residuals_and_cost,
    load_exp112_seq_data,
)
from exp112_objective_and_num import (
    compute_schur_observability,
    run_jacobian_validation,
    run_seq04_numerical_sensitivity,
    solve_profile_5dof_axis,
)


def test_schur_complement_psd_and_block_inverse_identity() -> None:
    """Verify H_t|R and H_R|t are PSD and their inverses match the 6x6 block inverse exactly."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(20, 6))
    # Scale columns to mimic realistic [rad, m] magnitude spread
    scales = np.array([10.0, 12.0, 8.0, 1.5, 2.0, 0.8])
    A = A * scales[None, :]
    H = A.T @ A
    g = rng.normal(size=6)

    obs = compute_schur_observability(H, g)
    H_inv = np.linalg.inv(H)

    # PSD checks
    assert np.all(obs["eig_H"] > 0.0)
    assert np.all(obs["eig_t_given_R"] > 0.0)
    assert np.all(obs["eig_R_given_t"] > 0.0)

    # Block inverse identity: inv(H_t|R) == inv(H)[3:, 3:], inv(H_R|t) == inv(H)[:3, :3]
    np.testing.assert_allclose(np.linalg.inv(obs["H_t_given_R"]), H_inv[3:, 3:], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.linalg.inv(obs["H_R_given_t"]), H_inv[:3, :3], rtol=1e-10, atol=1e-12)

    # Coupling ratio bounded in [0, 1] and Schur retention in (0, 1]
    assert 0.0 <= obs["coupling_ratio"] <= 1.0
    assert 0.0 < obs["schur_t_retention"] <= 1.0 + 1e-12
    assert 0.0 < obs["schur_R_retention"] <= 1.0 + 1e-12

    # Predicted GN update matches -H^{-1} g
    np.testing.assert_allclose(obs["dx_gn"], -H_inv @ g, rtol=1e-10, atol=1e-12)


def test_profile_5dof_le_slice_synthetic() -> None:
    """Verify E_profile <= E_slice holds everywhere on a tiny synthetic DT scene."""
    rng = np.random.default_rng(7)
    H_im, W_im = 120, 160
    yy, xx = np.mgrid[0:H_im, 0:W_im]
    # Smooth quadratic-like distance field centered at a tilted line
    dt_map = np.abs(0.6 * (xx - 80.0) + 0.8 * (yy - 60.0)).astype(np.float32)
    dt_map = np.minimum(dt_map, np.abs(-0.8 * (xx - 80.0) + 0.6 * (yy - 60.0)).astype(np.float32))

    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # 80 synthetic 3D points in front of the camera
    pts = np.column_stack([
        rng.uniform(-4.0, 4.0, size=80),
        rng.uniform(-3.0, 3.0, size=80),
        rng.uniform(5.0, 15.0, size=80),
    ])
    X0 = np.eye(4, dtype=np.float64)
    X0[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.1], degrees=True).as_matrix()
    X0[:3, 3] = np.array([0.02, -0.01, 0.03])

    dt_frames = [{"idx": 0, "frame": 0, "frame_id": 0, "W": W_im, "H": H_im, "pts": pts, "dt": dt_map}]
    dt_active, n_tot = collect_dt_active(X0, dt_frames, K, dt_gate_px=50.0)
    assert n_tot > 20

    deltas = np.linspace(-0.08, 0.08, 9)
    axis_ty = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    prof = solve_profile_5dof_axis(X0[:3, :3], X0[:3, 3], dt_active, K, axis_ty, deltas, max_nfev=30)
    assert len(prof) == len(deltas)
    for d, info in zip(deltas, prof):
        xi_slice = d * axis_ty
        c_slice = float(eval_dt_residuals_and_cost(xi_slice, X0[:3, :3], X0[:3, 3], dt_active, K)["cost"])
        assert np.isclose(info["slice_cost_for_compare"], c_slice, rtol=1e-12, atol=1e-14)
        assert info["cost"] <= c_slice + 1e-12
        assert info["profile_le_slice"] == 1


def test_seq04_jacobian_validation_smoke(tmp_path: Path) -> None:
    """Smoke test on Seq 04: analytic bilinear vs central FD 3pt med error < 1e-6 on smooth interior."""
    out_csv = tmp_path / "jacobian_validation.csv"
    rows = run_jacobian_validation(["04"], out_path=out_csv, include_edge_normal_approx=True)
    assert out_csv.is_file()

    # Check smooth_interior central_3pt_1e-6 vs analytic_bilinear
    hits = [
        r for r in rows
        if r["seq"] == "04" and r["anchor"] == "X_C3"
        and r["method"] == "central_3pt_1e-6" and r["subset"] == "smooth_interior"
    ]
    assert len(hits) == 1
    assert hits[0]["n_pts"] > 0
    assert hits[0]["abs_err_med"] < 1e-6
    assert hits[0]["grad_dir_cos"] > 0.999999

    # Also check analytic_bilinear exact 0.0 self-error and edge_normal_approx presence
    self_hits = [r for r in rows if r["method"] == "analytic_bilinear" and r["subset"] == "smooth_interior"]
    assert all(r["abs_err_max"] == 0.0 for r in self_hits)
    approx_hits = [r for r in rows if r["method"] == "edge_normal_approx" and r["subset"] == "smooth_interior"]
    assert len(approx_hits) == 2
    assert all(r["is_approx"] == 1 for r in approx_hits)


def test_seq04_numerical_sensitivity_smoke(tmp_path: Path) -> None:
    """Smoke test on Seq 04: reproduce 43.04 cm vs 61.35 cm (status=2) and exact repeat determinism."""
    out_csv = tmp_path / "seq04_numerical_sensitivity.csv"
    rows = run_seq04_numerical_sensitivity(out_path=out_csv)
    assert out_csv.is_file()

    m3_base = [r for r in rows if r["matcher"] == "M3_FINITE_PATCH" and r["variant"] == "baseline_default"]
    assert len(m3_base) == 1
    r0 = m3_base[0]
    assert round(r0["final_dt_t_cm_A"], 2) == 43.04
    assert round(r0["final_dt_t_cm_B"], 2) == 61.35
    assert r0["status_A"] == 2
    assert r0["status_B"] == 2

    m3_rep = [r for r in rows if r["matcher"] == "M3_FINITE_PATCH" and r["variant"] == "repeat_identical_init"]
    assert len(m3_rep) == 1
    rr = m3_rep[0]
    assert rr["dt_norm_m"] == 0.0
    assert rr["final_pose_max_abs_diff"] == 0.0
    assert rr["first_diverged_iter"] == -1
