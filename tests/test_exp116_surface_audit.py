#!/usr/bin/env python3
"""Minimal unit tests (7 required checks) for SPADE-EXP-116 Surface Fundamental Audit."""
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

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import exp116_surface_audit as e116
from exp110_common import load_sequence_bundle
from exp111_robust_solver import solve_p2plane_robust
from exp114_common import INITS_CACHE_DIR, load_seq_base_meta
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from spade_calib.calibration.segment_geometry import read_sparse_tracks


def _synth_data(seed: int = 116):
    rng = np.random.default_rng(seed)
    X = np.eye(4, dtype=np.float64)
    X[:3, :3] = Rotation.from_euler("xyz", [0.12, -0.07, 0.09]).as_matrix()
    X[:3, 3] = np.array([0.08, -0.11, -0.22])
    n = 12
    P_c = rng.uniform([-3.0, -1.5, 5.0], [3.0, 1.5, 20.0], size=(n, 3))
    N_p = rng.normal(size=(n, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    C_p = (P_c - X[:3, 3]) @ X[:3, :3] + rng.normal(0.0, 0.12, size=(n, 3))
    return P_c, C_p, N_p, X


def _apply_left(X: np.ndarray, xi: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix() @ X[:3, :3]
    out[:3, 3] = X[:3, 3] + xi[3:6]
    return out


def test_1_analytical_jacobian_vs_central_fd() -> None:
    P_c, C_p, N_p, X = _synth_data()
    gh = e116.compute_plane_residuals_and_jacobians(P_c, C_p, N_p, X)
    eps = 1e-6
    J_fd = np.zeros_like(gh["J6"])
    for k in range(6):
        dp = np.zeros(6); dp[k] = eps
        dm = np.zeros(6); dm[k] = -eps
        rp = e116.compute_plane_residuals_and_jacobians(P_c, C_p, N_p, _apply_left(X, dp))["r"]
        rm = e116.compute_plane_residuals_and_jacobians(P_c, C_p, N_p, _apply_left(X, dm))["r"]
        J_fd[:, k] = (rp - rm) / (2.0 * eps)
    assert np.max(np.abs(gh["J6"] - J_fd)) < 1e-6


def test_2_robust_cauchy_gradient_vs_central_fd() -> None:
    P_c, C_p, N_p, X = _synth_data(seed=117)
    gh = e116.compute_plane_residuals_and_jacobians(P_c, C_p, N_p, X)
    g_ana = gh["J6"].T @ gh["wr"]
    eps = 1e-6
    g_fd = np.zeros(6)
    for k in range(6):
        dp = np.zeros(6); dp[k] = eps
        dm = np.zeros(6); dm[k] = -eps
        cp = e116.compute_plane_residuals_and_jacobians(P_c, C_p, N_p, _apply_left(X, dp))["cost"]
        cm = e116.compute_plane_residuals_and_jacobians(P_c, C_p, N_p, _apply_left(X, dm))["cost"]
        g_fd[k] = (cp - cm) / (2.0 * eps)
    assert np.max(np.abs(g_ana - g_fd)) < 1e-6


def test_3_transform_round_trip() -> None:
    _, _, _, X = _synth_data()
    Xi = e116._se3_inv(X)
    assert np.max(np.abs(X @ Xi - np.eye(4))) < 1e-12
    assert np.max(np.abs(Xi @ X - np.eye(4))) < 1e-12


def test_4_rigid_transform_plane_residual_invariance() -> None:
    P_c, C_p, N_p, X = _synth_data(seed=118)
    Xi = e116._se3_inv(X)
    r_l0 = np.einsum("ij,ij->i", (P_c - X[:3, 3]) @ X[:3, :3] - C_p, N_p)
    # Random camera rigid motion T_ca
    T_ca = np.eye(4)
    T_ca[:3, :3] = Rotation.from_euler("xyz", [0.05, -0.04, 0.03]).as_matrix()
    T_ca[:3, 3] = np.array([1.2, -0.3, -4.5])
    T_li_la = Xi @ T_ca @ X
    P_i_C = (P_c @ T_ca[:3, :3].T) + T_ca[:3, 3]
    P_i_L = (P_i_C @ Xi[:3, :3].T) + Xi[:3, 3]
    q_i_L = (C_p @ T_li_la[:3, :3].T) + T_li_la[:3, 3]
    n_i_L = N_p @ T_li_la[:3, :3].T
    r_l1 = np.einsum("ij,ij->i", P_i_L - q_i_L, n_i_L)
    assert np.max(np.abs(r_l1 - r_l0)) < 1e-12


def test_5_no_double_segment_scaling() -> None:
    b = load_sequence_bundle("04")
    col_dir = e116.COLMAP_ROOT / "output_kitti04_ov5/sparse/0"
    imgs = read_colmap_images_with_2d(col_dir / "images.bin")
    pts_xyz = {int(t.point_id): np.asarray(t.xyz, dtype=np.float64) for t in read_sparse_tracks(col_dir / "points3D.bin")}
    it0 = b["items_all"][0]
    seg = int(it0["seg"]); af = int(it0["anchor_frame"])
    s_k = float(b["s_ref"]) * float(b["alpha_k"][seg])
    R_a, t_a = imgs[af]["R_cw"], imgs[af]["t_cw"]
    for idx in range(25):
        pid = int(it0["sfm_pid"][idx])
        P_a = s_k * (R_a @ pts_xyz[pid] + t_a)
        assert np.max(np.abs(P_a - it0["sfm_c"][idx])) < 1e-12


def test_6_baseline_t0_parity_seq04_and_06() -> None:
    for seq in ("04", "06"):
        b = load_sequence_bundle(seq)
        inits = json.loads((INITS_CACHE_DIR / f"seq_{seq}_inits.json").read_text(encoding="utf-8"))
        a5 = inits["conditions"]["A5_MULTI_HE_SURFACE_DT"]
        X_pre = np.asarray(a5["X_pre_4x4"], dtype=np.float64)
        X_c3 = np.asarray(a5["X_init_4x4"], dtype=np.float64)
        X_repro, _ = solve_p2plane_robust(
            X_pre.copy(), b["items_all"], b["cl_per_win"],
            robust_method="R0_BASELINE", matcher="M0_LEGACY",
        )
        assert np.max(np.abs(X_repro - X_c3)) < 1e-10


def test_7_oracle_gt_never_passed_to_t0_solver() -> None:
    import inspect
    src = inspect.getsource(e116.main)
    # Verify solve_p2plane_robust calls in main() never pass X_gt=...
    for line in src.splitlines():
        if "solve_p2plane_robust(" in line:
            assert "X_gt=" not in line
    # Also ensure default arg in solve_p2plane_robust is None
    assert inspect.signature(solve_p2plane_robust).parameters["X_gt"].default is None
