"""Unit tests for EXP-097 DegGuard Consistency & Update Safety (7 required synthetic tests)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard
from eval_degguard_consistency import compute_6dof_information_checked, solve_p2plane_degguard_mode


def _make_synthetic_item(normals_list: list[np.ndarray], centers_list: list[np.ndarray], pts_per_plane: int = 40, seed: int = 0) -> dict:
    """Build a synthetic window item with exact planar SfM points (offset slightly along normal)."""
    rng = np.random.default_rng(seed)
    c_arr, n_arr, g_arr, p_arr = [], [], [], []
    for ci, ni in zip(centers_list, normals_list):
        ci = np.asarray(ci, dtype=np.float64)
        ni = np.asarray(ni, dtype=np.float64)
        ni /= np.linalg.norm(ni)
        # Orthonormal tangent basis
        ref = np.array([1.0, 0.0, 0.0]) if abs(ni[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(ni, ref); u /= np.linalg.norm(u)
        v = np.cross(ni, u)
        pts = ci[None, :] + rng.uniform(-0.3, 0.3, (pts_per_plane, 1)) * u[None, :] + rng.uniform(-0.3, 0.3, (pts_per_plane, 1)) * v[None, :]
        # Place small offset along normal (0.04m)
        pts = pts + 0.04 * ni[None, :]
        c_arr.append(ci)
        n_arr.append(ni)
        if abs(ni[2]) >= 0.9:
            g_arr.append(0)
        elif abs(ni[0]) >= abs(ni[1]):
            g_arr.append(1)
        else:
            g_arr.append(2)
        p_arr.append(pts)
    P_l = np.vstack(p_arr)
    C_p = np.asarray(c_arr, dtype=np.float64)
    N_p = np.asarray(n_arr, dtype=np.float64)
    G_p = np.asarray(g_arr, dtype=np.int64)
    # Use identity X_true = I so camera == lidar
    sfm_n = np.repeat(N_p, pts_per_plane, axis=0)
    raw_g = P_l[np.repeat(G_p == 0, pts_per_plane)] if np.any(G_p == 0) else np.empty((0, 3))
    return {
        "anchor_frame": 0,
        "plane_c": C_p,
        "plane_n": N_p,
        "plane_grp": G_p,
        "tree": cKDTree(C_p),
        "sfm_c": P_l,
        "sfm_n": sfm_n,
        "sfm_has_n": np.ones(len(P_l), dtype=bool),
        "raw_g_xyz": raw_g if len(raw_g) >= 5 else None,
        "raw_g_tree2d": cKDTree(raw_g[:, :2]) if len(raw_g) >= 5 else None,
        "raw_obs_xyz": None,
        "raw_obs_tree2d": None,
    }


def test_1_ground_only_observability():
    it = _make_synthetic_item([[0, 0, 1]], [[5, 0, -1.5]])
    info = compute_6dof_information_checked(it["sfm_c"], it["plane_c"].repeat(40, axis=0), it["plane_n"].repeat(40, axis=0), np.eye(3), np.zeros(3), 0.10)
    assert info["eig_tt"][0] < 1e-10 and info["eig_tt"][1] < 1e-10
    assert info["eig_tt"][2] > 1.0
    assert abs(info["vec_tt"][2, 2]) > 0.999
    assert info["orth_err_tt"] < 1e-12


def test_2_ground_plus_one_wall_observability():
    it = _make_synthetic_item([[0, 0, 1], [1, 0, 0]], [[5, 0, -1.5], [10, 0, 0.5]])
    info = compute_6dof_information_checked(it["sfm_c"], it["plane_c"].repeat(40, axis=0), it["plane_n"].repeat(40, axis=0), np.eye(3), np.zeros(3), 0.10)
    assert info["eig_tt"][0] < 1e-10
    assert info["eig_tt"][1] > 1.0 and info["eig_tt"][2] > 1.0
    assert abs(info["vec_tt"][1, 0]) > 0.999  # Y unobservable


def test_3_ground_plus_two_orthogonal_walls():
    it = _make_synthetic_item([[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[5, 0, -1.5], [10, 0, 0.5], [5, 5, 0.5]])
    info = compute_6dof_information_checked(it["sfm_c"], it["plane_c"].repeat(40, axis=0), it["plane_n"].repeat(40, axis=0), np.eye(3), np.zeros(3), 0.10)
    assert np.all(info["eig_tt"] > 1.0)
    assert info["orth_err_tt"] < 1e-12 and info["orth_err_tm"] < 1e-12


def test_4_robust_scale_consistency():
    # Residual = 0.50m >> f_scale=0.10m; weight at 0.10 must be 1/(1+25)=1/26, NOT 1/(1+(0.5/0.75)^2)
    P_c = np.array([[5.0, 0.0, 0.5], [6.0, 0.0, 0.5], [7.0, 0.0, 0.5]])
    C_p = np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    N_p = np.array([[0.0, 0.0, 1.0]] * 3)
    info_f = compute_6dof_information_checked(P_c, C_p, N_p, np.eye(3), np.zeros(3), 0.10)
    info_c = compute_6dof_information_checked(P_c, C_p, N_p, np.eye(3), np.zeros(3), 0.75)
    expected_w = 3.0 / (1.0 + (0.5 / 0.10) ** 2)
    assert abs(info_f["H_tt"][2, 2] - expected_w) < 1e-12
    assert info_c["H_tt"][2, 2] > 10.0 * info_f["H_tt"][2, 2]


def test_5_weak_direction_projection_removes_unobservable_update():
    # Ground-only plane with huge shift in X/Y; weak directions must have ZERO update (<1e-12)
    it = _make_synthetic_item([[0, 0, 1]], [[5, 0, -1.5]], pts_per_plane=50)
    X_init = np.eye(4); X_init[:3, 3] = [0.25, -0.30, 0.08]
    X_out, dg, rows = solve_p2plane_degguard_mode(X_init, [it], mode="D1")
    dt = X_out[:3, 3] - X_init[:3, 3]
    assert abs(dt[0]) < 1e-12 and abs(dt[1]) < 1e-12
    assert rows[0]["obs_dim"] == 1
    assert dg["degenerate"] is True


def test_6_degenerate_fallback_d2_and_d3():
    # Ground-only -> Fine is ALWAYS degenerate (obs_dim=1 < 3)
    it = _make_synthetic_item([[0, 0, 1]], [[5, 0, -1.5]], pts_per_plane=50)
    X_init = np.eye(4); X_init[:3, 3] = [0.10, -0.10, 0.12]
    X_d1, _, rows_d1 = solve_p2plane_degguard_mode(X_init, [it], mode="D1")
    X_d2, dg_d2, rows_d2 = solve_p2plane_degguard_mode(X_init, [it], mode="D2")
    X_d3, dg_d3, rows_d3 = solve_p2plane_degguard_mode(X_init, [it], mode="D3")
    # D3 restores EXACT X_init on first Fine degenerate iter
    assert dg_d3["fallback_applied"] is True
    assert np.max(np.abs(X_d3 - X_init)) < 1e-15
    assert rows_d3[-1]["reason"] == "fallback_ground_pre"
    # D2 rejects every Fine degenerate update (so Fine_it3..5 do NOT move X)
    fine_d2 = [r for r in rows_d2 if r["iter"] >= 3]
    assert all((not r["accepted"]) and r["reason"] == "rejected_fine_degenerate" for r in fine_d2)
    assert dg_d2["degenerate"] is True


def test_7_d0_regression_matches_legacy_solver():
    it = _make_synthetic_item(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[5, 0, -1.5], [10, 0, 0.5], [5, 5, 0.5]],
        pts_per_plane=40,
        seed=7,
    )
    X_init = np.eye(4); X_init[:3, 3] = [0.15, -0.12, 0.18]
    X_leg, dg_leg = solve_p2plane_twostage_degguard(
        X_init, [it], eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
        legacy_c3_fine_match=True, legacy_coarse_c_scale=True,
    )
    X_d0, _, _ = solve_p2plane_degguard_mode(
        X_init, [it], mode="D0", eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )
    assert dg_leg["legacy_coarse_c_scale"] is True
    assert np.max(np.abs(X_d0 - X_leg)) < 1e-12


def test_8_default_solver_uses_d1_consistent_scale():
    # Residual = 0.50m puts default D1 (c_scale=f_scale=0.10) below eig_thresh while legacy D0 inflates above
    it = _make_synthetic_item(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[5, 0, -1.5], [10, 0, 0.5], [5, 5, 0.5]],
        pts_per_plane=40,
        seed=11,
    )
    X_init = np.eye(4); X_init[:3, 3] = [0.40, -0.10, 0.12]
    X_def, dg_def = solve_p2plane_twostage_degguard(
        X_init, [it], f_scale=0.10, eig_thresh=1.0, rot_eig_thresh=10.0,
        use_schur_deg=True, legacy_c3_fine_match=True,
    )
    X_d1, dg_d1, rows_d1 = solve_p2plane_degguard_mode(
        X_init, [it], mode="D1", f_scale=0.10, eig_thresh=1.0, rot_eig_thresh=10.0,
        use_schur_deg=True, legacy_c3_fine_match=True,
    )
    assert dg_def["legacy_coarse_c_scale"] is False
    assert all(abs(lg["c_scale"] - 0.10) < 1e-12 for lg in dg_def["iter_logs"])
    assert np.max(np.abs(X_def - X_d1)) < 1e-12
    assert [lg["obs_dim"] for lg in dg_def["iter_logs"]] == [r["obs_dim"] for r in rows_d1]
    assert dg_def["degenerate"] == dg_d1["degenerate"]
