"""Unit tests for SPADE-EXP-101 Cluster-Aware Surface Observability Guard (12 required tests)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard
from exp101_cluster_guard import (
    build_window_plane_groups,
    evaluate_cluster_observability,
    solve_p2plane_cluster_degguard,
)


def _make_item(
    normals_list: list[list[float] | np.ndarray],
    centers_list: list[list[float] | np.ndarray],
    *,
    voxel_ids: list[int] | None = None,
    pts_per_plane: int = 30,
    normal_offset: float = 0.04,
    anchor_frame: int = 0,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    c_arr, n_arr, g_arr, p_arr = [], [], [], []
    for ci, ni in zip(centers_list, normals_list):
        ci = np.asarray(ci, dtype=np.float64)
        ni = np.asarray(ni, dtype=np.float64)
        ni = ni / np.linalg.norm(ni)
        ref = np.array([1.0, 0.0, 0.0]) if abs(ni[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(ni, ref)
        u /= np.linalg.norm(u)
        v = np.cross(ni, u)
        pts = (
            ci[None, :]
            + rng.uniform(-0.25, 0.25, (pts_per_plane, 1)) * u[None, :]
            + rng.uniform(-0.25, 0.25, (pts_per_plane, 1)) * v[None, :]
            + normal_offset * ni[None, :]
        )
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
    vids = np.arange(len(C_p), dtype=np.int64) if voxel_ids is None else np.asarray(voxel_ids, dtype=np.int64)
    sfm_n = np.repeat(N_p, pts_per_plane, axis=0)
    raw_g = P_l[np.repeat(G_p == 0, pts_per_plane)] if np.any(G_p == 0) else np.empty((0, 3))
    return {
        "anchor_frame": anchor_frame,
        "plane_c": C_p,
        "plane_n": N_p,
        "plane_grp": G_p,
        "plane_voxel_id": vids,
        "tree": cKDTree(C_p),
        "sfm_c": P_l,
        "sfm_n": sfm_n,
        "sfm_has_n": np.ones(len(P_l), dtype=bool),
        "raw_g_xyz": raw_g if len(raw_g) >= 5 else None,
        "raw_g_tree2d": cKDTree(raw_g[:, :2]) if len(raw_g) >= 5 else None,
        "raw_obs_xyz": None,
        "raw_obs_tree2d": None,
    }


def _flat_corrs_from_item(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P_c = item["sfm_c"]
    _, nn = item["tree"].query(P_c)
    C_p = item["plane_c"][nn]
    N_p = item["plane_n"][nn]
    return P_c, C_p, N_p, nn


def test_01_single_plane_10_corrs_rejected():
    """1. 10 correspondences on 1 single plane -> I_LOO = 0, rejected along normal."""
    it = _make_item([[0, 0, 1]], [[5, 0, -1.5]], pts_per_plane=10, normal_offset=0.0)
    P_c, C_p, N_p, _ = _flat_corrs_from_item(it)
    G = np.zeros(len(P_c), dtype=np.int64)
    info = evaluate_cluster_observability(P_c, C_p, N_p, G, np.eye(3), np.zeros(3), 0.10, mode="B2")
    assert info["eig_tt"][2] == 10.0 or abs(info["eig_tt"][2] - 10.0) < 1e-12
    assert info["I_loo_htt"][2] == 0.0
    assert info["obs_dim"] == 0
    assert np.isnan(info["subspace_min_loo"])


def test_02_single_plane_1000_duplicates_rejected():
    """2. 1,000 duplicated correspondences on 1 single plane -> I_LOO stays 0."""
    P_c = np.repeat(np.array([[5.0, 0.0, -1.5]]), 1000, axis=0)
    C_p = P_c.copy()
    N_p = np.repeat(np.array([[0.0, 0.0, 1.0]]), 1000, axis=0)
    G = np.zeros(1000, dtype=np.int64)
    info = evaluate_cluster_observability(P_c, C_p, N_p, G, np.eye(3), np.zeros(3), 0.10, mode="B2")
    assert abs(info["eig_tt"][2] - 1000.0) < 1e-9
    assert info["I_loo_htt"][2] == 0.0
    assert info["obs_dim"] == 0


def test_03_split_plane_3_voxels_b1_retains_b2_merges_and_rejects():
    """3. Single physical plane split across 3 voxels -> B1 retains normal, B2 merges into 1 cluster & rejects."""
    it = _make_item(
        [[1, 0, 0], [1, 0, 0], [1, 0, 0]],
        [[10.0, -1.5, 0.5], [10.0, 0.0, 0.5], [10.0, 1.5, 0.5]],
        voxel_ids=[101, 102, 103],
        pts_per_plane=20,
        normal_offset=0.0,
    )
    gp = build_window_plane_groups([it])
    assert gp["summary"]["n_b1_voxel_groups"] == 3
    assert gp["summary"]["n_b2_xwin_clusters"] == 1

    P_c, C_p, N_p, nn = _flat_corrs_from_item(it)
    G_b1 = gp["mode_groups"]["B1"][0][nn]
    G_b2 = gp["mode_groups"]["B2"][0][nn]

    info_b1 = evaluate_cluster_observability(P_c, C_p, N_p, G_b1, np.eye(3), np.zeros(3), 0.10, mode="B1")
    info_b2 = evaluate_cluster_observability(P_c, C_p, N_p, G_b2, np.eye(3), np.zeros(3), 0.10, mode="B2")

    assert info_b1["obs_dim"] == 1
    assert info_b1["I_loo_htt"][2] > 1.0  # 2 voxels remain -> >= 40.0
    assert info_b2["obs_dim"] == 0
    assert info_b2["I_loo_htt"][2] == 0.0


def test_04_two_independent_parallel_planes_b2_retains():
    """4. Two independent parallel planes (sufficient weight) -> B2 retains normal."""
    # Separated by 8.0m (> 5.0m centroid threshold and > 0.5m offset threshold)
    it = _make_item(
        [[1, 0, 0], [1, 0, 0]],
        [[10.0, 0.0, 0.5], [18.0, 0.0, 0.5]],
        voxel_ids=[1, 2],
        pts_per_plane=20,
        normal_offset=0.0,
    )
    gp = build_window_plane_groups([it])
    assert gp["summary"]["n_b2_xwin_clusters"] == 2
    P_c, C_p, N_p, nn = _flat_corrs_from_item(it)
    G_b2 = gp["mode_groups"]["B2"][0][nn]
    info = evaluate_cluster_observability(P_c, C_p, N_p, G_b2, np.eye(3), np.zeros(3), 0.10, mode="B2")
    assert info["obs_dim"] == 1
    assert abs(info["I_loo_htt"][2] - 20.0) < 1e-10
    assert abs(info["htt_dir_stats"][2]["N_eff"] - 2.0) < 1e-10


def test_05_multiple_independent_orthogonal_planes_full_3dof():
    """5. Multiple independent orthogonal planes -> obs_dim = 3 retained."""
    it = _make_item(
        [
            [0, 0, 1], [0, 0, 1],
            [1, 0, 0], [1, 0, 0],
            [0, 1, 0], [0, 1, 0],
        ],
        [
            [5.0, 0.0, -1.5], [15.0, 0.0, -1.5],
            [10.0, 0.0, 0.5], [20.0, 0.0, 0.5],
            [5.0, -6.0, 0.5], [5.0, 6.0, 0.5],
        ],
        pts_per_plane=15,
        normal_offset=0.0,
    )
    gp = build_window_plane_groups([it])
    assert gp["summary"]["n_b2_xwin_clusters"] == 6
    P_c, C_p, N_p, nn = _flat_corrs_from_item(it)
    G_b2 = gp["mode_groups"]["B2"][0][nn]
    info = evaluate_cluster_observability(P_c, C_p, N_p, G_b2, np.eye(3), np.zeros(3), 0.10, mode="B2")
    assert info["obs_dim"] == 3
    assert info["subspace_min_loo"] > 10.0


def test_06_single_biased_wallx_blocked_by_b2_while_b0_drifts():
    """6. Single structure (split across 3 voxels) with common offset bias -> B2 blocks axis while B0 drifts."""
    # Two independent Ground planes (Z observed), two independent Wall_Y planes (Y observed),
    # ONE Wall_X split across 3 voxels with +0.20m common offset bias along X!
    it = _make_item(
        [
            [0, 0, 1], [0, 0, 1],
            [0, 1, 0], [0, 1, 0],
            [1, 0, 0], [1, 0, 0], [1, 0, 0],
        ],
        [
            [5.0, 0.0, -1.5], [15.0, 0.0, -1.5],
            [5.0, -6.0, 0.5], [5.0, 6.0, 0.5],
            [12.0, -1.5, 0.5], [12.0, 0.0, 0.5], [12.0, 1.5, 0.5],
        ],
        voxel_ids=[1, 2, 3, 4, 5, 6, 7],
        pts_per_plane=25,
        normal_offset=0.0,
    )
    # Inject +0.20m bias ONLY into the 3 Wall_X voxels (last 75 points)
    it["sfm_c"][-75:, 0] += 0.20
    # Keep anchor ground support matching shifted ground? Ground has 0 bias.
    gp = build_window_plane_groups([it])
    assert gp["summary"]["by_semantic_group"]["Ground"]["n_b2_xwin"] == 2
    assert gp["summary"]["by_semantic_group"]["Wall_Y"]["n_b2_xwin"] == 2
    assert gp["summary"]["by_semantic_group"]["Wall_X"]["n_b2_xwin"] == 1

    X_init = np.eye(4, dtype=np.float64)
    X_b0, _, rows_b0, _ = solve_p2plane_cluster_degguard(X_init, [it], gp, mode="B0")
    X_b2, _, rows_b2, _ = solve_p2plane_cluster_degguard(X_init, [it], gp, mode="B2")

    # Coarse_it0: B0 accepts X update and drifts ~+20cm; B2 rejects X axis (obs_dim=2, dx=0)!
    assert rows_b0[0]["obs_dim"] == 3
    assert rows_b0[0]["acc_dtx_cm"] > 10.0
    assert rows_b2[0]["obs_dim"] == 2
    assert abs(rows_b2[0]["acc_dtx_cm"]) < 1e-10
    assert abs(X_b2[0, 3]) < 1e-10
    assert X_b0[0, 3] > 0.15


def test_07_removing_one_group_drops_rank_3_to_2():
    """7. Removing one group drops rank along 1 direction (obs_dim: 3 -> 2)."""
    # 2 Ground + 2 Wall_Y + ONLY 1 Wall_X
    it = _make_item(
        [
            [0, 0, 1], [0, 0, 1],
            [0, 1, 0], [0, 1, 0],
            [1, 0, 0],
        ],
        [
            [5.0, 0.0, -1.5], [15.0, 0.0, -1.5],
            [5.0, -6.0, 0.5], [5.0, 6.0, 0.5],
            [12.0, 0.0, 0.5],
        ],
        pts_per_plane=20,
        normal_offset=0.0,
    )
    gp = build_window_plane_groups([it])
    P_c, C_p, N_p, nn = _flat_corrs_from_item(it)
    G_b2 = gp["mode_groups"]["B2"][0][nn]
    info_b0 = evaluate_cluster_observability(P_c, C_p, N_p, G_b2, np.eye(3), np.zeros(3), 0.10, mode="B0")
    info_b2 = evaluate_cluster_observability(P_c, C_p, N_p, G_b2, np.eye(3), np.zeros(3), 0.10, mode="B2")
    assert info_b0["obs_dim"] == 3
    assert info_b2["obs_dim"] == 2
    # Retained subspace must be Y-Z plane (orthogonal to X=[1,0,0])
    assert np.all(np.abs(info_b2["V_obs"][0, :]) < 1e-12)


def test_08_all_translation_directions_removed_clean_0dof():
    """8. All translation directions removed (obs_dim = 0, clean handling, no NaN)."""
    # Single plane per axis -> removing each drops that axis -> obs_dim = 0
    it = _make_item(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[5.0, 0.0, -1.5], [12.0, 0.0, 0.5], [5.0, 6.0, 0.5]],
        pts_per_plane=25,
        normal_offset=0.05,
    )
    gp = build_window_plane_groups([it])
    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, 3] = [0.05, -0.04, 0.03]
    X_out, dg, rows, _ = solve_p2plane_cluster_degguard(X_init, [it], gp, mode="B2")
    assert np.all(np.isfinite(X_out))
    # Coarse iters must be 0dof_frozen (translation untouched)
    coarse_rows = [r for r in rows if r["iter"] < 3]
    assert all(r["obs_dim"] == 0 and r["opt_dof"] == 0 and r["reason"] == "0dof_frozen" for r in coarse_rows)
    assert dg["opt_success"] is True


def test_09_hessian_additivity_exact():
    """9. ||H - sum_c H_c||_F < 1e-12 for H_tt, H_RR, H_Rt (plus rel < 1e-14 on large lever arms)."""
    rng = np.random.default_rng(42)
    N = 300
    # Unit-scale lever arm: strict absolute < 1e-12
    P_c = rng.uniform([-1, -1, -1], [1, 1, 1], size=(N, 3))
    C_p = P_c + rng.normal(0.0, 0.08, size=(N, 3))
    N_p = rng.normal(size=(N, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    G = rng.integers(0, 7, size=N)
    R0 = np.eye(3)
    t0 = np.array([0.1, -0.2, 0.05])
    info = evaluate_cluster_observability(P_c, C_p, N_p, G, R0, t0, 0.10, mode="B2", compute_schur_loo=True)
    assert info["additivity_err_htt"] < 1e-12
    assert info["additivity_err_hrr"] < 1e-12
    assert info["additivity_err_hrt"] < 1e-12

    # Full outdoor lever arm (up to 25m): machine-precision relative error < 1e-14
    P_c_big = rng.uniform([-10, -10, -2], [25, 10, 5], size=(N, 3))
    C_p_big = P_c_big + rng.normal(0.0, 0.08, size=(N, 3))
    info_big = evaluate_cluster_observability(P_c_big, C_p_big, N_p, G, R0, t0, 0.10, mode="B2", compute_schur_loo=True)
    assert info_big["additivity_err_htt"] < 1e-12
    assert info_big["additivity_err_hrr"] / max(1.0, float(np.linalg.norm(info_big["H_RR"], ord="fro"))) < 1e-14
    assert info_big["additivity_err_hrt"] / max(1.0, float(np.linalg.norm(info_big["H_Rt"], ord="fro"))) < 1e-14


def test_10_vobs_orthonormality():
    """10. V_obs^T V_obs = I orthogonality (< 1e-12)."""
    rng = np.random.default_rng(99)
    N = 200
    P_c = rng.uniform([-5, -5, -2], [15, 5, 3], size=(N, 3))
    C_p = P_c + rng.normal(0.0, 0.03, size=(N, 3))
    # Mix of normals so eigh produces rotated eigenvectors
    base = np.array([[0.2, 0.3, 0.9], [0.85, -0.4, 0.1], [-0.3, 0.9, 0.2]])
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    idx = rng.integers(0, 3, size=N)
    N_p = base[idx]
    G = rng.integers(0, 5, size=N)
    info = evaluate_cluster_observability(P_c, C_p, N_p, G, np.eye(3), np.zeros(3), 0.10, mode="B2", use_schur_target=True)
    assert info["obs_dim"] > 0
    assert info["orth_err_vobs"] < 1e-12


def test_11_exact_schur_removal_vs_naive_subtraction():
    """11. Exact S_{-c} matches recomputed Schur on filtered data (< 1e-12) and differs from naive S - S_c."""
    rng = np.random.default_rng(123)
    N = 180
    P_c = rng.uniform([2, -6, -2], [20, 6, 4], size=(N, 3))
    C_p = P_c + rng.normal(0.0, 0.04, size=(N, 3))
    N_p = rng.normal(size=(N, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    G = rng.integers(0, 3, size=N)
    R0 = np.eye(3)
    t0 = np.array([0.05, -0.02, 0.10])
    rcond = 1e-9

    info = evaluate_cluster_observability(
        P_c, C_p, N_p, G, R0, t0, 0.10, mode="B2", rcond=rcond,
        use_schur_target=True, compute_schur_loo=True,
    )
    S_full = info["S"]
    max_naive_diff = 0.0
    for ci, gid in enumerate(info["unique_groups"]):
        keep = G != gid
        # Recompute Schur directly from filtered correspondences
        recomp = evaluate_cluster_observability(
            P_c[keep], C_p[keep], N_p[keep], G[keep], R0, t0, 0.10, mode="B0", rcond=rcond,
        )
        assert np.linalg.norm(info["S_minus_list"][ci] - recomp["S"], ord="fro") < 1e-12

        # Naive (WRONG) subtraction S_full - S_c
        H_RR_c = info["H_RR_groups"][ci]
        H_Rt_c = info["H_Rt_groups"][ci]
        S_c = info["H_tt_groups"][ci] - H_Rt_c.T @ np.linalg.pinv(H_RR_c, rcond=rcond) @ H_Rt_c
        S_naive = S_full - S_c
        max_naive_diff = max(max_naive_diff, float(np.linalg.norm(info["S_minus_list"][ci] - S_naive, ord="fro")))

    assert max_naive_diff > 1e-3, f"Expected exact S_{{-c}} to differ from naive S - S_c, got {max_naive_diff}"


def test_12_b0_regression_vs_unmodified_c3_solver():
    """12. B0 regression vs unmodified solve_p2plane_twostage_degguard (< 1e-10 m diff)."""
    it0 = _make_item(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[5.0, 0.0, -1.5], [12.0, 0.0, 0.5], [5.0, 6.0, 0.5]],
        pts_per_plane=35,
        normal_offset=0.04,
        anchor_frame=0,
        seed=7,
    )
    it1 = _make_item(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[8.0, 1.0, -1.5], [18.0, -1.0, 0.5], [9.0, -5.0, 0.5]],
        pts_per_plane=35,
        normal_offset=0.03,
        anchor_frame=1,
        seed=13,
    )
    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, 3] = [0.14, -0.11, 0.16]
    T_glim = np.stack([np.eye(4), np.eye(4)], axis=0)
    gp = build_window_plane_groups([it0, it1], T_glim=T_glim)

    X_ref, dg_ref = solve_p2plane_twostage_degguard(
        X_init, [it0, it1], eig_thresh=1.0, rot_eig_thresh=10.0,
        use_schur_deg=True, legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
    )
    X_b0, dg_b0, _, _ = solve_p2plane_cluster_degguard(
        X_init, [it0, it1], gp, mode="B0", eig_thresh=1.0, rot_eig_thresh=10.0,
        use_schur_deg=True, legacy_c3_fine_match=True,
    )
    assert np.max(np.abs(X_b0[:3, 3] - X_ref[:3, 3])) < 1e-10
    assert np.max(np.abs(X_b0[:3, :3] - X_ref[:3, :3])) < 1e-10
    assert dg_b0["degenerate"] == dg_ref["degenerate"]
    assert dg_b0["obs_dim"] == dg_ref["obs_dim"]
    assert dg_b0["status"] == dg_ref["status"]
