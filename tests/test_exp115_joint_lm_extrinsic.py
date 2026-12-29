#!/usr/bin/env python3
"""Minimal unit tests (7 required checks) for SPADE-EXP-115 Pilot."""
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

import exp115_joint_lm_extrinsic as e115
from exp110_common import load_sequence_bundle
from exp114_common import INITS_CACHE_DIR, RUNS_CACHE_DIR, load_seq_base_meta
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from spade_calib.calibration.segment_geometry import read_sparse_tracks


def _make_synthetic_problem(seed: int = 115, *, behind_anchor: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    K = np.array([[718.856, 0.0, 607.1928], [0.0, 718.856, 185.2157], [0.0, 0.0, 1.0]], dtype=np.float64)
    X_true = np.eye(4, dtype=np.float64)
    X_true[:3, :3] = Rotation.from_euler("xyz", [0.1, -0.05, 0.08]).as_matrix()
    X_true[:3, 3] = np.array([0.05, -0.08, -0.25])

    M = 6
    if behind_anchor:
        # Landmark sits at negative Z in anchor frame; camera sits behind anchor (t_ia = +[6..10]) so p_ij.z > 0
        P_true = rng.uniform([-2.0, -1.0, -5.0], [2.0, 1.0, -2.5], size=(M, 3))
        cam_z_shifts = [10.0, 8.0, 6.0]
    else:
        P_true = rng.uniform([-2.5, -1.2, 6.0], [2.5, 1.2, 16.0], size=(M, 3))
        cam_z_shifts = [0.0, -1.0, -2.0]

    # Diverse plane normals covering X, Y, Z
    n_base = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.7, 0.7, 0.0],
        [0.0, 0.6, 0.8],
        [-0.8, 0.0, 0.6],
    ], dtype=np.float64)
    n_L = n_base / np.linalg.norm(n_base, axis=1, keepdims=True)
    # Plane points q_L lie on true planes through P_true transformed to LiDAR frame
    P_L_true = (P_true - X_true[:3, 3]) @ X_true[:3, :3]
    q_L = P_L_true.copy()

    # Build 3 observing cameras (note: when behind_anchor=True, none is the anchor frame itself!)
    obs_lm_idx, obs_fid, obs_uv, obs_R, obs_t = [], [], [], [], []
    for ci, dz in enumerate(cam_z_shifts):
        R_ia = Rotation.from_euler("xyz", [0.01 * ci, -0.015 * ci, 0.005 * ci]).as_matrix()
        t_ia = np.array([0.2 * ci, 0.05 * ci, dz], dtype=np.float64)
        for j in range(M):
            p_ij = R_ia @ P_true[j] + t_ia
            assert p_ij[2] > 0.5
            u = K[0, 0] * p_ij[0] / p_ij[2] + K[0, 2]
            v = K[1, 1] * p_ij[1] / p_ij[2] + K[1, 2]
            obs_lm_idx.append(j)
            obs_fid.append(ci + 1)
            obs_uv.append((u, v))
            obs_R.append(R_ia)
            obs_t.append(t_ia)

    # Perturb X and P slightly
    xi_p = np.array([0.005, -0.004, 0.003, 0.06, -0.05, 0.07])
    X_init = e115.apply_extrinsic_left_tangent(X_true, xi_p)
    P_init = P_true + rng.normal(0.0, 0.05, size=(M, 3))

    prob = {
        "M": M,
        "O": len(obs_lm_idx),
        "K": K,
        "pids": np.arange(100, 100 + M, dtype=np.int64),
        "win_idx": np.zeros(M, dtype=np.int32),
        "local_idx": np.arange(M, dtype=np.int32),
        "seg": np.zeros(M, dtype=np.int32),
        "anchor_frame": np.zeros(M, dtype=np.int32),
        "grp": np.array([1, 0, 2, 1, 0, 2], dtype=np.int32),
        "plane_idx": np.arange(M, dtype=np.int32),
        "plane_voxel_id": np.arange(M, dtype=np.int64),
        "obs_in_anchor": np.zeros(M, dtype=bool) if behind_anchor else np.ones(M, dtype=bool),
        "behind_anchor": np.full(M, behind_anchor, dtype=bool),
        "n_obs_per_lm": np.full(M, len(cam_z_shifts), dtype=np.int32),
        "P0": P_init.copy(),
        "q_L": q_L,
        "n_L": n_L,
        "sigma_plane": np.full(M, 0.05, dtype=np.float64),
        "plane_th": np.full(M, 0.01, dtype=np.float64),
        "w_plane": np.ones(M, dtype=np.float64),
        "obs_lm_idx": np.asarray(obs_lm_idx, dtype=np.int32),
        "obs_fid": np.asarray(obs_fid, dtype=np.int32),
        "obs_uv": np.asarray(obs_uv, dtype=np.float64),
        "obs_R": np.asarray(obs_R, dtype=np.float64),
        "obs_t": np.asarray(obs_t, dtype=np.float64),
        "stats": {},
    }
    return X_init, P_init, prob


def test_1_visual_jacobian_vs_central_fd() -> None:
    X, P, prob = _make_synthetic_problem()
    ev = e115.eval_residuals_and_cost(X, P, prob)
    # Compare analytic gradient g_P (visual-only by zeroing w_plane) vs central FD of cost_vis
    prob_v = dict(prob, w_plane=np.zeros(prob["M"], dtype=np.float64))
    ev_v = e115.eval_residuals_and_cost(X, P, prob_v)
    neq = e115.build_normal_equations(X, P, prob_v, ev_v)
    g_ana = neq["g_P"]
    eps = 1e-6
    g_fd = np.zeros_like(P)
    for j in range(prob["M"]):
        for k in range(3):
            Pp, Pm = P.copy(), P.copy()
            Pp[j, k] += eps
            Pm[j, k] -= eps
            cp = e115.eval_residuals_and_cost(X, Pp, prob_v)["cost_vis"]
            cm = e115.eval_residuals_and_cost(X, Pm, prob_v)["cost_vis"]
            g_fd[j, k] = (cp - cm) / (2.0 * eps)
    assert np.max(np.abs(g_ana - g_fd)) < 1e-6


def test_2_plane_jacobian_vs_central_fd() -> None:
    X, P, prob = _make_synthetic_problem()
    # Zero visual contribution via huge sigma_px? Easier: pass O=0 copy
    prob_p = dict(
        prob,
        O=0,
        obs_lm_idx=np.zeros(0, dtype=np.int32),
        obs_uv=np.zeros((0, 2), dtype=np.float64),
        obs_R=np.zeros((0, 3, 3), dtype=np.float64),
        obs_t=np.zeros((0, 3), dtype=np.float64),
    )
    ev = e115.eval_residuals_and_cost(X, P, prob_p)
    neq = e115.build_normal_equations(X, P, prob_p, ev)
    eps = 1e-6

    gX_fd = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dp = np.zeros(6); dp[i] = eps
        dm = np.zeros(6); dm[i] = -eps
        cp = e115.eval_residuals_and_cost(e115.apply_extrinsic_left_tangent(X, dp), P, prob_p)["cost_pln"]
        cm = e115.eval_residuals_and_cost(e115.apply_extrinsic_left_tangent(X, dm), P, prob_p)["cost_pln"]
        gX_fd[i] = (cp - cm) / (2.0 * eps)
    assert np.max(np.abs(neq["g_X"] - gX_fd)) < 1e-6

    gP_fd = np.zeros_like(P)
    for j in range(prob["M"]):
        for k in range(3):
            Pp, Pm = P.copy(), P.copy()
            Pp[j, k] += eps
            Pm[j, k] -= eps
            cp = e115.eval_residuals_and_cost(X, Pp, prob_p)["cost_pln"]
            cm = e115.eval_residuals_and_cost(X, Pm, prob_p)["cost_pln"]
            gP_fd[j, k] = (cp - cm) / (2.0 * eps)
    assert np.max(np.abs(neq["g_P"] - gP_fd)) < 1e-6


def test_3_schur_vs_dense_solve() -> None:
    X, P, prob = _make_synthetic_problem()
    ev = e115.eval_residuals_and_cost(X, P, prob)
    neq = e115.build_normal_equations(X, P, prob, ev)
    lam = 1e-3
    dX_s, dP_s, _ = e115.compute_schur_step(neq, lam)

    M = prob["M"]
    H = np.zeros((6 + 3 * M, 6 + 3 * M), dtype=np.float64)
    g = np.zeros(6 + 3 * M, dtype=np.float64)
    H[:6, :6] = neq["H_XX"]
    g[:6] = neq["g_X"]
    for j in range(M):
        s0, s1 = 6 + 3 * j, 6 + 3 * (j + 1)
        H[:6, s0:s1] = neq["H_XP"][j]
        H[s0:s1, :6] = neq["H_XP"][j].T
        H[s0:s1, s0:s1] = neq["H_PP"][j]
        g[s0:s1] = neq["g_P"][j]
    H += lam * np.eye(6 + 3 * M)
    step = -np.linalg.solve(H, g)
    assert np.max(np.abs(dX_s - step[:6])) < 1e-10
    assert np.max(np.abs(dP_s.reshape(-1) - step[6:])) < 1e-10


def test_4_segment_scale_round_trip() -> None:
    b = load_sequence_bundle("04")
    col_dir = e115.COLMAP_ROOT / "output_kitti04_ov5/sparse/0"
    imgs = read_colmap_images_with_2d(col_dir / "images.bin")
    pts_xyz = {int(t.point_id): np.asarray(t.xyz, dtype=np.float64) for t in read_sparse_tracks(col_dir / "points3D.bin")}
    it0 = b["items_all"][0]
    seg = int(it0["seg"])
    af = int(it0["anchor_frame"])
    s_k = float(b["s_ref"]) * float(b["alpha_k"][seg])
    R_a, t_a = imgs[af]["R_cw"], imgs[af]["t_cw"]
    fid_other = next(f for f in imgs if f != af)
    R_i, t_i = imgs[fid_other]["R_cw"], imgs[fid_other]["t_cw"]
    R_ia = R_i @ R_a.T
    t_ia = s_k * (t_i - R_ia @ t_a)
    for idx in range(20):
        pid = int(it0["sfm_pid"][idx])
        P_hat = pts_xyz[pid]
        P_a = s_k * (R_a @ P_hat + t_a)
        assert np.max(np.abs(P_a - it0["sfm_c"][idx])) < 1e-12
        P_ij_rel = R_ia @ P_a + t_ia
        P_ij_dir = s_k * (R_i @ P_hat + t_i)
        assert np.max(np.abs(P_ij_rel - P_ij_dir)) < 1e-12


def test_5_not_observed_and_behind_anchor_landmark() -> None:
    X, P, prob = _make_synthetic_problem(seed=116, behind_anchor=True)
    assert np.all(P[:, 2] < 0.0)
    assert not np.any(prob["obs_in_anchor"])
    ev0 = e115.eval_residuals_and_cost(X, P, prob)
    X_opt, P_opt, diag = e115.solve_joint_schur_lm(X, P, prob, max_iters=30)
    ev1 = e115.eval_residuals_and_cost(X_opt, P_opt, prob)
    assert diag["n_accepted"] > 0
    assert ev1["cost_total"] < ev0["cost_total"]
    assert ev1["all_pos_depth"]


def test_6_outer_iteration_pid_persistence() -> None:
    _, P, prob = _make_synthetic_problem(seed=117)
    pid_keep = int(prob["pids"][0])
    custom_xyz = P[0] + np.array([0.123, -0.456, 0.789])
    matches = [{
        "pid": pid_keep, "win_idx": 0, "local_idx": 0, "seg": 0, "anchor_frame": 0,
        "plane_idx": 0, "plane_voxel_id": 0, "grp": 1,
        "P0": P[0].copy(), "q_L": prob["q_L"][0], "n_L": prob["n_L"][0],
        "plane_th": 0.01, "sigma_plane": 0.05,
    }]
    imgs = {
        0: {"R_cw": np.eye(3), "t_cw": np.zeros(3)},
        1: {"R_cw": np.eye(3), "t_cw": np.array([0.1, 0.0, 0.0])},
        2: {"R_cw": np.eye(3), "t_cw": np.array([0.2, 0.0, 0.0])},
    }
    seg_obs = [{pid_keep: [(1, 600.0, 180.0), (2, 605.0, 180.0)]}]
    p_built = e115.build_joint_problem(
        matches, [{}], imgs, seg_obs, 1.0, np.array([1.0]), prob["K"],
        P_override={pid_keep: custom_xyz},
    )
    assert p_built["M"] == 1
    assert np.allclose(p_built["P0"][0], custom_xyz, atol=1e-12)
    assert p_built["stats"]["n_lm_from_override"] == 1


def test_7_a0_baseline_regression_seq04_and_06() -> None:
    import json
    for seq in ("04", "06"):
        meta = load_seq_base_meta(seq)
        ref = json.loads((RUNS_CACHE_DIR / f"seq_{seq}_114a_f384.json").read_text(encoding="utf-8"))
        a5 = ref["runs"]["A5_MULTI_HE_SURFACE_DT"]
        if a5.get("alias_of"):
            a5 = ref["runs"][a5["alias_of"]]
        X_ref = np.asarray(a5["I2"]["X_after_4x4"], dtype=np.float64)
        inits = json.loads((INITS_CACHE_DIR / f"seq_{seq}_inits.json").read_text(encoding="utf-8"))
        X_c3 = np.asarray(inits["conditions"]["A5_MULTI_HE_SURFACE_DT"]["X_init_4x4"], dtype=np.float64)
        dt_cache = e115.InMemoryBudgetDTCache(seq, "F384", workers=2, img_dir=meta["img_dir"])
        X_dt, _ = e115.solve_dt_refine_inmem(X_c3, dt_cache, meta["K"], meta["X_gt"])
        assert np.max(np.abs(X_dt - X_ref)) < 1e-10
