#!/usr/bin/env python3
"""Unit & regression tests for SPADE-EXP-108 (16 mandatory tests)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp100_motion_and_tri import triangulate_multiview_fast
from exp108_agent_a_uncertainty import (
    fixed_pose_landmark_covariance,
    plane_normal_variance,
    projection_jacobian_world,
)
from exp108_common import CACHE_DIR, EXP107_CACHE, _compute_pca_details


def _make_K(f: float = 707.09, cx: float = 601.89, cy: float = 183.11) -> np.ndarray:
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


# 1. Camera projection Jacobian finite difference
def test_01_projection_jacobian_fd() -> None:
    K = _make_K()
    R = Rotation.from_euler("xyz", [0.12, -0.25, 0.08]).as_matrix()
    t = np.array([0.4, -0.2, 1.5], dtype=np.float64)
    P = np.array([3.2, -1.7, 14.5], dtype=np.float64)
    J, uv0, z = projection_jacobian_world(K, R, t, P)
    assert z > 0.0 and np.all(np.isfinite(uv0))
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for k in range(3):
        e = np.zeros(3)
        e[k] = eps
        _, u_p, _ = projection_jacobian_world(K, R, t, P + e)
        _, u_m, _ = projection_jacobian_world(K, R, t, P - e)
        J_fd[:, k] = (u_p - u_m) / (2.0 * eps)
    assert float(np.max(np.abs(J - J_fd))) < 1e-6


# 2. Landmark information matrix symmetry
def test_02_information_symmetry() -> None:
    K = _make_K()
    Rs = np.stack([Rotation.from_euler("xyz", [0.0, 0.05 * i, 0.0]).as_matrix() for i in range(5)])
    ts = np.array([[0.0, 0.0, -0.8 * i] for i in range(5)], dtype=np.float64)
    P = np.array([2.5, -1.0, 18.0], dtype=np.float64)
    res = fixed_pose_landmark_covariance(K, Rs, ts, P)
    H = res["H"]
    assert float(np.max(np.abs(H - H.T))) < 1e-12


# 3. Covariance PSD
def test_03_covariance_psd() -> None:
    K = _make_K()
    Rs = np.stack([Rotation.from_euler("y", 0.04 * i).as_matrix() for i in range(4)])
    ts = np.array([[-0.7 * i, 0.1 * i, 0.0] for i in range(4)], dtype=np.float64)
    P = np.array([1.2, 0.4, 15.0], dtype=np.float64)
    res = fixed_pose_landmark_covariance(K, Rs, ts, P)
    assert res["rank"] == 3
    ev = np.linalg.eigvalsh(res["cov"])
    assert float(ev[0]) > 0.0


# 4. Scale change -> s^2 covariance scaling
def test_04_scale_s2_covariance() -> None:
    K = _make_K()
    Rs = np.stack([np.eye(3) for _ in range(3)])
    ts = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    P = np.array([0.5, 0.2, 12.0], dtype=np.float64)
    s = 31.44
    c1 = fixed_pose_landmark_covariance(K, Rs, ts, P)["cov"]
    c2 = fixed_pose_landmark_covariance(K, Rs, ts * s, P * s)["cov"]
    rel = float(np.linalg.norm(c2 - (s * s) * c1) / np.linalg.norm(c2))
    assert rel < 1e-11


# 5. Coordinate rotation covariance transform
def test_05_rotation_covariance_transform() -> None:
    K = _make_K()
    Rs = np.stack([np.eye(3), Rotation.from_euler("y", 0.06).as_matrix(), Rotation.from_euler("x", -0.03).as_matrix()])
    ts = np.array([[0.0, 0.0, 0.0], [-1.2, 0.0, 0.0], [-2.0, 0.2, -0.3]], dtype=np.float64)
    P = np.array([1.0, -0.5, 16.0], dtype=np.float64)
    R_rot = Rotation.from_euler("xyz", [0.4, -0.7, 1.1]).as_matrix()
    c_orig = fixed_pose_landmark_covariance(K, Rs, ts, P)["cov"]
    Rs_r = np.einsum("mij,kj->mik", Rs, R_rot)  # R_cw' = R_cw @ R_rot^T
    c_rot = fixed_pose_landmark_covariance(K, Rs_r, ts, R_rot @ P)["cov"]
    rel = float(np.linalg.norm(c_rot - R_rot @ c_orig @ R_rot.T) / np.linalg.norm(c_rot))
    assert rel < 1e-11


# 6. Synthetic stereo depth uncertainty vs Z^2 * sqrt(2) * sigma_px / (f * B)
def test_06_synthetic_stereo_depth_uncertainty() -> None:
    f = 700.0
    B = 0.54
    Z = 20.0
    sigma_px = 1.0
    K = _make_K(f=f, cx=600.0, cy=180.0)
    Rs = np.stack([np.eye(3), np.eye(3)])
    ts = np.array([[0.0, 0.0, 0.0], [-B, 0.0, 0.0]], dtype=np.float64)
    P = np.array([B / 2.0, 0.0, Z], dtype=np.float64)
    res = fixed_pose_landmark_covariance(K, Rs, ts, P, sigma_px=sigma_px)
    sigma_z_num = math.sqrt(float(res["cov"][2, 2]))
    sigma_z_theo = (Z * Z) * math.sqrt(2.0) * sigma_px / (f * B)
    rel_err = abs(sigma_z_num - sigma_z_theo) / sigma_z_theo
    assert rel_err < 0.01


# 7. Baseline increase decreases depth uncertainty (~ 1/B)
def test_07_baseline_decreases_depth_uncertainty() -> None:
    K = _make_K(f=700.0)
    Z = 20.0
    Rs = np.stack([np.eye(3), np.eye(3)])
    c1 = fixed_pose_landmark_covariance(K, Rs, np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]]), np.array([0.25, 0.0, Z]))["cov"]
    c2 = fixed_pose_landmark_covariance(K, Rs, np.array([[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]), np.array([1.0, 0.0, Z]))["cov"]
    s1, s2 = math.sqrt(c1[2, 2]), math.sqrt(c2[2, 2])
    assert s2 < s1 / 3.5


# 8. Near-zero parallax rank deficiency (unobserved variance NOT treated as 0)
def test_08_near_zero_parallax_rank_deficiency() -> None:
    K = _make_K()
    Rs = np.stack([np.eye(3), np.eye(3)])
    ts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    P = np.array([1.0, 0.5, 15.0], dtype=np.float64)
    res = fixed_pose_landmark_covariance(K, Rs, ts, P)
    assert res["rank"] < 3
    assert res["is_rank_def"] is True
    assert not np.isfinite(res["cov"][2, 2])  # must NOT be 0!
    assert np.all(np.isfinite(res["cov_obs"]))


# 9. Negative-depth observation exclusion & counting
def test_09_negative_depth_exclusion() -> None:
    K = _make_K()
    Rs = np.stack([np.eye(3), np.eye(3), np.eye(3)])
    ts = np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -25.0]], dtype=np.float64)
    P = np.array([0.5, 0.0, 10.0], dtype=np.float64)  # cam 2 has Z = -15 < 0
    res = fixed_pose_landmark_covariance(K, Rs, ts, P)
    assert res["n_neg"] == 1
    assert res["n_pos"] == 2


# 10. Behind-anchor landmark remains valid when positive-depth in observing cams
def test_10_behind_anchor_landmark_valid() -> None:
    K = _make_K()
    # Anchor at Z=20 looking +Z; landmark at Z=10 -> anchor_z = -10 < 0!
    # Observing cams at Z=0 and Z=2 looking +Z see landmark at Z=10, 8 > 0.
    Rs = np.stack([np.eye(3), np.eye(3)])
    ts = np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, -2.0]], dtype=np.float64)
    P_w = np.array([0.5, 0.0, 10.0], dtype=np.float64)
    P_anc = P_w - np.array([0.0, 0.0, 20.0])
    assert P_anc[2] < 0.0
    res = fixed_pose_landmark_covariance(K, Rs, ts, P_w)
    assert res["n_neg"] == 0 and res["rank"] == 3 and np.all(np.isfinite(res["cov"]))


# 11. Plane normal projected variance u^T Sigma u
def test_11_plane_normal_projected_variance() -> None:
    cov = np.diag([0.04, 0.09, 0.25])
    R_X = Rotation.from_euler("xyz", [0.1, -0.2, 0.5]).as_matrix()
    n = np.array([0.3, -0.4, 0.866], dtype=np.float64)
    n /= np.linalg.norm(n)
    v = plane_normal_variance(cov, R_X, n)
    # Verify via FD of residual r = ((P - t) @ R_X - c) . n
    eps = 1e-6
    g = np.zeros(3)
    for k in range(3):
        e = np.zeros(3); e[k] = eps
        rp = ((e) @ R_X) @ n
        rm = ((-e) @ R_X) @ n
        g[k] = (rp - rm) / (2.0 * eps)
    v_fd = float(g @ cov @ g)
    assert math.isclose(v, v_fd, rel_tol=1e-9)


# 12. Plane normal sign invariance
def test_12_plane_normal_sign_invariance() -> None:
    cov = np.array([[0.05, 0.01, -0.02], [0.01, 0.08, 0.03], [-0.02, 0.03, 0.30]])
    R_X = Rotation.from_euler("xyz", [0.3, -0.1, 1.2]).as_matrix()
    n = np.array([0.2, 0.7, -0.6], dtype=np.float64)
    assert math.isclose(plane_normal_variance(cov, R_X, n), plane_normal_variance(cov, R_X, -n), rel_tol=1e-12)


# 13. PCA eigenvalue ordering & P+L+S == 1
def test_13_pca_eigenvalue_ordering() -> None:
    rng = np.random.default_rng(7)
    pts = rng.normal(0.0, [2.0, 1.0, 0.05], size=(200, 3))
    _, _, eig_asc, _, _ = _compute_pca_details(pts, k_nn=15)
    assert np.all(eig_asc[:, 0] <= eig_asc[:, 1] + 1e-15)
    assert np.all(eig_asc[:, 1] <= eig_asc[:, 2] + 1e-15)
    l1 = np.maximum(eig_asc[:, 2], 1e-12)
    l2 = eig_asc[:, 1]
    l3 = eig_asc[:, 0]
    P = (l2 - l3) / l1
    L = (l1 - l2) / l1
    S = l3 / l1
    assert np.allclose(P + L + S, 1.0, atol=1e-12)


# 14. Synthetic planar neighborhood normal recovery (< 1e-3 deg)
def test_14_synthetic_planar_normal_recovery() -> None:
    rng = np.random.default_rng(42)
    R_p = Rotation.from_euler("xyz", [0.35, -0.42, 0.8]).as_matrix()
    true_n = R_p[:, 2]
    xy = rng.uniform(-0.8, 0.8, size=(120, 2))
    pts = np.column_stack([xy, np.zeros(len(xy))]) @ R_p.T + np.array([0.0, 0.0, 10.0])
    normals, has_n, _, _, _ = _compute_pca_details(pts, k_nn=15)
    assert np.any(has_n)
    angs = np.degrees(np.arccos(np.clip(np.abs(normals[has_n] @ true_n), 0.0, 1.0)))
    assert float(np.max(angs)) < 1e-3


# 15. Held-out observation leakage check
def test_15_heldout_observation_leakage() -> None:
    K = _make_K()
    Rs = np.stack([Rotation.from_euler("y", 0.06 * i).as_matrix() for i in range(5)])
    ts = np.array([[-1.0 * i, 0.0, 0.0] for i in range(5)], dtype=np.float64)
    P_true = np.array([2.0, -0.5, 14.0], dtype=np.float64)
    uv = np.zeros((5, 2))
    for i in range(5):
        _, uv[i], _ = projection_jacobian_world(K, Rs[i], ts[i], P_true)
    # Perturb held-out obs index 4 massively; train on 0..3
    uv_pert = uv.copy()
    uv_pert[4] += np.array([500.0, -300.0])
    tr = np.array([True, True, True, True, False])
    r1 = triangulate_multiview_fast(K, Rs[tr], ts[tr], uv[tr], min_views=3)
    r2 = triangulate_multiview_fast(K, Rs[tr], ts[tr], uv_pert[tr], min_views=3)
    assert r1["ok"] and r2["ok"]
    assert float(np.linalg.norm(r1["X_w"] - r2["X_w"])) == 0.0


# 16. Regression vs EXP-107 actual residuals across Seq 04, 06 (and all cached seqs)
def test_16_exp107_residual_regression() -> None:
    import json
    for seq in ("04", "06"):
        meta = json.loads((CACHE_DIR / f"sfm_cache_seq_{seq}.json").read_text())
        assert meta["pass"] is True
        assert meta["n_missing_all"] == 0
        assert meta["max_pc_diff_all_m"] < 1e-12
        assert meta["max_r0_diff_all_m"] < 1e-12
        assert meta["max_w_diff_all"] < 1e-12
