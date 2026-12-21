"""Unit tests for SPADE-Calib Complementary Scene Selection (11 mandatory checks).

All tests are synthetic / offline and never read GT extrinsics.
"""
from __future__ import annotations

import ast
import inspect
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts" / "experiments")]

import spade_calib.selection.complementary_selection as cs
from eval_joint_3way_dt import bilinear_sample_dt
from eval_p1_ablation_all11 import extract_dt_frames_angular


def _make_sample_extrinsic() -> np.ndarray:
    """Typical KITTI-like camera-LiDAR transform (synthetic, non-GT)."""
    R = Rotation.from_euler("xyz", [90.0, -90.0, 0.5], degrees=True).as_matrix()
    X = np.eye(4, dtype=np.float64)
    X[:3, :3] = R
    X[:3, 3] = np.array([0.05, -0.08, -0.30], dtype=np.float64)
    return X


def _make_sample_K() -> np.ndarray:
    return np.array(
        [
            [718.856, 0.0, 607.1928],
            [0.0, 718.856, 185.2157],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_smooth_dt_map(H: int = 376, W: int = 1241) -> np.ndarray:
    """Smooth quadratic/sinusoidal DT-like field for finite-difference Jacobian checks."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dt = (
        2.5
        + 0.015 * (xx - 600.0) ** 2 / 100.0
        + 0.020 * (yy - 180.0) ** 2 / 50.0
        + 1.8 * np.sin(xx / 45.0) * np.cos(yy / 35.0)
    )
    return dt.astype(np.float64)


# ---------------------------------------------------------------------------
# 1. Analytic vs finite-difference Jacobian (Variant A & Variant B)
# ---------------------------------------------------------------------------

def test_01_dt_jacobian_variant_A_and_B_vs_fd() -> None:
    X0 = _make_sample_extrinsic()
    K = _make_sample_K()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dt_map = _make_smooth_dt_map()

    rng = np.random.default_rng(42)
    # Generate LiDAR points in front of camera inside image interior
    p_c = np.column_stack([
        rng.uniform(-4.0, 4.0, 40),
        rng.uniform(-1.5, 1.5, 40),
        rng.uniform(5.0, 22.0, 40),
    ])
    p_l = (p_c - X0[:3, 3]) @ X0[:3, :3]

    u0 = fx * p_c[:, 0] / p_c[:, 2] + cx
    v0 = fy * p_c[:, 1] / p_c[:, 2] + cy
    _, gu, gv = cs.bilinear_sample_and_grad(dt_map, u0, v0)
    grad_uv = np.column_stack([gu, gv])

    # Variant A: actual DT gradient Jacobian
    J_A = cs.dt_point_jacobian(p_l, X0, K, grad_uv)
    eps = 1e-6
    J_A_fd = np.zeros_like(J_A)
    for k in range(6):
        dp = np.zeros(6); dp[k] = eps
        dm = np.zeros(6); dm[k] = -eps
        Xp = cs.apply_decoupled_se3(X0, dp)
        Xm = cs.apply_decoupled_se3(X0, dm)
        pp = p_l @ Xp[:3, :3].T + Xp[:3, 3]
        pm = p_l @ Xm[:3, :3].T + Xm[:3, 3]
        fp, _, _ = cs.bilinear_sample_and_grad(
            dt_map, fx * pp[:, 0] / pp[:, 2] + cx, fy * pp[:, 1] / pp[:, 2] + cy
        )
        fm, _, _ = cs.bilinear_sample_and_grad(
            dt_map, fx * pm[:, 0] / pm[:, 2] + cx, fy * pm[:, 1] / pm[:, 2] + cy
        )
        J_A_fd[:, k] = (fp - fm) / (2.0 * eps)

    rel_err_A = np.linalg.norm(J_A - J_A_fd) / np.linalg.norm(J_A_fd)
    assert rel_err_A < 1e-4, f"Variant A Jacobian rel err too high: {rel_err_A}"

    # Variant B: point-to-line edge-normal Jacobian r_line = n_e^T (pi(p_c) - e0)
    angles = rng.uniform(0.0, 2.0 * np.pi, len(p_l))
    n_e = np.column_stack([np.cos(angles), np.sin(angles)])
    e0 = np.column_stack([u0 - 3.0 * n_e[:, 0], v0 - 3.0 * n_e[:, 1]])
    J_B = cs.dt_point_jacobian(p_l, X0, K, n_e)
    J_B_fd = np.zeros_like(J_B)
    for k in range(6):
        dp = np.zeros(6); dp[k] = eps
        dm = np.zeros(6); dm[k] = -eps
        Xp = cs.apply_decoupled_se3(X0, dp)
        Xm = cs.apply_decoupled_se3(X0, dm)
        pp = p_l @ Xp[:3, :3].T + Xp[:3, 3]
        pm = p_l @ Xm[:3, :3].T + Xm[:3, 3]
        uvp = np.column_stack([fx * pp[:, 0] / pp[:, 2] + cx, fy * pp[:, 1] / pp[:, 2] + cy])
        uvm = np.column_stack([fx * pm[:, 0] / pm[:, 2] + cx, fy * pm[:, 1] / pm[:, 2] + cy])
        rp = np.einsum("ij,ij->i", n_e, uvp - e0)
        rm = np.einsum("ij,ij->i", n_e, uvm - e0)
        J_B_fd[:, k] = (rp - rm) / (2.0 * eps)

    rel_err_B = np.linalg.norm(J_B - J_B_fd) / np.linalg.norm(J_B_fd)
    assert rel_err_B < 1e-4, f"Variant B Jacobian rel err too high: {rel_err_B}"

    # Verify bilinear_sample_and_grad matches legacy bilinear_sample_dt exactly
    val_new, _, _ = cs.bilinear_sample_and_grad(dt_map.astype(np.float32), u0, v0)
    val_old = bilinear_sample_dt(dt_map.astype(np.float32), u0, v0)
    assert np.allclose(val_new, val_old, atol=1e-6)


# Also verify OpenCV distanceTransformWithLabels matches nearest edge pixel on a real edge image!
def test_01b_nearest_edge_normal_matches_geometry() -> None:
    gray = np.zeros((120, 200), dtype=np.uint8)
    gray[:, 100:] = 255  # Vertical edge at x=100
    edges, dt_map, labels = cs.compute_edge_and_dt_map(gray, need_labels=True)
    assert labels is not None
    u = np.array([110.0, 90.0, 120.0, 80.0])
    v = np.array([60.0, 60.0, 30.0, 90.0])
    _, gu, gv = cs.bilinear_sample_and_grad(dt_map, u, v)
    grad_uv = np.column_stack([gu, gv])
    n_e = cs._compute_nearest_edge_normals(edges, labels, u, v, grad_uv)
    # To the right of vertical edge -> normal points +x; to the left -> -x
    assert np.allclose(n_e[:, 0], [1.0, -1.0, 1.0, -1.0], atol=1e-2)
    assert np.allclose(n_e[:, 1], 0.0, atol=1e-2)


# ---------------------------------------------------------------------------
# 2. SE(3) perturbation convention matches eval_c3_degguard_all11 & eval_p1
# ---------------------------------------------------------------------------

def test_02_se3_perturbation_and_surface_jacobian_convention() -> None:
    X0 = _make_sample_extrinsic()
    xi = np.array([0.004, -0.007, 0.002, 0.05, -0.03, 0.08], dtype=np.float64)
    X_new = cs.apply_decoupled_se3(X0, xi)
    R_ref = Rotation.from_rotvec(xi[:3]).as_matrix() @ X0[:3, :3]
    t_ref = X0[:3, 3] + xi[3:6]
    assert np.allclose(X_new[:3, :3], R_ref, atol=1e-12)
    assert np.allclose(X_new[:3, 3], t_ref, atol=1e-12)

    # Also verify Surface C3 Jacobian against finite differences
    rng = np.random.default_rng(7)
    P_c = rng.uniform([-5, -2, 4], [5, 2, 20], size=(30, 3))
    N_p = rng.normal(size=(30, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    C_p = (P_c - X0[:3, 3]) @ X0[:3, :3] + rng.normal(scale=0.02, size=(30, 3))

    R0, t0 = X0[:3, :3], X0[:3, 3]
    U_c = N_p @ R0.T
    J_R = -np.cross(P_c - t0, U_c)
    J_t = -U_c
    J_ana = np.hstack([J_R, J_t])

    eps = 1e-6
    J_fd = np.zeros_like(J_ana)
    for k in range(6):
        dp = np.zeros(6); dp[k] = eps
        dm = np.zeros(6); dm[k] = -eps
        Xp = cs.apply_decoupled_se3(X0, dp)
        Xm = cs.apply_decoupled_se3(X0, dm)
        rp = np.einsum("ij,ij->i", (P_c - Xp[:3, 3]) @ Xp[:3, :3] - C_p, N_p)
        rm = np.einsum("ij,ij->i", (P_c - Xm[:3, 3]) @ Xm[:3, :3] - C_p, N_p)
        J_fd[:, k] = (rp - rm) / (2.0 * eps)

    rel = np.linalg.norm(J_ana - J_fd) / np.linalg.norm(J_fd)
    assert rel < 1e-6, f"Surface Jacobian mismatch: {rel}"

    # Verify Surface H_S matches eval_c3_degguard_all11.compute_6dof_information exactly
    from eval_c3_degguard_all11 import compute_6dof_information
    ref = compute_6dof_information(P_c, C_p, N_p, R0, t0, 0.10)
    info = cs.compute_surface_info_from_correspondences(X0, P_c, C_p, N_p, f_scale=0.10)
    assert np.allclose(info["eig_tt_raw"], ref["eig_tt"], rtol=1e-10, atol=1e-10)
    assert np.allclose(info["eig_tm_raw"], ref["eig_tm"], rtol=1e-10, atol=1e-10)
    assert np.allclose(info["eig_rr_raw"], ref["eig_rr"], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Camera-LiDAR transform direction test
# ---------------------------------------------------------------------------

def test_03_camera_lidar_transform_direction() -> None:
    X = _make_sample_extrinsic()
    R, t = X[:3, :3], X[:3, 3]
    p_l = np.array([[10.0, -2.5, 0.7], [5.2, 3.1, -0.4]], dtype=np.float64)
    p_c = p_l @ R.T + t
    p_l_back = (p_c - t) @ R
    assert np.allclose(p_l_back, p_l, atol=1e-12)
    X_inv = np.linalg.inv(X)
    p_l_inv = p_l_inv_hom = (np.hstack([p_c, np.ones((2, 1))]) @ X_inv.T)[:, :3]
    assert np.allclose(p_l_inv, p_l, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Frame ID mapping test with simulated SfM drop gaps
# ---------------------------------------------------------------------------

def test_04_frame_id_mapping_with_sfm_gaps() -> None:
    # Simulate original KITTI frame IDs where frames 5..9 and 14..17 were dropped by SfM
    orig_ids = [0, 1, 2, 3, 4, 10, 11, 12, 13, 18, 19, 20]
    f_surface = {2, 3, 10, 11}
    # Build candidates keyed by original KITTI frame ID (NOT matched_idx!)
    cands = []
    rng = np.random.default_rng(123)
    for fid in orig_ids:
        A = rng.normal(size=(4, 6))
        cands.append({
            "frame_id": fid,
            "features": {"n_active_dt": float(50 + fid)},
            "H_i": A.T @ A,
        })
    res_unused = cs.select_sel_c3_comp_unused(cands, np.eye(6), f_surface, budget=4)
    assert set(res_unused.selected_frame_ids).isdisjoint(f_surface)
    assert set(res_unused.selected_frame_ids).issubset(set(orig_ids))
    # Dropped IDs (5..9, 14..17) must never appear
    for fid in res_unused.selected_frame_ids:
        assert fid in orig_ids
    # Ensure no confusion with matched_idx: 2, 3, 10, 11 excluded even though indices 2,3 are orig 2,3
    # and orig 10 is at matched_idx 5
    assert 10 not in res_unused.selected_frame_ids
    assert 5 not in res_unused.selected_frame_ids


# ---------------------------------------------------------------------------
# 5. Information matrix symmetry & PSD test
# ---------------------------------------------------------------------------

def test_05_information_symmetry_and_psd() -> None:
    X0 = _make_sample_extrinsic()
    K = _make_sample_K()
    rng = np.random.default_rng(11)
    P_c = rng.uniform([-5, -2, 4], [5, 2, 20], size=(80, 3))
    N_p = rng.normal(size=(80, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    C_p = (P_c - X0[:3, 3]) @ X0[:3, :3] + rng.normal(scale=0.05, size=(80, 3))

    sinfo = cs.compute_surface_info_from_correspondences(X0, P_c, C_p, N_p, f_scale=0.10)
    H_S = sinfo["H_S"]
    assert np.allclose(H_S, H_S.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(H_S)) >= -1e-9

    p_l = (P_c - X0[:3, 3]) @ X0[:3, :3]
    grad_uv = rng.normal(size=(80, 2))
    J = cs.dt_point_jacobian(p_l, X0, K, grad_uv)
    H_i = 0.5 * ((J.T @ J) + (J.T @ J).T) / 9.0
    assert np.allclose(H_i, H_i.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(H_i)) >= -1e-9

    H_sum = H_S + H_i
    H_tm, eigs, _, _, _, _ = cs.schur_translation_info(H_sum)
    assert np.allclose(H_tm, H_tm.T, atol=1e-12)
    assert np.min(eigs) >= -1e-9


# ---------------------------------------------------------------------------
# 6. Meter / centimeter unit conversion scaling test
# ---------------------------------------------------------------------------

def test_06_meter_centimeter_unit_scaling() -> None:
    X_m = _make_sample_extrinsic()
    rng = np.random.default_rng(19)
    P_c_m = rng.uniform([-4, -1.5, 5], [4, 1.5, 20], size=(60, 3))
    N_p = rng.normal(size=(60, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    C_p_m = (P_c_m - X_m[:3, 3]) @ X_m[:3, :3]

    info_m = cs.compute_surface_info_from_correspondences(X_m, P_c_m, C_p_m, N_p, f_scale=0.10)

    # Convert m -> cm (scale coordinates & f_scale by 100)
    scale = 100.0
    X_cm = X_m.copy(); X_cm[:3, 3] *= scale
    info_cm = cs.compute_surface_info_from_correspondences(
        X_cm, P_c_m * scale, C_p_m * scale, N_p, f_scale=0.10 * scale
    )

    assert np.allclose(info_cm["H_S"][:3, :3], info_m["H_S"][:3, :3], rtol=1e-10)
    assert np.allclose(info_cm["H_S"][:3, 3:], info_m["H_S"][:3, 3:] / scale, rtol=1e-10)
    assert np.allclose(info_cm["H_S"][3:, 3:], info_m["H_S"][3:, 3:] / (scale ** 2), rtol=1e-10)
    assert np.allclose(info_cm["eig_tm"], info_m["eig_tm"] / (scale ** 2), rtol=1e-10)
    assert np.isclose(info_cm["cond_tm"], info_m["cond_tm"], rtol=1e-9)


# ---------------------------------------------------------------------------
# 7. Singular configuration test (single ground plane)
# ---------------------------------------------------------------------------

def test_07_singular_ground_plane_handling() -> None:
    X0 = _make_sample_extrinsic()
    rng = np.random.default_rng(23)
    # All correspondences on horizontal ground plane n = (0, 0, 1)
    n_pts = 50
    C_p = np.column_stack([rng.uniform(4, 25, n_pts), rng.uniform(-8, 8, n_pts), np.full(n_pts, -1.7)])
    N_p = np.tile(np.array([0.0, 0.0, 1.0]), (n_pts, 1))
    P_c = C_p @ X0[:3, :3].T + X0[:3, 3]
    G_id = np.zeros(n_pts, dtype=np.int64)

    info = cs.compute_surface_info_from_correspondences(X0, P_c, C_p, N_p, G_id=G_id, f_scale=0.10)
    assert info["eig_tm"][0] < 1e-8
    assert info["fallback_mode"] == "ground_only"
    assert info["degenerate"] is True

    # E-opt selector must handle singular prior + singular candidates gracefully without NaN
    cands = []
    for fid in range(10):
        cands.append({
            "frame_id": fid,
            "features": {"n_active_dt": float(10 + fid)},
            "H_i": info["H_S"] * (0.01 * (fid + 1)),
        })
    res = cs.select_sel_c0_comp_eopt(cands, info["H_S"], budget=5)
    assert len(res.selected_frame_ids) == 5
    assert len(set(res.selected_frame_ids)) == 5
    assert all(math.isfinite(st["lam_min"]) and math.isfinite(st["logdet"]) for st in res.step_scores)
    assert res.step_scores[0]["warmup_dopt"] is True


# ---------------------------------------------------------------------------
# 8. Empty & insufficient candidate pool test
# ---------------------------------------------------------------------------

def test_08_empty_and_insufficient_pools() -> None:
    H_S = np.eye(6, dtype=np.float64) * 10.0

    # Empty pool
    for fn in (
        lambda: cs.select_g0_edge_count([], budget=24),
        lambda: cs.select_g1_geometry_diversity([], budget=24),
        lambda: cs.select_g2_dt_dopt([], budget=24),
        lambda: cs.select_g3_dt_eopt([], budget=24),
        lambda: cs.select_sel_c0_comp_eopt([], H_S, budget=24),
        lambda: cs.select_sel_c1_comp_dopt([], H_S, budget=24),
        lambda: cs.select_sel_c2_weak_direction([], H_S, budget=24),
        lambda: cs.select_sel_c3_comp_unused([], H_S, {1, 2}, budget=24),
        lambda: cs.select_sel_c4_comp_all([], H_S, budget=24),
        lambda: cs.select_sel_c5_comp_mixed([], H_S, {1, 2}, budget=24),
    ):
        r = fn()
        assert r.selected_frame_ids == []
        assert r.shortfall == 24

    # Insufficient pool (5 < 24)
    rng = np.random.default_rng(5)
    small = []
    for fid in (10, 20, 30, 40, 50):
        A = rng.normal(size=(3, 6))
        small.append({
            "frame_id": fid,
            "features": {k: float(fid / 10.0) for k in cs.GEOMETRY_FEATURE_NAMES},
            "H_i": A.T @ A,
        })
    r_c0 = cs.select_sel_c0_comp_eopt(small, H_S, budget=24)
    assert len(r_c0.selected_frame_ids) == 5
    assert len(set(r_c0.selected_frame_ids)) == 5
    assert r_c0.shortfall == 19

    # C5 mixed with no cross-set backfill (only 2 used, 3 unused for budget 24 -> 5 total)
    r_c5 = cs.select_sel_c5_comp_mixed(small, H_S, {10, 20}, budget=24)
    assert len(r_c5.selected_frame_ids) == 5
    assert len(set(r_c5.selected_frame_ids)) == 5
    assert "used_shortfall=10" in r_c5.fallback_note
    assert "unused_shortfall=9" in r_c5.fallback_note


# ---------------------------------------------------------------------------
# 9. Deterministic selection test
# ---------------------------------------------------------------------------

def test_09_deterministic_selection() -> None:
    rng = np.random.default_rng(99)
    H_S = np.diag([100.0, 120.0, 90.0, 5.0, 50.0, 80.0])
    cands = []
    for fid in range(40):
        A = rng.normal(size=(4, 6))
        feats = {k: float(rng.uniform(0.0, 10.0)) for k in cs.GEOMETRY_FEATURE_NAMES}
        cands.append({"frame_id": fid * 3, "features": feats, "H_i": A.T @ A})

    r1 = [
        cs.select_g0_edge_count(cands, 12),
        cs.select_g1_geometry_diversity(cands, 12),
        cs.select_g2_dt_dopt(cands, 12),
        cs.select_g3_dt_eopt(cands, 12),
        cs.select_sel_c0_comp_eopt(cands, H_S, 12),
        cs.select_sel_c1_comp_dopt(cands, H_S, 12),
        cs.select_sel_c2_weak_direction(cands, H_S, None, 12),
        cs.select_sel_c3_comp_unused(cands, H_S, {0, 3, 6, 9, 12}, 12),
        cs.select_sel_c4_comp_all(cands, H_S, 12),
        cs.select_sel_c5_comp_mixed(cands, H_S, set(range(0, 60, 3)), 12),
    ]
    # Shuffle input order to verify order-invariance & determinism
    cands_shuf = list(reversed(cands))
    r2 = [
        cs.select_g0_edge_count(cands_shuf, 12),
        cs.select_g1_geometry_diversity(cands_shuf, 12),
        cs.select_g2_dt_dopt(cands_shuf, 12),
        cs.select_g3_dt_eopt(cands_shuf, 12),
        cs.select_sel_c0_comp_eopt(cands_shuf, H_S, 12),
        cs.select_sel_c1_comp_dopt(cands_shuf, H_S, 12),
        cs.select_sel_c2_weak_direction(cands_shuf, H_S, None, 12),
        cs.select_sel_c3_comp_unused(cands_shuf, H_S, {0, 3, 6, 9, 12}, 12),
        cs.select_sel_c4_comp_all(cands_shuf, H_S, 12),
        cs.select_sel_c5_comp_mixed(cands_shuf, H_S, set(range(0, 60, 3)), 12),
    ]
    for a, b in zip(r1, r2):
        assert a.selected_frame_ids == b.selected_frame_ids, f"Non-deterministic: {a.method}"


# ---------------------------------------------------------------------------
# 10. GT-free selection test (static source & signature check)
# ---------------------------------------------------------------------------

def test_10_gt_free_selection_library() -> None:
    src_path = Path(cs.__file__)
    text = src_path.read_text()
    forbidden = ("xgt", "calib.txt", "evaluate_camera_lidar", "poses_gt", "gt_pose")
    tree = ast.parse(text)
    code_identifiers = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            code_identifiers.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            code_identifiers.add(node.attr.lower())
        elif isinstance(node, ast.arg):
            code_identifiers.add(node.arg.lower())
    for tok in forbidden:
        assert tok.lower() not in code_identifiers, f"Forbidden GT identifier found: {tok}"


# ---------------------------------------------------------------------------
# 11. Legacy D0_LEGACY frame-ID generation matches eval_p1_ablation_all11
# ---------------------------------------------------------------------------

def test_11_legacy_d0_frame_ids_match_eval_p1(tmp_path: Path) -> None:
    n_total = 100
    lid_dir = tmp_path / "velodyne"
    img_dir = tmp_path / "image_2"
    lid_dir.mkdir()
    img_dir.mkdir()

    # Create dummy images & LiDAR scans with clean depth jumps
    f_start = min(15, n_total // 10)
    f_end = max(f_start + 1, n_total - 15)
    expected_fids = sorted(set(np.linspace(f_start, f_end, min(24, f_end - f_start)).round().astype(int).tolist()))

    # Build a synthetic scan with 60 foreground depth-jump points within ROI
    pts = np.zeros((120, 4), dtype=np.float32)
    for i in range(60):
        ang = -0.3 + 0.01 * i
        r_near = 10.0
        r_far = 15.0
        pts[2 * i, :3] = [r_near * math.cos(ang), r_near * math.sin(ang), 0.2]
        pts[2 * i + 1, :3] = [r_far * math.cos(ang + 0.002), r_far * math.sin(ang + 0.002), 0.2]

    img = np.zeros((120, 320), dtype=np.uint8)
    img[:, 160:] = 255

    for f in expected_fids:
        cv2.imwrite(str(img_dir / f"{f:06d}.png"), img)
        pts.tofile(str(lid_dir / f"{f:06d}.bin"))

    legacy_frames, stats = extract_dt_frames_angular(
        n_total, lid_dir, img_dir, n_keyframes=24, max_pts_per_frame=600, max_adj_deg=1.5
    )
    legacy_fids = [df["frame"] for df in legacy_frames]
    assert legacy_fids == expected_fids
    assert stats["n_ang_kept"] > 0

    # Also verify our extract_lidar_depth_disc_points produces identical point count on first frame
    f0 = expected_fids[0]
    p_new, _ = cs.extract_lidar_depth_disc_points(lid_dir / f"{f0:06d}.bin", max_pts=600, max_adj_deg=1.5)
    assert np.allclose(p_new, legacy_frames[0]["pts"], atol=1e-12)
