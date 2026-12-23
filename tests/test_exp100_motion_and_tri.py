#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-100 (Section 8: all 9 required checks + fast tri equivalence)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_normal_c2f_calib import attach_sfm_normals
from exp099_geometry import triangulate_multiview_dlt_and_refine
from exp100_motion_and_tri import (
    build_camera_trajectory_from_lidar_and_extrinsic,
    build_camera_trajectory_p0,
    build_camera_trajectory_p1,
    build_camera_trajectory_p2,
    relative_motion_from_sensor_to_world,
    relative_motion_from_world_to_sensor,
    se3_inverse,
    transform_lidar_motion_to_camera,
    triangulate_multiview_fast,
)


def _make_se3(rotvec_deg: list[float], t: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def test_1_identity_motion():
    X = _make_se3([5.0, -12.0, 88.0], [0.25, -0.15, 0.80])
    A_id = np.eye(4)
    B_id = transform_lidar_motion_to_camera(A_id, X)
    assert np.allclose(B_id, np.eye(4), atol=1e-12)


def test_2_pure_translation_tX_independence():
    R_X = Rotation.from_euler("xyz", [90.0, 0.0, 90.0], degrees=True).as_matrix()
    A_pure_t = _make_se3([0.0, 0.0, 0.0], [1.4, -0.2, 0.05])
    B1 = transform_lidar_motion_to_camera(A_pure_t, np.block([[R_X, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]]))
    B2 = transform_lidar_motion_to_camera(A_pure_t, np.block([[R_X, np.array([[10.0], [-5.0], [3.0]])], [np.zeros((1, 3)), 1.0]]))
    assert np.allclose(B1, B2, atol=1e-12)
    assert np.allclose(B1[:3, 3], R_X @ A_pure_t[:3, 3], atol=1e-12)


def test_3_known_synthetic_X_B_equals_XAXinv():
    X = _make_se3([-85.0, 3.0, 89.0], [0.31, -0.08, 0.72])
    A = _make_se3([1.2, -0.5, 14.0], [3.5, 0.4, -0.1])
    B = transform_lidar_motion_to_camera(A, X)
    assert np.allclose(B @ X, X @ A, atol=1e-11)
    R_B_exp = X[:3, :3] @ A[:3, :3] @ X[:3, :3].T
    t_B_exp = X[:3, :3] @ A[:3, 3] + (np.eye(3) - R_B_exp) @ X[:3, 3]
    assert np.allclose(B[:3, :3], R_B_exp, atol=1e-12)
    assert np.allclose(B[:3, 3], t_B_exp, atol=1e-12)


def test_4_pure_rotation_and_lever_arm_translation():
    X = _make_se3([0.0, 0.0, 90.0], [1.0, 0.0, 0.0])
    A = _make_se3([0.0, 0.0, 30.0], [0.0, 0.0, 0.0])  # pure rotation at LiDAR origin
    B = transform_lidar_motion_to_camera(A, X)
    # Camera is offset by t_X = [1, 0, 0], so pure LiDAR rotation induces (I - R_B) t_X != 0
    assert np.linalg.norm(B[:3, 3]) > 0.4
    theta = np.radians(30.0)
    assert np.linalg.norm(B[:3, 3]) <= 2.0 * np.sin(theta / 2.0) * np.linalg.norm(X[:3, 3]) + 1e-12


def test_5_camera_pose_convention_and_roundtrip():
    X = _make_se3([-88.0, 1.5, 89.0], [0.27, -0.06, 0.75])
    T_W_L = np.array([
        _make_se3([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        _make_se3([0.5, -0.3, 5.0], [2.0, 0.1, 0.02]),
        _make_se3([1.0, -0.2, 12.0], [4.5, 0.5, 0.05]),
    ])
    valid = np.array([True, True, True])
    R_cw, t_cw = build_camera_trajectory_from_lidar_and_extrinsic(T_W_L, X, valid)
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        T_cw_i = np.eye(4); T_cw_i[:3, :3] = R_cw[i]; T_cw_i[:3, 3] = t_cw[i]
        T_cw_j = np.eye(4); T_cw_j[:3, :3] = R_cw[j]; T_cw_j[:3, 3] = t_cw[j]
        B_ij = relative_motion_from_world_to_sensor(T_cw_i, T_cw_j)
        A_ij = relative_motion_from_sensor_to_world(T_W_L[i], T_W_L[j])
        assert np.allclose(B_ij, transform_lidar_motion_to_camera(A_ij, X), atol=1e-11)

    # Also test P1 & P2 consistency on pure translation
    T_W_L_pt = np.array([_make_se3([0, 0, 0], [k * 1.5, 0.0, 0.0]) for k in range(4)])
    R_p2, t_p2 = build_camera_trajectory_p2(T_W_L_pt, X[:3, :3], np.ones(4, dtype=bool))
    R_p3, t_p3 = build_camera_trajectory_from_lidar_and_extrinsic(T_W_L_pt, X, np.ones(4, dtype=bool))
    for k in range(1, 4):
        T2 = np.eye(4); T2[:3, :3] = R_p2[k]; T2[:3, 3] = t_p2[k]
        T3 = np.eye(4); T3[:3, :3] = R_p3[k]; T3[:3, 3] = t_p3[k]
        B2 = relative_motion_from_world_to_sensor(np.eye(4), T2)
        T3_0 = np.eye(4); T3_0[:3, :3] = R_p3[0]; T3_0[:3, 3] = t_p3[0]
        B3 = relative_motion_from_world_to_sensor(T3_0, T3)
        assert np.allclose(B2, B3, atol=1e-11)


def test_6_no_double_scaling_on_p1_to_p4():
    # P0 scales raw SfM translations by s_ref*alpha_k; P1 uses LiDAR distance directly so is invariant to raw SfM scale
    T_W_L = np.array([_make_se3([0, 0, 0], [k * 2.0, 0.0, 0.0]) for k in range(4)])
    R_raw = np.repeat(np.eye(3)[None, :, :], 4, axis=0)
    t_raw_1 = np.array([[0, 0, -k * 0.1] for k in range(4)], dtype=np.float64)
    t_raw_2 = t_raw_1 * 37.5  # arbitrary SfM scale
    valid = np.ones(4, dtype=bool)
    _, t1, _ = build_camera_trajectory_p1(R_raw, t_raw_1, T_W_L, valid)
    _, t2, _ = build_camera_trajectory_p1(R_raw, t_raw_2, T_W_L, valid)
    assert np.allclose(t1, t2, atol=1e-12)
    assert np.isclose(np.linalg.norm(t1[3] - t1[0]), 6.0, atol=1e-12)


def test_7_and_8_synthetic_triangulation_and_fast_equivalence():
    K = np.array([[707.0, 0.0, 602.0], [0.0, 707.0, 183.0], [0.0, 0.0, 1.0]])
    X_true = np.array([4.5, -1.2, 24.0])
    centers = np.array([[0.0, 0.0, z] for z in np.linspace(0.0, 4.0, 6)])
    R_cw = np.repeat(np.eye(3)[None, :, :], 6, axis=0)
    t_cw = -centers
    p_c = np.einsum("nij,j->ni", R_cw, X_true) + t_cw
    uv = np.column_stack([K[0, 0] * p_c[:, 0] / p_c[:, 2] + K[0, 2], K[1, 1] * p_c[:, 1] / p_c[:, 2] + K[1, 2]])
    # Add tiny pixel noise to test nonlinear refinement equivalence
    rng = np.random.default_rng(42)
    uv_noisy = uv + rng.normal(0.0, 0.25, size=uv.shape)

    r_ref = triangulate_multiview_dlt_and_refine(K, R_cw, t_cw, uv_noisy)
    r_fast = triangulate_multiview_fast(K, R_cw, t_cw, uv_noisy)
    assert r_ref["ok"] and r_fast["ok"]
    assert np.linalg.norm(r_ref["X_w"] - r_fast["X_w"]) < 1e-6

    # Exact pose re-triangulation on noiseless synthetic track recovers X_true to < 1e-9 m
    r_exact = triangulate_multiview_fast(K, R_cw, t_cw, uv)
    assert r_exact["ok"] and np.linalg.norm(r_exact["X_w"] - X_true) < 1e-9

    # P0 vs P0R scale invariance: scaling t_cw by S scales reconstructed X_w by S
    R_p0, t_p0 = build_camera_trajectory_p0(R_cw, t_cw, scale=31.44)
    r_scaled = triangulate_multiview_fast(K, R_p0, t_p0, uv)
    assert r_scaled["ok"] and np.linalg.norm(r_scaled["X_w"] - 31.44 * X_true) < 1e-7


def test_9_pca_planar_and_nonplanar_synthetic():
    rng = np.random.default_rng(7)
    # 1. Planar grid on Z = 15 m (normal [0, 0, -1] pointing toward camera origin)
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, 10), np.linspace(-0.8, 0.8, 8))
    planar_pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 15.0)])
    # 2. Isotropic 3D non-planar cloud around [5, 0, 15]
    blob_pts = np.array([5.0, 0.0, 15.0]) + rng.uniform(-0.8, 0.8, size=(30, 3))
    pts = np.vstack([planar_pts, blob_pts])

    items = [{"sfm_c": pts}]
    attach_sfm_normals(items, k_nn=15, max_rad=1.2, max_planarity=0.10)
    has_n = items[0]["sfm_has_n"]
    normals = items[0]["sfm_n"]

    n_planar = len(planar_pts)
    # Interior planar points must be planar with normal ~ [0, 0, -1]
    assert np.sum(has_n[:n_planar]) >= 60
    dots = np.abs(normals[:n_planar][has_n[:n_planar]] @ np.array([0.0, 0.0, -1.0]))
    assert np.all(dots > 0.999)
    # Isotropic 3D blob must mostly be non-planar
    assert np.mean(has_n[n_planar:]) < 0.25
