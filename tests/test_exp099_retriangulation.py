#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-099 geometry, coordinate transforms, and re-triangulation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp099_geometry import (
    compute_2d_hull_support,
    compute_kitti_gt_cam2_poses,
    intersect_ray_plane,
    read_colmap_cameras,
    triangulate_multiview_dlt_and_refine,
)
from run_balm2_p2plane_calib import KITTI


def _make_synthetic_cameras(
    centers: np.ndarray,
    look_at: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build world-to-camera (R_cw, t_cw) looking toward look_at with +Y down."""
    R_list, t_list = [], []
    up_hint = np.array([0.0, -1.0, 0.0])  # camera +Y points down
    for c in centers:
        z_ax = look_at - c
        z_ax = z_ax / np.linalg.norm(z_ax)
        x_ax = np.cross(z_ax, up_hint)
        if np.linalg.norm(x_ax) < 1e-6:
            x_ax = np.array([1.0, 0.0, 0.0])
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R_cw = np.vstack([x_ax, y_ax, z_ax])
        t_cw = -R_cw @ c
        R_list.append(R_cw)
        t_list.append(t_cw)
    return np.asarray(R_list), np.asarray(t_list)


def test_multiview_dlt_and_refine_general_and_forward():
    K = np.array([[707.0, 0.0, 602.0], [0.0, 707.0, 183.0], [0.0, 0.0, 1.0]])
    X_true = np.array([103.5, -2.1, 215.4])

    # 1. General baseline motion (large world coordinate offset like KITTI)
    centers_gen = np.array([
        [100.0, 0.0, 195.0],
        [102.0, 0.2, 196.0],
        [104.5, -0.1, 198.0],
        [106.0, 0.1, 200.0],
    ])
    R_cw, t_cw = _make_synthetic_cameras(centers_gen, X_true, K)
    p_c = np.einsum("nij,j->ni", R_cw, X_true) + t_cw
    uv = np.column_stack([
        K[0, 0] * p_c[:, 0] / p_c[:, 2] + K[0, 2],
        K[1, 1] * p_c[:, 1] / p_c[:, 2] + K[1, 2],
    ])
    res = triangulate_multiview_dlt_and_refine(K, R_cw, t_cw, uv)
    assert res["ok"], res["status"]
    assert np.linalg.norm(res["X_w"] - X_true) < 1e-9
    assert res["reproj_max_px"] < 1e-8

    # 2. Small-baseline forward motion (still valid parallax > 0.1 deg)
    X_fwd = np.array([1.2, -0.5, 25.0])
    centers_fwd = np.array([[0.0, 0.0, z] for z in np.linspace(0.0, 3.0, 6)])
    R_f, t_f = _make_synthetic_cameras(centers_fwd, np.array([1.0, 0.0, 40.0]), K)
    p_cf = np.einsum("nij,j->ni", R_f, X_fwd) + t_f
    uv_f = np.column_stack([
        K[0, 0] * p_cf[:, 0] / p_cf[:, 2] + K[0, 2],
        K[1, 1] * p_cf[:, 1] / p_cf[:, 2] + K[1, 2],
    ])
    res_f = triangulate_multiview_dlt_and_refine(K, R_f, t_f, uv_f)
    assert res_f["ok"], res_f["status"]
    assert np.linalg.norm(res_f["X_w"] - X_fwd) < 1e-9
    assert res_f["reproj_max_px"] < 1e-8

    # 3. Negative depth (point behind cameras, off-axis so geometry is well-conditioned) is rejected by cheirality
    X_behind = np.array([2.0, -0.5, -10.0])
    p_cb = np.einsum("nij,j->ni", R_f, X_behind) + t_f
    uv_b = np.column_stack([
        K[0, 0] * p_cb[:, 0] / p_cb[:, 2] + K[0, 2],
        K[1, 1] * p_cb[:, 1] / p_cb[:, 2] + K[1, 2],
    ])
    res_b = triangulate_multiview_dlt_and_refine(K, R_f, t_f, uv_b, check_cheirality=True)
    assert not res_b["ok"]
    assert res_b["status"] in ("NEGATIVE_DEPTH_DLT", "NEGATIVE_DEPTH_OPT")

    # 4. Duplicate camera centers -> ZERO_BASELINE
    R_dup = np.repeat(R_f[:1], 3, axis=0)
    t_dup = np.repeat(t_f[:1], 3, axis=0)
    uv_dup = np.repeat(uv_f[:1], 3, axis=0)
    res_dup = triangulate_multiview_dlt_and_refine(K, R_dup, t_dup, uv_dup)
    assert not res_dup["ok"]
    assert res_dup["status"] == "ZERO_BASELINE"


def test_kitti_cam0_to_cam2_and_anchor_consistency():
    gt_dir = KITTI / "data_odometry_poses/poses/04.txt"
    if not gt_dir.exists():
        pytest.skip("KITTI 04 GT not available")

    gt = compute_kitti_gt_cam2_poses("04", KITTI)
    T_W_C2 = gt["T_W_C2"]
    R_cw = gt["R_cw"]
    t_cw = gt["t_cw"]
    T_C2_L = gt["T_C2_L"]

    # Check inverse relationship T_cw @ T_wc == I
    for fid in (0, 50, 120, 200):
        T_cw = np.eye(4)
        T_cw[:3, :3] = R_cw[fid]
        T_cw[:3, 3] = t_cw[fid]
        assert np.allclose(T_cw @ T_W_C2[fid], np.eye(4), atol=1e-10)

    # Verify a synthetic 3D point in anchor LiDAR frame transforms identically
    anc = 100
    other = 110
    p_L_anc = np.array([15.0, -3.5, 0.8, 1.0])
    p_C2_anc = T_C2_L @ p_L_anc
    p_W = T_W_C2[anc] @ p_C2_anc
    p_C2_other_via_cw = R_cw[other] @ p_W[:3] + t_cw[other]
    T_other_anc = np.linalg.inv(T_W_C2[other]) @ T_W_C2[anc]
    p_C2_other_via_rel = (T_other_anc @ p_C2_anc)[:3]
    assert np.allclose(p_C2_other_via_cw, p_C2_other_via_rel, atol=1e-10)

    # Verify COLMAP cameras.bin is rectified PINHOLE on 04 and 06
    for seq in ("04", "06"):
        cams = read_colmap_cameras(Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0/cameras.bin"))
        assert len(cams) == 1
        cam = next(iter(cams.values()))
        assert cam["model_name"] == "PINHOLE"
        assert cam["width"] == 1226 and cam["height"] == 370


def test_ray_plane_intersection():
    n = np.array([0.0, 0.0, 1.0])
    c = np.array([0.0, 0.0, 20.0])
    C_i = np.array([1.0, -2.0, 2.0])
    P_target = np.array([5.0, 1.0, 20.0])
    d_i = P_target - C_i
    res = intersect_ray_plane(C_i, d_i, n, c)
    assert res["ok"]
    assert np.linalg.norm(res["P_plane"] - P_target) < 1e-12

    # Near-parallel ray
    res_par = intersect_ray_plane(C_i, np.array([1.0, 0.0, 1e-5]), n, c, parallel_thresh=1e-3)
    assert not res_par["ok"] and res_par["status"] == "NEAR_PARALLEL"

    # Negative depth (plane behind ray origin)
    res_neg = intersect_ray_plane(C_i, np.array([0.0, 0.0, -1.0]), n, c)
    assert not res_neg["ok"] and res_neg["status"] == "NEGATIVE_DEPTH"


def test_2d_hull_support():
    # Tilted plane with rotated normal
    R = Rotation.from_euler("xyz", [15.0, -25.0, 10.0], degrees=True).as_matrix()
    c_p = np.array([10.0, -4.0, 2.0])
    n_p = R[:, 2]
    # Square support [-1, 1] x [-2, 2] in plane local frame
    local = np.array([
        [-1.0, -2.0, 0.0],
        [1.0, -2.0, 0.0],
        [1.0, 2.0, 0.0],
        [-1.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    support = (R @ local.T).T + c_p

    q_local = np.array([
        [0.0, 0.0, 0.0],   # inside
        [2.5, 0.0, 0.0],   # outside by 1.5 m along u
        [-1.0, -3.2, 0.0], # outside by 1.2 m along v
    ])
    query = (R @ q_local.T).T + c_p
    out = compute_2d_hull_support(support, query, c_p, n_p)
    assert out["ok"]
    assert np.isclose(out["area_m2"], 8.0, atol=1e-9)
    assert list(out["inside_hull"]) == [True, False, False]
    assert np.isclose(out["dist_to_hull_2d"][0], 0.0, atol=1e-9)
    assert np.isclose(out["dist_to_hull_2d"][1], 1.5, atol=1e-9)
    assert np.isclose(out["dist_to_hull_2d"][2], 1.2, atol=1e-9)
