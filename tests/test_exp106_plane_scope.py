#!/usr/bin/env python3
"""Unit and regression tests for SPADE-EXP-106 (14 tests)."""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes
from exp104_window_and_pgo import se3_inv
from exp106_common import (
    CACHE_DIR,
    EXP105B_RESULTS,
    KITTI,
    OUT_DIR,
    classify_planes_in_frame,
    extract_planes_exp106,
    get_seq_w2_specs,
    query_segment_planes_for_window,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE


def _syn_plane(c: np.ndarray, n: np.ndarray, extent: float = 2.0) -> tuple[BALM2Planes, dict[str, np.ndarray]]:
    n_u = n / np.linalg.norm(n)
    pw = BALM2Planes(
        voxel_id=np.array([0], dtype=np.int64),
        centroids=c[None, :].astype(np.float64),
        normals=n_u[None, :].astype(np.float64),
        offsets=np.array([-float(np.dot(n_u, c))], dtype=np.float64),
        eigenvalues=np.array([[0.0004, 0.25, 0.35]], dtype=np.float64),
        thickness_m=np.array([0.02], dtype=np.float64),
        planarity=np.array([0.99], dtype=np.float64),
        n_points=np.array([250], dtype=np.int64),
        n_scans=np.array([10], dtype=np.int64),
    )
    sup = {
        "layer": np.array([0], dtype=np.int64),
        "first_scan_idx": np.array([0], dtype=np.int64),
        "last_scan_idx": np.array([9], dtype=np.int64),
        "extent_m": np.array([extent], dtype=np.float64),
        "patch_radius_m": np.array([0.5 * extent], dtype=np.float64),
    }
    return pw, sup


# 1. Identity pose transformation leaves planes invariant
def test_01_identity_pose_transform() -> None:
    pw, sup = _syn_plane(np.array([12.0, 3.0, -1.5]), np.array([0.0, 0.0, 1.0]))
    out, _ = query_segment_planes_for_window(pw, sup, np.eye(4))
    assert np.allclose(out["plane_c"][0], [12.0, 3.0, -1.5], atol=1e-12)
    assert np.allclose(out["plane_n"][0], [0.0, 0.0, 1.0], atol=1e-12)


# 2. Plane centroid coordinate transformation
def test_02_plane_centroid_transform() -> None:
    T_wa = np.eye(4)
    T_wa[:3, :3] = Rotation.from_euler("z", 0.6).as_matrix()
    T_wa[:3, 3] = np.array([10.0, -4.0, 2.0])
    c_w = np.array([15.0, 1.0, 0.3])  # c_a.z = -1.7 (valid ground height)
    pw, sup = _syn_plane(c_w, np.array([0.0, 0.0, 1.0]))
    out, _ = query_segment_planes_for_window(pw, sup, T_wa)
    T_aw = se3_inv(T_wa)
    c_exp = T_aw[:3, :3] @ c_w + T_aw[:3, 3]
    assert np.allclose(out["plane_c"][0], c_exp, atol=1e-10)


# 3. Plane normal coordinate transformation (unit norm + rotation)
def test_03_plane_normal_transform() -> None:
    T_wa = np.eye(4)
    T_wa[:3, :3] = Rotation.from_euler("zyx", [0.9, 0.15, -0.1]).as_matrix()
    T_wa[:3, 3] = np.array([2.0, 3.0, -1.0])
    n_w = np.array([0.8, 0.6, 0.0])
    pw, sup = _syn_plane(np.array([12.0, 8.0, 0.0]), n_w)
    out, _ = query_segment_planes_for_window(pw, sup, T_wa)
    n_got = out["plane_n"][0]
    assert np.isclose(np.linalg.norm(n_got), 1.0, atol=1e-10)
    assert np.isclose(abs(np.dot(n_got, T_wa[:3, :3].T @ n_w)), 1.0, atol=1e-10)


# 4. Point-to-plane residual coordinate-frame invariance
def test_04_p2plane_residual_invariance() -> None:
    T_wa = np.eye(4)
    T_wa[:3, :3] = Rotation.from_euler("xyz", [-0.15, 0.25, 1.1]).as_matrix()
    T_wa[:3, 3] = np.array([-30.0, 14.0, 3.5])
    c_w = np.array([-20.0, 18.0, 2.0])
    n_w = np.array([0.3, -0.9, 0.316227766])
    n_w /= np.linalg.norm(n_w)
    p_w = np.array([-19.2, 17.5, 2.4])
    pw, sup = _syn_plane(c_w, n_w)
    out, _ = query_segment_planes_for_window(pw, sup, T_wa)
    T_aw = se3_inv(T_wa)
    p_a = T_aw[:3, :3] @ p_w + T_aw[:3, 3]
    r_w = abs(float(np.dot(n_w, p_w - c_w)))
    r_a = abs(float(np.dot(out["plane_n"][0], p_a - out["plane_c"][0])))
    assert np.isclose(r_w, r_a, atol=1e-10)


# 5. Round-trip plane transformation (W -> A -> W)
def test_05_plane_roundtrip_transform() -> None:
    T_wa = np.eye(4)
    T_wa[:3, :3] = Rotation.from_euler("z", 0.85).as_matrix()
    T_wa[:3, 3] = np.array([45.0, -12.0, 1.8])
    c_w = np.array([50.0, -9.0, 0.1])  # c_a.z = -1.7 (valid ground height)
    n_w = np.array([0.0, 0.0, 1.0])
    pw, sup = _syn_plane(c_w, n_w)
    out, _ = query_segment_planes_for_window(pw, sup, T_wa)
    c_rt = T_wa[:3, :3] @ out["plane_c"][0] + T_wa[:3, 3]
    n_rt = T_wa[:3, :3] @ out["plane_n"][0]
    assert np.allclose(c_rt, c_w, atol=1e-10)
    assert np.isclose(abs(np.dot(n_rt, n_w)), 1.0, atol=1e-10)


# 6. Duplicate frame insertion rejected
def test_06_duplicate_frame_rejected() -> None:
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    poses = z["T_glim"][[0, 2, 2, 4]]
    ldir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    with pytest.raises(ValueError, match="Duplicate"):
        extract_planes_exp106([0, 2, 2, 4], poses, ldir)


# 7. Segment boundary non-violation across all 11 sequences
def test_07_segment_boundary_guard_all11() -> None:
    for seq in ALL_SEQS:
        z = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        bounds = z["boundaries"]
        _, by_seg = get_seq_w2_specs(bounds)
        for sk in range(len(bounds) - 1):
            a, b = int(bounds[sk]), int(bounds[sk + 1])
            for sp in by_seg[sk]:
                assert all(a <= f < b for f in sp.frame_ids)


# 8. Held-out scan exclusion from fitting
def test_08_heldout_scan_exclusion() -> None:
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    fids = list(range(0, 30, 2))
    poses = np.array([z["T_glim"][f] for f in fids], dtype=np.float64)
    ldir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    p_ho, _, m_ho = extract_planes_exp106(fids, poses, ldir, heldout_mod=5, heldout_rem=2)
    p_all, _, _ = extract_planes_exp106(fids, poses, ldir, heldout_mod=0, heldout_rem=0)
    assert m_ho["n_fit_scans"] == 12
    assert m_ho["n_heldout_scans"] == 3
    assert m_ho["heldout"]["n_heldout_pts"] > 0
    assert int(np.sum(p_ho.n_points)) < int(np.sum(p_all.n_points))


# 9. Synthetic single-window (Window == Segment) produces bit-identical results
def test_09_single_window_eq_segment() -> None:
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    fids = list(range(0, 24, 2))
    poses = np.array([z["T_glim"][f] for f in fids], dtype=np.float64)
    ldir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    pw_w, sup_w, _ = extract_planes_exp106(fids, poses, ldir, heldout_mod=5, heldout_rem=2)
    pw_s, sup_s, _ = extract_planes_exp106(fids, poses, ldir, heldout_mod=5, heldout_rem=2)
    T_anc = poses[len(poses) // 2]
    cw, _ = classify_planes_in_frame(pw_w, T_anc, max_dist_m=65.0, support_dict=sup_w)
    cs, _ = query_segment_planes_for_window(pw_s, sup_s, T_anc, max_anchor_dist_m=65.0, include_patch_radius=False)
    assert np.array_equal(cw["plane_c"], cs["plane_c"])
    assert np.array_equal(cw["plane_n"], cs["plane_n"])
    assert np.array_equal(cw["plane_grp"], cs["plane_grp"])


# 10. GT-free execution path verification
def test_10_gt_free_common_module() -> None:
    src = (ROOT / "scripts/experiments/exp106_common.py").read_text()
    tree = ast.parse(src)
    fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert not any("gt" in fn.lower() for fn in fn_names)
    assert "poses/" not in src


# 11. E0_GLIM_WIN regression vs EXP-105B M0_GLIM_FIXED
def test_11_e0_regression_vs_exp105b() -> None:
    sp = OUT_DIR / "exp106_summary.json"
    if not sp.is_file():
        pytest.skip("exp106_summary.json not generated yet")
    s = json.loads(sp.read_text())
    checks = [c for c in s["regression_vs_exp105b"]["checks"] if c["c106"] == "E0_GLIM_WIN"]
    assert len(checks) == 11
    assert all(c["d_c3_t_cm"] <= 0.02 and c["d_dt_t_cm"] <= 0.10 for c in checks)


# 12. E2_PGO_WIN regression vs EXP-105B M2_BALM_PGO
def test_12_e2_regression_vs_exp105b() -> None:
    sp = OUT_DIR / "exp106_summary.json"
    if not sp.is_file():
        pytest.skip("exp106_summary.json not generated yet")
    s = json.loads(sp.read_text())
    checks = [c for c in s["regression_vs_exp105b"]["checks"] if c["c106"] == "E2_PGO_WIN"]
    assert len(checks) == 11
    assert all(c["d_c3_t_cm"] <= 0.02 and c["d_dt_t_cm"] <= 0.10 for c in checks)


# 13. Voxel grid coordinate-frame shift sensitivity check (es0 = poses[0] vs midpoint)
def test_13_voxel_frame_shift_sensitivity() -> None:
    z = np.load(DEFAULT_ALL11_CACHE / "seq_04_base.npz")
    fids = list(range(0, 40, 2))
    poses = np.array([z["T_glim"][f] for f in fids], dtype=np.float64)
    ldir = KITTI / "data_odometry_velodyne/sequences/04/velodyne"
    # Reorder so poses[0] changes from frame 0 to frame 20 (same unique scans!)
    fids_rot = fids[10:] + fids[:10]
    poses_rot = np.vstack([poses[10:], poses[:10]])
    p1, _, m1 = extract_planes_exp106(fids, poses, ldir, heldout_mod=0, heldout_rem=0)
    p2, _, m2 = extract_planes_exp106(fids_rot, poses_rot, ldir, heldout_mod=0, heldout_rem=0)
    # Document non-zero shift sensitivity while thickness stays close (< 0.5 cm)
    th_diff_cm = abs(float(np.median(p1.thickness_m)) - float(np.median(p2.thickness_m))) * 100.0
    assert th_diff_cm < 0.5
    assert m1["n_planes"] > 0 and m2["n_planes"] > 0


# 14. SfM landmark & existing Window Anchor preservation check across E0..E3
def test_14_sfm_anchor_preserved_across_conditions() -> None:
    cp = OUT_DIR / "correspondence_analysis.csv"
    if not cp.is_file():
        pytest.skip("correspondence_analysis.csv not generated yet")
    with cp.open("r", encoding="utf-8", newline="") as f:
        rows = {(r["seq"], r["cond"]): r for r in csv.DictReader(f)}
    for seq in ALL_SEQS:
        raw_set = {rows[(seq, c)]["sfm_raw_pairs"] for c in ("E0_GLIM_WIN", "E1_GLIM_SEG", "E2_PGO_WIN", "E3_PGO_SEG")}
        kept_set = {rows[(seq, c)]["sfm_kept_pairs"] for c in ("E0_GLIM_WIN", "E1_GLIM_SEG", "E2_PGO_WIN", "E3_PGO_SEG")}
        assert len(raw_set) == 1 and len(kept_set) == 1
