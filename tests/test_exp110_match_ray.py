#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-110 Agent D: observation ray cache & M4_OBS_RAY matcher."""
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
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
_EXP_DIR = str(ROOT / "scripts/experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from exp110_common import CACHE_DIR, EXP108_CACHE, RAY_COS_THRESH, prepare_window_candidates
from exp110_match_ray import compute_obs_ray_filter, match_window_m4_obs_ray
from exp110_observation_cache import (
    attach_observation_rays,
    build_observation_rays_from_arrays,
    compute_camera_centers_world,
)


def _make_pose_cw(euler_deg: tuple[float, float, float], cam_center_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (R_cw, t_cw) from camera world center such that X_c = R_cw @ (X_w - C_w)."""
    R_cw = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    t_cw = -R_cw @ np.asarray(cam_center_w, dtype=np.float64)
    return R_cw, t_cw


def _make_se3(euler_deg: tuple[float, float, float], t: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _make_synthetic_item(
    sfm_c: np.ndarray,
    sfm_n: np.ndarray,
    sfm_has_n: np.ndarray,
    plane_c: np.ndarray,
    plane_n: np.ndarray,
    plane_grp: np.ndarray,
    obs_ray_list: list[np.ndarray],
    *,
    plane_orient_reliable: np.ndarray | None = None,
    plane_n_phys: np.ndarray | None = None,
) -> dict:
    ptr = np.zeros(len(obs_ray_list) + 1, dtype=np.int64)
    counts = np.array([len(r) for r in obs_ray_list], dtype=np.int32)
    ptr[1:] = np.cumsum(counts)
    rays = np.vstack(obs_ray_list) if int(ptr[-1]) > 0 else np.empty((0, 3), dtype=np.float64)
    fids = np.arange(int(ptr[-1]), dtype=np.int32)
    item = {
        "seg": 0,
        "win_idx": 0,
        "anchor_frame": 0,
        "frame_ids": [0, 1, 2],
        "sfm_c": np.asarray(sfm_c, dtype=np.float64),
        "sfm_n": np.asarray(sfm_n, dtype=np.float64),
        "sfm_has_n": np.asarray(sfm_has_n, dtype=bool),
        "sfm_pid": np.arange(100, 100 + len(sfm_c), dtype=np.int64),
        "plane_c": np.asarray(plane_c, dtype=np.float64),
        "plane_n": np.asarray(plane_n, dtype=np.float64),
        "plane_grp": np.asarray(plane_grp, dtype=np.int64),
        "tree": cKDTree(np.asarray(plane_c, dtype=np.float64)),
        "sfm_obs_ray_ptr": ptr,
        "sfm_obs_ray_c": rays.astype(np.float64),
        "sfm_obs_ray_n": counts,
        "sfm_obs_ray_fid": fids,
    }
    if plane_orient_reliable is not None:
        item["plane_orient_reliable"] = np.asarray(plane_orient_reliable, dtype=bool)
    if plane_n_phys is not None:
        item["plane_n_phys"] = np.asarray(plane_n_phys, dtype=np.float64)
    return item


def _make_stub_cand(
    *,
    R_cl: np.ndarray,
    nn: np.ndarray,
    c_valid: np.ndarray,
    rdot: np.ndarray | None = None,
    dists: np.ndarray | None = None,
    pl: np.ndarray | None = None,
) -> dict:
    n_pts, k_eff = c_valid.shape
    return {
        "empty": False,
        "n_pts": n_pts,
        "n_planes": int(np.max(nn) + 1) if nn.size else 0,
        "k_eff": k_eff,
        "R_cl": np.asarray(R_cl, dtype=np.float64),
        "R_lc": np.asarray(R_cl, dtype=np.float64).T,
        "t_lc": np.zeros(3, dtype=np.float64),
        "pl": np.zeros((n_pts, 3), dtype=np.float64) if pl is None else np.asarray(pl, dtype=np.float64),
        "nn": np.asarray(nn, dtype=np.int64),
        "nn_safe": np.where(c_valid, np.asarray(nn, dtype=np.int64), 0),
        "dists": np.ones((n_pts, k_eff), dtype=np.float64) if dists is None else np.asarray(dists, dtype=np.float64),
        "perp_all": np.zeros((n_pts, k_eff), dtype=np.float64),
        "ndot": np.ones((n_pts, k_eff), dtype=np.float64),
        "rdot": np.full((n_pts, k_eff), -1.0, dtype=np.float64) if rdot is None else np.asarray(rdot, dtype=np.float64),
        "valid_cand": c_valid.copy(),
        "ang_ok": c_valid.copy(),
        "perp_ok": c_valid.copy(),
        "c_valid": c_valid.copy(),
    }


def test_01_cw_wc_rotation_and_translation_convention():
    """1. Verify cw / wc convention and LiDAR-camera direction equivalence."""
    C_w_true = np.array([3.4, -2.1, 7.8], dtype=np.float64)
    R_cw, t_cw = _make_pose_cw((17.0, -32.0, 41.0), C_w_true)
    X_w = np.array([5.2, 1.3, 14.6], dtype=np.float64)

    X_c = R_cw @ X_w + t_cw
    R_wc = R_cw.T
    t_wc = -R_cw.T @ t_cw
    X_w_back = R_wc @ X_c + t_wc
    np.testing.assert_allclose(X_w_back, X_w, atol=1e-13)

    X_cl = _make_se3((12.0, -8.0, 65.0), (1.5, -0.4, 2.3))
    T_lc = np.linalg.inv(X_cl)
    v_c = _unit(np.array([0.3, -0.5, 0.8]))
    # Row-vector v_c @ R_cl must equal column-vector R_lc @ v_c since R_lc = R_cl.T
    np.testing.assert_allclose(v_c @ X_cl[:3, :3], T_lc[:3, :3] @ v_c, atol=1e-14)


def test_02_camera_center_recovery():
    """2. Verify C_w = -R_cw.T @ t_cw recovers exact camera centers."""
    centers_true = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.5, -1.2, 10.3],
            [-7.1, 3.8, -2.6],
        ],
        dtype=np.float64,
    )
    eulers = [(0.0, 0.0, 0.0), (25.0, -14.0, 110.0), (-35.0, 42.0, -77.0)]
    R_list, t_list = zip(*[_make_pose_cw(e, c) for e, c in zip(eulers, centers_true)])
    R_cw = np.stack(R_list, axis=0)
    t_cw = np.stack(t_list, axis=0)

    centers_rec = compute_camera_centers_world(R_cw, t_cw)
    np.testing.assert_allclose(centers_rec, centers_true, atol=1e-13)
    # Camera center projects to origin in its own camera frame
    proj = np.einsum("mij,mj->mi", R_cw, centers_rec) + t_cw
    np.testing.assert_allclose(proj, np.zeros_like(proj), atol=1e-13)


def test_03_ray_transform_anchor_and_lidar():
    """3. Verify unit ray transforms cleanly to anchor camera and LiDAR frames."""
    C0 = np.array([1.0, 0.5, -2.0])
    C1 = np.array([3.5, -1.0, 0.0])
    R0, t0 = _make_pose_cw((10.0, -20.0, 15.0), C0)
    R1, t1 = _make_pose_cw((-8.0, 12.0, -5.0), C1)
    X_w = np.array([2.2, 1.1, 9.5])
    s_eff = 3.7
    P_anc = s_eff * (R0 @ X_w + t0)
    C1_anc = s_eff * (R0 @ C1 + t0)

    arrays, summary = build_observation_rays_from_arrays(
        boundaries=np.array([0, 10]),
        cam_fids=np.array([0, 1]),
        cam_R_cw=np.stack([R0, R1]),
        cam_t_cw_raw=np.stack([t0, t1]),
        lm_seg_id=np.array([0]),
        lm_anc_fid=np.array([0]),
        lm_pid=np.array([42]),
        lm_up_idx=np.array([0]),
        lm_scale_eff=np.array([s_eff]),
        lm_xyz_raw=X_w[None, :],
        lm_xyz_anchor=P_anc[None, :],
        obs_ptr=np.array([0, 2]),
        obs_fid=np.array([0, 1]),
    )
    assert summary["max_anchor_equiv_err"] < 1e-14
    assert summary["max_unit_norm_err"] < 1e-14
    expected_r0 = _unit(P_anc - np.zeros(3))
    expected_r1 = _unit(P_anc - C1_anc)
    np.testing.assert_allclose(arrays["ray_c"][0], expected_r0, atol=1e-14)
    np.testing.assert_allclose(arrays["ray_c"][1], expected_r1, atol=1e-14)

    # Check LiDAR frame transform consistency
    X_cl = _make_se3((22.0, -17.0, 81.0), (1.2, -2.3, 0.7))
    R_lc = np.linalg.inv(X_cl)[:3, :3]
    for k, C_k in enumerate([C0, C1]):
        r_l_via_anc = arrays["ray_c"][k] @ X_cl[:3, :3]
        r_l_direct = R_lc @ R0 @ _unit(X_w - C_k)
        np.testing.assert_allclose(r_l_via_anc, r_l_direct, atol=1e-14)


def test_04_exact_translation_cancellation_in_lidar_frame():
    """4. Verify obs_ray_ok & obs_ray_score are invariant to arbitrary t_X."""
    R_cl = Rotation.from_euler("xyz", (14.0, -28.0, 73.0), degrees=True).as_matrix()
    X0 = np.eye(4)
    X0[:3, :3] = R_cl
    X1 = X0.copy()
    X1[:3, 3] = np.array([5.2, -3.1, 1.7])

    plane_n = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    plane_c = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    # Construct anchor-frame rays corresponding to known LiDAR-frame directions
    r_l = np.array([_unit([0.1, 0.0, -0.9]), _unit([0.2, 0.1, -0.8])])
    r_c = r_l @ R_cl.T

    item = _make_synthetic_item(
        sfm_c=np.array([[0.0, 0.0, 5.0]]),
        sfm_n=np.array([[0.0, 0.0, -1.0]]),
        sfm_has_n=np.array([True]),
        plane_c=plane_c,
        plane_n=plane_n,
        plane_grp=np.array([0, 1]),
        obs_ray_list=[r_c],
        plane_orient_reliable=np.array([True, False]),
        plane_n_phys=plane_n,
    )
    cand0 = _make_stub_cand(R_cl=X0[:3, :3], nn=np.array([[0, 1]]), c_valid=np.array([[True, True]]))
    cand1 = _make_stub_cand(R_cl=X1[:3, :3], nn=np.array([[0, 1]]), c_valid=np.array([[True, True]]))

    ok0, sc0, ct0 = compute_obs_ray_filter(item, cand0, cand0["c_valid"])
    ok1, sc1, ct1 = compute_obs_ray_filter(item, cand1, cand1["c_valid"])
    assert np.array_equal(ok0, ok1)
    np.testing.assert_allclose(sc0, sc1, atol=1e-14, equal_nan=True)
    assert ct0 == ct1


def test_05_segment_scale_invariance():
    """5. Verify s_eff = 1.0 vs s_eff = 27.3 produce identical unit rays."""
    C0 = np.array([0.0, 0.0, 0.0])
    C1 = np.array([2.5, 0.3, 1.0])
    C2 = np.array([-1.5, -0.4, 2.0])
    R0, t0 = _make_pose_cw((0.0, 0.0, 0.0), C0)
    R1, t1 = _make_pose_cw((5.0, -10.0, 3.0), C1)
    R2, t2 = _make_pose_cw((-7.0, 8.0, -2.0), C2)
    X_w = np.array([0.5, -0.2, 12.0])

    results = []
    for s_eff in (1.0, 27.3):
        P_anc = s_eff * (R0 @ X_w + t0)
        arr, summary = build_observation_rays_from_arrays(
            boundaries=np.array([0, 10]),
            cam_fids=np.array([0, 1, 2]),
            cam_R_cw=np.stack([R0, R1, R2]),
            cam_t_cw_raw=np.stack([t0, t1, t2]),
            lm_seg_id=np.array([0]),
            lm_anc_fid=np.array([0]),
            lm_pid=np.array([7]),
            lm_up_idx=np.array([0]),
            lm_scale_eff=np.array([s_eff]),
            lm_xyz_raw=X_w[None, :],
            lm_xyz_anchor=P_anc[None, :],
            obs_ptr=np.array([0, 3]),
            obs_fid=np.array([0, 1, 2]),
        )
        assert summary["max_anchor_equiv_err"] < 1e-13
        results.append(arr["ray_c"])

    np.testing.assert_allclose(results[0], results[1], atol=1e-14)


def test_06_behind_anchor_landmark_preserved():
    """6. Verify behind-anchor landmark (P_anc[2] < 0) is preserved if observing cams have z_obs > 0."""
    # Anchor camera at z=0 looking +Z; landmark at z=-5 (behind anchor).
    R0, t0 = _make_pose_cw((0.0, 0.0, 0.0), np.array([0.0, 0.0, 0.0]))
    # Cameras 1 and 2 at z=-12 looking +Z see the landmark at z_obs = +7 > 0.
    R1, t1 = _make_pose_cw((0.0, 0.0, 0.0), np.array([-1.0, 0.0, -12.0]))
    R2, t2 = _make_pose_cw((0.0, 0.0, 0.0), np.array([1.0, 0.0, -12.0]))
    X_w = np.array([0.0, 0.5, -5.0])
    P_anc = R0 @ X_w + t0
    assert P_anc[2] < 0.0

    arr, summary = build_observation_rays_from_arrays(
        boundaries=np.array([0, 10]),
        cam_fids=np.array([0, 1, 2]),
        cam_R_cw=np.stack([R0, R1, R2]),
        cam_t_cw_raw=np.stack([t0, t1, t2]),
        lm_seg_id=np.array([0]),
        lm_anc_fid=np.array([0]),
        lm_pid=np.array([99]),
        lm_up_idx=np.array([0]),
        lm_scale_eff=np.array([2.0]),
        lm_xyz_raw=X_w[None, :],
        lm_xyz_anchor=(2.0 * P_anc)[None, :],
        obs_ptr=np.array([0, 3]),
        obs_fid=np.array([0, 1, 2]),  # cam 0 has z=-5 (dropped), cams 1 & 2 have z=+7 (kept)
    )
    assert summary["n_behind_anchor"] == 1
    assert summary["n_obs_pos_depth"] == 2
    assert summary["n_lm_ge2_obs"] == 1
    assert arr["lm_ray_n"][0] == 2
    np.testing.assert_array_equal(arr["ray_fid"], np.array([1, 2], dtype=np.int32))
    np.testing.assert_allclose(arr["ray_c"][0], _unit(X_w - np.array([-1.0, 0.0, -12.0])), atol=1e-14)
    np.testing.assert_allclose(arr["ray_c"][1], _unit(X_w - np.array([1.0, 0.0, -12.0])), atol=1e-14)


def test_07_positive_depth_same_seg_and_dedup_filtering():
    """7. Drops z_obs <= 0, cross-segment obs, and duplicate same-frame obs (even unsorted)."""
    R0, t0 = _make_pose_cw((0.0, 0.0, 0.0), np.array([0.0, 0.0, 0.0]))
    R1, t1 = _make_pose_cw((0.0, 0.0, 0.0), np.array([0.0, 0.0, 10.0]))  # exact z_obs == 0
    R2, t2 = _make_pose_cw((0.0, 0.0, 0.0), np.array([0.0, 0.0, 15.0]))  # z_obs == -5 < 0
    R3, t3 = _make_pose_cw((0.0, 0.0, 0.0), np.array([1.0, 0.0, 2.0]))   # z_obs == +8 > 0
    R4, t4 = _make_pose_cw((0.0, 0.0, 0.0), np.array([2.0, 0.0, 2.0]))   # cross-seg (fid=10)
    X_w = np.array([0.0, 0.0, 10.0])

    arr, summary = build_observation_rays_from_arrays(
        boundaries=np.array([0, 10, 20]),
        cam_fids=np.array([0, 1, 2, 3, 10]),
        cam_R_cw=np.stack([R0, R1, R2, R3, R4]),
        cam_t_cw_raw=np.stack([t0, t1, t2, t3, t4]),
        lm_seg_id=np.array([0]),
        lm_anc_fid=np.array([0]),
        lm_pid=np.array([1]),
        lm_up_idx=np.array([0]),
        lm_scale_eff=np.array([1.0]),
        lm_xyz_raw=X_w[None, :],
        lm_xyz_anchor=(R0 @ X_w + t0)[None, :],
        obs_ptr=np.array([0, 7]),
        # Deliberately unsorted + duplicate fid=3 and fid=0 + cross-seg fid=10 + bad depth fids 1,2
        obs_fid=np.array([3, 10, 1, 0, 3, 2, 0]),
    )
    assert summary["n_obs_raw_total"] == 7
    assert summary["n_dup_same_frame_dropped"] == 2
    assert summary["n_obs_total"] == 5
    assert summary["n_obs_same_seg"] == 4
    assert summary["n_obs_pos_depth"] == 2
    np.testing.assert_array_equal(arr["ray_fid"], np.array([0, 3], dtype=np.int32))


def test_08_normal_sign_flip_signed_vs_unsigned_fallback():
    """8. Reliable -> signed check; unreliable/missing -> unsigned fallback immune to sign flip."""
    n_pos = np.array([[0.0, 0.0, 1.0]])
    n_neg = np.array([[0.0, 0.0, -1.0]])
    # Both rays point +Z (back-facing relative to n_pos, front-facing relative to n_neg).
    rays_back = np.array([[0.0, 0.0, 1.0], [0.0, 0.1, 0.995]])
    rays_back = rays_back / np.linalg.norm(rays_back, axis=1, keepdims=True)
    cand = _make_stub_cand(
        R_cl=np.eye(3),
        nn=np.array([[0]]),
        c_valid=np.array([[True]]),
        rdot=np.array([[-0.9]]),  # anchor ray claims front-facing -> disagree with signed back-facing
    )

    # Case A: reliable + n_phys=+Z -> signed check REJECTS back-facing rays, disagrees with anchor
    item_rel_pos = _make_synthetic_item(
        sfm_c=np.array([[0.0, 0.0, 5.0]]),
        sfm_n=n_pos,
        sfm_has_n=np.array([True]),
        plane_c=np.zeros((1, 3)),
        plane_n=n_pos,
        plane_grp=np.array([0]),
        obs_ray_list=[rays_back],
        plane_orient_reliable=np.array([True]),
        plane_n_phys=n_pos,
    )
    ok_a, sc_a, ct_a = compute_obs_ray_filter(item_rel_pos, cand, cand["c_valid"])
    assert not ok_a[0, 0]
    assert sc_a[0, 0] == 0.0
    assert ct_a["n_signed_ray_checks"] == 1
    assert ct_a["n_unsigned_ray_checks"] == 0
    assert ct_a["n_anchor_vs_obs_disagree"] == 1

    # Case B: reliable + n_phys=-Z -> signed check PASSES
    item_rel_neg = _make_synthetic_item(
        sfm_c=np.array([[0.0, 0.0, 5.0]]),
        sfm_n=n_pos,
        sfm_has_n=np.array([True]),
        plane_c=np.zeros((1, 3)),
        plane_n=n_pos,
        plane_grp=np.array([0]),
        obs_ray_list=[rays_back],
        plane_orient_reliable=np.array([True]),
        plane_n_phys=n_neg,
    )
    ok_b, sc_b, ct_b = compute_obs_ray_filter(item_rel_neg, cand, cand["c_valid"])
    assert ok_b[0, 0]
    assert sc_b[0, 0] == 1.0
    assert ct_b["n_signed_ray_checks"] == 1
    assert ct_b["n_anchor_vs_obs_disagree"] == 0

    # Case C: unreliable (False) -> unsigned check PASSES identically for +n and -n
    for n_test in (n_pos, n_neg):
        item_unrel = _make_synthetic_item(
            sfm_c=np.array([[0.0, 0.0, 5.0]]),
            sfm_n=n_test,
            sfm_has_n=np.array([True]),
            plane_c=np.zeros((1, 3)),
            plane_n=n_test,
            plane_grp=np.array([0]),
            obs_ray_list=[rays_back],
            plane_orient_reliable=np.array([False]),
            plane_n_phys=n_test,
        )
        ok_u, sc_u, ct_u = compute_obs_ray_filter(item_unrel, cand, cand["c_valid"])
        assert ok_u[0, 0]
        assert sc_u[0, 0] == 1.0
        assert ct_u["n_signed_ray_checks"] == 0
        assert ct_u["n_unsigned_ray_checks"] == 1

    # Case D: missing plane_orient_reliable -> unsigned fallback
    item_miss = _make_synthetic_item(
        sfm_c=np.array([[0.0, 0.0, 5.0]]),
        sfm_n=n_pos,
        sfm_has_n=np.array([True]),
        plane_c=np.zeros((1, 3)),
        plane_n=n_pos,
        plane_grp=np.array([0]),
        obs_ray_list=[rays_back],
    )
    ok_m, sc_m, ct_m = compute_obs_ray_filter(item_miss, cand, cand["c_valid"])
    assert ok_m[0, 0]
    assert sc_m[0, 0] == 1.0
    assert ct_m["n_unsigned_ray_checks"] == 1
    assert ct_m["n_signed_ray_checks"] == 0


def test_09_insufficient_obs_fallback_and_majority_boundary(monkeypatch):
    """9. <2 obs falls back to M3; exact 0.5 boundary; full match_window_m4_obs_ray Coarse/Fine."""
    n_up = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    # Ray 0 passes signed check (dot = -1.0 <= -0.174); ray 1 fails (dot = +1.0).
    r_pass = np.array([0.0, 0.0, -1.0])
    r_fail = np.array([0.0, 0.0, 1.0])

    # 4 points:
    #   p0: 0 obs -> fallback to M3 (obs_ray_score=NaN)
    #   p1: 1 obs (failing ray) -> STILL fallback to M3 because < 2 obs!
    #   p2: 2 obs (1 pass, 1 fail) -> exact V=0.5 boundary!
    #   p3: 3 obs (1 pass, 2 fail) -> V=1/3 < 0.5 -> rejected by obs_ray_fail!
    item = _make_synthetic_item(
        sfm_c=np.array(
            [
                [0.0, 0.0, 5.0],
                [0.0, 0.0, 5.0],
                [0.0, 0.0, 5.0],
                [0.0, 0.0, 5.0],
            ]
        ),
        sfm_n=np.tile(np.array([[0.0, 0.0, 1.0]]), (4, 1)),
        sfm_has_n=np.array([True, True, True, True]),
        plane_c=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        plane_n=n_up,
        plane_grp=np.array([0, 0]),
        obs_ray_list=[
            np.empty((0, 3)),
            np.stack([r_fail]),
            np.stack([r_pass, r_fail]),
            np.stack([r_pass, r_fail, r_fail]),
        ],
        plane_orient_reliable=np.array([True, True]),
        plane_n_phys=n_up,
    )
    cand = _make_stub_cand(
        R_cl=np.eye(3),
        nn=np.tile(np.array([[0, 1]]), (4, 1)),
        c_valid=np.ones((4, 2), dtype=bool),
        dists=np.tile(np.array([[0.2, 0.8]]), (4, 1)),
    )

    # Exact 0.5 threshold passes p2
    ok_half, sc_half, ct_half = compute_obs_ray_filter(
        item, cand, cand["c_valid"], obs_ray_maj_thresh=0.5
    )
    assert ct_half["n_obs_ray_fallback"] == 2
    assert np.all(ok_half[0]) and np.all(np.isnan(sc_half[0]))
    assert np.all(ok_half[1]) and np.all(np.isnan(sc_half[1]))
    assert np.all(ok_half[2]) and np.allclose(sc_half[2], 0.5)
    assert not np.any(ok_half[3]) and np.allclose(sc_half[3], 1.0 / 3.0)

    # Strictly above 0.5 rejects p2
    ok_strict, _, _ = compute_obs_ray_filter(
        item, cand, cand["c_valid"], obs_ray_maj_thresh=0.5001
    )
    assert not np.any(ok_strict[2])

    # End-to-end match_window_m4_obs_ray with lazy exp110_match_patch stub:
    #   For p0: patch_dist prefers cand 1 (0.05 < 0.90), both hull_valid=True -> picks plane 1.
    #   For p1: cand 1 has hull_valid=False -> M1 fallback picks plane 0 (dists 0.2 < 0.8)!
    #   For p2: patch_dist tie (0.10 == 0.10) -> tie-break by dists picks plane 0 (0.2 < 0.8).
    #   For p3: rejected by obs_ray_fail.
    stub_mod = types.ModuleType("exp110_match_patch")

    def _stub_patch_dists(_item, pl_pairs, pair_j, perp=None):
        _ = (pl_pairs, perp)
        n = len(pair_j)
        dp = np.zeros(n, dtype=np.float64)
        dh = np.zeros(n, dtype=np.float64)
        # Call order follows np.nonzero(cv_sub): (p0,k0), (p0,k1), (p1,k0), (p1,k1), (p2,k0), (p2,k1)
        dp[:] = [0.90, 0.05, 0.90, 0.05, 0.10, 0.10]
        dh[:] = dp
        dh[3] = np.nan  # triggers M1 fallback on p1 (invalid hull)
        dp[3] = np.nan
        return dh, dp

    stub_mod.compute_patch_distances_for_pairs = _stub_patch_dists
    monkeypatch.setitem(sys.modules, "exp110_match_patch", stub_mod)

    for is_fine in (False, True):
        res = match_window_m4_obs_ray(
            item,
            np.eye(4),
            it=4 if is_fine else 0,
            rad=3.0,
            mp_g=1.0,
            mp_w=1.0,
            is_fine=is_fine,
            use_m3=False,
            cand=cand,
            ray_cos_thresh=RAY_COS_THRESH,
        )
        np.testing.assert_array_equal(res["sel_pts"], np.array([0, 1, 2]))
        np.testing.assert_array_equal(res["sel_pln"], np.array([1, 0, 0]))
        assert np.isnan(res["obs_ray_score"][0])
        assert np.isnan(res["obs_ray_score"][1])
        assert res["obs_ray_score"][2] == pytest.approx(0.5)
        st = res["stats"]
        assert st["n_obs_ray_fallback"] == 2
        assert st["n_hull_fallback"] == 1
        assert st["rejection_counts"]["obs_ray_fail"] == 1
        assert st["n_pre_m3"] == 3
        assert st["n_final"] == 3


@pytest.mark.parametrize("seq", ["04", "06"])
def test_10_pilot_observation_cache_integrity(seq: str):
    """Verify pilot Seq 04 and Seq 06 observation ray caches and attach_observation_rays."""
    npz_path = CACHE_DIR / f"obs_rays_seq_{seq}.npz"
    json_path = CACHE_DIR / f"obs_rays_seq_{seq}.json"
    assert npz_path.is_file(), f"Missing pilot cache {npz_path}"
    assert json_path.is_file(), f"Missing pilot summary {json_path}"

    meta = json.loads(json_path.read_text())
    assert meta["pass"] is True
    assert meta["n_lm"] > 0
    assert meta["n_behind_anchor"] > 0
    assert meta["max_anchor_equiv_err"] < 1e-10
    assert meta["max_unit_norm_err"] < 1e-12

    with np.load(npz_path) as z:
        ptr = z["lm_ray_ptr"]
        cnt = z["lm_ray_n"]
        rc = z["ray_c"]
        rf = z["ray_fid"]
        assert len(ptr) == meta["n_lm"] + 1
        assert int(ptr[-1]) == len(rc) == len(rf)
        np.testing.assert_array_equal(np.diff(ptr), cnt)
        if len(rc) > 0:
            np.testing.assert_allclose(np.linalg.norm(rc, axis=1), 1.0, atol=1e-12)

        # Verify attach_observation_rays on first window landmarks from EXP-108 cache
        with np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz") as zs:
            w0_end = int(zs["lm_win_local_start"][1])
            item0 = {
                "seg": int(zs["lm_seg_id"][0]),
                "anchor_frame": int(zs["lm_anc_fid"][0]),
                "sfm_pid": zs["lm_pid"][:w0_end],
                "sfm_c": zs["lm_xyz_anchor"][:w0_end],
            }
        att_meta = attach_observation_rays(seq, [item0])
        assert att_meta["n_missing"] == 0
        assert att_meta["n_lm"] == w0_end
        assert item0["sfm_obs_ray_ptr"].shape == (w0_end + 1,)
        assert item0["sfm_obs_ray_n"].shape == (w0_end,)
        assert item0["sfm_obs_ray_c"].shape[1] == 3
        assert len(item0["sfm_obs_ray_fid"]) == len(item0["sfm_obs_ray_c"])
        np.testing.assert_array_equal(item0["sfm_obs_ray_n"], cnt[:w0_end])


def test_11_real_match_patch_integration():
    """Verify live integration between match_window_m4_obs_ray and real exp110_match_patch."""
    import exp110_match_patch  # noqa: F401 — ensure real module is importable

    # Two horizontal ground planes: plane 0 at x=0 (small hull far from point),
    # plane 1 at x=1.0 (larger hull containing point x=0.9).
    plane_c = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    plane_n = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    U = np.zeros((2, 3, 2), dtype=np.float64)
    U[:, 0, 0] = 1.0
    U[:, 1, 1] = 1.0
    hull_uv = np.array(
        [
            [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]],
            [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        ],
        dtype=np.float64,
    )
    hull_nv = np.array([4, 4], dtype=np.int32)
    hull_valid = np.array([True, True], dtype=bool)

    # Point at [0.9, 0.0, 0.0] in LiDAR frame; rays point downward (-Z).
    r_down = np.array([[0.0, 0.0, -1.0], [0.1, 0.0, -0.995]], dtype=np.float64)
    r_down /= np.linalg.norm(r_down, axis=1, keepdims=True)
    item = _make_synthetic_item(
        sfm_c=np.array([[0.9, 0.0, 0.0]], dtype=np.float64),
        sfm_n=np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
        sfm_has_n=np.array([True]),
        plane_c=plane_c,
        plane_n=plane_n,
        plane_grp=np.array([0, 0]),
        obs_ray_list=[r_down],
        plane_orient_reliable=np.array([True, True]),
        plane_n_phys=plane_n,
    )
    item["plane_U"] = U
    item["plane_hull_uv"] = hull_uv
    item["plane_hull_nverts"] = hull_nv
    item["plane_hull_valid"] = hull_valid

    res = match_window_m4_obs_ray(
        item,
        np.eye(4, dtype=np.float64),
        it=0,
        rad=3.0,
        mp_g=1.0,
        mp_w=1.0,
        is_fine=False,
        use_m3=False,
    )
    assert res["stats"]["n_final"] == 1
    assert res["sel_pln"][0] == 1  # plane 1 contains point (d_hull=0) vs plane 0 (d_hull=0.7)
    assert res["hull_dist"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["patch_dist"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["obs_ray_score"][0] == pytest.approx(1.0)
    assert res["stats"]["n_signed_ray_checks"] == 2
    assert res["stats"]["n_hull_fallback"] == 0
