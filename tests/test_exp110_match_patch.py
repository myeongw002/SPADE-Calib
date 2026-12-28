#!/usr/bin/env python3
"""Unit & pilot-parity tests for SPADE-EXP-110 M3 finite plane patch matcher."""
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
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import CACHE_DIR, EXP106_CACHE
from exp110_match_patch import (
    compute_patch_distances_for_pairs,
    match_window_m3_finite_patch,
    point_to_convex_hull_dist_batch,
)
from exp110_patch_cache import verify_parity_vs_exp106


def _make_rect_hull(u0: float, u1: float, v0: float, v1: float) -> np.ndarray:
    return np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)


def _make_single_plane_item(
    pt_l: np.ndarray,
    plane_c: np.ndarray,
    plane_n: np.ndarray,
    plane_U: np.ndarray,
    hull_uv: np.ndarray,
    hull_nverts: int,
    hull_valid: bool,
    *,
    sfm_n: np.ndarray | None = None,
    has_n: bool = True,
    grp: int = 0,
) -> dict:
    v_pad = max(3, hull_uv.shape[0])
    h = np.zeros((1, v_pad, 2), dtype=np.float64)
    h[0, : hull_uv.shape[0], :] = hull_uv
    pc = np.asarray(plane_c, dtype=np.float64).reshape(1, 3)
    pn = np.asarray(plane_n, dtype=np.float64).reshape(1, 3)
    pU = np.asarray(plane_U, dtype=np.float64).reshape(1, 3, 2)
    pt = np.asarray(pt_l, dtype=np.float64).reshape(1, 3)
    if sfm_n is None:
        sn = pn.copy()
    else:
        sn = np.asarray(sfm_n, dtype=np.float64).reshape(1, 3)
    return {
        "sfm_c": pt,
        "sfm_pid": np.array([42], dtype=np.int64),
        "sfm_n": sn,
        "sfm_has_n": np.array([has_n], dtype=bool),
        "plane_c": pc,
        "plane_n": pn,
        "plane_grp": np.array([grp], dtype=np.int64),
        "plane_U": pU,
        "plane_hull_uv": h,
        "plane_hull_nverts": np.array([hull_nverts], dtype=np.int32),
        "plane_hull_valid": np.array([hull_valid], dtype=bool),
        "tree": cKDTree(pc),
    }


def _std_frame():
    U = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return c, n, U


def test_1_point_strictly_inside_hull():
    c, n, U = _std_frame()
    hull = _make_rect_hull(-2.0, 2.0, -1.0, 1.0)
    r = 0.35
    pt = np.array([[0.5, -0.25, r]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 4, True)
    dh, dp = compute_patch_distances_for_pairs(item, pt, np.array([0]))
    assert dh[0] == pytest.approx(0.0, abs=1e-12)
    assert dp[0] == pytest.approx(abs(r), abs=1e-12)


def test_2_point_outside_hull_analytic():
    c, n, U = _std_frame()
    hull = _make_rect_hull(-2.0, 2.0, -1.0, 1.0)
    r = 0.25
    # Closest point on rect is (2.0, 1.0) -> offset (3.0, 4.0) => d_hull = 5.0
    pt = np.array([[5.0, 5.0, r]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 4, True)
    dh, dp = compute_patch_distances_for_pairs(item, pt, np.array([0]))
    assert dh[0] == pytest.approx(5.0, abs=1e-12)
    assert dp[0] == pytest.approx(np.hypot(r, 5.0), abs=1e-12)


def test_3_point_on_hull_edge():
    c, n, U = _std_frame()
    hull = _make_rect_hull(-2.0, 2.0, -1.0, 1.0)
    pt = np.array([[2.0, 0.3, -0.2]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 4, True)
    dh, dp = compute_patch_distances_for_pairs(item, pt, np.array([0]))
    assert dh[0] == pytest.approx(0.0, abs=1e-12)
    assert dp[0] == pytest.approx(0.2, abs=1e-12)


def test_4_point_on_hull_vertex():
    c, n, U = _std_frame()
    hull = _make_rect_hull(-2.0, 2.0, -1.0, 1.0)
    pt = np.array([[-2.0, 1.0, 0.4]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 4, True)
    dh, dp = compute_patch_distances_for_pairs(item, pt, np.array([0]))
    assert dh[0] == pytest.approx(0.0, abs=1e-12)
    assert dp[0] == pytest.approx(0.4, abs=1e-12)


def test_5_normal_sign_flip_invariance():
    c, n, U = _std_frame()
    hull = _make_rect_hull(-1.5, 1.5, -1.0, 2.0)
    pt = np.array([[2.5, 2.0, 0.3]], dtype=np.float64)
    item_pos = _make_single_plane_item(pt, c, n, U, hull, 4, True)
    item_neg = _make_single_plane_item(pt, c, -n, U, hull, 4, True)
    dh1, dp1 = compute_patch_distances_for_pairs(item_pos, pt, np.array([0]))
    dh2, dp2 = compute_patch_distances_for_pairs(item_neg, pt, np.array([0]))
    assert dh1[0] == pytest.approx(dh2[0], abs=1e-12)
    assert dp1[0] == pytest.approx(dp2[0], abs=1e-12)


def test_6_rigid_3d_transform_invariance():
    c, n, U = _std_frame()
    hull = np.array([[-1.0, -0.5], [2.0, -0.5], [1.5, 1.8], [-0.5, 2.0]], dtype=np.float64)
    pt = np.array([[2.7, 0.9, -0.45]], dtype=np.float64)
    item0 = _make_single_plane_item(pt, c, n, U, hull, 4, True)
    dh0, dp0 = compute_patch_distances_for_pairs(item0, pt, np.array([0]))

    rng = np.random.default_rng(12345)
    for _ in range(5):
        R = Rotation.random(random_state=rng).as_matrix()
        t = rng.uniform(-50.0, 50.0, size=3)
        pt_t = (R @ pt[0] + t)[None, :]
        c_t = R @ c + t
        n_t = R @ n
        U_t = R @ U
        item_t = _make_single_plane_item(pt_t, c_t, n_t, U_t, hull, 4, True)
        dh_t, dp_t = compute_patch_distances_for_pairs(item_t, pt_t, np.array([0]))
        assert abs(dh_t[0] - dh0[0]) < 1e-12
        assert abs(dp_t[0] - dp0[0]) < 1e-12


def test_7_degenerate_zero_area_hull_fallback():
    c, n, U = _std_frame()
    # Degenerate zero-area triangle -> hull_valid=False -> fallback to M1
    hull = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    pt = np.array([[0.2, 0.1, 0.05]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 3, False)
    res = match_window_m3_finite_patch(
        item, np.eye(4), it=0, rad=5.0, mp_g=1.0, mp_w=1.0, is_fine=False, use_m3=False
    )
    assert res["stats"]["n_hull_fallback"] == 1
    assert len(res["sel_pts"]) == 1
    assert int(res["sel_pln"][0]) == 0
    assert np.isnan(res["hull_dist"][0])
    assert np.isnan(res["patch_dist"][0])


def test_8_collinear_support_points_fallback():
    c, n, U = _std_frame()
    hull = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    dh = point_to_convex_hull_dist_batch(
        np.array([[0.0, 0.0]]), hull[None, :, :], np.array([3]), np.array([False])
    )
    assert np.isnan(dh[0])
    pt = np.array([[0.0, 0.0, 0.1]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 3, False)
    res = match_window_m3_finite_patch(
        item, np.eye(4), it=0, rad=5.0, mp_g=1.0, mp_w=1.0, is_fine=False, use_m3=False
    )
    assert res["stats"]["n_hull_fallback"] == 1
    assert len(res["sel_pts"]) == 1


def test_9_insufficient_support_points_fallback():
    c, n, U = _std_frame()
    hull = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    dh = point_to_convex_hull_dist_batch(
        np.array([[0.5, 0.0]]), hull[None, :, :], np.array([2]), np.array([True])
    )
    assert np.isnan(dh[0])
    pt = np.array([[0.5, 0.0, 0.1]], dtype=np.float64)
    item = _make_single_plane_item(pt, c, n, U, hull, 2, False)
    res = match_window_m3_finite_patch(
        item, np.eye(4), it=0, rad=5.0, mp_g=1.0, mp_w=1.0, is_fine=False, use_m3=False
    )
    assert res["stats"]["n_hull_fallback"] == 1
    assert len(res["sel_pts"]) == 1


def test_10_varying_patch_sizes_selects_smaller_d_patch():
    # Plane 0: small patch centered at (0, 0, 0) with half-width 0.2 -> closer centroid to pt=(1.0, 0, 0.05)
    # Plane 1: large patch centered at (1.5, 0, 0.0) with half-width 1.0 -> contains projection of pt=(1.0, 0, 0.05)
    #Wait: centroid dists: plane 0 = sqrt(1.0^2 + 0.05^2) = 1.0012m, plane 1 = sqrt(0.5^2 + 0.05^2) = 0.5025m
    # So put plane 1 centroid further away at (2.2, 0, 0.0) with half-width 1.5 (extends x in [0.7, 3.7]):
    #   centroid dist(plane 0) = 1.0012m < centroid dist(plane 1) = 1.2010m (M1 picks plane 0!)
    #   d_hull(plane 0) = 0.8m => d_patch(plane 0) = sqrt(0.05^2 + 0.8^2) = 0.8016m
    #   d_hull(plane 1) = 0.0m => d_patch(plane 1) = 0.05m (M3 MUST pick plane 1!)
    pt = np.array([[1.0, 0.0, 0.05]], dtype=np.float64)
    plane_c = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]], dtype=np.float64)
    plane_n = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    U = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    plane_U = np.stack([U, U], axis=0)
    hull0 = _make_rect_hull(-0.2, 0.2, -0.2, 0.2)
    hull1 = _make_rect_hull(-1.5, 1.5, -1.0, 1.0)
    hulls = np.stack([hull0, hull1], axis=0)

    item = {
        "sfm_c": pt,
        "sfm_pid": np.array([7], dtype=np.int64),
        "sfm_n": np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
        "sfm_has_n": np.array([True], dtype=bool),
        "plane_c": plane_c,
        "plane_n": plane_n,
        "plane_grp": np.array([0, 0], dtype=np.int64),
        "plane_U": plane_U,
        "plane_hull_uv": hulls,
        "plane_hull_nverts": np.array([4, 4], dtype=np.int32),
        "plane_hull_valid": np.array([True, True], dtype=bool),
        "tree": cKDTree(plane_c),
    }

    res = match_window_m3_finite_patch(
        item, np.eye(4), it=0, rad=3.0, mp_g=1.0, mp_w=1.0, is_fine=False, use_m3=False
    )
    assert res["stats"]["n_hull_fallback"] == 0
    assert len(res["sel_pln"]) == 1
    assert int(res["sel_pln"][0]) == 1
    assert res["hull_dist"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["patch_dist"][0] == pytest.approx(0.05, abs=1e-12)


@pytest.mark.parametrize("seq,cond", [("04", "E2_PGO_WIN"), ("04", "E3_PGO_SEG"), ("06", "E2_PGO_WIN")])
def test_pilot_cache_parity(seq: str, cond: str):
    npz_path = CACHE_DIR / f"patch_hull_seq_{seq}_{cond}.npz"
    json_path = CACHE_DIR / f"patch_hull_seq_{seq}_{cond}.json"
    if not npz_path.is_file():
        pytest.skip(f"Pilot cache not built yet: {npz_path}")

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["max_parity_dc_m"] <= 1e-6
    assert summary["min_parity_ndot"] >= 1.0 - 1e-9
    assert summary["n_hull_valid"] > 0

    z = np.load(npz_path)
    z_106 = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    keys = sorted({k[: -len("_vid")] for k in z.files if k.endswith("_vid")})
    assert len(keys) == summary["n_units"]
    for key in keys:
        vid_new = z[f"{key}_vid"]
        vid_106 = z_106[f"{key}_vid"]
        assert len(vid_new) == len(vid_106)
        assert np.array_equal(np.sort(vid_new), np.sort(vid_106))
        # Verify right-handed orthonormal tangent basis U_w for all valid hulls
        hv = np.asarray(z[f"{key}_hull_valid"], dtype=bool)
        if np.any(hv):
            U = z[f"{key}_U_w"][hv]
            assert np.allclose(np.einsum("mij,mik->mjk", U, U), np.eye(2)[None, :, :], atol=1e-12)
            ssf = z[f"{key}_sensor_side_frac"][hv]
            assert np.all((ssf >= 0.5) & (ssf <= 1.0))
