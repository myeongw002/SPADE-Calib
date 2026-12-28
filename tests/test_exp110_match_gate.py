#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-110 Agent B (M1_GATE_FIRST & M2_MIN_PERP)."""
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
from typing import Any

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import exp110_common
from exp110_common import prepare_window_candidates
from exp110_match_gate import match_window_m1_gate_first, match_window_m2_min_perp


def _make_item(
    sfm_c: np.ndarray,
    sfm_n: np.ndarray,
    sfm_has_n: np.ndarray,
    plane_c: np.ndarray,
    plane_n: np.ndarray,
    plane_grp: np.ndarray,
    *,
    sfm_pid: np.ndarray | None = None,
    build_tree: bool = True,
) -> dict[str, Any]:
    sfm_c = np.asarray(sfm_c, dtype=np.float64).reshape(-1, 3)
    sfm_n = np.asarray(sfm_n, dtype=np.float64).reshape(-1, 3)
    sfm_has_n = np.asarray(sfm_has_n, dtype=bool).reshape(-1)
    plane_c = np.asarray(plane_c, dtype=np.float64).reshape(-1, 3)
    plane_n = np.asarray(plane_n, dtype=np.float64).reshape(-1, 3)
    plane_grp = np.asarray(plane_grp, dtype=np.int64).reshape(-1)
    if sfm_pid is None:
        sfm_pid = np.arange(len(sfm_c), dtype=np.int64) + 100
    tree = cKDTree(plane_c) if (build_tree and len(plane_c) > 0) else None
    return {
        "sfm_c": sfm_c,
        "sfm_n": sfm_n,
        "sfm_has_n": sfm_has_n,
        "sfm_pid": np.asarray(sfm_pid, dtype=np.int64),
        "plane_c": plane_c,
        "plane_n": plane_n,
        "plane_grp": plane_grp,
        "tree": tree,
    }


def _assert_common_fields_and_nan(res: dict[str, Any]) -> None:
    expected_keys = {
        "sel_pts",
        "sel_pln",
        "sel_pid",
        "sel_rank",
        "centroid_dist",
        "perp_dist",
        "patch_dist",
        "hull_dist",
        "normal_cos",
        "anchor_ray_cos",
        "obs_ray_score",
        "n_valid_cands",
        "stats",
    }
    assert expected_keys.issubset(res.keys())
    n = len(res["sel_pts"])
    for key in (
        "sel_pln",
        "sel_pid",
        "sel_rank",
        "centroid_dist",
        "perp_dist",
        "patch_dist",
        "hull_dist",
        "normal_cos",
        "anchor_ray_cos",
        "obs_ray_score",
        "n_valid_cands",
    ):
        assert len(res[key]) == n
    assert np.all(np.isnan(res["patch_dist"]))
    assert np.all(np.isnan(res["hull_dist"]))
    assert np.all(np.isnan(res["obs_ray_score"]))
    assert res["stats"]["rejection_counts"]["obs_ray_fail"] == 0
    assert res["stats"]["n_final"] == n
    rc = res["stats"]["rejection_counts"]
    assert (
        rc["no_cand_in_radius"]
        + rc["normal_or_ray_fail"]
        + rc["perp_gate_fail"]
        + res["stats"]["n_valid_any"]
        == res["stats"]["n_pts"]
    )


def _run_both(
    item: dict[str, Any],
    X: np.ndarray,
    *,
    it: int = 0,
    rad: float = 3.0,
    mp_g: float = 0.25,
    mp_w: float = 0.40,
    is_fine: bool = False,
    use_m3: bool = False,
    cand: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    r1 = match_window_m1_gate_first(
        item, X, it=it, rad=rad, mp_g=mp_g, mp_w=mp_w, is_fine=is_fine, use_m3=use_m3, cand=cand
    )
    r2 = match_window_m2_min_perp(
        item, X, it=it, rad=rad, mp_g=mp_g, mp_w=mp_w, is_fine=is_fine, use_m3=use_m3, cand=cand
    )
    _assert_common_fields_and_nan(r1)
    _assert_common_fields_and_nan(r2)
    return r1, r2


def test_case1_first_cand_perp_rejected_second_valid() -> None:
    # Point at origin with upward normal; plane 0 is closer in centroid dist but
    # shifted in z by 0.50 (> mp_g=0.25). Plane 1 is farther in centroid dist
    # (1.0 m) but has perp_dist = 0.05 (<= 0.25).
    item = _make_item(
        sfm_c=[[0.0, 0.0, 0.0]],
        sfm_n=[[0.0, 0.0, 1.0]],
        sfm_has_n=[True],
        plane_c=[[0.0, 0.0, 0.50], [1.0, 0.0, 0.05]],
        plane_n=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        plane_grp=[0, 0],
    )
    r1, r2 = _run_both(item, np.eye(4), rad=2.0, mp_g=0.25, mp_w=0.40, is_fine=False)
    for r in (r1, r2):
        assert np.array_equal(r["sel_pts"], [0])
        assert np.array_equal(r["sel_pln"], [1])
        assert np.array_equal(r["sel_rank"], [1])
        assert np.array_equal(r["sel_pid"], [100])
        assert np.array_equal(r["n_valid_cands"], [1])
        assert np.isclose(r["perp_dist"][0], 0.05)
        assert np.isclose(r["centroid_dist"][0], np.hypot(1.0, 0.05))
        st = r["stats"]
        assert (st["n_pts"], st["n_in_rad"], st["n_ang_ok"], st["n_valid_any"], st["n_pre_m3"]) == (
            1,
            1,
            1,
            1,
            1,
        )
        assert st["n_m3_removed"] == 0
        assert st["n_final"] == 1
        assert st["rejection_counts"] == {
            "no_cand_in_radius": 0,
            "normal_or_ray_fail": 0,
            "perp_gate_fail": 0,
            "obs_ray_fail": 0,
            "m3_ground_filter": 0,
        }


def test_case2_all_candidates_rejected_and_counts() -> None:
    # pt 0: outside radius -> no_cand_in_radius
    # pt 1: in radius, normal fails -> normal_or_ray_fail
    # pt 2: in radius, cand 0 passes ang / fails perp, cand 1 fails ang / passes perp -> perp_gate_fail
    item = _make_item(
        sfm_c=[
            [50.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        sfm_n=[
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],  # orthogonal to both planes
            [0.0, 0.0, 1.0],  # matches plane 0 normal, fails plane 1 normal
        ],
        sfm_has_n=[True, True, True],
        plane_c=[
            [0.0, 0.0, 0.80],  # perp=0.80 for z-normal (fails mp_g=0.25)
            [0.0, 0.10, 0.0],  # perp=0.10 for y-normal (passes mp_w=0.40, fails ang for pt 2)
        ],
        plane_n=[
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        plane_grp=[0, 1],
    )
    r1, r2 = _run_both(item, np.eye(4), rad=2.0, mp_g=0.25, mp_w=0.40, is_fine=False)
    for r in (r1, r2):
        assert len(r["sel_pts"]) == 0
        st = r["stats"]
        assert st["n_pts"] == 3
        assert st["n_in_rad"] == 2
        assert st["n_ang_ok"] == 1
        assert st["n_valid_any"] == 0
        assert st["n_pre_m3"] == 0
        assert st["n_m3_removed"] == 0
        assert st["n_final"] == 0
        assert st["rejection_counts"] == {
            "no_cand_in_radius": 1,
            "normal_or_ray_fail": 1,
            "perp_gate_fail": 1,
            "obs_ray_fail": 0,
            "m3_ground_filter": 0,
        }


def test_case3_exact_tie_breaking_sorted_and_unsorted_dists() -> None:
    item = _make_item(
        sfm_c=[
            [0.0, 0.0, 0.0],  # pt 0: exact dist & perp tie (sorted) -> both pick k=0
            [0.0, 0.0, 0.0],  # pt 1: M2 perp tie broken by centroid dist (unsorted) -> M1=k2, M2=k1
            [0.0, 0.0, 0.0],  # pt 2: M2 perp tie + centroid tie (unsorted) -> M1=k1, M2=k1
            [0.0, 0.0, 0.0],  # pt 3: M1 vs M2 trade-off -> M1 picks k=0 (dist=0.5), M2 picks k=2 (perp=0.02)
        ],
        sfm_n=np.tile([0.0, 0.0, 1.0], (4, 1)),
        sfm_has_n=np.ones(4, dtype=bool),
        plane_c=[[0.0, 0.0, 0.1], [0.0, 0.0, 0.1], [0.0, 0.0, 0.1]],
        plane_n=np.tile([0.0, 0.0, 1.0], (3, 1)),
        plane_grp=[0, 0, 0],
    )
    cand = prepare_window_candidates(item, np.eye(4), rad=3.0, mp_g=0.50, mp_w=0.50, is_fine=False)
    cand["nn"] = np.tile([0, 1, 2], (4, 1)).astype(np.int64)
    cand["valid_cand"] = np.ones((4, 3), dtype=bool)
    cand["ang_ok"] = np.ones((4, 3), dtype=bool)
    cand["perp_ok"] = np.ones((4, 3), dtype=bool)
    cand["c_valid"] = np.ones((4, 3), dtype=bool)

    cand["dists"] = np.array(
        [
            [0.5, 0.5, 0.9],   # pt 0 (sorted): exact dist tie between k=0, k=1
            [1.5, 0.8, 0.4],   # pt 1 (unsorted): k=2 min dist; k=0,k=1 perp tie broken by dist -> k=1
            [1.5, 0.8, 0.8],   # pt 2 (unsorted): k=1,k=2 tie in both perp and dist -> k=1
            [0.5, 0.9, 1.2],   # pt 3 (sorted): k=0 min dist, k=2 min perp
        ],
        dtype=np.float64,
    )
    cand["perp_all"] = np.array(
        [
            [0.10, 0.10, 0.10],  # pt 0
            [0.10, 0.10, 0.25],  # pt 1
            [0.10, 0.10, 0.10],  # pt 2
            [0.20, 0.15, 0.02],  # pt 3
        ],
        dtype=np.float64,
    )

    r1, r2 = _run_both(item, np.eye(4), cand=cand)
    assert np.array_equal(r1["sel_pts"], [0, 1, 2, 3])
    assert np.array_equal(r2["sel_pts"], [0, 1, 2, 3])
    # M1: argmin (dist, k)
    assert np.array_equal(r1["sel_rank"], [0, 2, 1, 0])
    # M2: argmin (perp, dist, k)
    assert np.array_equal(r2["sel_rank"], [0, 1, 1, 2])
    assert np.all(r2["perp_dist"] <= r1["perp_dist"])


def test_case4_ground_vs_wall_perp_thresholds() -> None:
    # Each point sits at perp=0.30 from a single plane:
    # mp_g=0.20 rejects grp=0, mp_w=0.40 accepts grp=1 and grp=2.
    item = _make_item(
        sfm_c=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        sfm_n=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        sfm_has_n=[True, True, True],
        plane_c=[[0.0, 0.0, 0.30], [10.0, 0.30, 0.0], [20.30, 0.0, 0.0]],
        plane_n=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        plane_grp=[0, 1, 2],
    )
    r1, r2 = _run_both(item, np.eye(4), rad=2.0, mp_g=0.20, mp_w=0.40, is_fine=False)
    for r in (r1, r2):
        assert np.array_equal(r["sel_pts"], [1, 2])
        assert np.array_equal(r["sel_pln"], [1, 2])
        assert r["stats"]["rejection_counts"]["perp_gate_fail"] == 1


def test_case5_normal_mismatch_rejected() -> None:
    # Angle just above 30 deg -> cos < 0.866 (rejected)
    # Angle just below 30 deg -> cos > 0.866 (accepted, including antiparallel)
    ang_fail = np.deg2rad(30.5)
    ang_pass = np.deg2rad(29.5)
    item = _make_item(
        sfm_c=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        sfm_n=[
            [np.sin(ang_fail), 0.0, np.cos(ang_fail)],
            [np.sin(ang_pass), 0.0, np.cos(ang_pass)],
            [-np.sin(ang_pass), 0.0, -np.cos(ang_pass)],  # antiparallel
        ],
        sfm_has_n=[True, True, True],
        plane_c=[[0.0, 0.0, 0.05], [10.0, 0.0, 0.05], [20.0, 0.0, 0.05]],
        plane_n=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        plane_grp=[0, 0, 0],
    )
    assert np.cos(ang_fail) < 0.866
    assert np.cos(ang_pass) > 0.866

    r1, r2 = _run_both(item, np.eye(4), rad=2.0, mp_g=0.25, mp_w=0.40, is_fine=False)
    for r in (r1, r2):
        assert np.array_equal(r["sel_pts"], [1, 2])
        assert r["stats"]["rejection_counts"]["normal_or_ray_fail"] == 1


def test_case6_has_n_false_coarse_vs_fine_anchor_ray() -> None:
    # pt 0: ray = (0, 0, 1), plane_n = (0, 0, -1) -> rdot = -1.0 <= -0.174 (PASS in Fine)
    # pt 1: ray = (1, 0, 0), plane_n = (-0.1, 0, 0.995) -> rdot = -0.1 > -0.174 (FAIL in Fine)
    # pt 2: ray = (0, 0, 1), plane_n = (0, 0, 1) -> rdot = +1.0 > -0.174 (FAIL in Fine)
    n1 = np.array([-0.1, 0.0, np.sqrt(1.0 - 0.01)])
    item = _make_item(
        sfm_c=[[0.0, 0.0, 5.0], [5.0, 0.0, 0.0], [0.0, 0.0, 15.0]],
        sfm_n=np.zeros((3, 3)),
        sfm_has_n=[False, False, False],
        plane_c=[[0.0, 0.0, 5.05], [5.01, 0.0, 0.0], [0.0, 0.0, 15.05]],
        plane_n=[[0.0, 0.0, -1.0], n1, [0.0, 0.0, 1.0]],
        plane_grp=[1, 1, 1],
    )
    # Coarse: all has_n=False rejected
    r1_c, r2_c = _run_both(item, np.eye(4), rad=2.0, mp_g=0.25, mp_w=0.40, is_fine=False)
    for r in (r1_c, r2_c):
        assert len(r["sel_pts"]) == 0
        assert r["stats"]["n_in_rad"] == 3
        assert r["stats"]["n_ang_ok"] == 0
        assert r["stats"]["rejection_counts"]["normal_or_ray_fail"] == 3

    # Fine: only pt 0 passes anchor ray gate
    r1_f, r2_f = _run_both(item, np.eye(4), rad=2.0, mp_g=0.25, mp_w=0.40, is_fine=True)
    for r in (r1_f, r2_f):
        assert np.array_equal(r["sel_pts"], [0])
        assert np.array_equal(r["sel_pln"], [0])
        assert r["stats"]["n_in_rad"] == 3
        assert r["stats"]["n_ang_ok"] == 1
        assert r["stats"]["rejection_counts"]["normal_or_ray_fail"] == 2
        assert r["anchor_ray_cos"][0] <= -0.174


def test_case7_single_candidate_k1() -> None:
    item = _make_item(
        sfm_c=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
        sfm_n=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        sfm_has_n=[True, True],
        plane_c=[[0.0, 0.0, 0.05]],
        plane_n=[[0.0, 0.0, 1.0]],
        plane_grp=[0],
    )
    cand = prepare_window_candidates(
        item, np.eye(4), rad=2.0, mp_g=0.20, mp_w=0.40, is_fine=False, k_cand=1
    )
    assert cand["k_eff"] == 1
    r1, r2 = _run_both(item, np.eye(4), cand=cand)
    for r in (r1, r2):
        assert np.array_equal(r["sel_pts"], [0])
        assert np.array_equal(r["sel_pln"], [0])
        assert np.array_equal(r["sel_rank"], [0])
        assert np.array_equal(r["n_valid_cands"], [1])
        assert r["stats"]["rejection_counts"]["perp_gate_fail"] == 1


def test_case8_empty_points_planes_and_zero_in_radius() -> None:
    # Empty points
    it_no_pts = _make_item(
        sfm_c=np.empty((0, 3)),
        sfm_n=np.empty((0, 3)),
        sfm_has_n=np.empty(0, dtype=bool),
        plane_c=[[0.0, 0.0, 0.0]],
        plane_n=[[0.0, 0.0, 1.0]],
        plane_grp=[0],
    )
    r1, r2 = _run_both(it_no_pts, np.eye(4))
    for r in (r1, r2):
        assert len(r["sel_pts"]) == 0
        assert r["stats"]["n_pts"] == 0
        assert r["stats"]["rejection_counts"]["no_cand_in_radius"] == 0

    # Empty planes / tree=None with 3 points
    it_no_pln = _make_item(
        sfm_c=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        sfm_n=np.tile([0.0, 0.0, 1.0], (3, 1)),
        sfm_has_n=np.ones(3, dtype=bool),
        plane_c=np.empty((0, 3)),
        plane_n=np.empty((0, 3)),
        plane_grp=np.empty(0, dtype=np.int64),
        build_tree=False,
    )
    r1, r2 = _run_both(it_no_pln, np.eye(4))
    for r in (r1, r2):
        assert len(r["sel_pts"]) == 0
        assert r["stats"]["n_pts"] == 3
        assert r["stats"]["rejection_counts"]["no_cand_in_radius"] == 3

    # Non-empty planes but all points out of radius
    it_far = _make_item(
        sfm_c=[[100.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
        sfm_n=np.tile([0.0, 0.0, 1.0], (2, 1)),
        sfm_has_n=np.ones(2, dtype=bool),
        plane_c=[[0.0, 0.0, 0.0]],
        plane_n=[[0.0, 0.0, 1.0]],
        plane_grp=[0],
    )
    r1, r2 = _run_both(it_far, np.eye(4), rad=1.0)
    for r in (r1, r2):
        assert len(r["sel_pts"]) == 0
        assert r["stats"]["rejection_counts"]["no_cand_in_radius"] == 2


def test_case9_invalid_kdtree_sentinels_handled_cleanly() -> None:
    # Part A: real cKDTree query producing sentinel nn==n_planes, dists==inf
    item = _make_item(
        sfm_c=[[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]],
        sfm_n=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        sfm_has_n=[True, True],
        plane_c=[[0.0, 0.0, 0.05], [10.0, 0.0, 0.05]],
        plane_n=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        plane_grp=[0, 0],
    )
    cand = prepare_window_candidates(
        item, np.eye(4), rad=1.0, mp_g=0.25, mp_w=0.40, is_fine=False, k_cand=2
    )
    assert np.any(cand["nn"] == 2)
    assert np.any(np.isinf(cand["dists"]))
    r1, r2 = _run_both(item, np.eye(4), cand=cand)
    for r in (r1, r2):
        assert np.array_equal(r["sel_pts"], [0])
        assert np.array_equal(r["sel_pln"], [0])
        assert np.all(np.isfinite(r["centroid_dist"]))
        assert np.all(np.isfinite(r["perp_dist"]))
        assert r["stats"]["rejection_counts"]["no_cand_in_radius"] == 1

    # Part B: synthetic cand with out-of-range nn, negative nn, inf dist, and NaN perp
    cand_syn = dict(cand)
    cand_syn["nn"] = np.array([[2, 0, 99], [-1, 5, 2]], dtype=np.int64)
    cand_syn["dists"] = np.array([[np.inf, 0.5, 0.1], [0.2, np.inf, np.inf]], dtype=np.float64)
    cand_syn["perp_all"] = np.array([[np.nan, 0.05, 0.01], [0.01, np.nan, np.nan]], dtype=np.float64)
    cand_syn["valid_cand"] = np.isfinite(cand_syn["dists"]) & (cand_syn["nn"] >= 0) & (cand_syn["nn"] < 2)
    cand_syn["ndot"] = np.ones((2, 3), dtype=np.float64)
    cand_syn["rdot"] = -np.ones((2, 3), dtype=np.float64)
    cand_syn["ang_ok"] = cand_syn["valid_cand"].copy()
    cand_syn["perp_ok"] = cand_syn["valid_cand"].copy()
    cand_syn["c_valid"] = cand_syn["ang_ok"] & cand_syn["perp_ok"]
    cand_syn["k_eff"] = 3

    r1s, r2s = _run_both(item, np.eye(4), cand=cand_syn)
    for r in (r1s, r2s):
        assert np.array_equal(r["sel_pts"], [0])
        assert np.array_equal(r["sel_pln"], [0])
        assert np.array_equal(r["sel_rank"], [1])
        assert np.isclose(r["centroid_dist"][0], 0.5)
        assert np.isclose(r["perp_dist"][0], 0.05)


@pytest.mark.parametrize("is_fine", [False, True])
def test_random_invariants_same_sel_pts_and_m2_perp_le_m1(is_fine: bool) -> None:
    rng = np.random.default_rng(42 if not is_fine else 1337)
    n_pts = 120
    n_planes = 40
    sfm_c = rng.uniform(-5.0, 5.0, size=(n_pts, 3))
    sfm_n = rng.normal(size=(n_pts, 3))
    sfm_n /= np.linalg.norm(sfm_n, axis=1, keepdims=True)
    sfm_has_n = rng.random(n_pts) > 0.25

    plane_c = rng.uniform(-5.0, 5.0, size=(n_planes, 3))
    plane_n = rng.normal(size=(n_planes, 3))
    plane_n /= np.linalg.norm(plane_n, axis=1, keepdims=True)
    plane_grp = rng.integers(0, 3, size=n_planes)

    # Non-identity rigid transform X
    yaw = np.deg2rad(15.0)
    X = np.eye(4)
    X[:3, :3] = [
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ]
    X[:3, 3] = [0.4, -0.2, 0.1]

    item = _make_item(sfm_c, sfm_n, sfm_has_n, plane_c, plane_n, plane_grp)
    r1, r2 = _run_both(item, X, rad=2.5, mp_g=0.30, mp_w=0.50, is_fine=is_fine)
    assert len(r1["sel_pts"]) > 0
    assert np.array_equal(r1["sel_pts"], r2["sel_pts"])
    assert np.all(r2["perp_dist"] <= r1["perp_dist"] + 1e-12)
    assert np.all(r1["centroid_dist"] <= r2["centroid_dist"] + 1e-12)
    assert r1["stats"]["n_in_rad"] == r2["stats"]["n_in_rad"]
    assert r1["stats"]["n_ang_ok"] == r2["stats"]["n_ang_ok"]
    assert r1["stats"]["n_valid_any"] == r2["stats"]["n_valid_any"]
    assert r1["stats"]["rejection_counts"] == r2["stats"]["rejection_counts"]


def test_use_m3_ground_filter_propagates_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_filter(pl_m, c_m, g_m, keep, **kwargs):
        out = keep.copy()
        # Drop first ground correspondence
        gnd_idx = np.flatnonzero(keep & (g_m == 0))
        if len(gnd_idx) > 0:
            out[gnd_idx[0]] = False
            return out, {"n_gnd_removed": 1}
        return out, {"n_gnd_removed": 0}

    monkeypatch.setattr(exp110_common, "filter_ground_correspondences", _fake_filter)

    item = _make_item(
        sfm_c=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        sfm_n=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        sfm_has_n=[True, True],
        plane_c=[[0.0, 0.0, 0.05], [10.0, 0.05, 0.0]],
        plane_n=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        plane_grp=[0, 1],
    )
    r1, r2 = _run_both(item, np.eye(4), rad=2.0, mp_g=0.25, mp_w=0.40, use_m3=True)
    for r in (r1, r2):
        assert np.array_equal(r["sel_pts"], [1])
        assert r["stats"]["n_pre_m3"] == 2
        assert r["stats"]["n_m3_removed"] == 1
        assert r["stats"]["rejection_counts"]["m3_ground_filter"] == 1
        assert r["stats"]["n_final"] == 1
