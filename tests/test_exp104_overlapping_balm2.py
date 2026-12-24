#!/usr/bin/env python3
"""16 required unit tests for SPADE-EXP-104 (Overlapping BALM2 & Segment PGO)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes
from exp104_map_and_calib import (
    DEFAULT_EXP104_CACHE,
    build_sfm_points_for_windows,
    extract_planes_streaming,
    filter_and_classify_planes,
)
from exp104_window_and_pgo import (
    WindowSpec,
    compute_overlap_consistency,
    generate_windows_w0,
    generate_windows_w1,
    generate_windows_w2,
    interpolate_segment_poses,
    robust_se3_mean,
    se3_exp,
    se3_inv,
    se3_log,
    solve_segment_pgo,
)


def _synth_traj(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    T = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    cur = np.eye(4, dtype=np.float64)
    for i in range(1, n):
        step = se3_exp(np.array([0.0, 0.0, rng.normal(0.01, 0.005), 0.7, 0.0, 0.0]))
        cur = cur @ step
        T[i] = cur
    return T


def test_01_segment_start_end_coverage():
    for gen in (generate_windows_w1, generate_windows_w2):
        wins = gen(0, 100, 361, scan_stride=2)
        assert wins[0].w_start == 100
        assert wins[-1].w_stop == 361
        cov = set()
        for w in wins:
            cov.update(range(w.w_start, w.w_stop))
        assert cov == set(range(100, 361))


def test_02_windows_never_escape_segment_bounds():
    for gen in (generate_windows_w0, generate_windows_w1, generate_windows_w2):
        for a, b in [(0, 261), (50, 310), (120, 220)]:
            wins = gen(0, a, b, scan_stride=2)
            for w in wins:
                assert a <= w.w_start < w.w_stop <= b
                assert all(a <= f < b for f in w.frame_ids)


def test_03_short_segment_handled_as_single_window():
    w1 = generate_windows_w1(0, 10, 60, max_len=81, scan_stride=2)
    w2 = generate_windows_w2(0, 10, 60, win_size=81, nom_step=60, scan_stride=2)
    assert len(w1) == 1 and w1[0].w_start == 10 and w1[0].w_stop == 60
    assert len(w2) == 1 and w2[0].w_start == 10 and w2[0].w_stop == 60


def test_04_last_window_ends_at_segment_end_uniform_w2():
    wins = generate_windows_w2(0, 0, 261, win_size=81, nom_step=60, scan_stride=2)
    assert len(wins) == 4
    assert [(w.w_start, w.w_stop) for w in wins] == [(0, 81), (60, 141), (120, 201), (180, 261)]


def test_05_scan_stride_parity_consistent():
    wins = generate_windows_w2(0, 15, 290, win_size=81, nom_step=60, scan_stride=2)
    for w in wins:
        assert all((f - 15) % 2 == 0 for f in w.frame_ids)


def test_06_adjacent_overlap_exact_frame_id_match():
    wins = generate_windows_w2(0, 0, 261, win_size=81, nom_step=60, scan_stride=2)
    for a, b in zip(wins[:-1], wins[1:]):
        common = set(a.frame_ids) & set(b.frame_ids)
        assert len(common) >= 10


def test_07_se3_inv_exp_log_roundtrip():
    rng = np.random.default_rng(7)
    for _ in range(10):
        xi = rng.normal(0.0, 0.3, 6)
        T = se3_exp(xi)
        assert np.allclose(T @ se3_inv(T), np.eye(4), atol=1e-12)
        assert np.allclose(se3_log(T), xi, atol=1e-10)


def test_08_synthetic_overlap_transform_recovery():
    T_gt = _synth_traj(120, seed=8)
    delta = se3_exp(np.array([0.02, -0.01, 0.03, 0.15, -0.08, 0.05]))
    w_a = {"spec": WindowSpec(0, 0, 0, 81, tuple(range(0, 81, 2)), 40, 2), "poses_world_lidar": T_gt[0:81:2]}
    w_b = {"spec": WindowSpec(0, 1, 60, 141, tuple(range(60, 120, 2)), 90, 2), "poses_world_lidar": np.array([se3_inv(delta) @ T for T in T_gt[60:120:2]])}
    ov = compute_overlap_consistency(w_a, w_b)
    assert ov is not None and ov["n_common_scans"] == 11
    assert ov["align_rot_res_med_deg"] < 1e-8
    assert ov["align_trans_res_med_m"] < 1e-8
    assert ov["rel_trans_disagree_med_m"] < 1e-8


def test_09_pgo_identity_no_noise_recovery():
    T_gt = _synth_traj(100, seed=9)
    specs = generate_windows_w2(0, 0, 100, win_size=61, nom_step=30, scan_stride=2)
    win_res = [{"spec": sp, "poses_world_lidar": T_gt[list(sp.frame_ids)].copy()} for sp in specs]
    # Perturb initial guess
    T_noisy = T_gt.copy()
    rng = np.random.default_rng(99)
    for i in range(1, 100):
        T_noisy[i] = T_noisy[i] @ se3_exp(rng.normal(0.0, 0.01, 6))
    pgo = solve_segment_pgo(win_res, T_noisy, max_iters=40)
    assert pgo["meta"]["n_cc"] == 1
    assert not pgo["meta"]["used_glim_prior"]
    fids = pgo["frame_ids"]
    max_err = max(float(np.linalg.norm(pgo["T_opt"][k, :3, 3] - T_gt[f, :3, 3])) for k, f in enumerate(fids))
    assert max_err < 1e-4


def test_10_gauge_freedom_and_connectivity():
    T_gt = _synth_traj(140, seed=10)
    specs = generate_windows_w2(0, 0, 140, win_size=81, nom_step=60, scan_stride=2)
    win_res = [{"spec": sp, "poses_world_lidar": T_gt[list(sp.frame_ids)].copy()} for sp in specs]
    pgo = solve_segment_pgo(win_res, T_gt)
    assert pgo["meta"]["gauge_err"] < 1e-12
    assert pgo["meta"]["n_cc"] == 1


def test_11_duplicate_relative_edge_multiplicity_deweighting():
    from exp104_window_and_pgo import _build_pgo_edges
    T_gt = _synth_traj(120, seed=11)
    sp = generate_windows_w2(0, 0, 120, win_size=81, nom_step=60, scan_stride=2)
    win_res = [{"spec": s, "poses_world_lidar": T_gt[list(s.frame_ids)].copy()} for s in sp]
    fids = sorted({f for s in sp for f in s.frame_ids})
    f2n = {f: i for i, f in enumerate(fids)}
    edges, n_cc, _ = _build_pgo_edges(win_res, f2n, T_gt, steps=(1,))
    assert n_cc == 1
    # Sum of squared weights (information) for any duplicated edge must equal a single edge's info!
    by_pair: dict[tuple[int, int], float] = {}
    for e in edges:
        by_pair[(e["i"], e["j"])] = by_pair.get((e["i"], e["j"]), 0.0) + e["inv_sig_t"] ** 2
    target_info = (1.0 / 0.02) ** 2
    for val in by_pair.values():
        assert abs(val - target_info) < 1e-6


def test_12_raw_scan_deduplication_enforced():
    T = np.repeat(np.eye(4)[None], 2, axis=0)
    with pytest.raises(ValueError, match="Duplicate"):
        extract_planes_streaming([0, 0], T, Path("/tmp"))


def test_13_plane_normal_coordinate_transform():
    planes = BALM2Planes(
        voxel_id=np.array([0]),
        centroids=np.array([[10.0, 2.0, -1.5]]),
        normals=np.array([[0.0, 0.0, 1.0]]),
        offsets=np.array([1.5]),
        eigenvalues=np.array([[1e-4, 0.5, 1.0]]),
        thickness_m=np.array([0.01]),
        planarity=np.array([2e-4]),
        n_points=np.array([100]),
        n_scans=np.array([10]),
    )
    T_wa = se3_exp(np.array([0.0, 0.0, 0.2, 5.0, -2.0, 0.1]))
    # Move plane into world then transform back to anchor frame
    c_w = planes.centroids @ T_wa[:3, :3].T + T_wa[:3, 3]
    n_w = planes.normals @ T_wa[:3, :3].T
    pw = BALM2Planes(
        planes.voxel_id, c_w, n_w, -np.einsum("ij,ij->i", n_w, c_w),
        planes.eigenvalues, planes.thickness_m, planes.planarity, planes.n_points, planes.n_scans,
    )
    res = filter_and_classify_planes(pw, T_wa)
    assert np.allclose(res["plane_c"], planes.centroids, atol=1e-10)
    assert np.allclose(res["plane_n"], planes.normals, atol=1e-10)
    assert res["plane_grp"][0] == 0


def test_14_landmark_duplicate_policy_closest_anchor():
    specs = generate_windows_w2(0, 0, 141, win_size=81, nom_step=60, scan_stride=2)
    imgs = {f: {"image_id": f + 1, "R_cw": np.eye(3), "t_cw": np.array([0.0, 0.0, -float(f) * 0.1])} for f in range(141)}
    # Track observed around frames 60..70 (closer to win 1 anchor=100 than win 0 anchor=40? Wait: 65 is 25 from 40, 35 from 100 -> win 0!)
    tr = NS(point_id=777, xyz=np.array([2.0, 0.0, 15.0]), image_ids=[61, 63, 65, 67, 69], error_px=0.5)
    raw_sfm, raw_st = build_sfm_points_for_windows(specs, imgs, [tr], np.array([1.0]), dedup_by_closest_anchor=False)
    ded_sfm, ded_st = build_sfm_points_for_windows(specs, imgs, [tr], np.array([1.0]), dedup_by_closest_anchor=True)
    assert raw_st["raw_win_pt_pairs"] == 2
    assert ded_st["kept_win_pt_pairs"] == 1
    assert len(ded_sfm[0]["sfm_pid"]) == 1 and len(ded_sfm[1]["sfm_pid"]) == 0


def test_15_stride2_interpolation_preserves_opt_nodes():
    T_g = _synth_traj(50, seed=15)
    opt_fids = list(range(0, 50, 2))
    delta = se3_exp(np.array([0.0, 0.0, 0.01, 0.05, 0.0, 0.0]))
    T_opt = np.array([delta @ T_g[f] for f in opt_fids])
    T_out, is_opt = interpolate_segment_poses(opt_fids, T_opt, T_g, 0, 50)
    assert int(np.sum(is_opt)) == len(opt_fids)
    for k, f in enumerate(opt_fids):
        assert np.allclose(T_out[f], T_opt[k], atol=1e-12)
    # Odd frame 1 must match delta @ T_g[1]
    assert np.allclose(T_out[1], delta @ T_g[1], atol=1e-10)


def test_16_robust_se3_mean_is_valid_so3_and_gt_free():
    rng = np.random.default_rng(16)
    base = se3_exp(np.array([0.05, -0.04, 0.08, 1.0, -2.0, 0.5]))
    Ts = np.array([base @ se3_exp(rng.normal(0.0, 0.002, 6)) for _ in range(15)])
    # Inject 1 outlier
    Ts[0] = base @ se3_exp(np.array([0.5, 0.0, 0.0, 5.0, 0.0, 0.0]))
    m = robust_se3_mean(Ts)
    assert abs(np.linalg.det(m[:3, :3]) - 1.0) < 1e-10
    assert np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-10)
    assert np.linalg.norm(m[:3, 3] - base[:3, 3]) < 0.02
