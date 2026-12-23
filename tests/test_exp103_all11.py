#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-100/101/102 All-11 extension and SPADE-EXP-103 (14 tests)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from correct_exp100_eval import assign_segments, eval_pair_rpe
from exp101_cluster_guard import (
    build_window_plane_groups,
    evaluate_cluster_observability,
)
from exp102_joint_ba import (
    BAProblem,
    build_motion_edges,
    build_scale_ref_pairs,
    find_fixed_cameras,
    solve_joint_ba,
)
from exp_all11_common import (
    SUBSETS,
    compute_anchor_rel_distance_bins,
    detect_abnormal_colmap_jumps,
    eval_within_segment_rpe_all_lags,
    infer_segment_anchors,
)


def _rand_se3_seq(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    R = np.empty((n, 3, 3))
    t = np.empty((n, 3))
    for i in range(n):
        R[i] = Rotation.from_euler("xyz", rng.normal(0.0, 0.05, 3)).as_matrix()
        t[i] = np.array([0.0, 0.0, float(i)]) + rng.normal(0.0, 0.02, 3)
    return R, t


def test_01_infer_segment_anchors_gt_free():
    meta = {"n_windows": 3, "boundaries": [0, 100, 250]}
    d = {
        "win_0_seg": np.array([0]), "win_0_anchor": np.array([42]),
        "win_1_seg": np.array([1]), "win_1_anchor": np.array([150]),
        "win_2_seg": np.array([1]), "win_2_anchor": np.array([210]),
    }
    assert infer_segment_anchors(d, meta) == {0: 42, 1: 150}


def test_02_assign_segments_exact_boundaries():
    seg = assign_segments(30, np.array([0, 10, 25, 30]))
    assert np.array_equal(seg[:10], np.zeros(10))
    assert np.array_equal(seg[10:25], np.ones(15))
    assert np.array_equal(seg[25:], np.full(5, 2))


def test_03_within_segment_rpe_excludes_crossing_pairs():
    R_gt, t_gt = _rand_se3_seq(30, seed=1)
    b = np.array([0, 15, 30], dtype=np.int64)
    col_reg = np.ones(30, dtype=bool)
    # Segment 0 scaled by 2.0, Segment 1 scaled by 10.0
    t_raw = t_gt.copy()
    t_raw[:15] /= 2.0
    t_raw[15:] /= 10.0
    res = eval_within_segment_rpe_all_lags(
        R_gt, t_raw, R_gt, t_gt, col_reg, b, per_seg_scales=np.array([2.0, 10.0]), lags=(10,)
    )
    assert res[10]["n_crossing_excluded"] == 10
    assert res[10]["n_within_pairs"] == 10
    assert res[10]["t_rpe_med_m"] < 1e-12


def test_04_p0_multi_matches_p0_global_when_uniform_scale():
    R_gt, t_gt = _rand_se3_seq(25, seed=2)
    b = np.array([0, 12, 25], dtype=np.int64)
    col_reg = np.ones(25, dtype=bool)
    m_glob = eval_within_segment_rpe_all_lags(
        R_gt, t_gt * 3.0, R_gt, t_gt, col_reg, b, per_seg_scales=np.array([1.0 / 3.0, 1.0 / 3.0]), lags=(1, 10)
    )
    m_mult = eval_within_segment_rpe_all_lags(
        R_gt, t_gt, R_gt, t_gt, col_reg, b, per_seg_scales=None, lags=(1, 10)
    )
    assert abs(m_glob[10]["t_rpe_med_m"] - m_mult[10]["t_rpe_med_m"]) < 1e-12


def test_05_eval_pair_rpe_empty_returns_nan():
    R, t = _rand_se3_seq(5, seed=3)
    m = eval_pair_rpe(R, t, R, t, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    assert np.isnan(m["t_rpe_med_m"]) and np.isnan(m["r_rpe_med_deg"])


def test_06_detect_abnormal_colmap_jumps():
    R, t = _rand_se3_seq(10, seed=4)
    t[5] += np.array([0.0, 0.0, 20.0])  # inject 20 m outlier jump
    col_reg = np.ones(10, dtype=bool)
    b = np.array([0, 10], dtype=np.int64)
    audit = detect_abnormal_colmap_jumps(R, t, col_reg, 1.0, b, np.array([1.0]))
    assert audit["n_abnormal_jumps"] == 2
    assert audit["max_step_t_m"] > 15.0


def test_07_anchor_rel_distance_bins_zero_error():
    R_gt, t_gt = _rand_se3_seq(60, seed=5)
    t_gt = np.column_stack([np.zeros(60), np.zeros(60), np.linspace(0.0, 80.0, 60)])
    R_gt = np.broadcast_to(np.eye(3), (60, 3, 3)).copy()
    col_reg = np.ones(60, dtype=bool)
    rows = compute_anchor_rel_distance_bins(R_gt, t_gt, R_gt, t_gt, col_reg, np.array([0, 60]), {0: 0})
    assert sum(r["n_frames"] for r in rows) == 59
    for r in rows:
        assert r["n_frames"] > 0
        assert r["t_err_med_m"] < 1e-12


def test_08_b2_cluster_grouping_gt_free_and_label_agnostic():
    # Two planes on same wall with opposite normal signs and different labels must still merge
    items = [
        {
            "anchor_frame": 0,
            "plane_c": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
            "plane_n": np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
            "plane_grp": np.array([1, 2, 1]),
            "plane_voxel_id": np.array([10, 11, 12]),
        }
    ]
    T_glim = np.eye(4)[None, :, :]
    grp_res = build_window_plane_groups(items, T_glim=T_glim)
    gids = grp_res["mode_groups"]["B2"][0]
    assert gids[0] == gids[1]
    assert gids[2] != gids[0]


def test_09_b2_loo_removes_single_cluster_wallx_axis():
    rng = np.random.default_rng(7)
    n_g, n_wx = 50, 20
    P_c = np.vstack([rng.normal([0, 2, 10], 1.0, (n_g, 3)), rng.normal([5, 0, 12], 0.5, (n_wx, 3))])
    C_p = P_c.copy()
    N_p = np.vstack([np.tile([0.0, 1.0, 0.0], (n_g, 1)), np.tile([1.0, 0.0, 0.0], (n_wx, 1))])
    gids = np.concatenate([np.zeros(n_g, dtype=np.int64), np.ones(n_wx, dtype=np.int64)])
    res = evaluate_cluster_observability(
        P_c, C_p, N_p, gids, np.eye(3), np.zeros(3), c_scale=0.10, mode="B2", eig_thresh=1.0
    )
    assert res["obs_dim_d1"] == 2
    assert res["obs_dim_htt_loo"] == 0  # removing either single cluster drops an axis


def test_10_b2_loo_survives_two_independent_clusters_per_axis():
    rng = np.random.default_rng(8)
    P_c = np.vstack([
        rng.normal([0, 2, 10], 0.5, (20, 3)),
        rng.normal([10, 2, 20], 0.5, (20, 3)),
        rng.normal([5, 0, 10], 0.5, (20, 3)),
        rng.normal([15, 0, 25], 0.5, (20, 3)),
    ])
    N_p = np.vstack([
        np.tile([0.0, 1.0, 0.0], (40, 1)),
        np.tile([1.0, 0.0, 0.0], (40, 1)),
    ])
    gids = np.repeat(np.arange(4, dtype=np.int64), 20)
    res = evaluate_cluster_observability(
        P_c, P_c.copy(), N_p, gids, np.eye(3), np.zeros(3), c_scale=0.10, mode="B2", eig_thresh=1.0
    )
    assert res["obs_dim_d1"] == 2
    assert res["obs_dim_htt_loo"] == 2


def test_11_ba_connected_components_motion_bridges_gap():
    # Two visual-only components (0,1) and (2,3); motion edge (1,2) bridges them
    obs_cam = np.array([0, 1, 2, 3], dtype=np.int64)
    obs_pt = np.array([0, 0, 1, 1], dtype=np.int64)
    fixed_v1, cc_v1, disc_v1 = find_fixed_cameras(4, obs_cam, obs_pt, 0, None)
    assert cc_v1 == 2 and disc_v1 == 2

    T_glim = np.broadcast_to(np.eye(4), (4, 4, 4)).copy()
    for i in range(4):
        T_glim[i, 2, 3] = float(i)
    motion = build_motion_edges(T_glim, np.eye(4), np.ones(4, dtype=bool), lags=(1,))
    fixed_v3, cc_v3, disc_v3 = find_fixed_cameras(4, obs_cam, obs_pt, 0, motion)
    assert cc_v3 == 1 and disc_v3 == 0 and 0 in fixed_v3


def test_12_ba_v1_and_v3_reduce_synthetic_cost():
    rng = np.random.default_rng(12)
    K = np.array([[700.0, 0.0, 600.0], [0.0, 700.0, 180.0], [0.0, 0.0, 1.0]])
    n_cam = 5
    R_gt = np.broadcast_to(np.eye(3), (n_cam, 3, 3)).copy()
    t_gt = np.array([[0.0, 0.0, -float(i)] for i in range(n_cam)])
    P_gt = rng.uniform([-3, -2, 8], [3, 2, 20], (25, 3))
    obs_cam, obs_pt, obs_uv = [], [], []
    for ci in range(n_cam):
        pc = P_gt + t_gt[ci]
        u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
        v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        for pi in range(len(P_gt)):
            obs_cam.append(ci)
            obs_pt.append(pi)
            obs_uv.append([u[pi], v[pi]])
    obs_cam = np.array(obs_cam, dtype=np.int64)
    obs_pt = np.array(obs_pt, dtype=np.int64)
    obs_uv = np.array(obs_uv, dtype=np.float64)
    # Perturb points & poses slightly
    t_init = t_gt.copy()
    t_init[1:] += rng.normal(0.0, 0.05, (n_cam - 1, 3))
    P_init = P_gt + rng.normal(0.0, 0.1, P_gt.shape)
    T_glim = np.broadcast_to(np.eye(4), (n_cam, 4, 4)).copy()
    for i in range(n_cam):
        T_glim[i, 2, 3] = float(i)
    si, sj, L_init, sig_s = build_scale_ref_pairs(R_gt, t_gt, np.ones(n_cam, dtype=bool), lag=1)
    motion = build_motion_edges(T_glim, np.eye(4), np.ones(n_cam, dtype=bool), lags=(1,))
    fixed, cc, disc = find_fixed_cameras(n_cam, obs_cam, obs_pt, 0, motion)
    prob = BAProblem(
        K=K, R_init=R_gt.copy(), t_init=t_init, P_init=P_init,
        obs_cam=obs_cam, obs_pt=obs_pt, obs_uv=obs_uv,
        scale_i=si, scale_j=sj, L_init=L_init, sigma_scale=sig_s,
        anchor_local=0, fixed_cams=fixed, motion=motion, condition="V3",
        n_cc_total=cc, n_disconnected_fixed=disc,
    )
    res = solve_joint_ba(prob, max_iters=15)
    assert res.final_cost < res.init_cost
    assert res.history[-1]["r_vis_px_med"] < 0.05


def test_13_subsets_exact_membership():
    assert len(SUBSETS["All 11"]) == 11
    assert len(SUBSETS["Non-Hwy 10"]) == 10 and "01" not in SUBSETS["Non-Hwy 10"]
    assert len(SUBSETS["Normal 9"]) == 9 and "01" not in SUBSETS["Normal 9"] and "04" not in SUBSETS["Normal 9"]
    assert len(SUBSETS["Urban 8"]) == 8 and "03" not in SUBSETS["Urban 8"]


def test_14_factorial_effect_identity():
    # Verify exact 2x2 algebraic identity: Δ_BA|G - Δ_BA|D1 == Δ_G|BA - Δ_G|Orig == Δ_int
    c0, c1, c2, c3 = 18.75, 26.83, 1.55, 4.10
    d_ba_d1 = c1 - c0
    d_ba_g = c3 - c2
    d_g_orig = c2 - c0
    d_g_ba = c3 - c1
    d_ba_main = 0.5 * (d_ba_d1 + d_ba_g)
    d_g_main = 0.5 * (d_g_orig + d_g_ba)
    d_int = (c3 - c2) - (c1 - c0)
    assert abs((d_ba_g - d_ba_d1) - d_int) < 1e-12
    assert abs((d_g_ba - d_g_orig) - d_int) < 1e-12
    assert abs((c3 - c0) - (d_ba_main + d_g_main)) < 1e-12
