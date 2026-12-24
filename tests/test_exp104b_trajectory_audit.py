#!/usr/bin/env python3
"""12 required unit tests for SPADE-EXP-104B fair LiDAR trajectory evaluation."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_map_and_calib import load_gt_lidar_poses
from exp104_window_and_pgo import se3_inv
from exp104b_metrics import (
    common_frame_intersection,
    detect_pose_jumps,
    eval_anchor_relative,
    eval_ate_se3,
    eval_common_pair_rpe,
    se3_umeyama_align,
)


def _make_curved_traj(n: int = 40) -> np.ndarray:
    T = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    t = np.linspace(0.0, 2.0, n)
    for i in range(n):
        yaw = 0.4 * np.sin(t[i])
        pitch = 0.05 * np.cos(2.0 * t[i])
        T[i, :3, :3] = Rotation.from_euler("zyx", [yaw, pitch, 0.02 * np.sin(3 * t[i])]).as_matrix()
        T[i, :3, 3] = [10.0 * t[i], 3.0 * np.sin(1.3 * t[i]), 0.8 * np.cos(1.7 * t[i])]
    return T


def _apply_global(T_arr: np.ndarray, T_g: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njk->nik", T_g, T_arr)


def test_01_identity_ate_zero() -> None:
    T = _make_curved_traj()
    res = eval_ate_se3(T, T)
    assert res["ate_t_rmse_cm"] < 1e-10
    assert res["ate_r_rmse_deg"] < 1e-10
    assert not res["is_degenerate"]


def test_02_pure_translation_removed() -> None:
    T = _make_curved_traj()
    Tg = np.eye(4)
    Tg[:3, 3] = [12.3, -45.6, 7.8]
    res = eval_ate_se3(_apply_global(T, Tg), T)
    assert res["ate_t_rmse_cm"] < 1e-9
    assert res["ate_r_rmse_deg"] < 1e-9


def test_03_pure_rotation_removed() -> None:
    T = _make_curved_traj()
    Tg = np.eye(4)
    Tg[:3, :3] = Rotation.from_euler("xyz", [0.4, -0.7, 1.2]).as_matrix()
    res = eval_ate_se3(_apply_global(T, Tg), T)
    assert res["ate_t_rmse_cm"] < 1e-9
    assert res["ate_r_rmse_deg"] < 1e-9


def test_04_combined_se3_removed() -> None:
    T = _make_curved_traj()
    Tg = np.eye(4)
    Tg[:3, :3] = Rotation.from_euler("zyx", [2.1, -0.3, 0.5]).as_matrix()
    Tg[:3, 3] = [-100.0, 42.5, 3.1]
    res = eval_ate_se3(_apply_global(T, Tg), T)
    assert res["ate_t_rmse_cm"] < 1e-9
    assert res["ate_r_rmse_deg"] < 1e-9


def test_05_scale_error_remains() -> None:
    T = _make_curved_traj()
    Ts = T.copy()
    Ts[:, :3, 3] *= 1.05  # 5% scale error
    res = eval_ate_se3(Ts, T)
    # Fixed scale=1 alignment must NOT absorb the 5% scale error
    assert res["ate_t_rmse_cm"] > 10.0


def test_06_reflection_prevented() -> None:
    T = _make_curved_traj()
    P_gt = T[:, :3, 3]
    P_mir = P_gt.copy()
    P_mir[:, 2] *= -1.0  # mirror Z
    T_align, diag = se3_umeyama_align(P_mir, P_gt)
    assert np.isclose(np.linalg.det(T_align[:3, :3]), 1.0, atol=1e-10)
    assert np.isclose(diag["det_R_align"], 1.0, atol=1e-10)


def test_07_anchor_relative_global_invariance() -> None:
    T = _make_curved_traj()
    Tg = np.eye(4)
    Tg[:3, :3] = Rotation.from_euler("zyx", [-1.3, 0.2, 0.4]).as_matrix()
    Tg[:3, 3] = [55.0, -18.0, 4.0]
    T_est = T.copy()
    T_est[:, :3, 3] += np.linspace(0.0, 0.1, len(T))[:, None] * np.array([1.0, -0.5, 0.2])
    d1 = {i: T_est[i] for i in range(len(T))}
    d2 = {i: Tg @ T_est[i] for i in range(len(T))}
    fids = list(range(len(T)))
    r1, _ = eval_anchor_relative(d1, T, 20, fids)
    r2, _ = eval_anchor_relative(d2, T, 20, fids)
    assert abs(r1["anc_t_rmse_cm"] - r2["anc_t_rmse_cm"]) < 1e-9
    assert abs(r1["anc_r_rmse_deg"] - r2["anc_r_rmse_deg"]) < 1e-9


def test_08_rpe_global_invariance() -> None:
    T = _make_curved_traj()
    Tg = np.eye(4)
    Tg[:3, :3] = Rotation.from_euler("xyz", [0.8, 0.1, -2.0]).as_matrix()
    Tg[:3, 3] = [-30.0, 90.0, -5.0]
    T_est = T.copy()
    T_est[:, :3, 3] += 0.03 * np.sin(np.arange(len(T)))[:, None]
    d1 = {i: T_est[i] for i in range(len(T))}
    d2 = {i: Tg @ T_est[i] for i in range(len(T))}
    pairs = {2: [(i, i + 2) for i in range(0, len(T) - 2, 2)]}
    r1 = eval_common_pair_rpe(d1, T, pairs)[2]
    r2 = eval_common_pair_rpe(d2, T, pairs)[2]
    assert abs(r1["rpe_t_rmse_cm"] - r2["rpe_t_rmse_cm"]) < 1e-9
    assert abs(r1["rpe_r_rmse_deg"] - r2["rpe_r_rmse_deg"]) < 1e-9


def test_09_straight_line_rank_deficiency() -> None:
    T = np.repeat(np.eye(4, dtype=np.float64)[None], 41, axis=0)
    T[:, 0, 3] = np.linspace(0.0, 40.0, 41)
    res = eval_ate_se3(T, T)
    assert res["numerical_rank"] == 1
    assert res["s2_over_s1"] < 1e-10
    assert res["is_degenerate"] is True


def test_10_common_frame_id_intersection() -> None:
    I = np.eye(4)
    d0 = {0: I, 2: I, 4: I, 6: I}
    d1 = {2: I, 4: I, 6: I, 8: I}
    d2 = {0: I, 2: I, 4: np.full((4, 4), np.nan), 6: I}
    inter = common_frame_intersection([d0, d1, d2], requested_fids=[0, 2, 4, 6, 8])
    assert inter == [2, 6]


def test_11_synthetic_pose_jump_detection() -> None:
    T = _make_curved_traj(21)
    T_est = T.copy()
    # Inject a 1.5 m jump from frame 10 onward
    T_est[10:, 0, 3] += 1.5
    d = {i: T_est[i] for i in range(0, 21, 2)}
    jumps = detect_pose_jumps(d, T, list(d.keys()), lag=2, thresh_t_m=0.5, thresh_r_deg=2.0)
    assert len(jumps) == 1
    assert jumps[0]["fi"] == 8 and jumps[0]["fj"] == 10
    assert jumps[0]["e_t_m"] > 1.0


def test_12_regression_against_exp104_rpe() -> None:
    csv_path = ROOT / "results/exp104_overlapping_balm2_20261224/lidar_pose_quality.csv"
    base_npz = Path("/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/all11_cache/seq_04_base.npz")
    if not (csv_path.is_file() and base_npz.is_file()):
        pytest.skip("EXP-104 cache/CSV not available in this environment")
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    ref = [r for r in rows if r["seq"] == "04" and r["seg_id"] == "0" and r["method"] == "W5_GLIM64" and int(r["lag_frames"]) == 10][0]
    z = np.load(base_npz)
    T_glim = z["T_glim"]
    a, b = int(z["boundaries"][0]), int(z["boundaries"][1])
    T_gt = load_gt_lidar_poses("04")
    # W2 segment grid starts at a with stride 2
    grid = list(range(a, b, 2))
    d = {f: T_glim[f] for f in grid}
    pairs = {10: [(f, f + 10) for f in grid if (f + 10) in d]}
    res = eval_common_pair_rpe(d, T_gt, pairs)[10]
    assert res["n_pairs"] == int(ref["n_pairs"])
    assert abs(res["rpe_t_med_cm"] - float(ref["t_med_cm"])) < 1e-3
    assert abs(res["rpe_r_med_deg"] - float(ref["r_med_deg"])) < 1e-4
