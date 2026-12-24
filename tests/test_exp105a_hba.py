#!/usr/bin/env python3
"""18 required unit tests for SPADE-EXP-105A HBA trajectory evaluation."""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_exp105a_hba_trajectory import (
    DEFAULT_HBA_DIR,
    EXP104B_DIR,
    _check_exp104b_regression,
    check_runner_excludes_gt,
    compute_cache_fingerprint,
    compute_hba_layer_plan,
    eval_rpe_by_frame_id_lag,
    file_sha256,
    load_hba_trajectory,
    pose_row_to_se3,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    run_evaluation,
    se3_to_pose_row,
    validate_hba_frame_alignment,
    verify_cache_fingerprint,
)
from exp104_map_and_calib import KITTI, load_gt_lidar_poses
from exp104_window_and_pgo import se3_inv, so3_log
from exp104b_metrics import (
    eval_anchor_relative,
    eval_ate_se3,
    se3_umeyama_align,
)
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar


def _make_curved_traj(n: int = 40) -> np.ndarray:
    T = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    t = np.linspace(0.0, 2.0, n)
    for i in range(n):
        yaw = 0.4 * np.sin(t[i])
        pitch = 0.05 * np.cos(2.0 * t[i])
        roll = 0.02 * np.sin(3.0 * t[i])
        T[i, :3, :3] = Rotation.from_euler("zyx", [yaw, pitch, roll]).as_matrix()
        T[i, :3, 3] = [12.0 * t[i], 3.5 * np.sin(1.4 * t[i]), 0.9 * np.cos(1.6 * t[i])]
    return T


def _apply_global(T_arr: np.ndarray, T_g: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njk->nik", T_g, T_arr)


# 1) Identity ATE/RPE = 0
def test_01_identity_ate_and_rpe_zero() -> None:
    T = _make_curved_traj(30)
    ate = eval_ate_se3(T, T)
    assert ate["ate_t_rmse_cm"] < 1e-10
    assert ate["ate_r_rmse_deg"] < 1e-10
    d = {i: T[i] for i in range(len(T))}
    rpe = eval_rpe_by_frame_id_lag(d, T, list(range(len(T))), lags=(1, 2, 5, 10))
    for lg in (1, 2, 5, 10):
        assert rpe[lg]["n_pairs"] == len(T) - lg
        assert rpe[lg]["rpe_t_rmse_cm"] < 1e-10
        assert rpe[lg]["rpe_r_rmse_deg"] < 1e-10


# 2) Known rigid SE(3) Umeyama ATE = 0
def test_02_known_rigid_se3_umeyama_ate_zero() -> None:
    T = _make_curved_traj(40)
    T_g = np.eye(4)
    T_g[:3, :3] = Rotation.from_euler("zyx", [1.8, -0.35, 0.62]).as_matrix()
    T_g[:3, 3] = [-85.2, 41.7, 9.3]
    res = eval_ate_se3(_apply_global(T, T_g), T)
    assert res["ate_t_rmse_cm"] < 1e-9
    assert res["ate_r_rmse_deg"] < 1e-9


# 3) Known scale perturbation gives non-zero SE(3) ATE
def test_03_scale_perturbation_nonzero_se3_ate() -> None:
    T = _make_curved_traj(40)
    Ts = T.copy()
    Ts[:, :3, 3] *= 1.08
    res = eval_ate_se3(Ts, T)
    assert res["ate_t_rmse_cm"] > 15.0


# 4) Reflection prevented (det(R) = +1)
def test_04_reflection_prevented() -> None:
    T = _make_curved_traj(40)
    P_gt = T[:, :3, 3]
    P_ref = P_gt.copy()
    P_ref[:, 1] *= -1.0
    T_al, diag = se3_umeyama_align(P_ref, P_gt)
    assert np.isclose(np.linalg.det(T_al[:3, :3]), 1.0, atol=1e-10)
    assert np.isclose(diag["det_R_align"], 1.0, atol=1e-10)


# 5) Known translation perturbation recovered
def test_05_known_translation_perturbation_recovered() -> None:
    T = _make_curved_traj(30)
    delta_m = np.array([0.35, -0.20, 0.10], dtype=np.float64)
    T_est = T.copy()
    # Apply known constant forward/lat/vert relative offset on step 0->1 only
    dT = np.eye(4)
    dT[:3, 3] = delta_m
    T_est[1:] = np.einsum("ij,njk->nik", T[1] @ dT @ se3_inv(T[1]), T[1:])
    d_est = {i: T_est[i] for i in range(len(T))}
    rpe = eval_rpe_by_frame_id_lag(d_est, T, list(range(len(T))), lags=(1,))[1]
    assert abs(rpe["rpe_t_max_cm"] - float(np.linalg.norm(delta_m) * 100.0)) < 1e-6


# 6) SO(3) geodesic rotation error accuracy
def test_06_so3_geodesic_rotation_error_accuracy() -> None:
    for deg in (0.0, 0.5, 5.0, 35.0, 120.0):
        R_gt = Rotation.from_euler("xyz", [0.3, -0.2, 0.9]).as_matrix()
        axis = np.array([1.0, -2.0, 0.5])
        axis /= np.linalg.norm(axis)
        R_err = Rotation.from_rotvec(axis * math.radians(deg)).as_matrix()
        R_est = R_gt @ R_err
        got = math.degrees(float(np.linalg.norm(so3_log(R_gt.T @ R_est))))
        assert abs(got - deg) < 1e-9


# 7) KITTI GT Cam0 -> LiDAR round-trip
def test_07_kitti_gt_cam0_to_lidar_round_trip() -> None:
    calib_path = KITTI / "data_odometry_calib/sequences/04/calib.txt"
    poses_path = KITTI / "data_odometry_poses/poses/04.txt"
    if not (calib_path.is_file() and poses_path.is_file()):
        pytest.skip("KITTI seq 04 data not available")
    T_c0_l = kitti_gt_camera_lidar(calib_path, 0)
    T_l_c0 = se3_inv(T_c0_l)
    raw = np.loadtxt(poses_path, dtype=np.float64, ndmin=2)
    T_w_c0 = np.eye(4)
    T_w_c0[:3, :] = raw[10].reshape(3, 4)
    T_w_l = load_gt_lidar_poses("04")[10]
    recovered_c0 = T_w_l @ T_l_c0
    assert np.allclose(recovered_c0[:3, 3], T_w_c0[:3, 3], atol=1e-9)
    rot_err_deg = math.degrees(float(np.linalg.norm(so3_log(T_w_c0[:3, :3].T @ recovered_c0[:3, :3]))))
    assert rot_err_deg < 1e-8


# 8) GLIM -> HBA pose (xyzw <-> wxyz) round-trip
def test_08_glim_hba_pose_round_trip() -> None:
    T = _make_curved_traj(1)[0]
    row_xyzw = se3_to_pose_row(T, timestamp_s=12.345)
    q_wxyz = quat_xyzw_to_wxyz(row_xyzw[4:8])
    q_xyzw_back = quat_wxyz_to_xyzw(q_wxyz)
    row_back = np.concatenate([row_xyzw[:4], q_xyzw_back])
    T_back = pose_row_to_se3(row_back)
    assert np.allclose(T_back, T, atol=1e-10)
    assert np.isclose(row_back[0], 12.345, atol=1e-12)


# 9) Quaternion xyzw / wxyz conversion check
def test_09_quat_xyzw_wxyz_conversion() -> None:
    q_xyzw = np.array([0.1, -0.2, 0.3, 0.92736185], dtype=np.float64)
    q_wxyz = quat_xyzw_to_wxyz(q_xyzw)
    assert np.allclose(q_wxyz, [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    assert np.allclose(quat_wxyz_to_xyzw(q_wxyz), q_xyzw)
    with pytest.raises(ValueError):
        quat_xyzw_to_wxyz([1.0, 0.0, 0.0])


# 10) KITTI Frame ID & Timestamp alignment check
def test_10_kitti_frame_id_timestamp_alignment() -> None:
    times = np.arange(0.0, 5.0, 0.1, dtype=np.float64)
    fids = [0, 1, 2, 5, 10, 49]
    ts_glim = times[fids] + 1.0
    ok_res = validate_hba_frame_alignment(fids, ts_glim, times, time_offset_s=1.0, max_dt_ms=0.5)
    assert ok_res["ok"] is True
    assert ok_res["max_dt_ms"] < 1e-9

    # Bad order
    bad_ord = validate_hba_frame_alignment([0, 2, 1], times[[0, 2, 1]] + 1.0, times)
    assert bad_ord["ok"] is False
    assert bad_ord["is_strictly_ascending"] is False

    # Bad timestamp shift (50 ms)
    bad_ts = validate_hba_frame_alignment(fids, ts_glim + 0.05, times, time_offset_s=1.0, max_dt_ms=1.0)
    assert bad_ts["ok"] is False
    assert bad_ts["max_dt_ms"] > 49.0


# 11) Lag calculation with missing frames (by Frame ID difference, NOT array index)
def test_11_lag_by_frame_id_with_missing_frames() -> None:
    T = _make_curved_traj(20)
    # Remove frame 4 -> array indices shift, so (3, 5) has Frame ID lag=2, NOT (3, 6)
    present_fids = [f for f in range(20) if f != 4]
    d = {f: T[f] for f in present_fids}
    rpe = eval_rpe_by_frame_id_lag(d, T, present_fids, lags=(1, 2))
    # lag=1 misses (3,4) and (4,5) -> 19 - 2 = 17 pairs
    assert rpe[1]["n_pairs"] == 17
    # lag=2 misses (2,4) and (4,6) -> 18 - 2 = 16 pairs
    assert rpe[2]["n_pairs"] == 16


# 12) Anchor-relative error calculation (no extra Umeyama)
def test_12_anchor_relative_no_extra_umeyama() -> None:
    T = _make_curved_traj(21)
    T_est = T.copy()
    # Apply global rigid offset — anchor-relative must be invariant
    Tg = np.eye(4)
    Tg[:3, :3] = Rotation.from_euler("zyx", [0.9, -0.1, 0.2]).as_matrix()
    Tg[:3, 3] = [100.0, -50.0, 12.0]
    # Add a known 0.25 m error strictly at frame 15 relative to anchor 10
    T_est[15, :3, 3] += T_est[15, :3, :3] @ np.array([0.25, 0.0, 0.0])
    d1 = {i: T_est[i] for i in range(21)}
    d2 = {i: Tg @ T_est[i] for i in range(21)}
    r1, pf1 = eval_anchor_relative(d1, T, 10, list(range(21)))
    r2, _ = eval_anchor_relative(d2, T, 10, list(range(21)))
    assert abs(r1["anc_t_rmse_cm"] - r2["anc_t_rmse_cm"]) < 1e-9
    f15 = [x for x in pf1 if x["fid"] == 15][0]
    # No Umeyama absorbed the 25 cm single-frame offset!
    assert abs(f15["e_t_cm"] - 25.0) < 1e-6


# 13) HBA output frame count & ordering check (synthetic + real if present)
def test_13_hba_output_frame_count_and_ordering(tmp_path: Path) -> None:
    T = _make_curved_traj(12)
    syn_dir = tmp_path / "syn_seq"
    syn_dir.mkdir()
    lines = []
    fid_lines = ["row_idx,frame_id,timestamp_s"]
    for i in range(len(T)):
        row = se3_to_pose_row(T[i], timestamp_s=1.0 + 0.1 * i)
        lines.append(" ".join(f"{v:.12g}" for v in row))
        fid_lines.append(f"{i},{i},{1.0 + 0.1 * i:.6f}")
    (syn_dir / "odom_lidar_hba.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (syn_dir / "frame_ids.csv").write_text("\n".join(fid_lines) + "\n", encoding="utf-8")
    (syn_dir / "pose_metadata.json").write_text(json.dumps({"valid": True}), encoding="utf-8")

    poses, ts, meta = load_hba_trajectory(syn_dir)
    assert len(poses) == 12
    assert len(ts) == 12
    assert meta["_frame_ids"] == list(range(12))

    # Corrupt row count -> must raise
    (syn_dir / "frame_ids.csv").write_text("\n".join(fid_lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hba_trajectory(syn_dir)

    # Also validate actual Seq 04 output if Agent A already produced it
    real_04 = DEFAULT_HBA_DIR / "04"
    if (real_04 / "odom_lidar_hba.txt").is_file():
        p04, ts04, m04 = load_hba_trajectory(real_04)
        assert len(p04) == len(ts04) > 0
        assert m04["_frame_ids"] == sorted(m04["_frame_ids"])


# 14) Short-sequence layer / tail window arithmetic check (Seq 04 = 261 frames)
def test_14_short_sequence_layer_tail_arithmetic() -> None:
    plan = compute_hba_layer_plan(261, win_size=10, gap=5)
    assert plan[0]["n_in"] == 261
    # (261 - 10) // 5 + 1 = 51 full windows covering [0..259], tail frame 260 left -> +1 = 52
    assert plan[0]["n_tail_rem"] == 1
    assert plan[0]["n_windows"] == 52
    # Must strictly shrink each layer and terminate at <= 10 / 1 window
    for a, b in zip(plan[:-1], plan[1:]):
        assert b["n_in"] < a["n_in"]
    assert plan[-1]["n_windows"] == 1


# 15) Exact EXP-104B L0/L1/L2 regression check
def test_15_exp104b_exact_regression(tmp_path: Path) -> None:
    ref_json = EXP104B_DIR / "exp104b_summary.json"
    if not ref_json.is_file():
        pytest.skip("EXP-104B summary JSON not found")
    summary = run_evaluation(
        baseline_only=True,
        out_dir=tmp_path / "exp105a_reg",
        trace_path=tmp_path / "traces.json",
        n_boot=200,
    )
    reg = summary["exp104b_regression_check"]
    assert reg["ok"] is True, f"Regression failed: {reg['failed'][:3]}"
    assert reg["max_abs_err"] < 1e-6


# 16) GT excluded from HBA runner inputs check
def test_16_gt_excluded_from_hba_runner_inputs(tmp_path: Path) -> None:
    good_runner = tmp_path / "good_runner.py"
    good_runner.write_text("# comment mentioning data_odometry_poses is ok\nx = 'odom_lidar.txt'\n", encoding="utf-8")
    assert check_runner_excludes_gt(good_runner)["ok"] is True

    bad_runner = tmp_path / "bad_runner.py"
    bad_runner.write_text("gt = load_gt_lidar_poses('04')\n", encoding="utf-8")
    bad_res = check_runner_excludes_gt(bad_runner)
    assert bad_res["ok"] is False
    assert "load_gt_lidar_poses" in bad_res["forbidden_hits"]

    # Also check any real HBA runner scripts currently present under scripts/experiments/
    for p in sorted((ROOT / "scripts/experiments").glob("*hba*.py")):
        if p.name in ("eval_exp105a_hba_trajectory.py", "plot_exp105a_hba.py"):
            continue
        assert check_runner_excludes_gt(p)["ok"] is True, f"GT leak detected in {p}"


# 17) Original GLIM trajectory file immutability check
def test_17_original_glim_trajectory_immutability(tmp_path: Path) -> None:
    glim_04 = Path("~/PROJECT/glim/batch64_times/result_kitti04_64/odom_lidar.txt").expanduser()
    if not glim_04.is_file():
        pytest.skip("Original GLIM seq 04 trajectory not found")
    h_before = file_sha256(glim_04)
    # Copy to temp & load via pose_row_to_se3
    raw = np.loadtxt(glim_04, dtype=np.float64, ndmin=2)
    assert raw.shape == (261, 8)
    _ = pose_row_to_se3(raw[0])
    h_after = file_sha256(glim_04)
    assert h_before == h_after

    # Also verify write-hash helper detects mutation on a temp copy
    tmp_copy = tmp_path / "odom_lidar_copy.txt"
    shutil.copy2(glim_04, tmp_copy)
    assert file_sha256(tmp_copy) == h_before
    tmp_copy.write_text(tmp_copy.read_text(encoding="utf-8") + "99 0 0 0 0 0 0 1\n", encoding="utf-8")
    assert file_sha256(tmp_copy) != h_before


# 18) Cache fingerprint mismatch detection test
def test_18_cache_fingerprint_mismatch_detection() -> None:
    T = _make_curved_traj(10)
    fids = list(range(10))
    params_a = {"win_size": 10, "gap": 5, "voxel_size": 2.0}
    params_b = {"win_size": 10, "gap": 6, "voxel_size": 2.0}
    fp_a = compute_cache_fingerprint(fids, T, params_a)
    fp_b = compute_cache_fingerprint(fids, T, params_b)
    assert fp_a != fp_b
    assert verify_cache_fingerprint({"fingerprint": fp_a}, fp_a) is True
    assert verify_cache_fingerprint({"fingerprint": fp_a}, fp_b) is False
    # Perturb pose slightly -> fingerprint must change
    T_mod = T.copy()
    T_mod[3, 0, 3] += 1e-4
    assert compute_cache_fingerprint(fids, T_mod, params_a) != fp_a
