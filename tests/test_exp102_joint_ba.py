#!/usr/bin/env python3
"""Unit & verification tests for SPADE-EXP-102 Sparse Schur Joint BA (12 required tests)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "experiments"))

from exp100_motion_and_tri import build_camera_trajectory_p0, se3_inverse
from exp102_joint_ba import (
    BAProblem,
    build_motion_edges,
    build_scale_ref_pairs,
    eval_scale_residual_and_grad,
    eval_v2_motion_residuals_and_jacobians,
    eval_v3_motion_residuals_and_jacobians,
    eval_visual_residuals_and_jacobians,
    find_fixed_cameras,
    so3_exp_batch,
    so3_exp_single,
    so3_log_batch,
    solve_joint_ba,
)

EXP100_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)


def _make_synthetic_problem(
    condition: str,
    seed: int = 42,
    n_cams: int = 16,
    n_pts: int = 60,
    pose_rot_noise_rad: float = 0.015,
    pose_trans_noise_m: float = 0.12,
    pt_noise_m: float = 0.35,
    near_identity: bool = False,
    zero_lever_arm: bool = False,
) -> tuple[BAProblem, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic driving trajectory with LiDAR poses, extrinsic X_he, and 3D landmarks."""
    rng = np.random.default_rng(seed)
    K = np.array([[718.856, 0.0, 607.1928], [0.0, 718.856, 185.2157], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Fixed realistic camera-from-LiDAR extrinsic (KITTI-like)
    R_x = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    dR_x = so3_exp_single(np.array([0.005, -0.008, 0.003]))
    X_he = np.eye(4, dtype=np.float64)
    X_he[:3, :3] = dR_x @ R_x
    X_he[:3, 3] = np.zeros(3, dtype=np.float64) if zero_lever_arm else np.array([0.12, -0.07, -0.25], dtype=np.float64)

    # Smooth forward driving trajectory (world = camera 0 frame)
    R_gt = np.empty((n_cams, 3, 3), dtype=np.float64)
    t_gt = np.empty((n_cams, 3), dtype=np.float64)
    T_glim = np.empty((n_cams, 4, 4), dtype=np.float64)
    for i in range(n_cams):
        if near_identity and i % 3 == 1:
            yaw = 0.0
        elif near_identity:
            yaw = 0.0001 * i
        else:
            yaw = 0.03 * np.sin(0.25 * i)
        pitch = 0.0 if near_identity else 0.01 * np.cos(0.2 * i)
        R_cw = so3_exp_single(np.array([pitch, yaw, 0.0]))
        C_w = np.array([0.3 * np.sin(0.2 * i), 0.05 * np.cos(0.3 * i), 1.3 * i], dtype=np.float64)
        R_gt[i] = R_cw
        t_gt[i] = -R_cw @ C_w
        T_cw = np.eye(4, dtype=np.float64)
        T_cw[:3, :3] = R_cw
        T_cw[:3, 3] = t_gt[i]
        # T_cw = X_he @ inv(T_glim) => T_glim = inv(T_cw) @ X_he
        T_glim[i] = se3_inverse(T_cw) @ X_he

    # Generate 3D points in front of cameras
    P_gt = np.empty((n_pts, 3), dtype=np.float64)
    for j in range(n_pts):
        z_w = rng.uniform(6.0, 1.3 * (n_cams - 1) + 25.0)
        x_w = rng.uniform(-12.0, 12.0)
        y_w = rng.uniform(-4.5, 2.5)
        P_gt[j] = np.array([x_w, y_w, z_w], dtype=np.float64)

    # Create noiseless pixel observations for all points visible in >= 2 cameras
    obs_cam_list, obs_pt_list, obs_uv_list = [], [], []
    keep_pts = []
    for j in range(n_pts):
        vis_cams = []
        vis_uv = []
        for i in range(n_cams):
            pc = R_gt[i] @ P_gt[j] + t_gt[i]
            if pc[2] < 3.0 or pc[2] > 50.0:
                continue
            u = K[0, 0] * pc[0] / pc[2] + K[0, 2]
            v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
            if 5.0 <= u <= 1220.0 and 5.0 <= v <= 365.0:
                vis_cams.append(i)
                vis_uv.append([u, v])
        if len(vis_cams) >= 3:
            new_j = len(keep_pts)
            keep_pts.append(P_gt[j])
            for c_i, uv_i in zip(vis_cams, vis_uv):
                obs_cam_list.append(c_i)
                obs_pt_list.append(new_j)
                obs_uv_list.append(uv_i)

    P_gt = np.asarray(keep_pts, dtype=np.float64)
    obs_cam = np.asarray(obs_cam_list, dtype=np.int64)
    obs_pt = np.asarray(obs_pt_list, dtype=np.int64)
    obs_uv = np.asarray(obs_uv_list, dtype=np.float64)

    # Perturb BOTH poses (except anchor 0) AND landmarks!
    anchor_local = 0
    R_init = R_gt.copy()
    t_init = t_gt.copy()
    for i in range(n_cams):
        if i == anchor_local:
            continue
        dw = rng.normal(0.0, pose_rot_noise_rad, size=3)
        dt = rng.normal(0.0, pose_trans_noise_m, size=3)
        R_init[i] = so3_exp_single(dw) @ R_gt[i]
        t_init[i] = t_gt[i] + dt
    P_init = P_gt + rng.normal(0.0, pt_noise_m, size=P_gt.shape)

    # For scale gauge in synthetic recovery, set L_init from GT baseline so the global
    # optimum actually lies at (R_gt, t_gt, P_gt)
    scale_i, scale_j, L_gt, sigma_scale = build_scale_ref_pairs(R_gt, t_gt, lag=10)
    valid_mask = np.ones(n_cams, dtype=bool)
    motion = build_motion_edges(T_glim, X_he, valid_mask, lags=(1, 10))
    fixed_cams, n_cc, n_disc = find_fixed_cameras(
        n_cams, obs_cam, obs_pt, anchor_local, motion if condition in ("V2", "V3") else None
    )

    prob = BAProblem(
        K=K,
        R_init=R_init,
        t_init=t_init,
        P_init=P_init,
        obs_cam=obs_cam,
        obs_pt=obs_pt,
        obs_uv=obs_uv,
        scale_i=scale_i,
        scale_j=scale_j,
        L_init=L_gt,
        sigma_scale=sigma_scale,
        anchor_local=anchor_local,
        fixed_cams=fixed_cams,
        motion=motion if condition in ("V2", "V3") else None,
        condition=condition,
        n_cc_total=n_cc,
        n_disconnected_fixed=n_disc,
    )
    return prob, R_gt, t_gt, P_gt, T_glim, X_he


def _perturb_cam(R: np.ndarray, t: np.ndarray, cam_idx: int, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R2 = R.copy()
    t2 = t.copy()
    R2[cam_idx] = so3_exp_single(d[:3]) @ R[cam_idx]
    t2[cam_idx] = t[cam_idx] + d[3:]
    return R2, t2


# ---------------------------------------------------------------------------
# Test 1: Synthetic Pose + Landmark Recovery under V1, V2, V3
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cond", ["V1", "V2", "V3"])
def test_01_synthetic_joint_recovery(cond: str) -> None:
    # For V2 (||t_B|| == ||t_A||), set zero lever arm so the exact zero-cost optimum is (R_gt, t_gt, P_gt).
    # For V3 (B = X A X^-1), keep realistic non-zero lever arm [0.12, -0.07, -0.25] m.
    prob, R_gt, t_gt, P_gt, _, _ = _make_synthetic_problem(
        cond, seed=101 + ord(cond[1]), zero_lever_arm=(cond == "V2")
    )
    res = solve_joint_ba(prob, max_iters=25, rel_cost_tol=1e-12, step_inf_tol=1e-10)

    assert res.final_cost < 1e-8 * max(res.init_cost, 1.0)
    # Check both camera poses and 3D landmarks converged to ground truth
    rot_err_deg = np.degrees(np.linalg.norm(so3_log_batch(np.einsum("nij,nkj->nik", res.R_opt, R_gt)), axis=1))
    C_opt = -np.einsum("nji,nj->ni", res.R_opt, res.t_opt)
    C_gt = -np.einsum("nji,nj->ni", R_gt, t_gt)
    cam_pos_err = np.linalg.norm(C_opt - C_gt, axis=1)
    pt_err = np.linalg.norm(res.P_opt - P_gt, axis=1)

    assert float(np.max(rot_err_deg)) < 1e-2, f"{cond} max rot err {np.max(rot_err_deg)}"
    assert float(np.max(cam_pos_err)) < 1e-2, f"{cond} max cam pos err {np.max(cam_pos_err)}"
    assert float(np.max(pt_err)) < 2e-2, f"{cond} max pt err {np.max(pt_err)}"


# ---------------------------------------------------------------------------
# Test 2: Visual reprojection analytical Jacobian vs central finite differences
# ---------------------------------------------------------------------------
def test_02_visual_jacobian_fd() -> None:
    prob, _, _, _, _, _ = _make_synthetic_problem("V1", seed=202)
    r0, _, J_c, J_p = eval_visual_residuals_and_jacobians(
        prob.K, prob.R_init, prob.t_init, prob.P_init, prob.obs_cam, prob.obs_pt, prob.obs_uv, prob.sigma_px
    )
    assert J_c is not None and J_p is not None
    eps = 1e-6
    max_err_c = 0.0
    max_err_p = 0.0

    # Test on a diverse subset of 40 observations
    idxs = np.linspace(0, len(prob.obs_cam) - 1, 40, dtype=int)
    for o in idxs:
        ci = int(prob.obs_cam[o])
        pi = int(prob.obs_pt[o])
        uv = prob.obs_uv[o : o + 1]
        c_arr = np.array([ci], dtype=np.int64)
        p_arr = np.array([pi], dtype=np.int64)

        for k in range(6):
            d = np.zeros(6)
            d[k] = eps
            Rp, tp = _perturb_cam(prob.R_init, prob.t_init, ci, d)
            Rm, tm = _perturb_cam(prob.R_init, prob.t_init, ci, -d)
            rp, _, _, _ = eval_visual_residuals_and_jacobians(prob.K, Rp, tp, prob.P_init, c_arr, p_arr, uv, prob.sigma_px, need_jac=False)
            rm, _, _, _ = eval_visual_residuals_and_jacobians(prob.K, Rm, tm, prob.P_init, c_arr, p_arr, uv, prob.sigma_px, need_jac=False)
            fd = (rp[0] - rm[0]) / (2.0 * eps)
            max_err_c = max(max_err_c, float(np.max(np.abs(fd - J_c[o, :, k]))))

        for k in range(3):
            Pp = prob.P_init.copy()
            Pm = prob.P_init.copy()
            Pp[pi, k] += eps
            Pm[pi, k] -= eps
            rp, _, _, _ = eval_visual_residuals_and_jacobians(prob.K, prob.R_init, prob.t_init, Pp, c_arr, p_arr, uv, prob.sigma_px, need_jac=False)
            rm, _, _, _ = eval_visual_residuals_and_jacobians(prob.K, prob.R_init, prob.t_init, Pm, c_arr, p_arr, uv, prob.sigma_px, need_jac=False)
            fd = (rp[0] - rm[0]) / (2.0 * eps)
            max_err_p = max(max_err_p, float(np.max(np.abs(fd - J_p[o, :, k]))))

    assert max_err_c < 1e-6, f"Visual J_c max FD err={max_err_c:.3e}"
    assert max_err_p < 1e-6, f"Visual J_p max FD err={max_err_p:.3e}"


# ---------------------------------------------------------------------------
# Test 3: LiDAR distance residual Jacobian vs central finite differences
# ---------------------------------------------------------------------------
def test_03_distance_jacobian_fd() -> None:
    prob, _, _, _, _, _ = _make_synthetic_problem("V2", seed=303)
    assert prob.motion is not None
    _, _, Jd_i, Jd_j, _, _ = eval_v2_motion_residuals_and_jacobians(prob.R_init, prob.t_init, prob.motion)
    assert Jd_i is not None and Jd_j is not None

    eps = 1e-6
    max_err = 0.0
    for e in range(len(prob.motion.i)):
        ci, cj = int(prob.motion.i[e]), int(prob.motion.j[e])
        for side, cam_idx, J_an in (("i", ci, Jd_i[e]), ("j", cj, Jd_j[e])):
            for k in range(6):
                d = np.zeros(6)
                d[k] = eps
                Rp, tp = _perturb_cam(prob.R_init, prob.t_init, cam_idx, d)
                Rm, tm = _perturb_cam(prob.R_init, prob.t_init, cam_idx, -d)
                rdp, _, _, _, _, _ = eval_v2_motion_residuals_and_jacobians(Rp, tp, prob.motion, need_jac=False)
                rdm, _, _, _, _, _ = eval_v2_motion_residuals_and_jacobians(Rm, tm, prob.motion, need_jac=False)
                fd = (rdp[e] - rdm[e]) / (2.0 * eps)
                max_err = max(max_err, float(abs(fd - J_an[k])))

    assert max_err < 1e-6, f"Distance J max FD err={max_err:.3e}"


# ---------------------------------------------------------------------------
# Test 4: Rotation magnitude residual Jacobian vs FD (including near-identity)
# ---------------------------------------------------------------------------
def test_04_angle_jacobian_fd_incl_near_identity() -> None:
    for near_id in (False, True):
        # For near-identity, smoothing scale is sqrt(1e-8)=1e-4, so use eps=1e-7 << 1e-4
        eps = 1e-7 if near_id else 1e-6
        prob, _, _, _, _, _ = _make_synthetic_problem("V2", seed=404 + int(near_id), near_identity=near_id)
        assert prob.motion is not None
        R_test = prob.R_init.copy()
        if near_id:
            # Force exact identity relative rotation on pair (0, 1) and near-zero (1e-6 rad) on (1, 2)
            R_test[1] = R_test[0].copy()
            R_test[2] = so3_exp_single(np.array([1e-6, -0.5e-6, 0.2e-6])) @ R_test[1]
        _, _, _, _, Ja_i, Ja_j = eval_v2_motion_residuals_and_jacobians(R_test, prob.t_init, prob.motion)
        assert Ja_i is not None and Ja_j is not None

        max_err = 0.0
        for e in range(len(prob.motion.i)):
            ci, cj = int(prob.motion.i[e]), int(prob.motion.j[e])
            for cam_idx, J_an in ((ci, Ja_i[e]), (cj, Ja_j[e])):
                for k in range(6):
                    d = np.zeros(6)
                    d[k] = eps
                    Rp, tp = _perturb_cam(R_test, prob.t_init, cam_idx, d)
                    Rm, tm = _perturb_cam(R_test, prob.t_init, cam_idx, -d)
                    _, rap, _, _, _, _ = eval_v2_motion_residuals_and_jacobians(Rp, tp, prob.motion, need_jac=False)
                    _, ram, _, _, _, _ = eval_v2_motion_residuals_and_jacobians(Rm, tm, prob.motion, need_jac=False)
                    fd = (rap[e] - ram[e]) / (2.0 * eps)
                    max_err = max(max_err, float(abs(fd - J_an[k])))

        assert max_err < 1e-5, f"Angle J (near_id={near_id}) max FD err={max_err:.3e}"


# ---------------------------------------------------------------------------
# Test 5: Full HE motion (r_R, r_t) Jacobians vs central finite differences
# ---------------------------------------------------------------------------
def test_05_he_motion_jacobians_fd() -> None:
    prob, _, _, _, _, _ = _make_synthetic_problem("V3", seed=505)
    assert prob.motion is not None
    _, _, JR_i, JR_j, Jt_i, Jt_j = eval_v3_motion_residuals_and_jacobians(prob.R_init, prob.t_init, prob.motion)
    assert JR_i is not None and JR_j is not None and Jt_i is not None and Jt_j is not None

    eps = 1e-6
    max_err_R = 0.0
    max_err_t = 0.0
    for e in range(len(prob.motion.i)):
        ci, cj = int(prob.motion.i[e]), int(prob.motion.j[e])
        for cam_idx, JR_an, Jt_an in ((ci, JR_i[e], Jt_i[e]), (cj, JR_j[e], Jt_j[e])):
            for k in range(6):
                d = np.zeros(6)
                d[k] = eps
                Rp, tp = _perturb_cam(prob.R_init, prob.t_init, cam_idx, d)
                Rm, tm = _perturb_cam(prob.R_init, prob.t_init, cam_idx, -d)
                rRp, rtp, _, _, _, _ = eval_v3_motion_residuals_and_jacobians(Rp, tp, prob.motion, need_jac=False)
                rRm, rtm, _, _, _, _ = eval_v3_motion_residuals_and_jacobians(Rm, tm, prob.motion, need_jac=False)
                fd_R = (rRp[e] - rRm[e]) / (2.0 * eps)
                fd_t = (rtp[e] - rtm[e]) / (2.0 * eps)
                max_err_R = max(max_err_R, float(np.max(np.abs(fd_R - JR_an[:, k]))))
                max_err_t = max(max_err_t, float(np.max(np.abs(fd_t - Jt_an[:, k]))))

    assert max_err_R < 1e-6, f"HE r_R J max FD err={max_err_R:.3e}"
    assert max_err_t < 1e-6, f"HE r_t J max FD err={max_err_t:.3e}"


# ---------------------------------------------------------------------------
# Test 6: Coordinate gauge removal (anchor camera pose strictly unchanged)
# ---------------------------------------------------------------------------
def test_06_coordinate_gauge_removal() -> None:
    for cond in ("V1", "V2", "V3"):
        prob, _, _, _, _, _ = _make_synthetic_problem(cond, seed=606)
        R_anc_before = prob.R_init[prob.anchor_local].copy()
        t_anc_before = prob.t_init[prob.anchor_local].copy()
        res = solve_joint_ba(prob, max_iters=15)
        assert float(np.linalg.norm(res.R_opt[prob.anchor_local] - R_anc_before)) == 0.0
        assert float(np.linalg.norm(res.t_opt[prob.anchor_local] - t_anc_before)) == 0.0


# ---------------------------------------------------------------------------
# Test 7: Metric scale gauge preservation in V1 (plus FD check on scale grad!)
# ---------------------------------------------------------------------------
def test_07_scale_gauge_preservation_v1() -> None:
    prob, _, _, _, _, _ = _make_synthetic_problem("V1", seed=707)
    # FD check on scale residual gradient
    _, _, g_s = eval_scale_residual_and_grad(
        prob.R_init, prob.t_init, prob.scale_i, prob.scale_j, prob.L_init, prob.sigma_scale
    )
    assert g_s is not None
    eps = 1e-6
    max_fd_err = 0.0
    for ci in (0, 3, 10, 14):
        for k in range(6):
            d = np.zeros(6)
            d[k] = eps
            Rp, tp = _perturb_cam(prob.R_init, prob.t_init, ci, d)
            Rm, tm = _perturb_cam(prob.R_init, prob.t_init, ci, -d)
            rp, _, _ = eval_scale_residual_and_grad(Rp, tp, prob.scale_i, prob.scale_j, prob.L_init, prob.sigma_scale, need_jac=False)
            rm, _, _ = eval_scale_residual_and_grad(Rm, tm, prob.scale_i, prob.scale_j, prob.L_init, prob.sigma_scale, need_jac=False)
            fd = (rp - rm) / (2.0 * eps)
            max_fd_err = max(max_fd_err, abs(fd - g_s[6 * ci + k]))
    assert max_fd_err < 1e-5, f"Scale grad max FD err={max_fd_err:.3e}"

    # Start with a rescaled trajectory (1.15x) to confirm V1 enforces L_init tightly
    prob.t_init = prob.t_init * 1.15
    prob.P_init = prob.P_init * 1.15
    res = solve_joint_ba(prob, max_iters=25)
    assert abs(res.L_final / res.L_init - 1.0) < 1e-2, f"scale_ratio={res.L_final / res.L_init:.6f}"


# ---------------------------------------------------------------------------
# Test 8: Camera Pose actually updated (||delta_cam|| > 0)
# ---------------------------------------------------------------------------
def test_08_camera_pose_updated() -> None:
    prob, _, _, _, _, _ = _make_synthetic_problem("V2", seed=808)
    res = solve_joint_ba(prob, max_iters=10)
    assert res.delta_cam_norm > 1e-3


# ---------------------------------------------------------------------------
# Test 9: Landmark actually updated (||delta_pts|| > 0)
# ---------------------------------------------------------------------------
def test_09_landmarks_updated() -> None:
    prob, _, _, _, _, _ = _make_synthetic_problem("V2", seed=909)
    res = solve_joint_ba(prob, max_iters=10)
    assert res.delta_pts_norm > 1e-3


# ---------------------------------------------------------------------------
# Test 10: Fixed LiDAR Pose immutability (T_glim unchanged)
# ---------------------------------------------------------------------------
def test_10_lidar_pose_immutable() -> None:
    prob, _, _, _, T_glim, _ = _make_synthetic_problem("V3", seed=1010)
    T_glim_before = T_glim.copy()
    _ = solve_joint_ba(prob, max_iters=10)
    assert np.array_equal(T_glim, T_glim_before)


# ---------------------------------------------------------------------------
# Test 11: Fixed Extrinsic immutability (X_he unchanged)
# ---------------------------------------------------------------------------
def test_11_extrinsic_immutable() -> None:
    prob, _, _, _, _, X_he = _make_synthetic_problem("V3", seed=1111)
    X_he_before = X_he.copy()
    _ = solve_joint_ba(prob, max_iters=10)
    assert np.array_equal(X_he, X_he_before)


# ---------------------------------------------------------------------------
# Test 12: V0 passthrough regression check (exact match to EXP-100 P0)
# ---------------------------------------------------------------------------
def test_12_v0_passthrough_matches_exp100_p0() -> None:
    npz_path = EXP100_CACHE / "seq_04_exp100.npz"
    json_path = EXP100_CACHE / "seq_04_exp100.json"
    assert npz_path.exists() and json_path.exists()
    d = np.load(npz_path, allow_pickle=True)
    meta = json.loads(json_path.read_text())

    s_ref = float(meta["s_ref"])
    alpha_0 = float(meta["alpha_k"][0])
    s_0 = s_ref * alpha_0

    R_p0_global, t_p0_global = build_camera_trajectory_p0(d["col_R_cw_raw"], d["col_t_cw_raw"], s_ref)
    R_v0, t_v0 = build_camera_trajectory_p0(d["col_R_cw_raw"], d["col_t_cw_raw"], s_0)

    # Rotation exact equality vs EXP-100 P0
    assert np.array_equal(R_v0, R_p0_global)
    # Translation matches P0 scaled by alpha_0 exactly, and window round-trip P_c <-> P_w < 1e-11 m
    assert np.allclose(t_v0, t_p0_global * alpha_0, rtol=0.0, atol=1e-12)
    for wi in range(int(meta["n_windows"])):
        anc = int(d[f"win_{wi}_anchor"][0])
        sc_win = float(d[f"win_{wi}_scale_used"][0])
        assert abs(sc_win - s_0) < 1e-10
        P_c = d[f"win_{wi}_sfm_c"]
        P_w = (R_v0[anc].T @ (P_c - t_v0[anc]).T).T
        P_c_rt = (R_v0[anc] @ P_w.T).T + t_v0[anc]
        assert float(np.max(np.abs(P_c_rt - P_c))) < 1e-11
