#!/usr/bin/env python3
"""Full 11-Sequence Evaluation (KITTI 00-10) of PBACalib Ray-Plane Intersection BA
inspired directly by `chenfeiyi/PBACalib` (f_obj_pk.m, f_obj_pjk.m, f_obj_ijk.m)
and Li et al. (2023) fixed-LiDAR-trajectory visual BA.

Stage 1 (GT-free): 2_t0_effDP_BASE + BALM2 MultiWin + C3_C2F_NormalHybrid -> X_c3
Stage 2 (GT-free, 2 outer association iters, 6-DoF X = (R, t) = T_camera_lidar):
  For each anchor-frame 2D keypoint ray q_ik matched to a BALM2 plane (n_l, bar_p_l)
  (with M3 one-sided ground clutter filtering) and co-observed in target scan j (|j-i| in [4, 30]):
    p_ik(R, t) = ((t^T R n_l + bar_p_l^T n_l) / (q_ik^T R n_l)) * q_ik     [PBACalib f_obj_pk.m]

  Compares 3 formulations (all initialized from X_c3, plus GT-start d_sol check):
    1. C3_Baseline:      Existing best 3D P2Plane (C3_C2F_NormalHybrid)
    2. PBA_CamPose:      PBACalib original f_obj_pjk.m: p_jk = R_ij_cam * p_ik + s_k * t_ij_cam
    3. PBA_LiDARPose:    PBACalib + Li et al. fixed BALM2 LiDAR trajectory (SCALE-FREE & SfM-POSE-FREE!):
                         p_li = R^T (p_ik - t), p_lj = R_ji_L * p_li + t_ji_L, p_jk = R * p_lj + t
    4. Joint_C3_PBALid:  Joint 3D P2Plane (M3) + 2D Ray-Plane Reprojection (PBA_LiDARPose)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from balm2_wrapper import BALM2Settings, run_balm2, transform_and_classify_planes
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_p2plane_vpline import collect_p2plane_correspondences
from eval_normal_c2f_calib import attach_sfm_normals, solve_p2plane_normal_c2f
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def extract_window_with_poses(
    seg_k: int,
    w_start: int,
    w_stop: int,
    s_k: float,
    d,
    T_glim: np.ndarray,
    lidar_dir: Path,
    images_2d: dict,
    tracks: list,
    scan_stride: int = 2,
    max_cam_dist: float = 35.0,
) -> dict | None:
    frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
    if len(frame_ids) < 10:
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop)]
    anc_local = len(frame_ids) // 2
    anc_frame = frame_ids[anc_local]
    if anc_frame not in images_2d:
        return None
    scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

    res_b = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2))
    planes = transform_and_classify_planes(res_b.planes_world, res_b.poses_world_lidar[anc_local])

    lbl_arr = np.array(planes.labels)
    good_p = (
        (planes.n_scans >= 4)
        & (planes.n_points >= 60)
        & (planes.thickness_m <= 0.08)
        & (planes.eigenvalues[:, 1] >= 0.04)
        & np.isin(lbl_arr, ["ground", "wall"])
    )
    c_p = planes.centroids[good_p]
    n_p = planes.normals[good_p]
    th_p = planes.thickness_m[good_p]
    lbl_p = lbl_arr[good_p]
    if len(c_p) == 0:
        return None

    grp_p = np.zeros(len(c_p), dtype=np.int64)
    is_wall = lbl_p == "wall"
    is_wx = is_wall & (np.abs(n_p[:, 0]) >= np.abs(n_p[:, 1]))
    is_wy = is_wall & ~is_wx
    grp_p[is_wx] = 1
    grp_p[is_wy] = 2
    for i in range(len(c_p)):
        if grp_p[i] == 0:
            if n_p[i, 2] < 0:
                n_p[i] = -n_p[i]
        else:
            if np.dot(n_p[i], c_p[i]) > 0:
                n_p[i] = -n_p[i]

    # Build anchor-frame SfM points AND keep point3D_id mapping for 2D ray-plane pairs!
    anc_img = images_2d[anc_frame]
    R_cw_anc, t_cw_anc = anc_img["R_cw"], anc_img["t_cw"]
    win_img_ids = {images_2d[f]["image_id"] for f in range(frame_ids[0], frame_ids[-1] + 1) if f in images_2d}

    pts_c, pts_w_sfm, pts_pid = [], [], []
    for tr in tracks:
        if len(tr.image_ids) < 4 or tr.error_px > 1.5:
            continue
        if sum(1 for iid in tr.image_ids if iid in win_img_ids) < 3:
            continue
        pc = s_k * (R_cw_anc @ tr.xyz + t_cw_anc)
        rng = float(np.linalg.norm(pc))
        if 2.0 <= rng <= max_cam_dist:
            pts_c.append(pc)
            pts_w_sfm.append(1.0 / np.sqrt(1.0 + (rng / 20.0) ** 2))
            pts_pid.append(tr.point_id)
    if not pts_c:
        return None

    # Map frame_id -> BALM2 refined pose T_world_lidar
    balm_poses = {f: res_b.poses_world_lidar[idx] for idx, f in enumerate(frame_ids)}

    return dict(
        seg=seg_k,
        anchor_frame=anc_frame,
        frame_ids=frame_ids,
        balm_poses=balm_poses,
        scale=s_k,
        plane_c=c_p,
        plane_n=n_p,
        plane_th=th_p,
        plane_grp=grp_p,
        tree=cKDTree(c_p),
        sfm_c=np.asarray(pts_c, dtype=np.float64),
        sfm_w=np.asarray(pts_w_sfm, dtype=np.float64),
        sfm_pid=np.asarray(pts_pid, dtype=np.int64),
    )


def build_pba_observations(
    X_cur: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K_inv: np.ndarray,
    *,
    min_frame_gap: int = 4,
    max_frame_gap: int = 24,
    max_obs_per_win: int = 6000,
):
    """Build vectorized (i, j, k) Ray-Plane observations for PBACalib (CamPose & LiDARPose).

    Uses anchor frame i's 2D ray q_ik, matched BALM2 plane (n_l, bar_p_l) with M3 ground clutter filter,
    and target frame j's observed 2D keypoint u_jk (for j in window's BALM2-optimized scans).
    """
    T_lc = np.linalg.inv(X_cur)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X_cur[:3, :3]

    q_ik_list, u_jk_list = [], []
    n_l_list, c_l_list, grp_list = [], [], []
    R_ij_cam_list, t_ij_cam_list = [], []
    R_ji_lid_list, t_ji_lid_list = [], []

    for it in multi_items:
        af = it["anchor_frame"]
        anc_img = images_2d[af]
        # Map pid -> 2D pixel (u, v) in anchor frame
        anc_pid_to_uv = {int(pid): anc_img["xy"][idx] for idx, pid in enumerate(anc_img["pid"])}

        # Match anchor SfM points to BALM2 planes with M3 ground clutter filter
        pc = it["sfm_c"]
        pids = it["sfm_pid"]
        pl = pc @ R_lc.T + t_lc
        dists, nn = it["tree"].query(pl, k=1, distance_upper_bound=0.9)
        ok = np.isfinite(dists) & (nn < len(it["plane_c"]))
        if not np.any(ok):
            continue

        sel = np.flatnonzero(ok)
        idx_p = nn[sel]
        pl_ok = pl[sel]
        c_ok = it["plane_c"][idx_p]
        n_ok = it["plane_n"][idx_p]
        grp_ok = it["plane_grp"][idx_p]

        perp = np.abs(np.einsum("ij,ij->i", pl_ok - c_ok, n_ok))
        ok2 = perp <= np.where(grp_ok == 0, 0.15, 0.25)

        # Apply M3 ground clutter filter to ground matches
        if np.any(ok2 & (grp_ok == 0)):
            g_sel = np.flatnonzero(ok2 & (grp_ok == 0))
            if it["raw_g_tree2d"] is None:
                ok2[g_sel] = False
            else:
                pts_g_xy = pl_ok[g_sel, :2]
                d2, idx2 = it["raw_g_tree2d"].query(pts_g_xy, k=5, distance_upper_bound=0.50)
                has_sup = np.all(np.isfinite(d2), axis=1)
                if np.any(has_sup):
                    raw_g_z = it["raw_g_xyz"][:, 2]
                    z_nbrs = raw_g_z[idx2[has_sup]]
                    z_med = np.median(z_nbrs, axis=1)
                    flat_ok = (np.max(z_nbrs, axis=1) - np.min(z_nbrs, axis=1)) <= 0.08
                    obs_free = np.ones(len(z_med), dtype=bool)
                    if it["raw_obs_tree2d"] is not None:
                        obs_z = it["raw_obs_xyz"][:, 2]
                        for ii, nlist in enumerate(it["raw_obs_tree2d"].query_ball_point(pts_g_xy[has_sup], r=0.60)):
                            if nlist:
                                oz = obs_z[nlist]
                                if np.any((oz >= z_med[ii] + 0.15) & (oz <= z_med[ii] + 1.50)):
                                    obs_free[ii] = False
                    c_z = c_ok[g_sel[has_sup], 2]
                    sub_ok = np.zeros(len(g_sel), dtype=bool)
                    sub_ok[has_sup] = flat_ok & obs_free & (np.abs(c_z - z_med) <= 0.10)
                    ok2[g_sel] = sub_ok
                else:
                    ok2[g_sel] = False

        if not np.any(ok2):
            continue

        # Build pid -> (q_ik, n_l, c_l, grp) for matched tracks observed in anchor frame
        pid_map = {}
        for m_i in np.flatnonzero(ok2):
            pid = int(pids[sel[m_i]])
            uv_i = anc_pid_to_uv.get(pid)
            if uv_i is None:
                continue
            q_ik = K_inv @ np.array([uv_i[0], uv_i[1], 1.0], dtype=np.float64)
            # Check non-grazing ray-plane angle: |q_ik^T R n_l| >= 0.15
            if abs(float(np.dot(q_ik, R_cl @ n_ok[m_i]))) < 0.15:
                continue
            pid_map[pid] = (q_ik, n_ok[m_i], c_ok[m_i], int(grp_ok[m_i]))

        if not pid_map:
            continue

        T_wl_i = it["balm_poses"][af]
        R_cw_i, t_cw_i = anc_img["R_cw"], anc_img["t_cw"]
        s_k = it["scale"]

        # Collect co-observations in target frames j (subset of BALM2 scans with sufficient baseline)
        win_q, win_u, win_n, win_c, win_g = [], [], [], [], []
        win_Rcam, win_tcam, win_Rlid, win_tlid = [], [], [], []

        for jf in it["frame_ids"]:
            gap = abs(jf - af)
            if gap < min_frame_gap or gap > max_frame_gap or jf not in images_2d:
                continue
            j_img = images_2d[jf]
            T_wl_j = it["balm_poses"][jf]
            T_ji_L = np.linalg.inv(T_wl_j) @ T_wl_i
            R_ji_L, t_ji_L = T_ji_L[:3, :3], T_ji_L[:3, 3]
            # Require at least 1.5m motion baseline for strong parallax
            if np.linalg.norm(t_ji_L) < 1.5:
                continue

            R_cw_j, t_cw_j = j_img["R_cw"], j_img["t_cw"]
            R_ij_C = R_cw_j @ R_cw_i.T
            t_ij_C = s_k * (t_cw_j - R_ij_C @ t_cw_i)

            j_pids = j_img["pid"]
            j_xy = j_img["xy"]
            for idx_j, pid in enumerate(j_pids):
                rec = pid_map.get(int(pid))
                if rec is None:
                    continue
                q_ik, n_l, c_l, grp = rec
                win_q.append(q_ik)
                win_u.append(j_xy[idx_j])
                win_n.append(n_l)
                win_c.append(c_l)
                win_g.append(grp)
                win_Rcam.append(R_ij_C)
                win_tcam.append(t_ij_C)
                win_Rlid.append(R_ji_L)
                win_tlid.append(t_ji_L)

        if not win_q:
            continue
        # Subsample evenly if window has huge number of pairs (keeps speed < 2s/seq)
        n_w = len(win_q)
        if n_w > max_obs_per_win:
            idx_sub = np.linspace(0, n_w - 1, max_obs_per_win).round().astype(int)
            win_q = [win_q[i] for i in idx_sub]
            win_u = [win_u[i] for i in idx_sub]
            win_n = [win_n[i] for i in idx_sub]
            win_c = [win_c[i] for i in idx_sub]
            win_g = [win_g[i] for i in idx_sub]
            win_Rcam = [win_Rcam[i] for i in idx_sub]
            win_tcam = [win_tcam[i] for i in idx_sub]
            win_Rlid = [win_Rlid[i] for i in idx_sub]
            win_tlid = [win_tlid[i] for i in idx_sub]

        q_ik_list.append(np.asarray(win_q))
        u_jk_list.append(np.asarray(win_u))
        n_l_list.append(np.asarray(win_n))
        c_l_list.append(np.asarray(win_c))
        grp_list.append(np.asarray(win_g))
        R_ij_cam_list.append(np.asarray(win_Rcam))
        t_ij_cam_list.append(np.asarray(win_tcam))
        R_ji_lid_list.append(np.asarray(win_Rlid))
        t_ji_lid_list.append(np.asarray(win_tlid))

    if not q_ik_list:
        return None
    return dict(
        q_ik=np.vstack(q_ik_list),
        u_jk=np.vstack(u_jk_list),
        n_l=np.vstack(n_l_list),
        c_l=np.vstack(c_l_list),
        grp=np.concatenate(grp_list),
        R_ij_cam=np.vstack(R_ij_cam_list),
        t_ij_cam=np.vstack(t_ij_cam_list),
        R_ji_lid=np.vstack(R_ji_lid_list),
        t_ji_lid=np.vstack(t_ji_lid_list),
    )


def solve_pbacalib(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    K: np.ndarray,
    *,
    mode: str = "PBA_LiDARPose",
    outer_iters: int = 2,
    f_scale_px: float = 2.0,
    joint_plane_weight: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Optimize 6-DoF X = T_camera_lidar using PBACalib Ray-Plane Intersection BA."""
    X = X_init.copy()
    K_inv = np.linalg.inv(K)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_obs": 0, "med_px": None}

    for _ in range(outer_iters):
        obs = build_pba_observations(X, multi_items, images_2d, K_inv)
        if obs is None or len(obs["q_ik"]) < 50:
            break

        q_ik = obs["q_ik"]
        u_jk = obs["u_jk"]
        n_l = obs["n_l"]
        c_l = obs["c_l"]
        c_dot_n = np.einsum("ij,ij->i", c_l, n_l)
        R_ij_cam, t_ij_cam = obs["R_ij_cam"], obs["t_ij_cam"]
        R_ji_lid, t_ji_lid = obs["R_ji_lid"], obs["t_ji_lid"]
        n_obs = len(q_ik)

        use_joint = mode in ("Joint_C3_PBALid", "Joint_C3_PBALid_Sat")
        if use_joint:
            P_c, C_p, N_p = collect_p2plane_correspondences(X, multi_items)
            n_p = len(P_c)
        else:
            P_c, C_p, N_p = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
            n_p = 0

        # Pre-filter extreme initial outliers (> 25 px) at current X to keep optimization clean
        def eval_reproj(R: np.ndarray, t: np.ndarray, sl=None):
            q = q_ik if sl is None else q_ik[sl]
            u = u_jk if sl is None else u_jk[sl]
            nl = n_l if sl is None else n_l[sl]
            cdn = c_dot_n if sl is None else c_dot_n[sl]
            Rn = nl @ R.T  # (M, 3)
            num = Rn @ t + cdn
            den = np.einsum("ij,ij->i", q, Rn)
            den_safe = np.where(np.abs(den) < 1e-4, np.where(den >= 0, 1e-4, -1e-4), den)
            lam = np.clip(num / den_safe, 0.5, 80.0)
            p_ik = lam[:, None] * q  # (M, 3)

            if mode == "PBA_CamPose":
                Rc = R_ij_cam if sl is None else R_ij_cam[sl]
                tc = t_ij_cam if sl is None else t_ij_cam[sl]
                p_jk = np.einsum("nij,nj->ni", Rc, p_ik) + tc
            else:
                # PBA_LiDARPose: p_li = R^T (p_ik - t), p_lj = R_ji_L p_li + t_ji_L, p_jk = R p_lj + t
                Rl = R_ji_lid if sl is None else R_ji_lid[sl]
                tl = t_ji_lid if sl is None else t_ji_lid[sl]
                p_li = (p_ik - t) @ R
                p_lj = np.einsum("nij,nj->ni", Rl, p_li) + tl
                p_jk = p_lj @ R.T + t

            zc = np.maximum(p_jk[:, 2], 0.5)
            u_hat = fx * p_jk[:, 0] / zc + cx
            v_hat = fy * p_jk[:, 1] / zc + cy
            return np.column_stack([u_hat - u[:, 0], v_hat - u[:, 1]])

        e0 = eval_reproj(X[:3, :3], X[:3, 3])
        e0_norm = np.hypot(e0[:, 0], e0[:, 1])
        keep = e0_norm <= 25.0
        if int(np.sum(keep)) < 50:
            break

        n_k = int(np.sum(keep))
        if mode == "Joint_C3_PBALid_Sat" and n_k < 500:
            # Insufficient 2D-3D ray-plane support (e.g. short straight seq 04): safely keep Stage-1 C3
            last_diag = {"n_obs": n_k, "med_px": None, "skipped_low_obs": True}
            break
        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        if use_joint and n_p > 0:
            if mode == "Joint_C3_PBALid_Sat":
                # Saturated PBA weighting: total PBA share = n_k / (n_k + 1500), auto-damping low-support seqs (e.g. 04)
                w_r = np.full(2 * n_k, 1.0 / (2.0 * (n_k + 1500.0)), dtype=np.float64)
            else:
                w_r = np.full(2 * n_k, 1.0 / (2.0 * n_k), dtype=np.float64)
            w_p = np.full(n_p, joint_plane_weight / n_p, dtype=np.float64)
            w_all = np.concatenate([w_r, w_p])

            def loss_fn(z):
                out = np.empty((3, len(z)), dtype=np.float64)
                out[0] = w_all * np.log1p(z)
                out[1] = w_all / (1.0 + z)
                out[2] = -w_all / ((1.0 + z) ** 2)
                return out

            def fun(xi):
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                r_reproj = (eval_reproj(R, t, keep).ravel()) / f_scale_px
                pl_cur = (P_c - t) @ R
                r_plane = np.einsum("ij,ij->i", pl_cur - C_p, N_p) / 0.10
                return np.concatenate([r_reproj, r_plane])

            res = least_squares(fun, np.zeros(6), method="trf", loss=loss_fn, x_scale="jac", max_nfev=50, ftol=1e-8, xtol=1e-8)
        else:
            def fun(xi):
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                return eval_reproj(R, t, keep).ravel()

            res = least_squares(fun, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale_px, x_scale="jac", max_nfev=50, ftol=1e-8, xtol=1e-8)

        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new

        ef = eval_reproj(X[:3, :3], X[:3, 3], keep)
        last_diag = {
            "n_obs": n_k,
            "med_px": round(float(np.median(np.hypot(ef[:, 0], ef[:, 1]))), 2),
        }

    return X, last_diag


def run_seq(seq: str, g64_pattern: str) -> dict:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=g64_pattern,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit_he.T_camera_lidar
    scales = fit_he.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))

    glim_path = Path(g64_pattern.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    K = load_kitti_K2(seq)

    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks)
            if it is not None:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)

    # Stage 1: C3_C2F_NormalHybrid (100% GT-free)
    X_c3, _ = solve_p2plane_normal_c2f(X_he, multi_items, mode="C3_C2F_NormalHybrid")
    ev_c3 = evaluate_camera_lidar(X_c3, d.xgt)
    xyz_c3 = (X_c3[:3, 3] - d.xgt[:3, 3]) * 100.0

    print(f"\n=== KITTI {seq} (K={part.count}, win={len(multi_items)}, prep={time.time()-t0:.1f}s) ===", flush=True)
    print(
        f"  {'C3_Baseline':18s} | t={ev_c3['translation_error_total_m']*100:6.2f}cm "
        f"xyz=({xyz_c3[0]:+6.2f},{xyz_c3[1]:+6.2f},{xyz_c3[2]:+6.2f}) | r={ev_c3['rotation_error_total_deg']:.3f}deg",
        flush=True,
    )

    out = {
        "C3_Baseline": {
            "t_cm": round(float(ev_c3["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_c3["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz_c3],
        }
    }

    for mname in ("PBA_CamPose", "PBA_LiDARPose", "Joint_C3_PBALid", "Joint_C3_PBALid_Sat"):
        t1 = time.time()
        X_opt, diag = solve_pbacalib(X_c3, multi_items, images_2d, K, mode=mname)
        X_gts, _ = solve_pbacalib(d.xgt, multi_items, images_2d, K, mode=mname)
        ev_opt = evaluate_camera_lidar(X_opt, d.xgt)
        xyz = (X_opt[:3, 3] - d.xgt[:3, 3]) * 100.0
        d_sol = float(np.linalg.norm(X_opt[:3, 3] - X_gts[:3, 3]) * 100.0)
        out[mname] = {
            "t_cm": round(float(ev_opt["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_opt["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            "d_sol_cm": round(d_sol, 2),
            "n_obs": diag["n_obs"],
            "med_px": diag["med_px"],
        }
        print(
            f"  {mname:18s} | t={ev_opt['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+6.2f},{xyz[1]:+6.2f},{xyz[2]:+6.2f}) | r={ev_opt['rotation_error_total_deg']:.3f}deg | "
            f"d_sol={d_sol:5.2f}cm | obs={diag['n_obs']} ({diag['med_px']}px, {time.time()-t1:.1f}s)",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_pbacalib_all11_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seqs": args.seqs, "results": {}}

    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    non01 = [s for s in args.seqs if s != "01"]
    urban8 = [s for s in ("00", "02", "05", "06", "07", "08", "09", "10") if s in summary["results"]]
    print("\n==================== ALL-11 PBACALIB RAY-PLANE SUMMARY ====================")
    for label, subset in [("NON-HWY 10 (00,02-10)", non01), ("URBAN 8 (00,02,05-10)", urban8)]:
        print(f"\n--- {label} ---")
        for mname in ("C3_Baseline", "PBA_CamPose", "PBA_LiDARPose", "Joint_C3_PBALid", "Joint_C3_PBALid_Sat"):
            ts = [summary["results"][s][mname]["t_cm"] for s in subset]
            rs = [summary["results"][s][mname]["r_deg"] for s in subset]
            print(
                f"  {mname:18s} | MEAN t={np.mean(ts):5.2f}cm med={np.median(ts):5.2f}cm | "
                f"MEAN r={np.mean(rs):.3f}deg | per={dict(zip(subset, ts))}"
            )

    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
