#!/usr/bin/env python3
"""BA2: Joint 6-DoF Extrinsic X + Per-Feature Depth (along host-frame 2D ray)
optimizing Multi-View 2D Reprojection Error + BALM2 LiDAR Point-to-Plane Error.

Uses exact analytical vectorized Schur-complement Levenberg-Marquardt over (6 + M) unknowns
in O(M) time per iteration (no sparse solver overhead, no finite differences).
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from run_balm2_p2plane_calib import G64_PATTERN, KITTI, build_segment_data, solve_p2plane_6dof
from spade_calib.evaluation.kitti import evaluate_camera_lidar, parse_kitti_odom_calib
from spade_calib.io.kitti import frame_id_from_name


def read_colmap_images_with_2d(images_bin_path: Path):
    """Read COLMAP images.bin including all 2D keypoints (x, y, point3D_id)."""
    images = {}
    with images_bin_path.open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            # Each point2d is (double x, double y, int64 point3D_id) = 24 bytes
            raw = f.read(24 * num_pts2d)
            dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
            arr = np.frombuffer(raw, dtype=dt)
            valid = arr["pid"] >= 0
            q = np.asarray(qvec, dtype=np.float64)
            R_cw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            t_cw = np.asarray(tvec, dtype=np.float64)
            fid = frame_id_from_name(name)
            images[fid] = dict(
                image_id=img_id, name=name, R_cw=R_cw, t_cw=t_cw,
                xy=np.column_stack([arr["x"][valid], arr["y"][valid]]),
                pid=arr["pid"][valid].copy(),
            )
    return images


def build_ba2_features(seq: str, part, scales, seg_items, max_cam_dist: float = 35.0):
    """Build per-feature host rays, initial depths, anchor transforms, and 2D multi-view tracks."""
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    cal = parse_kitti_odom_calib(KITTI / f"data_odometry_calib/sequences/{seq}/calib.txt")
    P2 = cal["P2"]
    fx, fy, cx, cy = float(P2[0, 0]), float(P2[1, 1]), float(P2[0, 2]), float(P2[1, 2])
    K_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K_mat)

    images = read_colmap_images_with_2d(sfm_dir / "images.bin")

    # Read points3D.bin for initial 3D coordinates and track error filter
    from spade_calib.calibration.segment_geometry import read_sparse_tracks
    pts3d = {}
    for tr in read_sparse_tracks(sfm_dir / "points3D.bin"):
        if len(tr.image_ids) >= 4 and tr.error_px <= 1.5:
            pts3d[tr.point_id] = tr.xyz

    ba2_segs = []
    for k, item in enumerate(seg_items):
        a, b = part.intervals[k]
        s_k = float(scales[k])
        anc_f = item["anchor_frame"]
        R_ca_w = images[anc_f]["R_cw"]
        t_ca_w = images[anc_f]["t_cw"]

        # Local window frames around anchor
        w_start = max(a, anc_f - 40)
        w_stop = min(b, anc_f + 41)
        win_fids = [f for f in range(w_start, w_stop) if f in images]

        # Group 2D observations by point3D_id within this local window
        obs_by_pid = {}
        for f in win_fids:
            im = images[f]
            pids = im["pid"]
            xys = im["xy"]
            for idx in range(len(pids)):
                pid = int(pids[idx])
                if pid not in pts3d:
                    continue
                obs_by_pid.setdefault(pid, []).append((f, float(xys[idx, 0]), float(xys[idx, 1])))

        # Build compact feature arrays for this segment
        feat_d0 = []       # initial depth d_j in host frame (metric m)
        feat_rah_b = []    # R_{anchor, host} @ b_j  (3,)
        feat_tah = []      # t_{anchor, host}        (3,)

        # Observation arrays (across all features in this segment)
        obs_feat_idx = []
        obs_a = []         # R_{i, host} @ b_j       (3,)
        obs_t = []         # t_{i, host}             (3,)
        obs_uv = []        # (u_ij, v_ij)            (2,)

        for pid, obs_list in obs_by_pid.items():
            if len(obs_list) < 3:
                continue
            xyz_w = pts3d[pid]
            p_anc = s_k * (R_ca_w @ xyz_w + t_ca_w)
            rng = float(np.linalg.norm(p_anc))
            if not (2.0 <= rng <= max_cam_dist):
                continue

            # Pick host frame as the observation closest to anchor_frame (best conditioned)
            obs_list.sort(key=lambda x: abs(x[0] - anc_f))
            host_f, u_h, v_h = obs_list[0]
            R_ch_w = images[host_f]["R_cw"]
            t_ch_w = images[host_f]["t_cw"]
            p_host = s_k * (R_ch_w @ xyz_w + t_ch_w)
            if p_host[2] <= 1.0:
                continue

            # Bearing vector in host frame with z = 1: b_j = K^{-1} [u_h, v_h, 1]^T
            b_j = K_inv @ np.array([u_h, v_h, 1.0], dtype=np.float64)
            d0 = float(p_host[2])

            # Relative transform anchor <- host: p_anc = R_ah p_host + t_ah
            R_ah = R_ca_w @ R_ch_w.T
            t_ah = s_k * (t_ca_w - R_ah @ t_ch_w)

            f_idx = len(feat_d0)
            feat_d0.append(d0)
            feat_rah_b.append(R_ah @ b_j)
            feat_tah.append(t_ah)

            for f_obs, u_o, v_o in obs_list:
                if f_obs == host_f:
                    continue  # host frame has exact 0 reprojection by ray construction
                R_ci_w = images[f_obs]["R_cw"]
                t_ci_w = images[f_obs]["t_cw"]
                R_ih = R_ci_w @ R_ch_w.T
                t_ih = s_k * (t_ci_w - R_ih @ t_ch_w)
                obs_feat_idx.append(f_idx)
                obs_a.append(R_ih @ b_j)
                obs_t.append(t_ih)
                obs_uv.append((u_o, v_o))

        ba2_segs.append(dict(
            seg=k,
            plane_c=item["plane_c"],
            plane_n=item["plane_n"],
            plane_th=item["plane_th"],
            plane_grp=item["plane_grp"],
            tree=item["tree"],
            d0=np.asarray(feat_d0, dtype=np.float64),
            rah_b=np.asarray(feat_rah_b, dtype=np.float64),
            tah=np.asarray(feat_tah, dtype=np.float64),
            obs_fidx=np.asarray(obs_feat_idx, dtype=np.int64),
            obs_a=np.asarray(obs_a, dtype=np.float64),
            obs_t=np.asarray(obs_t, dtype=np.float64),
            obs_uv=np.asarray(obs_uv, dtype=np.float64),
        ))
    return (fx, fy, cx, cy), ba2_segs


def solve_ba2(
    X_init: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    ba2_segs: list[dict],
    *,
    sigma_plane_m: float = 0.05,
    sigma_px: float = 1.0,
    f_plane_cauchy: float = 2.0,  # in units of sigma_plane_m (i.e. 0.10m at sigma=0.05m)
    f_vis_cauchy: float = 2.0,    # in units of sigma_px (i.e. 2.0 px)
    group_balance: bool = False,
    outer_iters: int = 4,
    inner_iters: int = 20,
) -> tuple[np.ndarray, dict]:
    """Exact vectorized Schur-complement LM over (6-DoF X + M per-feature depths)."""
    fx, fy, cx, cy = intrinsics
    X = X_init.copy()

    # Keep per-segment depth vectors persistent across outer iterations
    seg_depths = [s["d0"].copy() for s in ba2_segs]
    radii = [1.5, 1.2, 1.0, 0.9][:outer_iters]
    max_perp = [0.60, 0.40, 0.30, 0.25][:outer_iters]

    last_diag = {}
    for oit in range(outer_iters):
        rad = radii[oit]
        mperp = max_perp[oit]
        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]

        # 1. Match active features to BALM2 planes across all segments and pack into flat arrays
        act_d = []
        act_d0 = []
        act_rah_b = []
        act_tah = []
        act_c = []
        act_n = []
        act_grp = []
        act_seg_refs = []  # (seg_idx, local_feat_indices)

        obs_f_global = []
        obs_a_list = []
        obs_t_list = []
        obs_uv_list = []

        offset = 0
        for s_idx, seg in enumerate(ba2_segs):
            d_cur = seg_depths[s_idx]
            if len(d_cur) == 0:
                continue
            p_anc = d_cur[:, None] * seg["rah_b"] + seg["tah"]
            p_l = p_anc @ R_lc.T + t_lc
            dists, nn = seg["tree"].query(p_l, k=1, workers=-1)
            c_m = seg["plane_c"][nn]
            n_m = seg["plane_n"][nn]
            perp = np.abs(np.einsum("ij,ij->i", p_l - c_m, n_m))
            ok = (dists <= rad) & (perp <= mperp)
            if not np.any(ok):
                continue

            local_ids = np.flatnonzero(ok)
            n_act = len(local_ids)
            act_seg_refs.append((s_idx, local_ids, offset, offset + n_act))

            act_d.append(d_cur[local_ids])
            act_d0.append(seg["d0"][local_ids])
            act_rah_b.append(seg["rah_b"][local_ids])
            act_tah.append(seg["tah"][local_ids])
            act_c.append(c_m[local_ids])
            act_n.append(n_m[local_ids])
            act_grp.append(seg["plane_grp"][nn[local_ids]])

            # Remap 2D observations belonging to active features
            remap = np.full(len(d_cur), -1, dtype=np.int64)
            remap[local_ids] = np.arange(offset, offset + n_act, dtype=np.int64)
            mapped_obs = remap[seg["obs_fidx"]]
            keep_o = mapped_obs >= 0
            obs_f_global.append(mapped_obs[keep_o])
            obs_a_list.append(seg["obs_a"][keep_o])
            obs_t_list.append(seg["obs_t"][keep_o])
            obs_uv_list.append(seg["obs_uv"][keep_o])

            offset += n_act

        M = offset
        D = np.concatenate(act_d)
        D0 = np.concatenate(act_d0)
        RAH_B = np.vstack(act_rah_b)
        TAH = np.vstack(act_tah)
        C_L = np.vstack(act_c)
        N_L = np.vstack(act_n)
        G_ID = np.concatenate(act_grp)

        O_F = np.concatenate(obs_f_global)
        O_A = np.vstack(obs_a_list)
        O_T = np.vstack(obs_t_list)
        O_UV = np.vstack(obs_uv_list)

        # Plane weights (default 1.0 per feature; optional balanced group multiplier with mean=1)
        w_plane_mult = np.ones(M, dtype=np.float64)
        if group_balance:
            n_g = np.array([int(np.sum(G_ID == g)) for g in range(3)], dtype=float)
            for g in range(3):
                if n_g[g] > 0:
                    w_plane_mult[G_ID == g] = (M / 3.0) / n_g[g]

        def eval_cost_and_linearize(X_cur, D_cur, compute_grad=True):
            R_c, t_c = X_cur[:3, :3], X_cur[:3, 3]
            # --- Plane term ---
            P_a = D_cur[:, None] * RAH_B + TAH
            P_l = (P_a - t_c[None, :]) @ R_c
            r_p = np.einsum("ij,ij->i", P_l - C_L, N_L) / sigma_plane_m
            z_p = (r_p / f_plane_cauchy) ** 2
            cost_p = float(0.5 * (f_plane_cauchy ** 2) * np.sum(w_plane_mult * np.log1p(z_p)))

            # --- Visual 2D reprojection term ---
            d_o = D_cur[O_F]
            P_i = d_o[:, None] * O_A + O_T
            Z = np.maximum(P_i[:, 2], 0.5)
            u_hat = fx * (P_i[:, 0] / Z) + cx
            v_hat = fy * (P_i[:, 1] / Z) + cy
            ru = (u_hat - O_UV[:, 0]) / sigma_px
            rv = (v_hat - O_UV[:, 1]) / sigma_px
            z_v = (ru * ru + rv * rv) / (f_vis_cauchy ** 2)
            cost_v = float(0.5 * (f_vis_cauchy ** 2) * np.sum(np.log1p(z_v)))

            total_cost = cost_p + cost_v
            if not compute_grad:
                return total_cost, cost_p, cost_v, None

            # --- Analytical Jacobians & Arrowhead Hessian ---
            # Plane IRLS weight
            wp = w_plane_mult / (1.0 + z_p)
            Rn = N_L @ R_c.T  # (M, 3)
            J_X = np.hstack([np.cross(Rn, P_a - t_c[None, :]), -Rn]) / sigma_plane_m  # (M, 6)
            J_dp = np.einsum("ij,ij->i", Rn, RAH_B) / sigma_plane_m                   # (M,)

            H_XX = (J_X.T * wp) @ J_X
            g_X = J_X.T @ (wp * r_p)
            H_Xd = J_X * (wp * J_dp)[:, None]        # (M, 6)
            H_dd_p = wp * (J_dp ** 2)                # (M,)
            g_d_p = wp * J_dp * r_p                  # (M,)

            # Visual IRLS weight
            wv = 1.0 / (1.0 + z_v)
            inv_Z2 = 1.0 / (Z * Z)
            du_dd = (fx * (O_A[:, 0] * Z - P_i[:, 0] * O_A[:, 2]) * inv_Z2) / sigma_px
            dv_dd = (fy * (O_A[:, 1] * Z - P_i[:, 1] * O_A[:, 2]) * inv_Z2) / sigma_px

            h_dd_v_obs = wv * (du_dd * du_dd + dv_dd * dv_dd)
            g_d_v_obs = wv * (du_dd * ru + dv_dd * rv)
            H_dd_v = np.bincount(O_F, weights=h_dd_v_obs, minlength=M)
            g_d_v = np.bincount(O_F, weights=g_d_v_obs, minlength=M)

            H_dd = H_dd_p + H_dd_v + 1e-6  # tiny numerical floor for zero-parallax features
            g_d = g_d_p + g_d_v
            return total_cost, cost_p, cost_v, (H_XX, g_X, H_Xd, H_dd, g_d, r_p, ru, rv)

        # 2. Inner LM loop with exact diagonal Schur complement
        mu = 1e-3
        cost_cur, cost_p, cost_v, lin = eval_cost_and_linearize(X, D, compute_grad=True)
        for _ in range(inner_iters):
            H_XX, g_X, H_Xd, H_dd, g_d, _, _, _ = lin
            H_dd_damped = H_dd * (1.0 + mu) + 1e-6
            inv_Hdd = 1.0 / H_dd_damped

            # Exact 6x6 Schur complement: H_marg = H_XX_damped - H_Xd^T diag(inv_Hdd) H_Xd
            H_XX_damped = H_XX + np.diag(np.maximum(np.diag(H_XX), 1e-6) * mu)
            H_marg = H_XX_damped - (H_Xd.T * inv_Hdd) @ H_Xd
            g_marg = g_X - H_Xd.T @ (inv_Hdd * g_d)

            try:
                dx = -np.linalg.solve(H_marg, g_marg)
            except np.linalg.LinAlgError:
                mu *= 10.0
                continue
            dd = -(g_d + H_Xd @ dx) * inv_Hdd
            # Safeguard depth positivity & step size
            D_try = np.clip(D + dd, 0.5 * D0, 2.0 * D0)
            X_try = np.eye(4)
            X_try[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix() @ X[:3, :3]
            X_try[:3, 3] = X[:3, 3] + dx[3:6]

            cost_try, cp_try, cv_try, _ = eval_cost_and_linearize(X_try, D_try, compute_grad=False)
            if cost_try < cost_cur:
                X, D = X_try, D_try
                rel_imp = (cost_cur - cost_try) / max(cost_cur, 1e-12)
                cost_cur, cost_p, cost_v = cost_try, cp_try, cv_try
                mu = max(mu * 0.3, 1e-7)
                if rel_imp < 1e-7 and np.linalg.norm(dx) < 1e-6:
                    break
                cost_cur, cost_p, cost_v, lin = eval_cost_and_linearize(X, D, compute_grad=True)
            else:
                mu = min(mu * 5.0, 1e6)

        # Write refined depths back to segment buffers
        for s_idx, local_ids, st, en in act_seg_refs:
            seg_depths[s_idx][local_ids] = D[st:en]

        if oit == outer_iters - 1:
            _, _, _, lin_f = eval_cost_and_linearize(X, D, compute_grad=True)
            r_p_f, ru_f, rv_f = lin_f[5], lin_f[6], lin_f[7]
            d_rel_pct = (D / D0 - 1.0) * 100.0
            last_diag = dict(
                n_features=M,
                n_obs_2d=len(O_F),
                plane_med_cm=float(np.median(np.abs(r_p_f)) * sigma_plane_m * 100.0),
                reproj_med_px=float(np.median(np.sqrt(ru_f**2 + rv_f**2)) * sigma_px),
                depth_shift_med_pct=float(np.median(d_rel_pct)),
                depth_shift_abs_med_pct=float(np.median(np.abs(d_rel_pct))),
                cost_plane=cost_p,
                cost_vis=cost_v,
            )

    return X, last_diag


def main():
    out_dir = ROOT / "outputs/ba2_invdepth_20261217"
    out_dir.mkdir(parents=True, exist_ok=False)

    configs = [
        ("BA2_unw_sig5cm", 0.05, False),
        ("BA2_unw_sig10cm", 0.10, False),
        ("BA2_grp_sig5cm", 0.05, True),
        ("BA2_grp_sig10cm", 0.10, True),
    ]

    report = {}
    for seq in ("07", "09", "10"):
        print(f"\n==================== SEQUENCE {seq} ====================", flush=True)
        d, part, mask, X_he, scales, seg_items = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        intrinsics, ba2_segs = build_ba2_features(seq, part, scales, seg_items, max_cam_dist=35.0)
        n_feat_tot = sum(len(s["d0"]) for s in ba2_segs)
        n_obs_tot = sum(len(s["obs_fidx"]) for s in ba2_segs)
        print(f"  [BA2 features] total={n_feat_tot:,d}, 2D obs={n_obs_tot:,d}", flush=True)

        # Reference BA0 (fixed SfM 3D points, L0 & L1)
        X_ba0_l0, _ = solve_p2plane_6dof(X_he, seg_items, mode="L0_unweighted", outer_iters=4)
        X_ba0_l1, _ = solve_p2plane_6dof(X_he, seg_items, mode="L1_equal_1_over_N", outer_iters=4)
        e_b0 = evaluate_camera_lidar(X_ba0_l0, d.xgt)
        e_b1 = evaluate_camera_lidar(X_ba0_l1, d.xgt)
        print(
            f"  [BA0 Ref] L0={e_b0['translation_error_total_m']*100:.2f}cm/{e_b0['rotation_error_total_deg']:.3f}deg "
            f"{[round(v*100,1) for v in e_b0['translation_error_vector_camera_m']]} | "
            f"L1={e_b1['translation_error_total_m']*100:.2f}cm/{e_b1['rotation_error_total_deg']:.3f}deg"
        )

        seq_res = dict(
            ba0_l0=dict(t_cm=e_b0["translation_error_total_m"]*100, r_deg=e_b0["rotation_error_total_deg"], xyz_cm=[v*100 for v in e_b0["translation_error_vector_camera_m"]]),
            ba0_l1=dict(t_cm=e_b1["translation_error_total_m"]*100, r_deg=e_b1["rotation_error_total_deg"], xyz_cm=[v*100 for v in e_b1["translation_error_vector_camera_m"]]),
            ba2={},
        )
        print(f"  {'Config':18s} | {'HE t_cm':>7s} | {'HE xyz (cm)':>21s} | {'HE r_d':>6s} | {'GT t_cm':>7s} | {'d_t(H-G)':>8s} | {'d_med%':>6s} | {'px':>4s} | {'pln':>5s} | {'t':>4s}")
        print("  " + "-" * 108)
        for label, sig_p, grp_bal in configs:
            t0 = time.perf_counter()
            X_h, diag_h = solve_ba2(X_he, intrinsics, ba2_segs, sigma_plane_m=sig_p, group_balance=grp_bal)
            dt_s = time.perf_counter() - t0
            X_g, _ = solve_ba2(d.xgt, intrinsics, ba2_segs, sigma_plane_m=sig_p, group_balance=grp_bal)
            eh = evaluate_camera_lidar(X_h, d.xgt)
            eg = evaluate_camera_lidar(X_g, d.xgt)
            sol_dt = float(np.linalg.norm(X_h[:3, 3] - X_g[:3, 3]) * 100.0)
            xyz_cm = [v * 100.0 for v in eh["translation_error_vector_camera_m"]]
            rec = dict(
                he_t_cm=eh["translation_error_total_m"] * 100.0,
                he_xyz_cm=xyz_cm,
                he_r_deg=eh["rotation_error_total_deg"],
                gt_t_cm=eg["translation_error_total_m"] * 100.0,
                gt_r_deg=eg["rotation_error_total_deg"],
                sol_diff_t_cm=sol_dt,
                elapsed_s=dt_s,
                diag=diag_h,
            )
            seq_res["ba2"][label] = rec
            xyz_s = f"[{xyz_cm[0]:+5.1f},{xyz_cm[1]:+5.1f},{xyz_cm[2]:+5.1f}]"
            print(
                f"  {label:18s} | {rec['he_t_cm']:6.2f}c | {xyz_s:>21s} | {rec['he_r_deg']:6.3f} | "
                f"{rec['gt_t_cm']:6.2f}c | {sol_dt:7.3f}c | {diag_h['depth_shift_med_pct']:+5.2f}% | "
                f"{diag_h['reproj_med_px']:4.2f} | {diag_h['plane_med_cm']:4.1f}c | {dt_s:3.1f}s"
            )
        report[seq] = seq_res

    print("\n==================== 3-SEQ MEAN SUMMARY (HE_start, GT-free) ====================")
    for ref_k in ("ba0_l0", "ba0_l1"):
        ts = [report[s][ref_k]["t_cm"] for s in ("07", "09", "10")]
        rs = [report[s][ref_k]["r_deg"] for s in ("07", "09", "10")]
        print(f"  {ref_k:18s} | mean_t={np.mean(ts):5.2f}c ({ts[0]:.2f}/{ts[1]:.2f}/{ts[2]:.2f}) | mean_r={np.mean(rs):.3f}d")
    for label, _, _ in configs:
        ts = [report[s]["ba2"][label]["he_t_cm"] for s in ("07", "09", "10")]
        rs = [report[s]["ba2"][label]["he_r_deg"] for s in ("07", "09", "10")]
        ds = [report[s]["ba2"][label]["sol_diff_t_cm"] for s in ("07", "09", "10")]
        print(f"  {label:18s} | mean_t={np.mean(ts):5.2f}c ({ts[0]:.2f}/{ts[1]:.2f}/{ts[2]:.2f}) | mean_r={np.mean(rs):.3f}d | max_dt(H-G)={max(ds):.3f}c")

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
