#!/usr/bin/env python3
"""3-in-1 Surgical Diagnostics addressing GPT peer review on KITTI 07, 09, 10 (batch64_times 64ch):
  1. Controlled Same-Extractor Comparison:
     P0 (GLIM64 + 1.0m PCA) vs P1 (BALM2 + 1.0m PCA) vs P2 (GT + 1.0m PCA) vs P3 (BALM2 native)
     + direct solution diff d_t = ||t_HE - t_GT||, d_R = ||Log(R_HE R_GT^T)||.
  2. GT-Linearization Group-wise Gradient & Predicted Shift:
     Delta_xi_g = -H^{-1} g_g for ground / wall_X / wall_Y under L0, L1, L2.
  3. Scale-only Oracle Diagnosis (including 50/50 split-point cross-check):
     Fix X = X_gt -> optimize per-segment delta_k* -> refit 6-DoF X with s_k* fixed.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Settings, run_balm2
from diagnose_p2plane_bias import filter_seg_items, load_gt_lidar_se3
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, build_segment_data, load_glim_se3, solve_p2plane_6dof
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.io.kitti import accumulate_kitti_rigid_window


def extract_uniform_pca_planes(xyz: np.ndarray, sids: np.ndarray, vox_size: float = 1.0):
    """Identical 1.0m uniform voxel PCA plane extractor for P0 (GLIM), P1 (BALM2), P2 (GT)."""
    keys = np.floor(xyz / vox_size).astype(np.int32)
    packed = (
        (keys[:, 0].astype(np.int64) + 100000) * 10000000000
        + (keys[:, 1].astype(np.int64) + 100000) * 100000
        + (keys[:, 2].astype(np.int64) + 100000)
    )
    order = np.argsort(packed)
    packed_s = packed[order]
    xyz_s = xyz[order]
    sid_s = sids[order]
    splits = np.flatnonzero(np.diff(packed_s)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(packed_s)]

    cs, ns, ths, grps = [], [], [], []
    for l_i, r_i in zip(starts, ends):
        if r_i - l_i < 60:
            continue
        if len(np.unique(sid_s[l_i:r_i])) < 4:
            continue
        pts = xyz_s[l_i:r_i]
        cen = pts.mean(axis=0)
        dif = pts - cen
        cov = (dif.T @ dif) / len(pts)
        eig, vec = np.linalg.eigh(cov)
        if eig[1] < 0.04:
            continue
        th = float(np.sqrt(max(eig[0], 0.0)))
        if th > 0.08 or (eig[0] / eig[1]) > (1.0 / 16.0):
            continue
        nv = vec[:, 0].copy()
        abs_nz = abs(nv[2])
        if abs_nz >= 0.90 and -2.6 <= cen[2] <= -1.0:
            if nv[2] < 0:
                nv = -nv
            grp = 0
        elif abs_nz <= 0.35:
            if np.dot(nv, cen) > 0:
                nv = -nv
            grp = 1 if abs(nv[0]) >= abs(nv[1]) else 2
        else:
            continue
        cs.append(cen)
        ns.append(nv)
        ths.append(th)
        grps.append(grp)

    return (
        np.asarray(cs, dtype=np.float64),
        np.asarray(ns, dtype=np.float64),
        np.asarray(ths, dtype=np.float64),
        np.asarray(grps, dtype=np.int64),
    )


def build_p0_p1_p2_planes(seq: str, d, part, scan_stride: int = 2, vox_size: float = 1.0):
    """Build identical 1.0m PCA planes for P0 (GLIM64), P1 (BALM2 poses), P2 (GT poses)."""
    glim_path = Path(G64_PATTERN.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    T_gt = load_gt_lidar_se3(seq)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    times_path = KITTI / f"data_odometry_calib/sequences/{seq}/times.txt"

    p0_list, p1_list, p2_list = [], [], []
    for k, (a, b) in enumerate(part.intervals):
        mid = (a + b) // 2
        w_start = max(a, mid - 40)
        w_stop = min(b, mid + 41)
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
        if len(frame_ids) < 10:
            frame_ids = [int(d.ids[idx]) for idx in range(a, b, scan_stride)]
        anc_local = len(frame_ids) // 2
        anc_frame = frame_ids[anc_local]
        scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

        cloud_a0 = accumulate_kitti_rigid_window(
            lidar_dir, glim_path, times_path, frame_ids,
            target_frame_id=anc_frame, glim_first_frame=0,
            min_range_m=0.5, max_range_m=65.0,
        )
        xyz_a0 = cloud_a0.xyz.astype(np.float64)
        sids = cloud_a0.scan_id

        # P0: GLIM64 poses
        p0_list.append(extract_uniform_pca_planes(xyz_a0, sids, vox_size))

        # P1: BALM2 poses (same extractor!)
        res_b = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2, export_planes=False))
        T_a0_rel = np.linalg.inv(T_glim[anc_frame])[None] @ T_glim[frame_ids]
        T_b_rel = np.linalg.inv(res_b.poses_world_lidar[anc_local])[None] @ res_b.poses_world_lidar
        D_b = T_b_rel @ np.linalg.inv(T_a0_rel)
        xyz_b = np.empty_like(xyz_a0)
        for s in range(len(frame_ids)):
            m = sids == s
            xyz_b[m] = xyz_a0[m] @ D_b[s, :3, :3].T + D_b[s, :3, 3]
        p1_list.append(extract_uniform_pca_planes(xyz_b, sids, vox_size))

        # P2: GT poses (same extractor!)
        T_gt_rel = np.linalg.inv(T_gt[anc_frame])[None] @ T_gt[frame_ids]
        D_gt = T_gt_rel @ np.linalg.inv(T_a0_rel)
        xyz_gt = np.empty_like(xyz_a0)
        for s in range(len(frame_ids)):
            m = sids == s
            xyz_gt[m] = xyz_a0[m] @ D_gt[s, :3, :3].T + D_gt[s, :3, 3]
        p2_list.append(extract_uniform_pca_planes(xyz_gt, sids, vox_size))

    return p0_list, p1_list, p2_list


def gt_gradient_analysis(X_gt: np.ndarray, seg_items: list[dict], mode: str, f_scale: float = 0.10, n0_sat: float = 500.0, group_alphas=(0.25, 0.375, 0.375)):
    """Compute exact 6x6 Gauss-Newton H_g, g_g, and predicted shift Delta_xi_g = -H^{-1} g_g at X_gt."""
    T_lc = np.linalg.inv(X_gt)
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]

    all_pc, all_c, all_n, all_grp, all_q = [], [], [], [], []
    for item in seg_items:
        pc = item["sfm_c"]
        if len(pc) == 0:
            continue
        pl = pc @ R_lc.T + t_lc
        dists, nn = item["tree"].query(pl, k=1, workers=-1)
        c_m = item["plane_c"][nn]
        n_m = item["plane_n"][nn]
        perp = np.abs(np.einsum("ij,ij->i", pl - c_m, n_m))
        ok = (dists <= 0.9) & (perp <= 0.25)
        if not np.any(ok):
            continue
        nn_ok = nn[ok]
        vox_counts = np.bincount(nn_ok, minlength=len(item["plane_c"]))
        w_vox = 1.0 / np.sqrt(np.maximum(vox_counts[nn_ok], 1.0))
        th_ok = item["plane_th"][nn_ok]
        w_th = 0.054 / np.sqrt(0.05**2 + th_ok**2)
        all_pc.append(pc[ok])
        all_c.append(c_m[ok])
        all_n.append(n_m[ok])
        all_grp.append(item["plane_grp"][nn_ok])
        all_q.append(item["sfm_w"][ok] * w_vox * w_th)

    P_c = np.vstack(all_pc)
    C_l = np.vstack(all_c)
    N_l = np.vstack(all_n)
    G_id = np.concatenate(all_grp)
    Q_w = np.concatenate(all_q)

    N_tot = len(P_c)
    n_g = np.array([int(np.sum(G_id == g)) for g in range(3)], dtype=float)
    if mode == "L0_unweighted":
        w_outer = np.ones(N_tot) / max(N_tot, 1)
    elif mode == "L1_equal_1_over_N":
        w_outer = np.zeros(N_tot)
        for g in range(3):
            if n_g[g] > 0:
                w_outer[G_id == g] = (1.0 / 3.0) / n_g[g]
    else:
        w_outer = np.zeros(N_tot)
        for g in range(3):
            mg = G_id == g
            if not np.any(mg):
                continue
            q2_sum = float(np.sum(Q_w[mg] ** 2))
            q_norm2 = (Q_w[mg] ** 2) / max(q2_sum / n_g[g], 1e-12)
            w_outer[mg] = (group_alphas[g] / (n_g[g] + n0_sat)) * q_norm2

    # Residual r_i = n_i^T (R^T (p_C - t) - c_i)
    p_l = (P_c - t_gt[None, :]) @ R_gt
    r = np.einsum("ij,ij->i", p_l - C_l, N_l)
    # Analytic 6D Jacobian J_i = [dr/d_rotvec_left_cam (3), dr/d_t_cam (3)]
    # R(dx) = (I + [dx]x) R_gt => R(dx)^T (p_C - t) = R_gt^T (I - [dx]x)(p_C - t)
    #   = R_gt^T(p_C - t) - R_gt^T (dx x (p_C - t)) = p_l + R_gt^T ((p_C - t) x dx)
    # So dr/d_dx = (R_gt n_i)^T [p_C - t]x = ((p_C - t) x (R_gt n_i))^T ? Wait:
    # a^T (b x dx) = (a x b)^T dx, with a = R_gt n_i, b = p_C - t => dr/d_rot = ((R_gt n_i) x (p_C - t))
    # Let's verify sign: (I - [dx]x) b = b - dx x b = b + b x dx.
    # Dot with a = R_gt n_i: a . (b x dx) = (a x b) . dx. Exact!
    Rn = N_l @ R_gt.T  # (N, 3)
    diff_c = P_c - t_gt[None, :]
    J_rot = np.cross(Rn, diff_c)
    J_t = -Rn
    J = np.hstack([J_rot, J_t])  # (N, 6)

    # Effective Cauchy weight: w_bar = w_outer / (1 + (r / f_scale)^2) / f_scale^2
    w_bar = w_outer / (1.0 + (r / f_scale) ** 2) / (f_scale ** 2)

    H_groups = []
    g_groups = []
    for grp in range(3):
        mg = G_id == grp
        Jg = J[mg]
        rg = r[mg]
        wg = w_bar[mg]
        Hg = (Jg.T * wg) @ Jg
        gg = Jg.T @ (wg * rg)
        H_groups.append(Hg)
        g_groups.append(gg)

    H_tot = sum(H_groups)
    H_inv = np.linalg.pinv(H_tot)
    g_tot = sum(g_groups)
    dxi_tot = -H_inv @ g_tot

    names = ["ground", "wall_X", "wall_Y"]
    out = dict(
        pred_total_t_cm=(dxi_tot[3:] * 100.0).tolist(),
        pred_total_r_deg=np.rad2deg(dxi_tot[:3]).tolist(),
        groups={},
    )
    for grp, gname in enumerate(names):
        dxi_g = -H_inv @ g_groups[grp]
        mg = G_id == grp
        out["groups"][gname] = dict(
            n=int(mg.sum()),
            eff_weight_sum=float(np.sum(w_bar[mg]) * (f_scale ** 2)),
            r_signed_med_cm=float(np.median(r[mg]) * 100.0) if np.any(mg) else 0.0,
            H_diag_xyz=[float(H_groups[grp][3, 3]), float(H_groups[grp][4, 4]), float(H_groups[grp][5, 5])],
            g_xyz=[float(g_groups[grp][3]), float(g_groups[grp][4]), float(g_groups[grp][5])],
            pred_dtx_cm=float(dxi_g[3] * 100.0),
            pred_dty_cm=float(dxi_g[4] * 100.0),
            pred_dtz_cm=float(dxi_g[5] * 100.0),
        )
    return out


def scale_only_oracle(X_gt: np.ndarray, X_he: np.ndarray, seg_items: list[dict], f_scale: float = 0.10):
    """Fix X = X_gt -> optimize per-segment delta_k* on even-indexed SfM points (and all points)
    -> freeze s_k* -> refit 6-DoF X on odd-indexed SfM points (held-out!) and all points.
    """
    T_lc = np.linalg.inv(X_gt)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]

    def fit_deltas(items_sub):
        deltas = []
        for item in items_sub:
            pc = item["sfm_c"]
            if len(pc) < 20:
                deltas.append(0.0)
                continue
            # Match at X_gt
            pl0 = pc @ R_lc.T + t_lc
            dists, nn = item["tree"].query(pl0, k=1, workers=-1)
            c_m = item["plane_c"][nn]
            n_m = item["plane_n"][nn]
            perp = np.abs(np.einsum("ij,ij->i", pl0 - c_m, n_m))
            ok = (dists <= 1.2) & (perp <= 0.40)
            if ok.sum() < 20:
                deltas.append(0.0)
                continue
            pc_ok = pc[ok]
            c_ok = c_m[ok]
            n_ok = n_m[ok]
            def res(d_arr):
                s_mul = float(np.exp(d_arr[0]))
                pl = (s_mul * pc_ok) @ R_lc.T + t_lc
                return np.einsum("ij,ij->i", pl - c_ok, n_ok) / f_scale
            sol = least_squares(res, [0.0], bounds=([-0.05], [0.05]), loss="cauchy", f_scale=1.0)
            deltas.append(float(sol.x[0]))
        return deltas

    # 50/50 split: fit deltas on even points, evaluate 6-DoF X on odd points (zero same-point leakage!)
    even_items, odd_items = [], []
    for it in seg_items:
        ev = dict(it, sfm_c=it["sfm_c"][::2], sfm_w=it["sfm_w"][::2])
        od = dict(it, sfm_c=it["sfm_c"][1::2], sfm_w=it["sfm_w"][1::2])
        even_items.append(ev)
        odd_items.append(od)

    deltas_all = fit_deltas(seg_items)
    deltas_even = fit_deltas(even_items)

    def rescale_items(items, deltas):
        out = []
        for it, dk in zip(items, deltas):
            out.append(dict(it, sfm_c=it["sfm_c"] * np.exp(dk)))
        return out

    items_all_rescaled = rescale_items(seg_items, deltas_all)
    items_odd_rescaled = rescale_items(odd_items, deltas_even)

    out = dict(
        deltas_all_pct=[round((np.exp(d) - 1.0) * 100.0, 3) for d in deltas_all],
        deltas_even_pct=[round((np.exp(d) - 1.0) * 100.0, 3) for d in deltas_even],
        fits={},
    )
    for tag, items_use in [("all_rescaled", items_all_rescaled), ("odd_heldout_rescaled", items_odd_rescaled)]:
        out["fits"][tag] = {}
        for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
            X_opt, _ = solve_p2plane_6dof(X_he, items_use, mode=mode, outer_iters=4, n0_sat=500.0, group_alphas=(0.25, 0.375, 0.375), f_scale=0.10)
            e = evaluate_camera_lidar(X_opt, X_gt)
            out["fits"][tag][mode] = dict(
                t_cm=e["translation_error_total_m"] * 100.0,
                xyz_cm=[v * 100.0 for v in e["translation_error_vector_camera_m"]],
                r_deg=e["rotation_error_total_deg"],
            )
    return out


def main():
    out_dir = ROOT / "outputs/gpt_review_diag_20261217"
    out_dir.mkdir(parents=True, exist_ok=False)

    report = {}
    for seq in ("07", "09", "10"):
        print(f"\n==================== SEQUENCE {seq} ====================", flush=True)
        d, part, mask, X_he, scales, seg_p3 = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        p0, p1, p2 = build_p0_p1_p2_planes(seq, d, part, scan_stride=2, vox_size=1.0)
        seg_p0 = filter_seg_items(seg_p3, gt_planes=p0)
        seg_p1 = filter_seg_items(seg_p3, gt_planes=p1)
        seg_p2 = filter_seg_items(seg_p3, gt_planes=p2)

        # --- Diag 1: Same-Extractor P0/P1/P2 vs P3 + solution diff d_t, d_R ---
        print("\n[Diag 1: Same-Extractor P0(GLIM) / P1(BALM2) / P2(GT) vs P3(BALM2-native)]")
        d1 = {}
        for pname, items in [("P0_GLIM_PCA1m", seg_p0), ("P1_BALM2_PCA1m", seg_p1), ("P2_GT_PCA1m", seg_p2), ("P3_BALM2_native", seg_p3)]:
            d1[pname] = {}
            for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
                X_h, _ = solve_p2plane_6dof(X_he, items, mode=mode, outer_iters=4)
                X_g, _ = solve_p2plane_6dof(d.xgt, items, mode=mode, outer_iters=4)
                eh = evaluate_camera_lidar(X_h, d.xgt)
                eg = evaluate_camera_lidar(X_g, d.xgt)
                sol_dt_cm = float(np.linalg.norm(X_h[:3, 3] - X_g[:3, 3]) * 100.0)
                sol_dr_deg = float(np.rad2deg(Rotation.from_matrix(X_h[:3, :3] @ X_g[:3, :3].T).magnitude()))
                d1[pname][mode] = dict(
                    he_t_cm=eh["translation_error_total_m"] * 100.0,
                    he_xyz_cm=[v * 100.0 for v in eh["translation_error_vector_camera_m"]],
                    he_r_deg=eh["rotation_error_total_deg"],
                    gt_t_cm=eg["translation_error_total_m"] * 100.0,
                    sol_diff_t_cm=sol_dt_cm,
                    sol_diff_r_deg=sol_dr_deg,
                )
            r0 = d1[pname]["L0_unweighted"]
            r1 = d1[pname]["L1_equal_1_over_N"]
            r2 = d1[pname]["L2_saturated"]
            print(
                f"  {pname:16s} | L0={r0['he_t_cm']:5.2f}c/{r0['he_r_deg']:.3f}d (d={r0['sol_diff_t_cm']:.2f}c) "
                f"| L1={r1['he_t_cm']:5.2f}c/{r1['he_r_deg']:.3f}d "
                f"| L2={r2['he_t_cm']:5.2f}c/{r2['he_r_deg']:.3f}d (xyz={[round(v,1) for v in r2['he_xyz_cm']]})"
            )

        # --- Diag 2: GT-Linearization Group Gradient & Predicted Shift ---
        print("\n[Diag 2: GT-Linearization Group-wise Predicted Shift Delta_t_g = -(H^-1 g_g)_t (cm)]")
        d2 = {}
        for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
            ga = gt_gradient_analysis(d.xgt, seg_p3, mode)
            d2[mode] = ga
            pt = [round(v, 2) for v in ga["pred_total_t_cm"]]
            print(f"  {mode:18s} | Total pred_dt={pt} cm")
            for gname in ("ground", "wall_X", "wall_Y"):
                gg = ga["groups"][gname]
                print(
                    f"    {gname:7s}: n={gg['n']:5d} r_med={gg['r_signed_med_cm']:+5.2f}c "
                    f"pred_dt=[{gg['pred_dtx_cm']:+5.2f}, {gg['pred_dty_cm']:+5.2f}, {gg['pred_dtz_cm']:+5.2f}] cm"
                )

        # --- Diag 3: Scale-only Oracle ---
        print("\n[Diag 3: Scale-only Oracle (X=GT -> delta_k* -> refit 6-DoF X from HE_start)]")
        d3 = scale_only_oracle(d.xgt, X_he, seg_p3)
        print(f"  delta_k* (all, %):  {d3['deltas_all_pct']}")
        print(f"  delta_k* (even, %): {d3['deltas_even_pct']}")
        for tag in ("all_rescaled", "odd_heldout_rescaled"):
            f0 = d3["fits"][tag]["L0_unweighted"]
            f1 = d3["fits"][tag]["L1_equal_1_over_N"]
            f2 = d3["fits"][tag]["L2_saturated"]
            print(
                f"  {tag:21s} | L0={f0['t_cm']:5.2f}c/{f0['r_deg']:.3f}d {[round(v,1) for v in f0['xyz_cm']]} "
                f"| L1={f1['t_cm']:5.2f}c/{f1['r_deg']:.3f}d "
                f"| L2={f2['t_cm']:5.2f}c/{f2['r_deg']:.3f}d {[round(v,1) for v in f2['xyz_cm']]}"
            )

        report[seq] = dict(diag1_same_extractor=d1, diag2_gt_gradient=d2, diag3_scale_oracle=d3)

    # 3-seq summary
    print("\n==================== 3-SEQ SUMMARY ====================")
    print("[Diag 1 Mean (HE_start)]")
    for pname in ("P0_GLIM_PCA1m", "P1_BALM2_PCA1m", "P2_GT_PCA1m", "P3_BALM2_native"):
        for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
            ts = [report[s]["diag1_same_extractor"][pname][mode]["he_t_cm"] for s in ("07", "09", "10")]
            rs = [report[s]["diag1_same_extractor"][pname][mode]["he_r_deg"] for s in ("07", "09", "10")]
            ds = [report[s]["diag1_same_extractor"][pname][mode]["sol_diff_t_cm"] for s in ("07", "09", "10")]
            print(f"  {pname:16s} {mode[:2]} | mean_t={np.mean(ts):5.2f}c ({ts[0]:.1f}/{ts[1]:.1f}/{ts[2]:.1f}) | mean_r={np.mean(rs):.3f}d | max_sol_dt={max(ds):.3f}c")

    print("\n[Diag 3 Scale-only Oracle Mean (odd_heldout_rescaled)]")
    for mode in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
        ts = [report[s]["diag3_scale_oracle"]["fits"]["odd_heldout_rescaled"][mode]["t_cm"] for s in ("07", "09", "10")]
        rs = [report[s]["diag3_scale_oracle"]["fits"]["odd_heldout_rescaled"][mode]["r_deg"] for s in ("07", "09", "10")]
        print(f"  heldout_oracle {mode[:2]} | mean_t={np.mean(ts):5.2f}c ({ts[0]:.1f}/{ts[1]:.1f}/{ts[2]:.1f}) | mean_r={np.mean(rs):.3f}d")

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
