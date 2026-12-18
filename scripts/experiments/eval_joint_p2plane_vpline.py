#!/usr/bin/env python3
"""Pilot Evaluation: Joint 6-DoF P2Plane + Vanishing-Point-Guided 2D-3D Line Reprojection.

Architecture (Coarse C3 -> Joint Fine):
  Stage 1 (Coarse): C3_C2F_NormalHybrid (100% GT-free) brings X within ~5-25 cm (~10 px).
  Stage 2 (Joint Fine, 3 outer iters with pixel gate 20 -> 12 -> 8 px):
      min_{R, t}  (1 / N_p) * sum_i rho_Cauchy(r_plane_i / 0.10 m)
                + lambda * (1 / (N_l + 30)) * sum_j sum_{s,e} rho_Cauchy(r_line_jq / 3.0 px)
  Also compares against pure 2-stage (VPLine-only refinement after C3) as an ablation.

3D Line Extraction (100% GT-free, 3 keyframes per MultiWin window: anc-20, anc, anc+20):
  - BALM2 adjacent orthogonal plane intersections (at anchor)
  - Local 5-scan LiDAR vertical poles/posts (at all 3 keyframes per window)
  - VP direction filter using R_cur (<= 5 deg) + 2D overlap >= 0.25.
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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import (
    build_local_lidar_cloud,
    detect_lsd_lines,
    extract_balm2_plane_intersections,
    extract_vertical_poles,
    load_kitti_K2,
    seg_overlap_ratio,
)
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals, solve_p2plane_normal_c2f
from eval_subwindow_multi_seq import extract_window_item
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def collect_p2plane_correspondences(X: np.ndarray, seg_items: list[dict], rad: float = 0.9, mp_w: float = 0.25, mp_g: float = 0.15):
    """Collect Fine-stage C3_NormalHybrid + M3 ground-clutter-filtered P2Plane correspondences."""
    T_lc = np.linalg.inv(X)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X[:3, :3]
    normal_cos_thresh = 0.866
    ray_cos_thresh = 0.174

    all_pc, all_c, all_n = [], [], []
    for item in seg_items:
        if item["tree"] is None or len(item["sfm_c"]) == 0:
            continue
        pc = item["sfm_c"]
        pl = pc @ R_lc.T + t_lc
        n_planes = len(item["plane_c"])
        k_cand = min(8, n_planes)
        dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
        if k_cand == 1:
            dists, nn = dists[:, None], nn[:, None]
        valid_cand = np.isfinite(dists) & (nn < n_planes)
        if not np.any(valid_cand):
            continue

        n_sfm_l = item["sfm_n"] @ R_cl
        has_n = item["sfm_has_n"]
        ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
        ray_l = ray_c @ R_cl

        nn_safe = np.where(valid_cand, nn, 0)
        cand_n = item["plane_n"][nn_safe]
        ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
        rdot = np.einsum("ni,nki->nk", ray_l, cand_n)

        cand_ok = valid_cand & np.where(has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh)
        has_any = np.any(cand_ok, axis=1)
        if not np.any(has_any):
            continue
        best_col = np.argmax(cand_ok[has_any], axis=1)
        sel_pts = np.flatnonzero(has_any)
        sel_pln = nn[sel_pts, best_col]

        pc_ok = pc[sel_pts]
        pl_ok = pl[sel_pts]
        c_ok = item["plane_c"][sel_pln]
        n_ok = item["plane_n"][sel_pln]
        grp_ok = item["plane_grp"][sel_pln]

        perp = np.abs(np.einsum("ij,ij->i", pl_ok - c_ok, n_ok))
        ok2 = perp <= np.where(grp_ok == 0, mp_g, mp_w)

        if np.any(ok2 & (grp_ok == 0)):
            g_sel = np.flatnonzero(ok2 & (grp_ok == 0))
            if item["raw_g_tree2d"] is None:
                ok2[g_sel] = False
            else:
                pts_g_xy = pl_ok[g_sel, :2]
                d2, idx2 = item["raw_g_tree2d"].query(pts_g_xy, k=5, distance_upper_bound=0.50)
                has_sup = np.all(np.isfinite(d2), axis=1)
                if np.any(has_sup):
                    raw_g_z = item["raw_g_xyz"][:, 2]
                    z_nbrs = raw_g_z[idx2[has_sup]]
                    z_med = np.median(z_nbrs, axis=1)
                    flat_ok = (np.max(z_nbrs, axis=1) - np.min(z_nbrs, axis=1)) <= 0.08
                    obs_free = np.ones(len(z_med), dtype=bool)
                    if item["raw_obs_tree2d"] is not None:
                        obs_z = item["raw_obs_xyz"][:, 2]
                        for ii, nlist in enumerate(item["raw_obs_tree2d"].query_ball_point(pts_g_xy[has_sup], r=0.60)):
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

        if np.any(ok2):
            all_pc.append(pc_ok[ok2])
            all_c.append(c_ok[ok2])
            all_n.append(n_ok[ok2])

    if not all_pc:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(all_pc), np.vstack(all_c), np.vstack(all_n)


def extract_line_frames(seq: str, multi_items: list[dict], T_glim: np.ndarray, lidar_dir: Path, img_dir: Path, K: np.ndarray):
    """Extract 3D lines + 2D LSD lines for 3 keyframes per window (anc-20, anc, anc+20)."""
    line_frames = []
    seen_f = set()
    n_tot = len(T_glim)
    for it in multi_items:
        af = it["anchor_frame"]
        for offset in (-20, 0, 20):
            f = af + offset
            if f < 4 or f >= n_tot - 4 or f in seen_f:
                continue
            img_p = img_dir / f"{f:06d}.png"
            if not img_p.is_file():
                continue
            seen_f.add(f)
            local_cloud = build_local_lidar_cloud(lidar_dir, T_glim, f, half_win=4)
            lines_3d = extract_vertical_poles(local_cloud)
            if offset == 0:
                lines_3d = extract_balm2_plane_intersections(it, local_cloud) + lines_3d
            if not lines_3d:
                continue
            segs_2d, l_norm, (H_img, W_img) = detect_lsd_lines(img_p, min_len_px=25.0)
            if len(segs_2d) == 0:
                continue
            KT_l = l_norm @ K
            KT_l_norm = np.maximum(np.linalg.norm(KT_l, axis=1), 1e-12)
            line_frames.append(dict(
                frame=f, lines_3d=lines_3d, segs_2d=segs_2d, l_norm=l_norm,
                KT_l_norm=KT_l_norm, H_img=H_img, W_img=W_img,
            ))
    return line_frames


def collect_vpline_correspondences(X: np.ndarray, line_frames: list[dict], K: np.ndarray, max_px: float = 15.0):
    """Match 3D lines to 2D LSD lines using VP direction filter (<=5 deg) + overlap >= 0.25 + pixel gate."""
    R, t = X[:3, :3], X[:3, 3]
    sin_5deg = np.sin(np.radians(5.0))
    pts_3d = []   # (2*M, 3) endpoints in LiDAR frame
    lines_2d = [] # (2*M, 3) normalized 2D line eq [a, b, c]

    for lf in line_frames:
        l_norm = lf["l_norm"]
        segs_2d = lf["segs_2d"]
        KT_l_norm = lf["KT_l_norm"]
        H_img, W_img = lf["H_img"], lf["W_img"]

        for l3 in lf["lines_3d"]:
            ps_c = R @ l3["ps"] + t
            pe_c = R @ l3["pe"] + t
            if ps_c[2] <= 1.5 or pe_c[2] <= 1.5:
                continue
            us = K @ ps_c; us = us[:2] / us[2]
            ue = K @ pe_c; ue = ue[:2] / ue[2]
            if not ((0 <= us[0] < W_img and 0 <= us[1] < H_img) or (0 <= ue[0] < W_img and 0 <= ue[1] < H_img)):
                continue

            vp_hat = K @ (R @ l3["d"])
            e_dir = np.abs(l_norm @ vp_hat) / KT_l_norm
            idx_vp = np.flatnonzero(e_dir <= sin_5deg)
            if len(idx_vp) == 0:
                continue

            l_vp = l_norm[idx_vp]
            s_vp = segs_2d[idx_vp]
            d_s = np.abs(l_vp[:, 0] * us[0] + l_vp[:, 1] * us[1] + l_vp[:, 2])
            d_e = np.abs(l_vp[:, 0] * ue[0] + l_vp[:, 1] * ue[1] + l_vp[:, 2])
            d_mean = 0.5 * (d_s + d_e)
            # Quick distance prefilter before overlap
            near = d_mean <= max_px
            if not np.any(near):
                continue

            best_err = 1e9
            best_l = None
            for m in np.flatnonzero(near):
                if seg_overlap_ratio(us, ue, s_vp[m, :2], s_vp[m, 2:4]) >= 0.25:
                    if d_mean[m] < best_err:
                        best_err = float(d_mean[m])
                        best_l = l_vp[m]
            if best_l is not None:
                pts_3d.append(l3["ps"])
                pts_3d.append(l3["pe"])
                lines_2d.append(best_l)
                lines_2d.append(best_l)

    if not pts_3d:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(pts_3d, dtype=np.float64), np.asarray(lines_2d, dtype=np.float64)


def solve_joint_p2plane_vpline(
    X_init: np.ndarray,
    seg_items: list[dict],
    line_frames: list[dict],
    K: np.ndarray,
    *,
    lam_line: float = 1.0,
    use_p2plane: bool = True,
    px_gates: tuple[float, ...] = (20.0, 12.0, 8.0),
    sigma_plane_m: float = 0.10,
    sigma_line_px: float = 3.0,
) -> tuple[np.ndarray, dict]:
    """Joint 6-DoF optimization of normalized Cauchy P2Plane + VP-guided 2D-3D Line Reprojection."""
    X = X_init.copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_plane": 0, "n_line_segs": 0}

    for max_px in px_gates:
        if use_p2plane:
            P_c, C_p, N_p = collect_p2plane_correspondences(X, seg_items)
        else:
            P_c, C_p, N_p = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
        P_l3, L_2d = collect_vpline_correspondences(X, line_frames, K, max_px=max_px)

        n_p = len(P_c)
        n_le = len(P_l3)  # 2 * n_line_segs
        if n_p + n_le < 12:
            break
        if not use_p2plane and n_le < 12:
            break

        # Normalized outer weights: plane sums to 1.0, line sums to lam_line * N_l / (N_l + 30)
        w_p = np.full(n_p, 1.0 / max(n_p, 1), dtype=np.float64) if n_p > 0 else np.zeros(0)
        n_segs = n_le / 2.0
        w_l_val = (lam_line / (n_segs + 30.0)) * 0.5 if use_p2plane else (1.0 / max(n_le, 1))
        w_l = np.full(n_le, w_l_val, dtype=np.float64) if n_le > 0 else np.zeros(0)
        w_all = np.concatenate([w_p, w_l])

        def outer_cauchy_unit(z: np.ndarray) -> np.ndarray:
            # Residuals are already pre-divided by sigma (dimensionless), so f_scale = 1.0
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0] = w_all * np.log1p(z)
            out[1] = w_all / (1.0 + z)
            out[2] = -w_all / ((1.0 + z) ** 2)
            return out

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            dR = Rotation.from_rotvec(xi[:3]).as_matrix()
            R = dR @ R0
            t = t0 + xi[3:6]
            parts = []
            if n_p > 0:
                pl_cur = (P_c - t) @ R
                r_p = np.einsum("ij,ij->i", pl_cur - C_p, N_p) / sigma_plane_m
                parts.append(r_p)
            if n_le > 0:
                pc_l = P_l3 @ R.T + t
                zc = np.maximum(pc_l[:, 2], 0.5)
                u = fx * pc_l[:, 0] / zc + cx
                v = fy * pc_l[:, 1] / zc + cy
                r_l = (L_2d[:, 0] * u + L_2d[:, 1] * v + L_2d[:, 2]) / sigma_line_px
                parts.append(r_l)
            return np.concatenate(parts)

        res = least_squares(
            fun, np.zeros(6, dtype=np.float64),
            method="trf", loss=outer_cauchy_unit,
            x_scale="jac", max_nfev=60,
            ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new
        last_diag = {"n_plane": int(n_p), "n_line_segs": int(n_le // 2)}

    return X, last_diag


def run_seq(seq: str):
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=False, lag=10,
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
    imgs = load_registered_images(sfm_dir / "images.bin")
    frame_to_img = {}
    for _, rec in imgs.items():
        fid = frame_id_from_name(rec.name)
        q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
        R_cw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        t_cw = np.asarray(rec.tvec, dtype=np.float64)
        frame_to_img[fid] = (rec.image_id, R_cw, t_cw)
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))

    glim_path = Path(G64_PATTERN.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K = load_kitti_K2(seq)

    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_item(seq, k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
            if it["tree"] is not None and len(it["sfm_c"]) > 0:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    line_frames = extract_line_frames(seq, multi_items, T_glim, lidar_dir, img_dir, K)

    # Stage 1: C3_C2F_NormalHybrid (100% GT-free)
    X_c3, _ = solve_p2plane_normal_c2f(X_he, multi_items, mode="C3_C2F_NormalHybrid")
    ev_c3 = evaluate_camera_lidar(X_c3, d.xgt)
    xyz_c3 = (X_c3[:3, 3] - d.xgt[:3, 3]) * 100.0
    print(
        f"\n=== KITTI {seq} (win={len(multi_items)}, line_kf={len(line_frames)}, {time.time()-t0:.1f}s) ===",
        flush=True,
    )
    print(
        f"  {'Stage1_C3_Only':20s} | t={ev_c3['translation_error_total_m']*100:5.2f}cm "
        f"xyz=({xyz_c3[0]:+5.2f},{xyz_c3[1]:+5.2f},{xyz_c3[2]:+5.2f}) | r={ev_c3['rotation_error_total_deg']:.3f}deg",
        flush=True,
    )

    out = {
        "Stage1_C3_Only": {
            "t_cm": round(float(ev_c3["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_c3["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz_c3],
        }
    }

    configs = [
        ("Joint_lam0.5", 0.5, True),
        ("Joint_lam2.0", 2.0, True),
        ("Joint_lam5.0", 5.0, True),
        ("Stage2_LineOnly", 1.0, False),
    ]
    for name, lam, use_p in configs:
        X_opt, diag = solve_joint_p2plane_vpline(X_c3, multi_items, line_frames, K, lam_line=lam, use_p2plane=use_p)
        ev_opt = evaluate_camera_lidar(X_opt, d.xgt)
        xyz = (X_opt[:3, 3] - d.xgt[:3, 3]) * 100.0
        out[name] = {
            "t_cm": round(float(ev_opt["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_opt["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            "n_plane": diag["n_plane"],
            "n_line_segs": diag["n_line_segs"],
        }
        print(
            f"  {name:20s} | t={ev_opt['translation_error_total_m']*100:5.2f}cm "
            f"xyz=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f}) | r={ev_opt['rotation_error_total_deg']:.3f}deg | "
            f"n_p={diag['n_plane']} n_l={diag['n_line_segs']}",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["03", "04", "06", "07", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_joint_p2plane_vpline_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seqs": args.seqs, "results": {}}
    for seq in args.seqs:
        summary["results"][seq] = run_seq(seq)

    print("\n==================== 6-SEQ SUMMARY ====================")
    for name in ("Stage1_C3_Only", "Joint_lam0.5", "Joint_lam2.0", "Joint_lam5.0", "Stage2_LineOnly"):
        ts = [summary["results"][s][name]["t_cm"] for s in args.seqs]
        rs = [summary["results"][s][name]["r_deg"] for s in args.seqs]
        print(f"  {name:20s} | MEAN t={np.mean(ts):5.2f}cm med={np.median(ts):5.2f}cm | MEAN r={np.mean(rs):.3f}deg | per={dict(zip(args.seqs, ts))}")

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
