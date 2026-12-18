#!/usr/bin/env python3
"""Full 11-Sequence Evaluation (KITTI 00-10):
3-Way Joint Calibration = 3D BALM2 P2Plane (M3) + 2D Ray-Plane (PBA_LiDARPose, Sat)
                          + LiDAR Depth-Jump <-> Image Edge Distance-Transform (DT).

Key motivation:
  - Joint_C3_PBALid_Sat already achieves 4.05 cm / 0.161 deg on 8 urban sequences,
    but planar terms suffer foliage penetration bias on KITTI 03 (hedges -> tz=-17cm)
    and low wall_X support on straight KITTI 04 (27.2 cm).
  - Single-scan LiDAR foreground depth-jump silhouettes (poles, signs, trunks, building corners)
    projected onto Canny Image Distance Transform (DT) are immune to foliage penetration
    (verified peak at tz=-3..0 cm on KITTI 03).

Compares (all 100% GT-free, HE_start, plus GT_start d_sol):
  1. C3_Baseline
  2. Joint_C3_PBALid_Sat   (existing champion: 4.05 cm urban8 / 7.70 cm non-hwy10)
  3. Joint_3Way_lam0.5     (+ LiDAR Depth-Jump DT, lambda_dt = 0.5)
  4. Joint_3Way_lam1.5     (+ LiDAR Depth-Jump DT, lambda_dt = 1.5)
  5. DT_Only_After_Joint   (ablation: pure DT edge refinement starting from Joint_C3_PBALid_Sat)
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

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_p2plane_vpline import collect_p2plane_correspondences
from eval_normal_c2f_calib import attach_sfm_normals, solve_p2plane_normal_c2f
from eval_pbacalib_rayplane import (
    build_pba_observations,
    extract_window_with_poses,
    solve_pbacalib,
)
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def extract_dt_frames(
    seq: str,
    n_total_frames: int,
    lidar_dir: Path,
    img_dir: Path,
    *,
    n_keyframes: int = 24,
    max_pts_per_frame: int = 600,
) -> list[dict]:
    """Extract evenly spaced keyframes with Canny Distance Transform maps & foreground LiDAR depth-jump points."""
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    fids = sorted(set(np.linspace(f_start, f_end, min(n_keyframes, f_end - f_start)).round().astype(int).tolist()))

    dt_frames = []
    for f in fids:
        img_p = img_dir / f"{f:06d}.png"
        bin_p = lidar_dir / f"{f:06d}.bin"
        if not img_p.is_file() or not bin_p.is_file():
            continue
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        H, W = gray.shape
        blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
        edges = cv2.Canny(blur, 60, 150)
        dt_map = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5).astype(np.float32)
        # Mild smoothing for clean numerical derivatives
        dt_map = cv2.GaussianBlur(dt_map, (3, 3), 0.7)

        raw = np.fromfile(bin_p, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        rng = np.linalg.norm(raw, axis=1)
        dr = np.abs(np.diff(rng))
        jump_idx = np.flatnonzero(dr > 0.6)
        if len(jump_idx) == 0:
            continue
        # Foreground (closer) side of each range discontinuity
        fg_idx = np.where(rng[jump_idx] < rng[jump_idx + 1], jump_idx, jump_idx + 1)
        fg_idx = np.unique(fg_idx)
        pts = raw[fg_idx]
        # Above-ground forward silhouette points (poles, trunks, signs, corners, cars)
        m = (pts[:, 0] >= 3.0) & (pts[:, 0] <= 28.0) & (np.abs(pts[:, 1]) <= 18.0) & (pts[:, 2] >= -1.2)
        pts = pts[m]
        if len(pts) < 20:
            continue
        if len(pts) > max_pts_per_frame:
            sub = np.linspace(0, len(pts) - 1, max_pts_per_frame).round().astype(int)
            pts = pts[sub]
        dt_frames.append(dict(frame=f, pts=pts, dt=dt_map, H=H, W=W))
    return dt_frames


def bilinear_sample_dt(dt_map: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation of DT map at floating-point pixel coords (u, v)."""
    H, W = dt_map.shape
    u_c = np.clip(u, 0.0, W - 1.001)
    v_c = np.clip(v, 0.0, H - 1.001)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0]
    v10 = dt_map[y0, x0 + 1]
    v01 = dt_map[y0 + 1, x0]
    v11 = dt_map[y0 + 1, x0 + 1]
    return (1.0 - dx) * (1.0 - dy) * v00 + dx * (1.0 - dy) * v10 + (1.0 - dx) * dy * v01 + dx * dy * v11


def solve_joint_3way_dt(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    lam_dt: float = 0.5,
    dt_only: bool = False,
    outer_iters: int = 2,
    f_scale_pba_px: float = 2.0,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
) -> tuple[np.ndarray, dict]:
    """6-DoF Joint Optimization: 3D P2Plane (M3) + 2D PBA_LiDARPose (Sat) + LiDAR Depth-Jump Edge DT."""
    X = X_init.copy()
    K_inv = np.linalg.inv(K)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_plane": 0, "n_pba": 0, "n_dt": 0, "med_dt_px": None}

    for _ in range(outer_iters):
        # 1. Collect DT points currently inside image and within dt_gate_px
        R_cur, t_cur = X[:3, :3], X[:3, 3]
        dt_active = []
        n_dt_tot = 0
        for df in dt_frames:
            pts = df["pts"]
            pc = pts @ R_cur.T + t_cur
            ok = pc[:, 2] >= 2.0
            if not np.any(ok):
                continue
            pts_ok = pts[ok]
            pc_ok = pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
            if not np.any(in_b):
                continue
            pts_b = pts_ok[in_b]
            d_vals = bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
            keep_dt = d_vals <= dt_gate_px
            if np.any(keep_dt):
                dt_active.append((pts_b[keep_dt], df["dt"], df["W"], df["H"]))
                n_dt_tot += int(np.sum(keep_dt))

        if n_dt_tot < 50:
            break

        # 2. Collect P2Plane + PBA_LiDARPose terms (unless dt_only)
        n_p, n_k = 0, 0
        P_c = C_p = N_p = np.zeros((0, 3))
        q_ik = u_jk = n_l = c_dot_n = R_ji_lid = t_ji_lid = None

        if not dt_only:
            P_c, C_p, N_p = collect_p2plane_correspondences(X, multi_items)
            n_p = len(P_c)
            obs = build_pba_observations(X, multi_items, images_2d, K_inv)
            if obs is not None and len(obs["q_ik"]) >= 500:
                q_all = obs["q_ik"]
                u_all = obs["u_jk"]
                nl_all = obs["n_l"]
                cdn_all = np.einsum("ij,ij->i", obs["c_l"], nl_all)
                Rl_all, tl_all = obs["R_ji_lid"], obs["t_ji_lid"]

                # Filter > 25px initial outliers
                Rn = nl_all @ R_cur.T
                num = Rn @ t_cur + cdn_all
                den = np.einsum("ij,ij->i", q_all, Rn)
                den_s = np.where(np.abs(den) < 1e-4, np.where(den >= 0, 1e-4, -1e-4), den)
                p_ik = np.clip(num / den_s, 0.5, 80.0)[:, None] * q_all
                p_lj = np.einsum("nij,nj->ni", Rl_all, (p_ik - t_cur) @ R_cur) + tl_all
                p_jk = p_lj @ R_cur.T + t_cur
                zc = np.maximum(p_jk[:, 2], 0.5)
                e0 = np.hypot(fx * p_jk[:, 0] / zc + cx - u_all[:, 0], fy * p_jk[:, 1] / zc + cy - u_all[:, 1])
                kp = e0 <= 25.0
                if int(np.sum(kp)) >= 500:
                    q_ik, u_jk, n_l, c_dot_n = q_all[kp], u_all[kp], nl_all[kp], cdn_all[kp]
                    R_ji_lid, t_ji_lid = Rl_all[kp], tl_all[kp]
                    n_k = int(np.sum(kp))

        # Build normalized outer weights
        w_parts = []
        if n_p > 0:
            w_parts.append(np.full(n_p, 1.0 / n_p, dtype=np.float64))
        if n_k > 0:
            w_parts.append(np.full(2 * n_k, 1.0 / (2.0 * (n_k + 1500.0)), dtype=np.float64))
        w_dt_val = (1.0 / n_dt_tot) if dt_only else (lam_dt / n_dt_tot)
        w_parts.append(np.full(n_dt_tot, w_dt_val, dtype=np.float64))
        w_all = np.concatenate(w_parts)

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0] = w_all * np.log1p(z)
            out[1] = w_all / (1.0 + z)
            out[2] = -w_all / ((1.0 + z) ** 2)
            return out

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            res_parts = []
            if n_p > 0:
                pl_cur = (P_c - t) @ R
                res_parts.append(np.einsum("ij,ij->i", pl_cur - C_p, N_p) / 0.10)
            if n_k > 0:
                Rn = n_l @ R.T
                num = Rn @ t + c_dot_n
                den = np.einsum("ij,ij->i", q_ik, Rn)
                den_s = np.where(np.abs(den) < 1e-4, np.where(den >= 0, 1e-4, -1e-4), den)
                p_ik = np.clip(num / den_s, 0.5, 80.0)[:, None] * q_ik
                p_lj = np.einsum("nij,nj->ni", R_ji_lid, (p_ik - t) @ R) + t_ji_lid
                p_jk = p_lj @ R.T + t
                zc = np.maximum(p_jk[:, 2], 0.5)
                du = (fx * p_jk[:, 0] / zc + cx - u_jk[:, 0]) / f_scale_pba_px
                dv = (fy * p_jk[:, 1] / zc + cy - u_jk[:, 1]) / f_scale_pba_px
                res_parts.append(np.column_stack([du, dv]).ravel())
            dt_res = []
            for pts_b, dt_map, W_im, H_im in dt_active:
                pc = pts_b @ R.T + t
                zc = np.maximum(pc[:, 2], 0.5)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                dt_res.append(bilinear_sample_dt(dt_map, u, v) / f_scale_dt_px)
            res_parts.append(np.concatenate(dt_res))
            return np.concatenate(res_parts)

        res = least_squares(
            fun, np.zeros(6), method="trf", loss=loss_fn,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new

        # Compute median DT error after step
        dt_end = []
        Rf, tf = X[:3, :3], X[:3, 3]
        for pts_b, dt_map, _, _ in dt_active:
            pc = pts_b @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            dt_end.append(bilinear_sample_dt(dt_map, fx * pc[:, 0] / zc + cx, fy * pc[:, 1] / zc + cy))
        last_diag = {
            "n_plane": n_p,
            "n_pba": n_k,
            "n_dt": n_dt_tot,
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2),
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
    X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he, scales = fit_he.T_camera_lidar, fit_he.scales

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g64_pattern.format(seq=seq)).expanduser().resolve())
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
            it = extract_window_with_poses(k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks)
            if it is not None:
                multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    dt_frames = extract_dt_frames(seq, n_frames, lidar_dir, img_dir, n_keyframes=24)

    X_c3, _ = solve_p2plane_normal_c2f(X_he, multi_items, mode="C3_C2F_NormalHybrid")
    X_sat, _ = solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")

    print(f"\n=== KITTI {seq} (win={len(multi_items)}, dt_kf={len(dt_frames)}, prep={time.time()-t0:.1f}s) ===", flush=True)
    out = {}
    for label, Xm in [("C3_Baseline", X_c3), ("Joint_C3_PBALid_Sat", X_sat)]:
        evm = evaluate_camera_lidar(Xm, d.xgt)
        xyz = (Xm[:3, 3] - d.xgt[:3, 3]) * 100.0
        out[label] = {
            "t_cm": round(float(evm["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(evm["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
        }
        print(
            f"  {label:20s} | t={evm['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+6.2f},{xyz[1]:+6.2f},{xyz[2]:+6.2f}) | r={evm['rotation_error_total_deg']:.3f}deg",
            flush=True,
        )

    for label, lam, dtonly in [
        ("Joint_3Way_lam0.5", 0.5, False),
        ("Joint_3Way_lam1.5", 1.5, False),
        ("DT_Only_After_Joint", 1.0, True),
    ]:
        t1 = time.time()
        X_opt, diag = solve_joint_3way_dt(X_sat, multi_items, images_2d, dt_frames, K, lam_dt=lam, dt_only=dtonly)
        X_gts, _ = solve_joint_3way_dt(d.xgt, multi_items, images_2d, dt_frames, K, lam_dt=lam, dt_only=dtonly)
        evo = evaluate_camera_lidar(X_opt, d.xgt)
        xyz = (X_opt[:3, 3] - d.xgt[:3, 3]) * 100.0
        d_sol = float(np.linalg.norm(X_opt[:3, 3] - X_gts[:3, 3]) * 100.0)
        out[label] = {
            "t_cm": round(float(evo["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(evo["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            "d_sol_cm": round(d_sol, 2),
            "n_dt": diag["n_dt"],
            "med_dt_px": diag["med_dt_px"],
        }
        print(
            f"  {label:20s} | t={evo['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+6.2f},{xyz[1]:+6.2f},{xyz[2]:+6.2f}) | r={evo['rotation_error_total_deg']:.3f}deg | "
            f"d_sol={d_sol:5.2f}cm | n_dt={diag['n_dt']} ({diag['med_dt_px']}px, {time.time()-t1:.1f}s)",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_joint_3way_dt_all11_20261218")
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
    print("\n==================== ALL-11 3-WAY JOINT (P2Plane + PBA + DT) SUMMARY ====================")
    for label, subset in [("NON-HWY 10 (00,02-10)", non01), ("URBAN 8 (00,02,05-10)", urban8)]:
        print(f"\n--- {label} ---")
        for mname in ("C3_Baseline", "Joint_C3_PBALid_Sat", "Joint_3Way_lam0.5", "Joint_3Way_lam1.5", "DT_Only_After_Joint"):
            ts = [summary["results"][s][mname]["t_cm"] for s in subset]
            rs = [summary["results"][s][mname]["r_deg"] for s in subset]
            print(
                f"  {mname:20s} | MEAN t={np.mean(ts):5.2f}cm med={np.median(ts):5.2f}cm | "
                f"MEAN r={np.mean(rs):.3f}deg | per={dict(zip(subset, ts))}"
            )
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
