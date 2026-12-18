#!/usr/bin/env python3
"""A/B Evaluation on 7 Diverse KITTI Sequences (02, 03, 04, 06, 07, 09, 10):
Comparing Stage-2 DT refinements starting from the exact same Stage-1 (JointSat_Guarded):
  1. DT_Only            (baseline: pure LiDAR Depth-Jump <-> Image Canny DT)
  2. DT_RotPrior        (DT + weak Stage-1 rotation prior sigma_R = 0.20 deg)
  3. DT_Depth_lam0.3    (DT + |z_lidar - z_sfm| depth consistency, lambda = 0.3)
  4. DT_Depth_lam1.0    (DT + |z_lidar - z_sfm| depth consistency, lambda = 1.0)
  5. DT_PBALid_lam0.5   (DT + 2D PBA_LiDARPose ray-plane reprojection, 100% SfM-depth-free, lambda = 0.5)
  6. DT_PBALid_lam1.5   (DT + 2D PBA_LiDARPose ray-plane reprojection, 100% SfM-depth-free, lambda = 1.5)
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
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign, solve_dt_refine
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_3way_dt import bilinear_sample_dt, extract_dt_frames
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import build_pba_observations, extract_window_with_poses, solve_pbacalib
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def build_keyframe_sfm_and_raw(
    dt_frames: list[dict],
    part,
    scales: np.ndarray,
    d,
    lidar_dir: Path,
    images_2d: dict,
    tracks: list,
    K: np.ndarray,
) -> list[dict]:
    """For each DT keyframe, attach metric SfM (u, v, z_sfm) and forward raw LiDAR points."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    tr_map = {tr.point_id: tr for tr in tracks if len(tr.image_ids) >= 4 and tr.error_px <= 1.5}

    # Map frame_id -> scale s_k
    fid_to_scale = {}
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        for idx in range(a, b):
            fid_to_scale[int(d.ids[idx])] = s_k

    kf_data = []
    for df in dt_frames:
        f = df["frame"]
        if f not in images_2d or f not in fid_to_scale:
            continue
        s_k = fid_to_scale[f]
        img = images_2d[f]
        R_cw, t_cw = img["R_cw"], img["t_cw"]

        sfm_uv, sfm_z = [], []
        for xy_i, pid in zip(img["xy"], img["pid"]):
            tr = tr_map.get(int(pid))
            if tr is None:
                continue
            pc = s_k * (R_cw @ tr.xyz + t_cw)
            z = float(pc[2])
            if 3.0 <= z <= 30.0:
                u = fx * pc[0] / z + cx
                v = fy * pc[1] / z + cy
                if 2.0 <= u < df["W"] - 2.0 and 2.0 <= v < df["H"] - 2.0:
                    sfm_uv.append((u, v))
                    sfm_z.append(z)
        if len(sfm_uv) < 10:
            continue

        raw = np.fromfile(lidar_dir / f"{f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        m = (raw[:, 0] >= 2.0) & (raw[:, 0] <= 32.0) & (np.abs(raw[:, 1]) <= 20.0)
        raw_fwd = raw[m]
        if len(raw_fwd) < 50:
            continue

        kf_data.append(
            dict(
                frame=f,
                W=df["W"],
                H=df["H"],
                sfm_uv=np.asarray(sfm_uv, dtype=np.float64),
                sfm_z=np.asarray(sfm_z, dtype=np.float64),
                raw_fwd=raw_fwd,
            )
        )
    return kf_data


def solve_dt_plus_depth(
    X_init: np.ndarray,
    dt_frames: list[dict],
    kf_depth_data: list[dict],
    K: np.ndarray,
    *,
    lam_depth: float = 0.5,
    outer_iters: int = 2,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
    f_scale_depth_m: float = 0.25,
    px_match_tol: float = 3.0,
    depth_gate_m: float = 1.5,
) -> tuple[np.ndarray, dict]:
    """Joint 6-DoF: LiDAR Depth-Jump DT + |z_lidar - z_sfm| depth consistency."""
    X = X_init.copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "n_depth": 0, "med_dz_cm": None}

    for _ in range(outer_iters):
        R_cur, t_cur = X[:3, :3], X[:3, 3]

        # 1. Collect DT points
        dt_active = []
        n_dt_tot = 0
        for df in dt_frames:
            pts = df["pts"]
            pc = pts @ R_cur.T + t_cur
            ok = pc[:, 2] >= 2.0
            if not np.any(ok):
                continue
            pts_ok, pc_ok = pts[ok], pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
            if not np.any(in_b):
                continue
            pts_b = pts_ok[in_b]
            d_vals = bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
            keep_dt = d_vals <= dt_gate_px
            if np.any(keep_dt):
                dt_active.append((pts_b[keep_dt], df["dt"]))
                n_dt_tot += int(np.sum(keep_dt))

        # 2. Collect (p_lidar, z_sfm) depth pairs by 2D pixel NN <= px_match_tol
        dep_pl, dep_zsfm = [], []
        for kd in kf_depth_data:
            raw = kd["raw_fwd"]
            pc = raw @ R_cur.T + t_cur
            ok = (pc[:, 2] >= 2.5) & (pc[:, 2] <= 32.0)
            if not np.any(ok):
                continue
            raw_ok, pc_ok = raw[ok], pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < kd["W"] - 2.0) & (v >= 2.0) & (v < kd["H"] - 2.0)
            if not np.any(in_b):
                continue
            raw_b, pc_b = raw_ok[in_b], pc_ok[in_b]
            uv_l = np.column_stack([u[in_b], v[in_b]])
            tree_l = cKDTree(uv_l)
            dists, nn = tree_l.query(kd["sfm_uv"], k=1, distance_upper_bound=px_match_tol)
            m = np.isfinite(dists) & (nn < len(raw_b))
            if not np.any(m):
                continue
            pl_m = raw_b[nn[m]]
            zl_m = pc_b[nn[m], 2]
            zs_m = kd["sfm_z"][m]
            dz_ok = np.abs(zl_m - zs_m) <= depth_gate_m
            if np.any(dz_ok):
                dep_pl.append(pl_m[dz_ok])
                dep_zsfm.append(zs_m[dz_ok])

        if n_dt_tot < 50:
            break

        P_dep = np.vstack(dep_pl) if dep_pl else np.zeros((0, 3))
        Z_sfm = np.concatenate(dep_zsfm) if dep_zsfm else np.zeros(0)
        n_dep = len(Z_sfm)

        w_parts = [np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)]
        if n_dep > 0:
            w_parts.append(np.full(n_dep, lam_depth / n_dep, dtype=np.float64))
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
            parts = []
            for pts_b, dt_map in dt_active:
                pc = pts_b @ R.T + t
                zc = np.maximum(pc[:, 2], 0.5)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                parts.append(bilinear_sample_dt(dt_map, u, v) / f_scale_dt_px)
            if n_dep > 0:
                z_l = P_dep @ R[2, :] + t[2]
                parts.append((z_l - Z_sfm) / f_scale_depth_m)
            return np.concatenate(parts)

        res = least_squares(
            fun, np.zeros(6), method="trf", loss=loss_fn,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new

        med_dz = None
        if n_dep > 0:
            z_end = P_dep @ X[2, :3] + X[2, 3]
            med_dz = round(float(np.median(np.abs(z_end - Z_sfm)) * 100.0), 2)
        last_diag = {"n_dt": n_dt_tot, "n_depth": n_dep, "med_dz_cm": med_dz}

    return X, last_diag


def solve_dt_plus_pbalid(
    X_init: np.ndarray,
    multi_items: list[dict],
    images_2d: dict,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    lam_pba: float = 0.5,
    outer_iters: int = 2,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
    f_scale_pba_px: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """Joint 6-DoF (100% SfM-depth-free & scale-free): LiDAR Depth-Jump DT + 2D PBA_LiDARPose."""
    X = X_init.copy()
    K_inv = np.linalg.inv(K)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "n_pba": 0}

    for _ in range(outer_iters):
        R_cur, t_cur = X[:3, :3], X[:3, 3]

        # 1. DT
        dt_active = []
        n_dt_tot = 0
        for df in dt_frames:
            pts = df["pts"]
            pc = pts @ R_cur.T + t_cur
            ok = pc[:, 2] >= 2.0
            if not np.any(ok):
                continue
            pts_ok, pc_ok = pts[ok], pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
            if not np.any(in_b):
                continue
            pts_b = pts_ok[in_b]
            d_vals = bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
            keep_dt = d_vals <= dt_gate_px
            if np.any(keep_dt):
                dt_active.append((pts_b[keep_dt], df["dt"]))
                n_dt_tot += int(np.sum(keep_dt))

        if n_dt_tot < 50:
            break

        # 2. PBA_LiDARPose (NO 3D P2Plane!)
        n_k = 0
        q_ik = u_jk = n_l = c_dot_n = R_ji_lid = t_ji_lid = None
        obs = build_pba_observations(X, multi_items, images_2d, K_inv)
        if obs is not None and len(obs["q_ik"]) >= 500:
            q_all = obs["q_ik"]
            u_all = obs["u_jk"]
            nl_all = obs["n_l"]
            cdn_all = np.einsum("ij,ij->i", obs["c_l"], nl_all)
            Rl_all, tl_all = obs["R_ji_lid"], obs["t_ji_lid"]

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

        w_parts = [np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)]
        if n_k > 0:
            w_parts.append(np.full(2 * n_k, lam_pba / (2.0 * (n_k + 1500.0)), dtype=np.float64))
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
            parts = []
            for pts_b, dt_map in dt_active:
                pc = pts_b @ R.T + t
                zc = np.maximum(pc[:, 2], 0.5)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                parts.append(bilinear_sample_dt(dt_map, u, v) / f_scale_dt_px)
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
                parts.append(np.column_stack([du, dv]).ravel())
            return np.concatenate(parts)

        res = least_squares(
            fun, np.zeros(6), method="trf", loss=loss_fn,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new
        last_diag = {"n_dt": n_dt_tot, "n_pba": n_k}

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
    kf_depth = build_keyframe_sfm_and_raw(dt_frames, part, scales, d, lidar_dir, images_2d, tracks, K)

    # Stage 1: GndPre -> Two-Stage C3 DegGuard -> JointSat
    X_pre, _ = estimate_ground_offset_prealign(X_he, multi_items)
    X_c3, c3_diag = solve_p2plane_twostage_degguard(X_pre, multi_items, eig_thresh=1.0)
    X_sat = X_c3.copy() if c3_diag["degenerate"] else solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")[0]

    # Stage 2 A/B variants
    X_dt, _ = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=None)
    X_dtrp, _ = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=0.20)
    X_dep03, d03 = solve_dt_plus_depth(X_sat, dt_frames, kf_depth, K, lam_depth=0.3)
    X_dep10, d10 = solve_dt_plus_depth(X_sat, dt_frames, kf_depth, K, lam_depth=1.0)
    X_pba05, p05 = solve_dt_plus_pbalid(X_sat, multi_items, images_2d, dt_frames, K, lam_pba=0.5)
    X_pba15, p15 = solve_dt_plus_pbalid(X_sat, multi_items, images_2d, dt_frames, K, lam_pba=1.5)

    print(f"\n=== KITTI {seq} (prep={time.time()-t0:.1f}s, n_dep={d03['n_depth']}, n_pba={p05['n_pba']}) ===", flush=True)
    out = {}
    for label, Xm, extra in [
        ("Stage1_JointSat", X_sat, {}),
        ("DT_Only", X_dt, {}),
        ("DT_RotPrior", X_dtrp, {}),
        ("DT_Depth_lam0.3", X_dep03, d03),
        ("DT_Depth_lam1.0", X_dep10, d10),
        ("DT_PBALid_lam0.5", X_pba05, p05),
        ("DT_PBALid_lam1.5", X_pba15, p15),
    ]:
        evm = evaluate_camera_lidar(Xm, d.xgt)
        xyz = (Xm[:3, 3] - d.xgt[:3, 3]) * 100.0
        out[label] = {
            "t_cm": round(float(evm["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(evm["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            **extra,
        }
        print(
            f"  {label:18s} | t={evm['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+6.2f},{xyz[1]:+6.2f},{xyz[2]:+6.2f}) | r={evm['rotation_error_total_deg']:.3f}deg",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["02", "03", "04", "06", "07", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_dt_depth_vs_pba_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seqs": args.seqs, "results": {}}
    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print("\n==================== DT + DEPTH vs DT + PBA_LIDARPOSE SUMMARY ====================")
    for mname in ("Stage1_JointSat", "DT_Only", "DT_RotPrior", "DT_Depth_lam0.3", "DT_Depth_lam1.0", "DT_PBALid_lam0.5", "DT_PBALid_lam1.5"):
        ts = [summary["results"][s][mname]["t_cm"] for s in args.seqs]
        rs = [summary["results"][s][mname]["r_deg"] for s in args.seqs]
        print(
            f"  {mname:18s} | MEAN t={np.mean(ts):5.2f}cm med={np.median(ts):5.2f}cm | "
            f"MEAN r={np.mean(rs):.3f}deg | per={dict(zip(args.seqs, ts))}"
        )
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
