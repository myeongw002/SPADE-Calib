#!/usr/bin/env python3
"""Full 11-Sequence Evaluation (KITTI 00-10):
R_he-based 1D Ground-Offset Pre-Alignment + C3 + Joint_C3_PBALid_Sat + DT (+ weak RotPrior).

Motivation:
  - On straight/highway sequences (e.g., KITTI 01), HE_Init has accurate rotation (0.235 deg)
    but huge translation error (xyz = (-295, +179, +72) cm, 3.53 m), exceeding C3's coarse
    3D radius (3.0 m) and ground gate (1.50 m) -> 0 matches -> fallback.
  - Given R_he alone (100% independent of t_he, tx, tz, and lever-arm — NO t=0 assumption):
      n_C = R_he @ n_L_gnd
      n_C^T t = n_C^T p_sfm_gnd - d_L_gnd
    Pooling delta_i = n_C^T p_C,i - d_L across subwindows and finding the 1D ground mode
    aligns the vertical (ground-normal) component of t_he to ~1-3 cm in closed form.
  - Also evaluates Stage-2 DT refinement with a weak rotation prior (sigma_R = 0.20 deg)
    from Stage-1 (Joint_C3_PBALid_Sat) to prevent rotation drift on degenerate scenes (01, 04).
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
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_3way_dt import bilinear_sample_dt, extract_dt_frames
from eval_normal_c2f_calib import attach_sfm_normals, solve_p2plane_normal_c2f
from eval_pbacalib_rayplane import extract_window_with_poses, solve_pbacalib
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def estimate_ground_offset_prealign(
    X_he: np.ndarray,
    multi_items: list[dict],
    *,
    max_range_m: float = 30.0,
    normal_cos_thresh: float = 0.906,  # cos(25 deg)
    bw_m: float = 0.08,
) -> tuple[np.ndarray, dict]:
    """100% GT-free, t_he-independent 1D ground-normal offset pre-alignment using R_he only."""
    R_he = X_he[:3, :3]
    deltas_n = []   # ground-normal-consistent SfM points
    deltas_all = [] # all near-anchor SfM points (fallback if planar count is low)
    n_C_list = []

    for it in multi_items:
        pg = it.get("plane_grp")
        if pg is None:
            continue
        g_mask = pg == 0
        if int(np.sum(g_mask)) < 3:
            continue

        pc_g = it["plane_c"][g_mask]
        pn_g = it["plane_n"][g_mask].copy()
        # Orient all ground normals upward (+Z_L)
        flip = pn_g[:, 2] < 0
        pn_g[flip] *= -1.0

        # Use near-anchor ground planes to avoid distant road-slope bias
        r_pl = np.linalg.norm(pc_g[:, :2], axis=1)
        near_pl = r_pl <= max_range_m
        if int(np.sum(near_pl)) >= 3:
            pc_g = pc_g[near_pl]
            pn_g = pn_g[near_pl]

        n_L = np.mean(pn_g, axis=0)
        n_L /= max(np.linalg.norm(n_L), 1e-12)
        d_L = float(np.median(pc_g @ n_L))
        n_C = R_he @ n_L
        n_C_list.append(n_C)

        sfm_c = it["sfm_c"]
        if len(sfm_c) == 0:
            continue
        r_sfm = np.linalg.norm(sfm_c, axis=1)
        near_sfm = (r_sfm >= 2.0) & (r_sfm <= max_range_m)
        if not np.any(near_sfm):
            continue

        d_i = (sfm_c[near_sfm] @ n_C) - d_L
        deltas_all.append(d_i)

        has_n = it.get("sfm_has_n")
        sfm_n = it.get("sfm_n")
        if has_n is not None and sfm_n is not None:
            m_gn = near_sfm & has_n & (np.abs(sfm_n @ n_C) >= normal_cos_thresh)
            if np.any(m_gn):
                deltas_n.append((sfm_c[m_gn] @ n_C) - d_L)

    if not n_C_list or not deltas_all:
        return X_he.copy(), {"applied": False, "reason": "no_ground_data"}

    n_C_bar = np.mean(np.vstack(n_C_list), axis=0)
    n_C_bar /= max(np.linalg.norm(n_C_bar), 1e-12)

    d_n_cat = np.concatenate(deltas_n) if deltas_n else np.zeros(0, dtype=np.float64)
    d_all_cat = np.concatenate(deltas_all)

    # Prefer ground-normal-consistent SfM points when enough exist; otherwise use lower 40% of all points
    if len(d_n_cat) >= 80:
        vals = d_n_cat
        src = "planar_ground_normal"
    else:
        q_hi = np.percentile(d_all_cat, 45.0)
        vals = d_all_cat[d_all_cat <= q_hi]
        src = "all_lower_45pct"

    # Trim extreme 1% tails to ignore wild triangulation outliers
    lo, hi = np.percentile(vals, [1.0, 99.0])
    vals_t = vals[(vals >= lo) & (vals <= hi)]
    if len(vals_t) < 20:
        return X_he.copy(), {"applied": False, "reason": "too_few_samples"}

    # 1D Parzen / Gaussian KDE mode search on 2 cm grid
    grid = np.arange(lo, hi + 0.01, 0.02, dtype=np.float64)
    # Chunked evaluation for speed & low memory
    dens = np.zeros_like(grid)
    inv_2bw2 = 0.5 / (bw_m * bw_m)
    chunk = 4000
    for i0 in range(0, len(vals_t), chunk):
        v = vals_t[i0 : i0 + chunk]
        diff = grid[:, None] - v[None, :]
        dens += np.sum(np.exp(-(diff * diff) * inv_2bw2), axis=1)

    peak_val = float(grid[int(np.argmax(dens))])
    inliers = vals_t[np.abs(vals_t - peak_val) <= 0.15]
    s_star = float(np.median(inliers)) if len(inliers) >= 10 else peak_val

    # Update ONLY the 1D ground-normal component of t_he
    X_pre = X_he.copy()
    t_old = X_he[:3, 3]
    shift = float(s_star - np.dot(n_C_bar, t_old))
    X_pre[:3, 3] = t_old + shift * n_C_bar

    diag = {
        "applied": True,
        "src": src,
        "n_samples": int(len(vals_t)),
        "n_inliers": int(len(inliers)),
        "s_star_m": round(s_star, 4),
        "shift_cm": round(shift * 100.0, 2),
    }
    return X_pre, diag


def solve_dt_refine(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    rot_prior_deg: float | None = None,
    outer_iters: int = 2,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
) -> tuple[np.ndarray, dict]:
    """Pure 2D LiDAR Depth-Jump <-> Image Edge DT refinement with optional weak rotation prior."""
    X = X_init.copy()
    R_prior = X_init[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "med_dt_px": None}

    for _ in range(outer_iters):
        R_cur, t_cur = X[:3, :3], X[:3, 3]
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

        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        use_rp = rot_prior_deg is not None and rot_prior_deg > 0
        sigma_r_rad = np.deg2rad(rot_prior_deg) if use_rp else 1.0
        # Prior weight balanced so 1-sigma rotation change ~= 0.05 of normalized DT loss
        w_rp = np.full(3, 0.05 / 3.0, dtype=np.float64) if use_rp else np.zeros(0)
        w_all = np.concatenate([w_dt, w_rp]) if use_rp else w_dt

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            # Cauchy on DT residuals, quadratic L2 on rotation prior
            out[0, :n_dt_tot] = w_dt * np.log1p(z[:n_dt_tot])
            out[1, :n_dt_tot] = w_dt / (1.0 + z[:n_dt_tot])
            out[2, :n_dt_tot] = -w_dt / ((1.0 + z[:n_dt_tot]) ** 2)
            if use_rp:
                out[0, n_dt_tot:] = w_rp * z[n_dt_tot:]
                out[1, n_dt_tot:] = w_rp
                out[2, n_dt_tot:] = 0.0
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
            if use_rp:
                dR = R @ R_prior.T
                rv = Rotation.from_matrix(dR).as_rotvec()
                parts.append(rv / sigma_r_rad)
            return np.concatenate(parts)

        res = least_squares(
            fun, np.zeros(6), method="trf", loss=loss_fn,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        X_new = np.eye(4, dtype=np.float64)
        X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_new[:3, 3] = t0 + res.x[3:6]
        X = X_new

        dt_end = []
        Rf, tf = X[:3, :3], X[:3, 3]
        for pts_b, dt_map in dt_active:
            pc = pts_b @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            dt_end.append(bilinear_sample_dt(dt_map, fx * pc[:, 0] / zc + cx, fy * pc[:, 1] / zc + cy))
        last_diag = {"n_dt": n_dt_tot, "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2)}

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

    # 1. R_he-based 1D Ground-Offset Pre-alignment
    X_pre, gdiag = estimate_ground_offset_prealign(X_he, multi_items)

    # 2. Downstream pipeline from X_pre
    X_c3, c3_diag = solve_p2plane_normal_c2f(X_pre, multi_items, mode="C3_C2F_NormalHybrid")
    X_sat, sat_diag = solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")
    X_dt, dt_diag = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=None)
    X_dtrp, dtrp_diag = solve_dt_refine(X_sat, dt_frames, K, rot_prior_deg=0.20)

    print(
        f"\n=== KITTI {seq} (win={len(multi_items)}, prep={time.time()-t0:.1f}s) | "
        f"GndPre: {gdiag.get('src','?')} n={gdiag.get('n_samples',0)} inl={gdiag.get('n_inliers',0)} "
        f"shift={gdiag.get('shift_cm',0):+.2f}cm ===",
        flush=True,
    )
    out = {"gnd_pre_diag": gdiag}
    for label, Xm, extra in [
        ("HE_Init", X_he, {}),
        ("HE_GndPre", X_pre, {}),
        ("GndPre_C3", X_c3, {"n_groups": c3_diag.get("n_groups")}),
        ("GndPre_JointSat", X_sat, {}),
        ("GndPre_DT", X_dt, dt_diag),
        ("GndPre_DT_RotPrior", X_dtrp, dtrp_diag),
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
            f"  {label:20s} | t={evm['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+7.2f},{xyz[1]:+7.2f},{xyz[2]:+7.2f}) | r={evm['rotation_error_total_deg']:.3f}deg",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_ground_prealign_all11_20261218")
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
    print("\n==================== GROUND-OFFSET PRE-ALIGNMENT SUMMARY ====================")
    for label, subset in [
        ("ALL 11 (00-10)", args.seqs),
        ("NON-HWY 10 (00,02-10)", non01),
        ("URBAN 8 (00,02,05-10)", urban8),
    ]:
        if not subset:
            continue
        print(f"\n--- {label} ---")
        for mname in ("HE_Init", "HE_GndPre", "GndPre_C3", "GndPre_JointSat", "GndPre_DT", "GndPre_DT_RotPrior"):
            ts = [summary["results"][s][mname]["t_cm"] for s in subset]
            rs = [summary["results"][s][mname]["r_deg"] for s in subset]
            tys = [abs(summary["results"][s][mname]["xyz_cm"][1]) for s in subset]
            print(
                f"  {mname:20s} | MEAN t={np.mean(ts):6.2f}cm med={np.median(ts):5.2f}cm | "
                f"|ty|={np.mean(tys):5.2f}cm | MEAN r={np.mean(rs):.3f}deg"
            )
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
