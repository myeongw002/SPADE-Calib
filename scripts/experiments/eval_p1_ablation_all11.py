#!/usr/bin/env python3
"""P1 Controlled Ablation Benchmark across all 11 KITTI Sequences (00-10):
Runs R1, R2, and R3 on the EXACT SAME prepared BALM2/SfM/HE inputs per sequence
(preserving R0 from commit 0bf52a9 untouched for clean R0 -> R1 -> R2 -> R3 comparison).

Configs (all 100% GT-free, eig_thresh=1.0 unified):
  - R1 (P0 Fixes):
      Shared M3 ground filter (correct keys + height_consistent <= 0.10 m)
      + n_total < 20 status/degenerate fix
      + original C3 Fine Normal/Ray matching restored
      + optimizer status check & full diagnostics + 4x4 extrinsics saved.
  - R2 (R1 + Fine-stage 6-DoF Schur Complement DegGuard):
      Checks eig_min(H_{t|R}) >= 1.0 AND eig_min(H_{RR}) >= 10.0 before unlocking 6-DoF.
  - R3 (R2 + DT Angular Adjacency & OOB/Negative-Depth Penalty):
      Rejects fake depth jumps across scan-line transitions/gaps (delta_theta > 1.5 deg)
      and penalizes points leaving image bounds or going behind camera during DT optimization.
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
from eval_c3_degguard_all11 import (
    get_git_commit,
    solve_dt_rfixed,
    solve_p2plane_twostage_degguard,
)
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_improvements_64ch import exact_within_dp_partition
from eval_joint_3way_dt import bilinear_sample_dt, extract_dt_frames
from eval_normal_c2f_calib import attach_sfm_normals
from eval_pbacalib_rayplane import extract_window_with_poses, solve_pbacalib
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def extract_dt_frames_angular(
    n_total_frames: int,
    lidar_dir: Path,
    img_dir: Path,
    *,
    n_keyframes: int = 24,
    max_pts_per_frame: int = 600,
    max_adj_deg: float = 1.5,
) -> tuple[list[dict], dict]:
    """Extract DT keyframes with angular adjacency check (delta_theta <= max_adj_deg)
    to filter out scan-line wraparound and missing-return fake depth jumps."""
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    fids = sorted(set(np.linspace(f_start, f_end, min(n_keyframes, f_end - f_start)).round().astype(int).tolist()))
    cos_thresh = float(np.cos(np.deg2rad(max_adj_deg)))

    dt_frames = []
    n_raw_jumps = 0
    n_ang_kept = 0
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
        dt_map = cv2.GaussianBlur(dt_map, (3, 3), 0.7)

        raw = np.fromfile(bin_p, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        rng = np.linalg.norm(raw, axis=1)
        valid_r = rng > 1e-3
        unit = np.zeros_like(raw)
        unit[valid_r] = raw[valid_r] / rng[valid_r, None]

        dr = np.abs(np.diff(rng))
        cos_ang = np.einsum("ij,ij->i", unit[:-1], unit[1:])
        raw_jump = (dr > 0.6) & valid_r[:-1] & valid_r[1:]
        ang_jump = raw_jump & (cos_ang >= cos_thresh)

        n_raw_jumps += int(np.sum(raw_jump))
        n_ang_kept += int(np.sum(ang_jump))

        jump_idx = np.flatnonzero(ang_jump)
        if len(jump_idx) == 0:
            continue
        fg_idx = np.where(rng[jump_idx] < rng[jump_idx + 1], jump_idx, jump_idx + 1)
        fg_idx = np.unique(fg_idx)
        pts = raw[fg_idx]
        m = (pts[:, 0] >= 3.0) & (pts[:, 0] <= 28.0) & (np.abs(pts[:, 1]) <= 18.0) & (pts[:, 2] >= -1.2)
        pts = pts[m]
        if len(pts) < 20:
            continue
        if len(pts) > max_pts_per_frame:
            sub = np.linspace(0, len(pts) - 1, max_pts_per_frame).round().astype(int)
            pts = pts[sub]
        dt_frames.append(dict(frame=f, pts=pts, dt=dt_map, H=H, W=W))

    stats = {
        "n_raw_jumps": n_raw_jumps,
        "n_ang_kept": n_ang_kept,
        "ang_kept_ratio": round(float(n_ang_kept / max(n_raw_jumps, 1)), 4),
        "max_adj_deg": max_adj_deg,
    }
    return dt_frames, stats


def solve_dt_refine_v2(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    rot_prior_deg: float | None = None,
    outer_iters: int = 2,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
    oob_penalty: bool = False,
) -> tuple[np.ndarray, dict]:
    """2D DT refinement with optional weak rotation prior and OOB/negative-depth penalty."""
    X = X_init.copy()
    R_prior = X_init[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "med_dt_px": None, "oob_ratio": 0.0, "opt_success": False, "opt_status": None}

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
                dt_active.append((pts_b[keep_dt], df["dt"], df["W"], df["H"]))
                n_dt_tot += int(np.sum(keep_dt))

        if n_dt_tot < 50:
            break

        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        use_rp = rot_prior_deg is not None and rot_prior_deg > 0
        sigma_r_rad = np.deg2rad(rot_prior_deg) if use_rp else 1.0
        w_rp = np.full(3, 0.05 / 3.0, dtype=np.float64) if use_rp else np.zeros(0)

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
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
            for pts_b, dt_map, W_im, H_im in dt_active:
                pc = pts_b @ R.T + t
                if oob_penalty:
                    z_raw = pc[:, 2]
                    zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt(dt_map, u, v)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
                    parts.append(val / f_scale_dt_px)
                else:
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
        opt_ok = bool(res.success) and np.all(np.isfinite(res.x))
        if opt_ok:
            X_new = np.eye(4, dtype=np.float64)
            X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_new[:3, 3] = t0 + res.x[3:6]
            X = X_new

        dt_end = []
        n_oob = 0
        Rf, tf = X[:3, :3], X[:3, 3]
        for pts_b, dt_map, W_im, H_im in dt_active:
            pc = pts_b @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
            dt_end.append(bilinear_sample_dt(dt_map, u, v))
        last_diag = {
            "n_dt": n_dt_tot,
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 4),
            "opt_success": opt_ok,
            "opt_status": int(res.status),
        }

    return X, last_diag


def pack_eval(Xm: np.ndarray, xgt: np.ndarray, extra: dict | None = None) -> dict:
    ev = evaluate_camera_lidar(Xm, xgt)
    xyz = (Xm[:3, 3] - xgt[:3, 3]) * 100.0
    out = {
        "t_cm": round(float(ev["translation_error_total_m"] * 100.0), 2),
        "r_deg": round(float(ev["rotation_error_total_deg"]), 3),
        "xyz_cm": [round(float(v), 2) for v in xyz],
        "T_camera_lidar": [[round(float(v), 6) for v in row] for row in Xm],
    }
    if extra:
        out.update(extra)
    return out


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
    dt_frames_raw = extract_dt_frames(seq, n_frames, lidar_dir, img_dir, n_keyframes=24)
    dt_frames_ang, dt_ang_stats = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)

    X_pre, gdiag = estimate_ground_offset_prealign(X_he, multi_items)
    prep_s = time.time() - t0

    seq_out = {
        "prep_s": round(prep_s, 1),
        "n_windows": len(multi_items),
        "gnd_pre_diag": gdiag,
        "dt_ang_stats": dt_ang_stats,
        "HE_Init": pack_eval(X_he, d.xgt),
        "HE_GndPre": pack_eval(X_pre, d.xgt),
        "configs": {},
    }

    print(
        f"\n=== KITTI {seq} (win={len(multi_items)}, prep={prep_s:.1f}s, "
        f"dt_ang_kept={dt_ang_stats['ang_kept_ratio']*100:.1f}%) ===",
        flush=True,
    )

    # Run R1 (P0 fixes), R2 (+Schur), R3 (+DT angular & OOB)
    c3_cache = {}
    for cfg_name, use_schur, use_dt_ang, use_oob in [
        ("R1_P0Fix", False, False, False),
        ("R2_SchurDeg", True, False, False),
        ("R3_DT_AngOOB", True, True, True),
    ]:
        key_stage1 = (use_schur,)
        if key_stage1 not in c3_cache:
            X_c3, c3_diag = solve_p2plane_twostage_degguard(
                X_pre,
                multi_items,
                eig_thresh=1.0,
                rot_eig_thresh=10.0,
                use_schur_deg=use_schur,
                legacy_c3_fine_match=True,
                coarse_wall_gate_m=2.20,
            )
            if c3_diag["degenerate"]:
                X_sat = X_c3.copy()
                sat_diag = {"skipped": True, "reason": c3_diag["status"]}
            else:
                X_sat, sat_raw = solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")
                sat_diag = {"skipped": False, **(sat_raw if isinstance(sat_raw, dict) else {})}
            c3_cache[key_stage1] = (X_c3, c3_diag, X_sat, sat_diag)
        else:
            X_c3, c3_diag, X_sat, sat_diag = c3_cache[key_stage1]

        dt_src = dt_frames_ang if use_dt_ang else dt_frames_raw
        if c3_diag["degenerate"]:
            X_dt, dt_diag = solve_dt_rfixed(X_sat, dt_src, K, oob_penalty=use_oob)
            X_dtrp, dtrp_diag = solve_dt_refine_v2(X_sat, dt_src, K, rot_prior_deg=0.20, dt_gate_px=30.0, oob_penalty=use_oob)
        else:
            X_dt, dt_diag = solve_dt_refine_v2(X_sat, dt_src, K, rot_prior_deg=None, oob_penalty=use_oob)
            X_dtrp, dtrp_diag = solve_dt_refine_v2(X_sat, dt_src, K, rot_prior_deg=0.20, oob_penalty=use_oob)

        c3_res = pack_eval(X_c3, d.xgt)
        sat_res = pack_eval(X_sat, d.xgt)
        dt_res = pack_eval(X_dt, d.xgt, dt_diag)
        dtrp_res = pack_eval(X_dtrp, d.xgt, dtrp_diag)

        seq_out["configs"][cfg_name] = {
            "c3_diag": c3_diag,
            "sat_diag": sat_diag,
            "C3": c3_res,
            "JointSat": sat_res,
            "DT_AutoGuard": dt_res,
            "DT_RotPrior": dtrp_res,
        }
        print(
            f"  [{cfg_name:12s}] st={c3_diag['status'][:7]:7s} m3rem={c3_diag['m3_gnd_removed']:4d} "
            f"eig_tm[0]={c3_diag['eigvals_ht_marg'][0]:6.2f} | "
            f"C3={c3_res['t_cm']:6.2f}cm(ty={c3_res['xyz_cm'][1]:+5.2f}) | "
            f"Sat={sat_res['t_cm']:6.2f}cm/{sat_res['r_deg']:.3f}d | "
            f"DT={dt_res['t_cm']:6.2f}cm/{dt_res['r_deg']:.3f}d | "
            f"RP={dtrp_res['t_cm']:6.2f}cm/{dtrp_res['r_deg']:.3f}d",
            flush=True,
        )

    return seq_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_p1_ablation_all11_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "git_commit": get_git_commit(),
        "seqs": args.seqs,
        "config": {
            "eig_thresh": 1.0,
            "rot_eig_thresh": 10.0,
            "legacy_c3_fine_match": True,
            "coarse_wall_gate_m": 2.20,
            "dt_max_adj_deg": 1.5,
        },
        "results": {},
    }

    for seq in args.seqs:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        summary["results"][seq] = run_seq(seq, g64_pat)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    non01 = [s for s in args.seqs if s != "01"]
    normal9 = [s for s in ("00", "02", "03", "05", "06", "07", "08", "09", "10") if s in summary["results"]]
    urban8 = [s for s in ("00", "02", "05", "06", "07", "08", "09", "10") if s in summary["results"]]

    print("\n==================== P1 ABLATION SUMMARY (R1 -> R2 -> R3) ====================")
    for cfg in ("R1_P0Fix", "R2_SchurDeg", "R3_DT_AngOOB"):
        print(f"\n### {cfg} ###")
        for sub_name, sub_seqs in [
            ("ALL 11", args.seqs),
            ("NON-HWY 10", non01),
            ("NORMAL 9", normal9),
            ("URBAN 8", urban8),
        ]:
            if not sub_seqs:
                continue
            row = []
            for stg in ("C3", "JointSat", "DT_AutoGuard", "DT_RotPrior"):
                ts = [summary["results"][s]["configs"][cfg][stg]["t_cm"] for s in sub_seqs]
                rs = [summary["results"][s]["configs"][cfg][stg]["r_deg"] for s in sub_seqs]
                row.append(f"{stg}={np.mean(ts):5.2f}cm(med {np.median(ts):4.2f})/{np.mean(rs):.3f}d")
            print(f"  {sub_name:10s} | " + " | ".join(row))
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
