#!/usr/bin/env python3
"""Verify KITTI 03 tz ≈ -17 cm discrepancy: X_gt (calib.txt) vs X_est (Joint_C3_PBALid_Sat).

Produces:
  1. Side-by-side / Top-Bottom LiDAR-to-Image projection PNGs (full + zoomed crops on near structures)
     for frames 50, 180, 724 under X_gt vs X_est.
  2. Quantitative check:
     - 2D image gradient alignment score (Sobel edge magnitude at projected LiDAR depth-discontinuity points)
       for X_gt vs X_est across sampled frames.
     - PBA_LiDARPose 2D reprojection error at X_gt vs X_est.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from diagnose_vp_line_feasibility import load_kitti_K2
from eval_pbacalib_rayplane import run_seq
from run_balm2_p2plane_calib import G64_PATTERN, KITTI
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar


def project_lidar_overlay(img_bgr: np.ndarray, raw_xyz: np.ndarray, X: np.ndarray, K: np.ndarray, label: str) -> np.ndarray:
    vis = img_bgr.copy()
    H, W = vis.shape[:2]
    R, t = X[:3, :3], X[:3, 3]
    pc = raw_xyz @ R.T + t
    ok = (pc[:, 2] >= 2.0) & (pc[:, 2] <= 30.0)
    pc = pc[ok]
    uv = (pc @ K.T)
    u = uv[:, 0] / uv[:, 2]
    v = uv[:, 1] / uv[:, 2]
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[in_img], v[in_img], pc[in_img, 2]

    # Color by depth (2..30m) using Turbo colormap
    zn = np.clip((z - 2.0) / 28.0, 0.0, 1.0)
    cols = cv2.applyColorMap((zn * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)

    for xi, yi, col in zip(u.astype(int), v.astype(int), cols):
        cv2.circle(vis, (xi, yi), 1, (int(col[0]), int(col[1]), int(col[2])), -1)

    cv2.rectangle(vis, (0, 0), (540, 28), (15, 15, 15), -1)
    cv2.putText(vis, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def lidar_depth_jump_edge_score(img_gray: np.ndarray, raw_xyz: np.ndarray, X: np.ndarray, K: np.ndarray) -> float:
    """Mean Sobel gradient magnitude at projected LiDAR depth-jump points (higher = sharper edge alignment)."""
    H, W = img_gray.shape
    gx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    # Slight blur (sigma=1.5px) for smooth edge score
    gmag_s = cv2.GaussianBlur(gmag, (0, 0), 1.5)

    # Extract LiDAR depth-discontinuity points (consecutive scan-order range jump > 0.5m)
    rng = np.linalg.norm(raw_xyz, axis=1)
    dr = np.abs(np.diff(rng))
    jump_idx = np.flatnonzero(dr > 0.5)
    # Keep foreground side of each jump
    fg_idx = np.where(rng[jump_idx] < rng[jump_idx + 1], jump_idx, jump_idx + 1)
    pts = raw_xyz[fg_idx]
    pts = pts[(pts[:, 0] >= 3.0) & (pts[:, 0] <= 25.0) & (pts[:, 2] >= -1.2)]

    R, t = X[:3, :3], X[:3, 3]
    pc = pts @ R.T + t
    ok = pc[:, 2] >= 2.0
    pc = pc[ok]
    uv = pc @ K.T
    u = uv[:, 0] / uv[:, 2]
    v = uv[:, 1] / uv[:, 2]
    in_img = (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
    if not np.any(in_img):
        return 0.0
    return float(np.mean(gmag_s[v[in_img].astype(int), u[in_img].astype(int)]))


def main():
    out_dir = ROOT / "outputs" / "vis_kitti03_gt_vs_est_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)

    seq = "03"
    X_gt = kitti_gt_camera_lidar(KITTI / f"data_odometry_calib/sequences/{seq}/calib.txt", 2)
    K = load_kitti_K2(seq)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"

    # Build X_est using exact Joint_C3_PBALid_Sat offset from summary (+2.75, +1.06, -17.18 cm, r=0.083 deg)
    # Or re-run 10s solver directly to get exact 4x4 X_est!
    from eval_pbacalib_rayplane import (
        attach_anchor_raw_trees,
        attach_sfm_normals,
        build_pba_observations,
        cmp_he,
        estimate_pair_scales,
        exact_within_dp_partition,
        extract_window_with_poses,
        load_glim_se3,
        read_colmap_images_with_2d,
        read_sparse_tracks,
        solve_p2plane_normal_c2f,
        solve_pbacalib,
        w,
    )
    from types import SimpleNamespace as NS

    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, len(d.ids), X0_t0, d.ss, lag=10, max_k_cap=12, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())

    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(fit_he.scales[k])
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
    X_c3, _ = solve_p2plane_normal_c2f(fit_he.T_camera_lidar, multi_items, mode="C3_C2F_NormalHybrid")
    X_est, _ = solve_pbacalib(X_c3, multi_items, images_2d, K, mode="Joint_C3_PBALid_Sat")

    # 1. Sweep tz perturbation from -25cm to +10cm around X_gt on LiDAR depth-jump Sobel alignment!
    test_frames = list(range(30, 760, 20))
    print("=== KITTI 03 LiDAR Depth-Jump -> Image Sobel Edge Score Sweep (37 frames, 100% SfM-free!) ===")
    best_dz, best_sc = 0.0, -1.0
    for dz_cm in (-24, -20, -17, -14, -10, -6, -3, 0, +3, +6, +10):
        X_try = X_gt.copy()
        X_try[2, 3] += dz_cm / 100.0
        scores = []
        for f in test_frames:
            img_g = cv2.imread(str(img_dir / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
            raw = np.fromfile(lidar_dir / f"{f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
            scores.append(lidar_depth_jump_edge_score(img_g, raw, X_try, K))
        m_sc = float(np.mean(scores))
        if m_sc > best_sc:
            best_sc, best_dz = m_sc, dz_cm
        tag = " <-- X_gt (0cm)" if dz_cm == 0 else (" <-- near X_est (-17cm)" if dz_cm == -17 else "")
        print(f"  tz_shift = {dz_cm:+4d} cm | mean Sobel edge score = {m_sc:6.2f}{tag}", flush=True)
    print(f"  => Peak Sobel edge alignment at tz_shift = {best_dz:+d} cm (score={best_sc:.2f})")

    # Direct X_gt vs X_est score
    sc_gt = np.mean([lidar_depth_jump_edge_score(cv2.imread(str(img_dir / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE),
                     np.fromfile(lidar_dir / f"{f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64), X_gt, K) for f in test_frames])
    sc_est = np.mean([lidar_depth_jump_edge_score(cv2.imread(str(img_dir / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE),
                      np.fromfile(lidar_dir / f"{f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64), X_est, K) for f in test_frames])
    print(f"  => Direct compare: X_gt = {sc_gt:.2f} vs X_est (Joint_C3_PBALid_Sat) = {sc_est:.2f}\n")

    # 2. Save top/bottom comparison overlays for visual inspection
    for f in (50, 180, 460, 724):
        img = cv2.imread(str(img_dir / f"{f:06d}.png"), cv2.IMREAD_COLOR)
        raw = np.fromfile(lidar_dir / f"{f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        top = project_lidar_overlay(img, raw, X_gt, K, f"KITTI 03 f={f:06d} | TOP: X_gt (calib.txt, tz=-26.94cm)")
        bot = project_lidar_overlay(img, raw, X_est, K, f"KITTI 03 f={f:06d} | BOT: X_est (Joint_C3_PBALid_Sat, tz_diff=-17.2cm)")
        comb = np.vstack([top, bot])
        out_p = out_dir / f"kitti03_f{f:06d}_gt_vs_est.png"
        cv2.imwrite(str(out_p), comb)
        print(f"  Saved -> {out_p}")


if __name__ == "__main__":
    main()
