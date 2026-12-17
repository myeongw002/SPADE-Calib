#!/usr/bin/env python3
"""Pilot comparison of within-segment LiDAR optimization on KITTI 07 (batch64_times 64ch):
  A0: Raw GLIM64
  A1: spade_calib.lidar.joint_solver (multi-scan joint point-to-plane)
  A2: spade_calib.lidar.pgo_solver (pairwise point-to-plane PGO)
  BALM2: Official hku-mars/BALM2 (voxel plane eigenvalue second-order BA)

Uses new 2_t0_effDP_BASE segment boundaries and identical scan subsets/anchors.
GT is used ONLY for evaluation.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Settings, run_balm2
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar
from spade_calib.io.kitti import accumulate_kitti_rigid_window
from spade_calib.lidar.joint_solver import JointSettings, solve_joint, voxel_sample
from spade_calib.lidar.pgo_solver import PGOSettings, solve_pgo

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
GLIM_PATH = Path("/home/myungw00/PROJECT/glim/batch64_times/result_kitti07_64/odom_lidar.txt")
LIDAR_DIR = KITTI / "data_odometry_velodyne/sequences/07/velodyne"
TIMES_PATH = KITTI / "data_odometry_calib/sequences/07/times.txt"
CALIB_PATH = KITTI / "data_odometry_calib/sequences/07/calib.txt"
POSES_PATH = KITTI / "data_odometry_poses/poses/07.txt"

# New 2_t0_effDP_BASE boundaries for KITTI 07: [0, 120, 220, 320, 420, 760, 920, 1091]
PILOT_SEGMENTS = [
    ("seg0", 0, 120),
    ("seg2", 220, 320),
    ("seg6", 920, 1091),
]
SCAN_STRIDE = 2  # ~50-85 scans per segment; identical across all 4 arms


def load_glim_se3(path: Path) -> np.ndarray:
    a = np.loadtxt(path, dtype=np.float64, ndmin=2)
    T = np.repeat(np.eye(4, dtype=np.float64)[None], len(a), axis=0)
    T[:, :3, :3] = Rotation.from_quat(a[:, 4:8]).as_matrix()
    T[:, :3, 3] = a[:, 1:4]
    return T


def load_gt_lidar_se3(poses_path: Path, calib_path: Path) -> np.ndarray:
    raw = np.loadtxt(poses_path, dtype=np.float64, ndmin=2)
    G = np.repeat(np.eye(4, dtype=np.float64)[None], len(raw), axis=0)
    G[:, :3, :] = raw.reshape(-1, 3, 4)
    T_c0_l = kitti_gt_camera_lidar(calib_path, 0)
    L = G @ T_c0_l
    L[:, :3, :3] = Rotation.from_matrix(L[:, :3, :3]).as_matrix()
    return L


def relative_to_anchor(T: np.ndarray, anchor_idx: int) -> np.ndarray:
    return np.linalg.inv(T[anchor_idx])[None] @ T


def pose_metrics(T_rel: np.ndarray, GT_rel: np.ndarray, lags=(1, 5, 10, 20, 40)) -> dict:
    """Compute anchor-relative RMSE and multi-lag RPE (in scan-index steps, scaled by stride)."""
    dt_anc = np.linalg.norm(T_rel[:, :3, 3] - GT_rel[:, :3, 3], axis=1)
    dr_anc = np.rad2deg(
        Rotation.from_matrix(GT_rel[:, :3, :3].transpose(0, 2, 1) @ T_rel[:, :3, :3]).magnitude()
    )
    out = dict(
        anchor_t_rmse_cm=float(np.sqrt(np.mean(dt_anc**2)) * 100.0),
        anchor_t_max_cm=float(np.max(dt_anc) * 100.0),
        anchor_r_rmse_deg=float(np.sqrt(np.mean(dr_anc**2))),
    )
    n = len(T_rel)
    for lag in lags:
        if lag >= n:
            continue
        i = np.arange(n - lag)
        j = i + lag
        dT = np.linalg.inv(T_rel[i]) @ T_rel[j]
        dG = np.linalg.inv(GT_rel[i]) @ GT_rel[j]
        rt = np.linalg.norm(dT[:, :3, 3] - dG[:, :3, 3], axis=1)
        rr = np.rad2deg(
            Rotation.from_matrix(dG[:, :3, :3].transpose(0, 2, 1) @ dT[:, :3, :3]).magnitude()
        )
        out[f"rpe_lag{lag}_t_cm"] = float(np.sqrt(np.mean(rt**2)) * 100.0)
        out[f"rpe_lag{lag}_r_deg"] = float(np.sqrt(np.mean(rr**2)))
    return out


def accumulate_with_rel_poses(cloud_a0, rel_corrections_or_poses, is_delta: bool) -> np.ndarray:
    """Transform A0 anchor-frame cloud points using per-scan 4x4 delta transforms."""
    xyz = cloud_a0.xyz.astype(np.float64)
    sids = cloud_a0.scan_id
    out = np.empty_like(xyz)
    for s in range(len(rel_corrections_or_poses)):
        m = sids == s
        T = rel_corrections_or_poses[s]
        out[m] = xyz[m] @ T[:3, :3].T + T[:3, 3]
    return out


def map_geometry_metrics(xyz_est: np.ndarray, scan_ids: np.ndarray, xyz_gt: np.ndarray) -> dict:
    """Evaluate accumulated map sharpness (multi-scan plane thickness) and fidelity to GT-pose map."""
    # 1. Surface fidelity vs GT-pose accumulated cloud (downsampled to 0.15m for fast cKDTree)
    idx_est = voxel_sample(xyz_est, 0.15)
    idx_gt = voxel_sample(xyz_gt, 0.15)
    p_est = xyz_est[idx_est]
    p_gt = xyz_gt[idx_gt]
    tree_gt = cKDTree(p_gt)
    dists, _ = tree_gt.query(p_est, k=1, workers=-1)
    static_d = dists[dists < 1.0]

    # 2. Multi-scan planar voxel sharpness (0.8m voxels with >=30 pts and >=3 distinct scans,
    #    planar criterion lambda_0 / lambda_1 < 0.05 on GT or est)
    #    Use the SAME voxel keys on xyz_est (independent of GT) and also compute planar thickness.
    vox_size = 0.8
    keys = np.floor(xyz_est / vox_size).astype(np.int32)
    # Pack 3D int keys into 1D int64
    packed = (
        (keys[:, 0].astype(np.int64) + 100000) * 10000000000
        + (keys[:, 1].astype(np.int64) + 100000) * 100000
        + (keys[:, 2].astype(np.int64) + 100000)
    )
    order = np.argsort(packed)
    packed_s = packed[order]
    xyz_s = xyz_est[order]
    sid_s = scan_ids[order]
    splits = np.flatnonzero(np.diff(packed_s)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(packed_s)]

    thickness_all = []
    thickness_nonground = []
    for a, b in zip(starts, ends):
        if b - a < 40:
            continue
        if len(np.unique(sid_s[a:b])) < 3:
            continue
        pts = xyz_s[a:b]
        cen = pts.mean(axis=0)
        dif = pts - cen
        cov = (dif.T @ dif) / len(pts)
        eig, vec = np.linalg.eigh(cov)
        if eig[1] < 0.02:
            continue
        if eig[0] / eig[1] < 0.05:  # planar voxel
            th_cm = float(np.sqrt(max(eig[0], 0.0)) * 100.0)
            thickness_all.append(th_cm)
            # In LiDAR frame, Z is up; non-ground has |nz| < 0.85
            if abs(vec[2, 0]) < 0.85:
                thickness_nonground.append(th_cm)

    return dict(
        gt_map_dist_median_cm=float(np.median(static_d) * 100.0),
        gt_map_dist_rmse_cm=float(np.sqrt(np.mean(static_d**2)) * 100.0),
        gt_map_dist_p90_cm=float(np.percentile(static_d, 90) * 100.0),
        n_planar_voxels=len(thickness_all),
        plane_thickness_median_cm=float(np.median(thickness_all)) if thickness_all else float("nan"),
        plane_thickness_mean_cm=float(np.mean(thickness_all)) if thickness_all else float("nan"),
        n_nonground_voxels=len(thickness_nonground),
        nonground_thickness_median_cm=float(np.median(thickness_nonground)) if thickness_nonground else float("nan"),
    )


def main():
    out_dir = ROOT / "outputs/compare_seg_opt_balm2_20261217"
    out_dir.mkdir(parents=True, exist_ok=False)

    T_glim_all = load_glim_se3(GLIM_PATH)
    T_gt_all = load_gt_lidar_se3(POSES_PATH, CALIB_PATH)

    summary = {}
    for seg_name, start_f, stop_f in PILOT_SEGMENTS:
        frame_ids = list(range(start_f, stop_f, SCAN_STRIDE))
        anchor_local = len(frame_ids) // 2
        anchor_frame = frame_ids[anchor_local]
        n_scans = len(frame_ids)
        scan_paths = [LIDAR_DIR / f"{f:06d}.bin" for f in frame_ids]

        print(f"\n==================== {seg_name} [{start_f}, {stop_f}) stride={SCAN_STRIDE} (n={n_scans}, anchor={anchor_frame}) ====================")
        T_a0_world = T_glim_all[frame_ids]
        T_gt_world = T_gt_all[frame_ids]
        T_a0_rel = relative_to_anchor(T_a0_world, anchor_local)
        T_gt_rel = relative_to_anchor(T_gt_world, anchor_local)

        # Accumulate A0 cloud in anchor LiDAR frame (exact same input to A1, A2, and evaluation)
        cloud_a0 = accumulate_kitti_rigid_window(
            LIDAR_DIR, GLIM_PATH, TIMES_PATH, frame_ids,
            target_frame_id=anchor_frame, glim_first_frame=0,
            min_range_m=0.5, max_range_m=65.0,
        )
        # Compute GT-pose cloud in anchor frame by applying D_gt = T_gt_rel @ inv(T_a0_rel)
        D_gt = T_gt_rel @ np.linalg.inv(T_a0_rel)
        xyz_gt_map = accumulate_with_rel_poses(cloud_a0, D_gt, is_delta=True)

        seg_res = {}

        # --- Arm 0: A0 (raw GLIM64) ---
        seg_res["A0_GLIM64"] = dict(
            elapsed_s=0.0,
            **pose_metrics(T_a0_rel, T_gt_rel),
            **map_geometry_metrics(cloud_a0.xyz.astype(np.float64), cloud_a0.scan_id, xyz_gt_map),
        )

        # --- Arm 1: A1 (joint_solver) ---
        t0 = time.perf_counter()
        js = JointSettings(anchor_scan_id=anchor_local, iterations=5, legacy_roi=False)
        res_a1 = solve_joint(cloud_a0, js)
        t_a1 = time.perf_counter() - t0
        T_a1_rel = res_a1.transforms @ T_a0_rel
        seg_res["A1_Joint"] = dict(
            elapsed_s=float(t_a1),
            **pose_metrics(T_a1_rel, T_gt_rel),
            **map_geometry_metrics(res_a1.xyz.astype(np.float64), cloud_a0.scan_id, xyz_gt_map),
        )

        # --- Arm 2: A2 (pgo_solver) ---
        t0 = time.perf_counter()
        ps = PGOSettings(pairs=js, iterations=4)
        res_a2 = solve_pgo(cloud_a0, ps)
        t_a2 = time.perf_counter() - t0
        T_a2_rel = res_a2.transforms @ T_a0_rel
        seg_res["A2_PGO"] = dict(
            elapsed_s=float(t_a2),
            **pose_metrics(T_a2_rel, T_gt_rel),
            **map_geometry_metrics(res_a2.xyz.astype(np.float64), cloud_a0.scan_id, xyz_gt_map),
        )

        # --- Arm 3: BALM2 (voxel_size=2.0, outer_iters=2) ---
        for vox in (2.0, 1.0):
            label = f"BALM2_v{vox:.1f}"
            t0 = time.perf_counter()
            bset = BALM2Settings(voxel_size=vox, outer_iters=2, min_range_m=0.5, max_range_m=65.0)
            res_b = run_balm2(scan_paths, T_a0_world, bset)
            t_b = time.perf_counter() - t0
            T_b_rel = relative_to_anchor(res_b.poses_world_lidar, anchor_local)
            D_b = T_b_rel @ np.linalg.inv(T_a0_rel)
            xyz_b = accumulate_with_rel_poses(cloud_a0, D_b, is_delta=True)
            seg_res[label] = dict(
                elapsed_s=float(t_b),
                plane_voxels_per_iter=res_b.meta["plane_voxels_per_iter"],
                **pose_metrics(T_b_rel, T_gt_rel),
                **map_geometry_metrics(xyz_b, cloud_a0.scan_id, xyz_gt_map),
            )

        # --- Oracle reference: GT poses ---
        seg_res["GT_Oracle"] = dict(
            elapsed_s=0.0,
            anchor_t_rmse_cm=0.0, anchor_t_max_cm=0.0, anchor_r_rmse_deg=0.0,
            **map_geometry_metrics(xyz_gt_map, cloud_a0.scan_id, xyz_gt_map),
        )

        print(f"  {'Method':12s} | {'time':>5s} | {'Anc_t':>6s} | {'Anc_r':>6s} | {'RPE1':>5s} | {'RPE5':>5s} | {'RPE20':>6s} | {'GTmap_med':>9s} | {'GTmap_p90':>9s} | {'Pln_th':>6s} | {'NG_th':>6s}")
        print("  " + "-" * 105)
        for mname, r in seg_res.items():
            print(
                f"  {mname:12s} | {r['elapsed_s']:4.1f}s | {r['anchor_t_rmse_cm']:5.2f}c | {r['anchor_r_rmse_deg']:5.3f}d | "
                f"{r.get('rpe_lag1_t_cm', 0.0):5.2f} | {r.get('rpe_lag5_t_cm', 0.0):5.2f} | {r.get('rpe_lag20_t_cm', 0.0):6.2f} | "
                f"{r['gt_map_dist_median_cm']:8.2f}c | {r['gt_map_dist_p90_cm']:8.2f}c | "
                f"{r['plane_thickness_median_cm']:5.2f}c | {r['nonground_thickness_median_cm']:5.2f}c"
            )
        summary[seg_name] = seg_res

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
