#!/usr/bin/env python3
"""Generate pure LiDAR-frame KISS-ICP trajectories (T_W_L, T_0 = I_4) for KITTI Odometry 00-10.

Run with:
  /home/myungw00/PROJECT/kiss_slam/kiss_slam/bin/python scripts/experiments/run_kiss_icp_kitti.py

CRITICAL: Does NOT apply KITTI camera0 extrinsic (zero calib.txt usage during odometry!).
Reads raw velodyne/{f:06d}.bin directly, sets deskew=False (KITTI Odometry .bin is already
motion-compensated), saves TUM poses with timestamp = 1.0 + times.txt[i] for SPADE-Calib.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from scipy.spatial.transform import Rotation

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
OUT_TRAJ_ROOT = Path("/home/myungw00/PROJECT/kiss_slam/kitti_trajectories")
OUT_REPORT_DIR = Path("/home/myungw00/PROJECT/SPADE-Calib/results/kiss_icp_benchmark_20261222")


def load_kitti_calib_t_c0_l(calib_path: Path) -> np.ndarray:
    vals = {}
    for line in calib_path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = np.fromstring(v.strip(), sep=" ")
    Tr = np.eye(4, dtype=np.float64)
    Tr[:3, :] = vals["Tr"].reshape(3, 4)
    return Tr


def eval_lidar_odom_vs_gt(T_est: np.ndarray, seq: str, lag: int = 10) -> dict:
    """Evaluation-only lag-10 RPE and ATE against GT LiDAR trajectory."""
    gt_path = KITTI / f"data_odometry_poses/poses/{seq}.txt"
    cal_path = KITTI / f"data_odometry_calib/sequences/{seq}/calib.txt"
    poses = np.loadtxt(gt_path, ndmin=2)
    n = min(len(T_est), len(poses))
    G = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    G[:, :3, :] = poses[:n].reshape(-1, 3, 4)
    T_c0_l = load_kitti_calib_t_c0_l(cal_path)
    T_gt_l = G @ T_c0_l
    # Relative to frame 0 so ATE/RPE are clean
    T_gt_l = np.linalg.inv(T_gt_l[0]) @ T_gt_l
    T_e = T_est[:n]

    i = np.arange(0, n - lag)
    j = i + lag
    Re_rel = np.einsum("nji,njk->nik", T_e[i, :3, :3], T_e[j, :3, :3])
    Rg_rel = np.einsum("nji,njk->nik", T_gt_l[i, :3, :3], T_gt_l[j, :3, :3])
    te_rel = np.einsum("nji,nj->ni", T_e[i, :3, :3], T_e[j, :3, 3] - T_e[i, :3, 3])
    tg_rel = np.einsum("nji,nj->ni", T_gt_l[i, :3, :3], T_gt_l[j, :3, 3] - T_gt_l[i, :3, 3])

    rpe_t = np.linalg.norm(te_rel - tg_rel, axis=1)
    rpe_r_deg = np.degrees(Rotation.from_matrix(Rg_rel.transpose(0, 2, 1) @ Re_rel).magnitude())

    # Kabsch ATE (translation)
    pe = T_e[:, :3, 3] - T_e[:, :3, 3].mean(axis=0)
    pg = T_gt_l[:, :3, 3] - T_gt_l[:, :3, 3].mean(axis=0)
    U, _, Vt = np.linalg.svd(pe.T @ pg)
    R_align = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    ate_m = float(np.sqrt(np.mean(np.sum((pe @ R_align - pg) ** 2, axis=1))))

    return {
        "n_eval": int(n),
        "lag": lag,
        "rpe_t_mean_cm": round(float(np.mean(rpe_t) * 100.0), 3),
        "rpe_t_med_cm": round(float(np.median(rpe_t) * 100.0), 3),
        "rpe_t_rmse_cm": round(float(np.sqrt(np.mean(rpe_t ** 2)) * 100.0), 3),
        "rpe_r_mean_deg": round(float(np.mean(rpe_r_deg)), 4),
        "rpe_r_med_deg": round(float(np.median(rpe_r_deg)), 4),
        "ate_rmse_m": round(ate_m, 4),
    }


def run_one_seq(seq: str, out_traj_root: str) -> dict:
    t0 = time.time()
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    times_path = KITTI / f"data_odometry_calib/sequences/{seq}/times.txt"
    times = np.loadtxt(times_path)
    bin_files = sorted(lidar_dir.glob("*.bin"))
    n_frames = len(bin_files)
    assert n_frames == len(times), f"Seq {seq}: bin ({n_frames}) != times ({len(times)})"

    cfg = load_config(None)
    cfg.data.deskew = False
    odometry = KissICP(config=cfg)

    poses = np.empty((n_frames, 4, 4), dtype=np.float64)
    for idx, bp in enumerate(bin_files):
        pts = np.fromfile(bp, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        ts = np.zeros(len(pts), dtype=np.float64)
        odometry.register_frame(pts, ts)
        poses[idx] = odometry.last_pose

    # Sanity checks
    assert np.all(np.isfinite(poses)), f"Non-finite pose in seq {seq}"
    assert np.allclose(poses[0], np.eye(4), atol=1e-9), f"Pose 0 not identity in seq {seq}"
    quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()  # qx, qy, qz, qw
    assert np.max(np.abs(np.linalg.norm(quats, axis=1) - 1.0)) < 1e-6, f"Bad quat norm in seq {seq}"

    out_dir = Path(out_traj_root) / f"result_kitti{seq}_kiss"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "odom_lidar.txt"
    tum_ts = 1.0 + times
    mat = np.column_stack([tum_ts, poses[:, :3, 3], quats])
    np.savetxt(out_file, mat, fmt="%.9f %.6f %.6f %.6f %.6f %.6f %.6f %.6f")

    elapsed = time.time() - t0
    metrics = eval_lidar_odom_vs_gt(poses, seq, lag=10)
    print(
        f"[KISS-ICP seq {seq}] n={n_frames:4d} {elapsed:5.1f}s ({n_frames/elapsed:5.1f} FPS) | "
        f"RPE10 t={metrics['rpe_t_mean_cm']:.2f}cm (med {metrics['rpe_t_med_cm']:.2f}), "
        f"r={metrics['rpe_r_mean_deg']:.3f}deg | ATE={metrics['ate_rmse_m']:.3f}m",
        flush=True,
    )
    return {
        "seq": seq,
        "out_file": str(out_file),
        "n_frames": n_frames,
        "elapsed_s": round(elapsed, 2),
        "fps": round(n_frames / max(elapsed, 1e-6), 2),
        "deskew": False,
        "max_range": float(cfg.data.max_range),
        "min_range": float(cfg.data.min_range),
        "voxel_size": float(cfg.mapping.voxel_size) if cfg.mapping.voxel_size is not None else None,
        "eval_vs_gt": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out-traj-root", type=Path, default=OUT_TRAJ_ROOT)
    parser.add_argument("--out-report-dir", type=Path, default=OUT_REPORT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    args.out_traj_root.mkdir(parents=True, exist_ok=True)
    args.out_report_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    t_all = time.time()
    if args.workers <= 1 or len(args.seqs) == 1:
        for seq in args.seqs:
            r = run_one_seq(seq, str(args.out_traj_root))
            results[seq] = r
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one_seq, s, str(args.out_traj_root)): s for s in args.seqs}
            for fut in as_completed(futs):
                r = fut.result()
                results[r["seq"]] = r

    ordered = {s: results[s] for s in sorted(results)}
    out_json = args.out_report_dir / "kiss_icp_gen_summary.json"
    out_json.write_text(json.dumps({
        "kiss_icp_version": "1.3.0",
        "total_wall_s": round(time.time() - t_all, 2),
        "results": ordered,
    }, indent=2))
    print(f"\nSaved {out_json} (total wall {time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
