#!/usr/bin/env python3
"""Pilot: Export and classify BALM2 converged plane surfels (ground / wall / other)
on KITTI 07 segments (batch64_times 64ch, new 2_t0_effDP_BASE boundaries).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import (
    BALM2Settings,
    run_balm2,
    save_planes_csv,
    save_planes_ply,
    transform_and_classify_planes,
)

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
GLIM_PATH = Path("/home/myungw00/PROJECT/glim/batch64_times/result_kitti07_64/odom_lidar.txt")
LIDAR_DIR = KITTI / "data_odometry_velodyne/sequences/07/velodyne"

PILOT_SEGMENTS = [
    ("seg0", 0, 120),
    ("seg2", 220, 320),
    ("seg6", 920, 1091),
]
SCAN_STRIDE = 2


def load_glim_se3(path: Path) -> np.ndarray:
    a = np.loadtxt(path, dtype=np.float64, ndmin=2)
    T = np.repeat(np.eye(4, dtype=np.float64)[None], len(a), axis=0)
    T[:, :3, :3] = Rotation.from_quat(a[:, 4:8]).as_matrix()
    T[:, :3, 3] = a[:, 1:4]
    return T


def normal_diversity(normals: np.ndarray) -> dict:
    if len(normals) == 0:
        return dict(eigvals=[0.0, 0.0, 0.0], cond=float("inf"))
    M = normals.T @ normals
    ev = np.sort(np.linalg.eigvalsh(M))[::-1]
    ev = np.maximum(ev, 0.0)
    return dict(eigvals=ev.tolist(), cond=float(ev[0] / max(ev[-1], 1e-12)))


def main():
    out_dir = ROOT / "outputs/balm2_planes_pilot_20261217"
    out_dir.mkdir(parents=True, exist_ok=False)

    T_glim = load_glim_se3(GLIM_PATH)
    summary = {}

    for seg_name, start_f, stop_f in PILOT_SEGMENTS:
        frame_ids = list(range(start_f, stop_f, SCAN_STRIDE))
        anchor_local = len(frame_ids) // 2
        anchor_frame = frame_ids[anchor_local]
        scan_paths = [LIDAR_DIR / f"{f:06d}.bin" for f in frame_ids]

        res = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2))
        planes = transform_and_classify_planes(res.planes_world, res.poses_world_lidar[anchor_local])

        seg_dir = out_dir / seg_name
        seg_dir.mkdir()
        save_planes_csv(seg_dir / "planes_anchor.csv", planes)
        save_planes_ply(seg_dir / "planes_anchor_colored.ply", planes)

        labels = np.array(planes.labels)
        m_g = labels == "ground"
        m_w = labels == "wall"
        m_o = labels == "other"
        m_wx = m_w & (np.abs(planes.normals[:, 0]) >= np.abs(planes.normals[:, 1]))
        m_wy = m_w & (np.abs(planes.normals[:, 0]) < np.abs(planes.normals[:, 1]))

        div_g = normal_diversity(planes.normals[m_g])
        div_gw = normal_diversity(planes.normals[m_g | m_w])

        rec = dict(
            segment=seg_name,
            anchor_frame=anchor_frame,
            elapsed_s=res.meta["elapsed_s"],
            total_planes=planes.count,
            ground_n=int(m_g.sum()),
            wall_n=int(m_w.sum()),
            wall_x_normal_n=int(m_wx.sum()),
            wall_y_normal_n=int(m_wy.sum()),
            other_n=int(m_o.sum()),
            ground_thickness_med_cm=float(np.median(planes.thickness_m[m_g]) * 100.0) if m_g.any() else None,
            wall_thickness_med_cm=float(np.median(planes.thickness_m[m_w]) * 100.0) if m_w.any() else None,
            ground_scans_med=float(np.median(planes.n_scans[m_g])) if m_g.any() else None,
            wall_scans_med=float(np.median(planes.n_scans[m_w])) if m_w.any() else None,
            normal_div_ground_only=div_g,
            normal_div_ground_plus_wall=div_gw,
        )
        summary[seg_name] = rec
        print(
            f"[{seg_name} anc={anchor_frame}] total={rec['total_planes']:4d} | "
            f"ground={rec['ground_n']:4d} (th={rec['ground_thickness_med_cm']:.2f}cm, scans={rec['ground_scans_med']:.0f}) | "
            f"wall={rec['wall_n']:4d} [X-norm={rec['wall_x_normal_n']:3d}, Y-norm={rec['wall_y_normal_n']:3d}] "
            f"(th={rec['wall_thickness_med_cm']:.2f}cm, scans={rec['wall_scans_med']:.0f}) | "
            f"other={rec['other_n']:3d} | cond(G)={div_g['cond']:.1f} -> cond(G+W)={div_gw['cond']:.2f}"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved pilot planes & colored PLYs to {out_dir}")


if __name__ == "__main__":
    main()
