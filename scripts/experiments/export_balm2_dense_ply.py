#!/usr/bin/env python3
"""Export dense accumulated LiDAR point clouds colored by BALM2 converged plane labels
(ground=green, wall-X=red, wall-Y=blue, other-plane=yellow, non-planar=dark gray)
as binary PLY for CloudCompare.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Settings, run_balm2, transform_and_classify_planes
from spade_calib.io.kitti import accumulate_kitti_rigid_window
from spade_calib.lidar.joint_solver import voxel_sample

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
GLIM_PATH = Path("/home/myungw00/PROJECT/glim/batch64_times/result_kitti07_64/odom_lidar.txt")
LIDAR_DIR = KITTI / "data_odometry_velodyne/sequences/07/velodyne"
TIMES_PATH = KITTI / "data_odometry_calib/sequences/07/times.txt"
OUT_DIR = ROOT / "outputs/balm2_planes_pilot_20261217"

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


def write_binary_rgb_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    n = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    buf = np.empty(n, dtype=dtype)
    buf["x"] = xyz[:, 0].astype(np.float32)
    buf["y"] = xyz[:, 1].astype(np.float32)
    buf["z"] = xyz[:, 2].astype(np.float32)
    buf["r"] = rgb[:, 0]
    buf["g"] = rgb[:, 1]
    buf["b"] = rgb[:, 2]
    with path.open("wb") as f:
        f.write(header)
        buf.tofile(f)


def main():
    T_glim = load_glim_se3(GLIM_PATH)
    for seg_name, start_f, stop_f in PILOT_SEGMENTS:
        frame_ids = list(range(start_f, stop_f, SCAN_STRIDE))
        anchor_local = len(frame_ids) // 2
        anchor_frame = frame_ids[anchor_local]
        scan_paths = [LIDAR_DIR / f"{f:06d}.bin" for f in frame_ids]

        res = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2))
        planes = transform_and_classify_planes(res.planes_world, res.poses_world_lidar[anchor_local])

        # Accumulate A0 cloud, then apply BALM2 delta transforms to anchor frame
        cloud_a0 = accumulate_kitti_rigid_window(
            LIDAR_DIR, GLIM_PATH, TIMES_PATH, frame_ids,
            target_frame_id=anchor_frame, glim_first_frame=0,
            min_range_m=0.5, max_range_m=65.0,
        )
        T_a0_rel = np.linalg.inv(T_glim[anchor_frame])[None] @ T_glim[frame_ids]
        T_b_rel = np.linalg.inv(res.poses_world_lidar[anchor_local])[None] @ res.poses_world_lidar
        D_b = T_b_rel @ np.linalg.inv(T_a0_rel)

        xyz = cloud_a0.xyz.astype(np.float64)
        sids = cloud_a0.scan_id
        xyz_b = np.empty_like(xyz)
        for s in range(len(frame_ids)):
            m = sids == s
            T = D_b[s]
            xyz_b[m] = xyz[m] @ T[:3, :3].T + T[:3, 3]

        # Voxel-thin to 0.08m for crisp, fast CloudCompare visualization
        keep = voxel_sample(xyz_b, 0.08)
        pts = xyz_b[keep]

        # Assign each point to nearest BALM2 plane centroid (within 1.8m & perp dist < 0.15m)
        tree = cKDTree(planes.centroids)
        dists, nn = tree.query(pts, k=1, workers=-1)
        perp = np.abs(np.einsum("ij,ij->i", pts - planes.centroids[nn], planes.normals[nn]))
        valid = (dists <= 1.8) & (perp <= 0.15)

        rgb = np.full((len(pts), 3), [90, 90, 90], dtype=np.uint8)
        labels = np.array(planes.labels)
        nn_lbl = labels[nn]
        m_g = valid & (nn_lbl == "ground")
        m_w = valid & (nn_lbl == "wall")
        m_wx = m_w & (np.abs(planes.normals[nn, 0]) >= np.abs(planes.normals[nn, 1]))
        m_wy = m_w & ~m_wx
        m_o = valid & (nn_lbl == "other")

        rgb[m_g] = [40, 220, 60]     # green: ground
        rgb[m_wx] = [235, 60, 60]    # red: wall (X-normal)
        rgb[m_wy] = [60, 120, 240]   # blue: wall (Y-normal)
        rgb[m_o] = [210, 190, 90]    # yellow-tan: other planar

        seg_dir = OUT_DIR / seg_name
        seg_dir.mkdir(parents=True, exist_ok=True)
        out_ply = seg_dir / "points_labeled_colored.ply"
        write_binary_rgb_ply(out_ply, pts, rgb)

        # Also save planes-only (excluding non-planar gray points) for cleaner plane inspection
        out_ply_only = seg_dir / "points_planes_only_colored.ply"
        write_binary_rgb_ply(out_ply_only, pts[valid], rgb[valid])

        print(
            f"[{seg_name}] total_pts={len(pts):,d} | ground={int(m_g.sum()):,d} | "
            f"wall_X={int(m_wx.sum()):,d} | wall_Y={int(m_wy.sum()):,d} | "
            f"other={int(m_o.sum()):,d} | non_planar={int((~valid).sum()):,d} -> {out_ply.name}"
        )


if __name__ == "__main__":
    main()
