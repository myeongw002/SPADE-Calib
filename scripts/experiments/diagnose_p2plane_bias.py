#!/usr/bin/env python3
"""Decompose the GT-start residual bias (~6-9 cm, ty ~ -5.3 cm) in 6-DoF SfM-to-BALM2-Plane calibration:
  Arm A: BALM2 planes (GLIM64) — baseline from run_balm2_p2plane_calib.py
  Arm B: GT-LiDAR-pose planes (exact KITTI GT LiDAR poses, no BALM2) — isolates LiDAR pose error
  Arm C: BALM2 planes + road-center ground filter (|y_L| <= 3.5m) — isolates curb/sidewalk matching bias
  Arm D: BALM2 planes + near-range SfM points (2..18m) — isolates SfM far-range pitch/scale curvature
  Arm E: GT-LiDAR-pose planes + road-center + near-range (combined oracle ceiling)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from run_balm2_p2plane_calib import build_segment_data, solve_p2plane_6dof, KITTI, G64_PATTERN
from spade_calib.evaluation.kitti import evaluate_camera_lidar, kitti_gt_camera_lidar
from spade_calib.io.kitti import accumulate_kitti_rigid_window


def load_gt_lidar_se3(seq: str) -> np.ndarray:
    poses_path = KITTI / f"data_odometry_poses/poses/{seq}.txt"
    calib_path = KITTI / f"data_odometry_calib/sequences/{seq}/calib.txt"
    raw = np.loadtxt(poses_path, dtype=np.float64, ndmin=2)
    G = np.repeat(np.eye(4, dtype=np.float64)[None], len(raw), axis=0)
    G[:, :3, :] = raw.reshape(-1, 3, 4)
    T_c0_l = kitti_gt_camera_lidar(calib_path, 0)
    L = G @ T_c0_l
    L[:, :3, :3] = Rotation.from_matrix(L[:, :3, :3]).as_matrix()
    return L


def extract_planes_from_gt_poses(seq: str, d, part, scan_stride: int = 2, vox_size: float = 1.0):
    """Build planar voxels directly from KITTI GT LiDAR poses (zero LiDAR pose error oracle)."""
    T_gt_all = load_gt_lidar_se3(seq)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    times_path = KITTI / f"data_odometry_calib/sequences/{seq}/times.txt"
    glim_path = Path(G64_PATTERN.format(seq=seq)).expanduser().resolve()

    # Load GLIM only so accumulate_kitti_rigid_window loads raw bins; we immediately replace poses with GT
    a_glim = np.loadtxt(glim_path, dtype=np.float64, ndmin=2)
    T_glim = np.repeat(np.eye(4, dtype=np.float64)[None], len(a_glim), axis=0)
    T_glim[:, :3, :3] = Rotation.from_quat(a_glim[:, 4:8]).as_matrix()
    T_glim[:, :3, 3] = a_glim[:, 1:4]

    gt_planes_per_seg = []
    for k, (a, b) in enumerate(part.intervals):
        mid = (a + b) // 2
        w_start = max(a, mid - 40)
        w_stop = min(b, mid + 41)
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
        if len(frame_ids) < 10:
            frame_ids = [int(d.ids[idx]) for idx in range(a, b, scan_stride)]
        anc_local = len(frame_ids) // 2
        anc_frame = frame_ids[anc_local]

        cloud_a0 = accumulate_kitti_rigid_window(
            lidar_dir, glim_path, times_path, frame_ids,
            target_frame_id=anc_frame, glim_first_frame=0,
            min_range_m=0.5, max_range_m=65.0,
        )
        T_a0_rel = np.linalg.inv(T_glim[anc_frame])[None] @ T_glim[frame_ids]
        T_gt_rel = np.linalg.inv(T_gt_all[anc_frame])[None] @ T_gt_all[frame_ids]
        D_gt = T_gt_rel @ np.linalg.inv(T_a0_rel)

        xyz = cloud_a0.xyz.astype(np.float64)
        sids = cloud_a0.scan_id
        xyz_gt = np.empty_like(xyz)
        for s in range(len(frame_ids)):
            m = sids == s
            T = D_gt[s]
            xyz_gt[m] = xyz[m] @ T[:3, :3].T + T[:3, 3]

        # Voxel PCA (1.0m voxels, matching BALM2 leaf scale)
        keys = np.floor(xyz_gt / vox_size).astype(np.int32)
        packed = (
            (keys[:, 0].astype(np.int64) + 100000) * 10000000000
            + (keys[:, 1].astype(np.int64) + 100000) * 100000
            + (keys[:, 2].astype(np.int64) + 100000)
        )
        order = np.argsort(packed)
        packed_s = packed[order]
        xyz_s = xyz_gt[order]
        sid_s = sids[order]
        splits = np.flatnonzero(np.diff(packed_s)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(packed_s)]

        cs, ns, ths, grps = [], [], [], []
        for l_i, r_i in zip(starts, ends):
            if r_i - l_i < 60:
                continue
            if len(np.unique(sid_s[l_i:r_i])) < 4:
                continue
            pts = xyz_s[l_i:r_i]
            cen = pts.mean(axis=0)
            dif = pts - cen
            cov = (dif.T @ dif) / len(pts)
            eig, vec = np.linalg.eigh(cov)
            if eig[1] < 0.04:
                continue
            th = float(np.sqrt(max(eig[0], 0.0)))
            if th > 0.08 or (eig[0] / eig[1]) > (1.0 / 16.0):
                continue
            nv = vec[:, 0].copy()
            abs_nz = abs(nv[2])
            if abs_nz >= 0.90 and -2.6 <= cen[2] <= -1.0:
                if nv[2] < 0:
                    nv = -nv
                grp = 0
            elif abs_nz <= 0.35:
                if np.dot(nv, cen) > 0:
                    nv = -nv
                grp = 1 if abs(nv[0]) >= abs(nv[1]) else 2
            else:
                continue
            cs.append(cen)
            ns.append(nv)
            ths.append(th)
            grps.append(grp)

        c_arr = np.asarray(cs, dtype=np.float64)
        n_arr = np.asarray(ns, dtype=np.float64)
        th_arr = np.asarray(ths, dtype=np.float64)
        g_arr = np.asarray(grps, dtype=np.int64)
        gt_planes_per_seg.append((c_arr, n_arr, th_arr, g_arr))
    return gt_planes_per_seg


def filter_seg_items(seg_items, *, gt_planes=None, road_center_y=None, max_sfm_dist=None):
    out = []
    for idx, it in enumerate(seg_items):
        if gt_planes is not None:
            c_p, n_p, th_p, g_p = gt_planes[idx]
        else:
            c_p, n_p, th_p, g_p = it["plane_c"], it["plane_n"], it["plane_th"], it["plane_grp"]

        if road_center_y is not None:
            # Keep ground only near road center |y_L| <= road_center_y; keep all walls
            keep_p = (g_p != 0) | (np.abs(c_p[:, 1]) <= road_center_y)
            c_p, n_p, th_p, g_p = c_p[keep_p], n_p[keep_p], th_p[keep_p], g_p[keep_p]

        pc = it["sfm_c"]
        ws = it["sfm_w"]
        if max_sfm_dist is not None and len(pc) > 0:
            rng = np.linalg.norm(pc, axis=1)
            km = rng <= max_sfm_dist
            pc, ws = pc[km], ws[km]

        out.append(dict(
            seg=it["seg"], anchor_frame=it["anchor_frame"], scale=it["scale"],
            n_scans=it["n_scans"],
            plane_c=c_p, plane_n=n_p, plane_th=th_p, plane_grp=g_p,
            tree=cKDTree(c_p),
            sfm_c=pc, sfm_w=ws,
        ))
    return out


def main():
    out_dir = ROOT / "outputs/diag_p2plane_bias_20261217"
    out_dir.mkdir(parents=True, exist_ok=False)

    all_res = {}
    for seq in ("07", "09", "10"):
        print(f"\n==================== SEQUENCE {seq} ====================")
        d, part, mask, X_he, scales, seg_balm = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        gt_planes = extract_planes_from_gt_poses(seq, d, part, scan_stride=2, vox_size=1.0)

        arms = {
            "A_BALM2_orig": seg_balm,
            "B_GT_LiDAR_planes": filter_seg_items(seg_balm, gt_planes=gt_planes),
            "C_BALM2_road_ctr3.5m": filter_seg_items(seg_balm, road_center_y=3.5),
            "D_BALM2_near18m": filter_seg_items(seg_balm, max_sfm_dist=18.0),
            "E_GT_LiDAR+road+18m": filter_seg_items(seg_balm, gt_planes=gt_planes, road_center_y=3.5, max_sfm_dist=18.0),
        }

        seq_res = {}
        print(f"  {'Arm':22s} | {'Mode':12s} | {'t_err':>7s} | {'[tx, ty, tz] (cm)':>23s} | {'r_deg':>6s}")
        print("  " + "-" * 80)
        for aname, items in arms.items():
            seq_res[aname] = {}
            for mode in ("L1_equal_1_over_N", "L2_saturated"):
                X_opt, diag = solve_p2plane_6dof(
                    d.xgt, items,
                    mode=mode, outer_iters=4, n0_sat=500.0,
                    group_alphas=(0.25, 0.375, 0.375), f_scale=0.10,
                )
                e = evaluate_camera_lidar(X_opt, d.xgt)
                xyz_cm = [v * 100.0 for v in e["translation_error_vector_camera_m"]]
                rec = dict(
                    t_cm=e["translation_error_total_m"] * 100.0,
                    r_deg=e["rotation_error_total_deg"],
                    xyz_cm=xyz_cm,
                    n_groups=diag["n_groups"],
                )
                seq_res[aname][mode] = rec
                xyz_s = f"[{xyz_cm[0]:+5.1f},{xyz_cm[1]:+5.1f},{xyz_cm[2]:+5.1f}]"
                print(f"  {aname:22s} | {mode[:12]:12s} | {rec['t_cm']:6.2f}c | {xyz_s:>23s} | {rec['r_deg']:6.3f}")
        all_res[seq] = seq_res

    print("\n==================== 3-SEQ MEAN (GT_start bias check) ====================")
    for aname in all_res["07"].keys():
        for mode in ("L1_equal_1_over_N", "L2_saturated"):
            ts = [all_res[s][aname][mode]["t_cm"] for s in ("07", "09", "10")]
            rs = [all_res[s][aname][mode]["r_deg"] for s in ("07", "09", "10")]
            tys = [all_res[s][aname][mode]["xyz_cm"][1] for s in ("07", "09", "10")]
            tzs = [all_res[s][aname][mode]["xyz_cm"][2] for s in ("07", "09", "10")]
            print(
                f"  {aname:22s} | {mode[:12]:12s} | mean_t={np.mean(ts):5.2f}c ({ts[0]:.1f}/{ts[1]:.1f}/{ts[2]:.1f}) "
                f"| mean_ty={np.mean(tys):+5.1f}c | mean_tz={np.mean(tzs):+5.1f}c | mean_r={np.mean(rs):.3f}d"
            )

    (out_dir / "summary.json").write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
