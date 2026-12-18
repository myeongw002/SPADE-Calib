#!/usr/bin/env python3
"""Diagnose KITTI 03 & 05 scale segmentation, max_k_cap saturation, and local anchor-window scale drift.

Tests on KITTI 03 and 05:
  1. Compare max_k_cap=12 vs length-proportional max_k_cap=max(12, n_frames//100).
  2. For each segment, compare:
     - s_seg:    segment-wide scale from 2_t0_effDP_BASE
     - s_loc:    GT-free local scale estimated strictly within anchor +- 40 window (using X_he)
     - s_gt_loc: Oracle GT scale strictly within anchor +- 40 window (using X_gt & GT lidar poses)
  3. Re-evaluate BALM2 + M3_TightGround (L0) under:
     (A) max_k_cap=12, s_seg (baseline from unseen test)
     (B) max_k_cap=len//100, s_seg
     (C) max_k_cap=len//100, s_loc (100% GT-free)
     (D) max_k_cap=len//100, s_gt_loc (Oracle diagnostic only)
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

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from balm2_wrapper import BALM2Settings, run_balm2, transform_and_classify_planes
from eval_ground_clutter_filter import attach_anchor_raw_trees, solve_p2plane_filtered
from eval_improvements_64ch import exact_within_dp_partition
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def build_with_kcap(seq: str, max_k_cap: int, scan_stride: int = 2, max_cam_dist: float = 35.0):
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=False, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    pgt = d.pairs["GT"]
    n_frames = len(d.ids)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit_he.T_camera_lidar
    scales = fit_he.scales

    # Estimate per-pair scales using X_he (GT-free) and X_gt (Oracle)
    ev_he = estimate_pair_scales(p64, X_he, d.ss)
    ev_gt = estimate_pair_scales(pgt, d.xgt, d.ss)

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    imgs = load_registered_images(sfm_dir / "images.bin")
    frame_to_img = {}
    for _, rec in imgs.items():
        fid = frame_id_from_name(rec.name)
        q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
        R_cw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        t_cw = np.asarray(rec.tvec, dtype=np.float64)
        frame_to_img[fid] = (rec.image_id, R_cw, t_cw)
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))

    glim_path = Path(G64_PATTERN.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    seg_items = []
    seg_scale_diag = []
    for k, (a, b) in enumerate(part.intervals):
        s_seg = float(scales[k])
        mid = (a + b) // 2
        w_start = max(a, mid - 40)
        w_stop = min(b, mid + 41)
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
        if len(frame_ids) < 10:
            frame_ids = [int(d.ids[idx]) for idx in range(a, b, scan_stride)]
        anc_local = len(frame_ids) // 2
        anc_frame = frame_ids[anc_local]
        scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

        # Local window pair scales (both i and j inside [w_start, w_stop])
        in_win = (p64.indices[:, 0] >= w_start) & (p64.indices[:, 1] < w_stop)
        loc_valid = in_win & ev_he.valid
        gt_valid = in_win & ev_gt.valid
        s_loc = float(np.median(ev_he.scale[loc_valid])) if np.sum(loc_valid) >= 5 else s_seg
        s_gt_loc = float(np.median(ev_gt.scale[gt_valid])) if np.sum(gt_valid) >= 5 else s_seg

        # Full-segment GT scale too
        in_seg = (p64.indices[:, 0] >= a) & (p64.indices[:, 1] < b) & ev_gt.valid
        s_gt_seg = float(np.median(ev_gt.scale[in_seg])) if np.sum(in_seg) >= 5 else s_seg

        # Scale drift across segment (start quarter vs end quarter of segment in GT)
        if np.sum(in_seg) >= 20:
            s_vals = ev_gt.scale[in_seg]
            q1 = float(np.median(s_vals[: max(5, len(s_vals) // 4)]))
            q4 = float(np.median(s_vals[-max(5, len(s_vals) // 4) :]))
            drift_pct = (q4 - q1) / s_gt_seg * 100.0
        else:
            drift_pct = 0.0

        seg_scale_diag.append(dict(
            seg=k, interval=[int(a), int(b)], length=int(b - a), anchor_frame=int(anc_frame),
            s_seg=round(s_seg, 4), s_loc=round(s_loc, 4), s_gt_loc=round(s_gt_loc, 4), s_gt_seg=round(s_gt_seg, 4),
            err_seg_vs_gtloc_pct=round((s_seg - s_gt_loc) / s_gt_loc * 100.0, 3),
            err_loc_vs_gtloc_pct=round((s_loc - s_gt_loc) / s_gt_loc * 100.0, 3),
            within_seg_gt_drift_pct=round(drift_pct, 2),
        ))

        res_b = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2))
        planes = transform_and_classify_planes(res_b.planes_world, res_b.poses_world_lidar[anc_local])
        lbl_arr = np.array(planes.labels)
        good_p = (
            (planes.n_scans >= 4)
            & (planes.n_points >= 60)
            & (planes.thickness_m <= 0.08)
            & (planes.eigenvalues[:, 1] >= 0.04)
            & np.isin(lbl_arr, ["ground", "wall"])
        )
        c_p = planes.centroids[good_p]
        n_p = planes.normals[good_p]
        th_p = planes.thickness_m[good_p]
        lbl_p = lbl_arr[good_p]
        grp_p = np.zeros(len(c_p), dtype=np.int64)
        for i in range(len(c_p)):
            if lbl_p[i] == "ground":
                grp_p[i] = 0
                if n_p[i, 2] < 0:
                    n_p[i] = -n_p[i]
            else:
                grp_p[i] = 1 if abs(n_p[i, 0]) >= abs(n_p[i, 1]) else 2
                if np.dot(n_p[i], c_p[i]) > 0:
                    n_p[i] = -n_p[i]

        # Store RAW (unscaled) camera-frame SfM points so we can rescale cleanly!
        win_img_ids = {frame_to_img[f][0] for f in frame_ids if f in frame_to_img}
        _, R_cw_anc, t_cw_anc = frame_to_img[anc_frame]
        pts_c_raw = []
        for tr in tracks:
            if not any(iid in win_img_ids for iid in tr.image_ids):
                continue
            if tr.error_px > 2.0 or len(tr.image_ids) < 3:
                continue
            pc_raw = R_cw_anc @ tr.xyz + t_cw_anc
            if pc_raw[2] <= 0.0:
                continue
            rng = float(np.linalg.norm(pc_raw) * s_seg)
            if 2.0 <= rng <= max_cam_dist:
                pts_c_raw.append(pc_raw)
        pts_c_raw = np.asarray(pts_c_raw, dtype=np.float64)

        seg_items.append(dict(
            seg=k, anchor_frame=anc_frame,
            s_seg=s_seg, s_loc=s_loc, s_gt_loc=s_gt_loc,
            plane_c=c_p, plane_n=n_p, plane_th=th_p, plane_grp=grp_p,
            tree=cKDTree(c_p),
            sfm_c_raw=pts_c_raw,
        ))

    attach_anchor_raw_trees(seq, seg_items)
    return d, part, X_he, seg_items, seg_scale_diag


def rescale_items(seg_items: list[dict], scale_key: str) -> list[dict]:
    out = []
    for item in seg_items:
        s = item[scale_key]
        pts_c = item["sfm_c_raw"] * s
        rngs = np.linalg.norm(pts_c, axis=1)
        w_sfm = 1.0 / np.sqrt(1.0 + (rngs / 20.0) ** 2)
        d_new = dict(item)
        d_new["sfm_c"] = pts_c
        d_new["sfm_w"] = w_sfm
        out.append(d_new)
    return out


def main():
    out_dir = ROOT / "outputs" / "diag_03_05_scale_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for seq in ("03", "05"):
        print(f"\n==================== KITTI {seq} ====================", flush=True)
        # Check n_frames first via max_k_cap=30
        k_caps = [12] if seq == "03" else [12, 28]
        summary[seq] = {}
        for kcap in k_caps:
            d, part, X_he, seg_items, sdiag = build_with_kcap(seq, max_k_cap=kcap)
            ev_he = evaluate_camera_lidar(X_he, d.xgt)
            print(f"\n--- [{seq}] max_k_cap={kcap} -> selected K={part.count} | HE t={ev_he['translation_error_total_m']*100:.2f}cm r={ev_he['rotation_error_total_deg']:.3f}deg ---", flush=True)
            for row in sdiag:
                print(
                    f"  seg {row['seg']:2d} [{row['interval'][0]:4d},{row['interval'][1]:4d}] (len={row['length']:3d}, anc={row['anchor_frame']:4d}) | "
                    f"s_seg={row['s_seg']:6.2f} s_loc={row['s_loc']:6.2f} s_gt_loc={row['s_gt_loc']:6.2f} | "
                    f"err(seg)={row['err_seg_vs_gtloc_pct']:+6.2f}% err(loc)={row['err_loc_vs_gtloc_pct']:+6.2f}% | "
                    f"intra_drift={row['within_seg_gt_drift_pct']:+5.2f}%",
                    flush=True,
                )

            runs = {}
            for skey, slabel in [("s_seg", "SegmentScale(GT-free)"), ("s_loc", "LocalWinScale(GT-free)"), ("s_gt_loc", "OracleGTLocalScale")]:
                items_s = rescale_items(seg_items, skey)
                X_est, diag = solve_p2plane_filtered(X_he, items_s, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
                ev = evaluate_camera_lidar(X_est, d.xgt)
                xyz = (X_est[:3, 3] - d.xgt[:3, 3]) * 100.0
                runs[skey] = {
                    "t_cm": round(float(ev["translation_error_total_m"] * 100.0), 2),
                    "r_deg": round(float(ev["rotation_error_total_deg"]), 3),
                    "xyz_cm": [round(float(v), 2) for v in xyz],
                }
                print(
                    f"  -> M3+L0 [{slabel:22s}] t={ev['translation_error_total_m']*100:5.2f}cm "
                    f"xyz=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f}) | r={ev['rotation_error_total_deg']:.3f}deg",
                    flush=True,
                )
            summary[seq][f"kcap_{kcap}"] = {
                "K": int(part.count),
                "he_t_cm": round(float(ev_he["translation_error_total_m"] * 100.0), 2),
                "he_r_deg": round(float(ev_he["rotation_error_total_deg"]), 3),
                "seg_diag": sdiag,
                "runs": runs,
            }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
