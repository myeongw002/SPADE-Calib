#!/usr/bin/env python3
"""Controlled A/B Comparison: Single-Window vs Multi-Subwindow BALM2 Sampling across 6 KITTI Sequences.

Sequences: Dev (07, 09, 10) + Val (03, 04, 05). Hold-out (01, 02, 06, 08) remain untouched.
Frontend:  2_t0_effDP_BASE with length-proportional max_k_cap = max(12, n_frames // 100).
Refiner:   BALM2 (voxel=2.0, outer_iters=2) + M3_M2_TightGroundGate (GT-free) across L0, L1, L2.

A/B Variable (ONLY difference):
  SingleWin: 1 anchor window (mid +- 40 frames) per DP segment.
  MultiWin:  n_win = max(1, round(L / 150)) evenly spaced non-overlapping windows (sub_mid +- 40)
             within each DP segment of length L.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
import time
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


def extract_window_item(
    seq: str,
    seg_k: int,
    w_start: int,
    w_stop: int,
    s_k: float,
    d,
    T_glim: np.ndarray,
    lidar_dir: Path,
    frame_to_img: dict,
    tracks: list,
    scan_stride: int = 2,
    max_cam_dist: float = 35.0,
) -> dict:
    frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
    if len(frame_ids) < 10:
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop)]
    anc_local = len(frame_ids) // 2
    anc_frame = frame_ids[anc_local]
    scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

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
    is_wall = lbl_p == "wall"
    is_wx = is_wall & (np.abs(n_p[:, 0]) >= np.abs(n_p[:, 1]))
    is_wy = is_wall & ~is_wx
    grp_p[is_wx] = 1
    grp_p[is_wy] = 2
    # Consistent normal orientation
    for i in range(len(c_p)):
        if grp_p[i] == 0:
            if n_p[i, 2] < 0:
                n_p[i] = -n_p[i]
        else:
            if np.dot(n_p[i], c_p[i]) > 0:
                n_p[i] = -n_p[i]

    _, R_cw_anc, t_cw_anc = frame_to_img[anc_frame]
    win_img_ids = {frame_to_img[f][0] for f in range(frame_ids[0], frame_ids[-1] + 1) if f in frame_to_img}
    pts_c = []
    pts_w_sfm = []
    for tr in tracks:
        if len(tr.image_ids) < 4 or tr.error_px > 1.5:
            continue
        if sum(1 for iid in tr.image_ids if iid in win_img_ids) < 3:
            continue
        pc = s_k * (R_cw_anc @ tr.xyz + t_cw_anc)
        rng = float(np.linalg.norm(pc))
        if 2.0 <= rng <= max_cam_dist:
            pts_c.append(pc)
            pts_w_sfm.append(1.0 / np.sqrt(1.0 + (rng / 20.0) ** 2))
    pts_c = np.asarray(pts_c, dtype=np.float64) if pts_c else np.zeros((0, 3), dtype=np.float64)
    pts_w_sfm = np.asarray(pts_w_sfm, dtype=np.float64) if pts_w_sfm else np.zeros((0,), dtype=np.float64)

    return dict(
        seg=seg_k,
        anchor_frame=anc_frame,
        scale=s_k,
        n_scans=len(frame_ids),
        plane_c=c_p,
        plane_n=n_p,
        plane_th=th_p,
        plane_grp=grp_p,
        tree=cKDTree(c_p) if len(c_p) > 0 else None,
        sfm_c=pts_c,
        sfm_w=pts_w_sfm,
    )


def run_seq(seq: str, subwin_stride: int = 150):
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=False, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    part, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    mask = ev.valid & (part.groups(p64) >= 0)
    fit_he, _, _, _, _ = w.model(p64, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit_he.T_camera_lidar
    scales = fit_he.scales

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

    # Cache extracted windows by (w_start, w_stop) so n_win==1 windows are computed only once!
    win_cache: dict[tuple[int, int], dict] = {}
    single_items = []
    multi_items = []

    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        L = b - a
        # SingleWin: center of [a, b)
        mid = (a + b) // 2
        ws, we = max(a, mid - 40), min(b, mid + 41)
        if (ws, we) not in win_cache:
            win_cache[(ws, we)] = extract_window_item(seq, k, ws, we, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
        single_items.append(win_cache[(ws, we)])

        # MultiWin: n_win = max(1, round(L / subwin_stride))
        n_win = max(1, int(round(L / float(subwin_stride))))
        if n_win == 1:
            multi_items.append(win_cache[(ws, we)])
        else:
            edges = np.linspace(a, b, n_win + 1).round().astype(int)
            for j in range(n_win):
                sa, sb = int(edges[j]), int(edges[j + 1])
                smid = (sa + sb) // 2
                sws, swe = max(sa, smid - 40), min(sb, smid + 41)
                if (sws, swe) not in win_cache:
                    win_cache[(sws, swe)] = extract_window_item(seq, k, sws, swe, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
                multi_items.append(win_cache[(sws, swe)])

    # Filter out any empty windows and attach raw anchor trees
    single_items = [it for it in single_items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    multi_items = [it for it in multi_items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    attach_anchor_raw_trees(seq, list(win_cache.values()))

    ev_he = evaluate_camera_lidar(X_he, d.xgt)
    print(
        f"\n=== KITTI {seq} (n={n_frames}, max_k_cap={max_k_cap} -> K={part.count} | "
        f"SingleWin={len(single_items)} vs MultiWin={len(multi_items)} | "
        f"HE={ev_he['translation_error_total_m']*100:.2f}cm/{ev_he['rotation_error_total_deg']:.3f}deg | {time.time()-t0:.1f}s) ===",
        flush=True,
    )

    res = {
        "n_frames": n_frames,
        "K": int(part.count),
        "n_win_single": len(single_items),
        "n_win_multi": len(multi_items),
        "he_t_cm": round(float(ev_he["translation_error_total_m"] * 100.0), 2),
        "he_r_deg": round(float(ev_he["rotation_error_total_deg"]), 3),
        "runs": {},
    }

    for mode_name, items in [("SingleWin", single_items), ("MultiWin", multi_items)]:
        res["runs"][mode_name] = {}
        for lm in ("L0_unweighted", "L1_equal_1_over_N", "L2_saturated"):
            X_est, diag = solve_p2plane_filtered(X_he, items, loss_mode=lm, filter_mode="M3_M2_TightGroundGate")
            ev_opt = evaluate_camera_lidar(X_est, d.xgt)
            xyz = (X_est[:3, 3] - d.xgt[:3, 3]) * 100.0

            X_gt_s, _ = solve_p2plane_filtered(d.xgt, items, loss_mode=lm, filter_mode="M3_M2_TightGroundGate")
            d_sol = float(np.linalg.norm(X_est[:3, 3] - X_gt_s[:3, 3]) * 100.0)

            res["runs"][mode_name][lm] = {
                "t_cm": round(float(ev_opt["translation_error_total_m"] * 100.0), 2),
                "r_deg": round(float(ev_opt["rotation_error_total_deg"]), 3),
                "xyz_cm": [round(float(v), 2) for v in xyz],
                "d_sol_cm": round(d_sol, 3),
                "n_groups": diag["n_groups"],
            }
            print(
                f"  {mode_name:10s} | {lm:18s} | t={ev_opt['translation_error_total_m']*100:5.2f}cm "
                f"xyz=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f}) | r={ev_opt['rotation_error_total_deg']:.3f}deg | "
                f"d_sol={d_sol:.3f}cm | n(G/WX/WY)={diag['n_groups']}",
                flush=True,
            )
    return res


def main():
    out_dir = ROOT / "outputs" / "eval_subwindow_6seq_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = ["07", "09", "10", "03", "04", "05"]
    summary = {"seqs": seqs, "subwin_stride": 150, "results": {}}
    for seq in seqs:
        summary["results"][seq] = run_seq(seq, subwin_stride=150)

    print("\n==================== SUMMARY COMPARISON (M3_TightGround) ====================")
    for group_name, g_seqs in [("DEV (07,09,10)", ["07", "09", "10"]), ("VAL (03,04,05)", ["03", "04", "05"]), ("ALL 6 SEQS", seqs)]:
        print(f"\n--- {group_name} ---")
        for mode_name in ("SingleWin", "MultiWin"):
            for lm in ("L0_unweighted", "L2_saturated"):
                ts = [summary["results"][s]["runs"][mode_name][lm]["t_cm"] for s in g_seqs]
                rs = [summary["results"][s]["runs"][mode_name][lm]["r_deg"] for s in g_seqs]
                print(f"  {mode_name:10s} | {lm:14s} | MEAN t={np.mean(ts):5.2f}cm {ts} | MEAN r={np.mean(rs):.3f}deg")

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
