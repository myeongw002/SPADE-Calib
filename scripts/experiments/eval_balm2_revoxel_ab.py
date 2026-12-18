#!/usr/bin/env python3
"""Controlled A/B Test: BALM2 Final Pose T(2) Full Re-voxelization (--final-revoxel).

Compares across KITTI 07, 09, 10, 03, 05 (M3_TightGround + L0_unweighted, HE_start, GT-free):
  Revoxel=OFF: T(1) adaptive octree voxel membership + T(2) plane statistics recomputation (baseline).
  Revoxel=ON:  Full re-voxelization + adaptive octree subdivision with final optimized poses T(2).
Evaluates both plane quality (count, median thickness) and 6-DoF calibration error (SingleWin & MultiWin).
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
    seg_k: int,
    w_start: int,
    w_stop: int,
    s_k: float,
    d,
    T_glim: np.ndarray,
    lidar_dir: Path,
    frame_to_img: dict,
    tracks: list,
    *,
    final_revoxel: bool,
    scan_stride: int = 2,
    max_cam_dist: float = 35.0,
) -> dict:
    frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
    if len(frame_ids) < 10:
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop)]
    anc_local = len(frame_ids) // 2
    anc_frame = frame_ids[anc_local]
    scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

    res_b = run_balm2(
        scan_paths, T_glim[frame_ids],
        BALM2Settings(voxel_size=2.0, outer_iters=2, final_revoxel=final_revoxel),
    )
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
    for i in range(len(c_p)):
        if grp_p[i] == 0:
            if n_p[i, 2] < 0:
                n_p[i] = -n_p[i]
        else:
            if np.dot(n_p[i], c_p[i]) > 0:
                n_p[i] = -n_p[i]

    _, R_cw_anc, t_cw_anc = frame_to_img[anc_frame]
    win_img_ids = {frame_to_img[f][0] for f in range(frame_ids[0], frame_ids[-1] + 1) if f in frame_to_img}
    pts_c, pts_w_sfm = [], []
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
        seg=seg_k, anchor_frame=anc_frame, scale=s_k, n_scans=len(frame_ids),
        plane_c=c_p, plane_n=n_p, plane_th=th_p, plane_grp=grp_p,
        tree=cKDTree(c_p) if len(c_p) > 0 else None,
        sfm_c=pts_c, sfm_w=pts_w_sfm,
        elapsed_s=float(res_b.meta["elapsed_s"]),
    )


def run_seq(seq: str, subwin_stride: int = 150):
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

    print(f"\n=== KITTI {seq} (K={part.count}) ===", flush=True)
    seq_out = {"K": int(part.count), "modes": {}}

    for revox in (False, True):
        tag = "Revoxel_ON" if revox else "Revoxel_OFF"
        win_cache: dict[tuple[int, int], dict] = {}
        single_items, multi_items = [], []
        for k, (a, b) in enumerate(part.intervals):
            s_k = float(scales[k])
            L = b - a
            mid = (a + b) // 2
            ws, we = max(a, mid - 40), min(b, mid + 41)
            if (ws, we) not in win_cache:
                win_cache[(ws, we)] = extract_window_item(
                    k, ws, we, s_k, d, T_glim, lidar_dir, frame_to_img, tracks, final_revoxel=revox
                )
            single_items.append(win_cache[(ws, we)])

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
                        win_cache[(sws, swe)] = extract_window_item(
                            k, sws, swe, s_k, d, T_glim, lidar_dir, frame_to_img, tracks, final_revoxel=revox
                        )
                    multi_items.append(win_cache[(sws, swe)])

        attach_anchor_raw_trees(seq, list(win_cache.values()))
        single_items = [it for it in single_items if it["tree"] is not None and len(it["sfm_c"]) > 0]
        multi_items = [it for it in multi_items if it["tree"] is not None and len(it["sfm_c"]) > 0]

        all_th = np.concatenate([it["plane_th"] for it in multi_items])
        n_planes_tot = int(len(all_th))
        med_th_cm = float(np.median(all_th) * 100.0)
        tot_balm_s = sum(it["elapsed_s"] for it in win_cache.values())

        seq_out["modes"][tag] = {
            "n_planes_multi": n_planes_tot,
            "med_thickness_cm": round(med_th_cm, 3),
            "balm2_total_s": round(tot_balm_s, 1),
        }

        for wname, items in [("SingleWin", single_items), ("MultiWin", multi_items)]:
            X_est, diag = solve_p2plane_filtered(X_he, items, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
            ev_opt = evaluate_camera_lidar(X_est, d.xgt)
            xyz = (X_est[:3, 3] - d.xgt[:3, 3]) * 100.0
            seq_out["modes"][tag][wname] = {
                "t_cm": round(float(ev_opt["translation_error_total_m"] * 100.0), 2),
                "r_deg": round(float(ev_opt["rotation_error_total_deg"]), 3),
                "xyz_cm": [round(float(v), 2) for v in xyz],
                "n_groups": diag["n_groups"],
            }
            print(
                f"  {tag:11s} | {wname:9s} | t={ev_opt['translation_error_total_m']*100:5.2f}cm "
                f"xyz=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f}) | r={ev_opt['rotation_error_total_deg']:.3f}deg | "
                f"planes={n_planes_tot} th_med={med_th_cm:.3f}cm ({tot_balm_s:.1f}s)",
                flush=True,
            )

    return seq_out


def main():
    out_dir = ROOT / "outputs" / "eval_balm2_revoxel_ab_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = ["07", "09", "10", "03", "05"]
    summary = {"seqs": seqs, "results": {}}
    for seq in seqs:
        summary["results"][seq] = run_seq(seq)

    print("\n==================== 5-SEQ MEAN SUMMARY (07, 09, 10, 03, 05) ====================")
    for wname in ("SingleWin", "MultiWin"):
        for tag in ("Revoxel_OFF", "Revoxel_ON"):
            ts = [summary["results"][s]["modes"][tag][wname]["t_cm"] for s in seqs]
            rs = [summary["results"][s]["modes"][tag][wname]["r_deg"] for s in seqs]
            ths = [summary["results"][s]["modes"][tag]["med_thickness_cm"] for s in seqs]
            dev_t = np.mean(ts[:3])
            print(
                f"  {wname:9s} | {tag:11s} | ALL5 t={np.mean(ts):5.2f}cm (DEV3={dev_t:4.2f}cm) {ts} | "
                f"r={np.mean(rs):.3f}deg | th_med={np.mean(ths):.3f}cm"
            )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
