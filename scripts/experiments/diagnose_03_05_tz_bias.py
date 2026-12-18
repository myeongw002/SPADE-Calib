#!/usr/bin/env python3
"""Surgical Diagnosis of:
  Part 1: KITTI 03 wall_X tz = -16..-19 cm bias (at X = X_gt):
          - Per-window wall_X residuals, n_wx, distance, thickness, vehicle speed
          - Split by plane thickness (sharp wall <=3cm vs thick/foliage 3-8cm)
          - Split by range (5-15m, 15-25m, 25-35m)
          - Split by vehicle speed at anchor frame (check v*dt time-offset signature!)
          - Compare BALM2 wall_X vs single-scan raw .bin wall_X
  Part 2: KITTI 05 MultiWin (tz=-9.23cm) vs SingleWin (tz=-2.32cm):
          - Per-window breakdown of all 20 MultiWin windows (in_single, err_seg_vs_gtloc_pct,
            med_r_wx, n_wx)
          - Test per-subwindow GT-free local scale s_sub_loc on KITTI 05 MultiWin.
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
from eval_ground_clutter_filter import attach_anchor_raw_trees, solve_p2plane_filtered
from eval_improvements_64ch import exact_within_dp_partition
from eval_subwindow_multi_seq import extract_window_item
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.io.colmap import load_registered_images
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def build_multiwin_with_diag(seq: str, subwin_stride: int = 150):
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=False, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    pgt = d.pairs["GT"]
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
    times = np.loadtxt(KITTI / f"data_odometry_calib/sequences/{seq}/times.txt")

    single_keys = set()
    multi_items = []
    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        L = b - a
        mid = (a + b) // 2
        single_keys.add((max(a, mid - 40), min(b, mid + 41)))

        n_win = max(1, int(round(L / float(subwin_stride))))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            sws, swe = max(sa, smid - 40), min(sb, smid + 41)
            it = extract_window_item(seq, k, sws, swe, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
            in_win = (p64.indices[:, 0] >= sws) & (p64.indices[:, 1] < swe)
            s_loc = float(np.median(ev_he.scale[in_win & ev_he.valid])) if np.sum(in_win & ev_he.valid) >= 5 else s_k
            s_gt_loc = float(np.median(ev_gt.scale[in_win & ev_gt.valid])) if np.sum(in_win & ev_gt.valid) >= 5 else s_k

            # Vehicle speed (m/s) at anchor frame
            af = it["anchor_frame"]
            f0 = max(0, af - 1)
            f1 = min(len(T_glim) - 1, af + 1)
            dt = max(float(times[f1] - times[f0]), 1e-3)
            speed_mps = float(np.linalg.norm(T_glim[f1, :3, 3] - T_glim[f0, :3, 3]) / dt)

            it["w_bounds"] = (sws, swe)
            it["in_single"] = (sws, swe) in single_keys
            it["s_loc"] = s_loc
            it["s_gt_loc"] = s_gt_loc
            it["speed_mps"] = speed_mps
            multi_items.append(it)

    attach_anchor_raw_trees(seq, multi_items)
    return d, part, X_he, multi_items


def diagnose_seq(seq: str):
    d, part, X_he, multi_items = build_multiwin_with_diag(seq)
    R_gt, t_gt = d.xgt[:3, :3], d.xgt[:3, 3]
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    print(f"\n==================== DIAGNOSE KITTI {seq} (n_win={len(multi_items)}, X=X_gt) ====================")
    all_wx_r, all_wx_d, all_wx_th, all_wx_spd, all_wx_nx = [], [], [], [], []
    all_wx_raw_r = []
    win_rows = []

    for wi, it in enumerate(multi_items):
        if it["tree"] is None or len(it["sfm_c"]) == 0:
            continue
        p_l = (it["sfm_c"] - t_gt) @ R_gt
        dists, nn = it["tree"].query(p_l, k=1)
        ok = dists <= 0.9
        idx = nn[ok]
        pl_ok = p_l[ok]
        c_ok = it["plane_c"][idx]
        n_ok = it["plane_n"][idx]
        th_ok = it["plane_th"][idx]
        grp_ok = it["plane_grp"][idx]
        r_all = np.einsum("ij,ij->i", pl_ok - c_ok, n_ok)
        ok2 = np.abs(r_all) <= 0.25

        # wall_X: grp==1, n_x < 0 means facing camera (+X_L forward); r = n.(p - c) ≈ c_x - p_x > 0 => pushes tz < 0
        wx_m = ok2 & (grp_ok == 1)
        wy_m = ok2 & (grp_ok == 2)
        g_m = ok2 & (grp_ok == 0)

        r_wx = r_all[wx_m]
        th_wx = th_ok[wx_m]
        d_wx = np.linalg.norm(pl_ok[wx_m], axis=1)
        nx_wx = n_ok[wx_m, 0]
        # Signed residual in +tz push direction: -Rn_z * r => approx sign(n_x)*r; since n_x < 0 for front walls,
        # positive r with n_x < 0 means SfM is CLOSER than LiDAR wall -> pushes tz NEGATIVE!
        signed_close = np.where(nx_wx < 0, r_wx, -r_wx)  # >0 means SfM is closer (smaller X_L) than LiDAR

        # Compare against single-scan raw .bin for wall_X points (only on 03)
        if seq == "03" and np.any(wx_m):
            raw = np.fromfile(lidar_dir / f"{it['anchor_frame']:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
            raw_t = cKDTree(raw)
            dr, ir = raw_t.query(pl_ok[wx_m], k=5, distance_upper_bound=0.9)
            vr = np.all(np.isfinite(dr), axis=1)
            if np.any(vr):
                # Mean raw neighbor projected onto wall normal
                raw_c = np.mean(raw[ir[vr]], axis=1)
                r_raw = np.einsum("ij,ij->i", pl_ok[wx_m][vr] - raw_c, n_ok[wx_m][vr])
                all_wx_raw_r.append(np.where(nx_wx[vr] < 0, r_raw, -r_raw))

        if len(r_wx) > 0:
            all_wx_r.append(signed_close)
            all_wx_d.append(d_wx)
            all_wx_th.append(th_wx)
            all_wx_spd.append(np.full(len(r_wx), it["speed_mps"]))
            all_wx_nx.append(nx_wx)

        err_seg_pct = (it["scale"] - it["s_gt_loc"]) / it["s_gt_loc"] * 100.0
        err_loc_pct = (it["s_loc"] - it["s_gt_loc"]) / it["s_gt_loc"] * 100.0
        row = dict(
            win=wi, seg=it["seg"], anc=it["anchor_frame"], in_single=it["in_single"],
            speed_mps=round(it["speed_mps"], 1),
            err_seg_pct=round(err_seg_pct, 2), err_loc_pct=round(err_loc_pct, 2),
            n_wx=int(len(r_wx)),
            med_wx_cm=round(float(np.median(signed_close) * 100.0), 2) if len(r_wx) else None,
            med_wy_cm=round(float(np.median(r_all[wy_m]) * 100.0), 2) if np.any(wy_m) else None,
            med_th_wx_cm=round(float(np.median(th_wx) * 100.0), 2) if len(r_wx) else None,
            med_d_wx_m=round(float(np.median(d_wx)), 1) if len(r_wx) else None,
        )
        win_rows.append(row)
        flag = "S" if it["in_single"] else "+"
        mwx = f"{row['med_wx_cm']:+6.2f}cm" if row["med_wx_cm"] is not None else "    None"
        print(
            f"  [{flag}] win {wi:2d} seg {it['seg']:2d} anc={it['anchor_frame']:4d} v={it['speed_mps']:4.1f}m/s | "
            f"s_err(seg)={err_seg_pct:+5.2f}% (loc)={err_loc_pct:+5.2f}% | "
            f"n_wx={len(r_wx):3d} med_close={mwx} (th={row['med_th_wx_cm']}cm, d={row['med_d_wx_m']}m)",
            flush=True,
        )

    wx_r = np.concatenate(all_wx_r)
    wx_d = np.concatenate(all_wx_d)
    wx_th = np.concatenate(all_wx_th)
    wx_spd = np.concatenate(all_wx_spd)

    print(f"\n  --- [{seq}] POOLED wall_X (n={len(wx_r)}): med(LiDAR_x - SfM_x) = {np.median(wx_r)*100:+.2f}cm (mean={np.mean(wx_r)*100:+.2f}cm) ---")
    for label, m in [
        ("Sharp wall (th<=2.5cm)", wx_th <= 0.025),
        ("Mid wall (2.5-4.5cm)", (wx_th > 0.025) & (wx_th <= 0.045)),
        ("Thick/foliage (4.5-8cm)", wx_th > 0.045),
    ]:
        if np.sum(m) >= 5:
            print(f"    {label:24s}: n={int(np.sum(m)):4d} | med={np.median(wx_r[m])*100:+6.2f}cm | mean={np.mean(wx_r[m])*100:+6.2f}cm")

    for lo, hi in [(2, 12), (12, 20), (20, 28), (28, 36)]:
        m = (wx_d >= lo) & (wx_d < hi)
        if np.sum(m) >= 5:
            print(f"    Range {lo:2d}-{hi:2d}m            : n={int(np.sum(m)):4d} | med={np.median(wx_r[m])*100:+6.2f}cm | mean={np.mean(wx_r[m])*100:+6.2f}cm")

    for lo, hi in [(0, 6), (6, 10), (10, 25)]:
        m = (wx_spd >= lo) & (wx_spd < hi)
        if np.sum(m) >= 5:
            print(f"    Speed {lo:2d}-{hi:2d}m/s          : n={int(np.sum(m)):4d} | med={np.median(wx_r[m])*100:+6.2f}cm | mean={np.mean(wx_r[m])*100:+6.2f}cm")

    if all_wx_raw_r:
        rr = np.concatenate(all_wx_raw_r)
        print(f"    Single-scan raw .bin wx : n={len(rr):4d} | med={np.median(rr)*100:+6.2f}cm | mean={np.mean(rr)*100:+6.2f}cm")

    # Test per-subwindow GT-free local scale s_loc on MultiWin!
    loc_items = []
    for it in multi_items:
        ratio = it["s_loc"] / it["scale"]
        it2 = dict(it)
        it2["sfm_c"] = it["sfm_c"] * ratio
        loc_items.append(it2)

    X_seg, _ = solve_p2plane_filtered(X_he, multi_items, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
    X_loc, _ = solve_p2plane_filtered(X_he, loc_items, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
    ev_seg = evaluate_camera_lidar(X_seg, d.xgt)
    ev_loc = evaluate_camera_lidar(X_loc, d.xgt)
    xyz_seg = (X_seg[:3, 3] - d.xgt[:3, 3]) * 100.0
    xyz_loc = (X_loc[:3, 3] - d.xgt[:3, 3]) * 100.0
    print(f"\n  [{seq}] MultiWin M3+L0 (s_seg): t={ev_seg['translation_error_total_m']*100:5.2f}cm xyz=({xyz_seg[0]:+5.2f},{xyz_seg[1]:+5.2f},{xyz_seg[2]:+5.2f}) r={ev_seg['rotation_error_total_deg']:.3f}deg")
    print(f"  [{seq}] MultiWin M3+L0 (s_loc): t={ev_loc['translation_error_total_m']*100:5.2f}cm xyz=({xyz_loc[0]:+5.2f},{xyz_loc[1]:+5.2f},{xyz_loc[2]:+5.2f}) r={ev_loc['rotation_error_total_deg']:.3f}deg")

    # Also test: what if we filter wall_X/wall_Y to sharp planes (th <= 0.035m)?
    sharp_items = []
    for it in multi_items:
        keep = (it["plane_grp"] == 0) | (it["plane_th"] <= 0.035)
        if np.sum(keep) < 10:
            continue
        it3 = dict(it)
        it3["plane_c"] = it["plane_c"][keep]
        it3["plane_n"] = it["plane_n"][keep]
        it3["plane_th"] = it["plane_th"][keep]
        it3["plane_grp"] = it["plane_grp"][keep]
        it3["tree"] = cKDTree(it3["plane_c"])
        sharp_items.append(it3)
    X_sh, _ = solve_p2plane_filtered(X_he, sharp_items, loss_mode="L0_unweighted", filter_mode="M3_M2_TightGroundGate")
    ev_sh = evaluate_camera_lidar(X_sh, d.xgt)
    xyz_sh = (X_sh[:3, 3] - d.xgt[:3, 3]) * 100.0
    print(f"  [{seq}] MultiWin M3+L0 (sharp walls th<=3.5cm): t={ev_sh['translation_error_total_m']*100:5.2f}cm xyz=({xyz_sh[0]:+5.2f},{xyz_sh[1]:+5.2f},{xyz_sh[2]:+5.2f}) r={ev_sh['rotation_error_total_deg']:.3f}deg")

    return {"win_rows": win_rows}


def main():
    out_dir = ROOT / "outputs" / "diag_03_05_tz_20261218"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for seq in ("03", "05"):
        res[seq] = diagnose_seq(seq)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
