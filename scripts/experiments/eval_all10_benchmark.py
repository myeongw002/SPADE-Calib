#!/usr/bin/env python3
"""Frozen Full-Benchmark Evaluation across ALL 10 Available KITTI Sequences (01-10).

Splits reported explicitly:
  - DEV (07, 09, 10)
  - VAL (03, 04, 05)
  - STRICT HOLD-OUT (01, 02, 06, 08)  [never inspected prior to this run]
  - ALL 10 (01-10) and ALL 9 Urban/Suburban (excl. 01 highway if degenerate)

Frozen Pipeline (100% GT-free, zero per-sequence tuning):
  - Frontend: 2_t0_effDP_BASE with max_k_cap = max(12, n_frames // 100)
  - LiDAR:    BALM2 (voxel=2.0, outer_iters=2, final_revoxel=False)
  - Variants:
      HE_Init
      M0_SingleWin  (L0)  [no ground clutter filter]
      M3_SingleWin  (L0, L2) [GT-free one-sided ground clutter filter]
      M3_MultiWin   (L0, L2) [~150f sub-windows + M3]
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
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


def run_seq(seq: str, subwin_stride: int = 150, g64_pattern: str = G64_PATTERN) -> dict:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=g64_pattern,
        only64=True, allow_clock_difference=True, lag=10,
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

    glim_path = Path(g64_pattern.format(seq=seq)).expanduser().resolve()
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    win_cache: dict[tuple[int, int], dict] = {}
    single_items, multi_items = [], []

    for k, (a, b) in enumerate(part.intervals):
        s_k = float(scales[k])
        L = b - a
        mid = (a + b) // 2
        ws, we = max(a, mid - 40), min(b, mid + 41)
        if (ws, we) not in win_cache:
            try:
                win_cache[(ws, we)] = extract_window_item(seq, k, ws, we, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
            except Exception as exc:
                print(f"  [WARN] seq {seq} win ({ws},{we}) failed: {exc}", flush=True)
                win_cache[(ws, we)] = None
        if win_cache[(ws, we)] is not None:
            single_items.append(win_cache[(ws, we)])

        n_win = max(1, int(round(L / float(subwin_stride))))
        if n_win == 1:
            if win_cache[(ws, we)] is not None:
                multi_items.append(win_cache[(ws, we)])
        else:
            edges = np.linspace(a, b, n_win + 1).round().astype(int)
            for j in range(n_win):
                sa, sb = int(edges[j]), int(edges[j + 1])
                smid = (sa + sb) // 2
                sws, swe = max(sa, smid - 40), min(sb, smid + 41)
                if (sws, swe) not in win_cache:
                    try:
                        win_cache[(sws, swe)] = extract_window_item(seq, k, sws, swe, s_k, d, T_glim, lidar_dir, frame_to_img, tracks)
                    except Exception as exc:
                        print(f"  [WARN] seq {seq} win ({sws},{swe}) failed: {exc}", flush=True)
                        win_cache[(sws, swe)] = None
                if win_cache[(sws, swe)] is not None:
                    multi_items.append(win_cache[(sws, swe)])

    valid_cached = [v for v in win_cache.values() if v is not None]
    attach_anchor_raw_trees(seq, valid_cached)
    single_items = [it for it in single_items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    multi_items = [it for it in multi_items if it["tree"] is not None and len(it["sfm_c"]) > 0]

    ev_he = evaluate_camera_lidar(X_he, d.xgt)
    xyz_he = (X_he[:3, 3] - d.xgt[:3, 3]) * 100.0
    print(
        f"\n=== KITTI {seq} (n={n_frames}, K={part.count}, win={len(single_items)}/{len(multi_items)}, {time.time()-t0:.1f}s) ===",
        flush=True,
    )
    print(
        f"  HE_Init               | t={ev_he['translation_error_total_m']*100:6.2f}cm "
        f"xyz=({xyz_he[0]:+6.2f},{xyz_he[1]:+6.2f},{xyz_he[2]:+6.2f}) | r={ev_he['rotation_error_total_deg']:.3f}deg",
        flush=True,
    )

    out = {
        "n_frames": n_frames,
        "K": int(part.count),
        "n_win_single": len(single_items),
        "n_win_multi": len(multi_items),
        "elapsed_s": round(time.time() - t0, 1),
        "HE_Init": {
            "t_cm": round(float(ev_he["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_he["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz_he],
        },
        "runs": {},
    }

    configs = [
        ("M0_SingleWin_L0", single_items, "L0_unweighted", "M0_Baseline"),
        ("M3_SingleWin_L0", single_items, "L0_unweighted", "M3_M2_TightGroundGate"),
        ("M3_SingleWin_L2", single_items, "L2_saturated", "M3_M2_TightGroundGate"),
        ("M3_MultiWin_L0", multi_items, "L0_unweighted", "M3_M2_TightGroundGate"),
        ("M3_MultiWin_L2", multi_items, "L2_saturated", "M3_M2_TightGroundGate"),
    ]
    for cname, items, lm, fm in configs:
        X_est, diag = solve_p2plane_filtered(X_he, items, loss_mode=lm, filter_mode=fm)
        ev_opt = evaluate_camera_lidar(X_est, d.xgt)
        xyz = (X_est[:3, 3] - d.xgt[:3, 3]) * 100.0
        X_gt_s, _ = solve_p2plane_filtered(d.xgt, items, loss_mode=lm, filter_mode=fm)
        d_sol = float(np.linalg.norm(X_est[:3, 3] - X_gt_s[:3, 3]) * 100.0)

        out["runs"][cname] = {
            "t_cm": round(float(ev_opt["translation_error_total_m"] * 100.0), 2),
            "r_deg": round(float(ev_opt["rotation_error_total_deg"]), 3),
            "xyz_cm": [round(float(v), 2) for v in xyz],
            "d_sol_cm": round(d_sol, 3),
            "n_groups": diag["n_groups"],
        }
        print(
            f"  {cname:21s} | t={ev_opt['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz[0]:+6.2f},{xyz[1]:+6.2f},{xyz[2]:+6.2f}) | r={ev_opt['rotation_error_total_deg']:.3f}deg | "
            f"d_sol={d_sol:5.2f}cm | n(G/WX/WY)={diag['n_groups']}",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--g64", type=str, default=G64_PATTERN)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_all10_benchmark_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"seqs": args.seqs, "g64": args.g64, "results": {}}
    for seq in args.seqs:
        summary["results"][seq] = run_seq(seq, g64_pattern=args.g64)
        # Incremental save after each sequence
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    splits = [
        ("DEV (07,09,10)", ["07", "09", "10"]),
        ("VAL (03,04,05)", ["03", "04", "05"]),
        ("HOLD-OUT (01,02,06,08)", ["01", "02", "06", "08"]),
        ("HOLD-OUT Urban (02,06,08)", ["02", "06", "08"]),
        ("ALL 10 (01-10)", args.seqs),
        ("ALL 9 (excl. 01 hwy)", [s for s in args.seqs if s != "01"]),
    ]
    print("\n==================== FULL BENCHMARK SUMMARY ====================")
    for sname, sseqs in splits:
        avail = [s for s in sseqs if s in summary["results"]]
        if not avail:
            continue
        print(f"\n--- {sname} ({len(avail)} seqs) ---")
        he_t = [summary["results"][s]["HE_Init"]["t_cm"] for s in avail]
        he_r = [summary["results"][s]["HE_Init"]["r_deg"] for s in avail]
        print(f"  {'HE_Init':21s} | mean t={np.mean(he_t):6.2f}cm med={np.median(he_t):5.2f}cm | mean r={np.mean(he_r):.3f}deg")
        for cname in ("M0_SingleWin_L0", "M3_SingleWin_L0", "M3_SingleWin_L2", "M3_MultiWin_L0", "M3_MultiWin_L2"):
            ts = [summary["results"][s]["runs"][cname]["t_cm"] for s in avail]
            rs = [summary["results"][s]["runs"][cname]["r_deg"] for s in avail]
            tys = [summary["results"][s]["runs"][cname]["xyz_cm"][1] for s in avail]
            print(
                f"  {cname:21s} | mean t={np.mean(ts):6.2f}cm med={np.median(ts):5.2f}cm | "
                f"mean_ty={np.mean(tys):+5.2f}cm | mean r={np.mean(rs):.3f}deg | per={ts}"
            )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
