#!/usr/bin/env python3
"""End-to-end 16ch SPADE-Calib Robustness Benchmark (S0-S3, KITTI 00-10).

Uses:
  - GLIM16 trajectories (~/PROJECT/glim/batch16_times/result_kitti{seq}_16/odom_lidar.txt)
  - Physical 16ch .bin scans (~/PROJECT/glim/kitti16_scans/sequences/{seq}/velodyne)
    for ALL LiDAR consumers: BALM2, M3 raw anchor ground/obstacle trees, and R3 DT 24 keyframes.
Zero modifications to existing 64ch solvers or baseline outputs.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_oracle_scale_surface import paired_stats, rescale_items_by_segment_scales, run_c3_and_dt, summarize_subset
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.scale_segmentation import estimate_pair_scales

G16_PATTERN = "~/PROJECT/glim/batch16_times/result_kitti{seq}_16/odom_lidar.txt"
SCANS16_ROOT = Path("~/PROJECT/glim/kitti16_scans/sequences").expanduser()


def attach_anchor_raw_trees_from_dir(lidar_dir: Path, seg_items: list[dict]) -> None:
    """Same GT-free M3 raw ground/obstacle KDTrees as eval_ground_clutter_filter.py,
    reading from the given 16ch velodyne directory."""
    for item in seg_items:
        anc_f = item["anchor_frame"]
        raw = np.fromfile(lidar_dir / f"{anc_f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        fwd = (raw[:, 0] >= 2.0) & (raw[:, 0] <= 40.0) & (np.abs(raw[:, 1]) <= 25.0)
        raw_fwd = raw[fwd]

        g_mask = (raw_fwd[:, 2] >= -2.6) & (raw_fwd[:, 2] <= -1.0)
        raw_g = raw_fwd[g_mask]
        item["raw_g_xyz"] = raw_g
        item["raw_g_tree2d"] = cKDTree(raw_g[:, :2]) if len(raw_g) >= 10 else None

        obs_mask = (raw_fwd[:, 2] >= -1.8) & (raw_fwd[:, 2] <= 1.0)
        raw_obs = raw_fwd[obs_mask]
        item["raw_obs_xyz"] = raw_obs
        item["raw_obs_tree2d"] = cKDTree(raw_obs[:, :2]) if len(raw_obs) >= 10 else None


def run_seq(seq: str, scales_gt_rob: np.ndarray, g16_pattern: str, scans16_root: Path) -> tuple[list[dict], dict]:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI,
        sfm=None,
        g16=None,
        g64=g16_pattern,
        only64=True,
        allow_clock_difference=True,
        lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)

    part_multi, _ = exact_within_dp_partition(
        p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    mask_multi = ev.valid & (part_multi.groups(p64) >= 0)
    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    X_he = fit_multi.T_camera_lidar
    scales_he = np.asarray(fit_multi.scales, dtype=np.float64)
    assert len(scales_gt_rob) == len(scales_he), f"Segment count mismatch on {seq}"

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g16_pattern.format(seq=seq)).expanduser().resolve())
    lidar_dir = scans16_root / seq / "velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K = load_kitti_K2(seq)

    multi_items = []
    n_planned = 0
    for k, (a, b) in enumerate(part_multi.intervals):
        s_k = float(scales_he[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            n_planned += 1
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(
                k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks
            )
            if it is not None:
                multi_items.append(it)

    attach_anchor_raw_trees_from_dir(lidar_dir, multi_items)
    attach_sfm_normals(multi_items)
    oracle_items = rescale_items_by_segment_scales(multi_items, scales_gt_rob)
    dt_frames, dt_stats = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)

    X_S0_c3, X_S0_dt, d_S0 = run_c3_and_dt(X_he, multi_items, dt_frames, K, do_gndpre=True)
    X_S1_c3, X_S1_dt, d_S1 = run_c3_and_dt(X_he, oracle_items, dt_frames, K, do_gndpre=True)
    X_S2_c3, X_S2_dt, d_S2 = run_c3_and_dt(d.xgt, multi_items, dt_frames, K, do_gndpre=False)
    X_S3_c3, X_S3_dt, d_S3 = run_c3_and_dt(d.xgt, oracle_items, dt_frames, K, do_gndpre=False)

    e_he = pack_eval(X_he, d.xgt)
    conds = {"S0": (X_S0_c3, X_S0_dt, d_S0), "S1": (X_S1_c3, X_S1_dt, d_S1),
             "S2": (X_S2_c3, X_S2_dt, d_S2), "S3": (X_S3_c3, X_S3_dt, d_S3)}
    rows = []
    packed_seq = {
        "seq": seq,
        "n_segments": len(scales_he),
        "n_windows_planned": n_planned,
        "n_windows_accepted": len(multi_items),
        "n_dt_keyframes": len(dt_frames),
        "dt_stats": dt_stats,
        "elapsed_s": round(time.time() - t0, 1),
        "HE_Multi": e_he,
    }
    for cname, (Xc3, Xdt, dg) in conds.items():
        ec3 = pack_eval(Xc3, d.xgt)
        edt = pack_eval(Xdt, d.xgt)
        packed_seq[cname] = {"C3": ec3, "DT": edt, "diag": dg}
        rows.append({
            "seq": seq, "cond": cname,
            "c3_t_cm": ec3["t_cm"], "c3_tx_cm": ec3["xyz_cm"][0], "c3_ty_cm": ec3["xyz_cm"][1], "c3_tz_cm": ec3["xyz_cm"][2],
            "c3_r_deg": ec3["r_deg"], "c3_deg": dg["c3_deg"], "c3_status": dg["c3_status"],
            "c3_n_total": dg["c3_n_total"], "c3_eig_tm_min": dg["c3_eig_tm"][0],
            "dt_t_cm": edt["t_cm"], "dt_tx_cm": edt["xyz_cm"][0], "dt_ty_cm": edt["xyz_cm"][1], "dt_tz_cm": edt["xyz_cm"][2],
            "dt_r_deg": edt["r_deg"], "dt_n": dg["dt_n"], "dt_med_px": dg["dt_med_px"], "dt_opt_ok": dg["dt_opt_ok"],
            "he_t_cm": e_he["t_cm"], "he_r_deg": e_he["r_deg"],
        })

    print(
        f"[16ch seq {seq}] win={len(multi_items)}/{n_planned} dtKF={len(dt_frames)} ({packed_seq['elapsed_s']}s) "
        f"HE={e_he['t_cm']:.2f}cm | C3: S0={packed_seq['S0']['C3']['t_cm']:.2f}(deg={d_S0['c3_deg']}) "
        f"S1={packed_seq['S1']['C3']['t_cm']:.2f} | DT: S0={packed_seq['S0']['DT']['t_cm']:.2f}/{packed_seq['S0']['DT']['r_deg']:.3f}d "
        f"S1={packed_seq['S1']['DT']['t_cm']:.2f}",
        flush=True,
    )
    return rows, packed_seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--g16-pattern", type=str, default=G16_PATTERN)
    parser.add_argument("--scans16-root", type=Path, default=SCANS16_ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "results/glim16_robustness_20261222")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    npz_data = np.load(out_dir / "exp1_pair_scales.npz")

    all_rows, results = [], {}
    for seq in args.seqs:
        rows, packed = run_seq(seq, npz_data[f"{seq}__scales_gt_robust"], args.g16_pattern, args.scans16_root)
        all_rows.extend(rows)
        results[seq] = packed
        with (out_dir / "exp2_16ch_summary.json").open("w") as f:
            json.dump({"git_commit": get_git_commit(), "results": results}, f, indent=2)

    csv_path = out_dir / "exp2_16ch_per_seq.csv"
    with csv_path.open("w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(all_rows)

    subsets = {
        "All_11": list(args.seqs),
        "NonHwy_10": [s for s in args.seqs if s != "01"],
        "Normal_9": [s for s in ("00", "02", "03", "05", "06", "07", "08", "09", "10") if s in results],
        "Urban_8": [s for s in ("00", "02", "05", "06", "07", "08", "09", "10") if s in results],
    }
    subset_summary = {}
    paired_summary = {}
    for sname, sseqs in subsets.items():
        if not sseqs:
            continue
        subset_summary[sname] = {
            "C3": summarize_subset(results, sseqs, "C3"),
            "DT": summarize_subset(results, sseqs, "DT"),
        }
        paired_summary[sname] = [
            paired_stats(results, sseqs, "S0", "S1", "C3"),
            paired_stats(results, sseqs, "S2", "S3", "C3"),
            paired_stats(results, sseqs, "S0", "S1", "DT"),
            paired_stats(results, sseqs, "S2", "S3", "DT"),
        ]

    (out_dir / "exp2_16ch_summary.json").write_text(json.dumps({
        "git_commit": get_git_commit(),
        "g16_pattern": args.g16_pattern,
        "scans16_root": str(args.scans16_root),
        "seqs": args.seqs,
        "subsets": subset_summary,
        "paired": paired_summary,
        "results": results,
    }, indent=2))

    print("\n=== 16ch GLIM16 + 16ch BALM2/M3/DT SUMMARY ===")
    for sname in ("All_11", "NonHwy_10", "Normal_9", "Urban_8"):
        if sname not in subset_summary:
            continue
        print(f"\n--- {sname} ---")
        for stage in ("C3", "DT"):
            print(f"  [{stage}]")
            for c in ("S0", "S1", "S2", "S3"):
                m = subset_summary[sname][stage][c]
                print(f"    {c}: mean={m['t_mean_cm']:6.2f} med={m['t_med_cm']:5.2f} rmse={m['t_rmse_cm']:6.2f}cm | r={m['r_mean_deg']:.3f}deg | <5cm={m['t_lt_5cm']}")


if __name__ == "__main__":
    main()
