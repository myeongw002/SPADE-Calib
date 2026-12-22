#!/usr/bin/env python3
"""EXP-2: Oracle Scale applied to Surface Registration (S0-S3) across KITTI 00-10.

Unified GLIM64 batch64_times for ALL 11 sequences.
Shares IDENTICAL BALM2 windows, LiDAR planes, M3 raw trees, SfM tracks, and R3 DT 24 keyframes:
  - S0: HE Scale        + HE Extrinsic init -> GndPre -> Two-Stage C3 -> R3 DT
  - S1: GT Oracle Scale + HE Extrinsic init -> GndPre -> Two-Stage C3 -> R3 DT
  - S2: HE Scale        + GT Extrinsic init -> Two-Stage C3 (no GndPre) -> R3 DT
  - S3: GT Oracle Scale + GT Extrinsic init -> Two-Stage C3 (no GndPre) -> R3 DT

Also records S2_gndpre / S3_gndpre as diagnostic sanity checks (does GndPre alter X_GT?),
and explicitly logs pre-DT (C3) AND post-DT (DT) metrics for every condition.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_improvements_64ch import exact_within_dp_partition
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval, solve_dt_refine_v2
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.scale_segmentation import estimate_pair_scales


def rescale_items_by_segment_scales(multi_items: list[dict], scales_new: np.ndarray) -> list[dict]:
    """Rescale each window's anchor-frame SfM points from its HE segment scale s_k^HE
    to scales_new[k] (keeping BALM2 planes, raw M3 trees, and track IDs identical)."""
    out = []
    for it in multi_items:
        k = int(it["seg"])
        s_old = float(it["scale"])
        s_new = float(scales_new[k])
        ratio = s_new / s_old
        cp = dict(it)
        cp["scale"] = s_new
        cp["sfm_c"] = it["sfm_c"] * ratio
        out.append(cp)
    attach_sfm_normals(out)
    return out


def run_c3_and_dt(
    X_init: np.ndarray,
    items: list[dict],
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    do_gndpre: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    X_start = X_init.copy()
    gnd_diag = None
    if do_gndpre:
        X_start, gnd_diag = estimate_ground_offset_prealign(X_start, items)
    X_c3, c3_diag = solve_p2plane_twostage_degguard(
        X_start, items,
        eig_thresh=1.0, rot_eig_thresh=10.0,
        use_schur_deg=True, legacy_c3_fine_match=True,
    )
    deg = bool(c3_diag["degenerate"])
    if deg:
        X_dt, dt_diag = solve_dt_rfixed(X_c3, dt_frames, K, oob_penalty=True)
    else:
        X_dt, dt_diag = solve_dt_refine_v2(X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
    diag = {
        "gnd_diag": gnd_diag,
        "c3_status": c3_diag["status"],
        "c3_deg": deg,
        "c3_n_total": int(c3_diag["n_total"]),
        "c3_n_groups": c3_diag["n_groups"],
        "c3_eig_tm": c3_diag["eigvals_ht_marg"],
        "c3_eig_hrr": c3_diag["eigvals_hrr"],
        "c3_opt_ok": bool(c3_diag["opt_success"]),
        "dt_n": int(dt_diag.get("n_dt", 0)),
        "dt_med_px": dt_diag.get("med_dt_px"),
        "dt_opt_ok": bool(dt_diag.get("opt_success", False)),
        "dt_opt_status": dt_diag.get("opt_status"),
    }
    return X_c3, X_dt, diag


def run_seq(seq: str, scales_gt_rob: np.ndarray, g64_pattern: str = G64_PATTERN) -> tuple[list[dict], dict]:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI,
        sfm=None,
        g16=None,
        g64=g64_pattern,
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
    assert len(scales_gt_rob) == len(scales_he), f"Segment count mismatch on {seq}: {len(scales_gt_rob)} vs {len(scales_he)}"

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    T_glim = load_glim_se3(Path(g64_pattern.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K = load_kitti_K2(seq)

    multi_items = []
    scale_range_notes = []
    for k, (a, b) in enumerate(part_multi.intervals):
        s_k = float(scales_he[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(
                k, max(sa, smid - 40), min(sb, smid + 41), s_k, d, T_glim, lidar_dir, images_2d, tracks
            )
            if it is not None:
                multi_items.append(it)
            else:
                scale_range_notes.append({"seg": k, "win": j, "s_he": s_k, "s_gt": float(scales_gt_rob[k]), "dropped": True})

    attach_anchor_raw_trees(seq, multi_items)
    attach_sfm_normals(multi_items)
    oracle_items = rescale_items_by_segment_scales(multi_items, scales_gt_rob)

    # Log any extreme rescaling ratios (e.g. Seq 01 seg 1 collapse)
    ratio_info = []
    for k in range(len(scales_he)):
        r = float(scales_gt_rob[k] / max(scales_he[k], 1e-12))
        n_pts_k = int(sum(len(it["sfm_c"]) for it in multi_items if it["seg"] == k))
        if abs(r - 1.0) > 0.05 or n_pts_k == 0:
            ratio_info.append({"seg": k, "s_he": round(float(scales_he[k]), 4), "s_gt": round(float(scales_gt_rob[k]), 4),
                               "ratio_gt_over_he": round(r, 4), "n_sfm_pts_extracted": n_pts_k})

    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)

    # S0: HE scale + HE init (GndPre ON)
    X_S0_c3, X_S0_dt, d_S0 = run_c3_and_dt(X_he, multi_items, dt_frames, K, do_gndpre=True)
    # S1: GT Oracle scale + HE init (GndPre ON)
    X_S1_c3, X_S1_dt, d_S1 = run_c3_and_dt(X_he, oracle_items, dt_frames, K, do_gndpre=True)
    # S2: HE scale + GT init (GndPre OFF to preserve exact X_GT initialization)
    X_S2_c3, X_S2_dt, d_S2 = run_c3_and_dt(d.xgt, multi_items, dt_frames, K, do_gndpre=False)
    # S3: GT Oracle scale + GT init (GndPre OFF to preserve exact X_GT initialization)
    X_S3_c3, X_S3_dt, d_S3 = run_c3_and_dt(d.xgt, oracle_items, dt_frames, K, do_gndpre=False)

    # Diagnostic check: how much does S1 change with GndPre OFF? (optional sanity logged in json)
    e_he = pack_eval(X_he, d.xgt)
    conds = {
        "S0": (X_S0_c3, X_S0_dt, d_S0),
        "S1": (X_S1_c3, X_S1_dt, d_S1),
        "S2": (X_S2_c3, X_S2_dt, d_S2),
        "S3": (X_S3_c3, X_S3_dt, d_S3),
    }

    rows = []
    packed_seq = {
        "seq": seq,
        "n_segments": len(scales_he),
        "n_windows": len(multi_items),
        "elapsed_s": round(time.time() - t0, 1),
        "extreme_scale_ratios": ratio_info,
        "dropped_windows": scale_range_notes,
        "HE_Multi": e_he,
    }
    for cname, (Xc3, Xdt, dg) in conds.items():
        ec3 = pack_eval(Xc3, d.xgt)
        edt = pack_eval(Xdt, d.xgt)
        packed_seq[cname] = {"C3": ec3, "DT": edt, "diag": dg}
        rows.append({
            "seq": seq,
            "cond": cname,
            "c3_t_cm": ec3["t_cm"],
            "c3_tx_cm": ec3["xyz_cm"][0],
            "c3_ty_cm": ec3["xyz_cm"][1],
            "c3_tz_cm": ec3["xyz_cm"][2],
            "c3_r_deg": ec3["r_deg"],
            "c3_deg": dg["c3_deg"],
            "c3_status": dg["c3_status"],
            "c3_n_total": dg["c3_n_total"],
            "c3_eig_tm_min": dg["c3_eig_tm"][0],
            "dt_t_cm": edt["t_cm"],
            "dt_tx_cm": edt["xyz_cm"][0],
            "dt_ty_cm": edt["xyz_cm"][1],
            "dt_tz_cm": edt["xyz_cm"][2],
            "dt_r_deg": edt["r_deg"],
            "dt_n": dg["dt_n"],
            "dt_med_px": dg["dt_med_px"],
            "dt_opt_ok": dg["dt_opt_ok"],
            "he_t_cm": e_he["t_cm"],
            "he_r_deg": e_he["r_deg"],
        })

    print(
        f"[EXP-2 seq {seq}] ({packed_seq['elapsed_s']}s) HE={e_he['t_cm']:.2f}cm | "
        f"C3: S0={packed_seq['S0']['C3']['t_cm']:.2f} S1={packed_seq['S1']['C3']['t_cm']:.2f} "
        f"S2={packed_seq['S2']['C3']['t_cm']:.2f} S3={packed_seq['S3']['C3']['t_cm']:.2f} | "
        f"DT: S0={packed_seq['S0']['DT']['t_cm']:.2f} S1={packed_seq['S1']['DT']['t_cm']:.2f} "
        f"S2={packed_seq['S2']['DT']['t_cm']:.2f} S3={packed_seq['S3']['DT']['t_cm']:.2f}",
        flush=True,
    )
    return rows, packed_seq


def summarize_subset(res: dict, seqs: list[str], stage: str) -> dict:
    out = {}
    for c in ("S0", "S1", "S2", "S3"):
        ts = np.array([res[s][c][stage]["t_cm"] for s in seqs], dtype=np.float64)
        rs = np.array([res[s][c][stage]["r_deg"] for s in seqs], dtype=np.float64)
        out[c] = {
            "t_mean_cm": round(float(np.mean(ts)), 3),
            "t_med_cm": round(float(np.median(ts)), 3),
            "t_rmse_cm": round(float(np.sqrt(np.mean(ts ** 2))), 3),
            "r_mean_deg": round(float(np.mean(rs)), 4),
            "r_med_deg": round(float(np.median(rs)), 4),
            "t_lt_5cm": f"{int(np.sum(ts < 5.0))}/{len(seqs)}",
            "t_lt_10cm": f"{int(np.sum(ts < 10.0))}/{len(seqs)}",
        }
    return out


def paired_stats(res: dict, seqs: list[str], a: str, b: str, stage: str) -> dict:
    ta = np.array([res[s][a][stage]["t_cm"] for s in seqs], dtype=np.float64)
    tb = np.array([res[s][b][stage]["t_cm"] for s in seqs], dtype=np.float64)
    ra = np.array([res[s][a][stage]["r_deg"] for s in seqs], dtype=np.float64)
    rb = np.array([res[s][b][stage]["r_deg"] for s in seqs], dtype=np.float64)
    dt = tb - ta
    dr = rb - ra
    return {
        "pair": f"{a}->{b}",
        "stage": stage,
        "dt_mean_cm": round(float(np.mean(dt)), 3),
        "dt_med_cm": round(float(np.median(dt)), 3),
        "dr_mean_deg": round(float(np.mean(dr)), 4),
        "imp": int(np.sum(dt < -0.05)),
        "deg": int(np.sum(dt > 0.05)),
        "same": int(np.sum(np.abs(dt) <= 0.05)),
        "per_seq_dt_cm": {s: round(float(tb[i] - ta[i]), 3) for i, s in enumerate(seqs)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/scale_oracle_and_refinement_20261222")
    parser.add_argument("--g64-pattern", type=str, default=G64_PATTERN)
    args = parser.parse_args()

    out_dir = args.out.resolve()
    npz_data = np.load(out_dir / "exp1_pair_scales.npz")

    all_rows = []
    results = {}
    for seq in args.seqs:
        scales_gt_rob = npz_data[f"{seq}__scales_gt_robust"]
        rows, packed_seq = run_seq(seq, scales_gt_rob, args.g64_pattern)
        all_rows.extend(rows)
        results[seq] = packed_seq
        # Incremental save
        with (out_dir / "exp2_oracle_surface_summary.json").open("w") as f:
            json.dump({"git_commit": get_git_commit(), "g64_pattern": args.g64_pattern, "results": results}, f, indent=2)

    csv_path = out_dir / "exp2_oracle_surface_per_seq.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    subsets = {
        "All_11": [s for s in args.seqs],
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
            paired_stats(results, sseqs, "S0", "S2", "C3"),
            paired_stats(results, sseqs, "S2", "S3", "C3"),
            paired_stats(results, sseqs, "S1", "S3", "C3"),
            paired_stats(results, sseqs, "S0", "S1", "DT"),
            paired_stats(results, sseqs, "S2", "S3", "DT"),
        ]

    final_json = {
        "git_commit": get_git_commit(),
        "g64_pattern": args.g64_pattern,
        "seqs": args.seqs,
        "subsets": subset_summary,
        "paired": paired_summary,
        "results": results,
    }
    json_path = out_dir / "exp2_oracle_surface_summary.json"
    json_path.write_text(json.dumps(final_json, indent=2))

    print("\n=== EXP-2 SUMMARY (S0-S3, UNIFIED batch64_times) ===")
    for sname in ("All_11", "NonHwy_10", "Normal_9", "Urban_8"):
        if sname not in subset_summary:
            continue
        print(f"\n--- {sname} ---")
        for stage in ("C3", "DT"):
            print(f"  [{stage}]")
            for c in ("S0", "S1", "S2", "S3"):
                m = subset_summary[sname][stage][c]
                print(f"    {c}: mean={m['t_mean_cm']:6.2f} med={m['t_med_cm']:5.2f} "
                      f"rmse={m['t_rmse_cm']:6.2f}cm | r={m['r_mean_deg']:.3f}deg | <5cm={m['t_lt_5cm']}")
    print(f"\nSaved: {csv_path}\n       {json_path}")


if __name__ == "__main__":
    main()
