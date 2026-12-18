#!/usr/bin/env python3
"""Frozen-Setting Generalization Test on Unseen KITTI Sequences (03, 04, 05).

Zero hyperparameter changes from the 07/09/10 development set:
  Frontend: 2_t0_effDP_BASE (batch64_times 64ch, lag=10, max_k_cap=12, eff_BIC)
  Refinement: BALM2 (voxel=2.0, outer_iters=2) + 6-DoF P2Plane
  Comparison: HE_Init vs M0_Baseline vs M1_RawGroundSupport vs M3_M2_TightGroundGate
              across L0_unweighted, L1_equal_1_over_N, L2_saturated.
  Sequences 01, 02, 06, 08 remain untouched as strict hold-out.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_ground_clutter_filter import attach_anchor_raw_trees, solve_p2plane_filtered
from run_balm2_p2plane_calib import build_segment_data
from spade_calib.evaluation.kitti import evaluate_camera_lidar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["03", "04", "05"])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_generalization_03_04_05_20261218")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    filter_modes = ["M0_Baseline", "M1_RawGroundSupport", "M3_M2_TightGroundGate"]
    loss_modes = ["L0_unweighted", "L1_equal_1_over_N", "L2_saturated"]

    summary = {"seqs": args.seqs, "results": {}}
    for seq in args.seqs:
        print(f"\n==================== UNSEEN KITTI {seq} ====================", flush=True)
        d, part, mask, X_he, scales, seg_items = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
        attach_anchor_raw_trees(seq, seg_items)
        X_gt = d.xgt

        ev_he = evaluate_camera_lidar(X_he, X_gt)
        xyz_he = (X_he[:3, 3] - X_gt[:3, 3]) * 100.0
        print(
            f"  [HE_Init (2_t0_effDP_BASE)] K={part.count} | "
            f"t={ev_he['translation_error_total_m']*100:6.2f}cm "
            f"xyz=({xyz_he[0]:+6.2f},{xyz_he[1]:+6.2f},{xyz_he[2]:+6.2f}) | "
            f"r={ev_he['rotation_error_total_deg']:.3f}deg",
            flush=True,
        )

        seq_res = {
            "he_init": {
                "K": int(part.count),
                "n_frames": int(len(d.ids)),
                "t_cm": round(float(ev_he["translation_error_total_m"] * 100.0), 2),
                "r_deg": round(float(ev_he["rotation_error_total_deg"]), 3),
                "xyz_cm": [round(float(v), 2) for v in xyz_he],
            },
            "runs": {},
        }

        for fm in filter_modes:
            seq_res["runs"][fm] = {}
            for lm in loss_modes:
                X_est, diag = solve_p2plane_filtered(X_he, seg_items, loss_mode=lm, filter_mode=fm)
                ev = evaluate_camera_lidar(X_est, X_gt)
                xyz = (X_est[:3, 3] - X_gt[:3, 3]) * 100.0

                X_gt_s, _ = solve_p2plane_filtered(X_gt, seg_items, loss_mode=lm, filter_mode=fm)
                sol_diff_t = float(np.linalg.norm(X_est[:3, 3] - X_gt_s[:3, 3]) * 100.0)

                seq_res["runs"][fm][lm] = {
                    "t_cm": round(float(ev["translation_error_total_m"] * 100.0), 2),
                    "r_deg": round(float(ev["rotation_error_total_deg"]), 3),
                    "xyz_cm": [round(float(v), 2) for v in xyz],
                    "sol_diff_t_cm": round(sol_diff_t, 3),
                    "n_groups": diag["n_groups"],
                }
                print(
                    f"  {fm:22s} | {lm:18s} | t={ev['translation_error_total_m']*100:5.2f}cm "
                    f"xyz=({xyz[0]:+5.2f},{xyz[1]:+5.2f},{xyz[2]:+5.2f}) | r={ev['rotation_error_total_deg']:.3f}deg | "
                    f"d_sol={sol_diff_t:.3f}cm | n(G/WX/WY)={diag['n_groups']}",
                    flush=True,
                )
        summary["results"][seq] = seq_res

    print(f"\n==================== UNSEEN MEAN SUMMARY ({', '.join(args.seqs)}) ====================")
    he_ts = [summary["results"][s]["he_init"]["t_cm"] for s in args.seqs]
    he_rs = [summary["results"][s]["he_init"]["r_deg"] for s in args.seqs]
    print(f"  {'HE_Init':22s} | {'2_t0_effDP_BASE':18s} | MEAN t={np.mean(he_ts):5.2f}cm {he_ts} | MEAN r={np.mean(he_rs):.3f}deg")

    mean_summary = {"he_init": {"mean_t_cm": round(float(np.mean(he_ts)), 2), "mean_r_deg": round(float(np.mean(he_rs)), 3)}}
    for fm in filter_modes:
        mean_summary[fm] = {}
        for lm in loss_modes:
            ts = [summary["results"][s]["runs"][fm][lm]["t_cm"] for s in args.seqs]
            rs = [summary["results"][s]["runs"][fm][lm]["r_deg"] for s in args.seqs]
            tys = [summary["results"][s]["runs"][fm][lm]["xyz_cm"][1] for s in args.seqs]
            mean_summary[fm][lm] = {
                "mean_t_cm": round(float(np.mean(ts)), 2),
                "mean_r_deg": round(float(np.mean(rs)), 3),
                "mean_ty_cm": round(float(np.mean(tys)), 2),
                "per_seq_t_cm": ts,
                "per_seq_ty_cm": tys,
            }
            print(
                f"  {fm:22s} | {lm:18s} | MEAN t={np.mean(ts):5.2f}cm {ts} | "
                f"mean_ty={np.mean(tys):+5.2f}cm {tys} | MEAN r={np.mean(rs):.3f}deg"
            )

    summary["mean"] = mean_summary
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
