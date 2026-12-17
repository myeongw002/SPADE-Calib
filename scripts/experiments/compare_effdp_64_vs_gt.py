#!/usr/bin/env python3
"""Compare improved effDP baseline (R0, t0=0 + exact within-segment SSE + lag-corrected eff_BIC)
on PyCOLMAP Camera2 vs GLIM64 (batch64_times) and PyCOLMAP Camera2 vs KITTI GT.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_improvements_64ch import exact_within_dp_partition
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import (
    ScalePartition,
    adaptive_partition,
    estimate_pair_scales,
)


def fit_global_and_multi(pairs, part, X0, ss, hs, xgt):
    ev = estimate_pair_scales(pairs, X0, ss)
    mask = ev.valid & (part.groups(pairs) >= 0)
    one = ScalePartition((0, part.n_frames))
    fit_g, _, _, _, _ = w.model(pairs, one, mask, mask, mask, X0, ev, ss, hs)
    fit_m, _, _, _, _ = w.model(pairs, part, mask, mask, mask, X0, ev, ss, hs)
    eg = evaluate_camera_lidar(fit_g.T_camera_lidar, xgt)
    em = evaluate_camera_lidar(fit_m.T_camera_lidar, xgt)
    return dict(
        n_pairs=int(mask.sum()),
        K=part.count,
        boundaries=list(part.boundaries),
        global_t_m=eg["translation_error_total_m"],
        global_r_deg=eg["rotation_error_total_deg"],
        global_xyz=eg["translation_error_vector_camera_m"],
        global_scale=float(fit_g.scales[0]),
        multi_t_m=em["translation_error_total_m"],
        multi_r_deg=em["rotation_error_total_deg"],
        multi_xyz=em["translation_error_vector_camera_m"],
        multi_scales=[float(x) for x in fit_m.scales],
    )


def main():
    out = ROOT / "outputs/effdp_64_vs_gt_20261217"
    out.mkdir(parents=True, exist_ok=False)
    g64_pattern = "~/PROJECT/glim/batch64_times/result_kitti{seq}_64/odom_lidar.txt"

    report = {}
    for seq in ("07", "09", "10"):
        cmp_args = NS(
            archive="outputs/scale_glim64_all",
            kitti=Path("/media/myungw00/256GB_SSD/kitti"),
            sfm=None, g16=None, g64=g64_pattern,
            only64=True, allow_clock_difference=False, lag=10,
        )
        d = cmp_he.inputs(cmp_args, seq)
        p64, pgt = d.pairs["64"], d.pairs["GT"]
        n_frames = len(d.ids)

        # Initializers
        X0_64_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
        X0_64_t0 = X0_64_nat.copy(); X0_64_t0[:3, 3] = 0.0
        X0_gt_nat = np.array(w.fit_full_trajectory(d.samples["GT"], d.hs).to_dict()["T_camera_lidar"])
        X0_gt_t0 = X0_gt_nat.copy(); X0_gt_t0[:3, 3] = 0.0

        # Partitions: OLD (origDP with nat X0) vs NEW (effDP with R0, t0=0)
        part_old_64, _ = adaptive_partition(p64, n_frames, X0_64_nat, d.ss)
        part_old_gt, _ = adaptive_partition(pgt, n_frames, X0_gt_nat, d.ss)
        part_new_64, _ = exact_within_dp_partition(p64, n_frames, X0_64_t0, d.ss, lag=10, max_k_cap=12, use_eff_bic=True)
        part_new_gt, _ = exact_within_dp_partition(pgt, n_frames, X0_gt_t0, d.ss, lag=10, max_k_cap=12, use_eff_bic=True)

        # Evaluate OLD vs NEW on fixed_64 (both GLIM64 and GT) and native_GT
        res = dict(
            old_64_fixed64=fit_global_and_multi(p64, part_old_64, X0_64_nat, d.ss, d.hs, d.xgt),
            old_GT_fixed64=fit_global_and_multi(pgt, part_old_64, X0_64_nat, d.ss, d.hs, d.xgt),
            old_GT_nativeGT=fit_global_and_multi(pgt, part_old_gt, X0_gt_nat, d.ss, d.hs, d.xgt),
            new_64_fixed64=fit_global_and_multi(p64, part_new_64, X0_64_t0, d.ss, d.hs, d.xgt),
            new_GT_fixed64=fit_global_and_multi(pgt, part_new_64, X0_64_t0, d.ss, d.hs, d.xgt),
            new_GT_nativeGT=fit_global_and_multi(pgt, part_new_gt, X0_gt_t0, d.ss, d.hs, d.xgt),
        )

        # Per-segment scale relative differences (GLIM64 vs GT on same fixed_64 partition)
        s_old_64 = np.array(res["old_64_fixed64"]["multi_scales"])
        s_old_gt = np.array(res["old_GT_fixed64"]["multi_scales"])
        rel_old_pct = 100.0 * np.abs(s_old_64 - s_old_gt) / s_old_gt

        s_new_64 = np.array(res["new_64_fixed64"]["multi_scales"])
        s_new_gt = np.array(res["new_GT_fixed64"]["multi_scales"])
        rel_new_pct = 100.0 * np.abs(s_new_64 - s_new_gt) / s_new_gt

        res["scale_diff_old_pct"] = dict(
            max=float(rel_old_pct.max()), mean=float(rel_old_pct.mean()), per_seg=rel_old_pct.tolist()
        )
        res["scale_diff_new_pct"] = dict(
            max=float(rel_new_pct.max()), mean=float(rel_new_pct.mean()), per_seg=rel_new_pct.tolist()
        )
        report[seq] = res

        print(f"\n==================== SEQ {seq} (batch64_times) ====================")
        print(f"  OLD fixed_64 (K={part_old_64.count}): {list(part_old_64.boundaries)}")
        print(f"  NEW fixed_64 (K={part_new_64.count}): {list(part_new_64.boundaries)}")
        print(f"  NEW nativeGT (K={part_new_gt.count}): {list(part_new_gt.boundaries)}")
        print(f"  {'Condition':18s} | {'GLOBAL t(m)':>11s} | {'MULTI t(m)':>10s} | {'MULTI xyz (m)':>23s} | {'MULTI r(deg)':>12s} | {'n_p':>4s}")
        print("  " + "-" * 90)
        for k in ("old_64_fixed64", "new_64_fixed64", "old_GT_fixed64", "new_GT_fixed64", "old_GT_nativeGT", "new_GT_nativeGT"):
            r = res[k]
            xyz_s = f"[{r['multi_xyz'][0]:+6.3f},{r['multi_xyz'][1]:+6.3f},{r['multi_xyz'][2]:+6.3f}]"
            print(f"  {k:18s} | {r['global_t_m']:11.4f} | {r['multi_t_m']:10.4f} | {xyz_s} | {r['multi_r_deg']:12.4f} | {r['n_pairs']:4d}")
        print(f"  Scale max/mean rel diff (GLIM64 vs GT, fixed_64):")
        print(f"    OLD: max={rel_old_pct.max():.3f}% mean={rel_old_pct.mean():.3f}% | scales_64={np.round(s_old_64,2).tolist()}")
        print(f"    NEW: max={rel_new_pct.max():.3f}% mean={rel_new_pct.mean():.3f}% | scales_64={np.round(s_new_64,2).tolist()}")
        print(f"    NEW GT_fixed64 scales={np.round(s_new_gt,2).tolist()}")

    # 3-seq summary
    print("\n==================== 3-SEQ MEAN SUMMARY ====================")
    for k in ("old_64_fixed64", "new_64_fixed64", "old_GT_fixed64", "new_GT_fixed64", "old_GT_nativeGT", "new_GT_nativeGT"):
        gt_vals = [report[s][k]["global_t_m"] for s in ("07", "09", "10")]
        mt_vals = [report[s][k]["multi_t_m"] for s in ("07", "09", "10")]
        mr_vals = [report[s][k]["multi_r_deg"] for s in ("07", "09", "10")]
        print(f"  {k:18s} | GLOBAL mean={np.mean(gt_vals):.4f}m | MULTI mean={np.mean(mt_vals):.4f}m ({mt_vals[0]:.3f}/{mt_vals[1]:.3f}/{mt_vals[2]:.3f}) | R mean={np.mean(mr_vals):.3f}deg")

    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {out / 'summary.json'}")


if __name__ == "__main__":
    main()
