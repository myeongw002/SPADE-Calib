#!/usr/bin/env python3
"""Diagnostic: Test KITTI Velodyne HDL-64E ~0.2 deg vertical elevation bias hypothesis.

Checks 3 independent signatures on KITTI 07, 09, 10 (at X = X_gt, zero tuning):
  A. BALM2 multi-scan ground plane residuals r_ground vs range d.
  B. Single-scan raw .bin ground points vs X_gt-projected SfM ground points:
     dz = z_sfm - z_lidar vs horizontal range r_xy -> slope atan(b) [deg] & intercept a [cm].
  B2. Pure raw LiDAR cone test (SfM-independent!):
      Compare front (x > 0) vs back (x < 0) ground slope dz/d|x|.
      Pitch cancels in (slope_front + slope_back)/2; beam elevation bias Δθ survives directly!
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from run_balm2_p2plane_calib import KITTI, build_segment_data


def linear_fit_robust(x: np.ndarray, y: np.ndarray):
    """Huber-like trimmed OLS (drop top/bottom 5% residuals in 2 passes)."""
    if len(x) < 20:
        return np.nan, np.nan
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    A = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    for _ in range(2):
        res = y - (coef[0] + coef[1] * x)
        mad = np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-6
        inlier = np.abs(res) < 2.5 * mad
        if np.sum(inlier) < 20:
            break
        coef, _, _, _ = np.linalg.lstsq(A[inlier], y[inlier], rcond=None)
    return float(coef[0]), float(coef[1])


def analyze_seq(seq: str):
    d, part, mask, X_he, scales, seg_items = build_segment_data(seq, scan_stride=2, max_cam_dist=35.0)
    X_gt = d.xgt
    R_gt = X_gt[:3, :3]
    t_gt = X_gt[:3, 3]
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    # Collect A (BALM2 ground residual vs range) and B (single-scan raw .bin vs SfM)
    a_d, a_r = [], []
    b_rxy, b_dz = [], []
    front_slopes, back_slopes, cone_angles_deg = [], [], []

    for item in seg_items:
        p_cam = item["sfm_c"]
        p_l = (p_cam - t_gt) @ R_gt  # X_gt^{-1} * p_cam -> LiDAR anchor frame

        # --- Test A: BALM2 ground planes ---
        dists, nn = item["tree"].query(p_l, k=1)
        g_mask = (dists <= 0.9) & (item["plane_grp"][nn] == 0)
        if np.any(g_mask):
            idx = nn[g_mask]
            n_g = item["plane_n"][idx]
            # Ensure normal points +Z_L (upward)
            sign = np.where(n_g[:, 2] >= 0, 1.0, -1.0)[:, None]
            n_g = n_g * sign
            c_g = item["plane_c"][idx]
            r_g = np.einsum("ij,ij->i", n_g, p_l[g_mask] - c_g)
            ok = np.abs(r_g) <= 0.25
            d_g = np.linalg.norm(p_l[g_mask][ok, :2], axis=1)
            a_d.append(d_g)
            a_r.append(r_g[ok])

        # --- Test B & B2: Single-scan raw .bin at anchor frame ---
        anc_f = item["anchor_frame"]
        raw = np.fromfile(lidar_dir / f"{anc_f:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)

        # B2: Pure LiDAR front vs back ground slope (road strip |y| < 3.0m, |x| in [6, 30]m, z in [-2.4, -1.2]m)
        g_raw = raw[(raw[:, 2] >= -2.4) & (raw[:, 2] <= -1.2) & (np.abs(raw[:, 1]) <= 3.0)]
        f_pts = g_raw[(g_raw[:, 0] >= 6.0) & (g_raw[:, 0] <= 30.0)]
        b_pts = g_raw[(g_raw[:, 0] <= -6.0) & (g_raw[:, 0] >= -30.0)]
        if len(f_pts) >= 50 and len(b_pts) >= 50:
            _, sf = linear_fit_robust(f_pts[:, 0], f_pts[:, 2])      # dz / d(+x)
            _, sb = linear_fit_robust(-b_pts[:, 0], b_pts[:, 2])     # dz / d(|x|) for back
            if np.isfinite(sf) and np.isfinite(sb):
                front_slopes.append(sf)
                back_slopes.append(sb)
                # If beams droop downward by Δθ > 0, both front & back drop with |x|: sf ≈ -tan(Δθ) + pitch, sb ≈ -tan(Δθ) - pitch
                cone_deg = -np.degrees(np.arctan(0.5 * (sf + sb)))
                cone_angles_deg.append(float(cone_deg))

        # B: Single-scan raw ground vs SfM ground points at X_gt
        raw_g_wide = raw[(raw[:, 2] >= -2.6) & (raw[:, 2] <= -1.0) & (raw[:, 0] >= 3.0) & (np.abs(raw[:, 1]) <= 15.0)]
        sfm_g = p_l[(p_l[:, 2] >= -2.6) & (p_l[:, 2] <= -1.0) & (p_l[:, 0] >= 4.0) & (np.abs(p_l[:, 1]) <= 15.0)]
        if len(raw_g_wide) >= 100 and len(sfm_g) >= 20:
            tree_2d = cKDTree(raw_g_wide[:, :2])
            d2, idx2 = tree_2d.query(sfm_g[:, :2], k=7, distance_upper_bound=0.5)
            valid = np.all(np.isfinite(d2), axis=1)
            if np.any(valid):
                z_lid = np.median(raw_g_wide[idx2[valid], 2], axis=1)
                z_sfm = sfm_g[valid, 2]
                dz = z_sfm - z_lid
                ok_b = np.abs(dz) <= 0.25
                r_xy = np.linalg.norm(sfm_g[valid][ok_b, :2], axis=1)
                b_rxy.append(r_xy)
                b_dz.append(dz[ok_b])

    a_d = np.concatenate(a_d)
    a_r = np.concatenate(a_r)
    b_rxy = np.concatenate(b_rxy)
    b_dz = np.concatenate(b_dz)

    bins = [(5, 10), (10, 15), (15, 20), (20, 25), (25, 35)]

    def summarize_bins(x, y):
        out = {}
        for lo, hi in bins:
            m = (x >= lo) & (x < hi)
            if np.sum(m) >= 10:
                out[f"{lo}-{hi}m"] = {
                    "n": int(np.sum(m)),
                    "med_cm": round(float(np.median(y[m]) * 100.0), 2),
                    "mean_cm": round(float(np.mean(y[m]) * 100.0), 2),
                }
        a0, slope = linear_fit_robust(x, y)
        return {
            "n_total": int(len(x)),
            "overall_med_cm": round(float(np.median(y) * 100.0), 2),
            "intercept_cm": round(a0 * 100.0, 2),
            "slope_cm_per_10m": round(slope * 1000.0, 2),
            "equiv_angle_deg": round(float(np.degrees(np.arctan(slope))), 4),
            "bins": out,
        }

    res_a = summarize_bins(a_d, a_r)
    res_b = summarize_bins(b_rxy, b_dz)
    res_b2 = {
        "n_anchors": len(cone_angles_deg),
        "median_cone_droop_deg": round(float(np.median(cone_angles_deg)), 4) if cone_angles_deg else None,
        "mean_cone_droop_deg": round(float(np.mean(cone_angles_deg)), 4) if cone_angles_deg else None,
        "per_anchor_deg": [round(v, 3) for v in cone_angles_deg],
    }
    return {"test_A_balm2_ground": res_a, "test_B_single_scan_sfm_vs_lidar": res_b, "test_B2_pure_lidar_cone": res_b2}


def main():
    out_dir = ROOT / "outputs" / "diag_velodyne_elev_20261217"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for seq in ("07", "09", "10"):
        print(f"\n================ KITTI {seq} ================")
        res = analyze_seq(seq)
        summary[seq] = res

        a = res["test_A_balm2_ground"]
        b = res["test_B_single_scan_sfm_vs_lidar"]
        b2 = res["test_B2_pure_lidar_cone"]
        print(
            f"[Test A: BALM2 ground r_g] n={a['n_total']} med={a['overall_med_cm']:+.2f}cm | "
            f"fit: {a['intercept_cm']:+.2f}cm + {a['slope_cm_per_10m']:+.2f}cm/10m (angle={a['equiv_angle_deg']:+.4f} deg)"
        )
        print("   bins:", {k: f"{v['med_cm']:+.2f}cm (n={v['n']})" for k, v in a["bins"].items()})
        print(
            f"[Test B: Single-scan z_sfm - z_lidar] n={b['n_total']} med={b['overall_med_cm']:+.2f}cm | "
            f"fit: {b['intercept_cm']:+.2f}cm + {b['slope_cm_per_10m']:+.2f}cm/10m (angle={b['equiv_angle_deg']:+.4f} deg)"
        )
        print("   bins:", {k: f"{v['med_cm']:+.2f}cm (n={v['n']})" for k, v in b["bins"].items()})
        print(
            f"[Test B2: Pure LiDAR Front+Back Cone Droop (SfM-free!)] "
            f"n={b2['n_anchors']} med={b2['median_cone_droop_deg']} deg, mean={b2['mean_cone_droop_deg']} deg | "
            f"per_anc={b2['per_anchor_deg']}"
        )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
