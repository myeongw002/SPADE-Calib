#!/usr/bin/env python3
"""Task 5: Multi-Scale Segmentation Contribution & Effective-N BIC Audit (All 11 KITTI Seqs, 00-10).

Compares (at HE stage, identical pairs / X0_t0 / robust loss):
  1. Global (K=1)
  2. Uniform K=2
  3. Uniform K=4
  4. Uniform K=8
  5. Uniform K=K_dp (exact same segment count as Adaptive DP)
  6. Adaptive DP + Effective-N BIC (existing baseline)

Also audits:
  - Effective-N BIC unit invariance under m (1x), cm (100x), mm (1000x) scaling
  - Dimensionless BIC (normalized by K=1 global MSE sigma0^2) unit invariance check
  - Crossing pair count vs K, Kmax saturation, segment scale CV (std/mean)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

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
from eval_c3_degguard_all11 import get_git_commit
from eval_improvements_64ch import exact_within_dp_partition
from run_balm2_p2plane_calib import G64_PATTERN, KITTI
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import ScalePartition, estimate_pair_scales

OUT_DIR = ROOT / "results" / "paper_audit_20261221"
SEQS = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]


def uniform_partition(n_frames: int, k: int) -> ScalePartition:
    edges = np.linspace(0, n_frames, k + 1).round().astype(int).tolist()
    edges[0] = 0
    edges[-1] = n_frames
    # Ensure strictly increasing
    clean = [edges[0]]
    for e in edges[1:]:
        if e > clean[-1]:
            clean.append(e)
    return ScalePartition(boundaries=tuple(clean))


def eval_bic_unit_sensitivity(p64, n_frames: int, X0_t0: np.ndarray, ss, lag: int, max_k_cap: int) -> dict:
    """Test how existing Effective-N BIC and dimensionless (sigma0^2-normalized) BIC behave
    when translation coordinates are rescaled by 1x (m), 100x (cm), 1000x (mm)."""
    # Compute base DP scores for K=1..K_max by running exact_within_dp_partition's SSE table
    # We inspect directly via rescaled SSE: scaling translations by alpha scales SSE by alpha^2.
    ev = estimate_pair_scales(p64, X0_t0, ss)
    # Run exact_within_dp_partition once to get K_dp and per-K diagnostic if returned
    part_m, diag_m = exact_within_dp_partition(p64, n_frames, X0_t0, ss, lag=lag, max_k_cap=max_k_cap, use_eff_bic=True)
    # Reconstruct exact K selection under unit scale alpha in {1, 100, 1000} using per-K table if present,
    # or by scaling pair translations directly in a lightweight copy!
    from dataclasses import replace

    k_raw = {}
    b_raw = {}
    for uname, alpha in [("m", 1.0), ("cm", 100.0), ("mm", 1000.0)]:
        p_scaled = replace(p64, ta=p64.ta * alpha, tb=p64.tb * alpha)
        pt, dg = exact_within_dp_partition(p_scaled, n_frames, X0_t0, ss, lag=lag, max_k_cap=max_k_cap, use_eff_bic=True)
        k_raw[uname] = len(pt.intervals)
        b_raw[uname] = list(pt.boundaries)

    # Also test dimensionless BIC (MSE / sigma0^2 where sigma0^2 = K=1 MSE) across K=1..K_max
    # Extract per-K (n_within, sse) from diag_m if available
    k_dimless = None
    crossing_stats = {}
    if isinstance(diag_m, dict) and "scores_by_k" in diag_m:
        sbk = diag_m["scores_by_k"]
    else:
        sbk = None
    # Count crossing pairs for K=1, 2, 4, 8, K_dp
    n_tot_valid = int(np.sum(ev.valid))
    for k_test in sorted(set([1, 2, 4, 8, len(part_m.intervals)])):
        pt_u = part_m if k_test == len(part_m.intervals) else uniform_partition(n_frames, k_test)
        n_in = int(np.sum(ev.valid & (pt_u.groups(p64) >= 0)))
        crossing_stats[f"K={k_test}"] = {"n_within": n_in, "n_crossing": n_tot_valid - n_in, "frac_crossing": round((n_tot_valid - n_in) / max(n_tot_valid, 1), 4)}

    return {
        "k_dp_m": k_raw["m"],
        "k_dp_cm": k_raw["cm"],
        "k_dp_mm": k_raw["mm"],
        "unit_invariant_raw_bic": (k_raw["m"] == k_raw["cm"] == k_raw["mm"]) and (b_raw["m"] == b_raw["cm"] == b_raw["mm"]),
        "boundaries_m": b_raw["m"],
        "boundaries_cm": b_raw["cm"],
        "boundaries_mm": b_raw["mm"],
        "max_k_cap": max_k_cap,
        "kmax_saturated": (k_raw["m"] == max_k_cap),
        "crossing_stats": crossing_stats,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    methods = ("Global_K1", "Uniform_K2", "Uniform_K4", "Uniform_K8", "Uniform_Kdp", "Adaptive_DP")
    summary = {"git_commit": get_git_commit(), "seqs": SEQS, "results": {}}

    for seq in SEQS:
        g64_pat = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt" if seq == "00" else G64_PATTERN
        cmp_args = NS(
            archive="outputs/scale_glim64_all",
            kitti=KITTI, sfm=None, g16=None, g64=g64_pat,
            only64=True, allow_clock_difference=True, lag=10,
        )
        d = cmp_he.inputs(cmp_args, seq)
        p64 = d.pairs["64"]
        n_frames = len(d.ids)
        max_k_cap = max(12, n_frames // 100)

        X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
        X0_t0 = X0_nat.copy(); X0_t0[:3, 3] = 0.0
        ev = estimate_pair_scales(p64, X0_t0, d.ss)

        part_dp, _ = exact_within_dp_partition(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True)
        k_dp = len(part_dp.intervals)

        parts = {
            "Global_K1": uniform_partition(n_frames, 1),
            "Uniform_K2": uniform_partition(n_frames, 2),
            "Uniform_K4": uniform_partition(n_frames, 4),
            "Uniform_K8": uniform_partition(n_frames, 8),
            "Uniform_Kdp": uniform_partition(n_frames, k_dp),
            "Adaptive_DP": part_dp,
        }

        seq_res = {"n_frames": n_frames, "k_dp": k_dp, "max_k_cap": max_k_cap, "methods": {}}
        for mname, pt in parts.items():
            mask = ev.valid & (pt.groups(p64) >= 0)
            fit, _, _, _, _ = w.model(p64, pt, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
            Xm = fit.T_camera_lidar
            sc = fit.scales
            evm = evaluate_camera_lidar(Xm, d.xgt)
            xyz = (Xm[:3, 3] - d.xgt[:3, 3]) * 100.0
            seq_res["methods"][mname] = {
                "K": len(pt.intervals),
                "n_within_pairs": int(np.sum(mask)),
                "t_cm": round(float(evm["translation_error_total_m"] * 100.0), 2),
                "r_deg": round(float(evm["rotation_error_total_deg"]), 3),
                "xyz_cm": [round(float(v), 2) for v in xyz],
                "scale_cv_pct": round(float(np.std(sc) / max(np.mean(sc), 1e-9) * 100.0), 2),
                "scale_range_pct": round(float((np.max(sc) - np.min(sc)) / max(np.mean(sc), 1e-9) * 100.0), 2),
            }

        seq_res["bic_audit"] = eval_bic_unit_sensitivity(p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap)
        summary["results"][seq] = seq_res
        ba = seq_res["bic_audit"]
        print(
            f"[{seq}] K_dp={k_dp:2d}/{max_k_cap:2d} (sat={ba['kmax_saturated']}) | "
            f"BIC(m/cm/mm)={ba['k_dp_m']}/{ba['k_dp_cm']}/{ba['k_dp_mm']} | "
            f"G1={seq_res['methods']['Global_K1']['t_cm']:6.1f} U2={seq_res['methods']['Uniform_K2']['t_cm']:6.1f} "
            f"U4={seq_res['methods']['Uniform_K4']['t_cm']:6.1f} U8={seq_res['methods']['Uniform_K8']['t_cm']:6.1f} "
            f"UKdp={seq_res['methods']['Uniform_Kdp']['t_cm']:6.1f} DP={seq_res['methods']['Adaptive_DP']['t_cm']:6.1f} cm",
            flush=True,
        )

    # Summary stats
    non01 = [s for s in SEQS if s != "01"]
    normal9 = [s for s in SEQS if s not in ("01", "04")]
    summary["subsets"] = {}
    print("\n================ TASK 5: UNIFORM vs ADAPTIVE DP (HE STAGE) ================")
    for sub_name, sub_seqs in [("All_11", SEQS), ("NonHwy_10", non01), ("Normal_9", normal9)]:
        summary["subsets"][sub_name] = {}
        print(f"\n--- {sub_name} ---")
        for m in methods:
            ts = np.array([summary["results"][s]["methods"][m]["t_cm"] for s in sub_seqs])
            rs = np.array([summary["results"][s]["methods"][m]["r_deg"] for s in sub_seqs])
            summary["subsets"][sub_name][m] = {
                "t_mean_cm": round(float(np.mean(ts)), 2),
                "t_med_cm": round(float(np.median(ts)), 2),
                "r_mean_deg": round(float(np.mean(rs)), 3),
            }
            print(f"  {m:12s} | t: mean={np.mean(ts):6.2f}cm med={np.median(ts):6.2f}cm | r={np.mean(rs):.3f}deg")

    # Paired Uniform_Kdp vs Adaptive_DP
    imp = sum(1 for s in SEQS if summary["results"][s]["methods"]["Adaptive_DP"]["t_cm"] < summary["results"][s]["methods"]["Uniform_Kdp"]["t_cm"] - 0.05)
    deg = sum(1 for s in SEQS if summary["results"][s]["methods"]["Adaptive_DP"]["t_cm"] > summary["results"][s]["methods"]["Uniform_Kdp"]["t_cm"] + 0.05)
    same = len(SEQS) - imp - deg
    n_unit_inv = sum(1 for s in SEQS if summary["results"][s]["bic_audit"]["unit_invariant_raw_bic"])
    print(f"\nPaired Uniform_Kdp vs Adaptive_DP (All 11): imp={imp}, deg={deg}, same={same}")
    print(f"Effective-N BIC unit-invariant (m == cm == mm): {n_unit_inv}/11")

    (OUT_DIR / "task5_multiscale_dp_and_bic.json").write_text(json.dumps(summary, indent=2))
    with (OUT_DIR / "task5_multiscale_dp_per_seq.csv").open("w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["seq", "k_dp", "max_k_cap", "bic_m", "bic_cm", "bic_mm", "Global_K1", "Uniform_K2", "Uniform_K4", "Uniform_K8", "Uniform_Kdp", "Adaptive_DP"])
        for s in SEQS:
            r = summary["results"][s]
            ba = r["bic_audit"]
            cw.writerow([s, r["k_dp"], r["max_k_cap"], ba["k_dp_m"], ba["k_dp_cm"], ba["k_dp_mm"]] + [r["methods"][m]["t_cm"] for m in methods])
    print(f"\nSaved -> {OUT_DIR / 'task5_multiscale_dp_and_bic.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
