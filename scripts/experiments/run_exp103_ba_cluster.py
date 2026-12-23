#!/usr/bin/env python3
"""Phase 2: SPADE-EXP-103 — 2x2 Factorial Ablation (Joint BA x Cluster-Aware DegGuard).

4 Conditions across KITTI Odometry 00-10 (44 runs total, ALL Always 6-DoF DT):
  - C0_ORIG_D1      : V0 (Original PyCOLMAP multi-scale) + B0 (D1 DegGuard)
  - C1_BA_D1        : V3 (Motion-Constrained Joint BA)    + B0 (D1 DegGuard)
  - C2_ORIG_CLUSTER : V0 (Original PyCOLMAP multi-scale) + B2 (Cluster-Aware LOO DegGuard)
  - C3_BA_CLUSTER   : V3 (Motion-Constrained Joint BA)    + B2 (Cluster-Aware LOO DegGuard)

CRITICAL: For C3_BA_CLUSTER, fresh local PCA normals, fresh correspondences, fresh
GT-free B2 cluster IDs, cluster information contributions, and LOO observability are
ALL recomputed on V3's landmarks (never copied from V0).

Outputs (results/exp103_ba_cluster_20261223/):
  - exp103_calibration_per_seq.csv
  - exp103_stage_trace.csv
  - exp103_cluster_information.csv
  - exp103_factorial_effects.csv
  - exp103_paired_comparison.csv
  - exp103_runtime.csv
  - exp103_summary.json
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import csv
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp101_cluster_guard import (
    DEFAULT_EIG_THRESH,
    DEFAULT_F_SCALE,
    DEFAULT_ROT_EIG_THRESH,
    build_window_plane_groups,
    solve_p2plane_cluster_degguard,
)
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    RESULTS_EXP103,
    RESULTS_PHASE1,
    SUBSETS,
    build_surface_items_for_cond,
    json_default,
    load_base_seq,
    write_csv,
)
from eval_ground_prealign_all11 import estimate_ground_offset_prealign

COND_SPECS: tuple[tuple[str, str, str], ...] = (
    ("C0_ORIG_D1", "V0", "B0"),
    ("C1_BA_D1", "V3", "B0"),
    ("C2_ORIG_CLUSTER", "V0", "B2"),
    ("C3_BA_CLUSTER", "V3", "B2"),
)
COND_NAMES: tuple[str, ...] = tuple(c[0] for c in COND_SPECS)


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(diffs[0]), float(diffs[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 1:
        return 1.0
    try:
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def _load_ba_v3_runtime(seq: str) -> tuple[float, float]:
    """Return (sum V3 full BA elapsed_s, max V3 peak_rss_mb) for seq from Phase 1 summary."""
    p = RESULTS_PHASE1 / "ba_execution_summary_all11.csv"
    if not p.is_file():
        return 0.0, 0.0
    tot_s = 0.0
    max_rss = 0.0
    with p.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["seq"] == seq and r["mode"] == "full" and r["cond"] == "V3":
                if r.get("elapsed_s", "") != "":
                    tot_s += float(r["elapsed_s"])
                if r.get("peak_rss_mb", "") != "":
                    max_rss = max(max_rss, float(r["peak_rss_mb"]))
    return tot_s, max_rss


def run_seq(seq: str, cache_dir: Path) -> dict[str, Any]:
    t_seq = time.time()
    scalars, base_windows, dt_frames, meta = load_base_seq(cache_dir, seq)
    X_gt = scalars["X_gt"]
    X_he = scalars["X_he"]
    T_glim = scalars["T_glim"]
    K = scalars["K"]
    ev_he = pack_eval(X_he, X_gt)
    ba_v3_s, ba_v3_rss = _load_ba_v3_runtime(seq)

    # Load V0 and V3 landmark arrays
    ba_npz = np.load(cache_dir / f"seq_{seq}_exp102_ba.npz", allow_pickle=False)
    wins_map: dict[str, list[dict[str, np.ndarray]]] = {
        "V0": [
            {"sfm_c": bw["sfm_c_p0"], "ok": np.ones(len(bw["sfm_c_p0"]), dtype=bool)}
            for bw in base_windows
        ],
        "V3": [
            {
                "sfm_c": np.asarray(ba_npz[f"win_{wi}_sfm_c_V3"], dtype=np.float64),
                "ok": np.asarray(ba_npz[f"win_{wi}_valid_V3"], dtype=bool)
                & np.all(np.isfinite(ba_npz[f"win_{wi}_sfm_c_V3"]), axis=1),
            }
            for wi in range(len(base_windows))
        ],
    }

    # Build fresh Surface items per landmark source (fresh PCA normals computed independently!)
    t_pca_v0 = time.time()
    items_v0 = build_surface_items_for_cond(base_windows, wins_map["V0"])
    pca_v0_s = time.time() - t_pca_v0

    t_pca_v3 = time.time()
    items_v3 = build_surface_items_for_cond(base_windows, wins_map["V3"])
    pca_v3_s = time.time() - t_pca_v3

    # Build GT-free plane groups independently on each item list (same planes, fresh call for audit purity)
    grp_v0 = build_window_plane_groups(items_v0, T_glim=T_glim)
    grp_v3 = build_window_plane_groups(items_v3, T_glim=T_glim)

    items_by_src = {"V0": (items_v0, grp_v0, pca_v0_s), "V3": (items_v3, grp_v3, pca_v3_s)}

    cal_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    clinfo_rows: list[dict[str, Any]] = []
    rt_rows: list[dict[str, Any]] = []

    for cname, lm_src, gmode in COND_SPECS:
        t0 = time.time()
        items, grp_info, pca_s = items_by_src[lm_src]
        t_pre0 = time.time()
        X_pre, _ = estimate_ground_offset_prealign(X_he, items)
        pre_s = time.time() - t_pre0

        t_c30 = time.time()
        X_c3, dg, ilogs, dir_rows = solve_p2plane_cluster_degguard(
            X_pre,
            items,
            group_plan=grp_info,
            mode=gmode,
            eig_thresh=DEFAULT_EIG_THRESH,
            rot_eig_thresh=DEFAULT_ROT_EIG_THRESH,
            f_scale=DEFAULT_F_SCALE,
            use_schur_deg=True,
            legacy_c3_fine_match=True,
        )
        c3_s = time.time() - t_c30

        t_dt0 = time.time()
        X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
        dt_s = time.time() - t_dt0

        ev_pre = pack_eval(X_pre, X_gt)
        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)

        for il in ilogs:
            trace_rows.append({
                "seq": seq, "cond": cname, "lm_src": lm_src, "guard_mode": gmode,
                "iter": int(il.get("iter", -1)),
                "stage": "fine" if int(il.get("iter", -1)) >= 3 else "coarse",
                "status": str(il.get("status", "")),
                "n_total": int(il.get("n_total", 0)),
                "n_loo_groups": int(il.get("n_loo_groups", 0)),
                "obs_dim": int(il.get("obs_dim", 0)),
                "obs_dim_d1": int(il.get("obs_dim_d1", il.get("obs_dim", 0))),
                "obs_dim_htt_loo": int(il.get("obs_dim_htt_loo", -1)),
                "opt_dof": int(il.get("opt_dof", il.get("obs_dim", 0))),
                "subspace_min_loo": round(float(il.get("subspace_min_loo", float("nan"))), 6),
                "opt_success": bool(il.get("opt_success", False)),
            })

        # Compact cluster information snapshot across iterations
        gsum = grp_info["summary"]
        for drow in dir_rows:
            clinfo_rows.append({
                "seq": seq, "cond": cname, "lm_src": lm_src, "guard_mode": gmode,
                "iter": drow.get("iter", ""),
                "matrix": drow.get("matrix", ""),
                "dir_idx": drow.get("dir_idx", ""),
                "lambda_j": drow.get("lambda_j", ""),
                "I_total": drow.get("I_total", ""),
                "I_loo": drow.get("I_loo", ""),
                "dominance": drow.get("dominance", ""),
                "N_eff": drow.get("N_eff", ""),
                "worst_loo_group": drow.get("worst_loo_group", ""),
                "n_b2_clusters": int(gsum["n_b2_xwin_clusters"]),
            })

        # Always append a compact summary row to cluster_information even if dir_rows absent
        if not dir_rows:
            clinfo_rows.append({
                "seq": seq, "cond": cname, "lm_src": lm_src, "guard_mode": gmode,
                "iter": int(dg.get("iteration", -1)),
                "matrix": str(dg.get("target_matrix", "")),
                "dir_idx": "min",
                "lambda_j": round(float(min(dg.get("eigvals_htt", [0.0]))), 6),
                "I_total": "",
                "I_loo": round(float(dg.get("subspace_min_loo", float("nan"))), 6),
                "dominance": "",
                "N_eff": "",
                "worst_loo_group": "",
                "n_b2_clusters": int(gsum["n_b2_xwin_clusters"]),
            })

        obs_trace = ";".join(str(x.get("obs_dim", "")) for x in ilogs)
        dof_trace = ";".join(str(x.get("opt_dof", x.get("obs_dim", ""))) for x in ilogs)
        cal_rows.append({
            "seq": seq, "cond": cname, "lm_src": lm_src, "guard_mode": gmode,
            "K_seg": int(meta["n_segs"]), "n_win": int(meta["n_windows"]),
            "n_b2_clusters": int(gsum["n_b2_xwin_clusters"]),
            "he_t_cm": round(ev_he["t_cm"], 2), "he_r_deg": round(ev_he["r_deg"], 3),
            "pre_t_cm": round(ev_pre["t_cm"], 2), "pre_r_deg": round(ev_pre["r_deg"], 3),
            "c3_t_cm": round(ev_c3["t_cm"], 2),
            "c3_tx_cm": round(ev_c3["xyz_cm"][0], 2), "c3_ty_cm": round(ev_c3["xyz_cm"][1], 2), "c3_tz_cm": round(ev_c3["xyz_cm"][2], 2),
            "c3_r_deg": round(ev_c3["r_deg"], 3),
            "c3_status": str(dg["status"]), "c3_deg": bool(dg["degenerate"]),
            "c3_obs_dim": int(dg["obs_dim"]), "c3_obs_dim_d1": int(dg.get("obs_dim_d1", dg["obs_dim"])),
            "c3_obs_dim_htt_loo": int(dg.get("obs_dim_htt_loo", -1)),
            "c3_subspace_min_loo": round(float(dg.get("subspace_min_loo", float("nan"))), 6),
            "c3_n_total": int(dg["n_total"]), "c3_n_loo_groups": int(dg.get("n_loo_groups", 0)),
            "c3_n_g": int(dg["n_groups"][0]), "c3_n_wx": int(dg["n_groups"][1]), "c3_n_wy": int(dg["n_groups"][2]),
            "obs_dim_trace": obs_trace, "opt_dof_trace": dof_trace,
            "dt_t_cm": round(ev_dt["t_cm"], 2),
            "dt_tx_cm": round(ev_dt["xyz_cm"][0], 2), "dt_ty_cm": round(ev_dt["xyz_cm"][1], 2), "dt_tz_cm": round(ev_dt["xyz_cm"][2], 2),
            "dt_r_deg": round(ev_dt["r_deg"], 3),
            "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
            "dt_nfev": int(dt_dg.get("nfev", -1)),
            "dt_med_px": round(float(dt_dg.get("med_px", float("nan"))), 2),
            "dt_oob_ratio": round(float(dt_dg.get("oob_ratio", float("nan"))), 4),
        })

        tot_wall = pca_s + pre_s + c3_s + dt_s + (ba_v3_s if lm_src == "V3" else 0.0)
        rt_rows.append({
            "seq": seq, "cond": cname, "lm_src": lm_src, "guard_mode": gmode,
            "ba_v3_s": round(ba_v3_s if lm_src == "V3" else 0.0, 3),
            "pca_s": round(pca_s, 3), "gndpre_s": round(pre_s, 3),
            "c3_s": round(c3_s, 3), "dt_s": round(dt_s, 3),
            "total_with_ba_s": round(tot_wall, 3),
            "calib_only_s": round(pca_s + pre_s + c3_s + dt_s, 3),
            "peak_rss_mb": round(max(_peak_rss_mb(), ba_v3_rss if lm_src == "V3" else 0.0), 2),
        })

    print(
        f"  [EXP-103 Seq {seq}] "
        + " | ".join(f"{r['cond']}={r['c3_t_cm']:.2f}->{r['dt_t_cm']:.2f}cm" for r in cal_rows)
        + f" ({time.time() - t_seq:.1f}s)",
        flush=True,
    )
    return {"cal_rows": cal_rows, "trace_rows": trace_rows, "clinfo_rows": clinfo_rows, "rt_rows": rt_rows}


def compute_stats(cal_rows: list[dict[str, Any]], rt_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    by = {(r["seq"], r["cond"]): r for r in cal_rows}
    fact_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    summary_subsets: dict[str, Any] = {}

    for sname, sseqs in SUBSETS.items():
        summary_subsets[sname] = {}
        for cname in COND_NAMES:
            t_arr = np.array([float(by[(s, cname)]["dt_t_cm"]) for s in sseqs])
            c3_arr = np.array([float(by[(s, cname)]["c3_t_cm"]) for s in sseqs])
            r_arr = np.array([float(by[(s, cname)]["dt_r_deg"]) for s in sseqs])
            summary_subsets[sname][cname] = {
                "n": len(sseqs),
                "c3_mean_cm": round(float(np.mean(c3_arr)), 2),
                "c3_med_cm": round(float(np.median(c3_arr)), 2),
                "dt_mean_cm": round(float(np.mean(t_arr)), 2),
                "dt_med_cm": round(float(np.median(t_arr)), 2),
                "dt_rmse_cm": round(float(np.sqrt(np.mean(t_arr ** 2))), 2),
                "dt_r_mean_deg": round(float(np.mean(r_arr)), 3),
                "dt_r_med_deg": round(float(np.median(r_arr)), 3),
                "t_lt3": int(np.sum(t_arr < 3.0)),
                "t_lt5": int(np.sum(t_arr < 5.0)),
                "t_lt10": int(np.sum(t_arr < 10.0)),
                "r_lt01": int(np.sum(r_arr < 0.1)),
                "r_lt02": int(np.sum(r_arr < 0.2)),
                "t_lt5_and_r_lt02": int(np.sum((t_arr < 5.0) & (r_arr < 0.2))),
            }

        # Factorial contrasts (both DT6 and C3, for T and R)
        for stage, tk, rk in [("DT6", "dt_t_cm", "dt_r_deg"), ("C3", "c3_t_cm", "c3_r_deg")]:
            c0 = np.array([float(by[(s, "C0_ORIG_D1")][tk]) for s in sseqs])
            c1 = np.array([float(by[(s, "C1_BA_D1")][tk]) for s in sseqs])
            c2 = np.array([float(by[(s, "C2_ORIG_CLUSTER")][tk]) for s in sseqs])
            c3 = np.array([float(by[(s, "C3_BA_CLUSTER")][tk]) for s in sseqs])
            c0r = np.array([float(by[(s, "C0_ORIG_D1")][rk]) for s in sseqs])
            c1r = np.array([float(by[(s, "C1_BA_D1")][rk]) for s in sseqs])
            c2r = np.array([float(by[(s, "C2_ORIG_CLUSTER")][rk]) for s in sseqs])
            c3r = np.array([float(by[(s, "C3_BA_CLUSTER")][rk]) for s in sseqs])

            effects_t = {
                "d_BA_main": 0.5 * ((c1 - c0) + (c3 - c2)),
                "d_G_main": 0.5 * ((c2 - c0) + (c3 - c1)),
                "d_BA_given_D1": c1 - c0,
                "d_BA_given_G": c3 - c2,
                "d_G_given_Orig": c2 - c0,
                "d_G_given_BA": c3 - c1,
                "d_int": (c3 - c2) - (c1 - c0),
            }
            effects_r = {
                "d_BA_main": 0.5 * ((c1r - c0r) + (c3r - c2r)),
                "d_G_main": 0.5 * ((c2r - c0r) + (c3r - c1r)),
                "d_BA_given_D1": c1r - c0r,
                "d_BA_given_G": c3r - c2r,
                "d_G_given_Orig": c2r - c0r,
                "d_G_given_BA": c3r - c1r,
                "d_int": (c3r - c2r) - (c1r - c0r),
            }
            for ename in effects_t:
                dt = effects_t[ename]
                dr = effects_r[ename]
                lo_t, hi_t = _paired_bootstrap_ci(dt)
                lo_r, hi_r = _paired_bootstrap_ci(dr)
                # Leave-one-sequence-out range of mean
                if len(sseqs) > 1:
                    loo_means = [float(np.mean(np.delete(dt, i))) for i in range(len(sseqs))]
                    loo_min, loo_max = min(loo_means), max(loo_means)
                else:
                    loo_min = loo_max = float(dt[0])
                fact_rows.append({
                    "subset": sname, "stage": stage, "effect": ename, "n": len(sseqs),
                    "mean_t_cm": round(float(np.mean(dt)), 3),
                    "med_t_cm": round(float(np.median(dt)), 3),
                    "ci95_lo_t_cm": round(lo_t, 3), "ci95_hi_t_cm": round(hi_t, 3),
                    "wilcoxon_p_t": round(_wilcoxon_p(dt), 5),
                    "n_improved_t": int(np.sum(dt < -0.05)),
                    "n_worsened_t": int(np.sum(dt > 0.05)),
                    "n_tie_t": int(np.sum(np.abs(dt) <= 0.05)),
                    "looso_min_mean_t_cm": round(loo_min, 3),
                    "looso_max_mean_t_cm": round(loo_max, 3),
                    "mean_r_deg": round(float(np.mean(dr)), 4),
                    "med_r_deg": round(float(np.median(dr)), 4),
                    "ci95_lo_r_deg": round(lo_r, 4), "ci95_hi_r_deg": round(hi_r, 4),
                    "wilcoxon_p_r": round(_wilcoxon_p(dr), 5),
                })

    # Per-sequence paired comparison
    for s in ALL_SEQS:
        c0 = by[(s, "C0_ORIG_D1")]
        c1 = by[(s, "C1_BA_D1")]
        c2 = by[(s, "C2_ORIG_CLUSTER")]
        c3 = by[(s, "C3_BA_CLUSTER")]
        for stage, tk, rk in [("C3", "c3_t_cm", "c3_r_deg"), ("DT6", "dt_t_cm", "dt_r_deg")]:
            v0, v1, v2, v3 = float(c0[tk]), float(c1[tk]), float(c2[tk]), float(c3[tk])
            r0, r1, r2, r3 = float(c0[rk]), float(c1[rk]), float(c2[rk]), float(c3[rk])
            pair_rows.append({
                "seq": s, "stage": stage,
                "C0_t_cm": v0, "C1_t_cm": v1, "C2_t_cm": v2, "C3_t_cm": v3,
                "d_BA_given_D1_t": round(v1 - v0, 2),
                "d_BA_given_G_t": round(v3 - v2, 2),
                "d_G_given_Orig_t": round(v2 - v0, 2),
                "d_G_given_BA_t": round(v3 - v1, 2),
                "d_int_t": round((v3 - v2) - (v1 - v0), 2),
                "C0_r_deg": r0, "C1_r_deg": r1, "C2_r_deg": r2, "C3_r_deg": r3,
                "d_BA_given_D1_r": round(r1 - r0, 3),
                "d_G_given_Orig_r": round(r2 - r0, 3),
                "d_int_r": round((r3 - r2) - (r1 - r0), 3),
            })

    # Runtime summary
    rt_summary: dict[str, Any] = {}
    for cname in COND_NAMES:
        rr = [r for r in rt_rows if r["cond"] == cname]
        rt_summary[cname] = {
            "total_with_ba_sum_s": round(sum(float(r["total_with_ba_s"]) for r in rr), 2),
            "total_with_ba_mean_s": round(float(np.mean([float(r["total_with_ba_s"]) for r in rr])), 2),
            "calib_only_sum_s": round(sum(float(r["calib_only_s"]) for r in rr), 2),
            "max_peak_rss_mb": round(max(float(r["peak_rss_mb"]) for r in rr), 2),
        }

    return fact_rows, pair_rows, {"subsets": summary_subsets, "runtime": rt_summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ALL11_CACHE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_EXP103)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    cal_all, trace_all, clinfo_all, rt_all = [], [], [], []
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            res = run_seq(s, args.cache_dir)
            cal_all.extend(res["cal_rows"])
            trace_all.extend(res["trace_rows"])
            clinfo_all.extend(res["clinfo_rows"])
            rt_all.extend(res["rt_rows"])
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, args.cache_dir) for s in args.seqs]
            for fut in cf.as_completed(futs):
                res = fut.result()
                cal_all.extend(res["cal_rows"])
                trace_all.extend(res["trace_rows"])
                clinfo_all.extend(res["clinfo_rows"])
                rt_all.extend(res["rt_rows"])

    cord = {c: i for i, c in enumerate(COND_NAMES)}
    cal_all.sort(key=lambda r: (r["seq"], cord[r["cond"]]))
    trace_all.sort(key=lambda r: (r["seq"], cord[r["cond"]], r["iter"]))
    clinfo_all.sort(key=lambda r: (r["seq"], cord[r["cond"]], str(r["iter"]), str(r["matrix"]), str(r["dir_idx"])))
    rt_all.sort(key=lambda r: (r["seq"], cord[r["cond"]]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "exp103_calibration_per_seq.csv", cal_all)
    write_csv(args.out_dir / "exp103_stage_trace.csv", trace_all)
    write_csv(args.out_dir / "exp103_cluster_information.csv", clinfo_all)
    write_csv(args.out_dir / "exp103_runtime.csv", rt_all)

    if len(args.seqs) == 11:
        fact_rows, pair_rows, stats_obj = compute_stats(cal_all, rt_all)
        write_csv(args.out_dir / "exp103_factorial_effects.csv", fact_rows)
        write_csv(args.out_dir / "exp103_paired_comparison.csv", pair_rows)
        stats_obj["elapsed_s"] = round(time.time() - t0, 2)
        (args.out_dir / "exp103_summary.json").write_text(json.dumps(stats_obj, indent=2, default=json_default))
        print("\n=== SPADE-EXP-103 All-11 Summary (DT6 cm) ===", flush=True)
        for cname in COND_NAMES:
            a = stats_obj["subsets"]["All 11"][cname]
            nh = stats_obj["subsets"]["Non-Hwy 10"][cname]
            n9 = stats_obj["subsets"]["Normal 9"][cname]
            print(
                f"  {cname:16s}: All11={a['dt_mean_cm']:.2f}/{a['dt_med_cm']:.2f}cm (R={a['dt_r_mean_deg']:.3f}°, <5:{a['t_lt5']}/11, <10:{a['t_lt10']}/11) | "
                f"NonHwy10={nh['dt_mean_cm']:.2f} | Norm9={n9['dt_mean_cm']:.2f}",
                flush=True,
            )
    print(f"[EXP-103] Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
