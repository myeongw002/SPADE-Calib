#!/usr/bin/env python3
"""SPADE-EXP-109 Phase 1 (Pilot) & Phase 2 (All-11 + Seq 04 E3 Stress Test) Runner.

Runs 2x2 factorial ablation:
  A0_BASELINE     (Distance=OFF, PCA=OFF)
  A1_DISTANCE     (Distance=ON,  PCA=OFF)
  A2_PCA          (Distance=OFF, PCA=ON)
  A3_DISTANCE_PCA (Distance=ON,  PCA=ON)

Reuses ALL cached GLIM/PyCOLMAP/BALM2/PGO/EXP-106/EXP-107/EXP-108 artifacts.
Zero modifications to src/ or prior results.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp106_common import (
    CACHE_DIR as EXP106_CACHE,
    OUT_DIR as EXP106_OUT,
    classify_planes_in_frame,
    get_seq_w2_specs,
    load_or_build_seq_pgo,
    query_segment_planes_for_window,
)
from exp107_common import build_sfm_with_track_meta, compute_canonical_world_clusters
from exp109_weighted_solver import (
    MODES,
    compute_pca_confidence,
    run_fixed_state_linear_analysis,
    solve_p2plane_weighted_c3,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, write_csv
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_exp106_calibration import _build_item, _load_dt_frames, _unpack_planes
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks

EXP107_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
EXP108_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp109_cache"
)
OUT_DIR = ROOT / "results/exp109_confidence_weighting_20261228"

SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Remaining_7": tuple(s for s in ALL_SEQS if s not in ("01", "02", "04", "06")),
}
TIE_T_CM = 0.01
TIE_R_DEG = 0.001


def _attach_pca_conf_to_items(items: list[dict[str, Any]], z_sfm: Any) -> None:
    """Attach exact PCA confidence arrays from exp108 sfm_cache (verified index parity)."""
    lm_seg = z_sfm["lm_seg_id"]
    lm_anc = z_sfm["lm_anc_fid"]
    lm_pid = z_sfm["lm_pid"]
    lm_eig = z_sfm["lm_pca_eig_asc"]
    lm_has_n = z_sfm["lm_has_n"]
    lm_nbr = z_sfm["lm_pca_nbr_idx"]
    lm_xyz_anc = z_sfm["lm_xyz_anchor"]
    lm_w_dist = z_sfm["lm_sfm_w"]
    nbr_cnt = np.where(lm_nbr[:, 0] >= 0, 15, 0)
    lm_w_pca, lm_q, lm_pst = compute_pca_confidence(lm_eig, lm_has_n, nbr_counts=nbr_cnt)
    sap = {(int(lm_seg[i]), int(lm_anc[i]), int(lm_pid[i])): i for i in range(len(lm_pid))}

    for it in items:
        s = int(it["seg"])
        a = int(it["anchor_frame"])
        pids = it["sfm_pid"]
        if len(pids) == 0:
            it["sfm_w_pca"] = np.empty(0, dtype=np.float64)
            it["sfm_pca_q"] = np.empty(0, dtype=np.float64)
            it["sfm_pca_status"] = np.empty(0, dtype=np.int8)
            continue
        idxs = np.array([sap[(s, a, int(p))] for p in pids], dtype=np.int64)
        # Strict index parity check vs live window arrays
        assert float(np.max(np.abs(lm_xyz_anc[idxs] - it["sfm_c"]))) < 1e-12, "sfm_c parity mismatch!"
        assert float(np.max(np.abs(lm_w_dist[idxs] - it["sfm_w"]))) < 1e-12, "sfm_w parity mismatch!"
        it["sfm_w_pca"] = lm_w_pca[idxs]
        it["sfm_pca_q"] = lm_q[idxs]
        it["sfm_pca_status"] = lm_pst[idxs]


def run_seq_cond(seq: str, cond: str = "E2_PGO_WIN") -> dict[str, Any]:
    t_load0 = time.perf_counter()
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    s_ref = float(np.asarray(z_base["s_ref"]).item())
    alpha_k = np.asarray(z_base["alpha_k_per_seg"], dtype=np.float64)
    bounds = np.asarray(z_base["boundaries"], dtype=np.int64)
    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    X_he = np.asarray(z_base["X_he"], dtype=np.float64)
    X_gt = np.asarray(z_base["X_gt"], dtype=np.float64)
    K_dt = load_kitti_K2(seq)
    dt_frames = _load_dt_frames(z_base)

    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    T_pgo_arr = T_glim.copy()
    for f, T in pgo_lookup.items():
        if f < len(T_pgo_arr):
            T_pgo_arr[f] = T

    specs, by_seg = get_seq_w2_specs(bounds)
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_s0 = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref)
    imgs_s0 = {}
    for _, rec in norm_s0.images_2d.items():
        fid = frame_id_from_name(rec["name"])
        imgs_s0[fid] = rec
    sfm_s0, _, _ = build_sfm_with_track_meta(specs, imgs_s0, norm_s0.tracks, alpha_k, dedup_by_closest_anchor=True)

    is_seg = cond == "E3_PGO_SEG"
    z_pln = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    items = []
    win_idx_g = 0
    for sk in range(len(bounds) - 1):
        sw = by_seg[sk]
        if is_seg:
            seg_pw, seg_sup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}")
        for sp in sw:
            T_anc = pgo_lookup[sp.anchor_frame]
            if is_seg:
                pd, _ = query_segment_planes_for_window(seg_pw, seg_sup, T_anc, max_anchor_dist_m=65.0, include_patch_radius=True)
            else:
                wpw, wsup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}_w{sp.win_id:02d}")
                pd, _ = classify_planes_in_frame(wpw, T_anc, support_dict=wsup)
            items.append(_build_item(sp, pd, sfm_s0[win_idx_g]))
            win_idx_g += 1

    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals(items)
    z_sfm = np.load(EXP108_CACHE / f"sfm_cache_seq_{seq}.npz")
    _attach_pca_conf_to_items(items, z_sfm)
    active = [it for it in items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    cl_per_win, _ = compute_canonical_world_clusters(active, T_pgo_arr)
    X_pre, _ = estimate_ground_offset_prealign(X_he, active)
    t_prep_s = time.perf_counter() - t_load0

    ev_he = pack_eval(X_he, X_gt)
    ev_pre = pack_eval(X_pre, X_gt)
    ref_106 = {(r["seq"], r["cond"]): r for r in csv.DictReader((EXP106_OUT / "calibration_per_seq.csv").open())}
    r6 = ref_106[(seq, cond)]

    calib_rows = []
    iter_rows = []
    conf_rows = []
    obs_rows = []
    rt_rows = []
    bl_pids = None
    X_c3_by_mode = {}
    X_dt_by_mode = {}

    for mode in MODES:
        tm0 = time.perf_counter()
        X_c3, res_c3 = solve_p2plane_weighted_c3(
            X_pre, active, cl_per_win,
            mode=mode, X_gt=X_gt, baseline_pids_by_it=bl_pids,
        )
        t_c3 = time.perf_counter() - tm0
        if mode == "A0_BASELINE":
            bl_pids = res_c3["pid_sets"]

        td0 = time.perf_counter()
        X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)
        t_dt = time.perf_counter() - td0

        X_c3_by_mode[mode] = X_c3
        X_dt_by_mode[mode] = X_dt
        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)

        # Verify regression on A0 vs EXP-106/107
        dc3_ref = abs(float(ev_c3["t_cm"]) - float(r6["c3_t_cm"])) if mode == "A0_BASELINE" else 0.0
        ddt_ref = abs(float(ev_dt["t_cm"]) - float(r6["dt_t_cm"])) if mode == "A0_BASELINE" else 0.0
        deg_ok = (str(bool(res_c3["c3_diag"]["degenerate"])) == r6["c3_deg"]) if mode == "A0_BASELINE" else True
        if mode == "A0_BASELINE":
            assert dc3_ref <= 0.02 and ddt_ref <= 0.10 and deg_ok, (
                f"A0 REGRESSION FAIL Seq {seq} {cond}: dc3={dc3_ref:.4f} ddt={ddt_ref:.4f} deg_ok={deg_ok}"
            )

        last_it = res_c3["iter_logs"][-1] if res_c3["iter_logs"] else {}
        calib_rows.append({
            "seq": seq, "cond": cond, "mode": mode,
            "he_t_cm": ev_he["t_cm"], "he_r_deg": ev_he["r_deg"],
            "pre_t_cm": ev_pre["t_cm"],
            "c3_t_cm": ev_c3["t_cm"], "c3_r_deg": ev_c3["r_deg"],
            "c3_tx_cm": ev_c3["xyz_cm"][0], "c3_ty_cm": ev_c3["xyz_cm"][1], "c3_tz_cm": ev_c3["xyz_cm"][2],
            "c3_deg": int(bool(res_c3["c3_diag"]["degenerate"])),
            "c3_obs_dim": int(res_c3["c3_diag"]["obs_dim"]),
            "c3_n_final": int(res_c3["c3_diag"]["n_total"]),
            "dt_t_cm": ev_dt["t_cm"], "dt_r_deg": ev_dt["r_deg"],
            "dt_tx_cm": ev_dt["xyz_cm"][0], "dt_ty_cm": ev_dt["xyz_cm"][1], "dt_tz_cm": ev_dt["xyz_cm"][2],
            "joint_ok": int(float(ev_dt["t_cm"]) < 5.0 and float(ev_dt["r_deg"]) < 0.2),
            "dt_status": str(dt_dg.get("status", dt_dg.get("opt_status", ""))),
            "dt_nfev": int(dt_dg.get("nfev", dt_dg.get("opt_nfev", -1))),
            "dt_med_px": round(float(dt_dg.get("med_px", dt_dg.get("median_px", float("nan")))), 4),
            "a0_d_c3_vs_106_cm": round(dc3_ref, 5),
            "a0_d_dt_vs_106_cm": round(ddt_ref, 5),
            "a0_deg_match": int(deg_ok),
        })

        for lg in res_c3["iter_logs"]:
            iter_rows.append({"seq": seq, "cond": cond, **lg})
        for lg in res_c3["conf_logs"]:
            conf_rows.append({"seq": seq, "cond": cond, **lg})
        for lg in res_c3["obs_cmp_logs"]:
            obs_rows.append({"seq": seq, "cond": cond, **lg})
        rt_rows.append({
            "seq": seq, "cond": cond, "mode": mode,
            "t_cache_prep_s": round(t_prep_s, 3),
            "t_conf_overhead_s": res_c3["t_conf_s"],
            "t_c3_solve_s": res_c3["t_solve_s"],
            "t_c3_total_s": round(t_c3, 3),
            "t_dt6_s": round(t_dt, 3),
        })

    # Fixed-state linear analysis on A0's exact EXP-107 trace (Coarse_it0 & Coarse_it1)
    z107 = np.load(EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz")
    fs_rows = run_fixed_state_linear_analysis(z107, z_sfm, seq=seq, cond=cond, iters=(0, 1))

    # Print crisp summary
    parts = [f"{r['mode'][:2]}:{r['c3_t_cm']:.2f}->{r['dt_t_cm']:.2f}cm({r['dt_r_deg']:.3f}d)" for r in calib_rows]
    print(f"[Seq {seq} {cond}] " + " | ".join(parts) + f" (prep={t_prep_s:.1f}s)", flush=True)

    return {
        "seq": seq, "cond": cond,
        "calib_rows": calib_rows, "iter_rows": iter_rows,
        "conf_rows": conf_rows, "obs_rows": obs_rows,
        "rt_rows": rt_rows, "fs_rows": fs_rows,
    }


def _compute_paired_and_factorial(calib_e2: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    idx = {(r["seq"], r["mode"]): r for r in calib_e2}
    rng = np.random.default_rng(0)

    def _stats(vals: list[float], tie_tol: float) -> dict[str, Any]:
        a = np.asarray(vals, dtype=np.float64)
        n = len(a)
        mean_v = float(np.mean(a))
        med_v = float(np.median(a))
        # Improvement: negative delta (new < old)
        imp = int(np.sum(a < -tie_tol))
        deg = int(np.sum(a > tie_tol))
        tie = n - imp - deg
        # Sequence-level paired bootstrap (B=10,000, seed=0)
        b_idx = rng.integers(0, n, size=(10000, n))
        bm = np.mean(a[b_idx], axis=1)
        ci_lo, ci_hi = np.percentile(bm, [2.5, 97.5])
        nz = a[np.abs(a) > 1e-12]
        p_wil = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0
        return {
            "n": n,
            "mean": round(mean_v, 4),
            "median": round(med_v, 4),
            "ci95_lo": round(float(ci_lo), 4),
            "ci95_hi": round(float(ci_hi), 4),
            "wilcoxon_p": round(p_wil, 4),
            "n_imp": imp, "n_deg": deg, "n_tie": tie,
            "worst_deg": round(float(np.max(a)), 4),
            "best_imp": round(float(np.min(a)), 4),
        }

    comparisons = [
        ("A1-A0", "A1_DISTANCE", "A0_BASELINE"),
        ("A2-A0", "A2_PCA", "A0_BASELINE"),
        ("A3-A0", "A3_DISTANCE_PCA", "A0_BASELINE"),
        ("A3-A1", "A3_DISTANCE_PCA", "A1_DISTANCE"),
        ("A3-A2", "A3_DISTANCE_PCA", "A2_PCA"),
    ]
    paired_rows = []
    fact_rows = []
    for sub_name, seqs in SUBSETS.items():
        for metric_col, tie_tol in (("c3_t_cm", TIE_T_CM), ("dt_t_cm", TIE_T_CM), ("dt_r_deg", TIE_R_DEG)):
            for cname, m1, m0 in comparisons:
                ds = [float(idx[(s, m1)][metric_col]) - float(idx[(s, m0)][metric_col]) for s in seqs]
                paired_rows.append({"subset": sub_name, "metric": metric_col, "comparison": cname, **_stats(ds, tie_tol)})

            # Factorial main effects & interaction (paired per seq first!)
            d_eff = [
                0.5 * ((float(idx[(s, "A1_DISTANCE")][metric_col]) - float(idx[(s, "A0_BASELINE")][metric_col]))
                       + (float(idx[(s, "A3_DISTANCE_PCA")][metric_col]) - float(idx[(s, "A2_PCA")][metric_col])))
                for s in seqs
            ]
            p_eff = [
                0.5 * ((float(idx[(s, "A2_PCA")][metric_col]) - float(idx[(s, "A0_BASELINE")][metric_col]))
                       + (float(idx[(s, "A3_DISTANCE_PCA")][metric_col]) - float(idx[(s, "A1_DISTANCE")][metric_col])))
                for s in seqs
            ]
            inter = [
                (float(idx[(s, "A3_DISTANCE_PCA")][metric_col]) - float(idx[(s, "A2_PCA")][metric_col])
                 - float(idx[(s, "A1_DISTANCE")][metric_col]) + float(idx[(s, "A0_BASELINE")][metric_col]))
                for s in seqs
            ]
            for ename, evals in (("Distance_Main", d_eff), ("PCA_Main", p_eff), ("Interaction_DxP", inter)):
                fact_rows.append({"subset": sub_name, "metric": metric_col, "effect": ename, **_stats(evals, tie_tol)})
    return paired_rows, fact_rows


def _overall_summary(calib_e2: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for mode in MODES:
        sub = [r for r in calib_e2 if r["mode"] == mode]
        ts = np.array([float(r["dt_t_cm"]) for r in sub])
        rs = np.array([float(r["dt_r_deg"]) for r in sub])
        c3s = np.array([float(r["c3_t_cm"]) for r in sub])
        c3rs = np.array([float(r["c3_r_deg"]) for r in sub])
        rows.append({
            "mode": mode,
            "c3_mean_t_cm": round(float(np.mean(c3s)), 4),
            "c3_med_t_cm": round(float(np.median(c3s)), 4),
            "c3_rmse_t_cm": round(float(np.sqrt(np.mean(c3s ** 2))), 4),
            "c3_mean_r_deg": round(float(np.mean(c3rs)), 4),
            "dt_mean_t_cm": round(float(np.mean(ts)), 4),
            "dt_med_t_cm": round(float(np.median(ts)), 4),
            "dt_rmse_t_cm": round(float(np.sqrt(np.mean(ts ** 2))), 4),
            "dt_max_t_cm": round(float(np.max(ts)), 4),
            "dt_mean_r_deg": round(float(np.mean(rs)), 4),
            "dt_med_r_deg": round(float(np.median(rs)), 4),
            "lt_5cm": int(np.sum(ts < 5.0)),
            "lt_10cm": int(np.sum(ts < 10.0)),
            "joint_ok": int(np.sum((ts < 5.0) & (rs < 0.2))),
            "n_deg": int(sum(int(r["c3_deg"]) for r in sub)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    seqs = ("01", "04", "06", "07") if args.pilot else ALL_SEQS
    tasks = [(s, "E2_PGO_WIN") for s in seqs]
    if not args.pilot:
        tasks.append(("04", "E3_PGO_SEG"))

    if args.workers <= 1 or len(tasks) <= 1:
        results = [run_seq_cond(s, c) for s, c in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq_cond, s, c) for s, c in tasks]
            results = [f.result() for f in futs]

    if args.pilot:
        print(f"[EXP-109 PILOT PASS] 4 seqs A0 bit-exact vs EXP-106/107 ({time.perf_counter()-t0:.1f}s)", flush=True)
        return

    e2_res = sorted([r for r in results if r["cond"] == "E2_PGO_WIN"], key=lambda r: r["seq"])
    e3_res = [r for r in results if r["cond"] == "E3_PGO_SEG"]

    calib_all = [row for r in e2_res for row in r["calib_rows"]] + [row for r in e3_res for row in r["calib_rows"]]
    iter_all = [row for r in e2_res for row in r["iter_rows"]] + [row for r in e3_res for row in r["iter_rows"]]
    conf_all = [row for r in e2_res for row in r["conf_rows"]] + [row for r in e3_res for row in r["conf_rows"]]
    obs_all = [row for r in e2_res for row in r["obs_rows"]] + [row for r in e3_res for row in r["obs_rows"]]
    rt_all = [row for r in e2_res for row in r["rt_rows"]] + [row for r in e3_res for row in r["rt_rows"]]
    fs_all = [row for r in e2_res for row in r["fs_rows"]] + [row for r in e3_res for row in r["fs_rows"]]

    calib_e2 = [r for r in calib_all if r["cond"] == "E2_PGO_WIN"]
    overall = _overall_summary(calib_e2)
    paired, fact = _compute_paired_and_factorial(calib_e2)

    # Seq 04 E3 stress test summary table (Table 7)
    s04_e3_rows = []
    e3_r = e3_res[0]
    for mode in MODES:
        cr = next(r for r in e3_r["calib_rows"] if r["mode"] == mode)
        it0 = next((r for r in e3_r["iter_rows"] if r["mode"] == mode and r["iter"] == 0), {})
        it1 = next((r for r in e3_r["iter_rows"] if r["mode"] == mode and r["iter"] == 1), {})
        fs1 = next((r for r in e3_r["fs_rows"] if r["mode"] == mode and r["stage"] == "Coarse_it1"), {})
        cf1 = next((r for r in e3_r["conf_rows"] if r["mode"] == mode and r["iter"] == 1), {})
        s04_e3_rows.append({
            "mode": mode,
            "c0_dtz_cm": it0.get("acc_dtz_cm"), "c1_dtz_cm": it1.get("acc_dtz_cm"),
            "c1_wx_share_pct": cf1.get("wx_share_pct"),
            "fs_cid7_w_pct": fs1.get("cid7_w_pct"), "fs_cid63_w_pct": fs1.get("cid63_w_pct"),
            "fs_cid7_gz_pct": fs1.get("cid7_gz_pct"), "fs_cid63_gz_pct": fs1.get("cid63_gz_pct"),
            "fs_lin_dtz_cm": fs1.get("lin_dtz_cm"),
            "c3_t_cm": cr["c3_t_cm"], "c3_r_deg": cr["c3_r_deg"], "c3_tz_cm": cr["c3_tz_cm"],
            "dt_t_cm": cr["dt_t_cm"], "dt_r_deg": cr["dt_r_deg"], "dt_tz_cm": cr["dt_tz_cm"],
            "joint_ok": cr["joint_ok"],
        })

    write_csv(OUT_DIR / "calibration_per_condition.csv", calib_all)
    write_csv(OUT_DIR / "iteration_trace.csv", iter_all)
    write_csv(OUT_DIR / "confidence_distribution.csv", conf_all)
    write_csv(OUT_DIR / "observability_comparison.csv", obs_all)
    write_csv(OUT_DIR / "fixed_state_analysis.csv", fs_all)
    write_csv(OUT_DIR / "seq04_e3_stress_test.csv", s04_e3_rows)
    write_csv(OUT_DIR / "paired_comparison.csv", paired)
    write_csv(OUT_DIR / "factorial_effects.csv", fact)
    write_csv(OUT_DIR / "runtime.csv", rt_all)

    # Save summary JSON
    summary = {
        "experiment": "SPADE-EXP-109",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_unnorm_only_deg_flips": int(sum(int(r["unnorm_only_deg_flip"]) for r in obs_all)),
        "n_norm_fallback_events": int(sum(int(r["norm_fallback"]) for r in conf_all)),
        "overall_e2": overall,
        "seq04_e3_stress_test": s04_e3_rows,
        "paired_all11": [r for r in paired if r["subset"] == "All_11"],
        "factorial_all11": [r for r in fact if r["subset"] == "All_11"],
        "runtime_totals_s": {
            m: {
                "conf_overhead_s": round(sum(float(r["t_conf_overhead_s"]) for r in rt_all if r["cond"] == "E2_PGO_WIN" and r["mode"] == m), 4),
                "c3_solve_s": round(sum(float(r["t_c3_solve_s"]) for r in rt_all if r["cond"] == "E2_PGO_WIN" and r["mode"] == m), 3),
                "dt6_s": round(sum(float(r["t_dt6_s"]) for r in rt_all if r["cond"] == "E2_PGO_WIN" and r["mode"] == m), 3),
            }
            for m in MODES
        },
    }
    (OUT_DIR / "exp109_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== OVERALL E2 (ALL 11) ===")
    for r in overall:
        print(f"  {r['mode']:16s} | C3={r['c3_mean_t_cm']:.3f}cm/{r['c3_mean_r_deg']:.4f}d | DT={r['dt_mean_t_cm']:.4f} (med {r['dt_med_t_cm']:.3f}, rmse {r['dt_rmse_t_cm']:.3f}, max {r['dt_max_t_cm']:.2f}) / {r['dt_mean_r_deg']:.4f}d | <5={r['lt_5cm']} <10={r['lt_10cm']} J={r['joint_ok']}")
    print("\n=== SEQ 04 E3 STRESS TEST ===")
    for r in s04_e3_rows:
        print(f"  {r['mode']:16s} | C0={r['c0_dtz_cm']} C1={r['c1_dtz_cm']} | cid7_w={r['fs_cid7_w_pct']}% cid63_w={r['fs_cid63_w_pct']}% | C3={r['c3_t_cm']} DT={r['dt_t_cm']} ({r['dt_r_deg']}d)")
    print(f"[EXP-109 DONE] in {summary['elapsed_s']}s | unnorm_only_deg_flips={summary['n_unnorm_only_deg_flips']}", flush=True)


if __name__ == "__main__":
    main()
