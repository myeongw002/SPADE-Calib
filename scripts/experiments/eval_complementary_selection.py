#!/usr/bin/env python3
"""Evaluate selected 24-frame DT sets with the exact frozen Stage-2 DT refinement.

Only loads DT maps for the selected 24 frames per method (tiny memory, super fast).
GT extrinsics (``calib.txt``) are loaded STRICTLY at the final evaluation step,
never passed into feature extraction, information matrices, selectors, or solvers.

Saves clean CSV + JSON outputs into:
  - results/complementary_scene_selection_20261221/geometry_selection/
  - results/complementary_scene_selection_20261221/complementary_selection/
  - results/complementary_scene_selection_20261221/robustness/
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed
from eval_p1_ablation_all11 import solve_dt_refine_v2
from run_balm2_p2plane_calib import KITTI
from spade_calib.evaluation.kitti import evaluate_camera_lidar, kitti_gt_camera_lidar
from spade_calib.selection.complementary_selection import (
    compute_edge_and_dt_map,
    extract_lidar_depth_disc_points,
)

DEFAULT_CFG = ROOT / "results/complementary_scene_selection_20261221/configs/experiment_config.json"
DEFAULT_CACHE = ROOT / "outputs/complementary_scene_selection_cache"
DEFAULT_OUT = ROOT / "results/complementary_scene_selection_20261221"

GEOM_METHODS = (
    "D0_LEGACY",
    "G0_EDGE_COUNT",
    "G1_GEOMETRY_DIVERSITY",
    "G2_DT_DOPT",
    "G3_DT_EOPT",
    "G0_EDGE_COUNT_NMS",
    "G2_DT_DOPT_NMS",
    "G3_DT_EOPT_NMS",
)
COMP_METHODS = (
    "D0_LEGACY",
    "SEL_C0_COMP_EOPT",
    "SEL_C1_COMP_DOPT",
    "SEL_C2_WEAK_DIRECTION",
    "SEL_C3_COMP_UNUSED",
    "SEL_C4_COMP_ALL",
    "SEL_C5_COMP_MIXED",
    "SEL_C0_COMP_EOPT_NMS",
    "SEL_C1_COMP_DOPT_NMS",
    "SEL_C2_WEAK_DIR_NMS",
    "SEL_C3_COMP_UNUSED_NMS",
    "SEL_C0_COMP_EOPT_a0.1",
    "SEL_C0_COMP_EOPT_a10",
    "SEL_C1_COMP_DOPT_a0.1",
    "SEL_C1_COMP_DOPT_a10",
    "SEL_C0_COMP_EOPT_JACB",
)
ROB_METHODS = ("R0_SINGLE", "R1_GEOMETRY_ONLY", "R2_MULTIHYPOTHESIS", "R3_CONFIDENCE")


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _load_dt_frame(
    fid: int,
    lidar_dir: Path,
    img_dir: Path,
    *,
    max_pts: int = 600,
    max_adj_deg: float = 1.5,
) -> dict | None:
    bin_p = lidar_dir / f"{fid:06d}.bin"
    img_p = img_dir / f"{fid:06d}.png"
    if not bin_p.is_file() or not img_p.is_file():
        return None
    gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    H, W = gray.shape
    _, dt_map, _ = compute_edge_and_dt_map(gray, need_labels=False)
    pts, _ = extract_lidar_depth_disc_points(bin_p, max_pts=max_pts, max_adj_deg=max_adj_deg)
    if len(pts) < 20:
        return None
    return dict(frame=int(fid), pts=pts, dt=dt_map, H=H, W=W)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _subset_summary(rows: list[dict], methods: list[str], subsets: dict[str, list[str]]) -> dict:
    out: dict = {}
    for sub_name, sub_seqs in subsets.items():
        present = [s for s in sub_seqs if any(r["seq"] == s for r in rows)]
        if not present:
            continue
        out[sub_name] = {}
        for m in methods:
            m_rows = [r for r in rows if r["method"] == m and r["seq"] in present]
            if not m_rows:
                continue
            ts = np.array([r["t_cm"] for r in m_rows], dtype=np.float64)
            rs = np.array([r["r_deg"] for r in m_rows], dtype=np.float64)
            out[sub_name][m] = {
                "n": len(m_rows),
                "mean_t_cm": round(float(np.mean(ts)), 2),
                "median_t_cm": round(float(np.median(ts)), 2),
                "max_t_cm": round(float(np.max(ts)), 2),
                "mean_r_deg": round(float(np.mean(rs)), 3),
                "median_r_deg": round(float(np.median(rs)), 3),
                "lt_5cm": int(np.sum(ts < 5.0)),
                "lt_10cm": int(np.sum(ts < 10.0)),
            }
    return out


def _safe_corr(x: list[float], y: list[float]) -> dict:
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n": len(x), "spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    sr, sp = spearmanr(x, y)
    pr, pp = pearsonr(x, y)
    return {
        "n": len(x),
        "spearman_r": round(float(sr), 4),
        "spearman_p": round(float(sp), 4),
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 4),
    }


def eval_seq(
    seq: str,
    cfg: dict,
    manifest_entry: dict,
    plan_data: dict,
    methods: list[str],
) -> tuple[list[dict], dict]:
    fb = cfg["frozen_baseline"][seq]
    deg_multi = bool(fb["deg_multi"])
    X_c3 = np.asarray(fb["C3_Multi"]["T_camera_lidar"], dtype=np.float64).copy()
    R_raw = X_c3[:3, :3]
    ortho_err_before = float(np.linalg.norm(R_raw.T @ R_raw - np.eye(3)))
    U_s, _, Vt_s = np.linalg.svd(R_raw)
    X_c3[:3, :3] = U_s @ np.diag([1.0, 1.0, float(np.linalg.det(U_s @ Vt_s))]) @ Vt_s
    ortho_err_after = float(np.linalg.norm(X_c3[:3, :3].T @ X_c3[:3, :3] - np.eye(3)))
    K = load_kitti_K2(seq)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"

    # Load ONLY the union of selected frames' DT maps across requested methods for this seq
    needed_fids: set[int] = set()
    for m in methods:
        if m in plan_data["plans"]:
            needed_fids.update(int(f) for f in plan_data["plans"][m]["selected_frame_ids"])

    t_load0 = time.time()
    frame_pool: dict[int, dict] = {}
    for fid in sorted(needed_fids):
        df = _load_dt_frame(
            fid, lidar_dir, img_dir,
            max_pts=int(cfg["dt_max_pts_per_frame"]),
            max_adj_deg=float(cfg["dt_max_adj_deg"]),
        )
        if df is not None:
            frame_pool[fid] = df
    load_s = time.time() - t_load0

    # Load GT strictly for final evaluation
    calib_p = KITTI / f"data_odometry_calib/sequences/{seq}/calib.txt"
    if not calib_p.is_file():
        calib_p = KITTI / f"data_odometry_calib/dataset/sequences/{seq}/calib.txt"
    xgt = kitti_gt_camera_lidar(calib_p, camera_index=2)

    seq_rows: list[dict] = []
    seq_full: dict = {
        "seq": seq,
        "deg_multi": deg_multi,
        "xc3_reorthogonalized_so3": True,
        "xc3_ortho_err_before_svd": ortho_err_before,
        "xc3_ortho_err_after_svd": ortho_err_after,
        "dt_load_union_s": round(load_s, 2),
        "methods": {},
    }
    c3_ev = evaluate_camera_lidar(X_c3, xgt)
    c3_t_cm = float(c3_ev["translation_error_total_m"] * 100.0)
    c3_r_deg = float(c3_ev["rotation_error_total_deg"])

    for m in methods:
        if m not in plan_data["plans"]:
            continue
        plan = plan_data["plans"][m]
        sel_fids = [int(f) for f in plan["selected_frame_ids"]]
        dt_frames = [frame_pool[f] for f in sel_fids if f in frame_pool]

        t_ref0 = time.time()
        if len(dt_frames) == 0:
            X_opt = X_c3.copy()
            diag = {"n_dt": 0, "med_dt_px": None, "oob_ratio": 0.0, "opt_success": False}
        elif deg_multi:
            X_opt, diag = solve_dt_rfixed(
                X_c3, dt_frames, K,
                f_scale_dt_px=float(cfg["dt_rfixed_f_scale_px"]),
                dt_gate_px=float(cfg["dt_rfixed_gate_px"]),
                oob_penalty=True,
            )
        else:
            X_opt, diag = solve_dt_refine_v2(
                X_c3, dt_frames, K,
                rot_prior_deg=None,
                f_scale_dt_px=float(cfg["dt_f_scale_px"]),
                dt_gate_px=float(cfg["dt_gate_px"]),
                oob_penalty=True,
            )
        refine_s = time.time() - t_ref0

        ev = evaluate_camera_lidar(X_opt, xgt)
        xyz = (X_opt[:3, 3] - xgt[:3, 3]) * 100.0
        t_cm = float(ev["translation_error_total_m"] * 100.0)
        r_deg = float(ev["rotation_error_total_deg"])
        ps = plan["summary"]
        preprocess_s = float(manifest_entry["preprocess_time_s"])
        select_s = float(plan.get("select_time_s", 0.0))

        row = {
            "seq": seq,
            "method": m,
            "deg_multi": deg_multi,
            "t_cm": round(t_cm, 2),
            "r_deg": round(r_deg, 3),
            "tx_cm": round(float(xyz[0]), 2),
            "ty_cm": round(float(xyz[1]), 2),
            "tz_cm": round(float(xyz[2]), 2),
            "c3_t_cm": round(c3_t_cm, 2),
            "delta_t_cm": round(t_cm - c3_t_cm, 2),
            "delta_r_deg": round(r_deg - c3_r_deg, 3),
            "n_candidates": int(plan["n_candidates"]),
            "n_selected": len(sel_fids),
            "n_loaded_dt": len(dt_frames),
            "n_active_residuals": int(diag.get("n_dt", 0)),
            "med_dt_px": diag.get("med_dt_px"),
            "oob_ratio": diag.get("oob_ratio", 0.0),
            "opt_success": bool(diag.get("opt_success", False)),
            "opt_status": diag.get("opt_status"),
            "shortfall": int(plan.get("shortfall", 0)),
            "frac_f_surface": ps["frac_f_surface"],
            "min_gap": ps["temporal"]["min_gap"],
            "median_gap": ps["temporal"]["median_gap"],
            "pred_dt_lam_min": ps["dt_only_eig_tm"][0],
            "pred_dt_logdet": ps["dt_only_logdet"],
            "pred_joint_lam_min": ps["joint_eig_tm"][0],
            "pred_joint_logdet": ps["joint_logdet"],
            "pred_joint_eff_rank": ps["joint_eff_rank"],
            "preprocess_time_s": round(preprocess_s, 2),
            "select_time_s": round(select_s, 4),
            "refine_time_s": round(refine_s, 3),
            "total_runtime_s": round(preprocess_s + select_s + refine_s, 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "cold_vs_warm": manifest_entry.get("cold_vs_warm", "unknown"),
        }
        seq_rows.append(row)
        seq_full["methods"][m] = {
            **row,
            "selected_orig_frame_ids": sel_fids,
            "T_camera_lidar": [[round(float(v), 6) for v in r_] for r_ in X_opt],
            "objective": plan.get("objective", ""),
            "fallback_note": plan.get("fallback_note", ""),
        }

    # Verify D0_LEGACY matches frozen D_MultiHE_Surf_DT
    d0_frozen = float(fb["D_MultiHE_Surf_DT"]["t_cm"])
    d0_row = next((r for r in seq_rows if r["method"] == "D0_LEGACY"), None)
    d0_diff = round(d0_row["t_cm"] - d0_frozen, 2) if d0_row else None
    print(f"\n=== EVAL KITTI {seq} (deg={deg_multi}, C3={c3_t_cm:.2f}cm, D0_vs_frozen={d0_diff:+.2f}cm, load={load_s:.1f}s) ===", flush=True)
    for r in seq_rows:
        print(
            f"  {r['method']:23s} | t={r['t_cm']:6.2f}cm ({r['delta_t_cm']:+6.2f}) | "
            f"r={r['r_deg']:.3f}d | res={r['n_active_residuals']:5d} | "
            f"f_s={r['frac_f_surface']:.2f} | lam_j={r['pred_joint_lam_min']:7.1f} | ref={r['refine_time_s']:.2f}s",
            flush=True,
        )
    # Free DT maps immediately
    frame_pool.clear()
    return seq_rows, seq_full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["01", "04", "06", "07", "09"])
    parser.add_argument("--cfg", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tag", type=str, default="all11")
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = json.load(f)
    with open(args.cache_dir / "latest_manifest.json") as f:
        manifest = json.load(f)

    geom_dir = args.out_dir / "geometry_selection"
    comp_dir = args.out_dir / "complementary_selection"
    rob_dir = args.out_dir / "robustness"
    for d in (geom_dir, comp_dir, rob_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_methods = list(dict.fromkeys(list(GEOM_METHODS) + list(COMP_METHODS) + list(ROB_METHODS)))
    all_rows: list[dict] = []
    full_json: dict = {
        "git_commit": get_git_commit(),
        "tag": args.tag,
        "seqs": args.seqs,
        "config_path": str(args.cfg),
        "methods": all_methods,
        "per_seq": {},
    }

    for seq in args.seqs:
        plan_path = comp_dir / f"seq_{seq}_selection_plans.json"
        with open(plan_path) as f:
            plan_data = json.load(f)
        rows, seq_full = eval_seq(seq, cfg, manifest[seq], plan_data, all_methods)
        all_rows.extend(rows)
        full_json["per_seq"][seq] = seq_full

    subsets = {
        "Pilot_5": cfg["pilot_seqs"],
        **cfg["subsets"],
    }

    # Partition rows into the 3 deliverable directories
    geom_rows = [r for r in all_rows if r["method"] in GEOM_METHODS]
    comp_rows = [r for r in all_rows if r["method"] in COMP_METHODS]
    rob_rows = [r for r in all_rows if r["method"] in ROB_METHODS]

    # Correlation diagnostics: predicted information vs actual error
    pred_vs_err = {}
    for m_group_name, g_rows in [("all_methods", all_rows), ("complementary", comp_rows)]:
        pred_vs_err[m_group_name] = {
            "joint_lam_min_vs_t_cm": _safe_corr([r["pred_joint_lam_min"] for r in g_rows], [r["t_cm"] for r in g_rows]),
            "joint_logdet_vs_t_cm": _safe_corr([r["pred_joint_logdet"] for r in g_rows], [r["t_cm"] for r in g_rows]),
            "dt_lam_min_vs_delta_t_cm": _safe_corr([r["pred_dt_lam_min"] for r in g_rows], [r["delta_t_cm"] for r in g_rows]),
            "joint_lam_min_vs_delta_t_cm": _safe_corr([r["pred_joint_lam_min"] for r in g_rows], [r["delta_t_cm"] for r in g_rows]),
        }

    # Write geometry_selection outputs
    _write_csv(geom_dir / f"geometry_selection_{args.tag}.csv", geom_rows)
    with open(geom_dir / f"geometry_selection_{args.tag}.json", "w") as f:
        json.dump({
            "git_commit": full_json["git_commit"],
            "tag": args.tag,
            "seqs": args.seqs,
            "summary": _subset_summary(geom_rows, list(GEOM_METHODS), subsets),
            "per_seq": {s: {m: v for m, v in d["methods"].items() if m in GEOM_METHODS} for s, d in full_json["per_seq"].items()},
        }, f, indent=2)

    # Write complementary_selection outputs
    _write_csv(comp_dir / f"complementary_selection_{args.tag}.csv", comp_rows)
    with open(comp_dir / f"complementary_selection_{args.tag}.json", "w") as f:
        json.dump({
            "git_commit": full_json["git_commit"],
            "tag": args.tag,
            "seqs": args.seqs,
            "summary": _subset_summary(comp_rows, list(COMP_METHODS), subsets),
            "predicted_vs_actual_corr": pred_vs_err,
            "per_seq": {s: {m: v for m, v in d["methods"].items() if m in COMP_METHODS} for s, d in full_json["per_seq"].items()},
        }, f, indent=2)

    # Write robustness outputs
    _write_csv(rob_dir / f"robustness_{args.tag}.csv", rob_rows)
    with open(rob_dir / f"robustness_{args.tag}.json", "w") as f:
        json.dump({
            "git_commit": full_json["git_commit"],
            "tag": args.tag,
            "seqs": args.seqs,
            "summary": _subset_summary(rob_rows, list(ROB_METHODS), subsets),
            "per_seq": {s: {m: v for m, v in d["methods"].items() if m in ROB_METHODS} for s, d in full_json["per_seq"].items()},
        }, f, indent=2)

    # Print crisp summary table
    print(f"\n==================== SUMMARY ({args.tag}) ====================", flush=True)
    for sub_name in ("Pilot_5", "All_11", "NonHwy_10", "Normal_9", "Urban_8", "Degenerate_2"):
        sub_sum = _subset_summary(all_rows, all_methods, {sub_name: subsets.get(sub_name, [])})
        if sub_name not in sub_sum:
            continue
        if len(set(subsets[sub_name]) & set(args.seqs)) < 2:
            continue
        print(f"\n--- {sub_name} ---", flush=True)
        for m in all_methods:
            if m not in sub_sum[sub_name]:
                continue
            sm = sub_sum[sub_name][m]
            print(
                f"  {m:23s} | n={sm['n']:2d} | MEAN={sm['mean_t_cm']:6.2f}cm med={sm['median_t_cm']:5.2f}cm "
                f"max={sm['max_t_cm']:6.2f}cm | r={sm['mean_r_deg']:.3f}d | <5={sm['lt_5cm']}/{sm['n']} <10={sm['lt_10cm']}/{sm['n']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
