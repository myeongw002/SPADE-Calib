#!/usr/bin/env python3
"""SPADE-EXP-106 Phase 5: 2x2 Factorial Extrinsic Calibration Evaluation (KITTI 00-10).

Conditions (all using IDENTICAL S0_GLIM scale/HE, GndPre, Two-stage C3 + D1 DegGuard B0,
Always 6-DoF DT rot_prior_deg=None oob_penalty=True, ZERO GT in solvers):
  - E0_GLIM_WIN : GLIM64 poses + Overlapping Window plane extraction (reg vs EXP-105B M0_GLIM_FIXED)
  - E1_GLIM_SEG : GLIM64 poses + Segment-level plane extraction + Existing Window-local Query
  - E2_PGO_WIN  : BALM2+PGO poses + Overlapping Window plane extraction (reg vs EXP-105B M2_BALM_PGO)
  - E3_PGO_SEG  : BALM2+PGO poses + Segment-level plane extraction + Existing Window-local Query

Consumes cached plane bundles from exp106_plane_analysis.py (zero duplicate extraction).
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
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from analyze_exp100_pca_and_calib import extract_iter_correspondences
from balm2_wrapper import BALM2Planes
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp101_cluster_guard import (
    build_window_plane_groups,
    evaluate_cluster_observability,
    solve_p2plane_cluster_degguard,
)
from exp104_map_and_calib import build_sfm_points_for_windows
from exp106_common import (
    CACHE_DIR,
    CONDITIONS,
    EXP104_RESULTS,
    EXP105B_RESULTS,
    FROZEN_PARAMS,
    OUT_DIR,
    classify_planes_in_frame,
    get_seq_w2_specs,
    load_or_build_seq_pgo,
    query_segment_planes_for_window,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks

SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Remaining_7": tuple(s for s in ALL_SEQS if s not in ("01", "02", "04", "06")),
}
EXP104_BALM_PGO_COLD_S = 667.0  # verified from EXP-104 runtime.csv / EXP-105B runtime_summary.csv


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _load_dt_frames(z_base) -> list[dict[str, Any]]:
    n_dt = int(np.asarray(z_base["n_dt_frames"]).item())
    out = []
    for i in range(n_dt):
        fid, W, H = [int(x) for x in z_base[f"dt_meta_{i}"]]
        out.append({
            "frame_id": fid,
            "W": W,
            "H": H,
            "pts": np.asarray(z_base[f"dt_pts_{i}"], dtype=np.float64),
            "dt": np.asarray(z_base[f"dt_map_{i}"], dtype=np.float32),
        })
    return out


def _unpack_planes(z, prefix: str) -> tuple[BALM2Planes, dict[str, np.ndarray]]:
    planes = BALM2Planes(
        voxel_id=z[f"{prefix}_vid"], centroids=z[f"{prefix}_c"], normals=z[f"{prefix}_n"],
        offsets=z[f"{prefix}_d"], eigenvalues=z[f"{prefix}_eig"], thickness_m=z[f"{prefix}_th"],
        planarity=z[f"{prefix}_plan"], n_points=z[f"{prefix}_npts"], n_scans=z[f"{prefix}_nsc"],
    )
    sup = {
        "layer": z[f"{prefix}_layer"],
        "first_scan_idx": z[f"{prefix}_first_scan_idx"],
        "last_scan_idx": z[f"{prefix}_last_scan_idx"],
        "extent_m": z[f"{prefix}_extent_m"],
        "patch_radius_m": z[f"{prefix}_patch_radius_m"],
    }
    return planes, sup


def _build_item(sp, plane_dict: dict[str, np.ndarray], sfm_d: dict[str, np.ndarray]) -> dict[str, Any]:
    pc = plane_dict["plane_c"]
    return {
        "seg": sp.seg_id,
        "win_idx": sp.win_id,
        "anchor_frame": sp.anchor_frame,
        "frame_ids": list(sp.frame_ids),
        **plane_dict,
        "tree": cKDTree(pc) if len(pc) > 0 else None,
        **sfm_d,
    }


def _load_exp104_balm_runtimes() -> dict[str, float]:
    out: dict[str, float] = {}
    with (EXP104_RESULTS / "runtime.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["cond"] == "W3_OVERLAP_PGO_LOCAL":
                out[r["seq"]] = float(r["balm2_s"]) + float(r["pgo_s"])
    return out


def _eval_correspondences(
    seq: str,
    cond: str,
    X_pre: np.ndarray,
    X_c3: np.ndarray,
    X_gt: np.ndarray,
    active: list[dict[str, Any]],
    T_pose_arr: np.ndarray,
    is_seg: bool,
    dedup_stats: dict[str, Any],
    c3_dg: dict[str, Any],
    dir_rows: list[dict[str, Any]],
    dt_dg: dict[str, Any],
    n_radius_rescued: int,
    query_total_patches: int,
    query_unique_seg_planes: int,
) -> dict[str, Any]:
    """Compute correspondence diversity, map vs query duplication, observability, and post-hoc GT residuals."""
    corr0 = extract_iter_correspondences(X_pre, active, 0)
    corrf = extract_iter_correspondences(X_c3, active, 5)
    n0 = len(corr0["G_id"])
    nf = len(corrf["G_id"])

    n_uniq_pid_0 = int(len(np.unique(corr0["sfm_pid"]))) if n0 else 0
    n_uniq_pid_f = int(len(np.unique(corrf["sfm_pid"]))) if nf else 0
    n_g_f = int(np.sum(corrf["G_id"] == 0)) if nf else 0
    n_wx_f = int(np.sum(corrf["G_id"] == 1)) if nf else 0
    n_wy_f = int(np.sum(corrf["G_id"] == 2)) if nf else 0

    # Physical cluster observability at Coarse_it0 (reusing EXP-101 B2 in world frame)
    grp_plan = build_window_plane_groups(active, T_glim=T_pose_arr)
    b2_per_win = grp_plan["mode_groups"]["B2"]
    n_cl_map = int(grp_plan["summary"]["n_b2_xwin_clusters"])
    n_pln_map = int(sum(len(it["plane_c"]) for it in active))

    if n0:
        cl0 = np.array([int(b2_per_win[int(w)][int(p)]) for w, p in zip(corr0["win_idx"], corr0["pln_idx"])], dtype=np.int64)
        n_cl_c0 = int(len(np.unique(cl0)))
        obs0 = evaluate_cluster_observability(
            corr0["P_c"], corr0["C_p"], corr0["N_p"], cl0,
            X_pre[:3, :3], X_pre[:3, 3], c_scale=0.10, mode="B2", eig_thresh=1.0,
        )
        ds0 = obs0["htt_dir_stats"][0]
        weak_dom_0 = float(ds0["dominance"])
        weak_neff_0 = float(ds0["N_eff"])
        weak_lam_0 = float(ds0["lambda_j"])
        weak_vec_0 = [round(float(x), 4) for x in ds0["eig_vec"]]
    else:
        n_cl_c0 = 0
        weak_dom_0 = weak_neff_0 = weak_lam_0 = float("nan")
        weak_vec_0 = [float("nan")] * 3

    # Post-hoc GT residuals on solver-selected Fine correspondences + X_GT rematched correspondences
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    r_gt_sel_med = r_gt_sel_in5 = float("nan")
    dom_grad_share = float("nan")
    if nf:
        r_sel = np.einsum("ij,ij->i", (corrf["P_c"] - t_gt) @ R_gt - corrf["C_p"], corrf["N_p"]) * 100.0
        r_gt_sel_med = round(float(np.median(np.abs(r_sel))), 4)
        r_gt_sel_in5 = round(float(100.0 * np.mean(np.abs(r_sel) <= 5.0)), 3)
        # Single physical cluster Cauchy gradient share (post-hoc diagnostic at X_C3)
        R_c3, t_c3 = X_c3[:3, :3], X_c3[:3, 3]
        clf = np.array([int(b2_per_win[int(w)][int(p)]) for w, p in zip(corrf["win_idx"], corrf["pln_idx"])], dtype=np.int64)
        rf_m = np.einsum("ij,ij->i", (corrf["P_c"] - t_c3) @ R_c3 - corrf["C_p"], corrf["N_p"])
        f2 = 0.10 * 0.10
        gmag = np.abs(rf_m) / (1.0 + (rf_m * rf_m) / f2)
        tot_g = float(np.sum(gmag))
        if tot_g > 1e-12:
            cl_g = {}
            for c_id, gm in zip(clf, gmag):
                cl_g[int(c_id)] = cl_g.get(int(c_id), 0.0) + float(gm)
            dom_grad_share = round(max(cl_g.values()) / tot_g, 4)

    corr_gt = extract_iter_correspondences(X_gt, active, 5)
    bias_g = bias_wx = bias_wy = float("nan")
    gt_in5 = float("nan")
    if len(corr_gt["G_id"]):
        rg = np.einsum("ij,ij->i", (corr_gt["P_c"] - t_gt) @ R_gt - corr_gt["C_p"], corr_gt["N_p"]) * 100.0
        gt_in5 = round(float(100.0 * np.mean(np.abs(rg) <= 5.0)), 3)
        if np.any(corr_gt["G_id"] == 0): bias_g = round(float(np.median(rg[corr_gt["G_id"] == 0])), 4)
        if np.any(corr_gt["G_id"] == 1): bias_wx = round(float(np.median(rg[corr_gt["G_id"] == 1])), 4)
        if np.any(corr_gt["G_id"] == 2): bias_wy = round(float(np.median(rg[corr_gt["G_id"] == 2])), 4)

    # Weakest H_tt at final iter from solver dir_rows
    last_it = int(c3_dg.get("iteration", -1))
    f_dirs = [r for r in dir_rows if int(r.get("iter", -1)) == last_it and r.get("matrix") == "H_tt"]
    wf = min(f_dirs, key=lambda r: float(r.get("lambda_j", float("inf")))) if f_dirs else {}
    htm = c3_dg.get("eigvals_ht_marg", [float("nan")])
    htt = c3_dg.get("eigvals_htt", [float("nan")])

    # Query-level plane reuse ratio (only meaningful for Segment maps; Window maps extract separately)
    q_reuse_ratio = round(query_total_patches / max(query_unique_seg_planes, 1), 4) if is_seg else 1.0
    map_dup_ratio = round(1.0 - n_cl_map / max(n_pln_map, 1), 4)

    return {
        "seq": seq, "cond": cond,
        "sfm_raw_pairs": int(dedup_stats["raw_win_pt_pairs"]),
        "sfm_kept_pairs": int(dedup_stats["kept_win_pt_pairs"]),
        "c0_n_total": n0, "c0_n_uniq_pid": n_uniq_pid_0,
        "c0_n_clusters": n_cl_c0,
        "c0_weak_dom": round(weak_dom_0, 4) if math.isfinite(weak_dom_0) else float("nan"),
        "c0_weak_neff": round(weak_neff_0, 3) if math.isfinite(weak_neff_0) else float("nan"),
        "c0_weak_lambda": round(weak_lam_0, 4) if math.isfinite(weak_lam_0) else float("nan"),
        "c0_weak_vx": weak_vec_0[0], "c0_weak_vy": weak_vec_0[1], "c0_weak_vz": weak_vec_0[2],
        "cf_n_total": nf, "cf_n_g": n_g_f, "cf_n_wx": n_wx_f, "cf_n_wy": n_wy_f,
        "cf_n_uniq_pid": n_uniq_pid_f,
        "cf_pid_dup_ratio": round(nf / max(n_uniq_pid_f, 1), 4) if n_uniq_pid_f else float("nan"),
        "map_n_planes_win_sum": n_pln_map,
        "map_n_phys_clusters": n_cl_map,
        "map_plane_dup_ratio": map_dup_ratio,
        "query_unique_seg_planes": query_unique_seg_planes if is_seg else n_pln_map,
        "query_plane_reuse_ratio": q_reuse_ratio,
        "query_n_radius_rescued": n_radius_rescued,
        "c3_obs_dim": int(c3_dg.get("obs_dim", 0)),
        "c3_deg": bool(c3_dg.get("degenerate", False)),
        "c3_htt_eig0": round(float(min(htt)), 4) if htt else float("nan"),
        "c3_htm_eig0": round(float(min(htm)), 4) if htm else float("nan"),
        "cf_weak_dom": wf.get("dominance_htt", float("nan")),
        "cf_weak_neff": wf.get("N_eff_htt", float("nan")),
        "cf_weak_lambda": wf.get("lambda_j", float("nan")),
        "gt_sel_abs_med_cm": r_gt_sel_med,
        "gt_sel_in5_pct": r_gt_sel_in5,
        "gt_sel_dom_grad_share": dom_grad_share,
        "gt_rematch_n": int(len(corr_gt["G_id"])),
        "gt_rematch_in5_pct": gt_in5,
        "gt_rematch_bias_g_cm": bias_g,
        "gt_rematch_bias_wx_cm": bias_wx,
        "gt_rematch_bias_wy_cm": bias_wy,
        "dt_n_dt": int(dt_dg.get("n_dt", 0)),
        "dt_med_dt_px": float(dt_dg.get("med_dt_px", float("nan"))) if dt_dg.get("med_dt_px") is not None else float("nan"),
        "dt_nfev": int(dt_dg.get("nfev", dt_dg.get("opt_nfev", -1))),
        "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
        "dt_opt_status": dt_dg.get("opt_status", ""),
    }


def run_seq(seq: str, *, skip_existing: bool = False) -> dict[str, Any]:
    ckpt = CACHE_DIR / f"calib_seq_{seq}.json"
    if skip_existing and ckpt.is_file():
        print(f"[skip] Seq {seq} calib already cached", flush=True)
        return json.loads(ckpt.read_text())

    t_seq0 = time.perf_counter()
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
    # Build dense pose array indexed by frame_id for EXP-101 B2 world-frame clustering
    T_pgo_arr = T_glim.copy()
    for f, T in pgo_lookup.items():
        if f < len(T_pgo_arr):
            T_pgo_arr[f] = T

    specs, by_seg = get_seq_w2_specs(bounds)
    # Load PyCOLMAP model once (identical S0_GLIM scale/anchors for ALL 4 conditions!)
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_s0 = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref)
    imgs_s0 = {}
    for _, rec in norm_s0.images_2d.items():
        fid = frame_id_from_name(rec["name"]) if isinstance(rec, dict) else frame_id_from_name(rec.name)
        if isinstance(rec, dict):
            imgs_s0[fid] = rec
        else:
            q = np.asarray(rec.qvec_wxyz, dtype=np.float64)
            imgs_s0[fid] = {"image_id": int(rec.image_id), "R_cw": Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), "t_cw": np.asarray(rec.tvec, dtype=np.float64)}
    sfm_s0, dedup_st = build_sfm_points_for_windows(specs, imgs_s0, norm_s0.tracks, alpha_k, dedup_by_closest_anchor=True)

    # Load cached plane bundles & extraction timings from exp106_plane_analysis.py
    z_pln = np.load(CACHE_DIR / f"planes_seq_{seq}.npz")
    pa_meta = json.loads((CACHE_DIR / f"plane_analysis_seq_{seq}.json").read_text())
    ext_s_by_cond = {r["cond"]: float(r["extract_s"]) for r in pa_meta["pq_rows"]}

    cal_rows, tr_rows, corr_rows = [], [], []
    plan = [
        ("E0_GLIM_WIN", False, T_glim, None),
        ("E1_GLIM_SEG", True, T_glim, None),
        ("E2_PGO_WIN", False, T_pgo_arr, pgo_lookup),
        ("E3_PGO_SEG", True, T_pgo_arr, pgo_lookup),
    ]
    for cond, is_seg, T_pose_arr, plookup in plan:
        t_q0 = time.perf_counter()
        items = []
        n_rad_rescued = 0
        q_tot_patches = 0
        q_uniq_ids: set[tuple[int, int]] = set()
        win_idx_global = 0
        for sk in range(len(bounds) - 1):
            sw = by_seg[sk]
            if is_seg:
                seg_pw, seg_sup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}")
            for sp in sw:
                T_anc = plookup[sp.anchor_frame] if plookup is not None else T_glim[sp.anchor_frame]
                if is_seg:
                    pd, pmeta = query_segment_planes_for_window(
                        seg_pw, seg_sup, T_anc,
                        max_anchor_dist_m=FROZEN_PARAMS["max_anchor_dist_m"],
                        include_patch_radius=True,
                    )
                    n_rad_rescued += int(pmeta["n_radius_rescued"])
                    q_tot_patches += len(pd["seg_plane_id"])
                    for pid in pd["seg_plane_id"]:
                        q_uniq_ids.add((sk, int(pid)))
                else:
                    wpw, wsup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}_w{sp.win_id:02d}")
                    pd, _ = classify_planes_in_frame(wpw, T_anc, support_dict=wsup)
                items.append(_build_item(sp, pd, sfm_s0[win_idx_global]))
                win_idx_global += 1
        query_s = time.perf_counter() - t_q0

        attach_anchor_raw_trees(seq, items)
        attach_sfm_normals(items)
        active = [it for it in items if it["tree"] is not None and len(it["sfm_c"]) > 0]

        t_pre0 = time.perf_counter()
        X_pre, _ = estimate_ground_offset_prealign(X_he, active)
        pre_s = time.perf_counter() - t_pre0

        t_c30 = time.perf_counter()
        X_c3, c3_dg, iter_rows, dir_rows = solve_p2plane_cluster_degguard(
            X_pre, active, group_plan=None, mode="B0", X_gt=X_gt,
            eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
            legacy_c3_fine_match=True, coarse_wall_gate_m=2.20,
            compute_schur_loo_diag=True,
        )
        c3_s = time.perf_counter() - t_c30

        t_dt0 = time.perf_counter()
        X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)
        dt_s = time.perf_counter() - t_dt0

        ev_he = pack_eval(X_he, X_gt)
        ev_pre = pack_eval(X_pre, X_gt)
        ev_c3 = pack_eval(X_c3, X_gt)
        ev_dt = pack_eval(X_dt, X_gt)

        def _stage_err(it_idx: int) -> tuple[float, float]:
            ms = [r for r in iter_rows if int(r.get("iter", -1)) == it_idx]
            return (float(ms[0]["t_l2_cm"]), float(ms[0]["r_deg"])) if ms else (float("nan"), float("nan"))

        c0_t, c0_r = _stage_err(0)
        c2_t, c2_r = _stage_err(2)
        if not math.isfinite(c2_t):
            cs = [r for r in iter_rows if int(r.get("iter", -1)) < 3]
            if cs:
                c2_t, c2_r = float(cs[-1]["t_l2_cm"]), float(cs[-1]["r_deg"])

        dt_t_chg = float(np.linalg.norm(X_dt[:3, 3] - X_c3[:3, 3]) * 100.0)
        dt_r_chg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(X_dt[:3, :3] @ X_c3[:3, :3].T).as_rotvec())))
        c3_t_chg = float(np.linalg.norm(X_c3[:3, 3] - X_pre[:3, 3]) * 100.0)
        c3_r_chg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(X_c3[:3, :3] @ X_pre[:3, :3].T).as_rotvec())))

        cr = {
            "seq": seq, "cond": cond, "n_win_active": len(active),
            "he_t_cm": ev_he["t_cm"], "he_r_deg": ev_he["r_deg"],
            "pre_t_cm": ev_pre["t_cm"], "pre_r_deg": ev_pre["r_deg"],
            "coarse_it0_t_cm": c0_t, "coarse_it0_r_deg": c0_r,
            "coarse_t_cm": c2_t, "coarse_r_deg": c2_r,
            "c3_t_cm": ev_c3["t_cm"], "c3_r_deg": ev_c3["r_deg"],
            "c3_tx_cm": ev_c3["xyz_cm"][0], "c3_ty_cm": ev_c3["xyz_cm"][1], "c3_tz_cm": ev_c3["xyz_cm"][2],
            "c3_t_change_cm": round(c3_t_chg, 4), "c3_r_change_deg": round(c3_r_chg, 5),
            "c3_status": str(c3_dg.get("status", "")), "c3_deg": bool(c3_dg.get("degenerate", False)),
            "c3_obs_dim": int(c3_dg.get("obs_dim", 0)),
            "dt_t_cm": ev_dt["t_cm"], "dt_r_deg": ev_dt["r_deg"],
            "dt_tx_cm": ev_dt["xyz_cm"][0], "dt_ty_cm": ev_dt["xyz_cm"][1], "dt_tz_cm": ev_dt["xyz_cm"][2],
            "dt_t_change_cm": round(dt_t_chg, 4), "dt_r_change_deg": round(dt_r_chg, 5),
            "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
            "dt_opt_status": dt_dg.get("opt_status", ""),
            "dt_nfev": int(dt_dg.get("nfev", dt_dg.get("opt_nfev", -1))),
            "dt_med_dt_px": float(dt_dg.get("med_dt_px", float("nan"))) if dt_dg.get("med_dt_px") is not None else float("nan"),
            "joint_ok_5cm_02deg": bool(ev_dt["t_cm"] < 5.0 and ev_dt["r_deg"] < 0.2),
            "extract_s": round(ext_s_by_cond[cond], 3),
            "query_s": round(query_s, 3),
            "gndpre_s": round(pre_s, 3),
            "c3_s": round(c3_s, 3),
            "dt_s": round(dt_s, 3),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
        }
        cal_rows.append(cr)
        tr_rows.extend([{"seq": seq, "cond": cond, **r} for r in iter_rows])
        corr_rows.append(_eval_correspondences(
            seq, cond, X_pre, X_c3, X_gt, active, T_pose_arr, is_seg, dedup_st, c3_dg, dir_rows, dt_dg,
            n_rad_rescued, q_tot_patches, len(q_uniq_ids),
        ))
        print(
            f"  [Seq {seq} {cond:12s}] C3={cr['c3_t_cm']:6.2f}/{cr['c3_r_deg']:.3f}° (deg={str(cr['c3_deg']):5s}) -> "
            f"DT6={cr['dt_t_cm']:6.2f}/{cr['dt_r_deg']:.3f}° | px={cr['dt_med_dt_px']:.2f} ok={cr['dt_opt_ok']} q={query_s:.2f}s",
            flush=True,
        )

    out_obj = {
        "seq": seq, "elapsed_s": round(time.perf_counter() - t_seq0, 2),
        "cal_rows": cal_rows, "trace_rows": tr_rows, "corr_rows": corr_rows,
    }
    ckpt.write_text(json.dumps(out_obj, default=json_default))
    print(f"=== [EXP-106 Calib] Seq {seq} DONE in {out_obj['elapsed_s']:.1f}s ===", flush=True)
    return out_obj


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    if len(vals) <= 1:
        v = float(vals[0]) if len(vals) else float("nan")
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    lo, hi = np.percentile(np.mean(vals[idx], axis=1), [2.5, 97.5])
    return (float(lo), float(hi))


def _wilcoxon_p(vals: np.ndarray) -> float:
    if len(vals) == 0 or not np.any(np.abs(vals) > 1e-12):
        return 1.0
    try:
        return float(wilcoxon(vals).pvalue)
    except Exception:
        return 1.0


def aggregate_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal_all, tr_all, corr_all = [], [], []
    seqs_done = []
    for s in ALL_SEQS:
        p = CACHE_DIR / f"calib_seq_{s}.json"
        if not p.is_file():
            continue
        seqs_done.append(s)
        o = json.loads(p.read_text())
        cal_all.extend(o["cal_rows"])
        tr_all.extend(o["trace_rows"])
        corr_all.extend(o["corr_rows"])

    write_csv(OUT_DIR / "calibration_per_seq.csv", cal_all)
    write_csv(OUT_DIR / "stage_iteration_trace.csv", tr_all)
    write_csv(OUT_DIR / "correspondence_analysis.csv", corr_all)

    by = {(r["seq"], r["cond"]): r for r in cal_all}

    # Regression vs EXP-105B (E0 vs M0_GLIM_FIXED, E2 vs M2_BALM_PGO)
    ref_105b = {(r["seq"], r["method"]): r for r in csv.DictReader((EXP105B_RESULTS / "calibration_per_seq.csv").open())}
    reg_checks = []
    for s in seqs_done:
        for c106, m105 in [("E0_GLIM_WIN", "M0_GLIM_FIXED"), ("E2_PGO_WIN", "M2_BALM_PGO")]:
            r6, r5 = by[(s, c106)], ref_105b[(s, m105)]
            dc3 = abs(float(r6["c3_t_cm"]) - float(r5["c3_t_cm"]))
            ddt = abs(float(r6["dt_t_cm"]) - float(r5["dt_t_cm"]))
            ddr = abs(float(r6["dt_r_deg"]) - float(r5["dt_r_deg"]))
            reg_checks.append({
                "seq": s, "c106": c106, "m105b": m105,
                "d_c3_t_cm": round(dc3, 4), "d_dt_t_cm": round(ddt, 4), "d_dt_r_deg": round(ddr, 5),
                "pass_target": bool(dc3 <= 0.02 and ddt <= 0.10),
            })

    # Overall summary across subsets
    sum_rows = []
    for sname, sseqs in SUBSETS.items():
        if not all((s, c) in by for s in sseqs for c in CONDITIONS):
            continue
        for c in CONDITIONS:
            dt_t = np.array([float(by[(s, c)]["dt_t_cm"]) for s in sseqs])
            dt_r = np.array([float(by[(s, c)]["dt_r_deg"]) for s in sseqs])
            c3_t = np.array([float(by[(s, c)]["c3_t_cm"]) for s in sseqs])
            c3_r = np.array([float(by[(s, c)]["c3_r_deg"]) for s in sseqs])
            sum_rows.append({
                "subset": sname, "cond": c, "n": len(sseqs),
                "c3_mean_t_cm": round(float(np.mean(c3_t)), 3), "c3_mean_r_deg": round(float(np.mean(c3_r)), 4),
                "dt_mean_t_cm": round(float(np.mean(dt_t)), 3), "dt_med_t_cm": round(float(np.median(dt_t)), 3),
                "dt_rmse_t_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 3),
                "dt_mean_r_deg": round(float(np.mean(dt_r)), 4), "dt_med_r_deg": round(float(np.median(dt_r)), 4),
                "dt_rmse_r_deg": round(float(np.sqrt(np.mean(dt_r ** 2))), 4),
                "t_lt5": int(np.sum(dt_t < 5.0)), "t_lt10": int(np.sum(dt_t < 10.0)),
                "r_lt02": int(np.sum(dt_r < 0.2)), "joint_ok": int(np.sum((dt_t < 5.0) & (dt_r < 0.2))),
                "max_t_cm": round(float(np.max(dt_t)), 3), "max_r_deg": round(float(np.max(dt_r)), 4),
            })

    # Paired comparison + Interaction Effect I = (E3 - E2) - (E1 - E0)
    pair_rows = []
    for sname, sseqs in SUBSETS.items():
        if not all((s, c) in by for s in sseqs for c in CONDITIONS):
            continue
        for mk, tol, unit in [("c3_t_cm", 0.05, "cm"), ("dt_t_cm", 0.05, "cm"), ("dt_r_deg", 0.005, "deg")]:
            v = {c: np.array([float(by[(s, c)][mk]) for s in sseqs]) for c in CONDITIONS}
            contrasts = [
                ("E1-E0", v["E1_GLIM_SEG"] - v["E0_GLIM_WIN"]),
                ("E3-E2", v["E3_PGO_SEG"] - v["E2_PGO_WIN"]),
                ("E2-E0", v["E2_PGO_WIN"] - v["E0_GLIM_WIN"]),
                ("E3-E1", v["E3_PGO_SEG"] - v["E1_GLIM_SEG"]),
                ("I=(E3-E2)-(E1-E0)", (v["E3_PGO_SEG"] - v["E2_PGO_WIN"]) - (v["E1_GLIM_SEG"] - v["E0_GLIM_WIN"])),
            ]
            for clbl, d in contrasts:
                lo, hi = _bootstrap_ci(d, n_boot=10000, seed=0)
                pair_rows.append({
                    "subset": sname, "contrast": clbl, "metric": mk, "unit": unit, "n": len(sseqs),
                    "mean_diff": round(float(np.mean(d)), 4), "med_diff": round(float(np.median(d)), 4),
                    "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                    "wilcoxon_p": round(_wilcoxon_p(d), 5),
                    "n_imp": int(np.sum(d < -tol)), "n_deg": int(np.sum(d > tol)), "n_tie": int(np.sum(np.abs(d) <= tol)),
                    "bootstrap_seed": 0, "bootstrap_reps": 10000,
                })
    write_csv(OUT_DIR / "paired_comparison.csv", pair_rows)

    # Runtime summary (cold vs cached incremental)
    balm_rt = _load_exp104_balm_runtimes()
    rt_rows = []
    for c in CONDITIONS:
        rs = [by[(s, c)] for s in seqs_done if (s, c) in by]
        pose_s = sum(balm_rt[s] for s in seqs_done) if "PGO" in c else 0.0
        ext_s = sum(float(r["extract_s"]) for r in rs)
        q_s = sum(float(r["query_s"]) for r in rs)
        gp_s = sum(float(r["gndpre_s"]) for r in rs)
        c3_s = sum(float(r["c3_s"]) for r in rs)
        dt_s = sum(float(r["dt_s"]) for r in rs)
        cached_s = q_s + gp_s + c3_s + dt_s
        cold_s = pose_s + ext_s + cached_s
        rt_rows.append({
            "cond": c, "n_seqs": len(rs),
            "pose_opt_s": round(pose_s, 1),
            "plane_extract_s": round(ext_s, 1),
            "query_s": round(q_s, 2),
            "gndpre_s": round(gp_s, 2),
            "surface_c3_s": round(c3_s, 2),
            "dt_s": round(dt_s, 2),
            "cached_incremental_s": round(cached_s, 2),
            "total_cold_s": round(cold_s, 1),
            "peak_rss_mb": round(max((float(r["peak_rss_mb"]) for r in rs), default=0.0), 1),
        })
    write_csv(OUT_DIR / "runtime.csv", rt_rows)

    summary = {
        "experiment": "SPADE-EXP-106",
        "seqs": seqs_done,
        "regression_vs_exp105b": {
            "n_checks": len(reg_checks),
            "n_pass": sum(1 for x in reg_checks if x["pass_target"]),
            "max_d_c3_cm": max((x["d_c3_t_cm"] for x in reg_checks), default=0.0),
            "max_d_dt_cm": max((x["d_dt_t_cm"] for x in reg_checks), default=0.0),
            "max_d_dt_r_deg": max((x["d_dt_r_deg"] for x in reg_checks), default=0.0),
            "checks": reg_checks,
        },
        "summary_rows": sum_rows,
        "runtime_rows": rt_rows,
    }
    (OUT_DIR / "exp106_summary.json").write_text(json.dumps(summary, indent=2, default=json_default))
    print(
        f"[EXP-106 Calib] Aggregated {len(seqs_done)}/11 | reg={summary['regression_vs_exp105b']['n_pass']}/{summary['regression_vs_exp105b']['n_checks']} "
        f"(max dC3={summary['regression_vs_exp105b']['max_d_c3_cm']:.4f}cm, dDT={summary['regression_vs_exp105b']['max_d_dt_cm']:.4f}cm)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            run_seq(s, skip_existing=args.resume)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, skip_existing=args.resume) for s in args.seqs]
            for fut in cf.as_completed(futs):
                fut.result()
    aggregate_all()
    print(f"[EXP-106 Calib] Total wall time: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
