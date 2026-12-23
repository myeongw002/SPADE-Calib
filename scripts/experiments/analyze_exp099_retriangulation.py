#!/usr/bin/env python3
"""SPADE-EXP-099 Agent B: Re-triangulation, Multi-view Verification & Translation Impact.

Strictly read-only diagnosis on KITTI Seq 04 (primary failure) and Seq 06 (control).
Reads ONLY from the frozen EXP-099 scratch cache and uses shared helpers from
exp099_geometry.py and extract_exp099_wallx_cache.py.
Does NOT modify any existing solver, threshold, DegGuard, DT, BIC, or src/spade_calib/ file.

Outputs (in results/wallx_structural_bias_20261223/):
  - retriangulation_per_landmark.csv
  - retriangulation_summary.json
  - multiview_verification.csv
  - translation_update_impact.csv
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp099_geometry import (
    _project_points,
    compute_2d_hull_support,
    intersect_ray_plane,
    triangulate_multiview_dlt_and_refine,
)
from extract_exp099_wallx_cache import run_d1_coarse_it0_step

DEFAULT_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp099_cache"
)
DEFAULT_OUT_DIR = ROOT / "results/wallx_structural_bias_20261223"


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _rot_err_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    dR = R_a.T @ R_b
    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _vec_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _stats(arr: np.ndarray, ref_sign_arr: np.ndarray | None = None) -> dict[str, Any]:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    out: dict[str, Any] = {
        "n": int(len(x)),
        "median": med,
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "mad": mad,
        "rmse": float(np.sqrt(np.mean(x * x))),
        "median_abs": float(np.median(np.abs(x))),
        "mean_abs": float(np.mean(np.abs(x))),
        "min": float(np.min(x)),
        "p10": float(np.percentile(x, 10)),
        "p25": float(np.percentile(x, 25)),
        "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
        "pct_neg": float(100.0 * np.mean(x < 0.0)),
    }
    if ref_sign_arr is not None:
        r = np.asarray(ref_sign_arr, dtype=np.float64)
        raw = np.asarray(arr, dtype=np.float64)
        ok = np.isfinite(raw) & np.isfinite(r) & (r != 0.0)
        if np.any(ok):
            out["pct_same_sign_as_p0"] = float(100.0 * np.mean(np.sign(raw[ok]) == np.sign(r[ok])))
        else:
            out["pct_same_sign_as_p0"] = float("nan")
    return out


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U with tie averaging)."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    ok = np.isfinite(s)
    y = y[ok]
    s = s[ok]
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    u = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def _project_positive_errs(
    X_w: np.ndarray,
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    uv_obs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Project X_w into views; mark z <= 0 projections as NaN and return (errs, n_neg_z)."""
    if len(uv_obs) == 0 or not np.all(np.isfinite(X_w)):
        return np.full(len(uv_obs), np.nan, dtype=np.float64), 0
    uv_hat, z = _project_points(X_w, K, R_cw, t_cw)
    neg = z <= 0.0
    errs = np.linalg.norm(uv_hat - uv_obs, axis=1)
    errs[neg] = np.nan
    return errs, int(np.sum(neg))


def _orient_normal_toward_cam_z(N_p: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    """Shared SPADE-EXP-099 normal orientation convention (matches Agent A)."""
    n_cam_gt = R_gt @ N_p
    return -N_p if n_cam_gt[2] < 0.0 else N_p.copy()


def _plane_residual(P_c: np.ndarray, C_p: np.ndarray, N_p_oriented: np.ndarray, X: np.ndarray) -> float:
    R = X[:3, :3]
    t = X[:3, 3]
    p_L = R.T @ (P_c - t)
    return float(np.dot(N_p_oriented, p_L - C_p))


def _compute_pose_drift_stats(
    fids_sorted: list[int],
    col_fid_to_idx: dict[int, int],
    col_R_cw: np.ndarray,
    col_t_cw: np.ndarray,
    gt_R_cw: np.ndarray,
    gt_t_cw: np.ndarray,
    scale_used: float,
    lags: tuple[int, ...] = (1, 10),
    min_gt_bl_m: float = 0.05,
) -> dict[str, Any]:
    """Pairwise relative pose & scale drift over a set of frames."""
    n_gt = len(gt_R_cw)
    fid_set = set(fids_sorted)
    out: dict[str, Any] = {
        "n_frames_in_span": len(fids_sorted),
        "frame_min": int(min(fids_sorted)) if fids_sorted else None,
        "frame_max": int(max(fids_sorted)) if fids_sorted else None,
        "scale_used": float(scale_used),
        "lags": {},
    }
    for lag in lags:
        scale_ratios = []
        norm_scale_ratios = []
        scale_err_pct = []
        rot_errs_deg = []
        tdir_errs_deg = []
        gt_baselines_m = []
        n_skipped_short = 0
        for f1 in fids_sorted:
            f2 = f1 + lag
            if f2 not in fid_set:
                continue
            if f1 not in col_fid_to_idx or f2 not in col_fid_to_idx:
                continue
            if not (0 <= f1 < n_gt and 0 <= f2 < n_gt):
                continue
            c1, c2 = col_fid_to_idx[f1], col_fid_to_idx[f2]
            Rc1, tc1 = col_R_cw[c1], col_t_cw[c1]
            Rc2, tc2 = col_R_cw[c2], col_t_cw[c2]
            Rg1, tg1 = gt_R_cw[f1], gt_t_cw[f1]
            Rg2, tg2 = gt_R_cw[f2], gt_t_cw[f2]

            # Relative transform from frame f1 to frame f2: p_2 = R_rel @ p_1 + t_rel
            Rc_rel = Rc2 @ Rc1.T
            tc_rel = tc2 - Rc_rel @ tc1
            Rg_rel = Rg2 @ Rg1.T
            tg_rel = tg2 - Rg_rel @ tg1

            nc = float(np.linalg.norm(tc_rel))
            ng = float(np.linalg.norm(tg_rel))
            if nc < 1e-8 or ng < min_gt_bl_m:
                n_skipped_short += 1
                continue
            s_pair = ng / nc
            s_norm = s_pair / scale_used
            scale_ratios.append(s_pair)
            norm_scale_ratios.append(s_norm)
            scale_err_pct.append((s_norm - 1.0) * 100.0)
            rot_errs_deg.append(_rot_err_deg(Rc_rel, Rg_rel))
            tdir_errs_deg.append(_vec_angle_deg(tc_rel, tg_rel))
            gt_baselines_m.append(ng)

        out["lags"][f"lag_{lag}"] = {
            "n_pairs": len(scale_ratios),
            "n_skipped_short_bl": n_skipped_short,
            "gt_baseline_m": _stats(np.array(gt_baselines_m)),
            "s_pair_gt_over_col": _stats(np.array(scale_ratios)),
            "s_pair_norm_by_scale_used": _stats(np.array(norm_scale_ratios)),
            "scale_drift_pct": _stats(np.array(scale_err_pct)),
            "rel_rot_err_deg": _stats(np.array(rot_errs_deg)),
            "rel_tdir_err_deg": _stats(np.array(tdir_errs_deg)),
        }
    return out


def _discriminability_report(
    scores: np.ndarray,
    abs_r: np.ndarray,
    label: str,
) -> dict[str, Any]:
    """Spearman rho, median split, and ROC-AUC at |r| > 0.25m and > 0.35m (diagnostic only)."""
    ok = np.isfinite(scores) & np.isfinite(abs_r)
    s = scores[ok]
    r = abs_r[ok]
    if len(s) < 5:
        return {"label": label, "n": int(len(s)), "note": "too_few_samples"}
    rho, pval = spearmanr(s, r)
    r_med = float(np.median(r))
    hi = r > r_med
    lo = ~hi
    out: dict[str, Any] = {
        "label": label,
        "n": int(len(s)),
        "spearman_rho": float(rho),
        "spearman_p": float(pval),
        "score_stats_all": _stats(s),
        "median_split_r_thresh_m": r_med,
        "score_med_low_abs_r": float(np.median(s[lo])) if np.any(lo) else float("nan"),
        "score_med_high_abs_r": float(np.median(s[hi])) if np.any(hi) else float("nan"),
        "score_mean_low_abs_r": float(np.mean(s[lo])) if np.any(lo) else float("nan"),
        "score_mean_high_abs_r": float(np.mean(s[hi])) if np.any(hi) else float("nan"),
        "thresholds_diagnostic_only": {},
    }
    for thr in (0.25, 0.35):
        y = r > thr
        n_pos = int(np.sum(y))
        out["thresholds_diagnostic_only"][f"abs_r_gt_{thr:.2f}m"] = {
            "n_pos": n_pos,
            "n_neg": int(len(y) - n_pos),
            "roc_auc": _roc_auc(y, s),
        }
    return out


def _eval_translation_dict(X_new: np.ndarray, X_start: np.ndarray, X_gt: np.ndarray) -> dict[str, float]:
    dt = (X_new[:3, 3] - X_start[:3, 3]) * 100.0
    err = (X_new[:3, 3] - X_gt[:3, 3]) * 100.0
    return {
        "dt_x_cm": float(dt[0]),
        "dt_y_cm": float(dt[1]),
        "dt_z_cm": float(dt[2]),
        "dt_norm_cm": float(np.linalg.norm(dt)),
        "final_tx_err_cm": float(err[0]),
        "final_ty_err_cm": float(err[1]),
        "final_tz_err_cm": float(err[2]),
        "final_t_err_cm": float(np.linalg.norm(err)),
    }


def analyze_seq(
    seq: str,
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    npz_path = cache_dir / f"seq_{seq}_exp099.npz"
    json_path = cache_dir / f"seq_{seq}_exp099.json"
    print(f"\n=== Analyzing KITTI Seq {seq} from {npz_path.name} ===", flush=True)

    meta = json.loads(json_path.read_text())
    d = np.load(npz_path, allow_pickle=True)

    K = d["K"]
    X_pre = d["X_pre"]
    X_c0 = d["X_c0"]
    X_gt = d["X_gt"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    R_pre, t_pre = X_pre[:3, :3], X_pre[:3, 3]

    corr_win_idx = d["corr_win_idx"]
    corr_anchor_frame = d["corr_anchor_frame"]
    corr_seg_id = d["corr_seg_id"]
    corr_scale_used = d["corr_scale_used"]
    corr_sfm_pid = d["corr_sfm_pid"]
    corr_pln_local_idx = d["corr_pln_local_idx"]
    corr_pln_voxel_id = d["corr_pln_voxel_id"]
    corr_pln_th = d["corr_pln_th"]
    corr_P_c = d["corr_P_c"]
    corr_P_raw_world = d["corr_P_raw_world"]
    corr_C_p = d["corr_C_p"]
    corr_N_p = d["corr_N_p"]
    corr_G_id = d["corr_G_id"]

    col_fids = d["col_fids"]
    col_R_cw_raw = d["col_R_cw_raw"]
    col_t_cw_raw = d["col_t_cw_raw"]
    col_fid_to_idx = {int(f): k for k, f in enumerate(col_fids)}

    gt_R_cw = d["gt_R_cw"]
    gt_t_cw = d["gt_t_cw"]
    n_gt_frames = len(gt_R_cw)

    obs_pid = d["obs_pid"]
    obs_fid = d["obs_fid"]
    obs_u = d["obs_u"]
    obs_v = d["obs_v"]
    obs_has_gt = d["obs_has_gt"]

    # Index 2D observations by point3D_id
    obs_by_pid: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(obs_pid)):
        obs_by_pid[int(obs_pid[idx])].append(idx)

    wx_indices = np.flatnonzero(corr_G_id == 1)
    print(f"  Total corr={len(corr_G_id)}, Wall_X={len(wx_indices)}, unique obs pids={len(obs_by_pid)}", flush=True)

    # Verify normal orientation convention sanity on Seq 04/06
    sanity_n_neg_r = 0
    sanity_n_jtz_neg = 0

    retri_rows: list[dict[str, Any]] = []
    mv_rows: list[dict[str, Any]] = []

    p1_status_counts: Counter[str] = Counter()
    p2_status_counts: Counter[str] = Counter()
    p1_rob_status_counts: Counter[str] = Counter()
    p2_rob_status_counts: Counter[str] = Counter()
    p1_fail_details: list[dict[str, Any]] = []
    p2_fail_details: list[dict[str, Any]] = []

    ray_gt_status_counts: Counter[str] = Counter()
    ray_pre_status_counts: Counter[str] = Counter()
    ray_xgt_col_status_counts: Counter[str] = Counter()

    # Arrays for fast summary stats
    P1_by_corr: dict[int, np.ndarray] = {}
    P2_by_corr: dict[int, np.ndarray] = {}
    common_valid_corr: set[int] = set()
    obs_dropped_gt_total = 0
    obs_dropped_col_total = 0

    # Robust soft_l1 sensitivity arrays (for linear common valid set & robust common valid set)
    rob_records: list[dict[str, Any]] = []

    # Cache plane support ConvexHull filtered points per (win_idx, pln_local_idx)
    support_filt_cache: dict[tuple[int, int], np.ndarray] = {}

    # Track frame indices observing Wall_X (overall and per-segment)
    all_obs_fids: set[int] = set()
    seg_obs_fids: dict[int, set[int]] = defaultdict(set)
    seg_scales: dict[int, float] = {}
    win_obs_fids: dict[int, set[int]] = defaultdict(set)
    win_scales: dict[int, float] = {}

    # Frame-index shift sanity test buffers (for P2)
    shift_test_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    max_decomp_err = 0.0

    for ci in wx_indices:
        ci_int = int(ci)
        wi = int(corr_win_idx[ci_int])
        seg_id = int(corr_seg_id[ci_int])
        anc_f = int(corr_anchor_frame[ci_int])
        pid = int(corr_sfm_pid[ci_int])
        pi = int(corr_pln_local_idx[ci_int])
        vox_id = int(corr_pln_voxel_id[ci_int])
        scale_used = float(corr_scale_used[ci_int])
        pln_th = float(corr_pln_th[ci_int])

        seg_scales[seg_id] = scale_used
        win_scales[wi] = scale_used

        P0 = corr_P_c[ci_int].astype(np.float64)
        P_raw_w = corr_P_raw_world[ci_int].astype(np.float64)
        C_p = corr_C_p[ci_int].astype(np.float64)
        N_p = corr_N_p[ci_int].astype(np.float64)
        N_p_ori = _orient_normal_toward_cam_z(N_p, R_gt)

        n_cam_gt = R_gt @ N_p_ori
        assert n_cam_gt[2] >= 0.0, f"Orientation bug: n_cam_gt[2]={n_cam_gt[2]}"
        j_tz = -n_cam_gt[2]
        if j_tz < 0.0:
            sanity_n_jtz_neg += 1

        r_p0 = _plane_residual(P0, C_p, N_p_ori, X_gt)
        if r_p0 < 0.0:
            sanity_n_neg_r += 1

        # Gather all 2D observations for this point3D_id
        oidxs = obs_by_pid.get(pid, [])
        fids_all = obs_fid[oidxs]
        uvs_all = np.column_stack([obs_u[oidxs], obs_v[oidxs]]) if oidxs else np.empty((0, 2))
        has_gt_all = obs_has_gt[oidxs]

        # Track observing frame span
        for f in fids_all:
            fi = int(f)
            all_obs_fids.add(fi)
            seg_obs_fids[seg_id].add(fi)
            win_obs_fids[wi].add(fi)

        n_obs = len(fids_all)
        in_col = np.array([int(f) in col_fid_to_idx for f in fids_all], dtype=bool)
        n_obs_col = int(np.sum(in_col))
        n_obs_gt = int(np.sum(has_gt_all))
        obs_dropped_col_total += (n_obs - n_obs_col)
        obs_dropped_gt_total += (n_obs - n_obs_gt)

        # Anchor pose check
        assert anc_f in col_fid_to_idx, f"Anchor frame {anc_f} missing from COLMAP poses"
        assert 0 <= anc_f < n_gt_frames, f"Anchor frame {anc_f} missing from GT poses"
        anc_col_idx = col_fid_to_idx[anc_f]
        R_cw_anc_raw = col_R_cw_raw[anc_col_idx]
        t_cw_anc_raw = col_t_cw_raw[anc_col_idx]
        R_cw_anc_gt = gt_R_cw[anc_f]
        t_cw_anc_gt = gt_t_cw[anc_f]

        # --- Part B: P1 (fixed PyCOLMAP poses, linear refine) ---
        fids_p1 = fids_all[in_col]
        uvs_p1 = uvs_all[in_col]
        c_idxs_p1 = np.array([col_fid_to_idx[int(f)] for f in fids_p1], dtype=np.int64)
        R_cw_p1 = col_R_cw_raw[c_idxs_p1]
        t_cw_p1 = col_t_cw_raw[c_idxs_p1]

        res_p1 = triangulate_multiview_dlt_and_refine(
            K, R_cw_p1, t_cw_p1, uvs_p1,
            refine_loss="linear", min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
        )
        p1_status_counts[res_p1["status"]] += 1
        if res_p1["ok"]:
            P1 = scale_used * (R_cw_anc_raw @ res_p1["X_w"] + t_cw_anc_raw)
            r_p1 = _plane_residual(P1, C_p, N_p_ori, X_gt)
            p1_cov_max_std = float(np.sqrt(np.max(res_p1["cov_eigvals_3d"]))) * scale_used if np.all(np.isfinite(res_p1["cov_eigvals_3d"])) else float("nan")
        else:
            P1 = np.full(3, np.nan)
            r_p1 = float("nan")
            p1_cov_max_std = float("nan")
            p1_fail_details.append({
                "corr_idx": ci_int, "sfm_pid": pid, "win_idx": wi, "n_obs": n_obs,
                "status": res_p1["status"], "n_neg_depth": res_p1["n_neg_depth"],
                "svd_cond": res_p1["svd_cond"], "max_parallax_deg": res_p1["max_parallax_deg"],
                "opt_success": res_p1["opt_success"], "reproj_med_px": res_p1["reproj_med_px"],
            })

        # --- Part B: P2 (fixed KITTI GT Camera2 poses, linear refine) ---
        fids_p2 = fids_all[has_gt_all]
        uvs_p2 = uvs_all[has_gt_all]
        R_cw_p2 = gt_R_cw[fids_p2]
        t_cw_p2 = gt_t_cw[fids_p2]

        res_p2 = triangulate_multiview_dlt_and_refine(
            K, R_cw_p2, t_cw_p2, uvs_p2,
            refine_loss="linear", min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
        )
        p2_status_counts[res_p2["status"]] += 1
        if res_p2["ok"]:
            P2 = R_cw_anc_gt @ res_p2["X_w"] + t_cw_anc_gt  # NO SfM scale!
            r_p2 = _plane_residual(P2, C_p, N_p_ori, X_gt)
            p2_cov_max_std = float(np.sqrt(np.max(res_p2["cov_eigvals_3d"]))) if np.all(np.isfinite(res_p2["cov_eigvals_3d"])) else float("nan")
        else:
            P2 = np.full(3, np.nan)
            r_p2 = float("nan")
            p2_cov_max_std = float("nan")
            p2_fail_details.append({
                "corr_idx": ci_int, "sfm_pid": pid, "win_idx": wi, "n_obs_gt": n_obs_gt,
                "status": res_p2["status"], "n_neg_depth": res_p2["n_neg_depth"],
                "svd_cond": res_p2["svd_cond"], "max_parallax_deg": res_p2["max_parallax_deg"],
                "opt_success": res_p2["opt_success"], "reproj_med_px": res_p2["reproj_med_px"],
            })

        # Save up to 60 landmarks for frame-index offset sanity test
        if len(shift_test_samples) < 60 and len(fids_p2) >= 4:
            shift_test_samples.append((fids_p2, uvs_p2, res_p2["X_w"]))

        # --- Robust soft_l1 sensitivity check ---
        res_p1_rob = triangulate_multiview_dlt_and_refine(
            K, R_cw_p1, t_cw_p1, uvs_p1,
            refine_loss="soft_l1", f_scale_px=2.0, min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
        )
        res_p2_rob = triangulate_multiview_dlt_and_refine(
            K, R_cw_p2, t_cw_p2, uvs_p2,
            refine_loss="soft_l1", f_scale_px=2.0, min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
        )
        p1_rob_status_counts[res_p1_rob["status"]] += 1
        p2_rob_status_counts[res_p2_rob["status"]] += 1
        if res_p1_rob["ok"] and res_p2_rob["ok"]:
            P1_rob = scale_used * (R_cw_anc_raw @ res_p1_rob["X_w"] + t_cw_anc_raw)
            P2_rob = R_cw_anc_gt @ res_p2_rob["X_w"] + t_cw_anc_gt
            r_p1_rob = _plane_residual(P1_rob, C_p, N_p_ori, X_gt)
            r_p2_rob = _plane_residual(P2_rob, C_p, N_p_ori, X_gt)
            rob_records.append({
                "ok": True, "r_p0": r_p0, "r_p1": r_p1_rob, "r_p2": r_p2_rob,
                "delta_r_retri": r_p1_rob - r_p0, "delta_r_pose": r_p2_rob - r_p1_rob,
                "p1_reproj_med_px": res_p1_rob["reproj_med_px"],
                "p2_reproj_med_px": res_p2_rob["reproj_med_px"],
            })

        common_ok = bool(res_p1["ok"] and res_p2["ok"])
        if common_ok:
            delta_r_retri = r_p1 - r_p0
            delta_r_pose = r_p2 - r_p1
            decomp_err = abs((r_p0 + delta_r_retri + delta_r_pose) - r_p2)
            max_decomp_err = max(max_decomp_err, decomp_err)
            common_valid_corr.add(ci_int)
            P1_by_corr[ci_int] = P1
            P2_by_corr[ci_int] = P2
        else:
            delta_r_retri = (r_p1 - r_p0) if np.isfinite(r_p1) else float("nan")
            delta_r_pose = (r_p2 - r_p1) if (np.isfinite(r_p1) and np.isfinite(r_p2)) else float("nan")

        retri_rows.append({
            "seq": seq,
            "corr_idx": ci_int,
            "win_idx": wi,
            "seg_id": seg_id,
            "anchor_frame": anc_f,
            "sfm_pid": pid,
            "pln_local_idx": pi,
            "pln_voxel_id": vox_id,
            "scale_used": scale_used,
            "r_p0": r_p0,
            "r_p1": r_p1,
            "r_p2": r_p2,
            "delta_r_retri": delta_r_retri,
            "delta_r_pose": delta_r_pose,
            "p0_z": float(P0[2]),
            "p1_z": float(P1[2]) if np.isfinite(P1[2]) else float("nan"),
            "p2_z": float(P2[2]) if np.isfinite(P2[2]) else float("nan"),
            "p1_p0_dist_m": float(np.linalg.norm(P1 - P0)) if np.all(np.isfinite(P1)) else float("nan"),
            "p2_p1_dist_m": float(np.linalg.norm(P2 - P1)) if (np.all(np.isfinite(P1)) and np.all(np.isfinite(P2))) else float("nan"),
            "p1_status": res_p1["status"],
            "p2_status": res_p2["status"],
            "p1_reproj_med_px": res_p1["reproj_med_px"],
            "p2_reproj_med_px": res_p2["reproj_med_px"],
            "p1_reproj_mean_px": res_p1["reproj_mean_px"],
            "p2_reproj_mean_px": res_p2["reproj_mean_px"],
            "p1_parallax_deg": res_p1["max_parallax_deg"],
            "p2_parallax_deg": res_p2["max_parallax_deg"],
            "p1_max_baseline": res_p1["max_baseline"] * scale_used if np.isfinite(res_p1["max_baseline"]) else float("nan"),
            "p2_max_baseline": res_p2["max_baseline"],
            "p1_svd_cond": res_p1["svd_cond"],
            "p2_svd_cond": res_p2["svd_cond"],
            "p1_cov_max_std": p1_cov_max_std,
            "p2_cov_max_std": p2_cov_max_std,
            "n_obs": n_obs,
            "n_obs_gt": n_obs_gt,
            "common_valid": common_ok,
        })

        # --- Part C: Diagnostic-Only Multi-view Ray-Plane Verification ---
        if not common_ok:
            continue

        # Valid observations present in both COLMAP and GT
        valid_both = in_col & has_gt_all
        fids_v = fids_all[valid_both]
        uvs_v = uvs_all[valid_both]
        if len(fids_v) < 2:
            continue

        # Choose reference view: prefer anchor_frame; else closest in frame index
        if anc_f in fids_v:
            ref_pos = int(np.flatnonzero(fids_v == anc_f)[0])
            ref_is_anchor = True
        else:
            ref_pos = int(np.argmin(np.abs(fids_v - anc_f)))
            ref_is_anchor = False
        ref_fid = int(fids_v[ref_pos])
        ref_uv = uvs_v[ref_pos]

        other_mask = np.ones(len(fids_v), dtype=bool)
        other_mask[ref_pos] = False
        fids_oth = fids_v[other_mask]
        uvs_oth = uvs_v[other_mask]
        c_idxs_oth = np.array([col_fid_to_idx[int(f)] for f in fids_oth], dtype=np.int64)
        c_idxs_v = np.array([col_fid_to_idx[int(f)] for f in fids_v], dtype=np.int64)

        # Normalized ray direction in camera frame
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        d_cam_ref = np.array([(ref_uv[0] - cx) / fx, (ref_uv[1] - cy) / fy, 1.0], dtype=np.float64)

        # (a) GT world frame using X_GT
        c_cam_gt = R_gt @ C_p + t_gt
        n_cam_gt_vec = R_gt @ N_p_ori
        c_w_gt = R_cw_anc_gt.T @ (c_cam_gt - t_cw_anc_gt)
        n_w_gt = R_cw_anc_gt.T @ n_cam_gt_vec

        C_ref_gt = -gt_R_cw[ref_fid].T @ gt_t_cw[ref_fid]
        d_ref_gt = gt_R_cw[ref_fid].T @ d_cam_ref
        hit_gt = intersect_ray_plane(C_ref_gt, d_ref_gt, n_w_gt, c_w_gt)
        ray_gt_status_counts[hit_gt["status"]] += 1

        # (b) PyCOLMAP scaled world frame using X_GndPre (and also X_GT for ablation)
        R_cw_col_s_anc = R_cw_anc_raw
        t_cw_col_s_anc = t_cw_anc_raw * scale_used
        R_cw_col_s_v = col_R_cw_raw[c_idxs_v]
        t_cw_col_s_v = col_t_cw_raw[c_idxs_v] * scale_used
        R_cw_col_s_oth = col_R_cw_raw[c_idxs_oth]
        t_cw_col_s_oth = col_t_cw_raw[c_idxs_oth] * scale_used

        ref_col_idx = col_fid_to_idx[ref_fid]
        C_ref_col_s = -col_R_cw_raw[ref_col_idx].T @ (col_t_cw_raw[ref_col_idx] * scale_used)
        d_ref_col_s = col_R_cw_raw[ref_col_idx].T @ d_cam_ref

        c_cam_pre = R_pre @ C_p + t_pre
        n_cam_pre = R_pre @ N_p_ori
        c_w_pre = R_cw_col_s_anc.T @ (c_cam_pre - t_cw_col_s_anc)
        n_w_pre = R_cw_col_s_anc.T @ n_cam_pre
        hit_pre = intersect_ray_plane(C_ref_col_s, d_ref_col_s, n_w_pre, c_w_pre)
        ray_pre_status_counts[hit_pre["status"]] += 1

        c_w_xgt_col = R_cw_col_s_anc.T @ (c_cam_gt - t_cw_col_s_anc)
        n_w_xgt_col = R_cw_col_s_anc.T @ n_cam_gt_vec
        hit_xgt_col = intersect_ray_plane(C_ref_col_s, d_ref_col_s, n_w_xgt_col, c_w_xgt_col)
        ray_xgt_col_status_counts[hit_xgt_col["status"]] += 1

        # 2D convex hull support check
        skey = (wi, pi)
        if skey not in support_filt_cache:
            raw_sup = d[f"sup_w{wi}_p{pi}"]
            if len(raw_sup) > 0:
                dn = np.abs((raw_sup - C_p[None, :]) @ N_p_ori)
                dr = np.linalg.norm(raw_sup - C_p[None, :], axis=1)
                band = max(3.0 * pln_th, 0.12)
                support_filt_cache[skey] = raw_sup[(dn <= band) & (dr <= 2.0)]
            else:
                support_filt_cache[skey] = np.empty((0, 3), dtype=np.float64)
        sup_filt = support_filt_cache[skey]

        inside_hull_gt, dist_hull_gt, hull_ok, hull_area = False, float("nan"), False, 0.0
        inside_hull_pre, dist_hull_pre = False, float("nan")
        if hit_gt["ok"]:
            p_c_anc_hit = R_cw_anc_gt @ hit_gt["P_plane"] + t_cw_anc_gt
            p_l_hit_gt = R_gt.T @ (p_c_anc_hit - t_gt)
            hres = compute_2d_hull_support(sup_filt, p_l_hit_gt[None, :], C_p, N_p_ori)
            hull_ok = bool(hres["ok"])
            hull_area = float(hres["area_m2"])
            if hull_ok:
                inside_hull_gt = bool(hres["inside_hull"][0])
                dist_hull_gt = float(hres["dist_to_hull_2d"][0])
        if hit_pre["ok"]:
            p_c_anc_pre = R_cw_col_s_anc @ hit_pre["P_plane"] + t_cw_col_s_anc
            p_l_hit_pre = R_pre.T @ (p_c_anc_pre - t_pre)
            hres_pre = compute_2d_hull_support(sup_filt, p_l_hit_pre[None, :], C_p, N_p_ori)
            if hres_pre["ok"]:
                inside_hull_pre = bool(hres_pre["inside_hull"][0])
                dist_hull_pre = float(hres_pre["dist_to_hull_2d"][0])

        # Other-view reprojections (j != ref_fid)
        R_cw_gt_oth = gt_R_cw[fids_oth]
        t_cw_gt_oth = gt_t_cw[fids_oth]

        # GT frame errors
        e_p2_oth_arr, nneg_p2 = _project_positive_errs(res_p2["X_w"], K, R_cw_gt_oth, t_cw_gt_oth, uvs_oth)
        X_w_p0_gt = R_cw_anc_gt.T @ (P0 - t_cw_anc_gt)
        e_p0_gt_oth_arr, nneg_p0_gt = _project_positive_errs(X_w_p0_gt, K, R_cw_gt_oth, t_cw_gt_oth, uvs_oth)
        e_pl_xgt_oth_arr, nneg_pl_xgt = (
            _project_positive_errs(hit_gt["P_plane"], K, R_cw_gt_oth, t_cw_gt_oth, uvs_oth)
            if hit_gt["ok"] else (np.full(len(uvs_oth), np.nan), 0)
        )

        # PyCOLMAP scaled frame errors (GT-free!)
        X_w_p0_col_s = scale_used * P_raw_w
        X_w_p1_col_s = scale_used * res_p1["X_w"]
        e_p0_col_oth_arr, nneg_p0_col = _project_positive_errs(X_w_p0_col_s, K, R_cw_col_s_oth, t_cw_col_s_oth, uvs_oth)
        e_p1_col_oth_arr, nneg_p1_col = _project_positive_errs(X_w_p1_col_s, K, R_cw_col_s_oth, t_cw_col_s_oth, uvs_oth)
        e_pl_pre_oth_arr, nneg_pl_pre = (
            _project_positive_errs(hit_pre["P_plane"], K, R_cw_col_s_oth, t_cw_col_s_oth, uvs_oth)
            if hit_pre["ok"] else (np.full(len(uvs_oth), np.nan), 0)
        )
        e_pl_xgt_col_oth_arr, nneg_pl_xgt_col = (
            _project_positive_errs(hit_xgt_col["P_plane"], K, R_cw_col_s_oth, t_cw_col_s_oth, uvs_oth)
            if hit_xgt_col["ok"] else (np.full(len(uvs_oth), np.nan), 0)
        )

        def _nanmed(a: np.ndarray) -> float:
            fin = a[np.isfinite(a)]
            return float(np.median(fin)) if len(fin) > 0 else float("nan")

        e_p2_oth = _nanmed(e_p2_oth_arr)
        e_p0_gt_oth = _nanmed(e_p0_gt_oth_arr)
        e_pl_xgt_oth = _nanmed(e_pl_xgt_oth_arr)
        e_p0_col_oth = _nanmed(e_p0_col_oth_arr)
        e_p1_col_oth = _nanmed(e_p1_col_oth_arr)
        e_pl_pre_oth = _nanmed(e_pl_pre_oth_arr)
        e_pl_xgt_col_oth = _nanmed(e_pl_xgt_col_oth_arr)

        # True Leave-One-View-Out (LOO) for P2 and P1 on up to 5 sampled views j != ref_fid
        p2_loo_errs, p1_loo_errs = [], []
        pl_xgt_on_p2_loo, pl_pre_on_p1_loo = [], []
        if len(fids_v) >= 3:
            oth_local_idxs = np.flatnonzero(other_mask)
            if len(oth_local_idxs) > 5:
                pick = np.linspace(0, len(oth_local_idxs) - 1, 5).round().astype(int)
                sample_pos = oth_local_idxs[pick]
            else:
                sample_pos = oth_local_idxs
            for j_pos in sample_pos:
                keep = np.ones(len(fids_v), dtype=bool)
                keep[j_pos] = False
                # Map j_pos to index inside `other` arrays
                oth_i = int(np.flatnonzero(oth_local_idxs == j_pos)[0])
                # P2_no_j
                r2_loo = triangulate_multiview_dlt_and_refine(
                    K, gt_R_cw[fids_v[keep]], gt_t_cw[fids_v[keep]], uvs_v[keep],
                    refine_loss="linear", min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
                )
                if r2_loo["ok"]:
                    ej2, _ = _project_positive_errs(
                        r2_loo["X_w"], K, gt_R_cw[fids_v[j_pos]:fids_v[j_pos] + 1],
                        gt_t_cw[fids_v[j_pos]:fids_v[j_pos] + 1], uvs_v[j_pos:j_pos + 1],
                    )
                    if np.isfinite(ej2[0]):
                        p2_loo_errs.append(float(ej2[0]))
                        if np.isfinite(e_pl_xgt_oth_arr[oth_i]):
                            pl_xgt_on_p2_loo.append(float(e_pl_xgt_oth_arr[oth_i]))
                # P1_no_j
                r1_loo = triangulate_multiview_dlt_and_refine(
                    K, R_cw_col_s_v[keep], t_cw_col_s_v[keep], uvs_v[keep],
                    refine_loss="linear", min_parallax_deg=0.1, rank_ratio_thresh=1e-6,
                )
                if r1_loo["ok"]:
                    ej1, _ = _project_positive_errs(
                        r1_loo["X_w"], K, R_cw_col_s_v[j_pos:j_pos + 1],
                        t_cw_col_s_v[j_pos:j_pos + 1], uvs_v[j_pos:j_pos + 1],
                    )
                    if np.isfinite(ej1[0]):
                        p1_loo_errs.append(float(ej1[0]))
                        if np.isfinite(e_pl_pre_oth_arr[oth_i]):
                            pl_pre_on_p1_loo.append(float(e_pl_pre_oth_arr[oth_i]))

        e_p2_loo_med = float(np.median(p2_loo_errs)) if p2_loo_errs else float("nan")
        e_p1_loo_med = float(np.median(p1_loo_errs)) if p1_loo_errs else float("nan")
        e_pl_xgt_on_loo_med = float(np.median(pl_xgt_on_p2_loo)) if pl_xgt_on_p2_loo else float("nan")
        e_pl_pre_on_loo_med = float(np.median(pl_pre_on_p1_loo)) if pl_pre_on_p1_loo else float("nan")

        mv_rows.append({
            "seq": seq,
            "corr_idx": ci_int,
            "win_idx": wi,
            "sfm_pid": pid,
            "pln_local_idx": pi,
            "r_p0": r_p0,
            "r_p2": r_p2,
            "ref_fid": ref_fid,
            "ref_is_anchor": ref_is_anchor,
            "n_other_views": int(len(fids_oth)),
            "ray_gt_status": hit_gt["status"],
            "ray_gt_lam_m": hit_gt["lam"],
            "ray_pre_status": hit_pre["status"],
            "ray_pre_lam_m": hit_pre["lam"],
            "ray_xgt_col_status": hit_xgt_col["status"],
            "hull_ok": hull_ok,
            "hull_n_support": int(len(sup_filt)),
            "hull_area_m2": hull_area,
            "inside_hull_gt": inside_hull_gt,
            "dist_to_hull_gt_m": dist_hull_gt,
            "inside_hull_gndpre": inside_hull_pre,
            "dist_to_hull_gndpre_m": dist_hull_pre,
            "e_sfm_p2_other_px": e_p2_oth,
            "e_sfm_p0_gtframe_other_px": e_p0_gt_oth,
            "e_plane_xgt_other_px": e_pl_xgt_oth,
            "e_sfm_p0_col_other_px": e_p0_col_oth,
            "e_sfm_p1_col_other_px": e_p1_col_oth,
            "e_plane_xgndpre_other_px": e_pl_pre_oth,
            "e_plane_xgt_col_other_px": e_pl_xgt_col_oth,
            "e_sfm_p2_loo_med_px": e_p2_loo_med,
            "e_sfm_p1_loo_med_px": e_p1_loo_med,
            "e_plane_xgt_on_loo_med_px": e_pl_xgt_on_loo_med,
            "e_plane_xgndpre_on_loo_med_px": e_pl_pre_on_loo_med,
            "n_p2_loo_ok": len(p2_loo_errs),
            "n_p1_loo_ok": len(p1_loo_errs),
            "n_neg_proj_plane_xgt": nneg_pl_xgt,
            "n_neg_proj_plane_pre": nneg_pl_pre,
            "delta_e_gtfree_px": e_pl_pre_oth - e_p0_col_oth,
            "delta_e_gtfree_p1_px": e_pl_pre_oth - e_p1_col_oth,
            "delta_e_gtfree_loo_px": e_pl_pre_on_loo_med - e_p1_loo_med,
            "delta_e_oracle_px": e_pl_xgt_oth - e_p2_loo_med,
            "delta_e_oracle_matched_loo_px": e_pl_xgt_on_loo_med - e_p2_loo_med,
            "delta_e_oracle_p2other_px": e_pl_xgt_oth - e_p2_oth,
            "delta_e_xgt_col_px": e_pl_xgt_col_oth - e_p1_col_oth,
        })

    # Verify algebraic identity exactness
    print(f"  [PASS] max |r_p0 + delta_r_retri + delta_r_pose - r_p2| = {max_decomp_err:.2e} m", flush=True)
    assert max_decomp_err < 1e-12, f"Algebraic decomposition error too large: {max_decomp_err}"

    # --- Sanity: frame-index shift check for GT Camera2 pose alignment ---
    shift_check = {}
    for shift in (-2, -1, 0, 1, 2):
        meds = []
        for fids_s, uvs_s, _ in shift_test_samples:
            f_sh = fids_s + shift
            ok = (f_sh >= 0) & (f_sh < n_gt_frames)
            if int(np.sum(ok)) < 2:
                continue
            r_sh = triangulate_multiview_dlt_and_refine(
                K, gt_R_cw[f_sh[ok]], gt_t_cw[f_sh[ok]], uvs_s[ok],
                refine_loss="linear", min_parallax_deg=0.05, rank_ratio_thresh=1e-6,
            )
            if r_sh["ok"]:
                meds.append(r_sh["reproj_med_px"])
        shift_check[f"shift_{shift:+d}"] = {
            "n_ok": len(meds),
            "reproj_med_px": float(np.median(meds)) if meds else float("nan"),
        }
    print(
        f"  GT pose shift check (reproj med px): "
        + ", ".join(f"{k}={v['reproj_med_px']:.3f}" for k, v in shift_check.items()),
        flush=True,
    )

    # --- Summary statistics on common valid set (all corr & unique pid) ---
    def _build_paired_stats(rows_subset: list[dict[str, Any]]) -> dict[str, Any]:
        r0 = np.array([r["r_p0"] for r in rows_subset], dtype=np.float64)
        r1 = np.array([r["r_p1"] for r in rows_subset], dtype=np.float64)
        r2 = np.array([r["r_p2"] for r in rows_subset], dtype=np.float64)
        dr_retri = np.array([r["delta_r_retri"] for r in rows_subset], dtype=np.float64)
        dr_pose = np.array([r["delta_r_pose"] for r in rows_subset], dtype=np.float64)
        z0 = np.array([r["p0_z"] for r in rows_subset], dtype=np.float64)
        z1 = np.array([r["p1_z"] for r in rows_subset], dtype=np.float64)
        z2 = np.array([r["p2_z"] for r in rows_subset], dtype=np.float64)
        e1 = np.array([r["p1_reproj_med_px"] for r in rows_subset], dtype=np.float64)
        e2 = np.array([r["p2_reproj_med_px"] for r in rows_subset], dtype=np.float64)
        par1 = np.array([r["p1_parallax_deg"] for r in rows_subset], dtype=np.float64)
        par2 = np.array([r["p2_parallax_deg"] for r in rows_subset], dtype=np.float64)
        return {
            "n": len(rows_subset),
            "r_p0": _stats(r0, r0),
            "r_p1": _stats(r1, r0),
            "r_p2": _stats(r2, r0),
            "delta_r_retri_p1_minus_p0": _stats(dr_retri),
            "delta_r_pose_p2_minus_p1": _stats(dr_pose),
            "dz_p1_minus_p0_m": _stats(z1 - z0),
            "dz_p2_minus_p1_m": _stats(z2 - z1),
            "dz_p2_minus_p0_m": _stats(z2 - z0),
            "p1_p0_3d_dist_m": _stats(np.array([r["p1_p0_dist_m"] for r in rows_subset])),
            "p2_p1_3d_dist_m": _stats(np.array([r["p2_p1_dist_m"] for r in rows_subset])),
            "p1_reproj_med_px": _stats(e1),
            "p2_reproj_med_px": _stats(e2),
            "p1_parallax_deg": _stats(par1),
            "p2_parallax_deg": _stats(par2),
            "n_obs": _stats(np.array([r["n_obs"] for r in rows_subset], dtype=np.float64)),
            "pct_r_p2_same_sign_as_p0": float(100.0 * np.mean(np.sign(r2) == np.sign(r0))) if len(r0) else float("nan"),
            "ratio_med_r_p2_over_p0": float(np.median(r2) / np.median(r0)) if (len(r0) and abs(np.median(r0)) > 1e-12) else float("nan"),
            "ratio_med_abs_r_p2_over_p0": float(np.median(np.abs(r2)) / np.median(np.abs(r0))) if (len(r0) and np.median(np.abs(r0)) > 1e-12) else float("nan"),
        }

    common_rows = [r for r in retri_rows if r["common_valid"]]
    seen_pids: set[int] = set()
    common_uniq_rows = []
    for r in common_rows:
        if r["sfm_pid"] not in seen_pids:
            seen_pids.add(r["sfm_pid"])
            common_uniq_rows.append(r)

    per_win_stats = {}
    for wi in sorted({r["win_idx"] for r in common_rows}):
        per_win_stats[f"win_{wi}"] = _build_paired_stats([r for r in common_rows if r["win_idx"] == wi])

    per_seg_stats = {}
    for si in sorted({r["seg_id"] for r in common_rows}):
        per_seg_stats[f"seg_{si}"] = _build_paired_stats([r for r in common_rows if r["seg_id"] == si])

    # Robust soft_l1 summary
    rob_summary = {
        "p1_status_counts": dict(p1_rob_status_counts),
        "p2_status_counts": dict(p2_rob_status_counts),
        "n_common_valid": len(rob_records),
        "r_p0": _stats(np.array([x["r_p0"] for x in rob_records])),
        "r_p1_soft_l1": _stats(np.array([x["r_p1"] for x in rob_records])),
        "r_p2_soft_l1": _stats(np.array([x["r_p2"] for x in rob_records])),
        "delta_r_retri_soft_l1": _stats(np.array([x["delta_r_retri"] for x in rob_records])),
        "delta_r_pose_soft_l1": _stats(np.array([x["delta_r_pose"] for x in rob_records])),
        "p1_reproj_med_px": _stats(np.array([x["p1_reproj_med_px"] for x in rob_records])),
        "p2_reproj_med_px": _stats(np.array([x["p2_reproj_med_px"] for x in rob_records])),
    }

    # --- Local camera pose & scale drift diagnostic ---
    pose_drift_by_seg = {}
    for si in sorted(seg_obs_fids.keys()):
        f_list = sorted(seg_obs_fids[si])
        span = list(range(min(f_list), max(f_list) + 1))
        pose_drift_by_seg[f"seg_{si}"] = _compute_pose_drift_stats(
            span, col_fid_to_idx, col_R_cw_raw, col_t_cw_raw, gt_R_cw, gt_t_cw, seg_scales[si]
        )
    pose_drift_by_win = {}
    for wi in sorted(win_obs_fids.keys()):
        f_list = sorted(win_obs_fids[wi])
        span = list(range(min(f_list), max(f_list) + 1))
        pose_drift_by_win[f"win_{wi}"] = _compute_pose_drift_stats(
            span, col_fid_to_idx, col_R_cw_raw, col_t_cw_raw, gt_R_cw, gt_t_cw, win_scales[wi]
        )

    # --- Part C multi-view verification summary ---
    def _mv_arr(key: str) -> np.ndarray:
        return np.array([r[key] for r in mv_rows], dtype=np.float64)

    abs_r_p0 = np.abs(_mv_arr("r_p0"))
    abs_r_p2 = np.abs(_mv_arr("r_p2"))
    mv_summary = {
        "n_evaluated": len(mv_rows),
        "n_ref_is_anchor": int(sum(1 for r in mv_rows if r["ref_is_anchor"])),
        "ray_gt_status_counts": dict(ray_gt_status_counts),
        "ray_pre_status_counts": dict(ray_pre_status_counts),
        "ray_xgt_col_status_counts": dict(ray_xgt_col_status_counts),
        "hull_ok_count": int(sum(1 for r in mv_rows if r["hull_ok"])),
        "inside_hull_gt_count": int(sum(1 for r in mv_rows if r["inside_hull_gt"])),
        "inside_hull_gt_pct": float(100.0 * np.mean([r["inside_hull_gt"] for r in mv_rows])) if mv_rows else float("nan"),
        "inside_hull_gndpre_count": int(sum(1 for r in mv_rows if r["inside_hull_gndpre"])),
        "inside_hull_gndpre_pct": float(100.0 * np.mean([r["inside_hull_gndpre"] for r in mv_rows])) if mv_rows else float("nan"),
        "dist_to_hull_gt_m": _stats(_mv_arr("dist_to_hull_gt_m")),
        "dist_to_hull_gndpre_m": _stats(_mv_arr("dist_to_hull_gndpre_m")),
        "reproj_stats_px": {
            "e_sfm_p2_other": _stats(_mv_arr("e_sfm_p2_other_px")),
            "e_sfm_p0_gtframe_other": _stats(_mv_arr("e_sfm_p0_gtframe_other_px")),
            "e_plane_xgt_other": _stats(_mv_arr("e_plane_xgt_other_px")),
            "e_sfm_p0_col_other": _stats(_mv_arr("e_sfm_p0_col_other_px")),
            "e_sfm_p1_col_other": _stats(_mv_arr("e_sfm_p1_col_other_px")),
            "e_plane_xgndpre_other": _stats(_mv_arr("e_plane_xgndpre_other_px")),
            "e_plane_xgt_col_other": _stats(_mv_arr("e_plane_xgt_col_other_px")),
            "e_sfm_p2_loo_med": _stats(_mv_arr("e_sfm_p2_loo_med_px")),
            "e_sfm_p1_loo_med": _stats(_mv_arr("e_sfm_p1_loo_med_px")),
            "e_plane_xgt_on_loo_med": _stats(_mv_arr("e_plane_xgt_on_loo_med_px")),
            "e_plane_xgndpre_on_loo_med": _stats(_mv_arr("e_plane_xgndpre_on_loo_med_px")),
        },
        "delta_e_stats_px": {
            "delta_e_gtfree": _stats(_mv_arr("delta_e_gtfree_px")),
            "delta_e_gtfree_p1": _stats(_mv_arr("delta_e_gtfree_p1_px")),
            "delta_e_gtfree_loo": _stats(_mv_arr("delta_e_gtfree_loo_px")),
            "delta_e_oracle_p2loo": _stats(_mv_arr("delta_e_oracle_px")),
            "delta_e_oracle_matched_loo": _stats(_mv_arr("delta_e_oracle_matched_loo_px")),
            "delta_e_oracle_p2other": _stats(_mv_arr("delta_e_oracle_p2other_px")),
            "delta_e_xgt_col": _stats(_mv_arr("delta_e_xgt_col_px")),
        },
        "gtfree_exceed_rates_pct": {
            f"gt_{thr:.1f}px": float(100.0 * np.mean(_mv_arr("delta_e_gtfree_px")[np.isfinite(_mv_arr("delta_e_gtfree_px"))] > thr))
            if np.any(np.isfinite(_mv_arr("delta_e_gtfree_px"))) else float("nan")
            for thr in (1.0, 2.0, 5.0, 10.0)
        },
        "oracle_exceed_rates_pct": {
            f"gt_{thr:.1f}px": float(100.0 * np.mean(_mv_arr("delta_e_oracle_px")[np.isfinite(_mv_arr("delta_e_oracle_px"))] > thr))
            if np.any(np.isfinite(_mv_arr("delta_e_oracle_px"))) else float("nan")
            for thr in (1.0, 2.0, 5.0, 10.0)
        },
        "discriminability_vs_abs_r_p0": {
            "delta_e_gtfree": _discriminability_report(_mv_arr("delta_e_gtfree_px"), abs_r_p0, "delta_e_gtfree vs |r_P0|"),
            "delta_e_gtfree_p1": _discriminability_report(_mv_arr("delta_e_gtfree_p1_px"), abs_r_p0, "delta_e_gtfree_p1 vs |r_P0|"),
            "delta_e_oracle_p2loo": _discriminability_report(_mv_arr("delta_e_oracle_px"), abs_r_p0, "delta_e_oracle_p2loo vs |r_P0|"),
            "delta_e_oracle_matched_loo": _discriminability_report(_mv_arr("delta_e_oracle_matched_loo_px"), abs_r_p0, "delta_e_oracle_matched_loo vs |r_P0|"),
            "delta_e_xgt_col": _discriminability_report(_mv_arr("delta_e_xgt_col_px"), abs_r_p0, "delta_e_xgt_col vs |r_P0|"),
        },
        "discriminability_vs_abs_r_p2": {
            "delta_e_gtfree": _discriminability_report(_mv_arr("delta_e_gtfree_px"), abs_r_p2, "delta_e_gtfree vs |r_P2|"),
            "delta_e_gtfree_p1": _discriminability_report(_mv_arr("delta_e_gtfree_p1_px"), abs_r_p2, "delta_e_gtfree_p1 vs |r_P2|"),
            "delta_e_oracle_p2loo": _discriminability_report(_mv_arr("delta_e_oracle_px"), abs_r_p2, "delta_e_oracle_p2loo vs |r_P2|"),
            "delta_e_oracle_matched_loo": _discriminability_report(_mv_arr("delta_e_oracle_matched_loo_px"), abs_r_p2, "delta_e_oracle_matched_loo vs |r_P2|"),
            "delta_e_xgt_col": _discriminability_report(_mv_arr("delta_e_xgt_col_px"), abs_r_p2, "delta_e_xgt_col vs |r_P2|"),
        },
    }

    # --- Section 5: Translation Update Impact (replacing ONLY Wall_X) ---
    is_wx = corr_G_id == 1
    is_non_wx = ~is_wx
    is_common_wx = np.array([i in common_valid_corr for i in range(len(corr_G_id))], dtype=bool)
    keep_common = is_non_wx | is_common_wx

    P_c_p1 = corr_P_c.copy()
    P_c_p2 = corr_P_c.copy()
    for ci_int, p1_vec in P1_by_corr.items():
        P_c_p1[ci_int] = p1_vec
    for ci_int, p2_vec in P2_by_corr.items():
        P_c_p2[ci_int] = p2_vec

    conditions = [
        ("P0_full", np.ones(len(corr_G_id), dtype=bool), corr_P_c),
        ("P0_common", keep_common, corr_P_c),
        ("P1_common", keep_common, P_c_p1),
        ("P2_common", keep_common, P_c_p2),
        ("NO_WallX", is_non_wx, corr_P_c),
    ]
    starts = [
        ("from_X_GT", X_gt),
        ("from_X_GndPre", X_pre),
    ]
    impact_rows: list[dict[str, Any]] = []
    for start_name, X_start in starts:
        for cond_name, kmask, P_c_src in conditions:
            sub_corr = {
                "P_c": P_c_src[kmask],
                "C_p": corr_C_p[kmask],
                "N_p": corr_N_p[kmask],
            }
            X_new, diag = run_d1_coarse_it0_step(X_start, sub_corr, f_scale=0.10, eig_thresh=1.0)
            if start_name == "from_X_GndPre" and cond_name == "P0_full":
                repro_diff = float(np.max(np.abs(X_new - X_c0)))
                assert repro_diff < 1e-11, f"Baseline C0 reproduction mismatch on Seq {seq}: {repro_diff}"
                print(f"  [PASS] Seq {seq} P0_full from_X_GndPre matches cached X_c0 (max diff={repro_diff:.2e})", flush=True)
            ev = _eval_translation_dict(X_new, X_start, X_gt)
            eigs = diag["eigvals_htt"]
            sub_g = corr_G_id[kmask]
            wx_sub_mask = sub_g == 1
            if np.any(wx_sub_mask):
                # Oriented residuals for Wall_X at X_start
                wx_oris = np.array([
                    _orient_normal_toward_cam_z(sub_corr["N_p"][k], R_gt)
                    for k in np.flatnonzero(wx_sub_mask)
                ])
                wx_r_before = np.array([
                    _plane_residual(sub_corr["P_c"][k], sub_corr["C_p"][k], wx_oris[j], X_start)
                    for j, k in enumerate(np.flatnonzero(wx_sub_mask))
                ])
                wx_r_med = float(np.median(wx_r_before))
            else:
                wx_r_med = float("nan")
            impact_rows.append({
                "seq": seq,
                "start_point": start_name,
                "condition": cond_name,
                "n_total": int(np.sum(kmask)),
                "n_ground": int(np.sum(sub_g == 0)),
                "n_wall_x": int(np.sum(sub_g == 1)),
                "n_wall_y": int(np.sum(sub_g == 2)),
                "init_tz_err_cm": float((X_start[2, 3] - X_gt[2, 3]) * 100.0),
                "obs_dim": int(diag["obs_dim"]),
                "eig0_htt": float(eigs[0]),
                "eig1_htt": float(eigs[1]),
                "eig2_htt": float(eigs[2]),
                "wx_r_before_med_m": wx_r_med,
                **ev,
                "opt_success": bool(diag["opt_success"]),
                "opt_nfev": int(diag["opt_nfev"]),
            })

    summary = {
        "seq": seq,
        "git_commit": meta["git_commit"],
        "s_ref": meta["s_ref"],
        "K_segments": meta["K_segments"],
        "scale_raw_to_metric_per_seg": meta["scale_raw_to_metric_per_seg"],
        "normal_orientation_sanity": {
            "n_wall_x": int(len(wx_indices)),
            "n_j_tz_negative": sanity_n_jtz_neg,
            "n_r_p0_negative": sanity_n_neg_r,
        },
        "observations": {
            "n_wall_x_corr": int(len(wx_indices)),
            "n_wall_x_uniq_pid": int(len({int(corr_sfm_pid[i]) for i in wx_indices})),
            "obs_dropped_col": int(obs_dropped_col_total),
            "obs_dropped_gt": int(obs_dropped_gt_total),
        },
        "retriangulation_failures": {
            "p1_status_counts": dict(p1_status_counts),
            "p2_status_counts": dict(p2_status_counts),
            "n_common_valid": int(len(common_rows)),
            "n_common_valid_uniq_pid": int(len(common_uniq_rows)),
            "p1_failures": p1_fail_details,
            "p2_failures": p2_fail_details,
        },
        "algebraic_decomposition_max_err_m": float(max_decomp_err),
        "gt_pose_frame_shift_sanity": shift_check,
        "paired_stats_common_all_corr": _build_paired_stats(common_rows),
        "paired_stats_common_uniq_pid": _build_paired_stats(common_uniq_rows),
        "paired_stats_by_window": per_win_stats,
        "paired_stats_by_segment": per_seg_stats,
        "robust_soft_l1_sensitivity": rob_summary,
        "local_pose_and_scale_drift": {
            "by_segment": pose_drift_by_seg,
            "by_window": pose_drift_by_win,
        },
        "multiview_verification": mv_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  Done Seq {seq} in {summary['elapsed_s']:.1f}s | common_valid={len(common_rows)}/{len(wx_indices)} "
        f"| med r: P0={summary['paired_stats_common_all_corr']['r_p0']['median']:+.4f}, "
        f"P1={summary['paired_stats_common_all_corr']['r_p1']['median']:+.4f}, "
        f"P2={summary['paired_stats_common_all_corr']['r_p2']['median']:+.4f} m",
        flush=True,
    )
    return retri_rows, mv_rows, impact_rows, summary


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["04", "06"])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    all_retri: list[dict[str, Any]] = []
    all_mv: list[dict[str, Any]] = []
    all_impact: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for seq in args.seqs:
        r_rows, m_rows, i_rows, s = analyze_seq(seq, args.cache_dir)
        all_retri.extend(r_rows)
        all_mv.extend(m_rows)
        all_impact.extend(i_rows)
        summaries[f"seq_{seq}"] = s

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(all_retri, out_dir / "retriangulation_per_landmark.csv")
    _write_csv(all_mv, out_dir / "multiview_verification.csv")
    _write_csv(all_impact, out_dir / "translation_update_impact.csv")

    json_path = out_dir / "retriangulation_summary.json"
    json_path.write_text(json.dumps(summaries, indent=2, default=_json_default))
    print(f"Wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
