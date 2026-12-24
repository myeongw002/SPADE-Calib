#!/usr/bin/env python3
"""SPADE-EXP-104 Module 2: Plane extraction, Map integration, Duplicate policy,
LiDAR trajectory evaluation, and D1 + Always 6-DoF DT Calibration evaluation.

Strictly does NOT modify any existing default solver, threshold, or prior result.
GT is used strictly for post-hoc evaluation and explicit GT-fixed residual diagnostics.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes, _load_planes_csv, transform_and_classify_planes
from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2
from exp101_cluster_guard import build_window_plane_groups, evaluate_cluster_observability
from exp104_window_and_pgo import (
    WindowSpec,
    compute_overlap_consistency,
    interpolate_segment_poses,
    project_so3,
    se3_inv,
    so3_log,
)
from extract_exp099_wallx_cache import run_d1_coarse_it0_step
from analyze_exp100_pca_and_calib import extract_iter_correspondences
from spade_calib.evaluation.kitti import kitti_gt_camera_lidar

DEFAULT_EXP104_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp104_cache"
)
STREAM_PLANE_BIN = DEFAULT_EXP104_CACHE / "exp104_plane_extract_cli"
KITTI = Path("/media/myungw00/256GB_SSD/kitti")

ALL_CONDITIONS: tuple[str, ...] = (
    "W0_LEGACY",
    "W1_FULL_NONOVERLAP",
    "W2_FULL_OVERLAP",
    "W3_OVERLAP_PGO_LOCAL",
    "W4_OVERLAP_PGO_GLOBAL",
    "W5_GLIM_GLOBAL",
)
LIDAR_LAGS_FRAMES: tuple[int, ...] = (1, 2, 10, 30, 60)


# ---------------------------------------------------------------------------
# Streaming Fixed-Pose Plane Extraction Wrapper
# ---------------------------------------------------------------------------
def extract_planes_streaming(
    frame_ids: Sequence[int],
    poses_world_lidar: np.ndarray,
    lidar_dir: Path,
    *,
    voxel_size: float = 2.0,
    min_range_m: float = 0.5,
    max_range_m: float = 65.0,
    eigen_ratio: float = 1.0 / 16.0,
    min_ps: int = 15,
    heldout_mod: int = 0,
    heldout_rem: int = 0,
    binary: Path = STREAM_PLANE_BIN,
) -> tuple[BALM2Planes, dict[str, Any]]:
    """Run streaming C++17 3-layer adaptive octree plane extractor with strict scan dedup."""
    fids = [int(f) for f in frame_ids]
    if len(fids) != len(set(fids)):
        raise ValueError("Duplicate frame IDs passed to extract_planes_streaming!")
    if len(fids) != len(poses_world_lidar):
        raise ValueError(f"Mismatch frame_ids ({len(fids)}) vs poses ({len(poses_world_lidar)})")
    if not binary.is_file():
        raise FileNotFoundError(f"Streaming extractor binary not found: {binary}")

    with tempfile.TemporaryDirectory(prefix="exp104_pln_") as td:
        td_p = Path(td)
        mf = td_p / "manifest.txt"
        out_csv = td_p / "planes.csv"
        out_meta = td_p / "meta.json"
        out_ho = td_p / "ho_stats.json"
        out_ho_pln = td_p / "ho_planes.csv"

        lines = []
        for f, T in zip(fids, poses_world_lidar):
            p = (lidar_dir / f"{f:06d}.bin").resolve()
            vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
            lines.append(f"{p} {vals}")
        mf.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            str(binary),
            "--manifest", str(mf),
            "--out-planes", str(out_csv),
            "--out-meta", str(out_meta),
            "--voxel-size", str(voxel_size),
            "--min-range", str(min_range_m),
            "--max-range", str(max_range_m),
            "--eigen-ratio", str(eigen_ratio),
            "--min-ps", str(min_ps),
        ]
        if heldout_mod > 0:
            cmd.extend([
                "--heldout-mod", str(heldout_mod),
                "--heldout-rem", str(heldout_rem),
                "--out-heldout-stats", str(out_ho),
                "--out-heldout-planes", str(out_ho_pln),
            ])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"exp104_plane_extract_cli failed ({proc.returncode}): {proc.stderr}")

        planes = _load_planes_csv(out_csv)
        meta = json.loads(out_meta.read_text())
        if heldout_mod > 0 and out_ho.is_file():
            meta["heldout"] = json.loads(out_ho.read_text())
        else:
            meta["heldout"] = None
        return planes, meta


def filter_and_classify_planes(
    planes_world: BALM2Planes,
    T_world_anchor: np.ndarray,
    *,
    max_anchor_dist_m: float | None = None,
) -> dict[str, np.ndarray]:
    """Transform world-frame planes into anchor LiDAR frame using exact legacy filter."""
    planes = transform_and_classify_planes(planes_world, T_world_anchor)
    lbl_arr = np.array(planes.labels)
    good = (
        (planes.n_scans >= 4)
        & (planes.n_points >= 60)
        & (planes.thickness_m <= 0.08)
        & (planes.eigenvalues[:, 1] >= 0.04)
        & np.isin(lbl_arr, ["ground", "wall"])
    )
    if max_anchor_dist_m is not None:
        dists = np.linalg.norm(planes.centroids, axis=1)
        good = good & (dists <= max_anchor_dist_m)

    c_p = planes.centroids[good]
    n_p = planes.normals[good].copy()
    th_p = planes.thickness_m[good]
    lbl_p = lbl_arr[good]
    vid_p = planes.voxel_id[good]
    eig_p = planes.eigenvalues[good]
    npts_p = planes.n_points[good]
    nsc_p = planes.n_scans[good]

    grp_p = np.zeros(len(c_p), dtype=np.int64)
    is_wall = lbl_p == "wall"
    is_wx = is_wall & (np.abs(n_p[:, 0]) >= np.abs(n_p[:, 1]))
    is_wy = is_wall & ~is_wx
    grp_p[is_wx] = 1
    grp_p[is_wy] = 2
    for i in range(len(c_p)):
        if grp_p[i] == 0:
            if n_p[i, 2] < 0:
                n_p[i] = -n_p[i]
        else:
            if np.dot(n_p[i], c_p[i]) > 0:
                n_p[i] = -n_p[i]

    return {
        "plane_c": c_p,
        "plane_n": n_p,
        "plane_th": th_p,
        "plane_grp": grp_p,
        "plane_voxel_id": vid_p,
        "plane_eigvals": eig_p,
        "plane_n_points": npts_p,
        "plane_n_scans": nsc_p,
        "plane_area_m2": math.pi * np.sqrt(np.maximum(eig_p[:, 1], 0.0) * np.maximum(eig_p[:, 2], 0.0)),
    }


def compute_plane_quality_metrics(items: list[dict[str, Any]], T_glim: np.ndarray, *, heldout_stats_list: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Aggregate plane quality, thickness per group, normal diversity, and physical clusters."""
    if not items:
        return {
            "n_planes": 0, "n_g": 0, "n_wx": 0, "n_wy": 0, "n_phys_clusters": 0,
            "th_all_med_cm": float("nan"), "th_all_p90_cm": float("nan"),
            "th_g_med_cm": float("nan"), "th_wx_med_cm": float("nan"), "th_wy_med_cm": float("nan"),
            "n_scans_med": float("nan"), "area_med_m2": float("nan"),
            "normal_cond": float("nan"), "ho_med_cm": float("nan"), "ho_p90_cm": float("nan"),
            "dup_plane_ratio": float("nan"),
        }
    ths = np.concatenate([it["plane_th"] for it in items if len(it["plane_th"]) > 0])
    grps = np.concatenate([it["plane_grp"] for it in items if len(it["plane_grp"]) > 0])
    nscs = np.concatenate([it["plane_n_scans"] for it in items if len(it["plane_n_scans"]) > 0])
    areas = np.concatenate([it["plane_area_m2"] for it in items if "plane_area_m2" in it and len(it["plane_area_m2"]) > 0])
    ns_all = np.vstack([it["plane_n"] for it in items if len(it["plane_n"]) > 0])
    cov_n = ns_all.T @ ns_all
    ev_n = np.linalg.eigvalsh(cov_n)
    n_cond = float(ev_n[-1] / max(ev_n[0], 1e-12))

    # GT-free cross-window physical cluster count (exact EXP-101 thresholds)
    grp_plan = build_window_plane_groups(items, T_glim=T_glim)
    n_clusters = int(grp_plan["summary"]["n_b2_xwin_clusters"])
    n_planes = int(len(ths))
    dup_ratio = float(1.0 - n_clusters / max(n_planes, 1))

    # Held-out scan point-to-plane residual (weighted median approx across segments/windows)
    ho_meds, ho_p90s = [], []
    if heldout_stats_list:
        for h in heldout_stats_list:
            if h and h.get("heldout_med_m") is not None:
                ho_meds.append(float(h["heldout_med_m"]) * 100.0)
                ho_p90s.append(float(h["heldout_p90_m"]) * 100.0)

    def _med(arr):
        return round(float(np.median(arr)) * 100.0, 4) if len(arr) else float("nan")

    return {
        "n_planes": n_planes,
        "n_g": int(np.sum(grps == 0)),
        "n_wx": int(np.sum(grps == 1)),
        "n_wy": int(np.sum(grps == 2)),
        "n_phys_clusters": n_clusters,
        "dup_plane_ratio": round(dup_ratio, 4),
        "th_all_med_cm": _med(ths),
        "th_all_p90_cm": round(float(np.percentile(ths, 90)) * 100.0, 4) if len(ths) else float("nan"),
        "th_g_med_cm": _med(ths[grps == 0]),
        "th_wx_med_cm": _med(ths[grps == 1]),
        "th_wy_med_cm": _med(ths[grps == 2]),
        "n_scans_med": round(float(np.median(nscs)), 2) if len(nscs) else float("nan"),
        "area_med_m2": round(float(np.median(areas)), 3) if len(areas) else float("nan"),
        "normal_cond": round(n_cond, 3),
        "ho_med_cm": round(float(np.median(ho_meds)), 4) if ho_meds else float("nan"),
        "ho_p90_cm": round(float(np.median(ho_p90s)), 4) if ho_p90s else float("nan"),
    }


# ---------------------------------------------------------------------------
# Window-Local SfM Point Collection + Segment-Level Dedup Policy
# ---------------------------------------------------------------------------
def build_sfm_points_for_windows(
    specs: list[WindowSpec],
    images_2d: dict[int, dict[str, Any]],
    tracks: list[Any],
    alpha_k: np.ndarray,
    *,
    dedup_by_closest_anchor: bool = False,
    max_cam_dist: float = 35.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect window-local metric SfM points matching extract_window_with_meta exactly.

    When dedup_by_closest_anchor=True, each unique point3D_id within a segment is
    assigned ONLY to the window whose anchor_frame is closest to that track's
    median observing frame (tie-break by lower win_idx).
    """
    # Map image_id -> frame_id once
    iid_to_fid = {int(rec["image_id"]): int(fid) for fid, rec in images_2d.items()}

    # Pre-index valid tracks per segment (fast frame-range filtering)
    win_img_sets = [
        {int(images_2d[f]["image_id"]) for f in range(sp.w_start, sp.w_stop) if f in images_2d}
        for sp in specs
    ]
    # Note: legacy extract_window_with_meta uses [frame_ids[0], frame_ids[-1]] inclusive
    win_img_sets = [
        {int(images_2d[f]["image_id"]) for f in range(sp.frame_ids[0], sp.frame_ids[-1] + 1) if f in images_2d}
        for sp in specs
    ]
    seg_to_wins: dict[int, list[int]] = {}
    for wi, sp in enumerate(specs):
        seg_to_wins.setdefault(sp.seg_id, []).append(wi)

    out_lists: list[dict[str, list[Any]]] = [
        {"pts_c": [], "pts_w": [], "pts_pid": []} for _ in specs
    ]
    raw_pair_count = 0
    dedup_pair_count = 0
    multi_assigned_pids = 0

    for tr in tracks:
        if len(tr.image_ids) < 4 or tr.error_px > 1.5:
            continue
        tr_iids = [int(iid) for iid in tr.image_ids]
        tr_fids = [iid_to_fid[iid] for iid in tr_iids if iid in iid_to_fid]
        if not tr_fids:
            continue
        f_min, f_max = min(tr_fids), max(tr_fids)
        med_f = float(np.median(tr_fids))

        # Check which windows can observe this track (fast bounding box filter)
        hits_by_seg: dict[int, list[tuple[int, np.ndarray, float]]] = {}
        for wi, sp in enumerate(specs):
            if f_max < sp.frame_ids[0] or f_min > sp.frame_ids[-1]:
                continue
            anc = sp.anchor_frame
            if anc not in images_2d:
                continue
            n_wo = sum(1 for iid in tr_iids if iid in win_img_sets[wi])
            if n_wo < 3:
                continue
            anc_im = images_2d[anc]
            pc = float(alpha_k[sp.seg_id]) * (anc_im["R_cw"] @ tr.xyz + anc_im["t_cw"])
            rng = float(np.linalg.norm(pc))
            if 2.0 <= rng <= max_cam_dist:
                hits_by_seg.setdefault(sp.seg_id, []).append((wi, pc, rng))

        for seg_id, cands in hits_by_seg.items():
            raw_pair_count += len(cands)
            if len(cands) > 1:
                multi_assigned_pids += 1
            if dedup_by_closest_anchor and len(cands) > 1:
                best = min(cands, key=lambda x: (abs(specs[x[0]].anchor_frame - med_f), specs[x[0]].win_id))
                chosen = [best]
            else:
                chosen = cands
            for wi, pc, rng in chosen:
                dedup_pair_count += 1
                out_lists[wi]["pts_c"].append(pc)
                out_lists[wi]["pts_w"].append(1.0 / math.sqrt(1.0 + (rng / 20.0) ** 2))
                out_lists[wi]["pts_pid"].append(int(tr.point_id))

    sfm_per_win = []
    for wi in range(len(specs)):
        ol = out_lists[wi]
        sfm_per_win.append({
            "sfm_c": np.asarray(ol["pts_c"], dtype=np.float64) if ol["pts_c"] else np.empty((0, 3), dtype=np.float64),
            "sfm_w": np.asarray(ol["pts_w"], dtype=np.float64) if ol["pts_w"] else np.empty(0, dtype=np.float64),
            "sfm_pid": np.asarray(ol["pts_pid"], dtype=np.int64) if ol["pts_pid"] else np.empty(0, dtype=np.int64),
        })
    stats = {
        "dedup_enabled": bool(dedup_by_closest_anchor),
        "raw_win_pt_pairs": raw_pair_count,
        "kept_win_pt_pairs": dedup_pair_count,
        "multi_window_pid_hits": multi_assigned_pids,
        "dup_reduction_pct": round(100.0 * (raw_pair_count - dedup_pair_count) / max(raw_pair_count, 1), 2),
    }
    return sfm_per_win, stats


# ---------------------------------------------------------------------------
# GT LiDAR Trajectory Loader & RPE Evaluation
# ---------------------------------------------------------------------------
def load_gt_lidar_poses(seq: str, kitti_root: Path = KITTI) -> np.ndarray:
    poses_path = kitti_root / f"data_odometry_poses/poses/{seq}.txt"
    calib_path = kitti_root / f"data_odometry_calib/sequences/{seq}/calib.txt"
    raw = np.loadtxt(poses_path, dtype=np.float64, ndmin=2)
    G = np.repeat(np.eye(4, dtype=np.float64)[None], len(raw), axis=0)
    G[:, :3, :] = raw.reshape(-1, 3, 4)
    T_c0_l = kitti_gt_camera_lidar(calib_path, 0)
    L = G @ T_c0_l
    for i in range(len(L)):
        L[i, :3, :3] = project_so3(L[i, :3, :3])
    return L


def eval_lidar_rpe_for_segment(
    T_est_by_fid: dict[int, np.ndarray],
    T_gt_all: np.ndarray,
    seg_a: int,
    seg_b: int,
    *,
    lags: tuple[int, ...] = LIDAR_LAGS_FRAMES,
    allowed_pairs_by_lag: dict[int, set[tuple[int, int]]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Compute within-segment LiDAR RPE for requested frame lags."""
    out: dict[int, dict[str, Any]] = {}
    for lag in lags:
        if allowed_pairs_by_lag is not None:
            pairs = sorted(allowed_pairs_by_lag.get(lag, set()))
        else:
            pairs = [
                (f, f + lag)
                for f in range(seg_a, seg_b - lag)
                if (f in T_est_by_fid) and ((f + lag) in T_est_by_fid)
            ]
        t_errs, r_errs = [], []
        for fi, fj in pairs:
            if fi not in T_est_by_fid or fj not in T_est_by_fid:
                continue
            Ze = se3_inv(T_est_by_fid[fi]) @ T_est_by_fid[fj]
            Zg = se3_inv(T_gt_all[fi]) @ T_gt_all[fj]
            D = se3_inv(Zg) @ Ze
            t_errs.append(float(np.linalg.norm(D[:3, 3])))
            r_errs.append(math.degrees(np.linalg.norm(so3_log(D[:3, :3]))))
        if t_errs:
            ta, ra = np.asarray(t_errs), np.asarray(r_errs)
            out[lag] = {
                "n_pairs": len(ta),
                "t_med_cm": float(np.median(ta) * 100.0),
                "t_rmse_cm": float(np.sqrt(np.mean(ta * ta)) * 100.0),
                "t_p90_cm": float(np.percentile(ta, 90) * 100.0),
                "r_med_deg": float(np.median(ra)),
                "r_rmse_deg": float(np.sqrt(np.mean(ra * ra))),
                "r_p90_deg": float(np.percentile(ra, 90)),
            }
        else:
            out[lag] = {
                "n_pairs": 0, "t_med_cm": float("nan"), "t_rmse_cm": float("nan"),
                "t_p90_cm": float("nan"), "r_med_deg": float("nan"),
                "r_rmse_deg": float("nan"), "r_p90_deg": float("nan"),
            }
    return out


def eval_lidar_anchor_and_endpoint(
    T_est_by_fid: dict[int, np.ndarray],
    T_gt_all: np.ndarray,
    anchor_fid: int,
    fids: Sequence[int],
) -> dict[str, float]:
    """Compute anchor-relative translation/rotation RMSE and endpoint drift."""
    if anchor_fid not in T_est_by_fid or not fids:
        return {"anc_t_rmse_cm": float("nan"), "anc_r_rmse_deg": float("nan"), "end_t_cm": float("nan"), "end_r_deg": float("nan")}
    Ta_e_inv = se3_inv(T_est_by_fid[anchor_fid])
    Ta_g_inv = se3_inv(T_gt_all[anchor_fid])
    t_errs, r_errs = [], []
    for f in fids:
        if f not in T_est_by_fid:
            continue
        Re_rel = Ta_e_inv @ T_est_by_fid[f]
        Rg_rel = Ta_g_inv @ T_gt_all[f]
        D = se3_inv(Rg_rel) @ Re_rel
        t_errs.append(float(np.linalg.norm(D[:3, 3])))
        r_errs.append(math.degrees(np.linalg.norm(so3_log(D[:3, :3]))))
    # Endpoint drift from first to last frame
    valid_f = [int(f) for f in fids if int(f) in T_est_by_fid]
    if len(valid_f) >= 2:
        f0, f1 = valid_f[0], valid_f[-1]
        Ze = se3_inv(T_est_by_fid[f0]) @ T_est_by_fid[f1]
        Zg = se3_inv(T_gt_all[f0]) @ T_gt_all[f1]
        Dend = se3_inv(Zg) @ Ze
        end_t = float(np.linalg.norm(Dend[:3, 3]) * 100.0)
        end_r = float(math.degrees(np.linalg.norm(so3_log(Dend[:3, :3]))))
    else:
        end_t = end_r = float("nan")
    return {
        "anc_t_rmse_cm": float(np.sqrt(np.mean(np.square(t_errs))) * 100.0) if t_errs else float("nan"),
        "anc_r_rmse_deg": float(np.sqrt(np.mean(np.square(r_errs)))) if r_errs else float("nan"),
        "end_t_cm": end_t,
        "end_r_deg": end_r,
    }


# ---------------------------------------------------------------------------
# Correspondence & Calibration Evaluation (Unmodified D1 + Always 6-DoF DT)
# ---------------------------------------------------------------------------
def evaluate_condition_calibration(
    seq: str,
    cond_name: str,
    X_he: np.ndarray,
    X_gt: np.ndarray,
    K: np.ndarray,
    dt_frames: list[dict[str, Any]],
    items: list[dict[str, Any]],
    T_glim: np.ndarray,
    *,
    dedup_stats: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run GndPre -> D1 C3 -> Always 6-DoF DT + detailed diagnostics (100% GT-free solver!)."""
    t0 = time.perf_counter()
    # Filter empty windows (must have both planes and SfM pts)
    active_items = [it for it in items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    t_pre0 = time.perf_counter()
    X_pre, _ = estimate_ground_offset_prealign(X_he, active_items)
    pre_s = time.perf_counter() - t_pre0

    # Coarse_it0 correspondence & GT-free B2 cluster dominance diagnostics
    corr0 = extract_iter_correspondences(X_pre, active_items, 0)
    n_tot_c0 = len(corr0["G_id"])
    n_uniq_pid_c0 = int(len(np.unique(corr0["sfm_pid"]))) if n_tot_c0 else 0
    if n_tot_c0:
        uniq_pl_keys = {(int(w), int(p)) for w, p in zip(corr0["win_idx"], corr0["pln_idx"])}
        n_uniq_pln_c0 = len(uniq_pl_keys)
        grp_plan = build_window_plane_groups(active_items, T_glim=T_glim)
        b2_per_win = grp_plan["mode_groups"]["B2"]
        cl_ids_c0 = np.array([int(b2_per_win[int(w)][int(p)]) for w, p in zip(corr0["win_idx"], corr0["pln_idx"])], dtype=np.int64)
        n_uniq_cl_c0 = int(len(np.unique(cl_ids_c0)))
        obs_c0 = evaluate_cluster_observability(
            corr0["P_c"], corr0["C_p"], corr0["N_p"], cl_ids_c0,
            X_pre[:3, :3], X_pre[:3, 3], c_scale=0.10, mode="B2", eig_thresh=1.0,
        )
        ds = obs_c0["htt_dir_stats"][0]  # weakest direction
        weak_dom = float(ds["dominance"])
        weak_neff = float(ds["N_eff"])
        weak_lam = float(ds["lambda_j"])
        weak_loo = float(ds["I_loo"])
        obs_dim_b2_loo = int(obs_c0["obs_dim_htt_loo"])
    else:
        n_uniq_pln_c0 = n_uniq_cl_c0 = obs_dim_b2_loo = 0
        weak_dom = weak_neff = weak_lam = weak_loo = float("nan")

    # GT-fixed residuals at Coarse_it0 (diagnostic only!)
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    res_gt_c0 = {0: float("nan"), 1: float("nan"), 2: float("nan")}
    if n_tot_c0:
        r_gt = np.einsum("ij,ij->i", (corr0["P_c"] - t_gt) @ R_gt - corr0["C_p"], corr0["N_p"]) * 100.0
        for g in (0, 1, 2):
            gm = corr0["G_id"] == g
            if np.any(gm):
                res_gt_c0[g] = round(float(np.median(r_gt[gm])), 3)

    # Unmodified D1 C3 solver
    t_c30 = time.perf_counter()
    X_c3, c3_dg = solve_p2plane_twostage_degguard(
        X_pre, active_items, eig_thresh=1.0, rot_eig_thresh=10.0,
        use_schur_deg=True, legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
    )
    c3_s = time.perf_counter() - t_c30

    # GT re-matched residual at Final C3 (diagnostic only!)
    corr_f = extract_iter_correspondences(X_c3, active_items, 5)
    res_gt_f = {0: float("nan"), 1: float("nan"), 2: float("nan")}
    if len(corr_f["G_id"]):
        rf_gt = np.einsum("ij,ij->i", (corr_f["P_c"] - t_gt) @ R_gt - corr_f["C_p"], corr_f["N_p"]) * 100.0
        for g in (0, 1, 2):
            gm = corr_f["G_id"] == g
            if np.any(gm):
                res_gt_f[g] = round(float(np.median(rf_gt[gm])), 3)

    # Unmodified Always 6-DoF DT refinement (EXP-098 A2)
    t_dt0 = time.perf_counter()
    X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True)
    dt_s = time.perf_counter() - t_dt0

    # Correct DT keys (fixing EXP-103 NaN/-1 bug!)
    dt_n_dt = int(dt_dg.get("n_dt", 0))
    dt_med_px = dt_dg.get("med_dt_px", float("nan"))
    dt_med_px = float(dt_med_px) if dt_med_px is not None else float("nan")
    dt_oob = float(dt_dg.get("oob_ratio", float("nan")))
    dt_ok = bool(dt_dg.get("opt_success", False))
    dt_status = dt_dg.get("opt_status", "")

    ev_he = pack_eval(X_he, X_gt)
    ev_pre = pack_eval(X_pre, X_gt)
    ev_c3 = pack_eval(X_c3, X_gt)
    ev_dt = pack_eval(X_dt, X_gt)

    cal_row = {
        "seq": seq, "cond": cond_name, "n_win_active": len(active_items),
        "he_t_cm": ev_he["t_cm"], "he_r_deg": ev_he["r_deg"],
        "pre_t_cm": ev_pre["t_cm"], "pre_r_deg": ev_pre["r_deg"],
        "c3_t_cm": ev_c3["t_cm"],
        "c3_tx_cm": ev_c3["xyz_cm"][0], "c3_ty_cm": ev_c3["xyz_cm"][1], "c3_tz_cm": ev_c3["xyz_cm"][2],
        "c3_r_deg": ev_c3["r_deg"],
        "c3_status": str(c3_dg["status"]), "c3_deg": bool(c3_dg["degenerate"]),
        "c3_obs_dim": int(c3_dg["obs_dim"]),
        "c3_eig_min_htt": round(float(min(c3_dg.get("eigvals_htt", [0.0]))), 5),
        "c3_eig_min_htm": round(float(min(c3_dg.get("eigvals_ht_marg", [0.0]))), 5),
        "c3_eig_min_hrr": round(float(min(c3_dg.get("eigvals_hrr", [0.0]))), 5),
        "c3_n_total": int(c3_dg["n_total"]),
        "c3_n_g": int(c3_dg["n_groups"][0]), "c3_n_wx": int(c3_dg["n_groups"][1]), "c3_n_wy": int(c3_dg["n_groups"][2]),
        "dt_t_cm": ev_dt["t_cm"],
        "dt_tx_cm": ev_dt["xyz_cm"][0], "dt_ty_cm": ev_dt["xyz_cm"][1], "dt_tz_cm": ev_dt["xyz_cm"][2],
        "dt_r_deg": ev_dt["r_deg"],
        "dt_n_dt": dt_n_dt, "dt_med_dt_px": round(dt_med_px, 3) if math.isfinite(dt_med_px) else float("nan"),
        "dt_oob_ratio": round(dt_oob, 4), "dt_opt_ok": dt_ok, "dt_opt_status": dt_status,
        "joint_ok_5cm_02deg": bool((ev_dt["t_cm"] < 5.0) and (ev_dt["r_deg"] < 0.2)),
        "gndpre_s": round(pre_s, 3), "c3_s": round(c3_s, 3), "dt_s": round(dt_s, 3),
        "total_calib_s": round(time.perf_counter() - t0, 3),
    }

    trace_rows = []
    for il in c3_dg.get("iter_logs", []):
        trace_rows.append({
            "seq": seq, "cond": cond_name,
            "iter": int(il.get("iter", -1)),
            "stage": "fine" if int(il.get("iter", -1)) >= 3 else "coarse",
            "status": str(il.get("status", "")),
            "n_total": int(il.get("n_total", 0)),
            "n_g": int(il.get("n_groups", [0, 0, 0])[0]),
            "n_wx": int(il.get("n_groups", [0, 0, 0])[1]),
            "n_wy": int(il.get("n_groups", [0, 0, 0])[2]),
            "obs_dim": int(il.get("obs_dim", 0)),
            "opt_success": bool(il.get("opt_success", False)),
        })

    corr_diag = {
        "seq": seq, "cond": cond_name,
        "c0_n_total": n_tot_c0,
        "c0_n_uniq_pid": n_uniq_pid_c0,
        "c0_n_uniq_plane": n_uniq_pln_c0,
        "c0_n_uniq_cluster": n_uniq_cl_c0,
        "c0_pid_repeat_ratio": round(n_tot_c0 / max(n_uniq_pid_c0, 1), 3) if n_uniq_pid_c0 else float("nan"),
        "c0_n_g": int(np.sum(corr0["G_id"] == 0)) if n_tot_c0 else 0,
        "c0_n_wx": int(np.sum(corr0["G_id"] == 1)) if n_tot_c0 else 0,
        "c0_n_wy": int(np.sum(corr0["G_id"] == 2)) if n_tot_c0 else 0,
        "c0_weak_lambda": round(weak_lam, 4),
        "c0_weak_loo": round(weak_loo, 4),
        "c0_weak_dominance": round(weak_dom, 4),
        "c0_weak_neff_cluster": round(weak_neff, 3),
        "c0_obs_dim_b2_loo": obs_dim_b2_loo,
        "c0_rgt_g_med_cm": res_gt_c0[0],
        "c0_rgt_wx_med_cm": res_gt_c0[1],
        "c0_rgt_wy_med_cm": res_gt_c0[2],
        "final_rgt_g_med_cm": res_gt_f[0],
        "final_rgt_wx_med_cm": res_gt_f[1],
        "final_rgt_wy_med_cm": res_gt_f[2],
        "sfm_raw_pairs": int(dedup_stats["raw_win_pt_pairs"]) if dedup_stats else -1,
        "sfm_kept_pairs": int(dedup_stats["kept_win_pt_pairs"]) if dedup_stats else -1,
        "sfm_dup_red_pct": float(dedup_stats["dup_reduction_pct"]) if dedup_stats else 0.0,
    }
    return cal_row, trace_rows, corr_diag
