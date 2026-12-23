#!/usr/bin/env python3
"""SPADE-EXP-100 Agent B: PCA Planarity, Normal Transitions, Fixed Wall_X, and Calibration.

Covers:
  - Part D: Local PCA planarity & normal transitions (P0 vs P0R..P5) + Wall_X normal audit
  - Part E-1: Fixed EXP-099 Wall_X correspondence evaluation (r_GT, Coarse_it0 dt_z)
  - Part E-2: Full re-matching Surface C3 + Always 6-DoF DT calibration per condition

Strictly read-only with respect to solver/pipeline code and Agent A's files.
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
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from analyze_exp099_wallx_structure import (  # noqa: E402
    CLUSTER_CENTROID_M,
    CLUSTER_NORM_DEG,
    CLUSTER_OFFSET_M,
    cluster_physical_planes,
    compute_residual,
    orient_wallx_normal,
)
from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard  # noqa: E402
from m3_ground_filter import filter_ground_correspondences  # noqa: E402
from eval_ground_prealign_all11 import estimate_ground_offset_prealign  # noqa: E402
from eval_normal_c2f_calib import attach_sfm_normals  # noqa: E402
from eval_p1_ablation_all11 import solve_dt_refine_v2  # noqa: E402
from extract_exp099_wallx_cache import run_d1_coarse_it0_step  # noqa: E402
from spade_calib.evaluation.kitti import evaluate_camera_lidar  # noqa: E402

DEFAULT_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
DEFAULT_OUT_DIR = ROOT / "results/lidar_guided_sfm_reconstruction_20261223"
ALL_CONDS = ("P0", "P0R", "P1", "P2", "P3", "P4", "P5")
SEQS = ("04", "06")

K_NN = 15
MAX_RAD = 1.2
MAX_PLANARITY = 0.10
MIN_L1 = 0.01
CAUCHY_SCALE_M = 0.10


def compute_local_pca(pts: np.ndarray, k_nn: int = K_NN, max_rad: float = MAX_RAD,
                      max_planarity: float = MAX_PLANARITY, min_l1: float = MIN_L1) -> dict[str, np.ndarray]:
    """Exact replica of attach_sfm_normals PCA computation, returning normals, has_n, planarity, l1, knn_idxs."""
    n_pts = len(pts)
    if n_pts < k_nn:
        return {
            "normals": np.zeros((n_pts, 3), dtype=np.float64),
            "has_n": np.zeros(n_pts, dtype=bool),
            "planarity": np.full(n_pts, np.nan, dtype=np.float64),
            "l1": np.full(n_pts, np.nan, dtype=np.float64),
            "knn_idxs": np.empty((n_pts, 0), dtype=np.int64),
            "max_dist": np.full(n_pts, np.nan, dtype=np.float64),
        }
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=k_nn)
    nbrs = pts[idxs]
    mu = nbrs.mean(axis=1, keepdims=True)
    dif = nbrs - mu
    cov = np.einsum("nki,nkj->nij", dif, dif) / float(k_nn)
    eigvals, eigvecs = np.linalg.eigh(cov)

    l0 = np.maximum(eigvals[:, 0], 0.0)
    l1 = np.maximum(eigvals[:, 1], 1e-12)
    planarity = l0 / l1
    normals = eigvecs[:, :, 0].copy()
    flip = np.einsum("ij,ij->i", normals, pts) > 0.0
    normals[flip] *= -1.0

    has_n = (dists[:, -1] <= max_rad) & (planarity <= max_planarity) & (l1 >= min_l1)
    return {
        "normals": normals,
        "has_n": has_n,
        "planarity": planarity,
        "l1": l1,
        "knn_idxs": idxs,
        "max_dist": dists[:, -1],
    }


def compute_fixed_knn_pca(
    pts_full: np.ndarray,
    ok_mask: np.ndarray,
    query_orig_idxs: np.ndarray,
    p0_knn_orig_idxs: np.ndarray,
    k_nn: int = K_NN,
    max_rad: float = MAX_RAD,
    max_planarity: float = MAX_PLANARITY,
    min_l1: float = MIN_L1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PCA on query_orig_idxs using P0's fixed 15-NN landmark IDs."""
    m = len(query_orig_idxs)
    normals = np.zeros((m, 3), dtype=np.float64)
    has_n = np.zeros(m, dtype=bool)
    all_nbrs_ok = np.zeros(m, dtype=bool)
    if p0_knn_orig_idxs.shape[1] < k_nn:
        return normals, has_n, all_nbrs_ok

    for i, qi in enumerate(query_orig_idxs):
        if not ok_mask[qi]:
            continue
        nbr_ids = p0_knn_orig_idxs[qi]
        if not np.all(ok_mask[nbr_ids]):
            continue
        all_nbrs_ok[i] = True
        p_q = pts_full[qi]
        nbrs = pts_full[nbr_ids]
        max_d = float(np.max(np.linalg.norm(nbrs - p_q[None, :], axis=1)))
        mu = nbrs.mean(axis=0, keepdims=True)
        dif = nbrs - mu
        cov = (dif.T @ dif) / float(k_nn)
        eigvals, eigvecs = np.linalg.eigh(cov)
        l0 = max(float(eigvals[0]), 0.0)
        l1 = max(float(eigvals[1]), 1e-12)
        n = eigvecs[:, 0].copy()
        if np.dot(n, p_q) > 0.0:
            n *= -1.0
        normals[i] = n
        has_n[i] = (max_d <= max_rad) and ((l0 / l1) <= max_planarity) and (l1 >= min_l1)
    return normals, has_n, all_nbrs_ok


def load_exp100_seq(cache_dir: Path, seq: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load seq_{seq}_exp100.npz and build fixed window structures and dt_frames."""
    npz_path = cache_dir / f"seq_{seq}_exp100.npz"
    json_path = cache_dir / f"seq_{seq}_exp100.json"
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(json_path.read_text())

    n_win = int(meta["n_windows"])
    base_windows: list[dict[str, Any]] = []
    for wi in range(n_win):
        raw_g_xyz = d[f"win_{wi}_raw_g_xyz"]
        raw_obs_xyz = d[f"win_{wi}_raw_obs_xyz"]
        plane_c = d[f"win_{wi}_plane_c"]
        base_windows.append({
            "win_idx": wi,
            "anchor_frame": int(d[f"win_{wi}_anchor"][0]),
            "frame_ids": d[f"win_{wi}_frame_ids"],
            "plane_c": plane_c,
            "plane_n": d[f"win_{wi}_plane_n"],
            "plane_grp": d[f"win_{wi}_plane_grp"],
            "plane_th": d[f"win_{wi}_plane_th"],
            "tree": cKDTree(plane_c) if len(plane_c) > 0 else None,
            "raw_g_xyz": raw_g_xyz,
            "raw_g_tree2d": cKDTree(raw_g_xyz[:, :2]) if len(raw_g_xyz) >= 10 else None,
            "raw_obs_xyz": raw_obs_xyz,
            "raw_obs_tree2d": cKDTree(raw_obs_xyz[:, :2]) if len(raw_obs_xyz) >= 10 else None,
            "sfm_c_p0": d[f"win_{wi}_sfm_c"],
            "sfm_pid_p0": d[f"win_{wi}_sfm_pid"],
            "sfm_w_p0": d[f"win_{wi}_sfm_w"],
        })

    n_dt = int(d["n_dt_frames"][0])
    dt_frames: list[dict[str, Any]] = []
    for di in range(n_dt):
        fid, W, H = [int(x) for x in d[f"dt_meta_{di}"]]
        dt_frames.append({
            "frame_id": fid,
            "W": W,
            "H": H,
            "dt": d[f"dt_map_{di}"],
            "pts": d[f"dt_pts_{di}"],
        })

    scalars = {
        "K": d["K"],
        "X_gt": d["X_gt"],
        "X_he": d["X_he"],
        "X_pre": d["X_pre"],
        "X_c3": d["X_c3"],
        "X_dt": d["X_dt"],
        "corr99_P_c": d["corr99_P_c"],
        "corr99_C_p": d["corr99_C_p"],
        "corr99_N_p": d["corr99_N_p"],
        "corr99_G_id": d["corr99_G_id"],
        "corr99_win_idx": d["corr99_win_idx"],
        "corr99_sfm_pid": d["corr99_sfm_pid"],
        "corr99_pln_local_idx": d["corr99_pln_local_idx"],
    }
    return scalars, base_windows, dt_frames, meta


def load_recon_conds(cache_dir: Path, seq: str, base_windows: list[dict[str, Any]]) -> dict[str, list[dict[str, np.ndarray]]]:
    """Load P0 from base_windows and P0R..P5 from seq_{seq}_recon.npz if present."""
    cond_data: dict[str, list[dict[str, np.ndarray]]] = {}
    cond_data["P0"] = [
        {
            "sfm_c": w["sfm_c_p0"],
            "ok": np.ones(len(w["sfm_c_p0"]), dtype=bool),
        }
        for w in base_windows
    ]
    recon_path = cache_dir / f"seq_{seq}_recon.npz"
    if recon_path.exists():
        dr = np.load(recon_path, allow_pickle=False)
        for cond in ALL_CONDS[1:]:
            if f"win_0_sfm_c_{cond}" not in dr.files:
                continue
            wins = []
            for wi in range(len(base_windows)):
                pts = dr[f"win_{wi}_sfm_c_{cond}"]
                ok_key = f"win_{wi}_ok_{cond}"
                ok = dr[ok_key].astype(bool) if ok_key in dr.files else np.all(np.isfinite(pts), axis=1)
                wins.append({"sfm_c": pts, "ok": ok})
            cond_data[cond] = wins
    return cond_data


def build_wallx_lookup(base_windows: list[dict[str, Any]], scalars: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map corr99 Wall_X correspondences to (win_idx, local_idx_in_win) and orient N_p."""
    wx_mask = scalars["corr99_G_id"] == 1
    wx_widx = scalars["corr99_win_idx"][wx_mask]
    wx_pids = scalars["corr99_sfm_pid"][wx_mask]
    wx_np_raw = scalars["corr99_N_p"][wx_mask]
    R_gt = scalars["X_gt"][:3, :3]

    pid_maps = []
    for w in base_windows:
        pid_maps.append({int(pid): idx for idx, pid in enumerate(w["sfm_pid_p0"])})

    local_idxs = np.empty(len(wx_widx), dtype=np.int64)
    np_ori = np.empty_like(wx_np_raw)
    for i in range(len(wx_widx)):
        wi = int(wx_widx[i])
        pid = int(wx_pids[i])
        local_idxs[i] = pid_maps[wi][pid]
        n_ori, _ = orient_wallx_normal(wx_np_raw[i], R_gt)
        np_ori[i] = n_ori
    return wx_widx, local_idxs, np_ori


def run_part_d(
    seq: str,
    base_windows: list[dict[str, Any]],
    cond_data: dict[str, list[dict[str, np.ndarray]]],
    wx_widx: np.ndarray,
    wx_local_idxs: np.ndarray,
    wx_np_ori: np.ndarray,
    R_gt: np.ndarray,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Part D: Local PCA planarity & normal transitions + Wall_X normal audit."""
    n_win = len(base_windows)
    p0_pca_wins = [compute_local_pca(cond_data["P0"][wi]["sfm_c"]) for wi in range(n_win)]

    # Map P0 kNN local indices (already 0..N_p0-1 because all P0 points are ok)
    summary_save: dict[str, np.ndarray] = {
        "wx_corr_win_idx": wx_widx,
        "wx_corr_local_idx": wx_local_idxs,
    }
    rows: list[dict[str, Any]] = []

    for cond, wins_c in cond_data.items():
        n_total_p0 = 0
        n_valid_c = 0
        n_common = 0
        n_pp = n_p_np = n_np_p = n_np_np = 0
        jacc_all: list[np.ndarray] = []
        jacc_p0p: list[np.ndarray] = []
        dplan_all: list[np.ndarray] = []
        plan_p0_list: list[np.ndarray] = []
        plan_c_list: list[np.ndarray] = []
        theta_both_p: list[np.ndarray] = []
        theta_all: list[np.ndarray] = []

        # Wall_X tracking
        wx_ok_list: list[bool] = []
        wx_has_n_p0: list[bool] = []
        wx_has_n_reb: list[bool] = []
        wx_ang_reb: list[float] = []
        wx_fix_all_ok: list[bool] = []
        wx_has_n_fix: list[bool] = []
        wx_ang_fix: list[float] = []

        # Pre-index Wall_X by window
        wx_by_win: dict[int, list[int]] = {wi: [] for wi in range(n_win)}
        for ci, wi in enumerate(wx_widx):
            wx_by_win[int(wi)].append(ci)

        for wi in range(n_win):
            pts_full = wins_c[wi]["sfm_c"]
            ok_c = wins_c[wi]["ok"]
            n_p0_w = len(pts_full)
            n_total_p0 += n_p0_w
            n_valid_c += int(np.sum(ok_c))

            valid_orig_idxs = np.flatnonzero(ok_c)
            orig_to_val = np.full(n_p0_w, -1, dtype=np.int64)
            orig_to_val[valid_orig_idxs] = np.arange(len(valid_orig_idxs), dtype=np.int64)

            pca_c = compute_local_pca(pts_full[valid_orig_idxs])
            p0_pca = p0_pca_wins[wi]

            # Map back to full-window arrays (size N_p0)
            has_n_c_full = np.zeros(n_p0_w, dtype=bool)
            normals_c_full = np.zeros((n_p0_w, 3), dtype=np.float64)
            plan_c_full = np.full(n_p0_w, np.nan, dtype=np.float64)
            if len(valid_orig_idxs) > 0:
                has_n_c_full[valid_orig_idxs] = pca_c["has_n"]
                normals_c_full[valid_orig_idxs] = pca_c["normals"]
                plan_c_full[valid_orig_idxs] = pca_c["planarity"]

            common_mask = ok_c  # P0 is all valid
            c_idxs = np.flatnonzero(common_mask)
            n_common += len(c_idxs)

            p0_hn = p0_pca["has_n"][c_idxs]
            c_hn = has_n_c_full[c_idxs]
            pp = p0_hn & c_hn
            p_np = p0_hn & (~c_hn)
            np_p = (~p0_hn) & c_hn
            np_np = (~p0_hn) & (~c_hn)
            n_pp += int(np.sum(pp))
            n_p_np += int(np.sum(p_np))
            n_np_p += int(np.sum(np_p))
            n_np_np += int(np.sum(np_np))

            # Transition code per full-window point: -1=invalid, 0=NP->NP, 1=P->P, 2=P->NP, 3=NP->P
            trans_full = np.full(n_p0_w, -1, dtype=np.int8)
            trans_full[c_idxs[np_np]] = 0
            trans_full[c_idxs[pp]] = 1
            trans_full[c_idxs[p_np]] = 2
            trans_full[c_idxs[np_p]] = 3

            summary_save[f"win_{wi}_cond_{cond}_ok"] = ok_c
            summary_save[f"win_{wi}_cond_{cond}_has_n"] = has_n_c_full
            summary_save[f"win_{wi}_cond_{cond}_planarity"] = plan_c_full
            summary_save[f"win_{wi}_cond_{cond}_normals"] = normals_c_full
            summary_save[f"win_{wi}_cond_{cond}_transition"] = trans_full

            # kNN Jaccard on common valid points
            if len(valid_orig_idxs) >= K_NN and len(p0_pca["knn_idxs"]) > 0:
                knn_p0 = p0_pca["knn_idxs"][c_idxs]
                knn_c_val = pca_c["knn_idxs"][orig_to_val[c_idxs]]
                knn_c_orig = valid_orig_idxs[knn_c_val]
                jacc_w = np.empty(len(c_idxs), dtype=np.float64)
                for ii in range(len(c_idxs)):
                    s0 = set(knn_p0[ii].tolist())
                    sc = set(knn_c_orig[ii].tolist())
                    jacc_w[ii] = len(s0 & sc) / float(len(s0 | sc))
                jacc_all.append(jacc_w)
                if np.any(p0_hn):
                    jacc_p0p.append(jacc_w[p0_hn])

            # Planarity & normal angle
            p0_pl = p0_pca["planarity"][c_idxs]
            c_pl = plan_c_full[c_idxs]
            fin_pl = np.isfinite(p0_pl) & np.isfinite(c_pl)
            if np.any(fin_pl):
                dplan_all.append(c_pl[fin_pl] - p0_pl[fin_pl])
                plan_p0_list.append(p0_pl[fin_pl])
                plan_c_list.append(c_pl[fin_pl])

            dots = np.abs(np.einsum("ij,ij->i", p0_pca["normals"][c_idxs], normals_c_full[c_idxs]))
            ang = np.degrees(np.arccos(np.clip(dots, 0.0, 1.0)))
            theta_all.append(ang)
            if np.any(pp):
                theta_both_p.append(ang[pp])

            # Wall_X audit in this window
            ci_list = wx_by_win[wi]
            if ci_list:
                q_orig = np.array([wx_local_idxs[ci] for ci in ci_list], dtype=np.int64)
                fix_n, fix_hn, fix_all_ok = compute_fixed_knn_pca(
                    pts_full, ok_c, q_orig, p0_pca["knn_idxs"]
                )
                for idx_in_q, ci in enumerate(ci_list):
                    oi = int(q_orig[idx_in_q])
                    n_lidar_cam = R_gt @ wx_np_ori[ci]
                    is_ok = bool(ok_c[oi])
                    wx_ok_list.append(is_ok)
                    wx_has_n_p0.append(bool(p0_pca["has_n"][oi]))
                    if is_ok:
                        reb_hn = bool(has_n_c_full[oi])
                        wx_has_n_reb.append(reb_hn)
                        if reb_hn:
                            ang_r = float(np.degrees(np.arccos(np.clip(abs(np.dot(normals_c_full[oi], n_lidar_cam)), 0.0, 1.0))))
                            wx_ang_reb.append(ang_r)
                    wx_fix_all_ok.append(bool(fix_all_ok[idx_in_q]))
                    if fix_all_ok[idx_in_q]:
                        f_hn = bool(fix_hn[idx_in_q])
                        wx_has_n_fix.append(f_hn)
                        if f_hn:
                            ang_f = float(np.degrees(np.arccos(np.clip(abs(np.dot(fix_n[idx_in_q], n_lidar_cam)), 0.0, 1.0))))
                            wx_ang_fix.append(ang_f)

        jacc_cat = np.concatenate(jacc_all) if jacc_all else np.zeros(0)
        jacc_p0p_cat = np.concatenate(jacc_p0p) if jacc_p0p else np.zeros(0)
        dplan_cat = np.concatenate(dplan_all) if dplan_all else np.zeros(0)
        plan_p0_cat = np.concatenate(plan_p0_list) if plan_p0_list else np.zeros(0)
        plan_c_cat = np.concatenate(plan_c_list) if plan_c_list else np.zeros(0)
        th_both_cat = np.concatenate(theta_both_p) if theta_both_p else np.zeros(0)
        th_all_cat = np.concatenate(theta_all) if theta_all else np.zeros(0)

        wx_ok_arr = np.array(wx_ok_list, dtype=bool)
        wx_p0_arr = np.array(wx_has_n_p0, dtype=bool)
        wx_reb_arr = np.array(wx_has_n_reb, dtype=bool)
        wx_p0_on_ok = wx_p0_arr[wx_ok_arr]
        wx_fix_ok_arr = np.array(wx_fix_all_ok, dtype=bool)
        wx_fix_arr = np.array(wx_has_n_fix, dtype=bool)
        wx_p0_on_fixok = wx_p0_arr[wx_fix_ok_arr]

        rows.append({
            "seq": seq,
            "cond": cond,
            "n_total_p0": n_total_p0,
            "n_valid_cond": n_valid_c,
            "n_failed_tri": n_total_p0 - n_valid_c,
            "n_common_valid": n_common,
            "n_pp": n_pp,
            "n_p_np": n_p_np,
            "n_np_p": n_np_p,
            "n_np_np": n_np_np,
            "has_n_p0_pct": round(100.0 * (n_pp + n_p_np) / max(n_common, 1), 2),
            "has_n_cond_pct": round(100.0 * (n_pp + n_np_p) / max(n_common, 1), 2),
            "p_to_np_pct": round(100.0 * n_p_np / max(n_pp + n_p_np, 1), 2),
            "np_to_p_pct": round(100.0 * n_np_p / max(n_np_p + n_np_np, 1), 2),
            "knn_jaccard_mean": round(float(np.mean(jacc_cat)), 4) if len(jacc_cat) else np.nan,
            "knn_jaccard_med": round(float(np.median(jacc_cat)), 4) if len(jacc_cat) else np.nan,
            "knn_jaccard_p0planar_mean": round(float(np.mean(jacc_p0p_cat)), 4) if len(jacc_p0p_cat) else np.nan,
            "planarity_p0_med": round(float(np.median(plan_p0_cat)), 5) if len(plan_p0_cat) else np.nan,
            "planarity_cond_med": round(float(np.median(plan_c_cat)), 5) if len(plan_c_cat) else np.nan,
            "d_planarity_med": round(float(np.median(dplan_cat)), 5) if len(dplan_cat) else np.nan,
            "d_planarity_mean": round(float(np.mean(dplan_cat)), 5) if len(dplan_cat) else np.nan,
            "theta_both_planar_med_deg": round(float(np.median(th_both_cat)), 3) if len(th_both_cat) else np.nan,
            "theta_both_planar_mean_deg": round(float(np.mean(th_both_cat)), 3) if len(th_both_cat) else np.nan,
            "theta_both_planar_p90_deg": round(float(np.percentile(th_both_cat, 90)), 3) if len(th_both_cat) else np.nan,
            "theta_all_med_deg": round(float(np.median(th_all_cat)), 3) if len(th_all_cat) else np.nan,
            "wx_n_total": len(wx_widx),
            "wx_n_valid": int(np.sum(wx_ok_arr)),
            "wx_reb_has_n_pct": round(100.0 * float(np.mean(wx_reb_arr)), 2) if len(wx_reb_arr) else np.nan,
            "wx_reb_p_to_np_pct": round(100.0 * float(np.sum(wx_p0_on_ok & (~wx_reb_arr))) / max(int(np.sum(wx_p0_on_ok)), 1), 2),
            "wx_reb_np_to_p_pct": round(100.0 * float(np.sum((~wx_p0_on_ok) & wx_reb_arr)) / max(int(np.sum(~wx_p0_on_ok)), 1), 2),
            "wx_reb_vs_lidar_med_deg": round(float(np.median(wx_ang_reb)), 3) if wx_ang_reb else np.nan,
            "wx_reb_vs_lidar_mean_deg": round(float(np.mean(wx_ang_reb)), 3) if wx_ang_reb else np.nan,
            "wx_fix_n_all_nbrs_ok": int(np.sum(wx_fix_ok_arr)),
            "wx_fix_has_n_pct": round(100.0 * float(np.mean(wx_fix_arr)), 2) if len(wx_fix_arr) else np.nan,
            "wx_fix_p_to_np_pct": round(100.0 * float(np.sum(wx_p0_on_fixok & (~wx_fix_arr))) / max(int(np.sum(wx_p0_on_fixok)), 1), 2),
            "wx_fix_np_to_p_pct": round(100.0 * float(np.sum((~wx_p0_on_fixok) & wx_fix_arr)) / max(int(np.sum(~wx_p0_on_fixok)), 1), 2),
            "wx_fix_vs_lidar_med_deg": round(float(np.median(wx_ang_fix)), 3) if wx_ang_fix else np.nan,
            "wx_fix_vs_lidar_mean_deg": round(float(np.mean(wx_ang_fix)), 3) if wx_ang_fix else np.nan,
        })

    np.savez_compressed(cache_dir / f"seq_{seq}_pca_summary.npz", **summary_save)
    return rows


def run_part_e1(
    seq: str,
    scalars: dict[str, Any],
    cond_data: dict[str, list[dict[str, np.ndarray]]],
    wx_widx: np.ndarray,
    wx_local_idxs: np.ndarray,
    wx_np_ori: np.ndarray,
) -> list[dict[str, Any]]:
    """Part E-1: Fixed EXP-099 Wall_X correspondence evaluation."""
    X_gt = scalars["X_gt"]
    X_pre = scalars["X_pre"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    R_pre, t_pre = X_pre[:3, :3], X_pre[:3, 3]

    corr_G_id = scalars["corr99_G_id"]
    wx_global_idxs = np.flatnonzero(corr_G_id == 1)
    non_wx_mask = corr_G_id != 1

    # Common valid Wall_X across all available conditions
    common_wx = np.ones(len(wx_global_idxs), dtype=bool)
    for cond, wins_c in cond_data.items():
        for i in range(len(wx_global_idxs)):
            if not wins_c[int(wx_widx[i])]["ok"][int(wx_local_idxs[i])]:
                common_wx[i] = False

    def _eval_subset(cond: str, subset_name: str, wx_sel: np.ndarray) -> dict[str, Any]:
        wins_c = cond_data[cond]
        P_c_wx = np.array(
            [wins_c[int(wx_widx[i])]["sfm_c"][int(wx_local_idxs[i])] for i in np.flatnonzero(wx_sel)],
            dtype=np.float64,
        )
        C_p_wx = scalars["corr99_C_p"][wx_global_idxs[wx_sel]]
        N_p_wx = wx_np_ori[wx_sel]

        r_gt = compute_residual(P_c_wx, C_p_wx, N_p_wx, R_gt, t_gt)
        r_pre = compute_residual(P_c_wx, C_p_wx, N_p_wx, R_pre, t_pre)
        w_pre = 1.0 / (1.0 + (r_pre / CAUCHY_SCALE_M) ** 2)

        med_r = float(np.median(r_gt))
        abs_med_r = float(np.median(np.abs(r_gt)))
        mad_r = float(1.4826 * np.median(np.abs(r_gt - med_r)))
        rmse_r = float(np.sqrt(np.mean(r_gt ** 2)))

        # Build combined corr dict (selected Wall_X + fixed Ground/Wall_Y)
        corr_comb = {
            "P_c": np.vstack([scalars["corr99_P_c"][non_wx_mask], P_c_wx]),
            "C_p": np.vstack([scalars["corr99_C_p"][non_wx_mask], C_p_wx]),
            "N_p": np.vstack([scalars["corr99_N_p"][non_wx_mask], N_p_wx]),
        }
        X_from_gt, diag_gt = run_d1_coarse_it0_step(X_gt, corr_comb)
        X_from_pre, diag_pre = run_d1_coarse_it0_step(X_pre, corr_comb)

        return {
            "seq": seq,
            "cond": cond,
            "subset": subset_name,
            "n_wx": int(np.sum(wx_sel)),
            "n_total_corr": len(corr_comb["P_c"]),
            "wall_x_med_r_gt_cm": round(med_r * 100.0, 2),
            "wall_x_abs_r_gt_cm": round(abs_med_r * 100.0, 2),
            "wall_x_mad_r_gt_cm": round(mad_r * 100.0, 2),
            "wall_x_rmse_r_gt_cm": round(rmse_r * 100.0, 2),
            "wall_x_w_mean_pre": round(float(np.mean(w_pre)), 4),
            "dtz_from_gt_cm": round(float(diag_gt["dt_m"][2] * 100.0), 2),
            "dtz_from_pre_cm": round(float(diag_pre["dt_m"][2] * 100.0), 2),
            "eig0_htt_from_gt": round(float(diag_gt["eigvals_htt"][0]), 3),
            "eig0_htt_from_pre": round(float(diag_pre["eigvals_htt"][0]), 3),
            "obs_dim_from_gt": diag_gt["obs_dim"],
            "obs_dim_from_pre": diag_pre["obs_dim"],
        }

    rows: list[dict[str, Any]] = []
    # Full P0 check + common valid set across all conditions
    rows.append(_eval_subset("P0", "full_p0", np.ones(len(wx_global_idxs), dtype=bool)))
    for cond in cond_data:
        rows.append(_eval_subset(cond, "common_valid", common_wx))
    return rows


def extract_iter_correspondences(
    X: np.ndarray,
    seg_items: list[dict[str, Any]],
    it: int,
    *,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    coarse_wall_gate_m: float = 2.20,
) -> dict[str, np.ndarray]:
    """Extract exact correspondences at iteration `it` of solve_p2plane_twostage_degguard."""
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [coarse_wall_gate_m, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    rad = radii[it]
    mp_w = max_perp_wall[it]
    mp_g = max_perp_gnd[it]
    is_fine = it >= 3
    use_m3 = is_fine

    T_lc = np.linalg.inv(X)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X[:3, :3]

    all_pc, all_c, all_n, all_grp, all_pid, all_wi, all_pi = [], [], [], [], [], [], []
    for wi, item in enumerate(seg_items):
        if item["tree"] is None or len(item["sfm_c"]) == 0:
            continue
        pc = item["sfm_c"]
        pl = pc @ R_lc.T + t_lc
        n_planes = len(item["plane_c"])
        k_cand = min(8, n_planes)
        dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
        if k_cand == 1:
            dists = dists[:, None]
            nn = nn[:, None]
        valid_cand = np.isfinite(dists) & (nn < n_planes)
        if not np.any(valid_cand):
            continue

        n_sfm_l = item["sfm_n"] @ R_cl
        has_n = item["sfm_has_n"]
        ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
        ray_l = ray_c @ R_cl

        nn_safe = np.where(valid_cand, nn, 0)
        cand_n = item["plane_n"][nn_safe]
        ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
        rdot = np.einsum("ni,nki->nk", ray_l, cand_n)

        if not is_fine:
            cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
        else:
            cand_ok = valid_cand & np.where(has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh)

        any_ok = np.any(cand_ok, axis=1)
        if not np.any(any_ok):
            continue
        first_k = np.argmax(cand_ok[any_ok], axis=1)
        sel_pts = np.flatnonzero(any_ok)
        sel_pln = nn[sel_pts, first_k]

        c_m = item["plane_c"][sel_pln]
        n_m = item["plane_n"][sel_pln]
        g_m = item["plane_grp"][sel_pln]
        pl_m = pl[sel_pts]
        perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
        is_gnd = g_m == 0
        keep = np.where(is_gnd, perp <= mp_g, perp <= mp_w)

        if use_m3 and np.any(keep & is_gnd):
            keep, _ = filter_ground_correspondences(
                pl_m, c_m, g_m, keep,
                raw_g_tree2d=item.get("raw_g_tree2d"),
                raw_g_xyz=item.get("raw_g_xyz"),
                raw_obs_tree2d=item.get("raw_obs_tree2d"),
                raw_obs_xyz=item.get("raw_obs_xyz"),
            )
        if np.any(keep):
            all_pc.append(pc[sel_pts[keep]])
            all_c.append(c_m[keep])
            all_n.append(n_m[keep])
            all_grp.append(g_m[keep])
            all_pid.append(item["sfm_pid"][sel_pts[keep]])
            all_wi.append(np.full(int(np.sum(keep)), wi, dtype=np.int64))
            all_pi.append(sel_pln[keep])

    if not all_pc:
        return {
            "P_c": np.empty((0, 3)), "C_p": np.empty((0, 3)), "N_p": np.empty((0, 3)),
            "G_id": np.empty(0, dtype=np.int64), "sfm_pid": np.empty(0, dtype=np.int64),
            "win_idx": np.empty(0, dtype=np.int64), "pln_idx": np.empty(0, dtype=np.int64),
        }
    return {
        "P_c": np.vstack(all_pc),
        "C_p": np.vstack(all_c),
        "N_p": np.vstack(all_n),
        "G_id": np.concatenate(all_grp),
        "sfm_pid": np.concatenate(all_pid),
        "win_idx": np.concatenate(all_wi),
        "pln_idx": np.concatenate(all_pi),
    }


def count_wx_phys_clusters(corr: dict[str, np.ndarray], R_gt: np.ndarray) -> tuple[int, int]:
    """Return (n_wx_uniq_pid, n_wx_phys_clusters_within_win) for Wall_X correspondences."""
    wx_m = corr["G_id"] == 1
    if not np.any(wx_m):
        return 0, 0
    n_uniq_pid = int(len(np.unique(corr["sfm_pid"][wx_m])))
    wx_idxs = np.flatnonzero(wx_m)
    uniq_keys = sorted(set((int(corr["win_idx"][i]), int(corr["pln_idx"][i])) for i in wx_idxs))
    planes = []
    for wi, pi in uniq_keys:
        ci0 = int(wx_idxs[(corr["win_idx"][wx_idxs] == wi) & (corr["pln_idx"][wx_idxs] == pi)][0])
        n_ori, _ = orient_wallx_normal(corr["N_p"][ci0], R_gt)
        planes.append({
            "win_idx": wi,
            "pln_local_idx": pi,
            "N_p_oriented": n_ori,
            "C_p": corr["C_p"][ci0],
        })
    cl_map = cluster_physical_planes(
        planes, norm_deg_thresh=CLUSTER_NORM_DEG, offset_thresh=CLUSTER_OFFSET_M,
        dist_thresh=CLUSTER_CENTROID_M, same_window=True,
    )
    return n_uniq_pid, len(set(cl_map.values()))


def run_part_e2(
    seq: str,
    scalars: dict[str, Any],
    base_windows: list[dict[str, Any]],
    dt_frames: list[dict[str, Any]],
    cond_data: dict[str, list[dict[str, np.ndarray]]],
) -> list[dict[str, Any]]:
    """Part E-2: Full re-matching Surface C3 + Always 6-DoF DT per condition."""
    X_gt = scalars["X_gt"]
    X_he = scalars["X_he"]
    K = scalars["K"]
    R_gt = X_gt[:3, :3]

    ev_he = evaluate_camera_lidar(X_he, X_gt)
    he_t_cm = round(float(ev_he["translation_error_total_m"] * 100.0), 2)

    rows: list[dict[str, Any]] = []
    for cond, wins_c in cond_data.items():
        t_start = time.time()
        items = []
        for wi, bw in enumerate(base_windows):
            pts_full = wins_c[wi]["sfm_c"]
            ok_c = wins_c[wi]["ok"]
            rng = np.linalg.norm(pts_full, axis=1)
            keep_pt = ok_c & (rng >= 2.0) & (rng <= 35.0)
            pts_sel = pts_full[keep_pt]
            rng_sel = rng[keep_pt]
            sfm_w = 1.0 / np.sqrt(1.0 + (rng_sel / 20.0) ** 2)
            items.append({
                "win_idx": wi,
                "anchor_frame": bw["anchor_frame"],
                "frame_ids": bw["frame_ids"],
                "plane_c": bw["plane_c"],
                "plane_n": bw["plane_n"],
                "plane_grp": bw["plane_grp"],
                "plane_th": bw["plane_th"],
                "tree": bw["tree"],
                "raw_g_xyz": bw["raw_g_xyz"],
                "raw_g_tree2d": bw["raw_g_tree2d"],
                "raw_obs_xyz": bw["raw_obs_xyz"],
                "raw_obs_tree2d": bw["raw_obs_tree2d"],
                "sfm_c": pts_sel,
                "sfm_w": sfm_w,
                "sfm_pid": bw["sfm_pid_p0"][keep_pt],
            })
        attach_sfm_normals(items, k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY)

        X_pre, _ = estimate_ground_offset_prealign(X_he, items)
        ev_pre = evaluate_camera_lidar(X_pre, X_gt)
        gndpre_t_cm = round(float(ev_pre["translation_error_total_m"] * 100.0), 2)

        # Coarse_it0 full re-matching
        corr_it0 = extract_iter_correspondences(X_pre, items, it=0)
        if len(corr_it0["P_c"]) >= 20:
            _, diag_it0 = run_d1_coarse_it0_step(X_pre, corr_it0)
            coarse_it0_dtz_cm = round(float(diag_it0["dt_m"][2] * 100.0), 2)
        else:
            coarse_it0_dtz_cm = np.nan
        c0_ng = int(np.sum(corr_it0["G_id"] == 0))
        c0_nwx = int(np.sum(corr_it0["G_id"] == 1))
        c0_nwy = int(np.sum(corr_it0["G_id"] == 2))

        X_c3, c3_diag = solve_p2plane_twostage_degguard(
            X_pre, items,
            eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
            legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
        )
        ev_c3 = evaluate_camera_lidar(X_c3, X_gt)
        c3_xyz = (X_c3[:3, 3] - X_gt[:3, 3]) * 100.0

        # Final iteration Wall_X unique pids & physical clusters
        last_it = max(int(c3_diag.get("iteration", 5)), 0)
        corr_fin = extract_iter_correspondences(X_c3, items, it=last_it)
        wx_uniq_pid, wx_phys_cl = count_wx_phys_clusters(corr_fin, R_gt)

        X_dt, dt_diag = solve_dt_refine_v2(
            X_c3, dt_frames, K, rot_prior_deg=None, oob_penalty=True,
        )
        ev_dt = evaluate_camera_lidar(X_dt, X_gt)
        dt_xyz = (X_dt[:3, 3] - X_gt[:3, 3]) * 100.0
        runtime_s = round(time.time() - t_start, 2)

        ng, nwx, nwy = c3_diag["n_groups"]
        rows.append({
            "seq": seq,
            "cond": cond,
            "he_t_cm": he_t_cm,
            "gndpre_t_cm": gndpre_t_cm,
            "coarse_it0_dtz_cm": coarse_it0_dtz_cm,
            "coarse_it0_n_g": c0_ng,
            "coarse_it0_n_wx": c0_nwx,
            "coarse_it0_n_wy": c0_nwy,
            "c3_t_cm": round(float(ev_c3["translation_error_total_m"] * 100.0), 2),
            "c3_tx_cm": round(float(c3_xyz[0]), 2),
            "c3_ty_cm": round(float(c3_xyz[1]), 2),
            "c3_tz_cm": round(float(c3_xyz[2]), 2),
            "c3_r_deg": round(float(ev_c3["rotation_error_total_deg"]), 3),
            "c3_deg": bool(c3_diag["degenerate"]),
            "c3_n_total": int(c3_diag["n_total"]),
            "c3_n_g": int(ng),
            "c3_n_wx": int(nwx),
            "c3_n_wy": int(nwy),
            "c3_wx_uniq_pid": wx_uniq_pid,
            "c3_wx_phys_clusters": wx_phys_cl,
            "dt_t_cm": round(float(ev_dt["translation_error_total_m"] * 100.0), 2),
            "dt_tx_cm": round(float(dt_xyz[0]), 2),
            "dt_ty_cm": round(float(dt_xyz[1]), 2),
            "dt_tz_cm": round(float(dt_xyz[2]), 2),
            "dt_r_deg": round(float(ev_dt["rotation_error_total_deg"]), 3),
            "dt_opt_ok": bool(dt_diag["opt_success"]),
            "dt_med_px": dt_diag["med_dt_px"],
            "runtime_s": runtime_s,
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--p0-only", action="store_true")
    args = ap.parse_args()

    all_d_rows: list[dict[str, Any]] = []
    all_e1_rows: list[dict[str, Any]] = []
    all_e2_rows: list[dict[str, Any]] = []

    for seq in SEQS:
        print(f"\n=== Processing KITTI Seq {seq} ===", flush=True)
        scalars, base_windows, dt_frames, _ = load_exp100_seq(args.cache_dir, seq)
        cond_data = load_recon_conds(args.cache_dir, seq, base_windows)
        if args.p0_only:
            cond_data = {"P0": cond_data["P0"]}
        print(f"  Loaded conditions: {list(cond_data.keys())}", flush=True)

        wx_widx, wx_local_idxs, wx_np_ori = build_wallx_lookup(base_windows, scalars)

        d_rows = run_part_d(
            seq, base_windows, cond_data, wx_widx, wx_local_idxs, wx_np_ori,
            scalars["X_gt"][:3, :3], args.cache_dir,
        )
        e1_rows = run_part_e1(seq, scalars, cond_data, wx_widx, wx_local_idxs, wx_np_ori)
        e2_rows = run_part_e2(seq, scalars, base_windows, dt_frames, cond_data)

        all_d_rows.extend(d_rows)
        all_e1_rows.extend(e1_rows)
        all_e2_rows.extend(e2_rows)

        for r in e2_rows:
            print(
                f"  [{seq} {r['cond']}] Pre={r['gndpre_t_cm']:.2f}cm "
                f"C3={r['c3_t_cm']:.2f}cm (tz={r['c3_tz_cm']:.2f}, deg={r['c3_deg']}, "
                f"n={r['c3_n_g']}/{r['c3_n_wx']}/{r['c3_n_wy']}, wx_cl={r['c3_wx_phys_clusters']}) "
                f"DT6={r['dt_t_cm']:.2f}cm ({r['dt_r_deg']:.3f}deg)",
                flush=True,
            )

    write_csv(args.out_dir / "pca_normal_transition.csv", all_d_rows)
    write_csv(args.out_dir / "wallx_fixed_correspondence.csv", all_e1_rows)
    write_csv(args.out_dir / "calibration_per_condition.csv", all_e2_rows)
    print(f"\nSaved CSVs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
