#!/usr/bin/env python3
"""SPADE-EXP-102 Agent B: Reconstruction & Calibration Evaluation (Part G).

Covers (strictly EXP-098 A2 baseline: D1 DegGuard + Always 6-DoF DT; NO EXP-101 Cluster Guard):
  - Part G-1: Fresh PCA & normal recomputation (2x2 transitions, kNN Jaccard, normal angle diff,
              Wall_X sfm_n vs LiDAR N_p angle with rebuilt_knn vs fixed_knn isolation).
  - Part G-2: Fixed EXP-099 Wall_X correspondence evaluation (Seq 04 n=122 & Seq 06 n=327):
              r_GT stats, normal angle vs LiDAR N_p, planarity retention %, and
              run_d1_coarse_it0_step dt_z from both X_GT and X_GndPre.
  - Part G-3: Full re-matching Surface C3 + Always 6-DoF DT calibration across V0, V1, V2, V3.

Strictly read-only with respect to Agent A's files, solver code, and prior result directories.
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
    compute_residual,
    orient_wallx_normal,
)
from analyze_exp100_pca_and_calib import (  # noqa: E402
    CAUCHY_SCALE_M,
    K_NN,
    MAX_PLANARITY,
    MAX_RAD,
    MIN_L1,
    build_wallx_lookup,
    compute_fixed_knn_pca,
    compute_local_pca,
    count_wx_phys_clusters,
    extract_iter_correspondences,
    load_exp100_seq,
    write_csv,
)
from eval_c3_degguard_all11 import solve_p2plane_twostage_degguard  # noqa: E402
from eval_ground_prealign_all11 import estimate_ground_offset_prealign  # noqa: E402
from eval_normal_c2f_calib import attach_sfm_normals  # noqa: E402
from eval_p1_ablation_all11 import solve_dt_refine_v2  # noqa: E402
from extract_exp099_wallx_cache import run_d1_coarse_it0_step  # noqa: E402
from spade_calib.evaluation.kitti import evaluate_camera_lidar  # noqa: E402

DEFAULT_REF_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
DEFAULT_BA_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp102_cache"
)
DEFAULT_OUT_DIR = ROOT / "results/motion_constrained_visual_ba_20261223"
ALL_CONDS = ("V0", "V1", "V2", "V3")
SEQS = ("04", "06")


def load_ba_conds(
    ba_cache_dir: Path,
    seq: str,
    base_windows: list[dict[str, Any]],
    *,
    v0_only: bool = False,
) -> tuple[dict[str, list[dict[str, np.ndarray]]], Path | None]:
    """Load V0 from exp100 base_windows and V1..V3 from seq_{seq}_ba_full.npz."""
    cond_data: dict[str, list[dict[str, np.ndarray]]] = {
        "V0": [
            {
                "sfm_c": w["sfm_c_p0"],
                "ok": np.ones(len(w["sfm_c_p0"]), dtype=bool),
            }
            for w in base_windows
        ]
    }
    if v0_only:
        return cond_data, None

    ba_path = ba_cache_dir / f"seq_{seq}_ba_full.npz"
    if not ba_path.exists():
        return cond_data, None

    dr = np.load(ba_path, allow_pickle=False)
    # Cross-check V0 consistency if Agent A saved V0 inside seq_{seq}_ba_full.npz
    if "win_0_sfm_c_V0" in dr.files:
        max_v0_diff = 0.0
        for wi, bw in enumerate(base_windows):
            k_pts = f"win_{wi}_sfm_c_V0"
            if k_pts in dr.files:
                pts_a = dr[k_pts]
                pts_ref = bw["sfm_c_p0"]
                if pts_a.shape != pts_ref.shape:
                    raise ValueError(f"[{seq}] V0 shape mismatch in win {wi}: {pts_a.shape} vs {pts_ref.shape}")
                ok_a = dr[f"win_{wi}_ok_V0"].astype(bool) if f"win_{wi}_ok_V0" in dr.files else np.all(np.isfinite(pts_a), axis=1)
                if np.any(ok_a):
                    max_v0_diff = max(max_v0_diff, float(np.max(np.abs(pts_a[ok_a] - pts_ref[ok_a]))))
        print(f"  [check] Seq {seq} V0 max |ba_npz - exp100_ref| = {max_v0_diff:.3e} m", flush=True)

    for cond in ALL_CONDS[1:]:
        if f"win_0_sfm_c_{cond}" not in dr.files:
            print(f"  [warn] Seq {seq} missing {cond} in {ba_path.name}", flush=True)
            continue
        wins: list[dict[str, np.ndarray]] = []
        for wi, bw in enumerate(base_windows):
            k_pts = f"win_{wi}_sfm_c_{cond}"
            pts = np.asarray(dr[k_pts], dtype=np.float64)
            if pts.shape != bw["sfm_c_p0"].shape:
                raise ValueError(
                    f"[{seq} {cond}] win {wi} shape mismatch: {pts.shape} vs {bw['sfm_c_p0'].shape}"
                )
            ok_key = f"win_{wi}_ok_{cond}"
            if ok_key in dr.files:
                ok = np.asarray(dr[ok_key], dtype=bool) & np.all(np.isfinite(pts), axis=1)
            else:
                ok = np.all(np.isfinite(pts), axis=1)
            wins.append({"sfm_c": pts, "ok": ok})
        cond_data[cond] = wins

    return cond_data, ba_path


def run_part_g1(
    seq: str,
    base_windows: list[dict[str, Any]],
    cond_data: dict[str, list[dict[str, np.ndarray]]],
    wx_widx: np.ndarray,
    wx_local_idxs: np.ndarray,
    wx_np_ori: np.ndarray,
    R_gt: np.ndarray,
    ba_cache_dir: Path,
    *,
    save_summary: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Part G-1: Fresh local PCA planarity & normal transitions + Wall_X normal audit."""
    n_win = len(base_windows)
    # Fresh PCA on V0 (never reusing any cached normals/kNN)
    v0_pca_wins = [
        compute_local_pca(
            cond_data["V0"][wi]["sfm_c"],
            k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY, min_l1=MIN_L1,
        )
        for wi in range(n_win)
    ]

    wx_by_win: dict[int, list[int]] = {wi: [] for wi in range(n_win)}
    for ci, wi in enumerate(wx_widx):
        wx_by_win[int(wi)].append(ci)

    summary_save: dict[str, np.ndarray] = {
        "wx_corr_win_idx": wx_widx,
        "wx_corr_local_idx": wx_local_idxs,
    }
    rows: list[dict[str, Any]] = []
    wx_pca_cache: dict[str, dict[str, Any]] = {}

    for cond, wins_c in cond_data.items():
        n_total_v0 = 0
        n_valid_c = 0
        n_common = 0
        n_pp = n_p_np = n_np_p = n_np_np = 0
        jacc_all: list[np.ndarray] = []
        jacc_v0p: list[np.ndarray] = []
        dplan_all: list[np.ndarray] = []
        plan_v0_list: list[np.ndarray] = []
        plan_c_list: list[np.ndarray] = []
        theta_both_p: list[np.ndarray] = []
        theta_all: list[np.ndarray] = []

        # Per-Wall_X arrays aligned with wx_widx / wx_local_idxs
        n_wx_total = len(wx_widx)
        wx_ok_arr = np.zeros(n_wx_total, dtype=bool)
        wx_v0_hn_arr = np.zeros(n_wx_total, dtype=bool)
        wx_reb_hn_arr = np.zeros(n_wx_total, dtype=bool)
        wx_reb_ang_arr = np.full(n_wx_total, np.nan, dtype=np.float64)
        wx_fix_all_ok_arr = np.zeros(n_wx_total, dtype=bool)
        wx_fix_hn_arr = np.zeros(n_wx_total, dtype=bool)
        wx_fix_ang_arr = np.full(n_wx_total, np.nan, dtype=np.float64)

        for wi in range(n_win):
            pts_full = wins_c[wi]["sfm_c"]
            ok_c = wins_c[wi]["ok"]
            n_v0_w = len(pts_full)
            n_total_v0 += n_v0_w
            n_valid_c += int(np.sum(ok_c))

            valid_orig_idxs = np.flatnonzero(ok_c)
            orig_to_val = np.full(n_v0_w, -1, dtype=np.int64)
            orig_to_val[valid_orig_idxs] = np.arange(len(valid_orig_idxs), dtype=np.int64)

            # Rebuild cKDTree and PCA completely fresh on valid points of condition `cond`
            pca_c = compute_local_pca(
                pts_full[valid_orig_idxs],
                k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY, min_l1=MIN_L1,
            )
            v0_pca = v0_pca_wins[wi]

            has_n_c_full = np.zeros(n_v0_w, dtype=bool)
            normals_c_full = np.zeros((n_v0_w, 3), dtype=np.float64)
            plan_c_full = np.full(n_v0_w, np.nan, dtype=np.float64)
            if len(valid_orig_idxs) > 0:
                has_n_c_full[valid_orig_idxs] = pca_c["has_n"]
                normals_c_full[valid_orig_idxs] = pca_c["normals"]
                plan_c_full[valid_orig_idxs] = pca_c["planarity"]

            c_idxs = valid_orig_idxs  # V0 is all valid
            n_common += len(c_idxs)

            v0_hn = v0_pca["has_n"][c_idxs]
            c_hn = has_n_c_full[c_idxs]
            pp = v0_hn & c_hn
            p_np = v0_hn & (~c_hn)
            np_p = (~v0_hn) & c_hn
            np_np = (~v0_hn) & (~c_hn)
            n_pp += int(np.sum(pp))
            n_p_np += int(np.sum(p_np))
            n_np_p += int(np.sum(np_p))
            n_np_np += int(np.sum(np_np))

            # Transition code per full-window point: -1=invalid, 0=NP->NP, 1=P->P, 2=P->NP, 3=NP->P
            trans_full = np.full(n_v0_w, -1, dtype=np.int8)
            trans_full[c_idxs[np_np]] = 0
            trans_full[c_idxs[pp]] = 1
            trans_full[c_idxs[p_np]] = 2
            trans_full[c_idxs[np_p]] = 3

            summary_save[f"win_{wi}_cond_{cond}_ok"] = ok_c
            summary_save[f"win_{wi}_cond_{cond}_has_n"] = has_n_c_full
            summary_save[f"win_{wi}_cond_{cond}_planarity"] = plan_c_full
            summary_save[f"win_{wi}_cond_{cond}_normals"] = normals_c_full
            summary_save[f"win_{wi}_cond_{cond}_transition"] = trans_full

            # 15-NN Jaccard on common valid points
            if len(valid_orig_idxs) >= K_NN and len(v0_pca["knn_idxs"]) > 0:
                knn_v0 = v0_pca["knn_idxs"][c_idxs]
                knn_c_val = pca_c["knn_idxs"][orig_to_val[c_idxs]]
                knn_c_orig = valid_orig_idxs[knn_c_val]
                jacc_w = np.empty(len(c_idxs), dtype=np.float64)
                for ii in range(len(c_idxs)):
                    s0 = set(knn_v0[ii].tolist())
                    sc = set(knn_c_orig[ii].tolist())
                    jacc_w[ii] = len(s0 & sc) / float(len(s0 | sc))
                jacc_all.append(jacc_w)
                if np.any(v0_hn):
                    jacc_v0p.append(jacc_w[v0_hn])

            # Planarity & normal angular diff arccos(clip(|n0 . nc|, -1, 1))
            v0_pl = v0_pca["planarity"][c_idxs]
            c_pl = plan_c_full[c_idxs]
            fin_pl = np.isfinite(v0_pl) & np.isfinite(c_pl)
            if np.any(fin_pl):
                dplan_all.append(c_pl[fin_pl] - v0_pl[fin_pl])
                plan_v0_list.append(v0_pl[fin_pl])
                plan_c_list.append(c_pl[fin_pl])

            dots = np.abs(np.einsum("ij,ij->i", v0_pca["normals"][c_idxs], normals_c_full[c_idxs]))
            ang = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
            theta_all.append(ang)
            if np.any(pp):
                theta_both_p.append(ang[pp])

            # Wall_X audit in this window: rebuilt_knn vs fixed_knn isolation
            ci_list = wx_by_win[wi]
            if ci_list:
                q_orig = np.array([wx_local_idxs[ci] for ci in ci_list], dtype=np.int64)
                fix_n, fix_hn, fix_all_ok = compute_fixed_knn_pca(
                    pts_full, ok_c, q_orig, v0_pca["knn_idxs"],
                    k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY, min_l1=MIN_L1,
                )
                for idx_in_q, ci in enumerate(ci_list):
                    oi = int(q_orig[idx_in_q])
                    n_lidar_cam = R_gt @ wx_np_ori[ci]
                    is_ok = bool(ok_c[oi])
                    wx_ok_arr[ci] = is_ok
                    wx_v0_hn_arr[ci] = bool(v0_pca["has_n"][oi])
                    if is_ok:
                        reb_hn = bool(has_n_c_full[oi])
                        wx_reb_hn_arr[ci] = reb_hn
                        if reb_hn:
                            wx_reb_ang_arr[ci] = float(
                                np.degrees(
                                    np.arccos(np.clip(abs(np.dot(normals_c_full[oi], n_lidar_cam)), -1.0, 1.0))
                                )
                            )
                    wx_fix_all_ok_arr[ci] = bool(fix_all_ok[idx_in_q])
                    if fix_all_ok[idx_in_q]:
                        f_hn = bool(fix_hn[idx_in_q])
                        wx_fix_hn_arr[ci] = f_hn
                        if f_hn:
                            wx_fix_ang_arr[ci] = float(
                                np.degrees(
                                    np.arccos(np.clip(abs(np.dot(fix_n[idx_in_q], n_lidar_cam)), -1.0, 1.0))
                                )
                            )

        jacc_cat = np.concatenate(jacc_all) if jacc_all else np.zeros(0)
        jacc_v0p_cat = np.concatenate(jacc_v0p) if jacc_v0p else np.zeros(0)
        dplan_cat = np.concatenate(dplan_all) if dplan_all else np.zeros(0)
        plan_v0_cat = np.concatenate(plan_v0_list) if plan_v0_list else np.zeros(0)
        plan_c_cat = np.concatenate(plan_c_list) if plan_c_list else np.zeros(0)
        th_both_cat = np.concatenate(theta_both_p) if theta_both_p else np.zeros(0)
        th_all_cat = np.concatenate(theta_all) if theta_all else np.zeros(0)

        wx_reb_ang_fin = wx_reb_ang_arr[np.isfinite(wx_reb_ang_arr)]
        wx_fix_ang_fin = wx_fix_ang_arr[np.isfinite(wx_fix_ang_arr)]
        wx_v0_on_ok = wx_v0_hn_arr[wx_ok_arr]
        wx_reb_on_ok = wx_reb_hn_arr[wx_ok_arr]
        wx_v0_on_fixok = wx_v0_hn_arr[wx_fix_all_ok_arr]
        wx_fix_on_fixok = wx_fix_hn_arr[wx_fix_all_ok_arr]

        wx_pca_cache[cond] = {
            "ok": wx_ok_arr,
            "v0_has_n": wx_v0_hn_arr,
            "reb_has_n": wx_reb_hn_arr,
            "reb_ang_deg": wx_reb_ang_arr,
            "fix_all_ok": wx_fix_all_ok_arr,
            "fix_has_n": wx_fix_hn_arr,
            "fix_ang_deg": wx_fix_ang_arr,
        }

        rows.append({
            "seq": seq,
            "cond": cond,
            "n_total_v0": n_total_v0,
            "n_valid_cond": n_valid_c,
            "n_invalid_cond": n_total_v0 - n_valid_c,
            "n_common_valid": n_common,
            "n_pp": n_pp,
            "n_p_np": n_p_np,
            "n_np_p": n_np_p,
            "n_np_np": n_np_np,
            "has_n_v0_pct": round(100.0 * (n_pp + n_p_np) / max(n_common, 1), 2),
            "has_n_cond_pct": round(100.0 * (n_pp + n_np_p) / max(n_common, 1), 2),
            "p_to_np_pct": round(100.0 * n_p_np / max(n_pp + n_p_np, 1), 2),
            "np_to_p_pct": round(100.0 * n_np_p / max(n_np_p + n_np_np, 1), 2),
            "knn_jaccard_mean": round(float(np.mean(jacc_cat)), 4) if len(jacc_cat) else np.nan,
            "knn_jaccard_med": round(float(np.median(jacc_cat)), 4) if len(jacc_cat) else np.nan,
            "knn_jaccard_v0planar_mean": round(float(np.mean(jacc_v0p_cat)), 4) if len(jacc_v0p_cat) else np.nan,
            "planarity_v0_med": round(float(np.median(plan_v0_cat)), 5) if len(plan_v0_cat) else np.nan,
            "planarity_cond_med": round(float(np.median(plan_c_cat)), 5) if len(plan_c_cat) else np.nan,
            "d_planarity_med": round(float(np.median(dplan_cat)), 5) if len(dplan_cat) else np.nan,
            "d_planarity_mean": round(float(np.mean(dplan_cat)), 5) if len(dplan_cat) else np.nan,
            "theta_both_planar_med_deg": round(float(np.median(th_both_cat)), 3) if len(th_both_cat) else np.nan,
            "theta_both_planar_mean_deg": round(float(np.mean(th_both_cat)), 3) if len(th_both_cat) else np.nan,
            "theta_both_planar_p90_deg": round(float(np.percentile(th_both_cat, 90)), 3) if len(th_both_cat) else np.nan,
            "theta_all_med_deg": round(float(np.median(th_all_cat)), 3) if len(th_all_cat) else np.nan,
            "wx_n_total": n_wx_total,
            "wx_n_valid": int(np.sum(wx_ok_arr)),
            "wx_reb_has_n_pct": round(100.0 * float(np.mean(wx_reb_on_ok)), 2) if len(wx_reb_on_ok) else np.nan,
            "wx_reb_p_to_np_pct": round(100.0 * float(np.sum(wx_v0_on_ok & (~wx_reb_on_ok))) / max(int(np.sum(wx_v0_on_ok)), 1), 2),
            "wx_reb_np_to_p_pct": round(100.0 * float(np.sum((~wx_v0_on_ok) & wx_reb_on_ok)) / max(int(np.sum(~wx_v0_on_ok)), 1), 2),
            "wx_reb_vs_lidar_med_deg": round(float(np.median(wx_reb_ang_fin)), 3) if len(wx_reb_ang_fin) else np.nan,
            "wx_reb_vs_lidar_mean_deg": round(float(np.mean(wx_reb_ang_fin)), 3) if len(wx_reb_ang_fin) else np.nan,
            "wx_fix_n_all_nbrs_ok": int(np.sum(wx_fix_all_ok_arr)),
            "wx_fix_has_n_pct": round(100.0 * float(np.mean(wx_fix_on_fixok)), 2) if len(wx_fix_on_fixok) else np.nan,
            "wx_fix_p_to_np_pct": round(100.0 * float(np.sum(wx_v0_on_fixok & (~wx_fix_on_fixok))) / max(int(np.sum(wx_v0_on_fixok)), 1), 2),
            "wx_fix_np_to_p_pct": round(100.0 * float(np.sum((~wx_v0_on_fixok) & wx_fix_on_fixok)) / max(int(np.sum(~wx_v0_on_fixok)), 1), 2),
            "wx_fix_vs_lidar_med_deg": round(float(np.median(wx_fix_ang_fin)), 3) if len(wx_fix_ang_fin) else np.nan,
            "wx_fix_vs_lidar_mean_deg": round(float(np.mean(wx_fix_ang_fin)), 3) if len(wx_fix_ang_fin) else np.nan,
        })

    if save_summary:
        ba_cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ba_cache_dir / f"seq_{seq}_ba_pca_summary.npz", **summary_save)
    return rows, wx_pca_cache


def run_part_g2(
    seq: str,
    scalars: dict[str, Any],
    cond_data: dict[str, list[dict[str, np.ndarray]]],
    wx_widx: np.ndarray,
    wx_local_idxs: np.ndarray,
    wx_np_ori: np.ndarray,
    wx_pca_cache: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Part G-2: Fixed EXP-099 Wall_X correspondence evaluation (Seq 04 n=122 & Seq 06 n=327)."""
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
        sel_idxs = np.flatnonzero(wx_sel)
        P_c_wx = np.array(
            [wins_c[int(wx_widx[i])]["sfm_c"][int(wx_local_idxs[i])] for i in sel_idxs],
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

        # Normal angle vs LiDAR N_p & planarity retention % on this exact subset
        wp = wx_pca_cache[cond]
        v0_hn_s = wp["v0_has_n"][wx_sel]
        reb_hn_s = wp["reb_has_n"][wx_sel]
        reb_ang_s = wp["reb_ang_deg"][wx_sel]
        reb_ang_fin = reb_ang_s[np.isfinite(reb_ang_s)]

        fix_ok_s = wp["fix_all_ok"][wx_sel]
        fix_v0_hn = v0_hn_s[fix_ok_s]
        fix_hn = wp["fix_has_n"][wx_sel][fix_ok_s]
        fix_ang_s = wp["fix_ang_deg"][wx_sel]
        fix_ang_fin = fix_ang_s[np.isfinite(fix_ang_s)]

        n_v0_p_reb = int(np.sum(v0_hn_s))
        reb_plan_ret = round(100.0 * float(np.sum(v0_hn_s & reb_hn_s)) / n_v0_p_reb, 2) if n_v0_p_reb > 0 else np.nan
        n_v0_p_fix = int(np.sum(fix_v0_hn))
        fix_plan_ret = round(100.0 * float(np.sum(fix_v0_hn & fix_hn)) / n_v0_p_fix, 2) if n_v0_p_fix > 0 else np.nan

        # Build combined corr dict (selected Wall_X + fixed Ground/Wall_Y at V0)
        corr_comb = {
            "P_c": np.vstack([scalars["corr99_P_c"][non_wx_mask], P_c_wx]),
            "C_p": np.vstack([scalars["corr99_C_p"][non_wx_mask], C_p_wx]),
            "N_p": np.vstack([scalars["corr99_N_p"][non_wx_mask], N_p_wx]),
        }
        _, diag_gt = run_d1_coarse_it0_step(X_gt, corr_comb)
        _, diag_pre = run_d1_coarse_it0_step(X_pre, corr_comb)

        return {
            "seq": seq,
            "cond": cond,
            "subset": subset_name,
            "n_wx": int(np.sum(wx_sel)),
            "n_wx_total": len(wx_global_idxs),
            "n_total_corr": len(corr_comb["P_c"]),
            "wall_x_med_r_gt_cm": round(med_r * 100.0, 2),
            "wall_x_abs_r_gt_cm": round(abs_med_r * 100.0, 2),
            "wall_x_mad_r_gt_cm": round(mad_r * 100.0, 2),
            "wall_x_rmse_r_gt_cm": round(rmse_r * 100.0, 2),
            "wall_x_w_mean_pre": round(float(np.mean(w_pre)), 4),
            "wx_reb_has_n_pct": round(100.0 * float(np.mean(reb_hn_s)), 2) if len(reb_hn_s) else np.nan,
            "wx_reb_plan_ret_pct": reb_plan_ret,
            "wx_reb_vs_lidar_med_deg": round(float(np.median(reb_ang_fin)), 3) if len(reb_ang_fin) else np.nan,
            "wx_reb_vs_lidar_mean_deg": round(float(np.mean(reb_ang_fin)), 3) if len(reb_ang_fin) else np.nan,
            "wx_fix_n_all_nbrs_ok": int(np.sum(fix_ok_s)),
            "wx_fix_plan_ret_pct": fix_plan_ret,
            "wx_fix_vs_lidar_med_deg": round(float(np.median(fix_ang_fin)), 3) if len(fix_ang_fin) else np.nan,
            "dtz_from_gt_cm": round(float(diag_gt["dt_m"][2] * 100.0), 2),
            "dtz_from_pre_cm": round(float(diag_pre["dt_m"][2] * 100.0), 2),
            "eig0_htt_from_gt": round(float(diag_gt["eigvals_htt"][0]), 3),
            "eig0_htt_from_pre": round(float(diag_pre["eigvals_htt"][0]), 3),
            "obs_dim_from_gt": diag_gt["obs_dim"],
            "obs_dim_from_pre": diag_pre["obs_dim"],
        }

    rows: list[dict[str, Any]] = []
    rows.append(_eval_subset("V0", "full_v0", np.ones(len(wx_global_idxs), dtype=bool)))
    for cond in cond_data:
        rows.append(_eval_subset(cond, "common_valid", common_wx))
        cond_ok = wx_pca_cache[cond]["ok"]
        if not np.array_equal(cond_ok, common_wx) and int(np.sum(cond_ok)) > 0:
            rows.append(_eval_subset(cond, "cond_valid", cond_ok))
    return rows


def run_part_g3(
    seq: str,
    scalars: dict[str, Any],
    base_windows: list[dict[str, Any]],
    dt_frames: list[dict[str, Any]],
    cond_data: dict[str, list[dict[str, np.ndarray]]],
) -> list[dict[str, Any]]:
    """Part G-3: Full re-matching Surface C3 (D1 DegGuard) + Always 6-DoF DT per condition."""
    X_gt = scalars["X_gt"]
    X_he = scalars["X_he"]
    K = scalars["K"]
    R_gt = X_gt[:3, :3]

    ev_he = evaluate_camera_lidar(X_he, X_gt)
    he_t_cm = round(float(ev_he["translation_error_total_m"] * 100.0), 2)
    he_r_deg = round(float(ev_he["rotation_error_total_deg"]), 3)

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
        # Fresh PCA normals on condition's [2.0, 35.0] m points (rebuilds cKDTree internally)
        attach_sfm_normals(items, k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY)

        X_pre, _ = estimate_ground_offset_prealign(X_he, items)
        ev_pre = evaluate_camera_lidar(X_pre, X_gt)
        gndpre_t_cm = round(float(ev_pre["translation_error_total_m"] * 100.0), 2)
        gndpre_r_deg = round(float(ev_pre["rotation_error_total_deg"]), 3)

        # Coarse_it0 full re-matching diagnostic
        corr_it0 = extract_iter_correspondences(X_pre, items, it=0)
        if len(corr_it0["P_c"]) >= 20:
            _, diag_it0 = run_d1_coarse_it0_step(X_pre, corr_it0)
            coarse_it0_dtz_cm = round(float(diag_it0["dt_m"][2] * 100.0), 2)
        else:
            coarse_it0_dtz_cm = np.nan
        c0_ng = int(np.sum(corr_it0["G_id"] == 0))
        c0_nwx = int(np.sum(corr_it0["G_id"] == 1))
        c0_nwy = int(np.sum(corr_it0["G_id"] == 2))

        # Exact EXP-098 A2 Surface C3 (D1 DegGuard, NO EXP-101 Cluster Guard)
        X_c3, c3_diag = solve_p2plane_twostage_degguard(
            X_pre, items,
            eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
            legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
        )
        ev_c3 = evaluate_camera_lidar(X_c3, X_gt)
        c3_xyz = (X_c3[:3, 3] - X_gt[:3, 3]) * 100.0

        last_it = max(int(c3_diag.get("iteration", 5)), 0)
        corr_fin = extract_iter_correspondences(X_c3, items, it=last_it)
        wx_uniq_pid, wx_phys_cl = count_wx_phys_clusters(corr_fin, R_gt)

        # Exact EXP-098 A2 Always 6-DoF DT refinement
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
            "he_r_deg": he_r_deg,
            "gndpre_t_cm": gndpre_t_cm,
            "gndpre_r_deg": gndpre_r_deg,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-cache-dir", type=Path, default=DEFAULT_REF_CACHE_DIR)
    ap.add_argument("--ba-cache-dir", type=Path, default=DEFAULT_BA_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--v0-only", action="store_true", help="Verify V0 baseline only without writing CSVs/npz")
    ap.add_argument("--seqs", nargs="+", default=list(SEQS))
    args = ap.parse_args()

    all_g1_rows: list[dict[str, Any]] = []
    all_g2_rows: list[dict[str, Any]] = []
    all_g3_rows: list[dict[str, Any]] = []

    for seq in args.seqs:
        print(f"\n=== EXP-102 Part G: KITTI Seq {seq} ===", flush=True)
        scalars, base_windows, dt_frames, _ = load_exp100_seq(args.ref_cache_dir, seq)
        cond_data, ba_path = load_ba_conds(args.ba_cache_dir, seq, base_windows, v0_only=args.v0_only)
        print(f"  BA cache: {ba_path if ba_path else 'NOT FOUND (V0 only)'}", flush=True)
        print(f"  Loaded conditions: {list(cond_data.keys())}", flush=True)

        wx_widx, wx_local_idxs, wx_np_ori = build_wallx_lookup(base_windows, scalars)

        g1_rows, wx_pca_cache = run_part_g1(
            seq, base_windows, cond_data, wx_widx, wx_local_idxs, wx_np_ori,
            scalars["X_gt"][:3, :3], args.ba_cache_dir,
            save_summary=(not args.v0_only),
        )
        g2_rows = run_part_g2(seq, scalars, cond_data, wx_widx, wx_local_idxs, wx_np_ori, wx_pca_cache)
        g3_rows = run_part_g3(seq, scalars, base_windows, dt_frames, cond_data)

        all_g1_rows.extend(g1_rows)
        all_g2_rows.extend(g2_rows)
        all_g3_rows.extend(g3_rows)

        print("  --- G-1 PCA/Normal ---", flush=True)
        for r in g1_rows:
            print(
                f"  [{seq} {r['cond']}] valid={r['n_valid_cond']}/{r['n_total_v0']} "
                f"has_n={r['has_n_cond_pct']:.2f}% (P->NP={r['p_to_np_pct']:.2f}%, NP->P={r['np_to_p_pct']:.2f}%) "
                f"J={r['knn_jaccard_mean']:.4f} th_pp={r['theta_both_planar_med_deg']:.3f}deg "
                f"wx_reb={r['wx_reb_vs_lidar_med_deg']:.3f}deg wx_fix={r['wx_fix_vs_lidar_med_deg']:.3f}deg",
                flush=True,
            )

        print("  --- G-2 Fixed Wall_X ---", flush=True)
        for r in g2_rows:
            print(
                f"  [{seq} {r['cond']} {r['subset']}] n_wx={r['n_wx']}/{r['n_wx_total']} "
                f"r_GT={r['wall_x_med_r_gt_cm']:.2f}cm (abs={r['wall_x_abs_r_gt_cm']:.2f}, "
                f"MAD={r['wall_x_mad_r_gt_cm']:.2f}, RMSE={r['wall_x_rmse_r_gt_cm']:.2f}) "
                f"ret={r['wx_reb_plan_ret_pct']}% ang={r['wx_reb_vs_lidar_med_deg']}deg "
                f"dtz_GT={r['dtz_from_gt_cm']:.2f}cm dtz_Pre={r['dtz_from_pre_cm']:.2f}cm "
                f"eig0_Pre={r['eig0_htt_from_pre']:.3f} obs={r['obs_dim_from_pre']}",
                flush=True,
            )

        print("  --- G-3 Full Re-match C3 + Always 6-DoF DT ---", flush=True)
        for r in g3_rows:
            print(
                f"  [{seq} {r['cond']}] HE={r['he_t_cm']:.2f}cm Pre={r['gndpre_t_cm']:.2f}cm "
                f"C3={r['c3_t_cm']:.2f}cm (tx/ty/tz={r['c3_tx_cm']:.2f}/{r['c3_ty_cm']:.2f}/{r['c3_tz_cm']:.2f}, "
                f"r={r['c3_r_deg']:.3f}deg, deg={r['c3_deg']}, n={r['c3_n_g']}/{r['c3_n_wx']}/{r['c3_n_wy']}, "
                f"wx_cl={r['c3_wx_phys_clusters']}) "
                f"DT6={r['dt_t_cm']:.2f}cm (r={r['dt_r_deg']:.3f}deg, ok={r['dt_opt_ok']}, px={r['dt_med_px']}) "
                f"[{r['runtime_s']:.2f}s]",
                flush=True,
            )

    if args.v0_only:
        print("\n[V0-only verification mode] Skipping CSV and summary npz writes.", flush=True)
        return

    write_csv(args.out_dir / "pca_normal_transition.csv", all_g1_rows)
    write_csv(args.out_dir / "wallx_fixed_correspondence.csv", all_g2_rows)
    write_csv(args.out_dir / "calibration_per_condition.csv", all_g3_rows)
    print(f"\nSaved CSVs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
