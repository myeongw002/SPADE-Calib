#!/usr/bin/env python3
"""SPADE-EXP-108 Agent A: SfM Landmark Geometry, Fixed-Pose Conditional Covariance,
Plane-Normal Projected Uncertainty, and Empirical Landmark Stability.

Strictly GT-free for all reliability, uncertainty, covariance, and outlier-detection
metrics. GT is used ONLY for post-hoc evaluation of the pose-jump detector,
`sigma_plane_oracle`, and Table 2 GT-residual summaries.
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp099_geometry import compute_kitti_gt_cam2_poses
from exp100_motion_and_tri import triangulate_multiview_fast
from exp_all11_common import ALL_SEQS, write_csv

EXP106_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp106_cache"
)
EXP107_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
OUT_DIR = ROOT / "results/exp108_sfm_reliability_20261228"
SIGMA_PX = 1.0
Z_MIN_POS = 1e-6


# ---------------------------------------------------------------------------
# Pure, unit-testable math primitives
# ---------------------------------------------------------------------------
def projection_jacobian_world(
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    P_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact 2x3 Jacobian d[u,v]/dP_w for a single camera observation.

    Note: q = R_cw @ P_w + t_cw = [X, Y, Z], u = fx * X/Z + cx, v = fy * Y/Z + cy.
    Returns (J_2x3, uv_hat_2, Z_depth).
    """
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    q = R_cw @ P_w + t_cw
    X, Y, Z = float(q[0]), float(q[1]), float(q[2])
    if Z <= Z_MIN_POS:
        return np.zeros((2, 3), dtype=np.float64), np.array([np.nan, np.nan]), Z
    inv_z = 1.0 / Z
    inv_z2 = inv_z * inv_z
    J_proj = np.array([
        [fx * inv_z, 0.0, -fx * X * inv_z2],
        [0.0, fy * inv_z, -fy * Y * inv_z2],
    ], dtype=np.float64)
    J = J_proj @ R_cw
    uv_hat = np.array([fx * X * inv_z + cx, fy * Y * inv_z + cy], dtype=np.float64)
    return J, uv_hat, Z


def fixed_pose_landmark_covariance(
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    P_w: np.ndarray,
    *,
    sigma_px: float = SIGMA_PX,
    rcond_rank: float = 1e-9,
) -> dict[str, Any]:
    """Fixed-pose conditional 3D covariance of a single landmark from M cameras.

    Excludes non-positive depth (Z <= Z_MIN_POS) observations.
    When rank < 3, computes observable-subspace pseudoinverse separately and
    NEVER treats unobserved directions as zero variance.
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    q = np.einsum("mij,j->mi", R_cw, P_w) + t_cw  # (M, 3)
    z = q[:, 2]
    pos = z > Z_MIN_POS
    n_neg = int(np.sum(~pos))
    n_pos = int(np.sum(pos))

    if n_pos == 0:
        return {
            "H": np.zeros((3, 3), dtype=np.float64),
            "cov": np.full((3, 3), np.nan, dtype=np.float64),
            "cov_obs": np.full((3, 3), np.nan, dtype=np.float64),
            "eig_H_asc": np.zeros(3, dtype=np.float64),
            "rank": 0,
            "is_rank_def": True,
            "n_pos": 0,
            "n_neg": n_neg,
        }

    qp = q[pos]
    Rp = R_cw[pos]
    inv_z = 1.0 / qp[:, 2]
    inv_z2 = inv_z * inv_z
    # J_u = fx*(inv_z*R[0] - X*inv_z2*R[2]), J_v = fy*(inv_z*R[1] - Y*inv_z2*R[2])
    Ju = fx * (inv_z[:, None] * Rp[:, 0, :] - (qp[:, 0] * inv_z2)[:, None] * Rp[:, 2, :])
    Jv = fy * (inv_z[:, None] * Rp[:, 1, :] - (qp[:, 1] * inv_z2)[:, None] * Rp[:, 2, :])
    inv_var = 1.0 / (float(sigma_px) ** 2)
    H = (Ju.T @ Ju + Jv.T @ Jv) * inv_var
    H = 0.5 * (H + H.T)

    ev, V = np.linalg.eigh(H)  # ascending
    ev = np.maximum(ev, 0.0)
    thresh = max(rcond_rank * float(ev[-1]), 1e-15)
    obs_mask = ev > thresh
    rank = int(np.sum(obs_mask))
    is_rank_def = rank < 3

    if rank == 0:
        cov = np.full((3, 3), np.nan, dtype=np.float64)
        cov_obs = np.full((3, 3), np.nan, dtype=np.float64)
    elif rank == 3:
        cov = (V * (1.0 / ev)[None, :]) @ V.T
        cov = 0.5 * (cov + cov.T)
        cov_obs = cov
    else:
        cov = np.full((3, 3), np.inf, dtype=np.float64)
        Vo = V[:, obs_mask]
        evo = ev[obs_mask]
        cov_obs = (Vo * (1.0 / evo)[None, :]) @ Vo.T
        cov_obs = 0.5 * (cov_obs + cov_obs.T)

    return {
        "H": H,
        "cov": cov,
        "cov_obs": cov_obs,
        "eig_H_asc": ev,
        "rank": rank,
        "is_rank_def": is_rank_def,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def plane_normal_variance(
    cov_anchor: np.ndarray,
    R_X: np.ndarray,
    plane_n: np.ndarray,
) -> float:
    """Exact variance of solver residual r_i = ((P_c - t_X) @ R_X - C_p) · N_p w.r.t. P_c.

    Since dr_i / dP_c = u_c^T with u_c = R_X @ N_p (row: N_p @ R_X.T),
    sigma_plane^2 = u_c^T @ cov_anchor @ u_c.
    """
    n_u = plane_n / max(float(np.linalg.norm(plane_n)), 1e-12)
    u_c = R_X @ n_u
    return float(u_c @ cov_anchor @ u_c)


def detect_pose_jumps_gt_free(
    cam_fids: np.ndarray,
    cam_R_cw: np.ndarray,
    cam_t_cw_m: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """GT-free consecutive camera pose jump outlier detector.

    Flags a registered frame as a jump outlier if BOTH steps into/out of it (or step
    from median-consistent neighbor) exceed max(10 * med_dt, 20.0 m) OR rot > 45 deg.
    Uses a neighbor-consistency check so a single jumped frame is flagged cleanly
    without falsely flagging its following normal frame.
    """
    n = len(cam_fids)
    centers = -np.einsum("mji,mj->mi", cam_R_cw, cam_t_cw_m)
    is_jump = np.zeros(n, dtype=bool)
    if n < 3:
        return is_jump, {"med_dt_m": 0.0, "dt_thresh_m": 20.0, "n_flagged": 0}

    dts = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    dR = np.einsum("mij,mkj->mik", cam_R_cw[1:], cam_R_cw[:-1])
    cos_ang = np.clip(0.5 * (np.trace(dR, axis1=1, axis2=2) - 1.0), -1.0, 1.0)
    drots = np.degrees(np.arccos(cos_ang))

    med_dt = float(np.median(dts))
    dt_thresh = max(10.0 * med_dt, 20.0)
    rot_thresh = 45.0

    # Compare each pose i against the local median of its neighbors [i-2, i-1, i+1, i+2]
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        nbrs = [j for j in range(lo, hi) if j != i]
        if len(nbrs) < 2:
            continue
        c_ref = np.median(centers[nbrs], axis=0)
        dist_ref = float(np.linalg.norm(centers[i] - c_ref))
        # Rotation angle to closest neighbor
        min_rot = min(
            math.degrees(math.acos(float(np.clip(0.5 * (np.trace(cam_R_cw[i] @ cam_R_cw[j].T) - 1.0), -1.0, 1.0))))
            for j in nbrs
        )
        if dist_ref > dt_thresh or min_rot > rot_thresh:
            is_jump[i] = True

    return is_jump, {
        "med_dt_m": round(med_dt, 4),
        "dt_thresh_m": round(dt_thresh, 3),
        "rot_thresh_deg": rot_thresh,
        "n_flagged": int(np.sum(is_jump)),
        "flagged_fids": [int(cam_fids[i]) for i in np.flatnonzero(is_jump)],
    }


def _eval_pose_jumps_vs_gt(seq: str, cam_fids: np.ndarray, cam_R_cw: np.ndarray, cam_t_cw_m: np.ndarray, is_jump: np.ndarray) -> dict[str, Any]:
    """Post-hoc evaluation of GT-free jump detector against KITTI GT Camera2 trajectory."""
    gt = compute_kitti_gt_cam2_poses(seq)
    R_gt = gt["R_cw"]
    t_gt = gt["t_cw"]
    C_gt = -np.einsum("mji,mj->mi", R_gt, t_gt)
    C_sfm = -np.einsum("mji,mj->mi", cam_R_cw, cam_t_cw_m)
    # Match frames inside GT bounds
    ok = cam_fids < len(C_gt)
    if int(np.sum(ok)) < 5:
        return {"ok": False}
    f_ok = cam_fids[ok]
    # Frame-to-frame step error ratio: compare ||dC_sfm|| vs ||dC_gt||
    gt_dts = np.linalg.norm(np.diff(C_gt[f_ok], axis=0), axis=1)
    # True jump label: step to neighbors differs from GT step by > 20 m or > 45 deg
    gt_outlier = np.zeros(len(f_ok), dtype=bool)
    # Use Sim(3)-free neighbor-relative distance error vs GT neighbor distance
    for i in range(len(f_ok)):
        lo = max(0, i - 2)
        hi = min(len(f_ok), i + 3)
        nbrs = [j for j in range(lo, hi) if j != i]
        if len(nbrs) < 2:
            continue
        d_sfm = float(np.median(np.linalg.norm(C_sfm[ok][nbrs] - C_sfm[ok][i], axis=1)))
        d_gt = float(np.median(np.linalg.norm(C_gt[f_ok[nbrs]] - C_gt[f_ok[i]], axis=1)))
        if abs(d_sfm - d_gt) > 20.0:
            gt_outlier[i] = True
    pred = is_jump[ok]
    tp = int(np.sum(pred & gt_outlier))
    fp = int(np.sum(pred & ~gt_outlier))
    fn = int(np.sum(~pred & gt_outlier))
    return {
        "n_gt_outliers": int(np.sum(gt_outlier)),
        "tp": tp, "fp": fp, "fn": fn,
        "gt_outlier_fids": [int(f_ok[i]) for i in np.flatnonzero(gt_outlier)],
    }


def _stratified_sample_indices(
    lm_has_n: np.ndarray,
    depth_med: np.ndarray,
    tri_max_deg: np.ndarray,
    lm_grp_map: np.ndarray,
    valid_mask: np.ndarray,
    max_samples: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic stratified sample (depth x tri_angle x has_n x group)."""
    rng = np.random.default_rng(seed)
    cands = np.flatnonzero(valid_mask)
    if len(cands) <= max_samples:
        return np.sort(cands)

    d_edges = np.nanpercentile(depth_med[cands], [25, 50, 75])
    a_edges = np.nanpercentile(tri_max_deg[cands], [33.3, 66.7])
    d_bin = np.digitize(depth_med[cands], d_edges)
    a_bin = np.digitize(tri_max_deg[cands], a_edges)
    h_bin = lm_has_n[cands].astype(np.int32)
    g_bin = lm_grp_map[cands]  # -1=unmatched, 0=G, 1=WX, 2=WY

    strata: dict[tuple[int, int, int, int], list[int]] = {}
    for k, ci in enumerate(cands):
        key = (int(d_bin[k]), int(a_bin[k]), int(h_bin[k]), int(g_bin[k]))
        strata.setdefault(key, []).append(int(ci))

    # Proportional allocation with min 1 per non-empty stratum
    selected: list[int] = []
    keys = sorted(strata.keys())
    # First shuffle each stratum deterministically
    for key in keys:
        arr = np.array(strata[key], dtype=np.int64)
        rng.shuffle(arr)
        strata[key] = arr.tolist()

    # Round 1: give 1 to each stratum (up to max_samples)
    if len(keys) <= max_samples:
        for key in keys:
            selected.append(strata[key].pop())
        rem = max_samples - len(selected)
        leftover_tot = sum(len(v) for v in strata.values())
        if rem > 0 and leftover_tot > 0:
            extras: list[int] = []
            for key in keys:
                n_take = int(round(rem * len(strata[key]) / leftover_tot))
                n_take = min(n_take, len(strata[key]))
                extras.extend(strata[key][:n_take])
            if len(extras) < rem:
                pool = [x for key in keys for x in strata[key] if x not in set(extras)]
                rng.shuffle(pool)
                extras.extend(pool[: rem - len(extras)])
            elif len(extras) > rem:
                rng.shuffle(extras)
                extras = extras[:rem]
            selected.extend(extras)
    else:
        rng.shuffle(keys)
        for key in keys[:max_samples]:
            selected.append(strata[key][0])

    return np.sort(np.asarray(selected, dtype=np.int64))


def analyze_seq(seq: str, *, max_stab_samples: int = 1000, seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    z = np.load(CACHE_DIR / f"sfm_cache_seq_{seq}.npz")
    K = z["K"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    s_ref = float(z["s_ref"])
    alpha_k = z["alpha_k_per_seg"]
    X_gt = z["X_gt"]

    cam_fids = z["cam_fids"]
    cam_R_cw = z["cam_R_cw"]
    cam_t_cw_raw = z["cam_t_cw_raw"]
    fid_to_cidx = {int(f): i for i, f in enumerate(cam_fids)}
    cam_C_raw = -np.einsum("mji,mj->mi", cam_R_cw, cam_t_cw_raw)

    # Detect GT-free pose jumps in approximate metric scale (s_ref)
    jump_mask, jump_info = detect_pose_jumps_gt_free(cam_fids, cam_R_cw, cam_t_cw_raw * s_ref)
    jump_eval = _eval_pose_jumps_vs_gt(seq, cam_fids, cam_R_cw, cam_t_cw_raw * s_ref, jump_mask)

    # Camera forward velocity direction in world frame (for epipole angle)
    cam_fwd_w = np.zeros_like(cam_C_raw)
    for i in range(len(cam_fids)):
        if i == 0:
            v = cam_C_raw[1] - cam_C_raw[0]
        elif i == len(cam_fids) - 1:
            v = cam_C_raw[-1] - cam_C_raw[-2]
        else:
            v = cam_C_raw[i + 1] - cam_C_raw[i - 1]
        nv = float(np.linalg.norm(v))
        cam_fwd_w[i] = v / nv if nv > 1e-12 else cam_R_cw[i, 2, :]

    lm_seg = z["lm_seg_id"]
    lm_anc = z["lm_anc_fid"]
    lm_pid = z["lm_pid"]
    lm_up = z["lm_up_idx"]
    lm_scale = z["lm_scale_eff"]
    lm_xyz_raw = z["lm_xyz_raw"]
    lm_xyz_m = z["lm_xyz_metric"]
    lm_xyz_anc = z["lm_xyz_anchor"]
    lm_col_err = z["lm_colmap_err"]
    lm_tr_len = z["lm_track_len"]
    lm_has_n = z["lm_has_n"]
    obs_ptr = z["obs_ptr"]
    obs_fid = z["obs_fid"]
    obs_uv = z["obs_uv"]
    uniq_pids = z["uniq_pids"]
    n_lm = len(lm_pid)

    # Compute A1 + A2 once per UNIQUE active PID (at unit s_eff=1 in metric s_ref? No, store raw-scale & scale per lm!)
    # Even cleaner: compute H_raw (in raw COLMAP units) per unique PID once, then scale by 1/s_eff^2 -> Sigma_w = s_eff^2 * Sigma_raw!
    # Double-check mathematical identity: J_metric = J_raw / s_eff => H_metric = H_raw / s_eff^2 => Sigma_metric = s_eff^2 * Sigma_raw!
    # Verify this identity numerically on 20 random landmarks!
    n_up = len(uniq_pids)
    up_n_uniq_cams = np.zeros(n_up, dtype=np.int32)
    up_n_neg_depth = np.zeros(n_up, dtype=np.int32)
    up_n_jump_obs = np.zeros(n_up, dtype=np.int32)
    up_reproj_mean = np.full(n_up, np.nan, dtype=np.float64)
    up_reproj_med = np.full(n_up, np.nan, dtype=np.float64)
    up_reproj_p90 = np.full(n_up, np.nan, dtype=np.float64)
    up_reproj_max = np.full(n_up, np.nan, dtype=np.float64)
    up_obs_span_f = np.zeros(n_up, dtype=np.int32)
    up_tri_max_deg = np.full(n_up, np.nan, dtype=np.float64)
    up_tri_med_deg = np.full(n_up, np.nan, dtype=np.float64)
    up_tri_p25_deg = np.full(n_up, np.nan, dtype=np.float64)
    up_tri_p75_deg = np.full(n_up, np.nan, dtype=np.float64)
    up_ray_div_deg = np.full(n_up, np.nan, dtype=np.float64)
    up_base_max_raw = np.full(n_up, np.nan, dtype=np.float64)
    up_base_med_raw = np.full(n_up, np.nan, dtype=np.float64)
    up_depth_med_raw = np.full(n_up, np.nan, dtype=np.float64)
    up_depth_min_raw = np.full(n_up, np.nan, dtype=np.float64)
    up_depth_max_raw = np.full(n_up, np.nan, dtype=np.float64)
    up_epipole_deg = np.full(n_up, np.nan, dtype=np.float64)
    up_med_obs_fid = np.full(n_up, -1, dtype=np.int32)
    up_med_obs_ray_w = np.zeros((n_up, 3), dtype=np.float64)
    up_cov_raw = np.full((n_up, 3, 3), np.nan, dtype=np.float64)
    up_cov_obs_raw = np.full((n_up, 3, 3), np.nan, dtype=np.float64)
    up_eig_H_raw = np.zeros((n_up, 3), dtype=np.float64)
    up_rank = np.zeros(n_up, dtype=np.int8)
    up_col_err_ref = np.full(n_up, np.nan, dtype=np.float64)

    # Map unique pid -> first lm raw xyz (exact same tr.xyz for all occurrences of pid)
    up_xyz_raw = np.zeros((n_up, 3), dtype=np.float64)
    up_xyz_raw[lm_up] = lm_xyz_raw
    up_col_err_ref[lm_up] = lm_col_err

    # Pre-map obs_fid -> cidx (vectorized)
    max_fid = int(cam_fids[-1]) + 1
    fid_lut = np.full(max_fid, -1, dtype=np.int32)
    fid_lut[cam_fids] = np.arange(len(cam_fids), dtype=np.int32)
    obs_cidx = fid_lut[obs_fid]

    for ui in range(n_up):
        a, b = int(obs_ptr[ui]), int(obs_ptr[ui + 1])
        if b <= a:
            continue
        cidxs = obs_cidx[a:b]
        fids_o = obs_fid[a:b]
        uvs = obs_uv[a:b]
        Pw = up_xyz_raw[ui]

        # Reprojection errors on ALL observations (for exact COLMAP error_px check)
        Rs = cam_R_cw[cidxs]
        ts = cam_t_cw_raw[cidxs]
        qs = np.einsum("mij,j->mi", Rs, Pw) + ts
        zs = qs[:, 2]
        pos = zs > Z_MIN_POS
        n_neg = int(np.sum(~pos))
        up_n_neg_depth[ui] = n_neg
        up_n_jump_obs[ui] = int(np.sum(jump_mask[cidxs]))

        if int(np.sum(pos)) == 0:
            continue
        qp = qs[pos]
        inv_z = 1.0 / qp[:, 2]
        u_hat = fx * qp[:, 0] * inv_z + cx
        v_hat = fy * qp[:, 1] * inv_z + cy
        errs = np.hypot(u_hat - uvs[pos, 0], v_hat - uvs[pos, 1])
        up_reproj_mean[ui] = float(np.mean(errs))
        up_reproj_med[ui] = float(np.median(errs))
        up_reproj_p90[ui] = float(np.percentile(errs, 90))
        up_reproj_max[ui] = float(np.max(errs))

        # Deduplicate to UNIQUE positive-depth camera frames (pick lowest reproj err per frame)
        fids_p = fids_o[pos]
        cidxs_p = cidxs[pos]
        if len(fids_p) != len(np.unique(fids_p)):
            best_idx: dict[int, tuple[float, int]] = {}
            for k_i in range(len(fids_p)):
                ff = int(fids_p[k_i])
                ee = float(errs[k_i])
                if ff not in best_idx or ee < best_idx[ff][0]:
                    best_idx[ff] = (ee, k_i)
            keep_k = np.array([v[1] for v in best_idx.values()], dtype=np.int64)
            keep_k = keep_k[np.argsort(fids_p[keep_k])]
            fids_u = fids_p[keep_k]
            cidxs_u = cidxs_p[keep_k]
            qp_u = qp[keep_k]
        else:
            fids_u = fids_p
            cidxs_u = cidxs_p
            qp_u = qp

        nu = len(fids_u)
        up_n_uniq_cams[ui] = nu
        up_obs_span_f[ui] = int(fids_u[-1] - fids_u[0]) if nu >= 2 else 0
        up_depth_med_raw[ui] = float(np.median(qp_u[:, 2]))
        up_depth_min_raw[ui] = float(np.min(qp_u[:, 2]))
        up_depth_max_raw[ui] = float(np.max(qp_u[:, 2]))

        # Median observing camera ray & epipole angle (world frame)
        med_k = nu // 2
        up_med_obs_fid[ui] = int(fids_u[med_k])
        C_u = cam_C_raw[cidxs_u]
        rays = Pw[None, :] - C_u
        r_norms = np.linalg.norm(rays, axis=1, keepdims=True)
        rays_u = rays / np.maximum(r_norms, 1e-12)
        up_med_obs_ray_w[ui] = rays_u[med_k]
        epi_dot = float(np.clip(abs(np.dot(rays_u[med_k], cam_fwd_w[cidxs_u[med_k]])), 0.0, 1.0))
        up_epipole_deg[ui] = math.degrees(math.acos(epi_dot))

        if nu >= 2:
            # Pairwise angles & baselines
            dots = np.clip(rays_u @ rays_u.T, -1.0, 1.0)
            iu = np.triu_indices(nu, k=1)
            angs = np.degrees(np.arccos(dots[iu]))
            up_tri_max_deg[ui] = float(np.max(angs))
            up_tri_med_deg[ui] = float(np.median(angs))
            up_tri_p25_deg[ui] = float(np.percentile(angs, 25))
            up_tri_p75_deg[ui] = float(np.percentile(angs, 75))
            up_ray_div_deg[ui] = float(np.mean(angs))
            diff_c = C_u[:, None, :] - C_u[None, :, :]
            bs = np.linalg.norm(diff_c[iu], axis=-1)
            up_base_max_raw[ui] = float(np.max(bs))
            up_base_med_raw[ui] = float(np.median(bs))

        # Fixed-pose conditional covariance in raw COLMAP coords (scaled by s_eff^2 below)
        cov_res = fixed_pose_landmark_covariance(K, cam_R_cw[cidxs_u], cam_t_cw_raw[cidxs_u], Pw, sigma_px=SIGMA_PX)
        up_cov_raw[ui] = cov_res["cov"]
        up_cov_obs_raw[ui] = cov_res["cov_obs"]
        up_eig_H_raw[ui] = cov_res["eig_H_asc"]
        up_rank[ui] = np.int8(cov_res["rank"])

    # Verify scaling identity: s_eff^2 * cov_raw == cov_metric on 20 random valid landmarks
    valid_up = np.flatnonzero(up_rank == 3)
    rng_chk = np.random.default_rng(0)
    max_scale_id_err = 0.0
    if len(valid_up) > 0:
        for ui in rng_chk.choice(valid_up, size=min(20, len(valid_up)), replace=False):
            a, b = int(obs_ptr[ui]), int(obs_ptr[ui + 1])
            cidxs_o = obs_cidx[a:b]
            fids_o = obs_fid[a:b]
            Pw_r = up_xyz_raw[ui]
            qs = np.einsum("mij,j->mi", cam_R_cw[cidxs_o], Pw_r) + cam_t_cw_raw[cidxs_o]
            pos = qs[:, 2] > Z_MIN_POS
            _, uidx = np.unique(fids_o[pos], return_index=True)
            cu = cidxs_o[pos][uidx]
            s_test = float(lm_scale[0])
            cm = fixed_pose_landmark_covariance(K, cam_R_cw[cu], cam_t_cw_raw[cu] * s_test, Pw_r * s_test)["cov"]
            cs = up_cov_raw[ui] * (s_test * s_test)
            rel = float(np.linalg.norm(cm - cs) / max(np.linalg.norm(cm), 1e-15))
            max_scale_id_err = max(max_scale_id_err, rel)
    assert max_scale_id_err < 1e-10, f"Seq {seq}: scale identity failed {max_scale_id_err}"

    # Verify COLMAP stored error_px vs recomputed mean reprojection error
    ok_err = np.isfinite(up_reproj_mean) & np.isfinite(up_col_err_ref)
    col_diff = np.abs(up_reproj_mean[ok_err] - up_col_err_ref[ok_err])
    col_diff_med = float(np.median(col_diff)) if len(col_diff) else float("nan")
    col_diff_p90 = float(np.percentile(col_diff, 90)) if len(col_diff) else float("nan")

    # Map unique-PID stats to flattened lm array (applying s_eff where metric!)
    s2 = lm_scale * lm_scale
    lm_n_uniq_cams = up_n_uniq_cams[lm_up]
    lm_n_neg_depth = up_n_neg_depth[lm_up]
    lm_n_jump_obs = up_n_jump_obs[lm_up]
    lm_reproj_mean = up_reproj_mean[lm_up]
    lm_reproj_med = up_reproj_med[lm_up]
    lm_reproj_p90 = up_reproj_p90[lm_up]
    lm_reproj_max = up_reproj_max[lm_up]
    lm_obs_span_f = up_obs_span_f[lm_up]
    lm_tri_max_deg = up_tri_max_deg[lm_up]
    lm_tri_med_deg = up_tri_med_deg[lm_up]
    lm_tri_p25_deg = up_tri_p25_deg[lm_up]
    lm_tri_p75_deg = up_tri_p75_deg[lm_up]
    lm_ray_div_deg = up_ray_div_deg[lm_up]
    lm_base_max_m = up_base_max_raw[lm_up] * lm_scale
    lm_base_med_m = up_base_med_raw[lm_up] * lm_scale
    lm_depth_med_m = up_depth_med_raw[lm_up] * lm_scale
    lm_depth_min_m = up_depth_min_raw[lm_up] * lm_scale
    lm_depth_max_m = up_depth_max_raw[lm_up] * lm_scale
    lm_base_to_depth = lm_base_max_m / np.maximum(lm_depth_med_m, 1e-9)
    lm_epipole_deg = up_epipole_deg[lm_up]
    lm_anc_dist_m = np.linalg.norm(lm_xyz_anc, axis=1)
    lm_anc_z_m = lm_xyz_anc[:, 2]
    lm_rank = up_rank[lm_up]

    # Transform covariance into anchor camera frame: Sigma_anc = s_eff^2 * R_anc @ Sigma_raw @ R_anc^T
    anc_cidx = fid_lut[lm_anc]
    R_anc_all = cam_R_cw[anc_cidx]
    cov_w_raw = up_cov_raw[lm_up]
    cov_obs_raw = up_cov_obs_raw[lm_up]

    lm_cov_anchor = np.full((n_lm, 3, 3), np.nan, dtype=np.float64)
    lm_sigma_max = np.full(n_lm, np.inf, dtype=np.float64)
    lm_sigma_min = np.full(n_lm, np.nan, dtype=np.float64)
    lm_sigma_obs_max = np.full(n_lm, np.nan, dtype=np.float64)
    lm_sqrt_trace = np.full(n_lm, np.inf, dtype=np.float64)
    lm_info_cond = np.full(n_lm, np.inf, dtype=np.float64)
    lm_anisotropy = np.full(n_lm, np.nan, dtype=np.float64)
    lm_sigma_depth_obs = np.full(n_lm, np.nan, dtype=np.float64)
    lm_sigma_depth_anc = np.full(n_lm, np.nan, dtype=np.float64)
    lm_sigma_lateral = np.full(n_lm, np.nan, dtype=np.float64)

    r3 = lm_rank == 3
    if np.any(r3):
        Ra = R_anc_all[r3]
        Cw = cov_w_raw[r3] * s2[r3, None, None]
        Ca = np.einsum("nij,njk,nlk->nil", Ra, Cw, Ra)
        Ca = 0.5 * (Ca + np.transpose(Ca, (0, 2, 1)))
        lm_cov_anchor[r3] = Ca
        evs_c = np.maximum(np.linalg.eigvalsh(Ca), 0.0)
        lm_sigma_min[r3] = np.sqrt(evs_c[:, 0])
        lm_sigma_max[r3] = np.sqrt(evs_c[:, 2])
        lm_sigma_obs_max[r3] = np.sqrt(evs_c[:, 2])
        tr_c = np.sum(evs_c, axis=1)
        lm_sqrt_trace[r3] = np.sqrt(tr_c)
        lm_info_cond[r3] = evs_c[:, 2] / np.maximum(evs_c[:, 0], 1e-18)
        lm_anisotropy[r3] = np.sqrt(evs_c[:, 2] / np.maximum(evs_c[:, 0], 1e-18))

        # Depth along median observing camera ray (rotated into anchor frame)
        ray_med_w = up_med_obs_ray_w[lm_up[r3]]
        ray_med_a = np.einsum("nij,nj->ni", Ra, ray_med_w)
        ray_med_a /= np.maximum(np.linalg.norm(ray_med_a, axis=1, keepdims=True), 1e-12)
        vd_obs = np.maximum(np.einsum("ni,nij,nj->n", ray_med_a, Ca, ray_med_a), 0.0)
        lm_sigma_depth_obs[r3] = np.sqrt(vd_obs)
        lm_sigma_lateral[r3] = np.sqrt(np.maximum(0.5 * (tr_c - vd_obs), 0.0))

        # Depth along anchor ray (separate diagnostic)
        ray_anc = lm_xyz_anc[r3] / np.maximum(np.linalg.norm(lm_xyz_anc[r3], axis=1, keepdims=True), 1e-12)
        vd_anc = np.maximum(np.einsum("ni,nij,nj->n", ray_anc, Ca, ray_anc), 0.0)
        lm_sigma_depth_anc[r3] = np.sqrt(vd_anc)

    rdef = (lm_rank > 0) & (lm_rank < 3)
    if np.any(rdef):
        Ra = R_anc_all[rdef]
        Co = cov_obs_raw[rdef] * s2[rdef, None, None]
        Cao = np.einsum("nij,njk,nlk->nil", Ra, Co, Ra)
        ev_o = np.maximum(np.linalg.eigvalsh(Cao), 0.0)
        lm_sigma_obs_max[rdef] = np.sqrt(ev_o[:, -1])

    # A3: Link to EXP-107 active correspondences for sigma_plane & Table 2
    seg_anc_pid_to_idx = {
        (int(lm_seg[i]), int(lm_anc[i]), int(lm_pid[i])): i
        for i in range(n_lm)
    }
    lm_grp_map = np.full(n_lm, -1, dtype=np.int8)
    table2_rows: list[dict[str, Any]] = []
    for cond in ("E2_PGO_WIN", "E3_PGO_SEG"):
        z107 = np.load(EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz")
        zpln = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
        # Build quick lookup for plane_th by (seg, anc, lidx)?
        # In E2, thickness isn't in diag_seq; compute directly from C_p/N_p? Better: keep table2 clean via E2 it0/it5!
        for it in (0, 5):
            pfx = f"it{it}"
            seg_a = z107[f"{pfx}_seg"]
            anc_a = z107[f"{pfx}_anc"]
            pid_a = z107[f"{pfx}_pid"]
            pc_a = z107[f"{pfx}_P_c"]
            cp_a = z107[f"{pfx}_C_p"]
            np_a = z107[f"{pfx}_N_p"]
            gid_a = z107[f"{pfx}_G_id"]
            Xb = z107[f"{pfx}_X_before"]
            idxs = np.array([seg_anc_pid_to_idx[(int(s), int(a), int(p))] for s, a, p in zip(seg_a, anc_a, pid_a)], dtype=np.int64)
            if cond == "E2_PGO_WIN" and it in (0, 5):
                lm_grp_map[idxs] = gid_a.astype(np.int8)

            # Exact residual-derivative vector u_c = R_X @ N_p
            u_c_cur = np_a @ Xb[:3, :3].T
            u_c_gt = np_a @ X_gt[:3, :3].T
            Ca_m = lm_cov_anchor[idxs]
            ok_c = r3[idxs] & np.all(np.isfinite(Ca_m), axis=(1, 2))
            sp_cur = np.full(len(idxs), np.nan, dtype=np.float64)
            sp_gt = np.full(len(idxs), np.nan, dtype=np.float64)
            if np.any(ok_c):
                sp_cur[ok_c] = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u_c_cur[ok_c], Ca_m[ok_c], u_c_cur[ok_c]), 0.0))
                sp_gt[ok_c] = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u_c_gt[ok_c], Ca_m[ok_c], u_c_gt[ok_c]), 0.0))
            r_gt = np.abs(np.einsum("ij,ij->i", (pc_a - X_gt[:3, 3]) @ X_gt[:3, :3] - cp_a, np_a))
            n_sfm = z["lm_sfm_n"][idxs]
            has_n_m = lm_has_n[idxs]
            n_sfm_l = n_sfm @ X_gt[:3, :3]
            n_ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n_sfm_l, np_a)), 0.0, 1.0)))

            for g_id, g_name in ((0, "Ground"), (1, "Wall_X"), (2, "Wall_Y"), (-1, "ALL")):
                m = (gid_a == g_id) if g_id >= 0 else np.ones(len(gid_a), dtype=bool)
                if not np.any(m):
                    continue
                sp_v = sp_cur[m]
                sp_f = sp_v[np.isfinite(sp_v)]
                sg_v = sp_gt[m]
                sg_f = sg_v[np.isfinite(sg_v)]
                rg = r_gt[m]
                mn_a = n_ang[m & has_n_m]
                table2_rows.append({
                    "seq": seq, "cond": cond, "stage": f"{'Fine' if it >= 3 else 'Coarse'}_it{it}",
                    "group": g_name, "n_res": int(np.sum(m)), "n_rank3": int(np.sum(ok_c & m)),
                    "sigma_plane_med_cm": round(float(np.median(sp_f)) * 100.0, 4) if len(sp_f) else float("nan"),
                    "sigma_plane_p90_cm": round(float(np.percentile(sp_f, 90)) * 100.0, 4) if len(sp_f) else float("nan"),
                    "sigma_plane_oracle_med_cm": round(float(np.median(sg_f)) * 100.0, 4) if len(sg_f) else float("nan"),
                    "gt_res_med_cm": round(float(np.median(rg)) * 100.0, 4),
                    "gt_res_p90_cm": round(float(np.percentile(rg, 90)) * 100.0, 4),
                    "normal_err_med_deg": round(float(np.median(mn_a)), 3) if len(mn_a) else float("nan"),
                    "outlier_gt25cm_pct": round(100.0 * float(np.mean(rg > 0.25)), 3),
                })

    # A4: Empirical Landmark Stability on deterministic stratified sample (seed=42, max 1000/seq)
    valid_stab = r3 & (lm_n_uniq_cams >= 4) & np.isfinite(lm_depth_med_m) & np.isfinite(lm_tri_max_deg)
    strat_idx = _stratified_sample_indices(
        lm_has_n, lm_depth_med_m, lm_tri_max_deg, lm_grp_map, valid_stab,
        max_samples=max_stab_samples, seed=seed,
    )
    rng_s = np.random.default_rng(seed + int(seq))
    loo_disp, loo_ddepth, loo_ho_err = [], [], []
    loo_fail = 0; loo_tot = 0
    split_disp, split_ddepth = [], []
    split_fail = 0; split_tot = 0
    noise_disp, noise_ddepth, pred_tr_cov, pred_sdepth = [], [], [], []
    noise_fail = 0; noise_tot = 0

    for gi in strat_idx:
        ui = int(lm_up[gi])
        s_eff = float(lm_scale[gi])
        a, b = int(obs_ptr[ui]), int(obs_ptr[ui + 1])
        cidxs_o = obs_cidx[a:b]
        fids_o = obs_fid[a:b]
        uvs_o = obs_uv[a:b]
        Pw_raw = up_xyz_raw[ui]
        qs = np.einsum("mij,j->mi", cam_R_cw[cidxs_o], Pw_raw) + cam_t_cw_raw[cidxs_o]
        pos = qs[:, 2] > Z_MIN_POS
        if int(np.sum(pos)) < 4:
            continue
        fids_p = fids_o[pos]; cidxs_p = cidxs_o[pos]; uvs_p = uvs_o[pos]; qp_p = qs[pos]
        # Unique frames (lowest reproj)
        inv_z = 1.0 / qp_p[:, 2]
        errs = np.hypot(fx * qp_p[:, 0] * inv_z + cx - uvs_p[:, 0], fy * qp_p[:, 1] * inv_z + cy - uvs_p[:, 1])
        best_idx: dict[int, tuple[float, int]] = {}
        for k_i in range(len(fids_p)):
            ff = int(fids_p[k_i])
            if ff not in best_idx or errs[k_i] < best_idx[ff][0]:
                best_idx[ff] = (float(errs[k_i]), k_i)
        keep_k = np.array([v[1] for v in best_idx.values()], dtype=np.int64)
        keep_k = keep_k[np.argsort(fids_p[keep_k])]
        cu = cidxs_p[keep_k]
        uvu = uvs_p[keep_k]
        nu = len(cu)
        if nu < 4:
            continue
        Rs = cam_R_cw[cu]
        ts = cam_t_cw_raw[cu] * s_eff
        Pw_m = Pw_raw * s_eff
        d_orig = float(lm_depth_med_m[gi])
        ray_w = up_med_obs_ray_w[ui]

        # 1) Leave-One-Out (up to 4 evenly spaced held-out views)
        ho_sel = np.unique(np.linspace(0, nu - 1, min(4, nu), dtype=int))
        for hk in ho_sel:
            tr_m = np.ones(nu, dtype=bool)
            tr_m[hk] = False
            res = triangulate_multiview_fast(K, Rs[tr_m], ts[tr_m], uvu[tr_m], min_views=3, min_parallax_deg=0.05)
            loo_tot += 1
            if not res["ok"]:
                loo_fail += 1
                continue
            dp = res["X_w"] - Pw_m
            loo_disp.append(float(np.linalg.norm(dp)))
            loo_ddepth.append(abs(float(np.dot(dp, ray_w))))
            q_ho = Rs[hk] @ res["X_w"] + ts[hk]
            if q_ho[2] > Z_MIN_POS:
                uh = fx * q_ho[0] / q_ho[2] + cx
                vh = fy * q_ho[1] / q_ho[2] + cy
                loo_ho_err.append(float(math.hypot(uh - uvu[hk, 0], vh - uvu[hk, 1])))

        # 2) Track split (even vs odd frames)
        if nu >= 4:
            r_ev = triangulate_multiview_fast(K, Rs[0::2], ts[0::2], uvu[0::2], min_views=2, min_parallax_deg=0.05)
            r_od = triangulate_multiview_fast(K, Rs[1::2], ts[1::2], uvu[1::2], min_views=2, min_parallax_deg=0.05)
            split_tot += 1
            if r_ev["ok"] and r_od["ok"]:
                dp = r_ev["X_w"] - r_od["X_w"]
                split_disp.append(float(np.linalg.norm(dp)))
                split_ddepth.append(abs(float(np.dot(dp, ray_w))))
            else:
                split_fail += 1

        # 3) 2D Gaussian noise perturbation (sigma_px=1.0, 10 trials)
        t_disps, t_ddep = [], []
        # Re-triangulate noiseless reference for clean perturbation delta
        r_ref = triangulate_multiview_fast(K, Rs, ts, uvu, min_views=3, min_parallax_deg=0.05)
        if r_ref["ok"]:
            for _ in range(10):
                noise_tot += 1
                uv_n = uvu + rng_s.normal(0.0, SIGMA_PX, size=uvu.shape)
                r_n = triangulate_multiview_fast(K, Rs, ts, uv_n, min_views=3, min_parallax_deg=0.05)
                if not r_n["ok"]:
                    noise_fail += 1
                    continue
                dp = r_n["X_w"] - r_ref["X_w"]
                t_disps.append(float(np.linalg.norm(dp)))
                t_ddep.append(abs(float(np.dot(dp, ray_w))))
            if len(t_disps) >= 5:
                noise_disp.append(float(np.sqrt(np.mean(np.square(t_disps)))))
                noise_ddepth.append(float(np.sqrt(np.mean(np.square(t_ddep)))))
                pred_tr_cov.append(float(lm_sqrt_trace[gi]))
                pred_sdepth.append(float(lm_sigma_depth_obs[gi]))

    def _med_p90(arr: list[float], scale: float = 100.0) -> tuple[float, float]:
        if not arr:
            return float("nan"), float("nan")
        a = np.asarray(arr, dtype=float) * scale
        return round(float(np.median(a)), 4), round(float(np.percentile(a, 90)), 4)

    ld_m, ld_p = _med_p90(loo_disp)
    ldd_m, ldd_p = _med_p90(loo_ddepth)
    lho_m, lho_p = _med_p90(loo_ho_err, scale=1.0)
    sp_m, sp_p = _med_p90(split_disp)
    nd_m, nd_p = _med_p90(noise_disp)
    ndd_m, ndd_p = _med_p90(noise_ddepth)
    corr_pos = float(spearmanr(pred_tr_cov, noise_disp).statistic) if len(noise_disp) >= 5 else float("nan")
    corr_dep = float(spearmanr(pred_sdepth, noise_ddepth).statistic) if len(noise_ddepth) >= 5 else float("nan")

    stab_row = {
        "seq": seq,
        "n_strat_samples": int(len(strat_idx)),
        "loo_disp_med_cm": ld_m, "loo_disp_p90_cm": ld_p,
        "loo_ddepth_med_cm": ldd_m, "loo_ddepth_p90_cm": ldd_p,
        "loo_ho_reproj_med_px": lho_m, "loo_ho_reproj_p90_px": lho_p,
        "loo_fail_pct": round(100.0 * loo_fail / max(loo_tot, 1), 3),
        "split_disp_med_cm": sp_m, "split_disp_p90_cm": sp_p,
        "split_fail_pct": round(100.0 * split_fail / max(split_tot, 1), 3),
        "noise_rms_disp_med_cm": nd_m, "noise_rms_disp_p90_cm": nd_p,
        "noise_rms_ddepth_med_cm": ndd_m, "noise_rms_ddepth_p90_cm": ndd_p,
        "noise_fail_pct": round(100.0 * noise_fail / max(noise_tot, 1), 3),
        "spearman_pred_vs_emp_pos": round(corr_pos, 4),
        "spearman_pred_vs_emp_depth": round(corr_dep, 4),
    }

    # Save per-landmark uncertainty cache for Agent B
    np.savez_compressed(
        CACHE_DIR / f"unc_seq_{seq}.npz",
        lm_n_uniq_cams=lm_n_uniq_cams,
        lm_n_neg_depth=lm_n_neg_depth,
        lm_n_jump_obs=lm_n_jump_obs,
        lm_reproj_mean=lm_reproj_mean,
        lm_reproj_med=lm_reproj_med,
        lm_reproj_p90=lm_reproj_p90,
        lm_reproj_max=lm_reproj_max,
        lm_obs_span_f=lm_obs_span_f,
        lm_tri_max_deg=lm_tri_max_deg,
        lm_tri_med_deg=lm_tri_med_deg,
        lm_tri_p25_deg=lm_tri_p25_deg,
        lm_tri_p75_deg=lm_tri_p75_deg,
        lm_ray_div_deg=lm_ray_div_deg,
        lm_base_max_m=lm_base_max_m,
        lm_base_med_m=lm_base_med_m,
        lm_base_to_depth=lm_base_to_depth,
        lm_depth_med_m=lm_depth_med_m,
        lm_depth_min_m=lm_depth_min_m,
        lm_depth_max_m=lm_depth_max_m,
        lm_epipole_deg=lm_epipole_deg,
        lm_anc_dist_m=lm_anc_dist_m,
        lm_anc_z_m=lm_anc_z_m,
        lm_rank=lm_rank,
        lm_cov_anchor=lm_cov_anchor,
        lm_sigma_max=lm_sigma_max,
        lm_sigma_min=lm_sigma_min,
        lm_sigma_obs_max=lm_sigma_obs_max,
        lm_sqrt_trace=lm_sqrt_trace,
        lm_info_cond=lm_info_cond,
        lm_anisotropy=lm_anisotropy,
        lm_sigma_depth_obs=lm_sigma_depth_obs,
        lm_sigma_depth_anc=lm_sigma_depth_anc,
        lm_sigma_lateral=lm_sigma_lateral,
        strat_idx=strat_idx,
        cam_jump_mask=jump_mask,
    )

    # Table 1 row (unique active PIDs)
    f_r3 = up_rank == 3
    f_s2 = float(s_ref)
    sdep_u = np.full(n_up, np.nan, dtype=np.float64)
    smax_u = np.full(n_up, np.nan, dtype=np.float64)
    if np.any(f_r3):
        Cw_u = up_cov_raw[f_r3] * (f_s2 * f_s2)
        ev_u = np.maximum(np.linalg.eigvalsh(Cw_u), 0.0)
        smax_u[f_r3] = np.sqrt(ev_u[:, 2])
        rw = up_med_obs_ray_w[f_r3]
        sdep_u[f_r3] = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", rw, Cw_u, rw), 0.0))

    q_row = {
        "seq": seq,
        "total_uniq_pid": int(n_up),
        "total_win_lm": int(n_lm),
        "n_rank_def_pid": int(np.sum(up_rank < 3)),
        "n_neg_depth_obs": int(np.sum(up_n_neg_depth)),
        "n_lm_behind_anc": int(np.sum(lm_anc_z_m <= 0.0)),
        "n_jump_cams_flagged": int(jump_info["n_flagged"]),
        "n_jump_cams_gt_tp": int(jump_eval.get("tp", 0)),
        "n_jump_cams_gt_fp": int(jump_eval.get("fp", 0)),
        "n_jump_cams_gt_fn": int(jump_eval.get("fn", 0)),
        "track_med": round(float(np.median(up_n_uniq_cams)), 2),
        "depth_med_m": round(float(np.nanmedian(up_depth_med_raw * f_s2)), 3),
        "depth_p90_m": round(float(np.nanpercentile(up_depth_med_raw * f_s2, 90)), 3),
        "reproj_med_px": round(float(np.nanmedian(up_reproj_mean)), 4),
        "reproj_p90_px": round(float(np.nanpercentile(up_reproj_mean, 90)), 4),
        "colmap_vs_recomp_err_med_px": round(col_diff_med, 5),
        "tri_max_med_deg": round(float(np.nanmedian(up_tri_max_deg)), 3),
        "tri_max_p10_deg": round(float(np.nanpercentile(up_tri_max_deg, 10)), 3),
        "sigma_depth_med_cm": round(float(np.nanmedian(sdep_u)) * 100.0, 3),
        "sigma_depth_p90_cm": round(float(np.nanpercentile(sdep_u, 90)) * 100.0, 3),
        "sigma_max_med_cm": round(float(np.nanmedian(smax_u)) * 100.0, 3),
        "sigma_max_p90_cm": round(float(np.nanpercentile(smax_u, 90)) * 100.0, 3),
    }

    print(
        f"[AgentA Seq {seq}] pid={n_up:,} rank<3={q_row['n_rank_def_pid']} jump={jump_info['n_flagged']}(TP={q_row['n_jump_cams_gt_tp']}) "
        f"tri={q_row['tri_max_med_deg']:.2f}deg s_dep={q_row['sigma_depth_med_cm']:.2f}cm "
        f"r_pred_emp={corr_dep:.3f} scale_err={max_scale_id_err:.2e} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {
        "seq": seq,
        "quality_row": q_row,
        "table2_rows": table2_rows,
        "stab_row": stab_row,
        "jump_info": jump_info,
        "jump_eval": jump_eval,
        "max_scale_id_err": max_scale_id_err,
        "col_diff_med_px": col_diff_med,
        "col_diff_p90_px": col_diff_p90,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-stab-samples", type=int, default=1000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.workers <= 1 or len(args.seqs) <= 1:
        res = [analyze_seq(s, max_stab_samples=args.max_stab_samples) for s in args.seqs]
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(analyze_seq, s, max_stab_samples=args.max_stab_samples) for s in args.seqs]
            res = [f.result() for f in futs]

    res.sort(key=lambda r: r["seq"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "sfm_quality_per_seq.csv", [r["quality_row"] for r in res])
    t2 = [row for r in res for row in r["table2_rows"]]
    write_csv(OUT_DIR / "landmark_uncertainty_summary.csv", t2)
    write_csv(OUT_DIR / "empirical_stability.csv", [r["stab_row"] for r in res])

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sigma_px": SIGMA_PX,
        "conditional_covariance_note": (
            "Fixed-pose conditional covariance ONLY (camera poses, intrinsics, and segment scale fixed). "
            "Excludes pose uncertainty, intrinsic uncertainty, scale uncertainty, correlated observations, "
            "feature bias, and incorrect data association."
        ),
        "max_scale_identity_rel_err": max(r["max_scale_id_err"] for r in res),
        "per_seq_jump_info": {r["seq"]: {"pred": r["jump_info"], "gt_eval": r["jump_eval"]} for r in res},
        "quality_rows": [r["quality_row"] for r in res],
        "stability_rows": [r["stab_row"] for r in res],
    }
    (CACHE_DIR / "agent_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[AgentA DONE] {len(res)} seqs in {summary['elapsed_s']}s | max_scale_err={summary['max_scale_identity_rel_err']:.2e}", flush=True)


if __name__ == "__main__":
    main()
