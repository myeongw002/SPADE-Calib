#!/usr/bin/env python3
"""EXP-2: HE Motion-Pair Information & Crossing-Pair Observability Audit (KITTI 00-10).

Strictly read-only on existing solver code and baseline outputs.
Follows exact baseline GLIM clocks (00 -> batch64, 01-10 -> batch64_times).

Does NOT use GT (`d.xgt`) in any classification, partitioning, scaling, or
residual recovery optimization. `d.xgt` is ONLY used in the explicitly flagged
evaluation-only diagnostic comparing scale-free rotation-only `R_X` error
between `he_used` and `he_used + crossing_excluded`.

HE residual convention (matching `run_scale_weighting_final.py`):
  r_R,i = log((R_Bi R_X)^T (R_X R_Ai))
  r_t,i = (R_Bi - I) t_X + s_k t_Bi - R_X t_Ai
  J_ti  = R_Bi - I
Perturbation convention:
  R = exp([xi_R]_x) @ R0,  t = t0 + xi_t,  X = T_camera_lidar

Outputs -> results/complementary_scene_selection_20261221/he_observability/
  - he_pair_info_summary.csv
  - he_pair_info_details.json
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_improvements_64ch import exact_within_dp_partition
from run_balm2_p2plane_calib import G64_PATTERN, KITTI
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import estimate_pair_scales

CONFIG_PATH = ROOT / "results/complementary_scene_selection_20261221/configs/experiment_config.json"
DEFAULT_OUT = ROOT / "results/complementary_scene_selection_20261221/he_observability"
G64_SEQ00 = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt"


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def symmetric_eig_stats(H: np.ndarray) -> dict:
    H = 0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(H)
    evals_clamped = np.maximum(evals, 0.0)
    lam_min = float(evals_clamped[0])
    lam_max = float(evals_clamped[-1])
    tr = float(np.sum(evals_clamped))
    cond = float(lam_max / lam_min) if lam_min > 1e-15 else None
    if tr > 1e-15:
        probs = evals_clamped / tr
        nz = probs > 1e-15
        eff_rank_entropy = float(np.exp(-np.sum(probs[nz] * np.log(probs[nz]))))
    else:
        eff_rank_entropy = 0.0
    eff_rank_1e6 = int(np.sum(evals_clamped > 1e-6 * lam_max)) if lam_max > 1e-15 else 0
    eff_rank_1e3 = int(np.sum(evals_clamped > 1e-3 * lam_max)) if lam_max > 1e-15 else 0
    return {
        "eigenvalues": [float(v) for v in evals],
        "lambda_min": lam_min,
        "lambda_mid": float(evals_clamped[1]),
        "lambda_max": lam_max,
        "trace": tr,
        "weakest_eigvec": [float(v) for v in evecs[:, 0]],
        "cond": cond,
        "eff_rank_entropy": eff_rank_entropy,
        "eff_rank_thresh_1e6": eff_rank_1e6,
        "eff_rank_thresh_1e3": eff_rank_1e3,
    }


def dist_stats(arr: np.ndarray) -> dict:
    if len(arr) == 0:
        return {"n": 0, "min": None, "mean": None, "median": None, "p90": None, "max": None}
    return {
        "n": int(len(arr)),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def compute_pair_set_metrics(
    p_all,
    mask: np.ndarray,
    n_all_valid: int,
    X_ref: np.ndarray,
    scales_multi: np.ndarray,
    groups_all: np.ndarray,
    hs,
    *,
    scale_mode: str,
) -> dict:
    """Compute geometric & Fisher information metrics for a motion-pair subset.

    scale_mode:
      - 'within_seg': every pair has a unique valid segment scale in scales_multi.
        Reports exact H_t|R AND exact H_t|R,s (marginalizing xi_R and segment log-scales s_k).
      - 'crossing_only': scale is undefined across segment boundaries.
        NEVER assigns an arbitrary single segment scale to crossing pairs!
        Reports exact scale-free H_t|R AND H_t|R,s_perpair_dir (projecting out each
        crossing pair's own scale direction span(t_Bi), which is scale-value-independent).
      - 'mixed_all_valid': contains both within-segment and crossing pairs.
        Reports exact scale-free H_t|R AND H_t|R,s_seg_plus_free_cross (segment log-scales
        for within-segment pairs + per-pair free direction span(t_Bi) for crossing pairs).
      - 'gate_excluded': pairs failing scale/cosine/baseline gate.
        Reports exact scale-free H_t|R only (scale unreliable/undefined for gate-excluded pairs).
    """
    idx = np.flatnonzero(mask)
    n = int(len(idx))
    base = {
        "n_pairs": n,
        "frac_of_all_valid": float(n / max(n_all_valid, 1)),
        "frac_of_total_pairs": float(n / max(p_all.count, 1)),
        "scale_mode": scale_mode,
    }
    if n == 0:
        return base

    Rb = p_all.Rb[idx]
    Ra = p_all.Ra[idx]
    tb = p_all.tb[idx]
    ta = p_all.ta[idx]
    g = groups_all[idx]

    rv_b = Rotation.from_matrix(Rb).as_rotvec()
    ang_b_deg = np.degrees(np.linalg.norm(rv_b, axis=1))
    ang_a_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(Ra).as_rotvec(), axis=1))

    # Rotation axis spread (LiDAR/Camera; report Camera Rb axes with angle > 0.1 deg)
    rv_norm = np.linalg.norm(rv_b, axis=1)
    nz_01 = ang_b_deg > 0.1
    if np.any(nz_01):
        axes = rv_b[nz_01] / rv_norm[nz_01, None]
        S_ax = (axes.T @ axes) / float(axes.shape[0])
        ax_evals = np.sort(np.maximum(np.linalg.eigvalsh(S_ax), 0.0))[::-1]
        axis_spread = {
            "n_pairs_gt_0p1deg": int(np.sum(nz_01)),
            "eigenvalues_desc": [float(v) for v in ax_evals],
            "trace": float(np.sum(ax_evals)),
            "ratio_2nd_to_1st": float(ax_evals[1] / ax_evals[0]) if ax_evals[0] > 1e-15 else 0.0,
            "ratio_3rd_to_1st": float(ax_evals[2] / ax_evals[0]) if ax_evals[0] > 1e-15 else 0.0,
        }
    else:
        axis_spread = {
            "n_pairs_gt_0p1deg": 0,
            "eigenvalues_desc": [0.0, 0.0, 0.0],
            "trace": 0.0,
            "ratio_2nd_to_1st": 0.0,
            "ratio_3rd_to_1st": 0.0,
        }

    # Baselines
    norm_ta = np.linalg.norm(ta, axis=1)
    norm_tb = np.linalg.norm(tb, axis=1)

    # Raw translation Hessian: sum (R_Bi - I)^T (R_Bi - I)
    J_ti = Rb - np.eye(3)[None, :, :]  # (n, 3, 3)
    H_tt_raw = np.einsum("nji,njk->ik", J_ti, J_ti)

    # Whitened Jacobians at X_ref (NO arbitrary scale assigned to crossing pairs!)
    sigma_r = float(np.deg2rad(hs.sigma_relative_rotation_deg))
    sigma_t = float(hs.sigma_relative_translation_m)
    R_ref = X_ref[:3, :3]

    # J_t (6n x 3): zero in rotation rows, (Rb - I)/sigma_t in translation rows
    J_t = np.zeros((6 * n, 3), dtype=np.float64)
    for j in range(3):
        J_t[3 * n :, j] = (J_ti[:, :, j] / sigma_t).ravel()

    # J_R_rot (3n x 3) via central finite difference on rotation residual r_R = log((Rb R)^T (R Ra))
    # J_R_trans (3n x 3) analytic: d(-exp([xi_R]_x) R_ref ta)/d xi_R = [R_ref ta]_x  (EXACT & SCALE-FREE!)
    eps = 1e-6
    J_R_rot = np.empty((3 * n, 3), dtype=np.float64)
    for j in range(3):
        d_vec = np.zeros(3)
        d_vec[j] = eps
        Rp = Rotation.from_rotvec(d_vec).as_matrix() @ R_ref
        Rm = Rotation.from_rotvec(-d_vec).as_matrix() @ R_ref
        rr_p = Rotation.from_matrix(np.swapaxes(Rb @ Rp, 1, 2) @ (Rp @ Ra)).as_rotvec() / sigma_r
        rr_m = Rotation.from_matrix(np.swapaxes(Rb @ Rm, 1, 2) @ (Rm @ Ra)).as_rotvec() / sigma_r
        J_R_rot[:, j] = ((rr_p - rr_m) / (2.0 * eps)).ravel()

    Rta = ta @ R_ref.T  # (n, 3)
    J_R_trans = np.zeros((3 * n, 3), dtype=np.float64)
    for i in range(n):
        J_R_trans[3 * i : 3 * i + 3, :] = skew(Rta[i]) / sigma_t

    J_R = np.vstack([J_R_rot, J_R_trans])
    H_RR_full = J_R.T @ J_R
    H_RR_rot_only = J_R_rot.T @ J_R_rot

    # Exact scale-free H_t|R (marginalizing global rotation xi_R only)
    # Note: J_R_rot is independent of t and s; J_R_trans is independent of s!
    # Therefore H_t|R is 100% scale-free and exact for ALL 4 pair sets!
    H_tt_w = J_t.T @ J_t
    H_tR = J_t.T @ J_R
    H_t_given_R = H_tt_w - H_tR @ np.linalg.pinv(H_RR_full, rcond=1e-12) @ H_tR.T

    # Scale-marginalized H_t|R,s (ONLY without inventing arbitrary segment scales!)
    H_t_given_Rs_info = {"available": False, "label": "N/A (scale undefined across boundaries / gate-excluded)"}
    if scale_mode == "within_seg":
        active_segs = sorted(int(k) for k in np.unique(g) if k >= 0 and np.isfinite(scales_multi[k]))
        n_s = len(active_segs)
        J_n = np.zeros((6 * n, 3 + n_s), dtype=np.float64)
        J_n[:, :3] = J_R
        for col_i, seg_k in enumerate(active_segs):
            sel = g == seg_k
            col = np.zeros((n, 3), dtype=np.float64)
            col[sel] = (scales_multi[seg_k] * tb[sel]) / sigma_t
            J_n[3 * n :, 3 + col_i] = col.ravel()
        # Normalize columns for numerically stable SVD basis projection
        col_norms = np.linalg.norm(J_n, axis=0)
        keep_c = col_norms > 1e-12
        if np.any(keep_c):
            U, sv, _ = np.linalg.svd(J_n[:, keep_c] / col_norms[keep_c], full_matrices=False)
            Q = U[:, sv > 1e-10 * sv[0]]
            J_eff = J_t - Q @ (Q.T @ J_t)
        else:
            J_eff = J_t
        H_t_given_Rs = J_eff.T @ J_eff
        H_t_given_Rs_info = {
            "available": True,
            "label": "exact_H_t|R,s_seg (at fit_multi scales)",
            "n_nuisance_scales": n_s,
            **symmetric_eig_stats(H_t_given_Rs),
        }
    elif scale_mode == "crossing_only":
        # Project out EACH crossing pair's own scale direction span(t_Bi) (100% scale-value-independent!)
        tb_n = np.linalg.norm(tb, axis=1, keepdims=True)
        u_tb = np.divide(tb, tb_n, out=np.zeros_like(tb), where=tb_n > 1e-12)
        # First project translation rows orthogonal to u_tb per pair:
        # Since J_R_trans and J_t share the exact same rows, we do exact block projection
        # P_i = I - u_i u_i^T on every crossing pair's 3D translation residual!
        J_t_proj = (J_ti / sigma_t).copy()
        proj_t = np.einsum("ni,nij->nj", u_tb, J_t_proj)
        J_t_proj -= u_tb[:, :, None] * proj_t[:, None, :]
        J_R_trans_proj = np.empty_like(J_R_trans)
        for i in range(n):
            Pi = np.eye(3) - np.outer(u_tb[i], u_tb[i])
            J_R_trans_proj[3 * i : 3 * i + 3, :] = Pi @ J_R_trans[3 * i : 3 * i + 3, :]
        J_R_p = np.vstack([J_R_rot, J_R_trans_proj])
        J_t_p = np.vstack([np.zeros((3 * n, 3)), J_t_proj.reshape(3 * n, 3)])
        H_RR_p = J_R_p.T @ J_R_p
        H_tR_p = J_t_p.T @ J_R_p
        H_t_given_Rs_free = J_t_p.T @ J_t_p - H_tR_p @ np.linalg.pinv(H_RR_p, rcond=1e-12) @ H_tR_p.T
        H_t_given_Rs_info = {
            "available": True,
            "label": "H_t|R,s_perpair_dir (no arbitrary segment scale assigned; each crossing pair scale free)",
            "n_nuisance_scales": n,
            **symmetric_eig_stats(H_t_given_Rs_free),
        }
    elif scale_mode == "mixed_all_valid":
        # Within-segment pairs share their fit_multi segment scale s_k;
        # Crossing pairs get their own scale-value-independent free direction span(t_Bi)!
        # Apply P_i = I - u_i u_i^T directly to crossing pair translation rows,
        # then Schur-complement out [J_R, J_s_seg] from all pairs!
        is_cross = g == -1
        n_cross = int(np.sum(is_cross))
        J_t_blk = (J_ti / sigma_t).copy()
        J_Rt_blk = J_R_trans.reshape(n, 3, 3).copy()
        if n_cross > 0:
            tb_c = tb[is_cross]
            tbn = np.linalg.norm(tb_c, axis=1, keepdims=True)
            uc = np.divide(tb_c, tbn, out=np.zeros_like(tb_c), where=tbn > 1e-12)
            # Project J_t_blk and J_Rt_blk onto uc^\perp
            J_t_blk[is_cross] -= uc[:, :, None] * np.einsum("ni,nij->nj", uc, J_t_blk[is_cross])[:, None, :]
            J_Rt_blk[is_cross] -= uc[:, :, None] * np.einsum("ni,nij->nj", uc, J_Rt_blk[is_cross])[:, None, :]

        J_t_m = np.vstack([np.zeros((3 * n, 3)), J_t_blk.reshape(3 * n, 3)])
        J_R_m = np.vstack([J_R_rot, J_Rt_blk.reshape(3 * n, 3)])
        active_segs = sorted(int(k) for k in np.unique(g[~is_cross]) if k >= 0 and np.isfinite(scales_multi[k]))
        n_s = len(active_segs)
        J_n = np.zeros((6 * n, 3 + n_s), dtype=np.float64)
        J_n[:, :3] = J_R_m
        for col_i, seg_k in enumerate(active_segs):
            sel = g == seg_k
            col = np.zeros((n, 3), dtype=np.float64)
            col[sel] = (scales_multi[seg_k] * tb[sel]) / sigma_t
            J_n[3 * n :, 3 + col_i] = col.ravel()
        col_norms = np.linalg.norm(J_n, axis=0)
        keep_c = col_norms > 1e-12
        if np.any(keep_c):
            U, sv, _ = np.linalg.svd(J_n[:, keep_c] / col_norms[keep_c], full_matrices=False)
            Q = U[:, sv > 1e-10 * sv[0]]
            J_eff = J_t_m - Q @ (Q.T @ J_t_m)
        else:
            J_eff = J_t_m
        H_t_given_Rs_mix = J_eff.T @ J_eff
        H_t_given_Rs_info = {
            "available": True,
            "label": "H_t|R,s_seg_plus_free_cross (within-seg share s_k; crossing pairs each free scale)",
            "n_nuisance_seg_scales": n_s,
            "n_free_cross_scales": n_cross,
            **symmetric_eig_stats(H_t_given_Rs_mix),
        }

    return {
        **base,
        "rot_deg_Rb": {
            **dist_stats(ang_b_deg),
            "count_ge_1deg": int(np.sum(ang_b_deg >= 1.0)),
            "count_ge_5deg": int(np.sum(ang_b_deg >= 5.0)),
        },
        "rot_deg_Ra": {
            **dist_stats(ang_a_deg),
            "count_ge_1deg": int(np.sum(ang_a_deg >= 1.0)),
            "count_ge_5deg": int(np.sum(ang_a_deg >= 5.0)),
        },
        "rot_axis_spread_Rb": axis_spread,
        "baseline_lidar_m": dist_stats(norm_ta),
        "baseline_sfm_units": dist_stats(norm_tb),
        "H_tt_raw": symmetric_eig_stats(H_tt_raw),
        "H_RR_full": symmetric_eig_stats(H_RR_full),
        "H_RR_rot_only": symmetric_eig_stats(H_RR_rot_only),
        "H_t_given_R_scalefree": symmetric_eig_stats(H_t_given_R),
        "H_t_given_Rs": H_t_given_Rs_info,
    }


def solve_rotation_only_he(p_all, mask: np.ndarray, R_init: np.ndarray, hs) -> tuple[np.ndarray, dict]:
    """Scale-free rotation-only Hand-Eye: minimize sum rho(||log((Rb R)^T (R Ra))||^2 / sigma_r^2).
    100% GT-free optimization!
    """
    idx = np.flatnonzero(mask)
    if len(idx) < 3:
        return R_init.copy(), {"n_pairs": int(len(idx)), "success": False, "reason": "too_few_pairs"}
    Ra = p_all.Ra[idx]
    Rb = p_all.Rb[idx]
    sigma_r = float(np.deg2rad(hs.sigma_relative_rotation_deg))

    def fun(rv):
        R = Rotation.from_rotvec(rv).as_matrix() @ R_init
        rr = Rotation.from_matrix(np.swapaxes(Rb @ R, 1, 2) @ (R @ Ra)).as_rotvec() / sigma_r
        return rr.ravel()

    sol = least_squares(fun, np.zeros(3), method="trf", loss="soft_l1", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=200)
    R_est = Rotation.from_rotvec(sol.x).as_matrix() @ R_init
    rr_final_deg = np.degrees(np.linalg.norm(
        Rotation.from_matrix(np.swapaxes(Rb @ R_est, 1, 2) @ (R_est @ Ra)).as_rotvec(), axis=1
    ))
    return R_est, {
        "n_pairs": int(len(idx)),
        "success": bool(sol.success),
        "cost": float(sol.cost),
        "nfev": int(sol.nfev),
        "resid_deg_median": float(np.median(rr_final_deg)),
        "resid_deg_p90": float(np.percentile(rr_final_deg, 90)),
        "resid_deg_max": float(np.max(rr_final_deg)),
    }


def check_crossing_decomposition(d, p64, part_multi, ev, X_fit: np.ndarray, scales_multi: np.ndarray) -> dict:
    """Crossing-pair exact per-segment-scale decomposition feasibility check.

    For each crossing pair (i, j) in ev.valid & (groups == -1):
      Check intermediate boundary pose b in d.samples["64"] (i < b < j).
      Verify exact SE(3) composition:
        t_B(i->j) = t_B(i->b) + R_B(i->b) @ t_B(b->j)
      Compare two-scale residual norm:
        r_2s = (R_B(i->j) - I) t_X + s_k t_B(i->b) + R_B(i->b) s_{k+1} t_B(b->j) - R_X t_A(i->j)
      against single-scale assumptions (s_k, s_{k+1}, and 0.5*(s_k + s_{k+1})).
    Does NOT hack the HE solver and does NOT use GT.
    """
    groups = part_multi.groups(p64)
    cross_idx = np.flatnonzero(ev.valid & (groups == -1))
    n_cross = int(len(cross_idx))
    internal_bs = list(part_multi.boundaries[1:-1])

    L_R = d.samples["64"].lidar_R_world
    L_t = d.samples["64"].lidar_t_world_m
    C_R = d.samples["64"].camera_R_world_sfm
    C_t = d.samples["64"].camera_t_world_sfm
    R_X, t_X = X_fit[:3, :3], X_fit[:3, 3]

    if n_cross == 0 or not internal_bs:
        return {"n_crossing_valid": n_cross, "n_decomposable_single_boundary": 0, "n_multi_boundary": 0}

    n_single_b = 0
    n_endpoint_b = 0
    n_multi_b = 0
    kinematic_errs = []
    res_2s_norms, res_sL_norms, res_sR_norms, res_sM_norms = [], [], [], []
    scale_jumps_pct = []
    sub_tb_left, sub_tb_right = [], []
    pair_details = []
    n_2s_beats_sL = 0
    n_2s_beats_sR = 0
    n_2s_beats_sM = 0
    n_2s_beats_best_single = 0

    for pidx in cross_idx:
        i, j = int(p64.indices[pidx, 0]), int(p64.indices[pidx, 1])
        spanned = [b for b in internal_bs if i < b < j]
        # Verify segment ids of i and j
        k_left = int(np.searchsorted(part_multi.boundaries[1:], i, side="right"))
        k_right = int(np.searchsorted(part_multi.boundaries[1:], j, side="right"))
        if len(spanned) == 0:
            n_endpoint_b += 1
            continue
        if len(spanned) > 1:
            n_multi_b += 1
            continue
        b = int(spanned[0])
        if not (0 <= b < len(L_R)):
            continue
        s_L = float(scales_multi[k_left])
        s_R = float(scales_multi[k_right])
        if not (np.isfinite(s_L) and np.isfinite(s_R)):
            continue
        n_single_b += 1

        # Exact relative camera motions i->b and b->j
        R_B_ib = C_R[i].T @ C_R[b]
        t_B_ib = C_R[i].T @ (C_t[b] - C_t[i])
        t_B_bj = C_R[b].T @ (C_t[j] - C_t[b])
        t_B_ij = p64.tb[pidx]
        R_B_ij = p64.Rb[pidx]
        t_A_ij = p64.ta[pidx]

        # Kinematic split identity check (should be ~1e-15)
        kin_err = float(np.linalg.norm(t_B_ij - (t_B_ib + R_B_ib @ t_B_bj)))
        kinematic_errs.append(kin_err)

        c_ij = R_X @ t_A_ij - (R_B_ij - np.eye(3)) @ t_X
        t_B_2s = s_L * t_B_ib + R_B_ib @ (s_R * t_B_bj)
        t_B_sL = s_L * t_B_ij
        t_B_sR = s_R * t_B_ij
        t_B_sM = 0.5 * (s_L + s_R) * t_B_ij

        r_2s = float(np.linalg.norm(t_B_2s - c_ij))
        r_sL = float(np.linalg.norm(t_B_sL - c_ij))
        r_sR = float(np.linalg.norm(t_B_sR - c_ij))
        r_sM = float(np.linalg.norm(t_B_sM - c_ij))
        jump_pct = float(100.0 * abs(s_R - s_L) / max(s_L, 1e-12))

        res_2s_norms.append(r_2s)
        res_sL_norms.append(r_sL)
        res_sR_norms.append(r_sR)
        res_sM_norms.append(r_sM)
        scale_jumps_pct.append(jump_pct)
        sub_tb_left.append(float(np.linalg.norm(t_B_ib)))
        sub_tb_right.append(float(np.linalg.norm(t_B_bj)))

        if r_2s < r_sL:
            n_2s_beats_sL += 1
        if r_2s < r_sR:
            n_2s_beats_sR += 1
        if r_2s < r_sM:
            n_2s_beats_sM += 1
        if r_2s < min(r_sL, r_sR, r_sM):
            n_2s_beats_best_single += 1

        if len(pair_details) < 15:
            pair_details.append({
                "i_matched": i, "b_matched": b, "j_matched": j,
                "i_orig_fid": int(d.ids[i]), "b_orig_fid": int(d.ids[b]), "j_orig_fid": int(d.ids[j]),
                "seg_left": k_left, "seg_right": k_right,
                "s_left": s_L, "s_right": s_R, "scale_jump_pct": jump_pct,
                "tb_ib_sfm": float(np.linalg.norm(t_B_ib)),
                "tb_bj_sfm": float(np.linalg.norm(t_B_bj)),
                "kinematic_split_err": kin_err,
                "r_2s_m": r_2s, "r_sL_m": r_sL, "r_sR_m": r_sR, "r_sM_m": r_sM,
            })

    return {
        "n_crossing_valid": n_cross,
        "n_decomposable_single_boundary": n_single_b,
        "n_endpoint_on_boundary": n_endpoint_b,
        "n_multi_boundary": n_multi_b,
        "all_intermediate_poses_present": bool(n_single_b + n_endpoint_b + n_multi_b == n_cross),
        "kinematic_split_err_max": float(np.max(kinematic_errs)) if kinematic_errs else None,
        "scale_jump_pct": dist_stats(np.asarray(scale_jumps_pct)),
        "sub_tb_left_sfm": dist_stats(np.asarray(sub_tb_left)),
        "sub_tb_right_sfm": dist_stats(np.asarray(sub_tb_right)),
        "res_2scale_m": dist_stats(np.asarray(res_2s_norms)),
        "res_single_left_m": dist_stats(np.asarray(res_sL_norms)),
        "res_single_right_m": dist_stats(np.asarray(res_sR_norms)),
        "res_single_mean_m": dist_stats(np.asarray(res_sM_norms)),
        "frac_2s_beats_sL": float(n_2s_beats_sL / max(n_single_b, 1)),
        "frac_2s_beats_sR": float(n_2s_beats_sR / max(n_single_b, 1)),
        "frac_2s_beats_sM": float(n_2s_beats_sM / max(n_single_b, 1)),
        "frac_2s_beats_best_single": float(n_2s_beats_best_single / max(n_single_b, 1)),
        "sample_pairs": pair_details,
    }


def safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or abs(den) <= 1e-15:
        return None
    return float(num / den)


def audit_sequence(seq: str, cfg: dict) -> tuple[list[dict], dict]:
    t0 = time.time()
    g64_pat = G64_SEQ00 if seq == "00" else G64_PATTERN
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
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)

    part_multi, _ = exact_within_dp_partition(
        p64, n_frames, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    groups = part_multi.groups(p64)
    mask_used = ev.valid & (groups >= 0)
    mask_cross = ev.valid & (groups == -1)
    mask_all_valid = ev.valid.copy()
    mask_gate_excl = ~ev.valid

    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_used, mask_used, mask_used, X0_t0, ev, d.ss, d.hs)
    X_fit, scales_multi = fit_multi.T_camera_lidar, fit_multi.scales

    n_all_valid = int(np.sum(mask_all_valid))
    set_defs = [
        ("all_valid", mask_all_valid, "mixed_all_valid"),
        ("he_used", mask_used, "within_seg"),
        ("crossing_excluded", mask_cross, "crossing_only"),
        ("gate_excluded", mask_gate_excl, "gate_excluded"),
    ]
    metrics_by_set = {}
    for name, m, smode in set_defs:
        metrics_by_set[name] = compute_pair_set_metrics(
            p64, m, n_all_valid, X_fit, scales_multi, groups, d.hs, scale_mode=smode
        )

    # Retention ratios (he_used / all_valid)
    mu = metrics_by_set["he_used"]
    ma = metrics_by_set["all_valid"]
    retention = {
        "pairs_used_over_all_valid": safe_ratio(mu["n_pairs"], ma["n_pairs"]),
        "H_RR_full_lmin_ratio": safe_ratio(mu.get("H_RR_full", {}).get("lambda_min"), ma.get("H_RR_full", {}).get("lambda_min")),
        "H_RR_full_trace_ratio": safe_ratio(mu.get("H_RR_full", {}).get("trace"), ma.get("H_RR_full", {}).get("trace")),
        "H_RR_rotonly_lmin_ratio": safe_ratio(mu.get("H_RR_rot_only", {}).get("lambda_min"), ma.get("H_RR_rot_only", {}).get("lambda_min")),
        "H_RR_rotonly_trace_ratio": safe_ratio(mu.get("H_RR_rot_only", {}).get("trace"), ma.get("H_RR_rot_only", {}).get("trace")),
        "H_tt_raw_lmin_ratio": safe_ratio(mu.get("H_tt_raw", {}).get("lambda_min"), ma.get("H_tt_raw", {}).get("lambda_min")),
        "H_tt_raw_trace_ratio": safe_ratio(mu.get("H_tt_raw", {}).get("trace"), ma.get("H_tt_raw", {}).get("trace")),
        "H_t_given_R_lmin_ratio": safe_ratio(mu.get("H_t_given_R_scalefree", {}).get("lambda_min"), ma.get("H_t_given_R_scalefree", {}).get("lambda_min")),
        "H_t_given_R_trace_ratio": safe_ratio(mu.get("H_t_given_R_scalefree", {}).get("trace"), ma.get("H_t_given_R_scalefree", {}).get("trace")),
        "H_t_given_Rs_lmin_ratio_vs_segfree": safe_ratio(
            mu.get("H_t_given_Rs", {}).get("lambda_min"),
            ma.get("H_t_given_Rs", {}).get("lambda_min"),
        ),
        "H_t_given_Rs_trace_ratio_vs_segfree": safe_ratio(
            mu.get("H_t_given_Rs", {}).get("trace"),
            ma.get("H_t_given_Rs", {}).get("trace"),
        ),
    }

    # Diagnostic 1: Scale-free rotation-only recovery (GT ONLY used for evaluation-only error reporting!)
    R_used, diag_r_used = solve_rotation_only_he(p64, mask_used, X0_t0[:3, :3], d.hs)
    R_plus_cross, diag_r_plus = solve_rotation_only_he(p64, mask_all_valid, X0_t0[:3, :3], d.hs)
    R_diff_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_used.T @ R_plus_cross).as_rotvec())))

    X_eval_used = X_fit.copy(); X_eval_used[:3, :3] = R_used
    X_eval_plus = X_fit.copy(); X_eval_plus[:3, :3] = R_plus_cross
    err_r_used_deg = float(evaluate_camera_lidar(X_eval_used, d.xgt)["rotation_error_total_deg"])
    err_r_plus_deg = float(evaluate_camera_lidar(X_eval_plus, d.xgt)["rotation_error_total_deg"])
    err_fit_multi_r_deg = float(evaluate_camera_lidar(X_fit, d.xgt)["rotation_error_total_deg"])

    rot_recovery_diag = {
        "note": "Solver is 100% GT-free (rotation-only R_X R_A = R_B R_X). r_deg_vs_gt fields are EVALUATION-ONLY diagnostics.",
        "delta_R_used_vs_plus_cross_deg": R_diff_deg,
        "he_used_rot_only": {**diag_r_used, "eval_only_r_deg_vs_gt": err_r_used_deg},
        "he_used_plus_crossing_rot_only": {**diag_r_plus, "eval_only_r_deg_vs_gt": err_r_plus_deg},
        "fit_multi_full_he_eval_only_r_deg_vs_gt": err_fit_multi_r_deg,
        "eval_only_r_deg_change_adding_cross": float(err_r_plus_deg - err_r_used_deg),
    }

    # Diagnostic 2: Crossing-pair per-segment-scale decomposition feasibility check
    decomp_diag = check_crossing_decomposition(d, p64, part_multi, ev, X_fit, scales_multi)

    # Diagnostic 3: Gate-excluded failure reason breakdown (GT-free; distinguishes clean sharp turns vs SfM glitches)
    ex = mask_gate_excl
    if np.any(ex):
        ang_b_ex = np.degrees(np.linalg.norm(Rotation.from_matrix(p64.Rb[ex]).as_rotvec(), axis=1))
        ang_a_ex = np.degrees(np.linalg.norm(Rotation.from_matrix(p64.Ra[ex]).as_rotvec(), axis=1))
        abs_diff_ex = np.abs(ang_b_ex - ang_a_ex)
        gate_diag = {
            "n_gate_excluded": int(np.sum(ex)),
            "fail_min_sfm_baseline": int(np.sum(~(ev.baseline_sfm[ex] > d.ss.min_sfm_baseline))),
            "fail_min_cosine": int(np.sum(~(ev.cosine[ex] > d.ss.min_cosine))),
            "fail_min_scale": int(np.sum(~(ev.scale[ex] > d.ss.min_scale))),
            "fail_max_scale": int(np.sum(~(ev.scale[ex] < d.ss.max_scale))),
            "abs_rot_angle_diff_deg_median": float(np.median(abs_diff_ex)),
            "abs_rot_angle_diff_deg_p90": float(np.percentile(abs_diff_ex, 90)),
            "n_genuine_rot_like_diff_lt_1deg": int(np.sum(abs_diff_ex < 1.0)),
            "n_rot_mismatch_ge_2deg": int(np.sum(abs_diff_ex >= 2.0)),
            "cos_median": float(np.nanmedian(ev.cosine[ex])),
            "scale_median": float(np.nanmedian(ev.scale[ex])),
            "bl_sfm_median": float(np.nanmedian(ev.baseline_sfm[ex])),
        }
    else:
        gate_diag = {"n_gate_excluded": 0}

    # CSV rows (1 row per seq x set)
    csv_rows = []
    for set_name, _, _ in set_defs:
        m = metrics_by_set[set_name]
        h_raw = m.get("H_tt_raw", {})
        h_rr = m.get("H_RR_full", {})
        h_rr_ro = m.get("H_RR_rot_only", {})
        h_tr = m.get("H_t_given_R_scalefree", {})
        h_trs = m.get("H_t_given_Rs", {})
        rb = m.get("rot_deg_Rb", {})
        ax = m.get("rot_axis_spread_Rb", {})
        bl = m.get("baseline_lidar_m", {})
        bs = m.get("baseline_sfm_units", {})
        csv_rows.append({
            "seq": seq,
            "pair_set": set_name,
            "scale_mode": m["scale_mode"],
            "n_segments_multi": len(part_multi.intervals),
            "n_pairs": m["n_pairs"],
            "frac_of_all_valid": round(m["frac_of_all_valid"], 6),
            "rot_deg_mean": round(rb["mean"], 4) if rb.get("mean") is not None else "",
            "rot_deg_median": round(rb["median"], 4) if rb.get("median") is not None else "",
            "rot_deg_p90": round(rb["p90"], 4) if rb.get("p90") is not None else "",
            "rot_deg_max": round(rb["max"], 4) if rb.get("max") is not None else "",
            "rot_cnt_ge1deg": rb.get("count_ge_1deg", 0),
            "rot_cnt_ge5deg": rb.get("count_ge_5deg", 0),
            "axis_eig1": round(ax["eigenvalues_desc"][0], 5) if ax else "",
            "axis_eig2": round(ax["eigenvalues_desc"][1], 5) if ax else "",
            "axis_eig3": round(ax["eigenvalues_desc"][2], 5) if ax else "",
            "bl_lidar_m_med": round(bl["median"], 4) if bl.get("median") is not None else "",
            "bl_lidar_m_p90": round(bl["p90"], 4) if bl.get("p90") is not None else "",
            "bl_sfm_med": round(bs["median"], 4) if bs.get("median") is not None else "",
            "H_tt_raw_lmin": f"{h_raw['lambda_min']:.6e}" if "lambda_min" in h_raw else "",
            "H_tt_raw_lmax": f"{h_raw['lambda_max']:.6e}" if "lambda_max" in h_raw else "",
            "H_tt_raw_trace": f"{h_raw['trace']:.6e}" if "trace" in h_raw else "",
            "H_tt_raw_cond": f"{h_raw['cond']:.4e}" if h_raw.get("cond") is not None else "",
            "H_tt_raw_erank_ent": round(h_raw["eff_rank_entropy"], 4) if "eff_rank_entropy" in h_raw else "",
            "H_tt_raw_erank_1e6": h_raw.get("eff_rank_thresh_1e6", ""),
            "H_RR_full_lmin": f"{h_rr['lambda_min']:.6e}" if "lambda_min" in h_rr else "",
            "H_RR_full_trace": f"{h_rr['trace']:.6e}" if "trace" in h_rr else "",
            "H_RR_rotonly_lmin": f"{h_rr_ro['lambda_min']:.6e}" if "lambda_min" in h_rr_ro else "",
            "H_RR_rotonly_trace": f"{h_rr_ro['trace']:.6e}" if "trace" in h_rr_ro else "",
            "H_t_given_R_lmin": f"{h_tr['lambda_min']:.6e}" if "lambda_min" in h_tr else "",
            "H_t_given_R_trace": f"{h_tr['trace']:.6e}" if "trace" in h_tr else "",
            "H_t_given_R_cond": f"{h_tr['cond']:.4e}" if h_tr.get("cond") is not None else "",
            "H_t_given_R_erank_ent": round(h_tr["eff_rank_entropy"], 4) if "eff_rank_entropy" in h_tr else "",
            "H_t_given_Rs_avail": int(bool(h_trs.get("available"))),
            "H_t_given_Rs_label": h_trs.get("label", ""),
            "H_t_given_Rs_lmin": f"{h_trs['lambda_min']:.6e}" if "lambda_min" in h_trs else "",
            "H_t_given_Rs_trace": f"{h_trs['trace']:.6e}" if "trace" in h_trs else "",
            "H_t_given_Rs_cond": f"{h_trs['cond']:.4e}" if h_trs.get("cond") is not None else "",
            "ret_H_RR_full_lmin": round(retention["H_RR_full_lmin_ratio"], 6) if set_name == "he_used" and retention["H_RR_full_lmin_ratio"] is not None else "",
            "ret_H_RR_full_trace": round(retention["H_RR_full_trace_ratio"], 6) if set_name == "he_used" and retention["H_RR_full_trace_ratio"] is not None else "",
            "ret_H_RR_rotonly_lmin": round(retention["H_RR_rotonly_lmin_ratio"], 6) if set_name == "he_used" and retention["H_RR_rotonly_lmin_ratio"] is not None else "",
            "ret_H_RR_rotonly_trace": round(retention["H_RR_rotonly_trace_ratio"], 6) if set_name == "he_used" and retention["H_RR_rotonly_trace_ratio"] is not None else "",
            "ret_H_tt_raw_lmin": round(retention["H_tt_raw_lmin_ratio"], 6) if set_name == "he_used" and retention["H_tt_raw_lmin_ratio"] is not None else "",
            "ret_H_tt_raw_trace": round(retention["H_tt_raw_trace_ratio"], 6) if set_name == "he_used" and retention["H_tt_raw_trace_ratio"] is not None else "",
            "ret_H_t_given_R_lmin": round(retention["H_t_given_R_lmin_ratio"], 6) if set_name == "he_used" and retention["H_t_given_R_lmin_ratio"] is not None else "",
            "ret_H_t_given_Rs_lmin": round(retention["H_t_given_Rs_lmin_ratio_vs_segfree"], 6) if set_name == "he_used" and retention["H_t_given_Rs_lmin_ratio_vs_segfree"] is not None else "",
        })

    fb = cfg["frozen_baseline"][seq]
    detail = {
        "seq": seq,
        "glim_clock": d.meta["clocks"]["64"],
        "glim_clock_note": fb["clock_note"],
        "n_frames_matched": int(n_frames),
        "n_total_pairs": int(p64.count),
        "n_segments_multi": int(len(part_multi.intervals)),
        "boundaries_matched_idx": [int(b) for b in part_multi.boundaries],
        "boundaries_internal_orig_fid": [int(d.ids[b]) for b in part_multi.boundaries[1:-1]],
        "scales_multi": [float(s) if np.isfinite(s) else None for s in scales_multi],
        "sigma_relative_rotation_deg": float(d.hs.sigma_relative_rotation_deg),
        "sigma_relative_translation_m": float(d.hs.sigma_relative_translation_m),
        "fit_multi_T_camera_lidar": X_fit.tolist(),
        "sets": metrics_by_set,
        "retention_ratios_used_over_all_valid": retention,
        "diag_scale_free_rotation_recovery": rot_recovery_diag,
        "diag_crossing_decomposition": decomp_diag,
        "diag_gate_excluded_breakdown": gate_diag,
        "elapsed_s": round(time.time() - t0, 2),
    }

    mc = metrics_by_set["crossing_excluded"]
    print(
        f"[{seq}] K={len(part_multi.intervals):2d} | all={ma['n_pairs']:4d} used={mu['n_pairs']:4d} "
        f"cross={mc['n_pairs']:3d} ({100*mc['frac_of_all_valid']:4.1f}%) gate={metrics_by_set['gate_excluded']['n_pairs']:3d} | "
        f"ret_RR(lmin/tr)={retention['H_RR_full_lmin_ratio']:.3f}/{retention['H_RR_full_trace_ratio']:.3f} "
        f"ret_tt(lmin/tr)={retention['H_tt_raw_lmin_ratio']:.3f}/{retention['H_tt_raw_trace_ratio']:.3f} | "
        f"r_gt(used/all)={err_r_used_deg:.3f}/{err_r_plus_deg:.3f}d "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    return csv_rows, detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_PATH.read_text())
    git_commit = get_git_commit()

    print(f"=== EXP-2 HE Pair Information Audit (commit={git_commit}, seqs={args.seqs}) ===", flush=True)
    all_csv_rows = []
    all_details = {
        "study": "SPADE-Calib EXP-2 HE Motion-Pair Information Audit",
        "git_commit": git_commit,
        "config_path": str(CONFIG_PATH),
        "perturbation_convention": cfg["perturbation_convention"],
        "residual_convention": "r_t,i = (R_Bi - I) t_X + s_k t_Bi - R_X t_Ai, J_ti = R_Bi - I",
        "sequences": {},
    }
    t_all = time.time()
    for seq in args.seqs:
        rows, detail = audit_sequence(seq, cfg)
        all_csv_rows.extend(rows)
        all_details["sequences"][seq] = detail

    write_csv(out_dir / "he_pair_info_summary.csv", all_csv_rows)
    (out_dir / "he_pair_info_details.json").write_text(json.dumps(all_details, indent=2))
    print(f"\nDone in {time.time()-t_all:.1f}s. Saved outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
