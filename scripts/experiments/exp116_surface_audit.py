#!/usr/bin/env python3
"""SPADE-EXP-116: Fundamental Accuracy Audit of SfM-to-LiDAR Point-to-Plane Calibration.

Diagnostic/audit ONLY (zero new calibration solvers, zero DT runs, zero BA, zero figures):
  - Phase 0:  Baseline parity verification (Seq 04 & 06) + active solver audit.
  - Phase 1A: GT extrinsic residual bias (G0 final C3 corr, G1 GT rematch) on KITTI All-11.
  - Phase 1B: GT gradient & robust Gauss-Newton/IRLS Hessian audit (H0 unconstrained, H1 DegGuard).
  - Phase 1C: GT-start Surface optimization (T0 baseline, T1 fixed G1 Fine, T2 Fine rematch, T3 full C->F).
  - Phase 1D: Plane group & top-3 physical cluster bias decomposition (full-system inverse).
  - Phase 2A: Anchor distance bias analysis (Seq 04 & 06 ONLY).
  - Phase 2B: Observation-local raw LiDAR surface comparison L0/L1/L2 (Seq 04 & 06 ONLY).

Runs under /usr/bin/python3 (single-thread BLAS) for exact 0.0 parity vs EXP-111/EXP-114.
GT is used strictly for Oracle diagnostics and post-hoc evaluation.
"""
from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp107_opt_influence import _aggregate_group_blocks
from exp110_common import (
    ALL_SEQS,
    EIG_THRESH,
    F_SCALE,
    FINE_START_IT,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    MIN_CORRESPONDENCES,
    RADII,
    ROT_EIG_THRESH,
    get_matcher_registry,
    load_sequence_bundle,
)
from exp111_common import eval_loss_terms
from exp111_robust_solver import (
    DEFAULT_RCOND,
    _collect_iter_correspondences,
    compute_robust_observability,
    solve_p2plane_robust,
)
from exp114_common import (
    INITS_CACHE_DIR,
    KITTI_ROOT,
    eval_pose_vs_gt,
    load_seq_base_meta,
    pose_distance_se3,
    write_csv_rows,
    write_json_atomic,
)
from run_ba2_invdepth_calib import read_colmap_images_with_2d

# ---------------------------------------------------------------------------
# Frozen Constants
# ---------------------------------------------------------------------------
EXPERIMENT_ID: str = "SPADE-EXP-116"
OUT_DIR = ROOT / "results/exp116_surface_fundamental_audit_20261229"
COLMAP_ROOT = Path("/home/myungw00/PROJECT/pycolmap")
GROUP_NAMES: dict[int, str] = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}
PHASE2_SEQS: tuple[str, ...] = ("04", "06")
NORMAL_9: tuple[str, ...] = tuple(s for s in ALL_SEQS if s not in ("01", "04"))

DIST_BINS: list[tuple[str, float, float]] = [
    ("0-5m", 0.0, 5.0),
    ("5-10m", 5.0, 10.0),
    ("10-20m", 10.0, 20.0),
    ("20-40m", 20.0, 40.0),
    (">=40m", 40.0, float("inf")),
]

# Phase 2B Observation-local Raw LiDAR parameters
LOCAL_RADIUS_M: float = 0.8
LOCAL_MIN_PTS: int = 15
LOCAL_MAX_PLANARITY: float = 0.10   # lambda0 / lambda1
LOCAL_MAX_THICKNESS_M: float = 0.08  # sqrt(lambda0)
LOCAL_MIN_NORMAL_COS: float = 0.866  # cos(30 deg)
LOCAL_MAX_PLANE_OFFSET_M: float = 0.50
SAMPLE_MAX_LM: int = 500
SAMPLE_MAX_OBS_PER_LM: int = 3
SAMPLE_SEED: int = 116
MIN_DEPTH_M: float = 0.1


# ---------------------------------------------------------------------------
# Core Geometry & Statistics Helpers
# ---------------------------------------------------------------------------
def _sym(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _se3_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float | None:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _dist_bin_label(d_m: float) -> str:
    for lbl, lo, hi in DIST_BINS:
        if lo <= d_m < hi:
            return lbl
    return ">=40m"


def compute_plane_residuals_and_jacobians(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    X: np.ndarray,
    *,
    f_scale: float = F_SCALE,
) -> dict[str, np.ndarray]:
    """Exact mirror of exp111_robust_solver residual, Cauchy weights, and left-tangent J6=[J_R, J_t]."""
    R0 = X[:3, :3]
    t0 = X[:3, 3]
    U_c = N_p @ R0.T
    q0 = P_c - t0[None, :]
    r = np.einsum("ij,ij->i", q0 @ R0 - C_p, N_p)
    J_R = -np.cross(q0, U_c)  # == np.cross(U_c, q0)
    J_t = -U_c
    J6 = np.hstack([J_R, J_t])
    lt = eval_loss_terms(r, "cauchy", f_scale=f_scale)
    w_eff = np.asarray(lt["w_irls"], dtype=np.float64)  # 1 / (1 + (r / f_scale)^2)
    return {
        "r": r,
        "U_c": U_c,
        "J_R": J_R,
        "J_t": J_t,
        "J6": J6,
        "w_eff": w_eff,
        "wr": w_eff * r,
        "cost": float(lt["cost"]),
    }


def align_normals_by_cluster(
    N_p: np.ndarray,
    cid_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient plane normals consistently within each physical cluster (majority hemisphere).

    Returns (N_aligned, signs in {-1, +1}).
    """
    n = len(N_p)
    signs = np.ones(n, dtype=np.float64)
    if n == 0:
        return N_p.copy(), signs
    uniq, inv = np.unique(cid_a, return_inverse=True)
    for gi in range(len(uniq)):
        idx = np.flatnonzero(inv == gi)
        if len(idx) <= 1:
            continue
        # Use first normal as seed, orient all to match seed, compute mean, align to mean
        ref = N_p[idx[0]]
        dots0 = N_p[idx] @ ref
        s0 = np.where(dots0 < 0.0, -1.0, 1.0)
        mean_n = np.mean(N_p[idx] * s0[:, None], axis=0)
        nm = float(np.linalg.norm(mean_n))
        if nm > 1e-12:
            mean_n /= nm
            # Flip mean_n to match majority sign of raw normals
            if float(np.sum(N_p[idx] @ mean_n)) < 0.0:
                mean_n = -mean_n
            signs[idx] = np.where((N_p[idx] @ mean_n) < 0.0, -1.0, 1.0)
    return N_p * signs[:, None], signs


def _residual_stats(
    r_aligned_m: np.ndarray,
    pids: np.ndarray,
    cids: np.ndarray,
    g_t: np.ndarray,
) -> dict[str, Any]:
    n = len(r_aligned_m)
    if n == 0:
        return {
            "n_corr": 0, "n_uniq_pid": 0, "n_uniq_cluster": 0,
            "signed_mean_cm": "", "signed_med_cm": "", "abs_med_cm": "",
            "mad_cm": "", "rmse_cm": "", "p90_cm": "", "p95_cm": "",
            "frac_gt_5cm": "", "frac_gt_10cm": "", "frac_gt_25cm": "",
            "gt_x": "", "gt_y": "", "gt_z": "", "gt_norm": "",
        }
    r_cm = r_aligned_m * 100.0
    a_cm = np.abs(r_cm)
    s_med = float(np.median(r_cm))
    mad = float(1.4826 * np.median(np.abs(r_cm - s_med)))
    return {
        "n_corr": int(n),
        "n_uniq_pid": int(len(np.unique(pids))),
        "n_uniq_cluster": int(len(np.unique(cids))),
        "signed_mean_cm": round(float(np.mean(r_cm)), 4),
        "signed_med_cm": round(s_med, 4),
        "abs_med_cm": round(float(np.median(a_cm)), 4),
        "mad_cm": round(mad, 4),
        "rmse_cm": round(float(np.sqrt(np.mean(r_cm * r_cm))), 4),
        "p90_cm": round(float(np.percentile(a_cm, 90)), 4),
        "p95_cm": round(float(np.percentile(a_cm, 95)), 4),
        "frac_gt_5cm": round(float(np.mean(a_cm > 5.0)), 4),
        "frac_gt_10cm": round(float(np.mean(a_cm > 10.0)), 4),
        "frac_gt_25cm": round(float(np.mean(a_cm > 25.0)), 4),
        "gt_x": round(float(g_t[0]), 4),
        "gt_y": round(float(g_t[1]), 4),
        "gt_z": round(float(g_t[2]), 4),
        "gt_norm": round(float(np.linalg.norm(g_t)), 4),
    }


def _collect_corr_with_meta(
    items: list[dict[str, Any]],
    cl_per_win: list[np.ndarray],
    X: np.ndarray,
    *,
    it_idx: int = 5,
    rad: float = float(RADII[-1]),
    mp_g: float = float(MAX_PERP_GND[-1]),
    mp_w: float = float(MAX_PERP_WALL[-1]),
    is_fine: bool = True,
    use_m3: bool = True,
) -> dict[str, np.ndarray]:
    """Collect M0_LEGACY correspondences plus window index & plane index for Phase 2."""
    match_fn = get_matcher_registry()["M0_LEGACY"]
    all_pc, all_cp, all_np, all_grp, all_cid, all_pid, all_wi, all_pl = [], [], [], [], [], [], [], []
    for wi, it in enumerate(items):
        if it.get("tree") is None or len(it["sfm_c"]) == 0:
            continue
        mres = match_fn(
            it, X, it=it_idx, rad=rad, mp_g=mp_g, mp_w=mp_w, is_fine=is_fine, use_m3=use_m3
        )
        sp = np.asarray(mres["sel_pts"], dtype=np.int64)
        if len(sp) == 0:
            continue
        plidx = np.asarray(mres["sel_pln"], dtype=np.int64)
        all_pc.append(np.asarray(it["sfm_c"], dtype=np.float64)[sp])
        all_cp.append(np.asarray(it["plane_c"], dtype=np.float64)[plidx])
        all_np.append(np.asarray(it["plane_n"], dtype=np.float64)[plidx])
        all_grp.append(np.asarray(it["plane_grp"], dtype=np.int64)[plidx])
        all_cid.append(np.asarray(cl_per_win[wi], dtype=np.int64)[plidx])
        all_pid.append(np.asarray(mres["sel_pid"], dtype=np.int64))
        all_wi.append(np.full(len(sp), wi, dtype=np.int32))
        all_pl.append(plidx.astype(np.int32))
    if not all_pc:
        return {
            "P_c": np.zeros((0, 3)), "C_p": np.zeros((0, 3)), "N_p": np.zeros((0, 3)),
            "G_id": np.zeros(0, dtype=np.int64), "cid_a": np.zeros(0, dtype=np.int64),
            "pid_a": np.zeros(0, dtype=np.int64), "win_idx": np.zeros(0, dtype=np.int32),
            "plane_idx": np.zeros(0, dtype=np.int32),
        }
    return {
        "P_c": np.vstack(all_pc),
        "C_p": np.vstack(all_cp),
        "N_p": np.vstack(all_np),
        "G_id": np.concatenate(all_grp),
        "cid_a": np.concatenate(all_cid),
        "pid_a": np.concatenate(all_pid),
        "win_idx": np.concatenate(all_wi),
        "plane_idx": np.concatenate(all_pl),
    }


def _solve_fine_step_from_corr(
    X_init: np.ndarray,
    corr: dict[str, np.ndarray],
    *,
    f_scale: float = F_SCALE,
    max_nfev: int = 80,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact mirror of exp111_robust_solver Fine step on a fixed correspondence set."""
    P_c, C_p, N_p, cid_a = corr["P_c"], corr["C_p"], corr["N_p"], corr["cid_a"]
    R0 = X_init[:3, :3].copy()
    t0 = X_init[:3, 3].copy()
    info = compute_robust_observability(
        P_c, C_p, N_p, cid_a, R0, t0,
        loss_name="cauchy", f_scale=f_scale,
        eig_thresh=EIG_THRESH, rot_eig_thresh=ROT_EIG_THRESH,
        rcond=DEFAULT_RCOND, is_fine=True,
    )
    obs_dim = int(info["obs_dim"])
    V_obs = info["V_obs"]
    allow_rot = not bool(info["b0_is_deg"])
    X_prop = X_init.copy()
    if obs_dim == 0:
        return X_init.copy(), {"opt_ok": False, "opt_status": -1, "obs_dim": 0, "allow_rot": False, "nfev": 0}
    if allow_rot and obs_dim == 3:
        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)
        res = least_squares(fun, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=max_nfev, ftol=1e-9, xtol=1e-9)
        X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_prop[:3, 3] = t0 + res.x[3:6]
    elif allow_rot:
        def fun_r(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + V_obs @ xi[3:]
            return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)
        res = least_squares(fun_r, np.zeros(3 + obs_dim), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=max_nfev, ftol=1e-9, xtol=1e-9)
        X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
        X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
    else:
        U_c = N_p @ R0.T
        U_sub = U_c @ V_obs
        r_base = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p) - U_c @ t0
        def fun_t(beta: np.ndarray) -> np.ndarray:
            return r_base - U_sub @ beta
        res = least_squares(fun_t, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=f_scale, x_scale="jac", max_nfev=max_nfev, ftol=1e-9, xtol=1e-9)
        X_prop[:3, 3] = t0 + V_obs @ res.x
    opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
    X_out = X_prop if opt_ok else X_init.copy()
    return X_out, {
        "opt_ok": opt_ok,
        "opt_status": int(res.status),
        "obs_dim": obs_dim,
        "allow_rot": allow_rot,
        "nfev": int(res.nfev),
        "cost_before": float(eval_loss_terms(np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p), "cauchy", f_scale=f_scale)["cost"]),
        "cost_after": float(res.cost),
        "prop_dt_cm": float(np.linalg.norm(X_prop[:3, 3] - X_init[:3, 3]) * 100.0),
        "prop_dr_deg": float(pose_distance_se3(X_prop, X_init)["dR_deg"]),
    }


def _solve_fine_rematch_from_gt(
    X_gt: np.ndarray,
    items: list[dict[str, Any]],
    cl_per_win: list[np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact Fine stage (it=3,4,5) with M0_LEGACY rematching starting from X_gt."""
    match_fn = get_matcher_registry()["M0_LEGACY"]
    X = X_gt.copy()
    first_upd = None
    prev_pids: set[int] | None = None
    corr_change_rates: list[float] = []
    last_diag: dict[str, Any] = {}
    for it in range(FINE_START_IT, len(RADII)):
        corr, _, _, _ = _collect_iter_correspondences(
            X, items, cl_per_win, match_fn,
            it=it, rad=float(RADII[it]), mp_g=float(MAX_PERP_GND[it]), mp_w=float(MAX_PERP_WALL[it]),
            is_fine=True, use_m3=True,
        )
        cur_pids = set(int(p) for p in corr["pid_a"].tolist())
        if prev_pids is not None and (prev_pids or cur_pids):
            jacc = len(prev_pids & cur_pids) / max(len(prev_pids | cur_pids), 1)
            corr_change_rates.append(1.0 - jacc)
        prev_pids = cur_pids
        if len(corr["P_c"]) < MIN_CORRESPONDENCES:
            last_diag = {"opt_ok": False, "opt_status": -1, "obs_dim": 0, "n_corr": len(corr["P_c"])}
            break
        X_next, sdiag = _solve_fine_step_from_corr(X, corr)
        if first_upd is None:
            first_upd = pose_distance_se3(X_next, X)
        X = X_next
        last_diag = {**sdiag, "n_corr": len(corr["P_c"]), "iter": it}
    return X, {
        **last_diag,
        "first_upd_t_cm": first_upd["dT_cm"] if first_upd else 0.0,
        "first_upd_r_deg": first_upd["dR_deg"] if first_upd else 0.0,
        "mean_corr_change_rate": float(np.mean(corr_change_rates)) if corr_change_rates else 0.0,
    }


# ---------------------------------------------------------------------------
# Phase 1B & 1D: Gradient, Hessian, H0/H1 Predictions, Group/Cluster Decomposition
# ---------------------------------------------------------------------------
def analyze_grad_hess_and_decomp(
    seq: str,
    corr_label: str,
    corr: dict[str, np.ndarray],
    X_gt: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute H0 (unconstrained) & H1 (DegGuard subspace) predictions + group/top-3 cluster decomp."""
    P_c, C_p, N_p, G_id, cid_a = corr["P_c"], corr["C_p"], corr["N_p"], corr["G_id"], corr["cid_a"]
    gh = compute_plane_residuals_and_jacobians(P_c, C_p, N_p, X_gt, f_scale=F_SCALE)
    J6, J_R, J_t, w_eff, wr = gh["J6"], gh["J_R"], gh["J_t"], gh["w_eff"], gh["wr"]

    g6 = J6.T @ wr
    g_R, g_t = g6[:3], g6[3:6]
    H6 = _sym((J6 * w_eff[:, None]).T @ J6)
    H_RR, H_Rt, H_tt = H6[:3, :3], H6[:3, 3:6], H6[3:6, 3:6]
    H_tR = H_Rt.T

    # H0: Unconstrained 6-DoF with pseudoinverse (rcond=1e-9, never blind inverse)
    H_RR_pinv = np.linalg.pinv(H_RR, rcond=DEFAULT_RCOND)
    H_tm = _sym(H_tt - H_tR @ H_RR_pinv @ H_Rt)
    g_tm = g_t - H_tR @ H_RR_pinv @ g_R
    H_tm_pinv = np.linalg.pinv(H_tm, rcond=DEFAULT_RCOND)
    dt_pred_h0 = -H_tm_pinv @ g_tm
    dxi_pred_h0 = -np.linalg.pinv(H6, rcond=DEFAULT_RCOND) @ g6

    eig_tt, _ = np.linalg.eigh(H_tt)
    eig_tm, vec_tm = np.linalg.eigh(H_tm)
    weak_vec = vec_tm[:, 0]
    weak_axis = ("x", "y", "z")[int(np.argmax(np.abs(weak_vec)))]
    cond_tm = float(eig_tm[-1] / max(eig_tm[0], 1e-18))
    num_rank_6 = int(np.linalg.matrix_rank(H6, tol=1e-9 * max(float(np.max(np.linalg.eigvalsh(H6))), 1.0)))

    # H1: DegGuard observable subspace
    dg = compute_robust_observability(
        P_c, C_p, N_p, cid_a, X_gt[:3, :3], X_gt[:3, 3],
        loss_name="cauchy", f_scale=F_SCALE,
        eig_thresh=EIG_THRESH, rot_eig_thresh=ROT_EIG_THRESH,
        rcond=DEFAULT_RCOND, is_fine=True,
    )
    obs_dim = int(dg["obs_dim"])
    V_obs = dg["V_obs"]
    allow_rot = not bool(dg["b0_is_deg"])
    if obs_dim == 0:
        dt_pred_h1 = np.zeros(3)
        dr_pred_h1 = np.zeros(3)
    elif allow_rot:
        H_t_sub = _sym(V_obs.T @ H_tm @ V_obs)
        g_t_sub = V_obs.T @ g_tm
        dt_pred_h1 = -V_obs @ (np.linalg.pinv(H_t_sub, rcond=DEFAULT_RCOND) @ g_t_sub)
        if obs_dim == 3:
            dr_pred_h1 = dxi_pred_h0[:3]
        else:
            P_rot = np.block([[np.eye(3), np.zeros((3, obs_dim))], [np.zeros((3, 3)), V_obs]])
            H_sub = _sym(P_rot.T @ H6 @ P_rot)
            g_sub = P_rot.T @ g6
            d_sub = -np.linalg.pinv(H_sub, rcond=DEFAULT_RCOND) @ g_sub
            dr_pred_h1 = d_sub[:3]
    else:
        H_t_sub = _sym(V_obs.T @ H_tt @ V_obs)
        g_t_sub = V_obs.T @ g_t
        dt_pred_h1 = -V_obs @ (np.linalg.pinv(H_t_sub, rcond=DEFAULT_RCOND) @ g_t_sub)
        dr_pred_h1 = np.zeros(3)

    rows = []
    for mode, dt_p, dr_p in (("H0_unconstrained", dt_pred_h0, dxi_pred_h0[:3]), ("H1_degguard", dt_pred_h1, dr_pred_h1)):
        rows.append({
            "seq": seq,
            "corr_set": corr_label,
            "mode": mode,
            "n_corr": int(len(P_c)),
            "g_tx": round(float(g_t[0]), 4),
            "g_ty": round(float(g_t[1]), 4),
            "g_tz": round(float(g_t[2]), 4),
            "g_t_norm": round(float(np.linalg.norm(g_t)), 4),
            "g_R_norm": round(float(np.linalg.norm(g_R)), 4),
            "eig_tt_0": round(float(eig_tt[0]), 3),
            "eig_tt_1": round(float(eig_tt[1]), 3),
            "eig_tt_2": round(float(eig_tt[2]), 3),
            "eig_tm_0": round(float(eig_tm[0]), 3),
            "eig_tm_1": round(float(eig_tm[1]), 3),
            "eig_tm_2": round(float(eig_tm[2]), 3),
            "lambda_min": round(float(eig_tm[0]), 3),
            "cond_tm": round(cond_tm, 2),
            "weak_axis": weak_axis,
            "weak_vx": round(float(weak_vec[0]), 4),
            "weak_vy": round(float(weak_vec[1]), 4),
            "weak_vz": round(float(weak_vec[2]), 4),
            "num_rank_6": num_rank_6,
            "obs_dim": obs_dim,
            "b0_is_deg": int(dg["b0_is_deg"]),
            "rot_ok": int(dg["rot_ok"]),
            "schur_deg": int(dg["schur_deg"]),
            "pred_dtx_cm": round(float(dt_p[0] * 100.0), 4),
            "pred_dty_cm": round(float(dt_p[1] * 100.0), 4),
            "pred_dtz_cm": round(float(dt_p[2] * 100.0), 4),
            "pred_dT_cm": round(float(np.linalg.norm(dt_p) * 100.0), 4),
            "pred_dR_deg": round(float(math.degrees(np.linalg.norm(dr_p))), 5),
        })

    # Phase 1D: Plane group & top-3 physical cluster decomposition (FULL-SYSTEM inverse!)
    uniq_g, H_grp, g_grp = _aggregate_group_blocks(G_id, J6, w_eff, wr)
    tot_g_norm_sum = float(np.sum(np.linalg.norm(g_grp[:, 3:6], axis=1)))
    cancel_ratio = float(np.linalg.norm(g_t) / max(tot_g_norm_sum, 1e-18))
    group_decomp = {}
    tot_weak_h = float(max(weak_vec @ H_tt @ weak_vec, 1e-18))
    for i_g, gid in enumerate(uniq_g):
        gname = GROUP_NAMES.get(int(gid), str(int(gid)))
        gg = g_grp[i_g]
        g_tm_g = gg[3:6] - H_tR @ H_RR_pinv @ gg[:3]
        dt_contrib = -H_tm_pinv @ g_tm_g * 100.0
        weak_share = float((weak_vec @ H_grp[i_g, 3:6, 3:6] @ weak_vec) / tot_weak_h)
        group_decomp[gname] = {
            "n_corr": int(np.sum(G_id == gid)),
            "g_t_norm": round(float(np.linalg.norm(gg[3:6])), 4),
            "g_t_vec": [round(float(x), 4) for x in gg[3:6]],
            "weak_dir_H_tt_share": round(weak_share, 4),
            "dt_contrib_cm": [round(float(x), 4) for x in dt_contrib],
            "dt_contrib_norm_cm": round(float(np.linalg.norm(dt_contrib)), 4),
        }

    uniq_c, H_cl, g_cl = _aggregate_group_blocks(cid_a, J6, w_eff, wr)
    cl_entries = []
    for i_c, cid in enumerate(uniq_c):
        gc = g_cl[i_c]
        g_tm_c = gc[3:6] - H_tR @ H_RR_pinv @ gc[:3]
        dt_c = -H_tm_pinv @ g_tm_c * 100.0
        cmask = cid_a == cid
        g_maj = int(np.bincount(G_id[cmask]).argmax()) if np.any(cmask) else -1
        cl_entries.append({
            "cid": int(cid),
            "group": GROUP_NAMES.get(g_maj, str(g_maj)),
            "n_corr": int(np.sum(cmask)),
            "frac_corr": round(float(np.sum(cmask) / max(len(G_id), 1)), 4),
            "weak_dir_H_tt_share": round(float((weak_vec @ H_cl[i_c, 3:6, 3:6] @ weak_vec) / tot_weak_h), 4),
            "dt_contrib_cm": [round(float(x), 4) for x in dt_c],
            "dt_contrib_norm_cm": round(float(np.linalg.norm(dt_c)), 4),
        })
    cl_entries.sort(key=lambda d: d["dt_contrib_norm_cm"], reverse=True)

    decomp = {
        "gradient_cancellation_ratio": round(cancel_ratio, 4),
        "groups": group_decomp,
        "top3_clusters": cl_entries[:3],
        "n_clusters_total": int(len(uniq_c)),
        "dt_pred_h0_vec_cm": [float(x * 100.0) for x in dt_pred_h0],
        "dt_pred_h1_vec_cm": [float(x * 100.0) for x in dt_pred_h1],
        "obs_dim": obs_dim,
        "b0_is_deg": bool(dg["b0_is_deg"]),
        "lambda_min": float(eig_tm[0]),
        "cond_tm": cond_tm,
        "weak_axis": weak_axis,
    }
    return rows, decomp


# ---------------------------------------------------------------------------
# Phase 2A (Anchor Distance Bias) & Phase 2B (Observation-local Raw LiDAR)
# ---------------------------------------------------------------------------
def _fit_local_plane_and_check(
    pts_nbr: np.ndarray,
    P_li: np.ndarray,
    q_i_L: np.ndarray,
    n_i_L: np.ndarray,
) -> dict[str, Any]:
    """Fit local PCA plane strictly on raw LiDAR neighbors (excluding P_li)."""
    n_pts = int(len(pts_nbr))
    if n_pts < LOCAL_MIN_PTS:
        return {"status": "invalid_low_density", "n_pts": n_pts}
    mu = np.mean(pts_nbr, axis=0)
    dif = pts_nbr - mu
    cov = (dif.T @ dif) / float(n_pts)
    eigvals, eigvecs = np.linalg.eigh(cov)
    l0 = max(float(eigvals[0]), 0.0)
    l1 = max(float(eigvals[1]), 1e-12)
    planarity = l0 / l1
    thickness = math.sqrt(l0)
    if planarity > LOCAL_MAX_PLANARITY or thickness > LOCAL_MAX_THICKNESS_M:
        return {"status": "invalid_nonplanar", "n_pts": n_pts, "planarity": planarity, "thickness_m": thickness}
    n_loc = eigvecs[:, 0].copy()
    norm_cos = abs(float(np.dot(n_loc, n_i_L)))
    if float(np.dot(n_loc, n_i_L)) < 0.0:
        n_loc = -n_loc
    plane_off = abs(float(np.dot(mu - q_i_L, n_i_L)))
    if norm_cos < LOCAL_MIN_NORMAL_COS or plane_off > LOCAL_MAX_PLANE_OFFSET_M:
        return {
            "status": "ambiguous_surface",
            "n_pts": n_pts,
            "planarity": planarity,
            "thickness_m": thickness,
            "normal_cos": norm_cos,
            "plane_offset_m": plane_off,
        }
    r_loc_cm = float(np.dot(P_li - mu, n_loc)) * 100.0
    return {
        "status": "valid",
        "n_pts": n_pts,
        "planarity": planarity,
        "thickness_m": thickness,
        "normal_cos": norm_cos,
        "plane_offset_m": plane_off,
        "r_local_signed_cm": r_loc_cm,
        "r_local_abs_cm": abs(r_loc_cm),
    }


def run_phase2_for_seq(
    seq: str,
    bundle: dict[str, Any],
    X_gt: np.ndarray,
    corr_g1: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Phase 2A (Anchor Distance Bias) & Phase 2B (Obs-local Raw LiDAR) on Seq 04 or 06."""
    items = bundle["items_all"]
    bounds = [int(b) for b in bundle["bounds"]]
    s_ref = float(bundle["s_ref"])
    alpha_k = np.asarray(bundle["alpha_k"], dtype=np.float64)
    col_dir = COLMAP_ROOT / f"output_kitti{seq}_ov5/sparse/0"
    imgs = read_colmap_images_with_2d(col_dir / "images.bin")

    # Build segment-local pid -> list[fid]
    n_segs = len(bounds) - 1
    seg_fids_by_pid: list[dict[int, list[int]]] = [{} for _ in range(n_segs)]
    for fid, im in imgs.items():
        fi = int(fid)
        sk = -1
        for k in range(n_segs):
            if bounds[k] <= fi < bounds[k + 1]:
                sk = k
                break
        if sk < 0:
            continue
        pids = im["pid"]
        d = seg_fids_by_pid[sk]
        for p in pids[pids >= 0]:
            d.setdefault(int(p), []).append(fi)

    # Precompute residuals & gradient norms on G1 at X_gt
    P_c, C_p, N_p, G_id, cid_a, pid_a = (
        corr_g1["P_c"], corr_g1["C_p"], corr_g1["N_p"],
        corr_g1["G_id"], corr_g1["cid_a"], corr_g1["pid_a"],
    )
    N_aligned, align_signs = align_normals_by_cluster(N_p, cid_a)
    gh = compute_plane_residuals_and_jacobians(P_c, C_p, N_aligned, X_gt, f_scale=F_SCALE)
    r_signed_cm = gh["r"] * 100.0
    g_t_rows = gh["J_t"] * gh["wr"][:, None]
    g_norm_rows = np.linalg.norm(g_t_rows, axis=1)

    X_gt_inv = _se3_inv(X_gt)
    # Exact SO(3) polar projection for rigid-transform invariance verification (KITTI calib.txt has ~8e-8 ortho rounding)
    u_x, _, vt_x = np.linalg.svd(X_gt[:3, :3])
    R_gt_so3 = u_x @ vt_x
    if np.linalg.det(R_gt_so3) < 0:
        u_x[:, -1] *= -1
        R_gt_so3 = u_x @ vt_x
    X_gt_so3 = np.eye(4, dtype=np.float64)
    X_gt_so3[:3, :3] = R_gt_so3
    X_gt_so3[:3, 3] = X_gt[:3, 3]
    X_gt_so3_inv = _se3_inv(X_gt_so3)
    lm_records: list[dict[str, Any]] = []
    for idx in range(len(P_c)):
        wi = int(corr_g1["win_idx"][idx])
        pl_i = int(corr_g1["plane_idx"][idx])
        it = items[wi]
        seg_k = int(it["seg"])
        af = int(it["anchor_frame"])
        if af not in imgs:
            continue
        pid = int(pid_a[idx])
        s_k = s_ref * float(alpha_k[seg_k])
        R_a, t_a = imgs[af]["R_cw"], imgs[af]["t_cw"]
        C_a = -R_a.T @ t_a
        P_j = P_c[idx]

        fids_raw = sorted(set(seg_fids_by_pid[seg_k].get(pid, [])))
        obs_info = []
        ray_dirs = []
        obs_in_anchor = False
        for fi in fids_raw:
            im_i = imgs[fi]
            R_ia = im_i["R_cw"] @ R_a.T
            t_ia = s_k * (im_i["t_cw"] - R_ia @ t_a)
            P_ij = R_ia @ P_j + t_ia
            if P_ij[2] <= MIN_DEPTH_M:
                continue
            if fi == af:
                obs_in_anchor = True
            C_i = -im_i["R_cw"].T @ im_i["t_cw"]
            dist_m = float(np.linalg.norm(s_k * (C_i - C_a)))
            rot_deg = float(math.degrees(math.acos(float(np.clip(0.5 * (np.trace(R_ia) - 1.0), -1.0, 1.0)))))
            ray_w = im_i["R_cw"].T @ (P_ij / np.linalg.norm(P_ij))
            obs_info.append((fi, abs(fi - af), dist_m, rot_deg, float(P_ij[2]), R_ia, t_ia, P_ij))
            ray_dirs.append(ray_w)
        if not obs_info:
            continue
        dists = [o[2] for o in obs_info]
        depths = [o[4] for o in obs_info]
        closest_o = min(obs_info, key=lambda o: o[2])
        med_dist = float(np.median(dists))
        tri_deg = 0.0
        if len(ray_dirs) >= 2:
            M_ray = np.asarray(ray_dirs, dtype=np.float64)
            dots = np.clip(M_ray @ M_ray.T, -1.0, 1.0)
            tri_deg = float(math.degrees(math.acos(float(np.min(dots)))))

        lm_records.append({
            "idx": idx,
            "pid": pid,
            "grp": int(G_id[idx]),
            "group": GROUP_NAMES.get(int(G_id[idx]), str(int(G_id[idx]))),
            "cid": int(cid_a[idx]),
            "win_idx": wi,
            "seg": seg_k,
            "anchor_frame": af,
            "obs_in_anchor": obs_in_anchor,
            "track_len": len(obs_info),
            "tri_angle_deg": tri_deg,
            "med_cam_depth_m": float(np.median(depths)),
            "closest_frame_gap": int(closest_o[1]),
            "closest_dist_m": float(closest_o[2]),
            "med_dist_m": med_dist,
            "closest_rot_deg": float(closest_o[3]),
            "gt_signed_cm": float(r_signed_cm[idx]),
            "gt_abs_cm": float(abs(r_signed_cm[idx])),
            "g_norm": float(g_norm_rows[idx]),
            "obs_info": obs_info,
            "q_L": C_p[idx],
            "n_L": N_aligned[idx],
            "P_a": P_j,
            "plane_th_cm": float(it["plane_th"][pl_i]) * 100.0 if it.get("plane_th") is not None else 0.0,
        })

    # Phase 2A: aggregate by closest_dist_m and med_dist_m
    dist_rows: list[dict[str, Any]] = []
    for metric_name, key in (("closest_obs_dist", "closest_dist_m"), ("median_obs_dist", "med_dist_m")):
        for b_lbl, lo, hi in DIST_BINS:
            sub = [r for r in lm_records if lo <= r[key] < hi]
            if not sub:
                continue
            vals_abs = np.asarray([r["gt_abs_cm"] for r in sub])
            vals_sgn = np.asarray([r["gt_signed_cm"] for r in sub])
            dist_rows.append({
                "seq": seq,
                "dist_metric": metric_name,
                "dist_bin": b_lbl,
                "scope": "overall",
                "n_pid": len(sub),
                "n_cluster": len({r["cid"] for r in sub}),
                "med_abs_res_cm": round(float(np.median(vals_abs)), 4),
                "p90_abs_res_cm": round(float(np.percentile(vals_abs, 90)), 4),
                "signed_bias_cm": round(float(np.median(vals_sgn)), 4),
                "grad_contrib_sum": round(float(np.sum([r["g_norm"] for r in sub])), 4),
                "frac_obs_in_anchor": round(float(np.mean([r["obs_in_anchor"] for r in sub])), 4),
                "med_tri_deg": round(float(np.median([r["tri_angle_deg"] for r in sub])), 3),
                "med_depth_m": round(float(np.median([r["med_cam_depth_m"] for r in sub])), 3),
            })
        # Also per-group breakdown for closest_obs_dist
        if metric_name == "closest_obs_dist":
            for gid, gname in GROUP_NAMES.items():
                for b_lbl, lo, hi in DIST_BINS:
                    sub = [r for r in lm_records if r["grp"] == gid and lo <= r[key] < hi]
                    if not sub:
                        continue
                    vals_abs = np.asarray([r["gt_abs_cm"] for r in sub])
                    vals_sgn = np.asarray([r["gt_signed_cm"] for r in sub])
                    dist_rows.append({
                        "seq": seq,
                        "dist_metric": metric_name,
                        "dist_bin": b_lbl,
                        "scope": gname,
                        "n_pid": len(sub),
                        "n_cluster": len({r["cid"] for r in sub}),
                        "med_abs_res_cm": round(float(np.median(vals_abs)), 4),
                        "p90_abs_res_cm": round(float(np.percentile(vals_abs, 90)), 4),
                        "signed_bias_cm": round(float(np.median(vals_sgn)), 4),
                        "grad_contrib_sum": round(float(np.sum([r["g_norm"] for r in sub])), 4),
                        "frac_obs_in_anchor": round(float(np.mean([r["obs_in_anchor"] for r in sub])), 4),
                        "med_tri_deg": round(float(np.median([r["tri_angle_deg"] for r in sub])), 3),
                        "med_depth_m": round(float(np.median([r["med_cam_depth_m"] for r in sub])), 3),
                    })

    # Controlled within-cluster check (same physical cluster spanning >= 2 closest_obs_dist bins)
    by_cid: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in lm_records:
        by_cid[r["cid"]][_dist_bin_label(r["closest_dist_m"])].append(r["gt_abs_cm"])
    multi_bin_clusters = []
    for cid, bd in by_cid.items():
        if len(bd) >= 2 and sum(len(v) for v in bd.values()) >= 15:
            multi_bin_clusters.append({
                "cid": int(cid),
                "bins": {bl: {"n": len(vs), "med_abs_cm": round(float(np.median(vs)), 3)} for bl, vs in sorted(bd.items())},
            })
    multi_bin_clusters.sort(key=lambda d: sum(v["n"] for v in d["bins"].values()), reverse=True)

    # Phase 2B: Stratified sample (up to 500 LMs) + separate focused Seq 04 Wall_X stratum
    rng = np.random.default_rng(SAMPLE_SEED + int(seq))
    buckets: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in lm_records:
        buckets[(r["grp"], _dist_bin_label(r["closest_dist_m"]))].append(r)
    n_buckets = max(len(buckets), 1)
    per_bucket = max(1, SAMPLE_MAX_LM // n_buckets)
    general_sample: list[dict[str, Any]] = []
    leftover: list[dict[str, Any]] = []
    for bk in sorted(buckets.keys()):
        bl = buckets[bk]
        order = rng.permutation(len(bl))
        take = min(per_bucket, len(bl))
        for j in order[:take]:
            general_sample.append(bl[int(j)])
        for j in order[take:]:
            leftover.append(bl[int(j)])
    if len(general_sample) < SAMPLE_MAX_LM and leftover:
        ord_l = rng.permutation(len(leftover))
        for j in ord_l[: SAMPLE_MAX_LM - len(general_sample)]:
            general_sample.append(leftover[int(j)])

    focused_wallx: list[dict[str, Any]] = []
    if seq == "04":
        focused_wallx = [r for r in lm_records if r["grp"] == 1]

    # Cache loaded velodyne scans per fid (read each scan at most once!)
    lidar_dir = KITTI_ROOT / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    scan_trees: dict[int, tuple[np.ndarray, cKDTree]] = {}

    def _get_scan(fid: int) -> tuple[np.ndarray, cKDTree] | None:
        if fid in scan_trees:
            return scan_trees[fid]
        bp = lidar_dir / f"{fid:06d}.bin"
        if not bp.is_file():
            return None
        pts = np.fromfile(bp, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        tree = cKDTree(pts)
        scan_trees[fid] = (pts, tree)
        return scan_trees[fid]

    max_l1_l0_diff_cm = 0.0
    max_l1_l0_diff_cm_raw = 0.0

    def _eval_stratum(records: list[dict[str, Any]], stratum_name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        nonlocal max_l1_l0_diff_cm, max_l1_l0_diff_cm_raw
        lm_out = []
        status_counts: dict[str, int] = defaultdict(int)
        for rec in records:
            obs_sorted = sorted(rec["obs_info"], key=lambda o: o[2])
            if len(obs_sorted) <= SAMPLE_MAX_OBS_PER_LM:
                chosen = obs_sorted
            else:
                chosen = [obs_sorted[0], obs_sorted[len(obs_sorted) // 2], obs_sorted[-1]]
            l0_abs = abs(rec["gt_signed_cm"])
            l0_sgn = rec["gt_signed_cm"]
            valid_l2_abs, valid_l2_sgn, valid_th_cm, valid_ncos = [], [], [], []
            obs_statuses = []
            for fi, _, _, _, _, R_ia, t_ia, P_ij in chosen:
                T_ca = np.eye(4, dtype=np.float64)
                T_ca[:3, :3] = R_ia
                T_ca[:3, 3] = t_ia
                # Raw check (reflects KITTI calib.txt ~8e-8 orthogonality rounding)
                T_li_la_raw = X_gt_inv @ T_ca @ X_gt
                P_li_raw = (X_gt_inv[:3, :3] @ P_ij) + X_gt_inv[:3, 3]
                q_i_L_raw = (T_li_la_raw[:3, :3] @ rec["q_L"]) + T_li_la_raw[:3, 3]
                n_i_L_raw = T_li_la_raw[:3, :3] @ rec["n_L"]
                r_l1_raw_cm = float(np.dot(P_li_raw - q_i_L_raw, n_i_L_raw)) * 100.0
                max_l1_l0_diff_cm_raw = max(max_l1_l0_diff_cm_raw, abs(r_l1_raw_cm - l0_sgn))

                # Exact SO(3) rigid-transform invariance sanity check
                r_l0_so3_cm = float(np.dot((X_gt_so3[:3, :3].T @ (rec["P_a"] - X_gt_so3[:3, 3])) - rec["q_L"], rec["n_L"])) * 100.0
                T_li_la = X_gt_so3_inv @ T_ca @ X_gt_so3
                P_li = (X_gt_so3_inv[:3, :3] @ P_ij) + X_gt_so3_inv[:3, 3]
                q_i_L = (T_li_la[:3, :3] @ rec["q_L"]) + T_li_la[:3, 3]
                n_i_L = T_li_la[:3, :3] @ rec["n_L"]
                r_l1_cm = float(np.dot(P_li - q_i_L, n_i_L)) * 100.0
                max_l1_l0_diff_cm = max(max_l1_l0_diff_cm, abs(r_l1_cm - r_l0_so3_cm))

                sc = _get_scan(fi)
                if sc is None:
                    obs_statuses.append("invalid_missing_scan")
                    continue
                pts_raw, tree = sc
                nbr_idx = tree.query_ball_point(P_li, r=LOCAL_RADIUS_M)
                pts_nbr = pts_raw[nbr_idx] if nbr_idx else np.zeros((0, 3))
                fit = _fit_local_plane_and_check(pts_nbr, P_li, q_i_L, n_i_L)
                obs_statuses.append(fit["status"])
                status_counts[fit["status"]] += 1
                if fit["status"] == "valid":
                    valid_l2_abs.append(fit["r_local_abs_cm"])
                    valid_l2_sgn.append(fit["r_local_signed_cm"])
                    valid_th_cm.append(fit["thickness_m"] * 100.0)
                    valid_ncos.append(fit["normal_cos"])
            lm_out.append({
                "pid": rec["pid"],
                "grp": rec["grp"],
                "group": rec["group"],
                "dist_bin": _dist_bin_label(rec["closest_dist_m"]),
                "l0_abs_cm": l0_abs,
                "l0_sgn_cm": l0_sgn,
                "l0_th_cm": rec["plane_th_cm"],
                "has_valid_l2": len(valid_l2_abs) > 0,
                "n_obs_tried": len(chosen),
                "n_obs_valid": len(valid_l2_abs),
                "l2_abs_cm": float(np.median(valid_l2_abs)) if valid_l2_abs else None,
                "l2_sgn_cm": float(np.median(valid_l2_sgn)) if valid_l2_sgn else None,
                "l2_th_cm": float(np.median(valid_th_cm)) if valid_th_cm else None,
                "l2_norm_cos": float(np.median(valid_ncos)) if valid_ncos else None,
                "any_ambiguous": any(s == "ambiguous_surface" for s in obs_statuses),
            })

        def _agg(sub_all: list[dict[str, Any]], grp_label: str) -> dict[str, Any]:
            com = [x for x in sub_all if x["has_valid_l2"]]
            n_tot = len(sub_all)
            n_com = len(com)
            if n_com == 0:
                return {
                    "seq": seq, "stratum": stratum_name, "plane_group": grp_label,
                    "n_sampled_pid": n_tot, "common_pid": 0, "coverage": 0.0,
                    "l0_med_abs_cm": "", "l0_bias_cm": "", "l0_p90_abs_cm": "", "l0_th_med_cm": "",
                    "l2_med_abs_cm": "", "l2_bias_cm": "", "l2_p90_abs_cm": "", "l2_th_med_cm": "",
                    "delta_l2_minus_l0_med_cm": "", "paired_delta_med_cm": "",
                    "norm_cos_med": "", "n_ambiguous_pid": sum(x["any_ambiguous"] for x in sub_all),
                }
            l0_a = np.asarray([x["l0_abs_cm"] for x in com])
            l2_a = np.asarray([x["l2_abs_cm"] for x in com])
            l0_s = np.asarray([x["l0_sgn_cm"] for x in com])
            l2_s = np.asarray([x["l2_sgn_cm"] for x in com])
            return {
                "seq": seq,
                "stratum": stratum_name,
                "plane_group": grp_label,
                "n_sampled_pid": n_tot,
                "common_pid": n_com,
                "coverage": round(n_com / max(n_tot, 1), 4),
                "l0_med_abs_cm": round(float(np.median(l0_a)), 4),
                "l0_bias_cm": round(float(np.median(l0_s)), 4),
                "l0_p90_abs_cm": round(float(np.percentile(l0_a, 90)), 4),
                "l0_th_med_cm": round(float(np.median([x["l0_th_cm"] for x in com])), 4),
                "l2_med_abs_cm": round(float(np.median(l2_a)), 4),
                "l2_bias_cm": round(float(np.median(l2_s)), 4),
                "l2_p90_abs_cm": round(float(np.percentile(l2_a, 90)), 4),
                "l2_th_med_cm": round(float(np.median([x["l2_th_cm"] for x in com])), 4),
                "delta_l2_minus_l0_med_cm": round(float(np.median(l2_a) - np.median(l0_a)), 4),
                "paired_delta_med_cm": round(float(np.median(l2_a - l0_a)), 4),
                "norm_cos_med": round(float(np.median([x["l2_norm_cos"] for x in com])), 4),
                "n_ambiguous_pid": int(sum(x["any_ambiguous"] for x in sub_all)),
            }

        rows_out = [_agg(lm_out, "Overall")]
        for gname in ("Ground", "Wall_X", "Wall_Y"):
            sg = [x for x in lm_out if x["group"] == gname]
            if sg:
                rows_out.append(_agg(sg, gname))
        for bl, _, _ in DIST_BINS:
            sd = [x for x in lm_out if x["dist_bin"] == bl]
            if sd:
                rows_out.append(_agg(sd, f"dist:{bl}"))
        return rows_out, dict(status_counts)

    obs_rows_gen, sc_gen = _eval_stratum(general_sample, "general_stratified")
    obs_rows_all = list(obs_rows_gen)
    sc_wx = {}
    if focused_wallx:
        obs_rows_wx, sc_wx = _eval_stratum(focused_wallx, "focused_seq04_wallx")
        obs_rows_all.extend(obs_rows_wx)

    p2_summary = {
        "n_lm_with_tracks": len(lm_records),
        "n_scans_loaded": len(scan_trees),
        "max_l1_l0_diff_cm": max_l1_l0_diff_cm,
        "max_l1_l0_diff_cm_raw": max_l1_l0_diff_cm_raw,
        "x_gt_ortho_err": float(np.max(np.abs(X_gt[:3, :3].T @ X_gt[:3, :3] - np.eye(3)))),
        "general_status_counts": sc_gen,
        "focused_wallx_status_counts": sc_wx,
        "top_multi_bin_clusters": multi_bin_clusters[:5],
    }
    return dist_rows, obs_rows_all, p2_summary


# ---------------------------------------------------------------------------
# Root Cause Classification (Cases A-F)
# ---------------------------------------------------------------------------
def classify_root_causes(
    seq: str,
    t0_t: float,
    t1_t: float,
    t2_t: float,
    g1_med: float,
    decomp: dict[str, Any],
    p2_obs_rows: list[dict[str, Any]] | None,
) -> dict[str, str]:
    causes = []
    ev = []
    if t1_t >= 5.0:
        causes.append("A_measurement_bias")
        ev.append(f"T1(GT-fixed)={t1_t:.2f}cm")
    if abs(t2_t - t1_t) >= 2.0:
        causes.append("B_correspondence_instability")
        ev.append(f"|T2-T1|={abs(t2_t-t1_t):.2f}cm")
    if (t0_t - t2_t) >= 5.0:
        causes.append("C_init_or_convergence")
        ev.append(f"T0-T2={t0_t-t2_t:.2f}cm")
    if decomp["cond_tm"] > 20.0 or decomp["b0_is_deg"]:
        causes.append("D_weak_observability")
        ev.append(f"cond={decomp['cond_tm']:.1f},obs={decomp['obs_dim']}")
    if p2_obs_rows:
        ov = next((r for r in p2_obs_rows if r["stratum"] == "general_stratified" and r["plane_group"] == "Overall"), None)
        if ov and ov["common_pid"] > 0 and ov["paired_delta_med_cm"] != "":
            d = float(ov["paired_delta_med_cm"])
            if d < -0.5:
                causes.append("E_anchor_relative_geometry")
                ev.append(f"L2-L0={d:+.2f}cm")
            elif float(ov["l2_med_abs_cm"]) >= 5.0:
                causes.append("F_physical_surface_mismatch")
                ev.append(f"L2_med={ov['l2_med_abs_cm']}cm")
    if not causes:
        causes.append("minor_residual_below_5cm")
        ev.append(f"T0={t0_t:.2f},T1={t1_t:.2f},g1_med={g1_med:.2f}")
    primary = causes[0]
    secondary = causes[1] if len(causes) > 1 else "none"
    conf = "high" if (t1_t >= 5.0 or (t0_t - t2_t) >= 5.0) else "moderate"
    return {"seq": seq, "primary": primary, "secondary": secondary, "evidence": "; ".join(ev), "confidence": conf}


# ---------------------------------------------------------------------------
# Main Runner (All-11 Phase 1 + Seq 04/06 Phase 2)
# ---------------------------------------------------------------------------
def main() -> int:
    t_all0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    res_audit_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    gt_start_rows: list[dict[str, Any]] = []
    dist_rows_all: list[dict[str, Any]] = []
    obs_rows_all: list[dict[str, Any]] = []
    decomp_by_seq: dict[str, Any] = {}
    p2_summaries: dict[str, Any] = {}
    root_causes: list[dict[str, Any]] = []
    phase0_parity: dict[str, float] = {}

    for seq in ALL_SEQS:
        t0 = time.perf_counter()
        bundle = load_sequence_bundle(seq)
        meta = load_seq_base_meta(seq)
        items = bundle["items_all"]
        cl_per_win = bundle["cl_per_win"]
        X_gt = np.asarray(meta["X_gt"], dtype=np.float64)

        inits = json.loads((INITS_CACHE_DIR / f"seq_{seq}_inits.json").read_text(encoding="utf-8"))
        a5 = inits["conditions"]["A5_MULTI_HE_SURFACE_DT"]
        X_pre = np.asarray(a5["X_pre_4x4"], dtype=np.float64)
        X_c3 = np.asarray(a5["X_init_4x4"], dtype=np.float64)

        # Phase 0 baseline parity check on Seq 04 & 06
        if seq in PHASE2_SEQS:
            X_c3_repro, _ = solve_p2plane_robust(
                X_pre.copy(), items, cl_per_win,
                robust_method="R0_BASELINE", matcher="M0_LEGACY",
            )
            diff = float(np.max(np.abs(X_c3_repro - X_c3)))
            phase0_parity[seq] = diff
            if diff >= 1e-10:
                raise AssertionError(f"Phase 0 parity failed on Seq {seq}: max_abs_diff={diff:.3e}")

        # Phase 1A: G0 (final C3 corr at X_gt) & G1 (rematched at X_gt)
        corr_g0 = _collect_corr_with_meta(items, cl_per_win, X_c3, it_idx=5, is_fine=True, use_m3=True)
        corr_g1 = _collect_corr_with_meta(items, cl_per_win, X_gt, it_idx=5, is_fine=True, use_m3=True)
        p0_set = set(int(p) for p in corr_g0["pid_a"].tolist())
        p1_set = set(int(p) for p in corr_g1["pid_a"].tolist())
        common_pid = len(p0_set & p1_set)
        corr_chg_g0_g1 = 1.0 - (common_pid / max(len(p0_set | p1_set), 1))

        g1_ov_med = 0.0
        for g_lbl, corr in (("G0_at_GT", corr_g0), ("G1_GT_rematch", corr_g1)):
            N_al, _ = align_normals_by_cluster(corr["N_p"], corr["cid_a"])
            gh = compute_plane_residuals_and_jacobians(corr["P_c"], corr["C_p"], N_al, X_gt, f_scale=F_SCALE)
            g_t_rows = gh["J_t"] * gh["wr"][:, None]
            st_ov = _residual_stats(gh["r"], corr["pid_a"], corr["cid_a"], np.sum(g_t_rows, axis=0))
            if g_lbl == "G1_GT_rematch" and st_ov["abs_med_cm"] != "":
                g1_ov_med = float(st_ov["abs_med_cm"])
            res_audit_rows.append({
                "seq": seq, "corr_set": g_lbl, "plane_group": "Overall",
                **st_ov, "g0_g1_common_pid": common_pid, "g0_g1_change_rate": round(corr_chg_g0_g1, 4),
            })
            for gid, gname in GROUP_NAMES.items():
                mk = corr["G_id"] == gid
                st_g = _residual_stats(gh["r"][mk], corr["pid_a"][mk], corr["cid_a"][mk], np.sum(g_t_rows[mk], axis=0))
                res_audit_rows.append({
                    "seq": seq, "corr_set": g_lbl, "plane_group": gname,
                    **st_g, "g0_g1_common_pid": common_pid, "g0_g1_change_rate": round(corr_chg_g0_g1, 4),
                })

        # Phase 1B & 1D: Gradient / Hessian (G0 & G1) + group/cluster decomp (G1)
        gr0, _ = analyze_grad_hess_and_decomp(seq, "G0_at_GT", corr_g0, X_gt)
        gr1, decomp1 = analyze_grad_hess_and_decomp(seq, "G1_GT_rematch", corr_g1, X_gt)
        grad_rows.extend(gr0)
        grad_rows.extend(gr1)
        decomp_by_seq[seq] = decomp1

        # Phase 1C: T0 (cached C3), T1 (GT-start fixed G1), T2 (GT-start Fine rematch), T3 (GT-start full C->F)
        X_t0 = X_c3.copy()
        X_t1, d_t1 = _solve_fine_step_from_corr(X_gt, corr_g1)
        X_t2, d_t2 = _solve_fine_rematch_from_gt(X_gt, items, cl_per_win)
        X_t3, res_t3 = solve_p2plane_robust(
            X_gt.copy(), items, cl_per_win, robust_method="R0_BASELINE", matcher="M0_LEGACY",
        )
        tr_t3 = res_t3.get("iter_trace", [])
        t3_c_end = next((x for x in reversed(tr_t3) if x.get("stage", "").startswith("Coarse")), None)
        t3_coarse_t = None
        if t3_c_end and "X_after" in t3_c_end:
            t3_coarse_t = eval_pose_vs_gt(np.asarray(t3_c_end["X_after"]), X_gt)["t_cm"]

        e0 = eval_pose_vs_gt(X_t0, X_gt)
        e1 = eval_pose_vs_gt(X_t1, X_gt)
        e2 = eval_pose_vs_gt(X_t2, X_gt)
        e3 = eval_pose_vs_gt(X_t3, X_gt)

        v_pred_h0 = np.asarray(decomp1["dt_pred_h0_vec_cm"])
        v_pred_h1 = np.asarray(decomp1["dt_pred_h1_vec_cm"])
        v_act_t1 = (X_t1[:3, 3] - X_gt[:3, 3]) * 100.0
        v_t0 = (X_t0[:3, 3] - X_gt[:3, 3]) * 100.0
        v_t2 = (X_t2[:3, 3] - X_gt[:3, 3]) * 100.0

        gt_start_rows.append({
            "seq": seq,
            "t0_t_cm": round(e0["t_cm"], 4), "t0_r_deg": round(e0["r_deg"], 4),
            "t0_tx": round(e0["tx_cm"], 4), "t0_ty": round(e0["ty_cm"], 4), "t0_tz": round(e0["tz_cm"], 4),
            "t1_t_cm": round(e1["t_cm"], 4), "t1_r_deg": round(e1["r_deg"], 4),
            "t1_tx": round(e1["tx_cm"], 4), "t1_ty": round(e1["ty_cm"], 4), "t1_tz": round(e1["tz_cm"], 4),
            "t1_opt_ok": int(d_t1["opt_ok"]), "t1_opt_status": d_t1["opt_status"], "t1_obs_dim": d_t1["obs_dim"],
            "t2_t_cm": round(e2["t_cm"], 4), "t2_r_deg": round(e2["r_deg"], 4),
            "t2_tx": round(e2["tx_cm"], 4), "t2_ty": round(e2["ty_cm"], 4), "t2_tz": round(e2["tz_cm"], 4),
            "t2_opt_ok": int(d_t2.get("opt_ok", False)), "t2_corr_chg": round(d_t2.get("mean_corr_change_rate", 0.0), 4),
            "t3_coarse_t_cm": round(t3_coarse_t, 4) if t3_coarse_t is not None else "",
            "t3_t_cm": round(e3["t_cm"], 4), "t3_r_deg": round(e3["r_deg"], 4),
            "t3_tx": round(e3["tx_cm"], 4), "t3_ty": round(e3["ty_cm"], 4), "t3_tz": round(e3["tz_cm"], 4),
            "pred_h0_vs_t1_cos": round(_cos_sim(v_pred_h0, v_act_t1), 4) if _cos_sim(v_pred_h0, v_act_t1) is not None else "",
            "pred_h1_vs_t1_cos": round(_cos_sim(v_pred_h1, v_act_t1), 4) if _cos_sim(v_pred_h1, v_act_t1) is not None else "",
            "pred_h1_vs_t1_diff_cm": round(float(np.linalg.norm(v_pred_h1 - v_act_t1)), 4),
            "t0_vs_t1_cos": round(_cos_sim(v_t0, v_act_t1), 4) if _cos_sim(v_t0, v_act_t1) is not None else "",
            "t0_vs_t1_diff_cm": round(float(np.linalg.norm(v_t0 - v_act_t1)), 4),
            "t0_vs_t2_cos": round(_cos_sim(v_t0, v_t2), 4) if _cos_sim(v_t0, v_t2) is not None else "",
            "t0_vs_t2_diff_cm": round(float(np.linalg.norm(v_t0 - v_t2)), 4),
            "t1_vs_t2_diff_cm": round(float(np.linalg.norm(v_act_t1 - v_t2)), 4),
        })

        # Phase 2A & 2B (Seq 04 & 06 ONLY)
        p2_obs_seq = None
        if seq in PHASE2_SEQS:
            dr_s, or_s, p2_sum = run_phase2_for_seq(seq, bundle, X_gt, corr_g1)
            dist_rows_all.extend(dr_s)
            obs_rows_all.extend(or_s)
            p2_summaries[seq] = p2_sum
            p2_obs_seq = or_s
            if p2_sum["max_l1_l0_diff_cm"] >= 1e-10:
                raise AssertionError(f"L1 invariance failed on Seq {seq}: {p2_sum['max_l1_l0_diff_cm']:.3e}")

        rc = classify_root_causes(seq, e0["t_cm"], e1["t_cm"], e2["t_cm"], g1_ov_med, decomp1, p2_obs_seq)
        root_causes.append(rc)

        print(
            f"[Seq {seq}] ({time.perf_counter()-t0:.1f}s) G1_med={g1_ov_med:.2f}cm | "
            f"T0={e0['t_cm']:.2f} T1={e1['t_cm']:.2f} T2={e2['t_cm']:.2f} T3={e3['t_cm']:.2f}cm | "
            f"predH1={np.linalg.norm(v_pred_h1):.2f}cm cos={_cos_sim(v_pred_h1, v_act_t1) or 0:.3f} | "
            f"cause={rc['primary']}",
            flush=True,
        )

    # Write CSVs
    write_csv_rows(OUT_DIR / "gt_residual_audit.csv", list(res_audit_rows[0].keys()), res_audit_rows)
    write_csv_rows(OUT_DIR / "gt_gradient_prediction.csv", list(grad_rows[0].keys()), grad_rows)
    write_csv_rows(OUT_DIR / "gt_start_calibration.csv", list(gt_start_rows[0].keys()), gt_start_rows)
    write_csv_rows(OUT_DIR / "anchor_distance_bias.csv", list(dist_rows_all[0].keys()), dist_rows_all)
    write_csv_rows(OUT_DIR / "observation_local_comparison.csv", list(obs_rows_all[0].keys()), obs_rows_all)

    def _subset_agg(seqs_sub: tuple[str, ...]) -> dict[str, Any]:
        sub = [r for r in gt_start_rows if r["seq"] in seqs_sub]
        return {
            "n_seqs": len(sub),
            "T0_mean_t_cm": round(float(np.mean([r["t0_t_cm"] for r in sub])), 4),
            "T1_mean_t_cm": round(float(np.mean([r["t1_t_cm"] for r in sub])), 4),
            "T2_mean_t_cm": round(float(np.mean([r["t2_t_cm"] for r in sub])), 4),
            "T3_mean_t_cm": round(float(np.mean([r["t3_t_cm"] for r in sub])), 4),
            "T1_ge_5cm": int(sum(r["t1_t_cm"] >= 5.0 for r in sub)),
            "T2_ge_5cm": int(sum(r["t2_t_cm"] >= 5.0 for r in sub)),
            "T0_ge_5cm": int(sum(r["t0_t_cm"] >= 5.0 for r in sub)),
            "T1_mean_r_deg": round(float(np.mean([r["t1_r_deg"] for r in sub])), 4),
            "T2_mean_r_deg": round(float(np.mean([r["t2_r_deg"] for r in sub])), 4),
        }

    summary = {
        "experiment": EXPERIMENT_ID,
        "runtime_s": round(time.perf_counter() - t_all0, 3),
        "phase0_parity_max_abs_X_diff": phase0_parity,
        "solver_facts": {
            "matcher": "M0_LEGACY",
            "radii_m": list(RADII),
            "max_perp_gnd_m": list(MAX_PERP_GND),
            "max_perp_wall_m": list(MAX_PERP_WALL),
            "fine_start_it": FINE_START_IT,
            "robust_loss": "cauchy",
            "f_scale_m": F_SCALE,
            "eig_thresh": EIG_THRESH,
            "rot_eig_thresh": ROT_EIG_THRESH,
            "plane_group_weighting": "uniform (1.0)",
        },
        "caveats": {
            "g1_not_gt_corr": "G1 uses M0_LEGACY at X_GT and is still not perfect physical GT correspondence.",
            "gt_start_not_global_opt": "GT-start results are NOT global optima or theoretical lower bounds.",
            "h_is_irls_approx": "H = J^T W J is the robust Gauss-Newton / IRLS approximation.",
            "single_scan_vs_map": "L0-L2 difference mixes pose drift with single-scan vs map resolution/fitting differences.",
        },
        "subsets": {
            "All_11": _subset_agg(ALL_SEQS),
            "Non_Hwy_10": _subset_agg(tuple(s for s in ALL_SEQS if s != "01")),
            "Normal_9": _subset_agg(NORMAL_9),
        },
        "root_causes": root_causes,
        "phase1d_decomp": decomp_by_seq,
        "phase2_summaries": p2_summaries,
    }
    json.dumps(summary, allow_nan=False)
    write_json_atomic(OUT_DIR / "exp116_summary.json", summary)
    print(f"Wrote all EXP-116 deliverables to {OUT_DIR} in {summary['runtime_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
