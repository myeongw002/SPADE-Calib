#!/usr/bin/env python3
"""SPADE-EXP-115 Pilot: Segment-wise Metric Landmark and Extrinsic Joint Refinement.

Evaluates on KITTI Seq 04 and Seq 06 ONLY:
  - A0: Baseline E2_PGO_WIN (HE -> GndPre -> Surface C3 -> F384 DT)
  - A1: Joint Fixed Correspondence (C3 -> 60 inner LM iters, fixed corr, no PCA -> F384 DT)
  - A2: Joint Re-matching (C3 -> 30 inner LM -> update sfm_c + PCA + M0_LEGACY rematch -> 30 inner LM -> F384 DT)

Variables optimized:
  - Extrinsic X = T_camera_lidar (6 DoF left-tangent: R <- exp([dtheta]_x) R, t <- t + dt)
  - Unique metric SfM Landmarks P_j in their assigned window anchor camera frame (3 DoF each)

Variables fixed:
  - Camera intrinsics K, segment scales s_k = s_ref * alpha_k[seg], COLMAP camera poses,
    BALM2+PGO LiDAR poses & window planes, original 2D feature observations.

Strict compliance:
  - Zero edits to src/, prior results/*, or prior exp104..114 scripts.
  - Zero figures/PNG/PDF/NPZ.
  - GT is strictly post-hoc evaluation only.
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
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_normal_c2f_calib import attach_sfm_normals
from exp110_common import (
    MAX_PERP_GND,
    MAX_PERP_WALL,
    RADII,
    get_matcher_registry,
    load_sequence_bundle,
)
from exp114_common import (
    INITS_CACHE_DIR,
    RUNS_CACHE_DIR,
    eval_pose_vs_gt,
    load_seq_base_meta,
    pose_distance_se3,
    write_csv_rows,
    write_json_atomic,
)
from exp114_dt_runner import InMemoryBudgetDTCache, solve_dt_refine_inmem
from run_ba2_invdepth_calib import read_colmap_images_with_2d

# ---------------------------------------------------------------------------
# Frozen Pilot Parameters
# ---------------------------------------------------------------------------
EXPERIMENT_ID: str = "SPADE-EXP-115"
PILOT_SEQS: tuple[str, ...] = ("04", "06")
OUT_DIR = ROOT / "results/exp115_joint_lm_extrinsic_pilot_20261229"
COLMAP_ROOT = Path("/home/myungw00/PROJECT/pycolmap")

SIGMA_PX: float = 1.0           # Standard reprojection std dev (px)
CAUCHY_C_VIS: float = 2.0       # Visual Cauchy scale (transition ~2 px)
SIGMA_PLANE_BASE_M: float = 0.05  # Base plane noise (m) combined with BALM2 thickness
CAUCHY_C_PLN: float = 2.0       # Plane Cauchy scale (transition ~0.10 m at base sigma, matches F_SCALE=0.10)
PLANE_WEIGHT: float = 1.0       # Uniform plane factor weight w_j
MIN_DEPTH_M: float = 0.1        # Positive depth gate in observing camera frame
MIN_OBS_PER_LM: int = 2         # Minimum valid segment-local observations to optimize P_j

OUTER_ITERS: int = 2
INNER_ITERS_PER_OUTER: int = 30
LM_LAMBDA_INIT: float = 1e-3
LM_LAMBDA_DOWN: float = 0.3
LM_LAMBDA_UP: float = 5.0
LM_LAMBDA_MIN: float = 1e-9
LM_LAMBDA_MAX: float = 1e7
LM_COND_MAX: float = 1e10
LM_MIN_EIG: float = 1e-8

CONV_REL_COST: float = 1e-7
CONV_DX_T_M: float = 1e-5
CONV_DX_R_RAD: float = 1e-5
CONV_MED_DP_M: float = 1e-4

MATCH_IT: int = 5
MATCH_RAD: float = float(RADII[-1])          # 0.9 m
MATCH_MP_GND: float = float(MAX_PERP_GND[-1])  # 0.15 m
MATCH_MP_WALL: float = float(MAX_PERP_WALL[-1])  # 0.25 m


# ---------------------------------------------------------------------------
# SO(3) / SE(3) & Robust Loss Helpers
# ---------------------------------------------------------------------------
def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def so3_exp(w: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(w, dtype=np.float64)).as_matrix()


def apply_extrinsic_left_tangent(X: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Left-tangent update: R' = exp([dtheta]_x) @ R, t' = t + dt."""
    X_new = np.eye(4, dtype=np.float64)
    X_new[:3, :3] = so3_exp(xi[:3]) @ X[:3, :3]
    X_new[:3, 3] = X[:3, 3] + xi[3:6]
    return X_new


def cauchy_loss_and_weight(s: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (rho(s), w(s)=rho'(s)) for rho(s) = c^2 * log(1 + s / c^2)."""
    c2 = float(c * c)
    u = s / c2
    rho = c2 * np.log1p(u)
    w = 1.0 / (1.0 + u)
    return rho, w


# ---------------------------------------------------------------------------
# Data & Observation Construction (Unique PID Ownership, Segment-Local Obs)
# ---------------------------------------------------------------------------
def build_pid_ownership(items: list[dict[str, Any]]) -> dict[int, tuple[int, int]]:
    """Assign each unique PID to its closest-anchor window: pid -> (win_idx, local_idx)."""
    owner: dict[int, tuple[int, int, float]] = {}
    for wi, it in enumerate(items):
        pts = np.asarray(it["sfm_c"], dtype=np.float64)
        pids = np.asarray(it["sfm_pid"], dtype=np.int64)
        dists = np.linalg.norm(pts, axis=1)
        for li in range(len(pids)):
            pid = int(pids[li])
            d = float(dists[li])
            prev = owner.get(pid)
            if prev is None or d < prev[2]:
                owner[pid] = (wi, li, d)
    return {pid: (wi, li) for pid, (wi, li, _) in owner.items()}


def build_segment_obs_index(
    imgs: dict[int, dict[str, Any]],
    bounds: np.ndarray,
) -> list[dict[int, list[tuple[int, float, float]]]]:
    """For each segment k, map pid -> list of (fid, u, v) for fid in [bounds[k], bounds[k+1])."""
    n_segs = len(bounds) - 1
    seg_obs: list[dict[int, list[tuple[int, float, float]]]] = [{} for _ in range(n_segs)]
    b_arr = [int(b) for b in bounds]
    for fid, im in imgs.items():
        fid_i = int(fid)
        seg_k = -1
        for k in range(n_segs):
            if b_arr[k] <= fid_i < b_arr[k + 1]:
                seg_k = k
                break
        if seg_k < 0:
            continue
        pids = im["pid"]
        xys = im["xy"]
        valid = pids >= 0
        d = seg_obs[seg_k]
        for p, uv in zip(pids[valid], xys[valid]):
            d.setdefault(int(p), []).append((fid_i, float(uv[0]), float(uv[1])))
    return seg_obs


def collect_window_matches(
    items: list[dict[str, Any]],
    X: np.ndarray,
    owner: dict[int, tuple[int, int]],
    *,
    it_idx: int = MATCH_IT,
    rad: float = MATCH_RAD,
    mp_g: float = MATCH_MP_GND,
    mp_w: float = MATCH_MP_WALL,
    is_fine: bool = True,
    use_m3: bool = True,
) -> list[dict[str, Any]]:
    """Run existing M0_LEGACY across all windows and keep unique owner-assigned PID matches."""
    matcher_fn = get_matcher_registry()["M0_LEGACY"]
    rows: list[dict[str, Any]] = []
    seen_pid: set[int] = set()
    for wi, it in enumerate(items):
        m = matcher_fn(
            it,
            X,
            it=it_idx,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
            use_m3=use_m3,
        )
        sel_pid = m["sel_pid"]
        sel_pln = m["sel_pln"]
        sel_pts = m["sel_pts"]
        plane_c = it["plane_c"]
        plane_n = it["plane_n"]
        plane_grp = it["plane_grp"]
        plane_th = it["plane_th"]
        plane_vid = it.get("plane_voxel_id")
        for k in range(len(sel_pid)):
            pid = int(sel_pid[k])
            own = owner.get(pid)
            if own is None or own[0] != wi:
                # Non-owner duplicate across overlapping windows: skip to prevent double optimization
                continue
            if pid in seen_pid:
                continue
            seen_pid.add(pid)
            pl_i = int(sel_pln[k])
            th = float(plane_th[pl_i]) if plane_th is not None else 0.0
            sig_p = math.sqrt(SIGMA_PLANE_BASE_M ** 2 + max(th, 0.0) ** 2)
            rows.append({
                "pid": pid,
                "win_idx": wi,
                "local_idx": own[1],
                "seg": int(it["seg"]),
                "anchor_frame": int(it["anchor_frame"]),
                "plane_idx": pl_i,
                "plane_voxel_id": int(plane_vid[pl_i]) if plane_vid is not None else pl_i,
                "grp": int(plane_grp[pl_i]),
                "P0": np.asarray(it["sfm_c"][int(sel_pts[k])], dtype=np.float64).copy(),
                "q_L": np.asarray(plane_c[pl_i], dtype=np.float64).copy(),
                "n_L": np.asarray(plane_n[pl_i], dtype=np.float64).copy(),
                "plane_th": th,
                "sigma_plane": sig_p,
            })
    return rows


def build_joint_problem(
    matches: list[dict[str, Any]],
    items: list[dict[str, Any]],
    imgs: dict[int, dict[str, Any]],
    seg_obs: list[dict[int, list[tuple[int, float, float]]]],
    s_ref: float,
    alpha_k: np.ndarray,
    K: np.ndarray,
    *,
    P_override: dict[int, np.ndarray] | None = None,
    min_depth_m: float = MIN_DEPTH_M,
    min_obs: int = MIN_OBS_PER_LM,
) -> dict[str, Any]:
    """Build vectorized problem arrays for unique matched landmarks with >= min_obs valid obs."""
    rel_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_rel(seg_k: int, af: int, fid: int) -> tuple[np.ndarray, np.ndarray]:
        key = (seg_k, af, fid)
        val = rel_cache.get(key)
        if val is not None:
            return val
        im_a = imgs[af]
        im_i = imgs[fid]
        s_k = float(s_ref) * float(alpha_k[seg_k])
        R_ia = im_i["R_cw"] @ im_a["R_cw"].T
        t_ia = s_k * (im_i["t_cw"] - R_ia @ im_a["t_cw"])
        val = (R_ia, t_ia)
        rel_cache[key] = val
        return val

    lm_pids: list[int] = []
    lm_win: list[int] = []
    lm_lidx: list[int] = []
    lm_seg: list[int] = []
    lm_af: list[int] = []
    lm_grp: list[int] = []
    lm_pidx: list[int] = []
    lm_pvid: list[int] = []
    lm_obs_anchor: list[bool] = []
    lm_n_obs_total: list[int] = []
    lm_behind_anchor: list[bool] = []
    P_init_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    n_list: list[np.ndarray] = []
    sig_p_list: list[float] = []
    th_list: list[float] = []

    obs_lm_idx: list[int] = []
    obs_fid: list[int] = []
    obs_uv: list[tuple[float, float]] = []
    obs_R: list[np.ndarray] = []
    obs_t: list[np.ndarray] = []

    n_lt2_obs = 0
    n_missing_anchor_pose = 0
    n_obs_dropped_depth = 0
    n_lm_from_override = 0

    for m in matches:
        pid = int(m["pid"])
        seg_k = int(m["seg"])
        af = int(m["anchor_frame"])
        if af not in imgs:
            n_missing_anchor_pose += 1
            continue
        # Use persistent optimized XYZ if provided, otherwise existing metric P0
        if P_override is not None and pid in P_override:
            P_j = np.asarray(P_override[pid], dtype=np.float64).copy()
            n_lm_from_override += 1
        else:
            P_j = np.asarray(m["P0"], dtype=np.float64).copy()

        raw_obs = seg_obs[seg_k].get(pid, [])
        valid_obs: list[tuple[int, float, float, np.ndarray, np.ndarray]] = []
        obs_in_anchor = False
        for fid, u, v in raw_obs:
            if fid == af:
                obs_in_anchor = True
            R_ia, t_ia = _get_rel(seg_k, af, fid)
            P_ij = R_ia @ P_j + t_ia
            if P_ij[2] <= min_depth_m:
                n_obs_dropped_depth += 1
                continue
            valid_obs.append((fid, u, v, R_ia, t_ia))

        if len(valid_obs) < min_obs:
            n_lt2_obs += 1
            continue

        j_idx = len(lm_pids)
        lm_pids.append(pid)
        lm_win.append(int(m["win_idx"]))
        lm_lidx.append(int(m["local_idx"]))
        lm_seg.append(seg_k)
        lm_af.append(af)
        lm_grp.append(int(m["grp"]))
        lm_pidx.append(int(m["plane_idx"]))
        lm_pvid.append(int(m["plane_voxel_id"]))
        lm_obs_anchor.append(obs_in_anchor)
        lm_n_obs_total.append(len(valid_obs))
        lm_behind_anchor.append(bool(P_j[2] < 0.0))
        P_init_list.append(P_j)
        q_list.append(np.asarray(m["q_L"], dtype=np.float64))
        n_list.append(np.asarray(m["n_L"], dtype=np.float64))
        sig_p_list.append(float(m["sigma_plane"]))
        th_list.append(float(m["plane_th"]))

        for fid, u, v, R_ia, t_ia in valid_obs:
            obs_lm_idx.append(j_idx)
            obs_fid.append(fid)
            obs_uv.append((u, v))
            obs_R.append(R_ia)
            obs_t.append(t_ia)

    M = len(lm_pids)
    O = len(obs_lm_idx)
    P_arr = np.asarray(P_init_list, dtype=np.float64).reshape(M, 3) if M else np.zeros((0, 3))
    q_arr = np.asarray(q_list, dtype=np.float64).reshape(M, 3) if M else np.zeros((0, 3))
    n_arr = np.asarray(n_list, dtype=np.float64).reshape(M, 3) if M else np.zeros((0, 3))
    sig_p_arr = np.asarray(sig_p_list, dtype=np.float64) if M else np.zeros((0,))
    th_arr = np.asarray(th_list, dtype=np.float64) if M else np.zeros((0,))

    return {
        "M": M,
        "O": O,
        "K": np.asarray(K, dtype=np.float64),
        "pids": np.asarray(lm_pids, dtype=np.int64),
        "win_idx": np.asarray(lm_win, dtype=np.int32),
        "local_idx": np.asarray(lm_lidx, dtype=np.int32),
        "seg": np.asarray(lm_seg, dtype=np.int32),
        "anchor_frame": np.asarray(lm_af, dtype=np.int32),
        "grp": np.asarray(lm_grp, dtype=np.int32),
        "plane_idx": np.asarray(lm_pidx, dtype=np.int32),
        "plane_voxel_id": np.asarray(lm_pvid, dtype=np.int64),
        "obs_in_anchor": np.asarray(lm_obs_anchor, dtype=bool),
        "behind_anchor": np.asarray(lm_behind_anchor, dtype=bool),
        "n_obs_per_lm": np.asarray(lm_n_obs_total, dtype=np.int32),
        "P0": P_arr,
        "q_L": q_arr,
        "n_L": n_arr,
        "sigma_plane": sig_p_arr,
        "plane_th": th_arr,
        "w_plane": np.full(M, PLANE_WEIGHT, dtype=np.float64),
        "obs_lm_idx": np.asarray(obs_lm_idx, dtype=np.int32),
        "obs_fid": np.asarray(obs_fid, dtype=np.int32),
        "obs_uv": np.asarray(obs_uv, dtype=np.float64).reshape(O, 2) if O else np.zeros((0, 2)),
        "obs_R": np.asarray(obs_R, dtype=np.float64).reshape(O, 3, 3) if O else np.zeros((0, 3, 3)),
        "obs_t": np.asarray(obs_t, dtype=np.float64).reshape(O, 3) if O else np.zeros((0, 3)),
        "stats": {
            "n_matches_in": len(matches),
            "n_lm_opt": M,
            "n_obs_opt": O,
            "n_lm_lt2_obs": n_lt2_obs,
            "n_missing_anchor_pose": n_missing_anchor_pose,
            "n_obs_dropped_depth": n_obs_dropped_depth,
            "n_lm_from_override": n_lm_from_override,
            "n_obs_in_anchor": int(np.sum(lm_obs_anchor)) if M else 0,
            "n_not_obs_in_anchor": int(M - int(np.sum(lm_obs_anchor))) if M else 0,
            "n_behind_anchor_kept": int(np.sum(lm_behind_anchor)) if M else 0,
        },
    }


# ---------------------------------------------------------------------------
# Exact Vectorized Residuals, Jacobians, and Cost
# ---------------------------------------------------------------------------
def eval_residuals_and_cost(
    X: np.ndarray,
    P: np.ndarray,
    prob: dict[str, Any],
    *,
    sigma_px: float = SIGMA_PX,
    c_vis: float = CAUCHY_C_VIS,
    c_pln: float = CAUCHY_C_PLN,
    min_depth_m: float = MIN_DEPTH_M,
) -> dict[str, Any]:
    """Evaluate normalized visual & plane residuals and Cauchy robust cost."""
    K = prob["K"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    inv_sig_px = 1.0 / float(sigma_px)

    # Visual residuals
    lm_idx = prob["obs_lm_idx"]
    P_obs = P[lm_idx]
    P_ij = np.einsum("oij,oj->oi", prob["obs_R"], P_obs) + prob["obs_t"]
    z = P_ij[:, 2]
    all_pos_depth = bool(np.all(z > min_depth_m)) if len(z) else True
    z_safe = np.maximum(z, 1e-6)
    u_pred = fx * P_ij[:, 0] / z_safe + cx
    v_pred = fy * P_ij[:, 1] / z_safe + cy
    e_px = np.stack([u_pred - prob["obs_uv"][:, 0], v_pred - prob["obs_uv"][:, 1]], axis=1)
    r_vis = e_px * inv_sig_px
    s_vis = np.sum(r_vis * r_vis, axis=1)
    rho_vis, w_vis = cauchy_loss_and_weight(s_vis, c_vis)
    cost_vis = 0.5 * float(np.sum(rho_vis))

    # Plane residuals: r_j = n_j^T (R_X^T (P_j - t_X) - q_j) / sigma_plane_j
    R_X = X[:3, :3]
    t_X = X[:3, 3]
    d_j = P - t_X[None, :]
    P_L = d_j @ R_X
    r_pln_m = np.einsum("mi,mi->m", prob["n_L"], P_L - prob["q_L"])
    inv_sig_p = 1.0 / prob["sigma_plane"]
    r_pln = r_pln_m * inv_sig_p
    s_pln = r_pln * r_pln
    rho_pln, w_pln_rob = cauchy_loss_and_weight(s_pln, c_pln)
    w_pln = prob["w_plane"] * w_pln_rob
    cost_pln = 0.5 * float(np.sum(prob["w_plane"] * rho_pln))

    return {
        "all_pos_depth": all_pos_depth,
        "P_ij": P_ij,
        "e_px": e_px,
        "r_vis": r_vis,
        "w_vis": w_vis,
        "cost_vis": cost_vis,
        "d_j": d_j,
        "r_pln_m": r_pln_m,
        "r_pln": r_pln,
        "w_pln": w_pln,
        "cost_pln": cost_pln,
        "cost_total": cost_vis + cost_pln,
    }


def build_normal_equations(
    X: np.ndarray,
    P: np.ndarray,
    prob: dict[str, Any],
    ev: dict[str, Any],
    *,
    sigma_px: float = SIGMA_PX,
) -> dict[str, np.ndarray]:
    """Build exact vectorized block normal equations: H_XX, g_X, H_PP, g_P, H_XP.

    Extrinsic left tangent: R' = exp([dtheta]_x) @ R, t' = t + dt.
    Plane residual r = (1/sigma_p) * ((R n)^T (P - t) - n^T q):
      dr/ddtheta = (1/sigma_p) * ((R n) x (P - t))^T
      dr/ddt     = -(1/sigma_p) * (R n)^T
      dr/dP      = +(1/sigma_p) * (R n)^T
    """
    M = int(prob["M"])
    K = prob["K"]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    inv_sig_px = 1.0 / float(sigma_px)

    # 1. Visual contribution -> H_PP (M,3,3) and g_P (M,3)
    P_ij = ev["P_ij"]
    x, y, z = P_ij[:, 0], P_ij[:, 1], np.maximum(P_ij[:, 2], 1e-6)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    O = int(prob["O"])
    J_proj = np.zeros((O, 2, 3), dtype=np.float64)
    J_proj[:, 0, 0] = fx * inv_z * inv_sig_px
    J_proj[:, 0, 2] = -fx * x * inv_z2 * inv_sig_px
    J_proj[:, 1, 1] = fy * inv_z * inv_sig_px
    J_proj[:, 1, 2] = -fy * y * inv_z2 * inv_sig_px
    J_vis = np.einsum("oik,okj->oij", J_proj, prob["obs_R"])  # (O, 2, 3)

    w_vis = ev["w_vis"]
    r_vis = ev["r_vis"]
    wJ_vis = J_vis * w_vis[:, None, None]
    H_vis_obs = np.einsum("oik,oil->okl", wJ_vis, J_vis)  # (O, 3, 3)
    g_vis_obs = np.einsum("oik,oi->ok", wJ_vis, r_vis)    # (O, 3)

    H_PP = np.zeros((M, 3, 3), dtype=np.float64)
    g_P = np.zeros((M, 3), dtype=np.float64)
    lm_idx = prob["obs_lm_idx"]
    np.add.at(H_PP, lm_idx, H_vis_obs)
    np.add.at(g_P, lm_idx, g_vis_obs)

    # 2. Plane contribution -> H_XX (6,6), g_X (6,), H_XP (M,6,3), H_PP +=, g_P +=
    R_X = X[:3, :3]
    u_j = prob["n_L"] @ R_X.T  # (M, 3): R_X @ n_j
    d_j = ev["d_j"]            # (M, 3): P_j - t_X
    inv_sig_p = 1.0 / prob["sigma_plane"]

    J_th = np.cross(u_j, d_j) * inv_sig_p[:, None]  # (M, 3)
    J_t = -u_j * inv_sig_p[:, None]                 # (M, 3)
    J_X = np.concatenate([J_th, J_t], axis=1)       # (M, 6)
    J_P = u_j * inv_sig_p[:, None]                  # (M, 3)

    w_pln = ev["w_pln"]
    r_pln = ev["r_pln"]
    wJ_X = J_X * w_pln[:, None]
    wJ_P = J_P * w_pln[:, None]

    H_XX = wJ_X.T @ J_X
    g_X = wJ_X.T @ r_pln
    H_XP = np.einsum("mi,mj->mij", wJ_X, J_P)       # (M, 6, 3)
    H_PP += np.einsum("mi,mj->mij", wJ_P, J_P)
    g_P += wJ_P * r_pln[:, None]

    return {
        "H_XX": 0.5 * (H_XX + H_XX.T),
        "g_X": g_X,
        "H_PP": 0.5 * (H_PP + np.swapaxes(H_PP, -1, -2)),
        "g_P": g_P,
        "H_XP": H_XP,
    }


def compute_schur_step(
    neq: dict[str, np.ndarray],
    lam: float,
    *,
    cond_max: float = LM_COND_MAX,
    min_eig_thresh: float = LM_MIN_EIG,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute LM step (dX, dP) via Block Schur Complement without explicit inverse."""
    H_XX = neq["H_XX"]
    g_X = neq["g_X"]
    H_PP = neq["H_PP"]
    g_P = neq["g_P"]
    H_XP = neq["H_XP"]
    M = H_PP.shape[0]

    H_XX_d = H_XX + lam * np.eye(6, dtype=np.float64)
    H_PP_d = H_PP + lam * np.eye(3, dtype=np.float64)[None, :, :]

    if M == 0:
        dX = -np.linalg.solve(H_XX_d, g_X)
        return dX, np.zeros((0, 3)), {"n_degen_lm": 0, "max_cond_pp": 0.0, "min_eig_pp": None}

    eigs_pp = np.linalg.eigvalsh(H_PP_d)
    min_e = eigs_pp[:, 0]
    max_e = np.maximum(eigs_pp[:, -1], 1e-18)
    conds = max_e / np.maximum(np.abs(min_e), 1e-18)
    good = (min_e > min_eig_thresh) & (conds < cond_max) & np.all(np.isfinite(H_PP_d), axis=(1, 2))
    n_degen = int(M - int(np.sum(good)))

    dP = np.zeros((M, 3), dtype=np.float64)
    H_bar = H_XX_d.copy()
    g_bar = g_X.copy()

    if np.any(good):
        Hg = H_PP_d[good]                      # (Mg, 3, 3)
        gg = g_P[good]                         # (Mg, 3)
        HXPg = H_XP[good]                      # (Mg, 6, 3)
        HPXg = np.swapaxes(HXPg, -1, -2)       # (Mg, 3, 6)
        # Solve Hg @ [Y_X, y_g] = [HPXg, gg] in a single batched solve (no explicit inverse!)
        rhs = np.concatenate([HPXg, gg[:, :, None]], axis=2)  # (Mg, 3, 7)
        sol = np.linalg.solve(Hg, rhs)                        # (Mg, 3, 7)
        Y_X = sol[:, :, :6]                                   # (Mg, 3, 6)
        y_g = sol[:, :, 6]                                    # (Mg, 3)

        H_bar = H_bar - np.einsum("mik,mkj->ij", HXPg, Y_X)
        g_bar = g_bar - np.einsum("mik,mk->i", HXPg, y_g)
        H_bar = 0.5 * (H_bar + H_bar.T)

        try:
            dX = -np.linalg.solve(H_bar, g_bar)
        except np.linalg.LinAlgError:
            dX = -np.linalg.lstsq(H_bar, g_bar, rcond=None)[0]

        if not np.all(np.isfinite(dX)):
            dX = np.zeros(6, dtype=np.float64)
        dP[good] = -(y_g + np.einsum("mij,j->mi", Y_X, dX))
    else:
        try:
            dX = -np.linalg.solve(H_bar, g_bar)
        except np.linalg.LinAlgError:
            dX = -np.linalg.lstsq(H_bar, g_bar, rcond=None)[0]

    info = {
        "n_degen_lm": n_degen,
        "max_cond_pp": float(np.max(conds)) if len(conds) else 0.0,
        "min_eig_pp": float(np.min(min_e)) if len(min_e) else None,
    }
    return dX, dP, info


def compute_hessian_diagnostics(X: np.ndarray, P: np.ndarray, prob: dict[str, Any]) -> dict[str, Any]:
    """Compute fixed-LM H_XX, marginalized H_bar, and rotation-marginalized translation spectra."""
    ev = eval_residuals_and_cost(X, P, prob)
    neq = build_normal_equations(X, P, prob, ev)
    H_XX = neq["H_XX"]
    H_PP = neq["H_PP"]
    H_XP = neq["H_XP"]

    # Undamped Schur elimination (tiny ridge only for singular LM)
    M = H_PP.shape[0]
    if M > 0:
        eigs_pp = np.linalg.eigvalsh(H_PP)
        good = (eigs_pp[:, 0] > 1e-8) & (eigs_pp[:, -1] / np.maximum(eigs_pp[:, 0], 1e-18) < 1e10)
        if np.any(good):
            Y = np.linalg.solve(H_PP[good], np.swapaxes(H_XP[good], -1, -2))
            H_bar = 0.5 * ((H_XX - np.einsum("mik,mkj->ij", H_XP[good], Y)) + (H_XX - np.einsum("mik,mkj->ij", H_XP[good], Y)).T)
        else:
            H_bar = H_XX.copy()
    else:
        H_bar = H_XX.copy()

    def _rot_marg_trans(H6: np.ndarray) -> dict[str, Any]:
        H_rr = H6[:3, :3]
        H_rt = H6[:3, 3:6]
        H_tt = H6[3:6, 3:6]
        try:
            H_t_marg = H_tt - H_rt.T @ np.linalg.solve(H_rr + 1e-12 * np.eye(3), H_rt)
        except np.linalg.LinAlgError:
            H_t_marg = H_tt.copy()
        H_t_marg = 0.5 * (H_t_marg + H_t_marg.T)
        vals, vecs = np.linalg.eigh(H_t_marg)
        wvec = vecs[:, 0]
        dom_idx = int(np.argmax(np.abs(wvec)))
        return {
            "eigvals": [float(v) for v in vals],
            "lambda_min": float(vals[0]),
            "lambda_max": float(vals[-1]),
            "cond": float(vals[-1] / max(vals[0], 1e-18)),
            "weakest_dir": [float(x) for x in wvec],
            "weakest_axis": ("x", "y", "z")[dom_idx],
        }

    e6_xx = np.linalg.eigvalsh(H_XX)
    e6_bar = np.linalg.eigvalsh(H_bar)
    return {
        "H_XX_6x6": H_XX.tolist(),
        "H_bar_6x6": H_bar.tolist(),
        "H_XX_eigvals_6": [float(v) for v in e6_xx],
        "H_bar_eigvals_6": [float(v) for v in e6_bar],
        "H_XX_trans_rot_marg": _rot_marg_trans(H_XX),
        "H_bar_trans_rot_marg": _rot_marg_trans(H_bar),
    }


def solve_joint_schur_lm(
    X_init: np.ndarray,
    P_init: np.ndarray,
    prob: dict[str, Any],
    *,
    max_iters: int = INNER_ITERS_PER_OUTER,
    lambda_init: float = LM_LAMBDA_INIT,
    check_convergence: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run Block Schur-Complement Levenberg-Marquardt over (X, {P_j})."""
    t0 = time.perf_counter()
    X = np.asarray(X_init, dtype=np.float64).copy()
    P = np.asarray(P_init, dtype=np.float64).copy()

    ev0 = eval_residuals_and_cost(X, P, prob)
    ev_cur = ev0
    lam = float(lambda_init)
    n_accepted = 0
    n_rejected = 0
    n_degen_last = 0
    max_cond_pp_last = 0.0
    termination = "max_iter_reached"
    iters_run = 0
    trace: list[dict[str, Any]] = []

    for it in range(max_iters):
        iters_run = it + 1
        neq = build_normal_equations(X, P, prob, ev_cur)
        dX, dP, s_info = compute_schur_step(neq, lam)
        n_degen_last = int(s_info["n_degen_lm"])
        max_cond_pp_last = float(s_info["max_cond_pp"])

        X_cand = apply_extrinsic_left_tangent(X, dX)
        P_cand = P + dP
        ev_cand = eval_residuals_and_cost(X_cand, P_cand, prob)

        dX_t = float(np.linalg.norm(dX[3:6]))
        dX_r = float(np.linalg.norm(dX[:3]))
        dp_norms = np.linalg.norm(dP, axis=1) if len(dP) else np.zeros(1)
        med_dp = float(np.median(dp_norms))
        p90_dp = float(np.percentile(dp_norms, 90))

        accepted = (
            ev_cand["all_pos_depth"]
            and math.isfinite(ev_cand["cost_total"])
            and (ev_cand["cost_total"] < ev_cur["cost_total"])
        )
        if accepted:
            rel_drop = (ev_cur["cost_total"] - ev_cand["cost_total"]) / max(ev_cur["cost_total"], 1e-12)
            X = X_cand
            P = P_cand
            ev_cur = ev_cand
            n_accepted += 1
            lam = max(lam * LM_LAMBDA_DOWN, LM_LAMBDA_MIN)
            trace.append({
                "iter": it,
                "accepted": True,
                "lam": lam,
                "cost_vis": ev_cur["cost_vis"],
                "cost_pln": ev_cur["cost_pln"],
                "cost_total": ev_cur["cost_total"],
                "rel_drop": rel_drop,
                "dX_t_cm": dX_t * 100.0,
                "dX_r_deg": math.degrees(dX_r),
                "med_dp_cm": med_dp * 100.0,
                "n_degen_lm": n_degen_last,
            })
            if (
                check_convergence
                and rel_drop < CONV_REL_COST
                and dX_t < CONV_DX_T_M
                and dX_r < CONV_DX_R_RAD
                and med_dp < CONV_MED_DP_M
            ):
                termination = "converged"
                break
        else:
            n_rejected += 1
            lam = lam * LM_LAMBDA_UP
            trace.append({
                "iter": it,
                "accepted": False,
                "lam": lam,
                "cost_total": ev_cur["cost_total"],
                "cand_cost": ev_cand["cost_total"] if math.isfinite(ev_cand["cost_total"]) else None,
                "cand_pos_depth": bool(ev_cand["all_pos_depth"]),
                "dX_t_cm": dX_t * 100.0,
                "med_dp_cm": med_dp * 100.0,
                "n_degen_lm": n_degen_last,
            })
            if lam >= LM_LAMBDA_MAX:
                termination = "damping_saturated"
                break

    # Summary stats
    reproj_0 = np.linalg.norm(ev0["e_px"], axis=1) if len(ev0["e_px"]) else np.zeros(1)
    reproj_f = np.linalg.norm(ev_cur["e_px"], axis=1) if len(ev_cur["e_px"]) else np.zeros(1)
    pln_0 = np.abs(ev0["r_pln_m"]) if len(ev0["r_pln_m"]) else np.zeros(1)
    pln_f = np.abs(ev_cur["r_pln_m"]) if len(ev_cur["r_pln_m"]) else np.zeros(1)
    lm_disp = np.linalg.norm(P - P_init, axis=1) * 100.0 if len(P) else np.zeros(1)
    ext_disp = pose_distance_se3(X, X_init)

    hess = compute_hessian_diagnostics(X, P, prob)
    diag = {
        "runtime_s": round(time.perf_counter() - t0, 4),
        "iters_run": iters_run,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "termination": termination,
        "final_lambda": lam,
        "n_degen_lm_last": n_degen_last,
        "max_cond_pp_last": max_cond_pp_last,
        "cost_vis_before": ev0["cost_vis"],
        "cost_vis_after": ev_cur["cost_vis"],
        "cost_pln_before": ev0["cost_pln"],
        "cost_pln_after": ev_cur["cost_pln"],
        "cost_total_before": ev0["cost_total"],
        "cost_total_after": ev_cur["cost_total"],
        "reproj_med_before_px": float(np.median(reproj_0)),
        "reproj_p90_before_px": float(np.percentile(reproj_0, 90)),
        "reproj_med_after_px": float(np.median(reproj_f)),
        "reproj_p90_after_px": float(np.percentile(reproj_f, 90)),
        "plane_abs_med_before_cm": float(np.median(pln_0) * 100.0),
        "plane_abs_p90_before_cm": float(np.percentile(pln_0, 90) * 100.0),
        "plane_abs_med_after_cm": float(np.median(pln_f) * 100.0),
        "plane_abs_p90_after_cm": float(np.percentile(pln_f, 90) * 100.0),
        "lm_disp_med_cm": float(np.median(lm_disp)),
        "lm_disp_p90_cm": float(np.percentile(lm_disp, 90)),
        "lm_disp_max_cm": float(np.max(lm_disp)),
        "ext_disp_t_cm": float(ext_disp["dT_cm"]),
        "ext_disp_r_deg": float(ext_disp["dR_deg"]),
        "hessian": hess,
        "trace_tail": trace[-5:],
    }
    return X, P, diag


# ---------------------------------------------------------------------------
# PCA Normal Update & Correspondence Comparison
# ---------------------------------------------------------------------------
def clone_items_with_updated_landmarks(
    items: list[dict[str, Any]],
    pid_to_xyz: dict[int, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Copy items (keeping LiDAR geometry intact), update sfm_c for PIDs, recompute PCA normals."""
    new_items: list[dict[str, Any]] = []
    n_updated = 0
    for it in items:
        nit = dict(it)
        pts = np.asarray(it["sfm_c"], dtype=np.float64).copy()
        pids = np.asarray(it["sfm_pid"], dtype=np.int64)
        for li in range(len(pids)):
            pid = int(pids[li])
            if pid in pid_to_xyz:
                pts[li] = pid_to_xyz[pid]
                n_updated += 1
        nit["sfm_c"] = pts
        new_items.append(nit)

    old_has_n = [np.asarray(it["sfm_has_n"], dtype=bool) for it in items]
    attach_sfm_normals(new_items)
    p2np = 0
    np2p = 0
    for oh, nit in zip(old_has_n, new_items):
        nh = np.asarray(nit["sfm_has_n"], dtype=bool)
        p2np += int(np.sum(oh & (~nh)))
        np2p += int(np.sum((~oh) & nh))
    return new_items, {"n_sfm_c_updated": n_updated, "p_to_np": p2np, "np_to_p": np2p}


def compare_matches(prev: list[dict[str, Any]], curr: list[dict[str, Any]]) -> dict[str, int]:
    pmap = {int(m["pid"]): (int(m["win_idx"]), int(m["plane_idx"]), int(m["plane_voxel_id"])) for m in prev}
    cmap = {int(m["pid"]): (int(m["win_idx"]), int(m["plane_idx"]), int(m["plane_voxel_id"])) for m in curr}
    retained = set(pmap.keys()) & set(cmap.keys())
    changed = sum(1 for p in retained if pmap[p] != cmap[p])
    grp_c = {0: 0, 1: 0, 2: 0}
    for m in curr:
        g = int(m["grp"])
        if g in grp_c:
            grp_c[g] += 1
    return {
        "n_match": len(curr),
        "n_ground": grp_c[0],
        "n_wall_x": grp_c[1],
        "n_wall_y": grp_c[2],
        "pid_retained": len(retained),
        "pid_dropped": len(pmap) - len(retained),
        "pid_added": len(cmap) - len(retained),
        "plane_changed": changed,
    }


def wallx_audit(
    prob: dict[str, Any],
    P_before: np.ndarray,
    P_after: np.ndarray,
    X_before: np.ndarray,
    X_after: np.ndarray,
    X_gt: np.ndarray,
    matches_all_wallx_count: int,
    matches_wallx_obs_in_anchor: int,
) -> dict[str, Any]:
    """Post-hoc GT-diagnostic audit strictly for active Wall_X (grp==1) landmarks."""
    mask = prob["grp"] == 1
    n_wx = int(np.sum(mask))
    if n_wx == 0:
        return {"n_wall_x_opt": 0}

    R_gt = X_gt[:3, :3]
    t_gt = X_gt[:3, 3]
    n_l = prob["n_L"][mask]
    q_l = prob["q_L"][mask]
    P0 = P_before[mask]
    P1 = P_after[mask]

    # Signed GT plane residual: n^T (R_gt^T (P - t_gt) - q)
    r_gt_before = np.einsum("mi,mi->m", n_l, (P0 - t_gt[None, :]) @ R_gt - q_l) * 100.0
    r_gt_after = np.einsum("mi,mi->m", n_l, (P1 - t_gt[None, :]) @ R_gt - q_l) * 100.0
    disp = np.linalg.norm(P1 - P0, axis=1) * 100.0

    # Visual reproj strictly for Wall_X observations
    ev0 = eval_residuals_and_cost(X_before, P_before, prob)
    ev1 = eval_residuals_and_cost(X_after, P_after, prob)
    omask = mask[prob["obs_lm_idx"]]
    vis0 = np.linalg.norm(ev0["e_px"][omask], axis=1) if np.any(omask) else np.zeros(1)
    vis1 = np.linalg.norm(ev1["e_px"][omask], axis=1) if np.any(omask) else np.zeros(1)

    eb = eval_pose_vs_gt(X_before, X_gt)
    ea = eval_pose_vs_gt(X_after, X_gt)
    n_obs_a = int(np.sum(prob["obs_in_anchor"][mask]))
    return {
        "n_wall_x_matched_total": int(matches_all_wallx_count),
        "n_wall_x_opt": n_wx,
        "n_obs_in_anchor": n_obs_a,
        "frac_obs_in_anchor": round(n_obs_a / n_wx, 4),
        "frac_excluded_by_j5_anchor_req": round(1.0 - n_obs_a / n_wx, 4),
        "n_wall_x_behind_anchor": int(np.sum(prob["behind_anchor"][mask])),
        "lm_disp_med_cm": round(float(np.median(disp)), 4),
        "lm_disp_p90_cm": round(float(np.percentile(disp, 90)), 4),
        "gt_plane_res_before_med_cm": round(float(np.median(r_gt_before)), 4),
        "gt_plane_res_before_abs_med_cm": round(float(np.median(np.abs(r_gt_before))), 4),
        "gt_plane_res_after_med_cm": round(float(np.median(r_gt_after)), 4),
        "gt_plane_res_after_abs_med_cm": round(float(np.median(np.abs(r_gt_after))), 4),
        "wall_x_vis_reproj_before_med_px": round(float(np.median(vis0)), 4),
        "wall_x_vis_reproj_after_med_px": round(float(np.median(vis1)), 4),
        "ext_tz_before_cm": round(float(eb["tz_cm"]), 4),
        "ext_tz_after_cm": round(float(ea["tz_cm"]), 4),
        "ext_tz_delta_cm": round(float(ea["tz_cm"] - eb["tz_cm"]), 4),
        "ext_t_before_cm": round(float(eb["t_cm"]), 4),
        "ext_t_after_cm": round(float(ea["t_cm"]), 4),
        "all_wall_x_obs_in_anchor_pre_filter": int(matches_wallx_obs_in_anchor),
    }


# ---------------------------------------------------------------------------
# Per-Sequence Pilot Runner (A0, A1, A2)
# ---------------------------------------------------------------------------
def run_seq_pilot(seq: str) -> dict[str, Any]:
    seq_s = str(seq).zfill(2)
    t_seq0 = time.perf_counter()

    # Load existing caches (no GLIM/COLMAP/BALM2/PGO re-run)
    bundle = load_sequence_bundle(seq_s)
    meta = load_seq_base_meta(seq_s)
    X_gt = np.asarray(meta["X_gt"], dtype=np.float64)
    K = np.asarray(meta["K"], dtype=np.float64)
    items_all = bundle["items_all"]
    bounds = bundle["bounds"]
    s_ref = float(bundle["s_ref"])
    alpha_k = np.asarray(bundle["alpha_k"], dtype=np.float64)

    inits_p = INITS_CACHE_DIR / f"seq_{seq_s}_inits.json"
    inits_raw = json.loads(inits_p.read_text(encoding="utf-8"))
    a5_init = inits_raw["conditions"]["A5_MULTI_HE_SURFACE_DT"]
    X_he = np.asarray(a5_init["X_he_4x4"], dtype=np.float64)
    X_pre = np.asarray(a5_init["X_pre_4x4"], dtype=np.float64)
    X_c3 = np.asarray(a5_init["X_init_4x4"], dtype=np.float64)

    # Reference A0 DT F384 I2 from EXP-114 (exact 0.0 parity vs EXP-113C)
    ref114 = json.loads((RUNS_CACHE_DIR / f"seq_{seq_s}_114a_f384.json").read_text(encoding="utf-8"))
    r_a5 = ref114["runs"]["A5_MULTI_HE_SURFACE_DT"]
    if r_a5.get("alias_of"):
        r_a5 = ref114["runs"][r_a5["alias_of"]]
    X_dt_a0_ref = np.asarray(r_a5["I2"]["X_after_4x4"], dtype=np.float64)

    # Load COLMAP 2D observations (read-only)
    col_dir = COLMAP_ROOT / f"output_kitti{seq_s}_ov5/sparse/0"
    imgs = read_colmap_images_with_2d(col_dir / "images.bin")
    seg_obs = build_segment_obs_index(imgs, bounds)
    owner = build_pid_ownership(items_all)

    # Initial M0_LEGACY matches at X_c3
    m0 = collect_window_matches(items_all, X_c3, owner)
    m0_cmp = compare_matches(m0, m0)
    prob0 = build_joint_problem(m0, items_all, imgs, seg_obs, s_ref, alpha_k, K)

    # Shared Outer-0 Joint Optimization (30 inner LM iters)
    X_o0, P_o0, diag_o0 = solve_joint_schur_lm(X_c3, prob0["P0"], prob0, max_iters=INNER_ITERS_PER_OUTER)
    pid_to_P_o0 = {int(prob0["pids"][i]): P_o0[i].copy() for i in range(prob0["M"])}

    # --- A1: Fixed correspondence, continue 30 more inner LM iters (total = 60) ---
    X_a1, P_a1, diag_a1_tail = solve_joint_schur_lm(X_o0, P_o0, prob0, max_iters=INNER_ITERS_PER_OUTER)
    diag_a1_tail["shared_outer0_runtime_s"] = diag_o0["runtime_s"]
    diag_a1_tail["total_joint_runtime_s"] = round(diag_o0["runtime_s"] + diag_a1_tail["runtime_s"], 4)
    diag_a1_tail["total_iters_run"] = diag_o0["iters_run"] + diag_a1_tail["iters_run"]
    diag_a1_tail["total_n_accepted"] = diag_o0["n_accepted"] + diag_a1_tail["n_accepted"]
    diag_a1_tail["total_n_rejected"] = diag_o0["n_rejected"] + diag_a1_tail["n_rejected"]
    # Cumulative LM disp & reproj vs original P0 / X_c3
    ev_a1_0 = eval_residuals_and_cost(X_c3, prob0["P0"], prob0)
    ev_a1_f = eval_residuals_and_cost(X_a1, P_a1, prob0)
    a1_disp = np.linalg.norm(P_a1 - prob0["P0"], axis=1) * 100.0
    diag_a1_tail["cum_reproj_before_med_px"] = float(np.median(np.linalg.norm(ev_a1_0["e_px"], axis=1)))
    diag_a1_tail["cum_reproj_after_med_px"] = float(np.median(np.linalg.norm(ev_a1_f["e_px"], axis=1)))
    diag_a1_tail["cum_plane_abs_before_med_cm"] = float(np.median(np.abs(ev_a1_0["r_pln_m"])) * 100.0)
    diag_a1_tail["cum_plane_abs_after_med_cm"] = float(np.median(np.abs(ev_a1_f["r_pln_m"])) * 100.0)
    diag_a1_tail["cum_lm_disp_med_cm"] = float(np.median(a1_disp))
    diag_a1_tail["cum_lm_disp_p90_cm"] = float(np.percentile(a1_disp, 90))
    diag_a1_tail["cum_cost_vis_before"] = ev_a1_0["cost_vis"]
    diag_a1_tail["cum_cost_vis_after"] = ev_a1_f["cost_vis"]
    diag_a1_tail["cum_cost_pln_before"] = ev_a1_0["cost_pln"]
    diag_a1_tail["cum_cost_pln_after"] = ev_a1_f["cost_pln"]

    # --- A2: Update sfm_c with P_o0, recompute PCA normals, rematch M0_LEGACY, Outer-1 (30 iters) ---
    items_a2, pca_stats = clone_items_with_updated_landmarks(items_all, pid_to_P_o0)
    m1 = collect_window_matches(items_a2, X_o0, owner)
    m1_cmp = compare_matches(m0, m1)
    prob1 = build_joint_problem(m1, items_a2, imgs, seg_obs, s_ref, alpha_k, K, P_override=pid_to_P_o0)
    X_a2, P_a2, diag_a2_o1 = solve_joint_schur_lm(X_o0, prob1["P0"], prob1, max_iters=INNER_ITERS_PER_OUTER)
    diag_a2_o1["shared_outer0_runtime_s"] = diag_o0["runtime_s"]
    diag_a2_o1["total_joint_runtime_s"] = round(diag_o0["runtime_s"] + diag_a2_o1["runtime_s"], 4)
    diag_a2_o1["total_iters_run"] = diag_o0["iters_run"] + diag_a2_o1["iters_run"]
    diag_a2_o1["total_n_accepted"] = diag_o0["n_accepted"] + diag_a2_o1["n_accepted"]
    diag_a2_o1["total_n_rejected"] = diag_o0["n_rejected"] + diag_a2_o1["n_rejected"]

    # --- Identical F384 DT evaluation for A0, A1, A2 ---
    dt_cache = InMemoryBudgetDTCache(seq_s, "F384", workers=4, img_dir=meta["img_dir"])
    X_dt_a0, rec_dt_a0 = solve_dt_refine_inmem(X_c3, dt_cache, K, X_gt)
    X_dt_a1, rec_dt_a1 = solve_dt_refine_inmem(X_a1, dt_cache, K, X_gt)
    X_dt_a2, rec_dt_a2 = solve_dt_refine_inmem(X_a2, dt_cache, K, X_gt)

    a0_parity_dx = float(np.max(np.abs(X_dt_a0 - X_dt_a0_ref)))
    if a0_parity_dx >= 1e-10:
        raise AssertionError(f"Seq {seq_s}: A0 DT parity failed vs EXP-114 (max_abs_diff={a0_parity_dx:.3e})")

    # Wall_X focused audit (for both seqs; highlighted in report for Seq 04)
    n_wx_all = m0_cmp["n_wall_x"]
    n_wx_obs_a_all = sum(1 for m in m0 if m["grp"] == 1 and any(f == m["anchor_frame"] for f, _, _ in seg_obs[m["seg"]].get(m["pid"], [])))
    wx_a1 = wallx_audit(prob0, prob0["P0"], P_a1, X_c3, X_a1, X_gt, n_wx_all, n_wx_obs_a_all)

    # Evaluations
    ev_he = eval_pose_vs_gt(X_he, X_gt)
    ev_pre = eval_pose_vs_gt(X_pre, X_gt)
    ev_c3 = eval_pose_vs_gt(X_c3, X_gt)
    ev_j_a1 = eval_pose_vs_gt(X_a1, X_gt)
    ev_j_a2 = eval_pose_vs_gt(X_a2, X_gt)
    ev_dt_a0 = eval_pose_vs_gt(X_dt_a0, X_gt)
    ev_dt_a1 = eval_pose_vs_gt(X_dt_a1, X_gt)
    ev_dt_a2 = eval_pose_vs_gt(X_dt_a2, X_gt)

    return {
        "seq": seq_s,
        "a0_parity_max_abs_X_diff": a0_parity_dx,
        "total_seq_runtime_s": round(time.perf_counter() - t_seq0, 3),
        "stage_evals": {
            "HE": ev_he,
            "GndPre": ev_pre,
            "C3": ev_c3,
            "Outer0_Joint": eval_pose_vs_gt(X_o0, X_gt),
        },
        "A0": {
            "joint_eval": ev_c3,
            "dt_eval": ev_dt_a0,
            "dt_runtime_s": rec_dt_a0["dt_opt_total_s"],
            "dt_i2_status": rec_dt_a0["I2"]["opt_status"] if rec_dt_a0.get("I2") else None,
            "match_stats": m0_cmp,
            "prob_stats": prob0["stats"],
        },
        "A1": {
            "joint_eval": ev_j_a1,
            "dt_eval": ev_dt_a1,
            "dt_runtime_s": rec_dt_a1["dt_opt_total_s"],
            "dt_i2_status": rec_dt_a1["I2"]["opt_status"] if rec_dt_a1.get("I2") else None,
            "joint_diag": diag_a1_tail,
            "outer0_diag": diag_o0,
            "match_stats": m0_cmp,
            "prob_stats": prob0["stats"],
        },
        "A2": {
            "joint_eval": ev_j_a2,
            "dt_eval": ev_dt_a2,
            "dt_runtime_s": rec_dt_a2["dt_opt_total_s"],
            "dt_i2_status": rec_dt_a2["I2"]["opt_status"] if rec_dt_a2.get("I2") else None,
            "joint_diag": diag_a2_o1,
            "outer0_diag": diag_o0,
            "pca_stats": pca_stats,
            "match_stats_outer0": m0_cmp,
            "match_stats_outer1": m1_cmp,
            "prob_stats_outer1": prob1["stats"],
        },
        "wall_x_audit_a1": wx_a1,
        "scales": {
            "s_ref": s_ref,
            "alpha_k": [float(a) for a in alpha_k],
            "bounds": [int(b) for b in bounds],
        },
    }


def write_outputs(results: list[dict[str, Any]], out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. calibration_results.csv (Table 1 + signed tx, ty, tz)
    cal_fields = [
        "seq", "method",
        "he_t_cm", "he_r_deg", "gndpre_t_cm", "gndpre_r_deg",
        "c3_t_cm", "c3_r_deg", "c3_tx_cm", "c3_ty_cm", "c3_tz_cm",
        "joint_t_cm", "joint_r_deg", "joint_tx_cm", "joint_ty_cm", "joint_tz_cm",
        "dt_t_cm", "dt_r_deg", "dt_tx_cm", "dt_ty_cm", "dt_tz_cm",
        "joint_runtime_s", "dt_runtime_s", "dt_i2_status", "a0_parity_dx",
    ]
    cal_rows: list[dict[str, Any]] = []
    for res in results:
        se = res["stage_evals"]
        for m in ("A0", "A1", "A2"):
            mr = res[m]
            je = mr["joint_eval"]
            de = mr["dt_eval"]
            jrt = 0.0 if m == "A0" else mr["joint_diag"]["total_joint_runtime_s"]
            cal_rows.append({
                "seq": res["seq"],
                "method": m,
                "he_t_cm": round(se["HE"]["t_cm"], 6),
                "he_r_deg": round(se["HE"]["r_deg"], 6),
                "gndpre_t_cm": round(se["GndPre"]["t_cm"], 6),
                "gndpre_r_deg": round(se["GndPre"]["r_deg"], 6),
                "c3_t_cm": round(se["C3"]["t_cm"], 6),
                "c3_r_deg": round(se["C3"]["r_deg"], 6),
                "c3_tx_cm": round(se["C3"]["tx_cm"], 6),
                "c3_ty_cm": round(se["C3"]["ty_cm"], 6),
                "c3_tz_cm": round(se["C3"]["tz_cm"], 6),
                "joint_t_cm": round(je["t_cm"], 6),
                "joint_r_deg": round(je["r_deg"], 6),
                "joint_tx_cm": round(je["tx_cm"], 6),
                "joint_ty_cm": round(je["ty_cm"], 6),
                "joint_tz_cm": round(je["tz_cm"], 6),
                "dt_t_cm": round(de["t_cm"], 6),
                "dt_r_deg": round(de["r_deg"], 6),
                "dt_tx_cm": round(de["tx_cm"], 6),
                "dt_ty_cm": round(de["ty_cm"], 6),
                "dt_tz_cm": round(de["tz_cm"], 6),
                "joint_runtime_s": round(jrt, 4),
                "dt_runtime_s": round(mr["dt_runtime_s"], 4),
                "dt_i2_status": mr["dt_i2_status"],
                "a0_parity_dx": res["a0_parity_max_abs_X_diff"],
            })
    write_csv_rows(out_dir / "calibration_results.csv", cal_fields, cal_rows)

    # 2. landmark_and_correspondence.csv (Tables 2 & 3)
    lm_fields = [
        "seq", "method", "n_lm", "n_obs", "n_lm_lt2_obs",
        "n_obs_in_anchor", "n_not_obs_in_anchor", "n_behind_anchor_kept",
        "reproj_before_med_px", "reproj_after_med_px",
        "plane_abs_before_med_cm", "plane_abs_after_med_cm",
        "lm_disp_med_cm", "lm_disp_p90_cm", "p_to_np", "np_to_p",
        "n_match", "n_ground", "n_wall_x", "n_wall_y",
        "pid_retained", "pid_dropped", "pid_added", "plane_changed",
    ]
    lm_rows: list[dict[str, Any]] = []
    for res in results:
        # A0
        ps0 = res["A0"]["prob_stats"]
        ms0 = res["A0"]["match_stats"]
        lm_rows.append({
            "seq": res["seq"], "method": "A0",
            "n_lm": ps0["n_lm_opt"], "n_obs": ps0["n_obs_opt"], "n_lm_lt2_obs": ps0["n_lm_lt2_obs"],
            "n_obs_in_anchor": ps0["n_obs_in_anchor"], "n_not_obs_in_anchor": ps0["n_not_obs_in_anchor"],
            "n_behind_anchor_kept": ps0["n_behind_anchor_kept"],
            "reproj_before_med_px": "", "reproj_after_med_px": "",
            "plane_abs_before_med_cm": "", "plane_abs_after_med_cm": "",
            "lm_disp_med_cm": 0.0, "lm_disp_p90_cm": 0.0, "p_to_np": 0, "np_to_p": 0,
            "n_match": ms0["n_match"], "n_ground": ms0["n_ground"],
            "n_wall_x": ms0["n_wall_x"], "n_wall_y": ms0["n_wall_y"],
            "pid_retained": ms0["n_match"], "pid_dropped": 0, "pid_added": 0, "plane_changed": 0,
        })
        # A1
        d1 = res["A1"]["joint_diag"]
        lm_rows.append({
            "seq": res["seq"], "method": "A1",
            "n_lm": ps0["n_lm_opt"], "n_obs": ps0["n_obs_opt"], "n_lm_lt2_obs": ps0["n_lm_lt2_obs"],
            "n_obs_in_anchor": ps0["n_obs_in_anchor"], "n_not_obs_in_anchor": ps0["n_not_obs_in_anchor"],
            "n_behind_anchor_kept": ps0["n_behind_anchor_kept"],
            "reproj_before_med_px": round(d1["cum_reproj_before_med_px"], 4),
            "reproj_after_med_px": round(d1["cum_reproj_after_med_px"], 4),
            "plane_abs_before_med_cm": round(d1["cum_plane_abs_before_med_cm"], 4),
            "plane_abs_after_med_cm": round(d1["cum_plane_abs_after_med_cm"], 4),
            "lm_disp_med_cm": round(d1["cum_lm_disp_med_cm"], 4),
            "lm_disp_p90_cm": round(d1["cum_lm_disp_p90_cm"], 4),
            "p_to_np": 0, "np_to_p": 0,
            "n_match": ms0["n_match"], "n_ground": ms0["n_ground"],
            "n_wall_x": ms0["n_wall_x"], "n_wall_y": ms0["n_wall_y"],
            "pid_retained": ms0["n_match"], "pid_dropped": 0, "pid_added": 0, "plane_changed": 0,
        })
        # A2 (Outer-1 post-rematch)
        ps1 = res["A2"]["prob_stats_outer1"]
        ms1 = res["A2"]["match_stats_outer1"]
        pca = res["A2"]["pca_stats"]
        d2 = res["A2"]["joint_diag"]
        lm_rows.append({
            "seq": res["seq"], "method": "A2",
            "n_lm": ps1["n_lm_opt"], "n_obs": ps1["n_obs_opt"], "n_lm_lt2_obs": ps1["n_lm_lt2_obs"],
            "n_obs_in_anchor": ps1["n_obs_in_anchor"], "n_not_obs_in_anchor": ps1["n_not_obs_in_anchor"],
            "n_behind_anchor_kept": ps1["n_behind_anchor_kept"],
            "reproj_before_med_px": round(d2["reproj_med_before_px"], 4),
            "reproj_after_med_px": round(d2["reproj_med_after_px"], 4),
            "plane_abs_before_med_cm": round(d2["plane_abs_med_before_cm"], 4),
            "plane_abs_after_med_cm": round(d2["plane_abs_med_after_cm"], 4),
            "lm_disp_med_cm": round(d2["lm_disp_med_cm"], 4),
            "lm_disp_p90_cm": round(d2["lm_disp_p90_cm"], 4),
            "p_to_np": pca["p_to_np"], "np_to_p": pca["np_to_p"],
            "n_match": ms1["n_match"], "n_ground": ms1["n_ground"],
            "n_wall_x": ms1["n_wall_x"], "n_wall_y": ms1["n_wall_y"],
            "pid_retained": ms1["pid_retained"], "pid_dropped": ms1["pid_dropped"],
            "pid_added": ms1["pid_added"], "plane_changed": ms1["plane_changed"],
        })
    write_csv_rows(out_dir / "landmark_and_correspondence.csv", lm_fields, lm_rows)

    # 3. optimization_summary.json (strict RFC 8259)
    summary = {
        "experiment": EXPERIMENT_ID,
        "parameters": {
            "seqs": list(PILOT_SEQS),
            "sigma_px": SIGMA_PX,
            "cauchy_c_vis": CAUCHY_C_VIS,
            "sigma_plane_base_m": SIGMA_PLANE_BASE_M,
            "cauchy_c_pln": CAUCHY_C_PLN,
            "plane_weight": PLANE_WEIGHT,
            "min_depth_m": MIN_DEPTH_M,
            "min_obs_per_lm": MIN_OBS_PER_LM,
            "outer_iters": OUTER_ITERS,
            "inner_iters_per_outer": INNER_ITERS_PER_OUTER,
            "matcher": "M0_LEGACY",
            "match_params": {"it": MATCH_IT, "rad": MATCH_RAD, "mp_g": MATCH_MP_GND, "mp_w": MATCH_MP_WALL},
            "dt_budget": "F384",
        },
        "caveats": {
            "pilot_only": "KITTI Seq 04 and 06 only; no generalization or statistical significance claims.",
            "reproj_note": "Visual reprojection errors are in-sample training residuals (not held-out).",
            "cross_corr_note": "Do NOT compare total cost directly between A1 and A2 when correspondences differ.",
        },
        "results": results,
    }
    json.dumps(summary, allow_nan=False)
    write_json_atomic(out_dir / "optimization_summary.json", summary)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SPADE-EXP-115 Pilot Runner (Seq 04 & 06)")
    ap.add_argument("--seqs", nargs="+", default=list(PILOT_SEQS))
    args = ap.parse_args(argv)

    results = []
    for s in args.seqs:
        res = run_seq_pilot(s)
        results.append(res)
        print(f"=== Seq {res['seq']} (parity_dx={res['a0_parity_max_abs_X_diff']:.2e}, rt={res['total_seq_runtime_s']}s) ===", flush=True)
        for m in ("A0", "A1", "A2"):
            mr = res[m]
            je, de = mr["joint_eval"], mr["dt_eval"]
            print(f"  {m}: Joint {je['t_cm']:.4f}cm/{je['r_deg']:.4f}deg (tz={je['tz_cm']:+.3f}) -> DT {de['t_cm']:.4f}cm/{de['r_deg']:.4f}deg", flush=True)
        d1 = res["A1"]["joint_diag"]
        d2 = res["A2"]["joint_diag"]
        print(f"  A1 opt: {d1['termination']} iters={d1['total_iters_run']} acc={d1['total_n_accepted']} reproj={d1['cum_reproj_before_med_px']:.3f}->{d1['cum_reproj_after_med_px']:.3f}px pln={d1['cum_plane_abs_before_med_cm']:.2f}->{d1['cum_plane_abs_after_med_cm']:.2f}cm lm_disp={d1['cum_lm_disp_med_cm']:.2f}/{d1['cum_lm_disp_p90_cm']:.2f}cm", flush=True)
        print(f"  A2 opt: {d2['termination']} iters={d2['total_iters_run']} acc={d2['total_n_accepted']} reproj={d2['reproj_med_before_px']:.3f}->{d2['reproj_med_after_px']:.3f}px pln={d2['plane_abs_med_before_cm']:.2f}->{d2['plane_abs_med_after_cm']:.2f}cm lm_disp={d2['lm_disp_med_cm']:.2f}/{d2['lm_disp_p90_cm']:.2f}cm pca={res['A2']['pca_stats']}", flush=True)
        print(f"  Wall_X audit: {res['wall_x_audit_a1']}", flush=True)

    write_outputs(results)
    print(f"Wrote outputs to {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
