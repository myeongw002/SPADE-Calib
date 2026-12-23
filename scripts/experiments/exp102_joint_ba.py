#!/usr/bin/env python3
"""SPADE-EXP-102: Sparse Schur-Complement Levenberg-Marquardt Joint Bundle Adjustment.

Jointly optimizes Camera Poses (SE(3), 6 DoF/cam) AND 3D SfM Landmarks (R^3, 3 DoF/pt)
using exact vectorized analytical Jacobians, Cauchy robust loss (c = 2.0), a trimmed-RMS
metric scale gauge, and optional LiDAR motion constraints from GLIM64.

Conditions:
  - V0: Passthrough baseline (scaled COLMAP poses + original SfM landmarks; no BA).
  - V1: Visual-only joint BA + metric scale gauge (trimmed-RMS lag-10).
  - V2: V1 + extrinsic-independent LiDAR motion (step distance + rotation magnitude).
  - V3: V1 + full HE-transformed LiDAR motion (B_pred = X_he @ A_ij @ inv(X_he)).

Conventions (matching scripts/experiments/exp100_motion_and_tri.py):
  - T_cw[i] = (R_i, t_i): world-to-camera (p_c = R_i @ P_w + t_i)
  - Camera center: C_i = -R_i^T @ t_i
  - Left tangent camera update: R_i <- exp([domega_i]_x) @ R_i, t_i <- t_i + dt_i
  - Relative camera motion i -> j: R_Bij = R_j @ R_i^T, t_Bij = t_j - R_Bij @ t_i
  - Relative LiDAR motion i -> j: A_ij = inv(T_glim[j]) @ T_glim[i]
  - Exact transform: B_pred = X_he @ A_ij @ inv(X_he)
"""
from __future__ import annotations

import math
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import bsr_matrix, coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "experiments"))

from exp100_motion_and_tri import (
    project_to_so3,
    relative_motion_from_sensor_to_world,
    se3_inverse,
    transform_lidar_motion_to_camera,
)

# ---------------------------------------------------------------------------
# Fixed GT-free noise / robust loss parameters (SPADE-EXP-102 spec)
# ---------------------------------------------------------------------------
CAUCHY_C: float = 2.0
SIGMA_PX: float = 1.0
SIGMA_SCALE_REL: float = 1e-3
MIN_DEPTH_M: float = 0.1

SIGMA_D0_BY_LAG: dict[int, float] = {1: 0.05, 10: 0.10}
SIGMA_ANGLE_BY_LAG: dict[int, float] = {1: 0.005, 10: 0.010}
SIGMA_R_BY_LAG: dict[int, float] = {1: 0.005, 10: 0.010}
SIGMA_T_BASE: float = 0.05
SIGMA_T_REL: float = 0.015
SIGMA_D_LEVER_ARM_M: float = 1.0
ANGLE_SMOOTH_EPS: float = 1e-8


# ---------------------------------------------------------------------------
# Lie algebra SO(3) helpers (vectorized, analytically exact)
# ---------------------------------------------------------------------------
def hat_batch(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrices [v]_x for v of shape (..., 3) -> (..., 3, 3)."""
    out = np.zeros(v.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 1] = -v[..., 2]
    out[..., 0, 2] = v[..., 1]
    out[..., 1, 0] = v[..., 2]
    out[..., 1, 2] = -v[..., 0]
    out[..., 2, 0] = -v[..., 1]
    out[..., 2, 1] = v[..., 0]
    return out


def so3_exp_single(w: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) for a single 3-vector."""
    theta2 = float(np.dot(w, w))
    W = hat_batch(w)
    if theta2 < 1e-12:
        return np.eye(3, dtype=np.float64) + W + 0.5 * (W @ W)
    theta = math.sqrt(theta2)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * W + b * (W @ W)


def so3_exp_batch(w: np.ndarray) -> np.ndarray:
    """Vectorized exponential map so(3) -> SO(3) for w of shape (N, 3)."""
    n = w.shape[0]
    theta2 = np.sum(w * w, axis=1)
    theta = np.sqrt(theta2)
    W = hat_batch(w)
    W2 = np.einsum("nij,njk->nik", W, W)

    small = theta < 1e-6
    a = np.empty(n, dtype=np.float64)
    b = np.empty(n, dtype=np.float64)
    a[small] = 1.0 - theta2[small] / 6.0
    b[small] = 0.5 - theta2[small] / 24.0
    ns = ~small
    if np.any(ns):
        th = theta[ns]
        a[ns] = np.sin(th) / th
        b[ns] = (1.0 - np.cos(th)) / theta2[ns]

    I = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    return I + a[:, None, None] * W + b[:, None, None] * W2


def so3_log_batch(R: np.ndarray) -> np.ndarray:
    """Vectorized logarithm map SO(3) -> so(3) for R of shape (N, 3, 3)."""
    n = R.shape[0]
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos_theta = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_theta)

    vee = np.empty((n, 3), dtype=np.float64)
    vee[:, 0] = R[:, 2, 1] - R[:, 1, 2]
    vee[:, 1] = R[:, 0, 2] - R[:, 2, 0]
    vee[:, 2] = R[:, 1, 0] - R[:, 0, 1]

    w = np.empty((n, 3), dtype=np.float64)
    small = theta < 1e-6
    near_pi = theta > math.pi - 1e-3
    normal = ~(small | near_pi)

    if np.any(small):
        scale = 0.5 + theta[small] ** 2 / 12.0
        w[small] = scale[:, None] * vee[small]
    if np.any(normal):
        th = theta[normal]
        scale = th / (2.0 * np.sin(th))
        w[normal] = scale[:, None] * vee[normal]
    if np.any(near_pi):
        # Fallback to scipy for the rare near-pi branch
        w[near_pi] = Rotation.from_matrix(R[near_pi]).as_rotvec()
    return w


def so3_left_jacobian_inv_batch(w: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian J_l^{-1}(w) for Log(exp([dw]_x) exp([w]_x)).

    Shape: w (N, 3) -> (N, 3, 3).
    """
    n = w.shape[0]
    theta2 = np.sum(w * w, axis=1)
    theta = np.sqrt(theta2)
    W = hat_batch(w)
    W2 = np.einsum("nij,njk->nik", W, W)

    small = theta < 1e-5
    coef = np.empty(n, dtype=np.float64)
    coef[small] = 1.0 / 12.0 + theta2[small] / 720.0
    ns = ~small
    if np.any(ns):
        th = theta[ns]
        # 1/th^2 - (1 + cos(th)) / (2 th sin(th))
        coef[ns] = 1.0 / theta2[ns] - (1.0 + np.cos(th)) / (2.0 * th * np.sin(th))

    I = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    return I - 0.5 * W + coef[:, None, None] * W2


def angle_smooth_from_rotvec(w: np.ndarray, eps: float = ANGLE_SMOOTH_EPS) -> np.ndarray:
    """Smooth rotation magnitude sqrt(||w||^2 + eps)."""
    return np.sqrt(np.sum(w * w, axis=-1) + eps)


# ---------------------------------------------------------------------------
# Cauchy loss helpers (elementwise standardized residual)
# ---------------------------------------------------------------------------
def cauchy_cost(r: np.ndarray, c: float = CAUCHY_C) -> float:
    """Exact Cauchy cost: 0.5 * c^2 * sum(log(1 + (r / c)^2))."""
    c2 = c * c
    return float(0.5 * c2 * np.sum(np.log1p((r / c) ** 2)))


def cauchy_weight(r: np.ndarray, c: float = CAUCHY_C) -> np.ndarray:
    """Exact IRLS weight: 1 / (1 + (r / c)^2)."""
    return 1.0 / (1.0 + (r / c) ** 2)


# ---------------------------------------------------------------------------
# Problem definition & results
# ---------------------------------------------------------------------------
@dataclass
class MotionEdgeData:
    """Precomputed within-segment LiDAR motion edges for V2 / V3."""

    i: np.ndarray  # (E,) int64 local cam indices
    j: np.ndarray  # (E,) int64 local cam indices
    lag: np.ndarray  # (E,) int64 (1 or 10)
    dist_A: np.ndarray  # (E,) ||t_Aij||
    ang_A: np.ndarray  # (E,) smooth angle(R_Aij)
    sigma_dist: np.ndarray  # (E,)
    sigma_angle: np.ndarray  # (E,)
    R_pred: np.ndarray  # (E, 3, 3) from X_he @ A_ij @ inv(X_he)
    t_pred: np.ndarray  # (E, 3)
    sigma_R: np.ndarray  # (E,)
    sigma_t: np.ndarray  # (E,)


@dataclass
class BAProblem:
    """Self-contained per-segment Joint BA problem."""

    K: np.ndarray  # (3, 3)
    R_init: np.ndarray  # (N_c, 3, 3) world-to-camera
    t_init: np.ndarray  # (N_c, 3) world-to-camera
    P_init: np.ndarray  # (N_p, 3) world landmarks
    obs_cam: np.ndarray  # (N_obs,) int64 local cam index
    obs_pt: np.ndarray  # (N_obs,) int64 local landmark index
    obs_uv: np.ndarray  # (N_obs, 2) float64 pixel coords
    scale_i: np.ndarray  # (K_ref,) int64 local cam index i of lag-10 scale ref pairs
    scale_j: np.ndarray  # (K_ref,) int64 local cam index j of lag-10 scale ref pairs
    L_init: float  # target trimmed-RMS lag-10 baseline
    sigma_scale: float  # 1e-3 * L_init
    anchor_local: int  # primary fixed anchor camera local index
    fixed_cams: np.ndarray  # sorted unique local camera indices held fixed
    motion: MotionEdgeData | None = None
    condition: str = "V1"  # "V1", "V2", or "V3"
    cauchy_c: float = CAUCHY_C
    sigma_px: float = SIGMA_PX
    min_depth_m: float = MIN_DEPTH_M
    n_cc_total: int = 1
    n_disconnected_fixed: int = 0
    extra_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class BAResult:
    """Output of solve_joint_ba."""

    R_opt: np.ndarray  # (N_c, 3, 3)
    t_opt: np.ndarray  # (N_c, 3)
    P_opt: np.ndarray  # (N_p, 3)
    history: list[dict[str, Any]]
    termination_reason: str
    n_iters: int
    n_accepted: int
    elapsed_s: float
    peak_rss_mb: float
    init_cost: float
    final_cost: float
    L_init: float
    L_final: float
    scale_ratio: float
    delta_cam_norm: float
    delta_pts_norm: float
    fixed_cams: np.ndarray


# ---------------------------------------------------------------------------
# Precomputation helpers
# ---------------------------------------------------------------------------
def build_scale_ref_pairs(
    R_init: np.ndarray,
    t_init: np.ndarray,
    valid_mask: np.ndarray | None = None,
    lag: int = 10,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Select lag-10 pairs whose initial baseline is in [p10, p90] (trimmed-RMS).

    Automatically excludes extreme outlier jumps such as Seq 04 frame 102.
    """
    n_c = len(R_init)
    if valid_mask is None:
        valid_mask = np.ones(n_c, dtype=bool)
    C = -np.einsum("nji,nj->ni", R_init, t_init)
    i_all = np.arange(0, max(0, n_c - lag), dtype=np.int64)
    j_all = i_all + lag
    ok = valid_mask[i_all] & valid_mask[j_all]
    i_all = i_all[ok]
    j_all = j_all[ok]
    if len(i_all) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), float("nan"), float("nan")
    bl = np.linalg.norm(C[j_all] - C[i_all], axis=1)
    p10, p90 = np.percentile(bl, [10.0, 90.0])
    keep = (bl >= p10) & (bl <= p90) & np.isfinite(bl) & (bl > 1e-6)
    i_ref = i_all[keep]
    j_ref = j_all[keep]
    L_init = float(np.sqrt(np.mean(bl[keep] ** 2)))
    sigma_scale = float(SIGMA_SCALE_REL * L_init)
    return i_ref, j_ref, L_init, sigma_scale


def build_motion_edges(
    T_glim_seg: np.ndarray,
    X_he: np.ndarray,
    valid_mask: np.ndarray,
    lags: tuple[int, ...] = (1, 10),
) -> MotionEdgeData:
    """Build within-segment GLIM64 motion pairs for lags=(1, 10)."""
    n_c = len(T_glim_seg)
    X_he_inv = se3_inverse(X_he)

    i_list, j_list, lag_list = [], [], []
    dist_A_list, ang_A_list = [], []
    sd_list, sa_list, sr_list, st_list = [], [], [], []
    Rp_list, tp_list = [], []

    for lag in lags:
        sd0 = SIGMA_D0_BY_LAG[lag]
        sa = SIGMA_ANGLE_BY_LAG[lag]
        sr = SIGMA_R_BY_LAG[lag]
        for i in range(0, max(0, n_c - lag)):
            j = i + lag
            if not (valid_mask[i] and valid_mask[j]):
                continue
            A_ij = relative_motion_from_sensor_to_world(T_glim_seg[i], T_glim_seg[j])
            d_A = float(np.linalg.norm(A_ij[:3, 3]))
            w_A = so3_log_batch(A_ij[:3, :3][None])[0]
            theta_A = float(np.linalg.norm(w_A))
            ang_A = float(math.sqrt(theta_A * theta_A + ANGLE_SMOOTH_EPS))
            sigma_d = math.sqrt(sd0 * sd0 + (2.0 * math.sin(0.5 * theta_A) * SIGMA_D_LEVER_ARM_M) ** 2)
            sigma_t = math.sqrt(SIGMA_T_BASE ** 2 + (SIGMA_T_REL * d_A) ** 2)

            B_pred = X_he @ A_ij @ X_he_inv
            i_list.append(i)
            j_list.append(j)
            lag_list.append(lag)
            dist_A_list.append(d_A)
            ang_A_list.append(ang_A)
            sd_list.append(sigma_d)
            sa_list.append(sa)
            sr_list.append(sr)
            st_list.append(sigma_t)
            Rp_list.append(project_to_so3(B_pred[:3, :3]))
            tp_list.append(B_pred[:3, 3].copy())

    e = len(i_list)
    if e == 0:
        return MotionEdgeData(
            i=np.empty(0, dtype=np.int64),
            j=np.empty(0, dtype=np.int64),
            lag=np.empty(0, dtype=np.int64),
            dist_A=np.empty(0, dtype=np.float64),
            ang_A=np.empty(0, dtype=np.float64),
            sigma_dist=np.empty(0, dtype=np.float64),
            sigma_angle=np.empty(0, dtype=np.float64),
            R_pred=np.empty((0, 3, 3), dtype=np.float64),
            t_pred=np.empty((0, 3), dtype=np.float64),
            sigma_R=np.empty(0, dtype=np.float64),
            sigma_t=np.empty(0, dtype=np.float64),
        )

    return MotionEdgeData(
        i=np.asarray(i_list, dtype=np.int64),
        j=np.asarray(j_list, dtype=np.int64),
        lag=np.asarray(lag_list, dtype=np.int64),
        dist_A=np.asarray(dist_A_list, dtype=np.float64),
        ang_A=np.asarray(ang_A_list, dtype=np.float64),
        sigma_dist=np.asarray(sd_list, dtype=np.float64),
        sigma_angle=np.asarray(sa_list, dtype=np.float64),
        R_pred=np.asarray(Rp_list, dtype=np.float64),
        t_pred=np.asarray(tp_list, dtype=np.float64),
        sigma_R=np.asarray(sr_list, dtype=np.float64),
        sigma_t=np.asarray(st_list, dtype=np.float64),
    )


def find_fixed_cameras(
    n_cams: int,
    obs_cam: np.ndarray,
    obs_pt: np.ndarray,
    anchor_local: int,
    motion: MotionEdgeData | None = None,
) -> tuple[np.ndarray, int, int]:
    """Identify fixed cameras: anchor_local + one camera per disconnected component.

    Graph edges are covisibility edges from visual observations plus (for V2/V3)
    LiDAR motion edges. The scale gauge is excluded because it is a 1D global constraint.
    """
    rows: list[int] = []
    cols: list[int] = []

    if len(obs_cam) > 0:
        # Star-connect all cameras observing each landmark
        order = np.argsort(obs_pt, kind="mergesort")
        pts_s = obs_pt[order]
        cams_s = obs_cam[order]
        # Find group starts
        splits = np.flatnonzero(np.diff(pts_s) != 0) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(pts_s)]))
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            c0 = int(cams_s[s])
            for ck in cams_s[s + 1 : e]:
                ck_i = int(ck)
                if ck_i != c0:
                    rows.append(c0)
                    cols.append(ck_i)
                    rows.append(ck_i)
                    cols.append(c0)

    if motion is not None and len(motion.i) > 0:
        rows.extend(motion.i.tolist())
        cols.extend(motion.j.tolist())
        rows.extend(motion.j.tolist())
        cols.extend(motion.i.tolist())

    if rows:
        g = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n_cams, n_cams)).tocsr()
        n_cc, labels = connected_components(g, directed=False)
    else:
        n_cc = n_cams
        labels = np.arange(n_cams, dtype=np.int64)

    anc_label = int(labels[anchor_local])
    fixed: set[int] = {int(anchor_local)}
    n_disc = 0
    for c_idx in range(n_cams):
        if int(labels[c_idx]) != anc_label:
            fixed.add(c_idx)
            n_disc += 1
    return np.asarray(sorted(fixed), dtype=np.int64), int(n_cc), int(n_disc)


# ---------------------------------------------------------------------------
# Residual & Analytical Jacobian Evaluators (also exposed for FD unit tests!)
# ---------------------------------------------------------------------------
def eval_visual_residuals_and_jacobians(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    P: np.ndarray,
    obs_cam: np.ndarray,
    obs_pt: np.ndarray,
    obs_uv: np.ndarray,
    sigma_px: float = SIGMA_PX,
    need_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized visual reprojection residual r (N_obs, 2) and analytical Jacobians.

    Returns:
      r: (N_obs, 2) standardized residual [ru, rv] / sigma_px
      z: (N_obs,) camera-frame depth
      J_c: (N_obs, 2, 6) wrt [domega_i, dt_i] (left SO(3) tangent + additive t)
      J_p: (N_obs, 2, 3) wrt dP_j
    """
    n_obs = len(obs_cam)
    if n_obs == 0:
        r = np.empty((0, 2), dtype=np.float64)
        z = np.empty(0, dtype=np.float64)
        if not need_jac:
            return r, z, None, None
        return r, z, np.empty((0, 2, 6), dtype=np.float64), np.empty((0, 2, 3), dtype=np.float64)

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    R_o = R[obs_cam]  # (N_obs, 3, 3)
    t_o = t[obs_cam]  # (N_obs, 3)
    P_o = P[obs_pt]  # (N_obs, 3)

    rp = np.einsum("oij,oj->oi", R_o, P_o)  # R_i @ P_j
    p_c = rp + t_o
    z = p_c[:, 2]
    z_safe = np.where(np.abs(z) > 1e-9, z, np.where(z >= 0, 1e-9, -1e-9))
    inv_z = 1.0 / z_safe
    inv_z2 = inv_z * inv_z
    inv_s = 1.0 / sigma_px

    x_o, y_o = p_c[:, 0], p_c[:, 1]
    u_hat = fx * x_o * inv_z + cx
    v_hat = fy * y_o * inv_z + cy
    r = np.empty((n_obs, 2), dtype=np.float64)
    r[:, 0] = (u_hat - obs_uv[:, 0]) * inv_s
    r[:, 1] = (v_hat - obs_uv[:, 1]) * inv_s

    if not need_jac:
        return r, z, None, None

    # J_pi (N_obs, 2, 3)
    J_pi = np.zeros((n_obs, 2, 3), dtype=np.float64)
    J_pi[:, 0, 0] = (fx * inv_s) * inv_z
    J_pi[:, 0, 2] = -(fx * inv_s) * x_o * inv_z2
    J_pi[:, 1, 1] = (fy * inv_s) * inv_z
    J_pi[:, 1, 2] = -(fy * inv_s) * y_o * inv_z2

    # dp_c / d(domega_i) = -[R_i P_j]_x (note: NOT -[p_c]_x because t update is additive)
    rx, ry, rz = rp[:, 0], rp[:, 1], rp[:, 2]
    J_c = np.empty((n_obs, 2, 6), dtype=np.float64)
    # Row 0 of J_pi @ (-[rp]_x) = [j00, 0, j02] @ [[0, rz, -ry], [-rz, 0, rx], [ry, -rx, 0]]
    j00, j02 = J_pi[:, 0, 0], J_pi[:, 0, 2]
    j11, j12 = J_pi[:, 1, 1], J_pi[:, 1, 2]
    J_c[:, 0, 0] = j02 * ry
    J_c[:, 0, 1] = j00 * rz - j02 * rx
    J_c[:, 0, 2] = -j00 * ry
    J_c[:, 1, 0] = -j11 * rz + j12 * ry
    J_c[:, 1, 1] = -j12 * rx
    J_c[:, 1, 2] = j11 * rx
    J_c[:, :, 3:] = J_pi

    J_p = np.einsum("oab,obc->oac", J_pi, R_o)
    return r, z, J_c, J_p


def eval_scale_residual_and_grad(
    R: np.ndarray,
    t: np.ndarray,
    scale_i: np.ndarray,
    scale_j: np.ndarray,
    L_init: float,
    sigma_scale: float,
    need_jac: bool = True,
) -> tuple[float, float, np.ndarray | None]:
    """Trimmed-RMS lag-10 scale gauge residual and gradient wrt all camera tangents.

    Returns (r_scale, L_cur, g_scale_cam (6*N_c,)).
    """
    k_ref = len(scale_i)
    if k_ref == 0:
        return 0.0, float("nan"), (np.zeros(6 * len(R), dtype=np.float64) if need_jac else None)

    C = -np.einsum("nji,nj->ni", R, t)
    diff = C[scale_j] - C[scale_i]
    L_cur = float(math.sqrt(max(float(np.mean(np.sum(diff * diff, axis=1))), 1e-18)))
    r_scale = (L_cur - L_init) / sigma_scale

    if not need_jac:
        return float(r_scale), L_cur, None

    # dL / dC_j = diff / (k_ref * L_cur); dL / dC_i = -diff / (k_ref * L_cur)
    n_c = len(R)
    g_C = np.zeros((n_c, 3), dtype=np.float64)
    w_diff = diff / (k_ref * L_cur * sigma_scale)
    np.add.at(g_C, scale_j, w_diff)
    np.add.at(g_C, scale_i, -w_diff)

    # dC_k / d(domega_k) = -R_k^T [t_k]_x, dC_k / d(dt_k) = -R_k^T
    # => g_C[k]^T @ dC_k = -(R_k g_C[k])^T ([t_k]_x domega_k + dt_k)
    #                    = (t_k x (R_k g_C[k]))^T domega_k - (R_k g_C[k])^T dt_k
    rg = np.einsum("kij,kj->ki", R, g_C)  # R_k @ g_C[k]
    g_cam = np.empty((n_c, 6), dtype=np.float64)
    g_cam[:, :3] = np.cross(t, rg)
    g_cam[:, 3:] = -rg
    return float(r_scale), L_cur, g_cam.reshape(-1)


def eval_v2_motion_residuals_and_jacobians(
    R: np.ndarray,
    t: np.ndarray,
    motion: MotionEdgeData,
    need_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """V2 extrinsic-independent motion residuals (r_dist, r_angle) and Jacobians.

    Returns:
      r_dist: (E,), r_angle: (E,)
      Jd_i, Jd_j: (E, 6) wrt delta_i, delta_j
      Ja_i, Ja_j: (E, 6) wrt delta_i, delta_j
    """
    e = len(motion.i)
    if e == 0:
        z = np.empty(0, dtype=np.float64)
        if not need_jac:
            return z, z, None, None, None, None
        z6 = np.empty((0, 6), dtype=np.float64)
        return z, z, z6, z6, z6, z6

    ii, jj = motion.i, motion.j
    R_i, t_i = R[ii], t[ii]
    R_j, t_j = R[jj], t[jj]

    # Distance residual: ||C_j - C_i|| - ||t_Aij||
    C_i = -np.einsum("eji,ej->ei", R_i, t_i)
    C_j = -np.einsum("eji,ej->ei", R_j, t_j)
    d = C_j - C_i
    dist = np.linalg.norm(d, axis=1)
    dist_safe = np.maximum(dist, 1e-9)
    r_dist = (dist - motion.dist_A) / motion.sigma_dist

    # Rotation magnitude residual: angle_smooth(R_j R_i^T) - angle_smooth(R_Aij)
    R_B = np.einsum("eik,ejk->eij", R_j, R_i)  # R_j @ R_i^T
    w_B = so3_log_batch(R_B)
    ang_B = angle_smooth_from_rotvec(w_B)
    r_angle = (ang_B - motion.ang_A) / motion.sigma_angle

    if not need_jac:
        return r_dist, r_angle, None, None, None, None

    # Distance Jacobians: g_C = d / (dist_safe * sigma_dist)
    u_d = d / (dist_safe * motion.sigma_dist)[:, None]
    # For cam j: +u_d^T dC_j -> (t_j x (R_j u_d), -R_j u_d)
    rj_u = np.einsum("eij,ej->ei", R_j, u_d)
    Jd_j = np.empty((e, 6), dtype=np.float64)
    Jd_j[:, :3] = np.cross(t_j, rj_u)
    Jd_j[:, 3:] = -rj_u
    # For cam i: -u_d^T dC_i -> (-(t_i x (R_i u_d)), +R_i u_d)
    ri_u = np.einsum("eij,ej->ei", R_i, u_d)
    Jd_i = np.empty((e, 6), dtype=np.float64)
    Jd_i[:, :3] = -np.cross(t_i, ri_u)
    Jd_i[:, 3:] = ri_u

    # Angle Jacobians: d(ang_B) / d(dw_B) = w_B^T / ang_B; dw_B = dw_j - R_B dw_i
    g_w = w_B / (ang_B * motion.sigma_angle)[:, None]
    Ja_j = np.zeros((e, 6), dtype=np.float64)
    Ja_j[:, :3] = g_w
    Ja_i = np.zeros((e, 6), dtype=np.float64)
    Ja_i[:, :3] = -np.einsum("ei,eij->ej", g_w, R_B)

    return r_dist, r_angle, Jd_i, Jd_j, Ja_i, Ja_j


def eval_v3_motion_residuals_and_jacobians(
    R: np.ndarray,
    t: np.ndarray,
    motion: MotionEdgeData,
    need_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """V3 full HE motion residuals (r_R, r_t) and analytical Jacobians.

    Returns:
      r_R: (E, 3), r_t: (E, 3)
      JR_i, JR_j: (E, 3, 6) wrt delta_i, delta_j
      Jt_i, Jt_j: (E, 3, 6) wrt delta_i, delta_j
    """
    e = len(motion.i)
    if e == 0:
        z3 = np.empty((0, 3), dtype=np.float64)
        if not need_jac:
            return z3, z3, None, None, None, None
        z36 = np.empty((0, 3, 6), dtype=np.float64)
        return z3, z3, z36, z36, z36, z36

    ii, jj = motion.i, motion.j
    R_i, t_i = R[ii], t[ii]
    R_j, t_j = R[jj], t[jj]

    R_B = np.einsum("eik,ejk->eij", R_j, R_i)  # R_j @ R_i^T
    R_B_ti = np.einsum("eij,ej->ei", R_B, t_i)
    t_B = t_j - R_B_ti

    # E_R = R_pred^T @ R_B
    E_R = np.einsum("eki,ekj->eij", motion.R_pred, R_B)
    w_E = so3_log_batch(E_R)
    r_R = w_E / motion.sigma_R[:, None]
    r_t = (t_B - motion.t_pred) / motion.sigma_t[:, None]

    if not need_jac:
        return r_R, r_t, None, None, None, None

    # Rotation Jacobian: d(w_E)/d(dw_B) = J_l^{-1}(w_E) @ R_pred^T
    Jl_inv = so3_left_jacobian_inv_batch(w_E)
    inv_sr = (1.0 / motion.sigma_R)[:, None, None]
    J_wb = inv_sr * np.einsum("eab,ecb->eac", Jl_inv, motion.R_pred)  # Jl_inv @ R_pred^T

    JR_j = np.zeros((e, 3, 6), dtype=np.float64)
    JR_j[:, :, :3] = J_wb
    JR_i = np.zeros((e, 3, 6), dtype=np.float64)
    JR_i[:, :, :3] = -np.einsum("eab,ebc->eac", J_wb, R_B)

    # Translation Jacobian:
    # dt_B/d(dw_j) = [R_B t_i]_x, dt_B/d(dt_j) = I
    # dt_B/d(dw_i) = -R_B [t_i]_x, dt_B/d(dt_i) = -R_B
    inv_st = (1.0 / motion.sigma_t)[:, None, None]
    I3 = np.broadcast_to(np.eye(3, dtype=np.float64), (e, 3, 3))

    Jt_j = np.empty((e, 3, 6), dtype=np.float64)
    Jt_j[:, :, :3] = inv_st * hat_batch(R_B_ti)
    Jt_j[:, :, 3:] = inv_st * I3

    Jt_i = np.empty((e, 3, 6), dtype=np.float64)
    Jt_i[:, :, :3] = -inv_st * np.einsum("eab,ebc->eac", R_B, hat_batch(t_i))
    Jt_i[:, :, 3:] = -inv_st * R_B

    return r_R, r_t, JR_i, JR_j, Jt_i, Jt_j


# ---------------------------------------------------------------------------
# Full Objective Evaluator
# ---------------------------------------------------------------------------
def _eval_cost_breakdown(
    prob: BAProblem,
    R: np.ndarray,
    t: np.ndarray,
    P: np.ndarray,
) -> dict[str, Any]:
    r_vis, z_vis, _, _ = eval_visual_residuals_and_jacobians(
        prob.K, R, t, P, prob.obs_cam, prob.obs_pt, prob.obs_uv, prob.sigma_px, need_jac=False
    )
    cost_vis = cauchy_cost(r_vis, prob.cauchy_c)

    r_scale, L_cur, _ = eval_scale_residual_and_grad(
        R, t, prob.scale_i, prob.scale_j, prob.L_init, prob.sigma_scale, need_jac=False
    )
    cost_scale = 0.5 * r_scale * r_scale

    cost_dist = 0.0
    cost_angle = 0.0
    cost_R = 0.0
    cost_t = 0.0
    r_dist = np.empty(0, dtype=np.float64)
    r_angle = np.empty(0, dtype=np.float64)
    r_R = np.empty((0, 3), dtype=np.float64)
    r_t = np.empty((0, 3), dtype=np.float64)

    if prob.condition == "V2" and prob.motion is not None and len(prob.motion.i) > 0:
        r_dist, r_angle, _, _, _, _ = eval_v2_motion_residuals_and_jacobians(
            R, t, prob.motion, need_jac=False
        )
        cost_dist = cauchy_cost(r_dist, prob.cauchy_c)
        cost_angle = cauchy_cost(r_angle, prob.cauchy_c)
    elif prob.condition == "V3" and prob.motion is not None and len(prob.motion.i) > 0:
        r_R, r_t, _, _, _, _ = eval_v3_motion_residuals_and_jacobians(
            R, t, prob.motion, need_jac=False
        )
        cost_R = cauchy_cost(r_R, prob.cauchy_c)
        cost_t = cauchy_cost(r_t, prob.cauchy_c)

    total = cost_vis + cost_scale + cost_dist + cost_angle + cost_R + cost_t
    return {
        "total": float(total),
        "vis": float(cost_vis),
        "scale": float(cost_scale),
        "dist": float(cost_dist),
        "angle": float(cost_angle),
        "R": float(cost_R),
        "t": float(cost_t),
        "z_vis": z_vis,
        "L_cur": float(L_cur),
        "r_scale": float(r_scale),
        "r_vis_px_med": float(np.median(np.linalg.norm(r_vis * prob.sigma_px, axis=1))) if len(r_vis) else float("nan"),
        "r_dist_med_m": float(np.median(np.abs(r_dist * prob.motion.sigma_dist))) if len(r_dist) else float("nan"),
        "r_angle_med_deg": float(np.degrees(np.median(np.abs(r_angle * prob.motion.sigma_angle)))) if len(r_angle) else float("nan"),
        "r_R_med_deg": float(np.degrees(np.median(np.linalg.norm(r_R * prob.motion.sigma_R[:, None], axis=1)))) if len(r_R) else float("nan"),
        "r_t_med_m": float(np.median(np.linalg.norm(r_t * prob.motion.sigma_t[:, None], axis=1))) if len(r_t) else float("nan"),
    }


def _assemble_normal_equations(
    prob: BAProblem,
    R: np.ndarray,
    t: np.ndarray,
    P: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, csr_matrix, np.ndarray, np.ndarray]:
    """Assemble (U, V_blocks, W_csr, g_c, g_p) using exact analytical Jacobians + Cauchy IRLS."""
    n_c = len(R)
    n_p = len(P)
    dim_c = 6 * n_c
    dim_p = 3 * n_p

    U = np.zeros((dim_c, dim_c), dtype=np.float64)
    V_blocks = np.zeros((n_p, 3, 3), dtype=np.float64)
    g_c = np.zeros(dim_c, dtype=np.float64)
    g_p = np.zeros(dim_p, dtype=np.float64)

    # 1. Visual reprojection factor
    r_vis, _, J_c, J_p = eval_visual_residuals_and_jacobians(
        prob.K, R, t, P, prob.obs_cam, prob.obs_pt, prob.obs_uv, prob.sigma_px, need_jac=True
    )
    assert J_c is not None and J_p is not None
    n_obs = len(prob.obs_cam)
    if n_obs > 0:
        w_vis = cauchy_weight(r_vis, prob.cauchy_c)  # (N_obs, 2)
        wr_vis = w_vis * r_vis  # (N_obs, 2)

        # U diagonal blocks (N_c, 6, 6)
        wJ_c = w_vis[:, :, None] * J_c
        Uc_o = np.einsum("oka,okb->oab", wJ_c, J_c)  # (N_obs, 6, 6)
        U_blocks = np.zeros((n_c, 6, 6), dtype=np.float64)
        np.add.at(U_blocks, prob.obs_cam, Uc_o)
        c_idx = np.arange(n_c)
        # Fill 6x6 diagonal blocks of U
        for a in range(6):
            for b in range(6):
                U[6 * c_idx + a, 6 * c_idx + b] += U_blocks[:, a, b]

        # V diagonal blocks (N_p, 3, 3)
        wJ_p = w_vis[:, :, None] * J_p
        Vp_o = np.einsum("oka,okb->oab", wJ_p, J_p)
        np.add.at(V_blocks, prob.obs_pt, Vp_o)

        # Gradients
        gc_o = np.einsum("ok,oka->oa", wr_vis, J_c)
        gc_mat = np.zeros((n_c, 6), dtype=np.float64)
        np.add.at(gc_mat, prob.obs_cam, gc_o)
        g_c += gc_mat.reshape(-1)

        gp_o = np.einsum("ok,oka->oa", wr_vis, J_p)
        gp_mat = np.zeros((n_p, 3), dtype=np.float64)
        np.add.at(gp_mat, prob.obs_pt, gp_o)
        g_p += gp_mat.reshape(-1)

        # Sparse W (6*N_c, 3*N_p)
        W_o = np.einsum("oka,okb->oab", wJ_c, J_p)  # (N_obs, 6, 3)
        rr = np.repeat(prob.obs_cam * 6, 18) + np.tile(np.repeat(np.arange(6, dtype=np.int64), 3), n_obs)
        cc = np.repeat(prob.obs_pt * 3, 18) + np.tile(np.tile(np.arange(3, dtype=np.int64), 6), n_obs)
        W_csr = coo_matrix((W_o.reshape(-1), (rr, cc)), shape=(dim_c, dim_p)).tocsr()
    else:
        W_csr = csr_matrix((dim_c, dim_p), dtype=np.float64)

    # 2. Scale gauge factor (quadratic / linear loss, weight = 1.0)
    if len(prob.scale_i) > 0:
        r_scale, _, g_s = eval_scale_residual_and_grad(
            R, t, prob.scale_i, prob.scale_j, prob.L_init, prob.sigma_scale, need_jac=True
        )
        assert g_s is not None
        U += np.outer(g_s, g_s)
        g_c += r_scale * g_s

    # 3. Motion factor (V2 or V3)
    if prob.condition == "V2" and prob.motion is not None and len(prob.motion.i) > 0:
        ii, jj = prob.motion.i, prob.motion.j
        r_dist, r_angle, Jd_i, Jd_j, Ja_i, Ja_j = eval_v2_motion_residuals_and_jacobians(
            R, t, prob.motion, need_jac=True
        )
        assert Jd_i is not None and Jd_j is not None and Ja_i is not None and Ja_j is not None
        for r_m, Ji, Jj in ((r_dist, Jd_i, Jd_j), (r_angle, Ja_i, Ja_j)):
            w_m = cauchy_weight(r_m, prob.cauchy_c)
            wr_m = w_m * r_m
            _accumulate_pair_scalar(U, g_c, ii, jj, Ji, Jj, w_m, wr_m)
    elif prob.condition == "V3" and prob.motion is not None and len(prob.motion.i) > 0:
        ii, jj = prob.motion.i, prob.motion.j
        r_R, r_t, JR_i, JR_j, Jt_i, Jt_j = eval_v3_motion_residuals_and_jacobians(
            R, t, prob.motion, need_jac=True
        )
        assert JR_i is not None and JR_j is not None and Jt_i is not None and Jt_j is not None
        for r_m, Ji, Jj in ((r_R, JR_i, JR_j), (r_t, Jt_i, Jt_j)):
            w_m = cauchy_weight(r_m, prob.cauchy_c)  # (E, 3)
            wr_m = w_m * r_m  # (E, 3)
            _accumulate_pair_vec3(U, g_c, ii, jj, Ji, Jj, w_m, wr_m)

    return U, V_blocks, W_csr, g_c, g_p


def _accumulate_pair_scalar(
    U: np.ndarray,
    g_c: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    Ji: np.ndarray,
    Jj: np.ndarray,
    w: np.ndarray,
    wr: np.ndarray,
) -> None:
    """Accumulate scalar pairwise factor (E, 6) into dense U and g_c."""
    n_c = len(g_c) // 6
    wJi = w[:, None] * Ji
    wJj = w[:, None] * Jj

    U_ii = np.einsum("ea,eb->eab", wJi, Ji)
    U_jj = np.einsum("ea,eb->eab", wJj, Jj)
    U_ij = np.einsum("ea,eb->eab", wJi, Jj)

    # Diagonal camera blocks
    U_diag = np.zeros((n_c, 6, 6), dtype=np.float64)
    np.add.at(U_diag, ii, U_ii)
    np.add.at(U_diag, jj, U_jj)
    idx = np.arange(n_c)
    for a in range(6):
        for b in range(6):
            U[6 * idx + a, 6 * idx + b] += U_diag[:, a, b]

    # Off-diagonal blocks (vectorized via advanced indexing inside 6x6 loops — E is ~1k)
    for a in range(6):
        for b in range(6):
            np.add.at(U, (6 * ii + a, 6 * jj + b), U_ij[:, a, b])
            np.add.at(U, (6 * jj + b, 6 * ii + a), U_ij[:, a, b])

    g_mat = g_c.reshape(n_c, 6)
    np.add.at(g_mat, ii, wr[:, None] * Ji)
    np.add.at(g_mat, jj, wr[:, None] * Jj)


def _accumulate_pair_vec3(
    U: np.ndarray,
    g_c: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    Ji: np.ndarray,
    Jj: np.ndarray,
    w: np.ndarray,
    wr: np.ndarray,
) -> None:
    """Accumulate 3-vector pairwise factor (E, 3, 6) into dense U and g_c."""
    n_c = len(g_c) // 6
    wJi = w[:, :, None] * Ji
    wJj = w[:, :, None] * Jj

    U_ii = np.einsum("eka,ekb->eab", wJi, Ji)
    U_jj = np.einsum("eka,ekb->eab", wJj, Jj)
    U_ij = np.einsum("eka,ekb->eab", wJi, Jj)

    U_diag = np.zeros((n_c, 6, 6), dtype=np.float64)
    np.add.at(U_diag, ii, U_ii)
    np.add.at(U_diag, jj, U_jj)
    idx = np.arange(n_c)
    for a in range(6):
        for b in range(6):
            U[6 * idx + a, 6 * idx + b] += U_diag[:, a, b]

    for a in range(6):
        for b in range(6):
            np.add.at(U, (6 * ii + a, 6 * jj + b), U_ij[:, a, b])
            np.add.at(U, (6 * jj + b, 6 * ii + a), U_ij[:, a, b])

    g_mat = g_c.reshape(n_c, 6)
    np.add.at(g_mat, ii, np.einsum("ek,eka->ea", wr, Ji))
    np.add.at(g_mat, jj, np.einsum("ek,eka->ea", wr, Jj))


def _solve_schur_step(
    U: np.ndarray,
    V_blocks: np.ndarray,
    W_csr: csr_matrix,
    g_c: np.ndarray,
    g_p: np.ndarray,
    free_dof: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve damped Schur-complement normal equations:
      (U_d - W V_d^{-1} W^T) dc = -(g_c - W V_d^{-1} g_p)
      dp = -V_d^{-1} (g_p + W^T dc)
    with fixed camera DOFs excluded by slicing.
    """
    n_c = len(g_c) // 6
    n_p = len(g_p) // 3

    # Damped U (only on free DOFs)
    U_diag = np.maximum(np.diag(U), 1e-6)
    U_df = U[np.ix_(free_dof, free_dof)].copy()
    U_df[np.diag_indices_from(U_df)] += lam * U_diag[free_dof]

    if n_p > 0:
        # Damped V (batched 3x3 block inversion)
        V_d = V_blocks.copy()
        V_diag = np.maximum(np.diagonal(V_d, axis1=1, axis2=2), 1e-6)
        V_d[:, 0, 0] += lam * V_diag[:, 0]
        V_d[:, 1, 1] += lam * V_diag[:, 1]
        V_d[:, 2, 2] += lam * V_diag[:, 2]
        V_inv = np.linalg.inv(V_d)  # (n_p, 3, 3)
        V_inv_bsr = bsr_matrix(
            (V_inv, np.arange(n_p, dtype=np.int32), np.arange(n_p + 1, dtype=np.int32)),
            shape=(3 * n_p, 3 * n_p),
        )

        W_f = W_csr[free_dof, :]
        # Schur complement S_f = U_df - W_f @ V_inv @ W_f^T
        S_f = U_df - (W_f @ (V_inv_bsr @ W_f.T)).toarray()
        S_f = 0.5 * (S_f + S_f.T)

        Vinv_gp = np.einsum("pab,pb->pa", V_inv, g_p.reshape(n_p, 3)).reshape(-1)
        g_schur = g_c[free_dof] - W_f @ Vinv_gp
    else:
        S_f = 0.5 * (U_df + U_df.T)
        g_schur = g_c[free_dof]
        V_inv = None

    c_fac = cho_factor(S_f, lower=True, check_finite=False)
    delta_cf = cho_solve(c_fac, -g_schur, check_finite=False)

    delta_c = np.zeros(6 * n_c, dtype=np.float64)
    delta_c[free_dof] = delta_cf

    if n_p > 0 and V_inv is not None:
        rhs_p = g_p + W_csr.T @ delta_c
        delta_p = -np.einsum("pab,pb->pa", V_inv, rhs_p.reshape(n_p, 3)).reshape(-1)
    else:
        delta_p = np.zeros(0, dtype=np.float64)

    return delta_c, delta_p


def _apply_update(
    R: np.ndarray,
    t: np.ndarray,
    P: np.ndarray,
    delta_c: np.ndarray,
    delta_p: np.ndarray,
    fixed_cams: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply left SE(3) tangent update to cameras and additive update to landmarks."""
    dc = delta_c.reshape(len(R), 6)
    dR = so3_exp_batch(dc[:, :3])
    R_new = np.einsum("nij,njk->nik", dR, R)
    t_new = t + dc[:, 3:]
    # Enforce exact bit-for-bit invariance of fixed cameras
    if len(fixed_cams) > 0:
        R_new[fixed_cams] = R[fixed_cams]
        t_new[fixed_cams] = t[fixed_cams]
    P_new = P + delta_p.reshape(len(P), 3) if len(P) > 0 else P.copy()
    return R_new, t_new, P_new


# ---------------------------------------------------------------------------
# Main Solver Entry Point
# ---------------------------------------------------------------------------
def solve_joint_ba(
    prob: BAProblem,
    *,
    max_iters: int = 25,
    rel_cost_tol: float = 1e-7,
    step_inf_tol: float = 1e-7,
    lam_init: float = 1e-3,
    max_lm_retries: int = 12,
    verbose: bool = False,
) -> BAResult:
    """Solve joint camera+landmark BA with Sparse Schur-Complement LM."""
    t_start = time.perf_counter()
    assert prob.condition in ("V1", "V2", "V3"), f"Unsupported BA condition {prob.condition}"

    R = prob.R_init.copy()
    t = prob.t_init.copy()
    P = prob.P_init.copy()
    n_c = len(R)

    fixed_set = set(int(i) for i in prob.fixed_cams)
    free_cams = np.asarray([i for i in range(n_c) if i not in fixed_set], dtype=np.int64)
    free_dof = np.concatenate([6 * free_cams + a for a in range(6)])
    free_dof.sort()

    cur = _eval_cost_breakdown(prob, R, t, P)
    init_cost = cur["total"]
    lam = float(lam_init)
    history: list[dict[str, Any]] = []
    n_accepted = 0
    term_reason = "max_iters"

    # Log iteration 0 (initial state)
    history.append(
        {
            "iter": 0,
            "accepted": True,
            "cost_total": cur["total"],
            "cost_vis": cur["vis"],
            "cost_scale": cur["scale"],
            "cost_dist": cur["dist"],
            "cost_angle": cur["angle"],
            "cost_R": cur["R"],
            "cost_t": cur["t"],
            "rel_cost_change": 0.0,
            "lam": lam,
            "grad_norm_cam": float("nan"),
            "delta_c_inf": 0.0,
            "delta_c_norm": 0.0,
            "delta_p_norm": 0.0,
            "L_cur": cur["L_cur"],
            "r_vis_px_med": cur["r_vis_px_med"],
            "r_dist_med_m": cur["r_dist_med_m"],
            "r_angle_med_deg": cur["r_angle_med_deg"],
            "r_R_med_deg": cur["r_R_med_deg"],
            "r_t_med_m": cur["r_t_med_m"],
            "step_time_s": 0.0,
            "lm_retries": 0,
        }
    )

    if len(free_dof) == 0:
        term_reason = "no_free_cameras"
    else:
        for it in range(1, max_iters + 1):
            t_it = time.perf_counter()
            U, V_blocks, W_csr, g_c, g_p = _assemble_normal_equations(prob, R, t, P)
            grad_norm_cam = float(np.linalg.norm(g_c[free_dof]))

            prev_pos_ok = cur["z_vis"] > prob.min_depth_m
            prev_pos_tiny = (cur["z_vis"] > 0.0) & (~prev_pos_ok)

            accepted = False
            retries = 0
            delta_c_inf = 0.0
            delta_c_norm = 0.0
            delta_p_norm = 0.0
            rel_change = 0.0
            cand = cur

            for attempt in range(max_lm_retries):
                retries = attempt
                try:
                    delta_c, delta_p = _solve_schur_step(
                        U, V_blocks, W_csr, g_c, g_p, free_dof, lam
                    )
                except (np.linalg.LinAlgError, ValueError):
                    lam = min(lam * 10.0, 1e12)
                    continue

                if not (np.all(np.isfinite(delta_c)) and np.all(np.isfinite(delta_p))):
                    lam = min(lam * 10.0, 1e12)
                    continue

                delta_c_inf = float(np.max(np.abs(delta_c[free_dof])))
                delta_c_norm = float(np.linalg.norm(delta_c))
                delta_p_norm = float(np.linalg.norm(delta_p))

                R_try, t_try, P_try = _apply_update(R, t, P, delta_c, delta_p, prob.fixed_cams)
                cand = _eval_cost_breakdown(prob, R_try, t_try, P_try)

                # Reject trial steps violating cheirality on previously positive-depth obs
                z_try = cand["z_vis"]
                bad_depth = False
                if len(z_try) > 0:
                    if np.any(z_try[prev_pos_ok] <= prob.min_depth_m):
                        bad_depth = True
                    elif np.any(z_try[prev_pos_tiny] <= 0.0):
                        bad_depth = True

                if (not bad_depth) and np.isfinite(cand["total"]) and cand["total"] < cur["total"]:
                    rel_change = (cur["total"] - cand["total"]) / max(abs(cur["total"]), 1e-12)
                    R, t, P = R_try, t_try, P_try
                    cur = cand
                    lam = max(lam * 0.3, 1e-10)
                    accepted = True
                    n_accepted += 1
                    break
                else:
                    lam = min(lam * 10.0, 1e12)

            dt_it = time.perf_counter() - t_it
            history.append(
                {
                    "iter": it,
                    "accepted": accepted,
                    "cost_total": cur["total"],
                    "cost_vis": cur["vis"],
                    "cost_scale": cur["scale"],
                    "cost_dist": cur["dist"],
                    "cost_angle": cur["angle"],
                    "cost_R": cur["R"],
                    "cost_t": cur["t"],
                    "rel_cost_change": rel_change,
                    "lam": lam,
                    "grad_norm_cam": grad_norm_cam,
                    "delta_c_inf": delta_c_inf,
                    "delta_c_norm": delta_c_norm,
                    "delta_p_norm": delta_p_norm,
                    "L_cur": cur["L_cur"],
                    "r_vis_px_med": cur["r_vis_px_med"],
                    "r_dist_med_m": cur["r_dist_med_m"],
                    "r_angle_med_deg": cur["r_angle_med_deg"],
                    "r_R_med_deg": cur["r_R_med_deg"],
                    "r_t_med_m": cur["r_t_med_m"],
                    "step_time_s": dt_it,
                    "lm_retries": retries,
                }
            )
            if verbose:
                print(
                    f"    [{prob.condition} it={it:2d}] acc={int(accepted)} retries={retries} "
                    f"cost={cur['total']:.2f} (vis={cur['vis']:.1f}, sc={cur['scale']:.2f}, "
                    f"d={cur['dist']:.1f}, a={cur['angle']:.1f}, R={cur['R']:.1f}, t={cur['t']:.1f}) "
                    f"rel={rel_change:.2e} |dc|_inf={delta_c_inf:.2e} |dp|={delta_p_norm:.2e} "
                    f"lam={lam:.2e} L={cur['L_cur']:.4f} ({dt_it:.2f}s)"
                )

            if not accepted:
                term_reason = "lm_damping_exhausted"
                break
            if delta_c_inf < step_inf_tol:
                term_reason = "step_inf_tol"
                break
            if rel_change < rel_cost_tol:
                term_reason = "rel_cost_tol"
                break

    # Final orthogonalization check on SO(3) (keep fixed cameras bit-exact)
    for i in range(n_c):
        if i not in fixed_set:
            R[i] = project_to_so3(R[i])

    # Compute total displacement from initialization
    dR_all = np.einsum("nij,nkj->nik", R, prob.R_init)
    dw_all = so3_log_batch(dR_all)
    dt_all = t - prob.t_init
    delta_cam_norm = float(np.sqrt(np.sum(dw_all * dw_all) + np.sum(dt_all * dt_all)))
    delta_pts_norm = float(np.linalg.norm(P - prob.P_init)) if len(P) > 0 else 0.0

    elapsed_s = time.perf_counter() - t_start
    # ru_maxrss is in KiB on Linux
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    L_final = float(cur["L_cur"])
    scale_ratio = float(L_final / prob.L_init) if (np.isfinite(prob.L_init) and prob.L_init > 0) else float("nan")

    return BAResult(
        R_opt=R,
        t_opt=t,
        P_opt=P,
        history=history,
        termination_reason=term_reason,
        n_iters=len(history) - 1,
        n_accepted=n_accepted,
        elapsed_s=float(elapsed_s),
        peak_rss_mb=peak_rss_mb,
        init_cost=float(init_cost),
        final_cost=float(cur["total"]),
        L_init=float(prob.L_init),
        L_final=L_final,
        scale_ratio=scale_ratio,
        delta_cam_norm=delta_cam_norm,
        delta_pts_norm=delta_pts_norm,
        fixed_cams=prob.fixed_cams.copy(),
    )
