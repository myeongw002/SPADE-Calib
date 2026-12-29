#!/usr/bin/env python3
"""SPADE-EXP-113 Agent C: Multi-view Geometry & Information Analyst.

Standalone, multiprocessing-friendly CLI module that:
  1. Exposes the exact Total Analytic Jacobian `dr/dξ` for plane-guided reprojection
     residuals under SPADE-Calib's left-perturbation convention
     `R' = exp([ξ_r]_x) R_X, t' = t_X + ξ_t`, with `ξ = [ξ_r (3), ξ_t (3)]`,
     together with a central finite-difference verifier `fd_jacobian`.
  2. Performs strict held-out multi-view validation across track groups G0..G6
     under `X_HE`, `X_C3` (primary), `X_DT`, and `X_GT` (post-hoc oracle only),
     separating `fixed_assoc` (fixed from GT-free `X_C3` association) vs `rematched`.
  3. Computes whitened calibration information diagnosis (`H_new` parameterized by
     `sigma_px = DEFAULT_PIXEL_NOISE_SIGMA`, kept strictly separate from metric
     `H_surface`), Schur-complement rotation marginalization `H_{t|R}`, directional
     information along Surface `v_min`, concentration metrics, and `J_total` vs
     `J_fixed_P` comparison.
  4. Computes post-hoc GT gradient bias at `X_GT` (Cauchy `f_scale = 3.0 px` IRLS
     weighted AND unweighted), projected onto Surface `v_min` and broken down by
     plane group and track group.

Saves Part B checkpoint to:
  `EXP113_CACHE / "part_b" / f"seq_{seq}.json"`
  `EXP113_CACHE / "part_b" / f"seq_{seq}.npz"`

Strictly read-only on `src/`, `results/*`, prior exp scripts, and raw caches.
Never uses GT in matching, plane selection, frame selection, or optimization.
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
import importlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp113_common import (
    AMBIGUITY_DEPTH_GAP_M,
    CONFIG_HASH,
    CONFIG_VERSION,
    DEFAULT_ALL11_CACHE,
    DEFAULT_PIXEL_NOISE_SIGMA,
    DT_F_SCALE_PX,
    EXP106_CACHE,
    EXP107_CACHE,
    EXP110_CACHE,
    EXP111_CKPT_DIR,
    EXP113_CACHE,
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    MIN_GRAZING_COS,
    OCCLUSION_TOL_M,
    PATCH_MARGIN_M,
    PLANE_GROUP_NAMES,
    file_stat_sig,
    is_checkpoint_valid,
    load_seq_baseline_bundle,
    peak_rss_mib,
    write_json,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TRACK_GROUPS: tuple[str, ...] = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")
CONDITIONS: tuple[str, ...] = ("X_HE", "X_C3", "X_DT", "X_GT")
EVAL_MODES: tuple[str, ...] = ("fixed_assoc", "rematched")
REPROJ_THRESHOLDS_PX: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 10.0)
DEPTH_BINS_M: tuple[tuple[float, float], ...] = (
    (1.0, 10.0),
    (10.0, 20.0),
    (20.0, 40.0),
    (40.0, 80.0),
)
PARALLAX_BINS_DEG: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (1.0, 3.0),
    (3.0, 8.0),
    (8.0, 180.0),
)
TRACK_LEN_BINS: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 4),
    (5, 9),
    (10, 10**6),
)
DEFAULT_IMG_SIZE_HW: tuple[int, int] = (376, 1241)
COVERAGE_GRID_RC: tuple[int, int] = (6, 16)
MIN_Z_CAM_M: float = 0.1


# ---------------------------------------------------------------------------
# 1. Exact SE(3) & Plane-Guided Reprojection Total Analytic Jacobian
# ---------------------------------------------------------------------------
def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix `[v]_x` such that `[v]_x @ w = v x w`."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def left_perturb_se3(X: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Apply SPADE-Calib left perturbation: `R' = exp([xi_r]_x) R_X, t' = t_X + xi_t`.

    Args:
        X: 4x4 SE(3) matrix mapping LiDAR -> Camera (`P_C = R_X P_L + t_X`).
        xi: 6-vector `[xi_r (3 rad), xi_t (3 m)]`.
    """
    X = np.asarray(X, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    Xp = np.eye(4, dtype=np.float64)
    dR = Rotation.from_rotvec(xi[:3]).as_matrix()
    Xp[:3, :3] = dR @ X[:3, :3]
    Xp[:3, 3] = X[:3, 3] + xi[3:6]
    return Xp


def _extract_intrinsics(K: np.ndarray) -> tuple[float, float, float, float]:
    K = np.asarray(K, dtype=np.float64)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    return fx, fy, cx, cy


def plane_guided_reproj_residual_and_jacobian(
    u_i: np.ndarray,
    u_j: np.ndarray,
    K: np.ndarray,
    X: np.ndarray,
    A_ji: np.ndarray,
    n_i: np.ndarray,
    b_i: float,
    *,
    min_grazing_cos: float = MIN_GRAZING_COS,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    min_z_cam: float = MIN_Z_CAM_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute residual, Total Analytic Jacobian, Fixed-P Jacobian, and 3D point.

    Model:
      - `X = [R_X, t_X]` maps LiDAR -> Camera (`P_C = R_X P_L + t_X`).
      - `A_ji = [R_{Aji}, t_{Aji}]` maps LiDAR frame `i` -> LiDAR frame `j`.
      - Plane in LiDAR frame `i`: `n_i^T P + b_i = 0` (unit normal invariant to sign flip).
      - Ray in camera frame `i`: `d_C = K^{-1} [u_i, v_i, 1]^T`.
      - `o_L = -R_X^T t_X`, `d_L = R_X^T d_C`.
      - `λ = -(n_i^T o_L + b_i) / (n_i^T d_L)`.
      - `P_i^L(X) = o_L + λ d_L`.
      - `p_j = R_{Aji} P_i^L + t_{Aji}`, `Q_j = R_X p_j + t_X`.
      - `r_ij(X) = π_K(Q_j) - u_j`.

    Left-perturbation derivatives (`R' = (I + [ξ_r]_x) R_X, t' = t_X + ξ_t`):
      Note `R'^T v ≈ R_X^T (I - [ξ_r]_x) v = R_X^T v + R_X^T [v]_x ξ_r`.
      - `∂o_L/∂ξ_r = -R_X^T [t_X]_x`, `∂o_L/∂ξ_t = -R_X^T`
      - `∂d_L/∂ξ_r = +R_X^T [d_C]_x`, `∂d_L/∂ξ_t = 0`
      - `∂λ/∂ξ = -(n_i^T (∂o_L/∂ξ) + λ n_i^T (∂d_L/∂ξ)) / (n_i^T d_L)`
      - `∂P_i^L/∂ξ = ∂o_L/∂ξ + λ ∂d_L/∂ξ + d_L (∂λ/∂ξ)`
      - `∂Q_j/∂ξ_r = -[R_X p_j]_x`, `∂Q_j/∂ξ_t = I_3`, `∂Q_j/∂P_i^L = R_X R_{Aji}`
      - `J_total = J_fixed_P + (J_proj @ R_X @ R_{Aji}) @ (∂P_i^L/∂ξ)`

    Returns:
      `(r (2,), J_total (2, 6), J_fixed_P (2, 6), P_i_L (3,), valid (bool))`
    """
    z_r = np.zeros(2, dtype=np.float64)
    z_j = np.zeros((2, 6), dtype=np.float64)
    z_p = np.zeros(3, dtype=np.float64)

    u_i = np.asarray(u_i, dtype=np.float64).reshape(2)
    u_j = np.asarray(u_j, dtype=np.float64).reshape(2)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    X = np.asarray(X, dtype=np.float64).reshape(4, 4)
    A_ji = np.asarray(A_ji, dtype=np.float64).reshape(4, 4)
    n_in = np.asarray(n_i, dtype=np.float64).reshape(3)
    b_in = float(b_i)

    if not (
        np.all(np.isfinite(u_i))
        and np.all(np.isfinite(u_j))
        and np.all(np.isfinite(K))
        and np.all(np.isfinite(X))
        and np.all(np.isfinite(A_ji))
        and np.all(np.isfinite(n_in))
        and math.isfinite(b_in)
    ):
        return z_r, z_j, z_j.copy(), z_p, False

    n_norm = float(np.linalg.norm(n_in))
    if n_norm < 1e-12:
        return z_r, z_j, z_j.copy(), z_p, False
    n_unit = n_in / n_norm
    b_unit = b_in / n_norm

    fx, fy, cx, cy = _extract_intrinsics(K)
    if abs(fx) < 1e-12 or abs(fy) < 1e-12:
        return z_r, z_j, z_j.copy(), z_p, False

    R_X = X[:3, :3]
    t_X = X[:3, 3]
    R_Xt = R_X.T
    R_A = A_ji[:3, :3]
    t_A = A_ji[:3, 3]

    d_C = np.array([(u_i[0] - cx) / fx, (u_i[1] - cy) / fy, 1.0], dtype=np.float64)
    d_C_norm = float(np.linalg.norm(d_C))

    o_L = -R_Xt @ t_X
    d_L = R_Xt @ d_C

    denom = float(np.dot(n_unit, d_L))
    if abs(denom) < 1e-12:
        return z_r, z_j, z_j.copy(), z_p, False

    grazing_cos = abs(denom) / max(d_C_norm, 1e-12)
    if grazing_cos < min_grazing_cos:
        return z_r, z_j, z_j.copy(), z_p, False

    lam = -(float(np.dot(n_unit, o_L)) + b_unit) / denom
    if (not math.isfinite(lam)) or lam < min_depth_m or lam > max_depth_m:
        return z_r, z_j, z_j.copy(), z_p, False

    P_i_L = o_L + lam * d_L
    p_j = R_A @ P_i_L + t_A
    R_X_pj = R_X @ p_j
    Q_j = R_X_pj + t_X

    x_j, y_j, z_j_cam = float(Q_j[0]), float(Q_j[1]), float(Q_j[2])
    if (not math.isfinite(z_j_cam)) or z_j_cam < min_z_cam:
        return z_r, z_j, z_j.copy(), P_i_L, False

    inv_z = 1.0 / z_j_cam
    inv_z2 = inv_z * inv_z
    u_hat = np.array([fx * x_j * inv_z + cx, fy * y_j * inv_z + cy], dtype=np.float64)
    r = u_hat - u_j

    # Projection Jacobian (2, 3)
    J_proj = np.array(
        [
            [fx * inv_z, 0.0, -fx * x_j * inv_z2],
            [0.0, fy * inv_z, -fy * y_j * inv_z2],
        ],
        dtype=np.float64,
    )

    # Fixed-P partial derivative wrt xi = [xi_r, xi_t]
    dQ_dxi = np.empty((3, 6), dtype=np.float64)
    dQ_dxi[:, :3] = -skew(R_X_pj)
    dQ_dxi[:, 3:6] = np.eye(3, dtype=np.float64)
    J_fixed_P = J_proj @ dQ_dxi

    # Implicit plane-intersection derivatives (verified sign under R' = (I + [xi_r]_x) R_X)
    doL_dxi = np.empty((3, 6), dtype=np.float64)
    doL_dxi[:, :3] = -R_Xt @ skew(t_X)
    doL_dxi[:, 3:6] = -R_Xt

    ddL_dxi = np.zeros((3, 6), dtype=np.float64)
    ddL_dxi[:, :3] = R_Xt @ skew(d_C)

    dlam_dxi = -(n_unit @ doL_dxi + lam * (n_unit @ ddL_dxi)) / denom  # (6,)
    dP_dxi = doL_dxi + lam * ddL_dxi + np.outer(d_L, dlam_dxi)  # (3, 6)

    # Total derivative via chain rule
    dQ_dP = R_X @ R_A  # (3, 3)
    J_total = J_fixed_P + (J_proj @ dQ_dP) @ dP_dxi

    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J_total)) and np.all(np.isfinite(J_fixed_P))):
        return z_r, z_j, z_j.copy(), P_i_L, False

    return r, J_total, J_fixed_P, P_i_L, True


def fd_jacobian(
    u_i: np.ndarray,
    u_j: np.ndarray,
    K: np.ndarray,
    X: np.ndarray,
    A_ji: np.ndarray,
    n_i: np.ndarray,
    b_i: float,
    *,
    eps: float = 1e-6,
    min_grazing_cos: float = MIN_GRAZING_COS,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    min_z_cam: float = MIN_Z_CAM_M,
) -> np.ndarray:
    """Central finite-difference verifier for the total Jacobian `dr/dξ`."""
    J_fd = np.zeros((2, 6), dtype=np.float64)
    for k in range(6):
        e = np.zeros(6, dtype=np.float64)
        e[k] = eps
        Xp = left_perturb_se3(X, e)
        Xm = left_perturb_se3(X, -e)
        rp, _, _, _, vp = plane_guided_reproj_residual_and_jacobian(
            u_i, u_j, K, Xp, A_ji, n_i, b_i,
            min_grazing_cos=min_grazing_cos,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            min_z_cam=min_z_cam,
        )
        rm, _, _, _, vm = plane_guided_reproj_residual_and_jacobian(
            u_i, u_j, K, Xm, A_ji, n_i, b_i,
            min_grazing_cos=min_grazing_cos,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            min_z_cam=min_z_cam,
        )
        if not (vp and vm):
            raise ValueError(f"Finite-difference perturbation became invalid at dim {k}")
        J_fd[:, k] = (rp - rm) / (2.0 * eps)
    return J_fd


def reproject_world_point(K: np.ndarray, T_C_W: np.ndarray, P_w: np.ndarray) -> tuple[np.ndarray, float]:
    """Project a world 3D point using camera-from-world pose `T_C_W`."""
    P_c = T_C_W[:3, :3] @ P_w + T_C_W[:3, 3]
    z = float(P_c[2])
    if (not math.isfinite(z)) or z <= 1e-6:
        return np.array([np.nan, np.nan], dtype=np.float64), z
    fx, fy, cx, cy = _extract_intrinsics(K)
    u = fx * float(P_c[0]) / z + cx
    v = fy * float(P_c[1]) / z + cy
    return np.array([u, v], dtype=np.float64), z


def triangulate_multiview_dlt(
    uvs: np.ndarray,
    K: np.ndarray,
    T_C_W_list: list[np.ndarray] | np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Diagnostic linear DLT triangulation from >=2 views in world frame."""
    uvs = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    n_views = len(uvs)
    if n_views < 2 or len(T_C_W_list) != n_views:
        return np.zeros(3, dtype=np.float64), False
    fx, fy, cx, cy = _extract_intrinsics(K)
    A = np.zeros((2 * n_views, 4), dtype=np.float64)
    for k in range(n_views):
        xn = (uvs[k, 0] - cx) / fx
        yn = (uvs[k, 1] - cy) / fy
        P = T_C_W_list[k][:3, :]
        A[2 * k] = xn * P[2] - P[0]
        A[2 * k + 1] = yn * P[2] - P[1]
    try:
        _, s, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return np.zeros(3, dtype=np.float64), False
    if len(s) < 4 or s[-2] < 1e-9 or abs(vt[-1, 3]) < 1e-12:
        return np.zeros(3, dtype=np.float64), False
    X_w = vt[-1, :3] / vt[-1, 3]
    if not np.all(np.isfinite(X_w)):
        return np.zeros(3, dtype=np.float64), False
    # Cheirality check across all views
    for k in range(n_views):
        z = float(T_C_W_list[k][2, :3] @ X_w + T_C_W_list[k][2, 3])
        if z < MIN_DEPTH_M or z > MAX_DEPTH_M:
            return X_w, False
    return X_w, True


def compute_parallax_deg(o1_w: np.ndarray, o2_w: np.ndarray, P_w: np.ndarray) -> float:
    """Angle (deg) between viewing rays from camera centers `o1_w`, `o2_w` to `P_w`."""
    v1 = P_w - o1_w
    v2 = P_w - o2_w
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


# ---------------------------------------------------------------------------
# 2. Decoupled Plane Geometry Contract (optional Agent B runtime hook + local)
# ---------------------------------------------------------------------------
def _try_import_agent_b() -> Any | None:
    """Optional runtime import of Agent B's plane geometry module (never required)."""
    try:
        return importlib.import_module("exp113_agent_b_plane_geom")
    except Exception:
        return None


def world_plane_to_lidar(
    c_w: np.ndarray,
    n_w: np.ndarray,
    T_W_L: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Transform a plane `(c_w, n_w)` from PGO world frame `W` to LiDAR frame `L`."""
    R_wl = T_W_L[:3, :3]
    t_wl = T_W_L[:3, 3]
    n_l = R_wl.T @ n_w
    n_norm = float(np.linalg.norm(n_l))
    if n_norm > 1e-12:
        n_l = n_l / n_norm
    c_l = R_wl.T @ (c_w - t_wl)
    b_l = -float(np.dot(n_l, c_l))
    return c_l, n_l, b_l


def _point_in_convex_hull_margin(
    pt_uv: np.ndarray,
    hull_uv: np.ndarray,
    n_verts: int,
    margin_m: float,
) -> tuple[bool, float]:
    """Check if 2D point lies inside (or within `margin_m` of) a convex polygon.

    Returns `(inside_with_margin, signed_margin_m)` where `>= 0` is inside.
    """
    if n_verts < 3:
        return False, -1e9
    verts = hull_uv[:n_verts]
    edges = np.roll(verts, -1, axis=0) - verts
    rel = pt_uv[None, :] - verts
    edge_lens = np.linalg.norm(edges, axis=1)
    good = edge_lens > 1e-9
    if np.count_nonzero(good) < 3:
        return False, -1e9
    # Signed cross product normalized by edge length; handle CCW or CW orientation
    cross = (edges[good, 0] * rel[good, 1] - edges[good, 1] * rel[good, 0]) / edge_lens[good]
    # Check polygon area sign
    v_good = verts[good]
    v_next = np.roll(v_good, -1, axis=0)
    area2 = float(np.sum(v_good[:, 0] * v_next[:, 1] - v_next[:, 0] * v_good[:, 1]))
    if area2 < 0.0:
        cross = -cross
    min_signed = float(np.min(cross))
    return bool(min_signed >= -margin_m), min_signed


def intersect_ray_with_windows(
    u_i: np.ndarray,
    K: np.ndarray,
    X: np.ndarray,
    T_W_Li: np.ndarray,
    windows: list[dict[str, Any]],
    candidate_win_indices: list[int],
    *,
    min_grazing_cos: float = MIN_GRAZING_COS,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    patch_margin_m: float = PATCH_MARGIN_M,
    ambiguity_depth_gap_m: float = AMBIGUITY_DEPTH_GAP_M,
    occlusion_tol_m: float = OCCLUSION_TOL_M,
    forced_assoc: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """GT-free ray-plane intersection + finite patch membership + occlusion check.

    If `forced_assoc = (win_idx, plane_idx)` is given (`fixed_assoc` mode), evaluates
    that exact plane without re-selection. Otherwise selects the best unoccluded
    valid patch using an independent GT-free geometric score (closest frontmost
    patch, penalizing grazing incidence and low support/high thickness).
    """
    fx, fy, cx, cy = _extract_intrinsics(K)
    d_C = np.array([(u_i[0] - cx) / fx, (u_i[1] - cy) / fy, 1.0], dtype=np.float64)
    d_C_norm = float(np.linalg.norm(d_C))

    R_X = X[:3, :3]
    t_X = X[:3, 3]
    o_L = -R_X.T @ t_X
    d_L = R_X.T @ d_C

    o_W = T_W_Li[:3, :3] @ o_L + T_W_Li[:3, 3]
    d_W = T_W_Li[:3, :3] @ d_L

    def _eval_single_plane(wi: int, pi: int) -> dict[str, Any] | None:
        if wi < 0 or wi >= len(windows):
            return None
        w = windows[wi]
        n_planes = len(w["plane_c"])
        if pi < 0 or pi >= n_planes:
            return None
        c_w = w["plane_c"][pi]
        n_w = w["plane_n"][pi]
        denom = float(np.dot(n_w, d_W))
        if abs(denom) < 1e-12:
            return None
        grazing_cos = abs(denom) / max(d_C_norm, 1e-12)
        if grazing_cos < min_grazing_cos:
            return None
        lam = float(np.dot(n_w, c_w - o_W)) / denom
        if (not math.isfinite(lam)) or lam < min_depth_m or lam > max_depth_m:
            return None
        p_w = o_W + lam * d_W
        diff_w = p_w - c_w

        # Finite patch membership check (exact hull when available, radius fallback)
        used_hull = False
        hull_margin = -1e9
        if w.get("hull_valid") is not None and bool(w["hull_valid"][pi]):
            U_w = w["U_w"][pi]  # (3, 2)
            uv_hit = diff_w @ U_w
            nv = int(w["hull_nverts"][pi])
            inside, hull_margin = _point_in_convex_hull_margin(uv_hit, w["hull_uv"][pi], nv, patch_margin_m)
            used_hull = True
            if not inside:
                return None
        else:
            rad = float(w["plane_patch_radius_m"][pi]) + patch_margin_m
            dist = float(np.linalg.norm(diff_w))
            hull_margin = rad - dist
            if dist > rad:
                return None

        c_l, n_l, b_l = world_plane_to_lidar(c_w, n_w, T_W_Li)
        p_l = o_L + lam * d_L
        npts = float(w["plane_npts"][pi])
        th = float(w["plane_th"][pi])
        grp = int(w["plane_grp"][pi])
        # Independent GT-free plane quality score (lower is better only after depth/occlusion)
        geom_score = (
            float(math.log1p(npts)) * 0.25
            + float(grazing_cos) * 1.5
            - float(min(th, 0.5)) * 2.0
            + (0.5 if used_hull else 0.0)
        )
        return {
            "wi": int(wi),
            "pi": int(pi),
            "lam": lam,
            "grazing_cos": grazing_cos,
            "p_w": p_w,
            "p_l": p_l,
            "c_w": c_w,
            "n_w": n_w,
            "c_l": c_l,
            "n_l": n_l,
            "b_l": b_l,
            "plane_grp": grp,
            "plane_npts": npts,
            "plane_th": th,
            "used_hull": used_hull,
            "hull_margin_m": hull_margin,
            "geom_score": geom_score,
            "cluster_id": int(wi * 100000 + pi),
            "n_candidates": 1,
            "ambiguous": False,
        }

    if forced_assoc is not None:
        return _eval_single_plane(int(forced_assoc[0]), int(forced_assoc[1]))

    # Vectorized candidate filtering across active windows covering frame i
    hits: list[dict[str, Any]] = []
    for wi in candidate_win_indices:
        w = windows[wi]
        plane_c = w["plane_c"]
        plane_n = w["plane_n"]
        if len(plane_c) == 0:
            continue
        denom = plane_n @ d_W  # (M,)
        grazing_cos = np.abs(denom) / max(d_C_norm, 1e-12)
        mask = grazing_cos >= min_grazing_cos
        if not np.any(mask):
            continue
        idxs = np.flatnonzero(mask)
        denom_m = denom[idxs]
        num_m = np.einsum("ij,ij->i", plane_n[idxs], plane_c[idxs] - o_W[None, :])
        lam_m = num_m / denom_m
        d_ok = np.isfinite(lam_m) & (lam_m >= min_depth_m) & (lam_m <= max_depth_m)
        if not np.any(d_ok):
            continue
        idxs = idxs[d_ok]
        lam_m = lam_m[d_ok]
        p_w_m = o_W[None, :] + lam_m[:, None] * d_W[None, :]
        diff_m = p_w_m - plane_c[idxs]

        # Fast bounding-sphere pre-filter using generous radius
        rad_m = w["plane_patch_radius_m"][idxs] + patch_margin_m + 0.5
        if w.get("hull_extent") is not None:
            he = w["hull_extent"][idxs]
            rad_hull = np.hypot(he[:, 0], he[:, 1]) * 0.5 + patch_margin_m + 0.5
            has_h = w["hull_valid"][idxs]
            rad_m = np.where(has_h, np.maximum(rad_m, rad_hull), rad_m)
        dist2_m = np.einsum("ij,ij->i", diff_m, diff_m)
        near_ok = dist2_m <= (rad_m * rad_m)
        if not np.any(near_ok):
            continue
        for local_pi in idxs[near_ok]:
            cand = _eval_single_plane(int(wi), int(local_pi))
            if cand is not None:
                hits.append(cand)

    if not hits:
        return None

    # Sort by depth (frontmost first) for occlusion/ambiguity resolution
    hits.sort(key=lambda h: h["lam"])
    min_lam = hits[0]["lam"]
    front_group = [h for h in hits if h["lam"] <= min_lam + occlusion_tol_m]
    ambiguous = len(hits) > 1 and (hits[1]["lam"] - min_lam) < ambiguity_depth_gap_m
    # Choose highest GT-free geometric score among unoccluded frontmost patches
    best = max(front_group, key=lambda h: (h["geom_score"], -h["lam"]))
    best["n_candidates"] = int(len(hits))
    best["ambiguous"] = bool(ambiguous)
    return best


def check_physical_plane_identity(
    hit_i: dict[str, Any],
    hit_j: dict[str, Any],
    *,
    cos_thresh: float = 0.94,
    offset_thresh_m: float = 0.25,
) -> dict[str, Any]:
    """Compare two plane hits (from frame i and frame j) in PGO world frame."""
    n_cos = float(abs(np.dot(hit_i["n_w"], hit_j["n_w"])))
    off_ij = float(abs(np.dot(hit_i["n_w"], hit_j["c_w"] - hit_i["c_w"])))
    off_ji = float(abs(np.dot(hit_j["n_w"], hit_i["c_w"] - hit_j["c_w"])))
    off_diff = 0.5 * (off_ij + off_ji)
    same_win = bool(hit_i["wi"] == hit_j["wi"])
    same_cluster = bool(hit_i["cluster_id"] == hit_j["cluster_id"])
    same_plane = bool(n_cos >= cos_thresh and off_diff <= offset_thresh_m)
    return {
        "normal_cos": n_cos,
        "offset_diff_m": off_diff,
        "same_window": same_win,
        "same_cluster": same_cluster,
        "same_plane": same_plane,
    }


# ---------------------------------------------------------------------------
# 3. Safe Read-Only Sequence, Surface H_surface & Agent A Checkpoint Loaders
# ---------------------------------------------------------------------------
def load_seq_bundle_safe(seq: str, *, load_patches: bool = True) -> dict[str, Any]:
    """Read-only sequence bundle loader backed by `exp113_common.load_seq_baseline_bundle`.

    All `E2_PGO_WIN` planes (`plane_c`, `plane_n`, `plane_d`) and exp110 patch
    hulls (`U_w`, `n_phys_w`) are stored in PGO **world frame** (`planes_frame="world"`).
    PGO poses (`fid_to_pgo_pose`) contain stride-2 even frames only; odd frames are
    never silently filled from GLIM and are tracked explicitly as `pose_source="missing"`.
    """
    raw = load_seq_baseline_bundle(seq, load_patches=load_patches, load_sfm_cache=False)
    windows = raw["windows"]
    fid_to_win_indices: dict[int, list[int]] = {}
    for wi, w in enumerate(windows):
        if "frame_ids" in w and len(w["frame_ids"]) > 0:
            for fid in w["frame_ids"]:
                fid_to_win_indices.setdefault(int(fid), []).append(wi)
        else:
            for fid in range(int(w["start_frame"]), int(w["end_frame"]) + 1):
                fid_to_win_indices.setdefault(int(fid), []).append(wi)
    win_anchors = (
        np.array([int(w["anchor_frame"]) for w in windows], dtype=np.int64)
        if windows
        else np.empty(0, dtype=np.int64)
    )
    base_p = DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz"
    ckpt_p = EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json"
    pgo_p = EXP106_CACHE / f"pgo_seq_{seq}.npz"
    planes_p = EXP106_CACHE / f"planes_seq_{seq}.npz"
    hulls_p = EXP110_CACHE / f"patch_hull_seq_{seq}_E2_PGO_WIN.npz"
    return {
        "seq": seq,
        "K": raw["K"],
        "extrinsics": {
            "X_HE": raw["X_he"],
            "X_C3": raw["X_c3"],
            "X_DT": raw["X_dt"],
            "X_GT": raw["X_gt"],
        },
        "T_glim": raw["T_glim"],
        "pgo_fids": raw["pgo_fids"],
        "pgo_T_opt": raw["pgo_T_opt"],
        "fid_to_pgo_pose": raw["fid_to_pgo_pose"],
        "windows": windows,
        "planes_frame": "world",
        "lidar_dir": raw.get("lidar_dir"),
        "fid_to_win_indices": fid_to_win_indices,
        "win_anchors": win_anchors,
        "n_frames": int(raw["n_frames"]),
        "input_paths": [base_p, ckpt_p, pgo_p, planes_p] + ([hulls_p] if hulls_p.is_file() else []),
    }


def run_agent_b_batch_assoc(
    fids: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    bundle: dict[str, Any],
    X: np.ndarray,
    *,
    check_occlusion: bool = True,
    compute_sens: bool = False,
) -> dict[str, Any]:
    """Optional wrapper calling Agent B's frame-grouped batch ray-plane intersection."""
    ab = _try_import_agent_b()
    if ab is None:
        raise RuntimeError("exp113_agent_b_plane_geom is not importable")
    return ab.intersect_observations_batch(
        fids, u, v, bundle["K"], X, bundle["windows"], bundle["fid_to_pgo_pose"],
        planes_frame=bundle.get("planes_frame", "world"),
        lidar_dir=bundle.get("lidar_dir"),
        check_occlusion=check_occlusion,
        compute_sens=compute_sens,
    )


def _candidate_windows_for_fid(bundle: dict[str, Any], fid: int, max_fallback: int = 2) -> list[int]:
    wlist = bundle["fid_to_win_indices"].get(int(fid))
    if wlist:
        return wlist
    anchors = bundle["win_anchors"]
    if len(anchors) == 0:
        return []
    order = np.argsort(np.abs(anchors - int(fid)))
    return [int(i) for i in order[:max_fallback]]


def load_surface_info_matrix(seq: str) -> dict[str, Any]:
    """Load existing Surface information matrix `H_surface` (metric units) from EXP-107.

    NOTE: `H_surface` is computed from point-to-plane residuals (meters) with
    Cauchy `f_scale = 0.1 m` IRLS weights. It MUST NEVER be summed with unwhitened
    pixel-space `H_new`. We keep them strictly separate and report their spectra
    and directional projections explicitly with units.
    """
    diag_p = EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.npz"
    if not diag_p.is_file():
        return {"available": False, "source": str(diag_p), "H_surface": np.zeros((6, 6), dtype=np.float64)}
    z = np.load(diag_p)
    # Use last available iteration (it5 fine 6-DoF)
    it = 5
    while it >= 0 and f"it{it}_J_t" not in z:
        it -= 1
    if it < 0:
        return {"available": False, "source": str(diag_p), "H_surface": np.zeros((6, 6), dtype=np.float64)}
    J_R = np.asarray(z[f"it{it}_J_R"], dtype=np.float64)
    J_t = np.asarray(z[f"it{it}_J_t"], dtype=np.float64)
    w_eff = np.asarray(z[f"it{it}_w_eff"], dtype=np.float64)
    J6 = np.hstack([J_R, J_t])  # exact [xi_r, xi_t] ordering matching Agent C
    H6 = (J6 * w_eff[:, None]).T @ J6
    H6 = 0.5 * (H6 + H6.T)
    return {
        "available": True,
        "source": str(diag_p),
        "iter": int(it),
        "n_obs": int(len(w_eff)),
        "w_sum": float(np.sum(w_eff)),
        "units": "IRLS metric: H_RR [rad^-2], H_tt [m^-2] (Cauchy f_scale=0.1m, unweighted by sigma_m^2)",
        "H_surface": H6,
    }


def _normalize_track_group(raw: Any) -> str:
    if isinstance(raw, (int, np.integer)):
        idx = int(raw)
        return f"G{idx}" if 0 <= idx <= 6 else f"G{idx}"
    s = str(raw).decode("utf-8") if isinstance(raw, (bytes, np.bytes_)) else str(raw)
    s = s.strip()
    if s in TRACK_GROUPS:
        return s
    if s.isdigit():
        return f"G{int(s)}"
    return s


def load_part_a_tracks(seq: str) -> tuple[list[dict[str, Any]], dict[str, Any], Path]:
    """Load Agent A's track checkpoint `EXP113_CACHE / 'part_a' / f'seq_{seq}.npz'`.

    Supports both:
    - Agent A native schema (`tr_start`, `tr_len`, `tr_group`, `tr_pid`, `obs_fid`, `obs_u`, `obs_v`,
      plus `is_low_parallax`, `is_short_track`, `tr_colmap_xyz_raw`, `tr_dlt_xyz_raw`)
    - Legacy CSR schema (`obs_starts`, `obs_counts`, `obs_fid`, `obs_u`, `obs_v`)
    """
    npz_path = EXP113_CACHE / "part_a" / f"seq_{seq}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Agent A checkpoint not found: {npz_path}. Run Agent A first."
        )
    z = np.load(npz_path, allow_pickle=True)
    keys = set(z.files)
    meta: dict[str, Any] = {
        "npz_path": str(npz_path),
        "keys": sorted(keys),
        "img_hw": list(DEFAULT_IMG_SIZE_HW),
    }
    if "img_height" in keys and "img_width" in keys:
        meta["img_hw"] = [int(np.asarray(z["img_height"]).item()), int(np.asarray(z["img_width"]).item())]

    tracks: list[dict[str, Any]] = []
    if {"tr_start", "tr_len", "obs_fid", "obs_u", "obs_v"} <= keys:
        starts = np.asarray(z["tr_start"], dtype=np.int64)
        counts = np.asarray(z["tr_len"], dtype=np.int64)
        obs_fid = np.asarray(z["obs_fid"], dtype=np.int64)
        obs_u = np.asarray(z["obs_u"], dtype=np.float64)
        obs_v = np.asarray(z["obs_v"], dtype=np.float64)
        n_tr = len(starts)
        groups = np.asarray(z["tr_group"]) if "tr_group" in keys else None
        pids = np.asarray(z["tr_pid"], dtype=np.int64) if "tr_pid" in keys else np.arange(n_tr, dtype=np.int64)
        is_lp = np.asarray(z["is_low_parallax"], dtype=bool) if "is_low_parallax" in keys else np.zeros(n_tr, dtype=bool)
        is_st = np.asarray(z["is_short_track"], dtype=bool) if "is_short_track" in keys else (counts == 2)
        parallax = np.asarray(z["tr_parallax_deg"], dtype=np.float64) if "tr_parallax_deg" in keys else np.full(n_tr, np.nan)
        baseline = np.asarray(z["tr_baseline_m"], dtype=np.float64) if "tr_baseline_m" in keys else np.full(n_tr, np.nan)
        dlt_ok = np.asarray(z["tr_dlt_ok"], dtype=bool) if "tr_dlt_ok" in keys else np.zeros(n_tr, dtype=bool)
        dlt_reproj = np.asarray(z["tr_dlt_reproj_px"], dtype=np.float64) if "tr_dlt_reproj_px" in keys else np.full(n_tr, np.nan)
        dlt_xyz = np.asarray(z["tr_dlt_xyz_raw"], dtype=np.float64) if "tr_dlt_xyz_raw" in keys else None
        colmap_xyz = np.asarray(z["tr_colmap_xyz_raw"], dtype=np.float64) if "tr_colmap_xyz_raw" in keys else None

        # Also read image size & scale from sibling JSON metadata if present
        json_path = npz_path.with_suffix(".json")
        if json_path.is_file():
            try:
                ja = json.loads(json_path.read_text(encoding="utf-8"))
                cams_meta = ja.get("phase0_db_inventory", {}).get("cameras", [])
                if cams_meta and isinstance(cams_meta, list):
                    meta["img_hw"] = [int(cams_meta[0].get("height", 376)), int(cams_meta[0].get("width", 1241))]
            except Exception:
                pass

        for i in range(n_tr):
            s = int(starts[i])
            c = int(counts[i])
            if c < 2:
                continue
            grp = _normalize_track_group(groups[i]) if groups is not None else "G4"
            sfm_x = colmap_xyz[i] if (colmap_xyz is not None and np.all(np.isfinite(colmap_xyz[i]))) else None
            dlt_x = dlt_xyz[i] if (dlt_xyz is not None and bool(dlt_ok[i]) and np.all(np.isfinite(dlt_xyz[i]))) else None
            rec = {
                "track_id": int(i),
                "pid": int(pids[i]),
                "group": grp,
                "is_low_parallax": bool(is_lp[i]),
                "is_short_track": bool(is_st[i]),
                "parallax_deg_a": float(parallax[i]) if np.isfinite(parallax[i]) else None,
                "baseline_m_a": float(baseline[i]) if np.isfinite(baseline[i]) else None,
                "dlt_ok_a": bool(dlt_ok[i]),
                "dlt_reproj_px_a": float(dlt_reproj[i]) if np.isfinite(dlt_reproj[i]) else None,
                "fids": obs_fid[s : s + c],
                "uvs": np.column_stack([obs_u[s : s + c], obs_v[s : s + c]]),
                "sfm_xyz_w": sfm_x,
                "dlt_xyz_raw": dlt_x,
                "track_len": int(c),
            }
            tracks.append(rec)
    elif {"obs_starts", "obs_counts", "obs_fid", "obs_u", "obs_v"} <= keys:
        starts = np.asarray(z["obs_starts"], dtype=np.int64)
        counts = np.asarray(z["obs_counts"], dtype=np.int64)
        obs_fid = np.asarray(z["obs_fid"], dtype=np.int64)
        obs_u = np.asarray(z["obs_u"], dtype=np.float64)
        obs_v = np.asarray(z["obs_v"], dtype=np.float64)
        n_tr = len(starts)
        groups = z["track_group"] if "track_group" in keys else (z["track_grp"] if "track_grp" in keys else None)
        pids = np.asarray(z["track_pid"], dtype=np.int64) if "track_pid" in keys else np.arange(n_tr, dtype=np.int64)
        xyzs = np.asarray(z["track_xyz"], dtype=np.float64) if "track_xyz" in keys else None
        has_xyz = np.asarray(z["track_has_xyz"], dtype=bool) if "track_has_xyz" in keys else None
        for i in range(n_tr):
            s = int(starts[i])
            c = int(counts[i])
            if c < 2:
                continue
            grp = _normalize_track_group(groups[i]) if groups is not None else "G0"
            xyz_i = xyzs[i] if (xyzs is not None and (has_xyz is None or bool(has_xyz[i]))) else None
            if xyz_i is not None and not np.all(np.isfinite(xyz_i)):
                xyz_i = None
            tracks.append(
                {
                    "track_id": int(i),
                    "pid": int(pids[i]),
                    "group": grp,
                    "is_low_parallax": False,
                    "is_short_track": bool(c == 2),
                    "fids": obs_fid[s : s + c],
                    "uvs": np.column_stack([obs_u[s : s + c], obs_v[s : s + c]]),
                    "sfm_xyz_w": xyz_i,
                    "track_len": int(c),
                }
            )
    else:
        raise KeyError(
            f"Unrecognized Agent A schema in {npz_path}. Found keys: {sorted(keys)}"
        )
    return tracks, meta, npz_path


# ---------------------------------------------------------------------------
# 4. Spectral & Information Matrix Analysis Helpers
# ---------------------------------------------------------------------------
def _effective_rank(eigs: np.ndarray) -> float:
    pos = np.maximum(np.asarray(eigs, dtype=np.float64), 0.0)
    tot = float(np.sum(pos))
    if tot <= 1e-18:
        return 0.0
    p = pos / tot
    p = p[p > 1e-18]
    return float(math.exp(-np.sum(p * np.log(p))))


def _schur_t_given_r(H6: np.ndarray, rcond: float = 1e-12) -> tuple[np.ndarray, bool]:
    """Compute rotation-marginalized translation information `H_{t|R}`."""
    H_rr = 0.5 * (H6[:3, :3] + H6[:3, :3].T)
    H_rt = H6[:3, 3:6]
    H_tt = 0.5 * (H6[3:6, 3:6] + H6[3:6, 3:6].T)
    eigs_r = np.linalg.eigvalsh(H_rr)
    deg = bool(len(eigs_r) < 3 or eigs_r[0] <= rcond * max(float(eigs_r[-1]), 1.0))
    H_rr_pinv = np.linalg.pinv(H_rr, rcond=rcond)
    H_schur = H_tt - H_rt.T @ H_rr_pinv @ H_rt
    H_schur = 0.5 * (H_schur + H_schur.T)
    return H_schur, deg


def summarize_information_matrix(H6: np.ndarray, label: str = "") -> dict[str, Any]:
    """Spectral summary of a symmetric 6x6 PSD information matrix."""
    H = 0.5 * (np.asarray(H6, dtype=np.float64) + np.asarray(H6, dtype=np.float64).T)
    H_rr = H[:3, :3]
    H_tt = H[3:6, 3:6]
    H_schur, schur_deg = _schur_t_given_r(H)

    eigs_6 = np.linalg.eigvalsh(H)
    eigs_r = np.linalg.eigvalsh(H_rr)
    eigs_t, vecs_t = np.linalg.eigh(H_tt)
    eigs_s, vecs_s = np.linalg.eigh(H_schur)

    def _cond(eigs: np.ndarray) -> float | None:
        mn, mx = float(eigs[0]), float(eigs[-1])
        if mx <= 1e-18 or mn <= 1e-15:
            return None
        return float(mx / mn)

    v_min_t = vecs_t[:, 0]
    v_min_s = vecs_s[:, 0]
    return {
        "label": label,
        "trace_6": float(np.trace(H)),
        "trace_R": float(np.trace(H_rr)),
        "trace_t": float(np.trace(H_tt)),
        "eigs_6": [float(v) for v in eigs_6],
        "eigs_R": [float(v) for v in eigs_r],
        "eigs_t": [float(v) for v in eigs_t],
        "eigs_t_given_R": [float(v) for v in eigs_s],
        "eff_rank_6": _effective_rank(eigs_6),
        "eff_rank_R": _effective_rank(eigs_r),
        "eff_rank_t": _effective_rank(eigs_t),
        "eff_rank_t_given_R": _effective_rank(eigs_s),
        "cond_6": _cond(eigs_6),
        "cond_R": _cond(eigs_r),
        "cond_t": _cond(eigs_t),
        "cond_t_given_R": _cond(eigs_s),
        "schur_deg": bool(schur_deg),
        "v_min_t": [float(v) for v in v_min_t],
        "v_min_t_given_R": [float(v) for v in v_min_s],
    }


def concentration_stats(counts: dict[Any, int]) -> dict[str, Any]:
    total = int(sum(counts.values()))
    if total <= 0:
        return {"n_unique": 0, "total": 0, "hhi": None, "eff_count": 0.0, "top1_share": None}
    vals = np.array(list(counts.values()), dtype=np.float64)
    p = vals / float(total)
    hhi = float(np.sum(p * p))
    return {
        "n_unique": int(len(counts)),
        "total": total,
        "hhi": hhi,
        "eff_count": float(1.0 / max(hhi, 1e-12)),
        "top1_share": float(np.max(p)),
    }


# ---------------------------------------------------------------------------
# 5. Per-Track Evaluation (Multiprocessing-Friendly Core)
# ---------------------------------------------------------------------------
def _select_held_out_split(valid_indices: list[int]) -> tuple[int, list[int], list[int]]:
    """Strict GT-free held-out split of a track's registered observations.

    - `len >= 3`: source = first, selection = middle obs, held-out targets = last.
    - `len == 2`: source = first, selection = [], held-out target = second.
    """
    m = len(valid_indices)
    if m == 2:
        return valid_indices[0], [], [valid_indices[1]]
    src = valid_indices[0]
    tgt = [valid_indices[-1]]
    sel = valid_indices[1:-1]
    return src, sel, tgt


def evaluate_single_track(
    track: dict[str, Any],
    bundle: dict[str, Any],
    *,
    sigma_px: float = DEFAULT_PIXEL_NOISE_SIGMA,
    f_scale_px: float = DT_F_SCALE_PX,
) -> dict[str, Any]:
    """Evaluate a single track across conditions/modes with strict held-out split."""
    K = bundle["K"]
    fid_to_pose = bundle["fid_to_pgo_pose"]
    windows = bundle["windows"]
    fids = track["fids"]
    uvs = track["uvs"]
    grp = track["group"]

    # Strictly use PGO poses only (stride-2 even frames); NEVER mix GLIM and PGO poses.
    reg_idxs: list[int] = []
    n_missing_pose = 0
    n_odd_fid = 0
    for k in range(len(fids)):
        fk = int(fids[k])
        if fk in fid_to_pose:
            reg_idxs.append(k)
        else:
            n_missing_pose += 1
            if (fk % 2) != 0:
                n_odd_fid += 1
    if len(reg_idxs) < 2:
        return {
            "track_id": track["track_id"],
            "group": grp,
            "skipped": True,
            "reason": "lt2_pgo_obs",
            "pose_source": "missing" if len(reg_idxs) == 0 else "pgo_partial",
            "n_missing_pose_obs": int(n_missing_pose),
            "n_odd_fid_obs": int(n_odd_fid),
        }

    src_k, sel_ks, tgt_ks = _select_held_out_split(reg_idxs)
    fid_i = int(fids[src_k])
    u_i = uvs[src_k]
    T_W_Li = fid_to_pose[fid_i]
    T_Li_W = np.linalg.inv(T_W_Li)
    win_cands_i = _candidate_windows_for_fid(bundle, fid_i)

    # First perform GT-free plane association at X_C3 (primary extrinsic)
    X_c3 = bundle["extrinsics"]["X_C3"]
    hit_c3 = intersect_ray_with_windows(u_i, K, X_c3, T_W_Li, windows, win_cands_i)
    fixed_assoc = (hit_c3["wi"], hit_c3["pi"]) if hit_c3 is not None else None

    obs_records: list[dict[str, Any]] = []
    # Also compute diagnostic visual triangulation (strictly excluding held-out tgt if len >= 3)
    vis_tri_idxs = [src_k] + sel_ks if len(sel_ks) >= 1 else [src_k, tgt_ks[0]]
    vis_tri_is_heldout = len(sel_ks) >= 1

    inv_sig2 = 1.0 / max(sigma_px * sigma_px, 1e-12)

    for cond in CONDITIONS:
        X = bundle["extrinsics"][cond]
        # Camera-from-world poses for visual baselines
        T_C_W_map: dict[int, np.ndarray] = {}
        for k in reg_idxs:
            T_W_Lk = fid_to_pose[int(fids[k])]
            T_C_W_map[k] = X @ np.linalg.inv(T_W_Lk)

        vis_uvs = np.array([uvs[k] for k in vis_tri_idxs], dtype=np.float64)
        vis_poses = [T_C_W_map[k] for k in vis_tri_idxs]
        P_vis_w, vis_ok = triangulate_multiview_dlt(vis_uvs, K, vis_poses)

        for mode in EVAL_MODES:
            if mode == "fixed_assoc":
                if fixed_assoc is None:
                    continue
                hit_i = (
                    hit_c3
                    if cond == "X_C3"
                    else intersect_ray_with_windows(
                        u_i, K, X, T_W_Li, windows, win_cands_i, forced_assoc=fixed_assoc
                    )
                )
            else:
                hit_i = (
                    hit_c3
                    if cond == "X_C3"
                    else intersect_ray_with_windows(u_i, K, X, T_W_Li, windows, win_cands_i)
                )
            if hit_i is None:
                continue

            o_i_w = T_W_Li[:3, :3] @ (-X[:3, :3].T @ X[:3, 3]) + T_W_Li[:3, 3]
            n_tgt = len(tgt_ks)
            for tgt_k in tgt_ks:
                fid_j = int(fids[tgt_k])
                if fid_j == fid_i:
                    continue
                u_j = uvs[tgt_k]
                T_W_Lj = fid_to_pose[fid_j]
                T_Lj_W = np.linalg.inv(T_W_Lj)
                A_ji = T_Lj_W @ T_W_Li
                A_ij = T_Li_W @ T_W_Lj

                r_ij, J_tot, J_fix, P_i_L, ok_ij = plane_guided_reproj_residual_and_jacobian(
                    u_i, u_j, K, X, A_ji, hit_i["n_l"], hit_i["b_l"]
                )
                if not ok_ij:
                    continue
                e_ij = float(np.linalg.norm(r_ij))

                # Backward check & 3D consistency (GT-free plane hit on target frame j)
                win_cands_j = _candidate_windows_for_fid(bundle, fid_j)
                hit_j = intersect_ray_with_windows(u_j, K, X, T_W_Lj, windows, win_cands_j)
                e_ji = float("nan")
                e_sym = e_ij
                e_3d = float("nan")
                phys_id: dict[str, Any] | None = None
                if hit_j is not None:
                    r_ji, _, _, P_j_L, ok_ji = plane_guided_reproj_residual_and_jacobian(
                        u_j, u_i, K, X, A_ij, hit_j["n_l"], hit_j["b_l"]
                    )
                    if ok_ji:
                        e_ji = float(np.linalg.norm(r_ji))
                        e_sym = 0.5 * (e_ij + e_ji)
                    P_i_in_j = A_ji[:3, :3] @ P_i_L + A_ji[:3, 3]
                    e_3d = float(np.linalg.norm(P_i_in_j - P_j_L))
                    phys_id = check_physical_plane_identity(hit_i, hit_j)

                # Baselines evaluated on SAME target obs
                e_sfm = float("nan")
                if track.get("sfm_xyz_w") is not None:
                    uv_sfm, z_sfm = reproject_world_point(K, T_C_W_map[tgt_k], track["sfm_xyz_w"])
                    if z_sfm > MIN_Z_CAM_M and np.all(np.isfinite(uv_sfm)):
                        e_sfm = float(np.linalg.norm(uv_sfm - u_j))
                e_vis = float("nan")
                if vis_ok:
                    uv_vis, z_vis = reproject_world_point(K, T_C_W_map[tgt_k], P_vis_w)
                    if z_vis > MIN_Z_CAM_M and np.all(np.isfinite(uv_vis)):
                        e_vis = float(np.linalg.norm(uv_vis - u_j))

                o_j_w = T_W_Lj[:3, :3] @ (-X[:3, :3].T @ X[:3, 3]) + T_W_Lj[:3, 3]
                parallax_deg = compute_parallax_deg(o_i_w, o_j_w, hit_i["p_w"])

                # Jacobian comparison metrics
                nrm_tot = float(np.linalg.norm(J_tot))
                nrm_fix = float(np.linalg.norm(J_fix))
                rel_diff_j = float(np.linalg.norm(J_tot - J_fix) / max(nrm_tot, 1e-12))

                # Cauchy weight for GT gradient bias (used only for X_GT post-hoc)
                w_cauchy = 1.0 / (1.0 + (e_ij / max(f_scale_px, 1e-12)) ** 2)

                obs_records.append(
                    {
                        "cond": cond,
                        "mode": mode,
                        "group": grp,
                        "is_low_parallax": bool(track.get("is_low_parallax", False)),
                        "is_short_track": bool(track.get("is_short_track", track["track_len"] == 2)),
                        "track_id": int(track["track_id"]),
                        "track_len": int(track["track_len"]),
                        "n_tgt": int(n_tgt),
                        "fid_i": int(fid_i),
                        "fid_j": int(fid_j),
                        "u_i": [float(u_i[0]), float(u_i[1])],
                        "u_j": [float(u_j[0]), float(u_j[1])],
                        "e_ij": e_ij,
                        "e_ji": e_ji,
                        "e_sym": e_sym,
                        "e_3d": e_3d,
                        "e_sfm": e_sfm,
                        "e_vis": e_vis,
                        "vis_tri_heldout": bool(vis_tri_is_heldout),
                        "depth_m": float(hit_i["lam"]),
                        "parallax_deg": float(parallax_deg),
                        "grazing_cos": float(hit_i["grazing_cos"]),
                        "wi": int(hit_i["wi"]),
                        "cluster_id": int(hit_i["cluster_id"]),
                        "plane_grp": int(hit_i["plane_grp"]),
                        "used_hull": bool(hit_i["used_hull"]),
                        "ambiguous": bool(hit_i["ambiguous"]),
                        "phys_same_plane": None if phys_id is None else bool(phys_id["same_plane"]),
                        "phys_same_window": None if phys_id is None else bool(phys_id["same_window"]),
                        "phys_same_cluster": None if phys_id is None else bool(phys_id["same_cluster"]),
                        "phys_normal_cos": float("nan") if phys_id is None else float(phys_id["normal_cos"]),
                        "phys_offset_diff_m": float("nan") if phys_id is None else float(phys_id["offset_diff_m"]),
                        "j_tot_norm": nrm_tot,
                        "j_fix_norm": nrm_fix,
                        "j_rel_diff": rel_diff_j,
                        "H_tot": (J_tot.T @ J_tot) * inv_sig2,
                        "H_fix": (J_fix.T @ J_fix) * inv_sig2,
                        "g_unw": (J_tot.T @ r_ij) * inv_sig2,
                        "g_w": (J_tot.T @ r_ij) * (inv_sig2 * w_cauchy),
                        "w_cauchy": float(w_cauchy),
                    }
                )

    return {
        "track_id": int(track["track_id"]),
        "group": grp,
        "skipped": False,
        "pose_source": "pgo",
        "n_missing_pose_obs": int(n_missing_pose),
        "n_odd_fid_obs": int(n_odd_fid),
        "n_obs_records": len(obs_records),
        "obs_records": obs_records,
    }


# ---------------------------------------------------------------------------
# 6. Aggregation: Validation, Strata, Information Diagnosis, GT Gradient Bias
# ---------------------------------------------------------------------------
def _dist_stats(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "med": None, "p90": None, "mean": None}
    return {
        "n": int(len(arr)),
        "med": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "mean": float(np.mean(arr)),
    }


def _pass_rates(vals: list[float] | np.ndarray) -> dict[str, float | None]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {f"lt_{int(t)}px": None for t in REPROJ_THRESHOLDS_PX}
    return {f"lt_{int(t)}px": float(np.mean(arr < t)) for t in REPROJ_THRESHOLDS_PX}


def _spatial_coverage(uvs: list[list[float]], img_hw: tuple[int, int]) -> dict[str, Any]:
    if not uvs:
        return {"occ_cells": 0, "total_cells": COVERAGE_GRID_RC[0] * COVERAGE_GRID_RC[1], "frac": 0.0}
    h, w = img_hw
    rows, cols = COVERAGE_GRID_RC
    cells: set[tuple[int, int]] = set()
    for u, v in uvs:
        r = int(np.clip(int(v * rows / max(h, 1)), 0, rows - 1))
        c = int(np.clip(int(u * cols / max(w, 1)), 0, cols - 1))
        cells.add((r, c))
    tot = rows * cols
    return {"occ_cells": int(len(cells)), "total_cells": tot, "frac": float(len(cells) / tot)}


def _summarize_obs_bucket(recs: list[dict[str, Any]], img_hw: tuple[int, int]) -> dict[str, Any]:
    if not recs:
        return {"n_obs": 0, "n_tracks": 0}
    e_ij = [r["e_ij"] for r in recs]
    e_ji = [r["e_ji"] for r in recs]
    e_sym = [r["e_sym"] for r in recs]
    e_3d = [r["e_3d"] for r in recs]
    e_sfm = [r["e_sfm"] for r in recs]
    e_vis = [r["e_vis"] for r in recs]
    depths = [r["depth_m"] for r in recs]
    pars = [r["parallax_deg"] for r in recs]

    win_counts: dict[int, int] = {}
    clu_counts: dict[int, int] = {}
    pgrp_counts: dict[str, int] = {name: 0 for name in PLANE_GROUP_NAMES.values()}
    track_ids: set[int] = set()
    same_plane_vals: list[float] = []
    same_win_vals: list[float] = []
    same_clu_vals: list[float] = []
    ncos_vals: list[float] = []
    odiff_vals: list[float] = []
    uv_list: list[list[float]] = []

    for r in recs:
        track_ids.add(r["track_id"])
        win_counts[r["wi"]] = win_counts.get(r["wi"], 0) + 1
        clu_counts[r["cluster_id"]] = clu_counts.get(r["cluster_id"], 0) + 1
        pg_name = PLANE_GROUP_NAMES.get(r["plane_grp"], f"P{r['plane_grp']}")
        pgrp_counts[pg_name] = pgrp_counts.get(pg_name, 0) + 1
        uv_list.append(r["u_j"])
        if r["phys_same_plane"] is not None:
            same_plane_vals.append(1.0 if r["phys_same_plane"] else 0.0)
            same_win_vals.append(1.0 if r["phys_same_window"] else 0.0)
            same_clu_vals.append(1.0 if r["phys_same_cluster"] else 0.0)
            ncos_vals.append(r["phys_normal_cos"])
            odiff_vals.append(r["phys_offset_diff_m"])

    return {
        "n_obs": int(len(recs)),
        "n_tracks": int(len(track_ids)),
        "plane_guided": {
            "e_ij": _dist_stats(e_ij),
            "e_ji": _dist_stats(e_ji),
            "e_sym": _dist_stats(e_sym),
            "e_3d_m": _dist_stats(e_3d),
            "pass_rates_e_ij": _pass_rates(e_ij),
            "pass_rates_e_sym": _pass_rates(e_sym),
        },
        "sfm_orig": {
            "e_reproj": _dist_stats(e_sfm),
            "pass_rates": _pass_rates(e_sfm),
        },
        "vis_tri_diag": {
            "e_reproj": _dist_stats(e_vis),
            "pass_rates": _pass_rates(e_vis),
            "heldout_frac": float(np.mean([1.0 if r["vis_tri_heldout"] else 0.0 for r in recs])),
        },
        "physical_plane_identity": {
            "n_checked": int(len(same_plane_vals)),
            "same_plane_frac": float(np.mean(same_plane_vals)) if same_plane_vals else None,
            "same_window_frac": float(np.mean(same_win_vals)) if same_win_vals else None,
            "same_cluster_frac": float(np.mean(same_clu_vals)) if same_clu_vals else None,
            "normal_cos_med": _dist_stats(ncos_vals)["med"],
            "offset_diff_m_med": _dist_stats(odiff_vals)["med"],
        },
        "depth_m": _dist_stats(depths),
        "parallax_deg": _dist_stats(pars),
        "plane_group_counts": pgrp_counts,
        "cluster_concentration": concentration_stats(clu_counts),
        "window_concentration": concentration_stats(win_counts),
        "image_spatial_coverage": _spatial_coverage(uv_list, img_hw),
        "hull_used_frac": float(np.mean([1.0 if r["used_hull"] else 0.0 for r in recs])),
        "ambiguous_frac": float(np.mean([1.0 if r["ambiguous"] else 0.0 for r in recs])),
    }


def _bin_label(val: float, bins: tuple[tuple[Any, Any], ...], suffix: str = "") -> str:
    for lo, hi in bins:
        if lo <= val <= hi:
            return f"{lo}_{hi}{suffix}"
    return "other"


def aggregate_sequence_results(
    seq: str,
    track_results: list[dict[str, Any]],
    surf_info: dict[str, Any],
    img_hw: tuple[int, int],
    *,
    sigma_px: float = DEFAULT_PIXEL_NOISE_SIGMA,
    f_scale_px: float = DT_F_SCALE_PX,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Aggregate per-track results into Part B JSON summary and NPZ arrays."""
    all_recs: list[dict[str, Any]] = []
    skipped_by_grp: dict[str, int] = {}
    n_obs_missing_pose = 0
    n_obs_odd_fid = 0
    missing_pose_tracks_by_grp: dict[str, int] = {}
    for tr in track_results:
        mp = int(tr.get("n_missing_pose_obs", 0))
        n_obs_missing_pose += mp
        n_obs_odd_fid += int(tr.get("n_odd_fid_obs", 0))
        if mp > 0:
            g = tr.get("group", "UNK")
            missing_pose_tracks_by_grp[g] = missing_pose_tracks_by_grp.get(g, 0) + 1
        if tr.get("skipped"):
            g = tr.get("group", "UNK")
            skipped_by_grp[g] = skipped_by_grp.get(g, 0) + 1
        else:
            all_recs.extend(tr["obs_records"])

    # 1. Multi-view validation table: cond -> mode -> group -> summary
    validation: dict[str, Any] = {}
    for cond in CONDITIONS:
        validation[cond] = {}
        for mode in EVAL_MODES:
            bucket = [r for r in all_recs if r["cond"] == cond and r["mode"] == mode]
            per_grp = {"ALL": _summarize_obs_bucket(bucket, img_hw)}
            for g in TRACK_GROUPS:
                if g == "G5":
                    gb = [r for r in bucket if r["group"] == "G4" and r.get("is_low_parallax", False)]
                elif g == "G6":
                    gb = [r for r in bucket if r["group"] == "G4" and r.get("is_short_track", r["track_len"] == 2)]
                else:
                    gb = [r for r in bucket if r["group"] == g]
                if gb:
                    per_grp[g] = _summarize_obs_bucket(gb, img_hw)
            validation[cond][mode] = per_grp

    # 2. Covariate-controlled strata (primary: X_C3, fixed_assoc)
    c3_recs = [r for r in all_recs if r["cond"] == "X_C3" and r["mode"] == "fixed_assoc"]
    strata: dict[str, dict[str, Any]] = {
        "depth_m": {},
        "parallax_deg": {},
        "track_len": {},
        "plane_group": {},
    }
    for r in c3_recs:
        dk = _bin_label(r["depth_m"], DEPTH_BINS_M, "m")
        strata["depth_m"].setdefault(dk, []).append(r)
        pk = _bin_label(r["parallax_deg"], PARALLAX_BINS_DEG, "deg")
        strata["parallax_deg"].setdefault(pk, []).append(r)
        tk = _bin_label(r["track_len"], TRACK_LEN_BINS, "")
        strata["track_len"].setdefault(tk, []).append(r)
        pg = PLANE_GROUP_NAMES.get(r["plane_grp"], f"P{r['plane_grp']}")
        strata["plane_group"].setdefault(pg, []).append(r)
    strata_summary = {
        axis: {k: _summarize_obs_bucket(v, img_hw) for k, v in sorted(d.items())}
        for axis, d in strata.items()
    }

    # 3. Calibration Information Diagnosis (strictly separated units!)
    H_surf = surf_info["H_surface"]
    surf_spec = summarize_information_matrix(H_surf, label="H_surface_metric")
    v_min_surf = np.asarray(surf_spec["v_min_t"], dtype=np.float64)
    v_min_surf_schur = np.asarray(surf_spec["v_min_t_given_R"], dtype=np.float64)

    H_new_tot = np.zeros((6, 6), dtype=np.float64)
    H_new_fix = np.zeros((6, 6), dtype=np.float64)
    H_new_tn = np.zeros((6, 6), dtype=np.float64)
    H_by_grp: dict[str, np.ndarray] = {}
    H_by_pgrp: dict[str, np.ndarray] = {}
    clu_counts_c3: dict[int, int] = {}
    win_counts_c3: dict[int, int] = {}
    j_tot_norms: list[float] = []
    j_fix_norms: list[float] = []
    j_rel_diffs: list[float] = []

    for r in c3_recs:
        Ht = r["H_tot"]
        Hf = r["H_fix"]
        w_tn = 1.0 / max(float(r["n_tgt"]), 1.0)
        H_new_tot += Ht
        H_new_fix += Hf
        H_new_tn += Ht * w_tn
        g = r["group"]
        sub_keys = [g]
        if g == "G4" and r.get("is_low_parallax", False):
            sub_keys.append("G5")
        if g == "G4" and r.get("is_short_track", r["track_len"] == 2):
            sub_keys.append("G6")
        for sk in sub_keys:
            H_by_grp[sk] = H_by_grp.get(sk, np.zeros((6, 6), dtype=np.float64)) + Ht
        pg = PLANE_GROUP_NAMES.get(r["plane_grp"], f"P{r['plane_grp']}")
        H_by_pgrp[pg] = H_by_pgrp.get(pg, np.zeros((6, 6), dtype=np.float64)) + Ht
        clu_counts_c3[r["cluster_id"]] = clu_counts_c3.get(r["cluster_id"], 0) + 1
        win_counts_c3[r["wi"]] = win_counts_c3.get(r["wi"], 0) + 1
        j_tot_norms.append(r["j_tot_norm"])
        j_fix_norms.append(r["j_fix_norm"])
        j_rel_diffs.append(r["j_rel_diff"])

    def _dir_info(H6: np.ndarray, v: np.ndarray) -> dict[str, float]:
        Hs, _ = _schur_t_given_r(H6)
        return {
            "raw_tt": float(v @ H6[3:6, 3:6] @ v),
            "schur_t_given_R": float(v @ Hs @ v),
        }

    info_diagnosis = {
        "whitening": {
            "sigma_px": float(sigma_px),
            "note": (
                "H_new is whitened by 1/sigma_px^2 (dimensionless per unit pixel variance). "
                "H_surface is in metric IRLS units (m^-2 / rad^-2, Cauchy f_scale=0.1m). "
                "They are reported SEPARATELY and NEVER summed unwhitened."
            ),
        },
        "surface": {
            "available": bool(surf_info.get("available", False)),
            "units": surf_info.get("units", ""),
            "iter": surf_info.get("iter"),
            "n_obs": surf_info.get("n_obs", 0),
            "spectrum": surf_spec,
        },
        "new_total_J_total": {
            "spectrum": summarize_information_matrix(H_new_tot, label="H_new_total_whitened"),
            "dir_info_at_surface_v_min": _dir_info(H_new_tot, v_min_surf),
            "dir_info_at_surface_v_min_schur": _dir_info(H_new_tot, v_min_surf_schur),
        },
        "new_fixed_J_fixed_P": {
            "spectrum": summarize_information_matrix(H_new_fix, label="H_new_fixed_P_whitened"),
            "dir_info_at_surface_v_min": _dir_info(H_new_fix, v_min_surf),
            "dir_info_at_surface_v_min_schur": _dir_info(H_new_fix, v_min_surf_schur),
        },
        "new_track_normalized": {
            "spectrum": summarize_information_matrix(H_new_tn, label="H_new_tracknorm_whitened"),
            "dir_info_at_surface_v_min": _dir_info(H_new_tn, v_min_surf),
        },
        "by_track_group": {
            g: {
                "dir_info_at_surface_v_min": _dir_info(Hm, v_min_surf),
                "trace_t": float(np.trace(Hm[3:6, 3:6])),
                "trace_R": float(np.trace(Hm[:3, :3])),
                "eff_rank_t": _effective_rank(np.linalg.eigvalsh(Hm[3:6, 3:6])),
            }
            for g, Hm in sorted(H_by_grp.items())
        },
        "by_plane_group": {
            pg: {
                "dir_info_at_surface_v_min": _dir_info(Hm, v_min_surf),
                "trace_t": float(np.trace(Hm[3:6, 3:6])),
                "trace_R": float(np.trace(Hm[:3, :3])),
                "eff_rank_t": _effective_rank(np.linalg.eigvalsh(Hm[3:6, 3:6])),
            }
            for pg, Hm in sorted(H_by_pgrp.items())
        },
        "plane_cluster_concentration": concentration_stats(clu_counts_c3),
        "window_concentration": concentration_stats(win_counts_c3),
        "jacobian_total_vs_fixed_P": {
            "j_total_norm": _dist_stats(j_tot_norms),
            "j_fixed_P_norm": _dist_stats(j_fix_norms),
            "relative_diff": _dist_stats(j_rel_diffs),
        },
    }

    # 4. Post-hoc GT Gradient Bias at X_GT (primary: fixed_assoc from GT-free X_C3)
    gt_recs = [r for r in all_recs if r["cond"] == "X_GT" and r["mode"] == "fixed_assoc"]
    g_unw = np.zeros(6, dtype=np.float64)
    g_w = np.zeros(6, dtype=np.float64)
    H_gt_tot = np.zeros((6, 6), dtype=np.float64)
    H_gt_w = np.zeros((6, 6), dtype=np.float64)
    g_by_pgrp: dict[str, dict[str, np.ndarray]] = {}
    g_by_tgrp: dict[str, dict[str, np.ndarray]] = {}
    g_by_tier: dict[str, dict[str, np.ndarray]] = {
        "G0": {"unw": np.zeros(6), "w": np.zeros(6), "n": np.zeros(1)},
        "G1_G3": {"unw": np.zeros(6), "w": np.zeros(6), "n": np.zeros(1)},
        "G4_G5_G6": {"unw": np.zeros(6), "w": np.zeros(6), "n": np.zeros(1)},
    }

    for r in gt_recs:
        gu = r["g_unw"]
        gw = r["g_w"]
        g_unw += gu
        g_w += gw
        H_gt_tot += r["H_tot"]
        H_gt_w += r["H_tot"] * r["w_cauchy"]

        pg = PLANE_GROUP_NAMES.get(r["plane_grp"], f"P{r['plane_grp']}")
        d_pg = g_by_pgrp.setdefault(pg, {"unw": np.zeros(6), "w": np.zeros(6), "n": np.zeros(1)})
        d_pg["unw"] += gu
        d_pg["w"] += gw
        d_pg["n"][0] += 1

        tg = r["group"]
        sub_tgs = [tg]
        if tg == "G4" and r.get("is_low_parallax", False):
            sub_tgs.append("G5")
        if tg == "G4" and r.get("is_short_track", r["track_len"] == 2):
            sub_tgs.append("G6")
        for stk in sub_tgs:
            d_tg = g_by_tgrp.setdefault(stk, {"unw": np.zeros(6), "w": np.zeros(6), "n": np.zeros(1)})
            d_tg["unw"] += gu
            d_tg["w"] += gw
            d_tg["n"][0] += 1

        if tg == "G0":
            tier = "G0"
        elif tg in ("G4", "G5", "G6"):
            tier = "G4_G5_G6"
        else:
            tier = "G1_G3"
        g_by_tier[tier]["unw"] += gu
        g_by_tier[tier]["w"] += gw
        g_by_tier[tier]["n"][0] += 1

    def _pack_grad(gu: np.ndarray, gw: np.ndarray, n_obs: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "unweighted": {
                "g6": [float(v) for v in gu],
                "rot_norm": float(np.linalg.norm(gu[:3])),
                "trans_norm": float(np.linalg.norm(gu[3:6])),
                "proj_surface_v_min": float(np.dot(gu[3:6], v_min_surf)),
            },
            "cauchy_weighted": {
                "g6": [float(v) for v in gw],
                "rot_norm": float(np.linalg.norm(gw[:3])),
                "trans_norm": float(np.linalg.norm(gw[3:6])),
                "proj_surface_v_min": float(np.dot(gw[3:6], v_min_surf)),
            },
        }
        if n_obs is not None:
            out["n_obs"] = int(n_obs)
        return out

    def _lin_step(H: np.ndarray, g: np.ndarray, damping: float = 1e-6) -> list[float]:
        if np.linalg.norm(g) < 1e-15 or float(np.trace(H)) < 1e-15:
            return [0.0] * 6
        Hs = 0.5 * (H + H.T) + damping * np.eye(6, dtype=np.float64)
        try:
            dxi = -np.linalg.solve(Hs, g)
        except np.linalg.LinAlgError:
            dxi = -np.linalg.pinv(Hs) @ g
        return [float(v) for v in dxi]

    dxi_unw = _lin_step(H_gt_tot, g_unw)
    dxi_w = _lin_step(H_gt_w, g_w)
    gt_gradient_bias = {
        "mode": "fixed_assoc_at_X_GT_posthoc_only",
        "f_scale_px": float(f_scale_px),
        "sigma_px": float(sigma_px),
        "n_obs": int(len(gt_recs)),
        "total": _pack_grad(g_unw, g_w, len(gt_recs)),
        "linearized_update": {
            "unweighted_dxi": dxi_unw,
            "unweighted_t_cm": float(np.linalg.norm(dxi_unw[3:6]) * 100.0),
            "unweighted_r_deg": float(math.degrees(np.linalg.norm(dxi_unw[:3]))),
            "cauchy_weighted_dxi": dxi_w,
            "cauchy_weighted_t_cm": float(np.linalg.norm(dxi_w[3:6]) * 100.0),
            "cauchy_weighted_r_deg": float(math.degrees(np.linalg.norm(dxi_w[:3]))),
        },
        "by_plane_group": {
            k: _pack_grad(v["unw"], v["w"], int(v["n"][0])) for k, v in sorted(g_by_pgrp.items())
        },
        "by_track_group": {
            k: _pack_grad(v["unw"], v["w"], int(v["n"][0])) for k, v in sorted(g_by_tgrp.items())
        },
        "by_tier": {
            k: _pack_grad(v["unw"], v["w"], int(v["n"][0])) for k, v in g_by_tier.items()
        },
    }

    summary = {
        "seq": seq,
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "status": "ok",
        "planes_frame": "world",
        "pose_source_audit": {
            "policy": "pgo_only_no_glim_fallback",
            "n_obs_missing_pose": int(n_obs_missing_pose),
            "n_obs_odd_fid": int(n_obs_odd_fid),
            "n_tracks_with_missing_pose": int(sum(missing_pose_tracks_by_grp.values())),
            "missing_pose_tracks_by_group": missing_pose_tracks_by_grp,
        },
        "n_tracks_input": int(len(track_results)),
        "n_tracks_skipped": int(sum(skipped_by_grp.values())),
        "skipped_by_group": skipped_by_grp,
        "n_obs_total": int(len(all_recs)),
        "validation": validation,
        "strata_c3_fixed": strata_summary,
        "information_diagnosis": info_diagnosis,
        "gt_gradient_bias": gt_gradient_bias,
    }

    # Compact NPZ payload
    npz_payload: dict[str, np.ndarray] = {
        "H_new_total": H_new_tot,
        "H_new_fixed": H_new_fix,
        "H_new_tracknorm": H_new_tn,
        "H_surface": H_surf,
        "v_min_surf": v_min_surf,
        "v_min_surf_schur": v_min_surf_schur,
        "g_gt_unw": g_unw,
        "g_gt_w": g_w,
        "H_gt_total": H_gt_tot,
        "H_gt_weighted": H_gt_w,
    }
    if all_recs:
        cond_map = {c: i for i, c in enumerate(CONDITIONS)}
        mode_map = {m: i for i, m in enumerate(EVAL_MODES)}
        grp_map = {g: i for i, g in enumerate(TRACK_GROUPS)}
        npz_payload["obs_cond_id"] = np.array([cond_map.get(r["cond"], -1) for r in all_recs], dtype=np.int16)
        npz_payload["obs_mode_id"] = np.array([mode_map.get(r["mode"], -1) for r in all_recs], dtype=np.int16)
        npz_payload["obs_group_id"] = np.array([grp_map.get(r["group"], -1) for r in all_recs], dtype=np.int16)
        npz_payload["obs_track_id"] = np.array([r["track_id"] for r in all_recs], dtype=np.int32)
        npz_payload["obs_plane_grp"] = np.array([r["plane_grp"] for r in all_recs], dtype=np.int16)
        npz_payload["obs_e_ij"] = np.array([r["e_ij"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_e_ji"] = np.array([r["e_ji"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_e_sym"] = np.array([r["e_sym"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_e_3d"] = np.array([r["e_3d"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_e_sfm"] = np.array([r["e_sfm"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_e_vis"] = np.array([r["e_vis"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_depth_m"] = np.array([r["depth_m"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_parallax_deg"] = np.array([r["parallax_deg"] for r in all_recs], dtype=np.float64)
        npz_payload["obs_j_rel_diff"] = np.array([r["j_rel_diff"] for r in all_recs], dtype=np.float64)

    return summary, npz_payload


# ---------------------------------------------------------------------------
# 7. Multiprocessing Sequence Runner
# ---------------------------------------------------------------------------
_MP_BUNDLE: dict[str, Any] | None = None
_MP_SIGMA_PX: float = DEFAULT_PIXEL_NOISE_SIGMA


def _init_mp_worker(seq: str, sigma_px: float) -> None:
    global _MP_BUNDLE, _MP_SIGMA_PX
    _MP_BUNDLE = load_seq_bundle_safe(seq, load_patches=True)
    _MP_SIGMA_PX = float(sigma_px)


def _eval_track_chunk(tracks_chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assert _MP_BUNDLE is not None
    return [evaluate_single_track(tr, _MP_BUNDLE, sigma_px=_MP_SIGMA_PX) for tr in tracks_chunk]


def run_sequence(
    seq: str,
    *,
    workers: int = 1,
    resume: bool = False,
    dry_run: bool = False,
    sigma_px: float = DEFAULT_PIXEL_NOISE_SIGMA,
    max_tracks: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = EXP113_CACHE / "part_b"
    out_json = out_dir / f"seq_{seq}.json"
    out_npz = out_dir / f"seq_{seq}.npz"

    tracks, part_a_meta, part_a_path = load_part_a_tracks(seq)
    if max_tracks is not None and len(tracks) > max_tracks:
        tracks = tracks[:max_tracks]

    bundle = load_seq_bundle_safe(seq, load_patches=True)
    expected_inputs = [part_a_path] + bundle["input_paths"]
    if resume and not dry_run and is_checkpoint_valid(out_json, expected_inputs):
        return json.loads(out_json.read_text(encoding="utf-8"))

    # Optional Agent B hook note
    agent_b = _try_import_agent_b()

    if workers > 1 and len(tracks) >= 128:
        chunk_size = max(32, len(tracks) // (workers * 4))
        chunks = [tracks[i : i + chunk_size] for i in range(0, len(tracks), chunk_size)]
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_mp_worker,
            initargs=(seq, sigma_px),
        ) as ex:
            for res_chunk in ex.map(_eval_track_chunk, chunks):
                results.extend(res_chunk)
    else:
        results = [evaluate_single_track(tr, bundle, sigma_px=sigma_px) for tr in tracks]

    surf_info = load_surface_info_matrix(seq)
    img_hw = (int(part_a_meta["img_hw"][0]), int(part_a_meta["img_hw"][1]))
    summary, npz_payload = aggregate_sequence_results(
        seq, results, surf_info, img_hw, sigma_px=sigma_px
    )
    summary["agent_b_imported"] = agent_b is not None
    summary["part_a_meta"] = part_a_meta
    summary["input_sigs"] = [file_stat_sig(p) for p in expected_inputs]
    summary["runtime_s"] = float(time.perf_counter() - t0)
    summary["peak_rss_mib"] = peak_rss_mib()
    summary["dry_run"] = bool(dry_run)

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
        np.savez_compressed(tmp_npz, **npz_payload)
        tmp_npz.replace(out_npz)
        write_json(out_json, summary)

    return summary


# ---------------------------------------------------------------------------
# 8. Fast Synthetic Self-Test (Limiting Cases + Jacobian Verification)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    K = np.array([[718.856, 0.0, 607.1928], [0.0, 718.856, 185.2157], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Random camera-from-LiDAR extrinsics similar to KITTI + general perturbation
    R_kitti = np.array(
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64
    )
    X0 = np.eye(4, dtype=np.float64)
    X0[:3, :3] = Rotation.from_rotvec(rng.normal(0.0, 0.08, 3)).as_matrix() @ R_kitti
    X0[:3, 3] = np.array([0.05, -0.06, -0.28], dtype=np.float64) + rng.normal(0.0, 0.1, 3)

    # Case 1: Total Analytic Jacobian vs Central Finite Differences across 25 random configs
    max_fd_err = 0.0
    max_fixed_diff = 0.0
    for _ in range(25):
        R_pert = Rotation.from_rotvec(rng.normal(0.0, 0.15, 3)).as_matrix()
        X = np.eye(4, dtype=np.float64)
        X[:3, :3] = R_pert @ X0[:3, :3]
        X[:3, 3] = X0[:3, 3] + rng.normal(0.0, 0.25, 3)

        A_ji = np.eye(4, dtype=np.float64)
        A_ji[:3, :3] = Rotation.from_rotvec(rng.normal(0.0, 0.12, 3)).as_matrix()
        A_ji[:3, 3] = rng.uniform([-2.5, -1.0, -0.3], [2.5, 1.0, 0.3])

        # Construct a guaranteed-valid visible 3D plane point in LiDAR frame i
        P_true_L = np.array([rng.uniform(5.0, 30.0), rng.uniform(-6.0, 6.0), rng.uniform(-2.0, 4.0)])
        n_i = rng.normal(0.0, 1.0, 3)
        n_i /= np.linalg.norm(n_i)
        # Ensure non-grazing ray
        o_L = -X[:3, :3].T @ X[:3, 3]
        ray = P_true_L - o_L
        if abs(np.dot(n_i, ray / np.linalg.norm(ray))) < 0.35:
            n_i = np.array([0.0, 0.0, 1.0]) if abs(ray[2] / np.linalg.norm(ray)) > 0.35 else np.array([1.0, 0.0, 0.0])
        b_i = -float(np.dot(n_i, P_true_L))

        # Project into frame i and frame j (+ small pixel offset)
        P_i_C = X[:3, :3] @ P_true_L + X[:3, 3]
        u_i = np.array([K[0, 0] * P_i_C[0] / P_i_C[2] + K[0, 2], K[1, 1] * P_i_C[1] / P_i_C[2] + K[1, 2]])
        P_j_L = A_ji[:3, :3] @ P_true_L + A_ji[:3, 3]
        P_j_C = X[:3, :3] @ P_j_L + X[:3, 3]
        u_j = np.array([K[0, 0] * P_j_C[0] / P_j_C[2] + K[0, 2], K[1, 1] * P_j_C[1] / P_j_C[2] + K[1, 2]]) + rng.normal(0.0, 5.0, 2)

        _, J_tot, J_fix, _, valid = plane_guided_reproj_residual_and_jacobian(u_i, u_j, K, X, A_ji, n_i, b_i)
        assert valid, "Random synthetic case unexpectedly invalid"
        J_fd = fd_jacobian(u_i, u_j, K, X, A_ji, n_i, b_i, eps=1e-6)
        err = float(np.max(np.abs(J_tot - J_fd)))
        max_fd_err = max(max_fd_err, err)
        max_fixed_diff = max(max_fixed_diff, float(np.max(np.abs(J_tot - J_fix))))

    assert max_fd_err < 1e-6, f"Total Jacobian FD mismatch: {max_fd_err}"
    assert max_fixed_diff > 1e-2, "Expected J_total to differ meaningfully from J_fixed_P"

    # Case 2: i == j (A_ji = I, u_j == u_i) -> zero residual & zero J_total
    P_t = np.array([7.0, 1.5, -2.5])
    n_t = np.array([0.05, -0.02, 0.9985])
    n_t /= np.linalg.norm(n_t)
    # Ensure guaranteed non-grazing angle (>30 deg) regardless of random X0
    o_t = -X0[:3, :3].T @ X0[:3, 3]
    if abs(float(np.dot(n_t, (P_t - o_t) / np.linalg.norm(P_t - o_t)))) < 0.35:
        n_t = np.array([-0.9, 0.2, 0.3]); n_t /= np.linalg.norm(n_t)
    b_t = -float(np.dot(n_t, P_t))
    P_c = X0[:3, :3] @ P_t + X0[:3, 3]
    u_same = np.array([K[0, 0] * P_c[0] / P_c[2] + K[0, 2], K[1, 1] * P_c[1] / P_c[2] + K[1, 2]])
    r_eq, Jt_eq, Jf_eq, P_eq, v_eq = plane_guided_reproj_residual_and_jacobian(
        u_same, u_same, K, X0, np.eye(4), n_t, b_t
    )
    assert v_eq
    eq_r_err = float(np.max(np.abs(r_eq)))
    eq_j_err = float(np.max(np.abs(Jt_eq)))
    assert eq_r_err < 1e-11 and eq_j_err < 1e-11
    assert float(np.max(np.abs(Jf_eq))) > 1.0  # Fixed-P falsely claims non-zero info!

    # Case 3: Normal sign-flip invariance
    A_test = np.eye(4)
    A_test[:3, 3] = np.array([-2.0, 0.3, 0.05])
    u_j_test = u_same + np.array([18.0, -4.0])
    r1, Jt1, Jf1, P1, v1 = plane_guided_reproj_residual_and_jacobian(u_same, u_j_test, K, X0, A_test, n_t, b_t)
    r2, Jt2, Jf2, P2, v2 = plane_guided_reproj_residual_and_jacobian(u_same, u_j_test, K, X0, A_test, -n_t, -b_t)
    assert v1 and v2
    flip_err = max(
        float(np.max(np.abs(r1 - r2))),
        float(np.max(np.abs(Jt1 - Jt2))),
        float(np.max(np.abs(Jf1 - Jf2))),
        float(np.max(np.abs(P1 - P2))),
    )
    assert flip_err < 1e-12

    # Case 4: A_ji = I with u_j != u_i -> zero J_total & zero information matrix H_new
    _, Jt_id, _, _, v_id = plane_guided_reproj_residual_and_jacobian(u_same, u_j_test, K, X0, np.eye(4), n_t, b_t)
    assert v_id
    id_info_norm = float(np.linalg.norm(Jt_id.T @ Jt_id))
    assert id_info_norm < 1e-22

    # Case 5: Grazing ray rejection
    o_L0 = -X0[:3, :3].T @ X0[:3, 3]
    d_C0 = np.array([(u_same[0] - K[0, 2]) / K[0, 0], (u_same[1] - K[1, 2]) / K[1, 1], 1.0])
    d_L0 = X0[:3, :3].T @ d_C0
    n_graz = np.cross(d_L0, np.array([0.0, 0.0, 1.0]))
    n_graz /= np.linalg.norm(n_graz)
    b_graz = -float(np.dot(n_graz, o_L0 + 10.0 * d_L0))
    _, _, _, _, v_graz = plane_guided_reproj_residual_and_jacobian(u_same, u_j_test, K, X0, A_test, n_graz, b_graz)
    assert not v_graz

    # Case 6: Depth out-of-range rejection (behind camera & too far)
    b_behind = -float(np.dot(n_t, o_L0 - 5.0 * d_L0))
    _, _, _, _, v_beh = plane_guided_reproj_residual_and_jacobian(u_same, u_j_test, K, X0, A_test, n_t, b_behind)
    b_far = -float(np.dot(n_t, o_L0 + 120.0 * d_L0))
    _, _, _, _, v_far = plane_guided_reproj_residual_and_jacobian(u_same, u_j_test, K, X0, A_test, n_t, b_far)
    assert (not v_beh) and (not v_far)

    # Case 7: End-to-end synthetic multi-view validation + info + GT gradient bias check
    T_W_L0 = np.eye(4)
    T_W_L1 = np.eye(4); T_W_L1[:3, 3] = np.array([2.5, 0.1, 0.0])
    T_W_L2 = np.eye(4); T_W_L2[:3, 3] = np.array([5.0, 0.25, 0.0])
    win_syn = {
        "wi": 0, "seg_id": 0, "win_id": 0, "anchor_frame": 1, "start_frame": 0, "end_frame": 3,
        "plane_c": np.array([[10.0, 0.0, -1.7], [12.0, 5.0, 0.5]], dtype=np.float64),
        "plane_n": np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
        "plane_d": np.array([1.7, 5.0], dtype=np.float64),
        "plane_th": np.array([0.02, 0.03], dtype=np.float64),
        "plane_npts": np.array([500, 400], dtype=np.int64),
        "plane_extent_m": np.array([20.0, 20.0], dtype=np.float64),
        "plane_patch_radius_m": np.array([15.0, 15.0], dtype=np.float64),
        "plane_grp": np.array([0, 2], dtype=np.int64),
    }
    X_biased = left_perturb_se3(X0, np.array([0.002, -0.001, 0.001, 0.03, -0.02, 0.04]))
    bundle_syn = {
        "seq": "SYN",
        "K": K,
        "extrinsics": {"X_HE": X_biased, "X_C3": X_biased, "X_DT": X_biased, "X_GT": X0},
        "fid_to_pgo_pose": {0: T_W_L0, 1: T_W_L1, 2: T_W_L2},
        "windows": [win_syn],
        "fid_to_win_indices": {0: [0], 1: [0], 2: [0]},
        "win_anchors": np.array([1], dtype=np.int64),
    }
    pts_w = [np.array([12.0, -1.0, -1.7]), np.array([14.0, 5.0, 0.3])]
    tracks_syn = []
    for tid, pw in enumerate(pts_w):
        uv_list = []
        for pose in (T_W_L0, T_W_L1, T_W_L2):
            T_cw = X0 @ np.linalg.inv(pose)
            uv, _ = reproject_world_point(K, T_cw, pw)
            uv_list.append(uv)
        tracks_syn.append({
            "track_id": tid, "pid": tid, "group": "G4" if tid == 0 else "G5",
            "fids": np.array([0, 1, 2], dtype=np.int64),
            "uvs": np.array(uv_list, dtype=np.float64),
            "sfm_xyz_w": pw,
            "track_len": 3,
        })
    res_syn = [evaluate_single_track(tr, bundle_syn) for tr in tracks_syn]
    surf_syn = {"available": True, "iter": 5, "n_obs": 100, "units": "syn", "H_surface": np.diag([1e6, 1e6, 1e6, 5e4, 5e4, 1e3])}
    summ_syn, _ = aggregate_sequence_results("SYN", res_syn, surf_syn, DEFAULT_IMG_SIZE_HW)
    gt_err_med = summ_syn["validation"]["X_GT"]["fixed_assoc"]["ALL"]["plane_guided"]["e_ij"]["med"]
    gt_grad_norm = summ_syn["gt_gradient_bias"]["total"]["unweighted"]["trans_norm"]
    assert gt_err_med is not None and gt_err_med < 1e-10
    assert gt_grad_norm < 1e-10

    # Case 8: Convex hull margin membership test
    sq = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    in_ok, m_in = _point_in_convex_hull_margin(np.array([0.0, 0.0]), sq, 4, 0.35)
    mg_ok, m_mg = _point_in_convex_hull_margin(np.array([1.2, 0.0]), sq, 4, 0.35)
    out_ok, m_out = _point_in_convex_hull_margin(np.array([1.6, 0.0]), sq, 4, 0.35)
    assert in_ok and m_in > 0.9 and mg_ok and (not out_ok) and m_mg < 0 and m_out < -0.5

    # Case 9: Surface Jacobian sign compatibility with exp107_opt_influence.py
    P_c_s = X0[:3, :3] @ P_t + X0[:3, 3]
    q_s = P_c_s - X0[:3, 3]
    U_c_s = n_t @ X0[:3, :3].T
    J_surf_a = np.concatenate([-np.cross(q_s, U_c_s), -U_c_s])
    J_surf_fd = np.zeros(6, dtype=np.float64)
    eps = 1e-7
    for k in range(6):
        e = np.zeros(6); e[k] = eps
        Xp = left_perturb_se3(X0, e); Xm = left_perturb_se3(X0, -e)
        rp = float(np.dot(Xp[:3, :3].T @ (P_c_s - Xp[:3, 3]) - P_t, n_t))
        rm = float(np.dot(Xm[:3, :3].T @ (P_c_s - Xm[:3, 3]) - P_t, n_t))
        J_surf_fd[k] = (rp - rm) / (2.0 * eps)
    surf_jac_err = float(np.max(np.abs(J_surf_a - J_surf_fd)))
    assert surf_jac_err < 1e-6

    # Case 10: Cross-check dlam/dxi against Agent B's plane_depth_sensitivities (if importable)
    agent_b_cross_err: float | None = None
    ab = _try_import_agent_b()
    if ab is not None and hasattr(ab, "plane_depth_sensitivities"):
        dC_c = np.array([(u_same[0] - K[0, 2]) / K[0, 0], (u_same[1] - K[1, 2]) / K[1, 1], 1.0])
        rho = float(np.linalg.norm(dC_c))
        o_L_c = -X0[:3, :3].T @ X0[:3, 3]
        d_L_c = X0[:3, :3].T @ dC_c
        denom_c = float(np.dot(n_t, d_L_c))
        lam_c = -(float(np.dot(n_t, o_L_c)) + b_t) / denom_c
        doL_c = np.hstack([-X0[:3, :3].T @ skew(X0[:3, 3]), -X0[:3, :3].T])
        ddL_c = np.hstack([X0[:3, :3].T @ skew(dC_c), np.zeros((3, 3))])
        dlam_c = -(n_t @ doL_c + lam_c * (n_t @ ddL_c)) / denom_c
        sens_b = ab.plane_depth_sensitivities(u_same[0], u_same[1], K, X0, n_t, b_t)
        dlam_b = np.concatenate([sens_b["dlam_dxi_r"], sens_b["dlam_dxi_t"]])
        # Agent B uses unit-norm d_C -> lam_B = rho * lam_C
        agent_b_cross_err = float(np.max(np.abs(dlam_b - rho * dlam_c)))
        assert agent_b_cross_err < 1e-11, f"Agent B/C dlam/dxi mismatch: {agent_b_cross_err}"

    return {
        "status": "PASS",
        "max_fd_err_25_random": max_fd_err,
        "max_total_vs_fixed_P_diff": max_fixed_diff,
        "i_eq_j_r_err": eq_r_err,
        "i_eq_j_J_total_err": eq_j_err,
        "normal_sign_flip_err": flip_err,
        "A_ji_identity_info_norm": id_info_norm,
        "grazing_rejected": bool(not v_graz),
        "depth_bounds_rejected": bool((not v_beh) and (not v_far)),
        "synthetic_gt_reproj_med_px": gt_err_med,
        "synthetic_gt_grad_norm": gt_grad_norm,
        "hull_margin_ok": True,
        "surface_jacobian_convention_err": surf_jac_err,
        "agent_b_dlam_dxi_cross_err": agent_b_cross_err,
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SPADE-EXP-113 Agent C: Multi-view Geometry & Info Analyst")
    ap.add_argument("--seq", type=str, default=None, help="Sequence ID (e.g. 00) or comma-separated list")
    ap.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    ap.add_argument("--resume", action="store_true", help="Skip sequence if valid checkpoint exists")
    ap.add_argument("--dry-run", action="store_true", help="Run without writing Part B checkpoint files")
    ap.add_argument("--self-test", action="store_true", help="Run fast synthetic unit tests and exit")
    ap.add_argument("--sigma-px", type=float, default=DEFAULT_PIXEL_NOISE_SIGMA, help="Pixel noise std for H_new whitening")
    ap.add_argument("--max-tracks", type=int, default=None, help="Optional cap on tracks per sequence (debug)")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test or args.seq is None:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "PASS" else 1

    seqs = [s.strip().zfill(2) for s in args.seq.split(",") if s.strip()]
    summaries = []
    for seq in seqs:
        s = run_sequence(
            seq,
            workers=max(1, int(args.workers)),
            resume=bool(args.resume),
            dry_run=bool(args.dry_run),
            sigma_px=float(args.sigma_px),
            max_tracks=args.max_tracks,
        )
        summaries.append(
            {
                "seq": seq,
                "status": s["status"],
                "n_tracks_input": s["n_tracks_input"],
                "n_obs_total": s["n_obs_total"],
                "runtime_s": round(s["runtime_s"], 3),
                "dry_run": s["dry_run"],
            }
        )
    print(json.dumps({"results": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
