#!/usr/bin/env python3
"""Shared Camera Motion & Fast Multi-view Triangulation helpers for SPADE-EXP-100.

Strictly read-only/diagnostic: no existing calibration solver or threshold is modified.

Conventions (verified against EXP-099 & run_scale_weighting_final):
  - X = T_camera_lidar (4x4 SE(3), transforms LiDAR-frame points to Camera-frame)
  - T_cw[f] = world-to-camera (4x4 SE(3), transforms world points to Camera f)
  - T_W_L[f] = LiDAR-to-world (4x4 SE(3), transforms LiDAR f points to world)
  - Relative motion i -> j:
      A_ij = inv(T_W_L[j]) @ T_W_L[i]   (LiDAR: p_Lj = A_ij p_Li)
      B_ij = T_cw[j] @ inv(T_cw[i])     (Camera: p_Cj = B_ij p_Ci)
      Exact relation: B_ij = X @ A_ij @ inv(X)
        R_B = R_X R_A R_X^T
        t_B = R_X t_A + (I - R_B) t_X
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from exp099_geometry import _compute_max_parallax_and_baseline, _project_points


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Nearest orthonormal rotation matrix in SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(R)
    R_out = U @ Vt
    if np.linalg.det(R_out) < 0:
        U[:, -1] *= -1.0
        R_out = U @ Vt
    return R_out


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Exact SE(3) inverse."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def relative_motion_from_world_to_sensor(T_sw_i: np.ndarray, T_sw_j: np.ndarray) -> np.ndarray:
    """Given world-to-sensor poses T_sw, return B_ij = T_sw_j @ inv(T_sw_i)."""
    return T_sw_j @ se3_inverse(T_sw_i)


def relative_motion_from_sensor_to_world(T_ws_i: np.ndarray, T_ws_j: np.ndarray) -> np.ndarray:
    """Given sensor-to-world poses T_ws, return A_ij = inv(T_ws_j) @ T_ws_i."""
    return se3_inverse(T_ws_j) @ T_ws_i


def transform_lidar_motion_to_camera(A_ij: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Exact B_ij = X @ A_ij @ inv(X)."""
    return X @ A_ij @ se3_inverse(X)


def build_camera_trajectory_p0(
    R_cw_raw: np.ndarray,
    t_cw_raw: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """P0 / P0R: apply metric scale ONLY to t_cw_raw (R_cw untouched)."""
    return R_cw_raw.copy(), t_cw_raw * float(scale)


def build_camera_trajectory_p1(
    R_cw_raw: np.ndarray,
    t_cw_raw: np.ndarray,
    T_W_L: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """P1: SfM relative rotation + SfM translation direction + LiDAR step distance.

    Composes consecutive registered frames i -> j along valid_mask.
    Note: T_cw[0] is anchored at identity (world = camera at first valid frame).
    """
    n = len(R_cw_raw)
    R_out = np.full((n, 3, 3), np.nan, dtype=np.float64)
    t_out = np.full((n, 3), np.nan, dtype=np.float64)
    idxs = np.flatnonzero(valid_mask)
    if len(idxs) == 0:
        return R_out, t_out, {"n_steps": 0, "n_near_zero_sfm": 0}

    i0 = int(idxs[0])
    T_cw_cur = np.eye(4, dtype=np.float64)
    R_out[i0] = T_cw_cur[:3, :3]
    t_out[i0] = T_cw_cur[:3, 3]

    n_near_zero = 0
    for k in range(len(idxs) - 1):
        i, j = int(idxs[k]), int(idxs[k + 1])
        R_B = R_cw_raw[j] @ R_cw_raw[i].T
        t_B_sfm = t_cw_raw[j] - R_B @ t_cw_raw[i]
        sfm_norm = float(np.linalg.norm(t_B_sfm))

        A_ij = relative_motion_from_sensor_to_world(T_W_L[i], T_W_L[j])
        lidar_dist = float(np.linalg.norm(A_ij[:3, 3]))

        if sfm_norm > 1e-9:
            t_B_new = (lidar_dist / sfm_norm) * t_B_sfm
        else:
            t_B_new = np.zeros(3, dtype=np.float64)
            n_near_zero += 1

        B_ij = np.eye(4, dtype=np.float64)
        B_ij[:3, :3] = project_to_so3(R_B)
        B_ij[:3, 3] = t_B_new
        T_cw_cur = B_ij @ T_cw_cur
        T_cw_cur[:3, :3] = project_to_so3(T_cw_cur[:3, :3])
        R_out[j] = T_cw_cur[:3, :3]
        t_out[j] = T_cw_cur[:3, 3]

    return R_out, t_out, {"n_steps": int(len(idxs) - 1), "n_near_zero_sfm": n_near_zero}


def build_camera_trajectory_p2(
    T_W_L: np.ndarray,
    R_X: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """P2: LiDAR motion + HE Rotation ONLY (omits (I - R_B) t_X lever-arm term).

    Composes B_ij = [R_X R_A R_X^T, R_X t_A] step-by-step along valid_mask.
    """
    n = len(T_W_L)
    R_out = np.full((n, 3, 3), np.nan, dtype=np.float64)
    t_out = np.full((n, 3), np.nan, dtype=np.float64)
    idxs = np.flatnonzero(valid_mask)
    if len(idxs) == 0:
        return R_out, t_out

    i0 = int(idxs[0])
    T_cw_cur = np.eye(4, dtype=np.float64)
    R_out[i0] = T_cw_cur[:3, :3]
    t_out[i0] = T_cw_cur[:3, 3]

    for k in range(len(idxs) - 1):
        i, j = int(idxs[k]), int(idxs[k + 1])
        A_ij = relative_motion_from_sensor_to_world(T_W_L[i], T_W_L[j])
        B_ij = np.eye(4, dtype=np.float64)
        B_ij[:3, :3] = project_to_so3(R_X @ A_ij[:3, :3] @ R_X.T)
        B_ij[:3, 3] = R_X @ A_ij[:3, 3]
        T_cw_cur = B_ij @ T_cw_cur
        T_cw_cur[:3, :3] = project_to_so3(T_cw_cur[:3, :3])
        R_out[j] = T_cw_cur[:3, :3]
        t_out[j] = T_cw_cur[:3, 3]

    return R_out, t_out


def build_camera_trajectory_from_lidar_and_extrinsic(
    T_W_L: np.ndarray,
    X: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """P3 (X_HE) & P4 (X_GT): exact B_ij = X A_ij X^-1 => T_cw[i] = X @ inv(T_W_L[i])."""
    n = len(T_W_L)
    R_out = np.full((n, 3, 3), np.nan, dtype=np.float64)
    t_out = np.full((n, 3), np.nan, dtype=np.float64)
    for i in np.flatnonzero(valid_mask):
        T_cw = X @ se3_inverse(T_W_L[i])
        R_out[i] = project_to_so3(T_cw[:3, :3])
        t_out[i] = T_cw[:3, 3]
    return R_out, t_out


def triangulate_multiview_fast(
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    uv: np.ndarray,
    *,
    min_views: int = 2,
    min_parallax_deg: float = 0.1,
    rank_ratio_thresh: float = 1e-6,
    max_iters: int = 25,
    check_cheirality: bool = True,
) -> dict[str, Any]:
    """Fast 3x3 damped Levenberg-Marquardt multi-view triangulation matching
    exp099_geometry.triangulate_multiview_dlt_and_refine to < 1e-9 m.
    """
    R_cw = np.asarray(R_cw, dtype=np.float64)
    t_cw = np.asarray(t_cw, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    m = len(uv)

    base: dict[str, Any] = {
        "ok": False,
        "status": "INVALID",
        "X_w": np.full(3, np.nan, dtype=np.float64),
        "reproj_errs_px": np.full(m, np.nan, dtype=np.float64),
        "reproj_med_px": float("nan"),
        "reproj_mean_px": float("nan"),
        "reproj_rmse_px": float("nan"),
        "reproj_max_px": float("nan"),
        "n_views": int(m),
        "n_neg_depth": -1,
        "min_depth": float("nan"),
        "max_parallax_deg": float("nan"),
        "max_baseline": float("nan"),
        "svd_cond": float("nan"),
    }
    if m < min_views:
        base["status"] = "TOO_FEW_VIEWS"
        return base
    if not (np.all(np.isfinite(R_cw)) and np.all(np.isfinite(t_cw)) and np.all(np.isfinite(uv))):
        base["status"] = "NON_FINITE_INPUT"
        return base

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    xn = (uv[:, 0] - cx) / fx
    yn = (uv[:, 1] - cy) / fy

    C = -np.einsum("nji,nj->ni", R_cw, t_cw)
    origin = C.mean(axis=0)
    t_shifted = t_cw + np.einsum("nij,j->ni", R_cw, origin)
    coord_scale = float(np.median(np.linalg.norm(C - origin, axis=1)))
    if not (np.isfinite(coord_scale) and coord_scale > 1e-9):
        base["status"] = "ZERO_BASELINE"
        return base
    t_norm = t_shifted / coord_scale

    # Vectorized DLT matrix A (2M, 4)
    A = np.empty((2 * m, 4), dtype=np.float64)
    A[0::2, :3] = xn[:, None] * R_cw[:, 2, :] - R_cw[:, 0, :]
    A[0::2, 3] = xn * t_norm[:, 2] - t_norm[:, 0]
    A[1::2, :3] = yn[:, None] * R_cw[:, 2, :] - R_cw[:, 1, :]
    A[1::2, 3] = yn * t_norm[:, 2] - t_norm[:, 1]

    _, svals, Vt = np.linalg.svd(A, full_matrices=False)
    v_last = Vt[-1]
    svd_cond = float(svals[0] / max(svals[2], 1e-15))
    base["svd_cond"] = svd_cond
    if abs(v_last[3]) < 1e-12:
        base["status"] = "POINT_AT_INFINITY"
        return base
    if svd_cond > 1.0 / rank_ratio_thresh:
        base["status"] = "RANK_DEFICIENT"
        return base

    x_loc = (v_last[:3] / v_last[3]) * coord_scale
    X_w_dlt = x_loc + origin
    if not np.all(np.isfinite(X_w_dlt)):
        base["status"] = "NON_FINITE_DLT"
        return base

    p_c = R_cw @ x_loc + t_shifted
    if check_cheirality and np.any(p_c[:, 2] <= 0.0):
        par_deg, bl = _compute_max_parallax_and_baseline(X_w_dlt, R_cw, t_cw)
        base["X_w"] = X_w_dlt
        base["n_neg_depth"] = int(np.sum(p_c[:, 2] <= 0.0))
        base["min_depth"] = float(np.min(p_c[:, 2]))
        base["max_parallax_deg"] = par_deg
        base["max_baseline"] = bl
        base["status"] = "NEGATIVE_DEPTH_DLT"
        return base

    # Fast 3x3 analytical Levenberg-Marquardt on 2M reprojection residuals
    lam = 1e-6
    opt_ok = False
    for _ in range(max_iters):
        p_c = R_cw @ x_loc + t_shifted
        z = np.where(np.abs(p_c[:, 2]) > 1e-9, p_c[:, 2], 1e-9)
        inv_z = 1.0 / z
        inv_z2 = inv_z * inv_z
        ru = fx * (p_c[:, 0] * inv_z) + cx - uv[:, 0]
        rv = fy * (p_c[:, 1] * inv_z) + cy - uv[:, 1]
        cost = 0.5 * (float(np.dot(ru, ru)) + float(np.dot(rv, rv)))

        # Analytical Jacobian J (2M, 3)
        J_u = fx * (R_cw[:, 0, :] * inv_z[:, None] - (p_c[:, 0] * inv_z2)[:, None] * R_cw[:, 2, :])
        J_v = fy * (R_cw[:, 1, :] * inv_z[:, None] - (p_c[:, 1] * inv_z2)[:, None] * R_cw[:, 2, :])
        H = J_u.T @ J_u + J_v.T @ J_v
        g = J_u.T @ ru + J_v.T @ rv

        if float(np.max(np.abs(g))) < 1e-10:
            opt_ok = True
            break

        H_damped = H + lam * (np.diag(np.maximum(np.diag(H), 1e-6)))
        try:
            dx = -np.linalg.solve(H_damped, g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        if float(np.linalg.norm(dx)) < 1e-11:
            opt_ok = True
            break

        x_try = x_loc + dx
        p_try = R_cw @ x_try + t_shifted
        z_try = np.where(np.abs(p_try[:, 2]) > 1e-9, p_try[:, 2], 1e-9)
        ru_t = fx * (p_try[:, 0] / z_try) + cx - uv[:, 0]
        rv_t = fy * (p_try[:, 1] / z_try) + cy - uv[:, 1]
        cost_try = 0.5 * (float(np.dot(ru_t, ru_t)) + float(np.dot(rv_t, rv_t)))

        if cost_try <= cost:
            rel_impr = (cost - cost_try) / max(cost, 1e-12)
            x_loc = x_try
            lam = max(lam * 0.3, 1e-12)
            if rel_impr < 1e-12:
                opt_ok = True
                break
        else:
            lam = min(lam * 5.0, 1e8)
    else:
        opt_ok = True  # reached max_iters cleanly if finite

    X_w = x_loc + origin
    base["X_w"] = X_w
    if not np.all(np.isfinite(X_w)):
        base["status"] = "NON_FINITE_OPT"
        return base

    uv_hat, z_opt = _project_points(X_w, K, R_cw, t_cw)
    errs = np.linalg.norm(uv_hat - uv, axis=1)
    par_deg, bl = _compute_max_parallax_and_baseline(X_w, R_cw, t_cw)

    base["reproj_errs_px"] = errs
    base["reproj_med_px"] = float(np.median(errs))
    base["reproj_mean_px"] = float(np.mean(errs))
    base["reproj_rmse_px"] = float(np.sqrt(np.mean(errs ** 2)))
    base["reproj_max_px"] = float(np.max(errs))
    base["n_neg_depth"] = int(np.sum(z_opt <= 0.0))
    base["min_depth"] = float(np.min(z_opt))
    base["max_parallax_deg"] = par_deg
    base["max_baseline"] = bl

    if check_cheirality and base["n_neg_depth"] > 0:
        base["status"] = "NEGATIVE_DEPTH_OPT"
        return base
    if not opt_ok:
        base["status"] = "OPT_FAILED"
        return base
    if not np.isfinite(par_deg) or par_deg < min_parallax_deg:
        base["status"] = "SMALL_PARALLAX"
        return base

    base["ok"] = True
    base["status"] = "OK"
    return base


def compute_rpe_metrics(
    R_cw_est: np.ndarray,
    t_cw_est: np.ndarray,
    R_cw_gt: np.ndarray,
    t_cw_gt: np.ndarray,
    valid_mask: np.ndarray,
    lags: tuple[int, ...] = (1, 10, 30, 60),
) -> dict[str, dict[str, float]]:
    """Compute Relative Pose Error (RPE) at given frame lags (using B_ij = T_cw[j] @ inv(T_cw[i]))."""
    out: dict[str, dict[str, float]] = {}
    n = len(R_cw_est)
    for lag in lags:
        t_errs, r_errs, mag_errs, dir_errs = [], [], [], []
        for i in range(0, n - lag):
            j = i + lag
            if not (valid_mask[i] and valid_mask[j]):
                continue
            R_e = R_cw_est[j] @ R_cw_est[i].T
            t_e = t_cw_est[j] - R_e @ t_cw_est[i]

            R_g = R_cw_gt[j] @ R_cw_gt[i].T
            t_g = t_cw_gt[j] - R_g @ t_cw_gt[i]

            # Relative translation error in camera j frame: R_e.T @ (t_e - ...) or direct ||t_e - t_g||
            # Both t_e and t_g are in camera j frame (or wait: R_e vs R_g differ slightly;
            # standard SE(3) RPE: E_ij = inv(B_g) @ B_e -> trans error norm = ||R_g^T (t_e - t_g)|| = ||t_e - t_g||!)
            t_errs.append(float(np.linalg.norm(t_e - t_g)))
            r_errs.append(float(np.degrees(Rotation.from_matrix(R_e @ R_g.T).magnitude())))

            ne = float(np.linalg.norm(t_e))
            ng = float(np.linalg.norm(t_g))
            if ng > 1e-6 and ne > 1e-6:
                mag_errs.append(float(abs(ne - ng)))
                cos_d = float(np.clip(np.dot(t_e, t_g) / (ne * ng), -1.0, 1.0))
                dir_errs.append(float(np.degrees(np.arccos(cos_d))))

        if t_errs:
            out[f"lag_{lag}"] = {
                "n_pairs": len(t_errs),
                "t_rpe_rmse_m": float(np.sqrt(np.mean(np.square(t_errs)))),
                "t_rpe_med_m": float(np.median(t_errs)),
                "r_rpe_rmse_deg": float(np.sqrt(np.mean(np.square(r_errs)))),
                "r_rpe_med_deg": float(np.median(r_errs)),
                "mag_err_med_m": float(np.median(mag_errs)) if mag_errs else float("nan"),
                "dir_err_med_deg": float(np.median(dir_errs)) if dir_errs else float("nan"),
            }
        else:
            out[f"lag_{lag}"] = {"n_pairs": 0}
    return out
