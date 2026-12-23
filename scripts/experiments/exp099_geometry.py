#!/usr/bin/env python3
"""Shared geometry & COLMAP helpers for SPADE-EXP-099 (diagnosis only).

No existing solver or calibration threshold is modified here.
Contains:
  - COLMAP cameras.bin reader
  - KITTI GT Camera0 -> Camera2 pose converter (matching eval_scale_consistency_vs_accuracy.py)
  - Multi-view DLT + 3D point-only nonlinear reprojection refinement
  - Ray-plane intersection
  - 2D tangent-plane ConvexHull support analysis
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import run_scale_weighting_final as w
from run_balm2_p2plane_calib import KITTI


COLMAP_CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def read_colmap_cameras(cameras_bin_path: Path) -> dict[int, dict[str, Any]]:
    """Read COLMAP cameras.bin into a dict keyed by camera_id."""
    cameras: dict[int, dict[str, Any]] = {}
    with Path(cameras_bin_path).open("rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, n_params = COLMAP_CAMERA_MODELS[model_id]
            params = list(struct.unpack(f"<{n_params}d", f.read(8 * n_params)))
            if model_name == "PINHOLE":
                fx, fy, cx, cy = params
                K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            elif model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL", "RADIAL_FISHEYE"):
                f_val, cx, cy = params[:3]
                K = np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            else:
                fx, fy, cx, cy = params[:4]
                K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            cameras[int(cam_id)] = {
                "camera_id": int(cam_id),
                "model_id": int(model_id),
                "model_name": model_name,
                "width": int(width),
                "height": int(height),
                "params": params,
                "K": K,
            }
    return cameras


def compute_kitti_gt_cam2_poses(
    seq: str,
    kitti_root: Path = KITTI,
) -> dict[str, np.ndarray]:
    """Compute exact Camera2 world poses T_W_C2 and world-to-camera (R_cw, t_cw).

    Uses the exact verified conversion from eval_scale_consistency_vs_accuracy.py:
        T_W_C2(t) = T_W_C0(t) @ T_C0_L @ inv(T_C2_L)
    Orthonormalizes R_W_C2 via scipy Rotation.
    """
    seq_dir = kitti_root / "data_odometry_calib/sequences" / seq
    cal = seq_dir / "calib.txt"
    gt_path = kitti_root / "data_odometry_poses/poses" / f"{seq}.txt"

    poses = np.loadtxt(gt_path, ndmin=2)
    T_W_C0 = np.tile(np.eye(4, dtype=np.float64), (len(poses), 1, 1))
    T_W_C0[:, :3] = poses.reshape(-1, 3, 4)

    T_C0_L = w.kitti_gt_camera_lidar(cal, 0)
    T_C2_L = w.kitti_gt_camera_lidar(cal, 2)
    T_C0_C2 = T_C0_L @ np.linalg.inv(T_C2_L)

    T_W_C2 = T_W_C0 @ T_C0_C2
    T_W_C2[:, :3, :3] = Rotation.from_matrix(T_W_C2[:, :3, :3]).as_matrix()

    R_wc = T_W_C2[:, :3, :3]
    t_wc = T_W_C2[:, :3, 3]
    R_cw = np.transpose(R_wc, (0, 2, 1)).copy()
    t_cw = -np.einsum("nij,nj->ni", R_cw, t_wc)

    return {
        "T_W_C2": T_W_C2,
        "R_cw": R_cw,
        "t_cw": t_cw,
        "T_C2_L": T_C2_L,
        "T_C0_L": T_C0_L,
        "T_C0_C2": T_C0_C2,
    }


def _compute_max_parallax_and_baseline(
    X_w: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
) -> tuple[float, float]:
    """Max pairwise viewing-ray angle (deg) and max pairwise camera baseline."""
    C = -np.einsum("nji,nj->ni", R_cw, t_cw)  # camera centers (M, 3)
    if len(C) < 2:
        return float("nan"), 0.0
    # Max pairwise baseline
    diff_c = C[:, None, :] - C[None, :, :]
    max_baseline = float(np.max(np.linalg.norm(diff_c, axis=-1)))

    V = X_w[None, :] - C
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-12
    if int(np.sum(ok)) < 2:
        return float("nan"), max_baseline
    U = V[ok] / norms[ok]
    dots = np.clip(U @ U.T, -1.0, 1.0)
    max_angle = float(np.degrees(np.arccos(np.min(dots))))
    return max_angle, max_baseline


def _project_points(
    X_w: np.ndarray,
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project single 3D world point X_w (3,) into M cameras; returns (uv_hat (M,2), z_cam (M,))."""
    p_c = R_cw @ X_w + t_cw  # (M, 3)
    z = p_c[:, 2]
    z_safe = np.where(np.abs(z) > 1e-12, z, 1e-12)
    xn = p_c[:, 0] / z_safe
    yn = p_c[:, 1] / z_safe
    u = K[0, 0] * xn + K[0, 2]
    v = K[1, 1] * yn + K[1, 2]
    return np.column_stack([u, v]), z


def triangulate_multiview_dlt_and_refine(
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    uv: np.ndarray,
    *,
    min_views: int = 2,
    min_parallax_deg: float = 0.1,
    rank_ratio_thresh: float = 1e-6,
    max_nfev: int = 100,
    refine_loss: str = "linear",
    f_scale_px: float = 2.0,
    check_cheirality: bool = True,
) -> dict[str, Any]:
    """Multi-view DLT linear initialization + 3D point-only nonlinear reprojection refinement.

    Uses fixed pinhole camera poses (R_cw, t_cw) and normalized image coordinates for
    better SVD conditioning. Camera poses are NEVER modified.

    Returns dict with keys:
      ok, status, X_w, X_w_dlt, reproj_errs_px, reproj_med_px, reproj_mean_px,
      reproj_max_px, n_views, n_neg_depth, min_depth, max_parallax_deg,
      max_baseline, svd_ratio, svd_cond, opt_success, opt_nfev, opt_status,
      cov_eigvals_3d (approximate 3D position covariance eigenvalues in pose units^2).
    """
    R_cw = np.asarray(R_cw, dtype=np.float64)
    t_cw = np.asarray(t_cw, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    m = len(uv)

    base = {
        "ok": False,
        "status": "INVALID",
        "X_w": np.full(3, np.nan, dtype=np.float64),
        "X_w_dlt": np.full(3, np.nan, dtype=np.float64),
        "reproj_errs_px": np.full(m, np.nan, dtype=np.float64),
        "reproj_med_px": float("nan"),
        "reproj_mean_px": float("nan"),
        "reproj_max_px": float("nan"),
        "n_views": int(m),
        "n_neg_depth": -1,
        "min_depth": float("nan"),
        "max_parallax_deg": float("nan"),
        "max_baseline": float("nan"),
        "svd_ratio": float("nan"),
        "svd_cond": float("nan"),
        "opt_success": False,
        "opt_nfev": 0,
        "opt_status": -1,
        "cov_eigvals_3d": np.full(3, np.nan, dtype=np.float64),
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

    # Normalized DLT system A @ [X, Y, Z, 1]^T = 0
    # Wait: for numerical scale invariance when camera translations are huge (e.g. KITTI world coords),
    # shift world origin to the mean camera center before SVD and shift back afterwards!
    C = -np.einsum("nji,nj->ni", R_cw, t_cw)
    origin = C.mean(axis=0)
    t_shifted = t_cw + np.einsum("nij,j->ni", R_cw, origin)
    # Also normalize translation scale by median distance from origin to cameras (avoid huge coordinate mismatch)
    dists = np.linalg.norm(C - origin, axis=1)
    coord_scale = float(np.median(dists))
    if not (np.isfinite(coord_scale) and coord_scale > 1e-9):
        base["status"] = "ZERO_BASELINE"
        return base
    t_norm = t_shifted / coord_scale

    A = np.empty((2 * m, 4), dtype=np.float64)
    for i in range(m):
        P_i = np.hstack([R_cw[i], t_norm[i, :, None]])  # (3, 4)
        A[2 * i] = xn[i] * P_i[2] - P_i[0]
        A[2 * i + 1] = yn[i] * P_i[2] - P_i[1]

    _, svals, Vt = np.linalg.svd(A, full_matrices=False)
    v_last = Vt[-1]
    svd_ratio = float(svals[3] / max(svals[0], 1e-15))
    svd_cond = float(svals[0] / max(svals[2], 1e-15))
    base["svd_ratio"] = svd_ratio
    base["svd_cond"] = svd_cond

    if abs(v_last[3]) < 1e-12:
        base["status"] = "POINT_AT_INFINITY"
        return base
    if svd_cond > 1.0 / rank_ratio_thresh:
        base["status"] = "RANK_DEFICIENT"
        return base

    X_local_dlt = (v_last[:3] / v_last[3]) * coord_scale
    X_w_dlt = X_local_dlt + origin
    base["X_w_dlt"] = X_w_dlt

    if not np.all(np.isfinite(X_w_dlt)):
        base["status"] = "NON_FINITE_DLT"
        return base

    _, z_dlt = _project_points(X_w_dlt, K, R_cw, t_cw)
    if check_cheirality and np.any(z_dlt <= 0.0):
        # Record diagnostic info even if cheirality fails
        par_deg, bl = _compute_max_parallax_and_baseline(X_w_dlt, R_cw, t_cw)
        base["X_w"] = X_w_dlt
        base["n_neg_depth"] = int(np.sum(z_dlt <= 0.0))
        base["min_depth"] = float(np.min(z_dlt))
        base["max_parallax_deg"] = par_deg
        base["max_baseline"] = bl
        base["status"] = "NEGATIVE_DEPTH_DLT"
        return base

    # 3D point-only nonlinear reprojection refinement in origin-shifted local frame
    def fun(x_loc: np.ndarray) -> np.ndarray:
        p_c = R_cw @ x_loc + t_shifted
        z = np.where(np.abs(p_c[:, 2]) > 1e-9, p_c[:, 2], 1e-9)
        u_hat = fx * (p_c[:, 0] / z) + cx
        v_hat = fy * (p_c[:, 1] / z) + cy
        return np.column_stack([u_hat - uv[:, 0], v_hat - uv[:, 1]]).ravel()

    res = least_squares(
        fun,
        X_local_dlt,
        method="trf",
        loss=refine_loss,
        f_scale=f_scale_px,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=max_nfev,
    )
    X_w = res.x + origin
    base["X_w"] = X_w
    base["opt_success"] = bool(res.success)
    base["opt_nfev"] = int(res.nfev)
    base["opt_status"] = int(res.status)

    if not np.all(np.isfinite(X_w)):
        base["status"] = "NON_FINITE_OPT"
        return base

    uv_hat, z_opt = _project_points(X_w, K, R_cw, t_cw)
    errs = np.linalg.norm(uv_hat - uv, axis=1)
    par_deg, bl = _compute_max_parallax_and_baseline(X_w, R_cw, t_cw)

    # Approximate 3D covariance from Gauss-Newton Hessian (J^T J)^-1 (assuming 1 px isotropic noise)
    J = res.jac
    H = J.T @ J
    H = 0.5 * (H + H.T)
    eig_h = np.linalg.eigvalsh(H)
    cov_eigs = np.where(eig_h > 1e-12, 1.0 / np.maximum(eig_h, 1e-12), np.inf)[::-1]

    base["reproj_errs_px"] = errs
    base["reproj_med_px"] = float(np.median(errs))
    base["reproj_mean_px"] = float(np.mean(errs))
    base["reproj_max_px"] = float(np.max(errs))
    base["n_neg_depth"] = int(np.sum(z_opt <= 0.0))
    base["min_depth"] = float(np.min(z_opt))
    base["max_parallax_deg"] = par_deg
    base["max_baseline"] = bl
    base["cov_eigvals_3d"] = cov_eigs

    if check_cheirality and base["n_neg_depth"] > 0:
        base["status"] = "NEGATIVE_DEPTH_OPT"
        return base
    if not res.success:
        base["status"] = "OPT_FAILED"
        return base
    if not np.isfinite(par_deg) or par_deg < min_parallax_deg:
        base["status"] = "SMALL_PARALLAX"
        return base

    base["ok"] = True
    base["status"] = "OK"
    return base


def intersect_ray_plane(
    C_i: np.ndarray,
    d_i: np.ndarray,
    n_p: np.ndarray,
    c_p: np.ndarray,
    *,
    parallel_thresh: float = 1e-3,
) -> dict[str, Any]:
    """Intersect ray P(lambda) = C_i + lambda * d_i with plane n_p^T (P - c_p) = 0.

    Returns dict: ok, status, lam, P_plane, ndot_d.
    """
    C_i = np.asarray(C_i, dtype=np.float64)
    d_i = np.asarray(d_i, dtype=np.float64)
    n_p = np.asarray(n_p, dtype=np.float64)
    c_p = np.asarray(c_p, dtype=np.float64)

    d_norm = np.linalg.norm(d_i)
    n_norm = np.linalg.norm(n_p)
    if d_norm < 1e-12 or n_norm < 1e-12:
        return {"ok": False, "status": "DEGENERATE_VECTOR", "lam": float("nan"), "P_plane": np.full(3, np.nan), "ndot_d": float("nan")}
    d_u = d_i / d_norm
    n_u = n_p / n_norm

    denom = float(np.dot(n_u, d_u))
    if abs(denom) < parallel_thresh:
        return {"ok": False, "status": "NEAR_PARALLEL", "lam": float("nan"), "P_plane": np.full(3, np.nan), "ndot_d": denom}

    b = -float(np.dot(n_u, c_p))
    lam = -(float(np.dot(n_u, C_i)) + b) / denom
    if lam <= 0.0:
        return {"ok": False, "status": "NEGATIVE_DEPTH", "lam": float(lam), "P_plane": C_i + lam * d_u, "ndot_d": denom}

    return {"ok": True, "status": "OK", "lam": float(lam), "P_plane": C_i + lam * d_u, "ndot_d": denom}


def plane_tangent_basis(n_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal basis (u, v) spanning the tangent plane perpendicular to n_p."""
    n = np.asarray(n_p, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v


def _point_to_segment_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def compute_2d_hull_support(
    support_pts_l: np.ndarray,
    query_pts_l: np.ndarray,
    c_p: np.ndarray,
    n_p: np.ndarray,
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Project LiDAR plane support points and query points into plane tangent frame (u, v),
    build 2D ConvexHull, and compute inside/outside flags and exact Euclidean distance to hull.
    """
    support_pts_l = np.asarray(support_pts_l, dtype=np.float64)
    query_pts_l = np.atleast_2d(np.asarray(query_pts_l, dtype=np.float64))
    c_p = np.asarray(c_p, dtype=np.float64)
    n_p = np.asarray(n_p, dtype=np.float64)
    u, v = plane_tangent_basis(n_p)

    # Project query points
    qd = query_pts_l - c_p[None, :]
    q_uv = np.column_stack([qd @ u, qd @ v])
    dist_centroid_2d = np.linalg.norm(q_uv, axis=1)

    if len(support_pts_l) < 3:
        return {
            "ok": False,
            "n_support": int(len(support_pts_l)),
            "area_m2": 0.0,
            "extent_u": 0.0,
            "extent_v": 0.0,
            "q_uv": q_uv,
            "support_uv": np.empty((0, 2)),
            "hull_vertices_uv": np.empty((0, 2)),
            "dist_centroid_2d": dist_centroid_2d,
            "inside_hull": np.zeros(len(query_pts_l), dtype=bool),
            "dist_to_hull_2d": np.full(len(query_pts_l), np.nan, dtype=np.float64),
            "u_axis": u,
            "v_axis": v,
        }

    sd = support_pts_l - c_p[None, :]
    s_uv = np.column_stack([sd @ u, sd @ v])
    extent_u = float(np.ptp(s_uv[:, 0]))
    extent_v = float(np.ptp(s_uv[:, 1]))

    try:
        hull = ConvexHull(s_uv)
    except Exception:
        return {
            "ok": False,
            "n_support": int(len(support_pts_l)),
            "area_m2": 0.0,
            "extent_u": extent_u,
            "extent_v": extent_v,
            "q_uv": q_uv,
            "support_uv": s_uv,
            "hull_vertices_uv": np.empty((0, 2)),
            "dist_centroid_2d": dist_centroid_2d,
            "inside_hull": np.zeros(len(query_pts_l), dtype=bool),
            "dist_to_hull_2d": np.full(len(query_pts_l), np.nan, dtype=np.float64),
            "u_axis": u,
            "v_axis": v,
        }

    # In 2D scipy ConvexHull: hull.volume is area; equations are [a, b, c] with a*x + b*y + c <= 0 inside
    eq = hull.equations
    vals = q_uv @ eq[:, :2].T + eq[:, 2][None, :]
    inside = np.all(vals <= tol, axis=1)

    hull_verts = s_uv[hull.vertices]
    simplices = hull.simplices
    dist_to_hull = np.zeros(len(query_pts_l), dtype=np.float64)
    for i in range(len(query_pts_l)):
        if inside[i]:
            continue
        p = q_uv[i]
        d_min = min(
            _point_to_segment_dist_2d(p, s_uv[a], s_uv[b])
            for a, b in simplices
        )
        dist_to_hull[i] = d_min

    return {
        "ok": True,
        "n_support": int(len(support_pts_l)),
        "area_m2": float(hull.volume),
        "extent_u": extent_u,
        "extent_v": extent_v,
        "q_uv": q_uv,
        "support_uv": s_uv,
        "hull_vertices_uv": hull_verts,
        "dist_centroid_2d": dist_centroid_2d,
        "inside_hull": inside,
        "dist_to_hull_2d": dist_to_hull,
        "u_axis": u,
        "v_axis": v,
    }
