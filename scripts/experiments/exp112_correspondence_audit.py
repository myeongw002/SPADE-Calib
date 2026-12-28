#!/usr/bin/env python3
"""SPADE-EXP-112 Agent B: 2D-3D Correspondence Quality & Diagnostic Bias Audit.

Strictly read-only on src/, prior results/*, and prior exp104..111 scripts.
GT (X_GT) is used strictly post-hoc for diagnostic evaluation only.
NEVER treat low DT distance at GT as proof of physical correspondence correctness.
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
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp112_common import (
    ALL_SEQS,
    CONFIG_HASH,
    CONFIG_VERSION,
    DT_BORDER_PX,
    DT_CANNY_HI,
    DT_CANNY_LO,
    DT_DIST_MASK,
    DT_GATE_PX,
    DT_IMG_BLUR_KSIZE,
    DT_IMG_BLUR_SIGMA,
    DT_MAP_BLUR_KSIZE,
    DT_MAP_BLUR_SIGMA,
    DT_OOB_Z_MIN,
    DT_Z_ACTIVE_MIN,
    F_SCALE_DT_PX,
    OUT_DIR,
    bilinear_sample_dt_exact,
    collect_dt_active,
    compute_analytic_dt_jacobian,
    eval_dt_residuals_and_cost,
    json_default,
    load_exp112_seq_data,
    pose_diff_metrics,
    solve_dt_refine_v2_audited,
    write_csv_rows,
)

# Edge orientation & 3D silhouette tangent thresholds
COS_22_5_DEG: float = float(math.cos(math.radians(22.5)))
SILH_RADIUS_M: float = 0.5
SILH_MAX_K: int = 12
SILH_MIN_K: int = 4
SILH_MIN_LINEARITY: float = 0.70
SILH_MIN_ELEV_SPAN_DEG: float = 0.5
SILH_MIN_NORM: float = 1e-6

ORIENT_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-15", 0.0, 15.0),
    ("15-30", 15.0, 30.0),
    ("30-45", 30.0, 45.0),
    ("45-60", 45.0, 60.0),
    ("60-90", 60.0, 90.0),
)
DEPTH_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-5", 0.0, 5.0),
    ("5-10", 5.0, 10.0),
    ("10-20", 10.0, 20.0),
    ("20-30", 20.0, 30.0),
    ("30-50", 30.0, 50.0),
    ("50+", 50.0, float("inf")),
)
EDGE_TYPES: tuple[str, ...] = ("vertical", "horizontal", "diagonal", "unknown")

CORR_CSV_FIELDS: list[str] = [
    "seq",
    "pose_name",
    "support_mode",
    "n_total_edges",
    "n_in_bounds",
    "n_active",
    "gate_survival_ratio",
    "oob_ratio",
    "dt_blur_mean",
    "dt_blur_med",
    "dt_blur_rmse",
    "dt_blur_p90",
    "dt_blur_p95",
    "dt_raw_euclid_mean",
    "dt_raw_euclid_med",
    "dt_raw_euclid_p90",
    "blur_minus_raw_med",
    "within_1px",
    "within_2px",
    "within_3px",
    "within_5px",
    "within_10px",
    "n_unique_nearest_edge_px",
    "many_to_one_ratio",
    "max_pts_per_edge_px",
    "nearest_edge_change_vs_c3",
    "nearest_edge_change_vs_dt",
    "nearest_edge_change_vs_gt",
    "orient_estimable_frac",
    "orient_diff_med_deg",
    "orient_diff_p90_deg",
    "orient_lt15_frac",
    "orient_lt30_frac",
    "orient_gt60_frac",
    "depth_p10_m",
    "depth_p50_m",
    "depth_p90_m",
]


# ---------------------------------------------------------------------------
# 1. Exact Canny, Nearest-Edge Label Recovery & Sobel Edge Classification
# ---------------------------------------------------------------------------
def classify_edge_tangent(tx: np.ndarray, ty: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Classify image-edge unit tangents into vertical/horizontal/diagonal/unknown.

    vertical   : |t_img_y| >= cos(22.5 deg)  (|angle_from_vert| <= 22.5 deg)
    horizontal : |t_img_x| >= cos(22.5 deg)  (|angle_from_horiz| <= 22.5 deg)
    diagonal   : valid & neither vertical nor horizontal
    unknown    : not valid (grad norm < 1e-6)
    """
    tx_a = np.asarray(tx, dtype=np.float64)
    ty_a = np.asarray(ty, dtype=np.float64)
    val_a = np.asarray(valid, dtype=bool)
    out = np.full(tx_a.shape, "unknown", dtype=object)
    is_v = val_a & (np.abs(ty_a) >= COS_22_5_DEG)
    is_h = val_a & (~is_v) & (np.abs(tx_a) >= COS_22_5_DEG)
    is_d = val_a & (~is_v) & (~is_h)
    out[is_v] = "vertical"
    out[is_h] = "horizontal"
    out[is_d] = "diagonal"
    return out


def compute_edge_tangent_and_type(blur_gray: np.ndarray) -> dict[str, np.ndarray]:
    """Compute Sobel (gx, gy), unit edge tangent t_img = (-gy, gx)/norm, and edge type."""
    gx = cv2.Sobel(blur_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_gray, cv2.CV_64F, 0, 1, ksize=3)
    gnorm = np.hypot(gx, gy)
    valid = gnorm >= SILH_MIN_NORM
    inv_norm = np.where(valid, 1.0 / np.where(valid, gnorm, 1.0), 0.0)
    tx = -gy * inv_norm
    ty = gx * inv_norm
    edge_type = classify_edge_tangent(tx, ty, valid)
    return {
        "gx": gx,
        "gy": gy,
        "gnorm": gnorm,
        "valid": valid,
        "tx": tx,
        "ty": ty,
        "edge_type": edge_type,
    }


def build_edge_geometry_from_edges(
    edges: np.ndarray,
    blur_gray: np.ndarray,
    *,
    dist_mask: int = DT_DIST_MASK,
    verify_exact: bool = True,
) -> dict[str, Any]:
    """Recover exact discrete nearest-edge coordinates (ey, ex) from Canny edge mask.

    Uses OpenCV distanceTransformWithLabels(..., labelType=DIST_LABEL_PIXEL) and maps
    every pixel label back to its exact edge pixel coordinate (ey, ex).
    """
    edges_u8 = (np.asarray(edges) > 0).astype(np.uint8) * 255
    H, W = edges_u8.shape
    dt_raw, labels = cv2.distanceTransformWithLabels(
        255 - edges_u8,
        cv2.DIST_L2,
        dist_mask,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    dt_raw = np.asarray(dt_raw, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    dt_blur_rebuilt = cv2.GaussianBlur(dt_raw, DT_MAP_BLUR_KSIZE, DT_MAP_BLUR_SIGMA).astype(np.float32)

    edge_ys, edge_xs = np.nonzero(edges_u8 > 0)
    n_edge_px = int(len(edge_ys))
    max_lbl = int(labels.max()) if labels.size else 0
    lbl_to_ey = np.full(max_lbl + 1, -1, dtype=np.int32)
    lbl_to_ex = np.full(max_lbl + 1, -1, dtype=np.int32)
    if n_edge_px > 0:
        edge_lbls = labels[edge_ys, edge_xs]
        lbl_to_ey[edge_lbls] = edge_ys
        lbl_to_ex[edge_lbls] = edge_xs

    sob = compute_edge_tangent_and_type(blur_gray)
    checks: dict[str, Any] = {"n_edge_px": n_edge_px, "H": H, "W": W}
    if verify_exact and n_edge_px > 0:
        dt_at_edges = dt_raw[edge_ys, edge_xs]
        checks["edge_dt_raw_max"] = float(np.max(np.abs(dt_at_edges)))
        checks["edge_dt_raw_all_zero"] = bool(np.all(dt_at_edges == 0.0))
        mapped_ey = lbl_to_ey[labels]
        mapped_ex = lbl_to_ex[labels]
        all_mapped = bool(np.all(mapped_ey >= 0) and np.all(mapped_ex >= 0))
        checks["all_labels_mapped"] = all_mapped
        if all_mapped:
            yy, xx = np.indices((H, W), dtype=np.float64)
            euclid = np.hypot(xx - mapped_ex, yy - mapped_ey)
            diff = np.abs(euclid - dt_raw.astype(np.float64))
            checks["chamfer_vs_euclid_max_abs"] = float(np.max(diff))
            checks["chamfer_vs_euclid_med_abs"] = float(np.median(diff))
            checks["edge_euclid_max"] = float(np.max(euclid[edge_ys, edge_xs]))
        else:
            checks["chamfer_vs_euclid_max_abs"] = float("nan")
            checks["chamfer_vs_euclid_med_abs"] = float("nan")
            checks["edge_euclid_max"] = float("nan")
    else:
        checks["edge_dt_raw_max"] = 0.0 if n_edge_px == 0 else None
        checks["edge_dt_raw_all_zero"] = (n_edge_px == 0)
        checks["all_labels_mapped"] = (n_edge_px == 0)

    return {
        "edges": edges_u8,
        "dt_raw": dt_raw,
        "dt_blur_rebuilt": dt_blur_rebuilt,
        "labels": labels,
        "lbl_to_ey": lbl_to_ey,
        "lbl_to_ex": lbl_to_ex,
        "tx": sob["tx"],
        "ty": sob["ty"],
        "t_valid": sob["valid"],
        "edge_type": sob["edge_type"],
        "gnorm": sob["gnorm"],
        "H": H,
        "W": W,
        "checks": checks,
    }


def build_frame_edge_geometry(img_path: Path, *, verify_exact: bool = True) -> dict[str, Any]:
    """Load raw KITTI grayscale image and run the exact active Canny + DT pipeline."""
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
    edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
    geom = build_edge_geometry_from_edges(edges, blur, dist_mask=DT_DIST_MASK, verify_exact=verify_exact)
    geom["img_path"] = str(img_path)
    return geom


# ---------------------------------------------------------------------------
# 2. Diagnostic-Only 3D Silhouette Tangent Estimation (cKDTree + PCA)
# ---------------------------------------------------------------------------
def estimate_3d_silhouette_tangents(
    pts_lidar: np.ndarray,
    *,
    radius_m: float = SILH_RADIUS_M,
    max_k: int = SILH_MAX_K,
    min_k: int = SILH_MIN_K,
    min_linearity: float = SILH_MIN_LINEARITY,
    min_elev_span_deg: float = SILH_MIN_ELEV_SPAN_DEG,
) -> dict[str, np.ndarray]:
    """Estimate local 3D silhouette tangents from LiDAR foreground edge points.

    A point is marked 'estimable' ONLY if:
      - it has >= min_k (default 4) neighbors within radius_m (0.5 m, capped at max_k=12)
      - local PCA linearity (l1 - l2) / l1 >= min_linearity (0.70)
      - vertical elevation angles span >= min_elev_span_deg (0.5 deg) and >= 2 distinct angles,
        explicitly rejecting single-ring horizontal scanline artifacts.
    """
    pts = np.asarray(pts_lidar, dtype=np.float64)
    n = len(pts)
    tangents = np.zeros((n, 3), dtype=np.float64)
    estimable = np.zeros(n, dtype=bool)
    linearity = np.zeros(n, dtype=np.float64)
    elev_span_deg = np.zeros(n, dtype=np.float64)
    n_neighbors = np.zeros(n, dtype=np.int32)

    if n < min_k:
        return {
            "tangents": tangents,
            "estimable": estimable,
            "linearity": linearity,
            "elev_span_deg": elev_span_deg,
            "n_neighbors": n_neighbors,
        }

    elev_all = np.degrees(np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])))
    tree = cKDTree(pts)
    k_q = min(max_k, n)
    dists, idxs = tree.query(pts, k=k_q, distance_upper_bound=radius_m)
    if k_q == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    for i in range(n):
        valid_mask = np.isfinite(dists[i]) & (idxs[i] < n)
        nb_idx = idxs[i, valid_mask]
        m = int(len(nb_idx))
        n_neighbors[i] = m
        if m < min_k:
            continue

        nb_elev = elev_all[nb_idx]
        span = float(np.max(nb_elev) - np.min(nb_elev))
        elev_span_deg[i] = span
        # Require at least 2 distinct vertical elevation angles and >= min_elev_span_deg
        if span < min_elev_span_deg or len(np.unique(np.round(nb_elev, 4))) < 2:
            continue

        Q = pts[nb_idx]
        Qc = Q - Q.mean(axis=0)
        # SVD gives singular values in descending order
        _, svals, vt = np.linalg.svd(Qc, full_matrices=False)
        evals = svals * svals
        if evals[0] <= 1e-12:
            continue
        l1 = float(evals[0])
        l2 = float(evals[1]) if len(evals) > 1 else 0.0
        lin = (l1 - l2) / l1
        linearity[i] = lin
        if lin >= min_linearity:
            t_vec = vt[0]
            tn = float(np.linalg.norm(t_vec))
            if tn > 1e-12:
                tangents[i] = t_vec / tn
                estimable[i] = True

    return {
        "tangents": tangents,
        "estimable": estimable,
        "linearity": linearity,
        "elev_span_deg": elev_span_deg,
        "n_neighbors": n_neighbors,
    }


def project_tangent_angle_diff_deg(
    pts_lidar: np.ndarray,
    t_lidar: np.ndarray,
    t_estimable: np.ndarray,
    X: np.ndarray,
    K: np.ndarray,
    img_tx: np.ndarray,
    img_ty: np.ndarray,
    img_t_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D tangents via pi(K q) Jacobian and compute acute angle [0, 90] deg with t_img."""
    n = len(pts_lidar)
    angle_deg = np.full(n, np.nan, dtype=np.float64)
    ok_all = np.zeros(n, dtype=bool)
    if n == 0:
        return angle_deg, ok_all

    R = X[:3, :3]
    t = X[:3, 3]
    fx, fy = float(K[0, 0]), float(K[1, 1])

    pc = pts_lidar @ R.T + t
    d_cam = t_lidar @ R.T
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    z_ok = z > 1e-6
    inv_z = np.where(z_ok, 1.0 / np.where(z_ok, z, 1.0), 0.0)
    inv_z2 = inv_z * inv_z

    # J_pi @ d_cam
    du = fx * inv_z * d_cam[:, 0] - fx * x * inv_z2 * d_cam[:, 2]
    dv = fy * inv_z * d_cam[:, 1] - fy * y * inv_z2 * d_cam[:, 2]
    proj_norm = np.hypot(du, dv)

    valid = np.asarray(t_estimable, dtype=bool) & z_ok & (proj_norm >= SILH_MIN_NORM) & np.asarray(img_t_valid, dtype=bool)
    if np.any(valid):
        ptx = du[valid] / proj_norm[valid]
        pty = dv[valid] / proj_norm[valid]
        dot_abs = np.abs(ptx * img_tx[valid] + pty * img_ty[valid])
        dot_abs = np.clip(dot_abs, 0.0, 1.0)
        angle_deg[valid] = np.degrees(np.arccos(dot_abs))
        ok_all[valid] = True
    return angle_deg, ok_all


# ---------------------------------------------------------------------------
# 3. Point-level Evaluation Helpers
# ---------------------------------------------------------------------------
def count_in_bounds_points(
    X: np.ndarray,
    dt_frames: list[dict[str, Any]],
    K: np.ndarray,
    *,
    z_min: float = DT_Z_ACTIVE_MIN,
    border_px: float = DT_BORDER_PX,
) -> tuple[int, int]:
    """Return (n_total_edges, n_in_bounds) across all DT keyframes at pose X."""
    R, t = X[:3, :3], X[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    n_tot = 0
    n_in = 0
    for df in dt_frames:
        pts = np.asarray(df["pts"], dtype=np.float64)
        n_tot += len(pts)
        if len(pts) == 0:
            continue
        pc = pts @ R.T + t
        ok = pc[:, 2] >= z_min
        if not np.any(ok):
            continue
        pc_ok = pc[ok]
        u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
        v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
        W_im, H_im = int(df["W"]), int(df["H"])
        in_b = (u >= border_px) & (u < W_im - border_px) & (v >= border_px) & (v < H_im - border_px)
        n_in += int(np.sum(in_b))
    return n_tot, n_in


def evaluate_active_set_at_pose(
    X: np.ndarray,
    active_set: list[dict[str, Any]],
    frame_geoms: list[dict[str, Any]],
    frame_silh: list[dict[str, np.ndarray]],
    K: np.ndarray,
    *,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    dt_gate_px: float = DT_GATE_PX,
) -> dict[str, Any]:
    """Evaluate detailed point-level correspondence, raw/blur DT, orientation, and Jacobian data."""
    R, t = X[:3, :3], X[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    empty = {
        "n_active": 0,
        "keys": np.zeros((0, 2), dtype=np.int64),
        "frame_list_idx": np.zeros(0, dtype=np.int32),
        "u": np.zeros(0, dtype=np.float64),
        "v": np.zeros(0, dtype=np.float64),
        "z_raw": np.zeros(0, dtype=np.float64),
        "W": np.zeros(0, dtype=np.float64),
        "H": np.zeros(0, dtype=np.float64),
        "is_oob": np.zeros(0, dtype=bool),
        "dt_blur": np.zeros(0, dtype=np.float64),
        "dt_raw_euclid": np.zeros(0, dtype=np.float64),
        "nearest_ey": np.zeros(0, dtype=np.int32),
        "nearest_ex": np.zeros(0, dtype=np.int32),
        "edge_type": np.zeros(0, dtype=object),
        "orient_ok": np.zeros(0, dtype=bool),
        "orient_diff_deg": np.zeros(0, dtype=np.float64),
        "J": np.zeros((0, 6), dtype=np.float64),
        "w_irls": np.zeros(0, dtype=np.float64),
        "r_scaled": np.zeros(0, dtype=np.float64),
        "cost": 0.0,
    }
    if not active_set:
        return empty

    keys_l, fli_l = [], []
    u_l, v_l, z_l, w_l, h_l, oob_l = [], [], [], [], [], []
    dt_blur_l, dt_raw_l, ey_l, ex_l, etype_l = [], [], [], [], []
    ori_ok_l, ori_deg_l = [], []

    for item in active_set:
        fi = int(item["frame_list_idx"])
        pts = np.asarray(item["pts"], dtype=np.float64)
        orig_idx = np.asarray(item["orig_pt_idx"], dtype=np.int64)
        n = len(pts)
        if n == 0:
            continue

        geom = frame_geoms[fi]
        silh = frame_silh[fi]
        H_im, W_im = int(geom["H"]), int(geom["W"])

        pc = pts @ R.T + t
        z_raw = pc[:, 2]
        zc = np.maximum(z_raw, DT_OOB_Z_MIN)
        u = fx * pc[:, 0] / zc + cx
        v = fy * pc[:, 1] / zc + cy
        is_oob = (z_raw < DT_OOB_Z_MIN) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)

        # Blurred bilinear DT residual (unpenalized geometric comparison with dt_raw_euclid)
        dt_blur = bilinear_sample_dt_exact(item["dt"], u, v).astype(np.float64)

        # Discrete nearest-edge lookup from unblurred Canny label map
        px = np.clip(np.rint(u).astype(np.int32), 0, W_im - 1)
        py = np.clip(np.rint(v).astype(np.int32), 0, H_im - 1)
        lbls = geom["labels"][py, px]
        ey = geom["lbl_to_ey"][lbls]
        ex = geom["lbl_to_ex"][lbls]

        # Exact Euclidean distance from subpixel projection (u, v) to discrete edge pixel (ex, ey)
        has_edge = (ey >= 0) & (ex >= 0)
        dt_raw_euclid = np.where(has_edge, np.hypot(u - ex, v - ey), np.nan)
        ey_safe = np.where(has_edge, ey, 0)
        ex_safe = np.where(has_edge, ex, 0)
        etype = np.where(has_edge, geom["edge_type"][ey_safe, ex_safe], "unknown")

        img_tx = np.where(has_edge, geom["tx"][ey_safe, ex_safe], 0.0)
        img_ty = np.where(has_edge, geom["ty"][ey_safe, ex_safe], 0.0)
        img_t_valid = has_edge & geom["t_valid"][ey_safe, ex_safe]

        ang_deg, ori_ok = project_tangent_angle_diff_deg(
            pts,
            silh["tangents"][orig_idx],
            silh["estimable"][orig_idx],
            X,
            K,
            img_tx,
            img_ty,
            img_t_valid,
        )

        keys_l.append(np.column_stack([np.full(n, fi, dtype=np.int64), orig_idx]))
        fli_l.append(np.full(n, fi, dtype=np.int32))
        u_l.append(u)
        v_l.append(v)
        z_l.append(z_raw)
        w_l.append(np.full(n, float(W_im), dtype=np.float64))
        h_l.append(np.full(n, float(H_im), dtype=np.float64))
        oob_l.append(is_oob)
        dt_blur_l.append(dt_blur)
        dt_raw_l.append(dt_raw_euclid)
        ey_l.append(ey)
        ex_l.append(ex)
        etype_l.append(etype)
        ori_ok_l.append(ori_ok)
        ori_deg_l.append(ang_deg)

    if not keys_l:
        return empty

    xi0 = np.zeros(6, dtype=np.float64)
    ev = eval_dt_residuals_and_cost(
        xi0, R, t, active_set, K, f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=True
    )
    J, _, _ = compute_analytic_dt_jacobian(
        xi0, R, t, active_set, K, f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=True
    )

    keys = np.vstack(keys_l)
    return {
        "n_active": int(len(keys)),
        "keys": keys,
        "frame_list_idx": np.concatenate(fli_l),
        "u": np.concatenate(u_l),
        "v": np.concatenate(v_l),
        "z_raw": np.concatenate(z_l),
        "W": np.concatenate(w_l),
        "H": np.concatenate(h_l),
        "is_oob": np.concatenate(oob_l),
        "dt_blur": np.concatenate(dt_blur_l),
        "dt_raw_euclid": np.concatenate(dt_raw_l),
        "nearest_ey": np.concatenate(ey_l),
        "nearest_ex": np.concatenate(ex_l),
        "edge_type": np.concatenate(etype_l),
        "orient_ok": np.concatenate(ori_ok_l),
        "orient_diff_deg": np.concatenate(ori_deg_l),
        "J": J,
        "w_irls": ev["w_irls"],
        "r_scaled": ev["r_scaled"],
        "cost": float(ev["cost"]),
    }


def _nearest_edge_change_frac(cur: dict[str, Any], ref: dict[str, Any]) -> tuple[float, int]:
    """Fraction of shared active points whose discrete nearest-edge pixel (ey, ex) changed."""
    if cur["n_active"] == 0 or ref["n_active"] == 0:
        return 0.0, 0
    ref_map: dict[tuple[int, int], tuple[int, int]] = {}
    rk = ref["keys"]
    rey, rex = ref["nearest_ey"], ref["nearest_ex"]
    for i in range(ref["n_active"]):
        ref_map[(int(rk[i, 0]), int(rk[i, 1]))] = (int(rey[i]), int(rex[i]))

    ck = cur["keys"]
    cey, cex = cur["nearest_ey"], cur["nearest_ex"]
    n_common = 0
    n_changed = 0
    for i in range(cur["n_active"]):
        k = (int(ck[i, 0]), int(ck[i, 1]))
        if k in ref_map:
            n_common += 1
            if (int(cey[i]), int(cex[i])) != ref_map[k]:
                n_changed += 1
    if n_common == 0:
        return 0.0, 0
    return float(n_changed / n_common), n_common


def summarize_correspondence_row(
    seq: str,
    pose_name: str,
    support_mode: str,
    n_total_edges: int,
    n_in_bounds: int,
    ev: dict[str, Any],
    ref_evs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build one CSV row for correspondence_quality.csv."""
    n_act = int(ev["n_active"])
    dt_b = ev["dt_blur"]
    dt_r = ev["dt_raw_euclid"]
    dt_r_fin = dt_r[np.isfinite(dt_r)]
    both_fin = np.isfinite(dt_b) & np.isfinite(dt_r)
    diff_br = dt_b[both_fin] - dt_r[both_fin]

    # Unique nearest-edge pixels (per frame)
    if n_act > 0:
        valid_e = (ev["nearest_ey"] >= 0) & (ev["nearest_ex"] >= 0)
        if np.any(valid_e):
            edge_keys = np.column_stack([
                ev["frame_list_idx"][valid_e],
                ev["nearest_ey"][valid_e],
                ev["nearest_ex"][valid_e],
            ])
            _, counts = np.unique(edge_keys, axis=0, return_counts=True)
            n_unique = int(len(counts))
            many_to_one = float(n_act / max(n_unique, 1))
            max_pts_px = int(np.max(counts))
        else:
            n_unique = 0
            many_to_one = 0.0
            max_pts_px = 0
    else:
        n_unique = 0
        many_to_one = 0.0
        max_pts_px = 0

    chg_c3, _ = _nearest_edge_change_frac(ev, ref_evs["X_C3"]) if pose_name != "X_C3" else (0.0, n_act)
    chg_dt, _ = _nearest_edge_change_frac(ev, ref_evs["X_DT"]) if pose_name != "X_DT" else (0.0, n_act)
    chg_gt, _ = _nearest_edge_change_frac(ev, ref_evs["X_GT"]) if pose_name != "X_GT" else (0.0, n_act)

    ori_ok = ev["orient_ok"]
    ori_deg = ev["orient_diff_deg"][ori_ok]
    ori_frac = float(np.mean(ori_ok)) if n_act > 0 else 0.0
    if len(ori_deg) > 0:
        ori_med = float(np.median(ori_deg))
        ori_p90 = float(np.percentile(ori_deg, 90))
        ori_lt15 = float(np.mean(ori_deg < 15.0))
        ori_lt30 = float(np.mean(ori_deg < 30.0))
        ori_gt60 = float(np.mean(ori_deg > 60.0))
    else:
        ori_med = 0.0
        ori_p90 = 0.0
        ori_lt15 = 0.0
        ori_lt30 = 0.0
        ori_gt60 = 0.0

    z = ev["z_raw"]
    return {
        "seq": seq,
        "pose_name": pose_name,
        "support_mode": support_mode,
        "n_total_edges": int(n_total_edges),
        "n_in_bounds": int(n_in_bounds),
        "n_active": n_act,
        "gate_survival_ratio": float(n_act / max(n_in_bounds, 1)),
        "oob_ratio": float(np.mean(ev["is_oob"])) if n_act > 0 else 0.0,
        "dt_blur_mean": float(np.mean(dt_b)) if n_act > 0 else 0.0,
        "dt_blur_med": float(np.median(dt_b)) if n_act > 0 else 0.0,
        "dt_blur_rmse": float(np.sqrt(np.mean(dt_b * dt_b))) if n_act > 0 else 0.0,
        "dt_blur_p90": float(np.percentile(dt_b, 90)) if n_act > 0 else 0.0,
        "dt_blur_p95": float(np.percentile(dt_b, 95)) if n_act > 0 else 0.0,
        "dt_raw_euclid_mean": float(np.mean(dt_r_fin)) if len(dt_r_fin) > 0 else 0.0,
        "dt_raw_euclid_med": float(np.median(dt_r_fin)) if len(dt_r_fin) > 0 else 0.0,
        "dt_raw_euclid_p90": float(np.percentile(dt_r_fin, 90)) if len(dt_r_fin) > 0 else 0.0,
        "blur_minus_raw_med": float(np.median(diff_br)) if len(diff_br) > 0 else 0.0,
        "within_1px": float(np.mean(dt_r_fin <= 1.0)) if len(dt_r_fin) > 0 else 0.0,
        "within_2px": float(np.mean(dt_r_fin <= 2.0)) if len(dt_r_fin) > 0 else 0.0,
        "within_3px": float(np.mean(dt_r_fin <= 3.0)) if len(dt_r_fin) > 0 else 0.0,
        "within_5px": float(np.mean(dt_r_fin <= 5.0)) if len(dt_r_fin) > 0 else 0.0,
        "within_10px": float(np.mean(dt_r_fin <= 10.0)) if len(dt_r_fin) > 0 else 0.0,
        "n_unique_nearest_edge_px": n_unique,
        "many_to_one_ratio": many_to_one,
        "max_pts_per_edge_px": max_pts_px,
        "nearest_edge_change_vs_c3": chg_c3,
        "nearest_edge_change_vs_dt": chg_dt,
        "nearest_edge_change_vs_gt": chg_gt,
        "orient_estimable_frac": ori_frac,
        "orient_diff_med_deg": ori_med,
        "orient_diff_p90_deg": ori_p90,
        "orient_lt15_frac": ori_lt15,
        "orient_lt30_frac": ori_lt30,
        "orient_gt60_frac": ori_gt60,
        "depth_p10_m": float(np.percentile(z, 10)) if n_act > 0 else 0.0,
        "depth_p50_m": float(np.percentile(z, 50)) if n_act > 0 else 0.0,
        "depth_p90_m": float(np.percentile(z, 90)) if n_act > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Breakdown Aggregations (Orientation, Depth, Image Grid, Edge Type)
# ---------------------------------------------------------------------------
def _compute_group_stats(
    mask: np.ndarray,
    dt_blur: np.ndarray,
    gt_dt_blur: np.ndarray,
    J: np.ndarray,
    w_irls: np.ndarray,
    g_i: np.ndarray,
    g_abs_tot: np.ndarray,
    gt_norm_tot: float,
    gr_norm_tot: float,
    H_inv: np.ndarray | None,
) -> dict[str, Any]:
    cnt = int(np.sum(mask))
    if cnt == 0:
        return {
            "count": 0,
            "dt_med_px": None,
            "gt_dt_med_px": None,
            "H_tt_diag": {"hxx": 0.0, "hyy": 0.0, "hzz": 0.0},
            "H_RR_diag": {"hrr_x": 0.0, "hrr_y": 0.0, "hrr_z": 0.0},
            "grad_share": {"gx": 0.0, "gy": 0.0, "gz": 0.0, "grx": 0.0, "gry": 0.0, "grz": 0.0},
            "grad_t_norm_share": 0.0,
            "grad_r_norm_share": 0.0,
            "gn_update_contrib": [0.0] * 6,
            "gn_update_t_cm": 0.0,
            "gn_update_r_deg": 0.0,
        }

    Jm = J[mask]
    wm = w_irls[mask]
    # Gauss-Newton normal matrix diagonal blocks: J = [J_r (3), J_t (3)]
    wJ2 = wm[:, None] * (Jm * Jm)
    h_diag = np.sum(wJ2, axis=0)

    gm = g_i[mask]
    g_sum = np.sum(gm, axis=0)
    # Signed gradient component share normalized by total L1 magnitude (shows direction + cancellation)
    g_share = np.where(g_abs_tot > 1e-18, g_sum / np.where(g_abs_tot > 1e-18, g_abs_tot, 1.0), 0.0)

    gt_norm_m = float(np.sum(np.linalg.norm(gm[:, 3:6], axis=1)))
    gr_norm_m = float(np.sum(np.linalg.norm(gm[:, 0:3], axis=1)))
    gt_share = float(gt_norm_m / gt_norm_tot) if gt_norm_tot > 1e-18 else 0.0
    gr_share = float(gr_norm_m / gr_norm_tot) if gr_norm_tot > 1e-18 else 0.0

    if H_inv is not None:
        gn_u = -(H_inv @ g_sum)
        gn_t_cm = float(np.linalg.norm(gn_u[3:6]) * 100.0)
        gn_r_deg = float(np.degrees(np.linalg.norm(gn_u[0:3])))
        gn_list = [float(v) for v in gn_u]
    else:
        gn_list = [0.0] * 6
        gn_t_cm = 0.0
        gn_r_deg = 0.0

    gt_m = gt_dt_blur[mask]
    gt_m = gt_m[np.isfinite(gt_m)]
    return {
        "count": cnt,
        "dt_med_px": float(np.median(dt_blur[mask])),
        "gt_dt_med_px": float(np.median(gt_m)) if len(gt_m) > 0 else None,
        "H_tt_diag": {"hxx": float(h_diag[3]), "hyy": float(h_diag[4]), "hzz": float(h_diag[5])},
        "H_RR_diag": {"hrr_x": float(h_diag[0]), "hrr_y": float(h_diag[1]), "hrr_z": float(h_diag[2])},
        "grad_share": {
            "gx": float(g_share[3]),
            "gy": float(g_share[4]),
            "gz": float(g_share[5]),
            "grx": float(g_share[0]),
            "gry": float(g_share[1]),
            "grz": float(g_share[2]),
        },
        "grad_t_norm_share": gt_share,
        "grad_r_norm_share": gr_share,
        "gn_update_contrib": gn_list,
        "gn_update_t_cm": gn_t_cm,
        "gn_update_r_deg": gn_r_deg,
    }


def _gt_dt_for_active(
    active_set: list[dict[str, Any]],
    X_gt: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Compute blurred DT residuals of the exact same 3D points evaluated at X_GT (post-hoc)."""
    R, t = X_gt[:3, :3], X_gt[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    parts = []
    for item in active_set:
        pts = np.asarray(item["pts"], dtype=np.float64)
        if len(pts) == 0:
            continue
        pc = pts @ R.T + t
        zc = np.maximum(pc[:, 2], DT_OOB_Z_MIN)
        u = fx * pc[:, 0] / zc + cx
        v = fy * pc[:, 1] / zc + cy
        parts.append(bilinear_sample_dt_exact(item["dt"], u, v).astype(np.float64))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def compute_pose_breakdown(
    ev: dict[str, Any],
    gt_dt_blur: np.ndarray,
    K: np.ndarray,
) -> dict[str, Any]:
    """Compute orientation, depth, image-grid, radial, and edge-type breakdowns for a pose."""
    n = int(ev["n_active"])
    if n == 0:
        return {"n_active": 0}

    J = ev["J"]
    w_irls = ev["w_irls"]
    r_scaled = ev["r_scaled"]
    dt_blur = ev["dt_blur"]
    g_i = (w_irls * r_scaled)[:, None] * J
    g_abs_tot = np.sum(np.abs(g_i), axis=0)
    gt_norm_tot = float(np.sum(np.linalg.norm(g_i[:, 3:6], axis=1)))
    gr_norm_tot = float(np.sum(np.linalg.norm(g_i[:, 0:3], axis=1)))

    H = (J * w_irls[:, None]).T @ J
    H_sym = 0.5 * (H + H.T) + 1e-12 * np.eye(6, dtype=np.float64)
    try:
        H_inv = np.linalg.inv(H_sym)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H_sym)

    def _stats(mask: np.ndarray) -> dict[str, Any]:
        return _compute_group_stats(
            mask, dt_blur, gt_dt_blur, J, w_irls, g_i, g_abs_tot, gt_norm_tot, gr_norm_tot, H_inv
        )

    # 1. Orientation consistency bins
    ori_ok = ev["orient_ok"]
    ori_deg = ev["orient_diff_deg"]
    orient_bins: dict[str, Any] = {}
    for label, lo, hi in ORIENT_BINS:
        if hi < 90.0:
            m = ori_ok & (ori_deg >= lo) & (ori_deg < hi)
        else:
            m = ori_ok & (ori_deg >= lo) & (ori_deg <= hi)
        orient_bins[label] = _stats(m)
    orient_bins["unknown"] = _stats(~ori_ok)

    # 2. Depth bins
    z = ev["z_raw"]
    depth_bins: dict[str, Any] = {}
    for label, lo, hi in DEPTH_BINS:
        m = (z >= lo) & (z < hi) if math.isfinite(hi) else (z >= lo)
        depth_bins[label] = _stats(m)

    # 3. Image horizontal 4, vertical 4, 4x4 grid, principal-point radial 4
    u, v = ev["u"], ev["v"]
    W_im, H_im = ev["W"], ev["H"]
    hx = np.clip(np.floor(4.0 * u / np.maximum(W_im, 1.0)).astype(np.int32), 0, 3)
    vy = np.clip(np.floor(4.0 * v / np.maximum(H_im, 1.0)).astype(np.int32), 0, 3)

    horiz_bins = {f"h{i}": _stats(hx == i) for i in range(4)}
    vert_bins = {f"v{i}": _stats(vy == i) for i in range(4)}
    grid_4x4 = {f"r{iy}_c{ix}": _stats((vy == iy) & (hx == ix)) for iy in range(4) for ix in range(4)}

    cx, cy = float(K[0, 2]), float(K[1, 2])
    r_pp = np.hypot(u - cx, v - cy)
    r_max = np.maximum(
        np.maximum(np.hypot(cx, cy), np.hypot(W_im - cx, cy)),
        np.maximum(np.hypot(cx, H_im - cy), np.hypot(W_im - cx, H_im - cy)),
    )
    rb = np.clip(np.floor(4.0 * r_pp / np.maximum(r_max, 1.0)).astype(np.int32), 0, 3)
    radial_bins = {f"rad{i}": _stats(rb == i) for i in range(4)}

    # 4. Edge type bins
    etype = ev["edge_type"]
    edge_type_bins = {et: _stats(etype == et) for et in EDGE_TYPES}

    gn_total = -(H_inv @ np.sum(g_i, axis=0))
    return {
        "n_active": n,
        "dt_cost": float(ev["cost"]),
        "gn_update_total": [float(v) for v in gn_total],
        "gn_update_total_t_cm": float(np.linalg.norm(gn_total[3:6]) * 100.0),
        "gn_update_total_r_deg": float(np.degrees(np.linalg.norm(gn_total[0:3]))),
        "H_tt_diag_total": {
            "hxx": float(H[3, 3]),
            "hyy": float(H[4, 4]),
            "hzz": float(H[5, 5]),
        },
        "H_RR_diag_total": {
            "hrr_x": float(H[0, 0]),
            "hrr_y": float(H[1, 1]),
            "hrr_z": float(H[2, 2]),
        },
        "orientation_bins": orient_bins,
        "depth_bins": depth_bins,
        "image_horiz_4": horiz_bins,
        "image_vert_4": vert_bins,
        "image_grid_4x4": grid_4x4,
        "radial_pp_4": radial_bins,
        "edge_type_bins": edge_type_bins,
    }


def _compute_turnover(ev_a: dict[str, Any], ev_b: dict[str, Any]) -> dict[str, Any]:
    """Compute active-set and nearest-edge pixel turnover from pose A to pose B."""
    map_a: dict[tuple[int, int], int] = {}
    ka = ev_a["keys"]
    for i in range(ev_a["n_active"]):
        map_a[(int(ka[i, 0]), int(ka[i, 1]))] = i

    map_b: dict[tuple[int, int], int] = {}
    kb = ev_b["keys"]
    for i in range(ev_b["n_active"]):
        map_b[(int(kb[i, 0]), int(kb[i, 1]))] = i

    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    kept = keys_a & keys_b
    added = keys_b - keys_a
    dropped = keys_a - keys_b
    union_n = len(keys_a | keys_b)

    edge_changed = 0
    uv_shifts = []
    edge_shifts = []
    for k in kept:
        ia, ib = map_a[k], map_b[k]
        eya, exa = int(ev_a["nearest_ey"][ia]), int(ev_a["nearest_ex"][ia])
        eyb, exb = int(ev_b["nearest_ey"][ib]), int(ev_b["nearest_ex"][ib])
        if (eya, exa) != (eyb, exb):
            edge_changed += 1
        uv_shifts.append(math.hypot(ev_b["u"][ib] - ev_a["u"][ia], ev_b["v"][ib] - ev_a["v"][ia]))
        edge_shifts.append(math.hypot(exb - exa, eyb - eya))

    n_kept = len(kept)
    return {
        "n_before": len(keys_a),
        "n_after": len(keys_b),
        "n_kept": n_kept,
        "n_added": len(added),
        "n_dropped": len(dropped),
        "jaccard": float(n_kept / max(union_n, 1)),
        "survival_frac": float(n_kept / max(len(keys_a), 1)),
        "nearest_edge_changed_count": edge_changed,
        "nearest_edge_changed_frac": float(edge_changed / max(n_kept, 1)),
        "uv_shift_med_px": float(np.median(uv_shifts)) if uv_shifts else 0.0,
        "uv_shift_p90_px": float(np.percentile(uv_shifts, 90)) if uv_shifts else 0.0,
        "edge_shift_med_px": float(np.median(edge_shifts)) if edge_shifts else 0.0,
        "edge_shift_p90_px": float(np.percentile(edge_shifts, 90)) if edge_shifts else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Per-Sequence Runner & CLI
# ---------------------------------------------------------------------------
def audit_single_sequence(seq: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full Agent B correspondence & bias audit on one KITTI sequence."""
    data = load_exp112_seq_data(seq)
    K = data["K"]
    dt_frames = data["dt_frames"]
    img_dir = data["img_dir"]
    X_c3 = data["X_c3"]
    X_dt = data["X_dt"]
    X_gt = data["X_gt"]

    # Build exact Canny + nearest-edge geometry and 3D silhouette tangents per keyframe
    frame_geoms: list[dict[str, Any]] = []
    frame_silh: list[dict[str, np.ndarray]] = []
    cache_blur_diffs: list[float] = []
    chamfer_diffs: list[float] = []
    edge_zero_ok = True
    all_lbl_ok = True
    silh_est_cnt = 0
    silh_tot_cnt = 0

    for df in dt_frames:
        fid = int(df["frame_id"])
        img_p = img_dir / f"{fid:06d}.png"
        geom = build_frame_edge_geometry(img_p, verify_exact=True)
        frame_geoms.append(geom)
        ck = geom["checks"]
        edge_zero_ok = edge_zero_ok and bool(ck.get("edge_dt_raw_all_zero", False))
        all_lbl_ok = all_lbl_ok and bool(ck.get("all_labels_mapped", False))
        if ck.get("chamfer_vs_euclid_max_abs") is not None and math.isfinite(ck["chamfer_vs_euclid_max_abs"]):
            chamfer_diffs.append(float(ck["chamfer_vs_euclid_max_abs"]))
        cache_dt = np.asarray(df["dt"], dtype=np.float32)
        if cache_dt.shape == geom["dt_blur_rebuilt"].shape:
            cache_blur_diffs.append(float(np.max(np.abs(cache_dt - geom["dt_blur_rebuilt"]))))

        silh = estimate_3d_silhouette_tangents(df["pts"])
        frame_silh.append(silh)
        silh_est_cnt += int(np.sum(silh["estimable"]))
        silh_tot_cnt += int(len(df["pts"]))

    poses = {"X_C3": X_c3, "X_DT": X_dt, "X_GT": X_gt}
    in_bounds_map = {name: count_in_bounds_points(X, dt_frames, K) for name, X in poses.items()}

    # Fixed support: X_C3 active set frozen across all 3 poses
    act_c3, _ = collect_dt_active(X_c3, dt_frames, K, dt_gate_px=DT_GATE_PX)
    fixed_evs = {
        name: evaluate_active_set_at_pose(X, act_c3, frame_geoms, frame_silh, K)
        for name, X in poses.items()
    }

    # Dynamic support: re-gated at each pose
    dyn_acts = {
        name: collect_dt_active(X, dt_frames, K, dt_gate_px=DT_GATE_PX)[0]
        for name, X in poses.items()
    }
    dyn_evs = {
        name: evaluate_active_set_at_pose(X, dyn_acts[name], frame_geoms, frame_silh, K)
        for name, X in poses.items()
    }

    csv_rows: list[dict[str, Any]] = []
    for support_mode, ev_map in (("fixed_c3", fixed_evs), ("dynamic", dyn_evs)):
        for pose_name in ("X_C3", "X_DT", "X_GT"):
            n_tot, n_in = in_bounds_map[pose_name]
            csv_rows.append(
                summarize_correspondence_row(
                    seq, pose_name, support_mode, n_tot, n_in, ev_map[pose_name], ev_map
                )
            )

    # Spatial / depth / edge-type / orientation breakdown at X_C3 and X_DT (dynamic active set)
    gt_dt_at_c3 = _gt_dt_for_active(dyn_acts["X_C3"], X_gt, K)
    gt_dt_at_dt = _gt_dt_for_active(dyn_acts["X_DT"], X_gt, K)
    breakdown_c3 = compute_pose_breakdown(dyn_evs["X_C3"], gt_dt_at_c3, K)
    breakdown_dt = compute_pose_breakdown(dyn_evs["X_DT"], gt_dt_at_dt, K)

    # Per-outer-iter correspondence turnover: X_C3 -> after it0 -> after it1
    X_replay, replay_diag = solve_dt_refine_v2_audited(X_c3, dt_frames, K)
    traces = replay_diag.get("outer_traces", [])
    iter_poses: list[tuple[str, np.ndarray]] = [("X_C3", X_c3)]
    for tr in traces:
        if "X_after" in tr:
            iter_poses.append((f"after_it{tr['iter']}", np.asarray(tr["X_after"], dtype=np.float64)))
    iter_evs: dict[str, dict[str, Any]] = {}
    for pname, Xp in iter_poses:
        act_p, _ = collect_dt_active(Xp, dt_frames, K, dt_gate_px=DT_GATE_PX)
        iter_evs[pname] = evaluate_active_set_at_pose(Xp, act_p, frame_geoms, frame_silh, K)

    turnover: dict[str, Any] = {}
    for i in range(len(iter_poses) - 1):
        a_name = iter_poses[i][0]
        b_name = iter_poses[i + 1][0]
        turnover[f"{a_name}->{b_name}"] = _compute_turnover(iter_evs[a_name], iter_evs[b_name])
    if len(iter_poses) >= 3:
        turnover[f"{iter_poses[0][0]}->{iter_poses[-1][0]}"] = _compute_turnover(
            iter_evs[iter_poses[0][0]], iter_evs[iter_poses[-1][0]]
        )

    seq_summary = {
        "seq": seq,
        "n_dt_keyframes": len(dt_frames),
        "exact_pipeline_checks": {
            "edge_dt_raw_all_zero": edge_zero_ok,
            "all_labels_mapped": all_lbl_ok,
            "chamfer_vs_euclid_max_abs_px": float(max(chamfer_diffs)) if chamfer_diffs else None,
            "rebuilt_vs_cached_dt_max_abs_px": float(max(cache_blur_diffs)) if cache_blur_diffs else None,
            "replay_vs_recorded_X_dt": pose_diff_metrics(X_replay, X_dt),
        },
        "silhouette_tangent_stats": {
            "n_total_pts": silh_tot_cnt,
            "n_estimable_pts": silh_est_cnt,
            "estimable_frac": float(silh_est_cnt / max(silh_tot_cnt, 1)),
            "radius_m": SILH_RADIUS_M,
            "max_k": SILH_MAX_K,
            "min_k": SILH_MIN_K,
            "min_linearity": SILH_MIN_LINEARITY,
            "min_elev_span_deg": SILH_MIN_ELEV_SPAN_DEG,
        },
        "breakdown_dynamic_X_C3": breakdown_c3,
        "breakdown_dynamic_X_DT": breakdown_dt,
        "outer_iter_turnover": turnover,
    }
    return csv_rows, seq_summary


def run_correspondence_audit(
    seqs: list[str] | tuple[str, ...] | None = None,
    *,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Run Agent B correspondence quality & diagnostic bias audit and save CSV/JSON outputs."""
    target_seqs = list(seqs) if seqs is not None else list(ALL_SEQS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    per_seq: dict[str, Any] = {}
    for seq in target_seqs:
        rows, seq_sum = audit_single_sequence(seq)
        all_rows.extend(rows)
        per_seq[seq] = seq_sum

    csv_path = out_dir / "correspondence_quality.csv"
    write_csv_rows(csv_path, CORR_CSV_FIELDS, all_rows)

    summary = {
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "seqs": target_seqs,
        "notes": {
            "gt_usage": "Post-hoc diagnostic only; never passed into optimization.",
            "dt_caveat": "Low DT distance at GT is NOT proof of physical correspondence correctness.",
            "within_kpx_basis": "dt_raw_euclid (unblurred Euclidean distance in px to nearest Canny pixel).",
            "orient_frac_basis": "orient_lt15_frac, orient_lt30_frac, orient_gt60_frac are fractions of orient-estimable points.",
            "grad_share_basis": "Signed sum g_b[k] / sum_all |g_i[k]| (shows pull direction and cancellation).",
        },
        "sequences": per_seq,
    }
    json_path = out_dir / "correspondence_breakdown_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "n_rows": len(all_rows),
        "rows": all_rows,
        "summary": summary,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SPADE-EXP-112 Agent B: 2D-3D correspondence quality audit")
    ap.add_argument(
        "--seqs",
        type=str,
        default=",".join(ALL_SEQS),
        help="Comma-separated KITTI sequence IDs, e.g. 04 or 00,01,04",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for CSV/JSON artifacts",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    seqs = [s.strip().zfill(2) for s in args.seqs.split(",") if s.strip()]
    res = run_correspondence_audit(seqs=seqs, out_dir=args.out_dir)
    print(f"Wrote {res['n_rows']} rows to {res['csv_path']}")
    print(f"Wrote breakdown summary to {res['json_path']}")


if __name__ == "__main__":
    main()
