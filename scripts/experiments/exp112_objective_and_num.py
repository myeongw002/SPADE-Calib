#!/usr/bin/env python3
"""SPADE-EXP-112 Agent C: DT Objective & Numerical Optimization Diagnostics.

Implements 5 read-only diagnostic analyses and a combined CLI:
  1. jacobian_validation.csv       (analytic bilinear vs forward/central FD & edge_normal_approx)
  2. observability_analysis.csv    (IRLS GN H, Schur complements, eigenspectrum, GN vs TRF step)
  3. gt_objective_analysis.csv     (E(X_C3/DT/GT) across fixed_c3/fixed_gt/dynamic + GT bias)
  4. objective_profile.csv         (1D slices around C3/DT/GT + 5-DoF re-optimized profiles)
  5. seq04_numerical_sensitivity.csv (Seq 04 M3/M0 ULP pairs + single-factor replay suite)

Strictly diagnostic-only and read-only on src/, prior results/*, and prior exp104..111 scripts.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into optimization).
No figures, PNG, PDF, or plotting scripts.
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
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp112_common import (
    ALL_SEQS,
    DIFF_STEP,
    DT_BORDER_PX,
    DT_CANNY_HI,
    DT_CANNY_LO,
    DT_DIST_MASK,
    DT_GATE_PX,
    DT_IMG_BLUR_KSIZE,
    DT_IMG_BLUR_SIGMA,
    DT_OOB_Z_MIN,
    DT_OOB_Z_PENALTY_SCALE,
    DT_Z_ACTIVE_MIN,
    F_SCALE_DT_PX,
    FTOL,
    MAX_NFEV,
    OOB_PENALTY,
    OUTER_ITERS,
    OUT_DIR,
    PRIORITY_SEQS,
    XTOL,
    _left_jac_so3,
    collect_dt_active,
    compute_analytic_dt_jacobian,
    eval_dt_residuals_and_cost,
    eval_pose_vs_gt,
    load_exp112_seq_data,
    pose_diff_metrics,
    reconstruct_seq04_ulp_pair,
    solve_dt_refine_v2_audited,
    write_csv_rows,
)

PARAM_NAMES: tuple[str, ...] = ("rx", "ry", "rz", "tx", "ty", "tz")


# ---------------------------------------------------------------------------
# Small numeric & Lie-algebra helpers
# ---------------------------------------------------------------------------
def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18 or not (math.isfinite(na) and math.isfinite(nb)):
        return float("nan")
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _xi_from_poses(X_target: np.ndarray, X_anchor: np.ndarray) -> np.ndarray:
    """Left-perturbation xi s.t. R_target = exp(xi[:3]) @ R_anchor, t_target = t_anchor + xi[3:6]."""
    dR = np.asarray(X_target[:3, :3], dtype=np.float64) @ np.asarray(X_anchor[:3, :3], dtype=np.float64).T
    rv = Rotation.from_matrix(dR).as_rotvec()
    dt = np.asarray(X_target[:3, 3], dtype=np.float64) - np.asarray(X_anchor[:3, 3], dtype=np.float64)
    return np.concatenate([rv, dt])


def _pose_from_xi(xi: np.ndarray, R0: np.ndarray, t0: np.ndarray) -> np.ndarray:
    X = np.eye(4, dtype=np.float64)
    X[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
    X[:3, 3] = t0 + xi[3:6]
    return X


def _compute_eff_rank(eigs: np.ndarray, rcond: float = 1e-12) -> tuple[int, float]:
    pos = np.maximum(np.asarray(eigs, dtype=np.float64), 0.0)
    mx = float(np.max(pos)) if len(pos) else 0.0
    if mx <= 1e-30:
        return 0, 0.0
    rank_tol = int(np.sum(pos > rcond * mx))
    p = pos / float(np.sum(pos))
    p = p[p > 1e-30]
    rank_ent = float(math.exp(-float(np.sum(p * np.log(p)))))
    return rank_tol, rank_ent


def _cond_psd(eigs: np.ndarray) -> float:
    e_min = float(np.min(eigs))
    e_max = float(np.max(eigs))
    if e_min <= 1e-30:
        return float("inf")
    return float(e_max / e_min)


def compute_schur_observability(
    H: np.ndarray,
    g: np.ndarray,
    *,
    pinv_rcond: float = 1e-12,
) -> dict[str, Any]:
    """Compute IRLS Gauss-Newton (PSD, NOT exact Hessian) block eigenspectrum and Schur complements.

    Parameter ordering and units: [rx, ry, rz, tx, ty, tz] in [rad, rad, rad, m, m, m].
    """
    H = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    g = np.asarray(g, dtype=np.float64)
    H_RR = H[:3, :3]
    H_Rt = H[:3, 3:]
    H_tR = H[3:, :3]
    H_tt = H[3:, 3:]

    S_t = H_tt - H_tR @ np.linalg.pinv(H_RR, rcond=pinv_rcond) @ H_Rt
    H_t_given_R = 0.5 * (S_t + S_t.T)

    S_R = H_RR - H_Rt @ np.linalg.pinv(H_tt, rcond=pinv_rcond) @ H_tR
    H_R_given_t = 0.5 * (S_R + S_R.T)

    eig_H, vec_H = np.linalg.eigh(H)
    eig_tt, vec_tt = np.linalg.eigh(H_tt)
    eig_RR, vec_RR = np.linalg.eigh(H_RR)
    eig_t_gR, vec_t_gR = np.linalg.eigh(H_t_given_R)
    eig_R_gt, vec_R_gt = np.linalg.eigh(H_R_given_t)

    n_tt = float(np.linalg.norm(H_tt, ord="fro"))
    n_RR = float(np.linalg.norm(H_RR, ord="fro"))
    n_tR = float(np.linalg.norm(H_tR, ord="fro"))
    denom = math.sqrt(max(n_tt * n_RR, 0.0))
    coupling_ratio = float(n_tR / denom) if denom > 1e-30 else float("nan")

    schur_t_ret = float(eig_t_gR[0] / eig_tt[0]) if eig_tt[0] > 1e-30 else float("nan")
    schur_R_ret = float(eig_R_gt[0] / eig_RR[0]) if eig_RR[0] > 1e-30 else float("nan")

    eff_rank_tol, eff_rank_ent = _compute_eff_rank(eig_H, rcond=pinv_rcond)
    dx_gn = -np.linalg.pinv(H, rcond=pinv_rcond) @ g

    return {
        "H": H,
        "g": g,
        "H_RR": H_RR,
        "H_Rt": H_Rt,
        "H_tR": H_tR,
        "H_tt": H_tt,
        "H_t_given_R": H_t_given_R,
        "H_R_given_t": H_R_given_t,
        "eig_H": eig_H,
        "vec_H": vec_H,
        "eig_tt": eig_tt,
        "vec_tt": vec_tt,
        "eig_RR": eig_RR,
        "vec_RR": vec_RR,
        "eig_t_given_R": eig_t_gR,
        "vec_t_given_R": vec_t_gR,
        "eig_R_given_t": eig_R_gt,
        "vec_R_given_t": vec_R_gt,
        "eff_rank_tol": eff_rank_tol,
        "eff_rank_ent": eff_rank_ent,
        "cond_H": _cond_psd(eig_H),
        "cond_tt": _cond_psd(eig_tt),
        "cond_RR": _cond_psd(eig_RR),
        "cond_t_given_R": _cond_psd(eig_t_gR),
        "cond_R_given_t": _cond_psd(eig_R_gt),
        "coupling_ratio": coupling_ratio,
        "schur_t_retention": schur_t_ret,
        "schur_R_retention": schur_R_ret,
        "dx_gn": dx_gn,
    }


def _compute_irls_H_g(J: np.ndarray, r_scaled: np.ndarray, w_irls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute IRLS weighted Gauss-Newton matrix H = J^T W J and gradient g = J^T W r."""
    H = J.T @ (w_irls[:, None] * J)
    H = 0.5 * (H + H.T)
    g = J.T @ (w_irls * r_scaled)
    return H, g


def _build_fd_jacobian(
    xi: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    dt_active: list[dict[str, Any]],
    K: np.ndarray,
    *,
    scheme: str,
    h: float,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    dt_gate_px: float = DT_GATE_PX,
    oob_penalty: bool = OOB_PENALTY,
) -> np.ndarray:
    """Finite-difference Jacobian of r_scaled(xi) with respect to left-perturbation xi in R^6."""
    if scheme == "2-point":
        r0 = eval_dt_residuals_and_cost(
            xi, R0, t0, dt_active, K,
            f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
        )["r_scaled"]
        J = np.empty((len(r0), 6), dtype=np.float64)
        for j in range(6):
            xp = xi.copy()
            xp[j] += h
            rp = eval_dt_residuals_and_cost(
                xp, R0, t0, dt_active, K,
                f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
            )["r_scaled"]
            J[:, j] = (rp - r0) / h
        return J
    if scheme == "3-point":
        n_r = sum(len(a["pts"]) for a in dt_active)
        J = np.empty((n_r, 6), dtype=np.float64)
        for j in range(6):
            xp = xi.copy()
            xm = xi.copy()
            xp[j] += h
            xm[j] -= h
            rp = eval_dt_residuals_and_cost(
                xp, R0, t0, dt_active, K,
                f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
            )["r_scaled"]
            rm = eval_dt_residuals_and_cost(
                xm, R0, t0, dt_active, K,
                f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
            )["r_scaled"]
            J[:, j] = (rp - rm) / (2.0 * h)
        return J
    raise ValueError(f"Unsupported FD scheme: {scheme}")


def _build_unblurred_edge_label_cache(
    img_dir: Path,
    frame_ids: list[int],
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build per-frame unblurred distanceTransformWithLabels lookup tables (labels, lut_x, lut_y)."""
    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fid in sorted(set(frame_ids)):
        img_p = img_dir / f"{fid:06d}.png"
        if not img_p.is_file():
            continue
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
        edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
        _, labels = cv2.distanceTransformWithLabels(
            255 - edges, cv2.DIST_L2, DT_DIST_MASK, labelType=cv2.DIST_LABEL_PIXEL
        )
        edge_yx = np.argwhere(edges > 0)
        if len(edge_yx) == 0:
            continue
        max_lbl = int(labels.max())
        lut_x = np.zeros(max_lbl + 1, dtype=np.float64)
        lut_y = np.zeros(max_lbl + 1, dtype=np.float64)
        lbl_at_edges = labels[edge_yx[:, 0], edge_yx[:, 1]]
        lut_x[lbl_at_edges] = edge_yx[:, 1].astype(np.float64)
        lut_y[lbl_at_edges] = edge_yx[:, 0].astype(np.float64)
        cache[fid] = (labels, lut_x, lut_y)
    return cache


def _compute_edge_normal_approx_jacobian(
    xi: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    dt_active: list[dict[str, Any]],
    K: np.ndarray,
    label_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    oob_penalty: bool = OOB_PENALTY,
) -> tuple[np.ndarray | None, str]:
    """Approximation: unblurred distanceTransformWithLabels unit vector from nearest Canny pixel
    to (u, v), projected via J_pi * J_SE3. NOT the exact derivative of the blurred bilinear DT map.
    """
    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
    t = t0 + xi[3:6]
    Jl = _left_jac_so3(xi[:3])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    inv_fs = 1.0 / float(f_scale_dt_px)

    J_parts: list[np.ndarray] = []
    n_missing = 0
    for item in dt_active:
        fid = int(item["frame_id"])
        if fid not in label_cache:
            n_missing += 1
            continue
        labels, lut_x, lut_y = label_cache[fid]
        H_im, W_im = int(item["H"]), int(item["W"])
        Rp = item["pts"] @ R.T
        pc = Rp + t
        x, y, z_raw = pc[:, 0], pc[:, 1], pc[:, 2]
        if oob_penalty:
            zc = np.maximum(z_raw, DT_OOB_Z_MIN)
            z_clamped = z_raw < DT_OOB_Z_MIN
        else:
            zc = np.maximum(z_raw, 0.5)
            z_clamped = z_raw < 0.5

        inv_z = 1.0 / zc
        u = fx * x * inv_z + cx
        v = fy * y * inv_z + cy

        x_nn = np.clip(np.rint(u).astype(np.int32), 0, W_im - 1)
        y_nn = np.clip(np.rint(v).astype(np.int32), 0, H_im - 1)
        lbl = labels[y_nn, x_nn]
        ex = lut_x[lbl]
        ey = lut_y[lbl]
        du_e = u - ex
        dv_e = v - ey
        dist = np.hypot(du_e, dv_e)
        dD_du = np.where(dist > 1e-12, du_e / np.where(dist > 1e-12, dist, 1.0), 0.0)
        dD_dv = np.where(dist > 1e-12, dv_e / np.where(dist > 1e-12, dist, 1.0), 0.0)

        du_dx = fx * inv_z
        du_dz = np.where(z_clamped, 0.0, -fx * x * inv_z * inv_z)
        dv_dy = fy * inv_z
        dv_dz = np.where(z_clamped, 0.0, -fy * y * inv_z * inv_z)

        if oob_penalty:
            dx_lo = u < 0.0
            dx_hi = u > (float(W_im) - 1.0)
            dy_lo = v < 0.0
            dy_hi = v > (float(H_im) - 1.0)
            dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (float(W_im) - 1.0))
            dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (float(H_im) - 1.0))
            is_oob = (z_raw < DT_OOB_Z_MIN) | dx_lo | dx_hi | dy_lo | dy_hi
            hyp = np.hypot(dx_out, dy_out)
            hyp_safe = np.where(hyp > 1e-12, hyp, 1.0)
            dh_du = np.where(dx_lo, -dx_out / hyp_safe, np.where(dx_hi, dx_out / hyp_safe, 0.0))
            dh_dv = np.where(dy_lo, -dy_out / hyp_safe, np.where(dy_hi, dy_out / hyp_safe, 0.0))
            dval_du = np.where(is_oob, dh_du, dD_du)
            dval_dv = np.where(is_oob, dh_dv, dD_dv)
            dval_dz_direct = np.where(z_raw < DT_OOB_Z_MIN, -DT_OOB_Z_PENALTY_SCALE, 0.0)
        else:
            dval_du = dD_du
            dval_dv = dD_dv
            dval_dz_direct = np.zeros(len(pc), dtype=np.float64)

        gx = dval_du * du_dx
        gy = dval_dv * dv_dy
        gz = dval_du * du_dz + dval_dv * dv_dz + dval_dz_direct
        g_pc = np.stack([gx, gy, gz], axis=1)
        J_r_left = np.cross(Rp, g_pc) @ Jl
        J_parts.append(np.hstack([J_r_left, g_pc]) * inv_fs)

    if n_missing > 0 or not J_parts:
        return None, f"missing_images:{n_missing}"
    return np.vstack(J_parts), "ok_unblurred_edge_normal_approx"


def _compute_jacobian_metrics(
    J: np.ndarray,
    J_ref: np.ndarray,
    r_scaled: np.ndarray,
    w_irls: np.ndarray,
) -> dict[str, float]:
    """Compare Jacobian J against reference J_ref on a subset of rows."""
    n = len(J)
    if n == 0:
        out = {
            "abs_err_max": float("nan"),
            "abs_err_p95": float("nan"),
            "abs_err_med": float("nan"),
            "rel_err_med": float("nan"),
            "grad_dir_cos": float("nan"),
            "grad_norm_ratio": float("nan"),
            "gn_step_dir_cos": float("nan"),
        }
        for p in PARAM_NAMES:
            out[f"max_param_abs_err_{p}"] = float("nan")
        return out

    diff = np.abs(J - J_ref)
    abs_err_max = float(np.max(diff))
    abs_err_p95 = float(np.percentile(diff, 95.0))
    abs_err_med = float(np.median(diff))

    ref_abs = np.abs(J_ref)
    nz = ref_abs > 1e-6
    rel_err_med = float(np.median(diff[nz] / ref_abs[nz])) if np.any(nz) else 0.0

    # Normalize subset IRLS weights to unit sum scale consistently
    w_sub = w_irls
    H, g = _compute_irls_H_g(J, r_scaled, w_sub)
    H_ref, g_ref = _compute_irls_H_g(J_ref, r_scaled, w_sub)
    grad_dir_cos = _safe_cos(g, g_ref)
    gn_ref_norm = float(np.linalg.norm(g_ref))
    grad_norm_ratio = float(np.linalg.norm(g) / gn_ref_norm) if gn_ref_norm > 1e-18 else float("nan")

    dx_gn = -np.linalg.pinv(H, rcond=1e-12) @ g
    dx_gn_ref = -np.linalg.pinv(H_ref, rcond=1e-12) @ g_ref
    gn_step_dir_cos = _safe_cos(dx_gn, dx_gn_ref)

    out = {
        "abs_err_max": abs_err_max,
        "abs_err_p95": abs_err_p95,
        "abs_err_med": abs_err_med,
        "rel_err_med": rel_err_med,
        "grad_dir_cos": grad_dir_cos,
        "grad_norm_ratio": grad_norm_ratio,
        "gn_step_dir_cos": gn_step_dir_cos,
    }
    for j, p in enumerate(PARAM_NAMES):
        out[f"max_param_abs_err_{p}"] = float(np.max(diff[:, j]))
    return out


# ---------------------------------------------------------------------------
# Diagnostic 1: jacobian_validation.csv
# ---------------------------------------------------------------------------
def run_jacobian_validation(
    seqs: list[str] | tuple[str, ...] = PRIORITY_SEQS,
    *,
    out_path: Path | None = None,
    include_edge_normal_approx: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    xi0 = np.zeros(6, dtype=np.float64)

    for seq in seqs:
        data = load_exp112_seq_data(seq)
        K = data["K"]
        dt_frames = data["dt_frames"]
        label_cache = (
            _build_unblurred_edge_label_cache(data["img_dir"], [int(df["frame_id"]) for df in dt_frames])
            if include_edge_normal_approx
            else {}
        )

        for anchor_name, X_anchor in (("X_C3", data["X_c3"]), ("X_DT", data["X_dt"])):
            R0 = X_anchor[:3, :3].copy()
            t0 = X_anchor[:3, 3].copy()
            dt_active, n_tot = collect_dt_active(X_anchor, dt_frames, K, dt_gate_px=DT_GATE_PX)
            if n_tot == 0:
                continue

            ev = eval_dt_residuals_and_cost(xi0, R0, t0, dt_active, K)
            r_scaled = ev["r_scaled"]
            w_irls = ev["w_irls"]

            t_start = time.perf_counter()
            J_ref, is_kink, is_oob = compute_analytic_dt_jacobian(xi0, R0, t0, dt_active, K)
            t_analytic = time.perf_counter() - t_start

            mask_smooth = (~is_kink) & (~is_oob)
            mask_kink_oob = is_kink | is_oob
            subsets = (
                ("smooth_interior", mask_smooth),
                ("kink_or_oob", mask_kink_oob),
                ("all", np.ones(n_tot, dtype=bool)),
            )

            methods: list[tuple[str, np.ndarray, float, int, str]] = []

            # Active solver forward FD (2-point, diff_step=1e-4)
            ts = time.perf_counter()
            J_fwd = _build_fd_jacobian(xi0, R0, t0, dt_active, K, scheme="2-point", h=DIFF_STEP)
            methods.append(("forward_2pt_1e-4", J_fwd, time.perf_counter() - ts, 0, "active solver FD"))

            # Central FD 3-point sweep
            for h_str, h_val in (("1e-3", 1e-3), ("1e-4", 1e-4), ("1e-5", 1e-5), ("1e-6", 1e-6)):
                ts = time.perf_counter()
                J_c = _build_fd_jacobian(xi0, R0, t0, dt_active, K, scheme="3-point", h=h_val)
                methods.append((f"central_3pt_{h_str}", J_c, time.perf_counter() - ts, 0, f"central FD h={h_str}"))

            # Analytic bilinear (exact derivative of smooth bilinear DT residual)
            methods.append(("analytic_bilinear", J_ref, t_analytic, 0, "exact bilinear chain rule (reference)"))

            # Optional unblurred edge-normal approximation
            if include_edge_normal_approx:
                ts = time.perf_counter()
                J_en, en_note = _compute_edge_normal_approx_jacobian(xi0, R0, t0, dt_active, K, label_cache)
                t_en = time.perf_counter() - ts
                if J_en is not None:
                    methods.append((
                        "edge_normal_approx",
                        J_en,
                        t_en,
                        1,
                        "APPROX: unblurred distanceTransformWithLabels unit vector via J_pi J_SE3",
                    ))
                else:
                    rows.append({
                        "seq": seq,
                        "anchor": anchor_name,
                        "method": "edge_normal_approx",
                        "subset": "skipped",
                        "ref_method": "analytic_bilinear",
                        "is_approx": 1,
                        "n_pts": 0,
                        "n_total_pts": n_tot,
                        "n_kink": int(np.sum(is_kink)),
                        "n_oob": int(np.sum(is_oob)),
                        "jac_eval_s": t_en,
                        "notes": f"skipped:{en_note}",
                    })

            for m_name, J_m, eval_s, is_approx, note in methods:
                for sub_name, mask in subsets:
                    metrics = _compute_jacobian_metrics(
                        J_m[mask], J_ref[mask], r_scaled[mask], w_irls[mask]
                    )
                    rows.append({
                        "seq": seq,
                        "anchor": anchor_name,
                        "method": m_name,
                        "subset": sub_name,
                        "ref_method": "analytic_bilinear",
                        "is_approx": is_approx,
                        "n_pts": int(np.sum(mask)),
                        "n_total_pts": n_tot,
                        "n_kink": int(np.sum(is_kink)),
                        "n_oob": int(np.sum(is_oob)),
                        "abs_err_max": metrics["abs_err_max"],
                        "abs_err_p95": metrics["abs_err_p95"],
                        "abs_err_med": metrics["abs_err_med"],
                        "rel_err_med": metrics["rel_err_med"],
                        "grad_dir_cos": metrics["grad_dir_cos"],
                        "grad_norm_ratio": metrics["grad_norm_ratio"],
                        "gn_step_dir_cos": metrics["gn_step_dir_cos"],
                        **{f"max_param_abs_err_{p}": metrics[f"max_param_abs_err_{p}"] for p in PARAM_NAMES},
                        "jac_eval_s": eval_s,
                        "notes": note,
                    })

    fieldnames = [
        "seq", "anchor", "method", "subset", "ref_method", "is_approx",
        "n_pts", "n_total_pts", "n_kink", "n_oob",
        "abs_err_max", "abs_err_p95", "abs_err_med", "rel_err_med",
        "grad_dir_cos", "grad_norm_ratio", "gn_step_dir_cos",
        *(f"max_param_abs_err_{p}" for p in PARAM_NAMES),
        "jac_eval_s", "notes",
    ]
    write_csv_rows(out_path or (OUT_DIR / "jacobian_validation.csv"), fieldnames, rows)
    return rows


# ---------------------------------------------------------------------------
# Diagnostic 2: observability_analysis.csv
# ---------------------------------------------------------------------------
def run_observability_analysis(
    seqs: list[str] | tuple[str, ...] = PRIORITY_SEQS,
    *,
    out_path: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    xi0 = np.zeros(6, dtype=np.float64)

    for seq in seqs:
        data = load_exp112_seq_data(seq)
        K = data["K"]
        dt_frames = data["dt_frames"]
        _, diag = solve_dt_refine_v2_audited(data["X_c3"], dt_frames, K)
        traces = diag.get("outer_traces", [])

        for tr in traces:
            oit = int(tr["iter"])
            if tr.get("skipped_insufficient", False):
                rows.append({
                    "seq": seq,
                    "outer_iter": oit,
                    "n_active": int(tr.get("n_dt", 0)),
                    "skipped_insufficient": 1,
                    "hessian_type": "IRLS_GN_PSD_NOT_EXACT_HESSIAN",
                    "param_units": "rad,rad,rad,m,m,m",
                })
                continue

            X_start = np.asarray(tr["X_before"], dtype=np.float64)
            R0 = X_start[:3, :3].copy()
            t0 = X_start[:3, 3].copy()
            dt_active, n_tot = collect_dt_active(X_start, dt_frames, K, dt_gate_px=DT_GATE_PX)
            ev = eval_dt_residuals_and_cost(xi0, R0, t0, dt_active, K)
            J, is_kink, is_oob = compute_analytic_dt_jacobian(xi0, R0, t0, dt_active, K)
            H, g = _compute_irls_H_g(J, ev["r_scaled"], ev["w_irls"])
            obs = compute_schur_observability(H, g)

            g_R = g[:3]
            g_t = g[3:]
            v_min_H = obs["vec_H"][:, 0]
            v_min_tgR = obs["vec_t_given_R"][:, 0]
            v_min_Rgt = obs["vec_R_given_t"][:, 0]

            dx_gn = obs["dx_gn"]
            prop_dx = np.asarray(tr["prop_dx"], dtype=np.float64)
            acc_dx = np.asarray(tr["acc_dx"], dtype=np.float64)

            row: dict[str, Any] = {
                "seq": seq,
                "outer_iter": oit,
                "n_active": n_tot,
                "skipped_insufficient": 0,
                "n_kink": int(np.sum(is_kink)),
                "n_oob": int(np.sum(is_oob)),
                "cost_before": float(tr["cost_before"]),
                "cost_after": float(tr["cost_after"]),
                "hessian_type": "IRLS_GN_PSD_NOT_EXACT_HESSIAN",
                "param_units": "rad,rad,rad,m,m,m",
                "eff_rank_tol": obs["eff_rank_tol"],
                "eff_rank_ent": obs["eff_rank_ent"],
                "cond_H": obs["cond_H"],
                "cond_tt": obs["cond_tt"],
                "cond_RR": obs["cond_RR"],
                "cond_t_given_R": obs["cond_t_given_R"],
                "cond_R_given_t": obs["cond_R_given_t"],
                "coupling_ratio": obs["coupling_ratio"],
                "schur_t_retention": obs["schur_t_retention"],
                "schur_R_retention": obs["schur_R_retention"],
                **{f"eig_H_{i}": float(obs["eig_H"][i]) for i in range(6)},
                **{f"eig_tt_{i}": float(obs["eig_tt"][i]) for i in range(3)},
                **{f"eig_RR_{i}": float(obs["eig_RR"][i]) for i in range(3)},
                **{f"eig_t_given_R_{i}": float(obs["eig_t_given_R"][i]) for i in range(3)},
                **{f"eig_R_given_t_{i}": float(obs["eig_R_given_t"][i]) for i in range(3)},
                **{f"weak_H_vec_{p}": float(v_min_H[j]) for j, p in enumerate(PARAM_NAMES)},
                **{f"weak_t_given_R_vec_{ax}": float(v_min_tgR[j]) for j, ax in enumerate(("x", "y", "z"))},
                **{f"weak_R_given_t_vec_{ax}": float(v_min_Rgt[j]) for j, ax in enumerate(("rx", "ry", "rz"))},
                "grad_norm_6": float(np.linalg.norm(g)),
                "grad_norm_R": float(np.linalg.norm(g_R)),
                "grad_norm_t": float(np.linalg.norm(g_t)),
                "grad_proj_weak_H": float(abs(np.dot(g, v_min_H))),
                "grad_proj_weak_t_given_R": float(abs(np.dot(g_t, v_min_tgR))),
                "grad_proj_weak_R_given_t": float(abs(np.dot(g_R, v_min_Rgt))),
                **{f"g_{p}": float(g[j]) for j, p in enumerate(PARAM_NAMES)},
                "gn_dt_cm": float(np.linalg.norm(dx_gn[3:6]) * 100.0),
                "gn_dr_deg": float(np.rad2deg(np.linalg.norm(dx_gn[:3]))),
                **{f"gn_dx_{p}": float(dx_gn[j]) for j, p in enumerate(PARAM_NAMES)},
                "trf_prop_dt_cm": float(np.linalg.norm(prop_dx[3:6]) * 100.0),
                "trf_prop_dr_deg": float(np.rad2deg(np.linalg.norm(prop_dx[:3]))),
                **{f"trf_prop_dx_{p}": float(prop_dx[j]) for j, p in enumerate(PARAM_NAMES)},
                "trf_acc_dt_cm": float(np.linalg.norm(acc_dx[3:6]) * 100.0),
                "trf_acc_dr_deg": float(np.rad2deg(np.linalg.norm(acc_dx[:3]))),
                "trf_accepted": int(bool(tr["accepted"])),
                "opt_status": int(tr["opt_status"]) if tr["opt_status"] is not None else -99,
                "nfev": int(tr["nfev"]),
                "cos_gn_vs_prop_6": _safe_cos(dx_gn, prop_dx),
                "cos_gn_vs_prop_t": _safe_cos(dx_gn[3:6], prop_dx[3:6]),
                "cos_gn_vs_prop_R": _safe_cos(dx_gn[:3], prop_dx[:3]),
                "cos_gn_vs_acc_6": _safe_cos(dx_gn, acc_dx),
                "cos_gn_vs_acc_t": _safe_cos(dx_gn[3:6], acc_dx[3:6]),
                "cos_gn_vs_acc_R": _safe_cos(dx_gn[:3], acc_dx[:3]),
            }
            rows.append(row)

    fieldnames = [
        "seq", "outer_iter", "n_active", "skipped_insufficient", "n_kink", "n_oob",
        "cost_before", "cost_after", "hessian_type", "param_units",
        "eff_rank_tol", "eff_rank_ent", "cond_H", "cond_tt", "cond_RR",
        "cond_t_given_R", "cond_R_given_t", "coupling_ratio",
        "schur_t_retention", "schur_R_retention",
        *(f"eig_H_{i}" for i in range(6)),
        *(f"eig_tt_{i}" for i in range(3)),
        *(f"eig_RR_{i}" for i in range(3)),
        *(f"eig_t_given_R_{i}" for i in range(3)),
        *(f"eig_R_given_t_{i}" for i in range(3)),
        *(f"weak_H_vec_{p}" for p in PARAM_NAMES),
        *(f"weak_t_given_R_vec_{ax}" for ax in ("x", "y", "z")),
        *(f"weak_R_given_t_vec_{ax}" for ax in ("rx", "ry", "rz")),
        "grad_norm_6", "grad_norm_R", "grad_norm_t",
        "grad_proj_weak_H", "grad_proj_weak_t_given_R", "grad_proj_weak_R_given_t",
        *(f"g_{p}" for p in PARAM_NAMES),
        "gn_dt_cm", "gn_dr_deg", *(f"gn_dx_{p}" for p in PARAM_NAMES),
        "trf_prop_dt_cm", "trf_prop_dr_deg", *(f"trf_prop_dx_{p}" for p in PARAM_NAMES),
        "trf_acc_dt_cm", "trf_acc_dr_deg", "trf_accepted", "opt_status", "nfev",
        "cos_gn_vs_prop_6", "cos_gn_vs_prop_t", "cos_gn_vs_prop_R",
        "cos_gn_vs_acc_6", "cos_gn_vs_acc_t", "cos_gn_vs_acc_R",
    ]
    write_csv_rows(out_path or (OUT_DIR / "observability_analysis.csv"), fieldnames, rows)
    return rows


# ---------------------------------------------------------------------------
# Diagnostic 3: gt_objective_analysis.csv
# ---------------------------------------------------------------------------
def run_gt_objective_analysis(
    seqs: list[str] | tuple[str, ...] = PRIORITY_SEQS,
    *,
    out_path: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    xi0 = np.zeros(6, dtype=np.float64)

    for seq in seqs:
        data = load_exp112_seq_data(seq)
        K = data["K"]
        dt_frames = data["dt_frames"]
        X_c3, X_dt, X_gt = data["X_c3"], data["X_dt"], data["X_gt"]

        act_c3, n_c3 = collect_dt_active(X_c3, dt_frames, K, dt_gate_px=DT_GATE_PX)
        act_dt, n_dt = collect_dt_active(X_dt, dt_frames, K, dt_gate_px=DT_GATE_PX)
        act_gt, n_gt = collect_dt_active(X_gt, dt_frames, K, dt_gate_px=DT_GATE_PX)

        dx_dt_minus_gt = _xi_from_poses(X_dt, X_gt)
        actual_t_cm = float(np.linalg.norm(dx_dt_minus_gt[3:6]) * 100.0)
        actual_r_deg = float(np.rad2deg(np.linalg.norm(dx_dt_minus_gt[:3])))

        support_specs = (
            ("fixed_c3", act_c3, act_c3, act_c3, n_c3, n_c3, n_c3),
            ("fixed_gt", act_gt, act_gt, act_gt, n_gt, n_gt, n_gt),
            ("dynamic", act_c3, act_dt, act_gt, n_c3, n_dt, n_gt),
        )
        for sup_mode, a_c3, a_dt, a_gt, nc, nd, ng in support_specs:
            ev_c3 = eval_dt_residuals_and_cost(xi0, X_c3[:3, :3], X_c3[:3, 3], a_c3, K)
            ev_dt = eval_dt_residuals_and_cost(xi0, X_dt[:3, :3], X_dt[:3, 3], a_dt, K)
            ev_gt = eval_dt_residuals_and_cost(xi0, X_gt[:3, :3], X_gt[:3, 3], a_gt, K)

            # Evaluate analytic gradient & IRLS GN bias at X_GT on this support's GT active set
            J_gt, _, _ = compute_analytic_dt_jacobian(xi0, X_gt[:3, :3], X_gt[:3, 3], a_gt, K)
            H_gt, g_gt = _compute_irls_H_g(J_gt, ev_gt["r_scaled"], ev_gt["w_irls"])
            dx_bias = -np.linalg.pinv(H_gt, rcond=1e-12) @ g_gt

            rows.append({
                "seq": seq,
                "support_mode": sup_mode,
                "support_warning": "NEVER compare raw E across different support_mode rows",
                "n_active_C3": nc,
                "n_active_DT": nd,
                "n_active_GT": ng,
                "E_C3": float(ev_c3["cost"]),
                "E_DT": float(ev_dt["cost"]),
                "E_GT": float(ev_gt["cost"]),
                "dE_DT_minus_C3": float(ev_dt["cost"] - ev_c3["cost"]),
                "dE_GT_minus_C3": float(ev_gt["cost"] - ev_c3["cost"]),
                "dE_DT_minus_GT": float(ev_dt["cost"] - ev_gt["cost"]),
                "med_dt_px_C3": float(np.median(ev_c3["r_raw"])),
                "med_dt_px_DT": float(np.median(ev_dt["r_raw"])),
                "med_dt_px_GT": float(np.median(ev_gt["r_raw"])),
                "oob_ratio_C3": float(np.mean(ev_c3["is_oob"])),
                "oob_ratio_DT": float(np.mean(ev_dt["is_oob"])),
                "oob_ratio_GT": float(np.mean(ev_gt["is_oob"])),
                **{f"g_GT_{p}": float(g_gt[j]) for j, p in enumerate(PARAM_NAMES)},
                "grad_GT_norm_6": float(np.linalg.norm(g_gt)),
                "grad_GT_norm_R": float(np.linalg.norm(g_gt[:3])),
                "grad_GT_norm_t": float(np.linalg.norm(g_gt[3:])),
                "gn_bias_t_cm": float(np.linalg.norm(dx_bias[3:6]) * 100.0),
                "gn_bias_r_deg": float(np.rad2deg(np.linalg.norm(dx_bias[:3]))),
                "gn_bias_rx_deg": float(np.rad2deg(dx_bias[0])),
                "gn_bias_ry_deg": float(np.rad2deg(dx_bias[1])),
                "gn_bias_rz_deg": float(np.rad2deg(dx_bias[2])),
                "gn_bias_tx_cm": float(dx_bias[3] * 100.0),
                "gn_bias_ty_cm": float(dx_bias[4] * 100.0),
                "gn_bias_tz_cm": float(dx_bias[5] * 100.0),
                "actual_dt_minus_gt_t_cm": actual_t_cm,
                "actual_dt_minus_gt_r_deg": actual_r_deg,
                "actual_dt_minus_gt_rx_deg": float(np.rad2deg(dx_dt_minus_gt[0])),
                "actual_dt_minus_gt_ry_deg": float(np.rad2deg(dx_dt_minus_gt[1])),
                "actual_dt_minus_gt_rz_deg": float(np.rad2deg(dx_dt_minus_gt[2])),
                "actual_dt_minus_gt_tx_cm": float(dx_dt_minus_gt[3] * 100.0),
                "actual_dt_minus_gt_ty_cm": float(dx_dt_minus_gt[4] * 100.0),
                "actual_dt_minus_gt_tz_cm": float(dx_dt_minus_gt[5] * 100.0),
                "cos_bias_vs_actual_t": _safe_cos(dx_bias[3:6], dx_dt_minus_gt[3:6]),
                "cos_bias_vs_actual_R": _safe_cos(dx_bias[:3], dx_dt_minus_gt[:3]),
                "cos_bias_vs_actual_6": _safe_cos(dx_bias, dx_dt_minus_gt),
            })

    fieldnames = [
        "seq", "support_mode", "support_warning",
        "n_active_C3", "n_active_DT", "n_active_GT",
        "E_C3", "E_DT", "E_GT", "dE_DT_minus_C3", "dE_GT_minus_C3", "dE_DT_minus_GT",
        "med_dt_px_C3", "med_dt_px_DT", "med_dt_px_GT",
        "oob_ratio_C3", "oob_ratio_DT", "oob_ratio_GT",
        *(f"g_GT_{p}" for p in PARAM_NAMES),
        "grad_GT_norm_6", "grad_GT_norm_R", "grad_GT_norm_t",
        "gn_bias_t_cm", "gn_bias_r_deg",
        "gn_bias_rx_deg", "gn_bias_ry_deg", "gn_bias_rz_deg",
        "gn_bias_tx_cm", "gn_bias_ty_cm", "gn_bias_tz_cm",
        "actual_dt_minus_gt_t_cm", "actual_dt_minus_gt_r_deg",
        "actual_dt_minus_gt_rx_deg", "actual_dt_minus_gt_ry_deg", "actual_dt_minus_gt_rz_deg",
        "actual_dt_minus_gt_tx_cm", "actual_dt_minus_gt_ty_cm", "actual_dt_minus_gt_tz_cm",
        "cos_bias_vs_actual_t", "cos_bias_vs_actual_R", "cos_bias_vs_actual_6",
    ]
    write_csv_rows(out_path or (OUT_DIR / "gt_objective_analysis.csv"), fieldnames, rows)
    return rows


# ---------------------------------------------------------------------------
# Diagnostic 4: objective_profile.csv
# ---------------------------------------------------------------------------
def _orthonormal_complement_basis(axis_dir: np.ndarray) -> np.ndarray:
    """Return (6, 5) matrix Q whose columns form an orthonormal basis orthogonal to unit vector axis_dir."""
    u = np.asarray(axis_dir, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    # For pure coordinate axis vectors, preserve exact coordinate free DoFs
    nz = np.flatnonzero(np.abs(u) > 1e-12)
    if len(nz) == 1:
        idx = int(nz[0])
        cols = [j for j in range(6) if j != idx]
        Q = np.zeros((6, 5), dtype=np.float64)
        for k, c in enumerate(cols):
            Q[c, k] = 1.0
        return Q
    # Otherwise, build rotation-identity + orthogonal translation basis if pure translation
    if np.linalg.norm(u[:3]) < 1e-12:
        t_dir = u[3:6]
        ref = np.array([1.0, 0.0, 0.0]) if abs(t_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v1 = ref - np.dot(ref, t_dir) * t_dir
        v1 /= np.linalg.norm(v1)
        v2 = np.cross(t_dir, v1)
        v2 /= np.linalg.norm(v2)
        Q = np.zeros((6, 5), dtype=np.float64)
        Q[:3, :3] = np.eye(3)
        Q[3:6, 3] = v1
        Q[3:6, 4] = v2
        return Q
    # General fallback via SVD
    _, _, Vt = np.linalg.svd(u[None, :], full_matrices=True)
    return Vt[1:, :].T


def solve_profile_5dof_axis(
    R0: np.ndarray,
    t0: np.ndarray,
    dt_active: list[dict[str, Any]],
    K: np.ndarray,
    axis_dir: np.ndarray,
    deltas_rad_or_m: np.ndarray,
    *,
    max_nfev: int = 30,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    dt_gate_px: float = DT_GATE_PX,
    oob_penalty: bool = OOB_PENALTY,
) -> list[dict[str, Any]]:
    """Compute 5-DoF re-optimized profile cost along unit direction axis_dir in R^6.

    Guarantees E_profile <= E_slice at every grid point by comparing against the 1D slice point.
    Warm-starts outward from delta=0 in both directions.
    """
    u = np.asarray(axis_dir, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    Q = _orthonormal_complement_basis(u)  # (6, 5)
    n_dt_tot = int(sum(len(a["pts"]) for a in dt_active))
    w_dt = np.full(n_dt_tot, 1.0 / max(n_dt_tot, 1), dtype=np.float64)

    def loss_fn(z: np.ndarray) -> np.ndarray:
        out = np.empty((3, len(z)), dtype=np.float64)
        out[0] = w_dt * np.log1p(z)
        out[1] = w_dt / (1.0 + z)
        out[2] = -w_dt / ((1.0 + z) ** 2)
        return out

    # Sensible parameter bounds in free 5-DoF coordinates (rad for rotation cols, m for translation cols)
    max_r = float(np.deg2rad(10.0))
    max_t = 1.0
    col_lim = np.array(
        [max_r if np.linalg.norm(Q[:3, k]) > 0.5 else max_t for k in range(5)],
        dtype=np.float64,
    )
    bounds = (-col_lim, col_lim)

    deltas = np.asarray(deltas_rad_or_m, dtype=np.float64)
    i0 = int(np.argmin(np.abs(deltas)))
    order_pos = list(range(i0, len(deltas)))
    order_neg = list(range(i0 - 1, -1, -1))
    results: dict[int, dict[str, Any]] = {}

    def _solve_one(d_val: float, alpha_warm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        xi_slice = d_val * u
        ev_slice = eval_dt_residuals_and_cost(
            xi_slice, R0, t0, dt_active, K,
            f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
        )
        cost_slice = float(ev_slice["cost"])

        def fun(alpha: np.ndarray) -> np.ndarray:
            xi = xi_slice + Q @ alpha
            return eval_dt_residuals_and_cost(
                xi, R0, t0, dt_active, K,
                f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
            )["r_scaled"]

        def jac(alpha: np.ndarray) -> np.ndarray:
            xi = xi_slice + Q @ alpha
            J6, _, _ = compute_analytic_dt_jacobian(
                xi, R0, t0, dt_active, K,
                f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
            )
            return J6 @ Q

        alpha0 = np.clip(alpha_warm, bounds[0] + 1e-12, bounds[1] - 1e-12)
        cost_warm = float(eval_dt_residuals_and_cost(
            xi_slice + Q @ alpha0, R0, t0, dt_active, K,
            f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
        )["cost"])
        if cost_slice <= cost_warm:
            alpha_init = np.zeros(5, dtype=np.float64)
        else:
            alpha_init = alpha0

        res = least_squares(
            fun, alpha_init, jac=jac, method="trf", bounds=bounds,
            loss=loss_fn, x_scale="jac", max_nfev=max_nfev, ftol=1e-7, xtol=1e-7,
        )
        xi_opt = xi_slice + Q @ res.x
        ev_opt = eval_dt_residuals_and_cost(
            xi_opt, R0, t0, dt_active, K,
            f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
        )
        cost_opt = float(ev_opt["cost"])
        used_slice = 0
        if (not math.isfinite(cost_opt)) or (cost_opt > cost_slice):
            alpha_best = np.zeros(5, dtype=np.float64)
            ev_best = ev_slice
            cost_best = cost_slice
            used_slice = 1
        else:
            alpha_best = res.x.copy()
            ev_best = ev_opt
            cost_best = cost_opt

        return alpha_best, {
            "cost": cost_best,
            "slice_cost_for_compare": cost_slice,
            "profile_le_slice": int(cost_best <= cost_slice + 1e-15),
            "used_slice_fallback": used_slice,
            "med_dt_px": float(np.median(ev_best["r_raw"])),
            "oob_ratio": float(np.mean(ev_best["is_oob"])),
            "opt_nfev": int(res.nfev),
            "opt_status": int(res.status),
        }

    alpha_cur = np.zeros(5, dtype=np.float64)
    alpha_at_i0 = np.zeros(5, dtype=np.float64)
    for k, idx in enumerate(order_pos):
        alpha_cur, info = _solve_one(float(deltas[idx]), alpha_cur)
        if k == 0:
            alpha_at_i0 = alpha_cur.copy()
        results[idx] = info

    alpha_cur = alpha_at_i0.copy()
    for idx in order_neg:
        alpha_cur, info = _solve_one(float(deltas[idx]), alpha_cur)
        results[idx] = info

    return [results[i] for i in range(len(deltas))]


def run_objective_profile(
    seqs: list[str] | tuple[str, ...] = PRIORITY_SEQS,
    *,
    out_path: Path | None = None,
    profile_5dof_max_nfev: int = 30,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    xi0 = np.zeros(6, dtype=np.float64)

    t_grid_41 = np.linspace(-0.20, 0.20, 41)
    r_grid_41_deg = np.linspace(-1.0, 1.0, 41)

    for seq in seqs:
        data = load_exp112_seq_data(seq)
        K = data["K"]
        dt_frames = data["dt_frames"]
        anchors = (
            ("X_C3", "fixed_c3", data["X_c3"]),
            ("X_DT", "fixed_dt", data["X_dt"]),
            ("X_GT", "fixed_gt", data["X_gt"]),
        )

        for anchor_name, sup_mode, X_anchor in anchors:
            R0 = X_anchor[:3, :3].copy()
            t0 = X_anchor[:3, 3].copy()
            dt_active, n_tot = collect_dt_active(X_anchor, dt_frames, K, dt_gate_px=DT_GATE_PX)
            if n_tot == 0:
                continue
            cost_at_0 = float(eval_dt_residuals_and_cost(xi0, R0, t0, dt_active, K)["cost"])

            # 1D fixed-other-parameter slices
            for ax_idx, ax_name in enumerate(PARAM_NAMES):
                is_rot = ax_idx < 3
                unit = "deg" if is_rot else "m"
                disp_vals = r_grid_41_deg if is_rot else t_grid_41
                raw_vals = np.deg2rad(disp_vals) if is_rot else disp_vals
                for d_disp, d_raw in zip(disp_vals, raw_vals):
                    xi = np.zeros(6, dtype=np.float64)
                    xi[ax_idx] = float(d_raw)
                    ev = eval_dt_residuals_and_cost(xi, R0, t0, dt_active, K)
                    c = float(ev["cost"])
                    rows.append({
                        "seq": seq,
                        "anchor": anchor_name,
                        "support_mode": sup_mode,
                        "perturbation_convention": "left:R=exp(xi[:3])@R0,t=t0+xi[3:6]",
                        "n_active": n_tot,
                        "profile_type": "slice_1d",
                        "axis": ax_name,
                        "unit": unit,
                        "delta_val": float(d_disp),
                        "delta_rad_or_m": float(d_raw),
                        "cost": c,
                        "cost_at_0": cost_at_0,
                        "delta_cost": c - cost_at_0,
                        "slice_cost_for_compare": c,
                        "profile_le_slice": 1,
                        "used_slice_fallback": 0,
                        "med_dt_px": float(np.median(ev["r_raw"])),
                        "oob_ratio": float(np.mean(ev["is_oob"])),
                        "opt_nfev": 0,
                        "opt_status": -1,
                    })

            # 5-DoF re-optimized profiles on key diagnostic axes around X_GT and X_DT
            if anchor_name in ("X_GT", "X_DT"):
                prof_specs: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
                if seq == "02":
                    d_disp = np.linspace(-0.15, 0.15, 21)
                    axis = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
                    prof_specs.append(("ty", "m", d_disp, d_disp, axis))
                elif seq == "04":
                    d_disp = np.linspace(-1.0, 1.0, 21)
                    d_raw = np.deg2rad(d_disp)
                    for idx_r, ax_r in ((0, "rx"), (1, "ry"), (2, "rz")):
                        axis = np.zeros(6, dtype=np.float64)
                        axis[idx_r] = 1.0
                        prof_specs.append((ax_r, "deg", d_disp, d_raw, axis))
                elif seq == "01":
                    ev0 = eval_dt_residuals_and_cost(xi0, R0, t0, dt_active, K)
                    J0, _, _ = compute_analytic_dt_jacobian(xi0, R0, t0, dt_active, K)
                    H0, g0 = _compute_irls_H_g(J0, ev0["r_scaled"], ev0["w_irls"])
                    obs0 = compute_schur_observability(H0, g0)
                    v_weak = obs0["vec_t_given_R"][:, 0]
                    axis = np.zeros(6, dtype=np.float64)
                    axis[3:6] = v_weak / float(np.linalg.norm(v_weak))
                    d_disp = np.linspace(-0.20, 0.20, 21)
                    prof_specs.append(("weak_t_eigvec", "m", d_disp, d_disp, axis))

                for ax_name, unit, d_disp_arr, d_raw_arr, axis_vec in prof_specs:
                    prof_res = solve_profile_5dof_axis(
                        R0, t0, dt_active, K, axis_vec, d_raw_arr, max_nfev=profile_5dof_max_nfev
                    )
                    c0_prof = prof_res[int(np.argmin(np.abs(d_raw_arr)))]["cost"]
                    for d_disp, d_raw, info in zip(d_disp_arr, d_raw_arr, prof_res):
                        rows.append({
                            "seq": seq,
                            "anchor": anchor_name,
                            "support_mode": sup_mode,
                            "perturbation_convention": "left:R=exp(xi[:3])@R0,t=t0+xi[3:6]",
                            "n_active": n_tot,
                            "profile_type": "profile_5dof",
                            "axis": ax_name,
                            "unit": unit,
                            "delta_val": float(d_disp),
                            "delta_rad_or_m": float(d_raw),
                            "cost": float(info["cost"]),
                            "cost_at_0": float(c0_prof),
                            "delta_cost": float(info["cost"] - c0_prof),
                            "slice_cost_for_compare": float(info["slice_cost_for_compare"]),
                            "profile_le_slice": int(info["profile_le_slice"]),
                            "used_slice_fallback": int(info["used_slice_fallback"]),
                            "med_dt_px": float(info["med_dt_px"]),
                            "oob_ratio": float(info["oob_ratio"]),
                            "opt_nfev": int(info["opt_nfev"]),
                            "opt_status": int(info["opt_status"]),
                        })

    fieldnames = [
        "seq", "anchor", "support_mode", "perturbation_convention", "n_active",
        "profile_type", "axis", "unit", "delta_val", "delta_rad_or_m",
        "cost", "cost_at_0", "delta_cost", "slice_cost_for_compare",
        "profile_le_slice", "used_slice_fallback", "med_dt_px", "oob_ratio",
        "opt_nfev", "opt_status",
    ]
    write_csv_rows(out_path or (OUT_DIR / "objective_profile.csv"), fieldnames, rows)
    return rows


# ---------------------------------------------------------------------------
# Diagnostic 5: seq04_numerical_sensitivity.csv
# ---------------------------------------------------------------------------
def _active_key_map(dt_active: list[dict[str, Any]]) -> dict[tuple[int, int], tuple[int, int]]:
    """Map (frame_list_idx, orig_pt_idx) -> (item_idx, local_idx)."""
    mp: dict[tuple[int, int], tuple[int, int]] = {}
    for ii, item in enumerate(dt_active):
        fi = int(item["frame_list_idx"])
        for li, pi in enumerate(item["orig_pt_idx"]):
            mp[(fi, int(pi))] = (ii, li)
    return mp


def _compare_active_sets_and_edges(
    X_a: np.ndarray,
    X_b: np.ndarray,
    act_a: list[dict[str, Any]],
    act_b: list[dict[str, Any]],
    dt_frames: list[dict[str, Any]],
    K: np.ndarray,
    label_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, int]:
    """Compare two active sets: symmetric diff count, gate-border vs OOB diff, nearest-edge/cell diff."""
    map_a = _active_key_map(act_a)
    map_b = _active_key_map(act_b)
    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    sym_diff = keys_a ^ keys_b
    common = keys_a & keys_b

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    Ra, ta = X_a[:3, :3], X_a[:3, 3]
    Rb, tb = X_b[:3, :3], X_b[:3, 3]

    def _in_bounds(X_r: np.ndarray, X_t: np.ndarray, pt: np.ndarray, W_im: int, H_im: int) -> tuple[bool, float, float]:
        pc = pt @ X_r.T + X_t
        if pc[2] < DT_Z_ACTIVE_MIN:
            return False, float("nan"), float("nan")
        u = float(fx * pc[0] / pc[2] + cx)
        v = float(fy * pc[1] / pc[2] + cy)
        ok = (u >= DT_BORDER_PX) and (u < W_im - DT_BORDER_PX) and (v >= DT_BORDER_PX) and (v < H_im - DT_BORDER_PX)
        return ok, u, v

    gate_border_diff = 0
    oob_diff = 0
    for fi, pi in sym_diff:
        df = dt_frames[fi]
        pt = df["pts"][pi]
        ok_a, _, _ = _in_bounds(Ra, ta, pt, int(df["W"]), int(df["H"]))
        ok_b, _, _ = _in_bounds(Rb, tb, pt, int(df["W"]), int(df["H"]))
        if ok_a and ok_b:
            gate_border_diff += 1
        else:
            oob_diff += 1

    cell_diff = 0
    nearest_edge_diff = 0
    has_labels = True
    for fi, pi in common:
        df = dt_frames[fi]
        pt = df["pts"][pi]
        W_im, H_im = int(df["W"]), int(df["H"])
        _, ua, va = _in_bounds(Ra, ta, pt, W_im, H_im)
        _, ub, vb = _in_bounds(Rb, tb, pt, W_im, H_im)
        if (int(ua), int(va)) != (int(ub), int(vb)):
            cell_diff += 1
        fid = int(df["frame_id"])
        if fid in label_cache:
            labels, _, _ = label_cache[fid]
            xa = int(np.clip(round(ua), 0, W_im - 1))
            ya = int(np.clip(round(va), 0, H_im - 1))
            xb = int(np.clip(round(ub), 0, W_im - 1))
            yb = int(np.clip(round(vb), 0, H_im - 1))
            if int(labels[ya, xa]) != int(labels[yb, xb]):
                nearest_edge_diff += 1
        else:
            has_labels = False

    return {
        "active_set_diff_count": len(sym_diff),
        "gate_border_diff": gate_border_diff,
        "oob_diff": oob_diff,
        "bilinear_cell_diff": cell_diff,
        "nearest_edge_diff": nearest_edge_diff if has_labels else -1,
    }


def _find_first_eval_divergence(
    traces_a: list[dict[str, Any]],
    traces_b: list[dict[str, Any]],
    *,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Identify the first outer iteration and eval_idx where trajectories A and B diverge."""
    first_iter = -1
    first_eval_idx = -1
    first_eval_idx_xi = -1
    eval0_cost_diff = float("nan")

    n_it = min(len(traces_a), len(traces_b))
    for oit in range(n_it):
        ea = traces_a[oit].get("eval_log", [])
        eb = traces_b[oit].get("eval_log", [])
        if oit == 0 and ea and eb:
            eval0_cost_diff = abs(float(ea[0]["cost"]) - float(eb[0]["cost"]))
        n_ev = min(len(ea), len(eb))
        for k in range(n_ev):
            d_xi = float(np.max(np.abs(np.asarray(ea[k]["xi"]) - np.asarray(eb[k]["xi"]))))
            d_c = abs(float(ea[k]["cost"]) - float(eb[k]["cost"]))
            if first_eval_idx_xi < 0 and d_xi > tol:
                first_eval_idx_xi = k
            if first_iter < 0 and (d_xi > tol or d_c > tol):
                first_iter = oit
                first_eval_idx = k
        if first_iter < 0 and len(ea) != len(eb):
            first_iter = oit
            first_eval_idx = n_ev
    if first_iter < 0 and len(traces_a) != len(traces_b):
        first_iter = n_it
        first_eval_idx = 0

    return {
        "first_diverged_iter": first_iter,
        "first_diverged_eval_idx": first_eval_idx,
        "first_diverged_eval_idx_xi": first_eval_idx_xi,
        "eval0_cost_abs_diff": eval0_cost_diff,
    }


def _jac_for_mode(
    X: np.ndarray,
    dt_active: list[dict[str, Any]],
    K: np.ndarray,
    jac_mode: str,
    diff_step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (J, g) at xi=0 for a given jac_mode and diff_step."""
    R0, t0 = X[:3, :3], X[:3, 3]
    xi0 = np.zeros(6, dtype=np.float64)
    ev = eval_dt_residuals_and_cost(xi0, R0, t0, dt_active, K)
    if jac_mode == "analytic":
        J, _, _ = compute_analytic_dt_jacobian(xi0, R0, t0, dt_active, K)
    else:
        J = _build_fd_jacobian(xi0, R0, t0, dt_active, K, scheme=jac_mode, h=diff_step)
    g = J.T @ (ev["w_irls"] * ev["r_scaled"])
    return J, g


def run_seq04_numerical_sensitivity(
    *,
    matchers: tuple[str, ...] = ("M3_FINITE_PATCH", "M0_LEGACY"),
    out_path: Path | None = None,
) -> list[dict[str, Any]]:
    data = load_exp112_seq_data("04")
    K = data["K"]
    dt_frames = data["dt_frames"]
    X_gt = data["X_gt"]
    label_cache = _build_unblurred_edge_label_cache(
        data["img_dir"], [int(df["frame_id"]) for df in dt_frames]
    )

    # Strictly single-factor solver replay definitions on exact same dt_frames
    variants: list[tuple[str, dict[str, Any]]] = [
        ("baseline_default", {"jac_mode": "2-point", "diff_step": DIFF_STEP, "fixed_gate_mode": False, "max_nfev": MAX_NFEV}),
        ("repeat_identical_init", {"jac_mode": "2-point", "diff_step": DIFF_STEP, "fixed_gate_mode": False, "max_nfev": MAX_NFEV}),
        ("fixed_active_set_from_A", {"jac_mode": "2-point", "diff_step": DIFF_STEP, "fixed_gate_mode": False, "max_nfev": MAX_NFEV}),
        ("fixed_gate_mode", {"jac_mode": "2-point", "diff_step": DIFF_STEP, "fixed_gate_mode": True, "max_nfev": MAX_NFEV}),
        ("central_fd_3pt", {"jac_mode": "3-point", "diff_step": DIFF_STEP, "fixed_gate_mode": False, "max_nfev": MAX_NFEV}),
        ("central_fd_3pt_1e-6", {"jac_mode": "3-point", "diff_step": 1e-6, "fixed_gate_mode": False, "max_nfev": MAX_NFEV}),
        ("analytic_jacobian", {"jac_mode": "analytic", "diff_step": DIFF_STEP, "fixed_gate_mode": False, "max_nfev": MAX_NFEV}),
        ("max_nfev_100", {"jac_mode": "2-point", "diff_step": DIFF_STEP, "fixed_gate_mode": False, "max_nfev": 100}),
    ]

    rows: list[dict[str, Any]] = []
    for matcher in matchers:
        pair = reconstruct_seq04_ulp_pair("E2_PGO_WIN", matcher)
        X_a_init = np.asarray(pair["X_c3_A"], dtype=np.float64)
        X_b_init_orig = np.asarray(pair["X_c3_B"], dtype=np.float64)
        act_a_it0, _ = collect_dt_active(X_a_init, dt_frames, K, dt_gate_px=DT_GATE_PX)

        for v_name, kw in variants:
            X_b_init = X_a_init.copy() if v_name == "repeat_identical_init" else X_b_init_orig
            fixed_act = act_a_it0 if v_name == "fixed_active_set_from_A" else None
            init_diff = pose_diff_metrics(X_b_init, X_a_init)

            Y_a, dg_a = solve_dt_refine_v2_audited(
                X_a_init, dt_frames, K, fixed_active_set=fixed_act, record_evals=True, **kw
            )
            Y_b, dg_b = solve_dt_refine_v2_audited(
                X_b_init, dt_frames, K, fixed_active_set=fixed_act, record_evals=True, **kw
            )

            tr_a = dg_a.get("outer_traces", [])
            tr_b = dg_b.get("outer_traces", [])

            # Inspect active sets at it0 and it1
            if fixed_act is not None:
                a0, b0 = fixed_act, fixed_act
                a1, b1 = fixed_act, fixed_act
            else:
                a0, _ = collect_dt_active(X_a_init, dt_frames, K, dt_gate_px=DT_GATE_PX)
                b0, _ = collect_dt_active(X_b_init, dt_frames, K, dt_gate_px=DT_GATE_PX)
                if len(tr_a) > 1 and len(tr_b) > 1:
                    if kw["fixed_gate_mode"]:
                        a1, b1 = a0, b0
                    else:
                        Xa1 = np.asarray(tr_a[1]["X_before"], dtype=np.float64)
                        Xb1 = np.asarray(tr_b[1]["X_before"], dtype=np.float64)
                        a1, _ = collect_dt_active(Xa1, dt_frames, K, dt_gate_px=DT_GATE_PX)
                        b1, _ = collect_dt_active(Xb1, dt_frames, K, dt_gate_px=DT_GATE_PX)
                else:
                    a1, b1 = [], []

            cmp0 = _compare_active_sets_and_edges(X_a_init, X_b_init, a0, b0, dt_frames, K, label_cache)
            if a1 and b1:
                Xa1_c = np.asarray(tr_a[1]["X_before"], dtype=np.float64)
                Xb1_c = np.asarray(tr_b[1]["X_before"], dtype=np.float64)
                cmp1 = _compare_active_sets_and_edges(Xa1_c, Xb1_c, a1, b1, dt_frames, K, label_cache)
                act_diff_it1 = cmp1["active_set_diff_count"]
            else:
                act_diff_it1 = -1

            # Jacobian / gradient difference at it0 start (only exact shape match if active set matches)
            if cmp0["active_set_diff_count"] == 0 and a0:
                Ja, ga = _jac_for_mode(X_a_init, a0, K, kw["jac_mode"], kw["diff_step"])
                Jb, gb = _jac_for_mode(X_b_init, b0, K, kw["jac_mode"], kw["diff_step"])
                jac_max_diff = float(np.max(np.abs(Ja - Jb)))
                grad_diff_norm = float(np.linalg.norm(ga - gb))
            else:
                # Compare on common active subset
                map_a = _active_key_map(a0)
                map_b = _active_key_map(b0)
                common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
                if common_keys:
                    idx_a_per_item: dict[int, list[int]] = {}
                    idx_b_per_item: dict[int, list[int]] = {}
                    for k in common_keys:
                        ia, la = map_a[k]
                        ib, lb = map_b[k]
                        idx_a_per_item.setdefault(ia, []).append(la)
                        idx_b_per_item.setdefault(ib, []).append(lb)
                    a0_c = [{**a0[ii], "pts": a0[ii]["pts"][idx_a_per_item[ii]]} for ii in sorted(idx_a_per_item)]
                    b0_c = [{**b0[ii], "pts": b0[ii]["pts"][idx_b_per_item[ii]]} for ii in sorted(idx_b_per_item)]
                    Ja, ga = _jac_for_mode(X_a_init, a0_c, K, kw["jac_mode"], kw["diff_step"])
                    Jb, gb = _jac_for_mode(X_b_init, b0_c, K, kw["jac_mode"], kw["diff_step"])
                    jac_max_diff = float(np.max(np.abs(Ja - Jb)))
                    grad_diff_norm = float(np.linalg.norm(ga - gb))
                else:
                    jac_max_diff = float("nan")
                    grad_diff_norm = float("nan")

            div = _find_first_eval_divergence(tr_a, tr_b, tol=1e-12)
            ev_a = eval_pose_vs_gt(Y_a, X_gt)
            ev_b = eval_pose_vs_gt(Y_b, X_gt)
            fin_diff = pose_diff_metrics(Y_b, Y_a)

            rows.append({
                "seq": "04",
                "cond": "E2_PGO_WIN",
                "matcher": matcher,
                "variant": v_name,
                "jac_mode": kw["jac_mode"],
                "diff_step": kw["diff_step"],
                "fixed_gate_mode": int(bool(kw["fixed_gate_mode"])),
                "fixed_active_set_from_A": int(fixed_act is not None),
                "max_nfev": int(kw["max_nfev"]),
                "dt_norm_m": init_diff["dt_norm_m"],
                "dR_rad": init_diff["dR_rad"],
                "dR_deg": init_diff["dR_deg"],
                "max_abs_diff": init_diff["max_abs_diff"],
                "max_abs_R_diff": init_diff["max_abs_R_diff"],
                "max_abs_t_diff": init_diff["max_abs_t_diff"],
                "active_set_diff_count_it0": cmp0["active_set_diff_count"],
                "active_set_diff_count_it1": act_diff_it1,
                "gate_border_diff": cmp0["gate_border_diff"],
                "oob_diff": cmp0["oob_diff"],
                "bilinear_cell_diff": cmp0["bilinear_cell_diff"],
                "nearest_edge_diff": cmp0["nearest_edge_diff"],
                "jac_max_diff": jac_max_diff,
                "grad_diff_norm": grad_diff_norm,
                "first_diverged_iter": div["first_diverged_iter"],
                "first_diverged_eval_idx": div["first_diverged_eval_idx"],
                "first_diverged_eval_idx_xi": div["first_diverged_eval_idx_xi"],
                "eval0_cost_abs_diff": div["eval0_cost_abs_diff"],
                "nfev_A": int(sum(int(t.get("nfev", 0)) for t in tr_a)),
                "nfev_B": int(sum(int(t.get("nfev", 0)) for t in tr_b)),
                "cost_before_A": float(tr_a[0]["cost_before"]) if tr_a else float("nan"),
                "cost_before_B": float(tr_b[0]["cost_before"]) if tr_b else float("nan"),
                "cost_after_A": float(tr_a[-1]["cost_after"]) if tr_a else float("nan"),
                "cost_after_B": float(tr_b[-1]["cost_after"]) if tr_b else float("nan"),
                "final_dt_t_cm_A": float(ev_a["t_cm"]),
                "final_dt_t_cm_B": float(ev_b["t_cm"]),
                "final_dt_r_deg_A": float(ev_a["r_deg"]),
                "final_dt_r_deg_B": float(ev_b["r_deg"]),
                "final_pose_diff_t_cm": fin_diff["dt_norm_cm"],
                "final_pose_diff_r_deg": fin_diff["dR_deg"],
                "final_pose_max_abs_diff": fin_diff["max_abs_diff"],
                "status_A": int(dg_a["opt_status"]) if dg_a["opt_status"] is not None else -99,
                "status_B": int(dg_b["opt_status"]) if dg_b["opt_status"] is not None else -99,
                "opt_ok_A": int(bool(dg_a["opt_success"])),
                "opt_ok_B": int(bool(dg_b["opt_success"])),
            })

    fieldnames = [
        "seq", "cond", "matcher", "variant", "jac_mode", "diff_step",
        "fixed_gate_mode", "fixed_active_set_from_A", "max_nfev",
        "dt_norm_m", "dR_rad", "dR_deg", "max_abs_diff", "max_abs_R_diff", "max_abs_t_diff",
        "active_set_diff_count_it0", "active_set_diff_count_it1",
        "gate_border_diff", "oob_diff", "bilinear_cell_diff", "nearest_edge_diff",
        "jac_max_diff", "grad_diff_norm",
        "first_diverged_iter", "first_diverged_eval_idx", "first_diverged_eval_idx_xi",
        "eval0_cost_abs_diff",
        "nfev_A", "nfev_B",
        "cost_before_A", "cost_before_B", "cost_after_A", "cost_after_B",
        "final_dt_t_cm_A", "final_dt_t_cm_B", "final_dt_r_deg_A", "final_dt_r_deg_B",
        "final_pose_diff_t_cm", "final_pose_diff_r_deg", "final_pose_max_abs_diff",
        "status_A", "status_B", "opt_ok_A", "opt_ok_B",
    ]
    write_csv_rows(out_path or (OUT_DIR / "seq04_numerical_sensitivity.csv"), fieldnames, rows)
    return rows


# ---------------------------------------------------------------------------
# Combined CLI
# ---------------------------------------------------------------------------
def _parse_seqs(raw: str | None, default: tuple[str, ...]) -> list[str]:
    if raw is None or raw.strip() == "":
        return list(default)
    s = raw.strip()
    if s.lower() == "all":
        return list(ALL_SEQS)
    if s.lower() == "priority":
        return list(PRIORITY_SEQS)
    return [tok.strip().zfill(2) for tok in s.split(",") if tok.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SPADE-EXP-112 Agent C: DT Objective & Numerical Diagnostics")
    ap.add_argument("--part", choices=("obj", "sens", "all"), default="all", help="Which diagnostic suite to run.")
    ap.add_argument("--seqs", default="priority", help="Comma-separated seq IDs, 'priority', or 'all'.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for CSV files.")
    ap.add_argument("--no-edge-normal", action="store_true", help="Skip unblurred edge_normal_approx Jacobian.")
    args = ap.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = _parse_seqs(args.seqs, PRIORITY_SEQS)
    prof_seqs = seqs if args.seqs != "all" else [s for s in PRIORITY_SEQS if s in seqs]

    if args.part in ("obj", "all"):
        print(f"[EXP-112 C] jacobian_validation on seqs={seqs} ...")
        jv = run_jacobian_validation(
            seqs, out_path=out_dir / "jacobian_validation.csv",
            include_edge_normal_approx=not args.no_edge_normal,
        )
        print(f"  wrote {len(jv)} rows")

        print(f"[EXP-112 C] observability_analysis on seqs={seqs} ...")
        ob = run_observability_analysis(seqs, out_path=out_dir / "observability_analysis.csv")
        print(f"  wrote {len(ob)} rows")

        print(f"[EXP-112 C] gt_objective_analysis on seqs={seqs} ...")
        gt = run_gt_objective_analysis(seqs, out_path=out_dir / "gt_objective_analysis.csv")
        print(f"  wrote {len(gt)} rows")

        print(f"[EXP-112 C] objective_profile on seqs={prof_seqs} ...")
        op = run_objective_profile(prof_seqs, out_path=out_dir / "objective_profile.csv")
        print(f"  wrote {len(op)} rows")

    if args.part in ("sens", "all"):
        print("[EXP-112 C] seq04_numerical_sensitivity (M3_FINITE_PATCH + M0_LEGACY) ...")
        sn = run_seq04_numerical_sensitivity(out_path=out_dir / "seq04_numerical_sensitivity.csv")
        print(f"  wrote {len(sn)} rows")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
