#!/usr/bin/env python3
"""EXP-4: DT Convergence Basin & Root-Cause Diagnostics (Seq 01, 04, 07).

Covers:
  - Group A: GT-free initializations (`X_HE -> DT`, `X_C3 -> policy DT`, `X_C3 -> R-fixed`, `X_C3 -> 6-DoF`)
  - Seq 01 zero-update deep root-cause diagnosis (+ bonus check on Seq 02 & 08 max_nfev=45 cliff!)
  - Group B: Oracle perturbation sweep around `X_GT` across D0_LEGACY, D3_SURFACE_UNUSED, D4_MIXED, D9_ALL
  - 1D Cost Profiles (fixed correspondences AND re-associated correspondences) around X_GT, X_C3, and alpha in [-0.2, 1.2]
  - Exact weakest eigenvector of H_tt at X_GT and X_C3
  - Evidence-based Case A/B/C/D classification for Seq 01, 04 (and 07 reference)
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from diagnose_vp_line_feasibility import load_kitti_K2
from dt_ablation_common import (
    STUDY_DIR,
    bilinear_sample_dt_scaled,
    compute_frame_sets,
    eval_dt_active_and_residuals,
    eval_pose_metrics,
    extract_dt_frames_by_ids,
    get_git_commit,
    get_peak_rss_mb,
    get_seq_dirs,
    legacy_dt_frame_ids,
    load_experiment_config,
    load_seq_he_inputs,
    project_so3,
    solve_dt_refine_v2_diag,
    solve_dt_rfixed_diag,
)
from eval_dt_sampling_ablation import uniform_from_pool

OUT_DIR = STUDY_DIR / "dt_convergence"
PER_SEQ_RAW_DIR = OUT_DIR / "per_seq_raw"
FRAME_CACHE_PATH = STUDY_DIR / "dt_sampling" / "frame_sets_cache.json"


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def apply_perturbation(X0: np.ndarray, xi_r: np.ndarray, xi_t: np.ndarray) -> np.ndarray:
    """Convention from experiment_config.json: R = exp([xi_R]_x) @ R0, t = t0 + xi_t."""
    X = np.eye(4, dtype=np.float64)
    X[:3, :3] = Rotation.from_rotvec(xi_r).as_matrix() @ X0[:3, :3]
    X[:3, 3] = X0[:3, 3] + xi_t
    return X


def compute_diff_step_pixel_shifts(
    X: np.ndarray, dt_frames: list[dict], K: np.ndarray, dt_gate_px: float, diff_step: float = 1e-4
) -> dict:
    """Measure pixel displacement induced by diff_step=1e-4 rad / 1e-4 m along each DoF."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dt_active, n_dt_tot, _, _ = eval_dt_active_and_residuals(X, dt_frames, K, dt_gate_px=dt_gate_px)
    if n_dt_tot == 0:
        return {"n_dt": 0}
    R0, t0 = X[:3, :3], X[:3, 3]
    pts_all = np.concatenate([a[1] for a in dt_active], axis=0)
    pc0 = pts_all @ R0.T + t0
    u0 = fx * pc0[:, 0] / np.maximum(pc0[:, 2], 1.0) + cx
    v0 = fy * pc0[:, 1] / np.maximum(pc0[:, 2], 1.0) + cy
    names = ["rx", "ry", "rz", "tx", "ty", "tz"]
    shifts = {}
    for i, name in enumerate(names):
        xi = np.zeros(6)
        xi[i] = diff_step
        Xp = apply_perturbation(X, xi[:3], xi[3:6])
        pcp = pts_all @ Xp[:3, :3].T + Xp[:3, 3]
        up = fx * pcp[:, 0] / np.maximum(pcp[:, 2], 1.0) + cx
        vp = fy * pcp[:, 1] / np.maximum(pcp[:, 2], 1.0) + cy
        dp = np.hypot(up - u0, vp - v0)
        shifts[name] = {
            "mean_px": round(float(np.mean(dp)), 6),
            "median_px": round(float(np.median(dp)), 6),
            "p90_px": round(float(np.percentile(dp, 90)), 6),
            "max_px": round(float(np.max(dp)), 6),
            "frac_gt_1px": round(float(np.mean(dp > 1.0)), 6),
        }
    return {"n_dt": n_dt_tot, "diff_step": diff_step, "shifts": shifts}


def eval_dt_cost_and_hessian(
    X: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    f_scale_px: float = 3.0,
    dt_gate_px: float = 15.0,
    oob_penalty: bool = True,
    fixed_active: list[tuple] | None = None,
    diff_step: float = 1e-4,
) -> dict:
    """Evaluate normalized Cauchy DT cost, gradient, and translation Hessian H_tt at pose X."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if fixed_active is None:
        dt_active, n_dt_tot, n_in_b, _ = eval_dt_active_and_residuals(X, dt_frames, K, dt_gate_px=dt_gate_px)
    else:
        dt_active = fixed_active
        n_dt_tot = sum(len(a[1]) for a in dt_active)
        n_in_b = n_dt_tot
    if n_dt_tot == 0:
        return {"cost": None, "n_dt": 0, "n_in_bounds": n_in_b, "oob_ratio": 1.0}

    def eval_res(Xp: np.ndarray) -> tuple[np.ndarray, int]:
        R, t = Xp[:3, :3], Xp[:3, 3]
        parts = []
        n_oob = 0
        for _fid, pts_b, dt_map, sc, W_im, H_im in dt_active:
            pc = pts_b @ R.T + t
            if oob_penalty:
                z_raw = pc[:, 2]
                zc = np.maximum(z_raw, 1.0)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                d_in = bilinear_sample_dt_scaled(dt_map, u, v, sc)
                dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                n_oob += int(np.sum(is_oob))
                val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
            else:
                zc = np.maximum(pc[:, 2], 0.5)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
                val = bilinear_sample_dt_scaled(dt_map, u, v, sc)
            parts.append(val / f_scale_px)
        return np.concatenate(parts), n_oob

    r0, n_oob = eval_res(X)
    z0 = r0 ** 2
    cost = 0.5 * float(np.mean(np.log1p(z0)))
    # Also compute mean DT px for interpretability
    med_dt_px = float(np.median(r0 * f_scale_px))

    # Central finite difference Jacobian for translation (3 cols)
    J_t = np.empty((n_dt_tot, 3), dtype=np.float64)
    for j in range(3):
        dt = np.zeros(3)
        dt[j] = diff_step
        rp, _ = eval_res(apply_perturbation(X, np.zeros(3), dt))
        rm, _ = eval_res(apply_perturbation(X, np.zeros(3), -dt))
        J_t[:, j] = (rp - rm) / (2.0 * diff_step)
    w_c = (1.0 / n_dt_tot) / (1.0 + z0)
    g_t = J_t.T @ (w_c * r0)
    H_tt = J_t.T @ (w_c[:, None] * J_t)
    eigvals, eigvecs = np.linalg.eigh(H_tt)
    return {
        "cost": cost,
        "med_dt_px": round(med_dt_px, 4),
        "n_dt": int(n_dt_tot),
        "n_in_bounds": int(n_in_b),
        "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 5),
        "grad_t_norm": float(np.linalg.norm(g_t)),
        "grad_t": [float(v) for v in g_t],
        "eigvals_Htt": [float(v) for v in eigvals],
        "eigvecs_Htt_cols": [[float(v) for v in row] for row in eigvecs],
        "weakest_eigvec_Htt": [float(v) for v in eigvecs[:, 0]],
        "cond_Htt": float(eigvals[-1] / max(eigvals[0], 1e-18)),
    }


def eval_cost_only(
    X: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    f_scale_px: float,
    dt_gate_px: float,
    fixed_active: list[tuple] | None = None,
) -> tuple[float | None, int, float]:
    """Fast cost-only evaluator for 1D sweeps (returns mean Cauchy cost, n_dt, oob_ratio)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if fixed_active is None:
        dt_active, n_dt_tot, _, _ = eval_dt_active_and_residuals(X, dt_frames, K, dt_gate_px=dt_gate_px)
    else:
        dt_active = fixed_active
        n_dt_tot = sum(len(a[1]) for a in dt_active)
    if n_dt_tot == 0:
        return None, 0, 1.0
    R, t = X[:3, :3], X[:3, 3]
    sum_loss = 0.0
    n_oob = 0
    for _fid, pts_b, dt_map, sc, W_im, H_im in dt_active:
        pc = pts_b @ R.T + t
        z_raw = pc[:, 2]
        zc = np.maximum(z_raw, 1.0)
        u = fx * pc[:, 0] / zc + cx
        v = fy * pc[:, 1] / zc + cy
        d_in = bilinear_sample_dt_scaled(dt_map, u, v, sc)
        dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
        dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
        dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
        is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
        n_oob += int(np.sum(is_oob))
        val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in) / f_scale_px
        sum_loss += float(np.sum(np.log1p(val ** 2)))
    return 0.5 * sum_loss / n_dt_tot, int(n_dt_tot), float(n_oob / max(n_dt_tot, 1))


def diagnose_max_nfev_hypothesis(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    X_gt: np.ndarray,
    *,
    rfixed: bool,
    f_scale_px: float,
    dt_gate_px: float,
    max_nfev_list: tuple[int, ...] = (45, 100, 250, 500),
) -> dict:
    """Diagnostic-only check: what happens if max_nfev is increased or status=0 iterate is kept?"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dt_active, n_dt_tot, _, _ = eval_dt_active_and_residuals(X_init, dt_frames, K, dt_gate_px=dt_gate_px)
    if n_dt_tot < 50:
        return {"n_dt_tot": n_dt_tot, "skipped": True}
    R0, t0 = X_init[:3, :3].copy(), X_init[:3, 3].copy()

    def build_fun_and_loss():
        if rfixed:
            pr_active = [(fid, pts_b @ R0.T, dt_map, sc, W_im, H_im) for fid, pts_b, dt_map, sc, W_im, H_im in dt_active]
            def fun_t(dt: np.ndarray) -> np.ndarray:
                t = t0 + dt
                parts = []
                for _fid, pr, dt_map, sc, W_im, H_im in pr_active:
                    pc = pr + t
                    z_raw = pc[:, 2]; zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx; v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt_scaled(dt_map, u, v, sc)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    parts.append(np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in))
                return np.concatenate(parts)
            return fun_t, np.zeros(3), "cauchy", f_scale_px
        else:
            w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
            def loss_fn(z: np.ndarray) -> np.ndarray:
                out = np.empty((3, len(z)), dtype=np.float64)
                out[0] = w_dt * np.log1p(z)
                out[1] = w_dt / (1.0 + z)
                out[2] = -w_dt / ((1.0 + z) ** 2)
                return out
            def fun6(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                parts = []
                for _fid, pts_b, dt_map, sc, W_im, H_im in dt_active:
                    pc = pts_b @ R.T + t
                    z_raw = pc[:, 2]; zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx; v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt_scaled(dt_map, u, v, sc)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    parts.append(np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in) / f_scale_px)
                return np.concatenate(parts)
            return fun6, np.zeros(6), loss_fn, 1.0

    fun, x0, loss, fsc = build_fun_and_loss()
    r0_vec = fun(x0)
    if rfixed:
        cost0 = 0.5 * float(np.sum((f_scale_px ** 2) * np.log1p((r0_vec / f_scale_px) ** 2)))
    else:
        cost0 = 0.5 * float(np.sum(loss(r0_vec ** 2)[0]))

    results = {}
    for mn in max_nfev_list:
        res = least_squares(
            fun, x0, method="trf", loss=loss, f_scale=fsc,
            x_scale="jac", diff_step=1e-4, max_nfev=mn, ftol=1e-7, xtol=1e-7,
        )
        if rfixed:
            X_cand = apply_perturbation(X_init, np.zeros(3), res.x)
        else:
            X_cand = apply_perturbation(X_init, res.x[:3], res.x[3:6])
        mc = eval_pose_metrics(X_cand, X_gt, X_init)
        results[f"max_nfev_{mn}"] = {
            "status": int(res.status),
            "success": bool(res.success),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "optimality": float(res.optimality),
            "cost_init": cost0,
            "cost_final": float(res.cost),
            "cost_ratio": float(res.cost / max(cost0, 1e-18)),
            "res_x": [float(v) for v in res.x],
            "cand_t_cm": round(mc["t_cm"], 3),
            "cand_r_deg": round(mc["r_deg"], 4),
            "cand_xyz_cm": [round(v, 3) for v in mc["xyz_cm"]],
            "delta_t_cm": round(mc["delta_t_from_c3_cm"], 3),
        }

    # Also test smooth central diff_step=1e-3 (2-point vs 3-point) with max_nfev=45 & 200
    for ds in (1e-3, 1e-2):
        res = least_squares(
            fun, x0, method="trf", loss=loss, f_scale=fsc,
            x_scale="jac", diff_step=ds, jac="3-point", max_nfev=150, ftol=1e-7, xtol=1e-7,
        )
        X_cand = apply_perturbation(X_init, np.zeros(3), res.x) if rfixed else apply_perturbation(X_init, res.x[:3], res.x[3:6])
        mc = eval_pose_metrics(X_cand, X_gt, X_init)
        results[f"jac3pt_ds_{ds}"] = {
            "status": int(res.status),
            "success": bool(res.success),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "cost_init": cost0,
            "cost_final": float(res.cost),
            "cand_t_cm": round(mc["t_cm"], 3),
            "cand_r_deg": round(mc["r_deg"], 4),
            "cand_xyz_cm": [round(v, 3) for v in mc["xyz_cm"]],
            "delta_t_cm": round(mc["delta_t_from_c3_cm"], 3),
        }
    return {"n_dt_tot": int(n_dt_tot), "rfixed": rfixed, "trials": results}


def run_exp4_for_seq(seq: str, cfg: dict, do_profiles: bool = True, skip_d9: bool = False):
    print(f"\n==================== EXP-4 SEQ {seq} ====================", flush=True)
    d, _ = load_seq_he_inputs(seq)
    fb = cfg["frozen_baseline"][seq]
    X_he = project_so3(np.array(fb["HE_Multi"]["T_camera_lidar"], dtype=np.float64))
    X_c3 = project_so3(np.array(fb["C3_Multi"]["T_camera_lidar"], dtype=np.float64))
    X_gt = d.xgt.copy()
    deg_m = bool(fb["deg_multi"])
    K = load_kitti_K2(seq)
    lidar_dir, img_dir = get_seq_dirs(seq)

    fsets = compute_frame_sets(seq, cache_path=FRAME_CACHE_PATH)
    f_raw = [int(x) for x in fsets["F_raw"]]
    f_surf = [int(x) for x in fsets["F_surface"]]
    f_unused = [int(x) for x in fsets["F_unused"]]

    fids_map = {
        "D0_LEGACY": legacy_dt_frame_ids(len(d.ids), 24),
        "D3_SURFACE_UNUSED": uniform_from_pool(f_unused, 24),
        "D4_MIXED": sorted(set(uniform_from_pool(f_surf, 12)) | set(uniform_from_pool(f_unused, 12))),
    }
    frames_map: dict[str, list[dict]] = {}
    for cname, fids in fids_map.items():
        frames_map[cname], _ = extract_dt_frames_by_ids(fids, lidar_dir, img_dir, use_u16=False)

    # Group A: GT-free initializations on D0_LEGACY (and check D4_MIXED too)
    group_a_seq = {}
    dt_d0 = frames_map["D0_LEGACY"]
    for label, X0, mode in [
        ("HE_to_policy_DT", X_he, "rfixed" if deg_m else "6dof"),
        ("HE_to_6DoF_DT", X_he, "6dof"),
        ("C3_to_policy_DT", X_c3, "rfixed" if deg_m else "6dof"),
        ("C3_to_Rfixed_DT", X_c3, "rfixed"),
        ("C3_to_6DoF_DT", X_c3, "6dof"),
    ]:
        if mode == "rfixed":
            Xo, dg = solve_dt_rfixed_diag(X0, dt_d0, K, oob_penalty=True, return_full_diag=True)
        else:
            Xo, dg = solve_dt_refine_v2_diag(X0, dt_d0, K, rot_prior_deg=None, oob_penalty=True, return_full_diag=True)
        m_gt = eval_pose_metrics(Xo, X_gt, X0)
        m_init = eval_pose_metrics(X0, X_gt)
        group_a_seq[label] = {
            "mode": mode,
            "init_t_cm": round(m_init["t_cm"], 3),
            "init_r_deg": round(m_init["r_deg"], 4),
            "init_xyz_cm": [round(v, 3) for v in m_init["xyz_cm"]],
            "final_t_cm": round(m_gt["t_cm"], 3),
            "final_r_deg": round(m_gt["r_deg"], 4),
            "final_xyz_cm": [round(v, 3) for v in m_gt["xyz_cm"]],
            "update_t_cm": round(m_gt["delta_t_from_c3_cm"], 4),
            "update_r_deg": round(m_gt["delta_r_from_c3_deg"], 5),
            "n_dt": dg["n_dt"],
            "n_dt_iter0": dg["n_dt_iter0"],
            "n_contributing": len(dg["contributing_frame_ids"]),
            "med_dt_px": dg["med_dt_px"],
            "oob_ratio": dg["oob_ratio"],
            "opt_success": dg["opt_success"],
            "opt_status": dg["opt_status"],
            "opt_message": dg["opt_message"],
            "nfev": dg["nfev"],
            "cost_init_iter0": dg.get("cost_init_iter0"),
            "cost_final": dg.get("cost_final"),
            "grad_norm": dg.get("grad_norm"),
            "eigvals_Htt": dg.get("eigvals_Htt"),
            "outer_logs": dg.get("outer_logs", []),
        }
        print(
            f"  [GroupA] {label:18s}: {m_init['t_cm']:6.2f} -> {m_gt['t_cm']:6.2f}cm "
            f"(r={m_gt['r_deg']:.3f}d, upd={m_gt['delta_t_from_c3_cm']:.3f}cm) "
            f"ok={dg['opt_success']} st={dg['opt_status']} nfev={dg['nfev']}",
            flush=True,
        )

    # Extra deep diagnostic for Seq 01 (and light check on 04, 07)
    deep_diag = {
        "seq": seq,
        "deg_multi": deg_m,
        "diff_step_shifts_at_C3_rfixed_gate30": compute_diff_step_pixel_shifts(X_c3, dt_d0, K, dt_gate_px=30.0, diff_step=1e-4),
        "diff_step_shifts_at_C3_6dof_gate15": compute_diff_step_pixel_shifts(X_c3, dt_d0, K, dt_gate_px=15.0, diff_step=1e-4),
        "hessian_at_GT_d0": eval_dt_cost_and_hessian(X_gt, dt_d0, K, f_scale_px=4.0 if deg_m else 3.0, dt_gate_px=30.0 if deg_m else 15.0),
        "hessian_at_C3_d0": eval_dt_cost_and_hessian(X_c3, dt_d0, K, f_scale_px=4.0 if deg_m else 3.0, dt_gate_px=30.0 if deg_m else 15.0),
        "max_nfev_probe_rfixed": diagnose_max_nfev_hypothesis(X_c3, dt_d0, K, X_gt, rfixed=True, f_scale_px=4.0, dt_gate_px=30.0),
        "max_nfev_probe_6dof": diagnose_max_nfev_hypothesis(X_c3, dt_d0, K, X_gt, rfixed=False, f_scale_px=3.0, dt_gate_px=15.0),
    }

    # Build Group B sweep list
    t_levels_cm = [-300, -200, -100, -50, -20, -10, -5, 0, 5, 10, 20, 50, 100, 200, 300]
    r_levels_deg = [-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0]
    axes = [("X", 0), ("Y", 1), ("Z", 2)]

    # Decide which sampling conditions to run (add D9_ALL!)
    cond_order = ["D0_LEGACY", "D3_SURFACE_UNUSED", "D4_MIXED"]
    if not skip_d9:
        cond_order.append("D9_ALL")

    sweep_rows: list[dict] = []
    profiles_seq: dict[str, dict] = {}
    hessians_seq: dict[str, dict] = {}

    for cname in cond_order:
        if cname == "D9_ALL":
            use_u16 = len(f_raw) > 1000
            print(f"  Extracting D9_ALL for seq {seq} ({len(f_raw)} frames, u16={use_u16})...", flush=True)
            dt_frames, st9 = extract_dt_frames_by_ids(f_raw, lidar_dir, img_dir, use_u16=use_u16, n_workers=6)
            print(f"    got {len(dt_frames)} valid frames in {st9['preprocess_s']:.1f}s (RSS={get_peak_rss_mb():.0f}MB)", flush=True)
        else:
            dt_frames = frames_map[cname]

        fsc_def = 4.0 if deg_m else 3.0
        gate_def = 30.0 if deg_m else 15.0
        hessians_seq[cname] = {
            "GT": eval_dt_cost_and_hessian(X_gt, dt_frames, K, f_scale_px=fsc_def, dt_gate_px=gate_def),
            "C3": eval_dt_cost_and_hessian(X_c3, dt_frames, K, f_scale_px=fsc_def, dt_gate_px=gate_def),
        }

        # Run perturbation sweep
        t_sw0 = time.time()
        sweep_specs = []
        is_large_d9 = (cname == "D9_ALL" and len(dt_frames) > 500)
        if is_large_d9:
            # Exact D9_ALL targeted high-value sweep (keeps runtime ~3-4 min/seq on 1101-frame seqs)
            sweep_specs.append(("zero", "none", 0.0, 0.0, np.zeros(3), np.zeros(3), "rfixed" if deg_m else "6dof"))
            dom_axes = [("X", 0), ("Z", 2)] if seq == "01" else [("X", 0), ("Y", 1), ("Z", 2)]
            for ax_name, ax_i in dom_axes:
                for cm in (-200, -50, 50, 200) if seq == "01" else (-100, -50, 50, 100):
                    xt = np.zeros(3); xt[ax_i] = cm / 100.0
                    sweep_specs.append(("trans", ax_name, 0.0, float(cm), np.zeros(3), xt, "rfixed" if deg_m else "6dof"))
            for ax_name, ax_i in [("Y", 1)]:
                for rd in (-0.5, 0.5):
                    xr = np.zeros(3); xr[ax_i] = np.deg2rad(rd)
                    sweep_specs.append(("rot", ax_name, float(rd), 0.0, xr, np.zeros(3), "6dof"))
            # Also evaluate C3 -> D9_ALL directly in Group B log? (Already captured in EXP-3 D9_ALL!)
        else:
            # Full sweep on D0, D3, D4 (all seqs) and D9_ALL (seq 04, 271 frames)
            sweep_specs.append(("zero", "none", 0.0, 0.0, np.zeros(3), np.zeros(3), "rfixed" if deg_m else "6dof"))
            for ax_name, ax_i in axes:
                for cm in t_levels_cm:
                    if cm == 0:
                        continue
                    xt = np.zeros(3); xt[ax_i] = cm / 100.0
                    sweep_specs.append(("trans", ax_name, 0.0, float(cm), np.zeros(3), xt, "rfixed" if deg_m else "6dof"))
            # Rotation-only (always run 6-DoF so rotation is actually optimizable!)
            for ax_name, ax_i in axes:
                for rd in r_levels_deg:
                    xr = np.zeros(3); xr[ax_i] = np.deg2rad(rd)
                    sweep_specs.append(("rot", ax_name, float(rd), 0.0, xr, np.zeros(3), "6dof"))
            # Combined perturbations (rot ±0.25 deg + trans ±50 cm on dominant weak axis)
            dom_ax = ("X", 0) if seq == "01" else (("Z", 2) if seq == "04" else ("X", 0))
            for r_ax_name, r_ax_i in axes:
                for rd in (-0.25, 0.25):
                    for cm in (-50.0, 50.0):
                        xr = np.zeros(3); xr[r_ax_i] = np.deg2rad(rd)
                        xt = np.zeros(3); xt[dom_ax[1]] = cm / 100.0
                        sweep_specs.append(("combined", f"R{r_ax_name}+T{dom_ax[0]}", float(rd), float(cm), xr, xt, "6dof"))

        # On Seq 01 also run 6-DoF trans sweep for D0 and D4 to compare R-fixed vs 6-DoF basin directly
        if seq == "01" and cname in ("D0_LEGACY", "D4_MIXED"):
            for ax_name, ax_i in axes:
                for cm in (-300, -200, -100, -50, -20, -10, 10, 20, 50, 100, 200, 300):
                    xt = np.zeros(3); xt[ax_i] = cm / 100.0
                    sweep_specs.append(("trans_6dof", ax_name, 0.0, float(cm), np.zeros(3), xt, "6dof"))

        total_pts_frames = sum(len(df["pts"]) for df in dt_frames)
        for ptype, ax_lbl, rd, cm, xr, xt, mode in sweep_specs:
            # Skip redundant D9_ALL combined axes? Keep all on 04/01/07 if fast
            X_p = apply_perturbation(X_gt, xr, xt)
            m_init = eval_pose_metrics(X_p, X_gt)
            if mode == "rfixed":
                Xo, dg = solve_dt_rfixed_diag(X_p, dt_frames, K, oob_penalty=True, return_full_diag=True)
                solver_name = "solve_dt_rfixed"
            else:
                Xo, dg = solve_dt_refine_v2_diag(X_p, dt_frames, K, rot_prior_deg=None, oob_penalty=True, return_full_diag=True)
                solver_name = "solve_dt_refine_v2"
            m_fin = eval_pose_metrics(Xo, X_gt, X_p)
            eigs_t = dg.get("eigvals_Htt") or [None, None, None]
            sweep_rows.append({
                "seq": seq,
                "condition": cname,
                "solver": solver_name,
                "pert_type": ptype,
                "axis": ax_lbl,
                "rot_deg": rd,
                "trans_cm": cm,
                "init_t_cm": round(m_init["t_cm"], 3),
                "init_r_deg": round(m_init["r_deg"], 4),
                "final_t_cm": round(m_fin["t_cm"], 3),
                "final_r_deg": round(m_fin["r_deg"], 4),
                "final_xyz_cm": json.dumps([round(v, 3) for v in m_fin["xyz_cm"]]),
                "cost_init": round(float(dg["cost_init_iter0"]), 6) if dg.get("cost_init_iter0") is not None else "",
                "cost_final": round(float(dg["cost_final"]), 6) if dg.get("cost_final") is not None else "",
                "delta_cost": round(float(dg["cost_final"] - dg["cost_init_iter0"]), 6) if (dg.get("cost_final") is not None and dg.get("cost_init_iter0") is not None) else "",
                "update_t_cm": round(m_fin["delta_t_from_c3_cm"], 3),
                "update_r_deg": round(m_fin["delta_r_from_c3_deg"], 4),
                "n_active_iter0": dg["n_dt_iter0"],
                "n_active_final": dg["n_dt"],
                "n_in_bounds_iter0": dg["n_in_bounds_iter0"],
                "gate_ratio": round(float(dg["n_dt_iter0"] / max(dg["n_in_bounds_iter0"], 1)), 4),
                "oob_ratio": dg["oob_ratio"],
                "opt_success": dg["opt_success"],
                "opt_status": dg["opt_status"],
                "nfev": dg["nfev"],
                "grad_norm": round(float(dg["grad_norm"]), 6) if dg.get("grad_norm") is not None else "",
                "eig_Htt_min": round(float(eigs_t[0]), 6) if eigs_t[0] is not None else "",
                "eig_Htt_max": round(float(eigs_t[-1]), 6) if eigs_t[-1] is not None else "",
                "converged_5cm": bool(m_fin["t_cm"] < 5.0),
            })
        n_sw = sum(1 for r in sweep_rows if r["condition"] == cname and r["pert_type"] == "trans")
        n_ok5 = sum(1 for r in sweep_rows if r["condition"] == cname and r["pert_type"] == "trans" and r["converged_5cm"])
        print(f"  [GroupB] {cname:18s}: trans <5cm = {n_ok5}/{n_sw} ({time.time()-t_sw0:.1f}s)", flush=True)

        # 1D Cost Profiles (fixed active & re-associated!)
        if do_profiles and cname in ("D0_LEGACY", "D4_MIXED", "D9_ALL"):
            t_p0 = time.time()
            fsc_p = 4.0 if deg_m else 3.0
            gate_p = 30.0 if deg_m else 15.0
            prof = {}
            coarse_grid = np.linspace(-3.0, 3.0, 61)
            fine_grid = np.linspace(-0.3, 0.3, 61)
            alpha_grid = np.linspace(-0.2, 1.2, 57)

            for anchor_name, X_anc in [("GT", X_gt), ("C3", X_c3)]:
                fixed_act, _, _, _ = eval_dt_active_and_residuals(X_anc, dt_frames, K, dt_gate_px=gate_p)
                prof[anchor_name] = {}
                for scale_name, grid in [("coarse", coarse_grid), ("fine", fine_grid)]:
                    prof[anchor_name][scale_name] = {}
                    for ax_name, ax_i in axes:
                        vals_fix, vals_rea, n_rea, oob_rea = [], [], [], []
                        for s_m in grid:
                            xt = np.zeros(3); xt[ax_i] = float(s_m)
                            Xp = apply_perturbation(X_anc, np.zeros(3), xt)
                            cf, _, _ = eval_cost_only(Xp, dt_frames, K, f_scale_px=fsc_p, dt_gate_px=gate_p, fixed_active=fixed_act)
                            cr, nr, oobr = eval_cost_only(Xp, dt_frames, K, f_scale_px=fsc_p, dt_gate_px=gate_p, fixed_active=None)
                            vals_fix.append(round(cf, 6) if cf is not None else None)
                            vals_rea.append(round(cr, 6) if cr is not None else None)
                            n_rea.append(int(nr))
                            oob_rea.append(round(oobr, 4))
                        prof[anchor_name][scale_name][ax_name] = {
                            "offsets_m": [round(float(x), 4) for x in grid],
                            "cost_fixed": vals_fix,
                            "cost_reassoc": vals_rea,
                            "n_dt_reassoc": n_rea,
                            "oob_reassoc": oob_rea,
                        }

            # Straight line C3 (alpha=0) -> GT (alpha=1)
            rv_c3_to_gt = Rotation.from_matrix(X_gt[:3, :3] @ X_c3[:3, :3].T).as_rotvec()
            dt_c3_to_gt = X_gt[:3, 3] - X_c3[:3, 3]
            fixed_c3, _, _, _ = eval_dt_active_and_residuals(X_c3, dt_frames, K, dt_gate_px=gate_p)
            fixed_gt, _, _, _ = eval_dt_active_and_residuals(X_gt, dt_frames, K, dt_gate_px=gate_p)
            cf_c3, cf_gt, cr_line, n_line = [], [], [], []
            for a in alpha_grid:
                Xa = apply_perturbation(X_c3, float(a) * rv_c3_to_gt, float(a) * dt_c3_to_gt)
                c1, _, _ = eval_cost_only(Xa, dt_frames, K, f_scale_px=fsc_p, dt_gate_px=gate_p, fixed_active=fixed_c3)
                c2, _, _ = eval_cost_only(Xa, dt_frames, K, f_scale_px=fsc_p, dt_gate_px=gate_p, fixed_active=fixed_gt)
                c3, nr, _ = eval_cost_only(Xa, dt_frames, K, f_scale_px=fsc_p, dt_gate_px=gate_p, fixed_active=None)
                cf_c3.append(round(c1, 6) if c1 is not None else None)
                cf_gt.append(round(c2, 6) if c2 is not None else None)
                cr_line.append(round(c3, 6) if c3 is not None else None)
                n_line.append(int(nr))
            prof["line_C3_to_GT"] = {
                "alpha": [round(float(x), 4) for x in alpha_grid],
                "cost_fixed_at_C3": cf_c3,
                "cost_fixed_at_GT": cf_gt,
                "cost_reassoc": cr_line,
                "n_dt_reassoc": n_line,
            }
            profiles_seq[cname] = prof
            print(f"  [Profiles] {cname:18s}: done in {time.time()-t_p0:.1f}s", flush=True)

        if cname == "D9_ALL":
            dt_frames.clear()
            gc.collect()

    return group_a_seq, deep_diag, sweep_rows, profiles_seq, hessians_seq


def bonus_cliff_diag(seqs: list[str], cfg: dict) -> dict:
    """Quick max_nfev=45 cliff check on Seq 02 & 08 for completeness of Case D documentation."""
    out = {}
    for seq in seqs:
        d, _ = load_seq_he_inputs(seq)
        fb = cfg["frozen_baseline"][seq]
        X_c3 = project_so3(np.array(fb["C3_Multi"]["T_camera_lidar"], dtype=np.float64))
        K = load_kitti_K2(seq)
        lidar_dir, img_dir = get_seq_dirs(seq)
        dt_d0, _ = extract_dt_frames_by_ids(legacy_dt_frame_ids(len(d.ids), 24), lidar_dir, img_dir, use_u16=False)
        out[seq] = diagnose_max_nfev_hypothesis(X_c3, dt_d0, K, d.xgt, rfixed=False, f_scale_px=3.0, dt_gate_px=15.0, max_nfev_list=(45, 100, 250))
    return out


def merge_and_write(seqs: list[str], cfg: dict, git_commit: str, run_bonus: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    group_a_all = {}
    deep_diags = {}
    all_sweep_rows = []
    profiles_all = {}
    hessians_all = {}
    done_seqs = []

    for seq in seqs:
        p = PER_SEQ_RAW_DIR / f"seq_{seq}.json"
        if not p.is_file():
            continue
        with open(p) as f:
            sd = json.load(f)
        done_seqs.append(seq)
        group_a_all[seq] = sd["group_a"]
        deep_diags[seq] = sd["deep_diag"]
        all_sweep_rows.extend(sd["sweep_rows"])
        profiles_all[seq] = sd["profiles"]
        hessians_all[seq] = sd["hessians"]

    bonus_02_08 = {}
    bonus_path = PER_SEQ_RAW_DIR / "bonus_02_08.json"
    if bonus_path.is_file():
        with open(bonus_path) as f:
            bonus_02_08 = json.load(f)
    elif run_bonus:
        bonus_02_08 = bonus_cliff_diag(["02", "08"], cfg)
        PER_SEQ_RAW_DIR.mkdir(parents=True, exist_ok=True)
        with open(bonus_path, "w") as f:
            json.dump(bonus_02_08, f, indent=2, default=_json_default)

    with open(OUT_DIR / "group_a_gtfree.json", "w") as f:
        json.dump({"git_commit": git_commit, "results": group_a_all}, f, indent=2, default=_json_default)

    with open(OUT_DIR / "seq01_zero_update_diag.json", "w") as f:
        json.dump({
            "git_commit": git_commit,
            "seq01_group_a": group_a_all.get("01"),
            "seq01_deep_diag": deep_diags.get("01"),
            "seq04_deep_diag": deep_diags.get("04"),
            "seq07_deep_diag": deep_diags.get("07"),
            "bonus_seq02_seq08_max_nfev_cliff": bonus_02_08,
        }, f, indent=2, default=_json_default)

    if all_sweep_rows:
        fields = list(all_sweep_rows[0].keys())
        with open(OUT_DIR / "group_b_perturbation_sweep.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(all_sweep_rows)

    with open(OUT_DIR / "cost_profiles_1d.json", "w") as f:
        json.dump({"git_commit": git_commit, "hessians": hessians_all, "profiles": profiles_all}, f, indent=2, default=_json_default)

    summary_stats = {}
    for seq in done_seqs:
        summary_stats[seq] = {"basin_radii_trans_cm": {}, "basin_radii_rot_deg": {}, "weakest_eigvec_Htt": {}}
        for cname in sorted({r["condition"] for r in all_sweep_rows if r["seq"] == seq}):
            summary_stats[seq]["basin_radii_trans_cm"][cname] = {}
            for ax in ("X", "Y", "Z"):
                sub = [r for r in all_sweep_rows if r["seq"] == seq and r["condition"] == cname and r["pert_type"] == "trans" and r["axis"] == ax]
                ok_pos = sorted([r["trans_cm"] for r in sub if r["trans_cm"] > 0 and r["converged_5cm"]])
                ok_neg = sorted([abs(r["trans_cm"]) for r in sub if r["trans_cm"] < 0 and r["converged_5cm"]])
                levels = [5, 10, 20, 50, 100, 200, 300]
                r_pos = 0
                for lv in levels:
                    if lv in ok_pos:
                        r_pos = lv
                    else:
                        break
                r_neg = 0
                for lv in levels:
                    if lv in ok_neg:
                        r_neg = lv
                    else:
                        break
                summary_stats[seq]["basin_radii_trans_cm"][cname][ax] = {"pos_cm": r_pos, "neg_cm": r_neg, "sym_cm": min(r_pos, r_neg)}
            summary_stats[seq]["basin_radii_rot_deg"][cname] = {}
            for ax in ("X", "Y", "Z"):
                sub = [r for r in all_sweep_rows if r["seq"] == seq and r["condition"] == cname and r["pert_type"] == "rot" and r["axis"] == ax]
                levels_r = [0.1, 0.25, 0.5, 1.0]
                ok_rp = {r["rot_deg"] for r in sub if r["rot_deg"] > 0 and r["converged_5cm"]}
                ok_rn = {abs(r["rot_deg"]) for r in sub if r["rot_deg"] < 0 and r["converged_5cm"]}
                rp = 0.0
                for lv in levels_r:
                    if lv in ok_rp:
                        rp = lv
                    else:
                        break
                rn = 0.0
                for lv in levels_r:
                    if lv in ok_rn:
                        rn = lv
                    else:
                        break
                summary_stats[seq]["basin_radii_rot_deg"][cname][ax] = {"pos_deg": rp, "neg_deg": rn, "sym_deg": min(rp, rn)}
            if cname in hessians_all[seq]:
                summary_stats[seq]["weakest_eigvec_Htt"][cname] = {
                    "GT_eigvals": hessians_all[seq][cname]["GT"].get("eigvals_Htt"),
                    "GT_weakest_vec": hessians_all[seq][cname]["GT"].get("weakest_eigvec_Htt"),
                    "C3_eigvals": hessians_all[seq][cname]["C3"].get("eigvals_Htt"),
                    "C3_weakest_vec": hessians_all[seq][cname]["C3"].get("weakest_eigvec_Htt"),
                }

    with open(OUT_DIR / "convergence_summary.json", "w") as f:
        json.dump({
            "git_commit": git_commit,
            "seqs": done_seqs,
            "stats": summary_stats,
            "peak_rss_mb": round(get_peak_rss_mb(), 1),
        }, f, indent=2, default=_json_default)
    print(f"\nSaved EXP-4 outputs -> {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["01", "04", "07"])
    parser.add_argument("--skip-d9", action="store_true")
    parser.add_argument("--skip-profiles", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_SEQ_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_experiment_config()
    git_commit = get_git_commit()

    if not args.merge_only:
        for seq in args.seqs:
            ga, dd, srows, prof, hess = run_exp4_for_seq(seq, cfg, do_profiles=not args.skip_profiles, skip_d9=args.skip_d9)
            with open(PER_SEQ_RAW_DIR / f"seq_{seq}.json", "w") as f:
                json.dump({
                    "seq": seq,
                    "group_a": ga,
                    "deep_diag": dd,
                    "sweep_rows": srows,
                    "profiles": prof,
                    "hessians": hess,
                }, f, indent=2, default=_json_default)
            print(f"  [Saved] {PER_SEQ_RAW_DIR / f'seq_{seq}.json'}", flush=True)

    if not args.no_merge:
        merge_and_write(["01", "04", "07"], cfg, git_commit, run_bonus=True)


if __name__ == "__main__":
    main()
