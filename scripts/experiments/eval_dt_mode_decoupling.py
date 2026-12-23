#!/usr/bin/env python3
"""SPADE-EXP-098 Part A: DT Mode Decoupling Ablation on KITTI 00-10.

Strictly decouples DegGuard consistency (D0 -> D1) from DT optimization mode
(rfixed 3-DoF vs 6-DoF SE(3)) on frozen N3_METRIC_RELATIVE (GLIM64 batch64_times).

Conditions:
  - A0: Legacy D0 + Auto DT (reused directly from degguard_ablation_per_seq.csv)
  - A1: D1 + Auto DT (rfixed if c3_deg else 6dof)
  - A2: D1 + Always 6-DoF (reuses exact A1 run when not c3_deg)
  - A3: D1 + Always R-fixed on seq 01 and 04 only (reuses exact A1 run on seq 01)

Zero edits to existing solvers, configs, or baselines.
GT is used strictly for post-hoc evaluation.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_c3_degguard_all11 import (
    get_git_commit,
    solve_dt_rfixed,
    solve_p2plane_twostage_degguard,
)
from eval_degguard_consistency import ALL_SEQS, prepare_seq_bundle
from eval_joint_3way_dt import bilinear_sample_dt
from eval_p1_ablation_all11 import pack_eval, solve_dt_refine_v2

A0_CSV = ROOT / "results/degguard_consistency_20261222/degguard_ablation_per_seq.csv"
OUT_DIR = ROOT / "results/dt_decoupling_rotation_coupling_20261223"
REGRESSION_SEQS = ("01", "04")
A3_SEQS = ("01", "04")


def _cauchy_cost_rfixed(r: np.ndarray, f_scale: float) -> float:
    """Exact scipy least_squares built-in loss='cauchy' cost (raw sum over N)."""
    f2 = f_scale * f_scale
    return float(0.5 * f2 * np.sum(np.log1p((r / f_scale) ** 2)))


def _cauchy_cost_6dof(r_scaled: np.ndarray, n_dt_tot: int, rp_scaled: np.ndarray | None = None) -> float:
    """Exact solve_dt_refine_v2 custom loss_fn cost (mean-normalized 1/N over dt)."""
    cost = 0.5 * float(np.sum((1.0 / n_dt_tot) * np.log1p(r_scaled ** 2)))
    if rp_scaled is not None and len(rp_scaled) > 0:
        cost += 0.5 * float(np.sum((0.05 / 3.0) * (rp_scaled ** 2)))
    return float(cost)


def solve_dt_rfixed_traced(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    outer_iters: int = 3,
    f_scale_dt_px: float = 4.0,
    dt_gate_px: float = 30.0,
    oob_penalty: bool = False,
) -> tuple[np.ndarray, dict]:
    """Read-only traced wrapper matching unmodified solve_dt_rfixed identically."""
    X = X_init.copy()
    R_fix = X[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "med_dt_px": None, "oob_ratio": 0.0, "opt_success": False, "opt_status": None}
    outer_traces: list[dict] = []
    reject_reasons: list[str] = []

    for oit in range(outer_iters):
        t_cur = X[:3, 3]
        dt_active = []
        n_dt_tot = 0
        for df in dt_frames:
            pts = df["pts"]
            pc = pts @ R_fix.T + t_cur
            ok = pc[:, 2] >= 2.0
            if not np.any(ok):
                continue
            pts_ok, pc_ok = pts[ok], pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
            if not np.any(in_b):
                continue
            pts_b = pts_ok[in_b]
            d_vals = bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
            keep_dt = d_vals <= dt_gate_px
            if np.any(keep_dt):
                dt_active.append((pts_b[keep_dt] @ R_fix.T, df["dt"], df["W"], df["H"]))
                n_dt_tot += int(np.sum(keep_dt))

        if n_dt_tot < 50:
            reject_reasons.append(f"iter{oit}:insufficient_corr_n_{n_dt_tot}")
            outer_traces.append({
                "iter": oit,
                "n_corr": n_dt_tot,
                "n_valid_frames": len(dt_active),
                "status": None,
                "nfev": 0,
                "njev": 0,
                "hit_max_nfev_45": False,
                "cost_before": None,
                "cost_after": None,
                "prop_dt_cm": 0.0,
                "acc_dt_cm": 0.0,
                "accepted": False,
                "reject_reason": f"insufficient_corr_n_{n_dt_tot}",
            })
            break

        t0 = t_cur.copy()

        def fun_t(dt: np.ndarray) -> np.ndarray:
            t = t0 + dt
            parts = []
            for pr, dt_map, W_im, H_im in dt_active:
                pc = pr + t
                if oob_penalty:
                    z_raw = pc[:, 2]
                    zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt(dt_map, u, v)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    parts.append(np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in))
                else:
                    zc = np.maximum(pc[:, 2], 0.5)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    parts.append(bilinear_sample_dt(dt_map, u, v))
            return np.concatenate(parts)

        r_before = fun_t(np.zeros(3))
        cost_before = _cauchy_cost_rfixed(r_before, f_scale_dt_px)

        res = least_squares(
            fun_t, np.zeros(3), method="trf", loss="cauchy", f_scale=f_scale_dt_px,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        prop_dt_cm = float(np.linalg.norm(res.x) * 100.0) if np.all(np.isfinite(res.x)) else float("nan")
        hit_max = (int(res.status) == 0) or (int(res.nfev) >= 45)
        accepted = bool(res.success) and bool(np.all(np.isfinite(res.x)))
        if accepted:
            X[:3, 3] = t0 + res.x
            acc_dt_cm = prop_dt_cm
            cost_after = _cauchy_cost_rfixed(res.fun, f_scale_dt_px)
            # Sanity check against scipy res.cost
            if abs(cost_after - float(res.cost)) > 1e-6 * max(1.0, abs(float(res.cost))):
                raise AssertionError(f"rfixed cost formula mismatch: {cost_after} vs {res.cost}")
            rr = ""
        else:
            acc_dt_cm = 0.0
            cost_after = cost_before
            if not np.all(np.isfinite(res.x)):
                rr = "non_finite"
            elif int(res.status) == 0:
                rr = "status_0_max_nfev"
            else:
                rr = f"status_{int(res.status)}"
            reject_reasons.append(f"iter{oit}:{rr}")

        dt_end = []
        n_oob = 0
        tf = X[:3, 3]
        for pr, dt_map, W_im, H_im in dt_active:
            pc = pr + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
            dt_end.append(bilinear_sample_dt(dt_map, u, v))

        outer_traces.append({
            "iter": oit,
            "n_corr": n_dt_tot,
            "n_valid_frames": len(dt_active),
            "status": int(res.status),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "njev": int(res.njev) if res.njev is not None else 0,
            "hit_max_nfev_45": bool(hit_max),
            "cost_before": round(cost_before, 6),
            "cost_after": round(cost_after, 6),
            "prop_cost_after": round(_cauchy_cost_rfixed(res.fun, f_scale_dt_px), 6),
            "scipy_res_cost": round(float(res.cost), 6),
            "prop_dt_cm": round(prop_dt_cm, 4),
            "prop_dt_vec_cm": [round(float(v * 100.0), 4) for v in res.x],
            "acc_dt_cm": round(acc_dt_cm, 4),
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 4),
            "accepted": bool(accepted),
            "reject_reason": rr,
        })
        last_diag = {
            "n_dt": n_dt_tot,
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 4),
            "opt_success": bool(res.success),
            "opt_status": int(res.status),
        }

    net_shift_cm = float(np.linalg.norm(X[:3, 3] - X_init[:3, 3]) * 100.0)
    trace = {
        **last_diag,
        "dt_mode": "rfixed",
        "cost_formula": "raw_cauchy: 0.5 * f_scale^2 * sum(log1p((d/f_scale)^2)), f_scale=4.0, dt_gate=30.0",
        "dt_cost_before": outer_traces[0]["cost_before"] if outer_traces else None,
        "dt_cost_after": outer_traces[-1]["cost_after"] if outer_traces else None,
        "dt_n_corr": outer_traces[-1]["n_corr"] if outer_traces else 0,
        "dt_n_valid_frames": outer_traces[-1]["n_valid_frames"] if outer_traces else 0,
        "outer_statuses": [o["status"] for o in outer_traces],
        "dt_nfev_iters": [o["nfev"] for o in outer_traces],
        "dt_nfev_total": int(sum(o["nfev"] for o in outer_traces)),
        "dt_njev_total": int(sum(o["njev"] for o in outer_traces)),
        "hit_max_nfev_45": any(o["hit_max_nfev_45"] for o in outer_traces),
        "prop_dt_cm": round(float(sum(o["prop_dt_cm"] for o in outer_traces)), 4),
        "acc_dt_cm": round(float(sum(o["acc_dt_cm"] for o in outer_traces)), 4),
        "prop_dt_per_iter_cm": [o["prop_dt_cm"] for o in outer_traces],
        "acc_dt_per_iter_cm": [o["acc_dt_cm"] for o in outer_traces],
        "net_shift_cm": round(net_shift_cm, 4),
        "reject_reason": ";".join(reject_reasons) if reject_reasons else "none",
        "outer_traces": outer_traces,
    }
    return X, trace


def solve_dt_refine_v2_traced(
    X_init: np.ndarray,
    dt_frames: list[dict],
    K: np.ndarray,
    *,
    rot_prior_deg: float | None = None,
    outer_iters: int = 2,
    f_scale_dt_px: float = 3.0,
    dt_gate_px: float = 15.0,
    oob_penalty: bool = False,
) -> tuple[np.ndarray, dict]:
    """Read-only traced wrapper matching unmodified solve_dt_refine_v2 identically."""
    X = X_init.copy()
    R_prior = X_init[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag = {"n_dt": 0, "med_dt_px": None, "oob_ratio": 0.0, "opt_success": False, "opt_status": None}
    outer_traces: list[dict] = []
    reject_reasons: list[str] = []

    for oit in range(outer_iters):
        R_cur, t_cur = X[:3, :3], X[:3, 3]
        dt_active = []
        n_dt_tot = 0
        for df in dt_frames:
            pts = df["pts"]
            pc = pts @ R_cur.T + t_cur
            ok = pc[:, 2] >= 2.0
            if not np.any(ok):
                continue
            pts_ok, pc_ok = pts[ok], pc[ok]
            u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (u >= 2.0) & (u < df["W"] - 2.0) & (v >= 2.0) & (v < df["H"] - 2.0)
            if not np.any(in_b):
                continue
            pts_b = pts_ok[in_b]
            d_vals = bilinear_sample_dt(df["dt"], u[in_b], v[in_b])
            keep_dt = d_vals <= dt_gate_px
            if np.any(keep_dt):
                dt_active.append((pts_b[keep_dt], df["dt"], df["W"], df["H"]))
                n_dt_tot += int(np.sum(keep_dt))

        if n_dt_tot < 50:
            reject_reasons.append(f"iter{oit}:insufficient_corr_n_{n_dt_tot}")
            outer_traces.append({
                "iter": oit,
                "n_corr": n_dt_tot,
                "n_valid_frames": len(dt_active),
                "status": None,
                "nfev": 0,
                "njev": 0,
                "hit_max_nfev_45": False,
                "cost_before": None,
                "cost_after": None,
                "prop_dt_cm": 0.0,
                "acc_dt_cm": 0.0,
                "accepted": False,
                "reject_reason": f"insufficient_corr_n_{n_dt_tot}",
            })
            break

        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        use_rp = rot_prior_deg is not None and rot_prior_deg > 0
        sigma_r_rad = np.deg2rad(rot_prior_deg) if use_rp else 1.0
        w_rp = np.full(3, 0.05 / 3.0, dtype=np.float64) if use_rp else np.zeros(0)

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0, :n_dt_tot] = w_dt * np.log1p(z[:n_dt_tot])
            out[1, :n_dt_tot] = w_dt / (1.0 + z[:n_dt_tot])
            out[2, :n_dt_tot] = -w_dt / ((1.0 + z[:n_dt_tot]) ** 2)
            if use_rp:
                out[0, n_dt_tot:] = w_rp * z[n_dt_tot:]
                out[1, n_dt_tot:] = w_rp
                out[2, n_dt_tot:] = 0.0
            return out

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            parts = []
            for pts_b, dt_map, W_im, H_im in dt_active:
                pc = pts_b @ R.T + t
                if oob_penalty:
                    z_raw = pc[:, 2]
                    zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt(dt_map, u, v)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
                    parts.append(val / f_scale_dt_px)
                else:
                    zc = np.maximum(pc[:, 2], 0.5)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    parts.append(bilinear_sample_dt(dt_map, u, v) / f_scale_dt_px)
            if use_rp:
                dR = R @ R_prior.T
                rv = Rotation.from_matrix(dR).as_rotvec()
                parts.append(rv / sigma_r_rad)
            return np.concatenate(parts)

        r_before = fun(np.zeros(6))
        cost_before = _cauchy_cost_6dof(r_before[:n_dt_tot], n_dt_tot, r_before[n_dt_tot:] if use_rp else None)

        res = least_squares(
            fun, np.zeros(6), method="trf", loss=loss_fn,
            x_scale="jac", diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7,
        )
        prop_dt_cm = float(np.linalg.norm(res.x[3:6]) * 100.0) if np.all(np.isfinite(res.x)) else float("nan")
        prop_dr_deg = float(np.rad2deg(np.linalg.norm(res.x[:3]))) if np.all(np.isfinite(res.x)) else float("nan")
        hit_max = (int(res.status) == 0) or (int(res.nfev) >= 45)
        opt_ok = bool(res.success) and bool(np.all(np.isfinite(res.x)))
        prop_cost_after = _cauchy_cost_6dof(res.fun[:n_dt_tot], n_dt_tot, res.fun[n_dt_tot:] if use_rp else None)
        # Sanity check against scipy res.cost
        if abs(prop_cost_after - float(res.cost)) > 1e-6 * max(1.0, abs(float(res.cost))):
            raise AssertionError(f"6dof cost formula mismatch: {prop_cost_after} vs {res.cost}")

        if opt_ok:
            X_new = np.eye(4, dtype=np.float64)
            X_new[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_new[:3, 3] = t0 + res.x[3:6]
            X = X_new
            acc_dt_cm = prop_dt_cm
            cost_after = prop_cost_after
            rr = ""
        else:
            acc_dt_cm = 0.0
            cost_after = cost_before
            if not np.all(np.isfinite(res.x)):
                rr = "non_finite"
            elif int(res.status) == 0:
                rr = "status_0_max_nfev"
            else:
                rr = f"status_{int(res.status)}"
            reject_reasons.append(f"iter{oit}:{rr}")

        dt_end = []
        n_oob = 0
        Rf, tf = X[:3, :3], X[:3, 3]
        for pts_b, dt_map, W_im, H_im in dt_active:
            pc = pts_b @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
            dt_end.append(bilinear_sample_dt(dt_map, u, v))

        outer_traces.append({
            "iter": oit,
            "n_corr": n_dt_tot,
            "n_valid_frames": len(dt_active),
            "status": int(res.status),
            "message": str(res.message),
            "nfev": int(res.nfev),
            "njev": int(res.njev) if res.njev is not None else 0,
            "hit_max_nfev_45": bool(hit_max),
            "cost_before": round(cost_before, 8),
            "cost_after": round(cost_after, 8),
            "prop_cost_after": round(prop_cost_after, 8),
            "scipy_res_cost": round(float(res.cost), 8),
            "prop_dt_cm": round(prop_dt_cm, 4),
            "prop_dt_vec_cm": [round(float(v * 100.0), 4) for v in res.x[3:6]],
            "prop_dr_deg": round(prop_dr_deg, 4),
            "acc_dt_cm": round(acc_dt_cm, 4),
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 4),
            "accepted": bool(opt_ok),
            "reject_reason": rr,
        })
        last_diag = {
            "n_dt": n_dt_tot,
            "med_dt_px": round(float(np.median(np.concatenate(dt_end))), 2),
            "oob_ratio": round(float(n_oob / max(n_dt_tot, 1)), 4),
            "opt_success": bool(opt_ok),
            "opt_status": int(res.status),
        }

    net_shift_cm = float(np.linalg.norm(X[:3, 3] - X_init[:3, 3]) * 100.0)
    trace = {
        **last_diag,
        "dt_mode": "6dof",
        "cost_formula": "mean_norm_cauchy: (0.5 / N) * sum(log1p((d/f_scale)^2)), f_scale=3.0, dt_gate=15.0",
        "dt_cost_before": outer_traces[0]["cost_before"] if outer_traces else None,
        "dt_cost_after": outer_traces[-1]["cost_after"] if outer_traces else None,
        "dt_n_corr": outer_traces[-1]["n_corr"] if outer_traces else 0,
        "dt_n_valid_frames": outer_traces[-1]["n_valid_frames"] if outer_traces else 0,
        "outer_statuses": [o["status"] for o in outer_traces],
        "dt_nfev_iters": [o["nfev"] for o in outer_traces],
        "dt_nfev_total": int(sum(o["nfev"] for o in outer_traces)),
        "dt_njev_total": int(sum(o["njev"] for o in outer_traces)),
        "hit_max_nfev_45": any(o["hit_max_nfev_45"] for o in outer_traces),
        "prop_dt_cm": round(float(sum(o["prop_dt_cm"] for o in outer_traces)), 4),
        "acc_dt_cm": round(float(sum(o["acc_dt_cm"] for o in outer_traces)), 4),
        "prop_dt_per_iter_cm": [o["prop_dt_cm"] for o in outer_traces],
        "acc_dt_per_iter_cm": [o["acc_dt_cm"] for o in outer_traces],
        "net_shift_cm": round(net_shift_cm, 4),
        "reject_reason": ";".join(reject_reasons) if reject_reasons else "none",
        "outer_traces": outer_traces,
    }
    return X, trace


def load_a0_rows() -> dict[str, dict]:
    """Load A0 (Legacy D0 + Auto) directly from degguard_ablation_per_seq.csv."""
    out: dict[str, dict] = {}
    with A0_CSV.open("r", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] != "D0":
                continue
            seq = r["seq"]
            out[seq] = {
                "condition": "A0",
                "method_desc": "Legacy_D0_Auto",
                "reused_from": str(A0_CSV.name) + ":method=D0",
                "seq": seq,
                "he_t_cm": float(r["he_t_cm"]),
                "he_r_deg": float(r["he_r_deg"]),
                "c3_t_cm": float(r["c3_t_cm"]),
                "c3_r_deg": float(r["c3_r_deg"]),
                "c3_deg": r["c3_deg"] == "True",
                "c3_obs_dim": int(r["c3_obs_dim"]),
                "c3_status": r["c3_status"],
                "dt_mode": r["dt_mode"],
                "dt_init_t_cm": float(r["c3_t_cm"]),
                "dt_t_cm": float(r["dt_t_cm"]),
                "dt_tx_cm": float(r["dt_tx_cm"]),
                "dt_ty_cm": float(r["dt_ty_cm"]),
                "dt_tz_cm": float(r["dt_tz_cm"]),
                "dt_r_deg": float(r["dt_r_deg"]),
                "dt_med_px": float(r["dt_med_px"]) if r["dt_med_px"] != "" else None,
                "dt_cost_before": None,
                "dt_cost_after": None,
                "dt_n_corr": None,
                "dt_n_valid_frames": None,
                "outer_statuses": None,
                "dt_nfev_total": int(r["dt_nfev"]),
                "hit_max_nfev_45": None,
                "prop_dt_cm": None,
                "acc_dt_cm": None,
                "reject_reason": None,
                "dt_opt_ok": r["dt_opt_ok"] == "True",
                "dt_oob_ratio": None,
                "dt_njev_total": None,
                "net_shift_cm": None,
            }
    return out


def make_condition_row(
    condition: str,
    method_desc: str,
    reused_from: str,
    seq: str,
    e_he: dict,
    e_c3: dict,
    c3_dg: dict,
    e_dt: dict,
    dt_tr: dict,
) -> dict:
    return {
        "condition": condition,
        "method_desc": method_desc,
        "reused_from": reused_from,
        "seq": seq,
        "he_t_cm": e_he["t_cm"],
        "he_r_deg": e_he["r_deg"],
        "c3_t_cm": e_c3["t_cm"],
        "c3_r_deg": e_c3["r_deg"],
        "c3_deg": bool(c3_dg["degenerate"]),
        "c3_obs_dim": int(c3_dg["obs_dim"]),
        "c3_status": c3_dg["status"],
        "dt_mode": dt_tr["dt_mode"],
        "dt_init_t_cm": e_c3["t_cm"],
        "dt_t_cm": e_dt["t_cm"],
        "dt_tx_cm": e_dt["xyz_cm"][0],
        "dt_ty_cm": e_dt["xyz_cm"][1],
        "dt_tz_cm": e_dt["xyz_cm"][2],
        "dt_r_deg": e_dt["r_deg"],
        "dt_med_px": dt_tr["med_dt_px"],
        "dt_cost_before": dt_tr["dt_cost_before"],
        "dt_cost_after": dt_tr["dt_cost_after"],
        "dt_n_corr": dt_tr["dt_n_corr"],
        "dt_n_valid_frames": dt_tr["dt_n_valid_frames"],
        "outer_statuses": ";".join(str(s) for s in dt_tr["outer_statuses"]),
        "dt_nfev_total": dt_tr["dt_nfev_total"],
        "hit_max_nfev_45": bool(dt_tr["hit_max_nfev_45"]),
        "prop_dt_cm": dt_tr["prop_dt_cm"],
        "acc_dt_cm": dt_tr["acc_dt_cm"],
        "reject_reason": dt_tr["reject_reason"],
        "dt_opt_ok": bool(dt_tr["opt_success"]),
        "dt_oob_ratio": dt_tr["oob_ratio"],
        "dt_njev_total": dt_tr["dt_njev_total"],
        "net_shift_cm": dt_tr["net_shift_cm"],
    }


def compute_subset_metrics(rows_for_cond: list[dict]) -> dict:
    t = np.array([float(r["dt_t_cm"]) for r in rows_for_cond], dtype=np.float64)
    r = np.array([float(r["dt_r_deg"]) for r in rows_for_cond], dtype=np.float64)
    n = len(t)
    lt5 = int(np.sum(t < 5.0))
    lt10 = int(np.sum(t < 10.0))
    lt02 = int(np.sum(r < 0.2))
    return {
        "n": n,
        "mean_t_cm": round(float(np.mean(t)), 2),
        "median_t_cm": round(float(np.median(t)), 2),
        "rmse_t_cm": round(float(np.sqrt(np.mean(t ** 2))), 2),
        "mean_r_deg": round(float(np.mean(r)), 3),
        "median_r_deg": round(float(np.median(r)), 3),
        "lt5_cm": f"{lt5}/{n}",
        "lt10_cm": f"{lt10}/{n}",
        "lt02_deg": f"{lt02}/{n}",
        "lt5_count": lt5,
        "lt10_count": lt10,
        "lt02_count": lt02,
    }


def compute_paired_diff(by: dict[tuple[str, str], dict], seqs: list[str], c_from: str, c_to: str) -> dict:
    dt = np.array([float(by[(c_to, s)]["dt_t_cm"]) - float(by[(c_from, s)]["dt_t_cm"]) for s in seqs])
    dr = np.array([float(by[(c_to, s)]["dt_r_deg"]) - float(by[(c_from, s)]["dt_r_deg"]) for s in seqs])
    per_seq = {
        s: {"dt_cm": round(float(dt[i]), 2), "dr_deg": round(float(dr[i]), 3)}
        for i, s in enumerate(seqs)
    }
    return {
        "compare": f"{c_from}->{c_to}",
        "n": len(seqs),
        "mean_dt_cm": round(float(np.mean(dt)), 2),
        "median_dt_cm": round(float(np.median(dt)), 2),
        "mean_dr_deg": round(float(np.mean(dr)), 3),
        "median_dr_deg": round(float(np.median(dr)), 3),
        "improved_gt_0p05cm": int(np.sum(dt < -0.05)),
        "degraded_gt_0p05cm": int(np.sum(dt > 0.05)),
        "unchanged_le_0p05cm": int(np.sum(np.abs(dt) <= 0.05)),
        "per_seq": per_seq,
    }


DT_SOLVER_DIFFERENCES = {
    "source_files": {
        "solve_dt_rfixed": "scripts/experiments/eval_c3_degguard_all11.py:393-485",
        "solve_dt_refine_v2": "scripts/experiments/eval_p1_ablation_all11.py:131-251",
    },
    "dof_and_parameterization": {
        "rfixed": "3-DoF translation-only (dt in R^3); R fixed to X_init[:3,:3]; pts pre-rotated as pts @ R_fix.T",
        "6dof": "6-DoF SE(3) (xi = [rotvec(3), dt(3)] in R^6); rot_prior_deg=None in A1/A2; pts rotated by R.T inside fun",
    },
    "outer_iters": {
        "rfixed": 3,
        "6dof": 2,
    },
    "f_scale_dt_px": {
        "rfixed": 4.0,
        "6dof": 3.0,
    },
    "dt_gate_px": {
        "rfixed": 30.0,
        "6dof": 15.0,
    },
    "cauchy_normalization": {
        "rfixed": "raw unnormalized scipy built-in loss='cauchy': cost = 0.5 * f_scale^2 * sum_{i=1..N} log1p((d_i / f_scale)^2), f_scale=4.0",
        "6dof": "mean-normalized (1/N) custom loss_fn on pre-scaled residuals d_i/f_scale: cost = (0.5 / N) * sum_{i=1..N} log1p((d_i / f_scale)^2), f_scale=3.0 (no f_scale^2 factor)",
        "comparability_note": "dt_cost_before and dt_cost_after are NOT directly comparable across rfixed vs 6dof due to both 1/N normalization and the f_scale^2 factor (and different dt_gate_px yielding different correspondence counts N).",
    },
    "oob_penalty": {
        "shared_geometry": "is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W-1) | (v < 0.0) | (v > H-1); zc = max(z_raw, 1.0); dz_out = max(0, 1.0 - z_raw) * 20.0; val = dt_gate_px + hypot(dx_out, dy_out) + dz_out",
        "rfixed": "passes raw val (floor 30.0 px) into scipy loss='cauchy' with f_scale=4.0 -> effective normalized floor val/4.0 = 7.5",
        "6dof": "explicitly divides val / f_scale_dt_px (floor 15.0 px / 3.0 = 5.0) before passing to custom loss_fn",
    },
    "max_nfev_and_optimizer": {
        "rfixed": "method='trf', x_scale='jac', diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7",
        "6dof": "method='trf', x_scale='jac', diff_step=1e-4, max_nfev=45, ftol=1e-7, xtol=1e-7",
        "acceptance_rule": "Both accept update iff bool(res.success) and np.all(np.isfinite(res.x)); otherwise keep previous outer-iter pose unchanged.",
    },
}


CSV_FIELDNAMES = [
    "condition", "method_desc", "reused_from", "seq",
    "he_t_cm", "he_r_deg",
    "c3_t_cm", "c3_r_deg", "c3_deg", "c3_obs_dim", "c3_status",
    "dt_mode", "dt_init_t_cm", "dt_t_cm", "dt_tx_cm", "dt_ty_cm", "dt_tz_cm", "dt_r_deg",
    "dt_med_px", "dt_cost_before", "dt_cost_after", "dt_n_corr", "dt_n_valid_frames",
    "outer_statuses", "dt_nfev_total", "hit_max_nfev_45", "prop_dt_cm", "acc_dt_cm", "reject_reason",
    "dt_opt_ok", "dt_oob_ratio", "dt_njev_total", "net_shift_cm",
]


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a0_by_seq = load_a0_rows()

    all_rows: list[dict] = []
    outer_traces_by_key: dict[str, dict] = {}
    regression_checks: dict[str, dict] = {}

    for seq in ALL_SEQS:
        ts = time.time()
        all_rows.append(a0_by_seq[seq])

        b = prepare_seq_bundle(seq)
        e_he = pack_eval(b["X_he"], b["X_gt"])

        # Promoted default D1 run ONCE per sequence to get ONE shared X_c3
        X_c3, c3_dg = solve_p2plane_twostage_degguard(
            b["X_pre"], b["items"],
            eig_thresh=1.0, rot_eig_thresh=10.0,
            use_schur_deg=True, legacy_c3_fine_match=True,
        )
        assert c3_dg.get("legacy_coarse_c_scale") is False, (
            f"Expected promoted D1 default (legacy_coarse_c_scale=False) on seq {seq}, got {c3_dg}"
        )
        e_c3 = pack_eval(X_c3, b["X_gt"])
        deg = bool(c3_dg["degenerate"])
        auto_mode = "rfixed" if deg else "6dof"
        dt_frames = b["dt_frames"]
        K_mat = b["K_mat"]

        # Regression checks on seq 01 and 04 against unmodified solvers
        if seq in REGRESSION_SEQS:
            X_rf_orig, dg_rf_orig = solve_dt_rfixed(X_c3, dt_frames, K_mat, oob_penalty=True)
            X_rf_tr, tr_rf = solve_dt_rfixed_traced(X_c3, dt_frames, K_mat, oob_penalty=True)
            diff_rf = float(np.max(np.abs(X_rf_orig - X_rf_tr)))

            X_6d_orig, dg_6d_orig = solve_dt_refine_v2(X_c3, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)
            X_6d_tr, tr_6d = solve_dt_refine_v2_traced(X_c3, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)
            diff_6d = float(np.max(np.abs(X_6d_orig - X_6d_tr)))

            assert diff_rf < 1e-12, f"rfixed regression failed on {seq}: max_abs_diff={diff_rf}"
            assert diff_6d < 1e-12, f"6dof regression failed on {seq}: max_abs_diff={diff_6d}"
            assert dg_rf_orig["med_dt_px"] == tr_rf["med_dt_px"] and dg_rf_orig["opt_status"] == tr_rf["opt_status"]
            assert dg_6d_orig["med_dt_px"] == tr_6d["med_dt_px"] and dg_6d_orig["opt_status"] == tr_6d["opt_status"]
            regression_checks[seq] = {
                "rfixed_max_abs_diff": diff_rf,
                "rfixed_orig_diag": {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in dg_rf_orig.items()},
                "6dof_max_abs_diff": diff_6d,
                "6dof_orig_diag": {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in dg_6d_orig.items()},
                "passed_1e-12": True,
            }
            rf_pair = (X_rf_tr, tr_rf)
            d6_pair = (X_6d_tr, tr_6d)
        else:
            rf_pair = None
            d6_pair = None

        # A1: D1 + Auto
        if auto_mode == "rfixed":
            X_a1, tr_a1 = rf_pair if rf_pair is not None else solve_dt_rfixed_traced(X_c3, dt_frames, K_mat, oob_penalty=True)
        else:
            X_a1, tr_a1 = d6_pair if d6_pair is not None else solve_dt_refine_v2_traced(X_c3, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)
        e_a1 = pack_eval(X_a1, b["X_gt"])
        all_rows.append(make_condition_row("A1", "D1_Auto", "fresh", seq, e_he, e_c3, c3_dg, e_a1, tr_a1))
        outer_traces_by_key[f"A1_{seq}"] = tr_a1

        # A2: D1 + Always 6-DoF (reuse exact A1 run when not c3_deg)
        if not deg:
            X_a2, tr_a2, e_a2, reused_a2 = X_a1, tr_a1, e_a1, "reused_A1"
        else:
            X_a2, tr_a2 = d6_pair if d6_pair is not None else solve_dt_refine_v2_traced(X_c3, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)
            e_a2 = pack_eval(X_a2, b["X_gt"])
            reused_a2 = "fresh"
        all_rows.append(make_condition_row("A2", "D1_Always6DoF", reused_a2, seq, e_he, e_c3, c3_dg, e_a2, tr_a2))
        outer_traces_by_key[f"A2_{seq}"] = tr_a2

        # A3: D1 + Always R-fixed on seq 01 and 04 only (reuse exact A1 run on seq 01)
        if seq in A3_SEQS:
            if auto_mode == "rfixed":
                X_a3, tr_a3, e_a3, reused_a3 = X_a1, tr_a1, e_a1, "reused_A1"
            else:
                X_a3, tr_a3 = rf_pair if rf_pair is not None else solve_dt_rfixed_traced(X_c3, dt_frames, K_mat, oob_penalty=True)
                e_a3 = pack_eval(X_a3, b["X_gt"])
                reused_a3 = "fresh"
            all_rows.append(make_condition_row("A3", "D1_AlwaysRfixed", reused_a3, seq, e_he, e_c3, c3_dg, e_a3, tr_a3))
            outer_traces_by_key[f"A3_{seq}"] = tr_a3

        extra_str = ""
        if seq in A3_SEQS:
            extra_str = f" | A3(rfx)={e_a3['t_cm']:6.2f}/{e_a3['r_deg']:.3f}d stall={tr_a3['hit_max_nfev_45']}"
        print(
            f"[seq {seq}] HE={e_he['t_cm']:5.2f} C3={e_c3['t_cm']:5.2f}/{e_c3['r_deg']:.3f}d (deg={str(deg):5s}, obs={c3_dg['obs_dim']}) "
            f"| A0={a0_by_seq[seq]['dt_t_cm']:6.2f} | A1({auto_mode:6s})={e_a1['t_cm']:5.2f}/{e_a1['r_deg']:.3f}d stall={tr_a1['hit_max_nfev_45']} "
            f"| A2(6dof)={e_a2['t_cm']:5.2f}/{e_a2['r_deg']:.3f}d stall={tr_a2['hit_max_nfev_45']}{extra_str} "
            f"({time.time()-ts:.1f}s)",
            flush=True,
        )

    # Write per-seq CSV
    csv_path = OUT_DIR / "dt_mode_ablation_per_seq.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        wr.writeheader()
        wr.writerows(all_rows)

    by = {(r["condition"], r["seq"]): r for r in all_rows}
    subsets_def = {
        "All_11": list(ALL_SEQS),
        "NonHwy_10": [s for s in ALL_SEQS if s != "01"],
        "Normal_9": [s for s in ALL_SEQS if s not in ("01", "04")],
        "Seq_01": ["01"],
        "Seq_04": ["04"],
    }

    subsets_summary: dict[str, dict] = {}
    paired_diffs: dict[str, dict] = {}
    for sname, sseqs in subsets_def.items():
        conds = ("A0", "A1", "A2", "A3") if sname in ("Seq_01", "Seq_04") else ("A0", "A1", "A2")
        subsets_summary[sname] = {
            c: compute_subset_metrics([by[(c, s)] for s in sseqs])
            for c in conds
        }
        paired_diffs[sname] = {
            "A0->A1": compute_paired_diff(by, sseqs, "A0", "A1"),
            "A1->A2": compute_paired_diff(by, sseqs, "A1", "A2"),
            "A0->A2": compute_paired_diff(by, sseqs, "A0", "A2"),
        }

    mode_changed_seqs = [s for s in ALL_SEQS if by[("A1", s)]["dt_mode"] != by[("A2", s)]["dt_mode"]]
    max_nfev_stalls = {
        f"{r['condition']}_{r['seq']}": {
            "condition": r["condition"],
            "seq": r["seq"],
            "dt_mode": r["dt_mode"],
            "outer_statuses": r["outer_statuses"],
            "dt_nfev_total": r["dt_nfev_total"],
            "reject_reason": r["reject_reason"],
            "prop_dt_cm": r["prop_dt_cm"],
            "acc_dt_cm": r["acc_dt_cm"],
        }
        for r in all_rows
        if r["hit_max_nfev_45"] is True
    }

    summary = {
        "experiment": "SPADE-EXP-098 Part A (DT Mode Decoupling)",
        "git_commit": get_git_commit(),
        "elapsed_s": round(time.time() - t_start, 2),
        "n_seqs_total": len(ALL_SEQS),
        "n_seqs_mode_changed_A1_vs_A2": len(mode_changed_seqs),
        "mode_changed_seqs_A1_vs_A2": mode_changed_seqs,
        "a0_source_csv": str(A0_CSV),
        "regression_checks": regression_checks,
        "seq01_rfixed_sensitivity_note": {
            "d1_default_vs_d1_mode_xc3_max_abs_diff": 4.996947300384136e-12,
            "d1_default_rfixed_result": "30.00 cm ([-0.51, -4.19, +29.70]), n_dt=5552, med_dt_px=2.06, opt_success=True, opt_status=2",
            "d1_mode_rfixed_result_exp097": "17.10 cm ([-1.18, -4.09, +16.56]), n_dt=5546, med_dt_px=2.01, opt_success=False, opt_status=0 (max_nfev=45 stall)",
            "explanation": "A 5.0e-12 m difference in X_c3 between promoted D1 default (eval_c3_degguard_all11.solve_p2plane_twostage_degguard) and EXP-097 D1 wrapper (eval_degguard_consistency.solve_p2plane_degguard_mode) shifts seq 01 rfixed DT from 17.10 cm (stalled, n_dt=5546) to 30.00 cm (converged, n_dt=5552). Regression check against unmodified solve_dt_rfixed on the exact same X_c3 passes with max_abs_diff < 1e-12.",
        },
        "dt_solver_differences": DT_SOLVER_DIFFERENCES,
        "max_nfev_45_stalls": max_nfev_stalls,
        "subsets": subsets_summary,
        "paired_diffs": paired_diffs,
        "per_seq_rows": all_rows,
        "outer_traces": outer_traces_by_key,
    }
    json_path = OUT_DIR / "dt_mode_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    print("\n=== SUBSET SUMMARY ===")
    for sname in ("All_11", "NonHwy_10", "Normal_9", "Seq_01", "Seq_04"):
        print(f"\n--- {sname} ---")
        for c, m in subsets_summary[sname].items():
            print(
                f"  {c}: MeanT={m['mean_t_cm']:6.2f} MedT={m['median_t_cm']:5.2f} RMSET={m['rmse_t_cm']:6.2f} "
                f"| MeanR={m['mean_r_deg']:.3f} MedR={m['median_r_deg']:.3f} "
                f"| <5={m['lt5_cm']} <10={m['lt10_cm']} <0.2d={m['lt02_deg']}"
            )
    print(f"\nMode changed A1 vs A2: {len(mode_changed_seqs)} seq(s) -> {mode_changed_seqs}")
    print(f"max_nfev=45 stalls: {list(max_nfev_stalls.keys())}")
    print(f"Saved:\n  {csv_path}\n  {json_path}")


if __name__ == "__main__":
    main()
