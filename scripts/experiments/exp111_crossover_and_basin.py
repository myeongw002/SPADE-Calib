#!/usr/bin/env python3
"""SPADE-EXP-111 Agent C: Correspondence Crossover, tz-Swap, GN-vs-TRF,
Rematching Isolation, and Plane-Group Basin Decomposition.

Standalone CLI that writes 3 CSVs (+ JSON meta) into --out-dir:
  1. crossover_analysis.csv   (C1 2x2 crossover + C2 tz-only swap + C3 GN vs TRF)
  2. rematching_analysis.csv  (C4 rematching isolation across R0..R4)
  3. plane_group_cost.csv     (C5 plane-group cost/gradient/curvature/1D-basin)
  4. crossover_basin_meta.json

Strictly read-only on src/, exp111_common.py, prior scripts, and results/*.
Single-thread BLAS/OMP env vars are set before importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into matching, DegGuard, or optimizer).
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
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp101_cluster_guard import evaluate_cluster_observability
from exp110_common import (
    EIG_THRESH,
    EXP107_CACHE,
    F_SCALE,
    FINE_START_IT,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    MIN_CORRESPONDENCES,
    RADII,
    ROT_EIG_THRESH,
    get_matcher_registry,
    prepare_window_candidates,
)
from exp111_common import (
    OUT_DIR,
    ROBUST_METHODS,
    compute_coarse_linear_system,
    compute_coarse_matrices,
    eval_loss_terms,
    get_config_hash,
    get_iter_loss_and_scale,
    load_exp111_bundle,
)

# ---------------------------------------------------------------------------
# Reference targets from EXP-110 (Seq 04 E2_PGO_WIN Coarse_it1)
# ---------------------------------------------------------------------------
REF_K00_DTZ_CM = -2.8185
REF_K00_TZ_ERR_CM = 3.6282
REF_K00_NFEV = 11

REF_K33_DTZ_CM = -47.9347
REF_K33_TZ_ERR_CM = -41.6685
REF_K33_NFEV = 58

DEFAULT_REMATCH_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("04", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
    ("04", "E3_PGO_SEG", "M0_LEGACY"),
)

GROUP_LABELS: dict[int, str] = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def _rot_diff_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    dR = np.asarray(R_a, dtype=np.float64) @ np.asarray(R_b, dtype=np.float64).T
    cos_val = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def _pack_gt_err(X: np.ndarray, X_gt: np.ndarray) -> dict[str, float]:
    dt_cm = (np.asarray(X, dtype=np.float64)[:3, 3] - np.asarray(X_gt, dtype=np.float64)[:3, 3]) * 100.0
    return {
        "gt_t_cm": float(np.linalg.norm(dt_cm)),
        "gt_r_deg": _rot_diff_deg(X[:3, :3], X_gt[:3, :3]),
        "gt_tx_cm": float(dt_cm[0]),
        "gt_ty_cm": float(dt_cm[1]),
        "gt_tz_cm": float(dt_cm[2]),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _rfloat(val: float, ndigits: int = 6) -> float | str:
    if val is None or not np.isfinite(val):
        return ""
    return round(float(val), ndigits)


def copy_correspondence(corr: dict[str, Any]) -> dict[str, Any]:
    """Return a deep, mutation-isolated copy of a correspondence snapshot."""
    out: dict[str, Any] = {}
    for k, v in corr.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


def make_tz_swapped_pose(X_base: np.ndarray, X_tz_src: np.ndarray) -> np.ndarray:
    """Return a copy of X_base with ONLY tz (entry [2, 3]) replaced by X_tz_src[2, 3]."""
    X_out = np.asarray(X_base, dtype=np.float64).copy()
    X_out[2, 3] = float(np.asarray(X_tz_src, dtype=np.float64)[2, 3])
    return X_out


def subset_correspondence(corr: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """Return a detached correspondence snapshot sliced by boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    out: dict[str, Any] = {}
    n_ref = len(corr["P_c"])
    for k, v in corr.items():
        if isinstance(v, np.ndarray) and len(v) == n_ref:
            out[k] = v[mask].copy()
        else:
            out[k] = v
    out["n_total"] = int(np.sum(mask))
    return out


def load_legacy_exp107_pid_sets() -> dict[str, set[int]]:
    """Load exact EXP-107 Seq 04 E3_PGO_SEG Coarse_it1 PID sets for cid==7 and cid==63."""
    p = EXP107_CACHE / "diag_seq_04_E3_PGO_SEG.npz"
    if not p.is_file():
        return {"legacy_cid7": set(), "legacy_cid63": set()}
    z = np.load(p)
    cid = np.asarray(z["it1_cid"], dtype=np.int64)
    pid = np.asarray(z["it1_pid"], dtype=np.int64)
    return {
        "legacy_cid7": set(int(v) for v in pid[cid == 7]),
        "legacy_cid63": set(int(v) for v in pid[cid == 63]),
    }


# ---------------------------------------------------------------------------
# Self-contained correspondence collection and exact B0 replay helpers
# ---------------------------------------------------------------------------
def collect_correspondence(
    bundle: dict[str, Any],
    X: np.ndarray,
    *,
    it: int,
    matcher_name: str,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Collect a detached, immutable correspondence snapshot at pose X for iteration it."""
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    match_fn = reg[matcher_name]
    items = bundle["active"]
    cl_per_win = bundle["cl_per_win"]

    rad = float(RADII[it])
    mp_g = float(MAX_PERP_GND[it])
    mp_w = float(MAX_PERP_WALL[it])
    is_fine = it >= FINE_START_IT
    use_m3 = is_fine
    X_copy = np.asarray(X, dtype=np.float64).copy()

    all_pc: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_grp: list[np.ndarray] = []
    all_cid: list[np.ndarray] = []
    all_pid: list[np.ndarray] = []
    all_wi: list[np.ndarray] = []
    all_pln: list[np.ndarray] = []
    all_sel_pts: list[np.ndarray] = []
    all_anc: list[np.ndarray] = []

    for wi, item in enumerate(items):
        if item.get("tree") is None or len(item["sfm_c"]) == 0:
            continue
        cand = prepare_window_candidates(
            item,
            X_copy,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
        )
        mres = match_fn(
            item,
            X_copy,
            it=it,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
            use_m3=use_m3,
            cand=cand,
        )
        sp = np.asarray(mres["sel_pts"], dtype=np.int64)
        if len(sp) == 0:
            continue
        plidx = np.asarray(mres["sel_pln"], dtype=np.int64)
        pids = np.asarray(mres["sel_pid"], dtype=np.int64)
        nk = len(sp)

        all_pc.append(np.asarray(item["sfm_c"], dtype=np.float64)[sp].copy())
        all_c.append(np.asarray(item["plane_c"], dtype=np.float64)[plidx].copy())
        all_n.append(np.asarray(item["plane_n"], dtype=np.float64)[plidx].copy())
        all_grp.append(np.asarray(item["plane_grp"], dtype=np.int64)[plidx].copy())
        all_cid.append(np.asarray(cl_per_win[wi], dtype=np.int64)[plidx].copy())
        all_pid.append(pids.copy())
        all_wi.append(np.full(nk, wi, dtype=np.int64))
        all_pln.append(plidx.copy())
        all_sel_pts.append(sp.copy())
        all_anc.append(np.full(nk, int(item["anchor_frame"]), dtype=np.int64))

    if not all_pc:
        return {
            "n_total": 0,
            "it": int(it),
            "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
            "is_fine": bool(is_fine),
            "rad": rad,
            "mp_g": mp_g,
            "mp_w": mp_w,
            "matcher": matcher_name,
            "P_c": np.empty((0, 3), dtype=np.float64),
            "C_p": np.empty((0, 3), dtype=np.float64),
            "N_p": np.empty((0, 3), dtype=np.float64),
            "G_id": np.empty(0, dtype=np.int64),
            "cid": np.empty(0, dtype=np.int64),
            "pid": np.empty(0, dtype=np.int64),
            "win_idx": np.empty(0, dtype=np.int64),
            "pln_idx": np.empty(0, dtype=np.int64),
            "sel_pts": np.empty(0, dtype=np.int64),
            "anchor_frame": np.empty(0, dtype=np.int64),
        }

    P_c = np.vstack(all_pc)
    return {
        "n_total": int(len(P_c)),
        "it": int(it),
        "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
        "is_fine": bool(is_fine),
        "rad": rad,
        "mp_g": mp_g,
        "mp_w": mp_w,
        "matcher": matcher_name,
        "P_c": P_c,
        "C_p": np.vstack(all_c),
        "N_p": np.vstack(all_n),
        "G_id": np.concatenate(all_grp),
        "cid": np.concatenate(all_cid),
        "pid": np.concatenate(all_pid),
        "win_idx": np.concatenate(all_wi),
        "pln_idx": np.concatenate(all_pln),
        "sel_pts": np.concatenate(all_sel_pts),
        "anchor_frame": np.concatenate(all_anc),
    }


def apply_perp_gate_only(
    corr: dict[str, Any],
    X: np.ndarray,
    *,
    mp_g: float,
    mp_w: float,
) -> dict[str, Any]:
    """Re-apply ONLY perpendicular distance gate |r| <= mp_g / mp_w on a frozen correspondence."""
    if corr["n_total"] == 0:
        return copy_correspondence(corr)
    R0 = np.asarray(X, dtype=np.float64)[:3, :3]
    t0 = np.asarray(X, dtype=np.float64)[:3, 3]
    r = np.einsum("ij,ij->i", (corr["P_c"] - t0) @ R0 - corr["C_p"], corr["N_p"])
    thresh = np.where(corr["G_id"] == 0, float(mp_g), float(mp_w))
    keep = np.abs(r) <= thresh
    out = subset_correspondence(corr, keep)
    out["mp_g"] = float(mp_g)
    out["mp_w"] = float(mp_w)
    return out


def compute_gn_step_comparison(
    A: np.ndarray,
    b: np.ndarray,
    t0: np.ndarray,
    t_trf: np.ndarray,
    V_obs: np.ndarray,
    cid: np.ndarray,
    *,
    loss_name: str,
    f_scale: float,
) -> dict[str, Any]:
    """Compute exact 1-step IRLS Gauss-Newton update on observable subspace and compare with TRF."""
    m0 = compute_coarse_matrices(A, b, t0, loss_name, f_scale=f_scale)
    m_after = compute_coarse_matrices(A, b, t_trf, loss_name, f_scale=f_scale)

    g = m0["grad"]
    H_irls = m0["H_irls"]
    V = np.asarray(V_obs, dtype=np.float64)
    if V.size == 0 or V.shape[1] == 0:
        dt_gn = np.zeros(3, dtype=np.float64)
        gn_sub_residual = float("nan")
    else:
        H_sub = V.T @ H_irls @ V
        H_sub = 0.5 * (H_sub + H_sub.T)
        g_sub = V.T @ g
        beta_gn = -np.linalg.pinv(H_sub) @ g_sub
        dt_gn = V @ beta_gn
        gn_sub_residual = float(np.linalg.norm(H_sub @ beta_gn + g_sub))

    dt_trf = np.asarray(t_trf, dtype=np.float64) - np.asarray(t0, dtype=np.float64)
    gn_norm = float(np.linalg.norm(dt_gn))
    trf_norm = float(np.linalg.norm(dt_trf))
    if gn_norm > 1e-15 and trf_norm > 1e-15:
        dir_cos = float(np.clip(np.dot(dt_gn, dt_trf) / (gn_norm * trf_norm), -1.0, 1.0))
    else:
        dir_cos = float("nan")

    # Predicted quadratic IRLS model drop and true loss drop at t0 + dt_gn
    pred_cost_drop_gn = float(-(g @ dt_gn + 0.5 * (dt_gn @ H_irls @ dt_gn)))
    m_gn = compute_coarse_matrices(A, b, t0 + dt_gn, loss_name, f_scale=f_scale)
    actual_cost_drop_gn = float(m0["cost"] - m_gn["cost"])
    actual_cost_drop_trf = float(m0["cost"] - m_after["cost"])

    # Per-cluster gradient z contribution
    per_res_gz = m0["d1"] * A[:, 2]
    uniq_cids = np.unique(cid)
    cid_gz_abs_sum = 0.0
    top_cid = -1
    top_gz = 0.0
    for c in uniq_cids:
        gz_c = float(np.sum(per_res_gz[cid == c]))
        cid_gz_abs_sum += abs(gz_c)
        if abs(gz_c) > abs(top_gz):
            top_gz = gz_c
            top_cid = int(c)
    top_share = float(abs(top_gz) / cid_gz_abs_sum) if cid_gz_abs_sum > 1e-15 else 0.0

    return {
        "dt_gn": dt_gn,
        "gn_sub_residual": gn_sub_residual,
        "gn_norm_cm": gn_norm * 100.0,
        "trf_norm_cm": trf_norm * 100.0,
        "norm_diff_cm": float(np.linalg.norm(dt_trf - dt_gn)) * 100.0,
        "dir_cos": dir_cos,
        "gn_dtz_cm": float(dt_gn[2]) * 100.0,
        "trf_dtz_cm": float(dt_trf[2]) * 100.0,
        "dtz_diff_cm": float(dt_trf[2] - dt_gn[2]) * 100.0,
        "pred_cost_drop_gn": pred_cost_drop_gn,
        "actual_cost_drop_gn": actual_cost_drop_gn,
        "actual_cost_drop_trf": actual_cost_drop_trf,
        "w_sum_before": float(np.sum(m0["w_irls"])),
        "w_sum_after": float(np.sum(m_after["w_irls"])),
        "grad_z_init": float(g[2]),
        "htt_z_init": float(H_irls[2, 2]),
        "hexact_z_init": float(m0["H_exact"][2, 2]),
        "top_cluster_id": top_cid,
        "top_cluster_grad_z": top_gz,
        "top_cluster_grad_z_share": top_share,
    }


def solve_fixed_corr_step(
    X_init: np.ndarray,
    corr: dict[str, Any],
    *,
    loss_name: str,
    f_scale: float,
    is_fine: bool = False,
    degguard_f_scale: float = F_SCALE,
    max_nfev_coarse: int = 60,
    max_nfev_fine: int = 80,
) -> dict[str, Any]:
    """Solve one optimization step with FIXED correspondence corr (never mutates X_init or corr)."""
    X_before = np.asarray(X_init, dtype=np.float64).copy()
    n_total = int(corr["n_total"])
    if n_total < MIN_CORRESPONDENCES:
        return {
            "X_before": X_before,
            "X_after": X_before.copy(),
            "opt_ok": False,
            "opt_status": -99,
            "nfev": 0,
            "obs_dim": 0,
            "degenerate": True,
            "used_6dof": False,
            "allow_rot": False,
            "V_obs": np.empty((3, 0), dtype=np.float64),
            "cost_before": float("nan"),
            "cost_after": float("nan"),
            "common_cauchy010_cost_after": float("nan"),
            "A": np.empty((0, 3), dtype=np.float64),
            "b": np.empty(0, dtype=np.float64),
            "gn": None,
        }

    P_c = corr["P_c"]
    C_p = corr["C_p"]
    N_p = corr["N_p"]
    cid = corr["cid"]

    R0 = X_before[:3, :3].copy()
    t0 = X_before[:3, 3].copy()
    A, b = compute_coarse_linear_system(P_c, C_p, N_p, R0)
    U_c = -A
    r0 = A @ t0 + b

    cost_before = eval_loss_terms(r0, loss_name, f_scale=f_scale)["cost"]

    info = evaluate_cluster_observability(
        P_c,
        C_p,
        N_p,
        cid,
        R0,
        t0,
        degguard_f_scale,
        mode="B0",
        eig_thresh=EIG_THRESH,
        rot_eig_thresh=ROT_EIG_THRESH,
        use_schur_target=is_fine,
        compute_schur_loo=is_fine,
    )
    obs_dim = int(info["obs_dim"])
    obs_dim_d1 = int(info["obs_dim_d1"])
    V_obs = np.asarray(info["V_obs"], dtype=np.float64).copy()
    schur_deg = bool(info["schur_deg"])
    b0_is_deg = (obs_dim_d1 < 3) or (is_fine and schur_deg)
    is_degenerate = (obs_dim < 3) or (is_fine and schur_deg)
    allow_rot = bool(is_fine and (not b0_is_deg))
    use_6dof = False

    X_prop = X_before.copy()
    opt_ok = False
    opt_status = -1
    opt_nfev = 0

    if obs_dim == 0:
        return {
            "X_before": X_before,
            "X_after": X_before.copy(),
            "opt_ok": False,
            "opt_status": -98,
            "nfev": 0,
            "obs_dim": 0,
            "degenerate": True,
            "used_6dof": False,
            "allow_rot": allow_rot,
            "V_obs": V_obs,
            "cost_before": cost_before,
            "cost_after": cost_before,
            "common_cauchy010_cost_after": eval_loss_terms(r0, "cauchy", f_scale=0.10)["cost"],
            "A": A,
            "b": b,
            "gn": None,
        }

    ls_f_scale = 1.0 if loss_name == "linear" else float(f_scale)
    if allow_rot:
        if obs_dim == 3:
            use_6dof = True

            def fun_6dof(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

            res = least_squares(
                fun_6dof,
                np.zeros(6),
                method="trf",
                loss=loss_name,
                f_scale=ls_f_scale,
                x_scale="jac",
                max_nfev=max_nfev_fine,
                ftol=1e-9,
                xtol=1e-9,
            )
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + res.x[3:6]
        else:
            opt_dof = 3 + obs_dim

            def fun_red(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + V_obs @ xi[3:]
                return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

            res = least_squares(
                fun_red,
                np.zeros(opt_dof),
                method="trf",
                loss=loss_name,
                f_scale=ls_f_scale,
                x_scale="jac",
                max_nfev=max_nfev_fine,
                ftol=1e-9,
                xtol=1e-9,
            )
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
        opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
        opt_status = int(res.status)
        opt_nfev = int(res.nfev)
    else:
        const_term = b
        U_sub = U_c @ V_obs
        r_base = const_term - U_c @ t0

        def fun_sub(beta: np.ndarray) -> np.ndarray:
            return r_base - U_sub @ beta

        res = least_squares(
            fun_sub,
            np.zeros(obs_dim),
            method="trf",
            loss=loss_name,
            f_scale=ls_f_scale,
            x_scale="jac",
            max_nfev=max_nfev_coarse,
            ftol=1e-9,
            xtol=1e-9,
        )
        X_prop[:3, 3] = t0 + V_obs @ res.x
        opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
        opt_status = int(res.status)
        opt_nfev = int(res.nfev)

    X_after = X_prop.copy() if opt_ok else X_before.copy()
    r_after = np.einsum("ij,ij->i", (P_c - X_after[:3, 3]) @ X_after[:3, :3] - C_p, N_p)
    cost_after = eval_loss_terms(r_after, loss_name, f_scale=f_scale)["cost"]
    common_cost_after = eval_loss_terms(r_after, "cauchy", f_scale=0.10)["cost"]

    gn_info = None
    if not allow_rot:
        gn_info = compute_gn_step_comparison(
            A, b, t0, X_after[:3, 3], V_obs, cid, loss_name=loss_name, f_scale=f_scale
        )

    return {
        "X_before": X_before,
        "X_after": X_after,
        "opt_ok": opt_ok,
        "opt_status": opt_status,
        "nfev": opt_nfev,
        "obs_dim": obs_dim,
        "degenerate": bool(is_degenerate or (not opt_ok)),
        "used_6dof": use_6dof,
        "allow_rot": allow_rot,
        "V_obs": V_obs,
        "cost_before": cost_before,
        "cost_after": cost_after,
        "common_cauchy010_cost_after": common_cost_after,
        "A": A,
        "b": b,
        "gn": gn_info,
    }


def replay_up_to_iter(
    bundle: dict[str, Any],
    *,
    matcher_name: str,
    loss_method: str,
    target_it: int,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Replay exact B0 loop from X_pre through iterations 0..target_it-1 and return state at target_it start."""
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    X = np.asarray(bundle["X_pre"], dtype=np.float64).copy()
    history: list[dict[str, Any]] = []
    for it in range(target_it):
        corr = collect_correspondence(bundle, X, it=it, matcher_name=matcher_name, matcher_registry=reg)
        loss_name, f_scale = get_iter_loss_and_scale(loss_method, it)
        step = solve_fixed_corr_step(
            X, corr, loss_name=loss_name, f_scale=f_scale, is_fine=(it >= FINE_START_IT)
        )
        history.append({"it": it, "corr": corr, "step": step, "loss_name": loss_name, "f_scale": f_scale})
        X = step["X_after"].copy()
        if not step["opt_ok"]:
            break
    corr_target = collect_correspondence(bundle, X, it=target_it, matcher_name=matcher_name, matcher_registry=reg)
    return {
        "X_before": X.copy(),
        "corr": corr_target,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Correspondence comparison stats
# ---------------------------------------------------------------------------
def compare_correspondences(
    corr: dict[str, Any],
    corr_ref: dict[str, Any],
    X_eval: np.ndarray,
) -> dict[str, Any]:
    """Compare correspondence corr against corr_ref paired by (win_idx, pid)."""
    ref_map: dict[tuple[int, int], int] = {}
    for j in range(corr_ref["n_total"]):
        ref_map[(int(corr_ref["win_idx"][j]), int(corr_ref["pid"][j]))] = j

    R = np.asarray(X_eval, dtype=np.float64)[:3, :3]
    t = np.asarray(X_eval, dtype=np.float64)[:3, 3]

    pid_int = 0
    pln_int = 0
    ang_changed: list[float] = []
    off_changed_cm: list[float] = []
    res_changed_cm: list[float] = []
    ang_all: list[float] = []
    off_all_cm: list[float] = []
    res_all_cm: list[float] = []

    for i in range(corr["n_total"]):
        key = (int(corr["win_idx"][i]), int(corr["pid"][i]))
        j = ref_map.get(key)
        if j is None:
            continue
        pid_int += 1
        same_pln = int(corr["pln_idx"][i]) == int(corr_ref["pln_idx"][j])
        if same_pln:
            pln_int += 1
            ang_all.append(0.0)
            off_all_cm.append(0.0)
            res_all_cm.append(0.0)
            continue

        n1 = corr["N_p"][i]
        n0 = corr_ref["N_p"][j]
        dot = float(np.dot(n1, n0))
        sign = 1.0 if dot >= 0.0 else -1.0
        n1_al = n1 * sign
        ang = math.degrees(math.acos(float(np.clip(abs(dot), -1.0, 1.0))))
        d1 = float(np.dot(corr["C_p"][i], n1_al))
        d0 = float(np.dot(corr_ref["C_p"][j], n0))
        off_cm = abs(d1 - d0) * 100.0

        p_l = (corr["P_c"][i] - t) @ R
        r1 = float(np.dot(p_l - corr["C_p"][i], n1))
        r0 = float(np.dot(p_l - corr_ref["C_p"][j], n0))
        rdiff_cm = abs(r1 - r0) * 100.0

        ang_changed.append(ang)
        off_changed_cm.append(off_cm)
        res_changed_cm.append(rdiff_cm)
        ang_all.append(ang)
        off_all_cm.append(off_cm)
        res_all_cm.append(rdiff_cm)

    n_changed = pid_int - pln_int
    if n_changed == 0:
        n_deg_med = 0.0
        o_cm_med = 0.0
        r_cm_med = 0.0
    else:
        n_deg_med = float(np.median(ang_changed))
        o_cm_med = float(np.median(off_changed_cm))
        r_cm_med = float(np.median(res_changed_cm))

    return {
        "n_res_corr": int(corr["n_total"]),
        "n_res_ref": int(corr_ref["n_total"]),
        "pid_intersection": int(pid_int),
        "plane_intersection": int(pln_int),
        "n_changed_planes": int(n_changed),
        "normal_diff_med_deg": n_deg_med,
        "offset_diff_med_cm": o_cm_med,
        "res_diff_med_cm": r_cm_med,
        "normal_diff_all_med_deg": float(np.median(ang_all)) if ang_all else float("nan"),
        "offset_diff_all_med_cm": float(np.median(off_all_cm)) if off_all_cm else float("nan"),
        "res_diff_all_med_cm": float(np.median(res_all_cm)) if res_all_cm else float("nan"),
    }


def _build_crossover_row(
    *,
    experiment_type: str,
    cell_id: str,
    seq: str,
    cond: str,
    it: int,
    pose_src: str,
    corr_src: str,
    loss_method: str,
    loss_name: str,
    f_scale: float,
    X_init: np.ndarray,
    X_ref: np.ndarray,
    X_gt: np.ndarray,
    corr: dict[str, Any],
    corr_ref: dict[str, Any],
    step: dict[str, Any],
) -> dict[str, Any]:
    cstats = compare_correspondences(corr, corr_ref, X_init)
    gt_init = _pack_gt_err(X_init, X_gt)
    gt_final = _pack_gt_err(step["X_after"], X_gt)
    dt_init_cm = (X_init[:3, 3] - X_ref[:3, 3]) * 100.0
    dR_deg = _rot_diff_deg(X_init[:3, :3], X_ref[:3, :3])
    gn = step["gn"] or {}
    return {
        "experiment_type": experiment_type,
        "cell_id": cell_id,
        "seq": seq,
        "cond": cond,
        "iter": int(it),
        "stage": f"{'Fine' if it >= FINE_START_IT else 'Coarse'}_it{it}",
        "pose_src": pose_src,
        "corr_src": corr_src,
        "loss_method": loss_method,
        "loss_name": loss_name,
        "f_scale": float(f_scale),
        "init_tx_cm": _rfloat(X_init[0, 3] * 100.0, 5),
        "init_ty_cm": _rfloat(X_init[1, 3] * 100.0, 5),
        "init_tz_cm": _rfloat(X_init[2, 3] * 100.0, 5),
        "init_gt_tz_cm": _rfloat(gt_init["gt_tz_cm"], 5),
        "dt_init_norm_cm": _rfloat(float(np.linalg.norm(dt_init_cm)), 5),
        "dt_init_z_cm": _rfloat(float(dt_init_cm[2]), 5),
        "dR_init_deg": _rfloat(dR_deg, 8),
        "n_res_corr": cstats["n_res_corr"],
        "n_res_ref": cstats["n_res_ref"],
        "pid_intersection": cstats["pid_intersection"],
        "plane_intersection": cstats["plane_intersection"],
        "n_changed_planes": cstats["n_changed_planes"],
        "normal_diff_med_deg": _rfloat(cstats["normal_diff_med_deg"], 5),
        "offset_diff_med_cm": _rfloat(cstats["offset_diff_med_cm"], 5),
        "res_diff_med_cm": _rfloat(cstats["res_diff_med_cm"], 5),
        "normal_diff_all_med_deg": _rfloat(cstats["normal_diff_all_med_deg"], 5),
        "offset_diff_all_med_cm": _rfloat(cstats["offset_diff_all_med_cm"], 5),
        "res_diff_all_med_cm": _rfloat(cstats["res_diff_all_med_cm"], 5),
        "grad_z_init": _rfloat(gn.get("grad_z_init", float("nan")), 6),
        "htt_z_init": _rfloat(gn.get("htt_z_init", float("nan")), 6),
        "hexact_z_init": _rfloat(gn.get("hexact_z_init", float("nan")), 6),
        "final_tx_cm": _rfloat(step["X_after"][0, 3] * 100.0, 5),
        "final_ty_cm": _rfloat(step["X_after"][1, 3] * 100.0, 5),
        "final_tz_cm": _rfloat(step["X_after"][2, 3] * 100.0, 5),
        "dtz_step_cm": _rfloat((step["X_after"][2, 3] - X_init[2, 3]) * 100.0, 5),
        "cost_before": _rfloat(step["cost_before"], 8),
        "cost_after": _rfloat(step["cost_after"], 8),
        "nfev": int(step["nfev"]),
        "opt_status": int(step["opt_status"]),
        "opt_ok": int(bool(step["opt_ok"])),
        "gt_t_cm": _rfloat(gt_final["gt_t_cm"], 5),
        "gt_tz_cm": _rfloat(gt_final["gt_tz_cm"], 5),
        "common_cauchy010_cost_after": _rfloat(step["common_cauchy010_cost_after"], 8),
        # C3 GN vs TRF columns
        "gn_norm_cm": _rfloat(gn.get("gn_norm_cm", float("nan")), 5),
        "trf_norm_cm": _rfloat(gn.get("trf_norm_cm", float("nan")), 5),
        "norm_diff_cm": _rfloat(gn.get("norm_diff_cm", float("nan")), 5),
        "dir_cos": _rfloat(gn.get("dir_cos", float("nan")), 6),
        "gn_dtz_cm": _rfloat(gn.get("gn_dtz_cm", float("nan")), 5),
        "trf_dtz_cm": _rfloat(gn.get("trf_dtz_cm", float("nan")), 5),
        "dtz_diff_cm": _rfloat(gn.get("dtz_diff_cm", float("nan")), 5),
        "pred_cost_drop_gn": _rfloat(gn.get("pred_cost_drop_gn", float("nan")), 8),
        "actual_cost_drop_gn": _rfloat(gn.get("actual_cost_drop_gn", float("nan")), 8),
        "actual_cost_drop_trf": _rfloat(gn.get("actual_cost_drop_trf", float("nan")), 8),
        "w_sum_before": _rfloat(gn.get("w_sum_before", float("nan")), 4),
        "w_sum_after": _rfloat(gn.get("w_sum_after", float("nan")), 4),
        "top_cluster_id": int(gn.get("top_cluster_id", -1)),
        "top_cluster_grad_z": _rfloat(gn.get("top_cluster_grad_z", float("nan")), 6),
        "top_cluster_grad_z_share": _rfloat(gn.get("top_cluster_grad_z_share", float("nan")), 6),
    }


# ---------------------------------------------------------------------------
# C1 + C2 + C3: Crossover, tz-swap, and GN-vs-TRF diagnostics
# ---------------------------------------------------------------------------
def run_crossover_and_tz_swap(
    bundle_m0: dict[str, Any],
    bundle_m3: dict[str, Any],
    bundle_e3_m0: dict[str, Any] | None = None,
    *,
    tz_swap_all_losses: bool = False,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    X_gt = np.asarray(bundle_m0["X_gt"], dtype=np.float64)

    # Replay M0 and M3 under R0_BASELINE up to Coarse_it1 start
    st_m0 = replay_up_to_iter(
        bundle_m0, matcher_name="M0_LEGACY", loss_method="R0_BASELINE", target_it=1, matcher_registry=reg
    )
    st_m3 = replay_up_to_iter(
        bundle_m3, matcher_name="M3_FINITE_PATCH", loss_method="R0_BASELINE", target_it=1, matcher_registry=reg
    )
    X0 = st_m0["X_before"]
    C0 = st_m0["corr"]
    X3 = st_m3["X_before"]
    C3 = st_m3["corr"]

    dR_x0_x3_deg = _rot_diff_deg(X0[:3, :3], X3[:3, :3])
    dR_x0_he_deg = _rot_diff_deg(X0[:3, :3], bundle_m0["X_he"][:3, :3])
    dR_x3_he_deg = _rot_diff_deg(X3[:3, :3], bundle_m3["X_he"][:3, :3])
    rot_controlled = bool(dR_x0_x3_deg < 1e-10)

    # Assert/log rotation-controlled check
    if not rot_controlled:
        print(f"[WARN] Nonzero dR_init between X0 and X3: {dR_x0_x3_deg:.6e} deg", flush=True)

    rows: list[dict[str, Any]] = []
    cells_2x2: list[tuple[str, str, str, np.ndarray, dict[str, Any]]] = [
        ("K00", "X0", "C0", X0, C0),
        ("K03", "X0", "C3", X0, C3),
        ("K30", "X3", "C0", X3, C0),
        ("K33", "X3", "C3", X3, C3),
    ]

    r0_summary: dict[str, dict[str, Any]] = {}
    for loss_method in ROBUST_METHODS:
        loss_name, f_scale = get_iter_loss_and_scale(loss_method, 1)
        for cell_id, psrc, csrc, X_in, C_in in cells_2x2:
            step = solve_fixed_corr_step(
                X_in.copy(),
                copy_correspondence(C_in),
                loss_name=loss_name,
                f_scale=f_scale,
                is_fine=False,
            )
            row = _build_crossover_row(
                experiment_type="crossover_2x2",
                cell_id=cell_id,
                seq="04",
                cond="E2_PGO_WIN",
                it=1,
                pose_src=psrc,
                corr_src=csrc,
                loss_method=loss_method,
                loss_name=loss_name,
                f_scale=f_scale,
                X_init=X_in,
                X_ref=X0,
                X_gt=X_gt,
                corr=C_in,
                corr_ref=C0,
                step=step,
            )
            rows.append(row)
            if loss_method == "R0_BASELINE":
                r0_summary[cell_id] = {
                    "dtz_step_cm": float(row["dtz_step_cm"]),
                    "gt_tz_cm": float(row["gt_tz_cm"]),
                    "gt_t_cm": float(row["gt_t_cm"]),
                    "nfev": int(row["nfev"]),
                    "opt_status": int(row["opt_status"]),
                    "cost_before": float(row["cost_before"]),
                    "cost_after": float(row["cost_after"]),
                    "n_changed_planes": int(row["n_changed_planes"]),
                }

    # Verify exact EXP-110 replay for K00 and K33
    k00 = r0_summary["K00"]
    k33 = r0_summary["K33"]
    k00_match = (
        abs(k00["dtz_step_cm"] - REF_K00_DTZ_CM) < 0.01
        and abs(k00["gt_tz_cm"] - REF_K00_TZ_ERR_CM) < 0.01
        and k00["nfev"] == REF_K00_NFEV
    )
    k33_match = (
        abs(k33["dtz_step_cm"] - REF_K33_DTZ_CM) < 0.01
        and abs(k33["gt_tz_cm"] - REF_K33_TZ_ERR_CM) < 0.01
        and k33["nfev"] == REF_K33_NFEV
    )

    # C2: tz-only swap
    X0_tz3 = make_tz_swapped_pose(X0, X3)
    X3_tz0 = make_tz_swapped_pose(X3, X0)
    swap_cells: list[tuple[str, str, str, np.ndarray, dict[str, Any]]] = [
        ("S0_tz3_C0", "X0_tz3", "C0", X0_tz3, C0),
        ("S0_tz3_C3", "X0_tz3", "C3", X0_tz3, C3),
        ("S3_tz0_C0", "X3_tz0", "C0", X3_tz0, C0),
        ("S3_tz0_C3", "X3_tz0", "C3", X3_tz0, C3),
    ]
    swap_losses = ROBUST_METHODS if tz_swap_all_losses else ("R0_BASELINE",)
    tz_swap_r0_summary: dict[str, dict[str, Any]] = {}
    for loss_method in swap_losses:
        loss_name, f_scale = get_iter_loss_and_scale(loss_method, 1)
        for cell_id, psrc, csrc, X_in, C_in in swap_cells:
            step = solve_fixed_corr_step(
                X_in.copy(),
                copy_correspondence(C_in),
                loss_name=loss_name,
                f_scale=f_scale,
                is_fine=False,
            )
            row = _build_crossover_row(
                experiment_type="tz_swap",
                cell_id=cell_id,
                seq="04",
                cond="E2_PGO_WIN",
                it=1,
                pose_src=psrc,
                corr_src=csrc,
                loss_method=loss_method,
                loss_name=loss_name,
                f_scale=f_scale,
                X_init=X_in,
                X_ref=X0,
                X_gt=X_gt,
                corr=C_in,
                corr_ref=C0,
                step=step,
            )
            rows.append(row)
            if loss_method == "R0_BASELINE":
                tz_swap_r0_summary[cell_id] = {
                    "dtz_step_cm": float(row["dtz_step_cm"]),
                    "gt_tz_cm": float(row["gt_tz_cm"]),
                    "nfev": int(row["nfev"]),
                    "cost_before": float(row["cost_before"]),
                    "cost_after": float(row["cost_after"]),
                }

    # Check whether swapping tz alone reproduces the collapse
    s0_tz3_c0_collapsed = tz_swap_r0_summary["S0_tz3_C0"]["gt_tz_cm"] < -20.0
    s3_tz0_c0_collapsed = tz_swap_r0_summary["S3_tz0_C0"]["gt_tz_cm"] < -20.0
    s0_tz3_c3_collapsed = tz_swap_r0_summary["S0_tz3_C3"]["gt_tz_cm"] < -20.0
    s3_tz0_c3_collapsed = tz_swap_r0_summary["S3_tz0_C3"]["gt_tz_cm"] < -20.0

    # C3 diagnostic rows on Seq 04 E3_PGO_SEG M0_LEGACY Coarse_it0/it1
    if bundle_e3_m0 is not None:
        X_gt_e3 = np.asarray(bundle_e3_m0["X_gt"], dtype=np.float64)
        for loss_method in ROBUST_METHODS:
            for target_it in (0, 1):
                st_e3 = replay_up_to_iter(
                    bundle_e3_m0,
                    matcher_name="M0_LEGACY",
                    loss_method=loss_method,
                    target_it=target_it,
                    matcher_registry=reg,
                )
                loss_name, f_scale = get_iter_loss_and_scale(loss_method, target_it)
                step = solve_fixed_corr_step(
                    st_e3["X_before"].copy(),
                    copy_correspondence(st_e3["corr"]),
                    loss_name=loss_name,
                    f_scale=f_scale,
                    is_fine=False,
                )
                row = _build_crossover_row(
                    experiment_type="gn_diag",
                    cell_id=f"E3_M0_it{target_it}",
                    seq="04",
                    cond="E3_PGO_SEG",
                    it=target_it,
                    pose_src=f"E3_M0_{loss_method}_it{target_it}",
                    corr_src=f"E3_M0_{loss_method}_it{target_it}",
                    loss_method=loss_method,
                    loss_name=loss_name,
                    f_scale=f_scale,
                    X_init=st_e3["X_before"],
                    X_ref=st_e3["X_before"],
                    X_gt=X_gt_e3,
                    corr=st_e3["corr"],
                    corr_ref=st_e3["corr"],
                    step=step,
                )
                rows.append(row)

    meta = {
        "dR_init_X0_vs_X3_deg": dR_x0_x3_deg,
        "dR_init_X0_vs_Rhe_deg": dR_x0_he_deg,
        "dR_init_X3_vs_Rhe_deg": dR_x3_he_deg,
        "rotation_controlled": rot_controlled,
        "dt_init_X3_minus_X0_cm": ((X3[:3, 3] - X0[:3, 3]) * 100.0).tolist(),
        "r0_2x2_summary": r0_summary,
        "exp110_replay_check": {
            "k00_ref": {"dtz_cm": REF_K00_DTZ_CM, "tz_err_cm": REF_K00_TZ_ERR_CM, "nfev": REF_K00_NFEV},
            "k00_got": k00,
            "k00_pass": k00_match,
            "k33_ref": {"dtz_cm": REF_K33_DTZ_CM, "tz_err_cm": REF_K33_TZ_ERR_CM, "nfev": REF_K33_NFEV},
            "k33_got": k33,
            "k33_pass": k33_match,
        },
        "tz_swap_r0_summary": tz_swap_r0_summary,
        "tz_swap_verdict": {
            "S0_tz3_C0_collapsed": s0_tz3_c0_collapsed,
            "S3_tz0_C0_collapsed": s3_tz0_c0_collapsed,
            "S0_tz3_C3_collapsed": s0_tz3_c3_collapsed,
            "S3_tz0_C3_collapsed": s3_tz0_c3_collapsed,
            "tz_swap_alone_reproduces_collapse": bool(s0_tz3_c0_collapsed and not s3_tz0_c3_collapsed),
        },
    }
    return rows, meta


# ---------------------------------------------------------------------------
# C4: Rematching Isolation
# ---------------------------------------------------------------------------
def run_rematching_regime(
    bundle: dict[str, Any],
    *,
    matcher_name: str,
    loss_method: str,
    regime: str,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run all 6 iterations (Coarse_it0..2 + Fine_it3..5) under one rematching regime."""
    if regime not in ("rematch_normal", "frozen_it0_nogate", "frozen_it0_gateonly"):
        raise ValueError(f"Unknown regime={regime!r}")
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    X_gt = np.asarray(bundle["X_gt"], dtype=np.float64)
    X = np.asarray(bundle["X_pre"], dtype=np.float64).copy()

    corr_it0_frozen: dict[str, Any] | None = None
    it0_pid_map: dict[tuple[int, int], tuple[int, int]] = {}  # (win_idx, pid) -> (cid, pln_idx)

    it0_rec: dict[str, Any] = {}
    it1_rec: dict[str, Any] = {}
    last_step: dict[str, Any] | None = None
    last_it = -1

    for it in range(len(RADII)):
        is_fine = it >= FINE_START_IT
        mp_g = float(MAX_PERP_GND[it])
        mp_w = float(MAX_PERP_WALL[it])
        loss_name, f_scale = get_iter_loss_and_scale(loss_method, it)

        if it == 0:
            corr = collect_correspondence(bundle, X, it=0, matcher_name=matcher_name, matcher_registry=reg)
            corr_it0_frozen = copy_correspondence(corr)
            for j in range(corr["n_total"]):
                it0_pid_map[(int(corr["win_idx"][j]), int(corr["pid"][j]))] = (
                    int(corr["cid"][j]),
                    int(corr["pln_idx"][j]),
                )
        elif regime == "rematch_normal":
            corr = collect_correspondence(bundle, X, it=it, matcher_name=matcher_name, matcher_registry=reg)
        elif regime == "frozen_it0_nogate":
            assert corr_it0_frozen is not None
            corr = copy_correspondence(corr_it0_frozen)
        else:  # frozen_it0_gateonly
            assert corr_it0_frozen is not None
            corr = apply_perp_gate_only(corr_it0_frozen, X, mp_g=mp_g, mp_w=mp_w)

        if corr["n_total"] < MIN_CORRESPONDENCES:
            last_it = it
            break

        step = solve_fixed_corr_step(
            X, corr, loss_name=loss_name, f_scale=f_scale, is_fine=is_fine
        )
        gt_aft = _pack_gt_err(step["X_after"], X_gt)
        dtz_cm = float((step["X_after"][2, 3] - X[2, 3]) * 100.0)

        if it == 0:
            it0_rec = {
                "it0_dtz_cm": dtz_cm,
                "it0_tz_cm": gt_aft["gt_tz_cm"],
                "it0_n_res": corr["n_total"],
                "it0_cost_after": step["cost_after"],
            }
        elif it == 1:
            n_new_pids = 0
            n_same_pid_diff_cl = 0
            n_same_pid_diff_pln = 0
            n_pid_int = 0
            for j in range(corr["n_total"]):
                key = (int(corr["win_idx"][j]), int(corr["pid"][j]))
                prev = it0_pid_map.get(key)
                if prev is None:
                    n_new_pids += 1
                else:
                    n_pid_int += 1
                    if int(corr["cid"][j]) != prev[0]:
                        n_same_pid_diff_cl += 1
                    if int(corr["pln_idx"][j]) != prev[1]:
                        n_same_pid_diff_pln += 1
            it1_rec = {
                "it1_dtz_cm": dtz_cm,
                "it1_tz_cm": gt_aft["gt_tz_cm"],
                "it1_n_res": corr["n_total"],
                "it1_pid_intersection": n_pid_int,
                "it1_n_new_pids": n_new_pids,
                "it1_n_same_pid_diff_cluster": n_same_pid_diff_cl,
                "it1_n_same_pid_diff_plane": n_same_pid_diff_pln,
                "it1_cost_after": step["cost_after"],
                "it1_nfev": step["nfev"],
                "it1_opt_status": step["opt_status"],
            }

        X = step["X_after"].copy()
        last_step = step
        last_it = it
        if not step["opt_ok"]:
            break

    gt_final = _pack_gt_err(X, X_gt)
    final_status = "SUCCESS"
    if last_step is None:
        final_status = "INSUFFICIENT_CORRESPONDENCES"
    elif not last_step["opt_ok"]:
        final_status = "OPT_FAIL"
    elif last_step["degenerate"]:
        final_status = "GEOMETRIC_DEGENERACY"

    return {
        "seq": bundle["seq"],
        "cond": bundle["cond"],
        "matcher": matcher_name,
        "loss_method": loss_method,
        "regime": regime,
        "final_c3_t_cm": _rfloat(gt_final["gt_t_cm"], 5),
        "final_c3_tz_cm": _rfloat(gt_final["gt_tz_cm"], 5),
        "final_c3_r_deg": _rfloat(gt_final["gt_r_deg"], 5),
        "final_iter": int(last_it),
        "final_status": final_status,
        "final_deg": int(bool(last_step["degenerate"])) if last_step is not None else 1,
        "it0_dtz_cm": _rfloat(it0_rec.get("it0_dtz_cm", float("nan")), 5),
        "it0_tz_cm": _rfloat(it0_rec.get("it0_tz_cm", float("nan")), 5),
        "it0_n_res": int(it0_rec.get("it0_n_res", 0)),
        "it0_cost_after": _rfloat(it0_rec.get("it0_cost_after", float("nan")), 8),
        "it1_dtz_cm": _rfloat(it1_rec.get("it1_dtz_cm", float("nan")), 5),
        "it1_tz_cm": _rfloat(it1_rec.get("it1_tz_cm", float("nan")), 5),
        "it1_n_res": int(it1_rec.get("it1_n_res", 0)),
        "it1_pid_intersection": int(it1_rec.get("it1_pid_intersection", 0)),
        "it1_n_new_pids": int(it1_rec.get("it1_n_new_pids", 0)),
        "it1_n_same_pid_diff_cluster": int(it1_rec.get("it1_n_same_pid_diff_cluster", 0)),
        "it1_n_same_pid_diff_plane": int(it1_rec.get("it1_n_same_pid_diff_plane", 0)),
        "it1_cost_after": _rfloat(it1_rec.get("it1_cost_after", float("nan")), 8),
        "it1_nfev": int(it1_rec.get("it1_nfev", 0)),
        "it1_opt_status": int(it1_rec.get("it1_opt_status", -99)),
        "cost_after": _rfloat(last_step["cost_after"], 8) if last_step is not None else "",
        "common_cauchy010_cost_after": (
            _rfloat(last_step["common_cauchy010_cost_after"], 8) if last_step is not None else ""
        ),
    }


def run_rematching_analysis(
    bundles: dict[tuple[str, str, str], dict[str, Any]],
    *,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    rows: list[dict[str, Any]] = []
    regimes = ("rematch_normal", "frozen_it0_nogate", "frozen_it0_gateonly")
    for key in DEFAULT_REMATCH_TARGETS:
        bundle = bundles[key]
        matcher_name = key[2]
        for loss_method in ROBUST_METHODS:
            for regime in regimes:
                rows.append(
                    run_rematching_regime(
                        bundle,
                        matcher_name=matcher_name,
                        loss_method=loss_method,
                        regime=regime,
                        matcher_registry=reg,
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# C5: Plane-Group Cost / Gradient / Curvature / 1D-Basin Decomposition
# ---------------------------------------------------------------------------
def find_group_1d_tz_min(
    r0: np.ndarray,
    a_z: np.ndarray,
    loss_name: str,
    f_scale: float,
    *,
    half_width_m: float = 1.0,
    n_grid: int = 401,
) -> dict[str, Any]:
    """Find 1D argmin over delta_tz in [-half_width_m, +half_width_m] of a group's own loss cost."""
    r0 = np.asarray(r0, dtype=np.float64)
    a_z = np.asarray(a_z, dtype=np.float64)
    if len(r0) == 0:
        return {
            "pref_dtz_cm": float("nan"),
            "min_cost": float("nan"),
            "cost_drop": float("nan"),
            "at_bound": False,
        }

    # Check if group has zero sensitivity to tz
    if float(np.max(np.abs(a_z))) < 1e-12:
        c0 = eval_loss_terms(r0, loss_name, f_scale=f_scale)["cost"]
        return {
            "pref_dtz_cm": 0.0,
            "min_cost": c0,
            "cost_drop": 0.0,
            "at_bound": False,
        }

    grid = np.linspace(-half_width_m, half_width_m, n_grid)
    # Vectorized cost evaluation in small chunks to stay cache-friendly
    c_grid = np.empty_like(grid)
    c = 1.0 if loss_name == "linear" else float(f_scale)
    c2 = c * c
    for s in range(0, n_grid, 64):
        dz = grid[s : s + 64]
        r_mat = r0[:, None] + a_z[:, None] * dz[None, :]
        z = (r_mat * r_mat) / c2
        if loss_name == "linear":
            c_grid[s : s + 64] = 0.5 * np.sum(z, axis=0)
        elif loss_name == "cauchy":
            c_grid[s : s + 64] = 0.5 * c2 * np.sum(np.log1p(z), axis=0)
        elif loss_name == "soft_l1":
            c_grid[s : s + 64] = c2 * np.sum(np.sqrt(1.0 + z) - 1.0, axis=0)
        elif loss_name == "huber":
            rho = np.where(z <= 1.0, z, 2.0 * np.sqrt(z) - 1.0)
            c_grid[s : s + 64] = 0.5 * c2 * np.sum(rho, axis=0)
        else:
            raise ValueError(f"Unsupported loss_name={loss_name!r}")

    idx = int(np.argmin(c_grid))
    step = (2.0 * half_width_m) / max(n_grid - 1, 1)
    lo = max(-half_width_m, float(grid[idx] - 2.0 * step))
    hi = min(half_width_m, float(grid[idx] + 2.0 * step))

    def obj(dz_val: float) -> float:
        return eval_loss_terms(r0 + a_z * dz_val, loss_name, f_scale=f_scale)["cost"]

    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    dz_opt = float(res.x)
    c_opt = float(res.fun)
    if float(c_grid[idx]) < c_opt:
        dz_opt = float(grid[idx])
        c_opt = float(c_grid[idx])
    c0 = eval_loss_terms(r0, loss_name, f_scale=f_scale)["cost"]
    at_bound = bool(abs(abs(dz_opt) - half_width_m) < 1e-3)
    return {
        "pref_dtz_cm": dz_opt * 100.0,
        "min_cost": c_opt,
        "cost_drop": c0 - c_opt,
        "at_bound": at_bound,
    }


def decompose_plane_groups(
    corr: dict[str, Any],
    X_eval: np.ndarray,
    *,
    seq: str,
    cond: str,
    matcher_name: str,
    it: int,
    loss_method: str,
    loss_name: str,
    f_scale: float,
    state_label: str,
    legacy_pid_sets: dict[str, set[int]],
    top_k_clusters: int = 5,
    compute_1d_min: bool = True,
) -> list[dict[str, Any]]:
    """Decompose exact cost, grad_z, H_exact_zz, H_irls_zz, w_sum, and 1D tz argmin per group.

    Guarantees exact additivity:
      sum(Ground, Wall_X, Wall_Y) == TOTAL
    """
    R0 = np.asarray(X_eval, dtype=np.float64)[:3, :3]
    t0 = np.asarray(X_eval, dtype=np.float64)[:3, 3]
    P_c = corr["P_c"]
    C_p = corr["C_p"]
    N_p = corr["N_p"]
    G_id = corr["G_id"]
    cid = corr["cid"]
    pid = corr["pid"]

    A, b = compute_coarse_linear_system(P_c, C_p, N_p, R0)
    r = A @ t0 + b
    lt = eval_loss_terms(r, loss_name, f_scale=f_scale)
    a_z = A[:, 2]

    per_cost = lt["per_res_cost"]
    per_gz = lt["d1"] * a_z
    per_hex = lt["d2"] * (a_z * a_z)
    per_hirls = lt["w_irls"] * (a_z * a_z)
    per_w = lt["w_irls"]

    total_cost = float(np.sum(per_cost))
    total_gz = float(np.sum(per_gz))
    total_hex = float(np.sum(per_hex))
    total_hirls = float(np.sum(per_hirls))

    def _row_for_mask(
        group_name: str,
        group_kind: str,
        mask: np.ndarray,
        *,
        cluster_id: int = -1,
        cluster_rank: int = -1,
    ) -> dict[str, Any]:
        n_res = int(np.sum(mask))
        if n_res == 0:
            return {
                "seq": seq,
                "cond": cond,
                "matcher": matcher_name,
                "iter": int(it),
                "stage": f"{'Fine' if it >= FINE_START_IT else 'Coarse'}_it{it}",
                "loss_method": loss_method,
                "loss_name": loss_name,
                "f_scale": float(f_scale),
                "state_label": state_label,
                "eval_tz_cm": _rfloat(float(t0[2]) * 100.0, 5),
                "group_kind": group_kind,
                "group_name": group_name,
                "cluster_id": cluster_id,
                "cluster_rank": cluster_rank,
                "n_res": 0,
                "cost": 0.0,
                "grad_z": 0.0,
                "H_exact_zz": 0.0,
                "H_irls_zz": 0.0,
                "w_sum": 0.0,
                "signed_res_med_cm": "",
                "local_min_pref_tz_cm": "",
                "local_min_abs_tz_cm": "",
                "local_min_cost_drop": "",
                "local_min_at_bound": 0,
            }
        cost_g = float(np.sum(per_cost[mask]))
        gz_g = float(np.sum(per_gz[mask]))
        hex_g = float(np.sum(per_hex[mask]))
        hirls_g = float(np.sum(per_hirls[mask]))
        w_g = float(np.sum(per_w[mask]))
        rmed_cm = float(np.median(r[mask])) * 100.0
        if compute_1d_min:
            m1d = find_group_1d_tz_min(r[mask], a_z[mask], loss_name, f_scale, half_width_m=1.0)
            pref_cm = m1d["pref_dtz_cm"]
            abs_cm = float(t0[2]) * 100.0 + pref_cm
            drop = m1d["cost_drop"]
            at_bnd = int(bool(m1d["at_bound"]))
        else:
            pref_cm = float("nan")
            abs_cm = float("nan")
            drop = float("nan")
            at_bnd = 0
        return {
            "seq": seq,
            "cond": cond,
            "matcher": matcher_name,
            "iter": int(it),
            "stage": f"{'Fine' if it >= FINE_START_IT else 'Coarse'}_it{it}",
            "loss_method": loss_method,
            "loss_name": loss_name,
            "f_scale": float(f_scale),
            "state_label": state_label,
            "eval_tz_cm": _rfloat(float(t0[2]) * 100.0, 5),
            "group_kind": group_kind,
            "group_name": group_name,
            "cluster_id": cluster_id,
            "cluster_rank": cluster_rank,
            "n_res": n_res,
            "cost": cost_g,
            "grad_z": gz_g,
            "H_exact_zz": hex_g,
            "H_irls_zz": hirls_g,
            "w_sum": w_g,
            "signed_res_med_cm": _rfloat(rmed_cm, 5),
            "local_min_pref_tz_cm": _rfloat(pref_cm, 5),
            "local_min_abs_tz_cm": _rfloat(abs_cm, 5),
            "local_min_cost_drop": _rfloat(drop, 8),
            "local_min_at_bound": at_bnd,
        }

    out: list[dict[str, Any]] = []
    # Partition rows (exact additivity)
    part_cost = 0.0
    part_gz = 0.0
    part_hex = 0.0
    part_hirls = 0.0
    for gid in (0, 1, 2):
        row = _row_for_mask(GROUP_LABELS[gid], "partition", G_id == gid)
        out.append(row)
        part_cost += float(row["cost"])
        part_gz += float(row["grad_z"])
        part_hex += float(row["H_exact_zz"])
        part_hirls += float(row["H_irls_zz"])

    # Exact additivity check on semantic partition
    assert abs(part_cost - total_cost) <= max(1e-10, 1e-12 * max(1.0, abs(total_cost)))
    assert abs(part_gz - total_gz) <= max(1e-10, 1e-12 * max(1.0, abs(total_gz)))
    assert abs(part_hex - total_hex) <= max(1e-10, 1e-12 * max(1.0, abs(total_hex)))
    assert abs(part_hirls - total_hirls) <= max(1e-10, 1e-12 * max(1.0, abs(total_hirls)))

    # TOTAL row
    all_mask = np.ones(len(r), dtype=bool)
    out.append(_row_for_mask("TOTAL", "total", all_mask))

    # Legacy EXP-107 Wall_X clusters (matched by PID set)
    for lname in ("legacy_cid7", "legacy_cid63"):
        pset = legacy_pid_sets.get(lname, set())
        lmask = np.isin(pid, list(pset)) if pset else np.zeros(len(r), dtype=bool)
        out.append(_row_for_mask(lname, "legacy_pid_set", lmask))

    # Top-K physical clusters by |grad_z|
    uniq_cids = np.unique(cid)
    cl_scores = [(abs(float(np.sum(per_gz[cid == c]))), int(c)) for c in uniq_cids]
    cl_scores.sort(key=lambda x: (-x[0], x[1]))
    for rank, (_, c_id) in enumerate(cl_scores[:top_k_clusters], start=1):
        out.append(
            _row_for_mask(
                f"cluster_{c_id}",
                "top_cluster",
                cid == c_id,
                cluster_id=c_id,
                cluster_rank=rank,
            )
        )
    return out


def run_plane_group_cost_analysis(
    bundles: dict[tuple[str, str, str], dict[str, Any]],
    *,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    legacy_pids = load_legacy_exp107_pid_sets()
    rows: list[dict[str, Any]] = []

    for key in DEFAULT_REMATCH_TARGETS:
        seq, cond, matcher_name = key
        bundle = bundles[key]
        for loss_method in ROBUST_METHODS:
            for target_it in (0, 1):
                st = replay_up_to_iter(
                    bundle,
                    matcher_name=matcher_name,
                    loss_method=loss_method,
                    target_it=target_it,
                    matcher_registry=reg,
                )
                loss_name, f_scale = get_iter_loss_and_scale(loss_method, target_it)
                rows.extend(
                    decompose_plane_groups(
                        st["corr"],
                        st["X_before"],
                        seq=seq,
                        cond=cond,
                        matcher_name=matcher_name,
                        it=target_it,
                        loss_method=loss_method,
                        loss_name=loss_name,
                        f_scale=f_scale,
                        state_label="X_before",
                        legacy_pid_sets=legacy_pids,
                    )
                )
                # For R0_BASELINE, also decompose at X_after (with same fixed correspondence)
                if loss_method == "R0_BASELINE":
                    step = solve_fixed_corr_step(
                        st["X_before"].copy(),
                        copy_correspondence(st["corr"]),
                        loss_name=loss_name,
                        f_scale=f_scale,
                        is_fine=False,
                    )
                    rows.extend(
                        decompose_plane_groups(
                            st["corr"],
                            step["X_after"],
                            seq=seq,
                            cond=cond,
                            matcher_name=matcher_name,
                            it=target_it,
                            loss_method=loss_method,
                            loss_name=loss_name,
                            f_scale=f_scale,
                            state_label="X_after",
                            legacy_pid_sets=legacy_pids,
                        )
                    )
    return rows


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="EXP-111 Agent C: Crossover, tz-swap, GN-vs-TRF, rematching isolation, and group basin analysis."
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--tz-swap-all-losses",
        action="store_true",
        help="Evaluate tz-only swap under R0..R4 instead of R0_BASELINE only.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[EXP-111 C] Loading Seq 04 cached bundles...", flush=True)
    reg = get_matcher_registry()
    bundles: dict[tuple[str, str, str], dict[str, Any]] = {}
    for seq, cond, matcher in DEFAULT_REMATCH_TARGETS:
        bundles[(seq, cond, matcher)] = load_exp111_bundle(seq, cond, matcher, attach_dt=False)

    print("[EXP-111 C] Running C1 (2x2 crossover) + C2 (tz-swap) + C3 (GN vs TRF)...", flush=True)
    crossover_rows, cross_meta = run_crossover_and_tz_swap(
        bundles[("04", "E2_PGO_WIN", "M0_LEGACY")],
        bundles[("04", "E2_PGO_WIN", "M3_FINITE_PATCH")],
        bundles[("04", "E3_PGO_SEG", "M0_LEGACY")],
        tz_swap_all_losses=bool(args.tz_swap_all_losses),
        matcher_registry=reg,
    )
    _write_csv(out_dir / "crossover_analysis.csv", crossover_rows)

    print("[EXP-111 C] Running C4 (rematching isolation)...", flush=True)
    rematch_rows = run_rematching_analysis(bundles, matcher_registry=reg)
    _write_csv(out_dir / "rematching_analysis.csv", rematch_rows)

    print("[EXP-111 C] Running C5 (plane-group cost/grad/curvature/1D-basin)...", flush=True)
    group_rows = run_plane_group_cost_analysis(bundles, matcher_registry=reg)
    _write_csv(out_dir / "plane_group_cost.csv", group_rows)

    elapsed_s = time.perf_counter() - t0
    meta = {
        "config_hash": get_config_hash(),
        "elapsed_s": round(elapsed_s, 3),
        "n_crossover_rows": len(crossover_rows),
        "n_rematching_rows": len(rematch_rows),
        "n_plane_group_rows": len(group_rows),
        "tz_swap_all_losses": bool(args.tz_swap_all_losses),
        "crossover_meta": cross_meta,
        "outputs": {
            "crossover_analysis_csv": str(out_dir / "crossover_analysis.csv"),
            "rematching_analysis_csv": str(out_dir / "rematching_analysis.csv"),
            "plane_group_cost_csv": str(out_dir / "plane_group_cost.csv"),
        },
    }
    (out_dir / "crossover_basin_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[EXP-111 C] Done in {elapsed_s:.2f}s | "
        f"crossover={len(crossover_rows)} rematch={len(rematch_rows)} groups={len(group_rows)} | "
        f"K00_pass={cross_meta['exp110_replay_check']['k00_pass']} "
        f"K33_pass={cross_meta['exp110_replay_check']['k33_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
