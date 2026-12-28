#!/usr/bin/env python3
"""SPADE-EXP-111: Robust surface optimization solver and observability guard.

Implements:
  - compute_robust_observability(...): D1-consistent DegGuard weighted by the
    active robust loss IRLS weight w_i = L'(r_i)/r_i (1.0 at r_i = 0).
    Bit-for-bit parity with exp101_cluster_guard.evaluate_cluster_observability(..., mode="B0")
    when loss_name="cauchy", f_scale=0.10.
  - solve_p2plane_robust(...): Two-stage point-to-plane registration solver
    supporting R0..R4 Coarse robust schedules with fixed Cauchy(0.10 m) Fine stage,
    optional V_obs override for B4 guard isolation, and optional frozen-correspondence
    mode (from it0) for C4 rematching isolation.
  - run_guard_isolation_diagnostic(...) & CLI (--guard-isolation): B4 fixed-state
    comparison of shared R0 V_obs vs loss-specific V_obs across R0..R4 on Coarse_it0..2.

GT is strictly post-hoc only (never passed to candidate prep, matchers, DegGuard, or solver).
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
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
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import REJECTION_KEYS, get_matcher_registry, prepare_window_candidates
from exp111_common import (
    EIG_THRESH,
    FINE_START_IT,
    LOSS_CONFIGS,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    MIN_CORRESPONDENCES,
    OUT_DIR,
    RADII,
    ROBUST_METHODS,
    ROT_EIG_THRESH,
    compute_coarse_linear_system,
    compute_coarse_matrices,
    eval_loss_terms,
    get_iter_loss_and_scale,
    load_exp111_bundle,
)

DEFAULT_RCOND: float = 1e-9

DEFAULT_GUARD_CASES: tuple[tuple[str, str, str], ...] = (
    ("01", "E2_PGO_WIN", "M0_LEGACY"),
    ("02", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M0_LEGACY"),
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"),
    ("04", "E3_PGO_SEG", "M0_LEGACY"),
    ("06", "E2_PGO_WIN", "M0_LEGACY"),
    ("07", "E2_PGO_WIN", "M0_LEGACY"),
)


def _sym3(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _pack_eval_local(X: np.ndarray, X_gt: np.ndarray) -> dict[str, float]:
    dt = (X[:3, 3] - X_gt[:3, 3]) * 100.0
    dR = X[:3, :3] @ X_gt[:3, :3].T
    ang = math.degrees(math.acos(float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))))
    return {
        "t_cm": float(np.linalg.norm(dt)),
        "r_deg": float(ang),
        "tx_cm": float(dt[0]),
        "ty_cm": float(dt[1]),
        "tz_cm": float(dt[2]),
    }


def _safe_stat(arrs: list[np.ndarray], fn: Callable[[np.ndarray], Any], *, ndigits: int = 4) -> float:
    if not arrs:
        return float("nan")
    cat = np.concatenate(arrs)
    fin = cat[np.isfinite(cat)]
    if len(fin) == 0:
        return float("nan")
    return round(float(fn(fin)), ndigits)


def _outside_hull_pct(arrs: list[np.ndarray]) -> float:
    if not arrs:
        return float("nan")
    cat = np.concatenate(arrs)
    fin = cat[np.isfinite(cat)]
    if len(fin) == 0:
        return float("nan")
    return round(100.0 * float(np.mean(fin > 0.0)), 2)


def _compute_cluster_dom(
    U_c: np.ndarray,
    w_eff: np.ndarray,
    cid_a: np.ndarray,
    v_weak: np.ndarray,
) -> float:
    """Max fraction of weighted H_tt information along v_weak held by a single cluster."""
    if len(cid_a) == 0:
        return float("nan")
    proj = U_c @ v_weak
    contrib = np.maximum(w_eff * proj * proj, 0.0)
    tot = float(np.sum(contrib))
    if tot <= 1e-15:
        return float("nan")
    _, inv = np.unique(cid_a, return_inverse=True)
    per_cl = np.bincount(inv, weights=contrib)
    return float(np.max(per_cl) / tot)


def compute_robust_observability(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    G_group: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    *,
    loss_name: str,
    f_scale: float = 0.10,
    eig_thresh: float = EIG_THRESH,
    rot_eig_thresh: float = ROT_EIG_THRESH,
    rcond: float = DEFAULT_RCOND,
    is_fine: bool = False,
) -> dict[str, Any]:
    """Compute exact D1-consistent DegGuard using active loss IRLS weights.

    For loss_name="cauchy", f_scale=0.10, matches
    exp101_cluster_guard.evaluate_cluster_observability(..., mode="B0") bit-for-bit
    (max |eig_diff| < 1e-12).
    """
    P_c = np.asarray(P_c, dtype=np.float64)
    C_p = np.asarray(C_p, dtype=np.float64)
    N_p = np.asarray(N_p, dtype=np.float64)
    _ = G_group  # Accepted for signature parity with exp101_cluster_guard
    R0 = np.asarray(R0, dtype=np.float64)
    t0 = np.asarray(t0, dtype=np.float64)

    n_pts = P_c.shape[0]
    if n_pts == 0:
        z3 = np.zeros((3, 3), dtype=np.float64)
        e3 = np.zeros(3, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        return {
            "H_tt": z3.copy(),
            "H_RR": z3.copy(),
            "H_Rt": z3.copy(),
            "H_tm": z3.copy(),
            "S": z3.copy(),
            "eig_tt": e3.copy(),
            "vec_tt": eye3.copy(),
            "eig_tm": e3.copy(),
            "vec_tm": eye3.copy(),
            "eig_rr": e3.copy(),
            "vec_rr": eye3.copy(),
            "obs_dim": 0,
            "obs_dim_d1": 0,
            "V_obs": np.zeros((3, 0), dtype=np.float64),
            "rot_ok": False,
            "schur_deg": True,
            "degenerate": True,
            "b0_is_deg": True,
            "target_name": "S" if is_fine else "H_tt",
            "w_sum": 0.0,
            "n_eff_proxy": 0.0,
            "outlier_tail_share": 0.0,
            "weighted_jac_rank": 0,
            "r0": np.empty(0, dtype=np.float64),
            "w_eff": np.empty(0, dtype=np.float64),
            "weak_vec": eye3[:, 0].copy(),
        }

    q = P_c - t0
    pl0 = q @ R0
    r0 = np.einsum("ij,ij->i", pl0 - C_p, N_p)
    lt = eval_loss_terms(r0, loss_name, f_scale=f_scale)
    # Match exp101_cluster_guard B0's exact floating-point expression order for Cauchy
    # to avoid 1e-16 ULP drift in eigh/V_obs propagating into ill-conditioned DT6 basins.
    w_eff = (1.0 / (1.0 + (r0 / f_scale) ** 2)) if loss_name == "cauchy" else lt["w_irls"]

    U_c = N_p @ R0.T
    J_R = -np.cross(q, U_c)
    J_t = -U_c

    H_tt = _sym3((U_c * w_eff[:, None]).T @ U_c)
    H_RR = _sym3((J_R * w_eff[:, None]).T @ J_R)
    H_Rt = (J_R * w_eff[:, None]).T @ J_t

    H_RR_pinv = np.linalg.pinv(H_RR, rcond=rcond)
    H_tm = _sym3(H_tt - H_Rt.T @ H_RR_pinv @ H_Rt)

    eig_tt, vec_tt = np.linalg.eigh(H_tt)
    eig_tm, vec_tm = np.linalg.eigh(H_tm)
    eig_rr, vec_rr = np.linalg.eigh(H_RR)

    rot_ok = bool(float(eig_rr[0]) >= rot_eig_thresh)
    schur_deg = bool((float(eig_tm[0]) < eig_thresh) or (not rot_ok))

    if is_fine:
        target_name = "S"
        target_eigs, target_vecs = eig_tm, vec_tm
    else:
        target_name = "H_tt"
        target_eigs, target_vecs = eig_tt, vec_tt

    obs_dim_d1 = int(np.sum(eig_tt >= eig_thresh))
    obs_mask = target_eigs >= eig_thresh
    obs_dim = int(np.sum(obs_mask))
    V_obs = target_vecs[:, obs_mask]
    b0_is_deg = bool((obs_dim_d1 < 3) or (is_fine and schur_deg))
    is_degenerate = bool((obs_dim < 3) or (is_fine and schur_deg))

    w_sum = float(np.sum(w_eff))
    w_sq_sum = float(np.sum(w_eff * w_eff))
    n_eff_proxy = float((w_sum * w_sum) / w_sq_sum) if w_sq_sum > 1e-30 else 0.0
    if loss_name == "linear":
        outlier_tail_share = 0.0
    elif w_sum > 1e-30:
        outlier_tail_share = float(np.sum(w_eff[np.abs(r0) > float(f_scale)]) / w_sum)
    else:
        outlier_tail_share = 0.0

    sqrt_w = np.sqrt(np.maximum(w_eff, 0.0))
    if is_fine:
        J_w = np.hstack([J_R, J_t]) * sqrt_w[:, None]
    else:
        J_w = J_t * sqrt_w[:, None]
    weighted_jac_rank = int(np.linalg.matrix_rank(J_w))

    return {
        "H_tt": H_tt,
        "H_RR": H_RR,
        "H_Rt": H_Rt,
        "H_tm": H_tm,
        "S": H_tm,
        "eig_tt": eig_tt,
        "vec_tt": vec_tt,
        "eig_tm": eig_tm,
        "vec_tm": vec_tm,
        "eig_rr": eig_rr,
        "vec_rr": vec_rr,
        "obs_dim": obs_dim,
        "obs_dim_d1": obs_dim_d1,
        "V_obs": V_obs,
        "rot_ok": rot_ok,
        "schur_deg": schur_deg,
        "degenerate": is_degenerate,
        "b0_is_deg": b0_is_deg,
        "target_name": target_name,
        "w_sum": w_sum,
        "n_eff_proxy": n_eff_proxy,
        "outlier_tail_share": outlier_tail_share,
        "weighted_jac_rank": weighted_jac_rank,
        "r0": r0,
        "w_eff": w_eff,
        "weak_vec": target_vecs[:, 0].copy(),
    }


def _solve_coarse_subspace_step(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    V_obs: np.ndarray,
    *,
    loss_name: str,
    f_scale: float,
    max_nfev: int = 60,
    ftol: float = 1e-9,
    xtol: float = 1e-9,
) -> dict[str, Any]:
    """Solve one fixed-rotation Coarse subspace translation step via SciPy least_squares."""
    obs_dim_opt = int(V_obs.shape[1])
    if obs_dim_opt == 0:
        r0 = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
        cost0 = float(eval_loss_terms(r0, loss_name, f_scale=f_scale)["cost"])
        return {
            "dt": np.zeros(3, dtype=np.float64),
            "t_prop": t0.copy(),
            "opt_ok": False,
            "opt_status": -1,
            "opt_nfev": 0,
            "opt_optimality": float("nan"),
            "cost_after": cost0,
        }

    U_c = N_p @ R0.T
    const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
    U_sub = U_c @ V_obs
    r_base = const_term - U_c @ t0

    def fun_sub(beta: np.ndarray) -> np.ndarray:
        return r_base - U_sub @ beta

    res = least_squares(
        fun_sub,
        np.zeros(obs_dim_opt),
        method="trf",
        loss=loss_name,
        f_scale=f_scale,
        x_scale="jac",
        max_nfev=max_nfev,
        ftol=ftol,
        xtol=xtol,
    )
    dt = V_obs @ res.x
    t_prop = t0 + dt
    opt_ok = bool(res.success) and bool(np.all(np.isfinite(t_prop)))
    r_after = np.einsum("ij,ij->i", (P_c - t_prop) @ R0 - C_p, N_p) if opt_ok else r_base
    cost_after = float(eval_loss_terms(r_after, loss_name, f_scale=f_scale)["cost"])
    return {
        "dt": dt,
        "t_prop": t_prop,
        "opt_ok": opt_ok,
        "opt_status": int(res.status),
        "opt_nfev": int(res.nfev),
        "opt_optimality": float(res.optimality) if np.isfinite(res.optimality) else float("nan"),
        "cost_after": cost_after,
    }


def _collect_iter_correspondences(
    X: np.ndarray,
    seg_items: list[dict[str, Any]],
    cl_ids_per_win: list[np.ndarray],
    match_fn: Callable[..., dict[str, Any]],
    *,
    it: int,
    rad: float,
    mp_g: float,
    mp_w: float,
    is_fine: bool,
    use_m3: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any], float, float]:
    """Run candidate preparation and matcher across all windows for one outer iteration."""
    all_pc: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_grp: list[np.ndarray] = []
    all_cid: list[np.ndarray] = []
    all_pid: list[np.ndarray] = []

    n_pts_tot = 0
    n_in_rad_tot = 0
    n_ang_ok_tot = 0
    n_valid_any_tot = 0
    n_pre_m3_tot = 0
    n_m3_rem_tot = 0
    n_final_tot = 0
    n_hull_fb_tot = 0
    n_obs_fb_tot = 0
    n_signed_ray_tot = 0
    n_unsigned_ray_tot = 0
    n_disagree_tot = 0
    rej_tot = {k: 0 for k in REJECTION_KEYS}

    sel_ranks_l: list[np.ndarray] = []
    cdists_l: list[np.ndarray] = []
    pdists_l: list[np.ndarray] = []
    ptdists_l: list[np.ndarray] = []
    hdists_l: list[np.ndarray] = []
    ncos_l: list[np.ndarray] = []
    arcos_l: list[np.ndarray] = []
    ors_l: list[np.ndarray] = []

    t_cand_it = 0.0
    t_match_it = 0.0

    for wi, item in enumerate(seg_items):
        if item.get("tree") is None or len(item["sfm_c"]) == 0:
            continue
        tc0 = time.perf_counter()
        cand = prepare_window_candidates(
            item,
            X,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
        )
        t_cand_it += time.perf_counter() - tc0

        tm0 = time.perf_counter()
        mres = match_fn(
            item,
            X,
            it=it,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
            use_m3=use_m3,
            cand=cand,
        )
        t_match_it += time.perf_counter() - tm0

        st = mres.get("stats", {})
        n_pts_tot += int(st.get("n_pts", cand["n_pts"]))
        n_in_rad_tot += int(st.get("n_in_rad", 0))
        n_ang_ok_tot += int(st.get("n_ang_ok", 0))
        n_valid_any_tot += int(st.get("n_valid_any", 0))
        n_pre_m3_tot += int(st.get("n_pre_m3", 0))
        n_m3_rem_tot += int(st.get("n_m3_removed", 0))
        n_final_tot += int(st.get("n_final", len(mres["sel_pts"])))
        n_hull_fb_tot += int(st.get("n_hull_fallback", 0))
        n_obs_fb_tot += int(st.get("n_obs_ray_fallback", 0))
        n_signed_ray_tot += int(st.get("n_signed_ray_checks", 0))
        n_unsigned_ray_tot += int(st.get("n_unsigned_ray_checks", 0))
        n_disagree_tot += int(st.get("n_anchor_vs_obs_disagree", 0))
        rc = st.get("rejection_counts", {})
        for rk in REJECTION_KEYS:
            rej_tot[rk] += int(rc.get(rk, 0))

        sp = np.asarray(mres["sel_pts"], dtype=np.int64)
        if len(sp) > 0:
            plidx = np.asarray(mres["sel_pln"], dtype=np.int64)
            all_pc.append(np.asarray(item["sfm_c"], dtype=np.float64)[sp])
            all_c.append(np.asarray(item["plane_c"], dtype=np.float64)[plidx])
            all_n.append(np.asarray(item["plane_n"], dtype=np.float64)[plidx])
            all_grp.append(np.asarray(item["plane_grp"], dtype=np.int64)[plidx])
            all_cid.append(np.asarray(cl_ids_per_win[wi], dtype=np.int64)[plidx])
            if "sel_pid" in mres:
                all_pid.append(np.asarray(mres["sel_pid"], dtype=np.int64))
            elif "sfm_pid" in item:
                all_pid.append(np.asarray(item["sfm_pid"], dtype=np.int64)[sp])
            else:
                all_pid.append(sp.copy())

            sel_ranks_l.append(np.asarray(mres["sel_rank"], dtype=np.float64))
            cdists_l.append(np.asarray(mres["centroid_dist"], dtype=np.float64))
            pdists_l.append(np.asarray(mres["perp_dist"], dtype=np.float64))
            ptdists_l.append(np.asarray(mres["patch_dist"], dtype=np.float64))
            hdists_l.append(np.asarray(mres["hull_dist"], dtype=np.float64))
            ncos_l.append(np.asarray(mres["normal_cos"], dtype=np.float64))
            arcos_l.append(np.asarray(mres["anchor_ray_cos"], dtype=np.float64))
            ors_l.append(np.asarray(mres["obs_ray_score"], dtype=np.float64))

    if all_pc:
        corr = {
            "P_c": np.vstack(all_pc),
            "C_p": np.vstack(all_c),
            "N_p": np.vstack(all_n),
            "G_id": np.concatenate(all_grp),
            "cid_a": np.concatenate(all_cid),
            "pid_a": np.concatenate(all_pid),
        }
    else:
        empty_f3 = np.empty((0, 3), dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        corr = {
            "P_c": empty_f3,
            "C_p": empty_f3.copy(),
            "N_p": empty_f3.copy(),
            "G_id": empty_i,
            "cid_a": empty_i.copy(),
            "pid_a": empty_i.copy(),
        }

    stats_row = {
        "n_pts": n_pts_tot,
        "n_in_rad": n_in_rad_tot,
        "n_ang_ok": n_ang_ok_tot,
        "n_valid_any": n_valid_any_tot,
        "n_pre_m3": n_pre_m3_tot,
        "n_m3_removed": n_m3_rem_tot,
        "n_final": n_final_tot,
        "n_hull_fallback": n_hull_fb_tot,
        "n_obs_ray_fallback": n_obs_fb_tot,
        "n_signed_ray_checks": n_signed_ray_tot,
        "n_unsigned_ray_checks": n_unsigned_ray_tot,
        "n_anchor_vs_obs_disagree": n_disagree_tot,
        "sel_rank_mean": _safe_stat(sel_ranks_l, np.mean),
        "sel_rank_med": _safe_stat(sel_ranks_l, np.median),
        "centroid_dist_mean": _safe_stat(cdists_l, np.mean),
        "centroid_dist_med": _safe_stat(cdists_l, np.median),
        "perp_dist_mean": _safe_stat(pdists_l, np.mean),
        "perp_dist_med": _safe_stat(pdists_l, np.median),
        "patch_dist_mean": _safe_stat(ptdists_l, np.mean),
        "patch_dist_med": _safe_stat(ptdists_l, np.median),
        "hull_dist_mean": _safe_stat(hdists_l, np.mean),
        "hull_dist_med": _safe_stat(hdists_l, np.median),
        "outside_hull_pct": _outside_hull_pct(hdists_l),
        "normal_cos_mean": _safe_stat(ncos_l, np.mean),
        "normal_cos_med": _safe_stat(ncos_l, np.median),
        "anchor_ray_cos_mean": _safe_stat(arcos_l, np.mean),
        "anchor_ray_cos_med": _safe_stat(arcos_l, np.median),
        "obs_ray_score_mean": _safe_stat(ors_l, np.mean),
        "obs_ray_score_med": _safe_stat(ors_l, np.median),
        **{f"rej_{k}": rej_tot[k] for k in REJECTION_KEYS},
    }
    return corr, stats_row, t_cand_it, t_match_it


def solve_p2plane_robust(
    X_init: np.ndarray,
    seg_items: list[dict[str, Any]],
    cl_ids_per_win: list[np.ndarray],
    *,
    robust_method: str = "R0_BASELINE",
    matcher: str = "M0_LEGACY",
    X_gt: np.ndarray | None = None,
    override_V_obs_by_it: dict[int, np.ndarray] | None = None,
    freeze_correspondence_from_it0: bool = False,
    frozen_corr_apply_gates: bool = False,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run SPADE-EXP-111 two-stage point-to-plane solver with selectable robust loss schedule.

    - Coarse (it=0..2): dispatches (loss_name, f_scale) via exp111_common.get_iter_loss_and_scale.
    - Fine (it=3..5): fixed Cauchy(f_scale=0.10 m) for all R0..R4.
    - GT (X_gt) is strictly post-hoc only.
    """
    if robust_method not in LOSS_CONFIGS:
        raise ValueError(f"Unknown robust_method={robust_method!r}; available={sorted(LOSS_CONFIGS.keys())}")
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    if matcher not in reg:
        raise ValueError(f"Unknown matcher={matcher!r}; available={sorted(reg.keys())}")
    match_fn = reg[matcher]

    X = np.asarray(X_init, dtype=np.float64).copy()
    iter_trace: list[dict[str, Any]] = []
    obs_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    pid_sets: dict[int, set[int]] = {}
    frozen_corr: dict[str, np.ndarray] | None = None

    t_cand_tot = 0.0
    t_match_tot = 0.0
    t_opt_tot = 0.0
    t_wall0 = time.perf_counter()

    last_diag: dict[str, Any] = {
        "status": "INSUFFICIENT_CORRESPONDENCES",
        "iteration": -1,
        "n_total": 0,
        "obs_dim": 0,
        "degenerate": True,
        "used_6dof": False,
        "opt_success": False,
    }

    for it in range(len(RADII)):
        rad = float(RADII[it])
        mp_g = float(MAX_PERP_GND[it])
        mp_w = float(MAX_PERP_WALL[it])
        is_fine = it >= FINE_START_IT
        use_m3 = is_fine
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"
        loss_name, f_scale = get_iter_loss_and_scale(robust_method, it)

        if freeze_correspondence_from_it0 and it >= 1 and frozen_corr is not None:
            t_cand_it = 0.0
            t_match_it = 0.0
            P_c = frozen_corr["P_c"]
            C_p = frozen_corr["C_p"]
            N_p = frozen_corr["N_p"]
            G_id = frozen_corr["G_id"]
            cid_a = frozen_corr["cid_a"]
            pid_a = frozen_corr["pid_a"]
            n_frozen_pre = int(len(P_c))
            if frozen_corr_apply_gates and n_frozen_pre > 0:
                r_cur = np.einsum("ij,ij->i", (P_c - X[:3, 3]) @ X[:3, :3] - C_p, N_p)
                thresh = np.where(G_id == 0, mp_g, mp_w)
                keep = np.abs(r_cur) <= thresh
                P_c = P_c[keep]
                C_p = C_p[keep]
                N_p = N_p[keep]
                G_id = G_id[keep]
                cid_a = cid_a[keep]
                pid_a = pid_a[keep]
            n_total = int(len(P_c))
            stats_row = {
                "n_pts": n_frozen_pre,
                "n_in_rad": n_frozen_pre,
                "n_ang_ok": n_frozen_pre,
                "n_valid_any": n_frozen_pre,
                "n_pre_m3": n_total,
                "n_m3_removed": 0,
                "n_final": n_total,
                "n_hull_fallback": 0,
                "n_obs_ray_fallback": 0,
                "n_signed_ray_checks": 0,
                "n_unsigned_ray_checks": 0,
                "n_anchor_vs_obs_disagree": 0,
                "sel_rank_mean": float("nan"),
                "sel_rank_med": float("nan"),
                "centroid_dist_mean": float("nan"),
                "centroid_dist_med": float("nan"),
                "perp_dist_mean": float("nan"),
                "perp_dist_med": float("nan"),
                "patch_dist_mean": float("nan"),
                "patch_dist_med": float("nan"),
                "hull_dist_mean": float("nan"),
                "hull_dist_med": float("nan"),
                "outside_hull_pct": float("nan"),
                "normal_cos_mean": float("nan"),
                "normal_cos_med": float("nan"),
                "anchor_ray_cos_mean": float("nan"),
                "anchor_ray_cos_med": float("nan"),
                "obs_ray_score_mean": float("nan"),
                "obs_ray_score_med": float("nan"),
                **{f"rej_{k}": (n_frozen_pre - n_total if k == "perp_gate_fail" else 0) for k in REJECTION_KEYS},
            }
        else:
            corr, stats_row, t_cand_it, t_match_it = _collect_iter_correspondences(
                X,
                seg_items,
                cl_ids_per_win,
                match_fn,
                it=it,
                rad=rad,
                mp_g=mp_g,
                mp_w=mp_w,
                is_fine=is_fine,
                use_m3=use_m3,
            )
            P_c = corr["P_c"]
            C_p = corr["C_p"]
            N_p = corr["N_p"]
            G_id = corr["G_id"]
            cid_a = corr["cid_a"]
            pid_a = corr["pid_a"]
            n_total = int(len(P_c))
            if freeze_correspondence_from_it0 and it == 0:
                frozen_corr = {
                    "P_c": P_c.copy(),
                    "C_p": C_p.copy(),
                    "N_p": N_p.copy(),
                    "G_id": G_id.copy(),
                    "cid_a": cid_a.copy(),
                    "pid_a": pid_a.copy(),
                }

        t_cand_tot += t_cand_it
        t_match_tot += t_match_it

        pid_set = set(int(p) for p in pid_a.tolist()) if n_total > 0 else set()
        pid_sets[it] = pid_set
        n_uniq_pid = int(len(pid_set))

        corr_row = {
            "robust_method": robust_method,
            "matcher": matcher,
            "iter": it,
            "stage": stage,
            "loss_family": loss_name,
            "f_scale": float(f_scale),
            "frozen": int(freeze_correspondence_from_it0 and it >= 1),
            "frozen_gated": int(freeze_correspondence_from_it0 and it >= 1 and frozen_corr_apply_gates),
            "n_uniq_pid": n_uniq_pid,
            **stats_row,
        }
        corr_rows.append(corr_row)

        if n_total < MIN_CORRESPONDENCES:
            last_diag = {
                "status": "INSUFFICIENT_CORRESPONDENCES",
                "iteration": it,
                "n_total": n_total,
                "obs_dim": 0,
                "degenerate": True,
                "used_6dof": False,
                "opt_success": False,
            }
            break

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        U_c = N_p @ R0.T
        r0 = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
        lt0 = eval_loss_terms(r0, loss_name, f_scale=f_scale)
        cost_before = float(lt0["cost"])
        cauchy010_cost_before = float(eval_loss_terms(r0, "cauchy", f_scale=0.10)["cost"])

        # D1-consistent DegGuard weighted by active robust loss IRLS weight
        info = compute_robust_observability(
            P_c,
            C_p,
            N_p,
            cid_a,
            R0,
            t0,
            loss_name=loss_name,
            f_scale=f_scale,
            eig_thresh=EIG_THRESH,
            rot_eig_thresh=ROT_EIG_THRESH,
            rcond=DEFAULT_RCOND,
            is_fine=is_fine,
        )

        # Exact Coarse Hessian / gradient norm (NaN for eig_exact in Fine)
        if not is_fine:
            A_lin, b_lin = compute_coarse_linear_system(P_c, C_p, N_p, R0)
            cm = compute_coarse_matrices(A_lin, b_lin, t0, loss_name, f_scale=f_scale)
            eig_exact = cm["eig_exact"]
            grad_norm = float(cm["grad_norm"])
        else:
            eig_exact = np.array([float("nan"), float("nan"), float("nan")], dtype=np.float64)
            q0 = P_c - t0
            J_R0 = -np.cross(q0, U_c)
            J_t0 = -U_c
            d1_0 = lt0["d1"]
            g_6 = np.concatenate([J_R0.T @ d1_0, J_t0.T @ d1_0])
            grad_norm = float(np.linalg.norm(g_6))

        obs_dim = int(info["obs_dim"])
        obs_dim_d1 = int(info["obs_dim_d1"])
        rot_ok = bool(info["rot_ok"])
        schur_deg = bool(info["schur_deg"])
        b0_is_deg = bool(info["b0_is_deg"])
        is_degenerate = bool(info["degenerate"])
        weak_vec = info["weak_vec"]
        cluster_dom = _compute_cluster_dom(U_c, info["w_eff"], cid_a, weak_vec)

        if override_V_obs_by_it is not None and it in override_V_obs_by_it:
            V_obs = np.asarray(override_V_obs_by_it[it], dtype=np.float64)
            if V_obs.ndim != 2 or V_obs.shape[0] != 3 or V_obs.shape[1] > 3:
                raise ValueError(f"Invalid override_V_obs_by_it[{it}] shape={V_obs.shape}")
            obs_dim_opt = int(V_obs.shape[1])
            vobs_overridden = True
        else:
            V_obs = info["V_obs"]
            obs_dim_opt = obs_dim
            vobs_overridden = False

        obs_rows.append({
            "robust_method": robust_method,
            "matcher": matcher,
            "iter": it,
            "stage": stage,
            "loss_family": loss_name,
            "f_scale": float(f_scale),
            "target_matrix": str(info["target_name"]),
            "eig_exact_0": float(eig_exact[0]),
            "eig_exact_1": float(eig_exact[1]),
            "eig_exact_2": float(eig_exact[2]),
            "eig_irls_0": float(info["eig_tt"][0]),
            "eig_irls_1": float(info["eig_tt"][1]),
            "eig_irls_2": float(info["eig_tt"][2]),
            "eig_tm_0": float(info["eig_tm"][0]),
            "eig_tm_1": float(info["eig_tm"][1]),
            "eig_tm_2": float(info["eig_tm"][2]),
            "eig_rr_0": float(info["eig_rr"][0]),
            "eig_rr_1": float(info["eig_rr"][1]),
            "eig_rr_2": float(info["eig_rr"][2]),
            "weighted_jac_rank": int(info["weighted_jac_rank"]),
            "obs_dim": obs_dim,
            "obs_dim_d1": obs_dim_d1,
            "obs_dim_opt": obs_dim_opt,
            "vobs_overridden": int(vobs_overridden),
            "rot_ok": int(rot_ok),
            "schur_deg": int(schur_deg),
            "degenerate": int(is_degenerate),
            "w_sum": float(info["w_sum"]),
            "n_eff_proxy": float(info["n_eff_proxy"]),
            "outlier_tail_share": float(info["outlier_tail_share"]),
            "cluster_dom": float(cluster_dom),
            "weak_vec_x": float(weak_vec[0]),
            "weak_vec_y": float(weak_vec[1]),
            "weak_vec_z": float(weak_vec[2]),
            "n_total": n_total,
        })

        X_before = X.copy()
        allow_rot = bool(is_fine and (not b0_is_deg))
        use_6dof = False
        opt_dof = 0
        opt_ok = True
        opt_status: int | None = None
        opt_nfev = 0
        opt_optimality = float("nan")
        X_prop = X.copy()

        if obs_dim_opt == 0:
            last_diag = {
                "status": "GEOMETRIC_DEGENERACY",
                "iteration": it,
                "n_total": n_total,
                "obs_dim": 0,
                "degenerate": True,
                "used_6dof": False,
                "opt_success": False,
            }
            break

        to0 = time.perf_counter()
        if allow_rot:
            if obs_dim_opt == 3:
                use_6dof = True
                opt_dof = 6

                def fun_6dof(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + xi[3:6]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

                res = least_squares(
                    fun_6dof,
                    np.zeros(6),
                    method="trf",
                    loss=loss_name,
                    f_scale=f_scale,
                    x_scale="jac",
                    max_nfev=80,
                    ftol=1e-9,
                    xtol=1e-9,
                )
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + res.x[3:6]
                opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
                opt_status = int(res.status)
                opt_nfev = int(res.nfev)
                opt_optimality = float(res.optimality) if np.isfinite(res.optimality) else float("nan")
            else:
                opt_dof = 3 + obs_dim_opt

                def fun_red(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + V_obs @ xi[3:]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

                res = least_squares(
                    fun_red,
                    np.zeros(opt_dof),
                    method="trf",
                    loss=loss_name,
                    f_scale=f_scale,
                    x_scale="jac",
                    max_nfev=80,
                    ftol=1e-9,
                    xtol=1e-9,
                )
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
                opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
                opt_status = int(res.status)
                opt_nfev = int(res.nfev)
                opt_optimality = float(res.optimality) if np.isfinite(res.optimality) else float("nan")
        else:
            opt_dof = obs_dim_opt
            sub_res = _solve_coarse_subspace_step(
                P_c,
                C_p,
                N_p,
                R0,
                t0,
                V_obs,
                loss_name=loss_name,
                f_scale=f_scale,
                max_nfev=60,
                ftol=1e-9,
                xtol=1e-9,
            )
            X_prop[:3, 3] = sub_res["t_prop"]
            opt_ok = bool(sub_res["opt_ok"]) and bool(np.all(np.isfinite(X_prop)))
            opt_status = int(sub_res["opt_status"])
            opt_nfev = int(sub_res["opt_nfev"])
            opt_optimality = float(sub_res["opt_optimality"])
        t_opt_it = time.perf_counter() - to0
        t_opt_tot += t_opt_it

        prop_dt = X_prop[:3, 3] - t0
        X_acc = X_prop.copy() if opt_ok else X_before.copy()
        update_rejected = int(not opt_ok)
        r_after = np.einsum("ij,ij->i", (P_c - X_acc[:3, 3]) @ X_acc[:3, :3] - C_p, N_p)
        cost_after = float(eval_loss_terms(r_after, loss_name, f_scale=f_scale)["cost"])
        cauchy010_cost_after = float(eval_loss_terms(r_after, "cauchy", f_scale=0.10)["cost"])
        acc_dt = X_acc[:3, 3] - t0
        acc_dphi = Rotation.from_matrix(X_acc[:3, :3] @ R0.T).as_rotvec()
        acc_dphi_deg = float(np.degrees(np.linalg.norm(acc_dphi)))
        X = X_acc

        # Strictly post-hoc GT diagnostics
        if X_gt is not None:
            X_gt_arr = np.asarray(X_gt, dtype=np.float64)
            ev_aft = _pack_eval_local(X, X_gt_arr)
            r_gt_abs_cm = np.abs(np.einsum("ij,ij->i", (P_c - X_gt_arr[:3, 3]) @ X_gt_arr[:3, :3] - C_p, N_p)) * 100.0
            gt_res_med_cm = float(np.median(r_gt_abs_cm))
            gt_res_p90_cm = float(np.percentile(r_gt_abs_cm, 90))
            t_cm_v = ev_aft["t_cm"]
            r_deg_v = ev_aft["r_deg"]
            tx_cm_v = ev_aft["tx_cm"]
            ty_cm_v = ev_aft["ty_cm"]
            tz_cm_v = ev_aft["tz_cm"]
        else:
            gt_res_med_cm = float("nan")
            gt_res_p90_cm = float("nan")
            t_cm_v = float("nan")
            r_deg_v = float("nan")
            tx_cm_v = float("nan")
            ty_cm_v = float("nan")
            tz_cm_v = float("nan")

        iter_row: dict[str, Any] = {
            "robust_method": robust_method,
            "matcher": matcher,
            "iter": it,
            "stage": stage,
            "is_fine": int(is_fine),
            "allow_rot": int(allow_rot),
            "use_6dof": int(use_6dof),
            "opt_dof": int(opt_dof),
            "loss_family": loss_name,
            "f_scale": float(f_scale),
            "cost_before": cost_before,
            "cost_after": cost_after,
            "cauchy010_cost_before": cauchy010_cost_before,
            "cauchy010_cost_after": cauchy010_cost_after,
            "grad_norm": grad_norm,
            "eig_exact_0": float(eig_exact[0]),
            "eig_exact_1": float(eig_exact[1]),
            "eig_exact_2": float(eig_exact[2]),
            "eig_irls_0": float(info["eig_tt"][0]),
            "eig_irls_1": float(info["eig_tt"][1]),
            "eig_irls_2": float(info["eig_tt"][2]),
            "eig_tm_0": float(info["eig_tm"][0]),
            "eig_tm_1": float(info["eig_tm"][1]),
            "eig_tm_2": float(info["eig_tm"][2]),
            "eig_rr_0": float(info["eig_rr"][0]),
            "eig_rr_1": float(info["eig_rr"][1]),
            "eig_rr_2": float(info["eig_rr"][2]),
            "weighted_jac_rank": int(info["weighted_jac_rank"]),
            "opt_ok": int(opt_ok),
            "opt_nfev": int(opt_nfev),
            "opt_status": "" if opt_status is None else int(opt_status),
            "opt_optimality": opt_optimality,
            "prop_dtx_cm": float(prop_dt[0]) * 100.0,
            "prop_dty_cm": float(prop_dt[1]) * 100.0,
            "prop_dtz_cm": float(prop_dt[2]) * 100.0,
            "acc_dtx_cm": float(acc_dt[0]) * 100.0,
            "acc_dty_cm": float(acc_dt[1]) * 100.0,
            "acc_dtz_cm": float(acc_dt[2]) * 100.0,
            "acc_dphi_deg": acc_dphi_deg,
            "update_rejected": update_rejected,
            "obs_dim": obs_dim,
            "obs_dim_d1": obs_dim_d1,
            "degenerate": int(is_degenerate),
            "rot_ok": int(rot_ok),
            "schur_deg": int(schur_deg),
            "w_sum": float(info["w_sum"]),
            "n_eff_proxy": float(info["n_eff_proxy"]),
            "outlier_tail_share": float(info["outlier_tail_share"]),
            "n_total": n_total,
            "n_g": int(np.sum(G_id == 0)),
            "n_wx": int(np.sum(G_id == 1)),
            "n_wy": int(np.sum(G_id == 2)),
            "n_uniq_pid": n_uniq_pid,
            "gt_res_med_cm": gt_res_med_cm,
            "gt_res_p90_cm": gt_res_p90_cm,
            "cluster_dom": float(cluster_dom),
            "t_cm": t_cm_v,
            "r_deg": r_deg_v,
            "tx_cm": tx_cm_v,
            "ty_cm": ty_cm_v,
            "tz_cm": tz_cm_v,
            "X_after": X_acc.copy(),
            "t_match_s": float(t_match_it),
            "t_opt_s": float(t_opt_it),
            "t_cand_s": float(t_cand_it),
        }
        iter_trace.append(iter_row)

        last_diag = {
            "status": "GEOMETRIC_DEGENERACY" if is_degenerate else "SUCCESS",
            "iteration": it,
            "n_total": n_total,
            "obs_dim": obs_dim,
            "degenerate": bool(is_degenerate or (not opt_ok)),
            "used_6dof": use_6dof,
            "opt_success": opt_ok,
        }
        if not opt_ok:
            break

    diag = {
        "c3_diag": last_diag,
        "iter_trace": iter_trace,
        "obs_rows": obs_rows,
        "corr_rows": corr_rows,
        "pid_sets": pid_sets,
        "X_final": X.copy(),
        "t_cand_search_s": round(t_cand_tot, 5),
        "t_match_select_s": round(t_match_tot, 5),
        "t_opt_solve_s": round(t_opt_tot, 5),
        "t_c3_total_s": round(time.perf_counter() - t_wall0, 5),
    }
    return X, diag


def run_guard_isolation_diagnostic(
    cases: tuple[tuple[str, str, str], ...] = DEFAULT_GUARD_CASES,
    out_csv: Path = OUT_DIR / "observability_comparison.csv",
) -> list[dict[str, Any]]:
    """B4 fixed-state guard isolation across R0..R4 on R0 Coarse_it0..2 states/correspondences.

    Compares (1) shared R0 V_obs vs (2) loss-specific V_obs for each case and Coarse iteration.
    """
    reg = get_matcher_registry()
    rows: list[dict[str, Any]] = []

    for seq, cond, matcher in cases:
        bundle = load_exp111_bundle(seq, cond, matcher, attach_dt=False)
        X_pre = np.asarray(bundle["X_pre"], dtype=np.float64)
        active = bundle["active"]
        cl_per_win = bundle["cl_per_win"]
        match_fn = reg[matcher]

        # Run R0 once to obtain exact R0 Coarse_it0..2 X_before states
        _, r0_diag = solve_p2plane_robust(
            X_pre,
            active,
            cl_per_win,
            robust_method="R0_BASELINE",
            matcher=matcher,
            matcher_registry=reg,
        )
        r0_trace = {int(r["iter"]): r for r in r0_diag["iter_trace"]}

        X_cur = X_pre.copy()
        for it in range(FINE_START_IT):
            if it not in r0_trace:
                break
            rad = float(RADII[it])
            mp_g = float(MAX_PERP_GND[it])
            mp_w = float(MAX_PERP_WALL[it])
            stage = f"Coarse_it{it}"

            corr, _, _, _ = _collect_iter_correspondences(
                X_cur,
                active,
                cl_per_win,
                match_fn,
                it=it,
                rad=rad,
                mp_g=mp_g,
                mp_w=mp_w,
                is_fine=False,
                use_m3=False,
            )
            P_c = corr["P_c"]
            C_p = corr["C_p"]
            N_p = corr["N_p"]
            cid_a = corr["cid_a"]
            if len(P_c) < MIN_CORRESPONDENCES:
                break

            R0 = X_cur[:3, :3].copy()
            t0 = X_cur[:3, 3].copy()

            r0_obs = compute_robust_observability(
                P_c,
                C_p,
                N_p,
                cid_a,
                R0,
                t0,
                loss_name="cauchy",
                f_scale=0.10,
                eig_thresh=EIG_THRESH,
                rot_eig_thresh=ROT_EIG_THRESH,
                rcond=DEFAULT_RCOND,
                is_fine=False,
            )
            V_shared = r0_obs["V_obs"]
            obs_dim_shared = int(r0_obs["obs_dim"])

            for rm in ROBUST_METHODS:
                loss_name, f_scale = get_iter_loss_and_scale(rm, it)
                own_obs = compute_robust_observability(
                    P_c,
                    C_p,
                    N_p,
                    cid_a,
                    R0,
                    t0,
                    loss_name=loss_name,
                    f_scale=f_scale,
                    eig_thresh=EIG_THRESH,
                    rot_eig_thresh=ROT_EIG_THRESH,
                    rcond=DEFAULT_RCOND,
                    is_fine=False,
                )
                V_own = own_obs["V_obs"]
                obs_dim_own = int(own_obs["obs_dim"])

                if obs_dim_own == obs_dim_shared == 0:
                    subspace_diff = 0.0
                else:
                    P_own = V_own @ V_own.T
                    P_sha = V_shared @ V_shared.T
                    subspace_diff = float(np.linalg.norm(P_own - P_sha, ord="fro"))
                guard_changed = int((obs_dim_own != obs_dim_shared) or (subspace_diff > 1e-3))

                res_shared = _solve_coarse_subspace_step(
                    P_c, C_p, N_p, R0, t0, V_shared, loss_name=loss_name, f_scale=f_scale
                )
                res_own = _solve_coarse_subspace_step(
                    P_c, C_p, N_p, R0, t0, V_own, loss_name=loss_name, f_scale=f_scale
                )
                dt_shared_cm = res_shared["dt"] * 100.0
                dt_own_cm = res_own["dt"] * 100.0
                diff_update_cm = float(np.linalg.norm(dt_own_cm - dt_shared_cm))
                wv = own_obs["weak_vec"]

                rows.append({
                    "seq": seq,
                    "cond": cond,
                    "matcher": matcher,
                    "iter": it,
                    "stage": stage,
                    "robust_method": rm,
                    "loss_family": loss_name,
                    "f_scale": float(f_scale),
                    "n_total": int(len(P_c)),
                    "w_sum": round(float(own_obs["w_sum"]), 4),
                    "n_eff_proxy": round(float(own_obs["n_eff_proxy"]), 4),
                    "outlier_tail_share": round(float(own_obs["outlier_tail_share"]), 6),
                    "eig_irls_0": round(float(own_obs["eig_tt"][0]), 6),
                    "eig_irls_1": round(float(own_obs["eig_tt"][1]), 6),
                    "eig_irls_2": round(float(own_obs["eig_tt"][2]), 6),
                    "obs_dim_r0": obs_dim_shared,
                    "obs_dim": obs_dim_own,
                    "subspace_diff": round(subspace_diff, 6),
                    "guard_changed": guard_changed,
                    "weak_vec": f"[{wv[0]:.5f},{wv[1]:.5f},{wv[2]:.5f}]",
                    "weak_vec_x": round(float(wv[0]), 5),
                    "weak_vec_y": round(float(wv[1]), 5),
                    "weak_vec_z": round(float(wv[2]), 5),
                    "dtx_shared_cm": round(float(dt_shared_cm[0]), 4),
                    "dty_shared_cm": round(float(dt_shared_cm[1]), 4),
                    "dtz_shared_cm": round(float(dt_shared_cm[2]), 4),
                    "dtx_own_cm": round(float(dt_own_cm[0]), 4),
                    "dty_own_cm": round(float(dt_own_cm[1]), 4),
                    "dtz_own_cm": round(float(dt_own_cm[2]), 4),
                    "diff_update_cm": round(diff_update_cm, 5),
                    "cost_after_shared": round(float(res_shared["cost_after"]), 6),
                    "cost_after": round(float(res_own["cost_after"]), 6),
                })

            X_cur = np.asarray(r0_trace[it]["X_after"], dtype=np.float64).copy()

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SPADE-EXP-111 robust solver & guard isolation CLI")
    parser.add_argument(
        "--guard-isolation",
        action="store_true",
        help="Run B4 fixed-state guard isolation diagnostic and write observability_comparison.csv",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=OUT_DIR / "observability_comparison.csv",
        help="Output CSV path for --guard-isolation",
    )
    args = parser.parse_args(argv)
    if args.guard_isolation:
        rows = run_guard_isolation_diagnostic(out_csv=args.out_csv)
        n_chg = sum(int(r["guard_changed"]) for r in rows)
        print(f"Wrote {len(rows)} rows to {args.out_csv} (guard_changed={n_chg})")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
