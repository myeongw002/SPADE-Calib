#!/usr/bin/env python3
"""SPADE-EXP-098 Part B: Seq 04 Rotation–Translation Coupling Diagnosis.

D1 basis (c_scale = f_scale = 0.10), frozen N3_METRIC_RELATIVE (GLIM64 batch64_times).
Reuses eval_degguard_consistency.prepare_seq_bundle("04") verbatim.

Runs:
  - Part B-1/B-2: Four controlled conditions (R0, R1 Oracle, R2 RotOnly+Coarse, R3 6DoF Joint Coarse),
                  all sharing identical Fine C3 (it=3..5) and identical 6-DoF DT refinement (oob_penalty=True).
  - Part B-3: Coarse_it0 Fixed-Correspondence (Case F) vs Re-Matching (Case M) ablation (R_HE vs R_GT).
  - Part B-4: Linearized rotation-translation coupling prediction on R0's Coarse_it0 correspondences
              with central finite-difference Jacobian verification and group decomposition (Gnd / Wall_X / Wall_Y).

Outputs (written only under results/dt_decoupling_rotation_coupling_20261223/):
  - seq04_rotation_coupling.csv
  - seq04_fixed_vs_rematch.csv
  - seq04_iteration_trace.csv
  - rotation_coupling_prediction.csv
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_degguard_consistency import (
    _cauchy_cost,
    _run_dt_with_nfev,
    compute_6dof_information_checked,
    prepare_seq_bundle,
)
from eval_p1_ablation_all11 import pack_eval
from m3_ground_filter import filter_ground_correspondences

OUT_DIR = ROOT / "results/dt_decoupling_rotation_coupling_20261223"

# Frozen D1 Two-Stage C3 schedule & thresholds
RADII = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
MAX_PERP_WALL = [2.20, 1.20, 0.60, 0.40, 0.30, 0.25]
MAX_PERP_GND = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
FINE_START_IT = 3
NORMAL_COS_THRESH = 0.866
RAY_COS_THRESH = 0.174
F_SCALE = 0.10
C_SCALE = 0.10  # D1: consistent robust scale
EIG_THRESH = 1.0
ROT_EIG_THRESH = 10.0
RCOND = 1e-9
GROUP_NAMES = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}


def eval_pose_full(X: np.ndarray, X_gt: np.ndarray) -> dict:
    """Signed errors vs GT: left-perturbation rotvec (R = exp([w]_x) @ R_gt) and t - t_gt."""
    p = pack_eval(X, X_gt)
    dR = X[:3, :3] @ X_gt[:3, :3].T
    rv_deg = Rotation.from_matrix(dR).as_rotvec() * (180.0 / np.pi)
    xyz_cm = (X[:3, 3] - X_gt[:3, 3]) * 100.0
    l2_cm = float(np.linalg.norm(xyz_cm))
    return {
        "t_l2_cm": l2_cm,
        "tx_err_cm": float(xyz_cm[0]),
        "ty_err_cm": float(xyz_cm[1]),
        "tz_err_cm": float(xyz_cm[2]),
        "r_deg": float(p["r_deg"]),
        "r_deg_exact": float(np.linalg.norm(rv_deg)),
        "rx_err_deg": float(rv_deg[0]),
        "ry_err_deg": float(rv_deg[1]),
        "rz_err_deg": float(rv_deg[2]),
        "pack_t_cm": float(p["t_cm"]),
    }


def step_delta(X_before: np.ndarray, X_after: np.ndarray) -> tuple[np.ndarray, float]:
    dt_cm = (X_after[:3, 3] - X_before[:3, 3]) * 100.0
    dR = X_after[:3, :3] @ X_before[:3, :3].T
    dr_deg = float(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec()) * (180.0 / np.pi))
    return dt_cm, dr_deg


def match_correspondences(
    X: np.ndarray,
    seg_items: list[dict],
    it: int,
    *,
    normal_cos_thresh: float = NORMAL_COS_THRESH,
    ray_cos_thresh: float = RAY_COS_THRESH,
    legacy_c3_fine_match: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact replica of eval_degguard_consistency correspondence matching for iteration `it`."""
    rad = RADII[it]
    mp_w = MAX_PERP_WALL[it]
    mp_g = MAX_PERP_GND[it]
    is_fine = it >= FINE_START_IT
    use_m3 = is_fine

    T_lc = np.linalg.inv(X)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X[:3, :3]

    all_pc, all_c, all_n, all_grp = [], [], [], []
    m3_rem_tot = 0

    for item in seg_items:
        if item["tree"] is None or len(item["sfm_c"]) == 0:
            continue
        pc = item["sfm_c"]
        pl = pc @ R_lc.T + t_lc
        n_planes = len(item["plane_c"])
        k_cand = min(8, n_planes)
        dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
        if k_cand == 1:
            dists = dists[:, None]
            nn = nn[:, None]
        valid_cand = np.isfinite(dists) & (nn < n_planes)
        if not np.any(valid_cand):
            continue

        n_sfm_l = item["sfm_n"] @ R_cl
        has_n = item["sfm_has_n"]
        ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
        ray_l = ray_c @ R_cl
        nn_safe = np.where(valid_cand, nn, 0)
        cand_n = item["plane_n"][nn_safe]
        ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
        rdot = np.einsum("ni,nki->nk", ray_l, cand_n)

        if not is_fine:
            cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
        elif legacy_c3_fine_match:
            cand_ok = valid_cand & np.where(
                has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh
            )
        else:
            norm_pass = (~has_n[:, None]) | (ndot >= normal_cos_thresh)
            cand_ok = valid_cand & norm_pass & (rdot <= -ray_cos_thresh)

        any_ok = np.any(cand_ok, axis=1)
        if not np.any(any_ok):
            continue
        first_k = np.argmax(cand_ok[any_ok], axis=1)
        sel_pts = np.flatnonzero(any_ok)
        sel_pln = nn[sel_pts, first_k]

        c_m = item["plane_c"][sel_pln]
        n_m = item["plane_n"][sel_pln]
        g_m = item["plane_grp"][sel_pln]
        pl_m = pl[sel_pts]
        perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
        is_gnd = g_m == 0
        keep = np.where(is_gnd, perp <= mp_g, perp <= mp_w)

        if use_m3 and np.any(keep & is_gnd):
            keep, m3_st = filter_ground_correspondences(
                pl_m, c_m, g_m, keep,
                raw_g_tree2d=item.get("raw_g_tree2d"),
                raw_g_xyz=item.get("raw_g_xyz"),
                raw_obs_tree2d=item.get("raw_obs_tree2d"),
                raw_obs_xyz=item.get("raw_obs_xyz"),
            )
            m3_rem_tot += int(m3_st["n_gnd_removed"])

        if np.any(keep):
            all_pc.append(pc[sel_pts[keep]])
            all_c.append(c_m[keep])
            all_n.append(n_m[keep])
            all_grp.append(g_m[keep])

    if not all_pc:
        return (
            np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)),
            np.zeros((0,), dtype=int), m3_rem_tot,
        )
    return np.vstack(all_pc), np.vstack(all_c), np.vstack(all_n), np.concatenate(all_grp), m3_rem_tot


def group_stats(r: np.ndarray, w: np.ndarray, G_id: np.ndarray) -> dict:
    out = {}
    for g, tag in ((0, "gnd"), (1, "wx"), (2, "wy")):
        m = G_id == g
        n = int(np.sum(m))
        out[f"n_{tag}"] = n
        out[f"{tag}_r_med_cm"] = round(float(np.median(r[m]) * 100.0), 4) if n > 0 else np.nan
        out[f"{tag}_w_sum"] = round(float(np.sum(w[m])), 4) if n > 0 else 0.0
    return out


def make_trace_row(
    *,
    cond: str,
    stage: str,
    it: str | int,
    X_after: np.ndarray,
    X_gt: np.ndarray,
    dt_cm: np.ndarray | None = None,
    dr_deg: float = 0.0,
    n_total: int = 0,
    g_bef: dict | None = None,
    g_aft: dict | None = None,
    info: dict | None = None,
    cost_before: float = np.nan,
    cost_after: float = np.nan,
    obs_dim: int | str = "",
    used_6dof: bool | str = "",
    deg: bool | str = "",
    accepted: bool | str = "",
    status: str = "",
    opt_nfev: int | str = "",
    opt_status: int | str = "",
    reason: str = "",
    m3_rem: int | str = "",
    dt_mode: str = "",
    dt_nfev: int | str = "",
    dt_med_px: float | str = "",
) -> dict:
    e = eval_pose_full(X_after, X_gt)
    dt_cm = np.zeros(3) if dt_cm is None else dt_cm
    g_bef = g_bef or {}
    g_aft = g_aft or {}
    eig_tt = info["eig_tt"] if info is not None else [np.nan, np.nan, np.nan]
    eig_tm = info["eig_tm"] if info is not None else [np.nan, np.nan, np.nan]
    eig_rr = info["eig_rr"] if info is not None else [np.nan, np.nan, np.nan]
    return {
        "cond": cond,
        "stage": stage,
        "iter": it,
        "tx_err_cm": round(e["tx_err_cm"], 4),
        "ty_err_cm": round(e["ty_err_cm"], 4),
        "tz_err_cm": round(e["tz_err_cm"], 4),
        "t_l2_cm": round(e["t_l2_cm"], 4),
        "r_deg": round(e["r_deg_exact"], 4),
        "rx_err_deg": round(e["rx_err_deg"], 4),
        "ry_err_deg": round(e["ry_err_deg"], 4),
        "rz_err_deg": round(e["rz_err_deg"], 4),
        "dtx_cm": round(float(dt_cm[0]), 4),
        "dty_cm": round(float(dt_cm[1]), 4),
        "dtz_cm": round(float(dt_cm[2]), 4),
        "dr_deg": round(float(dr_deg), 4),
        "n_total": int(n_total),
        "n_gnd": g_bef.get("n_gnd", 0),
        "n_wx": g_bef.get("n_wx", 0),
        "n_wy": g_bef.get("n_wy", 0),
        "gnd_r_bef_med_cm": g_bef.get("gnd_r_med_cm", np.nan),
        "wx_r_bef_med_cm": g_bef.get("wx_r_med_cm", np.nan),
        "wy_r_bef_med_cm": g_bef.get("wy_r_med_cm", np.nan),
        "gnd_r_aft_med_cm": g_aft.get("gnd_r_med_cm", np.nan),
        "wx_r_aft_med_cm": g_aft.get("wx_r_med_cm", np.nan),
        "wy_r_aft_med_cm": g_aft.get("wy_r_med_cm", np.nan),
        "gnd_w_sum": g_bef.get("gnd_w_sum", np.nan),
        "wx_w_sum": g_bef.get("wx_w_sum", np.nan),
        "wy_w_sum": g_bef.get("wy_w_sum", np.nan),
        "htt_eig0": round(float(eig_tt[0]), 6) if np.isfinite(eig_tt[0]) else np.nan,
        "htt_eig1": round(float(eig_tt[1]), 6) if np.isfinite(eig_tt[1]) else np.nan,
        "htt_eig2": round(float(eig_tt[2]), 6) if np.isfinite(eig_tt[2]) else np.nan,
        "htm_eig0": round(float(eig_tm[0]), 6) if np.isfinite(eig_tm[0]) else np.nan,
        "htm_eig1": round(float(eig_tm[1]), 6) if np.isfinite(eig_tm[1]) else np.nan,
        "htm_eig2": round(float(eig_tm[2]), 6) if np.isfinite(eig_tm[2]) else np.nan,
        "hrr_eig0": round(float(eig_rr[0]), 4) if np.isfinite(eig_rr[0]) else np.nan,
        "hrr_eig1": round(float(eig_rr[1]), 4) if np.isfinite(eig_rr[1]) else np.nan,
        "hrr_eig2": round(float(eig_rr[2]), 4) if np.isfinite(eig_rr[2]) else np.nan,
        "cost_before": round(float(cost_before), 6) if np.isfinite(cost_before) else np.nan,
        "cost_after": round(float(cost_after), 6) if np.isfinite(cost_after) else np.nan,
        "obs_dim": obs_dim,
        "used_6dof": used_6dof,
        "deg": deg,
        "accepted": accepted,
        "status": status,
        "opt_nfev": opt_nfev,
        "opt_status": opt_status,
        "reason": reason,
        "m3_rem": m3_rem,
        "dt_mode": dt_mode,
        "dt_nfev": dt_nfev,
        "dt_med_px": dt_med_px,
    }


def solve_trans_only(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    *,
    c_scale: float = C_SCALE,
    f_scale: float = F_SCALE,
    eig_thresh: float = EIG_THRESH,
) -> dict:
    """Solve D1 subspace translation-only point-to-plane least squares on given correspondences."""
    info = compute_6dof_information_checked(P_c, C_p, N_p, R0, t0, c_scale, rcond=RCOND)
    eig_tt, vec_tt = info["eig_tt"], info["vec_tt"]
    U_c = info["U_c"]
    r_before = info["r0"]
    w_before = info["w_eff"]

    obs_mask = eig_tt >= eig_thresh
    obs_dim = int(np.sum(obs_mask))
    V_obs = vec_tt[:, obs_mask]

    const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
    U_sub = U_c @ V_obs
    r_base = const_term - U_c @ t0

    def fun_sub(beta: np.ndarray) -> np.ndarray:
        return r_base - U_sub @ beta

    res = least_squares(
        fun_sub, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=f_scale,
        x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9,
    )
    t_new = t0 + V_obs @ res.x
    r_after = np.einsum("ij,ij->i", (P_c - t_new) @ R0 - C_p, N_p)
    w_after = 1.0 / (1.0 + (r_after / f_scale) ** 2)
    return {
        "info": info,
        "obs_dim": obs_dim,
        "t_new": t_new,
        "dt_m": t_new - t0,
        "r_before": r_before,
        "w_before": w_before,
        "r_after": r_after,
        "w_after": w_after,
        "cost_before": _cauchy_cost(r_before, f_scale),
        "cost_after": _cauchy_cost(r_after, f_scale),
        "opt_ok": bool(res.success) and np.all(np.isfinite(t_new)),
        "opt_nfev": int(res.nfev),
        "opt_status": int(res.status),
    }


def run_condition(cond: str, X_init: np.ndarray, bundle: dict) -> tuple[dict, list[dict], dict]:
    """Run one condition (R0, R1, R2, R3) with full trace logging and identical Fine + 6-DoF DT."""
    seg_items = bundle["items"]
    X_gt = bundle["X_gt"]
    X = X_init.copy()
    trace: list[dict] = []

    trace.append(make_trace_row(
        cond=cond, stage="Initial", it=-1, X_after=X, X_gt=X_gt,
        status="INIT", reason=f"{cond}_init",
    ))

    extra_rot_nfev = 0
    extra_rot_s = 0.0
    total_c3_nfev = 0
    coarse_used_6dof_iters: list[int] = []
    coarse_deg_iters: list[int] = []
    r0_coarse0_cache: dict = {}

    # Optional R2 pre-step: ONE Rotation-only Coarse step (t strictly fixed) on Coarse_it0 correspondences
    if cond == "R2":
        t_rot_start = time.perf_counter()
        P_c, C_p, N_p, G_id, m3_rem = match_correspondences(X, seg_items, it=0)
        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        info = compute_6dof_information_checked(P_c, C_p, N_p, R0, t0, C_SCALE, rcond=RCOND)
        r_bef = info["r0"]
        w_bef = info["w_eff"]
        rot_deg_flag = float(info["eig_rr"][0]) < ROT_EIG_THRESH

        def fun_rot(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi).as_matrix() @ R0
            return np.einsum("ij,ij->i", (P_c - t0) @ R - C_p, N_p)

        res = least_squares(
            fun_rot, np.zeros(3), method="trf", loss="cauchy", f_scale=F_SCALE,
            x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
        )
        X_prop = X.copy()
        X_prop[:3, :3] = Rotation.from_rotvec(res.x).as_matrix() @ R0
        X_prop[:3, 3] = t0  # strictly fixed
        opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
        X_acc = X_prop if opt_ok else X.copy()
        r_aft = np.einsum("ij,ij->i", (P_c - X_acc[:3, 3]) @ X_acc[:3, :3] - C_p, N_p)
        w_aft = 1.0 / (1.0 + (r_aft / F_SCALE) ** 2)
        dt_cm, dr_deg = step_delta(X, X_acc)
        extra_rot_nfev = int(res.nfev)
        extra_rot_s = float(time.perf_counter() - t_rot_start)
        total_c3_nfev += extra_rot_nfev

        trace.append(make_trace_row(
            cond=cond, stage="RotOnly", it="rot0", X_after=X_acc, X_gt=X_gt,
            dt_cm=dt_cm, dr_deg=dr_deg, n_total=len(P_c),
            g_bef=group_stats(r_bef, w_bef, G_id),
            g_aft=group_stats(r_aft, w_aft, G_id),
            info=info,
            cost_before=_cauchy_cost(r_bef, F_SCALE),
            cost_after=_cauchy_cost(r_aft, F_SCALE),
            obs_dim=int(np.sum(info["eig_rr"] >= ROT_EIG_THRESH)),
            used_6dof=False, deg=rot_deg_flag, accepted=opt_ok,
            status="ROTONLY_OK" if opt_ok else "OPTIMIZER_FAILURE",
            opt_nfev=int(res.nfev), opt_status=int(res.status),
            reason="rot_only_t_fixed", m3_rem=m3_rem,
        ))
        X = X_acc

    coarse0_eval = None
    last_status = "INSUFFICIENT_CORRESPONDENCES"
    last_deg = True

    for it in range(len(RADII)):
        is_fine = it >= FINE_START_IT
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"
        P_c, C_p, N_p, G_id, m3_rem = match_correspondences(X, seg_items, it=it)
        n_total = len(P_c)
        if n_total < 20:
            trace.append(make_trace_row(
                cond=cond, stage=stage, it=it, X_after=X, X_gt=X_gt,
                n_total=n_total, deg=True, accepted=False,
                status="INSUFFICIENT_CORRESPONDENCES", reason="n_total_lt_20", m3_rem=m3_rem,
            ))
            last_status = "INSUFFICIENT_CORRESPONDENCES"
            last_deg = True
            break

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        info = compute_6dof_information_checked(P_c, C_p, N_p, R0, t0, C_SCALE, rcond=RCOND)
        eig_tt, vec_tt = info["eig_tt"], info["vec_tt"]
        eig_tm = info["eig_tm"]
        eig_rr = info["eig_rr"]
        U_c = info["U_c"]
        r_bef = info["r0"]
        w_bef = info["w_eff"]

        if cond == "R0" and it == 0:
            r0_coarse0_cache = {
                "P_c": P_c.copy(),
                "C_p": C_p.copy(),
                "N_p": N_p.copy(),
                "G_id": G_id.copy(),
                "R0": R0.copy(),
                "t0": t0.copy(),
                "info": info,
            }

        obs_mask = eig_tt >= EIG_THRESH
        obs_dim = int(np.sum(obs_mask))
        t_deg = obs_dim < 3
        schur_deg = (float(eig_tm[0]) < EIG_THRESH) or (float(eig_rr[0]) < ROT_EIG_THRESH)

        if cond == "R3" and not is_fine:
            is_degenerate = t_deg or schur_deg
            use_6dof = not is_degenerate
        else:
            is_degenerate = (t_deg or schur_deg) if is_fine else t_deg
            use_6dof = is_fine and (not is_degenerate)

        if not is_fine:
            if use_6dof:
                coarse_used_6dof_iters.append(it)
            if is_degenerate:
                coarse_deg_iters.append(it)

        if obs_dim == 0:
            trace.append(make_trace_row(
                cond=cond, stage=stage, it=it, X_after=X, X_gt=X_gt,
                n_total=n_total, g_bef=group_stats(r_bef, w_bef, G_id), info=info,
                cost_before=_cauchy_cost(r_bef, F_SCALE),
                obs_dim=0, used_6dof=False, deg=True, accepted=False,
                status="GEOMETRIC_DEGENERACY", reason="obs_dim_zero", m3_rem=m3_rem,
            ))
            last_status = "GEOMETRIC_DEGENERACY"
            last_deg = True
            break

        if use_6dof:
            def fun_6dof(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

            res = least_squares(
                fun_6dof, np.zeros(6), method="trf", loss="cauchy", f_scale=F_SCALE,
                x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
            )
            X_prop = np.eye(4, dtype=np.float64)
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + res.x[3:6]
        else:
            V_obs = vec_tt[:, obs_mask]
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0

            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta

            res = least_squares(
                fun_sub, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=F_SCALE,
                x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9,
            )
            X_prop = X.copy()
            X_prop[:3, 3] = t0 + V_obs @ res.x

        opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
        X_acc = X_prop.copy() if opt_ok else X.copy()
        r_aft = np.einsum("ij,ij->i", (P_c - X_acc[:3, 3]) @ X_acc[:3, :3] - C_p, N_p)
        w_aft = 1.0 / (1.0 + (r_aft / F_SCALE) ** 2)
        dt_cm, dr_deg = step_delta(X, X_acc)
        total_c3_nfev += int(res.nfev)

        step_status = (
            "OPTIMIZER_FAILURE"
            if not opt_ok
            else ("GEOMETRIC_DEGENERACY" if is_degenerate else "SUCCESS")
        )
        reason = (
            f"rejected_opt_failure_{int(res.status)}"
            if not opt_ok
            else ("accepted_deg_no_guard" if is_degenerate else "accepted_ok")
        )

        trace.append(make_trace_row(
            cond=cond, stage=stage, it=it, X_after=X_acc, X_gt=X_gt,
            dt_cm=dt_cm, dr_deg=dr_deg, n_total=n_total,
            g_bef=group_stats(r_bef, w_bef, G_id),
            g_aft=group_stats(r_aft, w_aft, G_id),
            info=info,
            cost_before=_cauchy_cost(r_bef, F_SCALE),
            cost_after=_cauchy_cost(r_aft, F_SCALE),
            obs_dim=obs_dim, used_6dof=use_6dof, deg=is_degenerate,
            accepted=opt_ok, status=step_status,
            opt_nfev=int(res.nfev), opt_status=int(res.status),
            reason=reason, m3_rem=m3_rem,
        ))
        X = X_acc
        last_status = step_status
        last_deg = bool(is_degenerate or (not opt_ok))

        if it == 0:
            coarse0_eval = eval_pose_full(X, X_gt)
            if cond == "R0":
                r0_coarse0_cache["t_after"] = X[:3, 3].copy()
        if not opt_ok:
            break

    X_c3 = X.copy()
    ec3 = eval_pose_full(X_c3, X_gt)
    trace.append(make_trace_row(
        cond=cond, stage="Final_C3", it="c3", X_after=X_c3, X_gt=X_gt,
        deg=last_deg, status=last_status, reason="final_c3_snapshot",
    ))

    # Identical 6-DoF DT refinement across all 4 conditions (per task specification)
    dt_mode = "6dof"
    X_dt, dt_dg = _run_dt_with_nfev(X_c3, bundle["dt_frames"], bundle["K_mat"], dt_mode)
    edt = eval_pose_full(X_dt, X_gt)
    dt_step_cm, dt_step_deg = step_delta(X_c3, X_dt)
    trace.append(make_trace_row(
        cond=cond, stage="Final_DT", it="dt", X_after=X_dt, X_gt=X_gt,
        dt_cm=dt_step_cm, dr_deg=dt_step_deg,
        accepted=bool(dt_dg.get("opt_success", False)),
        status="DT_OK" if dt_dg.get("opt_success", False) else "DT_FAIL",
        dt_mode=dt_mode, dt_nfev=int(dt_dg.get("dt_nfev_total", 0)),
        dt_med_px=dt_dg.get("med_dt_px"),
        reason="6dof_oob_penalty",
    ))

    if coarse0_eval is None:
        coarse0_eval = eval_pose_full(X_init, X_gt)

    summary = {
        "cond": cond,
        "coarse0_t_cm": round(coarse0_eval["t_l2_cm"], 4),
        "coarse0_tx_cm": round(coarse0_eval["tx_err_cm"], 4),
        "coarse0_ty_cm": round(coarse0_eval["ty_err_cm"], 4),
        "coarse0_tz_cm": round(coarse0_eval["tz_err_cm"], 4),
        "coarse0_r_deg": round(coarse0_eval["r_deg_exact"], 4),
        "c3_t_cm": round(ec3["t_l2_cm"], 4),
        "c3_tx_cm": round(ec3["tx_err_cm"], 4),
        "c3_ty_cm": round(ec3["ty_err_cm"], 4),
        "c3_tz_cm": round(ec3["tz_err_cm"], 4),
        "c3_r_deg": round(ec3["r_deg_exact"], 4),
        "c3_rx_deg": round(ec3["rx_err_deg"], 4),
        "c3_ry_deg": round(ec3["ry_err_deg"], 4),
        "c3_rz_deg": round(ec3["rz_err_deg"], 4),
        "c3_status": last_status,
        "c3_deg": last_deg,
        "dt_mode": dt_mode,
        "dt_t_cm": round(edt["t_l2_cm"], 4),
        "dt_tx_cm": round(edt["tx_err_cm"], 4),
        "dt_ty_cm": round(edt["ty_err_cm"], 4),
        "dt_tz_cm": round(edt["tz_err_cm"], 4),
        "dt_r_deg": round(edt["r_deg_exact"], 4),
        "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
        "dt_nfev": int(dt_dg.get("dt_nfev_total", 0)),
        "dt_med_px": dt_dg.get("med_dt_px"),
        "extra_rot_nfev": extra_rot_nfev,
        "extra_rot_s": round(extra_rot_s, 4),
        "total_c3_nfev": total_c3_nfev,
        "coarse_used_6dof_iters": ",".join(map(str, coarse_used_6dof_iters)),
        "coarse_deg_iters": ",".join(map(str, coarse_deg_iters)),
    }
    return summary, trace, r0_coarse0_cache


def run_fixed_vs_rematch(bundle: dict, r0_cache: dict) -> tuple[list[dict], dict]:
    """Part B-3: Coarse_it0 Fixed-Correspondence (Case F) vs Re-Matching (Case M) for R_HE vs R_GT."""
    X_pre = bundle["X_pre"]
    X_gt = bundle["X_gt"]
    R_he = X_pre[:3, :3].copy()
    R_gt = X_gt[:3, :3].copy()
    t0 = X_pre[:3, 3].copy()
    seg_items = bundle["items"]

    P_fix = r0_cache["P_c"]
    C_fix = r0_cache["C_p"]
    N_fix = r0_cache["N_p"]
    G_fix = r0_cache["G_id"]

    rows: list[dict] = []
    t_after_map: dict[str, np.ndarray] = {}
    sol_map: dict[str, dict] = {}

    cases = [
        ("F", "R_HE", P_fix, C_fix, N_fix, G_fix, R_he),
        ("F", "R_GT", P_fix, C_fix, N_fix, G_fix, R_gt),
    ]
    for rot_name, R_mat in (("R_HE", R_he), ("R_GT", R_gt)):
        X_tmp = np.eye(4, dtype=np.float64)
        X_tmp[:3, :3] = R_mat
        X_tmp[:3, 3] = t0
        P_m, C_m, N_m, G_m, _ = match_correspondences(X_tmp, seg_items, it=0)
        cases.append(("M", rot_name, P_m, C_m, N_m, G_m, R_mat))

    for case_code, rot_name, P_c, C_p, N_p, G_id, R_mat in cases:
        sol = solve_trans_only(P_c, C_p, N_p, R_mat, t0, c_scale=C_SCALE, f_scale=F_SCALE, eig_thresh=EIG_THRESH)
        dt_cm = sol["dt_m"] * 100.0
        final_err_cm = (sol["t_new"] - X_gt[:3, 3]) * 100.0
        final_l2_cm = float(np.linalg.norm(final_err_cm))
        g_bef = group_stats(sol["r_before"], sol["w_before"], G_id)
        g_aft = group_stats(sol["r_after"], sol["w_after"], G_id)

        key = f"{case_code}_{rot_name}"
        t_after_map[key] = sol["t_new"].copy()
        sol_map[key] = sol

        rows.append({
            "case": case_code,
            "rot_source": rot_name,
            "n_total": int(len(P_c)),
            "n_gnd": g_bef["n_gnd"],
            "n_wx": g_bef["n_wx"],
            "n_wy": g_bef["n_wy"],
            "dtx_cm": round(float(dt_cm[0]), 4),
            "dty_cm": round(float(dt_cm[1]), 4),
            "dtz_cm": round(float(dt_cm[2]), 4),
            "dt_l2_cm": round(float(np.linalg.norm(dt_cm)), 4),
            "final_tx_cm": round(float(final_err_cm[0]), 4),
            "final_ty_cm": round(float(final_err_cm[1]), 4),
            "final_tz_cm": round(float(final_err_cm[2]), 4),
            "final_l2_cm": round(final_l2_cm, 4),
            "t_raw_x_m": round(float(sol["t_new"][0]), 6),
            "t_raw_y_m": round(float(sol["t_new"][1]), 6),
            "t_raw_z_m": round(float(sol["t_new"][2]), 6),
            "cost_before": round(float(sol["cost_before"]), 6),
            "cost_after": round(float(sol["cost_after"]), 6),
            "gnd_r_bef_med_cm": g_bef["gnd_r_med_cm"],
            "wx_r_bef_med_cm": g_bef["wx_r_med_cm"],
            "wy_r_bef_med_cm": g_bef["wy_r_med_cm"],
            "gnd_r_aft_med_cm": g_aft["gnd_r_med_cm"],
            "wx_r_aft_med_cm": g_aft["wx_r_med_cm"],
            "wy_r_aft_med_cm": g_aft["wy_r_med_cm"],
            "gnd_w_sum": g_bef["gnd_w_sum"],
            "wx_w_sum": g_bef["wx_w_sum"],
            "wy_w_sum": g_bef["wy_w_sum"],
            "htt_eig0": round(float(sol["info"]["eig_tt"][0]), 6),
            "htm_eig0": round(float(sol["info"]["eig_tm"][0]), 6),
            "obs_dim": int(sol["obs_dim"]),
            "opt_nfev": int(sol["opt_nfev"]),
        })

    return rows, {"t_after": t_after_map, "sol": sol_map}


def run_coupling_prediction(bundle: dict, r0_cache: dict, fvr_extra: dict) -> list[dict]:
    """Part B-4: Linearized rotation-translation coupling prediction on R0's Coarse_it0 correspondences."""
    P_c = r0_cache["P_c"]
    C_p = r0_cache["C_p"]
    N_p = r0_cache["N_p"]
    G_id = r0_cache["G_id"]
    R_he = bundle["X_pre"][:3, :3]
    R_gt = bundle["X_gt"][:3, :3]
    t0 = bundle["X_pre"][:3, 3]
    t_gt = bundle["X_gt"][:3, 3]

    q = P_c - t0
    r0 = np.einsum("ij,ij->i", q @ R_he - C_p, N_p)
    w = 1.0 / (1.0 + (r0 / F_SCALE) ** 2)
    U_c = N_p @ R_he.T
    J_t = -U_c
    J_R = -np.cross(q, U_c)

    H_tt = (J_t * w[:, None]).T @ J_t
    H_tt = 0.5 * (H_tt + H_tt.T)
    H_tR = (J_t * w[:, None]).T @ J_R
    H_tt_pinv = np.linalg.pinv(H_tt, rcond=RCOND)

    delta_theta = Rotation.from_matrix(R_gt @ R_he.T).as_rotvec()
    dtheta_deg = delta_theta * (180.0 / np.pi)

    # Central finite-difference verification of J_R
    eps = 1e-6
    J_R_fd = np.zeros_like(J_R)
    for k in range(3):
        dv = np.zeros(3)
        dv[k] = eps
        Rp = Rotation.from_rotvec(dv).as_matrix() @ R_he
        Rm = Rotation.from_rotvec(-dv).as_matrix() @ R_he
        rp = np.einsum("ij,ij->i", q @ Rp - C_p, N_p)
        rm = np.einsum("ij,ij->i", q @ Rm - C_p, N_p)
        J_R_fd[:, k] = (rp - rm) / (2.0 * eps)

    fd_jac_max_err = float(np.max(np.abs(J_R - J_R_fd)))
    fd_jac_rel_err = float(np.linalg.norm(J_R - J_R_fd) / max(np.linalg.norm(J_R_fd), 1e-12))

    r_gt_fixed = np.einsum("ij,ij->i", q @ R_gt - C_p, N_p)
    dr_actual = r_gt_fixed - r0
    dr_lin = J_R @ delta_theta
    dr_diff = dr_actual - dr_lin
    dr_cos = float(np.dot(dr_actual, dr_lin) / (np.linalg.norm(dr_actual) * np.linalg.norm(dr_lin) + 1e-15))
    dr_rms_cm = float(np.sqrt(np.mean(dr_diff ** 2)) * 100.0)
    dr_med_cm = float(np.median(np.abs(dr_diff)) * 100.0)
    dr_max_cm = float(np.max(np.abs(dr_diff)) * 100.0)
    dr_act_rms_cm = float(np.sqrt(np.mean(dr_actual ** 2)) * 100.0)

    # Coupling predictions
    dt_pred_cm = (-H_tt_pinv @ H_tR @ delta_theta) * 100.0
    dt_res0_cm = (-H_tt_pinv @ (J_t.T @ (w * r0))) * 100.0
    dt_pred_total_rgt_cm = dt_res0_cm + dt_pred_cm

    # Exact group decomposition: H_tR = sum_g H_tR_g (holding H_tt_pinv fixed)
    grp_preds_cm = {}
    grp_sum_cm = np.zeros(3)
    for g in (0, 1, 2):
        m = G_id == g
        H_tR_g = (J_t[m] * w[m, None]).T @ J_R[m]
        dp_g = (-H_tt_pinv @ H_tR_g @ delta_theta) * 100.0
        grp_preds_cm[g] = dp_g
        grp_sum_cm += dp_g
    add_err_cm = float(np.max(np.abs(grp_sum_cm - dt_pred_cm)))

    # 1-step GN using exact residual at R_GT but old weights/J_t (isolates nonlinear R residual)
    dt_pred_exact_dr_oldW_cm = (-H_tt_pinv @ (J_t.T @ (w * dr_actual))) * 100.0

    # Actual shifts from Fixed vs Rematch
    t_r0 = fvr_extra["t_after"]["F_R_HE"]
    t_r1_fix = fvr_extra["t_after"]["F_R_GT"]
    t_r1_rem = fvr_extra["t_after"]["M_R_GT"]
    t_r0_rem = fvr_extra["t_after"]["M_R_HE"]

    act_fix_shift_cm = (t_r1_fix - t_r0) * 100.0
    act_rem_shift_cm = (t_r1_rem - t_r0) * 100.0
    r0_step_cm = (t_r0 - t0) * 100.0
    r1_fix_step_cm = (t_r1_fix - t0) * 100.0
    r1_rem_step_cm = (t_r1_rem - t0) * 100.0
    rematch_sanity_cm = (t_r0_rem - t_r0) * 100.0
    corresp_shift_cm = (t_r1_rem - t_r1_fix) * 100.0

    # Additional diagnostic: 1-step GN at (R_GT, t0) with updated W_gt & J_t_gt on Fixed correspondences
    w_gt = 1.0 / (1.0 + (r_gt_fixed / F_SCALE) ** 2)
    U_gt = N_p @ R_gt.T
    J_t_gt = -U_gt
    H_tt_gt = (J_t_gt * w_gt[:, None]).T @ J_t_gt
    H_tt_gt = 0.5 * (H_tt_gt + H_tt_gt.T)
    dt_gn1_rgt_fix_cm = (-np.linalg.pinv(H_tt_gt, rcond=RCOND) @ (J_t_gt.T @ (w_gt * r_gt_fixed))) * 100.0

    # Remaining bias at R_GT relative to GT
    r1_fix_err_cm = (t_r1_fix - t_gt) * 100.0
    r1_rem_err_cm = (t_r1_rem - t_gt) * 100.0
    r0_err_cm = (t_r0 - t_gt) * 100.0
    t0_err_cm = (t0 - t_gt) * 100.0

    # Linearized mismatch diagnostics
    # Total actual shift = (linearized coupling) + (nonlin R residual) + (IRLS W/J_t/nonlinear solve) + (corresp rematch)
    w_shift_and_irls_cm = act_fix_shift_cm - dt_pred_exact_dr_oldW_cm
    nonlin_r_cm = dt_pred_exact_dr_oldW_cm - dt_pred_cm

    def row(item: str, vec: np.ndarray, note: str = "") -> dict:
        return {
            "item": item,
            "x_cm": round(float(vec[0]), 4),
            "y_cm": round(float(vec[1]), 4),
            "z_cm": round(float(vec[2]), 4),
            "l2_cm": round(float(np.linalg.norm(vec)), 4),
            "note": note,
        }

    rows = [
        {
            "item": "delta_theta_GT_minus_HE_deg",
            "x_cm": round(float(dtheta_deg[0]), 5),
            "y_cm": round(float(dtheta_deg[1]), 5),
            "z_cm": round(float(dtheta_deg[2]), 5),
            "l2_cm": round(float(np.linalg.norm(dtheta_deg)), 5),
            "note": "UNITS: deg (Rotation.from_matrix(R_GT @ R_HE.T).as_rotvec())",
        },
        {
            "item": "fd_check_J_R_vs_central_fd",
            "x_cm": round(fd_jac_max_err, 9),
            "y_cm": round(fd_jac_rel_err, 9),
            "z_cm": round(dr_cos, 6),
            "l2_cm": round(dr_rms_cm, 4),
            "note": f"x=max_abs_J_err, y=rel_J_err, z=cos(dr_act,dr_lin), l2=rms_dr_diff_cm (med={dr_med_cm:.4f}, max={dr_max_cm:.4f}, act_rms={dr_act_rms_cm:.4f})",
        },
        row("t0_GndPre_err_vs_GT", t0_err_cm, "Initial error at (R_HE, t_GndPre) and (R_GT, t_GndPre)"),
        row("delta_t_res0_GN1_HE", dt_res0_cm, "-pinv(H_tt) @ J_t^T W r0 (1-step GN at R_HE, t0)"),
        row("actual_R0_Coarse0_step", r0_step_cm, "t(F_R_HE) - t0 (full Cauchy IRLS)"),
        row("delta_t_pred_coupling", dt_pred_cm, "-pinv(H_tt) @ H_tR @ delta_theta (linearized shift HE->GT)"),
        row("delta_t_pred_gnd", grp_preds_cm[0], f"Ground contribution (n={int(np.sum(G_id==0))})"),
        row("delta_t_pred_wx", grp_preds_cm[1], f"Wall_X contribution (n={int(np.sum(G_id==1))})"),
        row("delta_t_pred_wy", grp_preds_cm[2], f"Wall_Y contribution (n={int(np.sum(G_id==2))}; add_err={add_err_cm:.2e}cm)"),
        row("delta_t_pred_total_at_RGT", dt_pred_total_rgt_cm, "dt_res0 + dt_pred_coupling"),
        row("delta_t_exact_dr_oldW", dt_pred_exact_dr_oldW_cm, "-pinv(H_tt) @ J_t^T W (r_GT - r_HE) (exact R residual, fixed W)"),
        row("diff_nonlin_R_residual", nonlin_r_cm, "exact_dr_oldW - dt_pred_coupling"),
        row("delta_t_GN1_RGT_fixed", dt_gn1_rgt_fix_cm, "1-step GN at (R_GT, t0) with updated W_gt & J_t_gt"),
        row("actual_R1_fixed_step", r1_fix_step_cm, "t(F_R_GT) - t0"),
        row("actual_R1_rematch_step", r1_rem_step_cm, "t(M_R_GT) - t0"),
        row("actual_shift_R1_fixed_minus_R0", act_fix_shift_cm, "t(F_R_GT) - t(F_R_HE)"),
        row("actual_shift_R1_rematch_minus_R0", act_rem_shift_cm, "t(M_R_GT) - t(F_R_HE)"),
        row("pred_minus_actual_fixed_shift", dt_pred_cm - act_fix_shift_cm, "Linearized prediction error vs Fixed shift"),
        row("pred_minus_actual_rematch_shift", dt_pred_cm - act_rem_shift_cm, "Linearized prediction error vs Rematch shift"),
        row("diff_weight_shift_and_IRLS", w_shift_and_irls_cm, "actual_fixed_shift - exact_dr_oldW (Cauchy W + J_t + IRLS)"),
        row("diff_correspondence_rematch", corresp_shift_cm, "t(M_R_GT) - t(F_R_GT)"),
        row("sanity_M_RHE_minus_F_RHE", rematch_sanity_cm, "Should be 0"),
        row("err_after_F_R_HE_vs_GT", r0_err_cm, "Residual error vs GT after Coarse_it0 with R_HE"),
        row("err_after_F_R_GT_vs_GT", r1_fix_err_cm, "Residual bias vs GT after Coarse_it0 Fixed with R_GT"),
        row("err_after_M_R_GT_vs_GT", r1_rem_err_cm, "Residual bias vs GT after Coarse_it0 Rematch with R_GT"),
    ]
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def main() -> None:
    t_start = time.time()
    print("=== SPADE-EXP-098 Part B: Seq 04 Rotation Coupling Diagnosis ===", flush=True)
    bundle = prepare_seq_bundle("04")
    X_he = bundle["X_he"]
    X_pre = bundle["X_pre"]
    X_gt = bundle["X_gt"]

    e_he = eval_pose_full(X_he, X_gt)
    e_pre = eval_pose_full(X_pre, X_gt)
    print(
        f"Prepared Seq 04 (s_ref={bundle['s_ref']:.6f}, K={bundle['K_seg']}, wins={len(bundle['items'])}, "
        f"dt_frames={len(bundle['dt_frames'])}) in {time.time() - t_start:.1f}s",
        flush=True,
    )
    print(
        f"  HE_Init : L2={e_he['t_l2_cm']:.2f}cm ({e_he['tx_err_cm']:+.2f},{e_he['ty_err_cm']:+.2f},{e_he['tz_err_cm']:+.2f}) "
        f"| r={e_he['r_deg_exact']:.3f}deg ({e_he['rx_err_deg']:+.3f},{e_he['ry_err_deg']:+.3f},{e_he['rz_err_deg']:+.3f})",
        flush=True,
    )
    print(
        f"  X_pre   : L2={e_pre['t_l2_cm']:.2f}cm ({e_pre['tx_err_cm']:+.2f},{e_pre['ty_err_cm']:+.2f},{e_pre['tz_err_cm']:+.2f}) "
        f"| r={e_pre['r_deg_exact']:.3f}deg",
        flush=True,
    )

    X_r1_init = X_pre.copy()
    X_r1_init[:3, :3] = X_gt[:3, :3].copy()

    cond_inits = [
        ("R0", X_pre),
        ("R1", X_r1_init),
        ("R2", X_pre),
        ("R3", X_pre),
    ]

    summary_rows: list[dict] = []
    trace_rows: list[dict] = []
    r0_cache: dict = {}

    print("\n--- Part B-1/B-2: Conditions R0–R3 ---", flush=True)
    for cond, X_init in cond_inits:
        srow, trows, cache = run_condition(cond, X_init, bundle)
        summary_rows.append(srow)
        trace_rows.extend(trows)
        if cond == "R0":
            r0_cache = cache
            # Strict baseline assertion (C3 == 41.84 cm / 0.227 deg within 0.02 cm)
            assert abs(srow["c3_t_cm"] - 41.84) <= 0.02, f"R0 C3 L2 mismatch: {srow['c3_t_cm']} vs 41.84"
            assert abs(srow["c3_r_deg"] - 0.227) <= 0.005, f"R0 C3 r mismatch: {srow['c3_r_deg']} vs 0.227"
        print(
            f"  {cond}: Coarse0={srow['coarse0_t_cm']:6.2f}cm (tz={srow['coarse0_tz_cm']:+6.2f}) | "
            f"C3={srow['c3_t_cm']:6.2f}cm ({srow['c3_tx_cm']:+6.2f},{srow['c3_ty_cm']:+6.2f},{srow['c3_tz_cm']:+6.2f}) "
            f"r={srow['c3_r_deg']:.3f}deg | "
            f"DT(6dof)={srow['dt_t_cm']:6.2f}cm ({srow['dt_tx_cm']:+6.2f},{srow['dt_ty_cm']:+6.2f},{srow['dt_tz_cm']:+6.2f}) "
            f"r={srow['dt_r_deg']:.3f}deg | rot_nfev={srow['extra_rot_nfev']} rot_s={srow['extra_rot_s']:.4f}",
            flush=True,
        )

    print("\n--- Part B-3: Coarse_it0 Fixed vs Rematch ---", flush=True)
    fvr_rows, fvr_extra = run_fixed_vs_rematch(bundle, r0_cache)
    for r in fvr_rows:
        print(
            f"  {r['case']}_{r['rot_source']:4s}: n={r['n_total']:4d} (G={r['n_gnd']},X={r['n_wx']},Y={r['n_wy']}) | "
            f"dt=({r['dtx_cm']:+6.2f},{r['dty_cm']:+6.2f},{r['dtz_cm']:+6.2f}) L2={r['dt_l2_cm']:5.2f} | "
            f"err=({r['final_tx_cm']:+6.2f},{r['final_ty_cm']:+6.2f},{r['final_tz_cm']:+6.2f}) L2={r['final_l2_cm']:5.2f} | "
            f"cost={r['cost_before']:.4f}->{r['cost_after']:.4f} | "
            f"med_bef_cm(G/X/Y)=({r['gnd_r_bef_med_cm']:+.2f}/{r['wx_r_bef_med_cm']:+.2f}/{r['wy_r_bef_med_cm']:+.2f})",
            flush=True,
        )

    print("\n--- Part B-4: Linearized Coupling Prediction ---", flush=True)
    pred_rows = run_coupling_prediction(bundle, r0_cache, fvr_extra)
    for r in pred_rows:
        print(
            f"  {r['item']:34s}: [{r['x_cm']:+9.4f}, {r['y_cm']:+9.4f}, {r['z_cm']:+9.4f}] | "
            f"L2={r['l2_cm']:8.4f} | {r['note']}",
            flush=True,
        )

    p_main = OUT_DIR / "seq04_rotation_coupling.csv"
    p_fvr = OUT_DIR / "seq04_fixed_vs_rematch.csv"
    p_trace = OUT_DIR / "seq04_iteration_trace.csv"
    p_pred = OUT_DIR / "rotation_coupling_prediction.csv"

    write_csv(p_main, summary_rows)
    write_csv(p_fvr, fvr_rows)
    write_csv(p_trace, trace_rows)
    write_csv(p_pred, pred_rows)

    print("\nSaved CSVs:", flush=True)
    for p in (p_main, p_fvr, p_trace, p_pred):
        print(f"  {p} ({p.stat().st_size} bytes)", flush=True)
    print(f"Done in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
