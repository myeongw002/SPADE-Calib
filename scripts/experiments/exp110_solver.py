#!/usr/bin/env python3
"""SPADE-EXP-110 surface registration solver and fixed-state audit.

Exact mirror of exp107_common.py:_solve_b0_with_trace (NO EXP-109 confidence weighting):
  - Built-in scipy.optimize.least_squares(..., loss="cauchy", f_scale=0.10)
  - evaluate_cluster_observability(..., mode="B0", eig_thresh=1.0, rot_eig_thresh=10.0,
      use_schur_target=is_fine, compute_schur_loo=is_fine)
  - GT is strictly post-hoc only (never passed to candidate prep, matchers, or optimizer).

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

import math
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from exp101_cluster_guard import evaluate_cluster_observability
from exp110_common import (
    EIG_THRESH,
    EXP107_CACHE,
    F_SCALE,
    FINE_START_IT,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    METHODS,
    MIN_CORRESPONDENCES,
    RADII,
    REJECTION_KEYS,
    ROT_EIG_THRESH,
    get_matcher_registry,
    prepare_window_candidates,
)


def _cauchy_cost(r: np.ndarray, f_scale: float = F_SCALE) -> float:
    f2 = f_scale * f_scale
    return float(0.5 * f2 * np.sum(np.log1p((r * r) / f2)))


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


def _r_or_nan(val: float, ndigits: int = 4) -> float:
    return round(float(val), ndigits) if np.isfinite(val) else float("nan")


def solve_p2plane_exp110(
    X_init: np.ndarray,
    seg_items: list[dict[str, Any]],
    cl_ids_per_win: list[np.ndarray],
    *,
    method: str = "M0_LEGACY",
    X_gt: np.ndarray | None = None,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run EXP-110 two-stage point-to-plane solver with the selected matcher.

    Mirrors exp107_common.py:_solve_b0_with_trace exactly (built-in Cauchy loss,
    f_scale=0.10, B0 DegGuard, no confidence weighting).
    """
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    if method not in reg:
        raise ValueError(f"Unknown method={method!r}; available={sorted(reg.keys())}")
    match_fn = reg[method]

    X = np.asarray(X_init, dtype=np.float64).copy()
    iter_trace: list[dict[str, Any]] = []
    obs_summary: list[dict[str, Any]] = []
    corr_per_iter: list[dict[str, Any]] = []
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

        all_pc: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        all_n: list[np.ndarray] = []
        all_grp: list[np.ndarray] = []
        all_cid: list[np.ndarray] = []

        # Per-iteration correspondence stats aggregation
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

                sel_ranks_l.append(np.asarray(mres["sel_rank"], dtype=np.float64))
                cdists_l.append(np.asarray(mres["centroid_dist"], dtype=np.float64))
                pdists_l.append(np.asarray(mres["perp_dist"], dtype=np.float64))
                ptdists_l.append(np.asarray(mres["patch_dist"], dtype=np.float64))
                hdists_l.append(np.asarray(mres["hull_dist"], dtype=np.float64))
                ncos_l.append(np.asarray(mres["normal_cos"], dtype=np.float64))
                arcos_l.append(np.asarray(mres["anchor_ray_cos"], dtype=np.float64))
                ors_l.append(np.asarray(mres["obs_ray_score"], dtype=np.float64))

        t_cand_tot += t_cand_it
        t_match_tot += t_match_it

        corr_row = {
            "method": method,
            "iter": it,
            "stage": stage,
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
        corr_per_iter.append(corr_row)

        n_total = int(sum(len(a) for a in all_pc))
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

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        cid_a = np.concatenate(all_cid)

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        U_c = N_p @ R0.T
        r0 = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
        cost_before = _cauchy_cost(r0, F_SCALE)

        # Exact B0 DegGuard (mirror of exp107_common.py:_solve_b0_with_trace)
        info = evaluate_cluster_observability(
            P_c,
            C_p,
            N_p,
            cid_a,
            R0,
            t0,
            F_SCALE,
            mode="B0",
            eig_thresh=EIG_THRESH,
            rot_eig_thresh=ROT_EIG_THRESH,
            use_schur_target=is_fine,
            compute_schur_loo=is_fine,
        )
        obs_dim = int(info["obs_dim"])
        obs_dim_d1 = int(info["obs_dim_d1"])
        V_obs = info["V_obs"]
        rot_ok = bool(info["rot_ok"])
        schur_deg = bool(info["schur_deg"])
        b0_is_deg = (obs_dim_d1 < 3) or (is_fine and schur_deg)
        is_degenerate = (obs_dim < 3) or (is_fine and schur_deg)
        weak_vec = info["vec_tm"][:, 0] if is_fine else info["vec_tt"][:, 0]

        obs_summary.append({
            "method": method,
            "iter": it,
            "stage": stage,
            "target_matrix": str(info["target_name"]),
            "eig_tt_0": round(float(info["eig_tt"][0]), 4),
            "eig_tt_1": round(float(info["eig_tt"][1]), 4),
            "eig_tt_2": round(float(info["eig_tt"][2]), 4),
            "eig_tm_0": round(float(info["eig_tm"][0]), 4),
            "eig_tm_1": round(float(info["eig_tm"][1]), 4),
            "eig_tm_2": round(float(info["eig_tm"][2]), 4),
            "eig_rr_0": round(float(info["eig_rr"][0]), 4),
            "eig_rr_1": round(float(info["eig_rr"][1]), 4),
            "eig_rr_2": round(float(info["eig_rr"][2]), 4),
            "obs_dim": obs_dim,
            "obs_dim_d1": obs_dim_d1,
            "rot_ok": int(rot_ok),
            "schur_deg": int(schur_deg),
            "degenerate": int(is_degenerate),
            "weak_vec_x": round(float(weak_vec[0]), 5),
            "weak_vec_y": round(float(weak_vec[1]), 5),
            "weak_vec_z": round(float(weak_vec[2]), 5),
            "n_total": n_total,
        })

        X_before = X.copy()
        allow_rot = bool(is_fine and (not b0_is_deg))
        use_6dof = False
        opt_dof = 0
        opt_ok = True
        opt_status: int | None = None
        opt_nfev = 0
        X_prop = X.copy()

        if obs_dim == 0:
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
            if obs_dim == 3:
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
                    loss="cauchy",
                    f_scale=F_SCALE,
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
                    loss="cauchy",
                    f_scale=F_SCALE,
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
        else:
            opt_dof = obs_dim
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0

            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta

            res = least_squares(
                fun_sub,
                np.zeros(obs_dim),
                method="trf",
                loss="cauchy",
                f_scale=F_SCALE,
                x_scale="jac",
                max_nfev=60,
                ftol=1e-9,
                xtol=1e-9,
            )
            X_prop[:3, 3] = t0 + V_obs @ res.x
            opt_ok = bool(res.success) and bool(np.all(np.isfinite(X_prop)))
            opt_status = int(res.status)
            opt_nfev = int(res.nfev)
        t_opt_it = time.perf_counter() - to0
        t_opt_tot += t_opt_it

        X_acc = X_prop.copy() if opt_ok else X_before.copy()
        r_after = np.einsum("ij,ij->i", (P_c - X_acc[:3, 3]) @ X_acc[:3, :3] - C_p, N_p)
        cost_after = _cauchy_cost(r_after, F_SCALE)
        acc_dt = X_acc[:3, 3] - t0
        acc_dphi = Rotation.from_matrix(X_acc[:3, :3] @ R0.T).as_rotvec()
        acc_dphi_deg = float(np.degrees(np.linalg.norm(acc_dphi)))
        X = X_acc

        ev_aft = _pack_eval_local(X, X_gt) if X_gt is not None else None
        iter_row: dict[str, Any] = {
            "method": method,
            "iter": it,
            "stage": stage,
            "is_fine": int(is_fine),
            "allow_rot": int(allow_rot),
            "use_6dof": int(use_6dof),
            "opt_dof": int(opt_dof),
            "opt_ok": int(opt_ok),
            "opt_status": "" if opt_status is None else int(opt_status),
            "opt_nfev": int(opt_nfev),
            "cost_before": round(cost_before, 6),
            "cost_after": round(cost_after, 6),
            "n_total": n_total,
            "n_g": int(np.sum(G_id == 0)),
            "n_wx": int(np.sum(G_id == 1)),
            "n_wy": int(np.sum(G_id == 2)),
            "acc_dtx_cm": round(float(acc_dt[0]) * 100.0, 4),
            "acc_dty_cm": round(float(acc_dt[1]) * 100.0, 4),
            "acc_dtz_cm": round(float(acc_dt[2]) * 100.0, 4),
            "acc_dphi_deg": round(acc_dphi_deg, 5),
            "t_cm": round(ev_aft["t_cm"], 4) if ev_aft is not None else "",
            "r_deg": round(ev_aft["r_deg"], 4) if ev_aft is not None else "",
            "tx_cm": round(ev_aft["tx_cm"], 4) if ev_aft is not None else "",
            "ty_cm": round(ev_aft["ty_cm"], 4) if ev_aft is not None else "",
            "tz_cm": round(ev_aft["tz_cm"], 4) if ev_aft is not None else "",
            "t_cand_search_s": round(t_cand_it, 5),
            "t_match_select_s": round(t_match_it, 5),
            "t_opt_solve_s": round(t_opt_it, 5),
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
        "obs_summary": obs_summary,
        "corr_per_iter": corr_per_iter,
        "X_final": X.copy(),
        "t_cand_search_s": round(t_cand_tot, 5),
        "t_match_select_s": round(t_match_tot, 5),
        "t_opt_solve_s": round(t_opt_tot, 5),
        "t_c3_total_s": round(time.perf_counter() - t_wall0, 5),
    }
    return X, diag


def _collect_method_matches(
    items: list[dict[str, Any]],
    cl_per_win: list[np.ndarray],
    cands: list[dict[str, Any] | None],
    match_fn: Callable[..., dict[str, Any]],
    Xb: np.ndarray,
    *,
    it: int,
    rad: float,
    mp_g: float,
    mp_w: float,
    is_fine: bool,
    use_m3: bool,
    X_gt: np.ndarray,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, np.ndarray]]:
    """Run one matcher over shared per-window candidates and compute post-hoc GT residuals."""
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    R0, t0 = Xb[:3, :3], Xb[:3, 3]

    rec_map: dict[tuple[int, int], dict[str, Any]] = {}
    keys_list: list[tuple[int, int]] = []
    pc_l, c_l, n_l, g_l = [], [], [], []
    sr_l, cd_l, pd_l, ptd_l, hd_l, nc_l, ors_l = [], [], [], [], [], [], []

    for wi, item in enumerate(items):
        cand = cands[wi]
        if cand is None or item.get("tree") is None or len(item["sfm_c"]) == 0:
            continue
        mres = match_fn(
            item,
            Xb,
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
        cids = np.asarray(cl_per_win[wi], dtype=np.int64)[plidx]
        pcs = np.asarray(item["sfm_c"], dtype=np.float64)[sp]
        cs = np.asarray(item["plane_c"], dtype=np.float64)[plidx]
        ns = np.asarray(item["plane_n"], dtype=np.float64)[plidx]
        gs = np.asarray(item["plane_grp"], dtype=np.int64)[plidx]

        sr = np.asarray(mres["sel_rank"], dtype=np.float64)
        cd = np.asarray(mres["centroid_dist"], dtype=np.float64)
        pd = np.asarray(mres["perp_dist"], dtype=np.float64)
        ptd = np.asarray(mres["patch_dist"], dtype=np.float64)
        hd = np.asarray(mres["hull_dist"], dtype=np.float64)
        nc = np.asarray(mres["normal_cos"], dtype=np.float64)
        ors = np.asarray(mres["obs_ray_score"], dtype=np.float64)

        pc_l.append(pcs)
        c_l.append(cs)
        n_l.append(ns)
        g_l.append(gs)
        sr_l.append(sr)
        cd_l.append(cd)
        pd_l.append(pd)
        ptd_l.append(ptd)
        hd_l.append(hd)
        nc_l.append(nc)
        ors_l.append(ors)

        # Post-hoc GT residuals (cm) and Xb residuals (m) for linearized H_zz/g_z shares
        r_gt_signed_cm = np.einsum("ij,ij->i", (pcs - t_gt) @ R_gt - cs, ns) * 100.0
        r_xb = np.einsum("ij,ij->i", (pcs - t0) @ R0 - cs, ns)
        w_xb = 1.0 / (1.0 + (r_xb / F_SCALE) ** 2)
        u_z = (ns @ R0.T)[:, 2]
        jt_z = -u_z
        hzz = w_xb * (jt_z * jt_z)
        gz = w_xb * r_xb * jt_z

        for j in range(len(sp)):
            key = (wi, int(pids[j]))
            keys_list.append(key)
            rec_map[key] = {
                "pln": int(plidx[j]),
                "cid": int(cids[j]),
                "grp": int(gs[j]),
                "sel_rank": float(sr[j]),
                "cdist": float(cd[j]),
                "pdist": float(pd[j]),
                "ptdist": float(ptd[j]),
                "hdist": float(hd[j]),
                "ncos": float(nc[j]),
                "ors": float(ors[j]),
                "r_gt_signed_cm": float(r_gt_signed_cm[j]),
                "r_gt_abs_cm": abs(float(r_gt_signed_cm[j])),
                "hzz": float(hzz[j]),
                "gz": float(gz[j]),
            }

    if not pc_l:
        empty_f = np.empty(0, dtype=np.float64)
        return rec_map, {
            "g_id": np.empty(0, dtype=np.int64),
            "sel_rank": empty_f,
            "cdist": empty_f,
            "pdist": empty_f,
            "ptdist": empty_f,
            "hdist": empty_f,
            "ncos": empty_f,
            "ors": empty_f,
            "r_gt_signed_cm": empty_f,
            "r_gt_abs_cm": empty_f,
            "hzz": empty_f,
            "gz": empty_f,
        }

    pc_all = np.vstack(pc_l)
    c_all = np.vstack(c_l)
    n_all = np.vstack(n_l)
    g_all = np.concatenate(g_l)
    r_gt_s = np.einsum("ij,ij->i", (pc_all - t_gt) @ R_gt - c_all, n_all) * 100.0
    r_xb = np.einsum("ij,ij->i", (pc_all - t0) @ R0 - c_all, n_all)
    w_xb = 1.0 / (1.0 + (r_xb / F_SCALE) ** 2)
    jt_z = -(n_all @ R0.T)[:, 2]
    hzz_all = w_xb * (jt_z * jt_z)
    gz_all = w_xb * r_xb * jt_z

    return rec_map, {
        "g_id": g_all,
        "sel_rank": np.concatenate(sr_l),
        "cdist": np.concatenate(cd_l),
        "pdist": np.concatenate(pd_l),
        "ptdist": np.concatenate(ptd_l),
        "hdist": np.concatenate(hd_l),
        "ncos": np.concatenate(nc_l),
        "ors": np.concatenate(ors_l),
        "r_gt_signed_cm": r_gt_s,
        "r_gt_abs_cm": np.abs(r_gt_s),
        "hzz": hzz_all,
        "gz": gz_all,
    }


def _seq04_group_stats(
    group_name: str,
    group_keys: set[tuple[int, int]],
    *,
    seq: str,
    cond: str,
    it: int,
    stage: str,
    method: str,
    cur_map: dict[tuple[int, int], dict[str, Any]],
    m0_map: dict[tuple[int, int], dict[str, Any]],
    cur_arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    hzz_tot = max(float(np.sum(cur_arrays["hzz"])), 1e-12)
    gz_tot = max(float(np.sum(np.abs(cur_arrays["gz"]))), 1e-12)

    matched_keys = [k for k in group_keys if k in cur_map]
    n_matched = len(matched_keys)
    n_lost = len(group_keys) - n_matched
    n_plane_changed = sum(
        1 for k in matched_keys if k in m0_map and cur_map[k]["pln"] != m0_map[k]["pln"]
    )
    if n_matched == 0:
        return {
            "seq": seq,
            "cond": cond,
            "iter": it,
            "stage": stage,
            "group": group_name,
            "n_group_ref": len(group_keys),
            "method": method,
            "n_matched": 0,
            "n_recovered_or_retained": 0,
            "n_lost": n_lost,
            "n_plane_changed": 0,
            "perp_med_cm": float("nan"),
            "centroid_med_m": float("nan"),
            "hull_dist_med_m": float("nan"),
            "outside_hull_pct": float("nan"),
            "obs_ray_score_med": float("nan"),
            "H_zz_share_pct": 0.0,
            "g_z_share_pct": 0.0,
            "gt_signed_med_cm": float("nan"),
            "gt_abs_med_cm": float("nan"),
        }

    recs = [cur_map[k] for k in matched_keys]
    pdist_cm = np.asarray([r["pdist"] * 100.0 for r in recs], dtype=np.float64)
    cdist_m = np.asarray([r["cdist"] for r in recs], dtype=np.float64)
    hdist_m = np.asarray([r["hdist"] for r in recs], dtype=np.float64)
    ors_a = np.asarray([r["ors"] for r in recs], dtype=np.float64)
    hzz_sum = float(sum(r["hzz"] for r in recs))
    gz_abs_sum = float(sum(abs(r["gz"]) for r in recs))
    gt_s = np.asarray([r["r_gt_signed_cm"] for r in recs], dtype=np.float64)
    gt_a = np.asarray([r["r_gt_abs_cm"] for r in recs], dtype=np.float64)

    return {
        "seq": seq,
        "cond": cond,
        "iter": it,
        "stage": stage,
        "group": group_name,
        "n_group_ref": len(group_keys),
        "method": method,
        "n_matched": n_matched,
        "n_recovered_or_retained": n_matched,
        "n_lost": n_lost,
        "n_plane_changed": n_plane_changed,
        "perp_med_cm": round(float(np.median(pdist_cm)), 3),
        "centroid_med_m": round(float(np.median(cdist_m)), 4),
        "hull_dist_med_m": _safe_stat([hdist_m], np.median),
        "outside_hull_pct": _outside_hull_pct([hdist_m]),
        "obs_ray_score_med": _safe_stat([ors_a], np.median),
        "H_zz_share_pct": round(100.0 * hzz_sum / hzz_tot, 2),
        "g_z_share_pct": round(100.0 * gz_abs_sum / gz_tot, 2),
        "gt_signed_med_cm": round(float(np.median(gt_s)), 3),
        "gt_abs_med_cm": round(float(np.median(gt_a)), 3),
    }


def run_fixed_state_audit(
    seq: str,
    cond: str,
    items: list[dict[str, Any]],
    cl_per_win: list[np.ndarray],
    z107: Any,
    X_gt: np.ndarray,
    *,
    iters: tuple[int, ...] = (0, 1, 3, 5),
    methods: tuple[str, ...] = METHODS,
    z107_e2: Any | None = None,
    matcher_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare all matchers on identical M0 X_before states from EXP-107 cache.

    Shares a single prepare_window_candidates(...) call per window across all matchers.
    GT residuals are computed strictly post-hoc after matching completes.
    """
    reg = get_matcher_registry() if matcher_registry is None else matcher_registry
    X_gt = np.asarray(X_gt, dtype=np.float64)
    ref_method = "M0_LEGACY" if "M0_LEGACY" in methods else methods[0]

    # Lazily load Seq 04 E2 cache for the 4 legacy Wall_X stress-test groups
    if seq == "04" and cond == "E3_PGO_SEG" and z107_e2 is None:
        e2_path = EXP107_CACHE / "diag_seq_04_E2_PGO_WIN.npz"
        if e2_path.is_file():
            z107_e2 = np.load(e2_path)

    fixed_rows: list[dict[str, Any]] = []
    seq04_group_rows: list[dict[str, Any]] = []

    for it in iters:
        xb_key = f"it{it}_X_before"
        if xb_key not in z107:
            continue
        Xb = np.asarray(z107[xb_key], dtype=np.float64)
        rad = float(RADII[it])
        mp_g = float(MAX_PERP_GND[it])
        mp_w = float(MAX_PERP_WALL[it])
        is_fine = it >= FINE_START_IT
        use_m3 = is_fine
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"

        # ONE shared candidate search per window for ALL matchers
        cands: list[dict[str, Any] | None] = [
            prepare_window_candidates(
                item,
                Xb,
                rad=rad,
                mp_g=mp_g,
                mp_w=mp_w,
                is_fine=is_fine,
            )
            if (item.get("tree") is not None and len(item["sfm_c"]) > 0)
            else None
            for item in items
        ]

        results_by_method: dict[str, tuple[dict[tuple[int, int], dict[str, Any]], dict[str, np.ndarray]]] = {}
        for m in methods:
            if m not in reg:
                raise ValueError(f"Unknown method={m!r}; available={sorted(reg.keys())}")
            results_by_method[m] = _collect_method_matches(
                items,
                cl_per_win,
                cands,
                reg[m],
                Xb,
                it=it,
                rad=rad,
                mp_g=mp_g,
                mp_w=mp_w,
                is_fine=is_fine,
                use_m3=use_m3,
                X_gt=X_gt,
            )

        m0_map, _ = results_by_method[ref_method]
        m0_keys = set(m0_map.keys())

        for m in methods:
            cur_map, arrs = results_by_method[m]
            cur_keys = set(cur_map.keys())
            rec_keys = cur_keys - m0_keys
            drop_keys = m0_keys - cur_keys
            common_keys = cur_keys & m0_keys

            n_chg_plane = sum(1 for k in common_keys if cur_map[k]["pln"] != m0_map[k]["pln"])
            n_chg_cluster = sum(1 for k in common_keys if cur_map[k]["cid"] != m0_map[k]["cid"])
            n_common = len(common_keys)
            changed_pid_total = len(rec_keys) + len(drop_keys) + n_chg_plane
            cluster_change_rate = (
                float(n_chg_cluster) / float(n_common) if n_common > 0 else float("nan")
            )

            rg_abs = arrs["r_gt_abs_cm"]
            rg_sig = arrs["r_gt_signed_cm"]
            gid = arrs["g_id"]
            if len(rg_abs) > 0:
                gt_med_cm = round(float(np.median(rg_abs)), 3)
                gt_rmse_cm = round(float(np.sqrt(np.mean(rg_abs * rg_abs))), 3)
                gt_p90_cm = round(float(np.percentile(rg_abs, 90)), 3)
                gt_gt10_pct = round(100.0 * float(np.mean(rg_abs > 10.0)), 2)
                gt_gt25_pct = round(100.0 * float(np.mean(rg_abs > 25.0)), 2)
                gt_gt50_pct = round(100.0 * float(np.mean(rg_abs > 50.0)), 2)
                gt_sig_g = _safe_stat([rg_sig[gid == 0]], np.median, ndigits=3)
                gt_sig_wx = _safe_stat([rg_sig[gid == 1]], np.median, ndigits=3)
                gt_sig_wy = _safe_stat([rg_sig[gid == 2]], np.median, ndigits=3)
            else:
                gt_med_cm = gt_rmse_cm = gt_p90_cm = float("nan")
                gt_gt10_pct = gt_gt25_pct = gt_gt50_pct = float("nan")
                gt_sig_g = gt_sig_wx = gt_sig_wy = float("nan")

            if n_common > 0:
                c_keys_sorted = sorted(common_keys)
                cg = np.asarray([cur_map[k]["r_gt_abs_cm"] for k in c_keys_sorted], dtype=np.float64)
                mg = np.asarray([m0_map[k]["r_gt_abs_cm"] for k in c_keys_sorted], dtype=np.float64)
                common_gt_med = round(float(np.median(cg)), 3)
                common_gt_p90 = round(float(np.percentile(cg, 90)), 3)
                common_gt_gt25 = round(100.0 * float(np.mean(cg > 25.0)), 2)
                m0_common_gt_med = round(float(np.median(mg)), 3)
                m0_common_gt_p90 = round(float(np.percentile(mg, 90)), 3)
            else:
                common_gt_med = common_gt_p90 = common_gt_gt25 = float("nan")
                m0_common_gt_med = m0_common_gt_p90 = float("nan")

            fixed_rows.append({
                "seq": seq,
                "cond": cond,
                "iter": it,
                "stage": stage,
                "method": m,
                "n_matches": len(cur_keys),
                "n_recovered_pid": len(rec_keys),
                "n_dropped_pid": len(drop_keys),
                "n_changed_plane": n_chg_plane,
                "n_changed_cluster": n_chg_cluster,
                "changed_pid_total": changed_pid_total,
                "cluster_change_rate": _r_or_nan(cluster_change_rate, 5),
                "sel_rank_mean": _safe_stat([arrs["sel_rank"]], np.mean),
                "centroid_dist_med_m": _safe_stat([arrs["cdist"]], np.median),
                "perp_dist_med_m": _safe_stat([arrs["pdist"]], np.median),
                "patch_dist_med_m": _safe_stat([arrs["ptdist"]], np.median),
                "outside_hull_pct": _outside_hull_pct([arrs["hdist"]]),
                "normal_cos_med": _safe_stat([arrs["ncos"]], np.median),
                "obs_ray_score_med": _safe_stat([arrs["ors"]], np.median),
                "gt_med_cm": gt_med_cm,
                "gt_rmse_cm": gt_rmse_cm,
                "gt_p90_cm": gt_p90_cm,
                "gt_gt10_pct": gt_gt10_pct,
                "gt_gt25_pct": gt_gt25_pct,
                "gt_gt50_pct": gt_gt50_pct,
                "gt_signed_g_cm": gt_sig_g,
                "gt_signed_wx_cm": gt_sig_wx,
                "gt_signed_wy_cm": gt_sig_wy,
                "n_common_pid": n_common,
                "common_gt_med_cm": common_gt_med,
                "common_gt_p90_cm": common_gt_p90,
                "common_gt_gt25_pct": common_gt_gt25,
                "m0_common_gt_med_cm": m0_common_gt_med,
                "m0_common_gt_p90_cm": m0_common_gt_p90,
            })

        # Seq 04 E3 4 legacy Wall_X stress-test groups on Coarse_it0 & Coarse_it1
        if seq == "04" and cond == "E3_PGO_SEG" and it in (0, 1):
            groups: list[tuple[str, set[tuple[int, int]]]] = []
            if it == 0 and z107_e2 is not None and "it0_G_id" in z107_e2 and "it0_G_id" in z107:
                e2_wx = {
                    (int(w), int(p))
                    for w, p, g in zip(z107_e2["it0_win_idx"], z107_e2["it0_pid"], z107_e2["it0_G_id"])
                    if int(g) == 1
                }
                e3_wx = {
                    (int(w), int(p))
                    for w, p, g in zip(z107["it0_win_idx"], z107["it0_pid"], z107["it0_G_id"])
                    if int(g) == 1
                }
                groups.append(("E2∩E3_shared_WallX_it0", e2_wx & e3_wx))
                groups.append(("E3_only_new_WallX_it0", e3_wx - e2_wx))
            elif it == 1 and "it1_G_id" in z107 and "it1_cid" in z107:
                g1_wx_c7 = {
                    (int(w), int(p))
                    for w, p, g, c in zip(
                        z107["it1_win_idx"], z107["it1_pid"], z107["it1_G_id"], z107["it1_cid"]
                    )
                    if int(g) == 1 and int(c) == 7
                }
                g1_wx_c63 = {
                    (int(w), int(p))
                    for w, p, g, c in zip(
                        z107["it1_win_idx"], z107["it1_pid"], z107["it1_G_id"], z107["it1_cid"]
                    )
                    if int(g) == 1 and int(c) == 63
                }
                groups.append(("E3_it1_WallX_cid7", g1_wx_c7))
                groups.append(("E3_it1_WallX_cid63", g1_wx_c63))

            for gname, gkeys in groups:
                for m in methods:
                    cur_map, arrs = results_by_method[m]
                    seq04_group_rows.append(
                        _seq04_group_stats(
                            gname,
                            gkeys,
                            seq=seq,
                            cond=cond,
                            it=it,
                            stage=stage,
                            method=m,
                            cur_map=cur_map,
                            m0_map=m0_map,
                            cur_arrays=arrs,
                        )
                    )

    return fixed_rows, seq04_group_rows
