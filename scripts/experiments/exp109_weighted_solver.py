#!/usr/bin/env python3
"""SPADE-EXP-109 Core Weighted Surface Registration Solver & Linear Diagnostics.

Strictly does NOT modify any production solver in src/ or prior experiment scripts.
Uses custom callable loss in scipy.optimize.least_squares so that external confidence
weights multiply the Cauchy objective OUTSIDE the robust kernel:

    F(X) = 0.5 * f_scale^2 * sum_i c_tilde_i * log(1 + (r_i(X) / f_scale)^2)

preserving the exact robust transition scale f_scale = 0.10 m.
Confidence weights are normalized per outer iteration against the existing IRLS
weights a_i = 1 / (1 + (r_i / f_scale)^2) so sum_i (a_i * c_tilde_i) == sum_i a_i.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp101_cluster_guard import _transitive_plane_clusters, evaluate_cluster_observability
from m3_ground_filter import filter_ground_correspondences

MODES: tuple[str, ...] = ("A0_BASELINE", "A1_DISTANCE", "A2_PCA", "A3_DISTANCE_PCA")
F_SCALE = 0.10
EIG_THRESH = 1.0
ROT_EIG_THRESH = 10.0
EPS_L2 = 1e-9
DIST_SCALE_M = 20.0

# 5-way PCA confidence status codes
PCA_STATUS_VALID_HAS_N = 0
PCA_STATUS_VALID_NO_N = 1
PCA_STATUS_MISSING = 2
PCA_STATUS_LOW_NBRS = 3
PCA_STATUS_L2_DEGEN = 4


def compute_distance_confidence(pts_c: np.ndarray, *, dist_scale_m: float = DIST_SCALE_M) -> np.ndarray:
    """Exact mirror of exp104_map_and_calib.py:331 (anchor-camera Euclidean range)."""
    pts = np.asarray(pts_c, dtype=np.float64)
    rng = np.linalg.norm(pts, axis=1)
    return 1.0 / np.sqrt(1.0 + (rng / float(dist_scale_m)) ** 2)


def compute_pca_confidence(
    eig_asc: np.ndarray | None,
    has_n: np.ndarray | None,
    *,
    nbr_counts: np.ndarray | None = None,
    min_nbrs: int = 15,
    eps_l2: float = EPS_L2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute w_pca = clip(1 - l3/l2, 0, 1) with explicit 5-way status tracking.

    eig_asc has shape (N, 3) with ascending eigenvalues [l3, l2, l1].
    Invalid / degenerate points receive neutral fallback w_pca = 1.0 (never dropped).
    """
    if eig_asc is None or len(eig_asc) == 0:
        n = 0 if has_n is None else len(has_n)
        return (
            np.ones(n, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, PCA_STATUS_MISSING, dtype=np.int8),
        )
    ev = np.asarray(eig_asc, dtype=np.float64)
    n = len(ev)
    hn = np.zeros(n, dtype=bool) if has_n is None else np.asarray(has_n, dtype=bool)
    w_pca = np.ones(n, dtype=np.float64)
    q_ratio = np.full(n, np.nan, dtype=np.float64)
    status = np.full(n, PCA_STATUS_MISSING, dtype=np.int8)

    finite = np.all(np.isfinite(ev), axis=1)
    if nbr_counts is not None:
        low_nb = np.asarray(nbr_counts) < int(min_nbrs)
        status[low_nb] = PCA_STATUS_LOW_NBRS
        cand = finite & (~low_nb)
    else:
        cand = finite

    l3 = np.maximum(ev[:, 0], 0.0)
    l2 = ev[:, 1]
    l2_bad = cand & (l2 <= float(eps_l2))
    status[l2_bad] = PCA_STATUS_L2_DEGEN

    ok = cand & (l2 > float(eps_l2))
    if np.any(ok):
        q = l3[ok] / l2[ok]
        q_ratio[ok] = q
        w_pca[ok] = np.clip(1.0 - q, 0.0, 1.0)
        status[ok] = np.where(hn[ok], PCA_STATUS_VALID_HAS_N, PCA_STATUS_VALID_NO_N).astype(np.int8)

    return w_pca, q_ratio, status


def combine_confidence(mode: str, w_dist: np.ndarray, w_pca: np.ndarray) -> np.ndarray:
    if mode == "A0_BASELINE":
        return np.ones(len(w_dist), dtype=np.float64)
    if mode == "A1_DISTANCE":
        return np.asarray(w_dist, dtype=np.float64).copy()
    if mode == "A2_PCA":
        return np.asarray(w_pca, dtype=np.float64).copy()
    if mode == "A3_DISTANCE_PCA":
        return np.asarray(w_dist, dtype=np.float64) * np.asarray(w_pca, dtype=np.float64)
    raise ValueError(f"Unknown mode: {mode}")


def normalize_confidence(
    c_raw: np.ndarray,
    a_irls: np.ndarray,
) -> tuple[np.ndarray, float, bool]:
    """Normalize c_raw so sum(a_irls * c_tilde) == sum(a_irls) at outer iter start."""
    c = np.asarray(c_raw, dtype=np.float64)
    a = np.asarray(a_irls, dtype=np.float64)
    if len(c) == 0:
        return c.copy(), 1.0, False
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(a))):
        return np.ones_like(c), 1.0, True
    num = float(np.sum(a))
    den = float(np.sum(a * c))
    if num <= 1e-12 or den <= 1e-12:
        return np.ones_like(c), 1.0, True
    nf = num / den
    return c * nf, nf, False


def make_weighted_cauchy_loss(c_tilde: np.ndarray):
    """Exact external-weighted Cauchy loss callable for scipy.optimize.least_squares.

    SciPy evaluates z = (r / f_scale)^2 and minimizes 0.5 * f_scale^2 * sum(rho(z)).
    Here rho_i(z_i) = c_tilde_i * log(1 + z_i), so f_scale is strictly preserved.
    """
    c = np.asarray(c_tilde, dtype=np.float64)

    def loss_fn(z: np.ndarray) -> np.ndarray:
        inv = 1.0 / (1.0 + z)
        out = np.empty((3, len(z)), dtype=np.float64)
        out[0] = c * np.log1p(z)
        out[1] = c * inv
        out[2] = -c * (inv * inv)
        return out

    return loss_fn


def weighted_6dof_info(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    c_mult: np.ndarray,
    *,
    f_scale: float = F_SCALE,
    eig_thresh: float = EIG_THRESH,
    rot_eig_thresh: float = ROT_EIG_THRESH,
    is_fine: bool = False,
) -> dict[str, Any]:
    """Compute weighted D1 + Schur information blocks using w_eff = a_irls * c_mult."""
    q = P_c - t0
    pl0 = q @ R0
    r0 = np.einsum("ij,ij->i", pl0 - C_p, N_p)
    a_irls = 1.0 / (1.0 + (r0 / f_scale) ** 2)
    w_eff = a_irls * c_mult

    U_c = N_p @ R0.T
    J_t = -U_c
    J_R = -np.cross(q, U_c)

    H_tt = (J_t * w_eff[:, None]).T @ J_t
    H_tt = 0.5 * (H_tt + H_tt.T)
    H_rr = (J_R * w_eff[:, None]).T @ J_R
    H_rr = 0.5 * (H_rr + H_rr.T)
    H_rt = (J_R * w_eff[:, None]).T @ J_t
    H_rr_pinv = np.linalg.pinv(H_rr, rcond=1e-9)
    H_tm = H_tt - H_rt.T @ H_rr_pinv @ H_rt
    H_tm = 0.5 * (H_tm + H_tm.T)

    g_t = J_t.T @ (w_eff * r0)
    g_r = J_R.T @ (w_eff * r0)
    g_tm = g_t - H_rt.T @ H_rr_pinv @ g_r

    eig_tt, vec_tt = np.linalg.eigh(H_tt)
    eig_tm, vec_tm = np.linalg.eigh(H_tm)
    eig_rr, _ = np.linalg.eigh(H_rr)

    eig_tt = np.maximum(eig_tt, 0.0)
    eig_tm = np.maximum(eig_tm, 0.0)
    eig_rr = np.maximum(eig_rr, 0.0)

    # Exact D1 observable subspace (matching exp101_cluster_guard B0)
    # Fine checks Schur H_tm for deg flag; D1 translation subspace uses H_tt eigenvalues >= eig_thresh
    obs_tt = eig_tt >= eig_thresh
    obs_tm = eig_tm >= eig_thresh
    obs_dim_tt = int(np.sum(obs_tt))
    obs_dim_tm = int(np.sum(obs_tm))
    rot_ok = bool(eig_rr[0] >= rot_eig_thresh)
    schur_deg = (obs_dim_tm < 3) or (not rot_ok)
    is_deg = (obs_dim_tt < 3) or (is_fine and schur_deg)

    # Active target matching B0
    if is_fine:
        target_eig, target_vec = eig_tm, vec_tm
        obs_dim = obs_dim_tm
        V_obs = vec_tm[:, obs_tm] if obs_dim > 0 else np.empty((3, 0), dtype=np.float64)
        target_name = "H_t_marg"
    else:
        target_eig, target_vec = eig_tt, vec_tt
        obs_dim = obs_dim_tt
        V_obs = vec_tt[:, obs_tt] if obs_dim > 0 else np.empty((3, 0), dtype=np.float64)
        target_name = "H_tt"

    return {
        "a_irls": a_irls,
        "w_eff": w_eff,
        "r0": r0,
        "J_t": J_t,
        "J_R": J_R,
        "H_tt": H_tt,
        "H_rr": H_rr,
        "H_rt": H_rt,
        "H_tm": H_tm,
        "g_t": g_t,
        "g_r": g_r,
        "g_tm": g_tm,
        "eig_tt": eig_tt,
        "eig_tm": eig_tm,
        "eig_rr": eig_rr,
        "cond_tt": float(eig_tt[-1] / max(eig_tt[0], 1e-12)),
        "cond_tm": float(eig_tm[-1] / max(eig_tm[0], 1e-12)),
        "obs_dim_d1": obs_dim_tt,
        "obs_dim": obs_dim,
        "obs_dim_tm": obs_dim_tm,
        "V_obs": V_obs,
        "v0": target_vec[:, 0].copy(),
        "rot_ok": rot_ok,
        "schur_deg": schur_deg,
        "degenerate": bool(is_deg),
        "target_name": target_name,
    }


def _pack_eval_local(X: np.ndarray, X_gt: np.ndarray) -> dict[str, Any]:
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


def solve_p2plane_weighted_c3(
    X_init: np.ndarray,
    seg_items: list[dict[str, Any]],
    cl_ids_per_win: list[np.ndarray],
    *,
    mode: str = "A0_BASELINE",
    X_gt: np.ndarray | None = None,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    f_scale: float = F_SCALE,
    eig_thresh: float = EIG_THRESH,
    rot_eig_thresh: float = ROT_EIG_THRESH,
    coarse_wall_gate_m: float = 2.20,
    baseline_pids_by_it: dict[int, set[tuple[int, int, int]]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact mirror of exp107_common.py:_solve_b0_with_trace with external confidence c_tilde."""
    X = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [coarse_wall_gate_m, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3

    iter_logs: list[dict[str, Any]] = []
    conf_logs: list[dict[str, Any]] = []
    obs_cmp_logs: list[dict[str, Any]] = []
    pid_sets_out: dict[int, set[tuple[int, int, int]]] = {}
    t_conf_tot = 0.0
    t_solve_tot = 0.0
    last_diag: dict[str, Any] = {"status": "INSUFFICIENT_CORRESPONDENCES", "degenerate": True, "obs_dim": 0}

    for it in range(len(radii)):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]
        is_fine = it >= fine_start_it
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"
        use_m3 = is_fine

        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
        R_cl = X[:3, :3]

        all_pc, all_c, all_n, all_grp = [], [], [], []
        all_wd, all_wp, all_q, all_pst, all_hn = [], [], [], [], []
        all_seg, all_anc, all_pid, all_cid = [], [], [], []

        for wi, item in enumerate(seg_items):
            if item["tree"] is None or len(item["sfm_c"]) == 0:
                continue
            pc = item["sfm_c"]
            pl = pc @ R_lc.T + t_lc
            n_planes = len(item["plane_c"])
            k_cand = min(8, n_planes)
            dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
            if k_cand == 1:
                dists = dists[:, None]; nn = nn[:, None]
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
            else:
                cand_ok = valid_cand & np.where(has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh)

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
                keep, _ = filter_ground_correspondences(
                    pl_m, c_m, g_m, keep,
                    raw_g_tree2d=item.get("raw_g_tree2d"),
                    raw_g_xyz=item.get("raw_g_xyz"),
                    raw_obs_tree2d=item.get("raw_obs_tree2d"),
                    raw_obs_xyz=item.get("raw_obs_xyz"),
                )
            if np.any(keep):
                sp_k = sel_pts[keep]
                nk = len(sp_k)
                all_pc.append(pc[sp_k])
                all_c.append(c_m[keep])
                all_n.append(n_m[keep])
                all_grp.append(g_m[keep])
                all_wd.append(item["sfm_w"][sp_k])
                all_wp.append(item["sfm_w_pca"][sp_k])
                all_q.append(item["sfm_pca_q"][sp_k])
                all_pst.append(item["sfm_pca_status"][sp_k])
                all_hn.append(has_n[sp_k])
                all_seg.append(np.full(nk, int(item["seg"]), dtype=np.int64))
                all_anc.append(np.full(nk, int(item["anchor_frame"]), dtype=np.int64))
                all_pid.append(item["sfm_pid"][sp_k])
                all_cid.append(cl_ids_per_win[wi][sel_pln[keep]].astype(np.int64))

        n_total = int(sum(len(a) for a in all_pc))
        if n_total < 20:
            last_diag = {"status": "INSUFFICIENT_CORRESPONDENCES", "iteration": it, "n_total": n_total, "obs_dim": 0, "degenerate": True}
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        w_dist = np.concatenate(all_wd)
        w_pca = np.concatenate(all_wp)
        q_pca = np.concatenate(all_q)
        p_stat = np.concatenate(all_pst)
        hn_a = np.concatenate(all_hn)
        seg_a = np.concatenate(all_seg)
        anc_a = np.concatenate(all_anc)
        pid_a = np.concatenate(all_pid)
        cid_a = np.concatenate(all_cid)

        cur_keys = {(int(s), int(a), int(p)) for s, a, p in zip(seg_a, anc_a, pid_a)}
        pid_sets_out[it] = cur_keys
        n_shared_bl = len(cur_keys & baseline_pids_by_it[it]) if (baseline_pids_by_it and it in baseline_pids_by_it) else len(cur_keys)
        n_bl = len(baseline_pids_by_it[it]) if (baseline_pids_by_it and it in baseline_pids_by_it) else len(cur_keys)

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        tc0 = time.perf_counter()
        c_raw = combine_confidence(mode, w_dist, w_pca)
        r0_pre = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
        a_irls = 1.0 / (1.0 + (r0_pre / f_scale) ** 2)
        c_tilde, norm_factor, norm_fb = normalize_confidence(c_raw, a_irls)
        t_conf_tot += time.perf_counter() - tc0

        # Exact side-by-side observability diagnostic (orig vs unnormalized vs normalized)
        info_orig = weighted_6dof_info(P_c, C_p, N_p, R0, t0, np.ones(n_total), f_scale=f_scale, eig_thresh=eig_thresh, rot_eig_thresh=rot_eig_thresh, is_fine=is_fine)
        info_unnorm = weighted_6dof_info(P_c, C_p, N_p, R0, t0, c_raw, f_scale=f_scale, eig_thresh=eig_thresh, rot_eig_thresh=rot_eig_thresh, is_fine=is_fine)
        info = weighted_6dof_info(P_c, C_p, N_p, R0, t0, c_tilde, f_scale=f_scale, eig_thresh=eig_thresh, rot_eig_thresh=rot_eig_thresh, is_fine=is_fine)

        # DegGuard matching B0 exactly (uses info['obs_dim_d1'] and info['schur_deg'] + info['obs_dim'] from weighted solver!)
        # Note: exp107_common uses evaluate_cluster_observability(..., mode="B0") which uses H_tt for obs_dim_d1 & H_tm (fine) / H_tt (coarse) for V_obs
        obs_dim_d1 = info["obs_dim_d1"]
        obs_dim = info["obs_dim"]
        V_obs = info["V_obs"]
        b0_is_deg = (obs_dim_d1 < 3) or (is_fine and info["schur_deg"])
        is_deg = (obs_dim < 3) or (is_fine and info["schur_deg"])

        # For A0 exact parity, use built-in loss="cauchy"; for A1-A3, exact external weighted Cauchy loss
        loss_arg = "cauchy" if mode == "A0_BASELINE" else make_weighted_cauchy_loss(c_tilde)

        allow_rot = bool(is_fine and (not b0_is_deg))
        use_6dof = False
        opt_dof = 0
        opt_ok = True
        opt_nfev = 0
        X_prop = X.copy()
        ts0 = time.perf_counter()

        if obs_dim == 0:
            break

        if allow_rot:
            if obs_dim == 3:
                use_6dof = True; opt_dof = 6
                def fun_6dof(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + xi[3:6]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)
                res = least_squares(fun_6dof, np.zeros(6), method="trf", loss=loss_arg, f_scale=f_scale, x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + res.x[3:6]
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_nfev = int(res.nfev)
            else:
                opt_dof = 3 + obs_dim
                def fun_red(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + V_obs @ xi[3:]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)
                res = least_squares(fun_red, np.zeros(opt_dof), method="trf", loss=loss_arg, f_scale=f_scale, x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_nfev = int(res.nfev)
        else:
            opt_dof = obs_dim
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_c = N_p @ R0.T
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0
            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta
            res = least_squares(fun_sub, np.zeros(obs_dim), method="trf", loss=loss_arg, f_scale=f_scale, x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9)
            X_prop[:3, 3] = t0 + V_obs @ res.x
            opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
            opt_nfev = int(res.nfev)
        t_solve_tot += time.perf_counter() - ts0

        X_acc = X_prop.copy() if opt_ok else X.copy()
        acc_dt = X_acc[:3, 3] - t0
        weak_proj = float(np.dot(acc_dt, info["v0"]))
        X = X_acc

        # Confidence & weight distributions
        w_eff = info["w_eff"]
        w_sum = max(float(np.sum(w_eff)), 1e-12)
        n_eff_proxy = float((np.sum(w_eff) ** 2) / max(np.sum(w_eff ** 2), 1e-18))

        # Cluster dominance along weakest axis v0
        cl_h = {}
        v0 = info["v0"]
        proj_jt = info["J_t"] @ v0
        hv_all = w_eff * (proj_jt ** 2)
        hv_tot = max(float(np.sum(hv_all)), 1e-12)
        for ci, hv in zip(cid_a, hv_all):
            cl_h[int(ci)] = cl_h.get(int(ci), 0.0) + float(hv)
        dom_cl_share = max(cl_h.values()) / hv_tot if cl_h else 0.0

        # Post-hoc GT metrics (ONLY after X_acc is finalized)
        ev_aft = _pack_eval_local(X, X_gt) if X_gt is not None else {}
        r_gt_med_cm = float("nan")
        r_gt_p90_cm = float("nan")
        gt25_pct = float("nan")
        gt50_pct = float("nan")
        if X_gt is not None:
            rg = np.abs(np.einsum("ij,ij->i", (P_c - X_gt[:3, 3]) @ X_gt[:3, :3] - C_p, N_p))
            r_gt_med_cm = round(float(np.median(rg)) * 100.0, 3)
            r_gt_p90_cm = round(float(np.percentile(rg, 90)) * 100.0, 3)
            gt25_pct = round(100.0 * float(np.mean(rg > 0.25)), 2)
            gt50_pct = round(100.0 * float(np.mean(rg > 0.50)), 2)

        iter_logs.append({
            "mode": mode, "iter": it, "stage": stage, "is_fine": int(is_fine),
            "n_total": n_total, "n_uniq_pid": int(len(np.unique(pid_a))),
            "n_phys_cl": int(len(cl_h)),
            "pid_shared_bl": n_shared_bl,
            "pid_chg_rate_pct": round(100.0 * (1.0 - n_shared_bl / max(n_bl, 1)), 2),
            "allow_rot": int(allow_rot), "opt_dof": opt_dof, "opt_ok": int(opt_ok), "opt_nfev": opt_nfev,
            "obs_dim": obs_dim, "obs_dim_d1": obs_dim_d1, "degenerate": int(is_deg),
            "acc_dtx_cm": round(float(acc_dt[0]) * 100.0, 4),
            "acc_dty_cm": round(float(acc_dt[1]) * 100.0, 4),
            "acc_dtz_cm": round(float(acc_dt[2]) * 100.0, 4),
            "weak_proj_cm": round(weak_proj * 100.0, 4),
            "dom_cl_share": round(dom_cl_share, 4),
            "t_cm": round(ev_aft["t_cm"], 4) if ev_aft else "",
            "r_deg": round(ev_aft["r_deg"], 4) if ev_aft else "",
            "tx_cm": round(ev_aft["tx_cm"], 4) if ev_aft else "",
            "ty_cm": round(ev_aft["ty_cm"], 4) if ev_aft else "",
            "tz_cm": round(ev_aft["tz_cm"], 4) if ev_aft else "",
            "r_gt_med_cm": r_gt_med_cm, "r_gt_p90_cm": r_gt_p90_cm,
            "gt25_pct": gt25_pct, "gt50_pct": gt50_pct,
        })

        conf_logs.append({
            "mode": mode, "iter": it, "stage": stage, "n_total": n_total,
            "c_raw_mean": round(float(np.mean(c_raw)), 4),
            "c_raw_med": round(float(np.median(c_raw)), 4),
            "c_raw_p10": round(float(np.percentile(c_raw, 10)), 4),
            "c_raw_p90": round(float(np.percentile(c_raw, 90)), 4),
            "norm_factor": round(norm_factor, 5),
            "norm_fallback": int(norm_fb),
            "w_eff_sum": round(float(np.sum(w_eff)), 2),
            "a_irls_sum": round(float(np.sum(a_irls)), 2),
            "n_eff_proxy": round(n_eff_proxy, 2),
            "g_share_pct": round(100.0 * float(np.sum(w_eff[G_id == 0])) / w_sum, 2),
            "wx_share_pct": round(100.0 * float(np.sum(w_eff[G_id == 1])) / w_sum, 2),
            "wy_share_pct": round(100.0 * float(np.sum(w_eff[G_id == 2])) / w_sum, 2),
            "has_n_share_pct": round(100.0 * float(np.sum(w_eff[hn_a])) / w_sum, 2),
            "n_pca_valid_hn": int(np.sum(p_stat == PCA_STATUS_VALID_HAS_N)),
            "n_pca_valid_no_hn": int(np.sum(p_stat == PCA_STATUS_VALID_NO_N)),
            "n_pca_fallback": int(np.sum(p_stat >= PCA_STATUS_MISSING)),
        })

        obs_cmp_logs.append({
            "mode": mode, "iter": it, "stage": stage,
            "orig_lam_min": round(float(info_orig["eig_tm" if is_fine else "eig_tt"][0]), 3),
            "orig_obs_dim": info_orig["obs_dim"], "orig_deg": int(info_orig["degenerate"]),
            "unnorm_lam_min": round(float(info_unnorm["eig_tm" if is_fine else "eig_tt"][0]), 3),
            "unnorm_obs_dim": info_unnorm["obs_dim"], "unnorm_deg": int(info_unnorm["degenerate"]),
            "norm_lam_min": round(float(info["eig_tm" if is_fine else "eig_tt"][0]), 3),
            "norm_cond": round(float(info["cond_tm" if is_fine else "cond_tt"]), 2),
            "norm_obs_dim": info["obs_dim"], "norm_deg": int(info["degenerate"]),
            "unnorm_only_deg_flip": int((info_unnorm["obs_dim"] != info_orig["obs_dim"]) and (info["obs_dim"] == info_orig["obs_dim"])),
            "dom_cl_share": round(dom_cl_share, 4),
        })

        last_diag = {
            "status": "GEOMETRIC_DEGENERACY" if is_deg else "SUCCESS",
            "iteration": it, "n_total": n_total, "obs_dim": obs_dim,
            "degenerate": bool(is_deg or (not opt_ok)),
            "used_6dof": use_6dof, "opt_success": opt_ok,
        }
        if not opt_ok:
            break

    return X, {
        "c3_diag": last_diag,
        "iter_logs": iter_logs,
        "conf_logs": conf_logs,
        "obs_cmp_logs": obs_cmp_logs,
        "pid_sets": pid_sets_out,
        "t_conf_s": round(t_conf_tot, 5),
        "t_solve_s": round(t_solve_tot, 5),
    }


def run_fixed_state_linear_analysis(
    z107: Any,
    z_sfm: Any,
    *,
    seq: str,
    cond: str,
    iters: tuple[int, ...] = (0, 1),
) -> list[dict[str, Any]]:
    """Fixed-state linearized comparison of A0-A3 on A0's exact X_before and correspondences."""
    lm_seg = z_sfm["lm_seg_id"]
    lm_anc = z_sfm["lm_anc_fid"]
    lm_pid = z_sfm["lm_pid"]
    lm_eig = z_sfm["lm_pca_eig_asc"]
    lm_has_n = z_sfm["lm_has_n"]
    lm_w_dist = z_sfm["lm_sfm_w"]
    lm_nbr = z_sfm["lm_pca_nbr_idx"]
    nbr_cnt = np.where(lm_nbr[:, 0] >= 0, 15, 0)
    lm_w_pca, lm_q, lm_pst = compute_pca_confidence(lm_eig, lm_has_n, nbr_counts=nbr_cnt)
    sap = {(int(lm_seg[i]), int(lm_anc[i]), int(lm_pid[i])): i for i in range(len(lm_pid))}

    rows = []
    for it in iters:
        pfx = f"it{it}"
        is_fine = it >= 3
        P_c = z107[f"{pfx}_P_c"]
        C_p = z107[f"{pfx}_C_p"]
        N_p = z107[f"{pfx}_N_p"]
        G_id = z107[f"{pfx}_G_id"]
        seg_a = z107[f"{pfx}_seg"]
        anc_a = z107[f"{pfx}_anc"]
        pid_a = z107[f"{pfx}_pid"]
        cid_a = z107[f"{pfx}_cid"]
        Xb = z107[f"{pfx}_X_before"]
        R0, t0 = Xb[:3, :3], Xb[:3, 3]
        idxs = np.array([sap[(int(s), int(a), int(p))] for s, a, p in zip(seg_a, anc_a, pid_a)], dtype=np.int64)
        wd = lm_w_dist[idxs]
        wp = lm_w_pca[idxs]
        r0_pre = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
        a_irls = 1.0 / (1.0 + (r0_pre / F_SCALE) ** 2)

        for mode in MODES:
            c_raw = combine_confidence(mode, wd, wp)
            c_tilde, nf, _ = normalize_confidence(c_raw, a_irls)
            info = weighted_6dof_info(P_c, C_p, N_p, R0, t0, c_tilde, f_scale=F_SCALE, eig_thresh=EIG_THRESH, rot_eig_thresh=ROT_EIG_THRESH, is_fine=is_fine)
            V_obs = info["V_obs"]
            if info["obs_dim"] > 0:
                Hs = V_obs.T @ info["H_tt"] @ V_obs
                gs = V_obs.T @ info["g_t"]
                dx = -(V_obs @ (np.linalg.pinv(Hs) @ gs))
            else:
                dx = np.zeros(3)
            w_eff = info["w_eff"]
            hzz_all = w_eff * (info["J_t"][:, 2] ** 2)
            gz_all = w_eff * info["r0"] * info["J_t"][:, 2]
            hzz_tot = max(float(np.sum(hzz_all)), 1e-12)
            gz_tot = max(float(np.sum(np.abs(gz_all))), 1e-12)

            row = {
                "seq": seq, "cond": cond, "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
                "mode": mode, "n_total": len(pid_a), "norm_factor": round(nf, 5),
                "lin_dtx_cm": round(float(dx[0]) * 100.0, 4),
                "lin_dty_cm": round(float(dx[1]) * 100.0, 4),
                "lin_dtz_cm": round(float(dx[2]) * 100.0, 4),
                "hzz_g_pct": round(100.0 * float(np.sum(hzz_all[G_id == 0])) / hzz_tot, 2),
                "hzz_wx_pct": round(100.0 * float(np.sum(hzz_all[G_id == 1])) / hzz_tot, 2),
                "hzz_wy_pct": round(100.0 * float(np.sum(hzz_all[G_id == 2])) / hzz_tot, 2),
                "gz_wx_pct": round(100.0 * float(np.sum(np.abs(gz_all[G_id == 1]))) / gz_tot, 2),
                "lam_min": round(float(info["eig_tt"][0]), 3),
                "obs_dim": info["obs_dim"],
            }
            if seq == "04" and cond == "E3_PGO_SEG" and it == 1:
                for cid_t, nm in ((7, "cid7"), (63, "cid63")):
                    mc = (G_id == 1) & (cid_a == cid_t)
                    row[f"{nm}_w_pct"] = round(100.0 * float(np.sum(w_eff[mc])) / max(float(np.sum(w_eff)), 1e-12), 3)
                    row[f"{nm}_hzz_pct"] = round(100.0 * float(np.sum(hzz_all[mc])) / hzz_tot, 2)
                    row[f"{nm}_gz_pct"] = round(100.0 * float(np.sum(np.abs(gz_all[mc]))) / gz_tot, 2)
                    row[f"{nm}_gz_signed"] = round(float(np.sum(gz_all[mc])), 4)
            rows.append(row)
    return rows
