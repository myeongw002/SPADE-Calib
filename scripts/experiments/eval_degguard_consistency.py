#!/usr/bin/env python3
"""SPADE-EXP-097: DegGuard Consistency & Update Safety Ablation (D0-D4).

Strictly isolates DegGuard robust-scale consistency and degenerate-state update policies
on frozen N3_METRIC_RELATIVE (GLIM64 batch64_times, base commit 75b7f85).

Conditions:
  - D0: Legacy baseline (c_scale = max(f_scale, 0.5*mp_g) in Coarse, V_obs from H_tt, accept Fine deg).
  - D1: Consistent robust weight ONLY (c_scale = f_scale = 0.10 in Coarse & Fine).
  - D2: D1 + reject Fine updates when GEOMETRIC_DEGENERACY (X_accepted = X_before).
  - D3: D1 + terminate & restore full 6-DoF X_ground_pre on first Fine GEOMETRIC_DEGENERACY.
  - D4: D1 + experimental conservative Coarse V_obs from Schur H_t_marg (Fine == D1).

Zero edits to existing default solvers, correspondence rules, thresholds, f_scale, DT, or BIC.
GT is used strictly for post-hoc evaluation.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import eval_c3_degguard_all11 as c3_mod
import eval_p1_ablation_all11 as p1_mod
import run_scale_weighting_final as w
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_dt_rfixed
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval, solve_dt_refine_v2
from eval_pbacalib_rayplane import extract_window_with_poses
from m3_ground_filter import filter_ground_correspondences
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
)

ALL_MODES = ("D0", "D1", "D2", "D3", "D4")
PHASE1_SEQS = ("01", "04", "06", "07")
ALL_SEQS = ("00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10")
EXPECTED_D0_P1 = {
    "01": (127.57, 122.70),
    "04": (41.84, 18.76),
    "06": (4.60, 1.75),
    "07": (2.85, 3.02),
}


def compute_6dof_information_checked(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    c_scale: float,
    *,
    rcond: float = 1e-9,
) -> dict:
    """Cauchy IRLS information blocks with symmetry, finiteness, and orthogonality checks."""
    if not np.isfinite(c_scale) or c_scale <= 0.0:
        raise ValueError(f"Invalid c_scale={c_scale}")
    q = P_c - t0
    pl0 = q @ R0
    r0 = np.einsum("ij,ij->i", pl0 - C_p, N_p)
    w_eff = 1.0 / (1.0 + (r0 / c_scale) ** 2)

    U_c = N_p @ R0.T
    J_R = -np.cross(q, U_c)

    H_tt = (U_c * w_eff[:, None]).T @ U_c
    H_RR = (J_R * w_eff[:, None]).T @ J_R
    H_Rt = (J_R * w_eff[:, None]).T @ (-U_c)
    H_tt = 0.5 * (H_tt + H_tt.T)
    H_RR = 0.5 * (H_RR + H_RR.T)

    if not (np.all(np.isfinite(H_tt)) and np.all(np.isfinite(H_RR)) and np.all(np.isfinite(H_Rt))):
        raise ValueError("Non-finite values in information matrix")

    H_RR_pinv = np.linalg.pinv(H_RR, rcond=rcond)
    H_t_marg = H_tt - H_Rt.T @ H_RR_pinv @ H_Rt
    H_t_marg = 0.5 * (H_t_marg + H_t_marg.T)

    eig_tt, vec_tt = np.linalg.eigh(H_tt)
    eig_tm, vec_tm = np.linalg.eigh(H_t_marg)
    eig_rr, vec_rr = np.linalg.eigh(H_RR)
    return {
        "U_c": U_c,
        "w_eff": w_eff,
        "r0": r0,
        "H_tt": H_tt,
        "H_RR": H_RR,
        "H_Rt": H_Rt,
        "H_t_marg": H_t_marg,
        "eig_tt": eig_tt,
        "vec_tt": vec_tt,
        "eig_tm": eig_tm,
        "vec_tm": vec_tm,
        "eig_rr": eig_rr,
        "vec_rr": vec_rr,
        "rcond": float(rcond),
        "orth_err_tt": float(np.max(np.abs(vec_tt.T @ vec_tt - np.eye(3)))),
        "orth_err_tm": float(np.max(np.abs(vec_tm.T @ vec_tm - np.eye(3)))),
        "cond_tt": float(eig_tt[-1] / max(eig_tt[0], 1e-12)),
        "cond_tm": float(eig_tm[-1] / max(eig_tm[0], 1e-12)),
    }


def _cauchy_cost(r: np.ndarray, f_scale: float) -> float:
    f2 = f_scale * f_scale
    return float(0.5 * f2 * np.sum(np.log1p((r * r) / f2)))


def solve_p2plane_degguard_mode(
    X_init: np.ndarray,
    seg_items: list[dict],
    *,
    mode: str = "D0",
    X_gt: np.ndarray | None = None,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    f_scale: float = 0.10,
    eig_thresh: float = 1.0,
    rot_eig_thresh: float = 10.0,
    use_schur_deg: bool = True,
    legacy_c3_fine_match: bool = True,
    coarse_wall_gate_m: float = 2.20,
    rcond: float = 1e-9,
) -> tuple[np.ndarray, dict, list[dict]]:
    """Independent EXP-097 wrapper supporting D0, D1, D2, D3, D4."""
    if mode not in ALL_MODES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {ALL_MODES}")

    X = X_init.copy()
    X_gnd_pre = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [coarse_wall_gate_m, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3

    iter_rows: list[dict] = []
    last_diag = {
        "status": "INSUFFICIENT_CORRESPONDENCES",
        "iteration": -1,
        "n_total": 0,
        "n_groups": [0, 0, 0],
        "obs_dim": 0,
        "degenerate": True,
        "used_6dof": False,
        "fallback_applied": False,
        "fallback_reason": "",
    }

    for it in range(len(radii)):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]
        is_fine = it >= fine_start_it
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
                cand_ok = valid_cand & np.where(has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh)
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

        n_total = int(sum(len(a) for a in all_pc))
        if n_total < 20:
            n_groups = [int(np.sum(np.concatenate(all_grp) == g)) for g in range(3)] if all_grp else [0, 0, 0]
            e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
            iter_rows.append({
                "mode": mode, "iter": it, "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
                "c_scale": np.nan, "f_scale": f_scale, "n_total": n_total,
                "n_gnd": n_groups[0], "n_wx": n_groups[1], "n_wy": n_groups[2],
                "status": "INSUFFICIENT_CORRESPONDENCES", "degenerate": True,
                "obs_dim": 0, "accepted": False, "reason": "insufficient_correspondences",
                "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
                "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
                "r_deg": e_acc["r_deg"],
            })
            last_diag = {
                "status": "INSUFFICIENT_CORRESPONDENCES", "iteration": it,
                "n_total": n_total, "n_groups": n_groups, "obs_dim": 0,
                "degenerate": True, "used_6dof": False,
                "fallback_applied": False, "fallback_reason": "",
            }
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_id = np.concatenate(all_grp)
        n_groups = [int(np.sum(G_id == g)) for g in range(3)]

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        # Independent variable 1: c_scale
        if mode == "D0":
            c_scale = max(f_scale, 0.5 * mp_g) if not is_fine else f_scale
        else:
            c_scale = f_scale

        info = compute_6dof_information_checked(P_c, C_p, N_p, R0, t0, c_scale, rcond=rcond)
        eig_tt, vec_tt = info["eig_tt"], info["vec_tt"]
        eig_tm, vec_tm = info["eig_tm"], info["vec_tm"]
        eig_rr = info["eig_rr"]
        U_c = info["U_c"]
        r_before = info["r0"]

        # Independent variable 2: Coarse observable subspace basis (D4 uses H_t_marg in Coarse only)
        if mode == "D4" and (not is_fine):
            basis_name = "H_t_marg"
            basis_eigs, basis_vecs = eig_tm, vec_tm
        else:
            basis_name = "H_tt"
            basis_eigs, basis_vecs = eig_tt, vec_tt

        obs_mask = basis_eigs >= eig_thresh
        obs_dim = int(np.sum(obs_mask))
        t_deg = obs_dim < 3
        schur_deg = (float(eig_tm[0]) < eig_thresh) or (float(eig_rr[0]) < rot_eig_thresh)
        is_degenerate = (t_deg or schur_deg) if (is_fine and use_schur_deg) else t_deg
        weak_vec = basis_vecs[:, 0]

        # D3: Terminate immediately and restore X_ground_pre on FIRST Fine GEOMETRIC_DEGENERACY
        if mode == "D3" and is_fine and is_degenerate:
            X = X_gnd_pre.copy()
            e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
            iter_rows.append({
                "mode": mode, "iter": it, "stage": f"Fine_it{it}",
                "c_scale": round(c_scale, 4), "f_scale": round(f_scale, 4),
                "n_total": n_total, "n_gnd": n_groups[0], "n_wx": n_groups[1], "n_wy": n_groups[2],
                "htt_eig0": round(float(eig_tt[0]), 6), "htt_eig1": round(float(eig_tt[1]), 6), "htt_eig2": round(float(eig_tt[2]), 6),
                "htm_eig0": round(float(eig_tm[0]), 6), "htm_eig1": round(float(eig_tm[1]), 6), "htm_eig2": round(float(eig_tm[2]), 6),
                "hrr_eig0": round(float(eig_rr[0]), 4),
                "weak_x": round(float(weak_vec[0]), 5), "weak_y": round(float(weak_vec[1]), 5), "weak_z": round(float(weak_vec[2]), 5),
                "basis": basis_name, "obs_dim": obs_dim, "used_6dof": False,
                "t_deg": bool(t_deg), "schur_deg": bool(schur_deg), "degenerate": True,
                "status": "GEOMETRIC_DEGENERACY", "opt_status": None, "opt_nfev": 0,
                "accepted": False, "reason": "fallback_ground_pre",
                "prop_dtx_cm": 0.0, "prop_dty_cm": 0.0, "prop_dtz_cm": 0.0,
                "acc_dtx_cm": round(float((X[0, 3] - t0[0]) * 100.0), 4),
                "acc_dty_cm": round(float((X[1, 3] - t0[1]) * 100.0), 4),
                "acc_dtz_cm": round(float((X[2, 3] - t0[2]) * 100.0), 4),
                "acc_weak_proj_cm": round(float(np.dot(weak_vec, X[:3, 3] - t0) * 100.0), 4),
                "cost_before": round(_cauchy_cost(r_before, f_scale), 6), "cost_after": np.nan,
                "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
                "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
                "r_deg": e_acc["r_deg"], "m3_rem": m3_rem_tot,
            })
            last_diag = {
                "status": "GEOMETRIC_DEGENERACY", "iteration": it,
                "n_total": n_total, "n_groups": n_groups,
                "eigvals_htt": [round(float(v), 4) for v in eig_tt],
                "eigvals_ht_marg": [round(float(v), 4) for v in eig_tm],
                "eigvals_hrr": [round(float(v), 4) for v in eig_rr],
                "obs_dim": obs_dim, "degenerate": True, "used_6dof": False,
                "opt_success": False, "opt_status": None,
                "fallback_applied": True, "fallback_reason": "fallback_ground_pre",
            }
            break

        if obs_dim == 0:
            e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
            iter_rows.append({
                "mode": mode, "iter": it, "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
                "c_scale": round(c_scale, 4), "f_scale": round(f_scale, 4),
                "n_total": n_total, "n_gnd": n_groups[0], "n_wx": n_groups[1], "n_wy": n_groups[2],
                "htt_eig0": round(float(eig_tt[0]), 6), "htm_eig0": round(float(eig_tm[0]), 6),
                "basis": basis_name, "obs_dim": 0, "degenerate": True,
                "status": "GEOMETRIC_DEGENERACY", "accepted": False, "reason": "obs_dim_zero",
                "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
                "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
                "r_deg": e_acc["r_deg"],
            })
            last_diag = {
                "status": "GEOMETRIC_DEGENERACY", "iteration": it,
                "n_total": n_total, "n_groups": n_groups, "obs_dim": 0,
                "degenerate": True, "used_6dof": False,
                "fallback_applied": False, "fallback_reason": "obs_dim_zero",
            }
            break

        V_obs = basis_vecs[:, obs_mask]
        use_6dof = is_fine and (not is_degenerate)

        if use_6dof:
            def fun_6dof(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

            res = least_squares(
                fun_6dof, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale,
                x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
            )
            X_prop = np.eye(4, dtype=np.float64)
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + res.x[3:6]
        else:
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0

            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta

            res = least_squares(
                fun_sub, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=f_scale,
                x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9,
            )
            X_prop = X.copy()
            X_prop[:3, 3] = t0 + V_obs @ res.x

        opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
        if not opt_ok:
            accepted = False
            reason = f"rejected_opt_failure_status_{int(res.status)}"
            X_acc = X.copy()
        elif mode == "D2" and is_fine and is_degenerate:
            accepted = False
            reason = "rejected_fine_degenerate"
            X_acc = X.copy()
        else:
            accepted = True
            reason = "accepted_deg_no_guard" if is_degenerate else "accepted_ok"
            X_acc = X_prop.copy()

        prop_dt = (X_prop[:3, 3] - t0) * 100.0
        acc_dt = (X_acc[:3, 3] - t0) * 100.0
        weak_proj_cm = float(np.dot(weak_vec, X_acc[:3, 3] - t0) * 100.0)
        r_after = np.einsum("ij,ij->i", (P_c - X_acc[:3, 3]) @ X_acc[:3, :3] - C_p, N_p)
        X = X_acc

        e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
        step_status = "OPTIMIZER_FAILURE" if not opt_ok else ("GEOMETRIC_DEGENERACY" if is_degenerate else "SUCCESS")
        iter_rows.append({
            "mode": mode, "iter": it, "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
            "c_scale": round(c_scale, 4), "f_scale": round(f_scale, 4),
            "n_total": n_total, "n_gnd": n_groups[0], "n_wx": n_groups[1], "n_wy": n_groups[2],
            "htt_eig0": round(float(eig_tt[0]), 6), "htt_eig1": round(float(eig_tt[1]), 6), "htt_eig2": round(float(eig_tt[2]), 6),
            "htm_eig0": round(float(eig_tm[0]), 6), "htm_eig1": round(float(eig_tm[1]), 6), "htm_eig2": round(float(eig_tm[2]), 6),
            "hrr_eig0": round(float(eig_rr[0]), 4),
            "weak_x": round(float(weak_vec[0]), 5), "weak_y": round(float(weak_vec[1]), 5), "weak_z": round(float(weak_vec[2]), 5),
            "basis": basis_name, "obs_dim": obs_dim, "used_6dof": bool(use_6dof),
            "t_deg": bool(t_deg), "schur_deg": bool(schur_deg), "degenerate": bool(is_degenerate),
            "status": step_status, "opt_status": int(res.status), "opt_nfev": int(res.nfev),
            "accepted": bool(accepted), "reason": reason,
            "prop_dtx_cm": round(float(prop_dt[0]), 4), "prop_dty_cm": round(float(prop_dt[1]), 4), "prop_dtz_cm": round(float(prop_dt[2]), 4),
            "acc_dtx_cm": round(float(acc_dt[0]), 4), "acc_dty_cm": round(float(acc_dt[1]), 4), "acc_dtz_cm": round(float(acc_dt[2]), 4),
            "acc_weak_proj_cm": round(weak_proj_cm, 4),
            "cost_before": round(_cauchy_cost(r_before, f_scale), 6),
            "cost_after": round(_cauchy_cost(r_after, f_scale), 6),
            "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
            "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
            "r_deg": e_acc["r_deg"], "m3_rem": m3_rem_tot,
        })
        last_diag = {
            "status": step_status, "iteration": it,
            "n_total": n_total, "n_groups": n_groups,
            "eigvals_htt": [round(float(v), 4) for v in eig_tt],
            "eigvals_ht_marg": [round(float(v), 4) for v in eig_tm],
            "eigvals_hrr": [round(float(v), 4) for v in eig_rr],
            "obs_dim": obs_dim, "degenerate": bool(is_degenerate or (not opt_ok)),
            "used_6dof": bool(use_6dof), "opt_success": opt_ok, "opt_status": int(res.status),
            "fallback_applied": False, "fallback_reason": "",
        }
        if not opt_ok:
            break

    return X, last_diag, iter_rows


def _run_dt_with_nfev(X_in: np.ndarray, dt_frames: list[dict], K_mat: np.ndarray, dt_mode: str) -> tuple[np.ndarray, dict]:
    """Call unmodified solve_dt_rfixed / solve_dt_refine_v2 while counting least_squares nfev."""
    nfevs: list[int] = []
    if dt_mode == "rfixed":
        orig_ls = c3_mod.least_squares
        def _wrap(*a, **kw):
            r = orig_ls(*a, **kw)
            nfevs.append(int(r.nfev))
            return r
        c3_mod.least_squares = _wrap
        try:
            X_out, dg = solve_dt_rfixed(X_in, dt_frames, K_mat, oob_penalty=True)
        finally:
            c3_mod.least_squares = orig_ls
    else:
        orig_ls = p1_mod.least_squares
        def _wrap(*a, **kw):
            r = orig_ls(*a, **kw)
            nfevs.append(int(r.nfev))
            return r
        p1_mod.least_squares = _wrap
        try:
            X_out, dg = solve_dt_refine_v2(X_in, dt_frames, K_mat, rot_prior_deg=None, oob_penalty=True)
        finally:
            p1_mod.least_squares = orig_ls
    dg_out = dict(dg)
    dg_out["dt_mode"] = dt_mode
    dg_out["dt_nfev_total"] = int(sum(nfevs))
    dg_out["dt_nfev_iters"] = nfevs
    return X_out, dg_out


def prepare_seq_bundle(seq: str) -> dict:
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64_raw = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    ref = estimate_reference_scale(p64_raw, lidar_min_baseline_m=0.5)
    assert ref.valid, f"s_ref failed on {seq}: {ref.failure_reason}"
    p64_metric = normalize_motion_pairs(p64_raw, ref.s_ref).pairs

    ev = estimate_pair_scales_mode(
        p64_metric, X0_t0, d.ss, mode="N3_METRIC_RELATIVE", s_ref=ref.s_ref, lidar_min_baseline_m=0.5
    )
    part, _ = exact_within_dp_partition_with_ev(
        p64_metric, ev, n_frames, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    mask = ev.valid & (part.groups(p64_metric) >= 0)
    fit, _, _, _, _ = w.model(p64_metric, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit.T_camera_lidar
    alpha_k = np.asarray(fit.scales, dtype=np.float64)

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K_mat = load_kitti_K2(seq)

    items = []
    for k, (a, b) in enumerate(part.intervals):
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_poses(
                k, max(sa, smid - 40), min(sb, smid + 41), float(alpha_k[k]), d, T_glim,
                lidar_dir, norm_scene.images_2d, norm_scene.tracks,
            )
            if it is not None:
                items.append(it)
    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals(items)

    X_pre, gnd_diag = estimate_ground_offset_prealign(X_he, items)
    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)
    return {
        "seq": seq, "s_ref": float(ref.s_ref), "K_seg": len(part.intervals),
        "X_gt": d.xgt, "X_he": X_he, "X_pre": X_pre, "gnd_diag": gnd_diag,
        "items": items, "dt_frames": dt_frames, "K_mat": K_mat,
    }


def compute_subset_summary(rows: list[dict], modes: tuple[str, ...], subsets: dict[str, list[str]]) -> tuple[dict, list[dict]]:
    by = {(r["method"], r["seq"]): r for r in rows}
    summary = {}
    paired = []
    for sname, sseqs in subsets.items():
        sseqs = [s for s in sseqs if ("D0", s) in by]
        if not sseqs:
            continue
        summary[sname] = {}
        for m in modes:
            st = np.array([by[(m, s)]["c3_t_cm"] for s in sseqs])
            sr = np.array([by[(m, s)]["c3_r_deg"] for s in sseqs])
            dt = np.array([by[(m, s)]["dt_t_cm"] for s in sseqs])
            dr = np.array([by[(m, s)]["dt_r_deg"] for s in sseqs])
            summary[sname][m] = {
                "c3_t_mean_cm": round(float(np.mean(st)), 2),
                "c3_t_med_cm": round(float(np.median(st)), 2),
                "c3_r_mean_deg": round(float(np.mean(sr)), 3),
                "dt_t_mean_cm": round(float(np.mean(dt)), 2),
                "dt_t_med_cm": round(float(np.median(dt)), 2),
                "dt_r_mean_deg": round(float(np.mean(dr)), 3),
                "dt_r_med_deg": round(float(np.median(dr)), 3),
                "lt5": f"{int(np.sum(dt < 5.0))}/{len(sseqs)}",
                "lt10": f"{int(np.sum(dt < 10.0))}/{len(sseqs)}",
            }
            if m != "D0":
                for stg, tkey, rkey in [("C3", "c3_t_cm", "c3_r_deg"), ("DT", "dt_t_cm", "dt_r_deg")]:
                    t0 = np.array([by[("D0", s)][tkey] for s in sseqs])
                    t1 = np.array([by[(m, s)][tkey] for s in sseqs])
                    r0 = np.array([by[("D0", s)][rkey] for s in sseqs])
                    r1 = np.array([by[(m, s)][rkey] for s in sseqs])
                    diff = t1 - t0
                    paired.append({
                        "subset": sname, "stage": stg, "compare": f"D0->{m}",
                        "dt_mean_cm": round(float(np.mean(diff)), 3),
                        "dt_med_cm": round(float(np.median(diff)), 3),
                        "dr_mean_deg": round(float(np.mean(r1 - r0)), 4),
                        "imp": int(np.sum(diff < -0.05)),
                        "deg": int(np.sum(diff > 0.05)),
                        "same": int(np.sum(np.abs(diff) <= 0.05)),
                    })
    return summary, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=[1, 2], required=True)
    parser.add_argument("--modes", nargs="+", default=None)
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results/degguard_consistency_20261222")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == 1:
        seqs = tuple(args.seqs or PHASE1_SEQS)
        modes = tuple(args.modes or ALL_MODES)
        tag = "phase1"
    else:
        seqs = tuple(args.seqs or ALL_SEQS)
        modes = tuple(args.modes or ("D0", "D1"))
        tag = "phase2"

    ablation_rows: list[dict] = []
    iter_rows_all: list[dict] = []
    forced_dt_rows: list[dict] = []

    for seq in seqs:
        t0 = time.time()
        b = prepare_seq_bundle(seq)
        e_he = pack_eval(b["X_he"], b["X_gt"])
        e_pre = pack_eval(b["X_pre"], b["X_gt"])
        for mode in modes:
            X_c3, c3_dg, irows = solve_p2plane_degguard_mode(
                b["X_pre"], b["items"], mode=mode, X_gt=b["X_gt"],
                eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True,
            )
            for r in irows:
                iter_rows_all.append({"seq": seq, **r})

            deg = bool(c3_dg["degenerate"])
            auto_dt_mode = "rfixed" if deg else "6dof"
            X_dt, dt_dg = _run_dt_with_nfev(X_c3, b["dt_frames"], b["K_mat"], auto_dt_mode)

            ec3 = pack_eval(X_c3, b["X_gt"])
            edt = pack_eval(X_dt, b["X_gt"])

            # Verify D0 C3 matches EXP-096 / 875c6b8 strictly (<= 0.02 cm); log DT delta transparently
            # (Seq 01 degenerate DT rfixed can shift ~0.9 cm from 2.8e-11 m input noise via diff_step=1e-4).
            if mode == "D0" and seq in EXPECTED_D0_P1:
                exp_c3, exp_dt = EXPECTED_D0_P1[seq]
                assert abs(ec3["t_cm"] - exp_c3) <= 0.02, f"D0 C3 mismatch on {seq}: {ec3['t_cm']} vs {exp_c3}"
                if abs(edt["t_cm"] - exp_dt) > 0.02:
                    print(f"  [NOTE] seq {seq} D0 DT={edt['t_cm']:.2f} vs 875c6b8={exp_dt:.2f}cm "
                          f"(C3 exact={ec3['t_cm']:.2f} vs {exp_c3:.2f}cm; DT finite-diff sensitivity)", flush=True)

            ablation_rows.append({
                "phase": tag, "method": mode, "seq": seq, "s_ref": round(b["s_ref"], 6), "K": b["K_seg"],
                "he_t_cm": e_he["t_cm"], "he_r_deg": e_he["r_deg"],
                "pre_t_cm": e_pre["t_cm"], "pre_r_deg": e_pre["r_deg"],
                "c3_t_cm": ec3["t_cm"], "c3_tx_cm": ec3["xyz_cm"][0], "c3_ty_cm": ec3["xyz_cm"][1], "c3_tz_cm": ec3["xyz_cm"][2],
                "c3_r_deg": ec3["r_deg"], "c3_status": c3_dg["status"], "c3_deg": deg,
                "c3_obs_dim": int(c3_dg["obs_dim"]), "c3_n_total": int(c3_dg["n_total"]),
                "c3_fallback": bool(c3_dg.get("fallback_applied", False)),
                "dt_mode": auto_dt_mode, "dt_t_cm": edt["t_cm"],
                "dt_tx_cm": edt["xyz_cm"][0], "dt_ty_cm": edt["xyz_cm"][1], "dt_tz_cm": edt["xyz_cm"][2],
                "dt_r_deg": edt["r_deg"], "dt_opt_ok": bool(dt_dg.get("opt_success", False)),
                "dt_nfev": int(dt_dg.get("dt_nfev_total", 0)),
                "dt_med_px": dt_dg.get("med_dt_px"),
            })
            print(
                f"[{tag} seq {seq} {mode}] C3={ec3['t_cm']:6.2f}/{ec3['r_deg']:.3f}d (deg={str(deg):5s}, fb={c3_dg.get('fallback_applied', False)}) "
                f"| DT({auto_dt_mode:6s})={edt['t_cm']:6.2f}/{edt['r_deg']:.3f}d nfev={dt_dg['dt_nfev_total']:3d}",
                flush=True,
            )

            # Section 8: Forced same-DT-mode check on seq 01 and 04 in Phase 1
            if args.phase == 1 and seq in ("01", "04"):
                for fmode in ("rfixed", "6dof"):
                    X_f, dg_f = _run_dt_with_nfev(X_c3, b["dt_frames"], b["K_mat"], fmode)
                    ef = pack_eval(X_f, b["X_gt"])
                    forced_dt_rows.append({
                        "seq": seq, "method": mode, "forced_dt_mode": fmode,
                        "c3_t_cm": ec3["t_cm"], "c3_r_deg": ec3["r_deg"], "c3_deg": deg,
                        "dt_t_cm": ef["t_cm"], "dt_r_deg": ef["r_deg"],
                        "dt_opt_ok": bool(dg_f.get("opt_success", False)),
                        "dt_nfev": int(dg_f.get("dt_nfev_total", 0)),
                        "dt_med_px": dg_f.get("med_dt_px"),
                    })
        print(f"  -> seq {seq} done in {time.time() - t0:.1f}s", flush=True)

    if args.phase == 1:
        suffix = "_phase1"
        with (out_dir / f"degguard_ablation{suffix}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys())); wr.writeheader(); wr.writerows(ablation_rows)
        with (out_dir / f"degguard_iteration_trace{suffix}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(iter_rows_all[0].keys())); wr.writeheader(); wr.writerows(iter_rows_all)
        if forced_dt_rows:
            with (out_dir / "degguard_forced_dt_mode_01_04.csv").open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(forced_dt_rows[0].keys())); wr.writeheader(); wr.writerows(forced_dt_rows)
        print(f"\n=== PHASE 1 Seq 01 Coarse_it0 COMPARISON ===")
        for r in iter_rows_all:
            if r["seq"] == "01" and r["iter"] == 0:
                print(
                    f"  {r['mode']}: basis={r['basis']:8s} eig0(Htt)={r['htt_eig0']:.4f} eig0(Htm)={r['htm_eig0']:.4f} "
                    f"obs={r['obs_dim']} weak=[{r['weak_x']},{r['weak_y']},{r['weak_z']}] "
                    f"prop_dtx={r['prop_dtx_cm']:+.2f} acc_dtx={r['acc_dtx_cm']:+.2f} "
                    f"weak_proj={r['acc_weak_proj_cm']:+.2f} L2={r['t_l2_cm']:.2f}cm"
                )
        return

    # Phase 2: write canonical required outputs
    with (out_dir / "degguard_ablation_per_seq.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys())); wr.writeheader(); wr.writerows(ablation_rows)
    with (out_dir / "degguard_iteration_trace.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(iter_rows_all[0].keys())); wr.writeheader(); wr.writerows(iter_rows_all)

    subsets = {
        "All_11": list(ALL_SEQS),
        "NonHwy_10": [s for s in ALL_SEQS if s != "01"],
        "Normal_9": [s for s in ALL_SEQS if s not in ("01", "04")],
        "Phase1_4": list(PHASE1_SEQS),
        "Remaining_7": [s for s in ALL_SEQS if s not in PHASE1_SEQS],
    }
    summary_subs, paired_rows = compute_subset_summary(ablation_rows, modes, subsets)
    with (out_dir / "degguard_paired_comparison.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys())); wr.writeheader(); wr.writerows(paired_rows)

    (out_dir / "degguard_summary.json").write_text(json.dumps({
        "git_commit": get_git_commit(),
        "modes": list(modes),
        "seqs": list(seqs),
        "subsets": summary_subs,
        "paired": paired_rows,
        "per_seq": ablation_rows,
    }, indent=2))

    print("\n=== PHASE 2 SUBSET SUMMARY (KITTI 00-10) ===")
    for sname in ("All_11", "NonHwy_10", "Normal_9", "Phase1_4", "Remaining_7"):
        if sname not in summary_subs:
            continue
        print(f"\n--- {sname} ---")
        for m, st in summary_subs[sname].items():
            print(f"  {m}: C3={st['c3_t_mean_cm']:6.2f}/{st['c3_t_med_cm']:5.2f}cm ({st['c3_r_mean_deg']:.3f}d) "
                  f"| DT={st['dt_t_mean_cm']:6.2f}/{st['dt_t_med_cm']:5.2f}cm ({st['dt_r_mean_deg']:.3f}d) <5={st['lt5']} <10={st['lt10']}")


if __name__ == "__main__":
    main()
