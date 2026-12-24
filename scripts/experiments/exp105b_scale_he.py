#!/usr/bin/env python3
"""SPADE-EXP-105B Agent A: Scale Segmentation, Motion-Pair Comparison, and Multi-Scale HE.

Compares 3 conditions across ALL 11 KITTI odometry sequences (00-10):
  - S0_GLIM_ADAPTIVE      : GLIM64 motion pairs + Adaptive DP + Multi-scale HE
                            (regression-verified against all11_cache/seq_{s}_base.npz)
  - S1_HBA_FIXED_BOUNDARY : HBA motion pairs + GLIM64 (S0) fixed boundaries + Multi-scale HE
                            (diagnostic condition isolating boundary change; HBA's own s_ref/X0_t0)
  - S2_HBA_ADAPTIVE       : HBA motion pairs + HBA Adaptive DP + HBA Multi-scale HE
                            (primary input for M3_HBA)

Strictly read-only on src/, EXP-104/104B/105A outputs, and GLIM64 originals.
GT is NEVER passed into any solver, gating, segmentation, or initialization step.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_scale_consistency_vs_accuracy import (
    compute_gt_cam2_relative_translations,
    estimate_robust_segment_scale,
)
from exp105b_common import (
    ALL_SEQS,
    CACHE_DIR,
    DEFAULT_ALL11_CACHE,
    G64_PATTERN,
    HBA_TRAJ_PATTERN,
    KITTI,
    OUT_DIR,
    load_glim_se3_with_ts,
    load_hba_se3_with_meta,
    write_csv,
)
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_motion_pairs,
)

FOCUS_SEQS = ("01", "04", "06", "08", "09")
REG_TOL = 1e-6


def _safe_stats(arr: np.ndarray, prefix: str) -> dict[str, float]:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_med": float("nan"),
            f"{prefix}_p95": float("nan"),
            f"{prefix}_max": float("nan"),
        }
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_med": float(np.median(x)),
        f"{prefix}_p95": float(np.percentile(x, 95)),
        f"{prefix}_max": float(np.max(x)),
    }


def _compute_residuals(pairs, part, X: np.ndarray, scales: np.ndarray, mask: np.ndarray, hs) -> dict[str, Any]:
    """Compute exact w.model residuals on used pairs."""
    g = part.groups(pairs)
    p = w.subset(pairs, mask)
    groups = g[mask]
    R, t = X[:3, :3], X[:3, 3]
    scale = np.nan_to_num(scales[groups], nan=0.0)
    left = p.Rb @ R
    right = R @ p.Ra
    rr = Rotation.from_matrix(np.swapaxes(left, 1, 2) @ right).as_rotvec()
    rt = np.einsum("nij,j->ni", p.Rb - np.eye(3), t) + scale[:, None] * p.tb - p.ta @ R.T
    sigma = np.r_[
        np.full(3, np.deg2rad(hs.sigma_relative_rotation_deg)),
        np.full(3, hs.sigma_relative_translation_m),
    ]
    r_norm = np.c_[rr, rt] / sigma
    rr_deg = np.rad2deg(np.linalg.norm(rr, axis=1))
    rt_cm = 100.0 * np.linalg.norm(rt, axis=1)
    r_norm_pair = np.linalg.norm(r_norm, axis=1)
    return {
        "rr_rad": rr,
        "rt_m": rt,
        "r_norm": r_norm,
        "rms_rot_res_deg": float(np.sqrt(np.mean(rr_deg**2))) if len(rr_deg) else float("nan"),
        "med_rot_res_deg": float(np.median(rr_deg)) if len(rr_deg) else float("nan"),
        "rms_trans_res_cm": float(np.sqrt(np.mean(rt_cm**2))) if len(rt_cm) else float("nan"),
        "med_trans_res_cm": float(np.median(rt_cm)) if len(rt_cm) else float("nan"),
        "rms_norm_res": float(np.sqrt(np.mean(r_norm**2))) if r_norm.size else float("nan"),
        "med_norm_res": float(np.median(r_norm_pair)) if len(r_norm_pair) else float("nan"),
    }


def _compute_he_observability(
    seq: str,
    condition: str,
    pairs,
    part,
    mask: np.ndarray,
    wr: np.ndarray,
    wt: np.ndarray,
    active: np.ndarray,
    X: np.ndarray,
    scales: np.ndarray,
    hs,
) -> dict[str, Any]:
    """Compute IRLS-weighted marginalized translation information matrix H_t_marg.

    Parameter vector: theta = [rotvec(3) [rad], t(3) [m], log_s(K_active)].
    Residual: exact w.model normalized residual [rr/sigma_r, rt/sigma_t].
    Robust norm: exact soft_l1 outer weights psi_j = w_j / sqrt(1 + r_j^2).
    Schur complement: H_t_marg = H_tt - H_tn pinv(H_nn) H_nt (units: m^-2).
    """
    used = (wr > 0) | (wt > 0)
    p = w.subset(pairs, used)
    g = part.groups(pairs)[used]
    n_pairs = int(p.count)
    k_act = int(len(active))
    act_map = {int(k): idx for idx, k in enumerate(active)}
    g_local = np.array([act_map.get(int(k), -1) for k in g], dtype=np.int64)

    R0, t0 = X[:3, :3], X[:3, 3]
    log_s0 = np.log(scales[active])
    sigma = np.r_[
        np.full(3, np.deg2rad(hs.sigma_relative_rotation_deg)),
        np.full(3, hs.sigma_relative_translation_m),
    ]
    base_w = np.repeat(np.c_[wr[used], wt[used]], 3, axis=1)  # (N, 6)

    def eval_r(theta: np.ndarray) -> np.ndarray:
        Q = Rotation.from_rotvec(theta[:3]).as_matrix() @ R0
        q = t0 + theta[3:6]
        s_act = np.exp(theta[6:])
        s_per_pair = np.zeros(n_pairs, dtype=np.float64)
        ok = g_local >= 0
        s_per_pair[ok] = s_act[g_local[ok]]
        rr = Rotation.from_matrix(np.swapaxes(p.Rb @ Q, 1, 2) @ (Q @ p.Ra)).as_rotvec()
        rt = np.einsum("nij,j->ni", p.Rb - np.eye(3), q) + s_per_pair[:, None] * p.tb - p.ta @ Q.T
        return (np.c_[rr, rt] / sigma).ravel()

    theta0 = np.r_[np.zeros(6, dtype=np.float64), log_s0]
    r0 = eval_r(theta0)
    psi = base_w.ravel() / np.sqrt(1.0 + r0 * r0)  # soft_l1 IRLS outer weight

    dim = 6 + k_act
    J = np.empty((6 * n_pairs, dim), dtype=np.float64)
    eps_r = 1e-6
    eps_t = 1e-6
    eps_s = 1e-6
    for j in range(dim):
        d = np.zeros(dim, dtype=np.float64)
        step = eps_r if j < 3 else (eps_t if j < 6 else eps_s)
        d[j] = step
        J[:, j] = (eval_r(theta0 + d) - eval_r(theta0 - d)) / (2.0 * step)

    # Check exact weighted soft_l1 gradient norm at converged solution
    grad = J.T @ (psi * r0)
    grad_inf = float(np.max(np.abs(grad)))

    # IRLS-weighted Hessian H = J^T diag(psi) J
    H_irls = (J.T * psi[None, :]) @ J
    H_irls = 0.5 * (H_irls + H_irls.T)

    # Unrobustified (base_w only) Hessian for cross-reference
    wb = base_w.ravel()
    H_unrob = (J.T * wb[None, :]) @ J
    H_unrob = 0.5 * (H_unrob + H_unrob.T)

    def schur_t(H: np.ndarray):
        t_idx = [3, 4, 5]
        n_idx = [0, 1, 2] + list(range(6, dim))
        H_tt = H[np.ix_(t_idx, t_idx)]
        H_tn = H[np.ix_(t_idx, n_idx)]
        H_nn = H[np.ix_(n_idx, n_idx)]
        H_m = H_tt - H_tn @ np.linalg.pinv(H_nn) @ H_tn.T
        H_m = 0.5 * (H_m + H_m.T)
        evals, evecs = np.linalg.eigh(H_m)
        return H_m, evals, evecs

    H_m, ev_m, ec_m = schur_t(H_irls)
    _, ev_u, _ = schur_t(H_unrob)
    lam_min, lam_mid, lam_max = (float(ev_m[0]), float(ev_m[1]), float(ev_m[2]))
    cond = float(lam_max / max(lam_min, 1e-30))
    sigma_t_worst_cm = float(100.0 / np.sqrt(max(lam_min, 1e-30))) if lam_min > 0 else float("inf")
    weak_dir = ec_m[:, 0]
    strong_dir = ec_m[:, 2]

    # Direct reference to run_scale_weighting_final.weighted_info (normalized units)
    winfo = w.weighted_info(pairs, part, X, scales, wr, wt, hs)

    psi_2d = psi.reshape(n_pairs, 6)
    sum_w_rot = float(np.sum(psi_2d[:, :3]) / 3.0)
    sum_w_trans = float(np.sum(psi_2d[:, 3:]) / 3.0)
    sum_base_t = float(np.sum(wt[used]))

    return {
        "seq": seq,
        "condition": condition,
        "is_focus_seq": seq in FOCUS_SEQS,
        "n_pairs_used": n_pairs,
        "n_active_scales": k_act,
        "sum_base_w_trans_pairs": round(sum_base_t, 4),
        "sum_irls_w_rot_pairs": round(sum_w_rot, 4),
        "sum_irls_w_trans_pairs": round(sum_w_trans, 4),
        "mean_irls_w_rot": round(sum_w_rot / max(n_pairs, 1), 6),
        "mean_irls_w_trans": round(sum_w_trans / max(n_pairs, 1), 6),
        "lam_min_m2": lam_min,
        "lam_mid_m2": lam_mid,
        "lam_max_m2": lam_max,
        "cond_number": cond,
        "sigma_t_worst_cm": sigma_t_worst_cm,
        "lam_min_per_pair_m2": lam_min / max(n_pairs, 1),
        "lam_min_per_eff_trans_pair_m2": lam_min / max(sum_w_trans, 1e-12),
        "weak_dir_x": float(weak_dir[0]),
        "weak_dir_y": float(weak_dir[1]),
        "weak_dir_z": float(weak_dir[2]),
        "strong_dir_x": float(strong_dir[0]),
        "strong_dir_y": float(strong_dir[1]),
        "strong_dir_z": float(strong_dir[2]),
        "unrob_lam_min_m2": float(ev_u[0]),
        "unrob_lam_max_m2": float(ev_u[2]),
        "unrob_cond_number": float(ev_u[2] / max(float(ev_u[0]), 1e-30)),
        "w_info_norm_lam_min": float(winfo["lambda_min"]),
        "w_info_rank": int(winfo["rank"]),
        "grad_inf_norm": grad_inf,
        "H_t_marg_json": json.dumps(H_m.tolist()),
        "weight_norm_note": (
            "IRLS soft_l1 outer weight psi_j=1/sqrt(1+r_j^2); "
            f"sigma_r={hs.sigma_relative_rotation_deg}deg, sigma_t={hs.sigma_relative_translation_m}m; "
            "H_t_marg units m^-2; nuisance=[rotvec(3), log_s(K_active)]"
        ),
    }


def _gate_breakdown(pairs, ev, ss, part) -> dict[str, int]:
    g = part.groups(pairs)
    base_fail = ev.baseline_sfm <= ss.min_sfm_baseline
    dir_fail = ~(ev.cosine > ss.min_cosine)
    scale_fail = ~(np.isfinite(ev.alpha if hasattr(ev, "alpha") else ev.scale) & (ev.scale > 0.1) & (ev.scale < 10.0))
    valid_check = (~base_fail) & (~dir_fail) & (~scale_fail)
    assert np.array_equal(valid_check, ev.valid), "Gate breakdown mismatch vs ev.valid"
    crossing = ev.valid & (g < 0)
    used = ev.valid & (g >= 0)
    return {
        "n_candidate": int(pairs.count),
        "n_baseline_fail": int(np.sum(base_fail)),
        "n_dir_fail": int(np.sum(dir_fail)),
        "n_scale_fail": int(np.sum(scale_fail)),
        "n_rot_fail": 0,  # N3_METRIC_RELATIVE has no explicit rotation gate
        "n_valid_post_gate": int(np.sum(ev.valid)),
        "n_crossing": int(np.sum(crossing)),
        "n_used": int(np.sum(used)),
    }


def _boundary_diff(bounds_ref: np.ndarray, bounds_cmp: np.ndarray) -> dict[str, Any]:
    int_ref = [int(x) for x in bounds_ref[1:-1]]
    int_cmp = [int(x) for x in bounds_cmp[1:-1]]
    identical = bool(np.array_equal(bounds_ref, bounds_cmp))
    set_ref, set_cmp = set(int_ref), set(int_cmp)
    exact_match = len(set_ref & set_cmp)
    if len(int_ref) == len(int_cmp) and len(int_ref) > 0:
        shifts = np.abs(np.array(int_cmp, dtype=np.int64) - np.array(int_ref, dtype=np.int64))
        n_moved = int(np.sum(shifts > 0))
        max_shift = int(np.max(shifts))
        mean_shift = float(np.mean(shifts))
    elif len(int_ref) == 0 and len(int_cmp) == 0:
        n_moved, max_shift, mean_shift = 0, 0, 0.0
    else:
        # Unmatched count: nearest-neighbor shift from cmp to ref (or ref to cmp)
        all_d = []
        if int_ref and int_cmp:
            arr_r = np.array(int_ref, dtype=np.int64)
            arr_c = np.array(int_cmp, dtype=np.int64)
            all_d = [int(np.min(np.abs(arr_r - x))) for x in arr_c]
        n_moved = max(len(int_ref), len(int_cmp)) - exact_match
        max_shift = int(max(all_d)) if all_d else -1
        mean_shift = float(np.mean(all_d)) if all_d else float("nan")
    return {
        "bounds_identical_to_s0": identical,
        "n_internal_bounds_s0": len(int_ref),
        "n_internal_bounds": len(int_cmp),
        "n_exact_match_vs_s0": exact_match,
        "n_moved_vs_s0": n_moved,
        "max_bound_shift_vs_s0": max_shift,
        "mean_abs_bound_shift_vs_s0": round(mean_shift, 2) if np.isfinite(mean_shift) else float("nan"),
    }


def _evaluate_condition_scale(
    seq: str,
    condition: str,
    ids: np.ndarray,
    pairs_metric,
    ev,
    part,
    mask: np.ndarray,
    wt: np.ndarray,
    active: np.ndarray,
    s_ref: float,
    alpha_k: np.ndarray,
    t_Bi_GT: np.ndarray,
    cands: list[dict] | None,
    max_k_cap: int,
    bounds_s0: np.ndarray,
    ss,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    groups = part.groups(pairs_metric)
    norm_sfm = np.linalg.norm(pairs_metric.tb, axis=1)
    norm_gt = np.linalg.norm(t_Bi_GT, axis=1)
    denom = norm_sfm * norm_gt
    cos_gt_sfm = np.divide(
        np.einsum("ni,ni->n", pairs_metric.tb, t_Bi_GT),
        denom,
        out=np.full(pairs_metric.count, np.nan),
        where=denom > 1e-16,
    )
    s_i_gt = np.divide(norm_gt, norm_sfm, out=np.full(pairs_metric.count, np.nan), where=norm_sfm > 1e-8)

    act_set = {int(x) for x in active}
    seg_rows: list[dict[str, Any]] = []
    lengths = []
    n_valid_list = []

    for k, (a, b) in enumerate(part.intervals):
        sel_valid = ev.valid & (groups == k)
        sel_used = (wt > 0) & (groups == k)
        n_val = int(np.sum(sel_valid))
        n_use = int(np.sum(sel_used))
        lengths.append(b - a)
        n_valid_list.append(n_val)
        f_start = int(ids[a])
        f_end = int(ids[b - 1])
        a_est = float(alpha_k[k])
        is_act = (k in act_set) and np.isfinite(a_est)

        if n_use == 0 or not is_act:
            seg_rows.append({
                "seq": seq, "condition": condition, "seg": k,
                "idx_start": a, "idx_end": b, "fid_start": f_start, "fid_end": f_end,
                "length_frames": b - a, "n_pairs_valid": n_val, "n_pairs_used": n_use,
                "active": is_act, "s_ref": s_ref,
                "alpha_est": a_est, "s_raw_est": s_ref * a_est if np.isfinite(a_est) else float("nan"),
                "s_gt_robust": float("nan"), "s_gt_median": float("nan"), "s_gt_soft_l1": float("nan"),
                "s_raw_gt_robust": float("nan"),
                "E_k_pct": float("nan"), "B_k_pct": float("nan"),
                "E_k_vs_med_pct": float("nan"), "B_k_vs_med_pct": float("nan"),
                "C_MAD_pct": float("nan"), "cv_pct": float("nan"),
                "cos_gt_sfm_med": float("nan"), "cos_gt_sfm_min": float("nan"),
                "flag_hc_la_1pct": False, "flag_hc_la_05pct": False,
                "rob_vs_med_pct": float("nan"), "med_vec_res_m": float("nan"),
                "s_gt_pair_min": float("nan"), "s_gt_pair_p90": float("nan"), "s_gt_pair_max": float("nan"),
            })
            continue

        s_pairs_k = s_i_gt[sel_used]
        s_pairs_k = s_pairs_k[np.isfinite(s_pairs_k)]
        s_med_raw = float(np.median(s_pairs_k))
        mad_raw = float(np.median(np.abs(s_pairs_k - s_med_raw)))
        c_mad_pct = float(1.4826 * mad_raw / max(s_med_raw, 1e-12) * 100.0)
        cv_pct = float(np.std(s_pairs_k) / max(float(np.mean(s_pairs_k)), 1e-12) * 100.0)

        s_gt_rob, s_gt_med, diag = estimate_robust_segment_scale(pairs_metric.tb[sel_used], t_Bi_GT[sel_used])
        err_pct = float(abs(a_est - s_gt_rob) / max(s_gt_rob, 1e-12) * 100.0)
        bias_pct = float((a_est - s_gt_rob) / max(s_gt_rob, 1e-12) * 100.0)
        err_med_pct = float(abs(a_est - s_gt_med) / max(s_gt_med, 1e-12) * 100.0)
        bias_med_pct = float((a_est - s_gt_med) / max(s_gt_med, 1e-12) * 100.0)
        cos_k = cos_gt_sfm[sel_used]

        seg_rows.append({
            "seq": seq, "condition": condition, "seg": k,
            "idx_start": a, "idx_end": b, "fid_start": f_start, "fid_end": f_end,
            "length_frames": b - a, "n_pairs_valid": n_val, "n_pairs_used": n_use,
            "active": True, "s_ref": round(s_ref, 8),
            "alpha_est": round(a_est, 6), "s_raw_est": round(s_ref * a_est, 6),
            "s_gt_robust": round(s_gt_rob, 6), "s_gt_median": round(s_gt_med, 6),
            "s_gt_soft_l1": diag["s_gt_soft_l1"],
            "s_raw_gt_robust": round(s_ref * s_gt_rob, 6),
            "E_k_pct": round(err_pct, 4), "B_k_pct": round(bias_pct, 4),
            "E_k_vs_med_pct": round(err_med_pct, 4), "B_k_vs_med_pct": round(bias_med_pct, 4),
            "C_MAD_pct": round(c_mad_pct, 4), "cv_pct": round(cv_pct, 4),
            "cos_gt_sfm_med": round(float(np.nanmedian(cos_k)), 6),
            "cos_gt_sfm_min": round(float(np.nanmin(cos_k)), 6),
            "flag_hc_la_1pct": bool((c_mad_pct < 1.0) and (err_pct > 1.0)),
            "flag_hc_la_05pct": bool((c_mad_pct < 1.0) and (err_pct > 0.5)),
            "rob_vs_med_pct": diag["rob_vs_med_pct"],
            "med_vec_res_m": diag["med_vec_res_m"],
            "s_gt_pair_min": round(float(np.min(s_pairs_k)), 6),
            "s_gt_pair_p90": round(float(np.percentile(s_pairs_k, 90)), 6),
            "s_gt_pair_max": round(float(np.max(s_pairs_k)), 6),
        })

    n_frames = int(part.n_frames)
    max_k_feas = min(max_k_cap, n_frames // ss.min_segment_frames)
    K = int(part.count)
    k_sat = bool(K == max_k_feas)

    dp_sse = dp_bic = dp_n_within = bic_gap = float("nan")
    bic_k_second = -1
    if cands:
        c_sorted = sorted(cands, key=lambda x: x["bic"])
        best_c = c_sorted[0]
        assert int(best_c["k"]) == K, f"Seq {seq} {condition}: best DP k mismatch"
        dp_sse = float(best_c["within_sse"])
        dp_bic = float(best_c["bic"])
        dp_n_within = int(best_c["n_within"])
        if len(c_sorted) > 1:
            bic_gap = float(c_sorted[1]["bic"] - best_c["bic"])
            bic_k_second = int(c_sorted[1]["k"])

    valid_segs = [r for r in seg_rows if np.isfinite(r["E_k_pct"])]
    e_arr = np.array([r["E_k_pct"] for r in valid_segs], dtype=np.float64)
    b_arr = np.array([r["B_k_pct"] for r in valid_segs], dtype=np.float64)
    c_arr = np.array([r["C_MAD_pct"] for r in valid_segs], dtype=np.float64)
    bdiff = _boundary_diff(bounds_s0, np.asarray(part.boundaries, dtype=np.int64))

    seq_row = {
        "seq": seq,
        "condition": condition,
        "n_frames": n_frames,
        "max_k_cap": max_k_cap,
        "max_k_feasible": max_k_feas,
        "K": K,
        "n_active": int(len(active)),
        "k_max_saturated": k_sat,
        "s_ref": round(s_ref, 8),
        "boundaries": json.dumps([int(x) for x in part.boundaries]),
        "seg_lengths": json.dumps(lengths),
        "seg_lengths_min": int(min(lengths)),
        "seg_lengths_med": float(np.median(lengths)),
        "seg_lengths_max": int(max(lengths)),
        "valid_pairs_per_seg_min": int(min(n_valid_list)),
        "valid_pairs_per_seg_med": float(np.median(n_valid_list)),
        "valid_pairs_per_seg_max": int(max(n_valid_list)),
        "n_used_pairs": int(np.sum(wt > 0)),
        "dp_within_sse": round(dp_sse, 6) if np.isfinite(dp_sse) else float("nan"),
        "dp_bic": round(dp_bic, 4) if np.isfinite(dp_bic) else float("nan"),
        "dp_n_within": dp_n_within if np.isfinite(dp_n_within) else -1,
        "bic_k_second": bic_k_second,
        "bic_gap_to_second": round(bic_gap, 4) if np.isfinite(bic_gap) else float("nan"),
        **bdiff,
        "seg_c_mad_med_pct": round(float(np.median(c_arr)), 4) if len(c_arr) else float("nan"),
        "seg_e_med_pct": round(float(np.median(e_arr)), 4) if len(e_arr) else float("nan"),
        "seg_e_mean_pct": round(float(np.mean(e_arr)), 4) if len(e_arr) else float("nan"),
        "seg_e_max_pct": round(float(np.max(e_arr)), 4) if len(e_arr) else float("nan"),
        "seg_b_med_pct": round(float(np.median(b_arr)), 4) if len(b_arr) else float("nan"),
        "seg_b_mean_pct": round(float(np.mean(b_arr)), 4) if len(b_arr) else float("nan"),
        "n_hc_la_1pct": int(sum(1 for r in valid_segs if r["flag_hc_la_1pct"])),
        "n_hc_la_05pct": int(sum(1 for r in valid_segs if r["flag_hc_la_05pct"])),
    }
    return seq_row, seg_rows


def _pack_he_row(
    seq: str,
    condition: str,
    fit,
    diag: dict[str, Any],
    res: dict[str, Any],
    xgt: np.ndarray,
    s_ref: float,
    K: int,
    active: np.ndarray,
    n_pairs_used: int,
    grad_inf: float,
) -> dict[str, Any]:
    e = cmp_he.w.evaluate_camera_lidar(fit.T_camera_lidar, xgt)
    tx, ty, tz = (float(v) * 100.0 for v in e["translation_error_vector_camera_m"])
    t_l2 = float(e["translation_error_total_m"]) * 100.0
    r_deg = float(e["rotation_error_total_deg"])
    attempts = diag.get("attempts", [])
    best_cost = float(diag["cost"])
    best_idx = -1
    for i, att in enumerate(attempts):
        if att.get("success") and abs(float(att["cost"]) - best_cost) <= 1e-12:
            best_idx = i
            break
    all_ok = any(bool(a.get("success")) for a in attempts)
    return {
        "seq": seq,
        "condition": condition,
        "is_focus_seq": seq in FOCUS_SEQS,
        "K": K,
        "n_active": int(len(active)),
        "n_pairs_used": n_pairs_used,
        "s_ref": round(s_ref, 8),
        "tx_cm": round(tx, 4),
        "ty_cm": round(ty, 4),
        "tz_cm": round(tz, 4),
        "t_l2_cm": round(t_l2, 4),
        "r_deg": round(r_deg, 5),
        "cost": best_cost,
        "nfev": int(diag["nfev"]),
        "opt_success": all_ok,
        "n_attempts": len(attempts),
        "best_attempt_idx": best_idx,
        "grad_inf_norm": grad_inf,
        "rms_rot_res_deg": round(res["rms_rot_res_deg"], 5),
        "med_rot_res_deg": round(res["med_rot_res_deg"], 5),
        "rms_trans_res_cm": round(res["rms_trans_res_cm"], 4),
        "med_trans_res_cm": round(res["med_trans_res_cm"], 4),
        "rms_norm_res": round(res["rms_norm_res"], 5),
        "med_norm_res": round(res["med_norm_res"], 5),
        "alpha_k_json": json.dumps([float(x) if np.isfinite(x) else None for x in fit.scales]),
        "X_he_json": json.dumps(fit.T_camera_lidar.tolist()),
    }


def _summarize_scale_accuracy(
    seg_rows: list[dict[str, Any]],
    subset_name: str,
    seqs_filter: set[str],
    condition: str,
) -> dict[str, Any]:
    rows = [
        r for r in seg_rows
        if r["condition"] == condition and r["seq"] in seqs_filter and np.isfinite(r["E_k_pct"])
    ]
    c_arr = np.array([r["C_MAD_pct"] for r in rows], dtype=np.float64)
    e_arr = np.array([r["E_k_pct"] for r in rows], dtype=np.float64)
    b_arr = np.array([r["B_k_pct"] for r in rows], dtype=np.float64)
    n_hc_1 = sum(1 for r in rows if r["flag_hc_la_1pct"])
    n_hc_05 = sum(1 for r in rows if r["flag_hc_la_05pct"])

    rho, pval = spearmanr(c_arr, e_arr) if len(rows) >= 3 else (float("nan"), float("nan"))

    # Sequence-equal weighted aggregates
    by_seq: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_seq.setdefault(r["seq"], []).append(r)
    seq_e_means = [float(np.mean([x["E_k_pct"] for x in rs])) for rs in by_seq.values()]
    seq_e_meds = [float(np.median([x["E_k_pct"] for x in rs])) for rs in by_seq.values()]
    seq_b_means = [float(np.mean([x["B_k_pct"] for x in rs])) for rs in by_seq.values()]
    seq_b_meds = [float(np.median([x["B_k_pct"] for x in rs])) for rs in by_seq.values()]
    seq_c_meds = [float(np.median([x["C_MAD_pct"] for x in rs])) for rs in by_seq.values()]

    return {
        "subset": subset_name,
        "condition": condition,
        "n_seqs": len(by_seq),
        "n_segs_valid": len(rows),
        "C_MAD_seg_median_pct": round(float(np.median(c_arr)), 4),
        "C_MAD_seg_mean_pct": round(float(np.mean(c_arr)), 4),
        "C_MAD_seg_p90_pct": round(float(np.percentile(c_arr, 90)), 4),
        "E_seg_median_pct": round(float(np.median(e_arr)), 4),
        "E_seg_mean_pct": round(float(np.mean(e_arr)), 4),
        "E_seg_p90_pct": round(float(np.percentile(e_arr, 90)), 4),
        "E_seg_max_pct": round(float(np.max(e_arr)), 4),
        "B_seg_median_pct": round(float(np.median(b_arr)), 4),
        "B_seg_mean_pct": round(float(np.mean(b_arr)), 4),
        "E_seq_eq_mean_of_means_pct": round(float(np.mean(seq_e_means)), 4),
        "E_seq_eq_mean_of_medians_pct": round(float(np.mean(seq_e_meds)), 4),
        "E_seq_eq_median_of_medians_pct": round(float(np.median(seq_e_meds)), 4),
        "B_seq_eq_mean_of_means_pct": round(float(np.mean(seq_b_means)), 4),
        "B_seq_eq_mean_of_medians_pct": round(float(np.mean(seq_b_meds)), 4),
        "C_MAD_seq_eq_mean_of_medians_pct": round(float(np.mean(seq_c_meds)), 4),
        "n_err_gt_05pct": int(np.sum(e_arr > 0.5)),
        "n_err_gt_1pct": int(np.sum(e_arr > 1.0)),
        "n_err_gt_2pct": int(np.sum(e_arr > 2.0)),
        "n_err_gt_5pct": int(np.sum(e_arr > 5.0)),
        "n_hc_la_1pct": int(n_hc_1),
        "frac_hc_la_1pct": round(float(n_hc_1 / max(len(rows), 1)), 4),
        "n_hc_la_05pct": int(n_hc_05),
        "frac_hc_la_05pct": round(float(n_hc_05 / max(len(rows), 1)), 4),
        "spearman_c_vs_e": round(float(rho), 4) if np.isfinite(rho) else float("nan"),
        "spearman_p": float(pval) if np.isfinite(pval) else float("nan"),
    }


def run_seq(seq: str) -> dict[str, Any]:
    t0 = time.time()
    gl_meta = load_glim_se3_with_ts(seq)
    hb_meta = load_hba_se3_with_meta(seq)

    cmp_args_g = NS(
        archive="outputs/scale_glim64_all", kitti=KITTI, sfm=None, g16=None,
        g64=G64_PATTERN, only64=True, allow_clock_difference=True, lag=10,
    )
    cmp_args_h = NS(
        archive="outputs/scale_glim64_all", kitti=KITTI, sfm=None, g16=None,
        g64=HBA_TRAJ_PATTERN, only64=True, allow_clock_difference=True, lag=10,
    )
    d_g = cmp_he.inputs(cmp_args_g, seq)
    d_h = cmp_he.inputs(cmp_args_h, seq)

    # HARD verify HBA actually loaded HBA (not cached/hardcoded GLIM!)
    assert d_g.meta["sha256"]["64"] == gl_meta["sha256"], f"Seq {seq}: GLIM sha mismatch"
    assert d_h.meta["sha256"]["64"] == hb_meta["sha256"], f"Seq {seq}: HBA sha mismatch"
    assert d_h.meta["sha256"]["64"] != d_g.meta["sha256"]["64"], f"Seq {seq}: HBA == GLIM sha!"

    p_g_raw = d_g.pairs["64"]
    p_h_raw = d_h.pairs["64"]
    max_dt_check = float(np.max(np.abs(p_h_raw.ta - p_g_raw.ta)))
    assert max_dt_check > 1e-6, f"Seq {seq}: HBA ta identical to GLIM ta ({max_dt_check})!"

    n_frames = len(d_g.ids)
    assert n_frames == len(d_h.ids) and np.array_equal(d_g.ids, d_h.ids), f"Seq {seq}: frame id mismatch"
    assert np.array_equal(p_g_raw.indices, p_h_raw.indices), f"Seq {seq}: pair index mismatch"
    max_k_cap = max(12, n_frames // 100)

    # -------- S0: GLIM64 Adaptive DP + Multi-scale HE --------
    X0_nat_g = np.array(w.fit_full_trajectory(d_g.samples["64"], d_g.hs).to_dict()["T_camera_lidar"])
    X0_t0_g = X0_nat_g.copy(); X0_t0_g[:3, 3] = 0.0
    ref_g = estimate_reference_scale(p_g_raw, lidar_min_baseline_m=0.5)
    assert ref_g.valid, f"Seq {seq}: GLIM s_ref failed"
    p_g_metric = normalize_motion_pairs(p_g_raw, ref_g.s_ref).pairs
    ev_g = estimate_pair_scales_mode(
        p_g_metric, X0_t0_g, d_g.ss, mode="N3_METRIC_RELATIVE",
        s_ref=ref_g.s_ref, lidar_min_baseline_m=0.5,
    )
    part_g, cands_g = exact_within_dp_partition_with_ev(
        p_g_metric, ev_g, n_frames, d_g.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True,
    )
    groups_g = part_g.groups(p_g_metric)
    mask_g = ev_g.valid & (groups_g >= 0)
    fit_g, wr_g, wt_g, act_g, diag_g = w.model(
        p_g_metric, part_g, mask_g, mask_g, mask_g, X0_t0_g, ev_g, d_g.ss, d_g.hs,
    )

    # Exact regression verification vs all11_cache/seq_{seq}_base.npz
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    reg_bounds_eq = bool(np.array_equal(np.asarray(part_g.boundaries, dtype=np.int64), z_base["boundaries"]))
    reg_d_sref = float(abs(ref_g.s_ref - float(z_base["s_ref"][0])))
    reg_d_alpha = float(np.max(np.abs(np.asarray(fit_g.scales) - z_base["alpha_k_per_seg"]))) if reg_bounds_eq else float("inf")
    reg_d_X = float(np.max(np.abs(fit_g.T_camera_lidar - z_base["X_he"])))
    reg_ok = reg_bounds_eq and (reg_d_sref < REG_TOL) and (reg_d_alpha < REG_TOL) and (reg_d_X < REG_TOL)
    if not reg_ok:
        raise RuntimeError(
            f"Seq {seq} S0 regression FAILED: bounds_eq={reg_bounds_eq} d_sref={reg_d_sref:.2e} "
            f"d_alpha={reg_d_alpha:.2e} d_X={reg_d_X:.2e}"
        )

    # -------- HBA inputs (zero GLIM leakage) --------
    X0_nat_h = np.array(w.fit_full_trajectory(d_h.samples["64"], d_h.hs).to_dict()["T_camera_lidar"])
    X0_t0_h = X0_nat_h.copy(); X0_t0_h[:3, 3] = 0.0
    ref_h = estimate_reference_scale(p_h_raw, lidar_min_baseline_m=0.5)
    assert ref_h.valid, f"Seq {seq}: HBA s_ref failed"
    p_h_metric = normalize_motion_pairs(p_h_raw, ref_h.s_ref).pairs
    ev_h = estimate_pair_scales_mode(
        p_h_metric, X0_t0_h, d_h.ss, mode="N3_METRIC_RELATIVE",
        s_ref=ref_h.s_ref, lidar_min_baseline_m=0.5,
    )

    # -------- S1: HBA motion pairs + GLIM64 (S0) fixed boundaries + Multi-scale HE --------
    groups_s1 = part_g.groups(p_h_metric)
    mask_s1 = ev_h.valid & (groups_s1 >= 0)
    fit_s1, wr_s1, wt_s1, act_s1, diag_s1 = w.model(
        p_h_metric, part_g, mask_s1, mask_s1, mask_s1, X0_t0_h, ev_h, d_h.ss, d_h.hs,
    )

    # -------- S2: HBA motion pairs + HBA Adaptive DP + Multi-scale HE --------
    part_h, cands_h = exact_within_dp_partition_with_ev(
        p_h_metric, ev_h, n_frames, d_h.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True,
    )
    groups_s2 = part_h.groups(p_h_metric)
    mask_s2 = ev_h.valid & (groups_s2 >= 0)
    fit_s2, wr_s2, wt_s2, act_s2, diag_s2 = w.model(
        p_h_metric, part_h, mask_s2, mask_s2, mask_s2, X0_t0_h, ev_h, d_h.ss, d_h.hs,
    )

    # -------- Evaluation-only GT Camera2 relative translations --------
    t_Bi_GT, _ = compute_gt_cam2_relative_translations(seq, d_g.ids, p_g_raw.indices)

    # -------- Motion pair comparison --------
    gb_s0 = _gate_breakdown(p_g_metric, ev_g, d_g.ss, part_g)
    gb_s1 = _gate_breakdown(p_h_metric, ev_h, d_h.ss, part_g)
    gb_s2 = _gate_breakdown(p_h_metric, ev_h, d_h.ss, part_h)

    keys_all = [(int(d_g.ids[i]), int(d_g.ids[j])) for i, j in p_g_raw.indices]
    set_cand_g = set(keys_all)
    set_cand_h = {(int(d_h.ids[i]), int(d_h.ids[j])) for i, j in p_h_raw.indices}
    set_val_g = {keys_all[k] for k in np.flatnonzero(ev_g.valid)}
    set_val_h = {keys_all[k] for k in np.flatnonzero(ev_h.valid)}
    set_use_s0 = {keys_all[k] for k in np.flatnonzero(wt_g > 0)}
    set_use_s2 = {keys_all[k] for k in np.flatnonzero(wt_s2 > 0)}

    # Pairwise deltas between HBA and GLIM
    dt_vec = np.linalg.norm(p_h_raw.ta - p_g_raw.ta, axis=1)
    d_norm_ta = np.abs(np.linalg.norm(p_h_raw.ta, axis=1) - np.linalg.norm(p_g_raw.ta, axis=1))
    dr_deg = np.rad2deg(
        Rotation.from_matrix(np.swapaxes(p_g_raw.Ra, 1, 2) @ p_h_raw.Ra).magnitude()
    )
    d_alpha_abs = np.abs(ev_h.scale - ev_g.scale)
    d_alpha_pct = np.divide(
        d_alpha_abs, np.abs(ev_g.scale), out=np.full(p_g_raw.count, np.nan), where=np.abs(ev_g.scale) > 1e-12
    ) * 100.0
    s_raw_g_ev = ref_g.s_ref * ev_g.scale
    s_raw_h_ev = ref_h.s_ref * ev_h.scale
    d_s_raw_pct = np.divide(
        np.abs(s_raw_h_ev - s_raw_g_ev),
        np.abs(s_raw_g_ev),
        out=np.full(p_g_raw.count, np.nan),
        where=np.abs(s_raw_g_ev) > 1e-12,
    ) * 100.0
    d_cos = np.abs(ev_h.cosine - ev_g.cosine)
    common_post_gate = ev_g.valid & ev_h.valid

    # Evaluation-only RPE vs GT Camera2 on common post-gate pairs
    g_gt = d_g.pairs["GT"]
    rpe_t_glim = np.linalg.norm(p_g_raw.ta - g_gt.ta, axis=1)
    rpe_t_hba = np.linalg.norm(p_h_raw.ta - g_gt.ta, axis=1)
    rpe_r_glim = np.rad2deg(Rotation.from_matrix(np.swapaxes(g_gt.Ra, 1, 2) @ p_g_raw.Ra).magnitude())
    rpe_r_hba = np.rad2deg(Rotation.from_matrix(np.swapaxes(g_gt.Ra, 1, 2) @ p_h_raw.Ra).magnitude())

    mp_row = {
        "seq": seq,
        "n_frames": n_frames,
        "s_ref_glim": round(ref_g.s_ref, 8),
        "s_ref_hba": round(ref_h.s_ref, 8),
        "ds_ref_pct": round(100.0 * (ref_h.s_ref - ref_g.s_ref) / ref_g.s_ref, 5),
        "n_cand_common": len(set_cand_g & set_cand_h),
        "n_cand_glim_only": len(set_cand_g - set_cand_h),
        "n_cand_hba_only": len(set_cand_h - set_cand_g),
        "n_val_common": len(set_val_g & set_val_h),
        "n_val_glim_only": len(set_val_g - set_val_h),
        "n_val_hba_only": len(set_val_h - set_val_g),
        "n_use_s0_s2_common": len(set_use_s0 & set_use_s2),
        "n_use_s0_only": len(set_use_s0 - set_use_s2),
        "n_use_s2_only": len(set_use_s2 - set_use_s0),
        **{f"s0_{k}": v for k, v in gb_s0.items()},
        **{f"s1_{k}": v for k, v in gb_s1.items()},
        **{f"s2_{k}": v for k, v in gb_s2.items()},
        **_safe_stats(dt_vec, "all_dt_m"),
        **_safe_stats(d_norm_ta, "all_dnorm_ta_m"),
        **_safe_stats(dr_deg, "all_dr_deg"),
        **_safe_stats(d_alpha_pct, "all_dalpha_pct"),
        **_safe_stats(d_s_raw_pct, "all_dsraw_pct"),
        **_safe_stats(d_cos, "all_dcos"),
        **_safe_stats(dt_vec[common_post_gate], "pg_dt_m"),
        **_safe_stats(d_norm_ta[common_post_gate], "pg_dnorm_ta_m"),
        **_safe_stats(dr_deg[common_post_gate], "pg_dr_deg"),
        **_safe_stats(d_alpha_pct[common_post_gate], "pg_dalpha_pct"),
        **_safe_stats(d_s_raw_pct[common_post_gate], "pg_dsraw_pct"),
        **_safe_stats(d_cos[common_post_gate], "pg_dcos"),
        "pg_rpe_t_glim_med_cm": round(float(np.median(rpe_t_glim[common_post_gate]) * 100.0), 4),
        "pg_rpe_t_hba_med_cm": round(float(np.median(rpe_t_hba[common_post_gate]) * 100.0), 4),
        "pg_rpe_r_glim_med_deg": round(float(np.median(rpe_r_glim[common_post_gate])), 5),
        "pg_rpe_r_hba_med_deg": round(float(np.median(rpe_r_hba[common_post_gate])), 5),
        "pg_rpe_t_glim_p95_cm": round(float(np.percentile(rpe_t_glim[common_post_gate], 95) * 100.0), 4),
        "pg_rpe_t_hba_p95_cm": round(float(np.percentile(rpe_t_hba[common_post_gate], 95) * 100.0), 4),
        "pg_rpe_r_glim_p95_deg": round(float(np.percentile(rpe_r_glim[common_post_gate], 95)), 5),
        "pg_rpe_r_hba_p95_deg": round(float(np.percentile(rpe_r_hba[common_post_gate], 95)), 5),
        "rot_gate_active": False,
    }

    # -------- Scale segmentation & accuracy --------
    bounds_s0 = np.asarray(part_g.boundaries, dtype=np.int64)
    sc_s0, seg_s0 = _evaluate_condition_scale(
        seq, "S0_GLIM_ADAPTIVE", d_g.ids, p_g_metric, ev_g, part_g, mask_g, wt_g, act_g,
        ref_g.s_ref, np.asarray(fit_g.scales), t_Bi_GT, cands_g, max_k_cap, bounds_s0, d_g.ss,
    )
    sc_s1, seg_s1 = _evaluate_condition_scale(
        seq, "S1_HBA_FIXED_BOUNDARY", d_h.ids, p_h_metric, ev_h, part_g, mask_s1, wt_s1, act_s1,
        ref_h.s_ref, np.asarray(fit_s1.scales), t_Bi_GT, None, max_k_cap, bounds_s0, d_h.ss,
    )
    sc_s2, seg_s2 = _evaluate_condition_scale(
        seq, "S2_HBA_ADAPTIVE", d_h.ids, p_h_metric, ev_h, part_h, mask_s2, wt_s2, act_s2,
        ref_h.s_ref, np.asarray(fit_s2.scales), t_Bi_GT, cands_h, max_k_cap, bounds_s0, d_h.ss,
    )

    # -------- Multi-scale HE & Observability --------
    obs_s0 = _compute_he_observability(
        seq, "S0_GLIM_ADAPTIVE", p_g_metric, part_g, mask_g, wr_g, wt_g, act_g,
        fit_g.T_camera_lidar, np.asarray(fit_g.scales), d_g.hs,
    )
    obs_s1 = _compute_he_observability(
        seq, "S1_HBA_FIXED_BOUNDARY", p_h_metric, part_g, mask_s1, wr_s1, wt_s1, act_s1,
        fit_s1.T_camera_lidar, np.asarray(fit_s1.scales), d_h.hs,
    )
    obs_s2 = _compute_he_observability(
        seq, "S2_HBA_ADAPTIVE", p_h_metric, part_h, mask_s2, wr_s2, wt_s2, act_s2,
        fit_s2.T_camera_lidar, np.asarray(fit_s2.scales), d_h.hs,
    )

    res_s0 = _compute_residuals(p_g_metric, part_g, fit_g.T_camera_lidar, np.asarray(fit_g.scales), (wr_g > 0) | (wt_g > 0), d_g.hs)
    res_s1 = _compute_residuals(p_h_metric, part_g, fit_s1.T_camera_lidar, np.asarray(fit_s1.scales), (wr_s1 > 0) | (wt_s1 > 0), d_h.hs)
    res_s2 = _compute_residuals(p_h_metric, part_h, fit_s2.T_camera_lidar, np.asarray(fit_s2.scales), (wr_s2 > 0) | (wt_s2 > 0), d_h.hs)

    he_s0 = _pack_he_row(
        seq, "S0_GLIM_ADAPTIVE", fit_g, diag_g, res_s0, d_g.xgt, ref_g.s_ref,
        part_g.count, act_g, int(np.sum(wt_g > 0)), obs_s0["grad_inf_norm"],
    )
    he_s1 = _pack_he_row(
        seq, "S1_HBA_FIXED_BOUNDARY", fit_s1, diag_s1, res_s1, d_h.xgt, ref_h.s_ref,
        part_g.count, act_s1, int(np.sum(wt_s1 > 0)), obs_s1["grad_inf_norm"],
    )
    he_s2 = _pack_he_row(
        seq, "S2_HBA_ADAPTIVE", fit_s2, diag_s2, res_s2, d_h.xgt, ref_h.s_ref,
        part_h.count, act_s2, int(np.sum(wt_s2 > 0)), obs_s2["grad_inf_norm"],
    )

    # -------- Save reusable cache JSONs --------
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    s2_cache = {
        "seq": seq,
        "s_ref_hba": float(ref_h.s_ref),
        "boundaries_s2": [int(x) for x in part_h.boundaries],
        "alpha_k_s2": [float(x) if np.isfinite(x) else None for x in fit_s2.scales],
        "X_he_s2": fit_s2.T_camera_lidar.tolist(),
        "hba_sha256": hb_meta["sha256"],
        "glim_sha256": gl_meta["sha256"],
        "s_ref_glim": float(ref_g.s_ref),
        "boundaries_s0": [int(x) for x in part_g.boundaries],
        "alpha_k_s0": [float(x) if np.isfinite(x) else None for x in fit_g.scales],
        "X_he_s0": fit_g.T_camera_lidar.tolist(),
        "boundaries_s1": [int(x) for x in part_g.boundaries],
        "alpha_k_s1": [float(x) if np.isfinite(x) else None for x in fit_s1.scales],
        "X_he_s1": fit_s1.T_camera_lidar.tolist(),
        "n_frames": int(n_frames),
        "max_k_cap": int(max_k_cap),
        "n_pairs_s0": int(np.sum(wt_g > 0)),
        "n_pairs_s1": int(np.sum(wt_s1 > 0)),
        "n_pairs_s2": int(np.sum(wt_s2 > 0)),
        "s0_regression_ok": reg_ok,
        "s0_regression_diffs": {
            "bounds_eq": reg_bounds_eq,
            "d_sref": reg_d_sref,
            "d_alpha": reg_d_alpha,
            "d_X": reg_d_X,
        },
    }
    (CACHE_DIR / f"seq_{seq}_s2_he.json").write_text(json.dumps(s2_cache, indent=2), encoding="utf-8")

    # Compact Figure 1 JSON: align s_glim, s_hba, s_gt in the common s_ref_glim gauge!
    norm_sfm_raw = np.linalg.norm(p_g_raw.tb, axis=1)
    norm_gt = np.linalg.norm(t_Bi_GT, axis=1)
    s_gt_raw = np.divide(norm_gt, norm_sfm_raw, out=np.full(p_g_raw.count, np.nan), where=norm_sfm_raw > 1e-8)
    s_glim_common = ev_g.scale  # already normalized by s_ref_glim
    s_hba_common = (ref_h.s_ref * ev_h.scale) / ref_g.s_ref
    s_gt_common = s_gt_raw / ref_g.s_ref
    f_mid = 0.5 * (d_g.ids[p_g_raw.indices[:, 0]] + d_g.ids[p_g_raw.indices[:, 1]])

    def _to_json_list(arr: np.ndarray) -> list[float | None]:
        return [round(float(x), 6) if np.isfinite(x) else None for x in arr]

    fig1_cache = {
        "seq": seq,
        "gauge": "common_s_ref_glim",
        "s_ref_glim": float(ref_g.s_ref),
        "s_ref_hba": float(ref_h.s_ref),
        "n_frames": int(n_frames),
        "ids": [int(x) for x in d_g.ids],
        "f_mid": [round(float(x), 2) for x in f_mid],
        "fid_i": [int(d_g.ids[i]) for i in p_g_raw.indices[:, 0]],
        "fid_j": [int(d_g.ids[j]) for j in p_g_raw.indices[:, 1]],
        "s_glim": _to_json_list(s_glim_common),
        "s_hba": _to_json_list(s_hba_common),
        "s_hba_own_gauge": _to_json_list(ev_h.scale),
        "s_gt": _to_json_list(s_gt_common),
        "valid_glim": [bool(x) for x in ev_g.valid],
        "valid_hba": [bool(x) for x in ev_h.valid],
        "bounds_s0": [int(x) for x in part_g.boundaries],
        "bounds_s2": [int(x) for x in part_h.boundaries],
        "alpha_s0": [float(x) if np.isfinite(x) else None for x in fit_g.scales],
        "alpha_s2": [float(x) if np.isfinite(x) else None for x in fit_s2.scales],
        "alpha_s2_common": [
            float((ref_h.s_ref * x) / ref_g.s_ref) if np.isfinite(x) else None for x in fit_s2.scales
        ],
    }
    (CACHE_DIR / f"seq_{seq}_scale_fig1.json").write_text(json.dumps(fig1_cache), encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"[Seq {seq}] reg_ok={reg_ok}(dX={reg_d_X:.1e},ds={reg_d_sref:.1e}) | "
        f"K: {part_g.count}->{part_h.count} (same={sc_s2['bounds_identical_to_s0']}) | "
        f"HE T/R: S0={he_s0['t_l2_cm']:.2f}/{he_s0['r_deg']:.3f} "
        f"S1={he_s1['t_l2_cm']:.2f}/{he_s1['r_deg']:.3f} "
        f"S2={he_s2['t_l2_cm']:.2f}/{he_s2['r_deg']:.3f} | "
        f"E_med: S0={sc_s0['seg_e_med_pct']:.3f}% S2={sc_s2['seg_e_med_pct']:.3f}% ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "mp": mp_row,
        "sc": [sc_s0, sc_s1, sc_s2],
        "seg": seg_s0 + seg_s1 + seg_s2,
        "he": [he_s0, he_s1, he_s2],
        "obs": [obs_s0, obs_s1, obs_s2],
        "reg": s2_cache["s0_regression_diffs"],
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    mp_rows: list[dict[str, Any]] = []
    sc_rows: list[dict[str, Any]] = []
    seg_rows: list[dict[str, Any]] = []
    he_rows: list[dict[str, Any]] = []
    obs_rows: list[dict[str, Any]] = []
    reg_summary: dict[str, dict[str, Any]] = {}

    for seq in ALL_SEQS:
        out = run_seq(seq)
        mp_rows.append(out["mp"])
        sc_rows.extend(out["sc"])
        seg_rows.extend(out["seg"])
        he_rows.extend(out["he"])
        obs_rows.extend(out["obs"])
        reg_summary[seq] = out["reg"]

    # Build scale_accuracy_summary.csv across ALL_11, NORMAL_9 (no 01/04), FOCUS_5
    subsets = [
        ("ALL_11", set(ALL_SEQS)),
        ("NORMAL_9_NO_01_04", set(ALL_SEQS) - {"01", "04"}),
        ("FOCUS_5_01_04_06_08_09", set(FOCUS_SEQS)),
    ]
    conds = ["S0_GLIM_ADAPTIVE", "S1_HBA_FIXED_BOUNDARY", "S2_HBA_ADAPTIVE"]
    sum_rows = [
        _summarize_scale_accuracy(seg_rows, sname, sset, cond)
        for sname, sset in subsets
        for cond in conds
    ]

    write_csv(OUT_DIR / "motion_pair_comparison.csv", mp_rows)
    write_csv(OUT_DIR / "scale_segments_per_seq.csv", sc_rows)
    write_csv(OUT_DIR / "scale_accuracy_per_segment.csv", seg_rows)
    write_csv(OUT_DIR / "scale_accuracy_summary.csv", sum_rows)
    write_csv(OUT_DIR / "he_calibration_per_seq.csv", he_rows)
    write_csv(OUT_DIR / "he_observability.csv", obs_rows)

    print(f"\n=== S0 REGRESSION CHECK (max diffs across 11 seqs, tol={REG_TOL:.0e}) ===")
    print(f"  All bounds exact equal: {all(v['bounds_eq'] for v in reg_summary.values())}")
    print(f"  max |d_sref|  = {max(v['d_sref'] for v in reg_summary.values()):.3e}")
    print(f"  max |d_alpha| = {max(v['d_alpha'] for v in reg_summary.values()):.3e}")
    print(f"  max |d_X_he|  = {max(v['d_X'] for v in reg_summary.values()):.3e}")

    print("\n=== TABLE 1: SCALE ACCURACY SUMMARY (ALL_11) ===")
    for r in sum_rows:
        if r["subset"] == "ALL_11":
            print(
                f"  {r['condition']:<22s} n={r['n_segs_valid']:3d} | "
                f"C_med={r['C_MAD_seg_median_pct']:.3f}% | "
                f"E_seg(med/mean/max)={r['E_seg_median_pct']:.3f}/{r['E_seg_mean_pct']:.3f}/{r['E_seg_max_pct']:.3f}% | "
                f"E_seqEq(mMean/mMed)={r['E_seq_eq_mean_of_means_pct']:.3f}/{r['E_seq_eq_mean_of_medians_pct']:.3f}% | "
                f"B_seg_med={r['B_seg_median_pct']:+.3f}% | HC+LA(1%)={r['n_hc_la_1pct']}/{r['n_segs_valid']}"
            )

    print("\n=== TABLE 2: MULTI-SCALE HE T_L2(cm) / R(deg) ===")
    by_sc = {(r["seq"], r["condition"]): r for r in he_rows}
    for seq in ALL_SEQS:
        r0, r1, r2 = by_sc[(seq, conds[0])], by_sc[(seq, conds[1])], by_sc[(seq, conds[2])]
        print(
            f"  Seq {seq}: S0={r0['t_l2_cm']:6.2f}/{r0['r_deg']:.3f} | "
            f"S1={r1['t_l2_cm']:6.2f}/{r1['r_deg']:.3f} | "
            f"S2={r2['t_l2_cm']:6.2f}/{r2['r_deg']:.3f} | "
            f"d(S2-S0)={r2['t_l2_cm']-r0['t_l2_cm']:+6.2f}cm / {r2['r_deg']-r0['r_deg']:+.3f}deg"
        )
    for c in conds:
        ts = [by_sc[(s, c)]["t_l2_cm"] for s in ALL_SEQS]
        rs = [by_sc[(s, c)]["r_deg"] for s in ALL_SEQS]
        print(
            f"  ALL11 {c:<22s}: T mean={np.mean(ts):.2f} med={np.median(ts):.2f} cm | "
            f"R mean={np.mean(rs):.3f} med={np.median(rs):.3f} deg"
        )

    print("\n=== FOCUS SEQS (01, 04, 06, 08, 09) OBSERVABILITY (IRLS H_t_marg) ===")
    by_ob = {(r["seq"], r["condition"]): r for r in obs_rows}
    for seq in FOCUS_SEQS:
        for c in (conds[0], conds[2]):
            o = by_ob[(seq, c)]
            print(
                f"  Seq {seq} {c:<17s}: n={o['n_pairs_used']:4d} effT={o['sum_irls_w_trans_pairs']:6.1f} "
                f"lam_min={o['lam_min_m2']:7.1f} cond={o['cond_number']:6.2f} "
                f"sig_t_w={o['sigma_t_worst_cm']:5.2f}cm "
                f"lam/n={o['lam_min_per_pair_m2']:.3f} "
                f"weak=({o['weak_dir_x']:+.2f},{o['weak_dir_y']:+.2f},{o['weak_dir_z']:+.2f})"
            )

    print(f"\n[EXP-105B Agent A] Completed all 11 seqs in {time.time() - t0:.1f}s")
    print(f"  CSVs -> {OUT_DIR}")
    print(f"  Cache -> {CACHE_DIR}")


if __name__ == "__main__":
    main()
