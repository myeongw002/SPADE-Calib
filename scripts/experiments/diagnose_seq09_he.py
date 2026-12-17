#!/usr/bin/env python3
"""Diagnostic script for KITTI 09 Hand-Eye Translation Observability and GLOBAL_HARD divergence.

Strictly read-only on existing data/outputs; writes all results to a new output directory.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.scale_segmentation import (
    ScalePartition,
    estimate_pair_scales,
)


def compute_translation_observability(
    pairs,
    part: ScalePartition,
    X: np.ndarray,
    scales: np.ndarray,
    wr: np.ndarray,
    wt: np.ndarray,
    hs,
    *,
    apply_soft_l1: bool = False,
    rank_tol: float = 1e-8,
) -> dict:
    """Compute 3-DoF translation observability after marginalizing rotation and active log-scales.

    Whitened Jacobian J = [J_rot (rad), J_trans (m), J_logscale (log-unit)],
    where rows are whitened by (sigma_r_rad, sigma_t_m) and weighted by sqrt(w_outer)
    (and optionally sqrt(rho'(r^2)) = (1 + r^2)^(-1/4) for soft_l1 IRLS).

    Nuisance projection:
      J_n = [J_rot, J_logscale]
      Normalize nonzero columns of J_n -> SVD -> orthonormal basis Q for col(J_n)
      J_eff = J_t - Q @ (Q.T @ J_t)
      H_t = J_eff.T @ J_eff   (units: m^-2 in whitened residual space)
    """
    g = part.groups(pairs)
    wr = np.asarray(wr, dtype=float)
    wt = np.asarray(wt, dtype=float)
    used = (wr > 0) | (wt > 0)
    p = w.subset(pairs, used)
    gu = g[used]
    wru = wr[used]
    wtu = wt[used]
    n_rot = int(np.sum(wru > 0))
    n_trans = int(np.sum(wtu > 0))

    R, t = X[:3, :3], X[:3, 3]
    sigma_r = np.deg2rad(hs.sigma_relative_rotation_deg)
    sigma_t = hs.sigma_relative_translation_m
    sigma = np.r_[np.full(3, sigma_r), np.full(3, sigma_t)]

    # Active scales: segments with wt > 0 and finite scale
    active_segs = [k for k in range(part.count) if np.any((gu == k) & (wtu > 0)) and np.isfinite(scales[k])]
    scale_vec = np.nan_to_num(scales[gu], nan=0.0)

    def raw_whitened(rot_delta, trans_delta, log_s_delta=None):
        Q = Rotation.from_rotvec(rot_delta).as_matrix() @ R
        q = t + trans_delta
        s_eff = scale_vec.copy()
        if log_s_delta is not None:
            for idx, k in enumerate(active_segs):
                s_eff[gu == k] *= np.exp(log_s_delta[idx])
        rr = Rotation.from_matrix(np.swapaxes(p.Rb @ Q, 1, 2) @ (Q @ p.Ra)).as_rotvec()
        rt = np.einsum("nij,j->ni", p.Rb - np.eye(3), q) + s_eff[:, None] * p.tb - p.ta @ Q.T
        return np.c_[rr, rt] / sigma

    r0 = raw_whitened(np.zeros(3), np.zeros(3))
    w_outer = np.repeat(np.c_[wru, wtu], 3, axis=1)
    if apply_soft_l1:
        # soft_l1(z) = 2*(sqrt(1+z)-1), rho'(z) = 1/sqrt(1+z)
        irls = 1.0 / np.sqrt(1.0 + r0 * r0)
        sw = np.sqrt(w_outer * irls)
    else:
        sw = np.sqrt(w_outer)

    # Central finite difference for J_rot (3 cols) and analytic for J_t (3 cols) and J_s (K cols)
    eps = 1e-6
    J_rot = np.empty((6 * p.count, 3), dtype=float)
    for c in range(3):
        d = np.zeros(3)
        d[c] = eps
        fp = (raw_whitened(d, np.zeros(3)) * sw).ravel()
        fm = (raw_whitened(-d, np.zeros(3)) * sw).ravel()
        J_rot[:, c] = (fp - fm) / (2 * eps)

    # Analytic J_t: dr_t/dt = (Rb - I) / sigma_t * sw[:, 3:]
    J_t = np.zeros((p.count, 6, 3), dtype=float)
    J_t[:, 3:, :] = (p.Rb - np.eye(3)[None, :, :]) / sigma_t * sw[:, 3:, None]
    J_t = J_t.reshape(6 * p.count, 3)

    # Analytic J_logscale: dr_t/d(log s_k) = s_k * tb / sigma_t * sw[:, 3:] for pairs in segment k
    J_s = np.zeros((6 * p.count, len(active_segs)), dtype=float)
    for idx, k in enumerate(active_segs):
        col = np.zeros((p.count, 6), dtype=float)
        v = gu == k
        col[v, 3:] = scale_vec[v, None] * p.tb[v] / sigma_t * sw[v, 3:]
        J_s[:, idx] = col.ravel()

    # Build orthonormal basis Q for nuisance space J_n = [J_rot, J_s]
    J_n = np.hstack([J_rot, J_s]) if J_s.shape[1] > 0 else J_rot.copy()
    col_norms = np.linalg.norm(J_n, axis=0)
    keep_cols = col_norms > 1e-12
    if np.any(keep_cols):
        J_n_norm = J_n[:, keep_cols] / col_norms[keep_cols]
        U, sv_n, _ = np.linalg.svd(J_n_norm, full_matrices=False)
        n_rank = int(np.sum(sv_n > sv_n[0] * rank_tol)) if sv_n.size else 0
        Q = U[:, :n_rank]
    else:
        n_rank = 0
        Q = np.zeros((6 * p.count, 0), dtype=float)

    J_eff = J_t - Q @ (Q.T @ J_t) if Q.shape[1] > 0 else J_t.copy()
    H_cond = J_t.T @ J_t
    H_t = J_eff.T @ J_eff

    # Eigendecomposition of H_t (symmetric PSD)
    eigvals, eigvecs = np.linalg.eigh(H_t)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    sv_t = np.sqrt(eigvals)
    rank_t = int(np.sum(sv_t > sv_t[0] * rank_tol)) if sv_t[0] > 0 else 0
    cond_t = float(eigvals[0] / eigvals[-1]) if eigvals[-1] > 1e-30 else float("inf")
    weak_vec = eigvecs[:, -1]

    # Axis-wise conditional vs marginalized info
    # H_cond[i, i]: fixing R, s, and other t axes
    # H_t[i, i]: marginalizing R, s, fixing other t axes
    # 1 / inv(H_t)[i, i]: marginalizing R, s, AND other t axes (Schur complement onto single axis)
    if rank_t == 3 and eigvals[-1] > 1e-18:
        H_inv = np.linalg.inv(H_t)
        marg_axis = [float(1.0 / H_inv[i, i]) for i in range(3)]
    else:
        H_pinv = np.linalg.pinv(H_t, rcond=rank_tol**2)
        marg_axis = [float(1.0 / H_pinv[i, i]) if H_pinv[i, i] > 1e-30 else 0.0 for i in range(3)]

    denom_pair = max(n_trans, 1)
    return dict(
        n_rot=n_rot,
        n_trans=n_trans,
        n_active_scales=len(active_segs),
        nuisance_rank=n_rank,
        apply_soft_l1=apply_soft_l1,
        rank_tol=rank_tol,
        rank_t=rank_t,
        eigvals_m2=eigvals.tolist(),
        lambda_min_m2=float(eigvals[-1]),
        lambda_min_per_pair_m2=float(eigvals[-1] / denom_pair),
        cond_t=cond_t,
        weak_vec_xyz=weak_vec.tolist(),
        cond_info_xyz_m2=[float(H_cond[i, i]) for i in range(3)],
        cond_info_per_pair_xyz_m2=[float(H_cond[i, i] / denom_pair) for i in range(3)],
        rs_marg_info_xyz_m2=[float(H_t[i, i]) for i in range(3)],
        rs_marg_info_per_pair_xyz_m2=[float(H_t[i, i] / denom_pair) for i in range(3)],
        full_marg_info_xyz_m2=marg_axis,
        full_marg_info_per_pair_xyz_m2=[float(v / denom_pair) for v in marg_axis],
    )


def detailed_model_solve(pairs, part, base, wr, wt, X0, ev, ss, hs):
    """Same optimization as run_scale_weighting_final.model, but returning full solver diagnostics."""
    g = part.groups(pairs)
    wr = np.asarray(wr, float).copy()
    wt = np.asarray(wt, float).copy()
    wr[~base] = 0
    wt[~base] = 0
    counts = np.bincount(g[wt > 0], minlength=part.count)
    active = np.flatnonzero(counts >= ss.min_pairs)
    wt[~np.isin(g, active)] = 0
    used = (wr > 0) | (wt > 0)
    p = w.subset(pairs, used)
    groups = g[used]
    weights = np.repeat(np.c_[wr[used], wt[used]], 3, axis=1)
    sigma = np.r_[
        np.full(3, np.deg2rad(hs.sigma_relative_rotation_deg)),
        np.full(3, hs.sigma_relative_translation_m),
    ]
    R0, t0 = X0[:3, :3], X0[:3, 3]

    def ols(m):
        tb = pairs.tb[m]
        return float(np.sum(tb * ev.target_m[m]) / np.sum(tb * tb))

    tm = wt > 0
    starts = [
        ("local_ols", np.array([ols(tm & (g == k)) for k in active])),
        ("pooled_ols", np.full(len(active), ols(tm))),
    ]

    def unpack(x):
        X = np.eye(4)
        X[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
        X[:3, 3] = t0 + x[3:6]
        s = np.full(part.count, np.nan)
        s[active] = np.exp(x[6:])
        return X, s

    def raw(X, s):
        R, t = X[:3, :3], X[:3, 3]
        left = p.Rb @ R
        right = R @ p.Ra
        rr = Rotation.from_matrix(np.swapaxes(left, 1, 2) @ right).as_rotvec()
        scale = np.nan_to_num(s[groups], nan=0.0)
        rt = np.einsum("nij,j->ni", p.Rb - np.eye(3), t) + scale[:, None] * p.tb - p.ta @ R.T
        return np.c_[rr, rt] / sigma

    def fun(x):
        X, s = unpack(x)
        return raw(X, s).ravel()

    lower = np.r_[np.full(6, -np.inf), np.full(len(active), -30.0)]
    upper = np.r_[np.full(6, np.inf), np.full(len(active), 30.0)]

    attempts = []
    sols = []
    for name, s_init in starts:
        x0 = np.r_[np.zeros(6), np.log(s_init)]
        sol = least_squares(
            fun,
            x0,
            bounds=(lower, upper),
            method="trf",
            loss=w.soft_l1_loss(weights),
            x_scale="jac",
            max_nfev=hs.max_nfev,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        X_sol, s_sol = unpack(sol.x)
        r_mat = raw(X_sol, s_sol)
        t_res_m = r_mat[wt[used] > 0, 3:] * hs.sigma_relative_translation_m
        r_res_deg = np.rad2deg(np.linalg.norm(r_mat[wr[used] > 0, :3] * np.deg2rad(hs.sigma_relative_rotation_deg), axis=1))
        sv_jac = np.linalg.svd(sol.jac, compute_uv=False)
        attempts.append(
            dict(
                start_name=name,
                init_scales=s_init.tolist(),
                success=bool(sol.success),
                status=int(sol.status),
                message=str(sol.message),
                nfev=int(sol.nfev),
                cost=float(sol.cost),
                optimality=float(sol.optimality),
                active_mask=sol.active_mask.tolist(),
                final_scales=[float(v) if np.isfinite(v) else None for v in s_sol],
                t_est=X_sol[:3, 3].tolist(),
                t_res_rms_m=float(np.sqrt(np.mean(np.sum(t_res_m**2, axis=1)))),
                t_res_median_m=float(np.median(np.linalg.norm(t_res_m, axis=1))),
                r_res_median_deg=float(np.median(r_res_deg)),
                jac_sv_min=float(sv_jac[-1]),
                jac_sv_max=float(sv_jac[0]),
            )
        )
        sols.append((sol, X_sol, s_sol))

    best_idx = int(np.argmin([a["cost"] if a["success"] else np.inf for a in attempts]))
    _, X_best, s_best = sols[best_idx]
    return X_best, s_best, attempts, best_idx


def temporal_block_random_mask(part: ScalePartition, pairs, base: np.ndarray, target_count: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Keep contiguous temporal blocks of frames until ~target_count base pairs are kept."""
    i, j = pairs.indices.T
    n_frames = part.n_frames
    # Build candidate blocks of length block_len covering [0, n_frames)
    blocks = [(s, min(s + block_len, n_frames)) for s in range(0, n_frames, block_len)]
    order = rng.permutation(len(blocks))
    keep = np.zeros(len(base), dtype=bool)
    for b_idx in order:
        l, r = blocks[b_idx]
        cand = base & (i >= l) & (j < r)
        if not np.any(cand):
            continue
        if keep.sum() + cand.sum() <= target_count:
            keep |= cand
        else:
            need = target_count - int(keep.sum())
            if need > 0:
                idxs = np.flatnonzero(cand & ~keep)
                keep[idxs[:need]] = True
            break
    # If slightly short due to block boundary crossing, top up from remaining contiguous base pairs
    if keep.sum() < target_count:
        rem = np.flatnonzero(base & ~keep)
        need = target_count - int(keep.sum())
        if len(rem) >= need:
            keep[rng.choice(rem, need, replace=False)] = True
    return keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/diag_seq09_20261217")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--n-random", type=int, default=15)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    # Load Sequence 09 inputs via compare_kitti_he
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=Path("/media/myungw00/256GB_SSD/kitti"),
        sfm=None,
        g16=None,
        g64=None,
        only64=False,
        allow_clock_difference=True,
        lag=10,
    )
    d = cmp_he.inputs(cmp_args, "09")
    f64 = cmp_he.native(d, "64")
    f16 = cmp_he.native(d, "16")
    fgt = cmp_he.native(d, "GT")

    # Also load historical KITTI07 handeye.json used in old 16ch config
    he07 = json.loads((ROOT / "handeye.json").read_text())
    X0_he07 = np.array(he07["handeye"]["T_camera_lidar"], dtype=float)
    e_he07 = evaluate_camera_lidar(X0_he07, d.xgt)

    p64 = d.pairs["64"]
    p16 = d.pairs["16"]
    pgt = d.pairs["GT"]
    one = ScalePartition((0, len(d.ids)))

    report = dict(
        sequence="09",
        seed=args.seed,
        n_random=args.n_random,
        X0_errors=dict(
            native_64=evaluate_camera_lidar(f64.X, d.xgt)["translation_error_total_m"],
            native_16=evaluate_camera_lidar(f16.X, d.xgt)["translation_error_total_m"],
            native_GT=evaluate_camera_lidar(fgt.X, d.xgt)["translation_error_total_m"],
            historical_kitti07_handeye=e_he07["translation_error_total_m"],
        ),
    )

    # =========================================================================
    # PART 1: Translation Observability (BASE vs HARD_T, same-state & own-state,
    #         unrobustified vs soft_l1 IRLS)
    # =========================================================================
    ev64 = estimate_pair_scales(p64, f64.X, d.ss)
    fit_hard_64, _, _, _, _ = w.model(p64, f64.part, f64.mask, f64.mask, f64.hard, f64.X, ev64, d.ss, d.hs)
    evgt_64 = estimate_pair_scales(pgt, f64.X, d.ss)
    fit_base_gt64, _, _, _, _ = w.model(pgt, f64.part, f64.mask, f64.mask, f64.mask, f64.X, evgt_64, d.ss, d.hs)
    fit_hard_gt64, _, _, _, _ = w.model(pgt, f64.part, f64.mask, f64.mask, f64.hard, f64.X, evgt_64, d.ss, d.hs)

    obs_rows = []
    configs = [
        ("64", "fixed_64", "BASE", "same_BASE", p64, f64.part, f64.base.T_camera_lidar, f64.base.scales, f64.mask, f64.mask),
        ("64", "fixed_64", "HARD_T", "same_BASE", p64, f64.part, f64.base.T_camera_lidar, f64.base.scales, f64.mask, f64.hard),
        ("64", "fixed_64", "HARD_T", "own_opt", p64, f64.part, fit_hard_64.T_camera_lidar, fit_hard_64.scales, f64.mask, f64.hard),
        ("GT", "fixed_64", "BASE", "same_BASE", pgt, f64.part, fit_base_gt64.T_camera_lidar, fit_base_gt64.scales, f64.mask, f64.mask),
        ("GT", "fixed_64", "HARD_T", "same_BASE", pgt, f64.part, fit_base_gt64.T_camera_lidar, fit_base_gt64.scales, f64.mask, f64.hard),
        ("GT", "fixed_64", "HARD_T", "own_opt", pgt, f64.part, fit_hard_gt64.T_camera_lidar, fit_hard_gt64.scales, f64.mask, f64.hard),
        ("16", "fixed_16", "BASE", "same_BASE", p16, f16.part, f16.base.T_camera_lidar, f16.base.scales, f16.mask, f16.mask),
        ("16", "fixed_16", "HARD_T", "same_BASE", p16, f16.part, f16.base.T_camera_lidar, f16.base.scales, f16.mask, f16.hard),
    ]
    for src, proto, arm, lin_pt, p_cur, part_cur, X_lin, s_lin, wr_cur, wt_cur in configs:
        for use_l1 in (False, True):
            ob = compute_translation_observability(p_cur, part_cur, X_lin, s_lin, wr_cur, wt_cur, d.hs, apply_soft_l1=use_l1)
            ob.update(source=src, protocol=proto, arm=arm, lin_point=lin_pt)
            obs_rows.append(ob)
    report["observability_summary"] = obs_rows

    print("=== PART 1: Translation Observability (Seq 09, GLIM64 fixed_64) ===")
    for r in obs_rows:
        if r["source"] == "64" and r["protocol"] == "fixed_64":
            tag = "soft_l1" if r["apply_soft_l1"] else "unrob  "
            print(
                f"  {r['arm']:6s} [{r['lin_point']:9s}] ({tag}) n_t={r['n_trans']:4d} K={r['n_active_scales']} "
                f"rank={r['rank_t']} lmin={r['lambda_min_m2']:8.3f} cond={r['cond_t']:7.2f} "
                f"weak={np.round(r['weak_vec_xyz'],3)} "
                f"X_cond={r['cond_info_xyz_m2'][0]:8.2f} X_rsmarg={r['rs_marg_info_xyz_m2'][0]:8.2f} "
                f"X_fullmarg={r['full_marg_info_xyz_m2'][0]:8.2f}"
            )

    # =========================================================================
    # PART 2: Matched Random, Stratified Random, and Block-Random Controls
    # =========================================================================
    rng = np.random.default_rng(args.seed)
    n_hard = int(f64.hard.sum())
    g64 = f64.groups
    seg_counts_hard = np.bincount(g64[f64.hard], minlength=f64.part.count)
    base_idx = np.flatnonzero(f64.mask)

    rand_controls = {"total_random": [], "stratified_random": [], "block_random": []}
    for rep in range(args.n_random):
        # 1) Total count matched random
        m_tot = np.zeros(len(f64.mask), dtype=bool)
        m_tot[rng.choice(base_idx, n_hard, replace=False)] = True

        # 2) Stratified per-segment count matched random
        m_strat = np.zeros(len(f64.mask), dtype=bool)
        for k in range(f64.part.count):
            cands = np.flatnonzero(f64.mask & (g64 == k))
            cnt = int(seg_counts_hard[k])
            if cnt > 0:
                m_strat[rng.choice(cands, cnt, replace=False)] = True

        # 3) Temporal block-random (width 40)
        m_blk = temporal_block_random_mask(f64.part, p64, f64.mask, n_hard, 40, rng)

        for cname, cmask in [("total_random", m_tot), ("stratified_random", m_strat), ("block_random", m_blk)]:
            ob = compute_translation_observability(
                p64, f64.part, f64.base.T_camera_lidar, f64.base.scales, f64.mask, cmask, d.hs, apply_soft_l1=False
            )
            fit_c, _, _, act_c, _ = w.model(p64, f64.part, f64.mask, f64.mask, cmask, f64.X, ev64, d.ss, d.hs)
            e_c = evaluate_camera_lidar(fit_c.T_camera_lidar, d.xgt)
            rand_controls[cname].append(
                dict(
                    rep=rep,
                    n_trans=int(cmask.sum()),
                    n_active=int(len(act_c)),
                    t_error_m=e_c["translation_error_total_m"],
                    tx_m=e_c["translation_error_vector_camera_m"][0],
                    ty_m=e_c["translation_error_vector_camera_m"][1],
                    tz_m=e_c["translation_error_vector_camera_m"][2],
                    r_error_deg=e_c["rotation_error_total_deg"],
                    lambda_min_m2=ob["lambda_min_m2"],
                    cond_t=ob["cond_t"],
                    X_fullmarg_m2=ob["full_marg_info_xyz_m2"][0],
                    X_cond_m2=ob["cond_info_xyz_m2"][0],
                )
            )
    report["random_controls"] = rand_controls
    print("\n=== PART 2: Random Controls vs HARD_T (Seq 09, GLIM64 fixed_64, n=15) ===")
    for cname, rows in rand_controls.items():
        t_errs = [r["t_error_m"] for r in rows]
        tx_abs = [abs(r["tx_m"]) for r in rows]
        xmarg = [r["X_fullmarg_m2"] for r in rows]
        lmin = [r["lambda_min_m2"] for r in rows]
        print(
            f"  {cname:18s}: t_err mean={np.mean(t_errs):.4f} (med={np.median(t_errs):.4f}, std={np.std(t_errs):.4f}) "
            f"|tx| mean={np.mean(tx_abs):.4f}  X_fullmarg mean={np.mean(xmarg):.2f}  lmin mean={np.mean(lmin):.2f}"
        )

    # =========================================================================
    # PART 3: Per-Segment Motion Properties & Segment Removal / Restoration
    # =========================================================================
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    rb_minus_i = p64.Rb - np.eye(3)[None, :, :]
    sens_x = np.sum((rb_minus_i @ ex) ** 2, axis=1)
    sens_y = np.sum((rb_minus_i @ ey) ** 2, axis=1)
    sens_z = np.sum((rb_minus_i @ ez) ** 2, axis=1)
    rot_deg = np.rad2deg(Rotation.from_matrix(p64.Rb).magnitude())

    seg_stats = []
    for k in range(f64.part.count):
        mb = f64.mask & (g64 == k)
        mh = f64.hard & (g64 == k)
        seg_stats.append(
            dict(
                segment=k,
                base_n=int(mb.sum()),
                hard_n=int(mh.sum()),
                base_scale=float(f64.base.scales[k]),
                base_sens_x=float(sens_x[mb].sum()),
                hard_sens_x=float(sens_x[mh].sum()),
                base_sens_y=float(sens_y[mb].sum()),
                hard_sens_y=float(sens_y[mh].sum()),
                base_sens_z=float(sens_z[mb].sum()),
                hard_sens_z=float(sens_z[mh].sum()),
                base_rot_deg2=float((rot_deg[mb] ** 2).sum()),
                hard_rot_deg2=float((rot_deg[mh] ** 2).sum()),
            )
        )
    report["segment_motion_stats"] = seg_stats

    seg_ablations = []
    # A) Leave-one-segment-out from BASE
    for k in range(f64.part.count):
        m = f64.mask & (g64 != k)
        fit_a, _, _, act_a, _ = w.model(p64, f64.part, f64.mask, f64.mask, m, f64.X, ev64, d.ss, d.hs)
        e_a = evaluate_camera_lidar(fit_a.T_camera_lidar, d.xgt)
        ob_a = compute_translation_observability(p64, f64.part, f64.base.T_camera_lidar, f64.base.scales, f64.mask, m, d.hs)
        seg_ablations.append(
            dict(
                experiment=f"BASE_drop_seg{k}",
                segment=k,
                n_trans=int(m.sum()),
                n_active=int(len(act_a)),
                t_error_m=e_a["translation_error_total_m"],
                tx_m=e_a["translation_error_vector_camera_m"][0],
                ty_m=e_a["translation_error_vector_camera_m"][1],
                tz_m=e_a["translation_error_vector_camera_m"][2],
                r_error_deg=e_a["rotation_error_total_deg"],
                X_fullmarg_m2=ob_a["full_marg_info_xyz_m2"][0],
                lambda_min_m2=ob_a["lambda_min_m2"],
            )
        )
    # B) Drop one active segment from HARD_T
    for k in range(f64.part.count):
        if seg_counts_hard[k] == 0:
            continue
        m = f64.hard & (g64 != k)
        fit_a, _, _, act_a, _ = w.model(p64, f64.part, f64.mask, f64.mask, m, f64.X, ev64, d.ss, d.hs)
        e_a = evaluate_camera_lidar(fit_a.T_camera_lidar, d.xgt)
        ob_a = compute_translation_observability(p64, f64.part, f64.base.T_camera_lidar, f64.base.scales, f64.mask, m, d.hs)
        seg_ablations.append(
            dict(
                experiment=f"HARD_T_drop_seg{k}",
                segment=k,
                n_trans=int(m.sum()),
                n_active=int(len(act_a)),
                t_error_m=e_a["translation_error_total_m"],
                tx_m=e_a["translation_error_vector_camera_m"][0],
                ty_m=e_a["translation_error_vector_camera_m"][1],
                tz_m=e_a["translation_error_vector_camera_m"][2],
                r_error_deg=e_a["rotation_error_total_deg"],
                X_fullmarg_m2=ob_a["full_marg_info_xyz_m2"][0],
                lambda_min_m2=ob_a["lambda_min_m2"],
            )
        )
    # C) Restore one segment's full BASE pairs into HARD_T
    for k in range(f64.part.count):
        m = f64.hard | (f64.mask & (g64 == k))
        fit_a, _, _, act_a, _ = w.model(p64, f64.part, f64.mask, f64.mask, m, f64.X, ev64, d.ss, d.hs)
        e_a = evaluate_camera_lidar(fit_a.T_camera_lidar, d.xgt)
        ob_a = compute_translation_observability(p64, f64.part, f64.base.T_camera_lidar, f64.base.scales, f64.mask, m, d.hs)
        seg_ablations.append(
            dict(
                experiment=f"HARD_T_restore_seg{k}",
                segment=k,
                n_trans=int(m.sum()),
                n_active=int(len(act_a)),
                t_error_m=e_a["translation_error_total_m"],
                tx_m=e_a["translation_error_vector_camera_m"][0],
                ty_m=e_a["translation_error_vector_camera_m"][1],
                tz_m=e_a["translation_error_vector_camera_m"][2],
                r_error_deg=e_a["rotation_error_total_deg"],
                X_fullmarg_m2=ob_a["full_marg_info_xyz_m2"][0],
                lambda_min_m2=ob_a["lambda_min_m2"],
            )
        )
    report["segment_ablations"] = seg_ablations

    print("\n=== PART 3: Per-Segment Rotation Sensitivity (Seq 09, GLIM64) ===")
    for s in seg_stats:
        print(
            f"  seg {s['segment']}: base_n={s['base_n']:3d} hard_n={s['hard_n']:3d} scale={s['base_scale']:6.2f} "
            f"sens_x={s['base_sens_x']:6.4f}->{s['hard_sens_x']:6.4f} "
            f"rot_deg2={s['base_rot_deg2']:8.1f}->{s['hard_rot_deg2']:8.1f}"
        )
    print("\n=== PART 3b: Key Segment Ablations (Seq 09, GLIM64) ===")
    for r in seg_ablations:
        print(
            f"  {r['experiment']:20s}: n_t={r['n_trans']:4d} t_err={r['t_error_m']:.4f} "
            f"xyz=[{r['tx_m']:+.3f},{r['ty_m']:+.3f},{r['tz_m']:+.3f}] r={r['r_error_deg']:.3f} "
            f"X_fullmarg={r['X_fullmarg_m2']:8.2f} lmin={r['lambda_min_m2']:6.2f}"
        )

    # =========================================================================
    # PART 4: GLOBAL_HARD 26m Divergence & X0 / Mask / Boundary Ablations
    # =========================================================================
    gh_diag = []
    # Inspect GLOBAL and GLOBAL_HARD across fixed_64, fixed_16, native_GT, and X0 ablations
    cases = [
        ("64", "fixed_64_GLOBAL", p64, one, f64.mask, f64.mask, f64.X),
        ("64", "fixed_64_GLOBAL_HARD", p64, one, f64.mask, f64.hard, f64.X),
        ("64", "fixed_64_GLOBAL_HARD_X0=he07", p64, one, f64.mask, f64.hard, X0_he07),
        ("64", "fixed_64_GLOBAL_HARD_X0=BASE64", p64, one, f64.mask, f64.hard, f64.base.T_camera_lidar),
        ("64", "fixed_64_GLOBAL_HARD_X0=GT_oracle", p64, one, f64.mask, f64.hard, d.xgt),
        ("64", "fixed_16_GLOBAL_HARD_X0=nat16", p64, one, f16.mask, f16.hard, f16.X),
        ("64", "fixed_16_GLOBAL_HARD_X0=nat64", p64, one, f16.mask, f16.hard, f64.X),
        ("64", "fixed_16_GLOBAL_HARD_X0=he07", p64, one, f16.mask, f16.hard, X0_he07),
        ("GT", "fixed_64_GLOBAL_HARD_GT", pgt, one, f64.mask, f64.hard, f64.X),
        ("GT", "native_GT_GLOBAL_HARD_GT", pgt, one, fgt.mask, fgt.hard, fgt.X),
        # Also test MULTI and HARD_T with X0=he07 vs native X0 on 64ch and 16ch!
        ("64", "fixed_64_MULTI_X0=he07", p64, f64.part, f64.mask, f64.mask, X0_he07),
        ("64", "fixed_64_HARD_T_X0=he07", p64, f64.part, f64.mask, f64.hard, X0_he07),
        ("16", "fixed_16_MULTI_X0=he07", p16, f16.part, f16.mask, f16.mask, X0_he07),
        ("16", "fixed_16_HARD_T_X0=he07", p16, f16.part, f16.mask, f16.hard, X0_he07),
    ]
    print("\n=== PART 4: GLOBAL_HARD Divergence & X0/Mask Ablations (Seq 09) ===")
    for src, label, p_cur, part_cur, base_m, wt_m, X_init in cases:
        ev_cur = estimate_pair_scales(p_cur, X_init, d.ss)
        X_sol, s_sol, attempts, best_idx = detailed_model_solve(
            p_cur, part_cur, base_m, base_m, wt_m, X_init, ev_cur, d.ss, d.hs
        )
        e_sol = evaluate_camera_lidar(X_sol, d.xgt)
        ob_sol = compute_translation_observability(
            p_cur, part_cur, X_sol, s_sol, base_m, wt_m, d.hs, apply_soft_l1=True
        )
        rec = dict(
            source=src,
            label=label,
            n_trans=int(wt_m.sum()),
            t_error_m=e_sol["translation_error_total_m"],
            tx_m=e_sol["translation_error_vector_camera_m"][0],
            ty_m=e_sol["translation_error_vector_camera_m"][1],
            tz_m=e_sol["translation_error_vector_camera_m"][2],
            r_error_deg=e_sol["rotation_error_total_deg"],
            best_start=attempts[best_idx]["start_name"],
            best_cost=attempts[best_idx]["cost"],
            best_nfev=attempts[best_idx]["nfev"],
            best_success=attempts[best_idx]["success"],
            best_status=attempts[best_idx]["status"],
            best_scales=attempts[best_idx]["final_scales"],
            attempts=attempts,
            sol_obs_softl1=ob_sol,
        )
        gh_diag.append(rec)
        print(
            f"  {label:32s}: t_err={rec['t_error_m']:7.4f}m xyz=[{rec['tx_m']:+7.3f},{rec['ty_m']:+6.3f},{rec['tz_m']:+6.3f}] "
            f"r={rec['r_error_deg']:.3f}deg cost={rec['best_cost']:8.1f} nfev={rec['best_nfev']:3d} "
            f"ok={rec['best_success']} s={rec['best_scales'][0] if len(rec['best_scales'])==1 else 'multi'} "
            f"lmin_l1={ob_sol['lambda_min_m2']:.3f}"
        )

    # Also test: what if we run the full native pipeline on 64ch and 16ch using X0=he07 (re-gating + re-segmenting + HARD_T)?
    print("\n=== PART 4b: Full Pipeline Replay with X0=he07 (to isolate X0 effect on 16ch vs 64ch) ===")
    replay_he07 = []
    for src_name, p_cur in [("64", p64), ("16", p16), ("GT", pgt)]:
        part_h, _ = w.adaptive_partition(p_cur, len(d.ids), X0_he07, d.ss)
        ev_h = estimate_pair_scales(p_cur, X0_he07, d.ss)
        base_h = w.fit_segmented_motion_pairs(p_cur, part_h, X0_he07, d.hs, segmentation_settings=d.ss)
        g_h = part_h.groups(p_cur)
        mask_h = ev_h.valid & (g_h >= 0)
        he_h = estimate_pair_scales(p_cur, base_h.T_camera_lidar, d.ss)
        dist_h = np.linalg.norm(p_cur.tb, axis=1)
        targ_h = np.sum(p_cur.tb * he_h.target_m, axis=1) / np.maximum(dist_h, 1e-15)
        ws_h = w.windows(part_h, p_cur, mask_h, dist_h, targ_h, w.WIDTH, w.STRIDE)
        hard_h, _ = w.reject(part_h, p_cur, mask_h, ws_h, w.TAU)
        cnt_h = np.bincount(g_h[hard_h], minlength=part_h.count)
        hard_h &= np.isin(g_h, np.flatnonzero(cnt_h >= d.ss.min_pairs))
        fit_ht, _, _, act_ht, _ = w.model(p_cur, part_h, mask_h, mask_h, hard_h, X0_he07, ev_h, d.ss, d.hs)
        e_base = evaluate_camera_lidar(base_h.T_camera_lidar, d.xgt)
        e_ht = evaluate_camera_lidar(fit_ht.T_camera_lidar, d.xgt)
        rec = dict(
            source=src_name,
            boundaries=list(part_h.boundaries),
            n_base=int(mask_h.sum()),
            n_hard=int(hard_h.sum()),
            n_active=int(len(act_ht)),
            base_t_error_m=e_base["translation_error_total_m"],
            base_xyz=e_base["translation_error_vector_camera_m"],
            base_r_deg=e_base["rotation_error_total_deg"],
            hard_t_error_m=e_ht["translation_error_total_m"],
            hard_xyz=e_ht["translation_error_vector_camera_m"],
            hard_r_deg=e_ht["rotation_error_total_deg"],
        )
        replay_he07.append(rec)
        print(
            f"  {src_name:>2s} (X0=he07): bounds={rec['boundaries']} n_base={rec['n_base']} n_hard={rec['n_hard']} "
            f"BASE={rec['base_t_error_m']:.4f}m ({rec['base_r_deg']:.3f}deg) "
            f"HARD_T={rec['hard_t_error_m']:.4f}m ({rec['hard_r_deg']:.3f}deg) "
            f"HARD_T_xyz={np.round(rec['hard_xyz'],4)}"
        )
    report["global_hard_diagnostics"] = gh_diag
    report["replay_with_he07_X0"] = replay_he07

    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved full diagnostics to {out / 'summary.json'}")


if __name__ == "__main__":
    main()
