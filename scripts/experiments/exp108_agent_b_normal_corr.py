#!/usr/bin/env python3
"""SPADE-EXP-108 Agent B: PCA Normal Reliability & Stability, Fixed vs GT-Rematch
Correspondence Quality, Gradient/LOO/Harmful-Update Contribution, Seq 04 Failure
Groups, Predictive Power (AUROC/AUPRC/Risk-Coverage + Seq Bootstrap), and Fig Data.

Strictly GT-free for all reliability, PCA, stability, and uncertainty scores.
GT is used ONLY for post-hoc evaluation metrics (|r_GT|, rematching, harmful vs
helpful direction, and AUROC/AUPRC targets).
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp106_common import (
    CACHE_DIR as EXP106_CACHE,
    classify_planes_in_frame,
    get_seq_w2_specs,
    load_or_build_seq_pgo,
    query_segment_planes_for_window,
)
from exp108_agent_a_uncertainty import plane_normal_variance
from exp108_common import K_NN_PCA, PCA_MAX_PLAN, PCA_MAX_RAD
from exp_all11_common import ALL_SEQS, write_csv
from run_exp106_calibration import _unpack_planes

EXP107_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
EXP107_OUT = ROOT / "results/exp107_overlap_redundancy_20261228"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
OUT_DIR = ROOT / "results/exp108_sfm_reliability_20261228"

RADII = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
MAX_PERP_W = [2.20, 1.20, 0.60, 0.40, 0.30, 0.25]
MAX_PERP_G = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
NORMAL_COS = 0.866
RAY_COS = 0.174


def _fast_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties via average ranks). Higher score = more positive."""
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y]))
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def _fast_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Average Precision (AUPRC). Higher score = more positive."""
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(np.sum(y))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_ord = y[order].astype(np.float64)
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1, dtype=np.float64)
    return float(np.sum(prec * y_ord) / n_pos)


def _pca_single(pts_nbr: np.ndarray, pt_ref: np.ndarray) -> tuple[np.ndarray, bool, float, float]:
    """Compute PCA normal & has_n from (K, 3) neighbor array."""
    mu = pts_nbr.mean(axis=0, keepdims=True)
    dif = pts_nbr - mu
    cov = (dif.T @ dif) / float(len(pts_nbr))
    ev, vec = np.linalg.eigh(cov)
    l0 = max(float(ev[0]), 0.0)
    l1 = max(float(ev[1]), 1e-12)
    n = vec[:, 0].copy()
    if float(np.dot(n, pt_ref)) > 0.0:
        n = -n
    rad = float(np.max(np.linalg.norm(pts_nbr - pt_ref[None, :], axis=1)))
    has_n = (rad <= PCA_MAX_RAD) and ((l0 / l1) <= PCA_MAX_PLAN) and (l1 >= 0.01)
    return n, bool(has_n), l0, l1


def _build_window_plane_dict(seq: str, cond: str, z_pln, pgo_lookup, specs, bounds):
    """Exact window-level plane dicts (incl. thickness & patch_radius_m) for GT rematch."""
    is_seg = cond == "E3_PGO_SEG"
    by_anc: dict[tuple[int, int], dict[str, Any]] = {}
    seg_cache: dict[int, tuple[Any, Any]] = {}
    for sp in specs:
        sk = sp.seg_id
        T_anc = pgo_lookup[sp.anchor_frame]
        if is_seg:
            if sk not in seg_cache:
                seg_cache[sk] = _unpack_planes(z_pln, f"{cond}_s{sk:02d}")
            seg_pw, seg_sup = seg_cache[sk]
            pd, _ = query_segment_planes_for_window(seg_pw, seg_sup, T_anc, max_anchor_dist_m=65.0, include_patch_radius=True)
        else:
            wpw, wsup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}_w{sp.win_id:02d}")
            pd, _ = classify_planes_in_frame(wpw, T_anc, support_dict=wsup)
        if len(pd["plane_c"]) > 0:
            pd["tree"] = cKDTree(pd["plane_c"])
        else:
            pd["tree"] = None
        by_anc[(int(sk), int(sp.anchor_frame))] = pd
    return by_anc


def _normal_stability_seq(
    z_sfm,
    z_unc,
    plane_by_anc_e2: dict,
    e2_match_lookup: dict[int, tuple[int, np.ndarray, np.ndarray]],
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """B2: Neighbor bootstrap, fixed-nbr cov perturbation, and rebuilt-tree cov perturbation."""
    strat = z_unc["strat_idx"]
    pts_all = z_sfm["lm_xyz_anchor"]
    nbr_all = z_sfm["lm_pca_nbr_idx"]
    win_start = z_sfm["lm_win_local_start"]
    lm_win = z_sfm["lm_win_idx"]
    lm_has_n = z_sfm["lm_has_n"]
    lm_n = z_sfm["lm_sfm_n"]
    lm_eig = z_sfm["lm_pca_eig_asc"]
    lm_cov = z_unc["lm_cov_anchor"]
    lm_rank = z_unc["lm_rank"]

    rng = np.random.default_rng(seed)
    n_s = len(strat)
    std_boot = np.full(n_s, np.nan)
    std_cov_fix = np.full(n_s, np.nan)
    p90_cov_fix = np.full(n_s, np.nan)
    std_cov_reb = np.full(n_s, np.nan)
    p_to_np = 0; np_to_p = 0; n_p0 = 0; n_np0 = 0
    gate_flips = 0; gate_tot = 0
    match_changed = 0; match_tot = 0

    # Group stratified samples by window for efficient rebuilt-tree perturbation
    win_to_spos: dict[int, list[int]] = defaultdict(list)
    for si, gi in enumerate(strat):
        if nbr_all[gi, 0] >= 0:
            win_to_spos[int(lm_win[gi])].append(si)

    # Precompute Cholesky factors for rank-3 landmarks once per window
    for wi, sposes in win_to_spos.items():
        wa, wb = int(win_start[wi]), int(win_start[wi + 1])
        pts_w = pts_all[wa:wb]
        n_w = len(pts_w)
        if n_w < K_NN_PCA:
            continue
        cov_w = lm_cov[wa:wb]
        rk_w = lm_rank[wa:wb]
        L_w = np.zeros_like(cov_w)
        ok_w = (rk_w == 3) & np.all(np.isfinite(cov_w), axis=(1, 2))
        if np.any(ok_w):
            # Safe PSD Cholesky with tiny jitter
            cw_ok = cov_w[ok_w] + 1e-12 * np.eye(3)[None, :, :]
            # Cap extreme unphysical perturbation at 5m std to keep KDTree sane while preserving instability
            ev_c, vec_c = np.linalg.eigh(cw_ok)
            ev_c = np.clip(ev_c, 0.0, 25.0)
            L_w[ok_w] = vec_c * np.sqrt(ev_c)[:, None, :]

        # (1) Neighbor bootstrap (16 draws) & (2) Fixed-nbr covariance perturbation (16 draws)
        for si in sposes:
            gi = int(strat[si])
            li = gi - wa
            nbr_li = nbr_all[gi]
            n0 = lm_n[gi]
            h0 = bool(lm_has_n[gi])
            if h0:
                n_p0 += 1
            else:
                n_np0 += 1

            pts_nb = pts_w[nbr_li]
            pt_ref = pts_w[li]
            angs_b = []
            for _ in range(16):
                pick = rng.integers(0, K_NN_PCA, size=K_NN_PCA)
                nb_n, _, _, _ = _pca_single(pts_nb[pick], pt_ref)
                angs_b.append(math.degrees(math.acos(float(np.clip(abs(np.dot(n0, nb_n)), 0.0, 1.0)))))
            std_boot[si] = float(np.std(angs_b))

            L_nb = L_w[nbr_li]
            angs_f = []
            n_flip_here = 0
            for _ in range(16):
                noise = rng.normal(0.0, 1.0, size=(K_NN_PCA, 3))
                d_nb = np.einsum("kij,kj->ki", L_nb, noise)
                pts_pert = pts_nb + d_nb
                ref_pert = pts_pert[0] if nbr_li[0] == li else pt_ref
                nf, hf, _, _ = _pca_single(pts_pert, ref_pert)
                angs_f.append(math.degrees(math.acos(float(np.clip(abs(np.dot(n0, nf)), 0.0, 1.0)))))
                if h0 and (not hf):
                    n_flip_here += 1
                if (not h0) and hf:
                    n_flip_here += 1
            std_cov_fix[si] = float(np.sqrt(np.mean(np.square(angs_f))))
            p90_cov_fix[si] = float(np.percentile(angs_f, 90))
            if h0:
                p_to_np += (1 if n_flip_here > 0 else 0)
            else:
                np_to_p += (1 if n_flip_here > 0 else 0)

        # (3) Rebuilt KDTree neighborhood + cov perturbation (6 trials per active window)
        ang_reb_acc: dict[int, list[float]] = {si: [] for si in sposes}
        for _ in range(6):
            noise_w = rng.normal(0.0, 1.0, size=(n_w, 3))
            d_w = np.einsum("nij,nj->ni", L_w, noise_w)
            pts_wp = pts_w + d_w
            tree_p = cKDTree(pts_wp)
            q_pts = np.array([pts_wp[int(strat[si]) - wa] for si in sposes], dtype=np.float64)
            dists_p, idxs_p = tree_p.query(q_pts, k=K_NN_PCA)
            for k_s, si in enumerate(sposes):
                gi = int(strat[si])
                n0 = lm_n[gi]
                h0 = bool(lm_has_n[gi])
                nr, hr, _, _ = _pca_single(pts_wp[idxs_p[k_s]], q_pts[k_s])
                ang_reb_acc[si].append(math.degrees(math.acos(float(np.clip(abs(np.dot(n0, nr)), 0.0, 1.0)))))
                if gi in e2_match_lookup:
                    _, _, pn_orig = e2_match_lookup[gi]
                    # Check normal gate flip at X_gt? Better: pass X_cur rotation inside lookup
                    R_cur, lidx_orig, pn_l = e2_match_lookup[gi]
                    nd0 = abs(float(np.dot(n0 @ R_cur, pn_l))) >= NORMAL_COS
                    ndr = abs(float(np.dot(nr @ R_cur, pn_l))) >= NORMAL_COS
                    gate_tot += 1
                    if nd0 != ndr:
                        gate_flips += 1
                    match_tot += 1
                    if not hr and h0:
                        match_changed += 1
                    elif hr and not ndr:
                        match_changed += 1
        for si in sposes:
            if ang_reb_acc[si]:
                std_cov_reb[si] = float(np.sqrt(np.mean(np.square(ang_reb_acc[si]))))

    # Map stratified std_cov_fix back to full N_lm array (NaN outside sample)
    lm_norm_std = np.full(len(pts_all), np.nan, dtype=np.float64)
    lm_norm_std[strat] = std_cov_fix

    # Compute PCA shape stats across ALL landmarks
    l3 = np.maximum(lm_eig[:, 0], 0.0)
    l2 = np.maximum(lm_eig[:, 1], 0.0)
    l1 = np.maximum(lm_eig[:, 2], 1e-12)
    P_all = (l2 - l3) / l1
    L_all = (l1 - l2) / l1
    S_all = l3 / l1
    V_all = l3 / np.maximum(l1 + l2 + l3, 1e-12)

    out = {
        "n_strat": int(n_s),
        "planarity_med": round(float(np.nanmedian(P_all)), 4),
        "planarity_has_n_med": round(float(np.nanmedian(P_all[lm_has_n])), 4) if np.any(lm_has_n) else float("nan"),
        "linearity_med": round(float(np.nanmedian(L_all)), 4),
        "scattering_med": round(float(np.nanmedian(S_all)), 4),
        "surf_var_med": round(float(np.nanmedian(V_all)), 4),
        "norm_std_boot_med_deg": round(float(np.nanmedian(std_boot)), 3),
        "norm_std_cov_fix_med_deg": round(float(np.nanmedian(std_cov_fix)), 3),
        "norm_std_cov_fix_p90_deg": round(float(np.nanpercentile(std_cov_fix, 90)), 3),
        "norm_std_cov_reb_med_deg": round(float(np.nanmedian(std_cov_reb)), 3),
        "p_to_np_pct": round(100.0 * p_to_np / max(n_p0, 1), 2),
        "np_to_p_pct": round(100.0 * np_to_p / max(n_np0, 1), 2),
        "gate_flip_pct": round(100.0 * gate_flips / max(gate_tot, 1), 2),
        "match_change_pct": round(100.0 * match_changed / max(match_tot, 1), 2),
        "n_p0": n_p0, "n_np0": n_np0,
    }
    return out, lm_norm_std


def _process_seq(seq: str, plane_by_anc_cache: dict | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    z_sfm = np.load(CACHE_DIR / f"sfm_cache_seq_{seq}.npz")
    z_unc = np.load(CACHE_DIR / f"unc_seq_{seq}.npz")
    z_pln = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    bounds = z_sfm["boundaries"]
    specs, _ = get_seq_w2_specs(bounds)
    X_gt = z_sfm["X_gt"]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    T_lc_gt = np.linalg.inv(X_gt)
    R_lc_gt, t_lc_gt = T_lc_gt[:3, :3], T_lc_gt[:3, 3]

    lm_seg = z_sfm["lm_seg_id"]
    lm_anc = z_sfm["lm_anc_fid"]
    lm_pid = z_sfm["lm_pid"]
    lm_has_n = z_sfm["lm_has_n"]
    lm_n = z_sfm["lm_sfm_n"]
    lm_eig = z_sfm["lm_pca_eig_asc"]
    lm_rad = z_sfm["lm_pca_rad"]
    lm_sfm_w = z_sfm["lm_sfm_w"]
    lm_col_err = z_sfm["lm_colmap_err"]
    lm_tr_len = z_sfm["lm_track_len"]
    lm_cov = z_unc["lm_cov_anchor"]
    lm_rank = z_unc["lm_rank"]
    lm_depth = z_unc["lm_depth_med_m"]
    lm_tri = z_unc["lm_tri_max_deg"]
    lm_sdep = z_unc["lm_sigma_depth_obs"]
    lm_smax = z_unc["lm_sigma_max"]
    lm_reproj = z_unc["lm_reproj_mean"]
    lm_jump = z_unc["lm_n_jump_obs"]

    l3 = np.maximum(lm_eig[:, 0], 0.0)
    l2 = np.maximum(lm_eig[:, 1], 1e-12)
    l1 = np.maximum(lm_eig[:, 2], 1e-12)
    lm_plan = (l2 - l3) / l1
    lm_nat_ratio = l3 / l2

    seg_anc_pid_to_idx = {
        (int(lm_seg[i]), int(lm_anc[i]), int(lm_pid[i])): i
        for i in range(len(lm_pid))
    }

    # Build plane lookups for E2 and E3 (used for GT rematch & thickness/extent lookup)
    pln_e2 = _build_window_plane_dict(seq, "E2_PGO_WIN", z_pln, pgo_lookup, specs, bounds)
    pln_e3 = _build_window_plane_dict(seq, "E3_PGO_SEG", z_pln, pgo_lookup, specs, bounds)

    # First collect E2 match lookup for B2 gate flip check
    z107_e2 = np.load(EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.npz")
    e2_match_lookup: dict[int, tuple[np.ndarray, int, np.ndarray]] = {}
    for it_m in (0, 5):
        Xb = z107_e2[f"it{it_m}_X_before"]
        for s_i, a_i, p_i, li_i, np_i in zip(
            z107_e2[f"it{it_m}_seg"], z107_e2[f"it{it_m}_anc"],
            z107_e2[f"it{it_m}_pid"], z107_e2[f"it{it_m}_lidx"], z107_e2[f"it{it_m}_N_p"],
        ):
            gi = seg_anc_pid_to_idx[(int(s_i), int(a_i), int(p_i))]
            if gi not in e2_match_lookup:
                e2_match_lookup[gi] = (Xb[:3, :3], int(li_i), np_i)

    norm_row, lm_norm_std = _normal_stability_seq(z_sfm, z_unc, pln_e2, e2_match_lookup, seed=42 + int(seq))
    norm_row = {"seq": seq, **norm_row}

    # B3 + B4 + Feature arrays for Section 9 prediction
    corr_rows: list[dict[str, Any]] = []
    pred_arrays: list[dict[str, np.ndarray]] = []
    opt_contrib_rows_raw: list[dict[str, float | int | str]] = []
    seq04_groups_rows: list[dict[str, Any]] = []
    fig_dump: dict[str, Any] = {}

    for cond, pln_map in (("E2_PGO_WIN", pln_e2), ("E3_PGO_SEG", pln_e3)):
        z107 = np.load(EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz")
        for it in (0, 1, 5):
            pfx = f"it{it}"
            stage = f"{'Fine' if it >= 3 else 'Coarse'}_it{it}"
            is_fine = it >= 3
            seg_a = z107[f"{pfx}_seg"]
            anc_a = z107[f"{pfx}_anc"]
            pid_a = z107[f"{pfx}_pid"]
            pc_a = z107[f"{pfx}_P_c"]
            cp_a = z107[f"{pfx}_C_p"]
            np_a = z107[f"{pfx}_N_p"]
            gid_a = z107[f"{pfx}_G_id"]
            lidx_a = z107[f"{pfx}_lidx"]
            cid_a = z107[f"{pfx}_cid"]
            r0_a = z107[f"{pfx}_r0"]
            w_eff = z107[f"{pfx}_w_eff"]
            J_t = z107[f"{pfx}_J_t"]
            Xb = z107[f"{pfx}_X_before"]
            n_res = len(pid_a)

            idxs = np.array([seg_anc_pid_to_idx[(int(s), int(a), int(p))] for s, a, p in zip(seg_a, anc_a, pid_a)], dtype=np.int64)
            # Fixed correspondence GT residual
            r_gt_signed = np.einsum("ij,ij->i", (pc_a - t_gt) @ R_gt - cp_a, np_a)
            r_gt_abs = np.abs(r_gt_signed)

            # Plane thickness & distance to finite support
            p_th = np.full(n_res, np.nan, dtype=np.float64)
            p_rad_sup = np.full(n_res, np.nan, dtype=np.float64)
            # GT rematching
            gt_matched = np.zeros(n_res, dtype=bool)
            gt_r_abs = np.full(n_res, np.nan, dtype=np.float64)
            plane_changed = np.zeros(n_res, dtype=bool)
            n_ang_mismatch = np.zeros(n_res, dtype=np.float64)

            pl_gt_all = pc_a @ R_lc_gt.T + t_lc_gt
            n_sfm_gt_all = lm_n[idxs] @ R_gt
            ray_l_gt_all = (pc_a / np.maximum(np.linalg.norm(pc_a, axis=1, keepdims=True), 1e-9)) @ R_gt
            has_n_m = lm_has_n[idxs]
            n_ang_mismatch = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n_sfm_gt_all, np_a)), 0.0, 1.0)))

            # Group by (seg, anc) for fast KDTree rematch
            grp_win: dict[tuple[int, int], list[int]] = defaultdict(list)
            for k in range(n_res):
                grp_win[(int(seg_a[k]), int(anc_a[k]))].append(k)
            for key, ks in grp_win.items():
                pd = pln_map.get(key)
                if pd is None or pd["tree"] is None:
                    continue
                ks_arr = np.asarray(ks, dtype=np.int64)
                lis = lidx_a[ks_arr]
                p_th[ks_arr] = pd["plane_th"][lis]
                if "plane_patch_radius_m" in pd:
                    p_rad_sup[ks_arr] = pd["plane_patch_radius_m"][lis]
                elif "plane_area_m2" in pd:
                    p_rad_sup[ks_arr] = np.sqrt(np.maximum(pd["plane_area_m2"][lis], 0.0) / math.pi)
                # Rematch at X_gt
                n_pl = len(pd["plane_c"])
                k_cand = min(8, n_pl)
                ds, nn = pd["tree"].query(pl_gt_all[ks_arr], k=k_cand, distance_upper_bound=RADII[it])
                if k_cand == 1:
                    ds = ds[:, None]; nn = nn[:, None]
                vc = np.isfinite(ds) & (nn < n_pl)
                nn_safe = np.where(vc, nn, 0)
                cn = pd["plane_n"][nn_safe]
                nd = np.abs(np.einsum("ni,nki->nk", n_sfm_gt_all[ks_arr], cn))
                rd = np.einsum("ni,nki->nk", ray_l_gt_all[ks_arr], cn)
                if not is_fine:
                    ok_c = vc & has_n_m[ks_arr, None] & (nd >= NORMAL_COS)
                else:
                    ok_c = vc & np.where(has_n_m[ks_arr, None], nd >= NORMAL_COS, rd <= -RAY_COS)
                any_o = np.any(ok_c, axis=1)
                if np.any(any_o):
                    sub_i = np.flatnonzero(any_o)
                    fk = np.argmax(ok_c[sub_i], axis=1)
                    sel_p = nn[sub_i, fk]
                    c_m = pd["plane_c"][sel_p]
                    n_m = pd["plane_n"][sel_p]
                    g_m = pd["plane_grp"][sel_p]
                    perp = np.abs(np.einsum("ij,ij->i", pl_gt_all[ks_arr[sub_i]] - c_m, n_m))
                    gate = np.where(g_m == 0, MAX_PERP_G[it], MAX_PERP_W[it])
                    kp = perp <= gate
                    if np.any(kp):
                        ki_kp = ks_arr[sub_i[kp]]
                        gt_matched[ki_kp] = True
                        gt_r_abs[ki_kp] = perp[kp]
                        plane_changed[ki_kp] = sel_p[kp] != lidx_a[ki_kp]

            # Distance beyond finite plane support
            tang_vec = (pl_gt_all - cp_a) - np.einsum("ij,ij->i", pl_gt_all - cp_a, np_a)[:, None] * np_a
            tang_d = np.linalg.norm(tang_vec, axis=1)
            dist_beyond_sup = np.maximum(tang_d - np.where(np.isfinite(p_rad_sup), p_rad_sup, 0.0), 0.0)

            # Exact sigma_plane at X_before (GT-free primary) and X_gt (oracle)
            u_c_cur = np_a @ Xb[:3, :3].T
            Ca_m = lm_cov[idxs]
            ok_cov = (lm_rank[idxs] == 3) & np.all(np.isfinite(Ca_m), axis=(1, 2))
            sigma_plane = np.full(n_res, np.nan, dtype=np.float64)
            if np.any(ok_cov):
                sigma_plane[ok_cov] = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u_c_cur[ok_cov], Ca_m[ok_cov], u_c_cur[ok_cov]), 0.0))
            sigma_comb = np.sqrt(sigma_plane ** 2 + np.where(np.isfinite(p_th), p_th, 0.0) ** 2)

            # Per-residual Hessian trace & gradient contribution + harmful/helpful vs GT direction
            h_tr = w_eff * np.sum(J_t * J_t, axis=1)  # trace(w * J_t^T J_t) = w ||J_t||^2
            g_vecs = (w_eff * r0_a)[:, None] * J_t    # g = sum w r J_t
            neg_g_vecs = -g_vecs                      # steepest descent step direction
            g_norm = np.linalg.norm(g_vecs, axis=1)
            d_gt = t_gt - Xb[:3, 3]
            d_gt_n = float(np.linalg.norm(d_gt))
            d_gt_u = d_gt / d_gt_n if d_gt_n > 1e-9 else np.zeros(3)
            proj_gt = neg_g_vecs @ d_gt_u  # >0 helpful (toward GT), <0 harmful (away from GT)
            is_harmful = proj_gt < 0.0

            # Summarize B3 correspondence quality (E2 & E3, it0/it1/it5)
            corr_rows.append({
                "seq": seq, "cond": cond, "stage": stage, "n_res": int(n_res),
                "fixed_rgt_med_cm": round(float(np.median(r_gt_abs)) * 100.0, 4),
                "fixed_rgt_mean_cm": round(float(np.mean(r_gt_abs)) * 100.0, 4),
                "fixed_rgt_rmse_cm": round(float(np.sqrt(np.mean(r_gt_abs ** 2))) * 100.0, 4),
                "fixed_rgt_p90_cm": round(float(np.percentile(r_gt_abs, 90)) * 100.0, 4),
                "fixed_le5cm_pct": round(100.0 * float(np.mean(r_gt_abs <= 0.05)), 2),
                "fixed_gt10cm_pct": round(100.0 * float(np.mean(r_gt_abs > 0.10)), 2),
                "fixed_gt25cm_pct": round(100.0 * float(np.mean(r_gt_abs > 0.25)), 2),
                "fixed_gt50cm_pct": round(100.0 * float(np.mean(r_gt_abs > 0.50)), 2),
                "gt_rematch_kept_pct": round(100.0 * float(np.mean(gt_matched)), 2),
                "gt_rematch_r_med_cm": round(float(np.nanmedian(gt_r_abs)) * 100.0, 4) if np.any(gt_matched) else float("nan"),
                "gt_rematch_plane_chg_pct": round(100.0 * float(np.sum(plane_changed) / max(np.sum(gt_matched), 1)), 2),
                "beyond_sup_p90_m": round(float(np.percentile(dist_beyond_sup, 90)), 3),
                "n_ang_med_deg": round(float(np.median(n_ang_mismatch[has_n_m])), 3) if np.any(has_n_m) else float("nan"),
                "n_jump_res": int(np.sum(lm_jump[idxs] > 0)),
            })

            # Save E2 arrays for pooled/macro prediction (Section 9) & B4 quantiles
            if cond == "E2_PGO_WIN":
                pred_arrays.append({
                    "seq": np.full(n_res, int(seq), dtype=np.int16),
                    "it": np.full(n_res, it, dtype=np.int8),
                    "gid": gid_a.astype(np.int8),
                    "pid": pid_a.astype(np.int64),
                    "r_gt_abs": r_gt_abs.astype(np.float32),
                    "sfm_dist_risk": (1.0 / np.maximum(lm_sfm_w[idxs], 1e-6)).astype(np.float32),
                    "depth": lm_depth[idxs].astype(np.float32),
                    "neg_track": (-lm_tr_len[idxs]).astype(np.float32),
                    "reproj": lm_reproj[idxs].astype(np.float32),
                    "neg_tri": (-lm_tri[idxs]).astype(np.float32),
                    "sigma_depth": lm_sdep[idxs].astype(np.float32),
                    "sigma_max": np.where(np.isfinite(lm_smax[idxs]), lm_smax[idxs], np.nan).astype(np.float32),
                    "sigma_plane": sigma_plane.astype(np.float32),
                    "sigma_comb": sigma_comb.astype(np.float32),
                    "neg_planarity": (-lm_plan[idxs]).astype(np.float32),
                    "pca_nat_ratio": lm_nat_ratio[idxs].astype(np.float32),
                    "pca_norm_std": lm_norm_std[idxs].astype(np.float32),
                    "h_tr": h_tr.astype(np.float32),
                    "g_norm": g_norm.astype(np.float32),
                    "proj_gt": proj_gt.astype(np.float32),
                    "is_harmful": is_harmful.astype(np.int8),
                    "plane_changed": plane_changed.astype(np.int8),
                    "gt_matched": gt_matched.astype(np.int8),
                })

            # Seq 04 Table 5 groups & Fig 3 data dump
            if seq == "04":
                if cond == "E2_PGO_WIN" and it == 0:
                    fig_dump["e2_it0_wx_pid"] = pid_a[gid_a == 1]
                    fig_dump["e2_it0_wx_pc"] = pc_a[gid_a == 1]
                    fig_dump["e2_it0_wx_rgt"] = r_gt_abs[gid_a == 1]
                    fig_dump["e2_it0_wx_cid"] = cid_a[gid_a == 1]
                    fig_dump["e2_it0_wx_anc"] = anc_a[gid_a == 1]
                    fig_dump["e2_it0_wx_gi"] = idxs[gid_a == 1]
                if cond == "E3_PGO_SEG" and it == 0:
                    fig_dump["e3_it0_wx_pid"] = pid_a[gid_a == 1]
                    fig_dump["e3_it0_wx_pc"] = pc_a[gid_a == 1]
                    fig_dump["e3_it0_wx_rgt"] = r_gt_abs[gid_a == 1]
                    fig_dump["e3_it0_wx_cid"] = cid_a[gid_a == 1]
                    fig_dump["e3_it0_wx_anc"] = anc_a[gid_a == 1]
                    fig_dump["e3_it0_wx_gi"] = idxs[gid_a == 1]
                if cond == "E3_PGO_SEG" and it == 1:
                    fig_dump["e3_it1_wx_pid"] = pid_a[gid_a == 1]
                    fig_dump["e3_it1_wx_cid"] = cid_a[gid_a == 1]
                    fig_dump["e3_it1_wx_rgt"] = r_gt_abs[gid_a == 1]
                    fig_dump["e3_it1_wx_gi"] = idxs[gid_a == 1]
                    fig_dump["e3_it1_wx_cp"] = cp_a[gid_a == 1]
                    fig_dump["e3_it1_wx_np"] = np_a[gid_a == 1]
                    # Project E3 it0/it1 Wall_X groups onto their best ACTUAL observing Camera2 frame (strictly Z > 0)
                    z_optr, z_ofid, z_ouv = z_sfm["obs_ptr"], z_sfm["obs_fid"], z_sfm["obs_uv"]
                    lm_up_s = z_sfm["lm_up_idx"]
                    wx_gis = idxs[gid_a == 1]
                    wx_pids = pid_a[gid_a == 1]
                    wx_cids = cid_a[gid_a == 1]
                    wx_rgts = r_gt_abs[gid_a == 1]
                    f_cnt: dict[int, int] = defaultdict(int)
                    for gi_w in wx_gis:
                        ui_w = int(lm_up_s[gi_w])
                        for fo in set(int(x) for x in z_ofid[z_optr[ui_w]:z_optr[ui_w + 1]]):
                            if fo != 102:  # avoid outlier pose frame
                                f_cnt[fo] += 1
                    def _dump_best_frame(prefix_f: str, target_gis: np.ndarray, target_pids: np.ndarray, target_tags: np.ndarray, target_rgts: np.ndarray) -> None:
                        fc: dict[int, int] = defaultdict(int)
                        for gi_w in target_gis:
                            ui_w = int(lm_up_s[gi_w])
                            for fo in set(int(x) for x in z_ofid[z_optr[ui_w]:z_optr[ui_w + 1]]):
                                if fo != 102:
                                    fc[fo] += 1
                        if not fc:
                            return
                        bf = max(fc, key=fc.get)
                        uv_l, tag_l, r_l, p_l, sd_l = [], [], [], [], []
                        for gi_w, pi_w, tg_w, rg_w in zip(target_gis, target_pids, target_tags, target_rgts):
                            ui_w = int(lm_up_s[gi_w])
                            aa, bb = int(z_optr[ui_w]), int(z_optr[ui_w + 1])
                            mm = np.flatnonzero(z_ofid[aa:bb] == bf)
                            if len(mm):
                                uv_l.append(z_ouv[aa + mm[0]])
                                tag_l.append(int(tg_w))
                                r_l.append(float(rg_w))
                                p_l.append(int(pi_w))
                                sd_l.append(float(lm_sdep[gi_w]))
                        fig_dump[f"{prefix_f}_fid"] = np.int64(bf)
                        fig_dump[f"{prefix_f}_uv"] = np.asarray(uv_l, dtype=np.float64)
                        fig_dump[f"{prefix_f}_tag"] = np.asarray(tag_l, dtype=np.int32)
                        fig_dump[f"{prefix_f}_rgt"] = np.asarray(r_l, dtype=np.float64)
                        fig_dump[f"{prefix_f}_pid"] = np.asarray(p_l, dtype=np.int64)
                        fig_dump[f"{prefix_f}_sdep"] = np.asarray(sd_l, dtype=np.float64)
                    # Tag: 0=other, 1=cid7, 2=cid63
                    tags_it1 = np.where(wx_cids == 7, 1, np.where(wx_cids == 63, 2, 0))
                    _dump_best_frame("fig3_it1", wx_gis, wx_pids, tags_it1, wx_rgts)
                    # Also dump E3 it0 shared (tag=0) vs E3-only 16 new (tag=1)
                    if "e2_it0_wx_pid" in fig_dump and "e3_it0_wx_pid" in fig_dump:
                        e2_set = set(int(x) for x in fig_dump["e2_it0_wx_pid"])
                        e3_p0 = fig_dump["e3_it0_wx_pid"]
                        t_it0 = np.array([0 if int(p) in e2_set else 1 for p in e3_p0], dtype=np.int32)
                        _dump_best_frame("fig3_it0", fig_dump["e3_it0_wx_gi"], e3_p0, t_it0, fig_dump["e3_it0_wx_rgt"])
                    # Also specifically dump best frame for E3-only 16 new PIDs if different
                    if "e2_it0_wx_pid" in fig_dump and "e3_it0_wx_pid" in fig_dump:
                        e2_set = set(int(x) for x in fig_dump["e2_it0_wx_pid"])
                        m_n16 = np.array([int(p) not in e2_set for p in fig_dump["e3_it0_wx_pid"]])
                        if np.any(m_n16):
                            _dump_best_frame("fig3_new16", fig_dump["e3_it0_wx_gi"][m_n16], fig_dump["e3_it0_wx_pid"][m_n16], np.ones(int(np.sum(m_n16)), dtype=np.int32), fig_dump["e3_it0_wx_rgt"][m_n16])
                # Helper to summarize a boolean mask in this (cond, it)
                def _grp_row(label: str, mask: np.ndarray) -> dict[str, Any]:
                    m_i = idxs[mask]
                    gz_tot = float(np.sum(np.abs(g_vecs[:, 2])))
                    gz_m = float(np.sum(np.abs(g_vecs[mask, 2])))
                    return {
                        "group": label, "cond": cond, "stage": stage, "count": int(np.sum(mask)),
                        "depth_med_m": round(float(np.nanmedian(lm_depth[m_i])), 2),
                        "track_med": round(float(np.nanmedian(lm_tr_len[m_i])), 1),
                        "tri_med_deg": round(float(np.nanmedian(lm_tri[m_i])), 2),
                        "reproj_med_px": round(float(np.nanmedian(lm_reproj[m_i])), 4),
                        "sigma_depth_med_cm": round(float(np.nanmedian(lm_sdep[m_i])) * 100.0, 2),
                        "sigma_plane_med_cm": round(float(np.nanmedian(sigma_plane[mask])) * 100.0, 2),
                        "norm_std_med_deg": round(float(np.nanmedian(lm_norm_std[m_i])), 2) if np.any(np.isfinite(lm_norm_std[m_i])) else float("nan"),
                        "gt_res_med_cm": round(float(np.median(r_gt_abs[mask])) * 100.0, 2),
                        "gt_res_signed_med_cm": round(float(np.median(r_gt_signed[mask])) * 100.0, 2),
                        "grad_z_share_pct": round(100.0 * gz_m / max(gz_tot, 1e-12), 2),
                        "match_chg_pct": round(100.0 * float(np.sum(plane_changed[mask]) / max(np.sum(gt_matched[mask]), 1)), 2),
                        "n_jump_obs": int(np.sum(lm_jump[m_i] > 0)),
                    }
                if cond == "E2_PGO_WIN" and it == 0:
                    z3 = np.load(EXP107_CACHE / "diag_seq_04_E3_PGO_SEG.npz")
                    e3_pids = set(int(p) for p in z3["it0_pid"][z3["it0_G_id"] == 1])
                    m_sh = (gid_a == 1) & np.array([int(p) in e3_pids for p in pid_a])
                    if np.any(m_sh):
                        seq04_groups_rows.append(_grp_row("E2∩E3_shared_WallX_it0", m_sh))
                    if np.any((gid_a == 1) & (cid_a == 85)):
                        seq04_groups_rows.append(_grp_row("E2_it0_WallX_cid85_EXP099wall", (gid_a == 1) & (cid_a == 85)))
                if cond == "E3_PGO_SEG" and it == 0:
                    z2 = np.load(EXP107_CACHE / "diag_seq_04_E2_PGO_WIN.npz")
                    e2_pids = set(int(p) for p in z2["it0_pid"][z2["it0_G_id"] == 1])
                    m_new = (gid_a == 1) & np.array([int(p) not in e2_pids for p in pid_a])
                    if np.any(m_new):
                        seq04_groups_rows.append(_grp_row("E3_only_new_WallX_it0", m_new))
                if cond == "E3_PGO_SEG" and it == 1:
                    if np.any((gid_a == 1) & (cid_a == 7)):
                        seq04_groups_rows.append(_grp_row("E3_it1_WallX_cid7_outlier", (gid_a == 1) & (cid_a == 7)))
                    if np.any((gid_a == 1) & (cid_a == 63)):
                        seq04_groups_rows.append(_grp_row("E3_it1_WallX_cid63_main", (gid_a == 1) & (cid_a == 63)))
                if cond == "E2_PGO_WIN" and it == 1:
                    for cid_t, lbl in ((85, "E2_it1_WallX_cid85"), (29, "E2_it1_WallX_cid29")):
                        if np.any((gid_a == 1) & (cid_a == cid_t)):
                            seq04_groups_rows.append(_grp_row(lbl, (gid_a == 1) & (cid_a == cid_t)))

    # Save Seq 04 / Seq 06 representative landmark projections for Fig 1
    if seq in ("04", "06"):
        # Pick the most populated frame inside window 0 or 1 that sees active landmarks
        z_obs_ptr = z_sfm["obs_ptr"]
        z_obs_fid = z_sfm["obs_fid"]
        z_obs_uv = z_sfm["obs_uv"]
        lm_up = z_sfm["lm_up_idx"]
        # Pick frame with most observed rank-3 landmarks in first 120 frames
        f_counts: dict[int, int] = defaultdict(int)
        for gi in range(0, len(lm_pid), 4):
            if lm_rank[gi] != 3 or not np.isfinite(lm_sdep[gi]):
                continue
            ui = int(lm_up[gi])
            for f_o in z_obs_fid[z_obs_ptr[ui]:z_obs_ptr[ui + 1]]:
                fi = int(f_o)
                if 20 <= fi <= 120:
                    f_counts[fi] += 1
        best_fid = max(f_counts, key=f_counts.get)
        # Collect ALL rank-3 landmarks observed in best_fid
        uvs_f, sdeps_f, cov_f, pw_f, pid_f = [], [], [], [], []
        lm_xyz_raw = z_sfm["lm_xyz_raw"]
        lm_scale = z_sfm["lm_scale_eff"]
        cam_fids = z_sfm["cam_fids"]
        cam_R_cw = z_sfm["cam_R_cw"]
        cam_t_raw = z_sfm["cam_t_cw_raw"]
        ci = int(np.searchsorted(cam_fids, best_fid))
        R_cf, t_cf_raw = cam_R_cw[ci], cam_t_raw[ci]
        seen_p = set()
        for gi in range(len(lm_pid)):
            p = int(lm_pid[gi])
            if p in seen_p or lm_rank[gi] != 3 or not np.isfinite(lm_sdep[gi]):
                continue
            ui = int(lm_up[gi])
            a, b = int(z_obs_ptr[ui]), int(z_obs_ptr[ui + 1])
            fs = z_obs_fid[a:b]
            m = np.flatnonzero(fs == best_fid)
            if len(m):
                seen_p.add(p)
                uvs_f.append(z_obs_uv[a + m[0]])
                sdeps_f.append(float(lm_sdep[gi]))
                cov_f.append(lm_cov[gi])
                pw_f.append((R_cf @ lm_xyz_raw[gi] + t_cf_raw) * float(lm_scale[gi]))
                pid_f.append(p)
        fig_dump[f"fig1_s{seq}_fid"] = np.int64(best_fid)
        fig_dump[f"fig1_s{seq}_uv"] = np.asarray(uvs_f, dtype=np.float64)
        fig_dump[f"fig1_s{seq}_sdep"] = np.asarray(sdeps_f, dtype=np.float64)
        fig_dump[f"fig1_s{seq}_cov"] = np.asarray(cov_f, dtype=np.float64)
        fig_dump[f"fig1_s{seq}_pcam"] = np.asarray(pw_f, dtype=np.float64)
        fig_dump[f"fig1_s{seq}_pid"] = np.asarray(pid_f, dtype=np.int64)
        fig_dump[f"fig1_s{seq}_K"] = z_sfm["K"]

    # Concatenate E2 pred arrays for this seq
    seq_pred = {k: np.concatenate([d[k] for d in pred_arrays]) for k in pred_arrays[0].keys()}
    print(
        f"[AgentB Seq {seq}] norm_std_fix={norm_row['norm_std_cov_fix_med_deg']:.2f}deg "
        f"p2np={norm_row['p_to_np_pct']:.1f}% n_e2_res={len(seq_pred['r_gt_abs']):,} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {
        "seq": seq,
        "norm_row": norm_row,
        "corr_rows": corr_rows,
        "seq_pred": seq_pred,
        "seq04_groups_rows": seq04_groups_rows,
        "fig_dump": fig_dump,
    }


def _eval_prediction_metrics(all_pred: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Section 9: Spearman, AUROC, AUPRC, Risk-Coverage, seq-balanced macro + paired bootstrap."""
    metrics = [
        ("existing_sfm_dist_weight", "sfm_dist_risk", "SfM-only"),
        ("cam_depth", "depth", "SfM-only"),
        ("track_len", "neg_track", "SfM-only"),
        ("reproj_err", "reproj", "SfM-only"),
        ("tri_angle", "neg_tri", "SfM-only"),
        ("sigma_depth", "sigma_depth", "SfM-only"),
        ("sigma_max", "sigma_max", "SfM-only"),
        ("sigma_plane", "sigma_plane", "LiDAR-req"),
        ("sigma_combined", "sigma_comb", "LiDAR-req"),
        ("pca_planarity", "neg_planarity", "SfM-only"),
        ("pca_native_ratio", "pca_nat_ratio", "SfM-only"),
        ("pca_normal_std", "pca_norm_std", "SfM-only (strat)"),
    ]
    rgt = all_pred["r_gt_abs"]
    seqs = all_pred["seq"]
    its = all_pred["it"]
    gids = all_pred["gid"]
    pids = all_pred["pid"]

    rows: list[dict[str, Any]] = []
    rc_curves: dict[str, dict[str, list[float]]] = {}

    def _compute_for_mask(scope: str, m_scope: np.ndarray, *, do_boot: bool = False) -> None:
        r_s = rgt[m_scope]
        s_s = seqs[m_scope]
        y10 = r_s > 0.10
        y25 = r_s > 0.25
        y50 = r_s > 0.50
        for name, key, cat in metrics:
            sc = all_pred[key][m_scope].astype(np.float64)
            ok = np.isfinite(sc) & np.isfinite(r_s)
            if int(np.sum(ok)) < 50:
                continue
            r_ok, sc_ok, seq_ok = r_s[ok], sc[ok], s_s[ok]
            y10_ok, y25_ok, y50_ok = y10[ok], y25[ok], y50[ok]
            sp = float(spearmanr(sc_ok, r_ok).statistic)
            auc10 = _fast_auroc(y10_ok, sc_ok)
            auc25 = _fast_auroc(y25_ok, sc_ok)
            auc50 = _fast_auroc(y50_ok, sc_ok)
            ap25 = _fast_auprc(y25_ok, sc_ok)

            # Risk-coverage (drop top 10%, 20%, 30% highest risk)
            order = np.argsort(sc_ok, kind="mergesort")
            n_ok = len(r_ok)
            r_ord = r_ok[order]
            covs = [0.7, 0.8, 0.9, 1.0]
            ret_med = {}
            ret_p90 = {}
            for cv in covs:
                k_keep = max(1, int(round(cv * n_ok)))
                ret_med[cv] = float(np.median(r_ord[:k_keep])) * 100.0
                ret_p90[cv] = float(np.percentile(r_ord[:k_keep], 90)) * 100.0

            row = {
                "scope": scope, "metric": name, "category": cat,
                "n_obs": int(n_ok),
                "prev_10cm_pct": round(100.0 * float(np.mean(y10_ok)), 2),
                "prev_25cm_pct": round(100.0 * float(np.mean(y25_ok)), 2),
                "prev_50cm_pct": round(100.0 * float(np.mean(y50_ok)), 2),
                "spearman": round(sp, 4),
                "auroc_10cm": round(auc10, 4) if math.isfinite(auc10) else float("nan"),
                "auroc_25cm": round(auc25, 4) if math.isfinite(auc25) else float("nan"),
                "auroc_50cm": round(auc50, 4) if math.isfinite(auc50) else float("nan"),
                "auprc_25cm": round(ap25, 4) if math.isfinite(ap25) else float("nan"),
                "ret80_med_cm": round(ret_med[0.8], 3),
                "ret80_p90_cm": round(ret_p90[0.8], 3),
                "ret70_med_cm": round(ret_med[0.7], 3),
                "ret90_med_cm": round(ret_med[0.9], 3),
                "full_med_cm": round(ret_med[1.0], 3),
                "full_p90_cm": round(ret_p90[1.0], 3),
            }
            rows.append(row)

            if scope == "pooled_E2":
                # Store curve at 10% increments for Fig 4
                c_grid = np.linspace(0.3, 1.0, 15)
                rc_curves[name] = {
                    "coverage": [round(float(x), 3) for x in c_grid],
                    "med_cm": [round(float(np.median(r_ord[: max(1, int(round(x * n_ok)))])) * 100.0, 3) for x in c_grid],
                    "p90_cm": [round(float(np.percentile(r_ord[: max(1, int(round(x * n_ok)))], 90)) * 100.0, 3) for x in c_grid],
                }

    # 1. Pooled E2 (all it0/it1/it5)
    _compute_for_mask("pooled_E2", np.ones(len(rgt), dtype=bool))
    # 2. Unique (seq, pid) deduplicated (pick first appearance: Fine_it5 preferred else Coarse_it0)
    ord_uniq = np.argsort(-its)
    seen_sp: set[int] = set()
    keep_u = np.zeros(len(rgt), dtype=bool)
    keys_sp = seqs.astype(np.int64) * 10_000_000_000 + pids.astype(np.int64)
    for idx in ord_uniq:
        kk = int(keys_sp[idx])
        if kk not in seen_sp:
            seen_sp.add(kk)
            keep_u[idx] = True
    _compute_for_mask("unique_pid_E2", keep_u)
    # 3. By stage
    for it_v, nm in ((0, "stage_Coarse_it0"), (1, "stage_Coarse_it1"), (5, "stage_Fine_it5")):
        _compute_for_mask(nm, its == it_v)
    # 4. By group
    for g_v, nm in ((0, "group_Ground"), (1, "group_Wall_X"), (2, "group_Wall_Y")):
        _compute_for_mask(nm, gids == g_v)

    # 5. Sequence-balanced macro average + sequence-level paired bootstrap 95% CI (B=1000)
    rng_b = np.random.default_rng(42)
    macro_rows: list[dict[str, Any]] = []
    for name, key, cat in metrics:
        seq_sp, seq_a10, seq_a25, seq_ap25, seq_r80 = [], [], [], [], []
        for s_i in range(11):
            ms = (seqs == s_i) & np.isfinite(all_pred[key]) & np.isfinite(rgt)
            if int(np.sum(ms)) < 30:
                continue
            rs = rgt[ms]; scs = all_pred[key][ms].astype(np.float64)
            a10 = _fast_auroc(rs > 0.10, scs)
            a25 = _fast_auroc(rs > 0.25, scs)
            ap25 = _fast_auprc(rs > 0.25, scs)
            spv = float(spearmanr(scs, rs).statistic)
            ord_s = np.argsort(scs)
            r80 = float(np.median(rs[ord_s[: max(1, int(round(0.8 * len(rs))))]])) * 100.0
            seq_sp.append(spv)
            if math.isfinite(a10): seq_a10.append(a10)
            if math.isfinite(a25): seq_a25.append(a25)
            if math.isfinite(ap25): seq_ap25.append(ap25)
            seq_r80.append(r80)

        def _boot_ci(vals: list[float]) -> tuple[float, float, float]:
            if not vals:
                return float("nan"), float("nan"), float("nan")
            a = np.asarray(vals, dtype=np.float64)
            m = float(np.mean(a))
            if len(a) < 2:
                return m, m, m
            boots = [float(np.mean(a[rng_b.integers(0, len(a), size=len(a))])) for _ in range(1000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            return m, float(lo), float(hi)

        m_sp, _, _ = _boot_ci(seq_sp)
        m_a10, lo_a10, hi_a10 = _boot_ci(seq_a10)
        m_a25, lo_a25, hi_a25 = _boot_ci(seq_a25)
        m_ap25, lo_ap25, hi_ap25 = _boot_ci(seq_ap25)
        m_r80, _, _ = _boot_ci(seq_r80)
        mr = {
            "scope": "macro_seq_balanced", "metric": name, "category": cat,
            "n_obs": len(seq_a25),
            "prev_10cm_pct": float("nan"), "prev_25cm_pct": float("nan"), "prev_50cm_pct": float("nan"),
            "spearman": round(m_sp, 4),
            "auroc_10cm": round(m_a10, 4),
            "auroc_25cm": round(m_a25, 4),
            "auroc_50cm": float("nan"),
            "auprc_25cm": round(m_ap25, 4),
            "ret80_med_cm": round(m_r80, 3),
            "ret80_p90_cm": float("nan"), "ret70_med_cm": float("nan"),
            "ret90_med_cm": float("nan"), "full_med_cm": float("nan"), "full_p90_cm": float("nan"),
            "auroc_25cm_ci_lo": round(lo_a25, 4),
            "auroc_25cm_ci_hi": round(hi_a25, 4),
            "auprc_25cm_ci_lo": round(lo_ap25, 4),
            "auprc_25cm_ci_hi": round(hi_ap25, 4),
        }
        macro_rows.append(mr)
    rows.extend(macro_rows)
    return rows, {"rc_curves": rc_curves, "macro_rows": macro_rows}


def _eval_opt_contribution(all_pred: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """B4: Table 6 reliability quantiles Q1..Q5 + 4-quadrant split (High/Low rel x High/Low |r_GT|)."""
    sp = all_pred["sigma_plane"].astype(np.float64)
    rg = all_pred["r_gt_abs"].astype(np.float64)
    ht = all_pred["h_tr"].astype(np.float64)
    gn = all_pred["g_norm"].astype(np.float64)
    hm = all_pred["is_harmful"].astype(bool)
    ok = np.isfinite(sp) & np.isfinite(rg) & np.isfinite(ht) & np.isfinite(gn)
    sp, rg, ht, gn, hm = sp[ok], rg[ok], ht[ok], gn[ok], hm[ok]

    tot_H = float(np.sum(ht))
    tot_G = float(np.sum(gn))
    edges = np.percentile(sp, [0, 20, 40, 60, 80, 100])
    q_rows: list[dict[str, Any]] = []
    for qi in range(5):
        lo, hi = edges[qi], edges[qi + 1]
        m = (sp >= lo) & (sp <= hi if qi == 4 else sp < hi)
        if not np.any(m):
            continue
        q_rows.append({
            "quantile": f"Q{qi + 1}_{'MostRel' if qi == 0 else ('LeastRel' if qi == 4 else 'Mid')}",
            "sigma_plane_lo_cm": round(float(lo) * 100.0, 2),
            "sigma_plane_hi_cm": round(float(hi) * 100.0, 2),
            "count": int(np.sum(m)),
            "h_share_pct": round(100.0 * float(np.sum(ht[m])) / max(tot_H, 1e-12), 2),
            "g_share_pct": round(100.0 * float(np.sum(gn[m])) / max(tot_G, 1e-12), 2),
            "harmful_g_share_of_q_pct": round(100.0 * float(np.sum(gn[m & hm])) / max(float(np.sum(gn[m])), 1e-12), 2),
            "harmful_g_share_of_tot_pct": round(100.0 * float(np.sum(gn[m & hm])) / max(tot_G, 1e-12), 2),
            "gt_res_med_cm": round(float(np.median(rg[m])) * 100.0, 2),
            "outlier_gt25cm_pct": round(100.0 * float(np.mean(rg[m] > 0.25)), 2),
        })

    # 4-Quadrant split (High/Low reliability at median sigma_plane x |r_GT| <=/> 25 cm)
    med_sp = float(np.median(sp))
    hi_rel = sp <= med_sp
    hi_res = rg > 0.25
    quads = {}
    for qname, m in [
        ("A_HighRel_LowRes", hi_rel & (~hi_res)),
        ("B_HighRel_HighRes", hi_rel & hi_res),
        ("C_LowRel_LowRes", (~hi_rel) & (~hi_res)),
        ("D_LowRel_HighRes", (~hi_rel) & hi_res),
    ]:
        quads[qname] = {
            "count": int(np.sum(m)),
            "pct": round(100.0 * float(np.mean(m)), 2),
            "h_share_pct": round(100.0 * float(np.sum(ht[m])) / max(tot_H, 1e-12), 2),
            "g_share_pct": round(100.0 * float(np.sum(gn[m])) / max(tot_G, 1e-12), 2),
            "harmful_g_pct": round(100.0 * float(np.sum(gn[m & hm])) / max(float(np.sum(gn[m])), 1e-12), 2),
        }
    return q_rows, {"sigma_plane_median_cm": round(med_sp * 100.0, 3), "quadrants": quads}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = [_process_seq(s) for s in args.seqs]
    results.sort(key=lambda r: r["seq"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "normal_reliability.csv", [r["norm_row"] for r in results])
    write_csv(OUT_DIR / "correspondence_quality.csv", [row for r in results for row in r["corr_rows"]])
    s04_rows = [row for r in results for row in r["seq04_groups_rows"]]
    if s04_rows:
        write_csv(OUT_DIR / "seq04_failure_groups.csv", s04_rows)

    all_pred = {k: np.concatenate([r["seq_pred"][k] for r in results]) for k in results[0]["seq_pred"].keys()}
    pred_rows, pred_meta = _eval_prediction_metrics(all_pred)
    write_csv(OUT_DIR / "reliability_prediction.csv", pred_rows)

    opt_rows, opt_meta = _eval_opt_contribution(all_pred)
    write_csv(OUT_DIR / "optimization_contribution.csv", opt_rows)

    # Save compact figure data (subsampled hexbin arrays + Seq 04/06 cam projections + RC curves)
    fig_npz: dict[str, Any] = {}
    for r in results:
        for k, v in r["fig_dump"].items():
            fig_npz[k] = v
    rng_f = np.random.default_rng(7)
    n_tot = len(all_pred["r_gt_abs"])
    pick_f = rng_f.choice(n_tot, size=min(80000, n_tot), replace=False)
    for k in ("r_gt_abs", "reproj", "neg_tri", "depth", "sigma_depth", "sigma_plane", "gid", "it"):
        fig_npz[f"hex_{k}"] = all_pred[k][pick_f]
    np.savez_compressed(CACHE_DIR / "fig_data.npz", **fig_npz)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_e2_eval_rows": int(n_tot),
        "normal_rows": [r["norm_row"] for r in results],
        "seq04_failure_groups": s04_rows,
        "macro_prediction": pred_meta["macro_rows"],
        "rc_curves": pred_meta["rc_curves"],
        "optimization_contribution": opt_rows,
        "quadrants": opt_meta,
    }
    (CACHE_DIR / "agent_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[AgentB DONE] {len(results)} seqs, {n_tot:,} E2 eval rows in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
