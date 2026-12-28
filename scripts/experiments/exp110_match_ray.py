#!/usr/bin/env python3
"""SPADE-EXP-110 Agent D: Actual observation camera ray matcher (M4_OBS_RAY).

Applies actual observing-camera ray visibility compatibility on top of the common
centroid/normal/perp candidate set (in BOTH Coarse and Fine iterations), using
exact translation cancellation in the LiDAR frame:

    r_l_ik = r_c_ik @ R_cl    where R_cl = X[:3, :3]

For each valid candidate plane j of point i:
  - If sfm_obs_ray_n[i] < obs_ray_min_views (default 2):
      fallback to M3 (obs_ray_ok=True, obs_ray_score=NaN, n_obs_ray_fallback++).
  - Else:
      - If plane_orient_reliable[j] is True (verified sensor-side normal):
          signed check: v_ikj = (r_l_ik · plane_n_phys[j] <= -ray_cos_thresh)
          n_signed_ray_checks += 1
      - Else (unreliable or missing plane_orient_reliable):
          unsigned check: v_ikj = (|r_l_ik · plane_n[j]| >= ray_cos_thresh)
          n_unsigned_ray_checks += 1
      - V_ij = mean_k(v_ikj); candidate passes iff V_ij >= obs_ray_maj_thresh (0.5).

Selection on surviving c_valid_m4 = c_valid & obs_ray_ok uses the exact M3 rule:
    argmin_{k in c_valid_m4} (d_patch, dists, k)
with per-point M1 centroid-distance fallback if ANY surviving candidate for point i
has hull_valid == False (n_hull_fallback++).

Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
Strictly read-only on src/, exp110_common.py, exp110_match_patch.py, and prior results/*.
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

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_EXP_DIR = str(ROOT / "scripts/experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from exp110_common import (
    OBS_RAY_MAJ_THRESH,
    OBS_RAY_MIN_VIEWS,
    RAY_COS_THRESH,
    empty_match_result,
    empty_match_stats,
    pack_match_result,
    prepare_window_candidates,
)

RAY_CHUNK_PTS: int = 512


def compute_obs_ray_filter(
    item: dict[str, Any],
    cand: dict[str, Any],
    c_valid: np.ndarray,
    *,
    obs_ray_min_views: int = OBS_RAY_MIN_VIEWS,
    obs_ray_maj_thresh: float = OBS_RAY_MAJ_THRESH,
    ray_cos_thresh: float = RAY_COS_THRESH,
    chunk_pts: int = RAY_CHUNK_PTS,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Evaluate actual observing-camera ray compatibility for every valid (i, k) pair.

    Returns:
        obs_ray_ok:    (N, K) bool mask (True for fallback or passing candidates)
        obs_ray_score: (N, K) float64 majority score V_ij in [0, 1], NaN if not evaluated
        counts:        dict with n_obs_ray_fallback, n_signed_ray_checks,
                       n_unsigned_ray_checks, n_anchor_vs_obs_disagree
    """
    n_pts, k_eff = c_valid.shape
    obs_ray_ok = c_valid.copy()
    obs_ray_score = np.full((n_pts, k_eff), np.nan, dtype=np.float64)
    counts = {
        "n_obs_ray_fallback": 0,
        "n_signed_ray_checks": 0,
        "n_unsigned_ray_checks": 0,
        "n_anchor_vs_obs_disagree": 0,
    }
    if n_pts == 0 or k_eff == 0:
        return obs_ray_ok, obs_ray_score, counts

    has_valid = np.any(c_valid, axis=1)
    pts_any = np.flatnonzero(has_valid)
    if len(pts_any) == 0:
        return obs_ray_ok, obs_ray_score, counts

    obs_ray_ptr = np.asarray(item["sfm_obs_ray_ptr"], dtype=np.int64)
    obs_ray_c = np.asarray(item["sfm_obs_ray_c"], dtype=np.float64)
    obs_ray_n = np.asarray(item["sfm_obs_ray_n"], dtype=np.int32)

    plane_n = np.asarray(item["plane_n"], dtype=np.float64)
    n_planes = len(plane_n)
    raw_rel = item.get("plane_orient_reliable")
    if raw_rel is None:
        orient_rel = np.zeros(n_planes, dtype=bool)
    else:
        orient_rel = np.asarray(raw_rel, dtype=bool)
    raw_n_phys = item.get("plane_n_phys")
    if raw_n_phys is None:
        plane_n_phys = plane_n
    else:
        plane_n_phys = np.asarray(raw_n_phys, dtype=np.float64)

    # Exact translation cancellation: unit ray direction depends ONLY on R_cl = X[:3, :3].
    R_cl = np.asarray(cand["R_cl"], dtype=np.float64)
    nn_safe = np.asarray(cand["nn_safe"], dtype=np.int64)
    rdot = np.asarray(cand["rdot"], dtype=np.float64)

    n_views_any = obs_ray_n[pts_any]
    min_v = int(obs_ray_min_views)
    maj_th = float(obs_ray_maj_thresh)
    cos_th = float(ray_cos_thresh)

    # Fallback to M3 when fewer than obs_ray_min_views observing cameras are available.
    fb_mask = n_views_any < min_v
    counts["n_obs_ray_fallback"] = int(np.sum(fb_mask))
    chk_pts = pts_any[~fb_mask]
    if len(chk_pts) == 0:
        return obs_ray_ok, obs_ray_score, counts

    c_step = max(int(chunk_pts), 1)
    for start in range(0, len(chk_pts), c_step):
        c_pts = chk_pts[start:start + c_step]
        c_n = obs_ray_n[c_pts].astype(np.int64)
        c_starts = obs_ray_ptr[c_pts]
        tot_r = int(np.sum(c_n))
        if tot_r == 0:
            continue

        # Gather and transform each point's rays ONCE per chunk (not per candidate k).
        local_ptr = np.zeros(len(c_pts) + 1, dtype=np.int64)
        local_ptr[1:] = np.cumsum(c_n)
        grp_starts = np.repeat(c_starts, c_n)
        prev_cum = np.repeat(local_ptr[:-1], c_n)
        flat_obs_idx = grp_starts + (np.arange(tot_r, dtype=np.int64) - prev_cum)
        rays_l_chunk = obs_ray_c[flat_obs_idx] @ R_cl

        cv_chunk = c_valid[c_pts]
        for k in range(k_eff):
            r_k = np.flatnonzero(cv_chunk[:, k])
            if len(r_k) == 0:
                continue

            pts_k = c_pts[r_k]
            j_k = nn_safe[pts_k, k]
            rel_k = orient_rel[j_k]
            n_k = np.where(rel_k[:, None], plane_n_phys[j_k], plane_n[j_k])
            cnt_k = c_n[r_k]

            # Gather rays for rows r_k from rays_l_chunk without full N*K*R allocation.
            tot_k = int(np.sum(cnt_k))
            k_starts = local_ptr[r_k]
            k_grp = np.repeat(k_starts, cnt_k)
            k_cum = np.cumsum(cnt_k)
            k_prev = np.repeat(k_cum - cnt_k, cnt_k)
            k_ray_idx = k_grp + (np.arange(tot_k, dtype=np.int64) - k_prev)
            rays_l_k = rays_l_chunk[k_ray_idx]

            n_rep = np.repeat(n_k, cnt_k, axis=0)
            rel_rep = np.repeat(rel_k, cnt_k)
            dots = np.einsum("ij,ij->i", rays_l_k, n_rep)
            v_pass = np.where(rel_rep, dots <= -cos_th, np.abs(dots) >= cos_th)

            red_starts = np.empty(len(r_k), dtype=np.int64)
            red_starts[0] = 0
            red_starts[1:] = k_cum[:-1]
            v_sum = np.add.reduceat(v_pass.astype(np.int64), red_starts)
            V_k = v_sum.astype(np.float64) / cnt_k.astype(np.float64)

            obs_pass = V_k >= maj_th
            obs_ray_score[pts_k, k] = V_k
            obs_ray_ok[pts_k, k] = obs_pass

            n_sig = int(np.sum(rel_k))
            counts["n_signed_ray_checks"] += n_sig
            counts["n_unsigned_ray_checks"] += int(len(r_k) - n_sig)

            anchor_pass = rdot[pts_k, k] <= -cos_th
            counts["n_anchor_vs_obs_disagree"] += int(np.sum(anchor_pass != obs_pass))

    return obs_ray_ok, obs_ray_score, counts


def _select_m3_on_valid_mask(
    item: dict[str, Any],
    cand: dict[str, Any],
    c_valid_m4: np.ndarray,
    sel_pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Select best candidate per point in sel_pts using exact M3 rule with M1 hull fallback.

    Calls `exp110_match_patch.compute_patch_distances_for_pairs` lazily.
    """
    from exp110_match_patch import compute_patch_distances_for_pairs

    k_eff = int(c_valid_m4.shape[1])
    cv_sub = c_valid_m4[sel_pts]
    n_sel = len(sel_pts)

    pair_row, pair_k = np.nonzero(cv_sub)
    pair_i = sel_pts[pair_row]
    pair_j = np.asarray(cand["nn"][pair_i, pair_k], dtype=np.int64)
    pl_pairs = np.asarray(cand["pl"][pair_i], dtype=np.float64)
    perp_pairs = np.asarray(cand["perp_all"][pair_i, pair_k], dtype=np.float64)

    h_dist_flat, p_dist_flat = compute_patch_distances_for_pairs(
        item, pl_pairs, pair_j, perp=perp_pairs
    )

    d_patch = np.full((n_sel, k_eff), np.inf, dtype=np.float64)
    d_hull = np.full((n_sel, k_eff), np.nan, dtype=np.float64)
    hull_valid = np.ones((n_sel, k_eff), dtype=bool)
    # Mark invalid candidates as hull_valid=True so fallback checks surviving candidates only.
    h_dist_arr = np.asarray(h_dist_flat, dtype=np.float64)
    p_dist_arr = np.asarray(p_dist_flat, dtype=np.float64)
    d_patch[pair_row, pair_k] = p_dist_arr
    d_hull[pair_row, pair_k] = h_dist_arr
    if "plane_hull_valid" in item and item["plane_hull_valid"] is not None:
        hv_plane = np.asarray(item["plane_hull_valid"], dtype=bool)
        hull_valid[pair_row, pair_k] = hv_plane[pair_j] & np.isfinite(h_dist_arr)
    else:
        hull_valid[pair_row, pair_k] = np.isfinite(h_dist_arr)

    need_m1_fb = np.any(cv_sub & ~hull_valid, axis=1)
    n_hull_fallback = int(np.sum(need_m1_fb))

    dists_sub = np.asarray(cand["dists"][sel_pts], dtype=np.float64)
    dists_masked = np.where(cv_sub, dists_sub, np.inf)
    d_patch_masked = np.where(cv_sub, d_patch, np.inf)
    k_idx = np.broadcast_to(np.arange(k_eff, dtype=np.int64)[None, :], cv_sub.shape)

    # Exact M3 tie-break: argmin (d_patch, dists, k)
    order_m3 = np.lexsort((k_idx, dists_masked, d_patch_masked), axis=1)
    sel_rank = order_m3[:, 0].astype(np.int32)

    # Exact M1 fallback for points where ANY surviving candidate has hull_valid == False
    if n_hull_fallback > 0:
        fb_rows = np.flatnonzero(need_m1_fb)
        sel_rank[fb_rows] = np.argmin(dists_masked[fb_rows], axis=1).astype(np.int32)

    row_idx = np.arange(n_sel, dtype=np.int64)
    patch_dist_sel = d_patch[row_idx, sel_rank].astype(np.float64)
    patch_dist_sel[~np.isfinite(patch_dist_sel)] = np.nan
    hull_dist_sel = d_hull[row_idx, sel_rank].astype(np.float64)
    return sel_rank, patch_dist_sel, hull_dist_sel, n_hull_fallback


def match_window_m4_obs_ray(
    item: dict[str, Any],
    X: np.ndarray,
    *,
    it: int,
    rad: float,
    mp_g: float,
    mp_w: float,
    is_fine: bool,
    use_m3: bool,
    cand: dict[str, Any] | None = None,
    obs_ray_min_views: int = OBS_RAY_MIN_VIEWS,
    obs_ray_maj_thresh: float = OBS_RAY_MAJ_THRESH,
    ray_cos_thresh: float = RAY_COS_THRESH,
) -> dict[str, Any]:
    """M4_OBS_RAY: filter common c_valid by actual observing-camera rays, then select via M3."""
    _ = it
    if cand is None:
        cand = prepare_window_candidates(
            item,
            X,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
            ray_cos_thresh=ray_cos_thresh,
        )

    n_pts = int(cand["n_pts"])
    st = empty_match_stats(n_pts)

    if cand.get("empty", False) or n_pts == 0 or int(cand.get("k_eff", 0)) == 0:
        st["rejection_counts"]["no_cand_in_radius"] = n_pts
        return empty_match_result(n_pts, st)

    valid_cand = np.asarray(cand["valid_cand"], dtype=bool)
    ang_ok = np.asarray(cand["ang_ok"], dtype=bool) & valid_cand
    perp_ok = np.asarray(cand["perp_ok"], dtype=bool) & valid_cand
    c_valid = ang_ok & perp_ok

    has_rad = np.any(valid_cand, axis=1)
    has_ang = np.any(ang_ok, axis=1)
    has_valid = np.any(c_valid, axis=1)

    n_in_rad = int(np.sum(has_rad))
    n_ang_ok = int(np.sum(has_ang))
    n_valid_any = int(np.sum(has_valid))

    st["n_in_rad"] = n_in_rad
    st["n_ang_ok"] = n_ang_ok
    st["n_valid_any"] = n_valid_any
    st["rejection_counts"]["no_cand_in_radius"] = int(n_pts - n_in_rad)
    st["rejection_counts"]["normal_or_ray_fail"] = int(n_in_rad - n_ang_ok)
    st["rejection_counts"]["perp_gate_fail"] = int(n_ang_ok - n_valid_any)

    if n_valid_any == 0:
        st["n_pre_m3"] = 0
        st["rejection_counts"]["obs_ray_fail"] = 0
        return empty_match_result(n_pts, st)

    obs_ray_ok, obs_ray_score, ray_counts = compute_obs_ray_filter(
        item,
        cand,
        c_valid,
        obs_ray_min_views=obs_ray_min_views,
        obs_ray_maj_thresh=obs_ray_maj_thresh,
        ray_cos_thresh=ray_cos_thresh,
    )
    st["n_obs_ray_fallback"] = ray_counts["n_obs_ray_fallback"]
    st["n_signed_ray_checks"] = ray_counts["n_signed_ray_checks"]
    st["n_unsigned_ray_checks"] = ray_counts["n_unsigned_ray_checks"]
    st["n_anchor_vs_obs_disagree"] = ray_counts["n_anchor_vs_obs_disagree"]

    c_valid_m4 = c_valid & obs_ray_ok
    has_valid_m4 = np.any(c_valid_m4, axis=1)
    n_obs_ray_fail = int(np.sum(has_valid & ~has_valid_m4))
    n_pre_m3 = int(np.sum(has_valid_m4))

    st["rejection_counts"]["obs_ray_fail"] = n_obs_ray_fail
    st["n_pre_m3"] = n_pre_m3

    sel_pts = np.flatnonzero(has_valid_m4).astype(np.int64)
    if len(sel_pts) == 0:
        return empty_match_result(n_pts, st)

    sel_rank, patch_dist_sel, hull_dist_sel, n_hull_fb = _select_m3_on_valid_mask(
        item, cand, c_valid_m4, sel_pts
    )
    st["n_hull_fallback"] = int(n_hull_fb)

    obs_ray_score_sel = obs_ray_score[sel_pts, sel_rank].astype(np.float64)
    n_valid_cands_sel = np.sum(c_valid_m4[sel_pts], axis=1).astype(np.int32)
    keep_mask = np.ones(len(sel_pts), dtype=bool)

    return pack_match_result(
        item,
        cand,
        sel_pts,
        sel_rank,
        keep_mask=keep_mask,
        use_m3=use_m3,
        patch_dist_sel=patch_dist_sel,
        hull_dist_sel=hull_dist_sel,
        obs_ray_score_sel=obs_ray_score_sel,
        n_valid_cands_sel=n_valid_cands_sel,
        stats=st,
    )
