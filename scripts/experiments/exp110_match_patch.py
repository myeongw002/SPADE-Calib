#!/usr/bin/env python3
"""SPADE-EXP-110 M3 finite plane patch matcher.

Computes exact 2D point-to-CCW-convex-hull Euclidean distance in each plane's
tangent basis and selects the candidate minimizing
    d_patch = sqrt(perp^2 + d_hull^2)
with exact lexicographic tie-breaking (d_patch, centroid_dist, rank).
Falls back to M1 (centroid-nearest) for any point that has a degenerate
(invalid) hull among its valid candidates.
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import (
    empty_match_result,
    empty_match_stats,
    pack_match_result,
    prepare_window_candidates,
)

_INSIDE_TOL = -1e-12


def point_to_convex_hull_dist_batch(
    uv: np.ndarray,
    hull_uv: np.ndarray,
    hull_nverts: np.ndarray,
    hull_valid: np.ndarray,
    *,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Exact vectorized 2D Euclidean distance from point uv[i] to CCW convex hull i.

    Parameters
    ----------
    uv : (N, 2) float64
    hull_uv : (N, V, 2) float64
        CCW-ordered polygon vertices padded at indices >= hull_nverts[i].
    hull_nverts : (N,) int
    hull_valid : (N,) bool
    chunk_size : int
        Maximum rows processed per vectorized batch to bound peak memory.

    Returns
    -------
    d_hull : (N,) float64
        0.0 for points inside or on the boundary; >0 outside; NaN if invalid hull.
    """
    uv = np.asarray(uv, dtype=np.float64)
    hull_uv = np.asarray(hull_uv, dtype=np.float64)
    hull_nverts = np.asarray(hull_nverts, dtype=np.int32)
    hull_valid = np.asarray(hull_valid, dtype=bool)

    n = uv.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or hull_uv.ndim != 3 or hull_uv.shape[1] < 3:
        return out

    v_cap = hull_uv.shape[1]
    step = max(1, int(chunk_size))
    for s in range(0, n, step):
        e = min(s + step, n)
        hv_s = hull_valid[s:e]
        nv_s = hull_nverts[s:e]
        ok = hv_s & (nv_s >= 3) & (nv_s <= v_cap)
        if not np.any(ok):
            continue

        ok_idx = np.flatnonzero(ok)
        uv_c = uv[s:e][ok_idx]          # (K, 2)
        h_c = hull_uv[s:e][ok_idx]      # (K, V, 2)
        nv_c = nv_s[ok_idx]             # (K,)
        k = uv_c.shape[0]
        v_max = int(nv_c.max())

        v0 = h_c[:, :v_max, :]          # (K, v_max, 2)
        edge_ids = np.arange(v_max, dtype=np.int32)[None, :]   # (1, v_max)
        edge_valid = edge_ids < nv_c[:, None]                  # (K, v_max)
        next_ids = np.where(edge_valid, (edge_ids + 1) % nv_c[:, None], 0)
        row_ids = np.arange(k, dtype=np.int64)[:, None]
        v1 = h_c[row_ids, next_ids, :]  # (K, v_max, 2)

        e_vec = v1 - v0                 # (K, v_max, 2)
        p_vec = uv_c[:, None, :] - v0   # (K, v_max, 2)

        # Exact CCW half-plane test: all edges satisfy (v_{m+1}-v_m) x (u-v_m) >= -1e-12.
        cross = e_vec[..., 0] * p_vec[..., 1] - e_vec[..., 1] * p_vec[..., 0]
        inside = np.all((~edge_valid) | (cross >= _INSIDE_TOL), axis=1)

        # Exact point-to-segment distance across all valid edges (handles edges and vertices).
        len2 = e_vec[..., 0] * e_vec[..., 0] + e_vec[..., 1] * e_vec[..., 1]
        dot = e_vec[..., 0] * p_vec[..., 0] + e_vec[..., 1] * p_vec[..., 1]
        safe_len2 = np.where(len2 > 0.0, len2, 1.0)
        t = np.where(len2 > 0.0, np.clip(dot / safe_len2, 0.0, 1.0), 0.0)
        du = p_vec[..., 0] - t * e_vec[..., 0]
        dv = p_vec[..., 1] - t * e_vec[..., 1]
        d2 = np.where(edge_valid, du * du + dv * dv, np.inf)
        d_min = np.sqrt(np.min(d2, axis=1))

        out[s + ok_idx] = np.where(inside, 0.0, d_min)

    return out


def compute_patch_distances_for_pairs(
    item: dict[str, Any],
    pl: np.ndarray,
    pln_idx: np.ndarray,
    perp: np.ndarray | None = None,
    *,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (d_hull, d_patch) for aligned (point, plane_index) pairs.

    Reusable by fixed-state diagnostics and matchers.
    """
    pl = np.asarray(pl, dtype=np.float64)
    pln_idx = np.asarray(pln_idx, dtype=np.int64)
    m = len(pln_idx)
    if m == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    plane_c = np.asarray(item["plane_c"], dtype=np.float64)
    plane_n = np.asarray(item["plane_n"], dtype=np.float64)
    plane_U = np.asarray(item["plane_U"], dtype=np.float64)
    hull_uv = np.asarray(item["plane_hull_uv"], dtype=np.float64)
    hull_nv = np.asarray(item["plane_hull_nverts"], dtype=np.int32)
    hull_valid = np.asarray(item["plane_hull_valid"], dtype=bool)

    diff = pl - plane_c[pln_idx]
    U_sel = plane_U[pln_idx]
    u = np.einsum("mi,mi->m", diff, U_sel[:, :, 0])
    v = np.einsum("mi,mi->m", diff, U_sel[:, :, 1])
    uv = np.column_stack((u, v))

    if perp is None:
        perp_arr = np.abs(np.einsum("mi,mi->m", diff, plane_n[pln_idx]))
    else:
        perp_arr = np.asarray(perp, dtype=np.float64)

    # Sort by vertex count so chunks don't waste work padding small hulls to the global max.
    d_hull = np.full(m, np.nan, dtype=np.float64)
    nv_pairs = hull_nv[pln_idx]
    hv_pairs = hull_valid[pln_idx]
    valid_pair = hv_pairs & (nv_pairs >= 3)
    if np.any(valid_pair):
        vp_idx = np.flatnonzero(valid_pair)
        order = vp_idx[np.argsort(nv_pairs[vp_idx], kind="stable")]
        step = max(1, int(chunk_size))
        for s in range(0, len(order), step):
            idx_c = order[s : s + step]
            p_c = pln_idx[idx_c]
            v_max = int(nv_pairs[idx_c[-1]])
            d_hull[idx_c] = point_to_convex_hull_dist_batch(
                uv[idx_c],
                hull_uv[p_c, :v_max, :],
                hull_nv[p_c],
                hull_valid[p_c],
                chunk_size=step,
            )

    d_patch = np.where(np.isfinite(d_hull), np.hypot(perp_arr, d_hull), np.nan)
    return d_hull, d_patch


def match_window_m3_finite_patch(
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
) -> dict[str, Any]:
    """M3 finite plane patch matcher (minimize exact d_patch over c_valid)."""
    del it  # unused; gate schedule already supplied via (rad, mp_g, mp_w, is_fine)
    if cand is None:
        cand = prepare_window_candidates(
            item, X, rad=rad, mp_g=mp_g, mp_w=mp_w, is_fine=is_fine
        )

    n_pts = int(cand["n_pts"])
    stats = empty_match_stats(n_pts)
    if cand["empty"]:
        stats["rejection_counts"]["no_cand_in_radius"] = n_pts
        return empty_match_result(n_pts, stats)

    valid_cand = cand["valid_cand"]
    ang_ok = cand["ang_ok"]
    c_valid = cand["c_valid"]
    dists = cand["dists"]
    nn_safe = cand["nn_safe"]

    in_rad = np.any(valid_cand, axis=1)
    ang_any = np.any(ang_ok, axis=1)
    valid_any = np.any(c_valid, axis=1)

    stats["n_in_rad"] = int(np.sum(in_rad))
    stats["n_ang_ok"] = int(np.sum(ang_any))
    stats["n_valid_any"] = int(np.sum(valid_any))
    stats["rejection_counts"]["no_cand_in_radius"] = int(np.sum(~in_rad))
    stats["rejection_counts"]["normal_or_ray_fail"] = int(np.sum(in_rad & ~ang_any))
    stats["rejection_counts"]["perp_gate_fail"] = int(np.sum(ang_any & ~valid_any))

    if not np.any(valid_any):
        return empty_match_result(n_pts, stats)

    sel_pts = np.flatnonzero(valid_any)
    stats["n_pre_m3"] = int(len(sel_pts))

    k_eff = int(cand["k_eff"])
    rows, cols = np.nonzero(c_valid)
    pln_pairs = nn_safe[rows, cols]
    perp_pairs = cand["perp_all"][rows, cols]
    d_hull_pairs, d_patch_pairs = compute_patch_distances_for_pairs(
        item, cand["pl"][rows], pln_pairs, perp=perp_pairs
    )

    hull_all = np.full((n_pts, k_eff), np.nan, dtype=np.float64)
    patch_all = np.full((n_pts, k_eff), np.inf, dtype=np.float64)
    hull_all[rows, cols] = d_hull_pairs
    patch_all[rows, cols] = d_patch_pairs

    plane_hull_valid = np.asarray(item["plane_hull_valid"], dtype=bool)
    has_bad_hull = np.any(c_valid & ~plane_hull_valid[nn_safe], axis=1)
    fb_mask_sel = has_bad_hull[sel_pts]
    n_fb = int(np.sum(fb_mask_sel))
    stats["n_hull_fallback"] = n_fb

    sel_rank = np.empty(len(sel_pts), dtype=np.int32)

    # Normal M3 points: exact lexicographic argmin over (d_patch, centroid_dist, k).
    m3_local = np.flatnonzero(~fb_mask_sel)
    if len(m3_local) > 0:
        sp = sel_pts[m3_local]
        cv = c_valid[sp]
        dp = np.where(cv, patch_all[sp], np.inf)
        min_dp = np.min(dp, axis=1, keepdims=True)
        tie_dp = cv & (dp == min_dp)
        cd = np.where(tie_dp, dists[sp], np.inf)
        sel_rank[m3_local] = np.argmin(cd, axis=1).astype(np.int32)

    # Degenerate-hull fallback points: M1 centroid-nearest (centroid_dist, k).
    fb_local = np.flatnonzero(fb_mask_sel)
    if len(fb_local) > 0:
        sp = sel_pts[fb_local]
        cd = np.where(c_valid[sp], dists[sp], np.inf)
        sel_rank[fb_local] = np.argmin(cd, axis=1).astype(np.int32)

    patch_sel = patch_all[sel_pts, sel_rank]
    hull_sel = hull_all[sel_pts, sel_rank]
    patch_sel = np.where(np.isfinite(patch_sel), patch_sel, np.nan)

    return pack_match_result(
        item,
        cand,
        sel_pts,
        sel_rank,
        keep_mask=np.ones(len(sel_pts), dtype=bool),
        use_m3=use_m3,
        patch_dist_sel=patch_sel,
        hull_dist_sel=hull_sel,
        stats=stats,
    )
