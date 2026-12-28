#!/usr/bin/env python3
"""SPADE-EXP-110 Agent B: Gate-first (M1) and minimum-perpendicular (M2) matchers.

Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
Strictly read-only on src/, exp110_common.py, and prior results/*.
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
    empty_match_result,
    empty_match_stats,
    pack_match_result,
    prepare_window_candidates,
)


def _evaluate_valid_set_and_stats(
    cand: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute c_valid = ang_ok & perp_ok and exact pre-M3 funnel/rejection stats."""
    n_pts = int(cand["n_pts"])
    st = empty_match_stats(n_pts)

    if cand.get("empty", False) or n_pts == 0 or int(cand.get("k_eff", 0)) == 0:
        st["rejection_counts"]["no_cand_in_radius"] = n_pts
        empty_mask = np.empty((n_pts, 0), dtype=bool)
        empty_pts = np.empty(0, dtype=np.int64)
        return st, empty_mask, empty_pts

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
    st["n_pre_m3"] = n_valid_any
    st["rejection_counts"]["no_cand_in_radius"] = int(n_pts - n_in_rad)
    st["rejection_counts"]["normal_or_ray_fail"] = int(n_in_rad - n_ang_ok)
    st["rejection_counts"]["perp_gate_fail"] = int(n_ang_ok - n_valid_any)
    st["rejection_counts"]["obs_ray_fail"] = 0

    sel_pts = np.flatnonzero(has_valid).astype(np.int64)
    return st, c_valid, sel_pts


def match_window_m1_gate_first(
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
    """M1_GATE_FIRST: gate all candidates first, then pick argmin (centroid_dist, k)."""
    _ = it
    if cand is None:
        cand = prepare_window_candidates(
            item,
            X,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
        )

    st, c_valid, sel_pts = _evaluate_valid_set_and_stats(cand)
    if len(sel_pts) == 0:
        return empty_match_result(int(cand["n_pts"]), st)

    dists_sub = np.asarray(cand["dists"][sel_pts], dtype=np.float64)
    cv_sub = c_valid[sel_pts]
    # Mask invalid candidates to +inf; np.argmin returns the lowest index k on exact ties.
    dists_masked = np.where(cv_sub, dists_sub, np.inf)
    sel_rank = np.argmin(dists_masked, axis=1).astype(np.int32)

    keep_mask = np.ones(len(sel_pts), dtype=bool)
    return pack_match_result(
        item,
        cand,
        sel_pts,
        sel_rank,
        keep_mask=keep_mask,
        use_m3=use_m3,
        stats=st,
    )


def match_window_m2_min_perp(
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
    """M2_MIN_PERP: exact same valid set as M1, pick argmin (perp_dist, centroid_dist, k)."""
    _ = it
    if cand is None:
        cand = prepare_window_candidates(
            item,
            X,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
        )

    st, c_valid, sel_pts = _evaluate_valid_set_and_stats(cand)
    if len(sel_pts) == 0:
        return empty_match_result(int(cand["n_pts"]), st)

    cv_sub = c_valid[sel_pts]
    perp_sub = np.asarray(cand["perp_all"][sel_pts], dtype=np.float64)
    dists_sub = np.asarray(cand["dists"][sel_pts], dtype=np.float64)

    perp_masked = np.where(cv_sub, perp_sub, np.inf)
    dists_masked = np.where(cv_sub, dists_sub, np.inf)
    k_idx = np.broadcast_to(
        np.arange(cv_sub.shape[1], dtype=np.int64)[None, :],
        cv_sub.shape,
    )
    # np.lexsort sorts by the last key first: (perp_dist, centroid_dist, k).
    order = np.lexsort((k_idx, dists_masked, perp_masked), axis=1)
    sel_rank = order[:, 0].astype(np.int32)

    keep_mask = np.ones(len(sel_pts), dtype=bool)
    return pack_match_result(
        item,
        cand,
        sel_pts,
        sel_rank,
        keep_mask=keep_mask,
        use_m3=use_m3,
        stats=st,
    )
