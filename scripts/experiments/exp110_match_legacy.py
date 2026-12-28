#!/usr/bin/env python3
"""SPADE-EXP-110 M0_LEGACY point-to-plane window matcher.

Bit-exact reproduction of eval_c3_degguard_all11.py / exp107_common.py
matching logic on top of the shared exp110_common.prepare_window_candidates
and pack_match_result contract.

Single-thread BLAS/OMP env vars are set prior to importing NumPy/SciPy.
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

from typing import Any

import numpy as np

from exp110_common import (
    empty_match_result,
    empty_match_stats,
    pack_match_result,
    prepare_window_candidates,
)


def match_window_m0_legacy(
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
    """Match one window using the legacy first-ang_ok-then-perp_gate rule.

    Reproduces eval_c3_degguard_all11.py / exp107_common.py bit-for-bit:
      1. Query top-k=8 plane centroids within `rad`.
      2. Compute `ang_ok` (coarse: normal; fine: legacy normal-or-ray hybrid).
      3. Pick `first_k = argmax(ang_ok, axis=1)` for points with any `ang_ok`.
      4. Apply perpendicular gate ONLY to `first_k` (no fallback to later cands).
      5. Apply optional M3 ground clutter filter via `pack_match_result`.

    `patch_dist`, `hull_dist`, and `obs_ray_score` are left as NaN because M0
    does not compute finite-patch or multi-view observation-ray features.
    """
    _ = it  # retained in uniform matcher signature; schedule params are explicit
    if cand is None:
        cand = prepare_window_candidates(
            item,
            X,
            rad=rad,
            mp_g=mp_g,
            mp_w=mp_w,
            is_fine=is_fine,
            legacy_c3_fine_match=True,
        )

    n_pts = int(cand["n_pts"])
    stats = empty_match_stats(n_pts)
    if cand["empty"] or n_pts == 0:
        stats["rejection_counts"]["no_cand_in_radius"] = n_pts
        stats["rejection_counts"]["obs_ray_fail"] = 0
        return empty_match_result(n_pts, stats)

    valid_cand = cand["valid_cand"]
    ang_ok = cand["ang_ok"]
    c_valid = cand["c_valid"]
    perp_ok = cand["perp_ok"]

    in_rad = np.any(valid_cand, axis=1)
    any_ok = np.any(ang_ok, axis=1)
    valid_any = np.any(c_valid, axis=1)

    n_in_rad = int(np.sum(in_rad))
    n_ang_ok = int(np.sum(any_ok))
    n_valid_any = int(np.sum(valid_any))

    stats["n_in_rad"] = n_in_rad
    stats["n_ang_ok"] = n_ang_ok
    stats["n_valid_any"] = n_valid_any
    stats["rejection_counts"]["no_cand_in_radius"] = int(n_pts - n_in_rad)
    stats["rejection_counts"]["normal_or_ray_fail"] = int(n_in_rad - n_ang_ok)
    stats["rejection_counts"]["obs_ray_fail"] = 0

    if n_ang_ok == 0:
        stats["n_pre_m3"] = 0
        stats["rejection_counts"]["perp_gate_fail"] = 0
        stats["n_final"] = 0
        return empty_match_result(n_pts, stats)

    sel_pts = np.flatnonzero(any_ok).astype(np.int64)
    first_k = np.argmax(ang_ok[any_ok], axis=1).astype(np.int32)
    keep_mask = np.asarray(perp_ok[sel_pts, first_k], dtype=bool)

    n_pre_m3 = int(np.sum(keep_mask))
    stats["n_pre_m3"] = n_pre_m3
    stats["rejection_counts"]["perp_gate_fail"] = int(len(sel_pts) - n_pre_m3)

    return pack_match_result(
        item,
        cand,
        sel_pts,
        first_k,
        keep_mask=keep_mask,
        use_m3=use_m3,
        patch_dist_sel=None,
        hull_dist_sel=None,
        obs_ray_score_sel=None,
        n_valid_cands_sel=None,
        stats=stats,
    )
