#!/usr/bin/env python3
"""Shared M3 One-Sided Ground Clutter Filter (100% GT-free).

Used identically across C3, Joint P2Plane, and PBA so there is zero key mismatch
or silent skip. Checks for each ground match (plane_grp == 0):
  1. Anchor raw LiDAR 2D ground support: k=5 nearest raw ground points within 0.50 m XY.
  2. Local flatness: z_span = max(z_nbrs) - min(z_nbrs) <= 0.08 m.
  3. Above-ground free-space: no raw obstacle point in [z_med + 0.15, z_med + 1.50] within 0.60 m XY.
  4. Height consistency: |plane_centroid_z - z_med| <= 0.10 m.
"""
from __future__ import annotations

import numpy as np


def filter_ground_correspondences(
    points_lidar: np.ndarray,
    plane_centers: np.ndarray,
    plane_groups: np.ndarray,
    keep_mask: np.ndarray,
    *,
    raw_g_tree2d,
    raw_g_xyz: np.ndarray | None,
    raw_obs_tree2d,
    raw_obs_xyz: np.ndarray | None,
    support_radius_m: float = 0.50,
    support_k: int = 5,
    max_z_span_m: float = 0.08,
    obs_radius_m: float = 0.60,
    obs_z_min_m: float = 0.15,
    obs_z_max_m: float = 1.50,
    max_height_diff_m: float = 0.10,
) -> tuple[np.ndarray, dict]:
    """Apply M3 ground clutter filter in-place on a copy of keep_mask.

    Returns (filtered_keep_mask, stats_dict).
    """
    out_keep = keep_mask.copy()
    g_sel = np.flatnonzero(out_keep & (plane_groups == 0))
    n_before = int(len(g_sel))
    if n_before == 0:
        return out_keep, {"n_gnd_before": 0, "n_gnd_after": 0, "n_gnd_removed": 0}

    if raw_g_tree2d is None or raw_g_xyz is None or len(raw_g_xyz) < support_k:
        out_keep[g_sel] = False
        return out_keep, {"n_gnd_before": n_before, "n_gnd_after": 0, "n_gnd_removed": n_before}

    pts_g_xy = points_lidar[g_sel, :2]
    d2, idx2 = raw_g_tree2d.query(pts_g_xy, k=support_k, distance_upper_bound=support_radius_m)
    if support_k == 1:
        d2 = d2[:, None]
        idx2 = idx2[:, None]
    has_sup = np.all(np.isfinite(d2), axis=1) & np.all(idx2 < len(raw_g_xyz), axis=1)

    sub_ok = np.zeros(n_before, dtype=bool)
    if np.any(has_sup):
        raw_g_z = raw_g_xyz[:, 2]
        z_nbrs = raw_g_z[idx2[has_sup]]
        z_med = np.median(z_nbrs, axis=1)
        z_span = np.max(z_nbrs, axis=1) - np.min(z_nbrs, axis=1)
        flat_ok = z_span <= max_z_span_m

        obs_free = np.ones(len(z_med), dtype=bool)
        if raw_obs_tree2d is not None and raw_obs_xyz is not None and len(raw_obs_xyz) > 0:
            obs_z = raw_obs_xyz[:, 2]
            nbr_lists = raw_obs_tree2d.query_ball_point(pts_g_xy[has_sup], r=obs_radius_m)
            for ii, nlist in enumerate(nbr_lists):
                if nlist:
                    oz = obs_z[nlist]
                    if np.any((oz >= z_med[ii] + obs_z_min_m) & (oz <= z_med[ii] + obs_z_max_m)):
                        obs_free[ii] = False

        c_z = plane_centers[g_sel[has_sup], 2]
        height_consistent = np.abs(c_z - z_med) <= max_height_diff_m
        sub_ok[has_sup] = flat_ok & obs_free & height_consistent

    out_keep[g_sel] = sub_ok
    n_after = int(np.sum(sub_ok))
    return out_keep, {
        "n_gnd_before": n_before,
        "n_gnd_after": n_after,
        "n_gnd_removed": n_before - n_after,
    }
