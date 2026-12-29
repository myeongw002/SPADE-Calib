#!/usr/bin/env python3
"""SPADE-EXP-113 Agent B: Ray-plane geometry, finite hull support, occlusion & sensitivities.

Coordinate conventions (strictly matched to SPADE-Calib & EXP-110/113):
- Extrinsics X = T_camera_lidar:  p_C = R_X @ p_L + t_X
  Inverse:                        p_L = R_X.T @ (p_C - t_X) = R_X.T @ p_C + o_L
  Camera center in LiDAR frame:   o_L = -R_X.T @ t_X
  Unit ray in LiDAR frame:        d_L = R_X.T @ d_C,  d_C = normalize(K^-1 [u, v, 1]^T)
- Left-perturbation of X:
  R' = exp([xi_r]_x) @ R_X,   t' = t_X + xi_t
- Plane in frame f LiDAR coordinates:
  n_f . p_L + b_f = 0,  ||n_f|| = 1,  b_f = -n_f . c_f
- NOTE on cached plane frames in EXP-106 / EXP-110 / exp113_common.py:
  Raw arrays in planes_seq_{seq}.npz (*_c, *_n, *_d) and patch_hull_seq_{seq}_*.npz
  (*_U_w, *_n_phys_w) are stored in WORLD coordinates. Use planes_frame="world" when
  passing raw world-frame window dicts, or planes_frame="anchor" when plane_c/plane_n
  have already been transformed into the window anchor frame a.
- GT-free guarantee: No ground-truth pose or calibration is ever accepted or used in
  plane transformation, intersection, support, occlusion, classification, or selection.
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
    os.environ.setdefault(_var, "1")

from collections import OrderedDict
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp113_common import (
    AMBIGUITY_DEPTH_GAP_M,
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    MIN_GRAZING_COS,
    OCCLUSION_TOL_M,
    PATCH_MARGIN_M,
)

# Exact CCW half-plane tolerance from exp110_match_patch.py
_INSIDE_TOL: float = -1e-12
_PARALLEL_EPS: float = 1e-9
_NORM_EPS: float = 1e-12

# Status codes (deterministic integer encoding for fast batch arrays)
STATUS_CODES: tuple[str, ...] = ("P0", "P1", "P2", "P3", "P4")
STATUS_TO_CODE: dict[str, int] = {s: i for i, s in enumerate(STATUS_CODES)}

# Reason codes for interpretability / CSV diagnostics
REASON_NAMES: tuple[str, ...] = (
    "ok_unique",
    "ok_nearest_clear",
    "no_pose",
    "no_window",
    "no_planes",
    "no_valid_depth_intersection",
    "ambiguous_multi_supported",
    "occluded",
    "unsupported_outside_patch",
    "grazing",
    "occluded_and_grazing",
)
REASON_TO_CODE: dict[str, int] = {r: i for i, r in enumerate(REASON_NAMES)}

# Pose source tags
POSE_SOURCES: tuple[str, ...] = ("pgo_in_window", "pgo_out_of_window", "missing", "explicit")


# ---------------------------------------------------------------------------
# 1. Small SO(3) / vector utilities
# ---------------------------------------------------------------------------
def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def _so3_exp(omega: np.ndarray) -> np.ndarray:
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        K = _skew(w)
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    axis = w / theta
    K = _skew(axis)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _normalize_rows(v: np.ndarray, eps: float = _NORM_EPS) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(nrm, eps)


def _extract_R_t(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(X, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix, got shape {T.shape}")
    return T[:3, :3], T[:3, 3]


def _win_range(win: Mapping[str, Any]) -> tuple[int, int]:
    return int(win["start_frame"]), int(win["end_frame"])


def _win_in_range(win: Mapping[str, Any], fid: int) -> bool:
    s, e = _win_range(win)
    return s <= int(fid) <= e


# ---------------------------------------------------------------------------
# 2. Camera Ray Computation (PINHOLE model, X = T_camera_lidar)
# ---------------------------------------------------------------------------
def pixel_to_ray_camera(
    u: float | np.ndarray,
    v: float | np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Compute unit camera-frame ray d_C = normalize(K^-1 [u, v, 1]^T).

    Works for scalar (u, v) -> shape (3,) or 1D/ND arrays -> shape (*u.shape, 3).
    """
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsic matrix K, got shape {K_arr.shape}")
    K_inv = np.linalg.inv(K_arr)

    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    scalar = (u_arr.ndim == 0) and (v_arr.ndim == 0)
    u_b, v_b = np.broadcast_arrays(u_arr, v_arr)
    ones = np.ones_like(u_b, dtype=np.float64)
    pix = np.stack((u_b, v_b, ones), axis=-1)  # (..., 3)
    r_C = pix @ K_inv.T
    d_C = _normalize_rows(r_C)
    return d_C.reshape(3) if scalar else d_C


def ray_to_lidar(
    d_C: np.ndarray,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map camera-frame unit ray(s) d_C to LiDAR frame using X = T_camera_lidar.

    Returns (o_L, d_L):
      o_L : (3,) float64 camera center in LiDAR frame (-R_X^T t_X)
      d_L : (3,) or (N, 3) float64 unit ray direction(s) in LiDAR frame (R_X^T d_C)
    """
    R_X, t_X = _extract_R_t(X)
    d_arr = np.asarray(d_C, dtype=np.float64)
    if d_arr.ndim == 1:
        if d_arr.shape != (3,):
            raise ValueError(f"Expected d_C shape (3,) or (..., 3), got {d_arr.shape}")
        d_L = _normalize_rows(R_X.T @ d_arr)
    elif d_arr.shape[-1] == 3:
        d_L = _normalize_rows(d_arr @ R_X)
    else:
        raise ValueError(f"Expected d_C shape (3,) or (..., 3), got {d_arr.shape}")
    o_L = -(R_X.T @ t_X)
    return o_L, d_L


# ---------------------------------------------------------------------------
# 3. Pose-Source Classification & Plane Coordinate Transform
# ---------------------------------------------------------------------------
def classify_pose_source(
    win: Mapping[str, Any],
    fid: int | None,
    fid_to_pgo_pose: Mapping[int, np.ndarray] | None,
) -> str:
    """Tag observation pose source without silently mixing GLIM and PGO/BALM2 poses."""
    if fid is None or fid_to_pgo_pose is None:
        return "explicit"
    fi = int(fid)
    if fi not in fid_to_pgo_pose:
        return "missing"
    return "pgo_in_window" if _win_in_range(win, fi) else "pgo_out_of_window"


def _compute_hull_max_radius(
    hull_uv: np.ndarray,
    hull_nverts: np.ndarray,
    hull_valid: np.ndarray,
) -> np.ndarray:
    """Max vertex distance from tangent origin per plane (for exact bounding-sphere prefilter)."""
    m = len(hull_valid)
    r_max = np.full(m, np.inf, dtype=np.float64)
    if m == 0 or hull_uv.ndim != 3 or hull_uv.shape[1] == 0:
        return r_max
    v_cap = hull_uv.shape[1]
    ok = hull_valid & (hull_nverts >= 3) & (hull_nverts <= v_cap)
    if not np.any(ok):
        return r_max
    ok_idx = np.flatnonzero(ok)
    hv = hull_uv[ok_idx]  # (K, V, 2)
    nv = hull_nverts[ok_idx]
    v_ids = np.arange(v_cap, dtype=np.int64)[None, :]
    vmask = v_ids < nv[:, None]
    r2 = hv[..., 0] ** 2 + hv[..., 1] ** 2
    r2 = np.where(vmask, r2, 0.0)
    r_max[ok_idx] = np.sqrt(np.max(r2, axis=1))
    return r_max


def transform_window_planes_to_frame(
    win: Mapping[str, Any],
    T_wf: np.ndarray | None,
    T_wa: np.ndarray | None = None,
    *,
    fid: int | None = None,
    fid_to_pgo_pose: Mapping[int, np.ndarray] | None = None,
    planes_frame: str = "anchor",
) -> dict[str, Any]:
    """Transform a window's planes and tangent bases into observation frame f LiDAR coords.

    Parameters
    ----------
    win : mapping
        Window record containing plane_c (M,3), plane_n (M,3), and optional
        U_w / plane_U (M,3,2), hull_uv, hull_nverts, hull_valid, plane_patch_radius_m,
        plane_grp, wi, seg_idx, win_idx, start_frame, end_frame, anchor_frame.
    T_wf : (4,4) or None
        Observation frame pose T_world_frame. If None (missing), returns empty struct
        tagged with pose_source="missing".
    T_wa : (4,4) or None
        Window anchor pose T_world_anchor. Required when planes_frame="anchor".
    fid : int, optional
        Observation frame ID for pose_source tagging.
    fid_to_pgo_pose : mapping[int, (4,4)], optional
        PGO pose lookup for strict pose_source tagging.
    planes_frame : {"anchor", "world"}
        Coordinate frame of win["plane_c"] and win["plane_n"]:
        - "anchor": R_fa = R_wf^T @ R_wa, t_fa = R_wf^T @ (t_wa - t_wf),
                    c_f = R_fa @ c_a + t_fa, n_f = normalize(R_fa @ n_a).
        - "world":  R_fw = R_wf^T, t_fw = -R_wf^T @ t_wf,
                    c_f = R_fw @ c_w + t_fw, n_f = normalize(R_fw @ n_w).
        Note: U_w from EXP-110 patch_hull caches is always in WORLD frame; when
        T_wf is available, U_f = R_wf^T @ U_w. If plane_U (anchor frame) is given
        instead and planes_frame="anchor", U_f = R_fa @ U_a.
    """
    if planes_frame not in ("anchor", "world"):
        raise ValueError(f"planes_frame must be 'anchor' or 'world', got {planes_frame!r}")

    pose_source = classify_pose_source(win, fid, fid_to_pgo_pose)
    if T_wf is None:
        pose_source = "missing"
        return {
            "empty": True,
            "n_planes": 0,
            "pose_source": pose_source,
            "planes_frame_in": planes_frame,
            "win_wi": int(win.get("wi", -1)),
            "seg_idx": int(win.get("seg_idx", -1)),
            "win_idx": int(win.get("win_idx", -1)),
            "anchor_frame": int(win.get("anchor_frame", -1)),
            "c_f": np.empty((0, 3), dtype=np.float64),
            "n_f": np.empty((0, 3), dtype=np.float64),
            "b_f": np.empty(0, dtype=np.float64),
            "U_f": np.empty((0, 3, 2), dtype=np.float64),
            "has_U": False,
            "hull_uv": np.empty((0, 0, 2), dtype=np.float64),
            "hull_nverts": np.empty(0, dtype=np.int64),
            "hull_valid": np.empty(0, dtype=bool),
            "hull_max_r": np.empty(0, dtype=np.float64),
            "plane_patch_radius_m": np.empty(0, dtype=np.float64),
            "plane_grp": np.empty(0, dtype=np.int64),
            "local_plane_idx": np.empty(0, dtype=np.int64),
            "win_wi_arr": np.empty(0, dtype=np.int64),
            "pose_source_arr": np.empty(0, dtype=object),
            "R_fa": np.eye(3, dtype=np.float64),
            "t_fa": np.zeros(3, dtype=np.float64),
        }

    R_wf, t_wf = _extract_R_t(T_wf)
    c_in = np.asarray(win.get("plane_c", np.empty((0, 3))), dtype=np.float64)
    n_in = np.asarray(win.get("plane_n", np.empty((0, 3))), dtype=np.float64)
    m = len(c_in)

    if planes_frame == "anchor":
        if T_wa is None:
            anc = int(win.get("anchor_frame", -1))
            if fid_to_pgo_pose is not None and anc in fid_to_pgo_pose:
                T_wa = fid_to_pgo_pose[anc]
            else:
                raise ValueError("T_wa is required when planes_frame='anchor'")
        R_wa, t_wa = _extract_R_t(T_wa)
        R_fa = R_wf.T @ R_wa
        t_fa = R_wf.T @ (t_wa - t_wf)
        if m:
            c_f = c_in @ R_fa.T + t_fa
            n_f = _normalize_rows(n_in @ R_fa.T)
        else:
            c_f = np.empty((0, 3), dtype=np.float64)
            n_f = np.empty((0, 3), dtype=np.float64)
    else:
        # Raw world-frame planes (planes_seq_{seq}.npz convention)
        R_fa = R_wf.T
        t_fa = -(R_wf.T @ t_wf)
        if m:
            c_f = (c_in - t_wf) @ R_wf
            n_f = _normalize_rows(n_in @ R_wf)
        else:
            c_f = np.empty((0, 3), dtype=np.float64)
            n_f = np.empty((0, 3), dtype=np.float64)

    b_f = -np.einsum("ij,ij->i", n_f, c_f) if m else np.empty(0, dtype=np.float64)

    # Tangent basis U_f (M, 3, 2)
    has_U = False
    U_f = np.empty((m, 3, 2), dtype=np.float64)
    if m:
        if "U_w" in win and win["U_w"] is not None and len(win["U_w"]) == m:
            U_w = np.asarray(win["U_w"], dtype=np.float64)
            # U_w is strictly in WORLD frame (EXP-110 convention)
            U_f = np.einsum("ij,mjk->mik", R_wf.T, U_w)
            has_U = True
        elif "plane_U" in win and win["plane_U"] is not None and len(win["plane_U"]) == m:
            U_in = np.asarray(win["plane_U"], dtype=np.float64)
            U_f = np.einsum("ij,mjk->mik", R_fa, U_in)
            has_U = True

    # Hull arrays (rigid-transform invariant 2D CCW coordinates centered at plane centroid)
    hull_uv_raw = win.get("hull_uv", win.get("plane_hull_uv"))
    hull_nv_raw = win.get("hull_nverts", win.get("plane_hull_nverts"))
    hull_val_raw = win.get("hull_valid", win.get("plane_hull_valid"))
    if has_U and hull_uv_raw is not None and hull_nv_raw is not None and hull_val_raw is not None and len(hull_val_raw) == m:
        hull_uv = np.asarray(hull_uv_raw, dtype=np.float64)
        hull_nverts = np.asarray(hull_nv_raw, dtype=np.int64)
        hull_valid = np.asarray(hull_val_raw, dtype=bool)
    else:
        hull_uv = np.empty((m, 0, 2), dtype=np.float64)
        hull_nverts = np.zeros(m, dtype=np.int64)
        hull_valid = np.zeros(m, dtype=bool)

    hull_max_r = _compute_hull_max_radius(hull_uv, hull_nverts, hull_valid) if m else np.empty(0, dtype=np.float64)

    prad_raw = win.get("plane_patch_radius_m")
    if prad_raw is not None and len(prad_raw) == m:
        prad = np.asarray(prad_raw, dtype=np.float64)
    elif "plane_extent_m" in win and len(win["plane_extent_m"]) == m:
        prad = 0.5 * np.asarray(win["plane_extent_m"], dtype=np.float64)
    else:
        prad = np.full(m, 2.0, dtype=np.float64)

    grp_raw = win.get("plane_grp")
    if grp_raw is not None and len(grp_raw) == m:
        plane_grp = np.asarray(grp_raw, dtype=np.int64)
    else:
        plane_grp = np.zeros(m, dtype=np.int64)

    wi = int(win.get("wi", -1))
    return {
        "empty": m == 0,
        "n_planes": m,
        "pose_source": pose_source,
        "planes_frame_in": planes_frame,
        "win_wi": wi,
        "seg_idx": int(win.get("seg_idx", -1)),
        "win_idx": int(win.get("win_idx", -1)),
        "anchor_frame": int(win.get("anchor_frame", -1)),
        "c_f": c_f,
        "n_f": n_f,
        "b_f": b_f,
        "U_f": U_f,
        "has_U": has_U,
        "hull_uv": hull_uv,
        "hull_nverts": hull_nverts,
        "hull_valid": hull_valid,
        "hull_max_r": hull_max_r,
        "plane_patch_radius_m": prad,
        "plane_grp": plane_grp,
        "local_plane_idx": np.arange(m, dtype=np.int64),
        "win_wi_arr": np.full(m, wi, dtype=np.int64),
        "pose_source_arr": np.full(m, pose_source, dtype=object),
        "R_fa": R_fa,
        "t_fa": t_fa,
    }


def concat_transformed_planes(plane_dicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate multiple transformed window plane dicts into one candidate pool."""
    non_empty = [pd for pd in plane_dicts if not pd["empty"]]
    if not non_empty:
        return {
            "empty": True,
            "n_planes": 0,
            "c_f": np.empty((0, 3), dtype=np.float64),
            "n_f": np.empty((0, 3), dtype=np.float64),
            "b_f": np.empty(0, dtype=np.float64),
            "U_f": np.empty((0, 3, 2), dtype=np.float64),
            "has_U": False,
            "hull_uv": np.empty((0, 0, 2), dtype=np.float64),
            "hull_nverts": np.empty(0, dtype=np.int64),
            "hull_valid": np.empty(0, dtype=bool),
            "hull_max_r": np.empty(0, dtype=np.float64),
            "plane_patch_radius_m": np.empty(0, dtype=np.float64),
            "plane_grp": np.empty(0, dtype=np.int64),
            "local_plane_idx": np.empty(0, dtype=np.int64),
            "win_wi_arr": np.empty(0, dtype=np.int64),
            "pose_source_arr": np.empty(0, dtype=object),
        }
    if len(non_empty) == 1:
        return non_empty[0]

    v_max = max(pd["hull_uv"].shape[1] for pd in non_empty)
    padded_hulls = []
    for pd in non_empty:
        h = pd["hull_uv"]
        if h.shape[1] < v_max:
            hp = np.zeros((h.shape[0], v_max, 2), dtype=np.float64)
            if h.shape[1] > 0:
                hp[:, : h.shape[1], :] = h
            padded_hulls.append(hp)
        else:
            padded_hulls.append(h)

    return {
        "empty": False,
        "n_planes": int(sum(pd["n_planes"] for pd in non_empty)),
        "c_f": np.concatenate([pd["c_f"] for pd in non_empty], axis=0),
        "n_f": np.concatenate([pd["n_f"] for pd in non_empty], axis=0),
        "b_f": np.concatenate([pd["b_f"] for pd in non_empty], axis=0),
        "U_f": np.concatenate([pd["U_f"] for pd in non_empty], axis=0),
        "has_U": all(pd["has_U"] for pd in non_empty),
        "hull_uv": np.concatenate(padded_hulls, axis=0),
        "hull_nverts": np.concatenate([pd["hull_nverts"] for pd in non_empty], axis=0),
        "hull_valid": np.concatenate([pd["hull_valid"] for pd in non_empty], axis=0),
        "hull_max_r": np.concatenate([pd["hull_max_r"] for pd in non_empty], axis=0),
        "plane_patch_radius_m": np.concatenate([pd["plane_patch_radius_m"] for pd in non_empty], axis=0),
        "plane_grp": np.concatenate([pd["plane_grp"] for pd in non_empty], axis=0),
        "local_plane_idx": np.concatenate([pd["local_plane_idx"] for pd in non_empty], axis=0),
        "win_wi_arr": np.concatenate([pd["win_wi_arr"] for pd in non_empty], axis=0),
        "pose_source_arr": np.concatenate([pd["pose_source_arr"] for pd in non_empty], axis=0),
    }


def find_candidate_windows(
    windows: Sequence[Mapping[str, Any]],
    fid: int,
    *,
    allow_nearest_fallback: bool = False,
) -> list[tuple[Mapping[str, Any], str]]:
    """Return candidate windows covering fid, optionally falling back to nearest window."""
    fi = int(fid)
    covering = [(w, "in_window") for w in windows if _win_in_range(w, fi)]
    if covering or not allow_nearest_fallback or not windows:
        return covering

    def _dist_to_win(w: Mapping[str, Any]) -> tuple[int, int]:
        s, e = _win_range(w)
        if fi < s:
            d = s - fi
        elif fi > e:
            d = fi - e
        else:
            d = 0
        anc = int(w.get("anchor_frame", (s + e) // 2))
        return (d, abs(fi - anc))

    best = min(windows, key=_dist_to_win)
    return [(best, "nearest_fallback")]


# ---------------------------------------------------------------------------
# 4. Exact Vectorized 2D Convex Hull Point-in-Polygon & Signed Boundary Distance
# ---------------------------------------------------------------------------
def point_in_convex_hull_signed_dist(
    uv: np.ndarray,
    hull_uv: np.ndarray,
    hull_nverts: np.ndarray,
    hull_valid: np.ndarray,
    *,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact EXP-110 CCW 2D convex hull test and signed distance to boundary.

    Returns
    -------
    inside : (N,) bool
        True if uv[i] is inside or on the boundary of CCW hull i.
    signed_dist : (N,) float64
        < 0 inside, 0 on boundary, > 0 outside, NaN if hull is invalid.
    d_hull : (N,) float64
        Exact EXP-110 Euclidean distance to convex hull region: max(0, signed_dist),
        NaN if hull is invalid.
    """
    uv = np.asarray(uv, dtype=np.float64)
    hull_uv = np.asarray(hull_uv, dtype=np.float64)
    hull_nverts = np.asarray(hull_nverts, dtype=np.int64)
    hull_valid = np.asarray(hull_valid, dtype=bool)

    n = uv.shape[0]
    inside_out = np.zeros(n, dtype=bool)
    signed_out = np.full(n, np.nan, dtype=np.float64)
    dhull_out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or hull_uv.ndim != 3 or hull_uv.shape[1] < 3:
        return inside_out, signed_out, dhull_out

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
        uv_c = uv[s:e][ok_idx]        # (K, 2)
        h_c = hull_uv[s:e][ok_idx]    # (K, V, 2)
        nv_c = nv_s[ok_idx]           # (K,)
        k = uv_c.shape[0]
        v_max = int(nv_c.max())

        v0 = h_c[:, :v_max, :]
        edge_ids = np.arange(v_max, dtype=np.int64)[None, :]
        edge_valid = edge_ids < nv_c[:, None]
        next_ids = np.where(edge_valid, (edge_ids + 1) % nv_c[:, None], 0)
        row_ids = np.arange(k, dtype=np.int64)[:, None]
        v1 = h_c[row_ids, next_ids, :]

        e_vec = v1 - v0
        p_vec = uv_c[:, None, :] - v0

        # Exact EXP-110 CCW half-plane test: (v_{m+1}-v_m) x (u-v_m) >= -1e-12
        cross = e_vec[..., 0] * p_vec[..., 1] - e_vec[..., 1] * p_vec[..., 0]
        inside = np.all((~edge_valid) | (cross >= _INSIDE_TOL), axis=1)

        # Exact point-to-segment distance to every valid edge
        len2 = e_vec[..., 0] * e_vec[..., 0] + e_vec[..., 1] * e_vec[..., 1]
        dot = e_vec[..., 0] * p_vec[..., 0] + e_vec[..., 1] * p_vec[..., 1]
        safe_len2 = np.where(len2 > 0.0, len2, 1.0)
        t = np.where(len2 > 0.0, np.clip(dot / safe_len2, 0.0, 1.0), 0.0)
        du = p_vec[..., 0] - t * e_vec[..., 0]
        dv = p_vec[..., 1] - t * e_vec[..., 1]
        d2 = np.where(edge_valid, du * du + dv * dv, np.inf)
        d_edge_min = np.sqrt(np.min(d2, axis=1))

        # Signed distance: negative inside (distance to nearest edge), positive outside.
        sdist = np.where(inside, -d_edge_min, d_edge_min)
        dhull = np.where(inside, 0.0, d_edge_min)

        gidx = s + ok_idx
        inside_out[gidx] = inside
        signed_out[gidx] = sdist
        dhull_out[gidx] = dhull

    return inside_out, signed_out, dhull_out


def evaluate_patch_support_pairs(
    P_L: np.ndarray,
    pln_idx: np.ndarray,
    cand_planes: Mapping[str, Any],
    *,
    patch_margin_m: float = PATCH_MARGIN_M,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate finite patch support for aligned (P_L[i], pln_idx[i]) pairs.

    Uses exact EXP-110 2D convex hull test where hull_valid is True and U_f is present;
    otherwise falls back to in-plane radial distance vs plane_patch_radius_m.

    Returns (is_supported, signed_dist, d_hull, hull_fallback).
    """
    m = len(pln_idx)
    if m == 0:
        return (
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )

    c_sel = cand_planes["c_f"][pln_idx]
    n_sel = cand_planes["n_f"][pln_idx]
    diff = P_L - c_sel
    hv = cand_planes["hull_valid"][pln_idx]
    nv = cand_planes["hull_nverts"][pln_idx]
    has_U = bool(cand_planes.get("has_U", False)) and cand_planes["hull_uv"].ndim == 3 and cand_planes["hull_uv"].shape[1] >= 3
    use_hull = hv & (nv >= 3) & has_U

    signed_dist = np.empty(m, dtype=np.float64)
    d_hull = np.empty(m, dtype=np.float64)
    hull_fallback = ~use_hull

    if np.any(use_hull):
        hi = np.flatnonzero(use_hull)
        # Sort by vertex count so chunks don't over-pad small hulls
        order = hi[np.argsort(nv[hi], kind="stable")]
        U_f = cand_planes["U_f"]
        hull_uv = cand_planes["hull_uv"]
        step = max(1, int(chunk_size))
        for s in range(0, len(order), step):
            idx_c = order[s : s + step]
            p_c = pln_idx[idx_c]
            U_c = U_f[p_c]
            d_c = diff[idx_c]
            u = np.einsum("mi,mi->m", d_c, U_c[:, :, 0])
            v = np.einsum("mi,mi->m", d_c, U_c[:, :, 1])
            uv = np.column_stack((u, v))
            v_max = int(nv[idx_c[-1]])
            _, sd_c, dh_c = point_in_convex_hull_signed_dist(
                uv,
                hull_uv[p_c, :v_max, :],
                nv[idx_c],
                hv[idx_c],
                chunk_size=step,
            )
            signed_dist[idx_c] = sd_c
            d_hull[idx_c] = dh_c

    if np.any(hull_fallback):
        fi = np.flatnonzero(hull_fallback)
        d_c = diff[fi]
        n_c = n_sel[fi]
        perp = np.einsum("mi,mi->m", d_c, n_c)
        d_tan2 = np.maximum(np.einsum("mi,mi->m", d_c, d_c) - perp * perp, 0.0)
        r_in = np.sqrt(d_tan2)
        prad = cand_planes["plane_patch_radius_m"][pln_idx[fi]]
        sd_fb = r_in - prad
        signed_dist[fi] = sd_fb
        d_hull[fi] = np.maximum(0.0, sd_fb)

    is_supported = np.isfinite(d_hull) & (d_hull <= float(patch_margin_m))
    return is_supported, signed_dist, d_hull, hull_fallback


# ---------------------------------------------------------------------------
# 5. Lightweight Raw LiDAR Visibility / Occlusion Checker (LRU cached)
# ---------------------------------------------------------------------------
class LidarOcclusionChecker:
    """Per-frame cached raw LiDAR occlusion check in camera image plane.

    Loads KITTI .bin scans lazily on demand with a bounded LRU cache. Projects raw
    LiDAR points into camera coordinates and builds a 2D pixel cKDTree (with Euclidean
    range lam_lidar = ||p_C||). A plane intersection at depth lam_plane is flagged
    occluded if any raw LiDAR return inside the angular cone has
        lam_lidar < lam_plane - occlusion_tol_m.
    """

    def __init__(
        self,
        lidar_dir: str | Path,
        *,
        cache_size: int = 64,
        cone_deg: float = 0.35,
        min_depth_m: float = MIN_DEPTH_M,
        occlusion_tol_m: float = OCCLUSION_TOL_M,
        knn: int = 4,
    ) -> None:
        self.lidar_dir = Path(lidar_dir)
        self.cache_size = max(1, int(cache_size))
        self.cone_deg = float(cone_deg)
        self.min_depth_m = float(min_depth_m)
        self.occlusion_tol_m = float(occlusion_tol_m)
        self.knn = max(1, int(knn))
        self._scan_cache: OrderedDict[int, np.ndarray | None] = OrderedDict()
        self._tree_cache: OrderedDict[tuple[int, bytes, bytes], tuple[cKDTree | None, np.ndarray]] = OrderedDict()

    def _load_scan_xyz(self, fid: int) -> np.ndarray | None:
        fi = int(fid)
        if fi in self._scan_cache:
            self._scan_cache.move_to_end(fi)
            return self._scan_cache[fi]
        bp = self.lidar_dir / f"{fi:06d}.bin"
        if not bp.is_file():
            xyz = None
        else:
            raw = np.fromfile(bp, dtype=np.float32)
            if raw.size == 0 or (raw.size % 4) != 0:
                xyz = None
            else:
                xyz = raw.reshape(-1, 4)[:, :3].astype(np.float64, copy=True)
        self._scan_cache[fi] = xyz
        if len(self._scan_cache) > self.cache_size:
            self._scan_cache.popitem(last=False)
        return xyz

    def _get_proj_tree(
        self,
        fid: int,
        K: np.ndarray,
        X: np.ndarray,
    ) -> tuple[cKDTree | None, np.ndarray]:
        K_arr = np.asarray(K, dtype=np.float64)
        X_arr = np.asarray(X, dtype=np.float64)
        key = (int(fid), K_arr.tobytes(), X_arr.tobytes())
        if key in self._tree_cache:
            self._tree_cache.move_to_end(key)
            return self._tree_cache[key]

        xyz = self._load_scan_xyz(fid)
        if xyz is None or len(xyz) == 0:
            val: tuple[cKDTree | None, np.ndarray] = (None, np.empty(0, dtype=np.float64))
        else:
            R_X, t_X = _extract_R_t(X_arr)
            p_C = xyz @ R_X.T + t_X
            z = p_C[:, 2]
            front = z > self.min_depth_m
            if not np.any(front):
                val = (None, np.empty(0, dtype=np.float64))
            else:
                p_C = p_C[front]
                inv_z = 1.0 / p_C[:, 2]
                fx, fy = K_arr[0, 0], K_arr[1, 1]
                cx, cy = K_arr[0, 2], K_arr[1, 2]
                u = fx * (p_C[:, 0] * inv_z) + cx
                v = fy * (p_C[:, 1] * inv_z) + cy
                # Loose bounds (approx 2x typical principal point) to keep FOV points + margin
                w_lim = max(2.0 * cx, 1280.0) + 64.0
                h_lim = max(2.0 * cy, 400.0) + 64.0
                in_fov = (u >= -64.0) & (u <= w_lim) & (v >= -64.0) & (v <= h_lim)
                if not np.any(in_fov):
                    val = (None, np.empty(0, dtype=np.float64))
                else:
                    uv_l = np.column_stack((u[in_fov], v[in_fov]))
                    ranges = np.linalg.norm(p_C[in_fov], axis=1)
                    val = (cKDTree(uv_l), ranges)

        self._tree_cache[key] = val
        if len(self._tree_cache) > self.cache_size:
            self._tree_cache.popitem(last=False)
        return val

    def query_min_lidar_depths(
        self,
        fid: int,
        u: np.ndarray,
        v: np.ndarray,
        K: np.ndarray,
        X: np.ndarray,
    ) -> np.ndarray:
        """Return minimum raw LiDAR camera-ray depth inside cone around each (u, v)."""
        u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
        v_arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
        n = len(u_arr)
        out = np.full(n, np.nan, dtype=np.float64)
        if n == 0:
            return out

        tree, ranges = self._get_proj_tree(fid, K, X)
        if tree is None or len(ranges) == 0:
            return out

        f_mean = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
        r_px = float(f_mean * np.tan(np.deg2rad(self.cone_deg)))
        k_eff = min(self.knn, len(ranges))
        uv_q = np.column_stack((u_arr, v_arr))
        dists, idxs = tree.query(uv_q, k=k_eff, distance_upper_bound=r_px)
        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        valid = np.isfinite(dists) & (idxs >= 0) & (idxs < len(ranges))
        safe = np.where(valid, idxs, 0)
        r_cand = np.where(valid, ranges[safe], np.inf)
        r_min = np.min(r_cand, axis=1)
        out[np.isfinite(r_min)] = r_min[np.isfinite(r_min)]
        return out

    def check_depths(
        self,
        fid: int,
        u: np.ndarray,
        v: np.ndarray,
        K: np.ndarray,
        X: np.ndarray,
        plane_depths: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (is_occluded, min_lidar_depth, depth_gap) where depth_gap = lam - lidar_depth."""
        lam = np.atleast_1d(np.asarray(plane_depths, dtype=np.float64))
        min_d = self.query_min_lidar_depths(fid, u, v, K, X)
        gap = lam - min_d
        is_occ = np.isfinite(min_d) & np.isfinite(lam) & (gap > self.occlusion_tol_m)
        return is_occ, min_d, gap


# ---------------------------------------------------------------------------
# 6. Analytical Sensitivity of lambda & Central FD Verification
# ---------------------------------------------------------------------------
def plane_depth_sensitivities(
    u: float | np.ndarray,
    v: float | np.ndarray,
    K: np.ndarray,
    X: np.ndarray,
    n_f: np.ndarray,
    b_f: float | np.ndarray,
    lam: float | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Analytical sensitivities of ray-plane depth lambda under X = T_camera_lidar.

    Perturbation model (SPADE-Calib left perturbation):
        R' = exp([xi_r]_x) @ R_X,   t' = t_X + xi_t

    Formulas (with denom = n . d_L, P_L = o_L + lam * d_L, n_C = R_X @ n):
        dlam / db      = -1 / denom
        dlam / dn      = -P_L / denom                   (unconstrained gradient in R^3)
        dlam / du      = -(lam / denom) * n^T R_X^T (1/rho)(I - d_C d_C^T) K^-1 e_1
        dlam / dv      = -(lam / denom) * n^T R_X^T (1/rho)(I - d_C d_C^T) K^-1 e_2
        dlam / dxi_t   = n_C / denom
        dlam / dxi_r   = R_X @ (P_L x n) / denom        = ((P_C - t_X) x n_C) / denom

    Handles scalar (u, v, b_f, n_f shape (3,)) or batched arrays (N,) / (N, 3).
    """
    K_arr = np.asarray(K, dtype=np.float64)
    K_inv = np.linalg.inv(K_arr)
    R_X, t_X = _extract_R_t(X)

    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    n_arr = np.asarray(n_f, dtype=np.float64)
    b_arr = np.asarray(b_f, dtype=np.float64)
    scalar = (u_arr.ndim == 0) and (n_arr.ndim == 1)

    u_1d = np.atleast_1d(u_arr)
    v_1d = np.atleast_1d(v_arr)
    n_2d = np.atleast_2d(n_arr)
    b_1d = np.atleast_1d(b_arr)
    k = len(u_1d)
    if n_2d.shape != (k, 3) or len(v_1d) != k or len(b_1d) != k:
        raise ValueError("Mismatched shapes in plane_depth_sensitivities")

    n_unit = _normalize_rows(n_2d)
    ones = np.ones(k, dtype=np.float64)
    pix = np.stack((u_1d, v_1d, ones), axis=-1)  # (k, 3)
    r_C = pix @ K_inv.T
    rho = np.linalg.norm(r_C, axis=1)
    d_C = r_C / np.maximum(rho[:, None], _NORM_EPS)
    o_L, d_L = ray_to_lidar(d_C, X)

    denom = np.einsum("ij,ij->i", n_unit, d_L)
    bad = np.abs(denom) < _PARALLEL_EPS
    safe_denom = np.where(bad, 1.0, denom)

    if lam is None:
        num = -(n_unit @ o_L + b_1d)
        lam_1d = np.where(bad, np.nan, num / safe_denom)
    else:
        lam_1d = np.atleast_1d(np.asarray(lam, dtype=np.float64)).copy()
        lam_1d = np.where(bad, np.nan, lam_1d)

    P_L = o_L[None, :] + lam_1d[:, None] * d_L
    n_C = n_unit @ R_X.T

    # d(d_C)/du = (1/rho) (I - d_C d_C^T) K_inv[:, 0]
    k1 = K_inv[:, 0]
    k2 = K_inv[:, 1]
    ddC_du = (k1[None, :] - (d_C @ k1)[:, None] * d_C) / np.maximum(rho[:, None], _NORM_EPS)
    ddC_dv = (k2[None, :] - (d_C @ k2)[:, None] * d_C) / np.maximum(rho[:, None], _NORM_EPS)

    dlam_du = -(lam_1d / safe_denom) * np.einsum("ij,ij->i", n_C, ddC_du)
    dlam_dv = -(lam_1d / safe_denom) * np.einsum("ij,ij->i", n_C, ddC_dv)
    dlam_db = -1.0 / safe_denom
    dlam_dn = -P_L / safe_denom[:, None]
    dlam_dxi_t = n_C / safe_denom[:, None]
    dlam_dxi_r = (np.cross(P_L, n_unit) @ R_X.T) / safe_denom[:, None]

    if np.any(bad):
        dlam_du = np.where(bad, np.nan, dlam_du)
        dlam_dv = np.where(bad, np.nan, dlam_dv)
        dlam_db = np.where(bad, np.nan, dlam_db)
        dlam_dn[bad] = np.nan
        dlam_dxi_t[bad] = np.nan
        dlam_dxi_r[bad] = np.nan

    if scalar:
        return {
            "lam": float(lam_1d[0]),
            "denom": float(denom[0]),
            "dlam_du": float(dlam_du[0]),
            "dlam_dv": float(dlam_dv[0]),
            "dlam_db": float(dlam_db[0]),
            "dlam_dn": dlam_dn[0],
            "dlam_dxi_r": dlam_dxi_r[0],
            "dlam_dxi_t": dlam_dxi_t[0],
        }
    return {
        "lam": lam_1d,
        "denom": denom,
        "dlam_du": dlam_du,
        "dlam_dv": dlam_dv,
        "dlam_db": dlam_db,
        "dlam_dn": dlam_dn,
        "dlam_dxi_r": dlam_dxi_r,
        "dlam_dxi_t": dlam_dxi_t,
    }


def _ray_plane_lam_scalar(
    u: float,
    v: float,
    K: np.ndarray,
    X: np.ndarray,
    n_f: np.ndarray,
    b_f: float,
) -> float:
    d_C = pixel_to_ray_camera(u, v, K)
    o_L, d_L = ray_to_lidar(d_C, X)
    n = np.asarray(n_f, dtype=np.float64)
    denom = float(np.dot(n, d_L))
    return float(-(np.dot(n, o_L) + float(b_f)) / denom)


def verify_sensitivities_fd(
    u: float,
    v: float,
    K: np.ndarray,
    X: np.ndarray,
    n_f: np.ndarray,
    b_f: float,
    *,
    eps_px: float = 1e-4,
    eps_b: float = 1e-6,
    eps_n: float = 1e-6,
    eps_r: float = 1e-7,
    eps_t: float = 1e-6,
) -> dict[str, Any]:
    """Compare analytical lambda sensitivities against central finite differences."""
    n_unit = _normalize_rows(np.asarray(n_f, dtype=np.float64))
    ana = plane_depth_sensitivities(u, v, K, X, n_unit, b_f)

    # Note: for dlam/dn we evaluate FD on raw (unnormalized) n matching the unconstrained gradient.
    def _lam_raw_n(n_vec: np.ndarray) -> float:
        d_C = pixel_to_ray_camera(u, v, K)
        o_L, d_L = ray_to_lidar(d_C, X)
        return float(-(np.dot(n_vec, o_L) + float(b_f)) / np.dot(n_vec, d_L))

    fd_du = (_ray_plane_lam_scalar(u + eps_px, v, K, X, n_unit, b_f) - _ray_plane_lam_scalar(u - eps_px, v, K, X, n_unit, b_f)) / (2.0 * eps_px)
    fd_dv = (_ray_plane_lam_scalar(u, v + eps_px, K, X, n_unit, b_f) - _ray_plane_lam_scalar(u, v - eps_px, K, X, n_unit, b_f)) / (2.0 * eps_px)
    fd_db = (_ray_plane_lam_scalar(u, v, K, X, n_unit, b_f + eps_b) - _ray_plane_lam_scalar(u, v, K, X, n_unit, b_f - eps_b)) / (2.0 * eps_b)

    fd_dn = np.zeros(3, dtype=np.float64)
    fd_dr = np.zeros(3, dtype=np.float64)
    fd_dt = np.zeros(3, dtype=np.float64)
    R_X, t_X = _extract_R_t(X)

    for j in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[j] = 1.0
        fd_dn[j] = (_lam_raw_n(n_unit + eps_n * e) - _lam_raw_n(n_unit - eps_n * e)) / (2.0 * eps_n)

        Xp_r = np.eye(4, dtype=np.float64)
        Xm_r = np.eye(4, dtype=np.float64)
        Xp_r[:3, :3] = _so3_exp(eps_r * e) @ R_X
        Xm_r[:3, :3] = _so3_exp(-eps_r * e) @ R_X
        Xp_r[:3, 3] = t_X
        Xm_r[:3, 3] = t_X
        fd_dr[j] = (_ray_plane_lam_scalar(u, v, K, Xp_r, n_unit, b_f) - _ray_plane_lam_scalar(u, v, K, Xm_r, n_unit, b_f)) / (2.0 * eps_r)

        Xp_t = np.asarray(X, dtype=np.float64).copy()
        Xm_t = np.asarray(X, dtype=np.float64).copy()
        Xp_t[:3, 3] = t_X + eps_t * e
        Xm_t[:3, 3] = t_X - eps_t * e
        fd_dt[j] = (_ray_plane_lam_scalar(u, v, K, Xp_t, n_unit, b_f) - _ray_plane_lam_scalar(u, v, K, Xm_t, n_unit, b_f)) / (2.0 * eps_t)

    errs = {
        "du": float(abs(ana["dlam_du"] - fd_du)),
        "dv": float(abs(ana["dlam_dv"] - fd_dv)),
        "db": float(abs(ana["dlam_db"] - fd_db)),
        "dn": float(np.max(np.abs(ana["dlam_dn"] - fd_dn))),
        "dxi_r": float(np.max(np.abs(ana["dlam_dxi_r"] - fd_dr))),
        "dxi_t": float(np.max(np.abs(ana["dlam_dxi_t"] - fd_dt))),
    }
    rel_errs = {
        "du": float(errs["du"] / max(abs(fd_du), 1e-12)),
        "dv": float(errs["dv"] / max(abs(fd_dv), 1e-12)),
        "db": float(errs["db"] / max(abs(fd_db), 1e-12)),
        "dn": float(errs["dn"] / max(float(np.max(np.abs(fd_dn))), 1e-12)),
        "dxi_r": float(errs["dxi_r"] / max(float(np.max(np.abs(fd_dr))), 1e-12)),
        "dxi_t": float(errs["dxi_t"] / max(float(np.max(np.abs(fd_dt))), 1e-12)),
    }
    return {
        "analytic": ana,
        "fd": {
            "dlam_du": float(fd_du),
            "dlam_dv": float(fd_dv),
            "dlam_db": float(fd_db),
            "dlam_dn": fd_dn,
            "dlam_dxi_r": fd_dr,
            "dlam_dxi_t": fd_dt,
        },
        "abs_errors": errs,
        "rel_errors": rel_errs,
        "max_abs_error": float(max(errs.values())),
        "max_rel_error": float(max(rel_errs.values())),
    }


# ---------------------------------------------------------------------------
# 7. Core Frame-Level Vectorized Ray-Plane Intersection & Classification
# ---------------------------------------------------------------------------
def _empty_batch_result(n: int, compute_sens: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status_code": np.full(n, STATUS_TO_CODE["P0"], dtype=np.int8),
        "status": np.full(n, "P0", dtype="U2"),
        "reason_code": np.full(n, REASON_TO_CODE["no_valid_depth_intersection"], dtype=np.int8),
        "valid": np.zeros(n, dtype=bool),
        "lam": np.full(n, np.nan, dtype=np.float64),
        "P_L": np.full((n, 3), np.nan, dtype=np.float64),
        "P_C": np.full((n, 3), np.nan, dtype=np.float64),
        "n_f": np.full((n, 3), np.nan, dtype=np.float64),
        "b_f": np.full(n, np.nan, dtype=np.float64),
        "c_f": np.full((n, 3), np.nan, dtype=np.float64),
        "abs_cos": np.full(n, np.nan, dtype=np.float64),
        "d_hull": np.full(n, np.nan, dtype=np.float64),
        "signed_hull": np.full(n, np.nan, dtype=np.float64),
        "hull_fallback": np.zeros(n, dtype=bool),
        "is_occluded": np.zeros(n, dtype=bool),
        "lidar_depth": np.full(n, np.nan, dtype=np.float64),
        "depth_gap_lidar": np.full(n, np.nan, dtype=np.float64),
        "win_wi": np.full(n, -1, dtype=np.int64),
        "plane_idx": np.full(n, -1, dtype=np.int64),
        "plane_grp": np.full(n, -1, dtype=np.int64),
        "pose_source": np.full(n, "missing", dtype="U20"),
        "coverage_tag": np.full(n, "none", dtype="U20"),
        "n_depth_valid": np.zeros(n, dtype=np.int32),
        "n_supported": np.zeros(n, dtype=np.int32),
        "n_good": np.zeros(n, dtype=np.int32),
        "second_depth_gap_m": np.full(n, np.nan, dtype=np.float64),
        "same_surface_overlap": np.zeros(n, dtype=bool),
    }
    if compute_sens:
        out["dlam_du"] = np.full(n, np.nan, dtype=np.float64)
        out["dlam_dv"] = np.full(n, np.nan, dtype=np.float64)
        out["dlam_db"] = np.full(n, np.nan, dtype=np.float64)
        out["dlam_dn"] = np.full((n, 3), np.nan, dtype=np.float64)
        out["dlam_dxi_r"] = np.full((n, 3), np.nan, dtype=np.float64)
        out["dlam_dxi_t"] = np.full((n, 3), np.nan, dtype=np.float64)
    return out


def _intersect_frame_obs_chunk(
    fid: int,
    u_q: np.ndarray,
    v_q: np.ndarray,
    K: np.ndarray,
    X: np.ndarray,
    cand_planes: Mapping[str, Any],
    *,
    coverage_tag: str,
    min_lidar_depths: np.ndarray | None,
    min_grazing_cos: float,
    min_depth_m: float,
    max_depth_m: float,
    patch_margin_m: float,
    ambiguity_depth_gap_m: float,
    occlusion_tol_m: float,
    strict_multi_p2: bool,
    compute_sens: bool,
    obs_chunk: int = 512,
) -> dict[str, Any]:
    """Vectorized ray-plane intersection & P0..P4 classification for one frame."""
    k_total = len(u_q)
    res = _empty_batch_result(k_total, compute_sens=compute_sens)
    if k_total == 0:
        return res

    res["coverage_tag"][:] = coverage_tag
    if cand_planes["empty"]:
        res["reason_code"][:] = REASON_TO_CODE["no_planes"]
        return res

    R_X, t_X = _extract_R_t(X)
    c_f = cand_planes["c_f"]        # (M, 3)
    n_f = cand_planes["n_f"]        # (M, 3)
    b_f = cand_planes["b_f"]        # (M,)
    hull_max_r = cand_planes["hull_max_r"]
    hull_valid = cand_planes["hull_valid"]
    prad = cand_planes["plane_patch_radius_m"]
    r_bound = np.where(hull_valid & np.isfinite(hull_max_r), hull_max_r, prad) + float(patch_margin_m) + 1e-9
    r_bound2 = r_bound * r_bound

    d_C_all = pixel_to_ray_camera(u_q, v_q, K)  # (K, 3)
    o_L, d_L_all = ray_to_lidar(d_C_all, X)     # (3,), (K, 3)
    num_all = -(n_f @ o_L + b_f)                # (M,)
    default_ps = str(cand_planes["pose_source_arr"][0]) if len(cand_planes["pose_source_arr"]) else "explicit"
    res["pose_source"][:] = default_ps

    step = max(1, int(obs_chunk))
    for s in range(0, k_total, step):
        e = min(s + step, k_total)
        k_c = e - s
        d_L_c = d_L_all[s:e]                    # (k_c, 3)
        d_C_c = d_C_all[s:e]                    # (k_c, 3)
        ld_c = min_lidar_depths[s:e] if min_lidar_depths is not None else None

        # (M, k_c)
        denom = n_f @ d_L_c.T
        abs_cos = np.abs(denom)
        non_par = abs_cos >= _PARALLEL_EPS
        safe_denom = np.where(non_par, denom, 1.0)
        lam = num_all[:, None] / safe_denom
        valid_depth = non_par & np.isfinite(lam) & (lam >= min_depth_m) & (lam <= max_depth_m)

        # Count valid-depth intersections per ray
        n_dv = np.sum(valid_depth, axis=0).astype(np.int32)
        res["n_depth_valid"][s:e] = n_dv

        # Fast exact bounding-sphere prefilter on valid-depth pairs:
        #   ||P_L - c_f||^2 = ||o_L - c_f||^2 + 2 lam (o_L - c_f).d_L + lam^2
        # Saves computing 3D points & hull distances for 99%+ of far-away rays!
        vd_pln, vd_obs = np.nonzero(valid_depth)
        if len(vd_pln) == 0:
            continue

        oc = o_L[None, :] - c_f[vd_pln]         # (P, 3)
        d_pair = d_L_c[vd_obs]                  # (P, 3)
        lam_pair = lam[vd_pln, vd_obs]
        dist2 = (
            np.einsum("ij,ij->i", oc, oc)
            + 2.0 * lam_pair * np.einsum("ij,ij->i", oc, d_pair)
            + lam_pair * lam_pair
        )
        in_bs = dist2 <= r_bound2[vd_pln]

        # Exact patch support only on bounding-sphere survivors
        bs_pln = vd_pln[in_bs]
        bs_obs = vd_obs[in_bs]
        bs_lam = lam_pair[in_bs]
        if len(bs_pln) > 0:
            P_bs = o_L[None, :] + bs_lam[:, None] * d_L_c[bs_obs]
            sup_ok, sd_bs, dh_bs, fb_bs = evaluate_patch_support_pairs(
                P_bs, bs_pln, cand_planes, patch_margin_m=patch_margin_m
            )
        else:
            sup_ok = np.empty(0, dtype=bool)
            sd_bs = np.empty(0, dtype=np.float64)
            dh_bs = np.empty(0, dtype=np.float64)
            fb_bs = np.empty(0, dtype=bool)

        # Group supported pairs per observation (usually 0..4 per obs)
        sup_pln = bs_pln[sup_ok]
        sup_obs = bs_obs[sup_ok]
        sup_lam = bs_lam[sup_ok]
        sup_sd = sd_bs[sup_ok]
        sup_dh = dh_bs[sup_ok]
        sup_fb = fb_bs[sup_ok]
        sup_abs_cos = abs_cos[sup_pln, sup_obs]
        sup_grazing = sup_abs_cos < min_grazing_cos
        if ld_c is not None and len(sup_obs) > 0:
            ld_pair = ld_c[sup_obs]
            sup_occ = np.isfinite(ld_pair) & ((sup_lam - ld_pair) > occlusion_tol_m)
        else:
            sup_occ = np.zeros(len(sup_obs), dtype=bool)

        # Build fast lookup from local obs idx -> supported pair slices
        if len(sup_obs) > 0:
            order = np.argsort(sup_obs, kind="stable")
            so_s = sup_obs[order]
            sp_s = sup_pln[order]
            sl_s = sup_lam[order]
            ssd_s = sup_sd[order]
            sdh_s = sup_dh[order]
            sfb_s = sup_fb[order]
            sac_s = sup_abs_cos[order]
            sgz_s = sup_grazing[order]
            soc_s = sup_occ[order]
            u_obs, starts, counts = np.unique(so_s, return_index=True, return_counts=True)
            sup_map = {int(o): (int(st), int(st + cnt)) for o, st, cnt in zip(u_obs, starts, counts)}
        else:
            sup_map = {}

        # Optional representative unsupported plane (min bounding-sphere excess) for P3-unsupported
        has_dv_obs = np.flatnonzero(n_dv > 0)
        for oi_loc in has_dv_obs:
            oi = s + int(oi_loc)
            ld_i = float(ld_c[oi_loc]) if ld_c is not None else float("nan")
            if np.isfinite(ld_i):
                res["lidar_depth"][oi] = ld_i

            rng = sup_map.get(int(oi_loc))
            if rng is None:
                # Valid-depth intersections exist, ALL outside finite patch hull + margin -> P3
                res["status_code"][oi] = STATUS_TO_CODE["P3"]
                res["status"][oi] = "P3"
                res["reason_code"][oi] = REASON_TO_CODE["unsupported_outside_patch"]
                continue

            i0, i1 = rng
            plns = sp_s[i0:i1]
            lams = sl_s[i0:i1]
            sds = ssd_s[i0:i1]
            dhs = sdh_s[i0:i1]
            fbs = sfb_s[i0:i1]
            acs = sac_s[i0:i1]
            gzs = sgz_s[i0:i1]
            ocs = soc_s[i0:i1]

            n_sup = i1 - i0
            good_mask = (~ocs) & (~gzs)
            n_good = int(np.sum(good_mask))
            res["n_supported"][oi] = n_sup
            res["n_good"][oi] = n_good

            def _rank_best(mask: np.ndarray) -> tuple[int, int | None, float]:
                idxs = np.flatnonzero(mask)
                # Strictly GT-free physical ranking:
                #   1) non-fallback hull over fallback
                #   2) strict interior (d_hull == 0) over margin (0 < d_hull <= PATCH_MARGIN_M)
                #   3) nearest depth lambda
                #   4) strongest incidence |n . d_L|
                #   5) deterministic global/local plane index tie-break
                keys = [
                    (
                        int(fbs[idx]),
                        int(dhs[idx] > 0.0),
                        float(lams[idx]),
                        -float(acs[idx]),
                        int(cand_planes["win_wi_arr"][plns[idx]]),
                        int(cand_planes["local_plane_idx"][plns[idx]]),
                    )
                    for idx in idxs
                ]
                order_k = sorted(range(len(idxs)), key=lambda t: keys[t])
                best_loc = int(idxs[order_k[0]])
                if len(order_k) >= 2:
                    second_loc = int(idxs[order_k[1]])
                    gap = float(abs(lams[second_loc] - lams[best_loc]))
                    return best_loc, second_loc, gap
                return best_loc, None, float("nan")

            if n_good >= 1:
                best_loc, second_loc, gap = _rank_best(good_mask)
                if second_loc is not None:
                    res["second_depth_gap_m"][oi] = gap
                    ndot = float(abs(np.dot(n_f[plns[best_loc]], n_f[plns[second_loc]])))
                    res["same_surface_overlap"][oi] = (gap <= 0.05) and (ndot >= 0.98)

                if n_good == 1:
                    st = "P1"
                    rs = "ok_unique"
                elif strict_multi_p2 or (np.isfinite(gap) and gap <= ambiguity_depth_gap_m):
                    st = "P2"
                    rs = "ambiguous_multi_supported"
                else:
                    st = "P1"
                    rs = "ok_nearest_clear"
            elif np.any((~gzs) & ocs):
                # Supported non-grazing, ALL occluded by closer LiDAR return -> P3
                best_loc, _, _ = _rank_best((~gzs) & ocs)
                st = "P3"
                rs = "occluded"
            elif np.any(gzs & (~ocs)):
                # Supported grazing, not occluded -> P4
                best_loc, _, _ = _rank_best(gzs & (~ocs))
                st = "P4"
                rs = "grazing"
            else:
                # Supported, all both grazing and occluded -> P3
                best_loc, _, _ = _rank_best(np.ones(n_sup, dtype=bool))
                st = "P3"
                rs = "occluded_and_grazing"

            p_sel = int(plns[best_loc])
            lam_sel = float(lams[best_loc])
            P_L_sel = o_L + lam_sel * d_L_c[oi_loc]
            P_C_sel = R_X @ P_L_sel + t_X

            res["status_code"][oi] = STATUS_TO_CODE[st]
            res["status"][oi] = st
            res["reason_code"][oi] = REASON_TO_CODE[rs]
            res["valid"][oi] = (st == "P1")
            res["lam"][oi] = lam_sel
            res["P_L"][oi] = P_L_sel
            res["P_C"][oi] = P_C_sel
            res["n_f"][oi] = n_f[p_sel]
            res["b_f"][oi] = float(b_f[p_sel])
            res["c_f"][oi] = c_f[p_sel]
            res["abs_cos"][oi] = float(acs[best_loc])
            res["d_hull"][oi] = float(dhs[best_loc])
            res["signed_hull"][oi] = float(sds[best_loc])
            res["hull_fallback"][oi] = bool(fbs[best_loc])
            res["is_occluded"][oi] = bool(ocs[best_loc])
            if np.isfinite(ld_i):
                res["depth_gap_lidar"][oi] = lam_sel - ld_i
            res["win_wi"][oi] = int(cand_planes["win_wi_arr"][p_sel])
            res["plane_idx"][oi] = int(cand_planes["local_plane_idx"][p_sel])
            res["plane_grp"][oi] = int(cand_planes["plane_grp"][p_sel])
            res["pose_source"][oi] = str(cand_planes["pose_source_arr"][p_sel])

    if compute_sens:
        has_lam = np.isfinite(res["lam"])
        if np.any(has_lam):
            hi = np.flatnonzero(has_lam)
            sens = plane_depth_sensitivities(
                u_q[hi],
                v_q[hi],
                K,
                X,
                res["n_f"][hi],
                res["b_f"][hi],
                lam=res["lam"][hi],
            )
            res["dlam_du"][hi] = sens["dlam_du"]
            res["dlam_dv"][hi] = sens["dlam_dv"]
            res["dlam_db"][hi] = sens["dlam_db"]
            res["dlam_dn"][hi] = sens["dlam_dn"]
            res["dlam_dxi_r"][hi] = sens["dlam_dxi_r"]
            res["dlam_dxi_t"][hi] = sens["dlam_dxi_t"]

    return res


# ---------------------------------------------------------------------------
# 8. Public Single & Batch Intersection APIs (for Agent C)
# ---------------------------------------------------------------------------
def intersect_observation(
    fid: int,
    u: float,
    v: float,
    K: np.ndarray,
    X: np.ndarray,
    candidate_planes: Mapping[str, Any],
    *,
    occlusion_checker: LidarOcclusionChecker | None = None,
    coverage_tag: str = "in_window",
    min_grazing_cos: float = MIN_GRAZING_COS,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    patch_margin_m: float = PATCH_MARGIN_M,
    ambiguity_depth_gap_m: float = AMBIGUITY_DEPTH_GAP_M,
    occlusion_tol_m: float = OCCLUSION_TOL_M,
    strict_multi_p2: bool = False,
    compute_sens: bool = False,
) -> dict[str, Any]:
    """Intersect a single observation (fid, u, v, X) against already-transformed candidate_planes."""
    u_arr = np.array([float(u)], dtype=np.float64)
    v_arr = np.array([float(v)], dtype=np.float64)
    ld = (
        occlusion_checker.query_min_lidar_depths(fid, u_arr, v_arr, K, X)
        if occlusion_checker is not None
        else None
    )
    br = _intersect_frame_obs_chunk(
        int(fid),
        u_arr,
        v_arr,
        np.asarray(K, dtype=np.float64),
        np.asarray(X, dtype=np.float64),
        candidate_planes,
        coverage_tag=coverage_tag,
        min_lidar_depths=ld,
        min_grazing_cos=min_grazing_cos,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        patch_margin_m=patch_margin_m,
        ambiguity_depth_gap_m=ambiguity_depth_gap_m,
        occlusion_tol_m=occlusion_tol_m,
        strict_multi_p2=strict_multi_p2,
        compute_sens=compute_sens,
    )
    out: dict[str, Any] = {
        "fid": int(fid),
        "u": float(u),
        "v": float(v),
        "status": str(br["status"][0]),
        "status_code": int(br["status_code"][0]),
        "reason": REASON_NAMES[int(br["reason_code"][0])],
        "valid": bool(br["valid"][0]),
        "lam": float(br["lam"][0]),
        "P_L": br["P_L"][0],
        "P_C": br["P_C"][0],
        "n_f": br["n_f"][0],
        "b_f": float(br["b_f"][0]),
        "c_f": br["c_f"][0],
        "abs_cos": float(br["abs_cos"][0]),
        "d_hull": float(br["d_hull"][0]),
        "signed_hull": float(br["signed_hull"][0]),
        "hull_fallback": bool(br["hull_fallback"][0]),
        "is_occluded": bool(br["is_occluded"][0]),
        "lidar_depth": float(br["lidar_depth"][0]),
        "depth_gap_lidar": float(br["depth_gap_lidar"][0]),
        "win_wi": int(br["win_wi"][0]),
        "plane_idx": int(br["plane_idx"][0]),
        "plane_grp": int(br["plane_grp"][0]),
        "pose_source": str(br["pose_source"][0]),
        "coverage_tag": str(br["coverage_tag"][0]),
        "n_depth_valid": int(br["n_depth_valid"][0]),
        "n_supported": int(br["n_supported"][0]),
        "n_good": int(br["n_good"][0]),
        "second_depth_gap_m": float(br["second_depth_gap_m"][0]),
        "same_surface_overlap": bool(br["same_surface_overlap"][0]),
    }
    if compute_sens:
        out["sens"] = {
            "dlam_du": float(br["dlam_du"][0]),
            "dlam_dv": float(br["dlam_dv"][0]),
            "dlam_db": float(br["dlam_db"][0]),
            "dlam_dn": br["dlam_dn"][0],
            "dlam_dxi_r": br["dlam_dxi_r"][0],
            "dlam_dxi_t": br["dlam_dxi_t"][0],
        }
    return out


def intersect_observations_batch(
    fids: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    K: np.ndarray,
    X: np.ndarray,
    windows: Sequence[Mapping[str, Any]],
    fid_to_pgo_pose: Mapping[int, np.ndarray],
    *,
    planes_frame: str = "world",
    lidar_dir: str | Path | None = None,
    check_occlusion: bool = True,
    occlusion_cone_deg: float = 0.35,
    occlusion_cache_size: int = 64,
    allow_nearest_window: bool = False,
    strict_multi_p2: bool = False,
    compute_sens: bool = False,
    min_grazing_cos: float = MIN_GRAZING_COS,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    patch_margin_m: float = PATCH_MARGIN_M,
    ambiguity_depth_gap_m: float = AMBIGUITY_DEPTH_GAP_M,
    occlusion_tol_m: float = OCCLUSION_TOL_M,
    obs_chunk: int = 512,
) -> dict[str, Any]:
    """Fast frame-grouped batch ray-plane intersection designed for Agent C.

    Groups observations by frame ID so each frame's window planes and raw LiDAR
    scan KD-tree are transformed/loaded at most once. Strictly uses PGO poses
    from fid_to_pgo_pose (never silently falls back to GLIM poses).
    """
    fids_arr = np.asarray(fids, dtype=np.int64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    n = len(fids_arr)
    if len(u_arr) != n or len(v_arr) != n:
        raise ValueError(f"Mismatched lengths: fids={n}, u={len(u_arr)}, v={len(v_arr)}")

    out = _empty_batch_result(n, compute_sens=compute_sens)
    if n == 0:
        return out

    K_arr = np.asarray(K, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    occ_checker = (
        LidarOcclusionChecker(
            lidar_dir,
            cache_size=occlusion_cache_size,
            cone_deg=occlusion_cone_deg,
            min_depth_m=min_depth_m,
            occlusion_tol_m=occlusion_tol_m,
        )
        if (check_occlusion and lidar_dir is not None)
        else None
    )

    # Group observation indices by frame ID
    order = np.argsort(fids_arr, kind="stable")
    fids_s = fids_arr[order]
    unique_fids, starts, counts = np.unique(fids_s, return_index=True, return_counts=True)

    for fi_np, st, cnt in zip(unique_fids, starts, counts):
        fi = int(fi_np)
        idx = order[int(st) : int(st + cnt)]

        if fi not in fid_to_pgo_pose:
            out["status_code"][idx] = STATUS_TO_CODE["P0"]
            out["status"][idx] = "P0"
            out["reason_code"][idx] = REASON_TO_CODE["no_pose"]
            out["pose_source"][idx] = "missing"
            continue

        cand_wins = find_candidate_windows(windows, fi, allow_nearest_fallback=allow_nearest_window)
        if not cand_wins:
            out["status_code"][idx] = STATUS_TO_CODE["P0"]
            out["status"][idx] = "P0"
            out["reason_code"][idx] = REASON_TO_CODE["no_window"]
            out["pose_source"][idx] = "pgo_out_of_window"
            continue

        T_wf = fid_to_pgo_pose[fi]
        cov_tag = "in_window" if any(tag == "in_window" for _, tag in cand_wins) else "nearest_fallback"
        transformed = []
        for w, _ in cand_wins:
            anc = int(w.get("anchor_frame", -1))
            T_wa = fid_to_pgo_pose.get(anc) if planes_frame == "anchor" else None
            transformed.append(
                transform_window_planes_to_frame(
                    w,
                    T_wf,
                    T_wa,
                    fid=fi,
                    fid_to_pgo_pose=fid_to_pgo_pose,
                    planes_frame=planes_frame,
                )
            )
        cand_pool = concat_transformed_planes(transformed)

        u_f = u_arr[idx]
        v_f = v_arr[idx]
        ld_f = (
            occ_checker.query_min_lidar_depths(fi, u_f, v_f, K_arr, X_arr)
            if occ_checker is not None
            else None
        )
        fr = _intersect_frame_obs_chunk(
            fi,
            u_f,
            v_f,
            K_arr,
            X_arr,
            cand_pool,
            coverage_tag=cov_tag,
            min_lidar_depths=ld_f,
            min_grazing_cos=min_grazing_cos,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            patch_margin_m=patch_margin_m,
            ambiguity_depth_gap_m=ambiguity_depth_gap_m,
            occlusion_tol_m=occlusion_tol_m,
            strict_multi_p2=strict_multi_p2,
            compute_sens=compute_sens,
            obs_chunk=obs_chunk,
        )
        for key, val in fr.items():
            out[key][idx] = val

    return out


# ---------------------------------------------------------------------------
# 9. Self-Test Block
# ---------------------------------------------------------------------------
def _load_seq04_bundle_fallback() -> dict[str, Any]:
    """Read-only fallback if exp113_common.load_seq_baseline_bundle hits WindowSpec subscript bug."""
    from exp106_common import CACHE_DIR as EXP106_CACHE, get_seq_w2_specs
    from exp110_common import CACHE_DIR as EXP110_CACHE
    from exp_all11_common import DEFAULT_ALL11_CACHE
    from exp113_common import KITTI_ROOT, EXP111_CKPT_DIR
    import json

    seq = "04"
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    ckpt = json.loads((EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json").read_text(encoding="utf-8"))
    z_pgo = np.load(EXP106_CACHE / f"pgo_seq_{seq}.npz")
    z_planes = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    z_hulls = np.load(EXP110_CACHE / f"patch_hull_seq_{seq}_E2_PGO_WIN.npz")

    boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
    w2_specs, _ = get_seq_w2_specs(boundaries)
    pgo_fids = np.asarray(z_pgo["frame_ids"], dtype=np.int64)
    pgo_T_opt = np.asarray(z_pgo["T_opt"], dtype=np.float64)
    fid_to_pgo_pose = {int(f): pgo_T_opt[i] for i, f in enumerate(pgo_fids)}

    windows: list[dict[str, Any]] = []
    for wi, sp in enumerate(w2_specs):
        seg_id = int(sp.seg_id)
        win_id = int(sp.win_id)
        pkey = f"E2_PGO_WIN_s{seg_id:02d}_w{win_id:02d}"
        c = np.asarray(z_planes[f"{pkey}_c"], dtype=np.float64)
        n = _normalize_rows(np.asarray(z_planes[f"{pkey}_n"], dtype=np.float64))
        d = -np.einsum("ij,ij->i", n, c)
        abs_n = np.abs(n)
        is_gnd = abs_n[:, 2] >= 0.707
        is_wx = (~is_gnd) & (abs_n[:, 0] >= abs_n[:, 1])
        grp = np.where(is_gnd, 0, np.where(is_wx, 1, 2)).astype(np.int64)
        windows.append({
            "wi": wi,
            "seg_idx": seg_id,
            "win_idx": win_id,
            "anchor_frame": int(sp.anchor_frame),
            "start_frame": int(sp.frame_ids[0]),
            "end_frame": int(sp.frame_ids[-1]),
            "plane_c": c,
            "plane_n": n,
            "plane_d": d,
            "plane_patch_radius_m": np.asarray(z_planes[f"{pkey}_patch_radius_m"], dtype=np.float64),
            "plane_grp": grp,
            "U_w": np.asarray(z_hulls[f"{pkey}_U_w"], dtype=np.float64),
            "n_phys_w": np.asarray(z_hulls[f"{pkey}_n_phys_w"], dtype=np.float64),
            "hull_valid": np.asarray(z_hulls[f"{pkey}_hull_valid"], dtype=bool),
            "hull_uv": np.asarray(z_hulls[f"{pkey}_hull_uv"], dtype=np.float64),
            "hull_nverts": np.asarray(z_hulls[f"{pkey}_hull_nverts"], dtype=np.int64),
        })

    return {
        "seq": seq,
        "K": np.asarray(z_base["K"], dtype=np.float64),
        "X_dt": np.asarray(ckpt["X_dt_4x4"], dtype=np.float64),
        "T_glim": np.asarray(z_base["T_glim"], dtype=np.float64),
        "pgo_fids": pgo_fids,
        "fid_to_pgo_pose": fid_to_pgo_pose,
        "windows": windows,
        "lidar_dir": KITTI_ROOT / f"data_odometry_velodyne/sequences/{seq}/velodyne",
    }


def _run_self_tests() -> None:
    import time
    from exp113_common import load_seq_baseline_bundle

    print("=== exp113_agent_b_plane_geom self-test ===")

    # 1. Camera ray + LiDAR ray roundtrip
    K_test = np.array([[707.0912, 0.0, 601.8873], [0.0, 707.0912, 183.1104], [0.0, 0.0, 1.0]])
    X_test = np.eye(4, dtype=np.float64)
    X_test[:3, :3] = _so3_exp(np.array([0.12, -0.08, 0.05])) @ np.array(
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
    )
    X_test[:3, 3] = np.array([0.05, -0.07, -0.32])
    d_C = pixel_to_ray_camera(720.5, 240.25, K_test)
    assert abs(np.linalg.norm(d_C) - 1.0) < 1e-14
    o_L, d_L = ray_to_lidar(d_C, X_test)
    P_L_chk = o_L + 12.3 * d_L
    P_C_chk = X_test[:3, :3] @ P_L_chk + X_test[:3, 3]
    uv_chk = K_test @ P_C_chk
    uv_chk = uv_chk[:2] / uv_chk[2]
    assert np.allclose(uv_chk, [720.5, 240.25], atol=1e-10)
    assert np.allclose(X_test[:3, :3] @ o_L + X_test[:3, 3], 0.0, atol=1e-14)
    print("[PASS] 1. Camera/LiDAR ray projection roundtrip")

    # 2. Point-in-convex-hull & signed distance correctness (matches exp110 CCW)
    square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    pts = np.array(
        [
            [0.0, 0.0],     # center: inside, sd = -1.0, d_hull = 0.0
            [0.7, 0.2],     # interior: inside, sd = -0.3, d_hull = 0.0
            [1.0, 0.0],     # edge: inside, sd = 0.0, d_hull = 0.0
            [1.25, 0.0],    # outside edge: sd = 0.25, d_hull = 0.25
            [1.3, 1.4],     # outside corner: sd = 0.5, d_hull = 0.5
        ],
        dtype=np.float64,
    )
    h_arr = np.broadcast_to(square[None, :, :], (len(pts), 4, 2)).copy()
    nv_arr = np.full(len(pts), 4, dtype=np.int64)
    hv_arr = np.ones(len(pts), dtype=bool)
    ins, sdist, dhull = point_in_convex_hull_signed_dist(pts, h_arr, nv_arr, hv_arr)
    assert np.array_equal(ins, [True, True, True, False, False]), ins
    assert np.allclose(sdist, [-1.0, -0.3, 0.0, 0.25, 0.5], atol=1e-12), sdist
    assert np.allclose(dhull, [0.0, 0.0, 0.0, 0.25, 0.5], atol=1e-12), dhull

    # Cross-check directly against exp110_match_patch.point_to_convex_hull_dist_batch
    from exp110_match_patch import point_to_convex_hull_dist_batch
    dh_110 = point_to_convex_hull_dist_batch(pts, h_arr, nv_arr, hv_arr)
    assert np.allclose(dhull, dh_110, atol=1e-14)
    print("[PASS] 2. 2D CCW convex hull signed distance & EXP-110 exact parity")

    # 3. Plane normal sign-flip invariance (n, b -> -n, -b)
    n_orig = _normalize_rows(np.array([0.05, -0.1, 0.99]))
    d_C_3 = pixel_to_ray_camera(600.0, 290.0, K_test)
    o_L_3, d_L_3 = ray_to_lidar(d_C_3, X_test)
    c_orig = o_L_3 + 12.0 * d_L_3
    b_orig = float(-np.dot(n_orig, c_orig))
    e1 = _normalize_rows(np.cross(n_orig, np.array([1.0, 0.0, 0.0])))
    e2 = _normalize_rows(np.cross(n_orig, e1))
    U_a = np.stack((e1, e2), axis=1)[None, :, :]  # (1, 3, 2)
    T_id = np.eye(4, dtype=np.float64)
    h_sq = (4.0 * square)[None, :, :]

    win_pos = {
        "wi": 0, "start_frame": 0, "end_frame": 10, "anchor_frame": 5,
        "plane_c": c_orig[None, :], "plane_n": n_orig[None, :], "plane_d": np.array([b_orig]),
        "plane_U": U_a, "hull_uv": h_sq, "hull_nverts": np.array([4]), "hull_valid": np.array([True]),
        "plane_patch_radius_m": np.array([4.0]), "plane_grp": np.array([0]),
    }
    win_neg = dict(win_pos, plane_n=(-n_orig)[None, :], plane_d=np.array([-b_orig]))
    cp_pos = transform_window_planes_to_frame(win_pos, T_id, T_id, planes_frame="anchor")
    cp_neg = transform_window_planes_to_frame(win_neg, T_id, T_id, planes_frame="anchor")

    r_pos = intersect_observation(5, 600.0, 290.0, K_test, X_test, cp_pos, compute_sens=True)
    r_neg = intersect_observation(5, 600.0, 290.0, K_test, X_test, cp_neg, compute_sens=True)
    assert r_pos["status"] == r_neg["status"] == "P1", (r_pos, r_neg)
    assert abs(r_pos["lam"] - r_neg["lam"]) < 1e-12
    assert np.allclose(r_pos["P_L"], r_neg["P_L"], atol=1e-12)
    assert abs(r_pos["abs_cos"] - r_neg["abs_cos"]) < 1e-12
    assert abs(r_pos["d_hull"] - r_neg["d_hull"]) < 1e-12
    assert abs(r_pos["sens"]["dlam_du"] - r_neg["sens"]["dlam_du"]) < 1e-12
    assert abs(r_pos["sens"]["dlam_dv"] - r_neg["sens"]["dlam_dv"]) < 1e-12
    assert np.allclose(r_pos["sens"]["dlam_dxi_r"], r_neg["sens"]["dlam_dxi_r"], atol=1e-12)
    assert np.allclose(r_pos["sens"]["dlam_dxi_t"], r_neg["sens"]["dlam_dxi_t"], atol=1e-12)
    # Also test grazing & P0 & P2 & P3-outside & hull fallback
    r_p0 = intersect_observation(5, 600.0, 50.0, K_test, X_test, cp_pos)
    assert r_p0["status"] == "P0", r_p0
    r_p3 = intersect_observation(5, 1100.0, 290.0, K_test, X_test, cp_pos)
    assert r_p3["status"] == "P3", r_p3
    # Grazing normal almost perpendicular to ray
    n_gz = _normalize_rows(np.cross(d_L, np.array([0.0, 1.0, 0.0])) + 0.05 * d_L)
    c_gz = o_L + 10.0 * d_L
    e1g = _normalize_rows(np.cross(n_gz, np.array([0.0, 1.0, 0.0])))
    e2g = _normalize_rows(np.cross(n_gz, e1g))
    win_gz = {
        "wi": 0, "start_frame": 0, "end_frame": 10, "anchor_frame": 5,
        "plane_c": c_gz[None, :], "plane_n": n_gz[None, :],
        "plane_U": np.stack((e1g, e2g), axis=1)[None, :, :],
        "hull_uv": h_sq, "hull_nverts": np.array([4]), "hull_valid": np.array([True]),
        "plane_patch_radius_m": np.array([4.0]), "plane_grp": np.array([1]),
    }
    cp_gz = transform_window_planes_to_frame(win_gz, T_id, T_id, planes_frame="anchor")
    r_gz = intersect_observation(5, 720.5, 240.25, K_test, X_test, cp_gz)
    assert r_gz["status"] == "P4", r_gz
    # P2 ambiguous double plane (0.05 m normal offset -> ~0.24 m depth gap <= AMBIGUITY_DEPTH_GAP_M)
    win_p2 = dict(
        win_pos,
        plane_c=np.vstack((c_orig, c_orig + 0.05 * n_orig)),
        plane_n=np.vstack((n_orig, -n_orig)),
        plane_U=np.concatenate((U_a, U_a), axis=0),
        hull_uv=np.concatenate((h_sq, h_sq), axis=0),
        hull_nverts=np.array([4, 4]),
        hull_valid=np.array([True, True]),
        plane_patch_radius_m=np.array([4.0, 4.0]),
        plane_grp=np.array([0, 0]),
    )
    cp_p2 = transform_window_planes_to_frame(win_p2, T_id, T_id, planes_frame="anchor")
    r_p2 = intersect_observation(5, 600.0, 290.0, K_test, X_test, cp_p2)
    assert r_p2["status"] == "P2" and r_p2["n_good"] == 2, r_p2
    # Larger offset (0.15 m -> ~0.73 m gap > 0.40 m): P1 clear by default, P2 if strict_multi_p2=True
    win_p2_far = dict(win_p2, plane_c=np.vstack((c_orig, c_orig + 0.15 * n_orig)))
    cp_p2_far = transform_window_planes_to_frame(win_p2_far, T_id, T_id, planes_frame="anchor")
    r_far_def = intersect_observation(5, 600.0, 290.0, K_test, X_test, cp_p2_far)
    r_far_str = intersect_observation(5, 600.0, 290.0, K_test, X_test, cp_p2_far, strict_multi_p2=True)
    assert r_far_def["status"] == "P1" and r_far_str["status"] == "P2", (r_far_def, r_far_str)
    # Verify hull fallback when hull_valid=False
    win_fb = dict(win_pos, hull_valid=np.array([False]), plane_patch_radius_m=np.array([4.0]))
    cp_fb = transform_window_planes_to_frame(win_fb, T_id, T_id, planes_frame="anchor")
    r_fb = intersect_observation(5, 600.0, 290.0, K_test, X_test, cp_fb)
    assert r_fb["status"] == "P1" and r_fb["hull_fallback"] is True, r_fb
    print("[PASS] 3. Normal sign-flip invariance & P0/P1/P2/P3/P4/fallback synthetic checks")

    # 4. Analytical vs central finite difference sensitivity verification (< 1e-6)
    fd_cases = [
        (600.0, 290.0, n_orig, b_orig),
        (720.5, 240.25, _normalize_rows(np.array([-0.98, 0.12, 0.14])), 14.5),
        (320.0, 210.0, _normalize_rows(np.array([-0.65, -0.75, 0.10])), 18.2),
    ]
    worst_abs = 0.0
    worst_rel = 0.0
    for (uu, vv, nn, bb) in fd_cases:
        chk = verify_sensitivities_fd(uu, vv, K_test, X_test, nn, bb)
        worst_abs = max(worst_abs, chk["max_abs_error"])
        worst_rel = max(worst_rel, chk["max_rel_error"])
        assert chk["max_abs_error"] < 1e-6, chk["abs_errors"]
        assert chk["max_rel_error"] < 1e-6, chk["rel_errors"]
    print(f"[PASS] 4. Analytic vs central FD sensitivities (max_abs={worst_abs:.3e}, max_rel={worst_rel:.3e})")

    # 5. Anchor vs world transform parity
    T_wa = np.eye(4, dtype=np.float64)
    T_wa[:3, :3] = _so3_exp(np.array([0.02, -0.03, 0.25]))
    T_wa[:3, 3] = np.array([50.0, 2.0, -0.5])
    T_wf = np.eye(4, dtype=np.float64)
    T_wf[:3, :3] = _so3_exp(np.array([-0.01, 0.02, 0.30]))
    T_wf[:3, 3] = np.array([54.0, 2.8, -0.4])
    c_w = (T_wa[:3, :3] @ c_orig + T_wa[:3, 3])[None, :]
    n_w = (T_wa[:3, :3] @ n_orig)[None, :]
    U_w = np.einsum("ij,mjk->mik", T_wa[:3, :3], U_a)
    win_w = dict(win_pos, plane_c=c_w, plane_n=n_w, U_w=U_w)
    win_w.pop("plane_U", None)
    cp_from_a = transform_window_planes_to_frame(win_pos, T_wf, T_wa, planes_frame="anchor")
    cp_from_w = transform_window_planes_to_frame(win_w, T_wf, planes_frame="world")
    assert np.allclose(cp_from_a["c_f"], cp_from_w["c_f"], atol=1e-12)
    assert np.allclose(cp_from_a["n_f"], cp_from_w["n_f"], atol=1e-12)
    assert np.allclose(cp_from_a["b_f"], cp_from_w["b_f"], atol=1e-12)
    assert np.allclose(cp_from_a["U_f"], cp_from_w["U_f"], atol=1e-12)
    print("[PASS] 5. Anchor-frame vs world-frame transform parity")

    # 6. Seq 04 smoke test (using load_seq_baseline_bundle, falling back cleanly if WindowSpec bug present)
    try:
        bundle = load_seq_baseline_bundle("04", load_patches=True)
        bundle_src = "load_seq_baseline_bundle('04')"
    except TypeError as exc:
        print(f"[WARN] load_seq_baseline_bundle('04') raised TypeError ({exc}); using read-only fallback loader")
        bundle = _load_seq04_bundle_fallback()
        bundle_src = "fallback_seq04_readonly"

    fids_test = np.array(
        [40] * 120 + [100] * 120 + [160] * 120 + [41] * 20,  # 41 is odd -> missing PGO pose!
        dtype=np.int64,
    )
    rng = np.random.default_rng(42)
    u_test = rng.uniform(50.0, 1170.0, size=len(fids_test))
    v_test = rng.uniform(140.0, 360.0, size=len(fids_test))

    t0 = time.perf_counter()
    batch = intersect_observations_batch(
        fids_test,
        u_test,
        v_test,
        bundle["K"],
        bundle["X_dt"],
        bundle["windows"],
        bundle["fid_to_pgo_pose"],
        planes_frame="world",
        lidar_dir=bundle["lidar_dir"],
        check_occlusion=True,
        compute_sens=True,
    )
    dt_s = time.perf_counter() - t0

    counts = {s: int(np.sum(batch["status"] == s)) for s in STATUS_CODES}
    odd_mask = fids_test == 41
    assert np.all(batch["pose_source"][odd_mask] == "missing")
    assert np.all(batch["status"][odd_mask] == "P0")
    p1_mask = batch["status"] == "P1"
    assert np.all(batch["valid"] == p1_mask)
    if np.any(p1_mask):
        assert np.all(np.isfinite(batch["lam"][p1_mask]))
        assert np.all(np.isfinite(batch["dlam_du"][p1_mask]))
        assert np.all(np.isfinite(batch["dlam_dxi_r"][p1_mask]))
        # Check residual n_f . P_L + b_f == 0
        res_plane = np.abs(np.einsum("ij,ij->i", batch["n_f"][p1_mask], batch["P_L"][p1_mask]) + batch["b_f"][p1_mask])
        assert float(np.max(res_plane)) < 1e-10
    p2_mask = batch["status"] == "P2"
    n_p2_same = int(np.sum(batch["same_surface_overlap"][p2_mask])) if np.any(p2_mask) else 0
    n_fb = int(np.sum(batch["hull_fallback"][batch["lam"] > 0]))
    print(
        f"[PASS] 6. Seq 04 smoke test ({bundle_src}, N={len(fids_test)}, {dt_s*1000:.1f} ms): "
        f"counts={counts}, P2_same_surf={n_p2_same}, hull_fallback={n_fb}, "
        f"P1_lam_med={float(np.nanmedian(batch['lam'][p1_mask])) if np.any(p1_mask) else float('nan'):.2f}m"
    )


if __name__ == "__main__":
    _run_self_tests()
