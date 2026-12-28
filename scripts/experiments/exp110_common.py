#!/usr/bin/env python3
"""SPADE-EXP-110 shared constants, data contract, candidate preparation, and loader.

Strictly read-only on src/, prior results/*, and prior experiment scripts.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
GT is NEVER passed into any matcher, candidate preparation, or solver.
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

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE
from m3_ground_filter import filter_ground_correspondences

# ---------------------------------------------------------------------------
# Frozen Experiment Parameters (exact mirror of eval_c3_degguard_all11 / exp107)
# ---------------------------------------------------------------------------
METHODS: tuple[str, ...] = (
    "M0_LEGACY",
    "M1_GATE_FIRST",
    "M2_MIN_PERP",
    "M3_FINITE_PATCH",
    "M4_OBS_RAY",
)
CONDITIONS: tuple[str, ...] = ("E2_PGO_WIN", "E3_PGO_SEG")
LPT_SEQ_ORDER: tuple[str, ...] = ("00", "02", "08", "05", "09", "07", "06", "10", "03", "01", "04")

RADII: tuple[float, ...] = (3.0, 2.2, 1.5, 1.2, 1.0, 0.9)
MAX_PERP_GND: tuple[float, ...] = (1.50, 1.00, 0.40, 0.25, 0.18, 0.15)
MAX_PERP_WALL: tuple[float, ...] = (2.20, 1.20, 0.60, 0.40, 0.30, 0.25)
FINE_START_IT: int = 3
NORMAL_COS_THRESH: float = 0.866  # cos(30 deg)
RAY_COS_THRESH: float = 0.174     # cos(80 deg)
K_CAND: int = 8

F_SCALE: float = 0.10
EIG_THRESH: float = 1.0
ROT_EIG_THRESH: float = 10.0
MIN_CORRESPONDENCES: int = 20

OBS_RAY_MIN_VIEWS: int = 2
OBS_RAY_MAJ_THRESH: float = 0.5
ORIENT_RELIABLE_THRESH: float = 0.90
HULL_MIN_AREA: float = 1e-8

# Directories (large caches live strictly under SCRATCH, NOT in git)
SCRATCH = Path("/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch")
EXP106_CACHE = SCRATCH / "exp106_cache"
EXP107_CACHE = SCRATCH / "exp107_cache"
EXP108_CACHE = SCRATCH / "exp108_cache"
CACHE_DIR = SCRATCH / "exp110_cache"
OUT_DIR = ROOT / "results/exp110_plane_correspondence_20261228"
PYCOLMAP_ROOT = Path("/home/myungw00/PROJECT/pycolmap")
PATCH_HULL_BIN = CACHE_DIR / "exp110_patch_hull_cli"

CONFIG_VERSION: str = "exp110_v1"

SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Remaining_7": tuple(s for s in ALL_SEQS if s not in ("01", "02", "04", "06")),
}
TIE_T_CM: float = 0.01
TIE_R_DEG: float = 0.001

# Uniform rejection reason labels used across matchers
REJECTION_KEYS: tuple[str, ...] = (
    "no_cand_in_radius",
    "normal_or_ray_fail",
    "perp_gate_fail",
    "obs_ray_fail",
    "m3_ground_filter",
)


def get_config_dict() -> dict[str, Any]:
    return {
        "config_version": CONFIG_VERSION,
        "methods": list(METHODS),
        "radii": list(RADII),
        "max_perp_gnd": list(MAX_PERP_GND),
        "max_perp_wall": list(MAX_PERP_WALL),
        "fine_start_it": FINE_START_IT,
        "normal_cos_thresh": NORMAL_COS_THRESH,
        "ray_cos_thresh": RAY_COS_THRESH,
        "k_cand": K_CAND,
        "f_scale": F_SCALE,
        "eig_thresh": EIG_THRESH,
        "rot_eig_thresh": ROT_EIG_THRESH,
        "min_correspondences": MIN_CORRESPONDENCES,
        "obs_ray_min_views": OBS_RAY_MIN_VIEWS,
        "obs_ray_maj_thresh": OBS_RAY_MAJ_THRESH,
        "orient_reliable_thresh": ORIENT_RELIABLE_THRESH,
        "hull_min_area": HULL_MIN_AREA,
    }


def get_config_hash() -> str:
    payload = json.dumps(get_config_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def empty_match_stats(n_pts: int = 0) -> dict[str, Any]:
    return {
        "n_pts": int(n_pts),
        "n_in_rad": 0,
        "n_ang_ok": 0,
        "n_valid_any": 0,
        "n_pre_m3": 0,
        "n_m3_removed": 0,
        "n_final": 0,
        "n_hull_fallback": 0,
        "n_obs_ray_fallback": 0,
        "n_signed_ray_checks": 0,
        "n_unsigned_ray_checks": 0,
        "n_anchor_vs_obs_disagree": 0,
        "rejection_counts": {k: 0 for k in REJECTION_KEYS},
    }


def empty_match_result(n_pts: int = 0, stats: dict[str, Any] | None = None) -> dict[str, Any]:
    st = empty_match_stats(n_pts) if stats is None else stats
    return {
        "sel_pts": np.empty(0, dtype=np.int64),
        "sel_pln": np.empty(0, dtype=np.int64),
        "sel_pid": np.empty(0, dtype=np.int64),
        "sel_rank": np.empty(0, dtype=np.int32),
        "centroid_dist": np.empty(0, dtype=np.float64),
        "perp_dist": np.empty(0, dtype=np.float64),
        "patch_dist": np.empty(0, dtype=np.float64),
        "hull_dist": np.empty(0, dtype=np.float64),
        "normal_cos": np.empty(0, dtype=np.float64),
        "anchor_ray_cos": np.empty(0, dtype=np.float64),
        "obs_ray_score": np.empty(0, dtype=np.float64),
        "n_valid_cands": np.empty(0, dtype=np.int32),
        "stats": st,
    }


def prepare_window_candidates(
    item: dict[str, Any],
    X: np.ndarray,
    *,
    rad: float,
    mp_g: float,
    mp_w: float,
    is_fine: bool,
    k_cand: int = K_CAND,
    normal_cos_thresh: float = NORMAL_COS_THRESH,
    ray_cos_thresh: float = RAY_COS_THRESH,
    legacy_c3_fine_match: bool = True,
) -> dict[str, Any]:
    """Compute common centroid KD-Tree candidates and all geometric gates for one window.

    Strictly matches eval_c3_degguard_all11.py / exp107_common.py coordinate and gate rules.
    Uses only (plane_c, plane_n, plane_grp, tree, sfm_c, sfm_pid, sfm_n, sfm_has_n).
    """
    pc = np.asarray(item["sfm_c"], dtype=np.float64)
    n_pts = len(pc)
    plane_c = np.asarray(item["plane_c"], dtype=np.float64)
    plane_n = np.asarray(item["plane_n"], dtype=np.float64)
    plane_grp = np.asarray(item["plane_grp"], dtype=np.int64)
    n_planes = len(plane_c)
    tree = item.get("tree")
    if tree is None or n_pts == 0 or n_planes == 0:
        return {
            "empty": True,
            "n_pts": n_pts,
            "n_planes": n_planes,
            "k_eff": 0,
            "pl": np.empty((0, 3), dtype=np.float64),
            "R_lc": np.eye(3, dtype=np.float64),
            "t_lc": np.zeros(3, dtype=np.float64),
            "R_cl": np.eye(3, dtype=np.float64),
            "dists": np.empty((0, 0), dtype=np.float64),
            "nn": np.empty((0, 0), dtype=np.int64),
            "nn_safe": np.empty((0, 0), dtype=np.int64),
            "valid_cand": np.empty((0, 0), dtype=bool),
            "ndot": np.empty((0, 0), dtype=np.float64),
            "rdot": np.empty((0, 0), dtype=np.float64),
            "ang_ok": np.empty((0, 0), dtype=bool),
            "cand_c": np.empty((0, 0, 3), dtype=np.float64),
            "cand_n": np.empty((0, 0, 3), dtype=np.float64),
            "cand_g": np.empty((0, 0), dtype=np.int64),
            "perp_all": np.empty((0, 0), dtype=np.float64),
            "perp_ok": np.empty((0, 0), dtype=bool),
            "c_valid": np.empty((0, 0), dtype=bool),
            "has_n": np.empty(0, dtype=bool),
        }

    T_lc = np.linalg.inv(X)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X[:3, :3]

    pl = pc @ R_lc.T + t_lc
    k_eff = min(int(k_cand), n_planes)
    dists, nn = tree.query(pl, k=k_eff, distance_upper_bound=float(rad))
    if k_eff == 1:
        dists = dists[:, None]
        nn = nn[:, None]
    else:
        dists = np.asarray(dists, dtype=np.float64)
        nn = np.asarray(nn, dtype=np.int64)
    dists = np.asarray(dists, dtype=np.float64)
    nn = np.asarray(nn, dtype=np.int64)

    valid_cand = np.isfinite(dists) & (nn >= 0) & (nn < n_planes)
    nn_safe = np.where(valid_cand, nn, 0)

    sfm_n = np.asarray(item["sfm_n"], dtype=np.float64)
    has_n = np.asarray(item["sfm_has_n"], dtype=bool)
    n_sfm_l = sfm_n @ R_cl
    ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
    ray_l = ray_c @ R_cl

    cand_c = plane_c[nn_safe]
    cand_n = plane_n[nn_safe]
    cand_g = plane_grp[nn_safe]

    ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
    rdot = np.einsum("ni,nki->nk", ray_l, cand_n)

    if not is_fine:
        ang_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
    elif legacy_c3_fine_match:
        ang_ok = valid_cand & np.where(
            has_n[:, None],
            ndot >= normal_cos_thresh,
            rdot <= -ray_cos_thresh,
        )
    else:
        norm_pass = (~has_n[:, None]) | (ndot >= normal_cos_thresh)
        ang_ok = valid_cand & norm_pass & (rdot <= -ray_cos_thresh)

    perp_all = np.abs(np.einsum("nki,nki->nk", pl[:, None, :] - cand_c, cand_n))
    thresh_all = np.where(cand_g == 0, float(mp_g), float(mp_w))
    perp_ok = valid_cand & (perp_all <= thresh_all)
    c_valid = ang_ok & perp_ok

    return {
        "empty": False,
        "n_pts": n_pts,
        "n_planes": n_planes,
        "k_eff": k_eff,
        "pl": pl,
        "R_lc": R_lc,
        "t_lc": t_lc,
        "R_cl": R_cl,
        "dists": dists,
        "nn": nn,
        "nn_safe": nn_safe,
        "valid_cand": valid_cand,
        "ndot": ndot,
        "rdot": rdot,
        "ang_ok": ang_ok,
        "cand_c": cand_c,
        "cand_n": cand_n,
        "cand_g": cand_g,
        "perp_all": perp_all,
        "perp_ok": perp_ok,
        "c_valid": c_valid,
        "has_n": has_n,
    }


def apply_m3_ground_filter_if_needed(
    item: dict[str, Any],
    pl_m: np.ndarray,
    c_m: np.ndarray,
    g_m: np.ndarray,
    keep: np.ndarray,
    use_m3: bool,
) -> tuple[np.ndarray, int]:
    """Wrap shared M3 ground clutter filter identically to legacy C3."""
    if use_m3 and np.any(keep & (g_m == 0)):
        keep_out, m3_st = filter_ground_correspondences(
            pl_m,
            c_m,
            g_m,
            keep,
            raw_g_tree2d=item.get("raw_g_tree2d"),
            raw_g_xyz=item.get("raw_g_xyz"),
            raw_obs_tree2d=item.get("raw_obs_tree2d"),
            raw_obs_xyz=item.get("raw_obs_xyz"),
        )
        return keep_out, int(m3_st["n_gnd_removed"])
    return keep, 0


def pack_match_result(
    item: dict[str, Any],
    cand: dict[str, Any],
    sel_pts: np.ndarray,
    sel_rank: np.ndarray,
    *,
    keep_mask: np.ndarray,
    use_m3: bool,
    patch_dist_sel: np.ndarray | None = None,
    hull_dist_sel: np.ndarray | None = None,
    obs_ray_score_sel: np.ndarray | None = None,
    n_valid_cands_sel: np.ndarray | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact uniform matcher output dict after optional M3 ground filter."""
    n_pts = int(cand["n_pts"])
    st = empty_match_stats(n_pts) if stats is None else stats
    if len(sel_pts) == 0 or not np.any(keep_mask):
        st["n_final"] = 0
        return empty_match_result(n_pts, st)

    pl_m = cand["pl"][sel_pts]
    sel_pln_all = cand["nn"][sel_pts, sel_rank]
    c_m = item["plane_c"][sel_pln_all]
    g_m = item["plane_grp"][sel_pln_all]

    keep_after, n_m3_rem = apply_m3_ground_filter_if_needed(item, pl_m, c_m, g_m, keep_mask, use_m3)
    st["n_m3_removed"] = int(n_m3_rem)
    st["rejection_counts"]["m3_ground_filter"] = int(n_m3_rem)

    if not np.any(keep_after):
        st["n_final"] = 0
        return empty_match_result(n_pts, st)

    sp = sel_pts[keep_after].astype(np.int64)
    rk = sel_rank[keep_after].astype(np.int32)
    plidx = sel_pln_all[keep_after].astype(np.int64)
    pids = np.asarray(item["sfm_pid"], dtype=np.int64)[sp]
    cd = cand["dists"][sp, rk].astype(np.float64)
    pd = cand["perp_all"][sp, rk].astype(np.float64)
    nc = cand["ndot"][sp, rk].astype(np.float64)
    rc = cand["rdot"][sp, rk].astype(np.float64)
    nk = len(sp)

    ptd = (
        np.full(nk, np.nan, dtype=np.float64)
        if patch_dist_sel is None
        else np.asarray(patch_dist_sel[keep_after], dtype=np.float64)
    )
    hd = (
        np.full(nk, np.nan, dtype=np.float64)
        if hull_dist_sel is None
        else np.asarray(hull_dist_sel[keep_after], dtype=np.float64)
    )
    ors = (
        np.full(nk, np.nan, dtype=np.float64)
        if obs_ray_score_sel is None
        else np.asarray(obs_ray_score_sel[keep_after], dtype=np.float64)
    )
    nvc = (
        np.sum(cand["c_valid"][sp], axis=1).astype(np.int32)
        if n_valid_cands_sel is None
        else np.asarray(n_valid_cands_sel[keep_after], dtype=np.int32)
    )
    st["n_final"] = int(nk)
    return {
        "sel_pts": sp,
        "sel_pln": plidx,
        "sel_pid": pids,
        "sel_rank": rk,
        "centroid_dist": cd,
        "perp_dist": pd,
        "patch_dist": ptd,
        "hull_dist": hd,
        "normal_cos": nc,
        "anchor_ray_cos": rc,
        "obs_ray_score": ors,
        "n_valid_cands": nvc,
        "stats": st,
    }


def load_sequence_bundle(
    seq: str,
    cond: str = "E2_PGO_WIN",
    *,
    attach_patches: bool = True,
    attach_obs_rays: bool = True,
    attach_dt: bool = True,
) -> dict[str, Any]:
    """Load cached sequence inputs reusing ALL11 / EXP-106 / EXP-108 caches.

    Zero recomputation of GLIM, PyCOLMAP, BALM2, or PGO.
    """
    from diagnose_vp_line_feasibility import load_kitti_K2
    from eval_ground_clutter_filter import attach_anchor_raw_trees
    from eval_ground_prealign_all11 import estimate_ground_offset_prealign
    from eval_normal_c2f_calib import attach_sfm_normals
    from exp106_common import (
        classify_planes_in_frame,
        get_seq_w2_specs,
        load_or_build_seq_pgo,
        query_segment_planes_for_window,
    )
    from exp107_common import build_sfm_with_track_meta, compute_canonical_world_clusters
    from run_ba2_invdepth_calib import read_colmap_images_with_2d
    from run_exp106_calibration import _build_item, _load_dt_frames, _unpack_planes
    from spade_calib.calibration.segment_geometry import read_sparse_tracks
    from spade_calib.io.kitti import frame_id_from_name
    from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks

    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    s_ref = float(np.asarray(z_base["s_ref"]).item())
    alpha_k = np.asarray(z_base["alpha_k_per_seg"], dtype=np.float64)
    bounds = np.asarray(z_base["boundaries"], dtype=np.int64)
    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    X_he = np.asarray(z_base["X_he"], dtype=np.float64)
    X_gt = np.asarray(z_base["X_gt"], dtype=np.float64)
    K_dt = load_kitti_K2(seq) if attach_dt else None
    dt_frames = _load_dt_frames(z_base) if attach_dt else []

    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    T_pgo_arr = T_glim.copy()
    for f, T in pgo_lookup.items():
        if f < len(T_pgo_arr):
            T_pgo_arr[f] = T

    specs, by_seg = get_seq_w2_specs(bounds)
    sfm_dir = PYCOLMAP_ROOT / f"output_kitti{seq}_ov5/sparse/0"
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_s0 = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref)
    imgs_s0 = {frame_id_from_name(rec["name"]): rec for rec in norm_s0.images_2d.values()}
    sfm_s0, dedup_st, _ = build_sfm_with_track_meta(
        specs, imgs_s0, norm_s0.tracks, alpha_k, dedup_by_closest_anchor=True
    )

    is_seg = cond == "E3_PGO_SEG"
    z_pln = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    items: list[dict[str, Any]] = []
    win_idx_g = 0
    for sk in range(len(bounds) - 1):
        sw = by_seg[sk]
        if is_seg:
            seg_pw, seg_sup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}")
        for sp in sw:
            T_anc = pgo_lookup[sp.anchor_frame]
            if is_seg:
                pd, _ = query_segment_planes_for_window(
                    seg_pw, seg_sup, T_anc, max_anchor_dist_m=65.0, include_patch_radius=True
                )
            else:
                wpw, wsup = _unpack_planes(z_pln, f"{cond}_s{sk:02d}_w{sp.win_id:02d}")
                pd, _ = classify_planes_in_frame(wpw, T_anc, support_dict=wsup)
            items.append(_build_item(sp, pd, sfm_s0[win_idx_g]))
            win_idx_g += 1

    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals(items)

    # Track per-window patch & obs metadata before filtering active
    patch_meta: dict[str, Any] = {}
    obs_meta: dict[str, Any] = {}
    if attach_patches:
        from exp110_patch_cache import attach_patch_geometry

        patch_meta = attach_patch_geometry(seq, cond, items, pgo_lookup)
    if attach_obs_rays:
        from exp110_observation_cache import attach_observation_rays

        obs_meta = attach_observation_rays(seq, items)

    active = [it for it in items if it["tree"] is not None and len(it["sfm_c"]) > 0]
    cl_per_win, n_cl = compute_canonical_world_clusters(active, T_pgo_arr)
    X_pre, gnd_pre_meta = estimate_ground_offset_prealign(X_he, active)

    return {
        "seq": seq,
        "cond": cond,
        "s_ref": s_ref,
        "alpha_k": alpha_k,
        "bounds": bounds,
        "T_glim": T_glim,
        "T_pgo_arr": T_pgo_arr,
        "pgo_lookup": pgo_lookup,
        "X_he": X_he,
        "X_pre": X_pre,
        "X_gt": X_gt,
        "gnd_pre_meta": gnd_pre_meta,
        "K_dt": K_dt,
        "dt_frames": dt_frames,
        "specs": specs,
        "items_all": items,
        "active": active,
        "cl_per_win": cl_per_win,
        "n_clusters": n_cl,
        "dedup_stats": dedup_st,
        "patch_meta": patch_meta,
        "obs_meta": obs_meta,
    }


def get_matcher_registry() -> dict[str, Callable[..., dict[str, Any]]]:
    """Lazily return the exact matcher function mapping for all 5 methods."""
    from exp110_match_gate import match_window_m1_gate_first, match_window_m2_min_perp
    from exp110_match_legacy import match_window_m0_legacy
    from exp110_match_patch import match_window_m3_finite_patch
    from exp110_match_ray import match_window_m4_obs_ray

    return {
        "M0_LEGACY": match_window_m0_legacy,
        "M1_GATE_FIRST": match_window_m1_gate_first,
        "M2_MIN_PERP": match_window_m2_min_perp,
        "M3_FINITE_PATCH": match_window_m3_finite_patch,
        "M4_OBS_RAY": match_window_m4_obs_ray,
    }
