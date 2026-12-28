#!/usr/bin/env python3
"""SPADE-EXP-112 Agent A: LiDAR Edge & Image Edge Extraction Audit.

Strictly read-only on caches, raw KITTI data, src/, prior results/*, and prior scripts.
Produces:
  - <out_dir>/frame_inventory.csv
  - <out_dir>/edge_extraction_per_seq.csv

No figures, PNGs, PDFs, or plotting code.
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

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_p1_ablation_all11 import extract_dt_frames_angular
from exp112_common import (
    ALL_SEQS,
    DT_BORDER_PX,
    DT_BOX_ABS_Y,
    DT_BOX_MIN_Z,
    DT_BOX_X,
    DT_CANNY_HI,
    DT_CANNY_LO,
    DT_DIST_MASK,
    DT_GATE_PX,
    DT_IMG_BLUR_KSIZE,
    DT_IMG_BLUR_SIGMA,
    DT_MAP_BLUR_KSIZE,
    DT_MAP_BLUR_SIGMA,
    DT_MAX_ADJ_DEG,
    DT_MAX_PTS_PER_FRAME,
    DT_MIN_PTS_PER_FRAME,
    DT_N_KEYFRAMES,
    DT_RANGE_JUMP_M,
    DT_Z_ACTIVE_MIN,
    OUT_DIR,
    collect_dt_active,
    load_exp112_seq_data,
    load_kitti_times_s,
    reconstruct_legacy_dt_fids,
    write_csv_rows,
)

# Column order for CSV outputs
FRAME_INVENTORY_FIELDS: list[str] = [
    "seq",
    "dt_idx",
    "stored_meta_fid",
    "frame_id",
    "timestamp_s",
    "dt_since_prev_s",
    "dist_from_prev_m",
    "seg_id",
    "in_any_balm_window",
    "n_balm_windows",
    "colmap_registered",
    "img_W",
    "img_H",
    "n_raw_lidar",
    "n_raw_jumps",
    "n_ang_kept",
    "ang_kept_ratio",
    "n_box_kept",
    "n_extracted_edges",
    "n_proj_in_bounds_c3",
    "n_active_dt_c3",
    "n_active_dt_dt",
    "n_img_edge_px",
    "img_edge_density",
    "dt_blur_edge_zero_mean",
    "dt_blur_edge_zero_med",
    "dt_blur_edge_zero_p95",
    "depth_p10_m",
    "depth_p50_m",
    "depth_p90_m",
    "share_of_seq_active_c3",
    "n_img_edge_orient_h",
    "n_img_edge_orient_v",
    "n_img_edge_orient_d",
    "img_edge_h_frac",
    "img_edge_v_frac",
    "img_edge_d_frac",
    "max_grid4x4_share_active_c3",
    "grid4x4_entropy_norm_active_c3",
    "grid4x4_counts_active_c3",
    "max_grid4x4_share_img_edge",
    "grid4x4_entropy_norm_img_edge",
    "grid4x4_counts_img_edge",
]

PER_SEQ_FIELDS: list[str] = [
    "seq",
    "n_total_frames",
    "n_dt_frames",
    "cache_parity_pts_max_diff",
    "cache_parity_dt_max_diff",
    "cache_parity_count_match",
    "cache_parity_wh_ok",
    "cache_parity_fids_ok",
    "frame_id_meta_mismatch_count",
    "median_dt_s",
    "median_ds_m",
    "frac_colmap_registered",
    "frac_in_balm_window",
    "total_raw_lidar_pts",
    "total_raw_jumps",
    "total_ang_kept",
    "ang_kept_ratio",
    "total_box_kept",
    "total_extracted_edges",
    "total_proj_in_bounds_c3",
    "visibility_reject_ratio_c3",
    "total_active_dt_c3",
    "total_active_dt_dt",
    "total_img_edge_px",
    "mean_img_edge_density",
    "dt_blur_edge_zero_mean",
    "dt_blur_edge_zero_med",
    "dt_blur_edge_zero_p95",
    "depth_p10_m",
    "depth_p50_m",
    "depth_p90_m",
    "edges_per_frame_min",
    "edges_per_frame_med",
    "edges_per_frame_max",
    "max_frame_share_active_c3",
    "frame_active_gini",
    "max_grid4x4_share_active_c3",
    "grid4x4_entropy_norm",
    "max_grid4x4_share_img_edge",
    "grid4x4_entropy_norm_img_edge",
    "img_edge_h_frac",
    "img_edge_v_frac",
    "img_edge_d_frac",
    "raw_times_n_frames",
    "times_monotonic_ok",
    "edge_preproc_s",
    "dt_construct_s",
    "elapsed_s",
]

_FRAME_NON_NUMERIC_FIELDS = frozenset(
    {"seq", "grid4x4_counts_active_c3", "grid4x4_counts_img_edge"}
)
_PER_SEQ_NON_NUMERIC_FIELDS = frozenset({"seq"})


# ---------------------------------------------------------------------------
# Pure Metric Helpers (unit-tested directly)
# ---------------------------------------------------------------------------
def compute_gini(values: Sequence[float] | np.ndarray) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative values."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0.0):
        raise ValueError("compute_gini requires non-negative values")
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    xs = np.sort(arr)
    n = xs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = (2.0 * float(np.dot(idx, xs))) / (n * total) - (n + 1.0) / n
    return float(np.clip(g, 0.0, 1.0))


def compute_grid4x4_histogram(
    u: np.ndarray, v: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Bin 2D pixel coordinates (u, v) into a row-major 4x4 grid (length-16 int64)."""
    if width <= 0 or height <= 0 or len(u) == 0:
        return np.zeros(16, dtype=np.int64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    col = np.clip(np.floor(4.0 * u_arr / float(width)).astype(np.int64), 0, 3)
    row = np.clip(np.floor(4.0 * v_arr / float(height)).astype(np.int64), 0, 3)
    return np.bincount(row * 4 + col, minlength=16).astype(np.int64)


def compute_grid4x4_stats_from_counts(counts: np.ndarray) -> dict[str, Any]:
    """Return max cell share and normalized Shannon entropy (base 16) from length-16 counts."""
    c = np.asarray(counts, dtype=np.int64).ravel()
    if c.size != 16:
        raise ValueError(f"Expected 16 grid cells, got {c.size}")
    total = int(np.sum(c))
    if total <= 0:
        return {
            "counts": c,
            "total": 0,
            "max_share": 0.0,
            "entropy_norm": 0.0,
        }
    p = c.astype(np.float64) / float(total)
    p_nz = p[p > 0.0]
    h_nats = -float(np.sum(p_nz * np.log(p_nz)))
    h_norm = float(np.clip(h_nats / math.log(16.0), 0.0, 1.0))
    return {
        "counts": c,
        "total": total,
        "max_share": float(np.max(p)),
        "entropy_norm": h_norm,
    }


def compute_grid4x4_stats(
    u: np.ndarray, v: np.ndarray, width: int, height: int
) -> dict[str, Any]:
    """Compute 4x4 grid counts, max cell share, and normalized entropy for (u, v)."""
    counts = compute_grid4x4_histogram(u, v, width, height)
    return compute_grid4x4_stats_from_counts(counts)


def classify_edge_orientations(
    blur_gray: np.ndarray, edge_mask: np.ndarray
) -> dict[str, Any]:
    """Classify Canny edge pixels into H / V / D tangent orientations via Sobel (gx, gy).

    Because the image gradient (gx, gy) is perpendicular to the edge tangent (-gy, gx),
    the folded edge tangent angle from horizontal is:
        theta_deg = degrees(atan2(|gx|, |gy|)) in [0, 90]
    Sectors:
        H: theta_deg < 30.0   (tangent near horizontal; gradient near vertical)
        D: 30.0 <= theta_deg <= 60.0
        V: theta_deg > 60.0   (tangent near vertical; gradient near horizontal)
    Pixels with zero Sobel gradient magnitude are excluded from H/V/D counts.
    """
    gx = cv2.Sobel(blur_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_gray, cv2.CV_64F, 0, 1, ksize=3)
    mask = np.asarray(edge_mask, dtype=bool)
    gx_e = gx[mask]
    gy_e = gy[mask]
    if gx_e.size == 0:
        return {
            "n_h": 0,
            "n_v": 0,
            "n_d": 0,
            "n_zero_grad": 0,
            "h_frac": 0.0,
            "v_frac": 0.0,
            "d_frac": 0.0,
        }
    mag = np.hypot(gx_e, gy_e)
    nz = mag > 1e-12
    n_zero_grad = int(np.sum(~nz))
    gx_nz = np.abs(gx_e[nz])
    gy_nz = np.abs(gy_e[nz])
    theta_deg = np.degrees(np.arctan2(gx_nz, gy_nz))
    n_h = int(np.sum(theta_deg < 30.0))
    n_v = int(np.sum(theta_deg > 60.0))
    n_d = int(np.sum((theta_deg >= 30.0) & (theta_deg <= 60.0)))
    denom = max(n_h + n_v + n_d, 1)
    return {
        "n_h": n_h,
        "n_v": n_v,
        "n_d": n_d,
        "n_zero_grad": n_zero_grad,
        "h_frac": float(n_h / denom),
        "v_frac": float(n_v / denom),
        "d_frac": float(n_d / denom),
    }


def check_cache_parity(
    cached_dt_frames: list[dict[str, Any]],
    reextracted_dt_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare cached dt_frames against raw re-extracted frames from extract_dt_frames_angular.

    Also documents the `stored_meta_fid` mismatch caused by extract_all11_shared_cache.py:408
    looking up df.get("frame_id", df.get("fid", di)) when extract_dt_frames_angular stores "frame".
    """
    n_cached = len(cached_dt_frames)
    n_re = len(reextracted_dt_frames)
    count_match = n_cached == n_re
    n_cmp = min(n_cached, n_re)

    pts_max_diff = 0.0
    dt_max_diff = 0.0
    wh_ok = count_match
    fids_ok = count_match
    meta_mismatch_count = 0

    for i in range(n_cmp):
        cf = cached_dt_frames[i]
        rf = reextracted_dt_frames[i]
        real_fid = int(rf.get("frame", rf.get("frame_id", -1)))
        cached_real_fid = int(cf.get("frame", cf.get("frame_id", -1)))
        stored_meta_fid = int(cf.get("stored_meta_fid", cached_real_fid))
        if cached_real_fid != real_fid:
            fids_ok = False
        if stored_meta_fid != real_fid:
            meta_mismatch_count += 1
        if int(cf["W"]) != int(rf["W"]) or int(cf["H"]) != int(rf["H"]):
            wh_ok = False

        c_pts = np.asarray(cf["pts"], dtype=np.float64)
        r_pts = np.asarray(rf["pts"], dtype=np.float64)
        if c_pts.shape != r_pts.shape:
            pts_max_diff = float("inf")
        elif c_pts.size > 0:
            pts_max_diff = max(pts_max_diff, float(np.max(np.abs(c_pts - r_pts))))

        c_dt = np.asarray(cf["dt"], dtype=np.float32)
        r_dt = np.asarray(rf["dt"], dtype=np.float32)
        if c_dt.shape != r_dt.shape:
            dt_max_diff = float("inf")
        elif c_dt.size > 0:
            dt_max_diff = max(dt_max_diff, float(np.max(np.abs(c_dt - r_dt))))

    if not count_match:
        pts_max_diff = float("inf")
        dt_max_diff = float("inf")

    return {
        "cache_parity_count_match": int(count_match),
        "cache_parity_pts_max_diff": float(pts_max_diff),
        "cache_parity_dt_max_diff": float(dt_max_diff),
        "cache_parity_wh_ok": int(wh_ok),
        "cache_parity_fids_ok": int(fids_ok),
        "frame_id_meta_mismatch_count": int(meta_mismatch_count),
    }


def _find_seg_id(fid: int, boundaries: np.ndarray) -> int:
    b = np.asarray(boundaries, dtype=np.int64)
    n_segs = len(b) - 1
    if n_segs <= 0:
        return -1
    if fid < int(b[0]) or fid > int(b[-1]):
        return -1
    if fid == int(b[-1]):
        return n_segs - 1
    idx = int(np.searchsorted(b, fid, side="right")) - 1
    return int(np.clip(idx, 0, n_segs - 1))


def _validate_finite_rows(
    rows: list[dict[str, Any]],
    fields: list[str],
    non_numeric: frozenset[str],
    label: str,
) -> None:
    bad: list[str] = []
    for ri, row in enumerate(rows):
        for k in fields:
            if k in non_numeric:
                continue
            v = row.get(k)
            if v is None or not math.isfinite(float(v)):
                bad.append(f"{label}[{ri}].{k}={v!r}")
    if bad:
        raise ValueError(f"Non-finite values in {label}: {', '.join(bad[:10])}")


def _extract_frame_diagnostics(
    fids: list[int],
    lidar_dir: Path,
    img_dir: Path,
) -> tuple[list[dict[str, Any]], float, float]:
    """Re-run exact extraction per keyframe while recording intermediate counts and timings.

    Returns (per_frame_diag_list, edge_preproc_s, dt_construct_s).
    """
    cos_thresh = float(np.cos(np.deg2rad(DT_MAX_ADJ_DEG)))
    edge_preproc_s = 0.0
    dt_construct_s = 0.0
    out: list[dict[str, Any]] = []

    for f in fids:
        img_p = img_dir / f"{f:06d}.png"
        bin_p = lidar_dir / f"{f:06d}.bin"
        if not img_p.is_file() or not bin_p.is_file():
            continue

        # Image edge preprocessing timing (read + GaussianBlur + Canny)
        t_ep0 = time.perf_counter()
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        H, W = gray.shape
        blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
        edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
        t_ep1 = time.perf_counter()
        edge_preproc_s += t_ep1 - t_ep0

        # Distance transform construction timing (distanceTransform + blur)
        t_dt0 = time.perf_counter()
        dt_raw = cv2.distanceTransform(255 - edges, cv2.DIST_L2, DT_DIST_MASK).astype(np.float32)
        dt_map = cv2.GaussianBlur(dt_raw, DT_MAP_BLUR_KSIZE, DT_MAP_BLUR_SIGMA)
        t_dt1 = time.perf_counter()
        dt_construct_s += t_dt1 - t_dt0

        # LiDAR edge extraction timing (part of edge_preproc_s)
        t_lp0 = time.perf_counter()
        raw = np.fromfile(bin_p, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        n_raw_lidar = int(len(raw))
        rng = np.linalg.norm(raw, axis=1)
        valid_r = rng > 1e-3
        unit = np.zeros_like(raw)
        unit[valid_r] = raw[valid_r] / rng[valid_r, None]

        dr = np.abs(np.diff(rng))
        cos_ang = np.einsum("ij,ij->i", unit[:-1], unit[1:])
        raw_jump = (dr > DT_RANGE_JUMP_M) & valid_r[:-1] & valid_r[1:]
        ang_jump = raw_jump & (cos_ang >= cos_thresh)

        n_raw_jumps = int(np.sum(raw_jump))
        n_ang_kept = int(np.sum(ang_jump))

        jump_idx = np.flatnonzero(ang_jump)
        if len(jump_idx) == 0:
            edge_preproc_s += time.perf_counter() - t_lp0
            continue
        fg_idx = np.where(rng[jump_idx] < rng[jump_idx + 1], jump_idx, jump_idx + 1)
        fg_idx = np.unique(fg_idx)
        pts = raw[fg_idx]
        m = (
            (pts[:, 0] >= DT_BOX_X[0])
            & (pts[:, 0] <= DT_BOX_X[1])
            & (np.abs(pts[:, 1]) <= DT_BOX_ABS_Y)
            & (pts[:, 2] >= DT_BOX_MIN_Z)
        )
        pts = pts[m]
        n_box_kept = int(len(pts))
        if n_box_kept < DT_MIN_PTS_PER_FRAME:
            edge_preproc_s += time.perf_counter() - t_lp0
            continue
        if n_box_kept > DT_MAX_PTS_PER_FRAME:
            sub = np.linspace(0, n_box_kept - 1, DT_MAX_PTS_PER_FRAME).round().astype(int)
            pts = pts[sub]
        edge_preproc_s += time.perf_counter() - t_lp0

        # Non-pipeline audit measurements (outside edge_preproc_s / dt_construct_s)
        edge_mask = edges > 0
        ey, ex = np.nonzero(edge_mask)
        n_img_edge_px = int(len(ex))
        dt_edge_vals = dt_map[edge_mask].astype(np.float64)
        orient = classify_edge_orientations(blur, edge_mask)
        img_grid = compute_grid4x4_stats(ex, ey, W, H)

        out.append({
            "frame": int(f),
            "W": int(W),
            "H": int(H),
            "n_raw_lidar": n_raw_lidar,
            "n_raw_jumps": n_raw_jumps,
            "n_ang_kept": n_ang_kept,
            "n_box_kept": n_box_kept,
            "n_extracted_edges": int(len(pts)),
            "n_img_edge_px": n_img_edge_px,
            "img_edge_density": float(n_img_edge_px / max(W * H, 1)),
            "dt_edge_vals": dt_edge_vals,
            "orient": orient,
            "img_grid": img_grid,
        })

    return out, float(edge_preproc_s), float(dt_construct_s)


def _audit_sequence(seq: str) -> dict[str, Any]:
    t_seq0 = time.perf_counter()
    data = load_exp112_seq_data(seq)
    K = data["K"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    X_c3 = data["X_c3"]
    X_dt = data["X_dt"]
    T_glim = data["T_glim"]
    n_frames = int(data["n_frames"])
    boundaries = data["boundaries"]
    w2_specs = data["w2_specs"]
    col_reg = data["col_registered"]
    dt_frames = data["dt_frames"]
    expected_fids = reconstruct_legacy_dt_fids(n_frames, DT_N_KEYFRAMES)
    lidar_dir = data["lidar_dir"]
    img_dir = data["img_dir"]

    # Times audit
    times_s = load_kitti_times_s(seq)
    raw_times_n_frames = int(len(times_s))
    times_monotonic_ok = int(bool(len(times_s) <= 1 or np.all(np.diff(times_s) > 0.0)))

    # 1. Exact cache parity check against canonical extract_dt_frames_angular
    re_frames, _ = extract_dt_frames_angular(
        n_frames,
        lidar_dir,
        img_dir,
        n_keyframes=DT_N_KEYFRAMES,
        max_pts_per_frame=DT_MAX_PTS_PER_FRAME,
        max_adj_deg=DT_MAX_ADJ_DEG,
    )
    parity = check_cache_parity(dt_frames, re_frames)

    # 2. Instrumented intermediate counts & code-level timings
    diag_list, edge_preproc_s, dt_construct_s = _extract_frame_diagnostics(
        expected_fids, lidar_dir, img_dir
    )
    diag_by_fid = {int(d["frame"]): d for d in diag_list}

    # Precompute BALM window membership count per frame_id
    balm_win_count: dict[int, int] = {}
    for spec in w2_specs:
        for fid in spec.frame_ids:
            balm_win_count[int(fid)] = balm_win_count.get(int(fid), 0) + 1

    # Active DT sets at X_c3 and X_dt (exact mirror of solver active set)
    active_c3_list, total_active_c3 = collect_dt_active(
        X_c3, dt_frames, K, dt_gate_px=DT_GATE_PX, z_min=DT_Z_ACTIVE_MIN, border_px=DT_BORDER_PX
    )
    active_dt_list, total_active_dt = collect_dt_active(
        X_dt, dt_frames, K, dt_gate_px=DT_GATE_PX, z_min=DT_Z_ACTIVE_MIN, border_px=DT_BORDER_PX
    )
    active_c3_by_idx = {int(a["frame_list_idx"]): a for a in active_c3_list}
    active_dt_by_idx = {int(a["frame_list_idx"]): a for a in active_dt_list}

    R_c3, t_c3 = X_c3[:3, :3], X_c3[:3, 3]

    frame_rows: list[dict[str, Any]] = []
    dt_since_prev_list: list[float] = []
    dist_from_prev_list: list[float] = []
    active_counts_c3: list[int] = []
    pooled_dt_edge_vals: list[np.ndarray] = []
    pooled_depths_c3: list[np.ndarray] = []
    pooled_active_grid_counts = np.zeros(16, dtype=np.int64)
    pooled_img_grid_counts = np.zeros(16, dtype=np.int64)

    total_raw_lidar_pts = 0
    total_raw_jumps = 0
    total_ang_kept = 0
    total_box_kept = 0
    total_extracted_edges = 0
    total_proj_in_bounds_c3 = 0
    total_img_edge_px = 0
    total_orient_h = 0
    total_orient_v = 0
    total_orient_d = 0
    n_col_reg_dt = 0
    n_in_balm_dt = 0

    prev_fid: int | None = None
    prev_t_s: float | None = None
    prev_pos: np.ndarray | None = None

    for i, df in enumerate(dt_frames):
        fid = int(df["frame_id"])
        stored_meta_fid = int(df["stored_meta_fid"])
        W = int(df["W"])
        H = int(df["H"])
        pts = np.asarray(df["pts"], dtype=np.float64)

        diag = diag_by_fid.get(fid)
        if diag is None:
            raise RuntimeError(f"Seq {seq}: missing instrumented diagnostics for frame {fid}")

        t_s = float(times_s[fid]) if 0 <= fid < len(times_s) else 0.0
        pos = T_glim[fid, :3, 3] if 0 <= fid < len(T_glim) else np.zeros(3, dtype=np.float64)
        if prev_fid is None:
            dt_since_prev_s = 0.0
            dist_from_prev_m = 0.0
        else:
            dt_since_prev_s = float(t_s - prev_t_s) if prev_t_s is not None else 0.0
            dist_from_prev_m = float(np.linalg.norm(pos - prev_pos)) if prev_pos is not None else 0.0
            dt_since_prev_list.append(dt_since_prev_s)
            dist_from_prev_list.append(dist_from_prev_m)
        prev_fid = fid
        prev_t_s = t_s
        prev_pos = pos

        seg_id = _find_seg_id(fid, boundaries)
        n_balm_win = int(balm_win_count.get(fid, 0))
        in_balm = int(n_balm_win > 0)
        is_col_reg = int(bool(col_reg[fid])) if 0 <= fid < len(col_reg) else 0
        n_col_reg_dt += is_col_reg
        n_in_balm_dt += in_balm

        # Projection in-bounds count at X_c3 (prior to DT gate)
        pc_all = pts @ R_c3.T + t_c3
        ok_z = pc_all[:, 2] >= DT_Z_ACTIVE_MIN
        if np.any(ok_z):
            pc_ok = pc_all[ok_z]
            u_ok = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
            v_ok = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
            in_b = (
                (u_ok >= DT_BORDER_PX)
                & (u_ok < W - DT_BORDER_PX)
                & (v_ok >= DT_BORDER_PX)
                & (v_ok < H - DT_BORDER_PX)
            )
            n_proj_in_bounds_c3 = int(np.sum(in_b))
        else:
            n_proj_in_bounds_c3 = 0

        # Active DT points at X_c3 & X_dt
        act_c3 = active_c3_by_idx.get(i)
        if act_c3 is not None and len(act_c3["pts"]) > 0:
            pts_c3_act = np.asarray(act_c3["pts"], dtype=np.float64)
            pc_c3_act = pts_c3_act @ R_c3.T + t_c3
            u_act = fx * pc_c3_act[:, 0] / pc_c3_act[:, 2] + cx
            v_act = fy * pc_c3_act[:, 1] / pc_c3_act[:, 2] + cy
            depths_c3 = pc_c3_act[:, 2]
            n_act_c3 = int(len(pts_c3_act))
            d_p10, d_p50, d_p90 = [float(x) for x in np.percentile(depths_c3, [10, 50, 90])]
            pooled_depths_c3.append(depths_c3)
            act_grid = compute_grid4x4_stats(u_act, v_act, W, H)
        else:
            n_act_c3 = 0
            d_p10 = d_p50 = d_p90 = 0.0
            act_grid = compute_grid4x4_stats_from_counts(np.zeros(16, dtype=np.int64))

        act_dt = active_dt_by_idx.get(i)
        n_act_dt = int(len(act_dt["pts"])) if act_dt is not None else 0

        pooled_active_grid_counts += act_grid["counts"]
        pooled_img_grid_counts += diag["img_grid"]["counts"]
        active_counts_c3.append(n_act_c3)

        dt_edge_vals = diag["dt_edge_vals"]
        if dt_edge_vals.size > 0:
            dt_e_mean = float(np.mean(dt_edge_vals))
            dt_e_med = float(np.median(dt_edge_vals))
            dt_e_p95 = float(np.percentile(dt_edge_vals, 95))
            pooled_dt_edge_vals.append(dt_edge_vals)
        else:
            dt_e_mean = dt_e_med = dt_e_p95 = 0.0

        orient = diag["orient"]
        total_raw_lidar_pts += int(diag["n_raw_lidar"])
        total_raw_jumps += int(diag["n_raw_jumps"])
        total_ang_kept += int(diag["n_ang_kept"])
        total_box_kept += int(diag["n_box_kept"])
        total_extracted_edges += int(len(pts))
        total_proj_in_bounds_c3 += n_proj_in_bounds_c3
        total_img_edge_px += int(diag["n_img_edge_px"])
        total_orient_h += int(orient["n_h"])
        total_orient_v += int(orient["n_v"])
        total_orient_d += int(orient["n_d"])

        frame_rows.append({
            "seq": seq,
            "dt_idx": i,
            "stored_meta_fid": stored_meta_fid,
            "frame_id": fid,
            "timestamp_s": round(t_s, 6),
            "dt_since_prev_s": round(dt_since_prev_s, 6),
            "dist_from_prev_m": round(dist_from_prev_m, 4),
            "seg_id": seg_id,
            "in_any_balm_window": in_balm,
            "n_balm_windows": n_balm_win,
            "colmap_registered": is_col_reg,
            "img_W": W,
            "img_H": H,
            "n_raw_lidar": int(diag["n_raw_lidar"]),
            "n_raw_jumps": int(diag["n_raw_jumps"]),
            "n_ang_kept": int(diag["n_ang_kept"]),
            "ang_kept_ratio": round(float(diag["n_ang_kept"] / max(diag["n_raw_jumps"], 1)), 6),
            "n_box_kept": int(diag["n_box_kept"]),
            "n_extracted_edges": int(len(pts)),
            "n_proj_in_bounds_c3": n_proj_in_bounds_c3,
            "n_active_dt_c3": n_act_c3,
            "n_active_dt_dt": n_act_dt,
            "n_img_edge_px": int(diag["n_img_edge_px"]),
            "img_edge_density": round(float(diag["img_edge_density"]), 6),
            "dt_blur_edge_zero_mean": round(dt_e_mean, 6),
            "dt_blur_edge_zero_med": round(dt_e_med, 6),
            "dt_blur_edge_zero_p95": round(dt_e_p95, 6),
            "depth_p10_m": round(d_p10, 4),
            "depth_p50_m": round(d_p50, 4),
            "depth_p90_m": round(d_p90, 4),
            "share_of_seq_active_c3": round(float(n_act_c3 / max(total_active_c3, 1)), 6),
            "n_img_edge_orient_h": int(orient["n_h"]),
            "n_img_edge_orient_v": int(orient["n_v"]),
            "n_img_edge_orient_d": int(orient["n_d"]),
            "img_edge_h_frac": round(float(orient["h_frac"]), 6),
            "img_edge_v_frac": round(float(orient["v_frac"]), 6),
            "img_edge_d_frac": round(float(orient["d_frac"]), 6),
            "max_grid4x4_share_active_c3": round(float(act_grid["max_share"]), 6),
            "grid4x4_entropy_norm_active_c3": round(float(act_grid["entropy_norm"]), 6),
            "grid4x4_counts_active_c3": ";".join(str(int(c)) for c in act_grid["counts"]),
            "max_grid4x4_share_img_edge": round(float(diag["img_grid"]["max_share"]), 6),
            "grid4x4_entropy_norm_img_edge": round(float(diag["img_grid"]["entropy_norm"]), 6),
            "grid4x4_counts_img_edge": ";".join(str(int(c)) for c in diag["img_grid"]["counts"]),
        })

    # Sequence-level aggregates
    n_dt = len(dt_frames)
    all_dt_e = np.concatenate(pooled_dt_edge_vals) if pooled_dt_edge_vals else np.zeros(0, dtype=np.float64)
    if all_dt_e.size > 0:
        seq_dt_e_mean = float(np.mean(all_dt_e))
        seq_dt_e_med = float(np.median(all_dt_e))
        seq_dt_e_p95 = float(np.percentile(all_dt_e, 95))
    else:
        seq_dt_e_mean = seq_dt_e_med = seq_dt_e_p95 = 0.0

    all_depths = np.concatenate(pooled_depths_c3) if pooled_depths_c3 else np.zeros(0, dtype=np.float64)
    if all_depths.size > 0:
        seq_dp10, seq_dp50, seq_dp90 = [float(x) for x in np.percentile(all_depths, [10, 50, 90])]
    else:
        seq_dp10 = seq_dp50 = seq_dp90 = 0.0

    act_arr = np.asarray(active_counts_c3, dtype=np.float64)
    pooled_act_grid_stats = compute_grid4x4_stats_from_counts(pooled_active_grid_counts)
    pooled_img_grid_stats = compute_grid4x4_stats_from_counts(pooled_img_grid_counts)

    orient_total = max(total_orient_h + total_orient_v + total_orient_d, 1)
    elapsed_s = float(time.perf_counter() - t_seq0)

    per_seq_row = {
        "seq": seq,
        "n_total_frames": n_frames,
        "n_dt_frames": n_dt,
        "cache_parity_pts_max_diff": parity["cache_parity_pts_max_diff"],
        "cache_parity_dt_max_diff": parity["cache_parity_dt_max_diff"],
        "cache_parity_count_match": parity["cache_parity_count_match"],
        "cache_parity_wh_ok": parity["cache_parity_wh_ok"],
        "cache_parity_fids_ok": parity["cache_parity_fids_ok"],
        "frame_id_meta_mismatch_count": parity["frame_id_meta_mismatch_count"],
        "median_dt_s": round(float(np.median(dt_since_prev_list)), 6) if dt_since_prev_list else 0.0,
        "median_ds_m": round(float(np.median(dist_from_prev_list)), 4) if dist_from_prev_list else 0.0,
        "frac_colmap_registered": round(float(n_col_reg_dt / max(n_dt, 1)), 6),
        "frac_in_balm_window": round(float(n_in_balm_dt / max(n_dt, 1)), 6),
        "total_raw_lidar_pts": total_raw_lidar_pts,
        "total_raw_jumps": total_raw_jumps,
        "total_ang_kept": total_ang_kept,
        "ang_kept_ratio": round(float(total_ang_kept / max(total_raw_jumps, 1)), 6),
        "total_box_kept": total_box_kept,
        "total_extracted_edges": total_extracted_edges,
        "total_proj_in_bounds_c3": total_proj_in_bounds_c3,
        "visibility_reject_ratio_c3": round(
            float(1.0 - total_proj_in_bounds_c3 / max(total_extracted_edges, 1)), 6
        ),
        "total_active_dt_c3": int(total_active_c3),
        "total_active_dt_dt": int(total_active_dt),
        "total_img_edge_px": total_img_edge_px,
        "mean_img_edge_density": round(
            float(np.mean([r["img_edge_density"] for r in frame_rows])) if frame_rows else 0.0, 6
        ),
        "dt_blur_edge_zero_mean": round(seq_dt_e_mean, 6),
        "dt_blur_edge_zero_med": round(seq_dt_e_med, 6),
        "dt_blur_edge_zero_p95": round(seq_dt_e_p95, 6),
        "depth_p10_m": round(seq_dp10, 4),
        "depth_p50_m": round(seq_dp50, 4),
        "depth_p90_m": round(seq_dp90, 4),
        "edges_per_frame_min": int(np.min(act_arr)) if act_arr.size else 0,
        "edges_per_frame_med": round(float(np.median(act_arr)), 2) if act_arr.size else 0.0,
        "edges_per_frame_max": int(np.max(act_arr)) if act_arr.size else 0,
        "max_frame_share_active_c3": round(
            float(np.max(act_arr) / max(total_active_c3, 1)) if act_arr.size else 0.0, 6
        ),
        "frame_active_gini": round(compute_gini(act_arr), 6),
        "max_grid4x4_share_active_c3": round(float(pooled_act_grid_stats["max_share"]), 6),
        "grid4x4_entropy_norm": round(float(pooled_act_grid_stats["entropy_norm"]), 6),
        "max_grid4x4_share_img_edge": round(float(pooled_img_grid_stats["max_share"]), 6),
        "grid4x4_entropy_norm_img_edge": round(float(pooled_img_grid_stats["entropy_norm"]), 6),
        "img_edge_h_frac": round(float(total_orient_h / orient_total), 6),
        "img_edge_v_frac": round(float(total_orient_v / orient_total), 6),
        "img_edge_d_frac": round(float(total_orient_d / orient_total), 6),
        "raw_times_n_frames": raw_times_n_frames,
        "times_monotonic_ok": times_monotonic_ok,
        "edge_preproc_s": round(edge_preproc_s, 6),
        "dt_construct_s": round(dt_construct_s, 6),
        "elapsed_s": round(elapsed_s, 6),
    }

    return {
        "frame_rows": frame_rows,
        "per_seq_row": per_seq_row,
        "timings": {
            "edge_preproc_s": edge_preproc_s,
            "dt_construct_s": dt_construct_s,
            "total_s": elapsed_s,
        },
        "cache_parity_ok": bool(
            parity["cache_parity_count_match"]
            and parity["cache_parity_wh_ok"]
            and parity["cache_parity_fids_ok"]
            and parity["cache_parity_pts_max_diff"] == 0.0
            and parity["cache_parity_dt_max_diff"] == 0.0
        ),
    }


def run_edge_audit(
    seqs: Sequence[str] | None = None,
    *,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Run SPADE-EXP-112 LiDAR & image edge extraction audit over the requested sequences."""
    t0 = time.perf_counter()
    target_seqs = list(ALL_SEQS) if seqs is None else [f"{int(s):02d}" if s.isdigit() else s for s in seqs]
    out_path = Path(out_dir)

    all_frame_rows: list[dict[str, Any]] = []
    all_per_seq_rows: list[dict[str, Any]] = []
    per_seq_timings: dict[str, dict[str, float]] = {}
    edge_preproc_total = 0.0
    dt_construct_total = 0.0
    parity_all_ok = True

    for seq in target_seqs:
        res = _audit_sequence(seq)
        all_frame_rows.extend(res["frame_rows"])
        all_per_seq_rows.append(res["per_seq_row"])
        per_seq_timings[seq] = res["timings"]
        edge_preproc_total += res["timings"]["edge_preproc_s"]
        dt_construct_total += res["timings"]["dt_construct_s"]
        if not res["cache_parity_ok"]:
            parity_all_ok = False

    _validate_finite_rows(
        all_frame_rows, FRAME_INVENTORY_FIELDS, _FRAME_NON_NUMERIC_FIELDS, "frame_inventory"
    )
    _validate_finite_rows(
        all_per_seq_rows, PER_SEQ_FIELDS, _PER_SEQ_NON_NUMERIC_FIELDS, "edge_extraction_per_seq"
    )

    frame_csv = out_path / "frame_inventory.csv"
    seq_csv = out_path / "edge_extraction_per_seq.csv"
    write_csv_rows(frame_csv, FRAME_INVENTORY_FIELDS, all_frame_rows)
    write_csv_rows(seq_csv, PER_SEQ_FIELDS, all_per_seq_rows)

    total_s = float(time.perf_counter() - t0)
    return {
        "seqs": target_seqs,
        "edge_preproc_s": float(edge_preproc_total),
        "dt_construct_s": float(dt_construct_total),
        "total_s": total_s,
        "per_seq_timings": per_seq_timings,
        "cache_parity_all_ok": parity_all_ok,
        "finite_check_ok": True,
        "n_frame_rows": len(all_frame_rows),
        "n_seq_rows": len(all_per_seq_rows),
        "frame_inventory_csv": str(frame_csv),
        "edge_extraction_per_seq_csv": str(seq_csv),
        "per_seq_rows": all_per_seq_rows,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPADE-EXP-112 LiDAR & image edge extraction audit")
    p.add_argument(
        "--seqs",
        type=str,
        default=None,
        help="Comma-separated KITTI sequences (e.g. 00,01,04). Default: all 11.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for CSV artifacts.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()] if args.seqs else None
    summary = run_edge_audit(seqs=seqs, out_dir=args.out_dir)
    printable = {k: v for k, v in summary.items() if k != "per_seq_rows"}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
