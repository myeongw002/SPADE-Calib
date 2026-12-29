#!/usr/bin/env python3
"""SPADE-EXP-113 Agent D: Disk-backed Streaming DT Frame-Scaling Benchmark.

Strictly read-only on src/, prior results/*, prior exp104..112 scripts, and raw caches.
Implements exact frozen active DT extraction & solver (eval_p1_ablation_all11.py /
exp112_common.py) with ZERO algorithm changes, using a contiguous float32 disk cache
(`os.pread` streaming, one frame hot in L3 cache at a time) + single-pass 6-perturbation
finite-difference Jacobian matching SciPy's `jac="2-point"` bit-for-bit.

Writes:
  - Per-sequence checkpoint JSON: EXP113_CACHE / "part_c" / f"seq_{seq}.json"
  - Per-frame streaming cache:    EXP113_CACHE / "dt_frames" / f"seq_{seq}/"
    (giant `dt_maps.bin` deleted after checkpoint write unless `--keep-dt-cache`)

GT is strictly post-hoc only (never passed into extraction, frame selection, or solver).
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
import csv
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import _compute_absolute_step
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp113_common import (
    ALL_SEQS,
    CONFIG_HASH,
    DEFAULT_ALL11_CACHE,
    DT_BORDER_PX,
    DT_BOX_ABS_Y,
    DT_BOX_MIN_Z,
    DT_BOX_X,
    DT_BUDGETS,
    DT_BUDGET_COUNTS,
    DT_CANNY_HI,
    DT_CANNY_LO,
    DT_DIFF_STEP,
    DT_DIST_MASK,
    DT_FTOL,
    DT_F_SCALE_PX,
    DT_GATE_PX,
    DT_IMG_BLUR_KSIZE,
    DT_IMG_BLUR_SIGMA,
    DT_MAP_BLUR_KSIZE,
    DT_MAP_BLUR_SIGMA,
    DT_MAX_ADJ_DEG,
    DT_MAX_NFEV,
    DT_MAX_PTS_PER_FRAME,
    DT_MIN_ACTIVE,
    DT_MIN_PTS_PER_FRAME,
    DT_OOB_Z_MIN,
    DT_OOB_Z_PENALTY_SCALE,
    DT_OUTER_ITERS,
    DT_RANGE_JUMP_M,
    DT_XTOL,
    DT_Z_ACTIVE_MIN,
    EXP111_CKPT_DIR,
    EXP112_OUT_DIR,
    EXP113_CACHE,
    KITTI_ROOT,
    eval_pose_vs_gt,
    file_stat_sig,
    load_kitti_times_s,
    load_seq_baseline_bundle,
    peak_rss_mib,
    reconstruct_legacy_dt_fids,
    write_json,
)

# Sequences for deep per-frame failure diagnostics
DIAG_SEQS: frozenset[str] = frozenset({"01", "02", "04", "08", "10"})
SEQ02_TARGET_FID: int = 4234
NESTED_BUDGET_TARGETS: tuple[tuple[str, int], ...] = (
    ("F24_nested", 24),
    ("F96_nested", 96),
    ("F384_nested", 384),
)
CACHE_FORMAT_VERSION: str = "exp113_dt_stream_v1"
EXTRACT_CHUNK_SIZE: int = 64
DIAG_TOP_K: int = 30

PART_C_CACHE_DIR = EXP113_CACHE / "part_c"
DT_FRAMES_CACHE_DIR = EXP113_CACHE / "dt_frames"


# ---------------------------------------------------------------------------
# Exact Read-Only Math Primitives (bit-exact mirror of exp112 / eval_p1)
# ---------------------------------------------------------------------------
def bilinear_sample_dt_exact(dt_map: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bit-exact mirror of eval_joint_3way_dt.bilinear_sample_dt."""
    H, W = dt_map.shape
    u_c = np.clip(u, 0.0, W - 1.001)
    v_c = np.clip(v, 0.0, H - 1.001)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0]
    v10 = dt_map[y0, x0 + 1]
    v01 = dt_map[y0 + 1, x0]
    v11 = dt_map[y0 + 1, x0 + 1]
    return (
        (1.0 - dx) * (1.0 - dy) * v00
        + dx * (1.0 - dy) * v10
        + (1.0 - dx) * dy * v01
        + dx * dy * v11
    )


def bilinear_sample_dt_and_grad(
    dt_map: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (val, dD_du, dD_dv) matching exp112_common.bilinear_sample_dt_and_grad."""
    H, W = dt_map.shape
    u_max = W - 1.001
    v_max = H - 1.001
    u_c = np.clip(u, 0.0, u_max)
    v_c = np.clip(v, 0.0, v_max)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0].astype(np.float64)
    v10 = dt_map[y0, x0 + 1].astype(np.float64)
    v01 = dt_map[y0 + 1, x0].astype(np.float64)
    v11 = dt_map[y0 + 1, x0 + 1].astype(np.float64)
    val = (
        (1.0 - dx) * (1.0 - dy) * v00
        + dx * (1.0 - dy) * v10
        + (1.0 - dx) * dy * v01
        + dx * dy * v11
    )
    d_du = (1.0 - dy) * (v10 - v00) + dy * (v11 - v01)
    d_dv = (1.0 - dx) * (v01 - v00) + dx * (v11 - v10)
    clamped_u = (u <= 0.0) | (u >= u_max)
    clamped_v = (v <= 0.0) | (v >= v_max)
    d_du = np.where(clamped_u, 0.0, d_du)
    d_dv = np.where(clamped_v, 0.0, d_dv)
    return val, d_du, d_dv


def _eval_frame_residual_oob(
    pts_b: np.ndarray,
    dt_map: np.ndarray,
    W_im: int,
    H_im: int,
    R: np.ndarray,
    t: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    dt_gate_px: float = DT_GATE_PX,
    f_scale_px: float = DT_F_SCALE_PX,
) -> np.ndarray:
    """Bit-exact mirror of solve_dt_refine_v2 inner residual with oob_penalty=True."""
    pc = pts_b @ R.T + t
    z_raw = pc[:, 2]
    zc = np.maximum(z_raw, DT_OOB_Z_MIN)
    u = fx * pc[:, 0] / zc + cx
    v = fy * pc[:, 1] / zc + cy
    d_in = bilinear_sample_dt_exact(dt_map, u, v)
    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
    dz_out = np.maximum(0.0, DT_OOB_Z_MIN - z_raw) * DT_OOB_Z_PENALTY_SCALE
    is_oob = (
        (z_raw < DT_OOB_Z_MIN)
        | (u < 0.0)
        | (u > W_im - 1.0)
        | (v < 0.0)
        | (v > H_im - 1.0)
    )
    val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
    return val / f_scale_px


# ---------------------------------------------------------------------------
# Frame Selection (strictly GT-free)
# ---------------------------------------------------------------------------
def build_nested_fids(base_fids: list[int], target_count: int) -> list[int]:
    """Keep exact `base_fids` and greedily bisect largest temporal frame-ID gaps."""
    selected = sorted(set(int(f) for f in base_fids))
    if len(selected) >= target_count:
        return selected
    while len(selected) < target_count:
        best_gap = -1
        best_idx = -1
        for i in range(len(selected) - 1):
            gap = selected[i + 1] - selected[i]
            if gap >= 2 and gap > best_gap:
                best_gap = gap
                best_idx = i
        if best_idx < 0:
            break
        a = selected[best_idx]
        b = selected[best_idx + 1]
        mid = (a + b) // 2
        if mid <= a or mid >= b:
            break
        selected.insert(best_idx + 1, mid)
    return selected


def build_budget_plan(
    n_total_frames: int,
    budgets: list[str],
    *,
    skip_nested: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct exact frame-ID sets for uniform & nested budgets (GT-free)."""
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    legacy_span = int(f_end - f_start)

    f24_fids = reconstruct_legacy_dt_fids(n_total_frames, 24)
    all_fids = list(range(n_total_frames))
    margin_head = list(range(0, f_start))
    margin_tail = list(range(f_end + 1, n_total_frames))

    plan: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for bname in budgets:
        if bname not in DT_BUDGET_COUNTS:
            raise ValueError(f"Unknown budget '{bname}'. Valid: {list(DT_BUDGETS)}")
        target = DT_BUDGET_COUNTS[bname]
        if target is None:
            fids = all_fids
            capped = False
            n_target = n_total_frames
        else:
            fids = reconstruct_legacy_dt_fids(n_total_frames, target)
            capped = bool(target > legacy_span)
            n_target = int(target)
        plan.append({
            "name": bname,
            "budget_type": "uniform",
            "target_count": n_target,
            "capped_by_seq_len": capped,
            "fids": fids,
            "is_alias_of": None,
        })
        seen_names.add(bname)

    if not skip_nested:
        prev_fids = f24_fids
        for nname, target in NESTED_BUDGET_TARGETS:
            base_equiv = nname.replace("_nested", "")
            if base_equiv not in seen_names:
                continue
            if nname == "F24_nested":
                nfids = list(f24_fids)
                alias_of = "F24" if "F24" in seen_names else None
            else:
                # Cap nested budget at legacy span [f_start, f_end] matching F48..F384
                eff_target = min(target, legacy_span + 1)
                nfids = build_nested_fids(prev_fids, eff_target)
                alias_of = None
            assert set(prev_fids).issubset(set(nfids)), f"Nesting violation for {nname}"
            prev_fids = nfids
            plan.append({
                "name": nname,
                "budget_type": "nested",
                "target_count": int(target),
                "capped_by_seq_len": bool(len(nfids) < target),
                "fids": nfids,
                "is_alias_of": alias_of,
            })

    bounds_info = {
        "n_total_frames": int(n_total_frames),
        "legacy_f_start": int(f_start),
        "legacy_f_end": int(f_end),
        "legacy_span": legacy_span,
        "margin_head_count": len(margin_head),
        "margin_tail_count": len(margin_tail),
        "margin_total_count": len(margin_head) + len(margin_tail),
        "margin_head_range": [margin_head[0], margin_head[-1]] if margin_head else None,
        "margin_tail_range": [margin_tail[0], margin_tail[-1]] if margin_tail else None,
    }
    return plan, bounds_info


def compute_spacing_stats(
    fids: list[int],
    times_s: np.ndarray,
    T_glim: np.ndarray,
) -> dict[str, Any]:
    """Compute true frame-ID, temporal, and spatial spacing metrics (GT-free)."""
    if len(fids) < 2:
        return {
            "n_fids": len(fids),
            "fid_min": int(fids[0]) if fids else None,
            "fid_max": int(fids[-1]) if fids else None,
            "fid_diff": None,
            "temporal_span_s": 0.0,
            "temporal_spacing_s": None,
            "path_length_m": 0.0,
            "spatial_spacing_m": None,
        }
    farr = np.asarray(fids, dtype=np.int64)
    dfid = np.diff(farr).astype(np.float64)

    valid_t = farr < len(times_s)
    if np.all(valid_t):
        ts = times_s[farr]
        dt = np.diff(ts)
        t_span = float(ts[-1] - ts[0])
        t_stats = {
            "mean": round(float(np.mean(dt)), 6),
            "median": round(float(np.median(dt)), 6),
            "min": round(float(np.min(dt)), 6),
            "max": round(float(np.max(dt)), 6),
            "std": round(float(np.std(dt)), 6),
        }
    else:
        t_span = 0.0
        t_stats = None

    valid_g = farr < len(T_glim)
    if np.all(valid_g):
        pos = T_glim[farr, :3, 3]
        ds = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        path_len = float(np.sum(ds))
        s_stats = {
            "mean": round(float(np.mean(ds)), 4),
            "median": round(float(np.median(ds)), 4),
            "min": round(float(np.min(ds)), 4),
            "max": round(float(np.max(ds)), 4),
            "std": round(float(np.std(ds)), 4),
        }
    else:
        path_len = 0.0
        s_stats = None

    return {
        "n_fids": len(fids),
        "fid_min": int(farr[0]),
        "fid_max": int(farr[-1]),
        "fid_diff": {
            "mean": round(float(np.mean(dfid)), 3),
            "median": round(float(np.median(dfid)), 3),
            "min": int(np.min(dfid)),
            "max": int(np.max(dfid)),
        },
        "temporal_span_s": round(t_span, 4),
        "temporal_spacing_s": t_stats,
        "path_length_m": round(path_len, 3),
        "spatial_spacing_m": s_stats,
    }


# ---------------------------------------------------------------------------
# Frozen Per-Frame Extraction & Disk-Backed Streaming Cache
# ---------------------------------------------------------------------------
def _extract_single_frame_worker(
    args: tuple[int, str, str, float],
) -> tuple[int, dict[str, Any], np.ndarray | None, bytes | None]:
    """Worker: exact mirror of eval_p1_ablation_all11.extract_dt_frames_angular body."""
    cv2.setNumThreads(1)
    fid, lidar_dir_str, img_dir_str, cos_thresh = args
    img_p = Path(img_dir_str) / f"{fid:06d}.png"
    bin_p = Path(lidar_dir_str) / f"{fid:06d}.bin"
    if not img_p.is_file() or not bin_p.is_file():
        return (
            fid,
            {
                "fid": fid,
                "valid": False,
                "reason": "missing_file",
                "H": 0,
                "W": 0,
                "n_pts": 0,
                "n_raw_jumps": 0,
                "n_ang_kept": 0,
            },
            None,
            None,
        )

    gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return (
            fid,
            {
                "fid": fid,
                "valid": False,
                "reason": "image_read_failed",
                "H": 0,
                "W": 0,
                "n_pts": 0,
                "n_raw_jumps": 0,
                "n_ang_kept": 0,
            },
            None,
            None,
        )
    H, W = int(gray.shape[0]), int(gray.shape[1])

    # Camera2 edge & DT map (exact frozen params)
    blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
    edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
    dt_map = cv2.distanceTransform(255 - edges, cv2.DIST_L2, DT_DIST_MASK).astype(np.float32)
    dt_map = cv2.GaussianBlur(dt_map, DT_MAP_BLUR_KSIZE, DT_MAP_BLUR_SIGMA)

    # LiDAR angular foreground jump edge extraction (exact frozen params)
    raw = np.fromfile(bin_p, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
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
        return (
            fid,
            {
                "fid": fid,
                "valid": False,
                "reason": "no_ang_jumps",
                "H": H,
                "W": W,
                "n_pts": 0,
                "n_raw_jumps": n_raw_jumps,
                "n_ang_kept": n_ang_kept,
            },
            None,
            None,
        )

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
    if len(pts) < DT_MIN_PTS_PER_FRAME:
        return (
            fid,
            {
                "fid": fid,
                "valid": False,
                "reason": "lt_min_pts",
                "H": H,
                "W": W,
                "n_pts": int(len(pts)),
                "n_raw_jumps": n_raw_jumps,
                "n_ang_kept": n_ang_kept,
            },
            None,
            None,
        )

    if len(pts) > DT_MAX_PTS_PER_FRAME:
        sub = np.linspace(0, len(pts) - 1, DT_MAX_PTS_PER_FRAME).round().astype(int)
        pts = pts[sub]

    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    dt_bytes = np.ascontiguousarray(dt_map, dtype=np.float32).tobytes()
    return (
        fid,
        {
            "fid": fid,
            "valid": True,
            "reason": "ok",
            "H": H,
            "W": W,
            "n_pts": int(len(pts_c)),
            "n_raw_jumps": n_raw_jumps,
            "n_ang_kept": n_ang_kept,
        },
        pts_c,
        dt_bytes,
    )


class StreamingDTFrameCache:
    """Disk-backed exact float32 DT map + float64 LiDAR edge-point cache."""

    def __init__(self, cache_dir: Path, meta: dict[str, Any], pts_data: np.ndarray) -> None:
        self.cache_dir = cache_dir
        self.meta = meta
        self.frames: dict[int, dict[str, Any]] = {
            int(k): v for k, v in meta["frames"].items()
        }
        self.pts_data = pts_data  # (M, 3) float64 — <= ~65 MB even for Seq 00 FALL
        self.dt_bin_path = cache_dir / "dt_maps.bin"
        self._fd: int | None = None

    def open_reader(self) -> None:
        if self._fd is None:
            self._fd = os.open(str(self.dt_bin_path), os.O_RDONLY)

    def close_reader(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "StreamingDTFrameCache":
        self.open_reader()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close_reader()

    def get_pts(self, fid: int) -> np.ndarray:
        rec = self.frames[fid]
        off = int(rec["pts_offset"])
        n = int(rec["n_pts"])
        return self.pts_data[off : off + n]

    def read_dt_map(self, fid: int) -> np.ndarray:
        assert self._fd is not None, "Call open_reader() before read_dt_map()"
        rec = self.frames[fid]
        off = int(rec["dt_offset_bytes"])
        nbytes = int(rec["dt_nbytes"])
        buf = os.pread(self._fd, nbytes, off)
        if len(buf) != nbytes:
            raise IOError(
                f"Short pread for fid={fid}: expected {nbytes}, got {len(buf)} at {off}"
            )
        return np.frombuffer(buf, dtype=np.float32).reshape(int(rec["H"]), int(rec["W"]))

    def disk_bytes(self) -> int:
        total = 0
        if self.cache_dir.is_dir():
            for p in self.cache_dir.iterdir():
                if p.is_file():
                    total += int(p.stat().st_size)
        return total

    def delete_dt_bin(self) -> int:
        self.close_reader()
        removed = 0
        if self.dt_bin_path.is_file():
            removed = int(self.dt_bin_path.stat().st_size)
            self.dt_bin_path.unlink()
        self.meta["dt_maps_deleted"] = True
        write_json(self.cache_dir / "meta.json", self.meta)
        return removed


def prepare_or_load_dt_cache(
    seq: str,
    needed_fids: list[int],
    n_total_frames: int,
    lidar_dir: Path,
    img_dir: Path,
    *,
    workers: int = 1,
) -> tuple[StreamingDTFrameCache, dict[str, float]]:
    """Build or incrementally extend disk-backed DT frame cache with exact float32 DT maps."""
    cache_dir = DT_FRAMES_CACHE_DIR / f"seq_{seq}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_p = cache_dir / "meta.json"
    pts_p = cache_dir / "pts_data.npy"
    dt_p = cache_dir / "dt_maps.bin"

    needed_sorted = sorted(set(int(f) for f in needed_fids))
    existing_meta: dict[str, Any] | None = None
    existing_pts: np.ndarray | None = None
    if meta_p.is_file() and pts_p.is_file() and dt_p.is_file():
        try:
            cand = json.loads(meta_p.read_text(encoding="utf-8"))
            if (
                cand.get("cache_format") == CACHE_FORMAT_VERSION
                and cand.get("config_hash") == CONFIG_HASH
                and not cand.get("dt_maps_deleted", False)
            ):
                existing_meta = cand
                existing_pts = np.load(pts_p)
        except Exception:
            existing_meta = None
            existing_pts = None

    if existing_meta is not None and existing_pts is not None:
        have_fids = {int(k) for k in existing_meta.get("frames", {}).keys()}
        missing_fids = [f for f in needed_sorted if f not in have_fids]
    else:
        have_fids = set()
        missing_fids = needed_sorted
        existing_meta = {
            "cache_format": CACHE_FORMAT_VERSION,
            "config_hash": CONFIG_HASH,
            "seq": seq,
            "n_total_frames": int(n_total_frames),
            "dt_maps_deleted": False,
            "frames": {},
            "total_extract_s": 0.0,
            "total_extracted_count": 0,
            "cold_extract_per_frame_s": 0.0,
        }
        existing_pts = np.empty((0, 3), dtype=np.float64)

    timings: dict[str, float] = {
        "cold_preprocess_s": 0.0,
        "warm_cache_load_s": 0.0,
        "n_newly_extracted": float(len(missing_fids)),
        "n_cache_reused": float(len(needed_sorted) - len(missing_fids)),
    }

    if missing_fids:
        t0 = time.perf_counter()
        cos_thresh = float(np.cos(np.deg2rad(DT_MAX_ADJ_DEG)))
        mode = "ab" if (have_fids and dt_p.is_file()) else "wb"
        dt_offset = int(dt_p.stat().st_size) if mode == "ab" else 0
        if mode == "wb":
            existing_meta["frames"] = {}
            existing_pts = np.empty((0, 3), dtype=np.float64)

        pts_chunks: list[np.ndarray] = [existing_pts] if len(existing_pts) else []
        pts_offset = int(len(existing_pts))
        lidar_str = str(lidar_dir)
        img_str = str(img_dir)

        with dt_p.open(mode) as dt_f:
            if workers > 1 and len(missing_fids) >= 8:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for c_start in range(0, len(missing_fids), EXTRACT_CHUNK_SIZE):
                        c_fids = missing_fids[c_start : c_start + EXTRACT_CHUNK_SIZE]
                        tasks = [(f, lidar_str, img_str, cos_thresh) for f in c_fids]
                        results = list(ex.map(_extract_single_frame_worker, tasks))
                        for fid, rec, pts_arr, dt_bytes in results:
                            if rec["valid"] and pts_arr is not None and dt_bytes is not None:
                                dt_f.write(dt_bytes)
                                rec["dt_offset_bytes"] = dt_offset
                                rec["dt_nbytes"] = len(dt_bytes)
                                rec["pts_offset"] = pts_offset
                                dt_offset += len(dt_bytes)
                                pts_offset += int(len(pts_arr))
                                pts_chunks.append(pts_arr)
                            else:
                                rec["dt_offset_bytes"] = -1
                                rec["dt_nbytes"] = 0
                                rec["pts_offset"] = -1
                            existing_meta["frames"][str(fid)] = rec
            else:
                for fid in missing_fids:
                    _, rec, pts_arr, dt_bytes = _extract_single_frame_worker(
                        (fid, lidar_str, img_str, cos_thresh)
                    )
                    if rec["valid"] and pts_arr is not None and dt_bytes is not None:
                        dt_f.write(dt_bytes)
                        rec["dt_offset_bytes"] = dt_offset
                        rec["dt_nbytes"] = len(dt_bytes)
                        rec["pts_offset"] = pts_offset
                        dt_offset += len(dt_bytes)
                        pts_offset += int(len(pts_arr))
                        pts_chunks.append(pts_arr)
                    else:
                        rec["dt_offset_bytes"] = -1
                        rec["dt_nbytes"] = 0
                        rec["pts_offset"] = -1
                    existing_meta["frames"][str(fid)] = rec

        all_pts = (
            np.vstack(pts_chunks).astype(np.float64, copy=False)
            if pts_chunks
            else np.empty((0, 3), dtype=np.float64)
        )
        np.save(pts_p, all_pts)
        cold_s = time.perf_counter() - t0
        existing_meta["total_extract_s"] = float(existing_meta.get("total_extract_s", 0.0)) + cold_s
        existing_meta["total_extracted_count"] = int(len(existing_meta["frames"]))
        existing_meta["cold_extract_per_frame_s"] = float(
            existing_meta["total_extract_s"] / max(existing_meta["total_extracted_count"], 1)
        )
        existing_meta["dt_maps_deleted"] = False
        write_json(meta_p, existing_meta)
        timings["cold_preprocess_s"] = cold_s
        return StreamingDTFrameCache(cache_dir, existing_meta, all_pts), timings

    # Warm cache hit
    t0 = time.perf_counter()
    assert existing_pts is not None
    timings["warm_cache_load_s"] = time.perf_counter() - t0
    return StreamingDTFrameCache(cache_dir, existing_meta, existing_pts), timings


# ---------------------------------------------------------------------------
# Streaming Exact DT Solver (records BOTH I1 and I2 in one 2-iter run)
# ---------------------------------------------------------------------------
def _collect_active_streaming(
    X: np.ndarray,
    valid_fids: list[int],
    cache: StreamingDTFrameCache,
    K: np.ndarray,
    *,
    dt_gate_px: float = DT_GATE_PX,
    z_min: float = DT_Z_ACTIVE_MIN,
    border_px: float = DT_BORDER_PX,
) -> tuple[list[dict[str, Any]], int]:
    """Exact mirror of solve_dt_refine_v2 active-set collection, streaming 1 frame at a time."""
    R_cur, t_cur = X[:3, :3], X[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    active: list[dict[str, Any]] = []
    n_tot = 0
    for fid in valid_fids:
        pts = cache.get_pts(fid)
        if len(pts) == 0:
            continue
        pc = pts @ R_cur.T + t_cur
        ok = pc[:, 2] >= z_min
        if not np.any(ok):
            continue
        idx_ok = np.flatnonzero(ok)
        pts_ok, pc_ok = pts[ok], pc[ok]
        u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
        v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
        rec = cache.frames[fid]
        W_im, H_im = int(rec["W"]), int(rec["H"])
        in_b = (
            (u >= border_px)
            & (u < W_im - border_px)
            & (v >= border_px)
            & (v < H_im - border_px)
        )
        if not np.any(in_b):
            continue
        idx_b = idx_ok[in_b]
        pts_b = pts_ok[in_b]
        dt_map = cache.read_dt_map(fid)
        d_vals = bilinear_sample_dt_exact(dt_map, u[in_b], v[in_b])
        keep = d_vals <= float(dt_gate_px)
        if np.any(keep):
            nk = int(np.sum(keep))
            active.append({
                "fid": int(fid),
                "orig_pt_idx": idx_b[keep].astype(np.int32),
                "pts": pts_b[keep],
                "W": W_im,
                "H": H_im,
            })
            n_tot += nk
    return active, n_tot


def _active_set_keys(active: list[dict[str, Any]]) -> np.ndarray:
    """Compact sorted unique int64 keys `(fid << 16) | orig_pt_idx` for exact Jaccard."""
    if not active:
        return np.empty(0, dtype=np.int64)
    parts = [
        (np.int64(a["fid"]) << 16) | a["orig_pt_idx"].astype(np.int64)
        for a in active
    ]
    return np.concatenate(parts)


def _jaccard_sorted_or_raw(k1: np.ndarray, k2: np.ndarray) -> float | None:
    if len(k1) == 0 and len(k2) == 0:
        return None
    u1 = np.unique(k1)
    u2 = np.unique(k2)
    inter = int(len(np.intersect1d(u1, u2, assume_unique=True)))
    union = int(len(u1) + len(u2) - inter)
    return float(inter / max(union, 1))


def solve_dt_refine_streaming(
    X_init: np.ndarray,
    valid_fids: list[int],
    cache: StreamingDTFrameCache,
    K: np.ndarray,
    X_gt: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bit-exact streaming mirror of solve_dt_refine_v2 recording BOTH I1 and I2.

    Uses SciPy's exact `_compute_absolute_step` for 2-point forward finite differences,
    evaluating all 6 perturbations in a SINGLE streaming pass over `dt_maps.bin` (1 frame
    hot in L3 cache at a time) so peak RSS stays tiny even on Seq 00 FALL.
    """
    X = X_init.copy()
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    outer_iters_out: list[dict[str, Any]] = []
    active_keys_per_iter: list[np.ndarray] = []

    for oit in range(DT_OUTER_ITERS):
        t_iter0 = time.perf_counter()
        X_before = X.copy()
        active, n_dt_tot = _collect_active_streaming(X, valid_fids, cache, K)
        ak = _active_set_keys(active)
        active_keys_per_iter.append(ak)

        if n_dt_tot < DT_MIN_ACTIVE:
            iter_s = time.perf_counter() - t_iter0
            outer_iters_out.append({
                "iter": oit,
                "label": f"I{oit + 1}",
                "n_dt_active": int(n_dt_tot),
                "n_valid_active_frames": len(active),
                "skipped_insufficient": True,
                "opt_success": False,
                "opt_status": None,
                "opt_message": f"n_dt_tot={n_dt_tot} < {DT_MIN_ACTIVE}",
                "accepted": False,
                "is_hard_discard": True,
                "nfev": 0,
                "njev": 0,
                "nfev_equiv": 0,
                "optimality": None,
                "cost_before": None,
                "prop_cost_after": None,
                "cost_after": None,
                "cost_drop_prop": None,
                "did_reduce_cost": False,
                "prop_dx": [0.0] * 6,
                "acc_dx": [0.0] * 6,
                "prop_dt_cm": 0.0,
                "prop_dr_deg": 0.0,
                "med_dt_px": None,
                "p90_dt_px": None,
                "oob_ratio": 0.0,
                "X_before_4x4": X_before.tolist(),
                "X_prop_4x4": X_before.tolist(),
                "X_after_4x4": X.tolist(),
                "eval_before": eval_pose_vs_gt(X_before, X_gt),
                "eval_prop": eval_pose_vs_gt(X_before, X_gt),
                "eval_after": eval_pose_vs_gt(X, X_gt),
                "dt_opt_s": round(iter_s, 4),
            })
            break

        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        # Frame offsets in flat residual vector
        offsets = np.empty(len(active) + 1, dtype=np.int64)
        offsets[0] = 0
        for ai, a in enumerate(active):
            offsets[ai + 1] = offsets[ai] + len(a["pts"])

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0] = w_dt * np.log1p(z)
            out[1] = w_dt / (1.0 + z)
            out[2] = -w_dt / ((1.0 + z) ** 2)
            return out

        last_cache: dict[str, Any] = {"xi_bytes": None, "f": None}

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            out_r = np.empty(n_dt_tot, dtype=np.float64)
            for ai, a in enumerate(active):
                dt_map = cache.read_dt_map(a["fid"])
                out_r[offsets[ai] : offsets[ai + 1]] = _eval_frame_residual_oob(
                    a["pts"], dt_map, a["W"], a["H"], R, t, fx, fy, cx, cy
                )
            last_cache["xi_bytes"] = np.ascontiguousarray(xi, dtype=np.float64).tobytes()
            last_cache["f"] = out_r
            return out_r

        def jac_2pt_streaming(xi: np.ndarray) -> np.ndarray:
            xi_arr = np.asarray(xi, dtype=np.float64)
            xi_bytes = np.ascontiguousarray(xi_arr).tobytes()
            have_f0 = last_cache["xi_bytes"] == xi_bytes and last_cache["f"] is not None
            f0_cached = last_cache["f"] if have_f0 else None

            # Use SciPy's exact _compute_absolute_step for bit-exact FD parity
            h = _compute_absolute_step(
                DT_DIFF_STEP, xi_arr, np.empty(n_dt_tot, dtype=np.float64), "2-point"
            )
            R_pert = []
            t_pert = []
            dx_arr = np.empty(6, dtype=np.float64)
            for j in range(6):
                xp = xi_arr.copy()
                xp[j] = xi_arr[j] + h[j]
                dx_arr[j] = xp[j] - xi_arr[j]
                R_pert.append(Rotation.from_rotvec(xp[:3]).as_matrix() @ R0)
                t_pert.append(t0 + xp[3:6])

            R_base = None if have_f0 else (Rotation.from_rotvec(xi_arr[:3]).as_matrix() @ R0)
            t_base = None if have_f0 else (t0 + xi_arr[3:6])
            # Match SciPy _dense_difference's Fortran-contiguous layout (J_transposed.T)
            # for exact 0.0 bit-for-bit SVD/TRF parity with jac="2-point".
            J_transposed = np.empty((6, n_dt_tot), dtype=np.float64)

            for ai, a in enumerate(active):
                s0 = int(offsets[ai])
                s1 = int(offsets[ai + 1])
                pts_b = a["pts"]
                W_im = a["W"]
                H_im = a["H"]
                dt_map = cache.read_dt_map(a["fid"])
                if have_f0:
                    f0_blk = f0_cached[s0:s1]
                else:
                    assert R_base is not None and t_base is not None
                    f0_blk = _eval_frame_residual_oob(
                        pts_b, dt_map, W_im, H_im, R_base, t_base, fx, fy, cx, cy
                    )
                for j in range(6):
                    fj = _eval_frame_residual_oob(
                        pts_b, dt_map, W_im, H_im, R_pert[j], t_pert[j], fx, fy, cx, cy
                    )
                    J_transposed[j, s0:s1] = (fj - f0_blk) / dx_arr[j]
            return J_transposed.T

        r0 = fun(np.zeros(6, dtype=np.float64))
        cost_before = float(0.5 * np.sum(loss_fn(r0 * r0)[0]))

        res = least_squares(
            fun,
            np.zeros(6, dtype=np.float64),
            jac=jac_2pt_streaming,
            method="trf",
            loss=loss_fn,
            x_scale="jac",
            max_nfev=DT_MAX_NFEV,
            ftol=DT_FTOL,
            xtol=DT_XTOL,
        )

        prop_cost_after = float(res.cost)
        opt_ok = bool(res.success) and bool(np.all(np.isfinite(res.x)))
        if np.all(np.isfinite(res.x)):
            X_prop = np.eye(4, dtype=np.float64)
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + res.x[3:6]
        else:
            X_prop = X_before.copy()
        if opt_ok:
            X = X_prop.copy()

        # Final median residual & OOB ratio (exact mirror of solve_dt_refine_v2)
        Rf, tf = X[:3, :3], X[:3, 3]
        dt_end = np.empty(n_dt_tot, dtype=np.float64)
        n_oob = 0
        for ai, a in enumerate(active):
            pc = a["pts"] @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(
                np.sum(
                    (pc[:, 2] < DT_OOB_Z_MIN)
                    | (u < 0.0)
                    | (u > a["W"] - 1.0)
                    | (v < 0.0)
                    | (v > a["H"] - 1.0)
                )
            )
            dt_map = cache.read_dt_map(a["fid"])
            dt_end[offsets[ai] : offsets[ai + 1]] = bilinear_sample_dt_exact(dt_map, u, v)

        med_px = float(np.median(dt_end))
        p90_px = float(np.percentile(dt_end, 90))
        oob_ratio = float(n_oob / max(n_dt_tot, 1))
        nfev_raw = int(res.nfev)
        njev_raw = int(res.njev) if res.njev is not None else 0
        iter_s = time.perf_counter() - t_iter0

        outer_iters_out.append({
            "iter": oit,
            "label": f"I{oit + 1}",
            "n_dt_active": int(n_dt_tot),
            "n_valid_active_frames": len(active),
            "skipped_insufficient": False,
            "opt_success": opt_ok,
            "opt_status": int(res.status),
            "opt_message": str(res.message),
            "accepted": opt_ok,
            "is_hard_discard": not opt_ok,
            "nfev": nfev_raw,
            "njev": njev_raw,
            "nfev_equiv": nfev_raw + 6 * njev_raw,
            "optimality": float(res.optimality),
            "cost_before": round(cost_before, 8),
            "prop_cost_after": round(prop_cost_after, 8),
            "cost_after": round(prop_cost_after if opt_ok else cost_before, 8),
            "cost_drop_prop": round(cost_before - prop_cost_after, 8),
            "did_reduce_cost": bool(prop_cost_after < cost_before),
            "prop_dx": [float(v) for v in res.x],
            "acc_dx": [float(v) for v in res.x] if opt_ok else [0.0] * 6,
            "prop_dt_cm": round(float(np.linalg.norm(res.x[3:6]) * 100.0), 6)
            if np.all(np.isfinite(res.x))
            else None,
            "prop_dr_deg": round(float(np.rad2deg(np.linalg.norm(res.x[:3]))), 6)
            if np.all(np.isfinite(res.x))
            else None,
            "med_dt_px": round(med_px, 4),
            "p90_dt_px": round(p90_px, 4),
            "oob_ratio": round(oob_ratio, 6),
            "X_before_4x4": X_before.tolist(),
            "X_prop_4x4": X_prop.tolist(),
            "X_after_4x4": X.tolist(),
            "eval_before": eval_pose_vs_gt(X_before, X_gt),
            "eval_prop": eval_pose_vs_gt(X_prop, X_gt),
            "eval_after": eval_pose_vs_gt(X, X_gt),
            "dt_opt_s": round(iter_s, 4),
        })

    jaccard_i1_i2 = (
        _jaccard_sorted_or_raw(active_keys_per_iter[0], active_keys_per_iter[1])
        if len(active_keys_per_iter) >= 2
        else None
    )
    dt_i1_s = float(outer_iters_out[0]["dt_opt_s"]) if len(outer_iters_out) >= 1 else 0.0
    dt_i2_s = float(outer_iters_out[1]["dt_opt_s"]) if len(outer_iters_out) >= 2 else 0.0

    # Ensure I1 and I2 records always exist cleanly
    i1_rec = outer_iters_out[0] if len(outer_iters_out) >= 1 else None
    i2_rec = outer_iters_out[1] if len(outer_iters_out) >= 2 else None

    return X, {
        "I1": i1_rec,
        "I2": i2_rec,
        "i1_i2_active_jaccard": round(jaccard_i1_i2, 6) if jaccard_i1_i2 is not None else None,
        "dt_opt_i1_s": round(dt_i1_s, 4),
        "dt_opt_i2_s": round(dt_i2_s, 4),
        "dt_opt_total_s": round(dt_i1_s + dt_i2_s, 4),
        "final_eval": eval_pose_vs_gt(X, X_gt),
    }


# ---------------------------------------------------------------------------
# Deep Failure Sequence Per-Frame Diagnostics (Streaming Analytic J/H/g)
# ---------------------------------------------------------------------------
def compute_per_frame_diag_streaming(
    X_eval: np.ndarray,
    valid_fids: list[int],
    cache: StreamingDTFrameCache,
    K: np.ndarray,
    *,
    pose_label: str,
    keep_all_limit: int = 400,
    track_fid: int | None = None,
) -> dict[str, Any]:
    """Compute exact per-frame (edges, active, H_yy, g_y, lin_infl_ty_cm, depth_med).

    Streams 1 frame at a time via `os.pread`, accumulating exact 6x6 Hessian & 6-vec
    gradient matching exp112_calib_and_failures.py.
    """
    R0 = X_eval[:3, :3]
    t0 = X_eval[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    inv_fs = 1.0 / DT_F_SCALE_PX

    active, n_tot = _collect_active_streaming(X_eval, valid_fids, cache, K)
    if n_tot == 0:
        return {
            "pose_label": pose_label,
            "n_tot_active": 0,
            "n_valid_active_frames": 0,
            "cost": 0.0,
            "H_yy_total": 0.0,
            "g_y_total": 0.0,
            "abs_g_y_frame_sum": 0.0,
            "gn_step_ty_cm": 0.0,
            "H_eigvals": [0.0] * 6,
            "frames_truncated": False,
            "frames": [],
            "tracked_fid_info": None,
        }

    w_dt = 1.0 / n_tot
    H_total = np.zeros((6, 6), dtype=np.float64)
    g_total = np.zeros(6, dtype=np.float64)
    cost_sum = 0.0
    per_frame_raw: list[dict[str, Any]] = []

    for a in active:
        fid = int(a["fid"])
        pts_b = a["pts"]
        W_im = float(a["W"])
        H_im = float(a["H"])
        dt_map = cache.read_dt_map(fid)

        Rp = pts_b @ R0.T
        pc = Rp + t0
        x, y, z_raw = pc[:, 0], pc[:, 1], pc[:, 2]
        zc = np.maximum(z_raw, DT_OOB_Z_MIN)
        z_clamped = z_raw < DT_OOB_Z_MIN
        inv_z = 1.0 / zc
        u = fx * x * inv_z + cx
        v = fy * y * inv_z + cy

        d_in, dD_du, dD_dv = bilinear_sample_dt_and_grad(dt_map, u, v)
        dx_lo = u < 0.0
        dx_hi = u > (W_im - 1.0)
        dy_lo = v < 0.0
        dy_hi = v > (H_im - 1.0)
        dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
        dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
        dz_out = np.maximum(0.0, DT_OOB_Z_MIN - z_raw) * DT_OOB_Z_PENALTY_SCALE
        is_oob = (z_raw < DT_OOB_Z_MIN) | dx_lo | dx_hi | dy_lo | dy_hi
        hyp = np.hypot(dx_out, dy_out)
        hyp_safe = np.where(hyp > 1e-12, hyp, 1.0)
        r_raw = np.where(is_oob, DT_GATE_PX + hyp + dz_out, d_in)
        r_scaled = r_raw * inv_fs
        z_sq = r_scaled * r_scaled
        w_irls = w_dt / (1.0 + z_sq)
        cost_sum += float(np.sum(np.log1p(z_sq)))

        du_dx = fx * inv_z
        du_dz = np.where(z_clamped, 0.0, -fx * x * inv_z * inv_z)
        dv_dy = fy * inv_z
        dv_dz = np.where(z_clamped, 0.0, -fy * y * inv_z * inv_z)
        dh_du = np.where(dx_lo, -dx_out / hyp_safe, np.where(dx_hi, dx_out / hyp_safe, 0.0))
        dh_dv = np.where(dy_lo, -dy_out / hyp_safe, np.where(dy_hi, dy_out / hyp_safe, 0.0))
        dval_du = np.where(is_oob, dh_du, dD_du)
        dval_dv = np.where(is_oob, dh_dv, dD_dv)
        dval_dz_direct = np.where(z_raw < DT_OOB_Z_MIN, -DT_OOB_Z_PENALTY_SCALE, 0.0)

        gx = dval_du * du_dx
        gy = dval_dv * dv_dy
        gz = dval_du * du_dz + dval_dv * dv_dz + dval_dz_direct
        g_pc = np.stack([gx, gy, gz], axis=1)
        J_r = np.cross(Rp, g_pc)  # Jl(0) == I
        J_blk = np.hstack([J_r, g_pc]) * inv_fs

        g_f = np.sum(J_blk * (w_irls * r_scaled)[:, None], axis=0)
        H_f = (J_blk * w_irls[:, None]).T @ J_blk
        H_f = 0.5 * (H_f + H_f.T)

        H_total += H_f
        g_total += g_f

        per_frame_raw.append({
            "fid": fid,
            "edges": int(cache.frames[fid]["n_pts"]),
            "active": int(len(pts_b)),
            "H_yy": float(H_f[4, 4]),
            "g_y": float(g_f[4]),
            "g_vec": g_f,
            "depth_med": round(float(np.median(z_raw)), 4),
            "dt_med_px": round(float(np.median(r_raw)), 4),
        })

    H_total = 0.5 * (H_total + H_total.T)
    H_inv = np.linalg.pinv(H_total, rcond=1e-10)
    H_eigs = np.linalg.eigvalsh(H_total).tolist()
    gn_step = -H_inv @ g_total
    H_yy_tot = float(H_total[4, 4])
    g_y_tot = float(g_total[4])
    abs_gy_sum = float(sum(abs(r["g_y"]) for r in per_frame_raw))

    rows: list[dict[str, Any]] = []
    for r in per_frame_raw:
        infl = H_inv @ r["g_vec"]
        rows.append({
            "fid": r["fid"],
            "edges": r["edges"],
            "active": r["active"],
            "H_yy": round(r["H_yy"], 8),
            "g_y": round(r["g_y"], 8),
            "H_yy_share": round(r["H_yy"] / H_yy_tot, 6) if abs(H_yy_tot) > 1e-15 else 0.0,
            "g_y_abs_share": round(abs(r["g_y"]) / abs_gy_sum, 6) if abs_gy_sum > 1e-15 else 0.0,
            "lin_infl_ty_cm": round(float(infl[4] * 100.0), 6),
            "depth_med": r["depth_med"],
            "dt_med_px": r["dt_med_px"],
            "is_fid_004234": bool(r["fid"] == SEQ02_TARGET_FID),
        })

    # Rank by |lin_infl_ty_cm| descending (1 = most influential)
    order = sorted(range(len(rows)), key=lambda i: abs(rows[i]["lin_infl_ty_cm"]), reverse=True)
    for rank, idx in enumerate(order, start=1):
        rows[idx]["infl_rank"] = rank

    tracked_info = None
    if track_fid is not None:
        for r in rows:
            if r["fid"] == track_fid:
                tracked_info = dict(r)
                break

    if len(rows) <= keep_all_limit:
        out_rows = rows
        truncated = False
    else:
        keep_ids: set[int] = set()
        for r in sorted(rows, key=lambda x: abs(x["lin_infl_ty_cm"]), reverse=True)[:DIAG_TOP_K]:
            keep_ids.add(r["fid"])
        for r in sorted(rows, key=lambda x: x["H_yy"], reverse=True)[:DIAG_TOP_K]:
            keep_ids.add(r["fid"])
        for r in sorted(rows, key=lambda x: abs(x["g_y"]), reverse=True)[:DIAG_TOP_K]:
            keep_ids.add(r["fid"])
        if track_fid is not None:
            keep_ids.add(track_fid)
        out_rows = [r for r in rows if r["fid"] in keep_ids]
        truncated = True

    return {
        "pose_label": pose_label,
        "n_tot_active": int(n_tot),
        "n_valid_active_frames": len(active),
        "cost": round(float(0.5 * w_dt * cost_sum), 8),
        "H_yy_total": round(H_yy_tot, 8),
        "g_y_total": round(g_y_tot, 8),
        "abs_g_y_frame_sum": round(abs_gy_sum, 8),
        "gn_step_ty_cm": round(float(gn_step[4] * 100.0), 6),
        "H_eigvals": [round(float(v), 8) for v in H_eigs],
        "frames_truncated": truncated,
        "n_frames_stored": len(out_rows),
        "frames": out_rows,
        "tracked_fid_info": tracked_info,
    }


# ---------------------------------------------------------------------------
# Read-Only Parity Check Against EXP-112 Trace CSV
# ---------------------------------------------------------------------------
def load_exp112_f24_ref(seq: str) -> dict[str, dict[str, float]]:
    csv_p = EXP112_OUT_DIR / "dt_iteration_trace.csv"
    out: dict[str, dict[str, float]] = {}
    if not csv_p.is_file():
        return out
    with csv_p.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row.get("seq") == seq
                and row.get("cond") == "E2_PGO_WIN"
                and row.get("variant") == "M0_LEGACY_R0_BASELINE"
            ):
                label = "I1" if row.get("outer_iter") == "0" else "I2"
                out[label] = {
                    "n_dt_active": int(row["n_dt_active"]),
                    "t_cm": float(row["after_t_cm"]),
                    "r_deg": float(row["after_r_deg"]),
                    "tx_cm": float(row["after_tx_cm"]),
                    "ty_cm": float(row["after_ty_cm"]),
                    "tz_cm": float(row["after_tz_cm"]),
                    "med_dt_px": float(row["dt_res_med_px"]),
                    "opt_status": int(row["opt_status"]),
                    "nfev": int(row["nfev"]),
                    "njev": int(row["njev"]),
                }
    return out


def compute_f24_parity(seq: str, f24_res: dict[str, Any]) -> dict[str, Any]:
    ref = load_exp112_f24_ref(seq)
    if not ref:
        return {"available": False}
    out: dict[str, Any] = {"available": True}
    all_ok = True
    for label in ("I1", "I2"):
        r = ref.get(label)
        cur = f24_res.get(label)
        if not r or not cur or cur.get("skipped_insufficient"):
            out[label] = {"matched": False}
            all_ok = False
            continue
        ev = cur["eval_after"]
        dt_cm_diff = abs(float(ev["t_cm"]) - r["t_cm"])
        dr_deg_diff = abs(float(ev["r_deg"]) - r["r_deg"])
        n_diff = int(cur["n_dt_active"]) - r["n_dt_active"]
        ok = (dt_cm_diff < 1e-4) and (dr_deg_diff < 1e-5) and (n_diff == 0)
        if not ok:
            all_ok = False
        out[label] = {
            "ref_t_cm": r["t_cm"],
            "cur_t_cm": round(float(ev["t_cm"]), 6),
            "abs_diff_t_cm": round(dt_cm_diff, 8),
            "ref_r_deg": r["r_deg"],
            "cur_r_deg": round(float(ev["r_deg"]), 6),
            "abs_diff_r_deg": round(dr_deg_diff, 8),
            "ref_n_dt": r["n_dt_active"],
            "cur_n_dt": int(cur["n_dt_active"]),
            "diff_n_dt": n_diff,
            "ref_status": r["opt_status"],
            "cur_status": int(cur["opt_status"]),
            "ref_nfev_njev": [r["nfev"], r["njev"]],
            "cur_nfev_njev": [int(cur["nfev"]), int(cur["njev"])],
            "matched": ok,
        }
    out["all_ok"] = all_ok
    return out


# ---------------------------------------------------------------------------
# Per-Sequence Runner
# ---------------------------------------------------------------------------
def _load_dt_seq_inputs(seq: str) -> dict[str, Any]:
    """Load sequence inputs via exp113_common.load_seq_baseline_bundle.

    Falls back to identical read-only cache/checkpoint files if the shared loader
    hits a known WindowSpec subscriptability bug (without modifying exp113_common.py).
    """
    try:
        return load_seq_baseline_bundle(seq, load_patches=False, load_sfm_cache=False)
    except TypeError as exc:
        if "WindowSpec" not in str(exc):
            raise
        z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        ckpt = json.loads(
            (EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json").read_text(
                encoding="utf-8"
            )
        )
        T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
        return {
            "seq": seq,
            "K": np.asarray(z_base["K"], dtype=np.float64),
            "X_c3": np.asarray(ckpt["X_c3_4x4"], dtype=np.float64),
            "X_gt": np.asarray(z_base["X_gt"], dtype=np.float64),
            "T_glim": T_glim,
            "n_frames": len(T_glim),
            "lidar_dir": KITTI_ROOT / f"data_odometry_velodyne/sequences/{seq}/velodyne",
            "img_dir": KITTI_ROOT / f"data_odometry_color/sequences/{seq}/image_2",
            "times_path": KITTI_ROOT / f"data_odometry_calib/sequences/{seq}/times.txt",
        }


def is_seq_checkpoint_reusable(
    ckpt_path: Path,
    expected_budgets: list[str],
    skip_nested: bool,
) -> bool:
    if not ckpt_path.is_file():
        return False
    try:
        d = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if d.get("config_hash") != CONFIG_HASH or d.get("status") != "ok":
        return False
    if d.get("skip_nested") != skip_nested:
        return False
    done = set(d.get("budgets", {}).keys())
    return set(expected_budgets).issubset(done)


def run_sequence(
    seq: str,
    budgets: list[str],
    *,
    workers: int = 1,
    resume: bool = False,
    dry_run: bool = False,
    skip_nested: bool = False,
    keep_dt_cache: bool = False,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    ckpt_path = PART_C_CACHE_DIR / f"seq_{seq}.json"
    if resume and is_seq_checkpoint_reusable(ckpt_path, budgets, skip_nested):
        print(f"[Seq {seq}] RESUME skip (valid checkpoint at {ckpt_path})", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    bundle = _load_dt_seq_inputs(seq)
    n_frames = int(bundle["n_frames"])
    K = bundle["K"]
    X_c3 = bundle["X_c3"]
    X_gt = bundle["X_gt"]
    T_glim = bundle["T_glim"]
    lidar_dir: Path = bundle["lidar_dir"]
    img_dir: Path = bundle["img_dir"]
    times_s = load_kitti_times_s(seq)

    plan, bounds_info = build_budget_plan(n_frames, budgets, skip_nested=skip_nested)
    union_fids = sorted({f for entry in plan for f in entry["fids"]})

    if dry_run:
        est_raw_gb = len(union_fids) * 1241 * 376 * 4 / (1024 ** 3)
        print(
            f"[Seq {seq}] DRY-RUN: n_frames={n_frames}, budgets={[p['name'] for p in plan]}, "
            f"union_fids={len(union_fids)}, est_dt_bin={est_raw_gb:.2f} GiB",
            flush=True,
        )
        return {
            "seq": seq,
            "status": "dry_run",
            "n_frames": n_frames,
            "budgets_planned": [
                {"name": p["name"], "type": p["budget_type"], "n_fids": len(p["fids"])}
                for p in plan
            ],
            "union_fids": len(union_fids),
            "est_dt_bin_gib": round(est_raw_gb, 3),
        }

    rss_start = peak_rss_mib()
    cache, cache_timings = prepare_or_load_dt_cache(
        seq, union_fids, n_frames, lidar_dir, img_dir, workers=workers
    )
    rss_after_cache = peak_rss_mib()
    cold_per_frame_s = float(cache.meta.get("cold_extract_per_frame_s", 0.0))

    print(
        f"\n=== [Seq {seq}] frames={n_frames} union={len(union_fids)} "
        f"cold_s={cache_timings['cold_preprocess_s']:.2f} "
        f"warm_s={cache_timings['warm_cache_load_s']:.4f} "
        f"rss={rss_after_cache:.1f} MiB ===",
        flush=True,
    )

    budget_results: dict[str, Any] = {}
    is_diag_seq = seq in DIAG_SEQS
    track_fid = SEQ02_TARGET_FID if seq == "02" else None

    with cache:
        for entry in plan:
            bname = entry["name"]
            fids: list[int] = entry["fids"]
            alias_of = entry.get("is_alias_of")

            if alias_of is not None and alias_of in budget_results:
                copied = dict(budget_results[alias_of])
                copied["budget_name"] = bname
                copied["budget_type"] = entry["budget_type"]
                copied["alias_of"] = alias_of
                budget_results[bname] = copied
                print(f"  [{bname:11s}] alias of {alias_of}", flush=True)
                continue

            valid_fids: list[int] = []
            skipped_reasons: dict[str, int] = {}
            n_raw_jumps = 0
            n_ang_kept = 0
            pts_counts: list[int] = []
            for fid in fids:
                rec = cache.frames.get(fid)
                if rec is None:
                    skipped_reasons["not_extracted"] = skipped_reasons.get("not_extracted", 0) + 1
                    continue
                n_raw_jumps += int(rec.get("n_raw_jumps", 0))
                n_ang_kept += int(rec.get("n_ang_kept", 0))
                if rec["valid"]:
                    valid_fids.append(fid)
                    pts_counts.append(int(rec["n_pts"]))
                else:
                    rsn = str(rec.get("reason", "unknown"))
                    skipped_reasons[rsn] = skipped_reasons.get(rsn, 0) + 1

            # Margin frame breakdown vs legacy [f_start, f_end] (relevant mainly for FALL)
            fs_leg = bounds_info["legacy_f_start"]
            fe_leg = bounds_info["legacy_f_end"]
            margin_fids_sel = [f for f in fids if f < fs_leg or f > fe_leg]
            margin_valid_sel = [f for f in valid_fids if f < fs_leg or f > fe_leg]

            spacing = compute_spacing_stats(fids, times_s, T_glim)
            _, solve_res = solve_dt_refine_streaming(X_c3, valid_fids, cache, K, X_gt)

            t_diag0 = time.perf_counter()
            diag_block: dict[str, Any] | None = None
            if is_diag_seq:
                diag_c3 = compute_per_frame_diag_streaming(
                    X_c3, valid_fids, cache, K, pose_label="X_C3", track_fid=track_fid
                )
                diag_gt = compute_per_frame_diag_streaming(
                    X_gt, valid_fids, cache, K, pose_label="X_GT", track_fid=track_fid
                )
                diag_block = {
                    "note": "GT diagnostics are strictly post-hoc only.",
                    "at_X_C3": diag_c3,
                    "at_X_GT": diag_gt,
                }
            diag_s = time.perf_counter() - t_diag0

            est_standalone_s = cold_per_frame_s * len(fids) + float(solve_res["dt_opt_total_s"])
            fid_004234_in = bool(SEQ02_TARGET_FID in fids)
            fid_004234_valid = bool(SEQ02_TARGET_FID in valid_fids)

            budget_results[bname] = {
                "budget_name": bname,
                "budget_type": entry["budget_type"],
                "alias_of": None,
                "target_count": int(entry["target_count"]),
                "capped_by_seq_len": bool(entry["capped_by_seq_len"]),
                "n_fids_requested": len(fids),
                "n_valid_frames": len(valid_fids),
                "n_skipped_frames": len(fids) - len(valid_fids),
                "skipped_reasons": skipped_reasons,
                "fids": fids,
                "valid_fids": valid_fids,
                "margin_vs_legacy": {
                    "n_margin_fids": len(margin_fids_sel),
                    "n_margin_valid_frames": len(margin_valid_sel),
                },
                "fid_004234_in_budget": fid_004234_in,
                "fid_004234_valid": fid_004234_valid,
                "spacing": spacing,
                "edge_extraction": {
                    "n_raw_jumps_total": n_raw_jumps,
                    "n_ang_kept_total": n_ang_kept,
                    "ang_kept_ratio": round(float(n_ang_kept / max(n_raw_jumps, 1)), 4),
                    "n_pts_extracted_total": int(sum(pts_counts)),
                    "n_pts_per_frame_med": round(float(np.median(pts_counts)), 1)
                    if pts_counts
                    else 0.0,
                },
                **solve_res,
                "timing": {
                    "dt_opt_i1_s": solve_res["dt_opt_i1_s"],
                    "dt_opt_i2_s": solve_res["dt_opt_i2_s"],
                    "dt_opt_total_s": solve_res["dt_opt_total_s"],
                    "diag_s": round(diag_s, 4),
                    "est_standalone_s": round(est_standalone_s, 4),
                },
                "failure_diag": diag_block,
            }

            i1 = solve_res["I1"]
            i2 = solve_res["I2"]
            i1_str = (
                f"{i1['eval_after']['t_cm']:.2f}cm/{i1['eval_after']['r_deg']:.3f}d"
                f"(st={i1['opt_status']},n={i1['n_dt_active']})"
                if i1 and not i1.get("skipped_insufficient")
                else "SKIP"
            )
            i2_str = (
                f"{i2['eval_after']['t_cm']:.2f}cm/{i2['eval_after']['r_deg']:.3f}d"
                f"(st={i2['opt_status']},n={i2['n_dt_active']})"
                if i2 and not i2.get("skipped_insufficient")
                else "SKIP"
            )
            extra = f" | 004234={fid_004234_in}" if seq == "02" else ""
            print(
                f"  [{bname:11s}] nf={len(valid_fids):4d} | I1={i1_str} | I2={i2_str} | "
                f"jacc={solve_res['i1_i2_active_jaccard']} | "
                f"t={solve_res['dt_opt_total_s']:.2f}s{extra}",
                flush=True,
            )

    disk_bytes_before_clean = cache.disk_bytes()
    dt_cache_cleaned = False
    if not keep_dt_cache:
        cache.delete_dt_bin()
        dt_cache_cleaned = True

    rss_end = peak_rss_mib()
    wall_s = time.perf_counter() - t_wall0

    f24_parity = (
        compute_f24_parity(seq, budget_results["F24"])
        if "F24" in budget_results
        else {"available": False}
    )

    out_data: dict[str, Any] = {
        "schema_version": CACHE_FORMAT_VERSION,
        "config_hash": CONFIG_HASH,
        "status": "ok",
        "seq": seq,
        "skip_nested": bool(skip_nested),
        "is_diag_seq": bool(is_diag_seq),
        "input_sigs": [
            file_stat_sig(bundle["times_path"]),
        ],
        "bounds_info": bounds_info,
        "X_c3_4x4": X_c3.tolist(),
        "eval_X_c3": eval_pose_vs_gt(X_c3, X_gt),
        "f24_exp112_parity": f24_parity,
        "runtime_memory": {
            "cold_preprocess_s": round(float(cache_timings["cold_preprocess_s"]), 4),
            "warm_cache_load_s": round(float(cache_timings["warm_cache_load_s"]), 4),
            "n_newly_extracted": int(cache_timings["n_newly_extracted"]),
            "n_cache_reused": int(cache_timings["n_cache_reused"]),
            "cold_extract_per_frame_s": round(cold_per_frame_s, 6),
            "wall_clock_s": round(wall_s, 4),
            "peak_rss_start_mib": round(rss_start, 2),
            "peak_rss_after_cache_mib": round(rss_after_cache, 2),
            "peak_rss_mib": round(rss_end, 2),
            "disk_bytes_dt_cache": int(disk_bytes_before_clean),
            "dt_cache_cleaned": dt_cache_cleaned,
        },
        "budgets": budget_results,
    }

    write_json(ckpt_path, out_data)
    ckpt_bytes = int(ckpt_path.stat().st_size)
    out_data["runtime_memory"]["disk_bytes_ckpt_json"] = ckpt_bytes
    write_json(ckpt_path, out_data)

    if f24_parity.get("available"):
        p_ok = f24_parity.get("all_ok", False)
        p1 = f24_parity.get("I1", {})
        p2 = f24_parity.get("I2", {})
        print(
            f"  [PARITY vs EXP-112] all_ok={p_ok} | "
            f"I1: cur={p1.get('cur_t_cm')}cm/{p1.get('cur_r_deg')}d "
            f"(Δ={p1.get('abs_diff_t_cm')}cm/{p1.get('abs_diff_r_deg')}d, Δn={p1.get('diff_n_dt')}) | "
            f"I2: cur={p2.get('cur_t_cm')}cm/{p2.get('cur_r_deg')}d "
            f"(Δ={p2.get('abs_diff_t_cm')}cm/{p2.get('abs_diff_r_deg')}d, Δn={p2.get('diff_n_dt')})",
            flush=True,
        )
    print(
        f"  [SAVED] {ckpt_path} ({ckpt_bytes / 1024:.1f} KiB) | "
        f"wall={wall_s:.2f}s | peak_rss={rss_end:.1f} MiB | "
        f"dt_cache={disk_bytes_before_clean / (1024**2):.1f} MiB (cleaned={dt_cache_cleaned})",
        flush=True,
    )
    return out_data


def _parse_seqs(raw: str) -> list[str]:
    s = raw.strip()
    if s.lower() == "all":
        return list(ALL_SEQS)
    parts = [p.strip().zfill(2) for p in s.split(",") if p.strip()]
    for p in parts:
        if p not in ALL_SEQS:
            raise ValueError(f"Unknown sequence '{p}'. Valid: {list(ALL_SEQS)}")
    return parts


def _parse_budgets(raw: str) -> list[str]:
    parts = [p.strip().upper() for p in raw.split(",") if p.strip()]
    for p in parts:
        if p not in DT_BUDGET_COUNTS:
            raise ValueError(f"Unknown budget '{p}'. Valid: {list(DT_BUDGETS)}")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPADE-EXP-113 Agent D: Disk-backed Streaming DT Frame-Scaling Benchmark"
    )
    parser.add_argument(
        "--seq",
        type=str,
        required=True,
        help="Sequence ID (e.g. '04'), comma-separated list (e.g. '00,04'), or 'all'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for frame extraction (default: 1)",
    )
    parser.add_argument(
        "--budgets",
        type=str,
        default=",".join(DT_BUDGETS),
        help="Comma-separated frame budgets (default: F24,F48,F96,F192,F384,FALL)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip sequences with valid up-to-date checkpoint JSON",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print frame plan and estimated disk usage without running extraction or solver",
    )
    parser.add_argument(
        "--skip-nested",
        action="store_true",
        help="Skip nested uniform subset control budgets (F24_nested, F96_nested, F384_nested)",
    )
    parser.add_argument(
        "--keep-dt-cache",
        action="store_true",
        help="Retain dt_maps.bin on disk after sequence checkpoint write (default: delete)",
    )
    args = parser.parse_args()

    seqs = _parse_seqs(args.seq)
    budgets = _parse_budgets(args.budgets)
    workers = max(1, int(args.workers))

    PART_C_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DT_FRAMES_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for seq in seqs:
        run_sequence(
            seq,
            budgets,
            workers=workers,
            resume=args.resume,
            dry_run=args.dry_run,
            skip_nested=args.skip_nested,
            keep_dt_cache=args.keep_dt_cache,
        )


if __name__ == "__main__":
    main()
