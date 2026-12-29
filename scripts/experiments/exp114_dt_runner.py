#!/usr/bin/env python3
"""SPADE-EXP-114 Agent C: Fast Bit-Exact In-Memory & Streaming DT Execution Runner.

Owns ONLY DT map caching, exact frozen DT refinement (mirroring EXP-113C bit-for-bit),
common-support cost / Jaccard evaluation, FALL streaming fallback, and deduplicated
per-sequence batch execution with atomic checkpoints.

Strictly read-only on src/, prior results/*, prior exp104..113 scripts, and prior caches.
GT is used strictly post-hoc for evaluation metrics (and external oracle pose passed in).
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
import hashlib
import json
import math
import resource
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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

from exp113_agent_d_dt_scaling import (
    StreamingDTFrameCache,
    _active_set_keys,
    _eval_frame_residual_oob,
    _jaccard_sorted_or_raw,
    bilinear_sample_dt_exact,
    build_budget_plan,
    solve_dt_refine_streaming,
)
from exp114_common import (
    ALL_SEQS,
    CACHE_DIR,
    CONFIG_HASH,
    DT_BORDER_PX,
    DT_BUDGETS_114F,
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
    DT_MAX_NFEV,
    DT_MIN_ACTIVE,
    DT_MIN_PTS_PER_FRAME,
    DT_OOB_Z_MIN,
    DT_OOB_Z_PENALTY_SCALE,
    DT_OUTER_ITERS,
    DT_XTOL,
    DT_Z_ACTIVE_MIN,
    EXP113_DT_FRAMES_CACHE,
    EXP113_PART_C_CACHE,
    EXPERIMENT_ID,
    INITS_CACHE_DIR,
    KITTI_ROOT,
    RUNS_CACHE_DIR,
    classify_failure,
    eval_pose_vs_gt,
    load_exp113c_reference,
    load_seq_base_meta,
    pose_distance_se3,
    pose_fingerprint,
    write_json_atomic,
)

RUNNER_SCHEMA_VERSION: str = "exp114_dt_runner_v1"
VALID_GROUPS: tuple[str, ...] = (
    "114a_f384",
    "114e_rays_f384",
    "114b_axis_f384",
    "114b_joint_f384",
    "114f_F24",
    "114f_F96",
    "114f_FALL",
)
GROUP_TO_BUDGET: dict[str, str] = {
    "114a_f384": "F384",
    "114e_rays_f384": "F384",
    "114b_axis_f384": "F384",
    "114b_joint_f384": "F384",
    "114f_F24": "F24",
    "114f_F96": "F96",
    "114f_FALL": "FALL",
}
TMP_FALL_DT_DIR: Path = CACHE_DIR / "tmp_fall_dt"


# ---------------------------------------------------------------------------
# Low-level Utilities
# ---------------------------------------------------------------------------
def peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _active_keys_sha16(keys: np.ndarray) -> str | None:
    if keys is None or len(keys) == 0:
        return None
    u = np.unique(np.asarray(keys, dtype=np.int64))
    return hashlib.sha256(u.tobytes()).hexdigest()[:16]


def compute_dt_map_from_image(img_path: Path) -> tuple[int, int, np.ndarray]:
    """Exact frozen Canny + L2 DT + Gaussian blur pipeline matching EXP-113C."""
    cv2.setNumThreads(1)
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Failed to read camera image: {img_path}")
    H, W = int(gray.shape[0]), int(gray.shape[1])
    blur = cv2.GaussianBlur(gray, DT_IMG_BLUR_KSIZE, DT_IMG_BLUR_SIGMA)
    edges = cv2.Canny(blur, DT_CANNY_LO, DT_CANNY_HI)
    dt_map = cv2.distanceTransform(255 - edges, cv2.DIST_L2, DT_DIST_MASK).astype(np.float32)
    dt_map = cv2.GaussianBlur(dt_map, DT_MAP_BLUR_KSIZE, DT_MAP_BLUR_SIGMA)
    return H, W, np.ascontiguousarray(dt_map, dtype=np.float32)


def _load_exp113_pts_meta(seq: str) -> tuple[dict[str, Any], np.ndarray]:
    """Read-only loader for EXP-113C extracted LiDAR edge points (never reads .bin)."""
    seq_dir = EXP113_DT_FRAMES_CACHE / f"seq_{seq}"
    meta_p = seq_dir / "meta.json"
    pts_p = seq_dir / "pts_data.npy"
    if not meta_p.is_file() or not pts_p.is_file():
        raise FileNotFoundError(f"Missing EXP-113C dt_frames cache for seq {seq} at {seq_dir}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    pts_data = np.load(pts_p)
    return meta, pts_data


def _filter_valid_fids(fids: list[int], frames_meta: dict[int, dict[str, Any]]) -> tuple[list[int], dict[str, int]]:
    valid_fids: list[int] = []
    skipped_reasons: dict[str, int] = {}
    for fid in fids:
        rec = frames_meta.get(fid)
        if rec is None:
            skipped_reasons["not_in_meta"] = skipped_reasons.get("not_in_meta", 0) + 1
            continue
        if rec.get("valid", False) and int(rec.get("n_pts", 0)) >= DT_MIN_PTS_PER_FRAME:
            valid_fids.append(fid)
        else:
            rsn = str(rec.get("reason", "invalid"))
            skipped_reasons[rsn] = skipped_reasons.get(rsn, 0) + 1
    return valid_fids, skipped_reasons


def _compute_loss_arrays(z: np.ndarray, w_dt: np.ndarray) -> np.ndarray:
    out = np.empty((3, len(z)), dtype=np.float64)
    out[0] = w_dt * np.log1p(z)
    out[1] = w_dt / (1.0 + z)
    out[2] = -w_dt / ((1.0 + z) ** 2)
    return out


# ---------------------------------------------------------------------------
# Fast In-Memory Budget DT Cache (F24, F96, F384)
# ---------------------------------------------------------------------------
class InMemoryBudgetDTCache:
    """In-RAM exact float32 DT map + float64 LiDAR edge-point cache for a sequence budget.

    Reads EXP-113C's extracted LiDAR edge points (read-only; never re-reads .bin files)
    and computes exact frozen Canny+DT+Blur maps from image_2 PNGs ONCE per sequence.
    """

    def __init__(
        self,
        seq: str,
        budget_name: str,
        *,
        workers: int = 1,
        img_dir: Path | None = None,
    ) -> None:
        t0 = time.perf_counter()
        if budget_name not in DT_BUDGET_COUNTS:
            raise ValueError(f"Unknown budget '{budget_name}'. Valid: {list(DT_BUDGET_COUNTS)}")
        self.seq = str(seq).zfill(2)
        self.budget_name = budget_name
        self.img_dir = img_dir if img_dir is not None else (
            KITTI_ROOT / f"data_odometry_color/sequences/{self.seq}/image_2"
        )

        meta, pts_data = _load_exp113_pts_meta(self.seq)
        self.meta = meta
        self.exp113_config_hash: str | None = meta.get("config_hash")
        self.n_total_frames: int = int(meta["n_total_frames"])
        self.frames: dict[int, dict[str, Any]] = {
            int(k): v for k, v in meta["frames"].items()
        }

        plan, bounds_info = build_budget_plan(
            self.n_total_frames, [budget_name], skip_nested=True
        )
        self.bounds_info: dict[str, Any] = bounds_info
        self.requested_fids: list[int] = [int(f) for f in plan[0]["fids"]]
        self.valid_fids, self.skipped_reasons = _filter_valid_fids(
            self.requested_fids, self.frames
        )

        self.pts_by_fid: dict[int, np.ndarray] = {}
        self.dt_maps: dict[int, np.ndarray] = {}
        self.shapes: dict[int, tuple[int, int]] = {}  # fid -> (W, H)

        def _load_one(fid: int) -> tuple[int, int, int, np.ndarray]:
            H, W, dt = compute_dt_map_from_image(self.img_dir / f"{fid:06d}.png")
            return fid, H, W, dt

        if workers > 1 and len(self.valid_fids) >= 8:
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                results = list(ex.map(_load_one, self.valid_fids))
        else:
            results = [_load_one(fid) for fid in self.valid_fids]

        dt_bytes = 0
        pts_bytes = 0
        for fid, H, W, dt in results:
            rec = self.frames[fid]
            if int(rec["H"]) != H or int(rec["W"]) != W:
                raise ValueError(
                    f"Image shape mismatch seq={self.seq} fid={fid}: "
                    f"got ({H},{W}), meta has ({rec['H']},{rec['W']})"
                )
            off = int(rec["pts_offset"])
            n_pts = int(rec["n_pts"])
            pts_arr = np.ascontiguousarray(pts_data[off : off + n_pts], dtype=np.float64)
            self.pts_by_fid[fid] = pts_arr
            self.dt_maps[fid] = dt
            self.shapes[fid] = (W, H)
            dt_bytes += int(dt.nbytes)
            pts_bytes += int(pts_arr.nbytes)

        # Pack into a single contiguous float32 buffer when all valid frames share (W, H)
        # to eliminate per-pose np.stack copies inside solve_dt_refine_inmem.
        self.uniform_shape: tuple[int, int] | None = None
        self.dt_flat: np.ndarray | None = None
        self.fid_to_slot: dict[int, int] = {}
        if self.valid_fids:
            w0, h0 = self.shapes[self.valid_fids[0]]
            if all(self.shapes[f] == (w0, h0) for f in self.valid_fids):
                self.uniform_shape = (w0, h0)
                buf = np.empty((len(self.valid_fids), h0, w0), dtype=np.float32)
                for slot, fid in enumerate(self.valid_fids):
                    buf[slot] = self.dt_maps[fid]
                    # Re-point dt_maps dict to zero-copy views into buf
                    self.dt_maps[fid] = buf[slot]
                    self.fid_to_slot[fid] = slot
                self.dt_flat = buf.ravel()

        self.dt_ram_bytes: int = dt_bytes
        self.pts_ram_bytes: int = pts_bytes
        self.build_s: float = time.perf_counter() - t0

    @property
    def n_fids_requested(self) -> int:
        return len(self.requested_fids)

    @property
    def n_valid_frames(self) -> int:
        return len(self.valid_fids)

    @property
    def n_skipped_frames(self) -> int:
        return len(self.requested_fids) - len(self.valid_fids)

    def get_pts(self, fid: int) -> np.ndarray:
        return self.pts_by_fid[fid]

    def get_dt_map(self, fid: int) -> np.ndarray:
        return self.dt_maps[fid]

    def get_shape(self, fid: int) -> tuple[int, int]:
        return self.shapes[fid]


# ---------------------------------------------------------------------------
# FALL Streaming Cache Builder (writes temp bin under EXP-114 cache ONLY)
# ---------------------------------------------------------------------------
def prepare_fall_streaming_cache(
    seq: str,
    *,
    workers: int = 1,
    img_dir: Path | None = None,
    tmp_root: Path | None = None,
) -> tuple[StreamingDTFrameCache, list[int], dict[str, Any]]:
    """Build a temporary disk-backed StreamingDTFrameCache for FALL.

    Reads EXP-113C extracted LiDAR edge points strictly read-only and writes ONLY
    a temporary `dt_maps.bin` under `exp114_cache/tmp_fall_dt/seq_{seq}/`.
    Caller MUST call `cleanup_fall_streaming_cache(cache)` in a `finally` block.
    """
    t0 = time.perf_counter()
    seq_s = str(seq).zfill(2)
    img_d = img_dir if img_dir is not None else (
        KITTI_ROOT / f"data_odometry_color/sequences/{seq_s}/image_2"
    )
    meta, pts_data = _load_exp113_pts_meta(seq_s)
    n_total = int(meta["n_total_frames"])
    frames_in: dict[int, dict[str, Any]] = {int(k): v for k, v in meta["frames"].items()}

    plan, bounds_info = build_budget_plan(n_total, ["FALL"], skip_nested=True)
    req_fids = [int(f) for f in plan[0]["fids"]]
    valid_fids, skipped_reasons = _filter_valid_fids(req_fids, frames_in)

    out_dir = (tmp_root if tmp_root is not None else TMP_FALL_DT_DIR) / f"seq_{seq_s}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_bin_p = out_dir / "dt_maps.bin"

    # Copy meta frame entries and assign contiguous offsets matching written bin
    out_frames: dict[str, dict[str, Any]] = {}
    dt_offset = 0

    def _compute_bytes(fid: int) -> tuple[int, int, int, bytes]:
        H, W, dt = compute_dt_map_from_image(img_d / f"{fid:06d}.png")
        return fid, H, W, dt.tobytes()

    chunk_size = 64
    with dt_bin_p.open("wb") as f_out:
        if workers > 1 and len(valid_fids) >= 8:
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                for c0 in range(0, len(valid_fids), chunk_size):
                    c_fids = valid_fids[c0 : c0 + chunk_size]
                    for fid, H, W, raw_b in ex.map(_compute_bytes, c_fids):
                        rec = dict(frames_in[fid])
                        if int(rec["H"]) != H or int(rec["W"]) != W:
                            raise ValueError(f"Shape mismatch seq={seq_s} fid={fid}")
                        f_out.write(raw_b)
                        rec["dt_offset_bytes"] = dt_offset
                        rec["dt_nbytes"] = len(raw_b)
                        dt_offset += len(raw_b)
                        out_frames[str(fid)] = rec
        else:
            for fid in valid_fids:
                _, H, W, raw_b = _compute_bytes(fid)
                rec = dict(frames_in[fid])
                if int(rec["H"]) != H or int(rec["W"]) != W:
                    raise ValueError(f"Shape mismatch seq={seq_s} fid={fid}")
                f_out.write(raw_b)
                rec["dt_offset_bytes"] = dt_offset
                rec["dt_nbytes"] = len(raw_b)
                dt_offset += len(raw_b)
                out_frames[str(fid)] = rec

    out_meta = {
        "cache_format": "exp114_tmp_fall_dt_v1",
        "exp113_config_hash": meta.get("config_hash"),
        "seq": seq_s,
        "n_total_frames": n_total,
        "dt_maps_deleted": False,
        "frames": out_frames,
    }
    cache = StreamingDTFrameCache(out_dir, out_meta, pts_data)
    info = {
        "build_s": round(time.perf_counter() - t0, 4),
        "n_fids_requested": len(req_fids),
        "n_valid_frames": len(valid_fids),
        "n_skipped_frames": len(req_fids) - len(valid_fids),
        "skipped_reasons": skipped_reasons,
        "bounds_info": bounds_info,
        "dt_bin_bytes": int(dt_offset),
        "tmp_dir": str(out_dir),
    }
    return cache, valid_fids, info


def cleanup_fall_streaming_cache(cache: StreamingDTFrameCache) -> int:
    cache.close_reader()
    removed = 0
    if cache.dt_bin_path.is_file():
        removed = int(cache.dt_bin_path.stat().st_size)
        cache.dt_bin_path.unlink()
    if cache.cache_dir.is_dir():
        shutil.rmtree(cache.cache_dir, ignore_errors=True)
    return removed


# ---------------------------------------------------------------------------
# Active-Set Collection & Common-Support Evaluation (In-Memory)
# ---------------------------------------------------------------------------
def _collect_active_inmem(
    X: np.ndarray,
    dt_cache: InMemoryBudgetDTCache,
    K: np.ndarray,
    *,
    dt_gate_px: float = DT_GATE_PX,
    z_min: float = DT_Z_ACTIVE_MIN,
    border_px: float = DT_BORDER_PX,
) -> tuple[list[dict[str, Any]], int, int, float | None, float | None]:
    """Exact mirror of exp113 active-set collection on InMemoryBudgetDTCache.

    Returns (active, n_active, n_visible, med_dt_px_visible, p90_dt_px_active).
    """
    R_cur, t_cur = X[:3, :3], X[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    gate_f = float(dt_gate_px)
    active: list[dict[str, Any]] = []
    n_active = 0
    n_visible = 0
    vis_dists: list[np.ndarray] = []
    act_dists: list[np.ndarray] = []

    for fid in dt_cache.valid_fids:
        pts = dt_cache.pts_by_fid[fid]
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
        W_im, H_im = dt_cache.shapes[fid]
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
        dt_map = dt_cache.dt_maps[fid]
        d_vals = bilinear_sample_dt_exact(dt_map, u[in_b], v[in_b])
        n_visible += int(len(d_vals))
        vis_dists.append(d_vals)
        keep = d_vals <= gate_f
        if np.any(keep):
            nk = int(np.sum(keep))
            active.append({
                "fid": int(fid),
                "orig_pt_idx": idx_b[keep].astype(np.int32),
                "pts": pts_b[keep],
                "dt_map": dt_map,
                "W": W_im,
                "H": H_im,
            })
            act_dists.append(d_vals[keep])
            n_active += nk

    med_vis = float(np.median(np.concatenate(vis_dists))) if vis_dists else None
    p90_act = float(np.percentile(np.concatenate(act_dists), 90)) if act_dists else None
    return active, n_active, n_visible, med_vis, p90_act


def _eval_active_cost_inmem(
    X_eval: np.ndarray,
    active: list[dict[str, Any]],
    n_tot: int,
    K: np.ndarray,
) -> dict[str, Any]:
    if n_tot <= 0 or not active:
        return {
            "cost": None,
            "med_dt_px": None,
            "p90_dt_px": None,
            "oob_ratio": None,
            "n_support": int(n_tot),
        }
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    R = X_eval[:3, :3]
    t = X_eval[:3, 3]
    r_all = np.empty(n_tot, dtype=np.float64)
    dt_raw_all = np.empty(n_tot, dtype=np.float64)
    n_oob = 0
    off = 0
    for a in active:
        pts_b = a["pts"]
        n = len(pts_b)
        dt_map = a["dt_map"]
        W_im = a["W"]
        H_im = a["H"]
        r_all[off : off + n] = _eval_frame_residual_oob(
            pts_b, dt_map, W_im, H_im, R, t, fx, fy, cx, cy
        )
        pc = pts_b @ R.T + t
        zc = np.maximum(pc[:, 2], 0.5)
        u = fx * pc[:, 0] / zc + cx
        v = fy * pc[:, 1] / zc + cy
        n_oob += int(
            np.sum(
                (pc[:, 2] < DT_OOB_Z_MIN)
                | (u < 0.0)
                | (u > W_im - 1.0)
                | (v < 0.0)
                | (v > H_im - 1.0)
            )
        )
        dt_raw_all[off : off + n] = bilinear_sample_dt_exact(dt_map, u, v)
        off += n

    w_dt = np.full(n_tot, 1.0 / n_tot, dtype=np.float64)
    cost = float(0.5 * np.sum(w_dt * np.log1p(r_all * r_all)))
    return {
        "cost": cost,
        "med_dt_px": float(np.median(dt_raw_all)),
        "p90_dt_px": float(np.percentile(dt_raw_all, 90)),
        "oob_ratio": float(n_oob / max(n_tot, 1)),
        "n_support": int(n_tot),
    }


def prepare_support_bundle(
    X_support: np.ndarray,
    dt_cache: InMemoryBudgetDTCache,
    K: np.ndarray,
) -> dict[str, Any]:
    """Pre-collect active set + self cost at `X_support` for fast reuse across conditions."""
    active, n_act, n_vis, _, _ = _collect_active_inmem(X_support, dt_cache, K)
    keys = _active_set_keys(active)
    self_eval = _eval_active_cost_inmem(X_support, active, n_act, K)
    return {
        "X_support": np.asarray(X_support, dtype=np.float64).copy(),
        "active": active,
        "n_active": int(n_act),
        "n_visible": int(n_vis),
        "keys": keys,
        "support_self_cost": self_eval["cost"],
    }


def eval_cost_on_precollected_support(
    X_eval: np.ndarray,
    support_bundle: dict[str, Any],
    dt_cache: InMemoryBudgetDTCache,
    K: np.ndarray,
    *,
    eval_active_keys: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate `X_eval` on a fixed active set collected at `X_support`."""
    ev = _eval_active_cost_inmem(
        np.asarray(X_eval, dtype=np.float64),
        support_bundle["active"],
        int(support_bundle["n_active"]),
        K,
    )
    if eval_active_keys is None:
        act_e, _, _, _, _ = _collect_active_inmem(X_eval, dt_cache, K)
        eval_active_keys = _active_set_keys(act_e)
    jacc = _jaccard_sorted_or_raw(eval_active_keys, support_bundle["keys"])
    sup_cost = support_bundle["support_self_cost"]
    cost_delta = (
        float(ev["cost"] - sup_cost)
        if (ev["cost"] is not None and sup_cost is not None)
        else None
    )
    return {
        "cost_on_support": ev["cost"],
        "support_self_cost": sup_cost,
        "cost_delta": cost_delta,
        "active_set_jaccard": round(float(jacc), 6) if jacc is not None else None,
        "med_dt_px": ev["med_dt_px"],
        "p90_dt_px": ev["p90_dt_px"],
        "oob_ratio": ev["oob_ratio"],
        "n_support": int(support_bundle["n_active"]),
    }


def eval_cost_on_external_support(
    X_eval: np.ndarray,
    X_support: np.ndarray,
    dt_cache: InMemoryBudgetDTCache,
    K: np.ndarray,
) -> dict[str, Any]:
    """Common-support DT cost of `X_eval` on `X_support`'s active set + Jaccard.

    When X_eval == X_support, `cost_on_support` matches `cost_before` identically.
    """
    bundle = prepare_support_bundle(X_support, dt_cache, K)
    return eval_cost_on_precollected_support(X_eval, bundle, dt_cache, K)


# ---------------------------------------------------------------------------
# Bit-Exact In-Memory DT Solver (mirrors exp113 solve_dt_refine_streaming)
# ---------------------------------------------------------------------------
def solve_dt_refine_inmem(
    X_init: np.ndarray,
    dt_cache: InMemoryBudgetDTCache,
    K: np.ndarray,
    X_gt: np.ndarray,
    *,
    return_active_keys: bool = False,
) -> tuple[np.ndarray, dict[str, Any]] | tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Bit-exact in-memory mirror of exp113_agent_d_dt_scaling.solve_dt_refine_streaming.

    Records BOTH I1 and I2 with full diagnostics plus initial state diagnostics at X_init.
    """
    X = np.asarray(X_init, dtype=np.float64).copy()
    K_arr = np.asarray(K, dtype=np.float64)
    X_gt_arr = np.asarray(X_gt, dtype=np.float64)
    fx, fy, cx, cy = float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])

    outer_iters_out: list[dict[str, Any]] = []
    active_keys_per_iter: list[np.ndarray] = []

    eval_init = eval_pose_vs_gt(X, X_gt_arr)
    init_n_visible: int | None = None
    init_n_active: int | None = None
    init_gate_survival: float | None = None
    init_med_dt_px: float | None = None
    init_cost: float | None = None

    for oit in range(DT_OUTER_ITERS):
        t_iter0 = time.perf_counter()
        X_before = X.copy()
        active, n_dt_tot, n_vis, med_vis_px, _ = _collect_active_inmem(X, dt_cache, K_arr)
        ak = _active_set_keys(active)
        active_keys_per_iter.append(ak)
        gate_surv = float(n_dt_tot / max(n_vis, 1)) if n_vis > 0 else 0.0
        jacc_prev = (
            _jaccard_sorted_or_raw(active_keys_per_iter[oit - 1], ak)
            if oit > 0
            else None
        )

        if oit == 0:
            init_n_visible = int(n_vis)
            init_n_active = int(n_dt_tot)
            init_gate_survival = round(gate_surv, 6)
            init_med_dt_px = round(med_vis_px, 4) if med_vis_px is not None else None

        if n_dt_tot < DT_MIN_ACTIVE:
            iter_s = time.perf_counter() - t_iter0
            if oit == 0:
                init_cost = (
                    _eval_active_cost_inmem(X_before, active, n_dt_tot, K_arr)["cost"]
                    if n_dt_tot > 0
                    else None
                )
            outer_iters_out.append({
                "iter": oit,
                "label": f"I{oit + 1}",
                "n_visible_edges": int(n_vis),
                "n_dt_active": int(n_dt_tot),
                "n_valid_active_frames": len(active),
                "initial_gate_survival": round(gate_surv, 6),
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
                "update_t_cm": 0.0,
                "update_r_deg": 0.0,
                "med_dt_px": None,
                "p90_dt_px": None,
                "oob_ratio": 0.0,
                "X_before_4x4": X_before.tolist(),
                "X_prop_4x4": X_before.tolist(),
                "X_after_4x4": X.tolist(),
                "eval_before": eval_pose_vs_gt(X_before, X_gt_arr),
                "eval_prop": eval_pose_vs_gt(X_before, X_gt_arr),
                "eval_after": eval_pose_vs_gt(X, X_gt_arr),
                "dt_opt_s": round(iter_s, 4),
                "active_set_jaccard_prev": round(jacc_prev, 6) if jacc_prev is not None else None,
            })
            break

        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()

        offsets = np.empty(len(active) + 1, dtype=np.int64)
        offsets[0] = 0
        for ai, a in enumerate(active):
            offsets[ai + 1] = offsets[ai] + len(a["pts"])

        # Bit-exact vectorized evaluator when all valid frames share (W, H).
        # Uses the cache's single contiguous float32 buffer with ZERO copy per pose
        # and identical float64/float32 arithmetic + J_transposed.T layout.
        uniform_shape = dt_cache.uniform_shape is not None and dt_cache.dt_flat is not None
        if uniform_shape:
            assert dt_cache.uniform_shape is not None and dt_cache.dt_flat is not None
            first_w, first_h = dt_cache.uniform_shape
            dt_flat = dt_cache.dt_flat
            pts_all = np.ascontiguousarray(
                np.vstack([a["pts"] for a in active]), dtype=np.float64
            )
            stride_f = np.int64(first_h * first_w)
            base_off = np.empty(n_dt_tot, dtype=np.int64)
            for ai, a in enumerate(active):
                base_off[offsets[ai] : offsets[ai + 1]] = (
                    np.int64(dt_cache.fid_to_slot[a["fid"]]) * stride_f
                )
            u_max_clip = float(first_w - 1.001)
            v_max_clip = float(first_h - 1.001)
            u_oob_max = float(first_w - 1.0)
            v_oob_max = float(first_h - 1.0)
            w_i64 = np.int64(first_w)
            gate_f = float(DT_GATE_PX)
            fscale_f = float(DT_F_SCALE_PX)

            def _eval_vec(R: np.ndarray, t: np.ndarray) -> np.ndarray:
                pc = pts_all @ R.T + t
                z_raw = pc[:, 2]
                zc = np.maximum(z_raw, DT_OOB_Z_MIN)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                u_c = np.clip(u, 0.0, u_max_clip)
                v_c = np.clip(v, 0.0, v_max_clip)
                x0 = u_c.astype(np.int32)
                y0 = v_c.astype(np.int32)
                dx = u_c - x0
                dy = v_c - y0
                idx00 = base_off + y0.astype(np.int64) * w_i64 + x0.astype(np.int64)
                v00 = dt_flat[idx00]
                v10 = dt_flat[idx00 + 1]
                v01 = dt_flat[idx00 + w_i64]
                v11 = dt_flat[idx00 + w_i64 + 1]
                d_in = (
                    (1.0 - dx) * (1.0 - dy) * v00
                    + dx * (1.0 - dy) * v10
                    + (1.0 - dx) * dy * v01
                    + dx * dy * v11
                )
                dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - u_oob_max)
                dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - v_oob_max)
                dz_out = np.maximum(0.0, DT_OOB_Z_MIN - z_raw) * float(DT_OOB_Z_PENALTY_SCALE)
                is_oob = (
                    (z_raw < DT_OOB_Z_MIN)
                    | (u < 0.0)
                    | (u > u_oob_max)
                    | (v < 0.0)
                    | (v > v_oob_max)
                )
                val = np.where(is_oob, gate_f + np.hypot(dx_out, dy_out) + dz_out, d_in)
                return val / fscale_f

            def _eval_vec_raw_dt_and_oob(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, int]:
                pc = pts_all @ R.T + t
                zc = np.maximum(pc[:, 2], 0.5)
                u = fx * pc[:, 0] / zc + cx
                v = fy * pc[:, 1] / zc + cy
                n_oob_loc = int(
                    np.sum(
                        (pc[:, 2] < DT_OOB_Z_MIN)
                        | (u < 0.0)
                        | (u > u_oob_max)
                        | (v < 0.0)
                        | (v > v_oob_max)
                    )
                )
                u_c = np.clip(u, 0.0, u_max_clip)
                v_c = np.clip(v, 0.0, v_max_clip)
                x0 = u_c.astype(np.int32)
                y0 = v_c.astype(np.int32)
                dx = u_c - x0
                dy = v_c - y0
                idx00 = base_off + y0.astype(np.int64) * w_i64 + x0.astype(np.int64)
                v00 = dt_flat[idx00]
                v10 = dt_flat[idx00 + 1]
                v01 = dt_flat[idx00 + w_i64]
                v11 = dt_flat[idx00 + w_i64 + 1]
                d_in = (
                    (1.0 - dx) * (1.0 - dy) * v00
                    + dx * (1.0 - dy) * v10
                    + (1.0 - dx) * dy * v01
                    + dx * dy * v11
                )
                return d_in, n_oob_loc

        def loss_fn(z: np.ndarray) -> np.ndarray:
            return _compute_loss_arrays(z, w_dt)

        last_cache: dict[str, Any] = {"xi_bytes": None, "f": None}

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            if uniform_shape:
                out_r = _eval_vec(R, t)
            else:
                out_r = np.empty(n_dt_tot, dtype=np.float64)
                for ai, a in enumerate(active):
                    out_r[offsets[ai] : offsets[ai + 1]] = _eval_frame_residual_oob(
                        a["pts"], a["dt_map"], a["W"], a["H"], R, t, fx, fy, cx, cy
                    )
            last_cache["xi_bytes"] = np.ascontiguousarray(xi, dtype=np.float64).tobytes()
            last_cache["f"] = out_r
            return out_r

        def jac_2pt_inmem(xi: np.ndarray) -> np.ndarray:
            xi_arr = np.asarray(xi, dtype=np.float64)
            xi_bytes = np.ascontiguousarray(xi_arr).tobytes()
            have_f0 = last_cache["xi_bytes"] == xi_bytes and last_cache["f"] is not None
            f0_cached = last_cache["f"] if have_f0 else None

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
            # Match SciPy _dense_difference Fortran-contiguous layout (J_transposed.T)
            # for bit-for-bit SVD/TRF parity with exp113 jac="2-point".
            J_transposed = np.empty((6, n_dt_tot), dtype=np.float64)

            if uniform_shape:
                f0_all = f0_cached if have_f0 else _eval_vec(R_base, t_base)  # type: ignore[arg-type]
                for j in range(6):
                    fj = _eval_vec(R_pert[j], t_pert[j])
                    J_transposed[j] = (fj - f0_all) / dx_arr[j]
            else:
                for ai, a in enumerate(active):
                    s0 = int(offsets[ai])
                    s1 = int(offsets[ai + 1])
                    pts_b = a["pts"]
                    W_im = a["W"]
                    H_im = a["H"]
                    dt_map = a["dt_map"]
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
        if oit == 0:
            init_cost = cost_before

        res = least_squares(
            fun,
            np.zeros(6, dtype=np.float64),
            jac=jac_2pt_inmem,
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

        upd = pose_distance_se3(X, X_before)

        # Final median residual & OOB ratio (exact mirror of exp113 solve_dt_refine_streaming)
        Rf, tf = X[:3, :3], X[:3, 3]
        if uniform_shape:
            dt_end, n_oob = _eval_vec_raw_dt_and_oob(Rf, tf)
        else:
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
                dt_end[offsets[ai] : offsets[ai + 1]] = bilinear_sample_dt_exact(a["dt_map"], u, v)

        med_px = float(np.median(dt_end))
        p90_px = float(np.percentile(dt_end, 90))
        oob_ratio = float(n_oob / max(n_dt_tot, 1))
        nfev_raw = int(res.nfev)
        njev_raw = int(res.njev) if res.njev is not None else 0
        iter_s = time.perf_counter() - t_iter0

        outer_iters_out.append({
            "iter": oit,
            "label": f"I{oit + 1}",
            "n_visible_edges": int(n_vis),
            "n_dt_active": int(n_dt_tot),
            "n_valid_active_frames": len(active),
            "initial_gate_survival": round(gate_surv, 6),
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
            "update_t_cm": round(float(upd["dT_cm"]), 6),
            "update_r_deg": round(float(upd["dR_deg"]), 6),
            "med_dt_px": round(med_px, 4),
            "p90_dt_px": round(p90_px, 4),
            "oob_ratio": round(oob_ratio, 6),
            "X_before_4x4": X_before.tolist(),
            "X_prop_4x4": X_prop.tolist(),
            "X_after_4x4": X.tolist(),
            "eval_before": eval_pose_vs_gt(X_before, X_gt_arr),
            "eval_prop": eval_pose_vs_gt(X_prop, X_gt_arr),
            "eval_after": eval_pose_vs_gt(X, X_gt_arr),
            "dt_opt_s": round(iter_s, 4),
            "active_set_jaccard_prev": round(jacc_prev, 6) if jacc_prev is not None else None,
        })

    i1_rec = outer_iters_out[0] if len(outer_iters_out) >= 1 else None
    i2_rec = outer_iters_out[1] if len(outer_iters_out) >= 2 else None
    jaccard_i1_i2 = (
        i2_rec["active_set_jaccard_prev"] if i2_rec is not None else None
    )
    dt_i1_s = float(i1_rec["dt_opt_s"]) if i1_rec is not None else 0.0
    dt_i2_s = float(i2_rec["dt_opt_s"]) if i2_rec is not None else 0.0
    final_eval = eval_pose_vs_gt(X, X_gt_arr)

    last_it = i2_rec if i2_rec is not None else i1_rec
    failure_class = classify_failure(
        init_ok=True,
        n_visible=last_it["n_visible_edges"] if last_it is not None else 0,
        n_active=last_it["n_dt_active"] if last_it is not None else 0,
        skipped_insufficient=bool(last_it["skipped_insufficient"]) if last_it is not None else True,
        opt_status=last_it["opt_status"] if last_it is not None else None,
        opt_success=bool(last_it["opt_success"]) if last_it is not None else False,
        is_hard_discard=bool(last_it["is_hard_discard"]) if last_it is not None else True,
        t_cm=final_eval["t_cm"],
        r_deg=final_eval["r_deg"],
    )

    ak1 = active_keys_per_iter[0] if len(active_keys_per_iter) >= 1 else np.empty(0, dtype=np.int64)
    ak2 = active_keys_per_iter[1] if len(active_keys_per_iter) >= 2 else np.empty(0, dtype=np.int64)

    record: dict[str, Any] = {
        "eval_init": eval_init,
        "init_n_visible": init_n_visible,
        "init_n_active": init_n_active,
        "init_gate_survival": init_gate_survival,
        "init_med_dt_px": init_med_dt_px,
        "init_cost": round(init_cost, 8) if init_cost is not None else None,
        "I1": i1_rec,
        "I2": i2_rec,
        "i1_i2_active_jaccard": jaccard_i1_i2,
        "dt_opt_i1_s": round(dt_i1_s, 4),
        "dt_opt_i2_s": round(dt_i2_s, 4),
        "dt_opt_total_s": round(dt_i1_s + dt_i2_s, 4),
        "X_final_4x4": X.tolist(),
        "final_eval": final_eval,
        "failure_class": failure_class,
        "active_keys_i1_hash": _active_keys_sha16(ak1),
        "active_keys_i2_hash": _active_keys_sha16(ak2),
    }

    if return_active_keys:
        return X, record, {"i1": ak1, "i2": ak2}
    return X, record


# ---------------------------------------------------------------------------
# Init Entry Normalization & EXP-113C Reuse Helper
# ---------------------------------------------------------------------------
def _normalize_init_entries(raw: Any) -> list[dict[str, Any]]:
    """Normalize flexible init JSON layouts into a list of condition dicts."""
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        if "items" in raw and isinstance(raw["items"], list):
            items = raw["items"]
        elif "entries" in raw and isinstance(raw["entries"], list):
            items = raw["entries"]
        elif "conditions" in raw and isinstance(raw["conditions"], dict):
            items = [
                {"condition_id": k, **(v if isinstance(v, dict) else {"X_init_4x4": v})}
                for k, v in raw["conditions"].items()
            ]
        elif "runs" in raw and isinstance(raw["runs"], list):
            items = raw["runs"]
        else:
            raise ValueError(f"Unrecognized init payload keys: {list(raw.keys())}")
    else:
        raise ValueError(f"Unsupported init payload type: {type(raw)}")

    norm: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        cid = str(it.get("condition_id") or it.get("cond_id") or it.get("id") or it.get("name") or f"cond_{idx}")
        init_ok = bool(it.get("init_ok", True))
        X_raw = it.get("X_init_4x4") if "X_init_4x4" in it else it.get("X_init")
        if X_raw is None:
            init_ok = False
        entry: dict[str, Any] = {
            "condition_id": cid,
            "init_ok": init_ok,
            "X_init_4x4": X_raw,
        }
        # Preserve optional metadata (e.g. axis, mag, alpha, dir_idx, seed, parent)
        for k, v in it.items():
            if k not in ("condition_id", "cond_id", "id", "name", "init_ok", "X_init_4x4", "X_init"):
                entry[k] = v
        norm.append(entry)
    return norm


def _resolve_inits_path(seq: str, group: str, inits_path: Path | None = None) -> Path:
    if inits_path is not None:
        return inits_path
    candidates = [
        INITS_CACHE_DIR / f"seq_{seq}_{group}.json",
        INITS_CACHE_DIR / f"seq_{seq}_{group.replace('_f384', '')}.json",
    ]
    if group.startswith("114f_"):
        candidates.extend([
            INITS_CACHE_DIR / f"seq_{seq}_114f.json",
            INITS_CACHE_DIR / f"seq_{seq}_114a_f384.json",
            INITS_CACHE_DIR / f"seq_{seq}_114a.json",
        ])
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No init file found for seq={seq} group={group}. Checked: {[str(c) for c in candidates]}"
    )


def _augment_streaming_record(
    X_init: np.ndarray,
    X_final: np.ndarray,
    sres: dict[str, Any],
    X_gt: np.ndarray,
) -> dict[str, Any]:
    """Attach EXP-114 standard summary fields to solve_dt_refine_streaming output."""
    i1 = sres.get("I1")
    i2 = sres.get("I2")
    for prev, cur in ((None, i1), (i1, i2)):
        if cur is None:
            continue
        xb = np.asarray(cur["X_before_4x4"], dtype=np.float64)
        xa = np.asarray(cur["X_after_4x4"], dtype=np.float64)
        upd = pose_distance_se3(xa, xb)
        cur.setdefault("update_t_cm", round(float(upd["dT_cm"]), 6))
        cur.setdefault("update_r_deg", round(float(upd["dR_deg"]), 6))
        cur.setdefault(
            "active_set_jaccard_prev",
            sres.get("i1_i2_active_jaccard") if prev is not None else None,
        )
    last_it = i2 if i2 is not None else i1
    final_eval = sres.get("final_eval") or eval_pose_vs_gt(X_final, X_gt)
    fc = classify_failure(
        init_ok=True,
        n_visible=last_it.get("n_visible_edges") if last_it is not None else None,
        n_active=last_it.get("n_dt_active") if last_it is not None else None,
        skipped_insufficient=bool(last_it.get("skipped_insufficient", True)) if last_it is not None else True,
        opt_status=last_it.get("opt_status") if last_it is not None else None,
        opt_success=bool(last_it.get("opt_success", False)) if last_it is not None else False,
        is_hard_discard=bool(last_it.get("is_hard_discard", True)) if last_it is not None else True,
        t_cm=final_eval["t_cm"],
        r_deg=final_eval["r_deg"],
    )
    return {
        "eval_init": eval_pose_vs_gt(X_init, X_gt),
        **sres,
        "X_final_4x4": X_final.tolist(),
        "final_eval": final_eval,
        "failure_class": fc,
    }


def _try_reuse_exp113c_budget(
    seq: str,
    budget_name: str,
    X_init: np.ndarray,
    X_gt: np.ndarray,
) -> dict[str, Any] | None:
    """Reuse EXP-113C checkpoint directly when X_init matches X_c3_4x4 exactly."""
    ref_p = EXP113_PART_C_CACHE / f"seq_{seq}.json"
    if not ref_p.is_file():
        return None
    ref = load_exp113c_reference(seq)
    if ref.get("status") != "ok":
        return None
    budgets = ref.get("budgets", {})
    if budget_name not in budgets:
        return None
    X_c3_ref = np.asarray(ref["X_c3_4x4"], dtype=np.float64)
    if float(np.max(np.abs(np.asarray(X_init, dtype=np.float64) - X_c3_ref))) > 1e-12:
        return None
    # Sanity-check EXP-113C config hash matches dt_frames cache hash
    dt_meta_p = EXP113_DT_FRAMES_CACHE / f"seq_{seq}/meta.json"
    if dt_meta_p.is_file():
        dt_meta = json.loads(dt_meta_p.read_text(encoding="utf-8"))
        if dt_meta.get("config_hash") != ref.get("config_hash"):
            return None

    br = budgets[budget_name]
    i1 = json.loads(json.dumps(br.get("I1")))
    i2 = json.loads(json.dumps(br.get("I2")))
    last_it = i2 if i2 is not None else i1
    if last_it is None:
        return None
    X_final = np.asarray(last_it["X_after_4x4"], dtype=np.float64)
    sres = {
        "I1": i1,
        "I2": i2,
        "i1_i2_active_jaccard": br.get("i1_i2_active_jaccard"),
        "dt_opt_i1_s": br.get("dt_opt_i1_s", 0.0),
        "dt_opt_i2_s": br.get("dt_opt_i2_s", 0.0),
        "dt_opt_total_s": br.get("dt_opt_total_s", 0.0),
        "final_eval": br.get("final_eval"),
        "reused_exp113c": True,
        "exp113c_config_hash": ref.get("config_hash"),
    }
    return _augment_streaming_record(X_init, X_final, sres, X_gt)


def _checkpoint_reusable(path: Path, group: str, seq: str, filter_conds: list[str] | None) -> bool:
    if not path.is_file():
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if (
        d.get("config_hash") != CONFIG_HASH
        or d.get("schema_version") != RUNNER_SCHEMA_VERSION
        or d.get("status") != "ok"
        or d.get("group") != group
        or d.get("seq") != seq
    ):
        return False
    if filter_conds:
        have = set(d.get("runs", {}).keys())
        return set(filter_conds).issubset(have)
    return True


def _make_f0_record(entry: dict[str, Any], init_fp: str | None) -> dict[str, Any]:
    return {
        "condition_id": entry["condition_id"],
        "init_ok": False,
        "init_fp": init_fp,
        "alias_of": None,
        "failure_class": "F0",
        "X_init_4x4": entry.get("X_init_4x4"),
        "X_final_4x4": None,
        "I1": None,
        "I2": None,
        "dt_opt_total_s": 0.0,
        "meta": {k: v for k, v in entry.items() if k not in ("condition_id", "init_ok", "X_init_4x4")},
    }


def _check_exp113c_f384_parity(seq: str, runs: dict[str, Any]) -> dict[str, Any]:
    """Compare A5_MULTI_HE_SURFACE_DT F384 against EXP-113C checkpoint if available."""
    a5 = runs.get("A5_MULTI_HE_SURFACE_DT")
    if not a5 or not a5.get("init_ok") or a5.get("alias_of"):
        return {"available": False}
    ref_p = EXP113_PART_C_CACHE / f"seq_{seq}.json"
    if not ref_p.is_file():
        return {"available": False}
    ref = load_exp113c_reference(seq)
    f384_ref = ref.get("budgets", {}).get("F384")
    if not f384_ref:
        return {"available": False}
    out: dict[str, Any] = {"available": True}
    all_ok = True
    for lbl in ("I1", "I2"):
        r_it = f384_ref.get(lbl)
        c_it = a5.get(lbl)
        if not r_it or not c_it:
            out[lbl] = {"matched": False}
            all_ok = False
            continue
        x_diff = float(
            np.max(
                np.abs(
                    np.asarray(c_it["X_after_4x4"], dtype=np.float64)
                    - np.asarray(r_it["X_after_4x4"], dtype=np.float64)
                )
            )
        )
        n_diff = int(c_it["n_dt_active"]) - int(r_it["n_dt_active"])
        cost_diff = abs(float(c_it["cost_after"]) - float(r_it["cost_after"]))
        ok = (x_diff < 1e-10) and (n_diff == 0) and (cost_diff < 1e-7)
        if not ok:
            all_ok = False
        out[lbl] = {
            "max_abs_X_diff": x_diff,
            "n_dt_diff": n_diff,
            "cost_after_diff": cost_diff,
            "matched": ok,
        }
    out["all_ok"] = all_ok
    return out


# ---------------------------------------------------------------------------
# Deduplicated Sequence-Level Batch Runner
# ---------------------------------------------------------------------------
def run_seq_batch(
    seq: str,
    group: str,
    *,
    init_entries: list[dict[str, Any]] | None = None,
    inits_path: Path | None = None,
    conditions: list[str] | None = None,
    workers: int = 1,
    resume: bool = False,
    dry_run: bool = False,
    save_checkpoint: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run a deduplicated batch of DT refinements for one sequence and group."""
    t_wall0 = time.perf_counter()
    seq_s = str(seq).zfill(2)
    if seq_s not in ALL_SEQS:
        raise ValueError(f"Unknown sequence '{seq_s}'. Valid: {list(ALL_SEQS)}")
    if group not in VALID_GROUPS:
        raise ValueError(f"Unknown group '{group}'. Valid: {list(VALID_GROUPS)}")
    budget_name = GROUP_TO_BUDGET[group]

    ckpt_path = out_path if out_path is not None else (RUNS_CACHE_DIR / f"seq_{seq_s}_{group}.json")
    if resume and not dry_run and _checkpoint_reusable(ckpt_path, group, seq_s, conditions):
        print(f"[Seq {seq_s} | {group}] RESUME skip ({ckpt_path})", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    if init_entries is None:
        src_p = _resolve_inits_path(seq_s, group, inits_path)
        raw = json.loads(src_p.read_text(encoding="utf-8"))
        entries = _normalize_init_entries(raw)
        inits_source = str(src_p)
    else:
        entries = _normalize_init_entries(init_entries)
        inits_source = "in_memory"

    if conditions:
        cond_set = set(conditions)
        entries = [e for e in entries if e["condition_id"] in cond_set]

    # Build deduplication plan (preserving order)
    fp_to_canonical: dict[str, str] = {}
    n_unique_ok = 0
    n_dups = 0
    n_f0 = 0
    for e in entries:
        if not e["init_ok"] or e["X_init_4x4"] is None:
            e["_fp"] = None
            e["_alias_of"] = None
            n_f0 += 1
            continue
        X_in = np.asarray(e["X_init_4x4"], dtype=np.float64)
        fp = pose_fingerprint(X_in)
        e["_fp"] = fp
        if fp in fp_to_canonical:
            e["_alias_of"] = fp_to_canonical[fp]
            n_dups += 1
        else:
            fp_to_canonical[fp] = e["condition_id"]
            e["_alias_of"] = None
            n_unique_ok += 1

    if dry_run:
        print(
            f"[Seq {seq_s} | {group}] DRY-RUN: budget={budget_name}, total={len(entries)}, "
            f"unique_ok={n_unique_ok}, dedup_aliases={n_dups}, f0={n_f0}, src={inits_source}",
            flush=True,
        )
        return {
            "status": "dry_run",
            "seq": seq_s,
            "group": group,
            "budget": budget_name,
            "n_total": len(entries),
            "n_unique_ok": n_unique_ok,
            "n_dedup_aliases": n_dups,
            "n_f0": n_f0,
            "inits_source": inits_source,
        }

    base = load_seq_base_meta(seq_s)
    K = base["K"]
    X_gt = base["X_gt"]
    img_dir = base["img_dir"]

    runs: dict[str, Any] = {}
    solver_total_s = 0.0
    cache_build_s = 0.0
    dt_ram_mib = 0.0
    dt_disk_tmp_mib = 0.0
    dt_tmp_cleaned = False
    n_exp113c_reused = 0
    support_meta: dict[str, Any] = {}

    if budget_name == "FALL":
        # Check which unique poses genuinely need streaming FALL solver
        need_stream: list[dict[str, Any]] = []
        for e in entries:
            if not e["init_ok"] or e["_alias_of"] is not None:
                continue
            X_in = np.asarray(e["X_init_4x4"], dtype=np.float64)
            reused = (
                _try_reuse_exp113c_budget(seq_s, "FALL", X_in, X_gt)
                if group == "114f_FALL"
                else None
            )
            if reused is not None:
                n_exp113c_reused += 1
                runs[e["condition_id"]] = {
                    "condition_id": e["condition_id"],
                    "init_ok": True,
                    "init_fp": e["_fp"],
                    "alias_of": None,
                    "X_init_4x4": X_in.tolist(),
                    **reused,
                    "meta": {
                        k: v for k, v in e.items()
                        if k not in ("condition_id", "init_ok", "X_init_4x4", "_fp", "_alias_of")
                    },
                }
            else:
                need_stream.append(e)

        cache_info: dict[str, Any] = {}
        if need_stream:
            stream_cache, valid_fids, cache_info = prepare_fall_streaming_cache(
                seq_s, workers=workers, img_dir=img_dir
            )
            cache_build_s = float(cache_info["build_s"])
            dt_disk_tmp_mib = float(cache_info["dt_bin_bytes"]) / (1024.0 ** 2)
            try:
                from types import SimpleNamespace

                # Build read-only np.memmap-backed vectorized adapter when all frames share (W, H)
                # (zero extra RAM copy; reuses bit-exact solve_dt_refine_inmem for ~8-12x speedup)
                memmap_cache = None
                dt_flat_mm = None
                shapes_set = {
                    (int(stream_cache.meta["frames"][str(f)]["W"]), int(stream_cache.meta["frames"][str(f)]["H"]))
                    for f in valid_fids
                } if valid_fids else set()
                if len(shapes_set) == 1:
                    u_w, u_h = next(iter(shapes_set))
                    expected_bytes = len(valid_fids) * u_h * u_w * 4
                    if int(cache_info["dt_bin_bytes"]) == expected_bytes:
                        dt_flat_mm = np.memmap(
                            stream_cache.dt_bin_path, dtype=np.float32, mode="r"
                        )
                        pts_by_fid: dict[int, np.ndarray] = {}
                        dt_maps_mm: dict[int, np.ndarray] = {}
                        shapes_mm: dict[int, tuple[int, int]] = {}
                        fid_to_slot: dict[int, int] = {}
                        stride_f = u_h * u_w
                        for slot_i, fid in enumerate(valid_fids):
                            fid_i = int(fid)
                            fr = stream_cache.meta["frames"][str(fid_i)]
                            p0 = int(fr["pts_offset"])
                            pn = int(fr["n_pts"])
                            pts_by_fid[fid_i] = np.ascontiguousarray(
                                stream_cache.pts_data[p0 : p0 + pn], dtype=np.float64
                            )
                            s0 = slot_i * stride_f
                            dt_maps_mm[fid_i] = dt_flat_mm[s0 : s0 + stride_f].reshape((u_h, u_w))
                            shapes_mm[fid_i] = (u_w, u_h)
                            fid_to_slot[fid_i] = slot_i
                        memmap_cache = SimpleNamespace(
                            valid_fids=[int(f) for f in valid_fids],
                            uniform_shape=(u_w, u_h),
                            dt_flat=dt_flat_mm,
                            fid_to_slot=fid_to_slot,
                            pts_by_fid=pts_by_fid,
                            dt_maps=dt_maps_mm,
                            shapes=shapes_mm,
                        )

                try:
                    if memmap_cache is not None:
                        for e in need_stream:
                            X_in = np.asarray(e["X_init_4x4"], dtype=np.float64)
                            _, rec = solve_dt_refine_inmem(
                                X_in, memmap_cache, K, X_gt  # type: ignore[arg-type]
                            )
                            solver_total_s += float(rec["dt_opt_total_s"])
                            runs[e["condition_id"]] = {
                                "condition_id": e["condition_id"],
                                "init_ok": True,
                                "init_fp": e["_fp"],
                                "alias_of": None,
                                "X_init_4x4": X_in.tolist(),
                                "reused_exp113c": False,
                                **rec,
                                "meta": {
                                    k: v for k, v in e.items()
                                    if k not in ("condition_id", "init_ok", "X_init_4x4", "_fp", "_alias_of")
                                },
                            }
                    else:
                        with stream_cache:
                            for e in need_stream:
                                X_in = np.asarray(e["X_init_4x4"], dtype=np.float64)
                                X_fin, sres = solve_dt_refine_streaming(
                                    X_in, valid_fids, stream_cache, K, X_gt
                                )
                                rec = _augment_streaming_record(X_in, X_fin, sres, X_gt)
                                solver_total_s += float(rec["dt_opt_total_s"])
                                runs[e["condition_id"]] = {
                                    "condition_id": e["condition_id"],
                                    "init_ok": True,
                                    "init_fp": e["_fp"],
                                    "alias_of": None,
                                    "X_init_4x4": X_in.tolist(),
                                    "reused_exp113c": False,
                                    **rec,
                                    "meta": {
                                        k: v for k, v in e.items()
                                        if k not in ("condition_id", "init_ok", "X_init_4x4", "_fp", "_alias_of")
                                    },
                                }
                finally:
                    del memmap_cache
                    del dt_flat_mm
            finally:
                cleanup_fall_streaming_cache(stream_cache)
                dt_tmp_cleaned = True

        # Fill F0 and aliases in entry order
        for e in entries:
            cid = e["condition_id"]
            if cid in runs:
                continue
            if not e["init_ok"]:
                runs[cid] = _make_f0_record(e, e["_fp"])
            elif e["_alias_of"] is not None:
                canon = runs[e["_alias_of"]]
                copied = dict(canon)
                copied["condition_id"] = cid
                copied["alias_of"] = e["_alias_of"]
                copied["meta"] = {
                    k: v for k, v in e.items()
                    if k not in ("condition_id", "init_ok", "X_init_4x4", "_fp", "_alias_of")
                }
                runs[cid] = copied

        n_fids_req = cache_info.get("n_fids_requested")
        n_valid_frames = cache_info.get("n_valid_frames")
    else:
        dt_cache = InMemoryBudgetDTCache(seq_s, budget_name, workers=workers, img_dir=img_dir)
        cache_build_s = float(dt_cache.build_s)
        dt_ram_mib = float(dt_cache.dt_ram_bytes + dt_cache.pts_ram_bytes) / (1024.0 ** 2)
        n_fids_req = dt_cache.n_fids_requested
        n_valid_frames = dt_cache.n_valid_frames

        # Track final active keys for 114a_f384 common-support computations
        final_active_keys_cache: dict[str, np.ndarray] = {}

        for e in entries:
            cid = e["condition_id"]
            if not e["init_ok"]:
                runs[cid] = _make_f0_record(e, e["_fp"])
                continue
            if e["_alias_of"] is not None:
                canon = runs[e["_alias_of"]]
                copied = dict(canon)
                copied["condition_id"] = cid
                copied["alias_of"] = e["_alias_of"]
                copied["meta"] = {
                    k: v for k, v in e.items()
                    if k not in ("condition_id", "init_ok", "X_init_4x4", "_fp", "_alias_of")
                }
                runs[cid] = copied
                continue

            X_in = np.asarray(e["X_init_4x4"], dtype=np.float64)
            X_fin, rec = solve_dt_refine_inmem(X_in, dt_cache, K, X_gt)
            solver_total_s += float(rec["dt_opt_total_s"])
            runs[cid] = {
                "condition_id": cid,
                "init_ok": True,
                "init_fp": e["_fp"],
                "alias_of": None,
                "X_init_4x4": X_in.tolist(),
                "reused_exp113c": False,
                **rec,
                "meta": {
                    k: v for k, v in e.items()
                    if k not in ("condition_id", "init_ok", "X_init_4x4", "_fp", "_alias_of")
                },
            }

        # For 114a_f384, compute common-support cost & Jaccard vs GT_DT (A0_GT_DT final)
        # and vs FULL_DT (EXP-113C FALL I2 final) while dt_cache is hot in RAM.
        if group == "114a_f384":
            sup_bundles: dict[str, dict[str, Any]] = {}
            a0 = runs.get("A0_GT_DT")
            if a0 and a0.get("init_ok") and a0.get("X_final_4x4") is not None:
                sup_bundles["gt_dt"] = prepare_support_bundle(
                    np.asarray(a0["X_final_4x4"], dtype=np.float64), dt_cache, K
                )
                support_meta["gt_dt_source"] = "A0_GT_DT.X_final_4x4"
                support_meta["gt_dt_n_active"] = sup_bundles["gt_dt"]["n_active"]
                support_meta["gt_dt_self_cost"] = sup_bundles["gt_dt"]["support_self_cost"]
            else:
                # Fallback to raw X_gt if A0_GT_DT wasn't included in subset
                sup_bundles["gt_dt"] = prepare_support_bundle(X_gt, dt_cache, K)
                support_meta["gt_dt_source"] = "X_gt_raw_fallback"
                support_meta["gt_dt_n_active"] = sup_bundles["gt_dt"]["n_active"]
                support_meta["gt_dt_self_cost"] = sup_bundles["gt_dt"]["support_self_cost"]

            ref_p = EXP113_PART_C_CACHE / f"seq_{seq_s}.json"
            if ref_p.is_file():
                ref = load_exp113c_reference(seq_s)
                fall_ref = ref.get("budgets", {}).get("FALL", {})
                fall_last = fall_ref.get("I2") or fall_ref.get("I1")
                if fall_last and fall_last.get("X_after_4x4") is not None:
                    sup_bundles["full_dt"] = prepare_support_bundle(
                        np.asarray(fall_last["X_after_4x4"], dtype=np.float64), dt_cache, K
                    )
                    support_meta["full_dt_source"] = "EXP113C.FALL.X_final_4x4"
                    support_meta["full_dt_n_active"] = sup_bundles["full_dt"]["n_active"]
                    support_meta["full_dt_self_cost"] = sup_bundles["full_dt"]["support_self_cost"]

            for cid, r in runs.items():
                if not r.get("init_ok") or r.get("X_final_4x4") is None:
                    continue
                if r.get("alias_of") is not None:
                    canon = runs[r["alias_of"]]
                    for k in (
                        "common_support_cost_vs_gt_dt",
                        "active_jaccard_vs_gt_dt",
                        "support_diag_vs_gt_dt",
                        "common_support_cost_vs_full_dt",
                        "active_jaccard_vs_full_dt",
                        "support_diag_vs_full_dt",
                    ):
                        if k in canon:
                            r[k] = canon[k]
                    continue

                X_fin = np.asarray(r["X_final_4x4"], dtype=np.float64)
                fp_fin = pose_fingerprint(X_fin)
                if fp_fin not in final_active_keys_cache:
                    act_e, _, _, _, _ = _collect_active_inmem(X_fin, dt_cache, K)
                    final_active_keys_cache[fp_fin] = _active_set_keys(act_e)
                ak_eval = final_active_keys_cache[fp_fin]

                if "gt_dt" in sup_bundles:
                    sd = eval_cost_on_precollected_support(
                        X_fin, sup_bundles["gt_dt"], dt_cache, K, eval_active_keys=ak_eval
                    )
                    r["common_support_cost_vs_gt_dt"] = sd["cost_on_support"]
                    r["active_jaccard_vs_gt_dt"] = sd["active_set_jaccard"]
                    r["support_diag_vs_gt_dt"] = sd
                if "full_dt" in sup_bundles:
                    sd = eval_cost_on_precollected_support(
                        X_fin, sup_bundles["full_dt"], dt_cache, K, eval_active_keys=ak_eval
                    )
                    r["common_support_cost_vs_full_dt"] = sd["cost_on_support"]
                    r["active_jaccard_vs_full_dt"] = sd["active_set_jaccard"]
                    r["support_diag_vs_full_dt"] = sd

    parity_info = (
        _check_exp113c_f384_parity(seq_s, runs)
        if group == "114a_f384"
        else {"available": False}
    )

    rss_mib = peak_rss_mib()
    wall_s = time.perf_counter() - t_wall0
    n_solved = n_unique_ok - n_exp113c_reused
    ms_per_pose = (solver_total_s * 1000.0 / n_solved) if n_solved > 0 else 0.0

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "schema_version": RUNNER_SCHEMA_VERSION,
        "config_hash": CONFIG_HASH,
        "status": "ok",
        "seq": seq_s,
        "group": group,
        "budget": budget_name,
        "inits_source": inits_source,
        "n_fids_requested": n_fids_req,
        "n_valid_frames": n_valid_frames,
        "counts": {
            "total": len(entries),
            "unique_ok": n_unique_ok,
            "solved_now": n_solved,
            "reused_exp113c": n_exp113c_reused,
            "dedup_aliases": n_dups,
            "f0_failed_init": n_f0,
        },
        "support_meta": support_meta,
        "exp113c_f384_parity": parity_info,
        "runtime_memory": {
            "cache_build_s": round(cache_build_s, 4),
            "solver_total_s": round(solver_total_s, 4),
            "ms_per_unique_pose": round(ms_per_pose, 2),
            "wall_clock_s": round(wall_s, 4),
            "dt_ram_mib": round(dt_ram_mib, 2),
            "dt_disk_tmp_mib": round(dt_disk_tmp_mib, 2),
            "dt_tmp_cleaned": dt_tmp_cleaned,
            "peak_rss_mib": round(rss_mib, 2),
        },
        "runs": runs,
    }

    if save_checkpoint:
        write_json_atomic(ckpt_path, payload)
        print(
            f"[Seq {seq_s} | {group}] SAVED {ckpt_path} | "
            f"total={len(entries)} uniq={n_unique_ok} dup={n_dups} f0={n_f0} "
            f"reused={n_exp113c_reused} | cache={cache_build_s:.2f}s "
            f"solve={solver_total_s:.2f}s ({ms_per_pose:.1f} ms/pose) | "
            f"rss={rss_mib:.1f} MiB",
            flush=True,
        )
    return payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def _parse_seqs(raw: str) -> list[str]:
    s = raw.strip()
    if s.lower() == "all":
        return list(ALL_SEQS)
    parts = [p.strip().zfill(2) for p in s.split(",") if p.strip()]
    for p in parts:
        if p not in ALL_SEQS:
            raise ValueError(f"Unknown seq '{p}'. Valid: {list(ALL_SEQS)}")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPADE-EXP-114 Agent C: Fast Bit-Exact DT Execution Runner"
    )
    parser.add_argument(
        "--group",
        type=str,
        required=True,
        choices=list(VALID_GROUPS),
        help="Execution group",
    )
    parser.add_argument(
        "--seq",
        type=str,
        required=True,
        help="Sequence ID (e.g. '04'), comma-separated list, or 'all'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker threads for image loading & DT map computation (default: 1)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip sequences with valid up-to-date checkpoint JSON",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print batch & deduplication plan without running solver",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Optional comma-separated subset of condition_ids to run",
    )
    parser.add_argument(
        "--inits-path",
        type=str,
        default=None,
        help="Optional explicit path to init JSON file (single-seq only)",
    )
    args = parser.parse_args()

    seqs = _parse_seqs(args.seq)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()] if args.conditions else None
    inits_p = Path(args.inits_path) if args.inits_path else None
    if inits_p is not None and len(seqs) != 1:
        raise ValueError("--inits-path can only be used with a single --seq")

    RUNS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        run_seq_batch(
            seq,
            args.group,
            inits_path=inits_p,
            conditions=conds,
            workers=max(1, int(args.workers)),
            resume=args.resume,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
