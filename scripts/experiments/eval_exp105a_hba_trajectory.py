#!/usr/bin/env python3
"""SPADE-EXP-105A: Sequence-level & Window-level Trajectory Evaluation for HBA vs GLIM/BALM2/PGO.

Modes:
  --baseline-only : Evaluate L0_GLIM, L1_BALM_LOCAL, L2_BALM_PGO only and verify
                    exact regression against EXP-104B reference outputs.
  (default)       : Full evaluation adding L3_HBA loaded from
                    results/exp105a_hba_trajectory_20261224/trajectories/{seq}/.

Conventions & Explicit Documentation:
  - Pose convention: T_world_lidar (4x4 SE(3)), quaternion text format `xyzw`
    (`timestamp tx ty tz qx qy qz qw`), matching GLIM `odom_lidar.txt`.
  - Rigid SE(3) Umeyama alignment: fixed scale = 1, det(R) = +1 (NO Sim(3)).
  - Multi-lag RPE by **original KITTI Frame ID difference** `lag` (NOT array index):
    for pair (fi, fj) with fj - fi == lag:
      dT_gt  = inv(T_gt[fi]) @ T_gt[fj]
      dT_est = inv(T_est[fi]) @ T_est[fj]
      E_ij   = inv(dT_gt) @ dT_est
      e_t    = E_ij[:3, 3]   (signed components in [X=forward, Y=left/lateral, Z=up/vertical])
    Note: mathematically, E_ij[:3, 3] = R_gt_ij^T @ (t_est_ij - t_gt_ij), which is
    expressed in GT frame j LiDAR axes (identical to GT frame i axes on straight
    driving, differing by R_gt_ij during yaw turns). For transparency, we also
    record the frame-i translation residual e_t_fi = dT_est[:3, 3] - dT_gt[:3, 3]
    in companion `*_fi_cm` columns.
  - KITTI-style distance drift: computed on exact common_fids using GT cumulative
    path length s[k] at target distances (100, 200, ..., 800 m). Differences vs
    official KITTI odometry devkit:
      1) Evaluated on common GLIM/HBA frames (no missing-frame pose interpolation).
      2) Start frames sampled at step_stride=10 frames (devkit steps every frame).
      3) Segment denominator uses exact actual path length `ds = s[k1] - s[k0]`
         for the first k1 with ds >= L (and skips segments where the final step
         jump exceeds 5.0 m due to frame gaps).
      4) Returns NaN when no valid segment of length >= L exists.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_map_and_calib import DEFAULT_EXP104_CACHE, KITTI, load_gt_lidar_poses
from exp104_window_and_pgo import (
    generate_windows_w2,
    project_so3,
    se3_inv,
    so3_log,
    solve_segment_pgo,
)
from exp104b_metrics import (
    RPE_LAGS as EXP104B_RPE_LAGS,
    check_se3_orthonormality,
    common_frame_intersection,
    compute_path_length_m,
    eval_anchor_relative,
    eval_ate_se3,
    eval_common_pair_rpe,
    eval_first_frame_aligned,
    se3_umeyama_align,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv

DEFAULT_OUT_DIR = ROOT / "results/exp105a_hba_trajectory_20261224"
DEFAULT_HBA_DIR = DEFAULT_OUT_DIR / "trajectories"
EXP104B_DIR = ROOT / "results/exp104b_trajectory_audit_20261224"
DEFAULT_TRACE_PATH = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp105a_eval_traces.json"
)

SEQ_RPE_LAGS: tuple[int, ...] = (1, 2, 5, 10, 20, 40, 80)
WIN_RPE_LAGS: tuple[int, ...] = (2, 10, 20, 30, 40, 60)
KITTI_DISTANCES_M: tuple[float, ...] = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0)
SLIP_THRESHOLDS_M: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)
KNOWN_SLIP_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("01", 0, 7),
    ("01", 0, 8),
    ("01", 0, 13),
    ("02", 9, 1),
    ("02", 22, 2),
)
TRACE_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("01", 0, 7),
    ("01", 0, 8),
    ("02", 9, 1),
)
SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": tuple(ALL_SEQS),
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Seq_01": ("01",),
    "Seq_02": ("02",),
    "Seq_04": ("04",),
}


# ---------------------------------------------------------------------------
# Quaternion, Pose I/O, Validation, Immutability, & Cache Helpers
# ---------------------------------------------------------------------------
def quat_xyzw_to_wxyz(q_xyzw: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    q = np.asarray(q_xyzw, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), got {q.shape}")
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_wxyz_to_xyzw(q_wxyz: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), got {q.shape}")
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def pose_row_to_se3(row_xyzw: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert [timestamp, tx, ty, tz, qx, qy, qz, qw] to 4x4 SE(3)."""
    r = np.asarray(row_xyzw, dtype=np.float64)
    if r.shape != (8,):
        raise ValueError(f"Expected 8-element pose row, got shape {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("Non-finite values in pose row")
    t = r[1:4]
    q = r[4:8]
    q_norm = float(np.linalg.norm(q))
    if q_norm < 1e-8:
        raise ValueError(f"Degenerate quaternion norm {q_norm}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(q / q_norm).as_matrix()
    T[:3, 3] = t
    return T


def se3_to_pose_row(T: NDArray[np.float64], timestamp_s: float = 0.0) -> NDArray[np.float64]:
    """Convert 4x4 SE(3) to [timestamp, tx, ty, tz, qx, qy, qz, qw]."""
    Tm = np.asarray(T, dtype=np.float64)
    if Tm.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) matrix, got {Tm.shape}")
    q = Rotation.from_matrix(project_so3(Tm[:3, :3])).as_quat()  # xyzw
    return np.array(
        [float(timestamp_s), Tm[0, 3], Tm[1, 3], Tm[2, 3], q[0], q[1], q[2], q[3]],
        dtype=np.float64,
    )


def validate_hba_frame_alignment(
    frame_ids: Sequence[int],
    timestamps_s: Sequence[float],
    times_kitti: NDArray[np.float64],
    *,
    time_offset_s: float = 1.0,
    max_dt_ms: float = 1.0,
) -> dict[str, Any]:
    """Validate strictly ascending unique KITTI frame IDs and timestamp alignment."""
    fids = [int(f) for f in frame_ids]
    ts = np.asarray(timestamps_s, dtype=np.float64)
    if len(fids) != len(ts):
        raise ValueError(f"Length mismatch: frame_ids={len(fids)} vs timestamps={len(ts)}")
    if len(fids) == 0:
        raise ValueError("Empty frame_ids")
    is_strictly_ascending = all(fids[i] < fids[i + 1] for i in range(len(fids) - 1))
    n_dups = len(fids) - len(set(fids))
    n_oob = sum(1 for f in fids if f < 0 or f >= len(times_kitti))
    if not is_strictly_ascending or n_dups > 0 or n_oob > 0:
        return {
            "ok": False,
            "n_frames": len(fids),
            "is_strictly_ascending": is_strictly_ascending,
            "n_dups": n_dups,
            "n_oob": n_oob,
            "max_dt_ms": float("nan"),
            "med_dt_ms": float("nan"),
        }
    dt_ms = np.abs(ts - (times_kitti[fids] + time_offset_s)) * 1e3
    # Also allow offset=0 in case caller already stripped GLIM's +1.0s offset
    dt0_ms = np.abs(ts - times_kitti[fids]) * 1e3
    if float(np.median(dt0_ms)) < float(np.median(dt_ms)):
        dt_ms = dt0_ms
        detected_offset = 0.0
    else:
        detected_offset = time_offset_s
    max_dt = float(np.max(dt_ms))
    med_dt = float(np.median(dt_ms))
    return {
        "ok": bool(max_dt <= max_dt_ms),
        "n_frames": len(fids),
        "is_strictly_ascending": True,
        "n_dups": 0,
        "n_oob": 0,
        "detected_offset_s": detected_offset,
        "med_dt_ms": med_dt,
        "max_dt_ms": max_dt,
    }


def load_hba_trajectory(seq_dir: Path) -> tuple[dict[int, NDArray[np.float64]], NDArray[np.float64], dict[str, Any]]:
    """Load HBA trajectory package following the frozen shared interface."""
    odom_path = seq_dir / "odom_lidar_hba.txt"
    fids_path = seq_dir / "frame_ids.csv"
    meta_path = seq_dir / "pose_metadata.json"
    for p in (odom_path, fids_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing HBA output file: {p}")

    raw = np.loadtxt(odom_path, dtype=np.float64, ndmin=2)
    if raw.shape[1] != 8:
        raise ValueError(f"Expected 8 columns in {odom_path}, got {raw.shape}")

    with fids_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(raw):
        raise ValueError(f"Row count mismatch: {odom_path}={len(raw)} vs {fids_path}={len(rows)}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fids = [int(r["frame_id"]) for r in rows]
    row_idxs = [int(r["row_idx"]) for r in rows]
    if row_idxs != list(range(len(raw))):
        raise ValueError(f"Non-contiguous row_idx in {fids_path}")
    if len(fids) != len(set(fids)):
        raise ValueError(f"Duplicate frame_id in {fids_path}")

    poses_by_fid: dict[int, NDArray[np.float64]] = {}
    timestamps = raw[:, 0].copy()
    for i, fid in enumerate(fids):
        poses_by_fid[fid] = pose_row_to_se3(raw[i])

    # Check orthonormality
    arr = np.array([poses_by_fid[f] for f in fids], dtype=np.float64)
    ortho = check_se3_orthonormality(arr)
    if ortho["n_nonfinite"] > 0 or ortho["max_ortho_err"] > 1e-4 or ortho["min_det"] < 0.999 or ortho["max_det"] > 1.001:
        raise ValueError(f"Invalid SE(3) poses in {odom_path}: {ortho}")
    meta["_loaded_ortho"] = ortho
    meta["_frame_ids"] = fids
    return poses_by_fid, timestamps, meta


def compute_hba_layer_plan(n_frames: int, *, win_size: int = 10, gap: int = 5) -> list[dict[str, int]]:
    """Compute nominal HBA hierarchical layer counts for `n_frames` (sliding window with tail)."""
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    if win_size < 2 or gap < 1:
        raise ValueError(f"Invalid win_size={win_size}, gap={gap}")
    layers: list[dict[str, int]] = []
    cur = int(n_frames)
    layer_idx = 0
    while True:
        if cur <= win_size:
            layers.append({"layer": layer_idx, "n_in": cur, "n_windows": 1, "n_tail_rem": 0})
            break
        n_full = (cur - win_size) // gap + 1
        last_start = (n_full - 1) * gap
        last_end = last_start + win_size
        tail_rem = max(0, cur - last_end)
        n_win = n_full + (1 if tail_rem > 0 else 0)
        layers.append({"layer": layer_idx, "n_in": cur, "n_windows": n_win, "n_tail_rem": tail_rem})
        if n_win <= 1:
            break
        cur = n_win
        layer_idx += 1
    return layers


def compute_cache_fingerprint(
    frame_ids: Sequence[int],
    T_init: NDArray[np.float64],
    params: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 fingerprint for pose/window cache validation."""
    h = hashlib.sha256()
    h.update(json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(np.asarray(frame_ids, dtype=np.int64).tobytes())
    h.update(np.round(np.asarray(T_init, dtype=np.float64), 10).tobytes())
    return h.hexdigest()[:16]


def verify_cache_fingerprint(cached_meta: dict[str, Any], expected_fingerprint: str) -> bool:
    return str(cached_meta.get("fingerprint", "")) == str(expected_fingerprint)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_runner_excludes_gt(runner_path: Path) -> dict[str, Any]:
    """Static contract check verifying an HBA runner script does not feed GT poses/paths."""
    text = runner_path.read_text(encoding="utf-8")
    # Strip comments and docstrings roughly via line filtering for comment lines
    code_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    code = "\n".join(code_lines)
    forbidden = (
        r"data_odometry_poses",
        r"load_gt_lidar_poses",
        r"kitti_gt_camera_lidar",
    )
    hits = [pat for pat in forbidden if re.search(pat, code)]
    return {"path": str(runner_path), "ok": len(hits) == 0, "forbidden_hits": hits}


# ---------------------------------------------------------------------------
# Core Statistical & Metric Helpers
# ---------------------------------------------------------------------------
def _full_dist_stats(vals: NDArray[np.float64], prefix: str, unit: str) -> dict[str, float]:
    keys = ("rmse", "mean", "med", "p90", "p95", "p99", "max")
    if len(vals) == 0:
        return {f"{prefix}_{k}_{unit}": float("nan") for k in keys}
    return {
        f"{prefix}_rmse_{unit}": float(np.sqrt(np.mean(vals * vals))),
        f"{prefix}_mean_{unit}": float(np.mean(vals)),
        f"{prefix}_med_{unit}": float(np.median(vals)),
        f"{prefix}_p90_{unit}": float(np.percentile(vals, 90)),
        f"{prefix}_p95_{unit}": float(np.percentile(vals, 95)),
        f"{prefix}_p99_{unit}": float(np.percentile(vals, 99)),
        f"{prefix}_max_{unit}": float(np.max(vals)),
    }


def eval_ate_se3_extended(T_est: NDArray[np.float64], T_gt: NDArray[np.float64]) -> dict[str, Any]:
    """Rigid SE(3) Umeyama ATE (scale=1) with extended percentiles (P90/P95/P99/Max) in cm & m."""
    Te = np.asarray(T_est, dtype=np.float64)
    Tg = np.asarray(T_gt, dtype=np.float64)
    T_align, diag = se3_umeyama_align(Te[:, :3, 3], Tg[:, :3, 3])
    R_al = T_align[:3, :3]
    t_al = T_align[:3, 3]
    p_aligned = Te[:, :3, 3] @ R_al.T + t_al
    e_t_m = np.linalg.norm(Tg[:, :3, 3] - p_aligned, axis=1)
    e_t_cm = e_t_m * 100.0
    R_aligned = np.einsum("ij,njk->nik", R_al, Te[:, :3, :3])
    e_r_deg = np.array(
        [math.degrees(float(np.linalg.norm(so3_log(Tg[i, :3, :3].T @ R_aligned[i])))) for i in range(len(Te))],
        dtype=np.float64,
    )
    out: dict[str, Any] = {"n_poses": int(len(Te))}
    out.update(_full_dist_stats(e_t_cm, "ate_t", "cm"))
    out.update(_full_dist_stats(e_t_m, "ate_t", "m"))
    out.update(_full_dist_stats(e_r_deg, "ate_r", "deg"))
    out.update(diag)
    return out


def eval_rpe_by_frame_id_lag(
    T_est_by_fid: dict[int, NDArray[np.float64]],
    T_gt_all: NDArray[np.float64],
    common_fids: Sequence[int],
    lags: Sequence[int] = SEQ_RPE_LAGS,
) -> dict[int, dict[str, Any]]:
    """Compute multi-lag RPE by original KITTI Frame ID difference `fj - fi == lag`.

    Signed forward/lateral/vertical translation error uses the exact specified formula:
        E_ij = inv(dT_gt) @ dT_est
        e_t  = E_ij[:3, 3]   (in meters; reported in cm)
    Plus companion frame-i axis difference `e_t_fi = dT_est[:3, 3] - dT_gt[:3, 3]`.
    """
    fset = {int(f) for f in common_fids if int(f) in T_est_by_fid and np.isfinite(T_est_by_fid[int(f)]).all()}
    sorted_fids = sorted(fset)
    out: dict[int, dict[str, Any]] = {}

    for lag in lags:
        lg = int(lag)
        t_norm_cm, r_deg_list = [], []
        e_xyz_cm, e_fi_xyz_cm = [], []
        for fi in sorted_fids:
            fj = fi + lg
            if fj not in fset:
                continue
            dT_gt = se3_inv(T_gt_all[fi]) @ T_gt_all[fj]
            dT_est = se3_inv(T_est_by_fid[fi]) @ T_est_by_fid[fj]
            E_ij = se3_inv(dT_gt) @ dT_est
            e_t = E_ij[:3, 3]
            e_fi = dT_est[:3, 3] - dT_gt[:3, 3]
            t_norm_cm.append(float(np.linalg.norm(e_t)) * 100.0)
            r_deg_list.append(math.degrees(float(np.linalg.norm(so3_log(E_ij[:3, :3])))))
            e_xyz_cm.append(e_t * 100.0)
            e_fi_xyz_cm.append(e_fi * 100.0)

        ta = np.asarray(t_norm_cm, dtype=np.float64)
        ra = np.asarray(r_deg_list, dtype=np.float64)
        rec: dict[str, Any] = {"lag_frames": lg, "n_pairs": int(len(ta))}
        rec.update(_full_dist_stats(ta, "rpe_t", "cm"))
        rec.update(_full_dist_stats(ra, "rpe_r", "deg"))
        if len(e_xyz_cm) > 0:
            ex = np.asarray(e_xyz_cm, dtype=np.float64)
            ef = np.asarray(e_fi_xyz_cm, dtype=np.float64)
            for idx, ax_name in enumerate(("fwd", "lat", "vert")):
                rec[f"e_{ax_name}_mean_cm"] = float(np.mean(ex[:, idx]))
                rec[f"e_{ax_name}_med_cm"] = float(np.median(ex[:, idx]))
                rec[f"e_{ax_name}_abs_med_cm"] = float(np.median(np.abs(ex[:, idx])))
                rec[f"e_{ax_name}_rmse_cm"] = float(np.sqrt(np.mean(ex[:, idx] ** 2)))
                rec[f"e_{ax_name}_fi_mean_cm"] = float(np.mean(ef[:, idx]))
                rec[f"e_{ax_name}_fi_med_cm"] = float(np.median(ef[:, idx]))
        else:
            for ax_name in ("fwd", "lat", "vert"):
                for suf in ("mean_cm", "med_cm", "abs_med_cm", "rmse_cm", "fi_mean_cm", "fi_med_cm"):
                    rec[f"e_{ax_name}_{suf}"] = float("nan")
        out[lg] = rec
    return out


def eval_kitti_distance_drift(
    T_est_by_fid: dict[int, NDArray[np.float64]],
    T_gt_all: NDArray[np.float64],
    common_fids: Sequence[int],
    *,
    distances: Sequence[float] = KITTI_DISTANCES_M,
    step_stride: int = 10,
    max_end_step_gap_m: float = 5.0,
) -> list[dict[str, Any]]:
    """Compute KITTI-style distance drift % and deg/100m using GT cumulative path length.

    Differences vs official KITTI devkit are documented in module docstring:
    exact common frame IDs, stride=10 start frames, no sub-frame pose interpolation,
    actual segment length ds = s[k1] - s[k0] >= L as denominator.
    """
    fids = sorted(int(f) for f in common_fids if int(f) in T_est_by_fid)
    n = len(fids)
    if n < 2:
        return [
            {
                "distance_m": float(L),
                "n_segments": 0,
                "t_drift_pct_mean": float("nan"),
                "t_drift_pct_med": float("nan"),
                "t_drift_pct_max": float("nan"),
                "r_drift_deg_per_100m_mean": float("nan"),
                "r_drift_deg_per_100m_med": float("nan"),
                "r_drift_deg_per_100m_max": float("nan"),
            }
            for L in distances
        ]

    pts = T_gt_all[fids, :3, 3]
    step_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(step_d)])

    rows: list[dict[str, Any]] = []
    for L in distances:
        Lf = float(L)
        t_pcts, r_100m = [], []
        for k0 in range(0, n - 1, max(1, int(step_stride))):
            target = cum_s[k0] + Lf
            k1 = int(np.searchsorted(cum_s, target, side="left"))
            if k1 >= n or k1 <= k0:
                continue
            # Guard against huge frame gap crossing the target distance
            if step_d[k1 - 1] > max_end_step_gap_m:
                continue
            ds = float(cum_s[k1] - cum_s[k0])
            if ds < Lf or ds <= 1e-6:
                continue
            fi, fj = fids[k0], fids[k1]
            dT_gt = se3_inv(T_gt_all[fi]) @ T_gt_all[fj]
            dT_est = se3_inv(T_est_by_fid[fi]) @ T_est_by_fid[fj]
            E = se3_inv(dT_gt) @ dT_est
            et_m = float(np.linalg.norm(E[:3, 3]))
            er_deg = math.degrees(float(np.linalg.norm(so3_log(E[:3, :3]))))
            t_pcts.append(100.0 * et_m / ds)
            r_100m.append(100.0 * er_deg / ds)

        if t_pcts:
            ta = np.asarray(t_pcts, dtype=np.float64)
            ra = np.asarray(r_100m, dtype=np.float64)
            rows.append({
                "distance_m": Lf,
                "n_segments": int(len(ta)),
                "t_drift_pct_mean": float(np.mean(ta)),
                "t_drift_pct_med": float(np.median(ta)),
                "t_drift_pct_max": float(np.max(ta)),
                "r_drift_deg_per_100m_mean": float(np.mean(ra)),
                "r_drift_deg_per_100m_med": float(np.median(ra)),
                "r_drift_deg_per_100m_max": float(np.max(ra)),
            })
        else:
            rows.append({
                "distance_m": Lf,
                "n_segments": 0,
                "t_drift_pct_mean": float("nan"),
                "t_drift_pct_med": float("nan"),
                "t_drift_pct_max": float("nan"),
                "r_drift_deg_per_100m_mean": float("nan"),
                "r_drift_deg_per_100m_med": float("nan"),
                "r_drift_deg_per_100m_max": float("nan"),
            })
    return rows


def _bootstrap_ci(vals: NDArray[np.float64], n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    if len(vals) == 1:
        return (float(vals[0]), float(vals[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _wilcoxon_p(vals: NDArray[np.float64]) -> float:
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2 or not np.any(np.abs(vals) > 1e-12):
        return float("nan") if len(vals) < 2 else 1.0
    try:
        return float(wilcoxon(vals).pvalue)
    except Exception:
        return 1.0


def _load_cached_w2_window(spec, cache_dir: Path, seq: str) -> dict[str, Any]:
    """Load cached W2 BALM2 poses directly without invoking balm2_cli."""
    wdir = cache_dir / "balm2_windows" / f"seq_{seq}" / "W2"
    prefix = f"s{spec.seg_id:02d}_w{spec.win_id:02d}_{spec.frame_ids[0]:05d}_{spec.frame_ids[-1]:05d}_"
    matches = sorted(wdir.glob(f"{prefix}*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 cached W2 npz matching {prefix}* in {wdir}, found {len(matches)}")
    npz_path = matches[0]
    meta_path = npz_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    z = np.load(npz_path)
    fids = tuple(int(x) for x in z["frame_ids"])
    if fids != tuple(spec.frame_ids):
        raise ValueError(f"Frame ID mismatch in {npz_path}")
    return {
        "spec": spec,
        "meta": meta,
        "poses_world_lidar": np.asarray(z["poses_balm"], dtype=np.float64),
        "T_glim_win": np.asarray(z["T_glim"], dtype=np.float64),
    }


def _relative_pose_correction_stats(
    d_ref: dict[int, NDArray[np.float64]],
    d_est: dict[int, NDArray[np.float64]],
    common_fids: Sequence[int],
    anchor_fid: int,
) -> dict[str, float]:
    """Signed forward/lateral/vertical correction from GLIM -> est in anchor frame & step-i frame."""
    anc = int(anchor_fid)
    # Anchor-relative comparison: Z_ref = inv(T_ref[a]) @ T_ref[f], Z_est = inv(T_est[a]) @ T_est[f]
    T_ra_inv = se3_inv(d_ref[anc])
    T_ea_inv = se3_inv(d_est[anc])
    step_vecs_cm = []
    anc_vecs_cm = []
    for k, f in enumerate(common_fids):
        Zr = T_ra_inv @ d_ref[f]
        Ze = T_ea_inv @ d_est[f]
        E_anc = se3_inv(Zr) @ Ze
        anc_vecs_cm.append(E_anc[:3, 3] * 100.0)
        if k > 0:
            fp = common_fids[k - 1]
            Sr = se3_inv(d_ref[fp]) @ d_ref[f]
            Se = se3_inv(d_est[fp]) @ d_est[f]
            E_step = se3_inv(Sr) @ Se
            step_vecs_cm.append(E_step[:3, 3] * 100.0)
    av = np.asarray(anc_vecs_cm, dtype=np.float64)
    sv = np.asarray(step_vecs_cm, dtype=np.float64) if step_vecs_cm else np.zeros((1, 3), dtype=np.float64)
    an = np.linalg.norm(av, axis=1)
    sn = np.linalg.norm(sv, axis=1)
    return {
        "corr_anc_fwd_max_abs_cm": float(np.max(np.abs(av[:, 0]))),
        "corr_anc_lat_max_abs_cm": float(np.max(np.abs(av[:, 1]))),
        "corr_anc_vert_max_abs_cm": float(np.max(np.abs(av[:, 2]))),
        "corr_anc_fwd_end_cm": float(av[-1, 0]),
        "corr_anc_lat_end_cm": float(av[-1, 1]),
        "corr_anc_vert_end_cm": float(av[-1, 2]),
        "corr_anc_norm_max_cm": float(np.max(an)),
        "corr_step_fwd_max_abs_cm": float(np.max(np.abs(sv[:, 0]))),
        "corr_step_lat_max_abs_cm": float(np.max(np.abs(sv[:, 1]))),
        "corr_step_vert_max_abs_cm": float(np.max(np.abs(sv[:, 2]))),
        "corr_step_norm_max_cm": float(np.max(sn)),
    }


def _downsample_xz(pts_xyz: NDArray[np.float64], max_pts: int = 600) -> list[list[float]]:
    if len(pts_xyz) <= max_pts:
        idx = np.arange(len(pts_xyz))
    else:
        idx = np.unique(np.linspace(0, len(pts_xyz) - 1, max_pts).round().astype(int))
    # KITTI Odometry world frame (anchored at Cam0): X=right, Y=down, Z=forward -> BEV is (X, Z)
    return [[round(float(pts_xyz[i, 0]), 3), round(float(pts_xyz[i, 2]), 3)] for i in idx]


def _check_exp104b_regression(
    win_ate_rows: list[dict[str, Any]],
    win_anc_rows: list[dict[str, Any]],
    win_rpe_rows: list[dict[str, Any]],
    ref_json_path: Path = EXP104B_DIR / "exp104b_summary.json",
) -> dict[str, Any]:
    """Compare L0/L1/L2 window summaries against EXP-104B reference summary JSON."""
    if not ref_json_path.is_file():
        return {"ok": False, "error": f"Missing reference JSON: {ref_json_path}"}
    ref = json.loads(ref_json_path.read_text(encoding="utf-8"))["window_summary"]
    checks: list[dict[str, Any]] = []
    max_abs_err = 0.0
    for m in ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO"):
        rm = ref[m]
        wa = [r for r in win_ate_rows if r["method"] == m]
        wc = [r for r in win_anc_rows if r["method"] == m]
        wr = [r for r in win_rpe_rows if r["method"] == m]
        got_map = {
            "n_windows": float(len(wa)),
            "n_degenerate_umeyama": float(sum(1 for r in wa if r["is_degenerate"])),
            "ate_t_rmse_med_cm": float(np.median([r["ate_t_rmse_cm"] for r in wa])),
            "ate_t_rmse_mean_cm": float(np.mean([r["ate_t_rmse_cm"] for r in wa])),
            "ate_t_rmse_seqbal_cm": float(np.mean([np.mean([r["ate_t_rmse_cm"] for r in wa if r["seq"] == s]) for s in ALL_SEQS])),
            "anc_t_rmse_med_cm": float(np.median([r["anc_t_rmse_cm"] for r in wc])),
            "anc_t_rmse_mean_cm": float(np.mean([r["anc_t_rmse_cm"] for r in wc])),
            "anc_r_rmse_med_deg": float(np.median([r["anc_r_rmse_deg"] for r in wc])),
            "anc_r_rmse_mean_deg": float(np.mean([r["anc_r_rmse_deg"] for r in wc])),
        }
        for k, gv in got_map.items():
            rv = float(rm[k])
            err = abs(gv - rv)
            max_abs_err = max(max_abs_err, err)
            checks.append({"method": m, "metric": k, "got": gv, "ref": rv, "abs_err": err, "ok": err < 1e-6})
        for lg in ("2", "10", "40"):
            wrl = [r for r in wr if int(r["lag_frames"]) == int(lg)]
            for mk in ("t_rmse_cm", "t_med_cm", "r_rmse_deg", "r_med_deg"):
                gv = float(np.median([r[f"rpe_{mk}"] for r in wrl]))
                rv = float(rm["rpe_win_med"][lg][mk])
                err = abs(gv - rv)
                max_abs_err = max(max_abs_err, err)
                checks.append({"method": m, "metric": f"rpe{lg}_{mk}", "got": gv, "ref": rv, "abs_err": err, "ok": err < 1e-6})
    all_ok = all(c["ok"] for c in checks)
    return {
        "ok": all_ok,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["ok"]),
        "max_abs_err": max_abs_err,
        "failed": [c for c in checks if not c["ok"]],
    }


def _paired_row(
    group: str,
    level: str,
    contrast: str,
    metric: str,
    unit: str,
    vals_a: NDArray[np.float64],
    vals_b: NDArray[np.float64],
    n_boot: int,
) -> dict[str, Any]:
    mask = np.isfinite(vals_a) & np.isfinite(vals_b)
    a = vals_a[mask]
    b = vals_b[mask]
    n = int(len(a))
    if n == 0:
        return {
            "subset": group, "level": level, "contrast": contrast, "metric": metric, "unit": unit,
            "n": 0, "mean_a": float("nan"), "mean_b": float("nan"),
            "mean_diff": float("nan"), "med_diff": float("nan"), "rel_pct": float("nan"),
            "ci95_lo": float("nan"), "ci95_hi": float("nan"), "wilcoxon_p": float("nan"),
            "n_imp": 0, "n_deg": 0, "n_tie": 0,
        }
    d = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    rel_pct = 100.0 * (mean_a - mean_b) / abs(mean_b) if abs(mean_b) > 1e-12 else float("nan")
    ci_lo, ci_hi = _bootstrap_ci(d, n_boot=n_boot, seed=0)
    tol = 1e-12
    n_imp = int(np.sum(d < -tol))
    n_deg = int(np.sum(d > tol))
    n_tie = int(n - n_imp - n_deg)
    return {
        "subset": group, "level": level, "contrast": contrast, "metric": metric, "unit": unit,
        "n": n, "mean_a": mean_a, "mean_b": mean_b,
        "mean_diff": float(np.mean(d)), "med_diff": float(np.median(d)), "rel_pct": rel_pct,
        "ci95_lo": ci_lo, "ci95_hi": ci_hi, "wilcoxon_p": _wilcoxon_p(d),
        "n_imp": n_imp, "n_deg": n_deg, "n_tie": n_tie,
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_evaluation(
    *,
    baseline_only: bool = False,
    hba_dir: Path = DEFAULT_HBA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    trace_path: Path = DEFAULT_TRACE_PATH,
    n_boot: int = 10000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    methods: tuple[str, ...] = ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO") if baseline_only else ("L0_GLIM", "L1_BALM_LOCAL", "L2_BALM_PGO", "L3_HBA")
    seq_methods: tuple[str, ...] = ("L0_GLIM",) if baseline_only else ("L0_GLIM", "L3_HBA")

    seq_quality_rows: list[dict[str, Any]] = []
    seq_rpe_rows: list[dict[str, Any]] = []
    seq_drift_rows: list[dict[str, Any]] = []
    win_quality_rows: list[dict[str, Any]] = []
    win_anc_rows_for_reg: list[dict[str, Any]] = []
    win_rpe_rows_for_reg: list[dict[str, Any]] = []
    slip_rows: list[dict[str, Any]] = []
    hba_meta_by_seq: dict[str, Any] = {}

    win_traces: dict[str, Any] = {}
    seq_bev_traces: dict[str, Any] = {}
    seq_rpe_index: dict[tuple[str, str, int], dict[str, Any]] = {}
    seq_qual_index: dict[tuple[str, str], dict[str, Any]] = {}
    seq_drift_index: dict[tuple[str, str, int], dict[str, Any]] = {}

    for seq in ALL_SEQS:
        base_npz = DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz"
        z_base = np.load(base_npz)
        T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
        boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
        T_gt = load_gt_lidar_poses(seq)
        t_kitti = np.loadtxt(KITTI / f"data_odometry_calib/sequences/{seq}/times.txt", dtype=np.float64)
        n_segs = len(boundaries) - 1

        d_glim_all = {f: T_glim[f] for f in range(len(T_glim))}
        d_hba_all: dict[int, NDArray[np.float64]] | None = None
        if not baseline_only:
            seq_hba_dir = hba_dir / seq
            d_hba_all, hba_ts, hba_meta = load_hba_trajectory(seq_hba_dir)
            align_chk = validate_hba_frame_alignment(hba_meta["_frame_ids"], hba_ts, t_kitti)
            hba_meta["_frame_alignment_check"] = align_chk
            hba_meta_by_seq[seq] = {k: v for k, v in hba_meta.items() if k != "_frame_ids"}
            if not align_chk["ok"]:
                print(f"[WARN] Seq {seq} HBA frame alignment check warning: {align_chk}")

        # ---------------------------------------------------------------
        # Phase 5: Sequence-level evaluation on exact common frame IDs
        # ---------------------------------------------------------------
        if baseline_only:
            seq_common = common_frame_intersection([d_glim_all])
            seq_dict_map = {"L0_GLIM": d_glim_all}
        else:
            assert d_hba_all is not None
            seq_common = common_frame_intersection([d_glim_all, d_hba_all])
            seq_dict_map = {"L0_GLIM": d_glim_all, "L3_HBA": d_hba_all}

        T_gt_seq = T_gt[seq_common]
        seq_path_len_m = compute_path_length_m(T_gt, seq_common)

        bev_entry: dict[str, Any] = {
            "seq": seq,
            "n_common_frames": len(seq_common),
            "gt_path_len_m": round(seq_path_len_m, 2),
            "gt_xz": _downsample_xz(T_gt_seq[:, :3, 3]),
            "methods": {},
        }

        for mname in seq_methods:
            md = seq_dict_map[mname]
            T_arr = np.array([md[f] for f in seq_common], dtype=np.float64)
            ate = eval_ate_se3_extended(T_arr, T_gt_seq)
            ff = eval_first_frame_aligned(T_arr, T_gt_seq)
            q_row = {
                "seq": seq,
                "method": mname,
                "n_common_frames": len(seq_common),
                "gt_path_len_m": round(seq_path_len_m, 3),
                **ate,
                **ff,
                "ff_end_t_m": ff["end_t_cm"] / 100.0,
            }
            seq_quality_rows.append(q_row)
            seq_qual_index[(seq, mname)] = q_row

            # BEV aligned trace (rigid SE(3) Umeyama)
            Ta, _ = se3_umeyama_align(T_arr[:, :3, 3], T_gt_seq[:, :3, 3])
            p_al = T_arr[:, :3, 3] @ Ta[:3, :3].T + Ta[:3, 3]
            bev_entry["methods"][mname] = {
                "xz_umeyama": _downsample_xz(p_al[:, :3]),
                "ate_t_rmse_m": round(ate["ate_t_rmse_m"], 4),
                "ate_r_rmse_deg": round(ate["ate_r_rmse_deg"], 4),
                "end_t_m": round(ff["end_t_cm"] / 100.0, 4),
                "is_degenerate": bool(ate["is_degenerate"]),
            }

            rpe_map = eval_rpe_by_frame_id_lag(md, T_gt, seq_common, SEQ_RPE_LAGS)
            for lg in SEQ_RPE_LAGS:
                rr = {"seq": seq, "method": mname, **rpe_map[lg]}
                seq_rpe_rows.append(rr)
                seq_rpe_index[(seq, mname, lg)] = rr

            d_rows = eval_kitti_distance_drift(md, T_gt, seq_common, distances=KITTI_DISTANCES_M)
            for dr in d_rows:
                rec = {"seq": seq, "method": mname, **dr}
                seq_drift_rows.append(rec)
                seq_drift_index[(seq, mname, int(dr["distance_m"]))] = rec

        seq_bev_traces[seq] = bev_entry

        # ---------------------------------------------------------------
        # Phase 6: Exact EXP-104B Window Comparison (395 W2 windows)
        # ---------------------------------------------------------------
        for sk in range(n_segs):
            a, b = int(boundaries[sk]), int(boundaries[sk + 1])
            specs = generate_windows_w2(sk, a, b, win_size=81, nom_step=60, scan_stride=2)
            sw = [_load_cached_w2_window(sp, DEFAULT_EXP104_CACHE, seq) for sp in specs]
            pgo = solve_segment_pgo(sw, T_glim, steps=(1, 5, 15), max_iters=20)
            pgo_map = {int(f): pgo["T_opt"][i] for i, f in enumerate(pgo["frame_ids"])}

            for wr in sw:
                sp = wr["spec"]
                d_l0 = {int(f): T_glim[int(f)] for f in sp.frame_ids}
                d_l1 = {int(f): wr["poses_world_lidar"][i] for i, f in enumerate(sp.frame_ids)}
                d_l2 = {int(f): pgo_map[int(f)] for f in sp.frame_ids}
                m_dicts: dict[str, dict[int, NDArray[np.float64]]] = {
                    "L0_GLIM": d_l0,
                    "L1_BALM_LOCAL": d_l1,
                    "L2_BALM_PGO": d_l2,
                }
                if not baseline_only:
                    assert d_hba_all is not None
                    m_dicts["L3_HBA"] = {int(f): d_hba_all[int(f)] for f in sp.frame_ids if int(f) in d_hba_all}

                common_fids = common_frame_intersection([m_dicts[m] for m in methods], requested_fids=sp.frame_ids)
                if len(common_fids) != len(sp.frame_ids):
                    raise ValueError(
                        f"Incomplete window frame intersection in Seq {seq} s{sk} w{sp.win_id}: "
                        f"{len(common_fids)}/{len(sp.frame_ids)}"
                    )
                if sp.anchor_frame not in common_fids:
                    raise ValueError(f"Anchor frame {sp.anchor_frame} missing in Seq {seq} s{sk} w{sp.win_id}")

                T_gt_win = T_gt[common_fids]
                win_path_len = compute_path_length_m(T_gt, common_fids)
                pairs_by_lag = {
                    lg: [(f, f + lg) for f in common_fids if (f + lg) in d_l0]
                    for lg in WIN_RPE_LAGS
                }
                f0, f1 = common_fids[0], common_fids[-1]
                Zg_fl = se3_inv(T_gt[f0]) @ T_gt[f1]

                per_method_win: dict[str, dict[str, Any]] = {}
                for mname in methods:
                    md = m_dicts[mname]
                    T_arr = np.array([md[f] for f in common_fids], dtype=np.float64)
                    ate = eval_ate_se3(T_arr, T_gt_win)
                    ff = eval_first_frame_aligned(T_arr, T_gt_win)
                    anc_sum, anc_pf = eval_anchor_relative(md, T_gt, sp.anchor_frame, common_fids)
                    rpe_res = eval_common_pair_rpe(md, T_gt, pairs_by_lag, return_per_pair=False)

                    # First-to-last relative drift (exact E = inv(Zg) @ Ze)
                    Ze_fl = se3_inv(md[f0]) @ md[f1]
                    E_fl = se3_inv(Zg_fl) @ Ze_fl
                    fl_t_cm = float(np.linalg.norm(E_fl[:3, 3])) * 100.0
                    fl_r_deg = math.degrees(float(np.linalg.norm(so3_log(E_fl[:3, :3]))))
                    fl_drift_pct = 100.0 * (fl_t_cm / 100.0) / max(win_path_len, 1e-9)

                    corr = _relative_pose_correction_stats(d_l0, md, common_fids, sp.anchor_frame)

                    row: dict[str, Any] = {
                        "seq": seq,
                        "seg_id": sk,
                        "win_id": sp.win_id,
                        "w_start": sp.w_start,
                        "w_stop": sp.w_stop,
                        "anchor_frame": sp.anchor_frame,
                        "n_frames": len(common_fids),
                        "path_len_m": round(win_path_len, 3),
                        "method": mname,
                        **ate,
                        **ff,
                        **anc_sum,
                        "first_last_t_cm": fl_t_cm,
                        "first_last_r_deg": fl_r_deg,
                        "first_last_drift_pct": fl_drift_pct,
                        **corr,
                    }
                    for lg in (2, 10, 40):
                        rr = rpe_res[lg]
                        row[f"rpe{lg}_n_pairs"] = rr["n_pairs"]
                        row[f"rpe{lg}_t_rmse_cm"] = rr["rpe_t_rmse_cm"]
                        row[f"rpe{lg}_t_med_cm"] = rr["rpe_t_med_cm"]
                        row[f"rpe{lg}_t_max_cm"] = rr["rpe_t_max_cm"]
                        row[f"rpe{lg}_r_rmse_deg"] = rr["rpe_r_rmse_deg"]
                        row[f"rpe{lg}_r_med_deg"] = rr["rpe_r_med_deg"]
                        row[f"rpe{lg}_r_max_deg"] = rr["rpe_r_max_deg"]

                    win_quality_rows.append(row)
                    per_method_win[mname] = row

                    win_anc_rows_for_reg.append({
                        "seq": seq, "seg_id": sk, "win_id": sp.win_id,
                        "method": mname, **anc_sum,
                    })
                    for lg in EXP104B_RPE_LAGS:
                        rr = rpe_res[lg]
                        win_rpe_rows_for_reg.append({
                            "seq": seq, "seg_id": sk, "win_id": sp.win_id,
                            "method": mname, "lag_frames": lg,
                            "rpe_t_rmse_cm": rr["rpe_t_rmse_cm"],
                            "rpe_t_med_cm": rr["rpe_t_med_cm"],
                            "rpe_r_rmse_deg": rr["rpe_r_rmse_deg"],
                            "rpe_r_med_deg": rr["rpe_r_med_deg"],
                        })

                # Capture Phase 7 slip diagnostics for known slip windows or any high-error window
                wkey = (seq, sk, sp.win_id)
                is_known_slip = wkey in KNOWN_SLIP_WINDOWS
                any_large_err = any(
                    per_method_win[m]["ate_t_rmse_cm"] > 30.0 or per_method_win[m]["anc_t_max_cm"] > 100.0
                    for m in methods
                )
                if is_known_slip or any_large_err:
                    for mname in methods:
                        rw = per_method_win[mname]
                        slip_rows.append({
                            "seq": seq,
                            "seg_id": sk,
                            "win_id": sp.win_id,
                            "w_start": sp.w_start,
                            "w_stop": sp.w_stop,
                            "anchor_frame": sp.anchor_frame,
                            "is_known_exp104b_slip": is_known_slip,
                            "method": mname,
                            "path_len_m": rw["path_len_m"],
                            "ate_t_rmse_cm": rw["ate_t_rmse_cm"],
                            "ate_t_max_cm": rw["ate_t_max_cm"],
                            "anc_t_rmse_cm": rw["anc_t_rmse_cm"],
                            "anc_t_max_cm": rw["anc_t_max_cm"],
                            "anc_r_rmse_deg": rw["anc_r_rmse_deg"],
                            "first_last_t_cm": rw["first_last_t_cm"],
                            "first_last_r_deg": rw["first_last_r_deg"],
                            "rpe2_t_max_cm": rw["rpe2_t_max_cm"],
                            "rpe10_t_rmse_cm": rw["rpe10_t_rmse_cm"],
                            "rpe10_t_max_cm": rw["rpe10_t_max_cm"],
                            "corr_anc_fwd_end_cm": rw["corr_anc_fwd_end_cm"],
                            "corr_anc_lat_end_cm": rw["corr_anc_lat_end_cm"],
                            "corr_anc_vert_end_cm": rw["corr_anc_vert_end_cm"],
                            "corr_step_fwd_max_abs_cm": rw["corr_step_fwd_max_abs_cm"],
                            "corr_step_lat_max_abs_cm": rw["corr_step_lat_max_abs_cm"],
                            "corr_step_vert_max_abs_cm": rw["corr_step_vert_max_abs_cm"],
                        })

                # Capture lightweight plotting trace for fig5
                if wkey in TRACE_WINDOWS:
                    tkey = f"seq{seq}_s{sk}_w{sp.win_id}"
                    wt: dict[str, Any] = {
                        "seq": seq,
                        "seg_id": sk,
                        "win_id": sp.win_id,
                        "w_start": sp.w_start,
                        "w_stop": sp.w_stop,
                        "anchor_frame": sp.anchor_frame,
                        "frame_ids": common_fids,
                        "gt_xz": [[round(float(T_gt_win[i, 0, 3]), 4), round(float(T_gt_win[i, 2, 3]), 4)] for i in range(len(common_fids))],
                        "methods": {},
                    }
                    # First-frame aligned trajectories & signed longitudinal error in GT frame i axes
                    f_ref = common_fids[0]
                    T_g0_inv = se3_inv(T_gt[f_ref])
                    for mname in methods:
                        md = m_dicts[mname]
                        T_arr = np.array([md[f] for f in common_fids], dtype=np.float64)
                        T_al = T_gt_win[0] @ se3_inv(T_arr[0])
                        T_ff = np.einsum("ij,njk->nik", T_al, T_arr)
                        long_err_m = []
                        lat_err_m = []
                        for i, f in enumerate(common_fids):
                            dT_g = T_g0_inv @ T_gt[f]
                            dT_e = se3_inv(md[f_ref]) @ md[f]
                            E = se3_inv(dT_g) @ dT_e
                            long_err_m.append(round(float(E[0, 3]), 4))
                            lat_err_m.append(round(float(E[1, 3]), 4))
                        wt["methods"][mname] = {
                            "ff_xz": [[round(float(T_ff[i, 0, 3]), 4), round(float(T_ff[i, 2, 3]), 4)] for i in range(len(common_fids))],
                            "signed_long_err_m": long_err_m,
                            "signed_lat_err_m": lat_err_m,
                            "ate_t_rmse_cm": round(float(per_method_win[mname]["ate_t_rmse_cm"]), 3),
                            "anc_t_max_cm": round(float(per_method_win[mname]["anc_t_max_cm"]), 3),
                        }
                    win_traces[tkey] = wt

    # ---------------------------------------------------------------
    # Verify exact regression against EXP-104B L0/L1/L2
    # ---------------------------------------------------------------
    reg_check = _check_exp104b_regression(win_quality_rows, win_anc_rows_for_reg, win_rpe_rows_for_reg)

    # ---------------------------------------------------------------
    # Window Summary Table (Subsets x Methods x Units)
    # ---------------------------------------------------------------
    win_summary_rows: list[dict[str, Any]] = []
    win_summary_nested: dict[str, dict[str, dict[str, float]]] = {}
    summary_metrics = [
        "ate_t_rmse_cm", "ate_t_max_cm", "ate_r_rmse_deg",
        "anc_t_rmse_cm", "anc_t_max_cm", "anc_r_rmse_deg", "anc_r_max_deg",
        "first_last_t_cm", "first_last_r_deg", "first_last_drift_pct",
        "rpe2_t_rmse_cm", "rpe2_t_med_cm", "rpe2_r_rmse_deg", "rpe2_r_med_deg",
        "rpe10_t_rmse_cm", "rpe10_t_med_cm", "rpe10_r_rmse_deg", "rpe10_r_med_deg",
        "rpe40_t_rmse_cm", "rpe40_t_med_cm", "rpe40_r_rmse_deg", "rpe40_r_med_deg",
    ]
    for sname, s_seqs in SUBSETS.items():
        win_summary_nested[sname] = {}
        for mname in methods:
            rs = [r for r in win_quality_rows if r["seq"] in s_seqs and r["method"] == mname]
            n_win = len(rs)
            n_deg = sum(1 for r in rs if r["is_degenerate"])
            row: dict[str, Any] = {
                "subset": sname,
                "method": mname,
                "n_seqs": len(s_seqs),
                "n_windows": n_win,
                "n_degenerate_umeyama": n_deg,
            }
            for mk in summary_metrics:
                vals = np.array([float(r[mk]) for r in rs], dtype=np.float64)
                vals_fin = vals[np.isfinite(vals)]
                row[f"{mk}__win_med"] = float(np.median(vals_fin)) if len(vals_fin) else float("nan")
                row[f"{mk}__win_mean"] = float(np.mean(vals_fin)) if len(vals_fin) else float("nan")
                row[f"{mk}__win_p95"] = float(np.percentile(vals_fin, 95)) if len(vals_fin) else float("nan")
                row[f"{mk}__win_p99"] = float(np.percentile(vals_fin, 99)) if len(vals_fin) else float("nan")
                row[f"{mk}__win_max"] = float(np.max(vals_fin)) if len(vals_fin) else float("nan")
                per_seq_means = [
                    float(np.mean([float(r[mk]) for r in rs if r["seq"] == s and np.isfinite(float(r[mk]))]))
                    for s in s_seqs
                    if any(r["seq"] == s and np.isfinite(float(r[mk])) for r in rs)
                ]
                row[f"{mk}__seq_equal_mean"] = float(np.mean(per_seq_means)) if per_seq_means else float("nan")
            win_summary_rows.append(row)
            win_summary_nested[sname][mname] = {
                "n_windows": n_win,
                "ate_t_rmse_med_cm": row["ate_t_rmse_cm__win_med"],
                "ate_t_rmse_mean_cm": row["ate_t_rmse_cm__win_mean"],
                "ate_t_rmse_seqbal_cm": row["ate_t_rmse_cm__seq_equal_mean"],
                "ate_t_max_p95_cm": row["ate_t_max_cm__win_p95"],
                "ate_t_max_p99_cm": row["ate_t_max_cm__win_p99"],
                "ate_t_max_max_cm": row["ate_t_max_cm__win_max"],
                "anc_t_rmse_med_cm": row["anc_t_rmse_cm__win_med"],
                "anc_t_rmse_mean_cm": row["anc_t_rmse_cm__win_mean"],
                "anc_t_rmse_seqbal_cm": row["anc_t_rmse_cm__seq_equal_mean"],
                "anc_t_max_p95_cm": row["anc_t_max_cm__win_p95"],
                "anc_t_max_p99_cm": row["anc_t_max_cm__win_p99"],
                "anc_t_max_max_cm": row["anc_t_max_cm__win_max"],
                "anc_r_rmse_med_deg": row["anc_r_rmse_deg__win_med"],
                "anc_r_rmse_mean_deg": row["anc_r_rmse_deg__win_mean"],
                "anc_r_rmse_seqbal_deg": row["anc_r_rmse_deg__seq_equal_mean"],
                "rpe2_t_rmse_med_cm": row["rpe2_t_rmse_cm__win_med"],
                "rpe10_t_rmse_med_cm": row["rpe10_t_rmse_cm__win_med"],
                "rpe40_t_rmse_med_cm": row["rpe40_t_rmse_cm__win_med"],
                "rpe2_r_rmse_med_deg": row["rpe2_r_rmse_deg__win_med"],
                "rpe10_r_rmse_med_deg": row["rpe10_r_rmse_deg__win_med"],
                "rpe40_r_rmse_med_deg": row["rpe40_r_rmse_deg__win_med"],
            }

    # ---------------------------------------------------------------
    # Phase 7: Threshold Exceedance Summary (>0.5, >1, >2, >5 m)
    # ---------------------------------------------------------------
    threshold_summary: dict[str, dict[str, Any]] = {}
    for mname in methods:
        rs = [r for r in win_quality_rows if r["method"] == mname]
        ate_max_m = np.array([r["ate_t_max_cm"] / 100.0 for r in rs], dtype=np.float64)
        anc_max_m = np.array([r["anc_t_max_cm"] / 100.0 for r in rs], dtype=np.float64)
        fl_m = np.array([r["first_last_t_cm"] / 100.0 for r in rs], dtype=np.float64)
        th_rec: dict[str, Any] = {
            "ate_t_max_p95_m": float(np.percentile(ate_max_m, 95)),
            "ate_t_max_p99_m": float(np.percentile(ate_max_m, 99)),
            "ate_t_max_max_m": float(np.max(ate_max_m)),
            "anc_t_max_p95_m": float(np.percentile(anc_max_m, 95)),
            "anc_t_max_p99_m": float(np.percentile(anc_max_m, 99)),
            "anc_t_max_max_m": float(np.max(anc_max_m)),
            "first_last_p95_m": float(np.percentile(fl_m, 95)),
            "first_last_p99_m": float(np.percentile(fl_m, 99)),
            "first_last_max_m": float(np.max(fl_m)),
            "counts": {},
        }
        for th in SLIP_THRESHOLDS_M:
            th_key = f"gt_{th:.1f}m"
            hits_ate = [r for r in rs if r["ate_t_max_cm"] / 100.0 > th]
            hits_anc = [r for r in rs if r["anc_t_max_cm"] / 100.0 > th]
            hits_fl = [r for r in rs if r["first_last_t_cm"] / 100.0 > th]
            th_rec["counts"][th_key] = {
                "ate_t_max_n": len(hits_ate),
                "ate_t_max_seqs": sorted({r["seq"] for r in hits_ate}),
                "anc_t_max_n": len(hits_anc),
                "anc_t_max_seqs": sorted({r["seq"] for r in hits_anc}),
                "first_last_n": len(hits_fl),
                "first_last_seqs": sorted({r["seq"] for r in hits_fl}),
            }
        threshold_summary[mname] = th_rec

    # ---------------------------------------------------------------
    # Phase 8: Paired Statistics (n=11, Non_Hwy_10, Normal_9 — independent seq level!)
    # ---------------------------------------------------------------
    paired_rows: list[dict[str, Any]] = []
    contrasts_win: list[tuple[str, str]] = (
        [("L2_BALM_PGO", "L1_BALM_LOCAL"), ("L2_BALM_PGO", "L0_GLIM"), ("L1_BALM_LOCAL", "L0_GLIM")]
        if baseline_only
        else [
            ("L3_HBA", "L0_GLIM"),
            ("L3_HBA", "L1_BALM_LOCAL"),
            ("L3_HBA", "L2_BALM_PGO"),
            ("L2_BALM_PGO", "L1_BALM_LOCAL"),
            ("L2_BALM_PGO", "L0_GLIM"),
            ("L1_BALM_LOCAL", "L0_GLIM"),
        ]
    )
    short_label = {
        "L0_GLIM": "L0",
        "L1_BALM_LOCAL": "L1",
        "L2_BALM_PGO": "L2",
        "L3_HBA": "L3",
    }
    win_paired_metrics = [
        ("ate_t_rmse_cm", "cm"),
        ("ate_t_max_cm", "cm"),
        ("anc_t_rmse_cm", "cm"),
        ("anc_r_rmse_deg", "deg"),
        ("first_last_t_cm", "cm"),
        ("rpe2_t_rmse_cm", "cm"),
        ("rpe2_t_med_cm", "cm"),
        ("rpe2_r_rmse_deg", "deg"),
        ("rpe10_t_rmse_cm", "cm"),
        ("rpe10_r_rmse_deg", "deg"),
        ("rpe40_t_rmse_cm", "cm"),
        ("rpe40_r_rmse_deg", "deg"),
    ]
    for sname in ("All_11", "Non_Hwy_10", "Normal_9"):
        s_seqs = SUBSETS[sname]
        for ma, mb in contrasts_win:
            cname = f"{short_label[ma]}-{short_label[mb]}"
            for mk, unit in win_paired_metrics:
                for agg_name, agg_fn in (("seq_mean_of_windows", np.mean), ("seq_med_of_windows", np.median)):
                    va = np.array([
                        float(agg_fn([r[mk] for r in win_quality_rows if r["seq"] == s and r["method"] == ma and np.isfinite(r[mk])]))
                        for s in s_seqs
                    ], dtype=np.float64)
                    vb = np.array([
                        float(agg_fn([r[mk] for r in win_quality_rows if r["seq"] == s and r["method"] == mb and np.isfinite(r[mk])]))
                        for s in s_seqs
                    ], dtype=np.float64)
                    paired_rows.append(_paired_row(sname, agg_name, cname, mk, unit, va, vb, n_boot))

    if not baseline_only:
        for sname in ("All_11", "Non_Hwy_10", "Normal_9"):
            s_seqs = SUBSETS[sname]
            for mk, unit in (
                ("ate_t_rmse_m", "m"),
                ("ate_r_rmse_deg", "deg"),
                ("ff_end_t_m", "m"),
                ("ff_t_rmse_cm", "cm"),
                ("end_r_deg", "deg"),
            ):
                va = np.array([seq_qual_index[(s, "L3_HBA")][mk] for s in s_seqs], dtype=np.float64)
                vb = np.array([seq_qual_index[(s, "L0_GLIM")][mk] for s in s_seqs], dtype=np.float64)
                paired_rows.append(_paired_row(sname, "sequence_level", "L3-L0", f"seq_{mk}", unit, va, vb, n_boot))
            for lg in SEQ_RPE_LAGS:
                for mk, unit in (("rpe_t_rmse_cm", "cm"), ("rpe_t_med_cm", "cm"), ("rpe_r_rmse_deg", "deg")):
                    va = np.array([seq_rpe_index[(s, "L3_HBA", lg)][mk] for s in s_seqs], dtype=np.float64)
                    vb = np.array([seq_rpe_index[(s, "L0_GLIM", lg)][mk] for s in s_seqs], dtype=np.float64)
                    paired_rows.append(_paired_row(sname, "sequence_level", "L3-L0", f"seq_rpe{lg}_{mk}", unit, va, vb, n_boot))
            for d_m in (100, 200, 300, 400):
                va = np.array([seq_drift_index[(s, "L3_HBA", d_m)]["t_drift_pct_mean"] for s in s_seqs], dtype=np.float64)
                vb = np.array([seq_drift_index[(s, "L0_GLIM", d_m)]["t_drift_pct_mean"] for s in s_seqs], dtype=np.float64)
                paired_rows.append(_paired_row(sname, "sequence_level", "L3-L0", f"seq_drift{d_m}_t_pct", "pct", va, vb, n_boot))

    # ---------------------------------------------------------------
    # Write CSVs, Trace JSON, and Summary JSON
    # ---------------------------------------------------------------
    write_csv(out_dir / "trajectory_quality_per_seq.csv", seq_quality_rows)
    write_csv(out_dir / "trajectory_rpe_per_lag.csv", seq_rpe_rows)
    write_csv(out_dir / "trajectory_distance_drift.csv", seq_drift_rows)
    write_csv(out_dir / "window_trajectory_quality.csv", win_quality_rows)
    write_csv(out_dir / "window_trajectory_summary.csv", win_summary_rows)
    write_csv(out_dir / "slip_diagnostics.csv", slip_rows)
    write_csv(out_dir / "paired_statistics.csv", paired_rows)

    traces_payload = {
        "mode": "baseline_only" if baseline_only else "full",
        "methods": list(methods),
        "window_traces": win_traces,
        "seq_bev_traces": seq_bev_traces,
    }
    trace_path.write_text(json.dumps(traces_payload, default=json_default), encoding="utf-8")

    summary_payload: dict[str, Any] = {
        "experiment": "SPADE-EXP-105A",
        "mode": "baseline_only" if baseline_only else "full",
        "n_sequences": len(ALL_SEQS),
        "n_windows": len(win_quality_rows) // len(methods),
        "methods": list(methods),
        "seq_methods": list(seq_methods),
        "exp104b_regression_check": reg_check,
        "conventions": {
            "pose_format": "T_world_lidar, whitespace-separated `timestamp tx ty tz qx qy qz qw` (xyzw)",
            "umeyama_alignment": "rigid SE(3), scale=1, det(R)=+1 (NO Sim(3))",
            "rpe_lag_definition": "Original KITTI Frame ID difference fj - fi == lag (NOT array index)",
            "rpe_signed_axes": (
                "Primary e_fwd/e_lat/e_vert use E_ij = inv(dT_gt) @ dT_est, e_t = E_ij[:3, 3] "
                "(KITTI Velodyne +X=fwd, +Y=left/lat, +Z=up/vert; exact frame is GT frame j LiDAR axes, "
                "equal to frame i axes when R_gt_ij ~ I). Companion frame-i residuals e_*_fi_* = dT_est[:3,3] - dT_gt[:3,3] included."
            ),
            "kitti_distance_drift_vs_devkit": (
                "Evaluated on exact common_fids using GT cumulative path length, step_stride=10 start frames, "
                "no sub-frame pose interpolation, denominator=actual ds=s[k1]-s[k0]>=L, skipping target steps with gap>5m."
            ),
            "independent_unit_for_p_values": "n=11 sequences (Non_Hwy_10: n=10, Normal_9: n=9); overlapping windows NOT treated as independent.",
        },
        "window_summary": win_summary_nested,
        "threshold_summary": threshold_summary,
        "hba_metadata_by_seq": hba_meta_by_seq,
        "trace_path": str(trace_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "exp105a_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=json_default),
        encoding="utf-8",
    )

    print(
        f"[EXP-105A] mode={summary_payload['mode']} | seqs={len(ALL_SEQS)} | windows={summary_payload['n_windows']} | "
        f"EXP-104B reg={'PASS' if reg_check['ok'] else 'FAIL'} ({reg_check['n_passed']}/{reg_check['n_checks']}, "
        f"max_err={reg_check['max_abs_err']:.2e}) | elapsed={summary_payload['elapsed_s']}s"
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SPADE-EXP-105A Trajectory Evaluation")
    parser.add_argument("--baseline-only", action="store_true", help="Evaluate L0/L1/L2 only & check EXP-104B regression")
    parser.add_argument("--hba-dir", type=Path, default=DEFAULT_HBA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--trace-path", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()
    run_evaluation(
        baseline_only=args.baseline_only,
        hba_dir=args.hba_dir,
        out_dir=args.out_dir,
        trace_path=args.trace_path,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
