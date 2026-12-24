#!/usr/bin/env python3
"""SPADE-EXP-105B Agent B: Fixed-pose Plane Quality & Held-out Scan Consistency.

Runs the exact frozen EXP-104 fixed-pose adaptive voxel plane extractor
(exp104_plane_extract_cli: voxel_size=2.0, layer_limit=2, min_ps=15,
eigen_ratio=1/16, min_range=0.5, max_range=65.0, heldout_mod=5, heldout_rem=2)
across all 395 W2_OVERLAP windows x 4 pose conditions = 1,580 extractions:
  - P0_GLIM       : raw T_glim poses
  - P1_BALM_LOCAL : cached EXP-104 W2 BALM2 local poses (0 BALM2 CLI calls)
  - P2_BALM_PGO   : solve_segment_pgo(sw, T_glim, steps=(1,5,15), max_iters=20)
  - P3_HBA        : EXP-105A odom_lidar_hba.txt poses (exact W2 frame_ids)

Strict read-only on src/, EXP-104/104B/105A outputs, and exp104_plane_extract_cli.cpp.
Outputs:
  - results/exp105b_hba_calibration_20261224/plane_quality_per_window.csv
  - results/exp105b_hba_calibration_20261224/plane_quality_per_seq.csv
  - results/exp105b_hba_calibration_20261224/heldout_scan_residual.csv
  - results/exp105b_hba_calibration_20261224/plane_support_summary.csv
  - scratch/exp105b_cache/fig4_plane_slices.npz
  - scratch/exp105b_cache/w2_planes/*.npz  (focused inspection windows)
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import concurrent.futures as cf
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes, transform_and_classify_planes
from exp101_cluster_guard import build_window_plane_groups
from exp104_map_and_calib import filter_and_classify_planes
from exp104_window_and_pgo import WindowSpec, generate_windows_w2, solve_segment_pgo
from exp105b_common import (
    ALL_SEQS,
    CACHE_DIR,
    DEFAULT_ALL11_CACHE,
    EXP104_CACHE,
    EXP104_RESULTS,
    KITTI,
    OUT_DIR,
    STREAM_PLANE_BIN,
    load_glim_se3_with_ts,
    load_hba_se3_with_meta,
    write_csv,
)

CONDITIONS: tuple[str, ...] = ("P0_GLIM", "P1_BALM_LOCAL", "P2_BALM_PGO", "P3_HBA")
HO_METRIC_LABEL = "Plane-fitting held-out scan consistency"
HO_HIST_BINS = 500  # 1 mm bins spanning [0.0, 0.50 m]
HO_HIST_MAX_M = 0.50
HO_INLIER_M = 0.05

# Focused windows for detailed diagnostics & Figure 4 slices
FIG4_WINDOWS: set[tuple[str, int, int]] = {
    ("01", 0, 7),
    ("04", 0, 0),
    ("06", 0, 0),
}
FOCUSED_WINDOWS: set[tuple[str, int, int]] = {
    ("01", 0, 7),
    ("01", 0, 8),
    ("02", 9, 1),
    ("04", 0, 0),
    ("04", 0, 1),
    ("04", 0, 2),
    ("04", 0, 3),
    ("06", 0, 0),
    ("07", 0, 0),
}


def _pack_key(pts: np.ndarray, inv_s: float) -> np.ndarray:
    """Bijective 63-bit integer key matching C++ vox_coord for coords in [-2^20, 2^20)."""
    q = pts * inv_s
    q = np.where(q < 0.0, q - 1.0, q).astype(np.int64)
    off = np.int64(1 << 20)
    return (
        ((q[:, 0] + off).astype(np.uint64) << np.uint64(42))
        | ((q[:, 1] + off).astype(np.uint64) << np.uint64(21))
        | (q[:, 2] + off).astype(np.uint64)
    )


def _infer_layers_contiguous(eig_l2: np.ndarray, planarity: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Exact O(N) 3-state contiguous layer split matching exp104_plane_extract_cli output order.

    In C++, exported planes are appended strictly in order: layer 0 (2.0 m), layer 1 (1.0 m),
    layer 2 (0.5 m). Uniform face variance on cube of side s is s^2 / 12, and layers 0/1 strictly
    satisfy planarity < 1/16.
    """
    n = len(eig_l2)
    if n == 0:
        return np.empty(0, dtype=np.int32), 0, 0
    ll = np.log(np.maximum(eig_l2, 1e-9))
    p_hi = planarity >= (1.0 / 16.0 - 1e-9)
    m0, m1, m2 = math.log(4.0 / 12.0), math.log(1.0 / 12.0), math.log(0.25 / 12.0)
    e0 = (ll - m0) ** 2 + p_hi * 1e6
    e1 = (ll - m1) ** 2 + p_hi * 1e6
    e2 = (ll - m2) ** 2
    c0 = np.concatenate([[0.0], np.cumsum(e0)])
    c1 = np.concatenate([[0.0], np.cumsum(e1)])
    c2 = np.concatenate([[0.0], np.cumsum(e2)])

    diff01 = c0 - c1
    pref_min = np.minimum.accumulate(diff01)
    # Track argmin index in vectorized fashion
    pref_arg = np.zeros(n + 1, dtype=np.int64)
    best_v = diff01[0]
    best_i = 0
    for i in range(n + 1):
        v = diff01[i]
        if v < best_v:
            best_v = v
            best_i = i
        pref_arg[i] = best_i

    total = pref_min + (c1 - c2) + c2[n]
    b2 = int(np.argmin(total))
    b1 = int(pref_arg[b2])
    layer = np.zeros(n, dtype=np.int32)
    layer[b1:b2] = 1
    layer[b2:] = 2
    return layer, b1, b2


def _hist_quantile(hist: np.ndarray, q: float) -> float:
    """Linearly interpolated quantile (cm) from 1 mm histogram over [0, 0.50 m]."""
    tot = int(hist.sum())
    if tot == 0:
        return float("nan")
    target = q * tot
    cdf = np.cumsum(hist)
    idx = int(np.searchsorted(cdf, target))
    idx = min(idx, len(hist) - 1)
    prev = float(cdf[idx - 1]) if idx > 0 else 0.0
    cnt = float(hist[idx])
    frac = (target - prev) / cnt if cnt > 0.0 else 0.5
    bin_w_cm = (HO_HIST_MAX_M * 100.0) / float(len(hist))
    return (float(idx) + frac) * bin_w_cm


def _extract_planes_fast(
    fids: list[int],
    poses_w: np.ndarray,
    lidar_dir: Path,
) -> tuple[BALM2Planes, dict[str, Any]]:
    """Call exact frozen exp104_plane_extract_cli with identical flags & parse via np.loadtxt."""
    with tempfile.TemporaryDirectory(prefix="exp105b_pln_") as td:
        td_p = Path(td)
        mf = td_p / "manifest.txt"
        out_csv = td_p / "planes.csv"
        out_meta = td_p / "meta.json"
        out_ho = td_p / "ho_stats.json"
        out_ho_pln = td_p / "ho_planes.csv"

        lines = []
        for f, T in zip(fids, poses_w):
            p = (lidar_dir / f"{f:06d}.bin").resolve()
            vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
            lines.append(f"{p} {vals}")
        mf.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            str(STREAM_PLANE_BIN),
            "--manifest", str(mf),
            "--out-planes", str(out_csv),
            "--out-meta", str(out_meta),
            "--voxel-size", "2.0",
            "--min-range", "0.5",
            "--max-range", "65.0",
            "--eigen-ratio", str(1.0 / 16.0),
            "--min-ps", "15",
            "--heldout-mod", "5",
            "--heldout-rem", "2",
            "--out-heldout-stats", str(out_ho),
            "--out-heldout-planes", str(out_ho_pln),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"exp104_plane_extract_cli failed ({proc.returncode}): {proc.stderr}")

        meta = json.loads(out_meta.read_text())
        meta["heldout"] = json.loads(out_ho.read_text()) if out_ho.is_file() else None

        if out_csv.stat().st_size > 100:
            arr = np.loadtxt(out_csv, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
        else:
            arr = np.empty((0, 15), dtype=np.float64)

        if len(arr) == 0:
            empty3 = np.empty((0, 3), dtype=np.float64)
            empty1 = np.empty((0,), dtype=np.float64)
            emptyi = np.empty((0,), dtype=np.int64)
            planes = BALM2Planes(emptyi, empty3, empty3, empty1, empty3, empty1, empty1, emptyi, emptyi)
        else:
            planes = BALM2Planes(
                voxel_id=arr[:, 0].astype(np.int64),
                centroids=arr[:, 1:4].copy(),
                normals=arr[:, 4:7].copy(),
                offsets=arr[:, 7].copy(),
                eigenvalues=arr[:, 8:11].copy(),
                thickness_m=arr[:, 11].copy(),
                planarity=arr[:, 12].copy(),
                n_points=arr[:, 13].astype(np.int64),
                n_scans=arr[:, 14].astype(np.int64),
            )
        return planes, meta


def _compute_heldout_detailed(
    pw: BALM2Planes,
    fids: list[int],
    poses_w: np.ndarray,
    lidar_dir: Path,
    cpp_ho: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute exact total_ho_pts, coverage, RMSE, p95, inlier_5cm, and 1mm histogram."""
    n_p = len(pw.centroids)
    layer, b1, b2 = _infer_layers_contiguous(pw.eigenvalues[:, 2], pw.planarity)
    flt = (
        (pw.n_scans >= 4)
        & (pw.n_points >= 60)
        & (pw.thickness_m <= 0.08)
        & (pw.eigenvalues[:, 1] >= 0.04)
    )

    R0 = poses_w[0, :3, :3].T
    p0 = poses_w[0, :3, 3]
    c_all = (pw.centroids - p0) @ R0.T if n_p else np.empty((0, 3), dtype=np.float64)
    n_all = pw.normals @ R0.T if n_p else np.empty((0, 3), dtype=np.float64)

    luts: list[tuple[np.ndarray, np.ndarray]] = []
    for L, inv_s in enumerate((0.5, 1.0, 2.0)):
        idx = np.where(flt & (layer == L))[0]
        if len(idx) == 0:
            luts.append((np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int64)))
        else:
            ks = _pack_key(c_all[idx], inv_s)
            order = np.argsort(ks)
            luts.append((ks[order], idx[order]))

    tot_ho_pts = 0
    matched_pts = 0
    sum_d = 0.0
    sum_d2 = 0.0
    n_inlier_5cm = 0
    hist = np.zeros(HO_HIST_BINS, dtype=np.int64)
    dists_chunks: list[np.ndarray] = []

    for si in range(len(fids)):
        if si % 5 != 2:
            continue
        pts = np.fromfile(lidar_dir / f"{fids[si]:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
        r2 = np.sum(pts * pts, axis=1)
        m = np.isfinite(pts).all(axis=1) & (r2 >= 0.25) & (r2 <= 4225.0)
        pts = pts[m].astype(np.float64)
        tot_ho_pts += len(pts)
        if n_p == 0 or len(pts) == 0:
            continue

        R_si = R0 @ poses_w[si, :3, :3]
        t_si = R0 @ (poses_w[si, :3, 3] - p0)
        pw_pts = pts @ R_si.T + t_si
        unmatched = np.ones(len(pw_pts), dtype=bool)
        for L, inv_s in enumerate((0.5, 1.0, 2.0)):
            ks, vs = luts[L]
            if len(ks) == 0:
                continue
            um_idx = np.where(unmatched)[0]
            if len(um_idx) == 0:
                break
            hp = _pack_key(pw_pts[um_idx], inv_s)
            pos = np.minimum(np.searchsorted(ks, hp), len(ks) - 1)
            hit = ks[pos] == hp
            if hit.any():
                pt_idx = um_idx[hit]
                pl_idx = vs[pos[hit]]
                d = np.abs(np.einsum("ij,ij->i", pw_pts[pt_idx] - c_all[pl_idx], n_all[pl_idx]))
                valid = d <= HO_HIST_MAX_M
                if valid.any():
                    dv = d[valid]
                    matched_pts += len(dv)
                    sum_d += float(dv.sum())
                    sum_d2 += float(np.dot(dv, dv))
                    n_inlier_5cm += int(np.sum(dv <= HO_INLIER_M))
                    h, _ = np.histogram(dv, bins=HO_HIST_BINS, range=(0.0, HO_HIST_MAX_M))
                    hist += h
                    dists_chunks.append(dv)
                unmatched[pt_idx] = False

    cpp_matched = int(cpp_ho["n_heldout_pts"]) if cpp_ho and cpp_ho.get("n_heldout_pts") is not None else 0
    cpp_med_cm = float(cpp_ho["heldout_med_m"]) * 100.0 if cpp_ho and cpp_ho.get("heldout_med_m") is not None else float("nan")
    cpp_p90_cm = float(cpp_ho["heldout_p90_m"]) * 100.0 if cpp_ho and cpp_ho.get("heldout_p90_m") is not None else float("nan")
    cpp_mean_cm = float(cpp_ho["heldout_mean_m"]) * 100.0 if cpp_ho and cpp_ho.get("heldout_mean_m") is not None else float("nan")

    exact_match = (matched_pts == cpp_matched)
    if dists_chunks:
        da = np.concatenate(dists_chunks)
        py_med_cm = float(np.median(da)) * 100.0
        py_mean_cm = (sum_d / matched_pts) * 100.0
        py_rmse_cm = math.sqrt(sum_d2 / matched_pts) * 100.0
        py_p90_cm = float(np.percentile(da, 90)) * 100.0
        py_p95_cm = float(np.percentile(da, 95)) * 100.0
        py_inlier_5cm = 100.0 * n_inlier_5cm / matched_pts
    else:
        py_med_cm = py_mean_cm = py_rmse_cm = py_p90_cm = py_p95_cm = py_inlier_5cm = float("nan")

    return {
        "n_fit_scans": int(cpp_ho["n_fit_scans"]) if cpp_ho else 0,
        "n_heldout_scans": int(cpp_ho["n_heldout_scans"]) if cpp_ho else 0,
        "total_ho_pts": int(tot_ho_pts),
        "matched_pts": int(matched_pts),
        "unmatched_pts": int(tot_ho_pts - matched_pts),
        "coverage_pct": 100.0 * matched_pts / tot_ho_pts if tot_ho_pts > 0 else float("nan"),
        "cpp_matched_pts": int(cpp_matched),
        "ho_layer_match_exact": bool(exact_match),
        "ho_layer_b1": int(b1),
        "ho_layer_b2": int(b2),
        "cpp_ho_med_cm": cpp_med_cm,
        "cpp_ho_mean_cm": cpp_mean_cm,
        "cpp_ho_p90_cm": cpp_p90_cm,
        "ho_med_cm": py_med_cm,
        "ho_mean_cm": py_mean_cm,
        "ho_rmse_cm": py_rmse_cm,
        "ho_p90_cm": py_p90_cm,
        "ho_p95_cm": py_p95_cm,
        "ho_inlier_5cm_pct": py_inlier_5cm,
        "sum_d_m": sum_d,
        "sum_d2_m2": sum_d2,
        "n_inlier_5cm": int(n_inlier_5cm),
        "hist": hist,
    }


def _normal_diversity_stats(normals: np.ndarray) -> dict[str, float]:
    if len(normals) == 0:
        return {
            "eig0": 0.0, "eig1": 0.0, "eig2": 0.0, "cond": float("nan"),
            "weak_x": float("nan"), "weak_y": float("nan"), "weak_z": float("nan"),
        }
    G = normals.T @ normals
    evals, evecs = np.linalg.eigh(G)
    e0, e1, e2 = float(max(evals[0], 0.0)), float(max(evals[1], 0.0)), float(max(evals[2], 0.0))
    w = evecs[:, 0]
    # Canonical sign for deterministic readability
    k_max = int(np.argmax(np.abs(w)))
    if w[k_max] < 0:
        w = -w
    cond = (e2 / e0) if e0 > 1e-12 else float("inf")
    return {
        "eig0": e0, "eig1": e1, "eig2": e2, "cond": cond,
        "weak_x": float(w[0]), "weak_y": float(w[1]), "weak_z": float(w[2]),
    }


def _q_cm(arr: np.ndarray, q: float) -> float:
    return float(np.percentile(arr, q)) * 100.0 if len(arr) else float("nan")


def _process_one_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker function for a single (seq, cond, seg_id, win_id) extraction."""
    seq = str(task["seq"])
    cond = str(task["cond"])
    seg_id = int(task["seg_id"])
    win_id = int(task["win_id"])
    anchor_frame = int(task["anchor_frame"])
    fids = [int(f) for f in task["frame_ids"]]
    poses_w = np.asarray(task["poses_w"], dtype=np.float64)
    poses_orig = poses_w.copy()
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    t0 = time.perf_counter()
    pw, pm = _extract_planes_fast(fids, poses_w, lidar_dir)
    # Verify input pose array was strictly untouched
    if not np.array_equal(poses_w, poses_orig):
        raise RuntimeError(f"Pose mutation detected in {seq} {cond} s{seg_id} w{win_id}")

    anc_idx = fids.index(anchor_frame)
    T_anc = poses_w[anc_idx]

    # Classify ALL planes for Other count (matching exact filter thresholds)
    pw_cls = transform_and_classify_planes(pw, T_anc)
    lbl_all = np.array(pw_cls.labels) if pw_cls.labels is not None else np.empty(0, dtype="<U8")
    flt_base = (
        (pw_cls.n_scans >= 4)
        & (pw_cls.n_points >= 60)
        & (pw_cls.thickness_m <= 0.08)
        & (pw_cls.eigenvalues[:, 1] >= 0.04)
    )
    n_other_flt = int(np.sum(flt_base & (lbl_all == "other")))

    # Exact EXP-104 Ground+Wall filtered dictionary
    fd = filter_and_classify_planes(pw, T_anc)
    c_p = fd["plane_c"]
    n_p = fd["plane_n"]
    th_p = fd["plane_th"]
    grp_p = fd["plane_grp"]
    npts_p = fd["plane_n_points"]
    nsc_p = fd["plane_n_scans"]
    area_p = fd["plane_area_m2"]

    m_g = grp_p == 0
    m_wx = grp_p == 1
    m_wy = grp_p == 2
    m_w = m_wx | m_wy

    nd_g = _normal_diversity_stats(n_p[m_g])
    nd_w = _normal_diversity_stats(n_p[m_w])
    nd_gw = _normal_diversity_stats(n_p)

    # Detailed held-out scan residual ("Plane-fitting held-out scan consistency")
    ho = _compute_heldout_detailed(pw, fids, poses_w, lidar_dir, pm.get("heldout"))

    # Anchor-frame 2.0m centroid-cell keys for selection-bias-free common-voxel comparison
    cell_keys_2m = _pack_key(c_p, 0.5) if len(c_p) else np.empty(0, dtype=np.uint64)

    elapsed_wall = time.perf_counter() - t0
    win_row = {
        "seq": seq,
        "cond": cond,
        "seg_id": seg_id,
        "win_id": win_id,
        "anchor_frame": anchor_frame,
        "f_start": fids[0],
        "f_end": fids[-1],
        "n_scans_input": len(fids),
        "n_raw_extracted": int(pm.get("n_planes", len(pw.centroids))),
        "n_total": int(len(th_p)),
        "n_g": int(m_g.sum()),
        "n_wx": int(m_wx.sum()),
        "n_wy": int(m_wy.sum()),
        "n_w": int(m_w.sum()),
        "n_other": n_other_flt,
        "th_all_med_cm": round(_q_cm(th_p, 50), 4),
        "th_all_p90_cm": round(_q_cm(th_p, 90), 4),
        "th_g_med_cm": round(_q_cm(th_p[m_g], 50), 4),
        "th_g_p90_cm": round(_q_cm(th_p[m_g], 90), 4),
        "th_w_med_cm": round(_q_cm(th_p[m_w], 50), 4),
        "th_w_p90_cm": round(_q_cm(th_p[m_w], 90), 4),
        "th_wx_med_cm": round(_q_cm(th_p[m_wx], 50), 4),
        "th_wx_p90_cm": round(_q_cm(th_p[m_wx], 90), 4),
        "th_wy_med_cm": round(_q_cm(th_p[m_wy], 50), 4),
        "th_wy_p90_cm": round(_q_cm(th_p[m_wy], 90), 4),
        "n_points_med": round(float(np.median(npts_p)), 2) if len(npts_p) else float("nan"),
        "n_scans_med": round(float(np.median(nsc_p)), 2) if len(nsc_p) else float("nan"),
        "area_med_m2": round(float(np.median(area_p)), 3) if len(area_p) else float("nan"),
        "g_cond": round(nd_g["cond"], 3),
        "g_eig0": round(nd_g["eig0"], 3),
        "g_eig1": round(nd_g["eig1"], 3),
        "g_eig2": round(nd_g["eig2"], 3),
        "w_cond": round(nd_w["cond"], 3),
        "w_eig0": round(nd_w["eig0"], 3),
        "w_eig1": round(nd_w["eig1"], 3),
        "w_eig2": round(nd_w["eig2"], 3),
        "gw_cond": round(nd_gw["cond"], 3),
        "gw_eig0": round(nd_gw["eig0"], 3),
        "gw_eig1": round(nd_gw["eig1"], 3),
        "gw_eig2": round(nd_gw["eig2"], 3),
        "gw_weak_x": round(nd_gw["weak_x"], 4),
        "gw_weak_y": round(nd_gw["weak_y"], 4),
        "gw_weak_z": round(nd_gw["weak_z"], 4),
        "ho_metric_label": HO_METRIC_LABEL,
        "ho_n_fit_scans": ho["n_fit_scans"],
        "ho_n_heldout_scans": ho["n_heldout_scans"],
        "ho_total_pts": ho["total_ho_pts"],
        "ho_matched_pts": ho["matched_pts"],
        "ho_unmatched_pts": ho["unmatched_pts"],
        "ho_coverage_pct": round(ho["coverage_pct"], 3),
        "ho_med_cm": round(ho["ho_med_cm"], 4),
        "ho_mean_cm": round(ho["ho_mean_cm"], 4),
        "ho_rmse_cm": round(ho["ho_rmse_cm"], 4),
        "ho_p90_cm": round(ho["ho_p90_cm"], 4),
        "ho_p95_cm": round(ho["ho_p95_cm"], 4),
        "ho_inlier_5cm_pct": round(ho["ho_inlier_5cm_pct"], 3),
        "cpp_ho_matched_pts": ho["cpp_matched_pts"],
        "cpp_ho_med_cm": round(ho["cpp_ho_med_cm"], 4),
        "cpp_ho_mean_cm": round(ho["cpp_ho_mean_cm"], 4),
        "cpp_ho_p90_cm": round(ho["cpp_ho_p90_cm"], 4),
        "ho_layer_match_exact": ho["ho_layer_match_exact"],
        "cli_elapsed_s": round(float(pm.get("elapsed_s", 0.0)), 4),
        "wall_elapsed_s": round(elapsed_wall, 4),
    }

    # Compact payload returned to main process for per-seq clustering, common-voxel & fig4 slices
    payload = {
        "key": (seq, cond, seg_id, win_id),
        "win_row": win_row,
        "plane_c": c_p.astype(np.float32),
        "plane_n": n_p.astype(np.float32),
        "plane_th": th_p.astype(np.float32),
        "plane_grp": grp_p.astype(np.int8),
        "plane_voxel_id": fd["plane_voxel_id"].astype(np.int32),
        "plane_n_points": npts_p.astype(np.int32),
        "plane_n_scans": nsc_p.astype(np.int16),
        "plane_area_m2": area_p.astype(np.float32),
        "cell_keys_2m": cell_keys_2m,
        "ho_sum_d_m": ho["sum_d_m"],
        "ho_sum_d2_m2": ho["sum_d2_m2"],
        "ho_n_inlier_5cm": ho["n_inlier_5cm"],
        "ho_matched_pts": ho["matched_pts"],
        "ho_total_pts": ho["total_ho_pts"],
        "ho_hist": ho["hist"],
        "cpp_ho_med_cm": ho["cpp_ho_med_cm"],
        "cpp_ho_p90_cm": ho["cpp_ho_p90_cm"],
        "cpp_ho_mean_cm": ho["cpp_ho_mean_cm"],
        "exact_layer_match": ho["ho_layer_match_exact"],
    }
    return payload


def _load_cached_w2_for_seq(seq: str, specs: list[WindowSpec]) -> dict[tuple[int, int], dict[str, Any]]:
    win_dir = EXP104_CACHE / "balm2_windows" / f"seq_{seq}" / "W2"
    files = sorted(win_dir.glob("*.npz"))
    by_sw: dict[tuple[int, int], dict[str, Any]] = {}
    for npz_p in files:
        meta = json.loads(npz_p.with_suffix(".json").read_text())
        if meta.get("status") != "OK":
            raise RuntimeError(f"Non-OK cached W2 window: {npz_p} status={meta.get('status')}")
        z = np.load(npz_p, allow_pickle=False)
        sw_key = (int(meta["segment_id"]), int(meta["window_id"]))
        by_sw[sw_key] = {
            "frame_ids": [int(f) for f in z["frame_ids"]],
            "poses_balm": np.asarray(z["poses_balm"], dtype=np.float64),
            "T_glim_win": np.asarray(z["T_glim"], dtype=np.float64),
            "meta": meta,
        }
    for sp in specs:
        k = (sp.seg_id, sp.win_id)
        if k not in by_sw:
            raise FileNotFoundError(f"Missing cached W2 window for seq {seq} s{sp.seg_id} w{sp.win_id}")
        if by_sw[k]["frame_ids"] != list(sp.frame_ids):
            raise ValueError(f"frame_ids mismatch for seq {seq} s{sp.seg_id} w{sp.win_id}")
    return by_sw


def _aggregate_ho_from_payloads(plist: list[dict[str, Any]]) -> dict[str, Any]:
    hist = np.sum([p["ho_hist"] for p in plist], axis=0)
    tot = sum(int(p["ho_total_pts"]) for p in plist)
    matched = sum(int(p["ho_matched_pts"]) for p in plist)
    sum_d = sum(float(p["ho_sum_d_m"]) for p in plist)
    sum_d2 = sum(float(p["ho_sum_d2_m2"]) for p in plist)
    inl = sum(int(p["ho_n_inlier_5cm"]) for p in plist)
    cpp_meds = [float(p["cpp_ho_med_cm"]) for p in plist if math.isfinite(p["cpp_ho_med_cm"])]
    cpp_p90s = [float(p["cpp_ho_p90_cm"]) for p in plist if math.isfinite(p["cpp_ho_p90_cm"])]
    cpp_means = [float(p["cpp_ho_mean_cm"]) for p in plist if math.isfinite(p["cpp_ho_mean_cm"])]
    n_exact = sum(1 for p in plist if p["exact_layer_match"])
    return {
        "n_windows": len(plist),
        "n_exact_layer_match": n_exact,
        "total_ho_pts": tot,
        "matched_pts": matched,
        "unmatched_pts": tot - matched,
        "coverage_pct": 100.0 * matched / tot if tot > 0 else float("nan"),
        "pooled_med_cm": _hist_quantile(hist, 0.50),
        "pooled_mean_cm": (sum_d / matched) * 100.0 if matched > 0 else float("nan"),
        "pooled_rmse_cm": math.sqrt(sum_d2 / matched) * 100.0 if matched > 0 else float("nan"),
        "pooled_p90_cm": _hist_quantile(hist, 0.90),
        "pooled_p95_cm": _hist_quantile(hist, 0.95),
        "pooled_inlier_5cm_pct": 100.0 * inl / matched if matched > 0 else float("nan"),
        "win_med_cpp_ho_med_cm": float(np.median(cpp_meds)) if cpp_meds else float("nan"),
        "win_med_cpp_ho_p90_cm": float(np.median(cpp_p90s)) if cpp_p90s else float("nan"),
        "win_med_cpp_ho_mean_cm": float(np.median(cpp_means)) if cpp_means else float("nan"),
    }


def _common_cell_stats(
    by_cond_payloads: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """4-way intersection on identical (seq, seg_id, win_id, anchor-frame 2m centroid cell).

    Guards against selection bias (fewer planes -> artificially smaller thickness).
    Uses median thickness per unique cell inside each condition, and unanimous or
    P0-reference semantic class for per-class breakdown.
    """
    maps: dict[str, dict[tuple[str, int, int, int], tuple[float, int]]] = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        for p in by_cond_payloads[cond]:
            seq, _, seg_id, win_id = p["key"]
            keys = p["cell_keys_2m"]
            if len(keys) == 0:
                continue
            ths = p["plane_th"].astype(np.float64) * 100.0
            grps = p["plane_grp"]
            # If multiple filtered sub-voxel planes fall into same 2m cell, aggregate by median th & mode grp
            order = np.argsort(keys)
            ks = keys[order]
            ts = ths[order]
            gs = grps[order]
            start = 0
            n = len(ks)
            while start < n:
                end = start + 1
                kv = int(ks[start])
                while end < n and int(ks[end]) == kv:
                    end += 1
                if end - start == 1:
                    maps[cond][(seq, seg_id, win_id, kv)] = (float(ts[start]), int(gs[start]))
                else:
                    g_sub = gs[start:end]
                    g_mode = int(np.bincount(g_sub, minlength=3).argmax())
                    maps[cond][(seq, seg_id, win_id, kv)] = (float(np.median(ts[start:end])), g_mode)
                start = end

    common_keys = sorted(set.intersection(*(set(maps[c].keys()) for c in CONDITIONS)))
    n_common = len(common_keys)
    out: dict[str, Any] = {"n_common_cells": n_common}
    if n_common == 0:
        for cond in CONDITIONS:
            out[cond] = {k: float("nan") for k in ("all_med", "all_p90", "g_med", "w_med", "wx_med", "wy_med")}
        return out

    # Also track unanimous-class subset for completely clean class-wise comparisons
    ref_grp = np.array([maps["P0_GLIM"][k][1] for k in common_keys], dtype=np.int8)
    for cond in CONDITIONS:
        th_arr = np.array([maps[cond][k][0] for k in common_keys], dtype=np.float64)
        mg = ref_grp == 0
        mw = (ref_grp == 1) | (ref_grp == 2)
        mwx = ref_grp == 1
        mwy = ref_grp == 2
        out[cond] = {
            "all_med": float(np.median(th_arr)),
            "all_p90": float(np.percentile(th_arr, 90)),
            "g_med": float(np.median(th_arr[mg])) if mg.any() else float("nan"),
            "w_med": float(np.median(th_arr[mw])) if mw.any() else float("nan"),
            "wx_med": float(np.median(th_arr[mwx])) if mwx.any() else float("nan"),
            "wy_med": float(np.median(th_arr[mwy])) if mwy.any() else float("nan"),
            "n_g_ref": int(mg.sum()),
            "n_wx_ref": int(mwx.sum()),
            "n_wy_ref": int(mwy.sum()),
        }
    return out


def _verify_fixed_pose_cli() -> None:
    """Assert binary exists and confirm exp104_plane_extract_cli.cpp contains no pose update."""
    if not STREAM_PLANE_BIN.is_file():
        raise FileNotFoundError(f"Missing fixed-pose binary: {STREAM_PLANE_BIN}")
    cpp_path = ROOT / "scripts/experiments/exp104_plane_extract_cli.cpp"
    src = cpp_path.read_text(encoding="utf-8")
    assert "const auto &R = rel[si].R;" in src and "const auto &t = rel[si].p;" in src
    assert "refined_poses" not in src and "out-poses" not in src
    print(f"[Verify] Fixed-pose CLI confirmed read-only on poses: {STREAM_PLANE_BIN}", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    w2_cache_dir = CACHE_DIR / "w2_planes"
    w2_cache_dir.mkdir(parents=True, exist_ok=True)

    _verify_fixed_pose_cli()

    # 1. Build all 395 W2 specs & tasks across 4 pose conditions (1,580 extractions)
    tasks: list[dict[str, Any]] = []
    seq_specs: dict[str, list[WindowSpec]] = {}
    seq_glim: dict[str, np.ndarray] = {}
    seq_hba: dict[str, np.ndarray] = {}
    seq_pgo_poses_by_fid: dict[str, dict[int, np.ndarray]] = {}
    seq_p1_anchor_poses: dict[str, dict[tuple[int, int], np.ndarray]] = {}

    for seq in ALL_SEQS:
        z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
        n_segs = len(boundaries) - 1
        T_glim = load_glim_se3_with_ts(seq)["T_world_lidar"]
        hb = load_hba_se3_with_meta(seq)
        T_hba = hb["T_world_lidar"]
        hba_f_to_idx = {int(f): i for i, f in enumerate(hb["frame_ids"])}

        seq_glim[seq] = T_glim
        seq_hba[seq] = T_hba

        specs: list[WindowSpec] = []
        for sk in range(n_segs):
            a, b = int(boundaries[sk]), int(boundaries[sk + 1])
            specs.extend(generate_windows_w2(sk, a, b, win_size=81, nom_step=60, scan_stride=2))
        seq_specs[seq] = specs

        cached_w2 = _load_cached_w2_for_seq(seq, specs)

        # Solve segment PGO identically to EXP-104 W3
        pgo_f_to_T: dict[int, np.ndarray] = {}
        w2_by_seg: dict[int, list[dict[str, Any]]] = {sk: [] for sk in range(n_segs)}
        for sp in specs:
            cw = cached_w2[(sp.seg_id, sp.win_id)]
            w2_by_seg[sp.seg_id].append({
                "spec": sp,
                "poses_world_lidar": cw["poses_balm"],
            })
        for sk in range(n_segs):
            pgo = solve_segment_pgo(w2_by_seg[sk], T_glim, steps=(1, 5, 15), max_iters=20)
            for f, T in zip(pgo["frame_ids"], pgo["T_opt"]):
                pgo_f_to_T[int(f)] = T
        seq_pgo_poses_by_fid[seq] = pgo_f_to_T

        p1_anc: dict[tuple[int, int], np.ndarray] = {}
        for sp in specs:
            fids = list(sp.frame_ids)
            cw = cached_w2[(sp.seg_id, sp.win_id)]
            anc_idx = fids.index(sp.anchor_frame)
            p1_anc[(sp.seg_id, sp.win_id)] = cw["poses_balm"][anc_idx]

            T_p0 = T_glim[fids]
            T_p1 = cw["poses_balm"]
            T_p2 = np.array([pgo_f_to_T[f] for f in fids], dtype=np.float64)
            T_p3 = np.array([T_hba[hba_f_to_idx[f]] for f in fids], dtype=np.float64)

            for cond, poses_w in (
                ("P0_GLIM", T_p0),
                ("P1_BALM_LOCAL", T_p1),
                ("P2_BALM_PGO", T_p2),
                ("P3_HBA", T_p3),
            ):
                tasks.append({
                    "seq": seq,
                    "cond": cond,
                    "seg_id": sp.seg_id,
                    "win_id": sp.win_id,
                    "anchor_frame": sp.anchor_frame,
                    "frame_ids": fids,
                    "poses_w": poses_w,
                })
        seq_p1_anchor_poses[seq] = p1_anc

    n_total_tasks = len(tasks)
    print(f"[EXP-105B Plane Quality] Launching {n_total_tasks} extractions (395 W2 x 4 conds) with 4 workers...", flush=True)

    # 2. Execute in parallel
    results_by_seq_cond: dict[tuple[str, str], list[dict[str, Any]]] = {
        (s, c): [] for s in ALL_SEQS for c in CONDITIONS
    }
    win_rows: list[dict[str, Any]] = []
    fig4_arrays: dict[str, np.ndarray] = {}

    done = 0
    t_par0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_process_one_task, tasks, chunksize=4):
            done += 1
            seq, cond, seg_id, win_id = res["key"]
            results_by_seq_cond[(seq, cond)].append(res)
            win_rows.append(res["win_row"])

            if (seq, seg_id, win_id) in FIG4_WINDOWS:
                pfx = f"s{seq}_seg{seg_id}_w{win_id}_{cond}"
                fig4_arrays[f"{pfx}_c"] = res["plane_c"]
                fig4_arrays[f"{pfx}_n"] = res["plane_n"]
                fig4_arrays[f"{pfx}_grp"] = res["plane_grp"]
                fig4_arrays[f"{pfx}_th_cm"] = res["plane_th"] * np.float32(100.0)
                fig4_arrays[f"{pfx}_npts"] = res["plane_n_points"]
                fig4_arrays[f"{pfx}_nsc"] = res["plane_n_scans"]

            if (seq, seg_id, win_id) in FOCUSED_WINDOWS:
                np.savez_compressed(
                    w2_cache_dir / f"seq{seq}_s{seg_id:02d}_w{win_id:02d}_{cond}.npz",
                    c=res["plane_c"],
                    n=res["plane_n"],
                    grp=res["plane_grp"],
                    th_cm=res["plane_th"] * np.float32(100.0),
                    npts=res["plane_n_points"],
                    nsc=res["plane_n_scans"],
                    ho_hist=res["ho_hist"],
                )

            if done % 200 == 0 or done == n_total_tasks:
                el = time.perf_counter() - t_par0
                rate = done / max(el, 1e-6)
                eta = (n_total_tasks - done) / max(rate, 1e-6)
                print(f"  Progress: {done}/{n_total_tasks} ({rate:.1f}/s, elapsed={el:.1f}s, eta={eta:.1f}s)", flush=True)

    # Save Figure 4 plane slices
    fig4_path = CACHE_DIR / "fig4_plane_slices.npz"
    np.savez_compressed(fig4_path, **fig4_arrays)
    print(f"[Saved] Fig 4 slices -> {fig4_path} ({len(fig4_arrays)} arrays)", flush=True)

    # Sort per-window rows deterministically
    win_rows.sort(key=lambda r: (r["seq"], r["cond"], r["seg_id"], r["win_id"]))
    write_csv(OUT_DIR / "plane_quality_per_window.csv", win_rows)

    # 3. Per-sequence metrics (counts, thickness, support, normal diversity, B2 clusters, held-out, common-voxel)
    print("[Aggregate] Computing per-seq metrics, B2 physical clusters, and common-voxel checks...", flush=True)
    seq_rows: list[dict[str, Any]] = []
    ho_rows: list[dict[str, Any]] = []

    for seq in ALL_SEQS:
        by_cond_p = {c: sorted(results_by_seq_cond[(seq, c)], key=lambda x: (x["key"][2], x["key"][3])) for c in CONDITIONS}
        cc_seq = _common_cell_stats(by_cond_p)

        for cond in CONDITIONS:
            plist = by_cond_p[cond]
            ths = np.concatenate([p["plane_th"] for p in plist if len(p["plane_th"]) > 0]).astype(np.float64)
            grps = np.concatenate([p["plane_grp"] for p in plist if len(p["plane_grp"]) > 0])
            npts = np.concatenate([p["plane_n_points"] for p in plist if len(p["plane_n_points"]) > 0])
            nscs = np.concatenate([p["plane_n_scans"] for p in plist if len(p["plane_n_scans"]) > 0])
            areas = np.concatenate([p["plane_area_m2"] for p in plist if len(p["plane_area_m2"]) > 0]).astype(np.float64)
            ns_all = np.vstack([p["plane_n"] for p in plist if len(p["plane_n"]) > 0]).astype(np.float64)
            n_other_sum = sum(int(p["win_row"]["n_other"]) for p in plist)
            n_raw_sum = sum(int(p["win_row"]["n_raw_extracted"]) for p in plist)

            m_g = grps == 0
            m_wx = grps == 1
            m_wy = grps == 2
            m_w = m_wx | m_wy

            nd_g = _normal_diversity_stats(ns_all[m_g])
            nd_w = _normal_diversity_stats(ns_all[m_w])
            nd_gw = _normal_diversity_stats(ns_all)

            # Build B2 physical clusters using exact EXP-101 thresholds
            items_for_b2 = []
            for p in plist:
                _, _, seg_id, win_id = p["key"]
                items_for_b2.append({
                    "seg": seg_id,
                    "win_idx": win_id,
                    "anchor_frame": int(p["win_row"]["anchor_frame"]),
                    "plane_c": p["plane_c"].astype(np.float64),
                    "plane_n": p["plane_n"].astype(np.float64),
                    "plane_grp": p["plane_grp"].astype(np.int64),
                    "plane_voxel_id": p["plane_voxel_id"].astype(np.int64),
                })

            if cond in ("P0_GLIM", "P1_BALM_LOCAL"):
                # P1 windows have independent world gauges; use T_glim anchor poses for fair cross-window B2 clustering
                T_ref_map: Any = seq_glim[seq]
            elif cond == "P2_BALM_PGO":
                T_ref_map = seq_pgo_poses_by_fid[seq]
            else:
                T_ref_map = seq_hba[seq]

            grp_plan = build_window_plane_groups(items_for_b2, T_glim=T_ref_map)
            n_clusters = int(grp_plan["summary"]["n_b2_xwin_clusters"])
            n_planes = int(len(ths))
            dup_ratio = 1.0 - n_clusters / max(n_planes, 1)

            # Held-out scan residual aggregation
            ho_agg = _aggregate_ho_from_payloads(plist)
            ho_rows.append({
                "seq": seq,
                "cond": cond,
                "metric_label": HO_METRIC_LABEL,
                "n_windows": ho_agg["n_windows"],
                "n_exact_layer_match": ho_agg["n_exact_layer_match"],
                "total_ho_pts": ho_agg["total_ho_pts"],
                "matched_pts": ho_agg["matched_pts"],
                "unmatched_pts": ho_agg["unmatched_pts"],
                "coverage_pct": round(ho_agg["coverage_pct"], 3),
                "pooled_med_cm": round(ho_agg["pooled_med_cm"], 4),
                "pooled_mean_cm": round(ho_agg["pooled_mean_cm"], 4),
                "pooled_rmse_cm": round(ho_agg["pooled_rmse_cm"], 4),
                "pooled_p90_cm": round(ho_agg["pooled_p90_cm"], 4),
                "pooled_p95_cm": round(ho_agg["pooled_p95_cm"], 4),
                "pooled_inlier_5cm_pct": round(ho_agg["pooled_inlier_5cm_pct"], 3),
                "win_med_cpp_ho_med_cm": round(ho_agg["win_med_cpp_ho_med_cm"], 4),
                "win_med_cpp_ho_p90_cm": round(ho_agg["win_med_cpp_ho_p90_cm"], 4),
                "win_med_cpp_ho_mean_cm": round(ho_agg["win_med_cpp_ho_mean_cm"], 4),
            })

            cc_c = cc_seq[cond]
            seq_rows.append({
                "seq": seq,
                "cond": cond,
                "n_windows": len(plist),
                "n_raw_extracted": n_raw_sum,
                "n_planes": n_planes,
                "n_g": int(m_g.sum()),
                "n_wx": int(m_wx.sum()),
                "n_wy": int(m_wy.sum()),
                "n_w": int(m_w.sum()),
                "n_other": n_other_sum,
                "n_phys_clusters": n_clusters,
                "dup_plane_ratio": round(dup_ratio, 4),
                "th_all_med_cm": round(_q_cm(ths, 50), 4),
                "th_all_p90_cm": round(_q_cm(ths, 90), 4),
                "th_g_med_cm": round(_q_cm(ths[m_g], 50), 4),
                "th_g_p90_cm": round(_q_cm(ths[m_g], 90), 4),
                "th_w_med_cm": round(_q_cm(ths[m_w], 50), 4),
                "th_w_p90_cm": round(_q_cm(ths[m_w], 90), 4),
                "th_wx_med_cm": round(_q_cm(ths[m_wx], 50), 4),
                "th_wx_p90_cm": round(_q_cm(ths[m_wx], 90), 4),
                "th_wy_med_cm": round(_q_cm(ths[m_wy], 50), 4),
                "th_wy_p90_cm": round(_q_cm(ths[m_wy], 90), 4),
                "n_points_med": round(float(np.median(npts)), 2) if len(npts) else float("nan"),
                "n_scans_med": round(float(np.median(nscs)), 2) if len(nscs) else float("nan"),
                "area_med_m2": round(float(np.median(areas)), 3) if len(areas) else float("nan"),
                "g_cond": round(nd_g["cond"], 3),
                "g_eig0": round(nd_g["eig0"], 3),
                "g_eig1": round(nd_g["eig1"], 3),
                "g_eig2": round(nd_g["eig2"], 3),
                "w_cond": round(nd_w["cond"], 3),
                "w_eig0": round(nd_w["eig0"], 3),
                "w_eig1": round(nd_w["eig1"], 3),
                "w_eig2": round(nd_w["eig2"], 3),
                "gw_cond": round(nd_gw["cond"], 3),
                "gw_eig0": round(nd_gw["eig0"], 3),
                "gw_eig1": round(nd_gw["eig1"], 3),
                "gw_eig2": round(nd_gw["eig2"], 3),
                "gw_weak_x": round(nd_gw["weak_x"], 4),
                "gw_weak_y": round(nd_gw["weak_y"], 4),
                "gw_weak_z": round(nd_gw["weak_z"], 4),
                "ho_med_cm": round(ho_agg["pooled_med_cm"], 4),
                "ho_mean_cm": round(ho_agg["pooled_mean_cm"], 4),
                "ho_rmse_cm": round(ho_agg["pooled_rmse_cm"], 4),
                "ho_p90_cm": round(ho_agg["pooled_p90_cm"], 4),
                "ho_p95_cm": round(ho_agg["pooled_p95_cm"], 4),
                "ho_inlier_5cm_pct": round(ho_agg["pooled_inlier_5cm_pct"], 3),
                "ho_coverage_pct": round(ho_agg["coverage_pct"], 3),
                "win_med_cpp_ho_med_cm": round(ho_agg["win_med_cpp_ho_med_cm"], 4),
                "win_med_cpp_ho_p90_cm": round(ho_agg["win_med_cpp_ho_p90_cm"], 4),
                "common_n_cells": cc_seq["n_common_cells"],
                "common_th_all_med_cm": round(cc_c["all_med"], 4),
                "common_th_all_p90_cm": round(cc_c["all_p90"], 4),
                "common_th_g_med_cm": round(cc_c["g_med"], 4),
                "common_th_w_med_cm": round(cc_c["w_med"], 4),
                "common_th_wx_med_cm": round(cc_c["wx_med"], 4),
                "common_th_wy_med_cm": round(cc_c["wy_med"], 4),
            })

    write_csv(OUT_DIR / "plane_quality_per_seq.csv", seq_rows)

    # 4. Overall pooled held-out & Table 3 summary + global 4-way common-voxel check
    all_by_cond = {
        c: [p for s in ALL_SEQS for p in results_by_seq_cond[(s, c)]]
        for c in CONDITIONS
    }
    cc_all = _common_cell_stats(all_by_cond)

    support_rows: list[dict[str, Any]] = []
    for cond in CONDITIONS:
        plist = all_by_cond[cond]
        srows = [r for r in seq_rows if r["cond"] == cond]
        ths = np.concatenate([p["plane_th"] for p in plist if len(p["plane_th"]) > 0]).astype(np.float64)
        grps = np.concatenate([p["plane_grp"] for p in plist if len(p["plane_grp"]) > 0])
        npts = np.concatenate([p["plane_n_points"] for p in plist if len(p["plane_n_points"]) > 0])
        nscs = np.concatenate([p["plane_n_scans"] for p in plist if len(p["plane_n_scans"]) > 0])
        areas = np.concatenate([p["plane_area_m2"] for p in plist if len(p["plane_area_m2"]) > 0]).astype(np.float64)
        ns_all = np.vstack([p["plane_n"] for p in plist if len(p["plane_n"]) > 0]).astype(np.float64)

        m_g = grps == 0
        m_wx = grps == 1
        m_wy = grps == 2
        m_w = m_wx | m_wy
        nd_g = _normal_diversity_stats(ns_all[m_g])
        nd_w = _normal_diversity_stats(ns_all[m_w])
        nd_gw = _normal_diversity_stats(ns_all)
        ho_agg = _aggregate_ho_from_payloads(plist)
        cc_c = cc_all[cond]

        ho_rows.append({
            "seq": "ALL11",
            "cond": cond,
            "metric_label": HO_METRIC_LABEL,
            "n_windows": ho_agg["n_windows"],
            "n_exact_layer_match": ho_agg["n_exact_layer_match"],
            "total_ho_pts": ho_agg["total_ho_pts"],
            "matched_pts": ho_agg["matched_pts"],
            "unmatched_pts": ho_agg["unmatched_pts"],
            "coverage_pct": round(ho_agg["coverage_pct"], 3),
            "pooled_med_cm": round(ho_agg["pooled_med_cm"], 4),
            "pooled_mean_cm": round(ho_agg["pooled_mean_cm"], 4),
            "pooled_rmse_cm": round(ho_agg["pooled_rmse_cm"], 4),
            "pooled_p90_cm": round(ho_agg["pooled_p90_cm"], 4),
            "pooled_p95_cm": round(ho_agg["pooled_p95_cm"], 4),
            "pooled_inlier_5cm_pct": round(ho_agg["pooled_inlier_5cm_pct"], 3),
            "win_med_cpp_ho_med_cm": round(ho_agg["win_med_cpp_ho_med_cm"], 4),
            "win_med_cpp_ho_p90_cm": round(ho_agg["win_med_cpp_ho_p90_cm"], 4),
            "win_med_cpp_ho_mean_cm": round(ho_agg["win_med_cpp_ho_mean_cm"], 4),
        })

        support_rows.append({
            "scope": "ALL11_POOLED",
            "cond": cond,
            "ho_metric_label": HO_METRIC_LABEL,
            "n_windows": len(plist),
            "total_raw_extracted": sum(r["n_raw_extracted"] for r in srows),
            "total_planes_gw": int(len(ths)),
            "total_g": int(m_g.sum()),
            "total_wx": int(m_wx.sum()),
            "total_wy": int(m_wy.sum()),
            "total_w": int(m_w.sum()),
            "total_other": sum(r["n_other"] for r in srows),
            "total_phys_clusters_b2": sum(r["n_phys_clusters"] for r in srows),
            "th_all_med_cm": round(_q_cm(ths, 50), 4),
            "th_all_p90_cm": round(_q_cm(ths, 90), 4),
            "th_g_med_cm": round(_q_cm(ths[m_g], 50), 4),
            "th_g_p90_cm": round(_q_cm(ths[m_g], 90), 4),
            "th_w_med_cm": round(_q_cm(ths[m_w], 50), 4),
            "th_w_p90_cm": round(_q_cm(ths[m_w], 90), 4),
            "th_wx_med_cm": round(_q_cm(ths[m_wx], 50), 4),
            "th_wx_p90_cm": round(_q_cm(ths[m_wx], 90), 4),
            "th_wy_med_cm": round(_q_cm(ths[m_wy], 50), 4),
            "th_wy_p90_cm": round(_q_cm(ths[m_wy], 90), 4),
            "n_points_med": round(float(np.median(npts)), 2),
            "n_scans_med": round(float(np.median(nscs)), 2),
            "area_med_m2": round(float(np.median(areas)), 3),
            "g_cond_pooled": round(nd_g["cond"], 3),
            "w_cond_pooled": round(nd_w["cond"], 3),
            "gw_cond_pooled": round(nd_gw["cond"], 3),
            "gw_cond_seq_med": round(float(np.median([r["gw_cond"] for r in srows])), 3),
            "ho_exact_match_windows": f"{ho_agg['n_exact_layer_match']}/{ho_agg['n_windows']}",
            "ho_total_pts": ho_agg["total_ho_pts"],
            "ho_matched_pts": ho_agg["matched_pts"],
            "ho_unmatched_pts": ho_agg["unmatched_pts"],
            "ho_coverage_pct": round(ho_agg["coverage_pct"], 3),
            "ho_med_cm": round(ho_agg["pooled_med_cm"], 4),
            "ho_mean_cm": round(ho_agg["pooled_mean_cm"], 4),
            "ho_rmse_cm": round(ho_agg["pooled_rmse_cm"], 4),
            "ho_p90_cm": round(ho_agg["pooled_p90_cm"], 4),
            "ho_p95_cm": round(ho_agg["pooled_p95_cm"], 4),
            "ho_inlier_5cm_pct": round(ho_agg["pooled_inlier_5cm_pct"], 3),
            "win_med_cpp_ho_med_cm": round(ho_agg["win_med_cpp_ho_med_cm"], 4),
            "win_med_cpp_ho_p90_cm": round(ho_agg["win_med_cpp_ho_p90_cm"], 4),
            "common_n_cells_4way": cc_all["n_common_cells"],
            "common_th_all_med_cm": round(cc_c["all_med"], 4),
            "common_th_all_p90_cm": round(cc_c["all_p90"], 4),
            "common_th_g_med_cm": round(cc_c["g_med"], 4),
            "common_th_w_med_cm": round(cc_c["w_med"], 4),
            "common_th_wx_med_cm": round(cc_c["wx_med"], 4),
            "common_th_wy_med_cm": round(cc_c["wy_med"], 4),
        })

    write_csv(OUT_DIR / "heldout_scan_residual.csv", ho_rows)
    write_csv(OUT_DIR / "plane_support_summary.csv", support_rows)

    # 5. Parity verification: P2_BALM_PGO vs EXP-104 W3_OVERLAP_PGO_LOCAL
    print("\n=== PARITY CHECK: P2_BALM_PGO vs EXP-104 W3_OVERLAP_PGO_LOCAL ===", flush=True)
    exp104_pq_path = EXP104_RESULTS / "plane_quality.csv"
    with exp104_pq_path.open("r", encoding="utf-8", newline="") as f:
        w3_map = {r["seq"]: r for r in csv.DictReader(f) if r["cond"] == "W3_OVERLAP_PGO_LOCAL"}
    p2_map = {r["seq"]: r for r in seq_rows if r["cond"] == "P2_BALM_PGO"}
    max_dn = 0
    max_dth = 0.0
    max_dho = 0.0
    for s in ALL_SEQS:
        w3, p2 = w3_map[s], p2_map[s]
        dn = int(p2["n_planes"]) - int(w3["n_planes"])
        dth = float(p2["th_all_med_cm"]) - float(w3["th_all_med_cm"])
        dho = float(p2["win_med_cpp_ho_med_cm"]) - float(w3["ho_med_cm"])
        max_dn = max(max_dn, abs(dn))
        max_dth = max(max_dth, abs(dth))
        max_dho = max(max_dho, abs(dho))
        print(
            f"  Seq {s}: n_pln {p2['n_planes']:5d} vs {int(w3['n_planes']):5d} (d={dn:+d}) | "
            f"th_med {p2['th_all_med_cm']:.4f} vs {float(w3['th_all_med_cm']):.4f} (d={dth:+.4f}cm) | "
            f"ho_win_med {p2['win_med_cpp_ho_med_cm']:.4f} vs {float(w3['ho_med_cm']):.4f} (d={dho:+.4f}cm) | "
            f"cond {p2['gw_cond']:.3f} vs {float(w3['normal_cond']):.3f}",
            flush=True,
        )
    print(f"  => Max |dn|={max_dn}, max |d_th_med|={max_dth:.4f} cm, max |d_ho_win_med|={max_dho:.4f} cm", flush=True)

    # 6. Print Table 3 & Common-voxel check & Focused windows
    print("\n=== TABLE 3: ALL11 POOLED (395 W2 WINDOWS) ===", flush=True)
    for r in support_rows:
        print(
            f"  {r['cond']:14s} | pln={r['total_planes_gw']:6d} (G={r['total_g']:6d}, WX={r['total_wx']:5d}, WY={r['total_wy']:5d}, Oth={r['total_other']:5d}) | "
            f"th_all={r['th_all_med_cm']:.3f}/{r['th_all_p90_cm']:.3f} G={r['th_g_med_cm']:.3f} W={r['th_w_med_cm']:.3f} (WX={r['th_wx_med_cm']:.3f}, WY={r['th_wy_med_cm']:.3f}) | "
            f"HO med={r['ho_med_cm']:.3f} rmse={r['ho_rmse_cm']:.3f} p90={r['ho_p90_cm']:.3f} p95={r['ho_p95_cm']:.3f} inl5={r['ho_inlier_5cm_pct']:.2f}% cov={r['ho_coverage_pct']:.2f}% ({r['ho_exact_match_windows']}) | "
            f"Common({r['common_n_cells_4way']}): all={r['common_th_all_med_cm']:.3f} G={r['common_th_g_med_cm']:.3f} W={r['common_th_w_med_cm']:.3f} (WX={r['common_th_wx_med_cm']:.3f}, WY={r['common_th_wy_med_cm']:.3f})",
            flush=True,
        )

    print("\n=== FOCUSED WINDOWS ===", flush=True)
    wr_idx = {(r["seq"], r["seg_id"], r["win_id"], r["cond"]): r for r in win_rows}
    for (s, seg, wi) in sorted(FOCUSED_WINDOWS):
        print(f"  -- Seq {s} s{seg} w{wi} --", flush=True)
        for c in CONDITIONS:
            r = wr_idx[(s, seg, wi, c)]
            print(
                f"    {c:14s}: n={r['n_total']:4d} (G={r['n_g']:4d} WX={r['n_wx']:3d} WY={r['n_wy']:3d}) "
                f"th={r['th_all_med_cm']:.3f}/{r['th_all_p90_cm']:.3f} G={r['th_g_med_cm']:.3f} WX={r['th_wx_med_cm']:.3f} WY={r['th_wy_med_cm']:.3f} "
                f"HO med={r['ho_med_cm']:.3f} rmse={r['ho_rmse_cm']:.3f} p90={r['ho_p90_cm']:.3f} inl5={r['ho_inlier_5cm_pct']:.1f}% cov={r['ho_coverage_pct']:.1f}% cond={r['gw_cond']:.2f}",
                flush=True,
            )

    total_s = time.perf_counter() - t_start
    print(f"\n[DONE] Completed all {n_total_tasks} extractions in {total_s:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
