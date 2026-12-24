#!/usr/bin/env python3
"""SPADE-EXP-104 Runner: Overlapping-Window BALM2 & Segment-Level LiDAR Map Integration.

Supports:
  --seqs 04 06 01 07   (Phase A) or default all 11 (Phase B)
  --conditions ...     (subset of W0_LEGACY..W5_GLIM_GLOBAL)
  --resume / --skip-existing
  --workers 4
  --phase-a-extra      (runs matched control W2_revoxel & W2_raw_overlap + W0_dedup diagnostics)

Outputs (results/exp104_overlapping_balm2_20261224/):
  - window_inventory.csv
  - overlap_consistency.csv
  - lidar_pose_quality.csv
  - plane_quality.csv
  - correspondence_quality.csv
  - calibration_per_seq.csv
  - calibration_stage_trace.csv
  - paired_comparison.csv
  - runtime.csv
  - exp104_summary.json
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import csv
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Settings
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_normal_c2f_calib import attach_sfm_normals
from exp104_map_and_calib import (
    ALL_CONDITIONS,
    DEFAULT_EXP104_CACHE,
    KITTI,
    LIDAR_LAGS_FRAMES,
    build_sfm_points_for_windows,
    compute_plane_quality_metrics,
    eval_lidar_anchor_and_endpoint,
    eval_lidar_rpe_for_segment,
    evaluate_condition_calibration,
    extract_planes_streaming,
    filter_and_classify_planes,
    load_gt_lidar_poses,
)
from exp104_window_and_pgo import (
    WindowSpec,
    canonical_seg_grid,
    compute_overlap_consistency,
    generate_windows_w0,
    generate_windows_w1,
    generate_windows_w2,
    interpolate_segment_poses,
    run_balm2_cached,
    se3_inv,
    solve_segment_pgo,
)
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    SUBSETS,
    json_default,
    load_base_seq,
    write_csv,
)
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks
from scipy.spatial import cKDTree

OUT_DIR = ROOT / "results/exp104_overlapping_balm2_20261224"
BALM_SET = BALM2Settings(voxel_size=2.0, outer_iters=2, min_range_m=0.5, max_range_m=65.0, eigen_ratio=1.0 / 16.0, final_revoxel=False)


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _build_item(spec: WindowSpec, plane_dict: dict[str, np.ndarray], sfm_dict: dict[str, np.ndarray]) -> dict[str, Any]:
    pc = plane_dict["plane_c"]
    return {
        "seg": spec.seg_id,
        "win_idx": spec.win_id,
        "anchor_frame": spec.anchor_frame,
        "frame_ids": list(spec.frame_ids),
        **plane_dict,
        "tree": cKDTree(pc) if len(pc) > 0 else None,
        **sfm_dict,
    }


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(diffs[0]), float(diffs[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 1:
        return 1.0
    try:
        return float(wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        return float("nan")


def run_seq(
    seq: str,
    *,
    conditions: tuple[str, ...] = ALL_CONDITIONS,
    cache_dir: Path = DEFAULT_EXP104_CACHE,
    skip_existing: bool = True,
    phase_a_extra: bool = False,
) -> dict[str, Any]:
    seq_ckpt = cache_dir / f"seq_{seq}_exp104_result.json"
    if skip_existing and not phase_a_extra and seq_ckpt.is_file():
        obj = json.loads(seq_ckpt.read_text())
        done_conds = {r["cond"] for r in obj.get("cal_rows", [])}
        if set(conditions).issubset(done_conds):
            print(f"[EXP-104 skip] Seq {seq} already completed.", flush=True)
            return obj

    t_seq0 = time.perf_counter()
    print(f"\n=== [EXP-104] Seq {seq} ===", flush=True)
    scalars, _bw, dt_frames, meta = load_base_seq(DEFAULT_ALL11_CACHE, seq)
    s_ref = float(scalars["s_ref"])
    alpha_k = np.asarray(scalars["alpha_k_per_seg"], dtype=np.float64)
    boundaries = np.asarray(scalars["boundaries"], dtype=np.int64)
    n_segs = len(boundaries) - 1
    T_glim = np.asarray(scalars["T_glim"], dtype=np.float64)
    X_he = np.asarray(scalars["X_he"], dtype=np.float64)
    X_gt = np.asarray(scalars["X_gt"], dtype=np.float64)
    K = np.asarray(scalars["K"], dtype=np.float64)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    T_gt_lidar = load_gt_lidar_poses(seq, KITTI)

    # Load COLMAP sparse model once (strictly metric-normalized by s_ref)
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, s_ref)
    images_2d = norm_scene.images_2d
    tracks = norm_scene.tracks

    # Generate W0, W1, W2 window specs across all segments
    w0_specs: list[WindowSpec] = []
    w1_specs: list[WindowSpec] = []
    w2_specs: list[WindowSpec] = []
    for sk in range(n_segs):
        a, b = int(boundaries[sk]), int(boundaries[sk + 1])
        w0_specs.extend(generate_windows_w0(sk, a, b, scan_stride=2))
        w1_specs.extend(generate_windows_w1(sk, a, b, max_len=81, scan_stride=2))
        w2_specs.extend(generate_windows_w2(sk, a, b, win_size=81, nom_step=60, scan_stride=2))

    # Log window inventory & coverage metrics
    inv_rows: list[dict[str, Any]] = []
    for scheme, specs in [("W0_LEGACY", w0_specs), ("W1_FULL_NONOVERLAP", w1_specs), ("W2_FULL_OVERLAP", w2_specs)]:
        for sk in range(n_segs):
            a, b = int(boundaries[sk]), int(boundaries[sk + 1])
            L = b - a
            ss = [sp for sp in specs if sp.seg_id == sk]
            range_cov = set()
            opt_scans = set()
            tot_scan_slots = 0
            ov_scans = 0
            for idx, sp in enumerate(ss):
                range_cov.update(range(sp.w_start, sp.w_stop))
                opt_scans.update(sp.frame_ids)
                tot_scan_slots += len(sp.frame_ids)
                if idx > 0:
                    ov_scans += len(set(ss[idx - 1].frame_ids) & set(sp.frame_ids))
            inv_rows.append({
                "seq": seq, "scheme": scheme, "seg_id": sk, "seg_len": L,
                "n_windows": len(ss),
                "range_cov_pct": round(100.0 * len(range_cov) / max(L, 1), 2),
                "opt_scan_cov_pct": round(100.0 * len(opt_scans) / max(L, 1), 2),
                "n_unique_scans": len(opt_scans),
                "n_total_scan_slots": tot_scan_slots,
                "n_overlap_scans_sum": ov_scans,
                "overlap_ratio": round((tot_scan_slots - len(opt_scans)) / max(tot_scan_slots, 1), 4),
                "win_ranges": ";".join(f"[{sp.w_start},{sp.w_stop})" for sp in ss),
            })

    # Run BALM2 windows (cached & shared across W2/W3/W4!)
    w0_balm = [run_balm2_cached(sp, lidar_dir, T_glim, cache_dir, seq, "W0", settings=BALM_SET, skip_existing=skip_existing) for sp in w0_specs]
    w1_balm = [run_balm2_cached(sp, lidar_dir, T_glim, cache_dir, seq, "W1", settings=BALM_SET, skip_existing=skip_existing) for sp in w1_specs]
    w2_balm = [run_balm2_cached(sp, lidar_dir, T_glim, cache_dir, seq, "W2", settings=BALM_SET, skip_existing=skip_existing) for sp in w2_specs]

    t_balm_w0 = sum(float(r["meta"]["runtime_s"]) for r in w0_balm)
    t_balm_w1 = sum(float(r["meta"]["runtime_s"]) for r in w1_balm)
    t_balm_w2 = sum(float(r["meta"]["runtime_s"]) for r in w2_balm)
    n_fail_w0 = sum(1 for r in w0_balm if r["meta"]["status"] != "OK")
    n_fail_w1 = sum(1 for r in w1_balm if r["meta"]["status"] != "OK")
    n_fail_w2 = sum(1 for r in w2_balm if r["meta"]["status"] != "OK")

    # Overlap consistency (W2 before PGO vs W3 after PGO)
    ov_rows: list[dict[str, Any]] = []
    w2_by_seg: dict[int, list[dict[str, Any]]] = {sk: [] for sk in range(n_segs)}
    for wr in w2_balm:
        w2_by_seg[wr["spec"].seg_id].append(wr)

    pgo_by_seg: dict[int, dict[str, Any]] = {}
    t_pgo_tot = 0.0
    for sk in range(n_segs):
        sw = w2_by_seg[sk]
        for j in range(len(sw) - 1):
            ov = compute_overlap_consistency(sw[j], sw[j + 1])
            if ov:
                ov_rows.append({"seq": seq, "stage": "W2_before_PGO", **ov})
        pgo = solve_segment_pgo(sw, T_glim, steps=(1, 5, 15), max_iters=20)
        pgo_by_seg[sk] = pgo
        t_pgo_tot += float(pgo["meta"]["elapsed_s"])

    # Compute PGO post-alignment overlap residual (should be ~0 since single pose per scan!)
    # Check local relative pose change inside each W2 window after PGO
    pgo_meta_list = [pgo_by_seg[sk]["meta"] for sk in range(n_segs)]

    # Build SfM point lists (legacy no-dedup for W0, dedup closest-anchor for W1..W5)
    sfm_w0_raw, st_sfm_w0_raw = build_sfm_points_for_windows(w0_specs, images_2d, tracks, alpha_k, dedup_by_closest_anchor=False)
    sfm_w1, st_sfm_w1 = build_sfm_points_for_windows(w1_specs, images_2d, tracks, alpha_k, dedup_by_closest_anchor=True)
    sfm_w2, st_sfm_w2 = build_sfm_points_for_windows(w2_specs, images_2d, tracks, alpha_k, dedup_by_closest_anchor=True)
    sfm_w0_dedup, st_sfm_w0_dedup = build_sfm_points_for_windows(w0_specs, images_2d, tracks, alpha_k, dedup_by_closest_anchor=True) if phase_a_extra else (None, None)
    sfm_w2_raw, st_sfm_w2_raw = build_sfm_points_for_windows(w2_specs, images_2d, tracks, alpha_k, dedup_by_closest_anchor=False) if phase_a_extra else (None, None)

    # Helper to attach raw trees & SfM normals once per item list
    def _finalize_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        attach_anchor_raw_trees(seq, items)
        attach_sfm_normals(items)
        return items

    # ------------------------------------------------------------------
    # Build Conditions & Plane Extraction
    # ------------------------------------------------------------------
    cal_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    plane_rows: list[dict[str, Any]] = []
    rt_rows: list[dict[str, Any]] = []

    def _run_cond(
        cname: str,
        items: list[dict[str, Any]],
        dedup_st: dict[str, Any],
        ho_stats_list: list[dict[str, Any]] | None,
        balm_s: float,
        pgo_s: float,
        extract_s: float,
    ) -> None:
        _finalize_items(items)
        pq = compute_plane_quality_metrics(items, T_glim, heldout_stats_list=ho_stats_list)
        plane_rows.append({"seq": seq, "cond": cname, **pq})
        cr, tr, cd = evaluate_condition_calibration(seq, cname, X_he, X_gt, K, dt_frames, items, T_glim, dedup_stats=dedup_st)
        cal_rows.append(cr)
        trace_rows.extend(tr)
        corr_rows.append(cd)
        cold_tot = balm_s + pgo_s + extract_s + float(cr["total_calib_s"])
        rt_rows.append({
            "seq": seq, "cond": cname,
            "balm2_s": round(balm_s, 3), "pgo_s": round(pgo_s, 3),
            "plane_extract_s": round(extract_s, 3),
            "calib_s": round(float(cr["total_calib_s"]), 3),
            "total_cold_s": round(cold_tot, 3),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        })
        print(
            f"  [Seq {seq} {cname:21s}] C3={cr['c3_t_cm']:5.2f}/{cr['c3_r_deg']:.3f}° -> "
            f"DT6={cr['dt_t_cm']:5.2f}/{cr['dt_r_deg']:.3f}° | "
            f"pln={pq['n_planes']:5d} cl={pq['n_phys_clusters']:4d} th={pq['th_all_med_cm']:.3f}cm ho={pq['ho_med_cm']:.3f}cm | "
            f"dt_px={cr['dt_med_dt_px']:.2f} ({cold_tot:.1f}s)",
            flush=True,
        )

    # W0_LEGACY (unmodified baseline)
    if "W0_LEGACY" in conditions:
        items_w0 = [
            _build_item(
                wr["spec"],
                filter_and_classify_planes(wr["planes_world"], wr["poses_world_lidar"][list(wr["spec"].frame_ids).index(wr["spec"].anchor_frame)]),
                sfm_w0_raw[i],
            )
            for i, wr in enumerate(w0_balm)
        ]
        _run_cond("W0_LEGACY", items_w0, st_sfm_w0_raw, None, t_balm_w0, 0.0, 0.0)

    # W1_FULL_NONOVERLAP
    if "W1_FULL_NONOVERLAP" in conditions:
        items_w1 = [
            _build_item(
                wr["spec"],
                filter_and_classify_planes(wr["planes_world"], wr["poses_world_lidar"][list(wr["spec"].frame_ids).index(wr["spec"].anchor_frame)]),
                sfm_w1[i],
            )
            for i, wr in enumerate(w1_balm)
        ]
        _run_cond("W1_FULL_NONOVERLAP", items_w1, st_sfm_w1, None, t_balm_w1, 0.0, 0.0)

    # W2_FULL_OVERLAP
    if "W2_FULL_OVERLAP" in conditions:
        items_w2 = [
            _build_item(
                wr["spec"],
                filter_and_classify_planes(wr["planes_world"], wr["poses_world_lidar"][list(wr["spec"].frame_ids).index(wr["spec"].anchor_frame)]),
                sfm_w2[i],
            )
            for i, wr in enumerate(w2_balm)
        ]
        _run_cond("W2_FULL_OVERLAP", items_w2, st_sfm_w2, None, t_balm_w2, 0.0, 0.0)

    # W3_OVERLAP_PGO_LOCAL (streaming fixed-pose plane extraction per W2 window using PGO poses)
    if "W3_OVERLAP_PGO_LOCAL" in conditions:
        t_ext = 0.0
        items_w3 = []
        ho_w3 = []
        for i, wr in enumerate(w2_balm):
            sp = wr["spec"]
            pgo = pgo_by_seg[sp.seg_id]
            f_map = {int(f): idx for idx, f in enumerate(pgo["frame_ids"])}
            poses_w = np.array([pgo["T_opt"][f_map[int(f)]] for f in sp.frame_ids], dtype=np.float64)
            pw, pm = extract_planes_streaming(sp.frame_ids, poses_w, lidar_dir, heldout_mod=5, heldout_rem=2)
            t_ext += float(pm.get("elapsed_s", 0.0))
            ho_w3.append(pm.get("heldout"))
            anc_idx = list(sp.frame_ids).index(sp.anchor_frame)
            items_w3.append(_build_item(sp, filter_and_classify_planes(pw, poses_w[anc_idx]), sfm_w2[i]))
        _run_cond("W3_OVERLAP_PGO_LOCAL", items_w3, st_sfm_w2, ho_w3, t_balm_w2, t_pgo_tot, t_ext)

    # W4_OVERLAP_PGO_GLOBAL (deduplicated global segment map from PGO poses)
    if "W4_OVERLAP_PGO_GLOBAL" in conditions:
        t_ext = 0.0
        seg_planes_w4: dict[int, BALM2Planes] = {}
        ho_w4 = []
        for sk in range(n_segs):
            pgo = pgo_by_seg[sk]
            pw, pm = extract_planes_streaming(pgo["frame_ids"], pgo["T_opt"], lidar_dir, heldout_mod=5, heldout_rem=2)
            t_ext += float(pm.get("elapsed_s", 0.0))
            ho_w4.append(pm.get("heldout"))
            seg_planes_w4[sk] = pw
        items_w4 = []
        for i, wr in enumerate(w2_balm):
            sp = wr["spec"]
            pgo = pgo_by_seg[sp.seg_id]
            f_map = {int(f): idx for idx, f in enumerate(pgo["frame_ids"])}
            T_anc = pgo["T_opt"][f_map[sp.anchor_frame]]
            items_w4.append(_build_item(sp, filter_and_classify_planes(seg_planes_w4[sp.seg_id], T_anc, max_anchor_dist_m=65.0), sfm_w2[i]))
        _run_cond("W4_OVERLAP_PGO_GLOBAL", items_w4, st_sfm_w2, ho_w4, t_balm_w2, t_pgo_tot, t_ext)

    # W5_GLIM_GLOBAL (exact same unique scans, raw GLIM64 poses)
    if "W5_GLIM_GLOBAL" in conditions:
        t_ext = 0.0
        seg_planes_w5: dict[int, BALM2Planes] = {}
        ho_w5 = []
        for sk in range(n_segs):
            pgo = pgo_by_seg[sk]
            fids = pgo["frame_ids"]
            pw, pm = extract_planes_streaming(fids, T_glim[fids], lidar_dir, heldout_mod=5, heldout_rem=2)
            t_ext += float(pm.get("elapsed_s", 0.0))
            ho_w5.append(pm.get("heldout"))
            seg_planes_w5[sk] = pw
        items_w5 = []
        for i, wr in enumerate(w2_balm):
            sp = wr["spec"]
            T_anc = T_glim[sp.anchor_frame]
            items_w5.append(_build_item(sp, filter_and_classify_planes(seg_planes_w5[sp.seg_id], T_anc, max_anchor_dist_m=65.0), sfm_w2[i]))
        _run_cond("W5_GLIM_GLOBAL", items_w5, st_sfm_w2, ho_w5, 0.0, 0.0, t_ext)

    # Optional Phase A diagnostic matched controls
    if phase_a_extra:
        # W2_revoxel: exact same streaming extractor on W2 BALM2 local poses (isolates extractor vs PGO!)
        t_ext = 0.0
        items_w2r, ho_w2r = [], []
        for i, wr in enumerate(w2_balm):
            sp = wr["spec"]
            pw, pm = extract_planes_streaming(sp.frame_ids, wr["poses_world_lidar"], lidar_dir, heldout_mod=5, heldout_rem=2)
            t_ext += float(pm.get("elapsed_s", 0.0))
            ho_w2r.append(pm.get("heldout"))
            anc_idx = list(sp.frame_ids).index(sp.anchor_frame)
            items_w2r.append(_build_item(sp, filter_and_classify_planes(pw, wr["poses_world_lidar"][anc_idx]), sfm_w2[i]))
        _run_cond("DIAG_W2_REVOXEL", items_w2r, st_sfm_w2, ho_w2r, t_balm_w2, 0.0, t_ext)

        # W2_raw_overlap: no SfM landmark dedup (quantifies duplicate weighting!)
        items_w2raw = [
            _build_item(
                wr["spec"],
                filter_and_classify_planes(wr["planes_world"], wr["poses_world_lidar"][list(wr["spec"].frame_ids).index(wr["spec"].anchor_frame)]),
                sfm_w2_raw[i],
            )
            for i, wr in enumerate(w2_balm)
        ]
        _run_cond("DIAG_W2_RAW_OVERLAP", items_w2raw, st_sfm_w2_raw, None, t_balm_w2, 0.0, 0.0)

        # W0_dedup: check if dedup affects W0
        items_w0d = [
            _build_item(
                wr["spec"],
                filter_and_classify_planes(wr["planes_world"], wr["poses_world_lidar"][list(wr["spec"].frame_ids).index(wr["spec"].anchor_frame)]),
                sfm_w0_dedup[i],
            )
            for i, wr in enumerate(w0_balm)
        ]
        _run_cond("DIAG_W0_DEDUP", items_w0d, st_sfm_w0_dedup, None, t_balm_w0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # LiDAR Trajectory Quality Evaluation (Opt-only + Interp lag=1)
    # ------------------------------------------------------------------
    lidar_rows: list[dict[str, Any]] = []
    for sk in range(n_segs):
        a, b = int(boundaries[sk]), int(boundaries[sk + 1])
        pgo = pgo_by_seg[sk]
        grid_fids = pgo["frame_ids"]
        anc_fid = grid_fids[len(grid_fids) // 2]

        # Build pose dicts for integrated trajectories (W5 GLIM, W4 PGO opt-only, W4 PGO interp)
        T_glim_opt = {int(f): T_glim[int(f)] for f in grid_fids}
        T_pgo_opt = {int(f): pgo["T_opt"][i] for i, f in enumerate(grid_fids)}
        T_pgo_full_arr, is_opt_mask = interpolate_segment_poses(grid_fids, pgo["T_opt"], T_glim, a, b)
        T_pgo_interp = {a + i: T_pgo_full_arr[i] for i in range(b - a)}
        T_glim_interp = {f: T_glim[f] for f in range(a, b)}

        # Common-pair intersection for opt-only grid (lags 2, 10, 30, 60)
        for traj_name, tdict, lags_use, is_interp in [
            ("W5_GLIM64", T_glim_opt, (2, 10, 30, 60), False),
            ("W4_PGO_opt", T_pgo_opt, (2, 10, 30, 60), False),
            ("W5_GLIM64_full", T_glim_interp, (1,), True),
            ("W4_PGO_interp", T_pgo_interp, (1,), True),
        ]:
            rm = eval_lidar_rpe_for_segment(tdict, T_gt_lidar, a, b, lags=lags_use)
            ae = eval_lidar_anchor_and_endpoint(tdict, T_gt_lidar, anc_fid, list(tdict.keys()))
            for lag, m in rm.items():
                lidar_rows.append({
                    "seq": seq, "seg_id": sk, "method": traj_name, "lag_frames": lag,
                    "is_interp": is_interp, **m, **ae,
                })

        # Window-local BALM2 RPE (within W2 windows only; crossing RPE = N/A!)
        w2_local_rpe: dict[int, list[dict[str, float]]] = {lag: [] for lag in (2, 10, 30, 60)}
        w2_local_anc: list[dict[str, float]] = []
        for wr in w2_by_seg[sk]:
            sp = wr["spec"]
            td = {int(f): wr["poses_world_lidar"][i] for i, f in enumerate(sp.frame_ids)}
            rm = eval_lidar_rpe_for_segment(td, T_gt_lidar, sp.w_start, sp.w_stop, lags=(2, 10, 30, 60))
            for lag in (2, 10, 30, 60):
                if rm[lag]["n_pairs"] > 0:
                    w2_local_rpe[lag].append(rm[lag])
            w2_local_anc.append(eval_lidar_anchor_and_endpoint(td, T_gt_lidar, sp.anchor_frame, list(sp.frame_ids)))
        ae_med = {
            k: round(float(np.nanmedian([x[k] for x in w2_local_anc])), 4)
            for k in ("anc_t_rmse_cm", "anc_r_rmse_deg", "end_t_cm", "end_r_deg")
        } if w2_local_anc else {"anc_t_rmse_cm": float("nan"), "anc_r_rmse_deg": float("nan"), "end_t_cm": float("nan"), "end_r_deg": float("nan")}
        for lag in (2, 10, 30, 60):
            lst = w2_local_rpe[lag]
            if lst:
                lidar_rows.append({
                    "seq": seq, "seg_id": sk, "method": "W2_BALM2_local", "lag_frames": lag, "is_interp": False,
                    "n_pairs": sum(int(x["n_pairs"]) for x in lst),
                    "t_med_cm": float(np.nanmedian([x["t_med_cm"] for x in lst])),
                    "t_rmse_cm": float(np.nanmedian([x["t_rmse_cm"] for x in lst])),
                    "t_p90_cm": float(np.nanmedian([x["t_p90_cm"] for x in lst])),
                    "r_med_deg": float(np.nanmedian([x["r_med_deg"] for x in lst])),
                    "r_rmse_deg": float(np.nanmedian([x["r_rmse_deg"] for x in lst])),
                    "r_p90_deg": float(np.nanmedian([x["r_p90_deg"] for x in lst])),
                    **ae_med,
                })

    result = {
        "seq": seq,
        "elapsed_s": round(time.perf_counter() - t_seq0, 2),
        "n_segs": n_segs,
        "balm2_failures": {"W0": n_fail_w0, "W1": n_fail_w1, "W2": n_fail_w2},
        "pgo_meta": pgo_meta_list,
        "inv_rows": inv_rows,
        "ov_rows": ov_rows,
        "lidar_rows": lidar_rows,
        "plane_rows": plane_rows,
        "corr_rows": corr_rows,
        "cal_rows": cal_rows,
        "trace_rows": trace_rows,
        "rt_rows": rt_rows,
    }
    if not phase_a_extra:
        seq_ckpt.write_text(json.dumps(result, indent=2, default=json_default))
    else:
        (cache_dir / f"seq_{seq}_exp104_phasea_diag.json").write_text(json.dumps(result, indent=2, default=json_default))
    print(f"=== [EXP-104] Seq {seq} DONE in {result['elapsed_s']:.1f}s (BALM2 fails={result['balm2_failures']}) ===", flush=True)
    return result


def aggregate_all(cache_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    inv_all, ov_all, lid_all, pln_all, cor_all, cal_all, tr_all, rt_all = [], [], [], [], [], [], [], []
    pgo_all = []
    seqs_found = []
    for s in ALL_SEQS:
        p = cache_dir / f"seq_{s}_exp104_result.json"
        if not p.is_file():
            continue
        seqs_found.append(s)
        o = json.loads(p.read_text())
        inv_all.extend(o["inv_rows"])
        ov_all.extend(o["ov_rows"])
        lid_all.extend(o["lidar_rows"])
        pln_all.extend(o["plane_rows"])
        cor_all.extend(o["corr_rows"])
        cal_all.extend(o["cal_rows"])
        tr_all.extend(o["trace_rows"])
        rt_all.extend(o["rt_rows"])
        for pm in o.get("pgo_meta", []):
            pgo_all.append({"seq": s, **pm})

    write_csv(out_dir / "window_inventory.csv", inv_all)
    write_csv(out_dir / "overlap_consistency.csv", ov_all)
    write_csv(out_dir / "lidar_pose_quality.csv", lid_all)
    write_csv(out_dir / "plane_quality.csv", pln_all)
    write_csv(out_dir / "correspondence_quality.csv", cor_all)
    write_csv(out_dir / "calibration_per_seq.csv", cal_all)
    write_csv(out_dir / "calibration_stage_trace.csv", tr_all)
    write_csv(out_dir / "runtime.csv", rt_all)

    # Paired comparison & subset summary (only if all 11 present)
    pair_rows: list[dict[str, Any]] = []
    summary_obj: dict[str, Any] = {"seqs": seqs_found, "subsets": {}, "pgo_summary": {}}
    if pgo_all:
        summary_obj["pgo_summary"] = {
            "n_segments": len(pgo_all),
            "n_cc_eq_1": sum(1 for x in pgo_all if x["n_cc"] == 1),
            "used_glim_prior": sum(1 for x in pgo_all if x["used_glim_prior"]),
            "n_converged": sum(1 for x in pgo_all if x["converged"]),
            "max_gauge_err": max(float(x["gauge_err"]) for x in pgo_all),
            "med_cost_reduction_pct": round(float(np.median([float(x.get("cost_reduction_pct", 0.0)) for x in pgo_all])), 3),
            "med_diff_vs_glim_m": round(float(np.median([float(x["med_diff_vs_glim_m"]) for x in pgo_all])), 5),
        }

    by = {(r["seq"], r["cond"]): r for r in cal_all}
    contrasts = [
        ("W1_FULL_NONOVERLAP", "W0_LEGACY", "W1-W0"),
        ("W2_FULL_OVERLAP", "W1_FULL_NONOVERLAP", "W2-W1"),
        ("W2_FULL_OVERLAP", "W0_LEGACY", "W2-W0"),
        ("W3_OVERLAP_PGO_LOCAL", "W2_FULL_OVERLAP", "W3-W2"),
        ("W3_OVERLAP_PGO_LOCAL", "W0_LEGACY", "W3-W0"),
        ("W4_OVERLAP_PGO_GLOBAL", "W3_OVERLAP_PGO_LOCAL", "W4-W3"),
        ("W4_OVERLAP_PGO_GLOBAL", "W5_GLIM_GLOBAL", "W4-W5"),
        ("W4_OVERLAP_PGO_GLOBAL", "W0_LEGACY", "W4-W0"),
        ("W5_GLIM_GLOBAL", "W0_LEGACY", "W5-W0"),
    ]
    for sname, sseqs in SUBSETS.items():
        if not all((s, c) in by for s in sseqs for c in ALL_CONDITIONS):
            continue
        summary_obj["subsets"][sname] = {}
        for c in ALL_CONDITIONS:
            c3_t = np.array([float(by[(s, c)]["c3_t_cm"]) for s in sseqs])
            c3_r = np.array([float(by[(s, c)]["c3_r_deg"]) for s in sseqs])
            dt_t = np.array([float(by[(s, c)]["dt_t_cm"]) for s in sseqs])
            dt_r = np.array([float(by[(s, c)]["dt_r_deg"]) for s in sseqs])
            jok = int(np.sum((dt_t < 5.0) & (dt_r < 0.2)))
            summary_obj["subsets"][sname][c] = {
                "n": len(sseqs),
                "c3_mean_cm": round(float(np.mean(c3_t)), 2),
                "c3_mean_r_deg": round(float(np.mean(c3_r)), 3),
                "dt_mean_cm": round(float(np.mean(dt_t)), 2),
                "dt_med_cm": round(float(np.median(dt_t)), 2),
                "dt_rmse_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 2),
                "dt_mean_r_deg": round(float(np.mean(dt_r)), 3),
                "t_lt5": int(np.sum(dt_t < 5.0)),
                "t_lt10": int(np.sum(dt_t < 10.0)),
                "r_lt02": int(np.sum(dt_r < 0.2)),
                "joint_ok": jok,
            }
        for ca, cb, label in contrasts:
            dt = np.array([float(by[(s, ca)]["dt_t_cm"]) - float(by[(s, cb)]["dt_t_cm"]) for s in sseqs])
            dr = np.array([float(by[(s, ca)]["dt_r_deg"]) - float(by[(s, cb)]["dt_r_deg"]) for s in sseqs])
            lo, hi = _bootstrap_ci(dt)
            loo_min = float(min(np.mean(np.delete(dt, i)) for i in range(len(sseqs)))) if len(sseqs) > 1 else float(dt[0])
            loo_max = float(max(np.mean(np.delete(dt, i)) for i in range(len(sseqs)))) if len(sseqs) > 1 else float(dt[0])
            pair_rows.append({
                "subset": sname, "contrast": label, "n": len(sseqs),
                "mean_dt_cm": round(float(np.mean(dt)), 3), "med_dt_cm": round(float(np.median(dt)), 3),
                "ci95_lo_cm": round(lo, 3), "ci95_hi_cm": round(hi, 3),
                "wilcoxon_p_t": round(_wilcoxon_p(dt), 5),
                "n_imp": int(np.sum(dt < -0.05)), "n_wor": int(np.sum(dt > 0.05)), "n_tie": int(np.sum(np.abs(dt) <= 0.05)),
                "looso_min_cm": round(loo_min, 3), "looso_max_cm": round(loo_max, 3),
                "mean_dr_deg": round(float(np.mean(dr)), 4),
            })

    write_csv(out_dir / "paired_comparison.csv", pair_rows)
    (out_dir / "exp104_summary.json").write_text(json.dumps(summary_obj, indent=2, default=json_default))
    print(f"\n[EXP-104] Aggregated {len(seqs_found)}/11 seqs -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--conditions", nargs="+", default=list(ALL_CONDITIONS))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_EXP104_CACHE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase-a-extra", action="store_true")
    args = parser.parse_args()

    skip = args.skip_existing or args.resume
    t0 = time.perf_counter()
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            run_seq(s, conditions=tuple(args.conditions), cache_dir=args.cache_dir, skip_existing=skip, phase_a_extra=args.phase_a_extra)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(run_seq, s, conditions=tuple(args.conditions), cache_dir=args.cache_dir, skip_existing=skip, phase_a_extra=args.phase_a_extra)
                for s in args.seqs
            ]
            for fut in cf.as_completed(futs):
                fut.result()

    if not args.phase_a_extra:
        aggregate_all(args.cache_dir, args.out_dir)
    print(f"[EXP-104] Total wall time: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
