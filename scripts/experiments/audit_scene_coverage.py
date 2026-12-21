#!/usr/bin/env python3
"""EXP-1: Exact Frame Coverage & Indexing Audit across all 11 KITTI sequences (00-10).

Strictly read-only on existing solver code and baseline outputs.
Follows the exact baseline logic of `eval_core_ablation_af_all11.py` (`run_seq`)
and `eval_pbacalib_rayplane.py` (`extract_window_with_poses`), using exact
GLIM clocks (00 -> batch64, 01-10 -> batch64_times).

Does NOT use GT (`d.xgt`) in any frame classification or selection logic.

Outputs -> results/complementary_scene_selection_20261221/coverage/
  - seq_{seq}_frame_usage.csv
  - seq_{seq}_frame_sets.json
  - frame_coverage_summary.csv
  - frame_set_overlap.csv
  - frame_usage_timeline.png
  - frame_usage_timeline_01.png
  - frame_usage_timeline_04.png
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from eval_improvements_64ch import exact_within_dp_partition
from eval_p1_ablation_all11 import extract_dt_frames_angular
from eval_pbacalib_rayplane import extract_window_with_poses
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.scale_segmentation import estimate_pair_scales

CONFIG_PATH = ROOT / "results/complementary_scene_selection_20261221/configs/experiment_config.json"
DEFAULT_OUT = ROOT / "results/complementary_scene_selection_20261221/coverage"
G64_SEQ00 = "~/PROJECT/glim/batch64/result_kitti{seq}_64/odom_lidar.txt"


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def list_numeric_frames(directory: Path, suffix: str) -> set[int]:
    out: set[int] = set()
    if not directory.is_dir():
        return out
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() == suffix and p.stem.isdigit():
            out.add(int(p.stem))
    return out


def dt_nominated_fids(n_total_frames: int, n_keyframes: int = 24) -> tuple[int, int, list[int]]:
    """Exact replica of fid nomination inside `extract_dt_frames_angular`."""
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    fids = sorted(set(np.linspace(f_start, f_end, min(n_keyframes, f_end - f_start)).round().astype(int).tolist()))
    return int(f_start), int(f_end), [int(f) for f in fids]


def compute_overlap_rows(seq: str, sets: dict[str, set[int]], order: list[str]) -> list[dict]:
    rows = []
    for a in order:
        sa = sets[a]
        for b in order:
            sb = sets[b]
            inter = len(sa & sb)
            union = len(sa | sb)
            rows.append({
                "seq": seq,
                "set_a": a,
                "set_b": b,
                "count_a": len(sa),
                "count_b": len(sb),
                "intersection": inter,
                "frac_a_in_b": round(inter / len(sa), 6) if sa else 0.0,
                "frac_b_in_a": round(inter / len(sb), 6) if sb else 0.0,
                "jaccard": round(inter / union, 6) if union else 0.0,
            })
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit_sequence(seq: str, out_dir: Path, cfg: dict, git_commit: str, run_balm: bool = True) -> dict:
    t0 = time.time()
    g64_pat = G64_SEQ00 if seq == "00" else G64_PATTERN
    glim_path = Path(g64_pat.format(seq=seq)).expanduser().resolve()
    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    times_path = KITTI / f"data_odometry_calib/sequences/{seq}/times.txt"

    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=g64_pat,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64 = d.pairs["64"]
    len_d_ids = len(d.ids)
    max_k_cap = max(12, len_d_ids // 100)

    # Raw timestamps & poses
    kitti_times = np.loadtxt(times_path, dtype=np.float64)
    glim_raw = np.loadtxt(glim_path, dtype=np.float64, ndmin=2)
    glim_ts = glim_raw[:, 0]
    glim_xyz = glim_raw[:, 1:4]
    T_glim = load_glim_se3(glim_path)

    # Disk frame availability
    disk_png = list_numeric_frames(img_dir, ".png")
    disk_bin = list_numeric_frames(lidar_dir, ".bin")
    F_raw = disk_png & disk_bin
    F_times = set(range(len(kitti_times)))
    F_glim = set(range(len(glim_raw)))
    F_raw_synced_all = F_raw & F_times & F_glim

    # COLMAP registered frames
    images_2d = read_colmap_images_with_2d(sfm_dir / "images.bin")
    F_sfm = set(int(f) for f in images_2d.keys())
    tracks = list(read_sparse_tracks(sfm_dir / "points3D.bin"))

    # Exact baseline HE + Multi-Scale DP partition (NO GT)
    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0
    ev = estimate_pair_scales(p64, X0_t0, d.ss)
    part_multi, _ = exact_within_dp_partition(
        p64, len_d_ids, X0_t0, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    groups = part_multi.groups(p64)
    mask_multi = ev.valid & (groups >= 0)
    fit_multi, _, _, _, _ = w.model(p64, part_multi, mask_multi, mask_multi, mask_multi, X0_t0, ev, d.ss, d.hs)
    scales_multi = fit_multi.scales

    # Motion pair endpoint sets in original KITTI frame IDs
    ij = p64.indices
    F_motion: set[int] = set()
    for idx_p in np.flatnonzero(ev.valid & (groups >= 0)):
        F_motion.add(int(d.ids[ij[idx_p, 0]]))
        F_motion.add(int(d.ids[ij[idx_p, 1]]))
    F_cross: set[int] = set()
    for idx_p in np.flatnonzero(ev.valid & (groups == -1)):
        F_cross.add(int(d.ids[ij[idx_p, 0]]))
        F_cross.add(int(d.ids[ij[idx_p, 1]]))

    # Internal scale segment boundaries (matched_idx -> orig_fid)
    internal_b_matched = [int(b) for b in part_multi.boundaries[1:-1]]
    internal_b_orig = [int(d.ids[b]) for b in internal_b_matched]
    internal_b_prev_orig = [int(d.ids[b - 1]) for b in internal_b_matched]
    F_boundary: set[int] = set()
    for bf in internal_b_orig:
        for f in range(bf - 10, bf + 11):
            if f in F_raw:
                F_boundary.add(f)

    # Planned BALM2 windows & exact execution of extract_window_with_poses
    F_planned_win: set[int] = set()
    F_balm: set[int] = set()
    F_surface: set[int] = set()
    F_anchor: set[int] = set()
    planned_windows_meta = []

    for k, (a, b) in enumerate(part_multi.intervals):
        s_k = float(scales_multi[k])
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            w_start = max(sa, smid - 40)
            w_stop = min(sb, smid + 41)
            planned_fids = [int(d.ids[idx]) for idx in range(w_start, w_stop)]
            F_planned_win.update(planned_fids)

            stride_used = 2
            balm_fids = [int(d.ids[idx]) for idx in range(w_start, w_stop, 2)]
            if len(balm_fids) < 10:
                stride_used = 1
                balm_fids = list(planned_fids)
            anc_local = len(balm_fids) // 2
            anc_frame = balm_fids[anc_local]
            anc_in_sfm = anc_frame in images_2d

            accepted = False
            reason = None
            n_planes = None
            n_sfm_pts = None
            if not anc_in_sfm:
                reason = "anchor_not_in_images_2d"
            elif run_balm:
                F_balm.update(balm_fids)
                it = extract_window_with_poses(
                    k, w_start, w_stop, s_k, d, T_glim, lidar_dir, images_2d, tracks
                )
                if it is not None:
                    accepted = True
                    n_planes = int(len(it["plane_c"]))
                    n_sfm_pts = int(len(it["sfm_c"]))
                    assert it["anchor_frame"] == anc_frame
                    assert it["frame_ids"] == balm_fids
                    F_surface.update(it["frame_ids"])
                    F_anchor.add(int(it["anchor_frame"]))
                else:
                    reason = "zero_planes_or_zero_sfm_pts"
            else:
                F_balm.update(balm_fids)
                reason = "balm_skipped_proxy_mode"

            planned_windows_meta.append({
                "seg_k": int(k),
                "win_j": int(j),
                "w_start_matched": int(w_start),
                "w_stop_matched": int(w_stop),
                "stride_used": int(stride_used),
                "n_balm_scans": len(balm_fids),
                "first_fid": int(balm_fids[0]),
                "last_fid": int(balm_fids[-1]),
                "anchor_frame": int(anc_frame),
                "anchor_in_sfm": bool(anc_in_sfm),
                "accepted": bool(accepted),
                "n_planes": n_planes,
                "n_sfm_pts": n_sfm_pts,
                "reject_reason": reason,
            })

    # Verify against frozen config metadata
    fb = cfg["frozen_baseline"][seq]
    assert len(part_multi.intervals) == fb["n_segments_multi"], (
        f"Seq {seq}: n_segments {len(part_multi.intervals)} != frozen {fb['n_segments_multi']}"
    )
    if run_balm:
        assert len(F_anchor) == fb["n_windows"], (
            f"Seq {seq}: n_windows {len(F_anchor)} != frozen {fb['n_windows']}"
        )

    # Original D0_LEGACY DT sampling (BUG: passes len(d.ids) instead of N_raw!)
    n_raw = len(F_raw)
    f_start_leg, f_end_leg, fids_dt_nom = dt_nominated_fids(len_d_ids, n_keyframes=24)
    f_start_raw, f_end_raw, fids_dt_raw_nom = dt_nominated_fids(n_raw, n_keyframes=24)
    dt_frames_leg, dt_stats_leg = extract_dt_frames_angular(
        len_d_ids, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5
    )
    F_dt_nominated = set(fids_dt_nom)
    F_dt_original = set(int(df["frame"]) for df in dt_frames_leg)

    d_ids_set = set(int(x) for x in d.ids)
    raw_sorted = sorted(F_raw)
    max_raw_fid = max(raw_sorted) if raw_sorted else -1

    d0_tail_truncated_raw_ids = sorted(f for f in F_raw if f > f_end_leg and f <= f_end_raw)
    d0_tail_beyond_max_nom = sorted(f for f in F_raw if f > max(fids_dt_nom))
    d0_unreg_nom = sorted(f for f in F_dt_nominated if f not in F_sfm)
    d0_unreg_acc = sorted(f for f in F_dt_original if f not in F_sfm)
    d0_outside_glim_nom = sorted(f for f in F_dt_nominated if f not in F_glim)
    d0_outside_glim_acc = sorted(f for f in F_dt_original if f not in F_glim)
    d0_not_in_d_ids_nom = sorted(f for f in F_dt_nominated if f not in d_ids_set)
    d0_not_in_d_ids_acc = sorted(f for f in F_dt_original if f not in d_ids_set)
    d0_rejected_nom = sorted(F_dt_nominated - F_dt_original)

    F_unused = F_raw - F_surface
    F_unregistered = F_raw - F_sfm

    # Verify exact mapping: matched_idx -> original_kitti_frame_id -> colmap_image_id
    fid_to_midx = {int(fid): int(idx) for idx, fid in enumerate(d.ids)}
    # Verify segment_k per matched_idx
    midx_to_seg = {}
    for k, (a, b) in enumerate(part_multi.intervals):
        for idx in range(a, b):
            midx_to_seg[idx] = k

    # Sanity checks on mapping consistency
    mapping_errors = []
    for midx, fid in enumerate(d.ids):
        fid = int(fid)
        if fid not in F_sfm:
            mapping_errors.append(f"d.ids[{midx}]={fid} not in images_2d")
        if fid not in F_raw:
            mapping_errors.append(f"d.ids[{midx}]={fid} missing png or bin")
        if fid >= len(kitti_times):
            mapping_errors.append(f"d.ids[{midx}]={fid} outside times.txt")
        if fid >= len(glim_raw):
            mapping_errors.append(f"d.ids[{midx}]={fid} outside odom_lidar.txt")

    # Save per-frame CSV
    all_universe = sorted(F_raw | F_times | F_glim | F_sfm)
    usage_rows = []
    for fid in all_universe:
        midx = fid_to_midx.get(fid, "")
        colmap_id = images_2d[fid]["image_id"] if fid in images_2d else ""
        k_ts = f"{kitti_times[fid]:.9f}" if fid < len(kitti_times) else ""
        g_ts = f"{glim_ts[fid]:.9f}" if fid < len(glim_raw) else ""
        gx = f"{glim_xyz[fid, 0]:.6f}" if fid < len(glim_raw) else ""
        gy = f"{glim_xyz[fid, 1]:.6f}" if fid < len(glim_raw) else ""
        seg_k = midx_to_seg.get(midx, "") if midx != "" else ""
        usage_rows.append({
            "seq": seq,
            "original_kitti_frame_id": fid,
            "matched_idx": midx,
            "colmap_image_id": colmap_id,
            "kitti_timestamp": k_ts,
            "glim_timestamp": g_ts,
            "lidar_bin": f"{fid:06d}.bin",
            "lidar_bin_exists": int(fid in disk_bin),
            "image_png": f"{fid:06d}.png",
            "image_png_exists": int(fid in disk_png),
            "in_times": int(fid in F_times),
            "in_glim": int(fid in F_glim),
            "in_F_raw": int(fid in F_raw),
            "in_F_sfm": int(fid in F_sfm),
            "in_F_motion": int(fid in F_motion),
            "in_F_cross": int(fid in F_cross),
            "in_F_planned_win": int(fid in F_planned_win),
            "in_F_balm": int(fid in F_balm),
            "in_F_surface": int(fid in F_surface),
            "in_F_anchor": int(fid in F_anchor),
            "in_F_dt_nominated": int(fid in F_dt_nominated),
            "in_F_dt_original": int(fid in F_dt_original),
            "in_F_unused": int(fid in F_unused),
            "in_F_unregistered": int(fid in F_unregistered),
            "in_F_boundary": int(fid in F_boundary),
            "segment_k_matched": seg_k,
            "glim_x_m": gx,
            "glim_y_m": gy,
        })
    write_csv(out_dir / f"seq_{seq}_frame_usage.csv", usage_rows)

    sets = {
        "F_raw": F_raw,
        "F_sfm": F_sfm,
        "F_motion": F_motion,
        "F_cross": F_cross,
        "F_planned_win": F_planned_win,
        "F_balm": F_balm,
        "F_surface": F_surface,
        "F_anchor": F_anchor,
        "F_dt_nominated": F_dt_nominated,
        "F_dt_original": F_dt_original,
        "F_unused": F_unused,
        "F_unregistered": F_unregistered,
        "F_boundary": F_boundary,
    }
    set_order = [
        "F_raw", "F_sfm", "F_motion", "F_cross", "F_planned_win",
        "F_balm", "F_surface", "F_anchor", "F_dt_original",
        "F_unused", "F_unregistered", "F_boundary",
    ]
    overlap_rows = compute_overlap_rows(seq, sets, set_order)

    sets_json = {
        "seq": seq,
        "git_commit": git_commit,
        "config_path": str(CONFIG_PATH),
        "glim_path": str(glim_path),
        "glim_clock": d.meta["clocks"]["64"],
        "glim_clock_note": fb["clock_note"],
        "sfm_dir": str(sfm_dir),
        "lidar_dir": str(lidar_dir),
        "img_dir": str(img_dir),
        "times_path": str(times_path),
        "deg_multi_frozen_meta": bool(fb["deg_multi"]),
        "n_segments_multi": int(len(part_multi.intervals)),
        "n_windows_planned": int(len(planned_windows_meta)),
        "n_windows_accepted": int(len(F_anchor)) if run_balm else None,
        "exact_vs_proxy": {
            "F_raw": "exact (disk image_2/*.png & velodyne/*.bin)",
            "F_sfm": "exact (COLMAP images.bin)",
            "F_motion": "exact (ev.valid & groups >= 0)",
            "F_cross": "exact (ev.valid & groups == -1)",
            "F_planned_win": "exact (union [max(sa, smid-40), min(sb, smid+41)) via d.ids)",
            "F_balm": "exact (scans passed to run_balm2)" if run_balm else "proxy (balm skipped)",
            "F_surface": "exact (scans in accepted extract_window_with_poses)" if run_balm else "proxy (unavailable)",
            "F_anchor": "exact (anchor_frame of accepted extract_window_with_poses)" if run_balm else "proxy (unavailable)",
            "F_dt_original": "exact (extract_dt_frames_angular(len(d.ids), ...))",
            "F_unused": "exact (F_raw \\ F_surface)" if run_balm else "proxy",
            "F_unregistered": "exact (F_raw \\ F_sfm)",
            "F_boundary": "exact (±10 orig fids around d.ids[b] for internal b in boundaries[1:-1])",
        },
        "boundaries_matched_idx": [int(b) for b in part_multi.boundaries],
        "boundaries_internal_matched_idx": internal_b_matched,
        "boundaries_internal_orig_fid": internal_b_orig,
        "boundaries_internal_prev_orig_fid": internal_b_prev_orig,
        "len_d_ids": int(len_d_ids),
        "n_raw": int(n_raw),
        "n_raw_png": int(len(disk_png)),
        "n_raw_bin": int(len(disk_bin)),
        "n_raw_times": int(len(F_times)),
        "n_raw_glim": int(len(F_glim)),
        "n_raw_synced_all": int(len(F_raw_synced_all)),
        "raw_vs_times_diff": int(n_raw - len(F_times)),
        "raw_vs_glim_diff": int(n_raw - len(F_glim)),
        "raw_vs_sfm_diff": int(n_raw - len(F_sfm)),
        "mapping_errors_count": int(len(mapping_errors)),
        "mapping_errors_sample": mapping_errors[:10],
        "d0_legacy_bug_audit": {
            "passed_n_total_frames": int(len_d_ids),
            "correct_n_raw": int(n_raw),
            "gap_n_raw_minus_len_d_ids": int(n_raw - len_d_ids),
            "legacy_f_start": f_start_leg,
            "legacy_f_end": f_end_leg,
            "raw_f_start": f_start_raw,
            "raw_f_end": f_end_raw,
            "max_raw_fid": int(max_raw_fid),
            "max_d_ids_fid": int(d.ids[-1]),
            "d0_legacy_nominated_fids": fids_dt_nom,
            "d0_legacy_accepted_fids": sorted(F_dt_original),
            "d0_legacy_rejected_fids": d0_rejected_nom,
            "d0_raw_correct_nominated_fids": fids_dt_raw_nom,
            "d0_legacy_tail_truncated_count": len(d0_tail_truncated_raw_ids),
            "d0_legacy_tail_truncated": d0_tail_truncated_raw_ids,
            "d0_legacy_frames_beyond_max_nom_count": len(d0_tail_beyond_max_nom),
            "d0_legacy_unregistered_sampled_count": len(d0_unreg_nom),
            "d0_legacy_unregistered_sampled": d0_unreg_nom,
            "d0_legacy_unregistered_accepted_count": len(d0_unreg_acc),
            "d0_legacy_unregistered_accepted": d0_unreg_acc,
            "d0_legacy_outside_glim_sampled": d0_outside_glim_nom,
            "d0_legacy_outside_glim_accepted": d0_outside_glim_acc,
            "d0_legacy_not_in_d_ids_sampled": d0_not_in_d_ids_nom,
            "d0_legacy_not_in_d_ids_accepted": d0_not_in_d_ids_acc,
            "dt_stats_legacy": dt_stats_leg,
        },
        "set_counts": {k: int(len(v)) for k, v in sets.items()},
        "set_fractions_of_raw": {k: round(len(v) / max(n_raw, 1), 6) for k, v in sets.items()},
        "planned_windows": planned_windows_meta,
        "elapsed_s": round(time.time() - t0, 2),
        "sets": {k: sorted(int(x) for x in v) for k, v in sets.items()},
    }
    (out_dir / f"seq_{seq}_frame_sets.json").write_text(json.dumps(sets_json, indent=2))

    summary_row = {
        "seq": seq,
        "clock": fb["clock_note"],
        "n_raw": n_raw,
        "n_times": len(F_times),
        "n_glim": len(F_glim),
        "len_d_ids": len_d_ids,
        "n_sfm": len(F_sfm),
        "n_unregistered": len(F_unregistered),
        "frac_unregistered": round(len(F_unregistered) / max(n_raw, 1), 4),
        "n_seg": len(part_multi.intervals),
        "n_win_planned": len(planned_windows_meta),
        "n_win_accepted": len(F_anchor),
        "n_motion": len(F_motion),
        "n_cross": len(F_cross),
        "n_planned_win": len(F_planned_win),
        "n_balm": len(F_balm),
        "n_surface": len(F_surface),
        "frac_surface": round(len(F_surface) / max(n_raw, 1), 4),
        "n_anchor": len(F_anchor),
        "n_dt_nom": len(F_dt_nominated),
        "n_dt_orig": len(F_dt_original),
        "n_boundary": len(F_boundary),
        "n_unused": len(F_unused),
        "frac_unused": round(len(F_unused) / max(n_raw, 1), 4),
        "d0_gap_frames": n_raw - len_d_ids,
        "d0_tail_trunc_cnt": len(d0_tail_truncated_raw_ids),
        "d0_unreg_nom_cnt": len(d0_unreg_nom),
        "d0_unreg_acc_cnt": len(d0_unreg_acc),
        "d0_outside_glim_nom_cnt": len(d0_outside_glim_nom),
        "d0_not_in_dids_nom_cnt": len(d0_not_in_d_ids_nom),
        "mapping_errors": len(mapping_errors),
        "deg_multi_frozen": int(fb["deg_multi"]),
        "elapsed_s": round(time.time() - t0, 2),
    }

    print(
        f"[{seq}] raw={n_raw:4d} glim={len(F_glim):4d} sfm={len(F_sfm):4d} d_ids={len_d_ids:4d} | "
        f"K={len(part_multi.intervals):2d} win={len(F_anchor):2d}/{len(planned_windows_meta):2d} | "
        f"surf={len(F_surface):4d} ({100*summary_row['frac_surface']:5.1f}%) "
        f"unused={len(F_unused):4d} ({100*summary_row['frac_unused']:5.1f}%) | "
        f"dt={len(F_dt_original):2d}/{len(F_dt_nominated):2d} "
        f"d0_tail={len(d0_tail_truncated_raw_ids):3d} d0_unreg={len(d0_unreg_nom):2d} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )

    return {
        "summary_row": summary_row,
        "overlap_rows": overlap_rows,
        "sets": sets,
        "sets_json": sets_json,
        "glim_xyz": glim_xyz,
        "kitti_times": kitti_times,
    }


def plot_all11_timelines(results: dict[str, dict], out_path: Path) -> None:
    seqs = sorted(results.keys())
    fig, axes = plt.subplots(len(seqs), 1, figsize=(15, 1.35 * len(seqs) + 1.0), sharex=False)
    if len(seqs) == 1:
        axes = [axes]

    colors = {
        "unreg": "#d9d9d9",
        "sfm": "#9ecae1",
        "motion": "#4292c6",
        "cross": "#ff7f0e",
        "surface": "#2ca02c",
        "anchor": "#006400",
        "dt": "#d62728",
        "boundary": "#9467bd",
    }

    for ax, seq in zip(axes, seqs):
        res = results[seq]
        sets = res["sets"]
        sj = res["sets_json"]
        n_raw = sj["n_raw"]
        sr = res["summary_row"]

        # Row 0: F_raw / F_sfm / F_unregistered
        ax.broken_barh([(0, n_raw)], (2.0, 0.8), facecolors=colors["unreg"], edgecolor="none")
        for f in sorted(sets["F_sfm"]):
            ax.axvspan(f - 0.5, f + 0.5, ymin=2.0/3.2, ymax=2.8/3.2, color=colors["sfm"], lw=0)

        # Row 1: F_motion & F_cross
        for f in sorted(sets["F_motion"]):
            ax.axvspan(f - 0.5, f + 0.5, ymin=1.1/3.2, ymax=1.9/3.2, color=colors["motion"], lw=0)
        for f in sorted(sets["F_cross"]):
            ax.axvspan(f - 0.5, f + 0.5, ymin=1.1/3.2, ymax=1.9/3.2, color=colors["cross"], lw=0)

        # Row 2: F_surface & anchors & DT
        for f in sorted(sets["F_surface"]):
            ax.axvspan(f - 0.5, f + 0.5, ymin=0.2/3.2, ymax=1.0/3.2, color=colors["surface"], lw=0)
        if sets["F_anchor"]:
            ax.scatter(sorted(sets["F_anchor"]), [0.6] * len(sets["F_anchor"]),
                       s=20, c=colors["anchor"], marker="^", zorder=5, linewidths=0.4, edgecolors="white")
        if sets["F_dt_original"]:
            ax.scatter(sorted(sets["F_dt_original"]), [0.35] * len(sets["F_dt_original"]),
                       s=14, c=colors["dt"], marker="o", zorder=6, linewidths=0.3, edgecolors="white")

        # Boundaries
        for bf in sj["boundaries_internal_orig_fid"]:
            ax.axvline(bf, color=colors["boundary"], ls="--", lw=0.9, alpha=0.85, zorder=4)

        ax.set_xlim(0, n_raw)
        ax.set_ylim(0, 3.2)
        ax.set_yticks([])
        deg_tag = " [DEG]" if sj["deg_multi_frozen_meta"] else ""
        ax.set_ylabel(
            f"{seq}{deg_tag}\nN={n_raw}\nUn={100*sr['frac_unused']:.0f}%",
            rotation=0, labelpad=38, va="center", fontsize=8.5, fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.5)

    handles = [
        mpatches.Patch(color=colors["unreg"], label="Unregistered (F_raw \\ F_sfm)"),
        mpatches.Patch(color=colors["sfm"], label="SfM registered (F_sfm)"),
        mpatches.Patch(color=colors["motion"], label="HE used endpoints (F_motion)"),
        mpatches.Patch(color=colors["cross"], label="HE boundary-crossing (F_cross)"),
        mpatches.Patch(color=colors["surface"], label="Accepted Surface BALM2 (F_surface)"),
        plt.Line2D([0], [0], marker="^", color="w", label="Surface anchor (F_anchor)", markerfacecolor=colors["anchor"], markersize=7),
        plt.Line2D([0], [0], marker="o", color="w", label="Original DT frame (F_dt_original)", markerfacecolor=colors["dt"], markersize=6),
        plt.Line2D([0], [0], color=colors["boundary"], ls="--", lw=1.2, label="Scale segment boundary"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("KITTI 00–10 Exact Frame Coverage Timeline (Original KITTI Frame IDs)", y=1.015, fontsize=12, fontweight="bold")
    axes[-1].set_xlabel("Original KITTI Frame ID", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_detailed_seq(seq: str, res: dict, out_path: Path) -> None:
    sets = res["sets"]
    sj = res["sets_json"]
    xyz = res["glim_xyz"]
    n_glim = len(xyz)
    n_raw = sj["n_raw"]
    sr = res["summary_row"]

    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.65, 1.0], hspace=0.30)

    # Panel 1: GLIM X-Y trajectory
    ax0 = fig.add_subplot(gs[0])
    # Base trajectory
    ax0.plot(xyz[:, 0], xyz[:, 1], color="#bdbdbd", lw=2.0, label=f"GLIM path (N={n_glim})", zorder=1)

    def scatter_set(s_name: str, label: str, color: str, size: float, marker: str, zorder: int, alpha: float = 0.85):
        fids = [f for f in sorted(sets[s_name]) if f < n_glim]
        if fids:
            ax0.scatter(xyz[fids, 0], xyz[fids, 1], c=color, s=size, marker=marker,
                        label=f"{label} (n={len(sets[s_name])})", zorder=zorder, alpha=alpha, edgecolors="none")

    scatter_set("F_unused", "Unused (F_raw \\ F_surface)", "#999999", 14, "o", 2, 0.55)
    scatter_set("F_motion", "HE used (F_motion)", "#4292c6", 22, "o", 3, 0.7)
    scatter_set("F_surface", "Surface BALM2 (F_surface)", "#2ca02c", 30, "s", 4, 0.85)
    scatter_set("F_cross", "HE crossing (F_cross)", "#ff7f0e", 42, "x", 5, 0.95)
    # Boundaries
    b_fids = [f for f in sj["boundaries_internal_orig_fid"] if f < n_glim]
    if b_fids:
        ax0.scatter(xyz[b_fids, 0], xyz[b_fids, 1], c="#9467bd", s=160, marker="D",
                    edgecolors="black", linewidths=0.8, label=f"Scale boundary (n={len(b_fids)})", zorder=6)
    # Anchors
    a_fids = [f for f in sorted(sets["F_anchor"]) if f < n_glim]
    if a_fids:
        ax0.scatter(xyz[a_fids, 0], xyz[a_fids, 1], c="#006400", s=120, marker="^",
                    edgecolors="white", linewidths=0.8, label=f"Surface anchor (n={len(sets['F_anchor'])})", zorder=7)
    # DT original
    dt_fids = [f for f in sorted(sets["F_dt_original"]) if f < n_glim]
    if dt_fids:
        ax0.scatter(xyz[dt_fids, 0], xyz[dt_fids, 1], c="#d62728", s=65, marker="o",
                    edgecolors="white", linewidths=0.6, label=f"Original DT (n={len(sets['F_dt_original'])})", zorder=8)
    # Highlight start / end
    ax0.annotate("START (0)", (xyz[0, 0], xyz[0, 1]), fontsize=8, fontweight="bold", xytext=(6, 6), textcoords="offset points")
    ax0.annotate(f"END ({n_glim-1})", (xyz[-1, 0], xyz[-1, 1]), fontsize=8, fontweight="bold", xytext=(6, -10), textcoords="offset points")
    if n_raw > n_glim:
        ax0.text(
            0.01, 0.03,
            f"Note: GLIM ends at frame {n_glim-1} while F_raw ends at frame {n_raw-1} ({n_raw-n_glim} trailing frames lack GLIM poses)",
            transform=ax0.transAxes, fontsize=8.5, color="#8c2d04",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff3cd", ec="#d9a441", alpha=0.9),
        )

    ax0.set_aspect("equal", adjustable="datalim")
    ax0.set_xlabel("GLIM X (m)", fontsize=10)
    ax0.set_ylabel("GLIM Y (m)", fontsize=10)
    deg_tag = " [DEGENERATE]" if sj["deg_multi_frozen_meta"] else ""
    ax0.set_title(
        f"KITTI {seq}{deg_tag}: Spatial Coverage (N_raw={n_raw}, len(d.ids)={sj['len_d_ids']}, "
        f"K={sj['n_seg'] if 'n_seg' in sj else sj['n_segments_multi']}, "
        f"Surface={100*sr['frac_surface']:.1f}%, Unused={100*sr['frac_unused']:.1f}%)",
        fontsize=11.5, fontweight="bold",
    )
    ax0.legend(loc="best", fontsize=8, ncol=2, frameon=True)
    ax0.grid(True, alpha=0.25)

    # Panel 2: Frame-ID timeline lanes
    ax1 = fig.add_subplot(gs[1])
    lanes = [
        ("F_unused", "#bdbdbd"),
        ("F_dt_original", "#d62728"),
        ("F_anchor", "#006400"),
        ("F_surface", "#2ca02c"),
        ("F_cross", "#ff7f0e"),
        ("F_motion", "#4292c6"),
        ("F_sfm", "#9ecae1"),
    ]
    for y, (name, col) in enumerate(lanes):
        vals = sorted(sets[name])
        if name in ("F_anchor", "F_dt_original"):
            ax1.scatter(vals, [y] * len(vals), c=col, s=36,
                        marker="^" if name == "F_anchor" else "o",
                        edgecolors="black", linewidths=0.3, zorder=5)
        else:
            for f in vals:
                ax1.plot([f, f], [y - 0.34, y + 0.34], color=col, lw=1.2)
    for bf in sj["boundaries_internal_orig_fid"]:
        ax1.axvline(bf, color="#9467bd", ls="--", lw=1.4, label="Scale boundary", zorder=6)
    ax1.axvline(sj["d0_legacy_bug_audit"]["legacy_f_end"], color="#8c2d04", ls=":", lw=1.4,
                label=f"D0_LEGACY f_end={sj['d0_legacy_bug_audit']['legacy_f_end']}", zorder=6)
    if n_raw > n_glim:
        ax1.axvspan(n_glim, n_raw, color="#fde0dd", alpha=0.45, label="No GLIM pose")

    ax1.set_yticks(range(len(lanes)))
    ax1.set_yticklabels([f"{n} ({len(sets[n])})" for n, _ in lanes], fontsize=8.5)
    ax1.set_xlim(-2, n_raw + 2)
    ax1.set_ylim(-0.6, len(lanes) - 0.4)
    ax1.set_xlabel("Original KITTI Frame ID", fontsize=10)
    ax1.set_title("Per-Frame Set Membership Timeline", fontsize=10.5)
    # Deduplicate legend labels
    h, l = ax1.get_legend_handles_labels()
    by_label = dict(zip(l, h))
    if by_label:
        ax1.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8, frameon=True)
    ax1.grid(axis="x", alpha=0.25)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-balm", action="store_true", help="Skip BALM2 calls (proxy mode; not default).")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_PATH.read_text())
    git_commit = get_git_commit()

    print(f"=== EXP-1 Scene Coverage Audit (commit={git_commit}, seqs={args.seqs}, run_balm={not args.skip_balm}) ===", flush=True)
    results = {}
    summary_rows = []
    overlap_rows = []
    t_all = time.time()
    for seq in args.seqs:
        res = audit_sequence(seq, out_dir, cfg, git_commit, run_balm=not args.skip_balm)
        results[seq] = res
        summary_rows.append(res["summary_row"])
        overlap_rows.extend(res["overlap_rows"])

    # Aggregate ALL_11 overlap
    set_order = [
        "F_raw", "F_sfm", "F_motion", "F_cross", "F_planned_win",
        "F_balm", "F_surface", "F_anchor", "F_dt_original",
        "F_unused", "F_unregistered", "F_boundary",
    ]
    for a in set_order:
        for b in set_order:
            sub = [r for r in overlap_rows if r["set_a"] == a and r["set_b"] == b and r["seq"] != "ALL_11"]
            ca = sum(r["count_a"] for r in sub)
            cb = sum(r["count_b"] for r in sub)
            inter = sum(r["intersection"] for r in sub)
            union = ca + cb - inter
            overlap_rows.append({
                "seq": "ALL_11",
                "set_a": a,
                "set_b": b,
                "count_a": ca,
                "count_b": cb,
                "intersection": inter,
                "frac_a_in_b": round(inter / ca, 6) if ca else 0.0,
                "frac_b_in_a": round(inter / cb, 6) if cb else 0.0,
                "jaccard": round(inter / union, 6) if union else 0.0,
            })

    # Add TOTAL row to summary CSV
    if len(summary_rows) > 1:
        tot_raw = sum(r["n_raw"] for r in summary_rows)
        tot_surf = sum(r["n_surface"] for r in summary_rows)
        tot_unreg = sum(r["n_unregistered"] for r in summary_rows)
        tot_unused = sum(r["n_unused"] for r in summary_rows)
        total_row = {
            "seq": "ALL_11_SUM",
            "clock": "mixed(00=0.1s)",
            "n_raw": tot_raw,
            "n_times": sum(r["n_times"] for r in summary_rows),
            "n_glim": sum(r["n_glim"] for r in summary_rows),
            "len_d_ids": sum(r["len_d_ids"] for r in summary_rows),
            "n_sfm": sum(r["n_sfm"] for r in summary_rows),
            "n_unregistered": tot_unreg,
            "frac_unregistered": round(tot_unreg / max(tot_raw, 1), 4),
            "n_seg": sum(r["n_seg"] for r in summary_rows),
            "n_win_planned": sum(r["n_win_planned"] for r in summary_rows),
            "n_win_accepted": sum(r["n_win_accepted"] for r in summary_rows),
            "n_motion": sum(r["n_motion"] for r in summary_rows),
            "n_cross": sum(r["n_cross"] for r in summary_rows),
            "n_planned_win": sum(r["n_planned_win"] for r in summary_rows),
            "n_balm": sum(r["n_balm"] for r in summary_rows),
            "n_surface": tot_surf,
            "frac_surface": round(tot_surf / max(tot_raw, 1), 4),
            "n_anchor": sum(r["n_anchor"] for r in summary_rows),
            "n_dt_nom": sum(r["n_dt_nom"] for r in summary_rows),
            "n_dt_orig": sum(r["n_dt_orig"] for r in summary_rows),
            "n_boundary": sum(r["n_boundary"] for r in summary_rows),
            "n_unused": tot_unused,
            "frac_unused": round(tot_unused / max(tot_raw, 1), 4),
            "d0_gap_frames": sum(r["d0_gap_frames"] for r in summary_rows),
            "d0_tail_trunc_cnt": sum(r["d0_tail_trunc_cnt"] for r in summary_rows),
            "d0_unreg_nom_cnt": sum(r["d0_unreg_nom_cnt"] for r in summary_rows),
            "d0_unreg_acc_cnt": sum(r["d0_unreg_acc_cnt"] for r in summary_rows),
            "d0_outside_glim_nom_cnt": sum(r["d0_outside_glim_nom_cnt"] for r in summary_rows),
            "d0_not_in_dids_nom_cnt": sum(r["d0_not_in_dids_nom_cnt"] for r in summary_rows),
            "mapping_errors": sum(r["mapping_errors"] for r in summary_rows),
            "deg_multi_frozen": sum(r["deg_multi_frozen"] for r in summary_rows),
            "elapsed_s": round(time.time() - t_all, 2),
        }
        summary_rows.append(total_row)

    write_csv(out_dir / "frame_coverage_summary.csv", summary_rows)
    write_csv(out_dir / "frame_set_overlap.csv", overlap_rows)

    # Plots
    plot_all11_timelines(results, out_dir / "frame_usage_timeline.png")
    for detail_seq in ("01", "04"):
        if detail_seq in results:
            plot_detailed_seq(detail_seq, results[detail_seq], out_dir / f"frame_usage_timeline_{detail_seq}.png")

    print(f"\nDone in {time.time()-t_all:.1f}s. Saved outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
