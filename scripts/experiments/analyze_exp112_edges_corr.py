#!/usr/bin/env python3
"""Analysis Agent A: Edge Extraction & Correspondence Quality for SPADE-EXP-112.

Stdlib-only read-only analysis over:
  - edge_extraction_per_seq.csv (11 rows)
  - frame_inventory.csv (264 rows)
  - correspondence_quality.csv (66 rows)
  - correspondence_breakdown_summary.json

Writes:
  - results/exp112_dt_refinement_audit_20261229/analysis_edges_corr.json
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/home/myungw00/PROJECT/SPADE-Calib")
AUDIT_DIR = ROOT / "results" / "exp112_dt_refinement_audit_20261229"
OUT_JSON = AUDIT_DIR / "analysis_edges_corr.json"

EDGE_CSV = AUDIT_DIR / "edge_extraction_per_seq.csv"
FRAME_CSV = AUDIT_DIR / "frame_inventory.csv"
CORR_CSV = AUDIT_DIR / "correspondence_quality.csv"
BREAKDOWN_JSON = AUDIT_DIR / "correspondence_breakdown_summary.json"

SEQS = [f"{i:02d}" for i in range(11)]
KEY_SEQS = ["01", "02", "04", "06", "07"]
POSE_NAMES = ["X_C3", "X_DT", "X_GT"]
SUPPORT_MODES = ["fixed_c3", "dynamic"]
ORIENT_BINS = ["0-15", "15-30", "30-45", "45-60", "60-90", "unknown"]
DEPTH_BINS = ["0-5", "5-10", "10-20", "20-30", "30-50", "50+"]
HORIZ_BINS = ["h0", "h1", "h2", "h3"]
VERT_BINS = ["v0", "v1", "v2", "v3"]
RADIAL_BINS = ["rad0", "rad1", "rad2", "rad3"]
EDGE_TYPE_BINS = ["vertical", "horizontal", "diagonal", "unknown"]
GRID_BINS = [f"r{r}_c{c}" for r in range(4) for c in range(4)]


def safe_float(val: Any, nan_log: List[str], ctx: str) -> Optional[float]:
    if val is None or val == "":
        nan_log.append(f"missing:{ctx}")
        return None
    f = float(val)
    if not math.isfinite(f):
        nan_log.append(f"nonfinite:{ctx}={val}")
        return None
    return f


def safe_int(val: Any) -> int:
    return int(round(float(val)))


def summarize_values(vals: Sequence[Optional[float]], labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    paired: List[Tuple[Optional[str], float]] = []
    for i, v in enumerate(vals):
        if v is not None and math.isfinite(v):
            lbl = labels[i] if labels is not None else None
            paired.append((lbl, float(v)))
    if not paired:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "sum": None}
    nums = [p[1] for p in paired]
    min_pair = min(paired, key=lambda x: x[1])
    max_pair = max(paired, key=lambda x: x[1])
    out: Dict[str, Any] = {
        "n": len(nums),
        "mean": statistics.fmean(nums),
        "median": statistics.median(nums),
        "min": min_pair[1],
        "max": max_pair[1],
        "sum": math.fsum(nums),
    }
    if labels is not None:
        out["min_seq"] = min_pair[0]
        out["max_seq"] = max_pair[0]
    return out


def weighted_mean(vals: Sequence[Optional[float]], weights: Sequence[Optional[float]]) -> Optional[float]:
    num = 0.0
    den = 0.0
    for v, w in zip(vals, weights):
        if v is None or w is None:
            continue
        if not (math.isfinite(v) and math.isfinite(w)) or w <= 0.0:
            continue
        num += v * w
        den += w
    return num / den if den > 0.0 else None


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_nonfinite_json(obj: Any, path: str = "$") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(count_nonfinite_json(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(count_nonfinite_json(v, f"{path}[{i}]"))
    return bad


def parse_semicolon_ints(s: str) -> List[int]:
    if not s:
        return []
    return [int(x) for x in s.split(";") if x != ""]


def analyze_frame_inventory(
    frame_rows: List[Dict[str, str]],
    nan_log: List[str],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    by_seq: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in frame_rows:
        by_seq[r["seq"]].append(r)

    per_seq: Dict[str, Dict[str, Any]] = {}
    all_low_active: List[Dict[str, Any]] = []
    all_lt600: List[Dict[str, Any]] = []
    all_dims_counter: Counter[str] = Counter()
    meta_mismatch_total = 0
    stored_eq_dt_idx_total = 0
    frame_id_eq_stored_total = 0
    colmap_reg_total = 0
    in_balm_total = 0

    for seq in SEQS:
        rows = sorted(by_seq[seq], key=lambda x: int(x["dt_idx"]))
        dims = Counter(f"{r['img_W']}x{r['img_H']}" for r in rows)
        for k, v in dims.items():
            all_dims_counter[k] += v

        extracted = [safe_int(r["n_extracted_edges"]) for r in rows]
        active_c3 = [safe_int(r["n_active_dt_c3"]) for r in rows]
        active_dt = [safe_int(r["n_active_dt_dt"]) for r in rows]
        in_bounds_c3 = [safe_int(r["n_proj_in_bounds_c3"]) for r in rows]
        raw_lidar = [safe_int(r["n_raw_lidar"]) for r in rows]
        raw_jumps = [safe_int(r["n_raw_jumps"]) for r in rows]
        ang_kept = [safe_int(r["n_ang_kept"]) for r in rows]
        box_kept = [safe_int(r["n_box_kept"]) for r in rows]
        balm_counts = Counter(safe_int(r["n_balm_windows"]) for r in rows)
        in_balm = sum(safe_int(r["in_any_balm_window"]) for r in rows)
        colmap_reg = sum(safe_int(r["colmap_registered"]) for r in rows)
        seg_ids = sorted({safe_int(r["seg_id"]) for r in rows})
        fids = [safe_int(r["frame_id"]) for r in rows]
        stored_fids = [safe_int(r["stored_meta_fid"]) for r in rows]
        dt_idxs = [safe_int(r["dt_idx"]) for r in rows]
        dt_pos = [
            safe_float(r["dt_since_prev_s"], nan_log, f"frame.{seq}.{r['dt_idx']}.dt_since_prev_s")
            for r in rows[1:]
        ]
        dist_pos = [
            safe_float(r["dist_from_prev_m"], nan_log, f"frame.{seq}.{r['dt_idx']}.dist_from_prev_m")
            for r in rows[1:]
        ]

        stored_eq_dt_idx = sum(1 for s, d in zip(stored_fids, dt_idxs) if s == d)
        fid_eq_stored = sum(1 for f, s in zip(fids, stored_fids) if f == s)
        mismatch = len(rows) - fid_eq_stored

        meta_mismatch_total += mismatch
        stored_eq_dt_idx_total += stored_eq_dt_idx
        frame_id_eq_stored_total += fid_eq_stored
        colmap_reg_total += colmap_reg
        in_balm_total += in_balm

        # Aggregate 4x4 grid counts across frames
        grid_active_sum = [0] * 16
        grid_img_sum = [0] * 16
        for r in rows:
            ga = parse_semicolon_ints(r["grid4x4_counts_active_c3"])
            gi = parse_semicolon_ints(r["grid4x4_counts_img_edge"])
            for i in range(min(16, len(ga))):
                grid_active_sum[i] += ga[i]
            for i in range(min(16, len(gi))):
                grid_img_sum[i] += gi[i]
        total_ga = sum(grid_active_sum)
        total_gi = sum(grid_img_sum)
        top_row_active = sum(grid_active_sum[0:4])
        row_shares_active = [sum(grid_active_sum[r * 4 : (r + 1) * 4]) / total_ga if total_ga else 0.0 for r in range(4)]
        row_shares_img = [sum(grid_img_sum[r * 4 : (r + 1) * 4]) / total_gi if total_gi else 0.0 for r in range(4)]

        # Track frames with n_extracted_edges < 600
        lt600_frames = []
        for r in rows:
            ne = safe_int(r["n_extracted_edges"])
            na = safe_int(r["n_active_dt_c3"])
            rec = {
                "seq": seq,
                "dt_idx": safe_int(r["dt_idx"]),
                "frame_id": safe_int(r["frame_id"]),
                "n_extracted_edges": ne,
                "n_box_kept": safe_int(r["n_box_kept"]),
                "n_proj_in_bounds_c3": safe_int(r["n_proj_in_bounds_c3"]),
                "n_active_dt_c3": na,
                "n_active_dt_dt": safe_int(r["n_active_dt_dt"]),
                "share_of_seq_active_c3": safe_float(r["share_of_seq_active_c3"], nan_log, f"frame.{seq}.{r['dt_idx']}.share"),
                "img_edge_density": safe_float(r["img_edge_density"], nan_log, f"frame.{seq}.{r['dt_idx']}.density"),
                "img_edge_h_frac": safe_float(r["img_edge_h_frac"], nan_log, f"frame.{seq}.{r['dt_idx']}.h_frac"),
                "img_edge_v_frac": safe_float(r["img_edge_v_frac"], nan_log, f"frame.{seq}.{r['dt_idx']}.v_frac"),
                "dt_blur_edge_zero_med": safe_float(r["dt_blur_edge_zero_med"], nan_log, f"frame.{seq}.{r['dt_idx']}.blur_med"),
            }
            all_low_active.append(rec)
            if ne < 600:
                lt600_frames.append(rec)
                all_lt600.append(rec)

        dt_pos_clean = [x for x in dt_pos if x is not None]
        dist_pos_clean = [x for x in dist_pos if x is not None]
        min_active_row = min(rows, key=lambda r: safe_int(r["n_active_dt_c3"]))
        max_active_row = max(rows, key=lambda r: safe_int(r["n_active_dt_c3"]))

        per_seq[seq] = {
            "n_rows": len(rows),
            "img_dims": dict(dims),
            "frame_id_min": min(fids),
            "frame_id_max": max(fids),
            "stored_meta_fid_equals_dt_idx_count": stored_eq_dt_idx,
            "frame_id_equals_stored_meta_fid_count": fid_eq_stored,
            "frame_id_meta_mismatch_count": mismatch,
            "colmap_registered_count": colmap_reg,
            "in_any_balm_window_count": in_balm,
            "n_balm_windows_dist": {str(k): balm_counts[k] for k in sorted(balm_counts)},
            "n_unique_seg_ids": len(seg_ids),
            "seg_id_min": seg_ids[0],
            "seg_id_max": seg_ids[-1],
            "dt_since_prev_s_pos_min": min(dt_pos_clean) if dt_pos_clean else None,
            "dt_since_prev_s_pos_med": statistics.median(dt_pos_clean) if dt_pos_clean else None,
            "dt_since_prev_s_pos_max": max(dt_pos_clean) if dt_pos_clean else None,
            "dist_from_prev_m_pos_min": min(dist_pos_clean) if dist_pos_clean else None,
            "dist_from_prev_m_pos_med": statistics.median(dist_pos_clean) if dist_pos_clean else None,
            "dist_from_prev_m_pos_max": max(dist_pos_clean) if dist_pos_clean else None,
            "sum_raw_lidar": sum(raw_lidar),
            "sum_raw_jumps": sum(raw_jumps),
            "sum_ang_kept": sum(ang_kept),
            "sum_box_kept": sum(box_kept),
            "sum_extracted_edges": sum(extracted),
            "sum_proj_in_bounds_c3": sum(in_bounds_c3),
            "sum_active_dt_c3": sum(active_c3),
            "sum_active_dt_dt": sum(active_dt),
            "n_frames_extracted_lt_600": len(lt600_frames),
            "extracted_lt_600_frames": [
                {"dt_idx": f["dt_idx"], "frame_id": f["frame_id"], "n_extracted_edges": f["n_extracted_edges"], "n_active_dt_c3": f["n_active_dt_c3"]}
                for f in lt600_frames
            ],
            "active_c3_per_frame_min": min(active_c3),
            "active_c3_per_frame_med": statistics.median(active_c3),
            "active_c3_per_frame_max": max(active_c3),
            "min_active_frame": {"dt_idx": safe_int(min_active_row["dt_idx"]), "frame_id": safe_int(min_active_row["frame_id"]), "n_active_dt_c3": safe_int(min_active_row["n_active_dt_c3"])},
            "max_active_frame": {"dt_idx": safe_int(max_active_row["dt_idx"]), "frame_id": safe_int(max_active_row["frame_id"]), "n_active_dt_c3": safe_int(max_active_row["n_active_dt_c3"])},
            "grid4x4_active_c3_sum": grid_active_sum,
            "grid4x4_img_edge_sum": grid_img_sum,
            "top_row_active_c3_count": top_row_active,
            "top_row_active_c3_share": top_row_active / total_ga if total_ga else 0.0,
            "row_shares_active_c3": row_shares_active,
            "row_shares_img_edge": row_shares_img,
        }

    all_low_active_sorted = sorted(all_low_active, key=lambda x: (x["n_active_dt_c3"], x["seq"], x["dt_idx"]))
    all_lt600_sorted = sorted(all_lt600, key=lambda x: (x["n_extracted_edges"], x["seq"], x["dt_idx"]))
    global_summary = {
        "total_rows": len(frame_rows),
        "img_dims_distribution": dict(all_dims_counter),
        "stored_meta_fid_equals_dt_idx_total": stored_eq_dt_idx_total,
        "frame_id_equals_stored_meta_fid_total": frame_id_eq_stored_total,
        "frame_id_meta_mismatch_total": meta_mismatch_total,
        "colmap_registered_total": colmap_reg_total,
        "in_any_balm_window_total": in_balm_total,
        "total_frames_extracted_lt_600": len(all_lt600_sorted),
        "frames_extracted_lt_600": all_lt600_sorted,
        "lowest_10_active_c3_frames": all_low_active_sorted[:10],
        "highest_5_active_c3_frames": all_low_active_sorted[-5:][::-1],
    }
    return per_seq, all_lt600_sorted, global_summary


def analyze_table2(
    edge_rows: List[Dict[str, str]],
    frame_per_seq: Dict[str, Dict[str, Any]],
    nan_log: List[str],
) -> Dict[str, Any]:
    float_cols = [
        "cache_parity_pts_max_diff",
        "cache_parity_dt_max_diff",
        "median_dt_s",
        "median_ds_m",
        "frac_colmap_registered",
        "frac_in_balm_window",
        "ang_kept_ratio",
        "visibility_reject_ratio_c3",
        "mean_img_edge_density",
        "dt_blur_edge_zero_mean",
        "dt_blur_edge_zero_med",
        "dt_blur_edge_zero_p95",
        "depth_p10_m",
        "depth_p50_m",
        "depth_p90_m",
        "edges_per_frame_med",
        "max_frame_share_active_c3",
        "frame_active_gini",
        "max_grid4x4_share_active_c3",
        "grid4x4_entropy_norm",
        "max_grid4x4_share_img_edge",
        "grid4x4_entropy_norm_img_edge",
        "img_edge_h_frac",
        "img_edge_v_frac",
        "img_edge_d_frac",
        "edge_preproc_s",
        "dt_construct_s",
        "elapsed_s",
    ]
    int_cols = [
        "n_total_frames",
        "n_dt_frames",
        "cache_parity_count_match",
        "cache_parity_wh_ok",
        "cache_parity_fids_ok",
        "frame_id_meta_mismatch_count",
        "total_raw_lidar_pts",
        "total_raw_jumps",
        "total_ang_kept",
        "total_box_kept",
        "total_extracted_edges",
        "total_proj_in_bounds_c3",
        "total_active_dt_c3",
        "total_active_dt_dt",
        "total_img_edge_px",
        "edges_per_frame_min",
        "edges_per_frame_max",
        "raw_times_n_frames",
        "times_monotonic_ok",
    ]
    derived_float_cols = [
        "active_c3_of_in_bounds_ratio",
        "active_c3_of_extracted_ratio",
        "active_dt_of_extracted_ratio",
        "box_kept_of_ang_kept_ratio",
        "extracted_of_box_kept_ratio",
        "raw_times_minus_total_frames",
        "active_dt_minus_c3",
        "top_row_active_c3_share",
        "n_frames_extracted_lt_600",
    ]

    per_seq: Dict[str, Dict[str, Any]] = {}
    for r in sorted(edge_rows, key=lambda x: x["seq"]):
        seq = r["seq"]
        rec: Dict[str, Any] = {"seq": seq}
        for c in int_cols:
            rec[c] = safe_int(r[c])
        for c in float_cols:
            rec[c] = safe_float(r[c], nan_log, f"edge.{seq}.{c}")
        rec["raw_times_minus_total_frames"] = float(rec["raw_times_n_frames"] - rec["n_total_frames"])
        rec["active_c3_of_in_bounds_ratio"] = rec["total_active_dt_c3"] / rec["total_proj_in_bounds_c3"]
        rec["active_c3_of_extracted_ratio"] = rec["total_active_dt_c3"] / rec["total_extracted_edges"]
        rec["active_dt_of_extracted_ratio"] = rec["total_active_dt_dt"] / rec["total_extracted_edges"]
        rec["box_kept_of_ang_kept_ratio"] = rec["total_box_kept"] / rec["total_ang_kept"]
        rec["extracted_of_box_kept_ratio"] = rec["total_extracted_edges"] / rec["total_box_kept"]
        rec["active_dt_minus_c3"] = float(rec["total_active_dt_dt"] - rec["total_active_dt_c3"])
        rec["cache_parity_all_ok"] = bool(
            rec["cache_parity_pts_max_diff"] == 0.0
            and rec["cache_parity_dt_max_diff"] == 0.0
            and rec["cache_parity_count_match"] == 1
            and rec["cache_parity_wh_ok"] == 1
            and rec["cache_parity_fids_ok"] == 1
        )
        fi = frame_per_seq[seq]
        rec["img_dims"] = fi["img_dims"]
        rec["n_frames_extracted_lt_600"] = float(fi["n_frames_extracted_lt_600"])
        rec["extracted_lt_600_frames"] = fi["extracted_lt_600_frames"]
        rec["top_row_active_c3_count"] = fi["top_row_active_c3_count"]
        rec["top_row_active_c3_share"] = fi["top_row_active_c3_share"]
        rec["row_shares_active_c3"] = fi["row_shares_active_c3"]
        rec["row_shares_img_edge"] = fi["row_shares_img_edge"]
        rec["n_balm_windows_dist"] = fi["n_balm_windows_dist"]
        rec["n_unique_seg_ids"] = fi["n_unique_seg_ids"]
        rec["active_c3_per_frame_min"] = fi["active_c3_per_frame_min"]
        rec["active_c3_per_frame_med"] = fi["active_c3_per_frame_med"]
        rec["active_c3_per_frame_max"] = fi["active_c3_per_frame_max"]
        per_seq[seq] = rec

    all_cols = int_cols + float_cols + derived_float_cols
    all11_summary: Dict[str, Dict[str, Any]] = {}
    for c in all_cols:
        vals = [float(per_seq[s][c]) if per_seq[s][c] is not None else None for s in SEQS]
        all11_summary[c] = summarize_values(vals, SEQS)

    # Also compute pooled All-11 ratios from sums
    s_raw_jumps = all11_summary["total_raw_jumps"]["sum"]
    s_ang_kept = all11_summary["total_ang_kept"]["sum"]
    s_box_kept = all11_summary["total_box_kept"]["sum"]
    s_extracted = all11_summary["total_extracted_edges"]["sum"]
    s_in_bounds = all11_summary["total_proj_in_bounds_c3"]["sum"]
    s_active_c3 = all11_summary["total_active_dt_c3"]["sum"]
    s_active_dt = all11_summary["total_active_dt_dt"]["sum"]
    pooled_ratios = {
        "ang_kept_ratio_pooled": s_ang_kept / s_raw_jumps,
        "box_kept_of_ang_kept_pooled": s_box_kept / s_ang_kept,
        "extracted_of_box_kept_pooled": s_extracted / s_box_kept,
        "visibility_reject_ratio_c3_pooled": 1.0 - (s_in_bounds / s_extracted),
        "active_c3_of_in_bounds_pooled": s_active_c3 / s_in_bounds,
        "active_c3_of_extracted_pooled": s_active_c3 / s_extracted,
        "active_dt_of_extracted_pooled": s_active_dt / s_extracted,
    }

    return {
        "per_seq": per_seq,
        "all11_summary": all11_summary,
        "all11_pooled_ratios": pooled_ratios,
    }


def analyze_table4(corr_rows: List[Dict[str, str]], nan_log: List[str]) -> Dict[str, Any]:
    int_cols = ["n_total_edges", "n_in_bounds", "n_active", "n_unique_nearest_edge_px", "max_pts_per_edge_px"]
    float_cols = [
        "gate_survival_ratio",
        "oob_ratio",
        "dt_blur_mean",
        "dt_blur_med",
        "dt_blur_rmse",
        "dt_blur_p90",
        "dt_blur_p95",
        "dt_raw_euclid_mean",
        "dt_raw_euclid_med",
        "dt_raw_euclid_p90",
        "blur_minus_raw_med",
        "within_1px",
        "within_2px",
        "within_3px",
        "within_5px",
        "within_10px",
        "many_to_one_ratio",
        "nearest_edge_change_vs_c3",
        "nearest_edge_change_vs_dt",
        "nearest_edge_change_vs_gt",
        "orient_estimable_frac",
        "orient_diff_med_deg",
        "orient_diff_p90_deg",
        "orient_lt15_frac",
        "orient_lt30_frac",
        "orient_gt60_frac",
        "depth_p10_m",
        "depth_p50_m",
        "depth_p90_m",
    ]
    weighted_cols = [
        "dt_blur_mean",
        "dt_raw_euclid_mean",
        "within_1px",
        "within_2px",
        "within_3px",
        "within_5px",
        "within_10px",
        "oob_ratio",
        "nearest_edge_change_vs_c3",
        "nearest_edge_change_vs_dt",
        "nearest_edge_change_vs_gt",
        "orient_estimable_frac",
    ]

    by_mode_pose: Dict[str, Dict[str, Any]] = {}
    for mode in SUPPORT_MODES:
        by_mode_pose[mode] = {}
        for pose in POSE_NAMES:
            by_mode_pose[mode][pose] = {"per_seq": {}, "all11_summary": {}, "all11_active_weighted": {}}

    for r in corr_rows:
        seq = r["seq"]
        pose = r["pose_name"]
        mode = r["support_mode"]
        rec: Dict[str, Any] = {"seq": seq, "pose_name": pose, "support_mode": mode}
        for c in int_cols:
            rec[c] = safe_int(r[c])
        for c in float_cols:
            rec[c] = safe_float(r[c], nan_log, f"corr.{seq}.{mode}.{pose}.{c}")
        by_mode_pose[mode][pose]["per_seq"][seq] = rec

    all_cols = int_cols + float_cols
    for mode in SUPPORT_MODES:
        for pose in POSE_NAMES:
            pseq = by_mode_pose[mode][pose]["per_seq"]
            weights = [float(pseq[s]["n_active"]) for s in SEQS]
            for c in all_cols:
                vals = [float(pseq[s][c]) if pseq[s][c] is not None else None for s in SEQS]
                by_mode_pose[mode][pose]["all11_summary"][c] = summarize_values(vals, SEQS)
            for c in weighted_cols:
                vals = [float(pseq[s][c]) if pseq[s][c] is not None else None for s in SEQS]
                by_mode_pose[mode][pose]["all11_active_weighted"][c] = weighted_mean(vals, weights)
            # Pooled gate_survival_ratio = sum(n_active)/sum(n_in_bounds)
            s_act = by_mode_pose[mode][pose]["all11_summary"]["n_active"]["sum"]
            s_inb = by_mode_pose[mode][pose]["all11_summary"]["n_in_bounds"]["sum"]
            s_uniq = by_mode_pose[mode][pose]["all11_summary"]["n_unique_nearest_edge_px"]["sum"]
            by_mode_pose[mode][pose]["all11_active_weighted"]["gate_survival_ratio_pooled"] = s_act / s_inb
            by_mode_pose[mode][pose]["all11_active_weighted"]["many_to_one_ratio_pooled"] = s_act / s_uniq
            # Orient-estimable weighted means for lt15/lt30/gt60
            ow = [float(pseq[s]["n_active"]) * (pseq[s]["orient_estimable_frac"] or 0.0) for s in SEQS]
            for c in ["orient_lt15_frac", "orient_lt30_frac", "orient_gt60_frac"]:
                vals = [float(pseq[s][c]) if pseq[s][c] is not None else None for s in SEQS]
                by_mode_pose[mode][pose]["all11_active_weighted"][c] = weighted_mean(vals, ow)

    # Pairwise deltas
    delta_metrics = [
        "dt_blur_mean",
        "dt_blur_med",
        "dt_blur_rmse",
        "dt_blur_p90",
        "dt_blur_p95",
        "dt_raw_euclid_mean",
        "dt_raw_euclid_med",
        "within_1px",
        "within_2px",
        "within_3px",
        "within_5px",
        "within_10px",
        "gate_survival_ratio",
        "orient_diff_med_deg",
        "orient_lt15_frac",
        "orient_lt30_frac",
        "orient_gt60_frac",
        "many_to_one_ratio",
        "n_active",
    ]
    deltas: Dict[str, Any] = {}
    for mode in SUPPORT_MODES:
        deltas[mode] = {}
        for label, a, b in [("X_DT_minus_X_C3", "X_DT", "X_C3"), ("X_GT_minus_X_C3", "X_GT", "X_C3"), ("X_DT_minus_X_GT", "X_DT", "X_GT")]:
            p_seq_d: Dict[str, Dict[str, Optional[float]]] = {}
            for s in SEQS:
                ra = by_mode_pose[mode][a]["per_seq"][s]
                rb = by_mode_pose[mode][b]["per_seq"][s]
                p_seq_d[s] = {
                    m: (float(ra[m]) - float(rb[m])) if (ra[m] is not None and rb[m] is not None) else None
                    for m in delta_metrics
                }
            agg_d = {
                m: summarize_values([p_seq_d[s][m] for s in SEQS], SEQS)
                for m in delta_metrics
            }
            deltas[mode][label] = {"per_seq": p_seq_d, "all11_summary": agg_d}

    # Nearest-edge change rates summary (clean matrix)
    edge_change: Dict[str, Any] = {}
    for mode in SUPPORT_MODES:
        edge_change[mode] = {
            "C3_to_DT": summarize_values(
                [by_mode_pose[mode]["X_DT"]["per_seq"][s]["nearest_edge_change_vs_c3"] for s in SEQS], SEQS
            ),
            "DT_to_GT": summarize_values(
                [by_mode_pose[mode]["X_GT"]["per_seq"][s]["nearest_edge_change_vs_dt"] for s in SEQS], SEQS
            ),
            "C3_to_GT": summarize_values(
                [by_mode_pose[mode]["X_GT"]["per_seq"][s]["nearest_edge_change_vs_c3"] for s in SEQS], SEQS
            ),
            "per_seq": {
                s: {
                    "C3_to_DT": by_mode_pose[mode]["X_DT"]["per_seq"][s]["nearest_edge_change_vs_c3"],
                    "DT_to_GT": by_mode_pose[mode]["X_GT"]["per_seq"][s]["nearest_edge_change_vs_dt"],
                    "C3_to_GT": by_mode_pose[mode]["X_GT"]["per_seq"][s]["nearest_edge_change_vs_c3"],
                }
                for s in SEQS
            },
        }

    # Verify fixed_c3 X_C3 == dynamic X_C3
    max_c3_diff = 0.0
    for s in SEQS:
        rf = by_mode_pose["fixed_c3"]["X_C3"]["per_seq"][s]
        rd = by_mode_pose["dynamic"]["X_C3"]["per_seq"][s]
        for c in float_cols:
            if rf[c] is not None and rd[c] is not None:
                max_c3_diff = max(max_c3_diff, abs(rf[c] - rd[c]))
        for c in int_cols:
            max_c3_diff = max(max_c3_diff, abs(rf[c] - rd[c]))

    return {
        "by_mode_pose": by_mode_pose,
        "deltas": deltas,
        "nearest_edge_change_rates": edge_change,
        "consistency_fixed_vs_dynamic_XC3_max_abs_diff": max_c3_diff,
    }


def compute_bin_agg(
    bd_data: Dict[str, Any],
    pose_key: str,
    group_key: str,
    bin_order: List[str],
) -> Dict[str, Any]:
    seqs_dict = bd_data["sequences"]
    seq_totals: Dict[str, Dict[str, float]] = {}
    for s in SEQS:
        bd = seqs_dict[s][pose_key]
        ht = bd["H_tt_diag_total"]
        hr = bd["H_RR_diag_total"]
        htt_trace = ht["hxx"] + ht["hyy"] + ht["hzz"]
        hrr_trace = hr["hrr_x"] + hr["hrr_y"] + hr["hrr_z"]
        seq_totals[s] = {
            "n_active": float(bd["n_active"]),
            "hxx": float(ht["hxx"]),
            "hyy": float(ht["hyy"]),
            "hzz": float(ht["hzz"]),
            "H_tt_trace": float(htt_trace),
            "hrr_x": float(hr["hrr_x"]),
            "hrr_y": float(hr["hrr_y"]),
            "hrr_z": float(hr["hrr_z"]),
            "H_RR_trace": float(hrr_trace),
        }

    grand_n_active = sum(seq_totals[s]["n_active"] for s in SEQS)
    grand_htt_trace = sum(seq_totals[s]["H_tt_trace"] for s in SEQS)
    grand_hrr_trace = sum(seq_totals[s]["H_RR_trace"] for s in SEQS)
    grand_hxx = sum(seq_totals[s]["hxx"] for s in SEQS)
    grand_hyy = sum(seq_totals[s]["hyy"] for s in SEQS)
    grand_hzz = sum(seq_totals[s]["hzz"] for s in SEQS)
    grand_hrr_x = sum(seq_totals[s]["hrr_x"] for s in SEQS)
    grand_hrr_y = sum(seq_totals[s]["hrr_y"] for s in SEQS)
    grand_hrr_z = sum(seq_totals[s]["hrr_z"] for s in SEQS)

    all11_agg: Dict[str, Any] = {}
    key_seqs_out: Dict[str, Dict[str, Any]] = {s: {} for s in KEY_SEQS}

    for b in bin_order:
        counts = []
        count_shares = []
        dt_meds = []
        gt_dt_meds = []
        grad_t_norm = []
        grad_r_norm = []
        htt_trace_shares = []
        hrr_trace_shares = []
        hxx_shares = []
        hyy_shares = []
        hzz_shares = []
        hrr_x_shares = []
        hrr_y_shares = []
        hrr_z_shares = []
        gn_t_cm = []
        gn_r_deg = []
        grad_comp_lists: Dict[str, List[float]] = {k: [] for k in ["gx", "gy", "gz", "grx", "gry", "grz"]}

        bin_htt_sum = 0.0
        bin_hrr_sum = 0.0
        bin_hxx_sum = 0.0
        bin_hyy_sum = 0.0
        bin_hzz_sum = 0.0
        bin_hrr_x_sum = 0.0
        bin_hrr_y_sum = 0.0
        bin_hrr_z_sum = 0.0

        active_weights_for_med = []

        for s in SEQS:
            entry = seqs_dict[s][pose_key][group_key][b]
            tot = seq_totals[s]
            cnt = float(entry["count"])
            counts.append(cnt)
            cshare = cnt / tot["n_active"] if tot["n_active"] > 0 else 0.0
            count_shares.append(cshare)
            active_weights_for_med.append(cnt)

            dm = entry.get("dt_med_px")
            gm = entry.get("gt_dt_med_px")
            dt_meds.append(float(dm) if dm is not None else None)
            gt_dt_meds.append(float(gm) if gm is not None else None)

            ht = entry["H_tt_diag"]
            hr = entry["H_RR_diag"]
            b_htt = float(ht["hxx"]) + float(ht["hyy"]) + float(ht["hzz"])
            b_hrr = float(hr["hrr_x"]) + float(hr["hrr_y"]) + float(hr["hrr_z"])

            bin_htt_sum += b_htt
            bin_hrr_sum += b_hrr
            bin_hxx_sum += float(ht["hxx"])
            bin_hyy_sum += float(ht["hyy"])
            bin_hzz_sum += float(ht["hzz"])
            bin_hrr_x_sum += float(hr["hrr_x"])
            bin_hrr_y_sum += float(hr["hrr_y"])
            bin_hrr_z_sum += float(hr["hrr_z"])

            htt_sh = b_htt / tot["H_tt_trace"] if tot["H_tt_trace"] > 0 else 0.0
            hrr_sh = b_hrr / tot["H_RR_trace"] if tot["H_RR_trace"] > 0 else 0.0
            hxx_sh = float(ht["hxx"]) / tot["hxx"] if tot["hxx"] > 0 else 0.0
            hyy_sh = float(ht["hyy"]) / tot["hyy"] if tot["hyy"] > 0 else 0.0
            hzz_sh = float(ht["hzz"]) / tot["hzz"] if tot["hzz"] > 0 else 0.0
            hrr_x_sh = float(hr["hrr_x"]) / tot["hrr_x"] if tot["hrr_x"] > 0 else 0.0
            hrr_y_sh = float(hr["hrr_y"]) / tot["hrr_y"] if tot["hrr_y"] > 0 else 0.0
            hrr_z_sh = float(hr["hrr_z"]) / tot["hrr_z"] if tot["hrr_z"] > 0 else 0.0

            htt_trace_shares.append(htt_sh)
            hrr_trace_shares.append(hrr_sh)
            hxx_shares.append(hxx_sh)
            hyy_shares.append(hyy_sh)
            hzz_shares.append(hzz_sh)
            hrr_x_shares.append(hrr_x_sh)
            hrr_y_shares.append(hrr_y_sh)
            hrr_z_shares.append(hrr_z_sh)

            gt_norm = float(entry["grad_t_norm_share"])
            gr_norm = float(entry["grad_r_norm_share"])
            grad_t_norm.append(gt_norm)
            grad_r_norm.append(gr_norm)

            gn_t = float(entry["gn_update_t_cm"])
            gn_r = float(entry["gn_update_r_deg"])
            gn_t_cm.append(gn_t)
            gn_r_deg.append(gn_r)

            gs = entry["grad_share"]
            for k in grad_comp_lists:
                grad_comp_lists[k].append(float(gs[k]))

            if s in key_seqs_out:
                key_seqs_out[s][b] = {
                    "count": int(cnt),
                    "count_share": cshare,
                    "dt_med_px": float(dm) if dm is not None else None,
                    "gt_dt_med_px": float(gm) if gm is not None else None,
                    "grad_t_norm_share": gt_norm,
                    "grad_r_norm_share": gr_norm,
                    "grad_share": {k: float(gs[k]) for k in grad_comp_lists},
                    "H_tt_trace_share": htt_sh,
                    "H_RR_trace_share": hrr_sh,
                    "hxx_share": hxx_sh,
                    "hyy_share": hyy_sh,
                    "hzz_share": hzz_sh,
                    "hrr_x_share": hrr_x_sh,
                    "hrr_y_share": hrr_y_sh,
                    "hrr_z_share": hrr_z_sh,
                    "gn_update_t_cm": gn_t,
                    "gn_update_r_deg": gn_r,
                }

        all11_agg[b] = {
            "count_sum": int(sum(counts)),
            "count_pooled_share": sum(counts) / grand_n_active if grand_n_active > 0 else 0.0,
            "count_share_per_seq": summarize_values(count_shares, SEQS),
            "dt_med_px": summarize_values(dt_meds, SEQS),
            "dt_med_px_count_weighted_mean": weighted_mean(dt_meds, active_weights_for_med),
            "gt_dt_med_px": summarize_values(gt_dt_meds, SEQS),
            "gt_dt_med_px_count_weighted_mean": weighted_mean(gt_dt_meds, active_weights_for_med),
            "grad_t_norm_share": summarize_values(grad_t_norm, SEQS),
            "grad_r_norm_share": summarize_values(grad_r_norm, SEQS),
            "H_tt_trace_pooled_share": bin_htt_sum / grand_htt_trace if grand_htt_trace > 0 else 0.0,
            "H_RR_trace_pooled_share": bin_hrr_sum / grand_hrr_trace if grand_hrr_trace > 0 else 0.0,
            "H_tt_trace_share_per_seq": summarize_values(htt_trace_shares, SEQS),
            "H_RR_trace_share_per_seq": summarize_values(hrr_trace_shares, SEQS),
            "hxx_pooled_share": bin_hxx_sum / grand_hxx if grand_hxx > 0 else 0.0,
            "hyy_pooled_share": bin_hyy_sum / grand_hyy if grand_hyy > 0 else 0.0,
            "hzz_pooled_share": bin_hzz_sum / grand_hzz if grand_hzz > 0 else 0.0,
            "hrr_x_pooled_share": bin_hrr_x_sum / grand_hrr_x if grand_hrr_x > 0 else 0.0,
            "hrr_y_pooled_share": bin_hrr_y_sum / grand_hrr_y if grand_hrr_y > 0 else 0.0,
            "hrr_z_pooled_share": bin_hrr_z_sum / grand_hrr_z if grand_hrr_z > 0 else 0.0,
            "grad_share_mean": {k: statistics.fmean(v) for k, v in grad_comp_lists.items()},
            "grad_share_abs_mean": {k: statistics.fmean(abs(x) for x in v) for k, v in grad_comp_lists.items()},
            "gn_update_t_cm": summarize_values(gn_t_cm, SEQS),
            "gn_update_r_deg": summarize_values(gn_r_deg, SEQS),
        }

    return {"all11_agg": all11_agg, "key_seqs": key_seqs_out}


def analyze_breakdowns(bd_data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pose_key in ["breakdown_dynamic_X_C3", "breakdown_dynamic_X_DT"]:
        out[pose_key] = {
            "orientation_bins": compute_bin_agg(bd_data, pose_key, "orientation_bins", ORIENT_BINS),
            "depth_bins": compute_bin_agg(bd_data, pose_key, "depth_bins", DEPTH_BINS),
            "image_horiz_4": compute_bin_agg(bd_data, pose_key, "image_horiz_4", HORIZ_BINS),
            "image_vert_4": compute_bin_agg(bd_data, pose_key, "image_vert_4", VERT_BINS),
            "radial_pp_4": compute_bin_agg(bd_data, pose_key, "radial_pp_4", RADIAL_BINS),
            "edge_type_bins": compute_bin_agg(bd_data, pose_key, "edge_type_bins", EDGE_TYPE_BINS),
            "image_grid_4x4": compute_bin_agg(bd_data, pose_key, "image_grid_4x4", GRID_BINS),
        }
        # Convenience grid summary: row & col pooled shares and max cell
        gagg = out[pose_key]["image_grid_4x4"]["all11_agg"]
        row_shares = {}
        col_shares = {}
        for r in range(4):
            row_shares[f"r{r}"] = sum(gagg[f"r{r}_c{c}"]["count_pooled_share"] for c in range(4))
        for c in range(4):
            col_shares[f"c{c}"] = sum(gagg[f"r{r}_c{c}"]["count_pooled_share"] for r in range(4))
        max_cell = max(GRID_BINS, key=lambda k: gagg[k]["count_pooled_share"])
        out[pose_key]["image_grid_4x4"]["row_pooled_shares"] = row_shares
        out[pose_key]["image_grid_4x4"]["col_pooled_shares"] = col_shares
        out[pose_key]["image_grid_4x4"]["max_cell_pooled"] = {
            "cell": max_cell,
            "count_sum": gagg[max_cell]["count_sum"],
            "count_pooled_share": gagg[max_cell]["count_pooled_share"],
        }

    # Outer-iter turnover
    transitions = ["X_C3->after_it0", "after_it0->after_it1", "X_C3->after_it1"]
    t_metrics = [
        "n_before",
        "n_after",
        "n_kept",
        "n_added",
        "n_dropped",
        "jaccard",
        "survival_frac",
        "nearest_edge_changed_count",
        "nearest_edge_changed_frac",
        "uv_shift_med_px",
        "uv_shift_p90_px",
        "edge_shift_med_px",
        "edge_shift_p90_px",
    ]
    turnover: Dict[str, Any] = {}
    for tr in transitions:
        per_seq_tr = {s: bd_data["sequences"][s]["outer_iter_turnover"][tr] for s in SEQS}
        agg_tr = {
            m: summarize_values([float(per_seq_tr[s][m]) for s in SEQS], SEQS)
            for m in t_metrics
        }
        turnover[tr] = {"per_seq": per_seq_tr, "all11_summary": agg_tr}

    # Exact pipeline checks (including chamfer vs exact Euclidean!)
    ep_per_seq: Dict[str, Any] = {}
    chamfer_diffs = []
    rebuilt_diffs = []
    replay_t_cm = []
    replay_r_deg = []
    all_raw_zero = True
    all_labels_ok = True
    for s in SEQS:
        ck = bd_data["sequences"][s]["exact_pipeline_checks"]
        ep_per_seq[s] = ck
        chamfer_diffs.append(float(ck["chamfer_vs_euclid_max_abs_px"]))
        rebuilt_diffs.append(float(ck["rebuilt_vs_cached_dt_max_abs_px"]))
        replay_t_cm.append(float(ck["replay_vs_recorded_X_dt"]["dt_norm_cm"]))
        replay_r_deg.append(float(ck["replay_vs_recorded_X_dt"]["dR_deg"]))
        all_raw_zero = all_raw_zero and bool(ck["edge_dt_raw_all_zero"])
        all_labels_ok = all_labels_ok and bool(ck["all_labels_mapped"])
    exact_checks = {
        "per_seq": ep_per_seq,
        "all_edge_dt_raw_all_zero": all_raw_zero,
        "all_labels_mapped": all_labels_ok,
        "chamfer_vs_euclid_max_abs_px": summarize_values(chamfer_diffs, SEQS),
        "rebuilt_vs_cached_dt_max_abs_px": summarize_values(rebuilt_diffs, SEQS),
        "replay_vs_recorded_X_dt_norm_cm": summarize_values(replay_t_cm, SEQS),
        "replay_vs_recorded_X_dt_dR_deg": summarize_values(replay_r_deg, SEQS),
    }

    # Silhouette tangent stats
    sil_per_seq = {s: bd_data["sequences"][s]["silhouette_tangent_stats"] for s in SEQS}
    sil_summary = {
        "per_seq": sil_per_seq,
        "all11_summary": {
            "n_total_pts": summarize_values([float(sil_per_seq[s]["n_total_pts"]) for s in SEQS], SEQS),
            "n_estimable_pts": summarize_values([float(sil_per_seq[s]["n_estimable_pts"]) for s in SEQS], SEQS),
            "estimable_frac": summarize_values([float(sil_per_seq[s]["estimable_frac"]) for s in SEQS], SEQS),
        },
        "pooled_estimable_frac": (
            sum(sil_per_seq[s]["n_estimable_pts"] for s in SEQS)
            / sum(sil_per_seq[s]["n_total_pts"] for s in SEQS)
        ),
        "params": {
            k: sil_per_seq["00"][k]
            for k in ["radius_m", "max_k", "min_k", "min_linearity", "min_elev_span_deg"]
        },
    }

    # Overall seq-level totals for sanity (gn_update_total, dt_cost)
    gn_totals: Dict[str, Any] = {}
    for pose_key in ["breakdown_dynamic_X_C3", "breakdown_dynamic_X_DT"]:
        gn_totals[pose_key] = {
            s: {
                "n_active": bd_data["sequences"][s][pose_key]["n_active"],
                "dt_cost": bd_data["sequences"][s][pose_key]["dt_cost"],
                "gn_update_total_t_cm": bd_data["sequences"][s][pose_key]["gn_update_total_t_cm"],
                "gn_update_total_r_deg": bd_data["sequences"][s][pose_key]["gn_update_total_r_deg"],
                "H_tt_diag_total": bd_data["sequences"][s][pose_key]["H_tt_diag_total"],
                "H_RR_diag_total": bd_data["sequences"][s][pose_key]["H_RR_diag_total"],
            }
            for s in SEQS
        }

    return {
        "breakdowns": out,
        "gn_and_hessian_totals": gn_totals,
        "outer_iter_turnover": turnover,
        "exact_pipeline_checks": exact_checks,
        "silhouette_tangent_stats": sil_summary,
    }


def build_anomalies(
    table2: Dict[str, Any],
    table4: Dict[str, Any],
    bd_res: Dict[str, Any],
    frame_global: Dict[str, Any],
    frame_per_seq: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    t2 = table2["per_seq"]
    mp_fix = table4["by_mode_pose"]["fixed_c3"]
    mp_dyn = table4["by_mode_pose"]["dynamic"]
    chamfer = bd_res["exact_pipeline_checks"]["chamfer_vs_euclid_max_abs_px"]
    turnover = bd_res["outer_iter_turnover"]

    times_mismatch = {
        s: {
            "raw_times_n_frames": t2[s]["raw_times_n_frames"],
            "n_total_frames": t2[s]["n_total_frames"],
            "diff": int(t2[s]["raw_times_minus_total_frames"]),
            "times_monotonic_ok": bool(t2[s]["times_monotonic_ok"]),
        }
        for s in SEQS
    }

    # Check where X_DT beats X_GT on DT residual
    xdt_beats_xgt_fixed = [
        {
            "seq": s,
            "dt_blur_mean_X_DT": mp_fix["X_DT"]["per_seq"][s]["dt_blur_mean"],
            "dt_blur_mean_X_GT": mp_fix["X_GT"]["per_seq"][s]["dt_blur_mean"],
            "diff_DT_minus_GT": mp_fix["X_DT"]["per_seq"][s]["dt_blur_mean"] - mp_fix["X_GT"]["per_seq"][s]["dt_blur_mean"],
            "dt_blur_med_X_DT": mp_fix["X_DT"]["per_seq"][s]["dt_blur_med"],
            "dt_blur_med_X_GT": mp_fix["X_GT"]["per_seq"][s]["dt_blur_med"],
        }
        for s in SEQS
        if mp_fix["X_DT"]["per_seq"][s]["dt_blur_mean"] < mp_fix["X_GT"]["per_seq"][s]["dt_blur_mean"]
    ]
    xdt_beats_xgt_dyn = [
        {
            "seq": s,
            "dt_blur_mean_X_DT": mp_dyn["X_DT"]["per_seq"][s]["dt_blur_mean"],
            "dt_blur_mean_X_GT": mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"],
            "diff_DT_minus_GT": mp_dyn["X_DT"]["per_seq"][s]["dt_blur_mean"] - mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"],
            "dt_blur_med_X_DT": mp_dyn["X_DT"]["per_seq"][s]["dt_blur_med"],
            "dt_blur_med_X_GT": mp_dyn["X_GT"]["per_seq"][s]["dt_blur_med"],
        }
        for s in SEQS
        if mp_dyn["X_DT"]["per_seq"][s]["dt_blur_mean"] < mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"]
    ]

    # Check where X_C3 beats X_GT on DT residual (if any)
    xc3_beats_xgt_dyn = [
        {
            "seq": s,
            "dt_blur_mean_X_C3": mp_dyn["X_C3"]["per_seq"][s]["dt_blur_mean"],
            "dt_blur_mean_X_GT": mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"],
            "diff_C3_minus_GT": mp_dyn["X_C3"]["per_seq"][s]["dt_blur_mean"] - mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"],
        }
        for s in SEQS
        if mp_dyn["X_C3"]["per_seq"][s]["dt_blur_mean"] < mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"]
    ]

    # Blur zero-level floor ratio vs median DT residual at X_C3, X_DT, X_GT
    blur_floor_ratio = {
        s: {
            "dt_blur_edge_zero_med": t2[s]["dt_blur_edge_zero_med"],
            "dt_blur_edge_zero_mean": t2[s]["dt_blur_edge_zero_mean"],
            "floor_to_XC3_med_ratio": t2[s]["dt_blur_edge_zero_med"] / mp_dyn["X_C3"]["per_seq"][s]["dt_blur_med"],
            "floor_to_XDT_med_ratio": t2[s]["dt_blur_edge_zero_med"] / mp_dyn["X_DT"]["per_seq"][s]["dt_blur_med"],
            "floor_to_XGT_med_ratio": t2[s]["dt_blur_edge_zero_med"] / mp_dyn["X_GT"]["per_seq"][s]["dt_blur_med"],
        }
        for s in SEQS
    }

    # Check OOB > 0 entries
    oob_nonzero = [
        {"seq": s, "mode": mode, "pose": pose, "oob_ratio": table4["by_mode_pose"][mode][pose]["per_seq"][s]["oob_ratio"]}
        for mode in SUPPORT_MODES
        for pose in POSE_NAMES
        for s in SEQS
        if (table4["by_mode_pose"][mode][pose]["per_seq"][s]["oob_ratio"] or 0.0) > 0.0
    ]

    key_seq_profiles = {}
    for s in KEY_SEQS:
        key_seq_profiles[s] = {
            "n_total_frames": t2[s]["n_total_frames"],
            "raw_times_minus_total_frames": int(t2[s]["raw_times_minus_total_frames"]),
            "img_dims": t2[s]["img_dims"],
            "mean_img_edge_density": t2[s]["mean_img_edge_density"],
            "img_edge_h_v_d_frac": [t2[s]["img_edge_h_frac"], t2[s]["img_edge_v_frac"], t2[s]["img_edge_d_frac"]],
            "total_extracted_edges": t2[s]["total_extracted_edges"],
            "total_active_dt_c3": t2[s]["total_active_dt_c3"],
            "total_active_dt_dt": t2[s]["total_active_dt_dt"],
            "n_frames_extracted_lt_600": int(t2[s]["n_frames_extracted_lt_600"]),
            "edges_per_frame_min_med_max": [t2[s]["edges_per_frame_min"], t2[s]["edges_per_frame_med"], t2[s]["edges_per_frame_max"]],
            "visibility_reject_ratio_c3": t2[s]["visibility_reject_ratio_c3"],
            "gate_survival_c3": mp_dyn["X_C3"]["per_seq"][s]["gate_survival_ratio"],
            "frame_active_gini": t2[s]["frame_active_gini"],
            "max_frame_share_active_c3": t2[s]["max_frame_share_active_c3"],
            "max_grid4x4_share_active_c3": t2[s]["max_grid4x4_share_active_c3"],
            "grid4x4_entropy_norm": t2[s]["grid4x4_entropy_norm"],
            "depth_p10_p50_p90_m": [t2[s]["depth_p10_m"], t2[s]["depth_p50_m"], t2[s]["depth_p90_m"]],
            "orient_estimable_frac_c3": mp_dyn["X_C3"]["per_seq"][s]["orient_estimable_frac"],
            "orient_diff_med_deg_c3_dt_gt": [
                mp_dyn["X_C3"]["per_seq"][s]["orient_diff_med_deg"],
                mp_dyn["X_DT"]["per_seq"][s]["orient_diff_med_deg"],
                mp_dyn["X_GT"]["per_seq"][s]["orient_diff_med_deg"],
            ],
            "dt_blur_med_c3_dt_gt_dyn": [
                mp_dyn["X_C3"]["per_seq"][s]["dt_blur_med"],
                mp_dyn["X_DT"]["per_seq"][s]["dt_blur_med"],
                mp_dyn["X_GT"]["per_seq"][s]["dt_blur_med"],
            ],
            "dt_blur_mean_c3_dt_gt_dyn": [
                mp_dyn["X_C3"]["per_seq"][s]["dt_blur_mean"],
                mp_dyn["X_DT"]["per_seq"][s]["dt_blur_mean"],
                mp_dyn["X_GT"]["per_seq"][s]["dt_blur_mean"],
            ],
            "nearest_edge_change_c3_to_dt_dyn": mp_dyn["X_DT"]["per_seq"][s]["nearest_edge_change_vs_c3"],
            "nearest_edge_change_dt_to_gt_dyn": mp_dyn["X_GT"]["per_seq"][s]["nearest_edge_change_vs_dt"],
            "nearest_edge_change_c3_to_gt_dyn": mp_dyn["X_GT"]["per_seq"][s]["nearest_edge_change_vs_c3"],
            "jaccard_c3_to_it1": turnover["X_C3->after_it1"]["per_seq"][s]["jaccard"],
            "chamfer_vs_euclid_max_abs_px": bd_res["exact_pipeline_checks"]["per_seq"][s]["chamfer_vs_euclid_max_abs_px"],
            "min_active_frame": frame_per_seq[s]["min_active_frame"],
            "max_active_frame": frame_per_seq[s]["max_active_frame"],
        }

    return {
        "key_seq_profiles": key_seq_profiles,
        "times_txt_mismatch": times_mismatch,
        "frame_id_meta_mismatch": {
            "total_mismatches": frame_global["frame_id_meta_mismatch_total"],
            "total_frames": frame_global["total_rows"],
            "stored_meta_fid_equals_dt_idx_total": frame_global["stored_meta_fid_equals_dt_idx_total"],
            "note": "extract_all11_shared_cache.py stored loop index dt_idx (0..23) in stored_meta_fid instead of real frame_id; cache parity pts/dt diffs are all 0.0.",
        },
        "chamfer_vs_exact_euclidean": {
            "summary": chamfer,
            "per_seq": {
                s: bd_res["exact_pipeline_checks"]["per_seq"][s]["chamfer_vs_euclid_max_abs_px"]
                for s in SEQS
            },
            "note": "OpenCV DIST_L2 with maskSize=5 (chamfer approximation) diverges from exact Euclidean L2 by up to max_abs_px far from edges (DT-saturated regions), though near-edge median difference is tiny.",
        },
        "image_resolution_differences": frame_global["img_dims_distribution"],
        "frames_extracted_lt_600_summary": {
            "total": frame_global["total_frames_extracted_lt_600"],
            "by_seq": {s: frame_per_seq[s]["n_frames_extracted_lt_600"] for s in SEQS if frame_per_seq[s]["n_frames_extracted_lt_600"] > 0},
        },
        "lowest_10_active_c3_frames": frame_global["lowest_10_active_c3_frames"],
        "xdt_lower_dt_mean_than_xgt_fixed_c3": xdt_beats_xgt_fixed,
        "xdt_lower_dt_mean_than_xgt_dynamic": xdt_beats_xgt_dyn,
        "xc3_lower_dt_mean_than_xgt_dynamic": xc3_beats_xgt_dyn,
        "oob_nonzero_entries": oob_nonzero,
        "blur_zero_level_floor_vs_residuals": blur_floor_ratio,
        "top_row_active_c3_share_per_seq": {s: frame_per_seq[s]["top_row_active_c3_share"] for s in SEQS},
    }


def main() -> int:
    for p in [EDGE_CSV, FRAME_CSV, CORR_CSV, BREAKDOWN_JSON]:
        if not p.exists():
            print(f"ERROR: missing input file: {p}", file=sys.stderr)
            return 1

    nan_log: List[str] = []

    edge_rows = load_csv(EDGE_CSV)
    frame_rows = load_csv(FRAME_CSV)
    corr_rows = load_csv(CORR_CSV)
    with BREAKDOWN_JSON.open("r", encoding="utf-8") as f:
        bd_data = json.load(f)

    # Verify expected row counts
    assert len(edge_rows) == 11, f"Expected 11 edge rows, got {len(edge_rows)}"
    assert len(frame_rows) == 264, f"Expected 264 frame rows, got {len(frame_rows)}"
    assert len(corr_rows) == 66, f"Expected 66 corr rows, got {len(corr_rows)}"
    assert sorted(bd_data["sequences"].keys()) == SEQS, "Breakdown JSON seq keys mismatch"

    frame_per_seq, _lt600, frame_global = analyze_frame_inventory(frame_rows, nan_log)
    table2 = analyze_table2(edge_rows, frame_per_seq, nan_log)
    table4 = analyze_table4(corr_rows, nan_log)
    bd_res = analyze_breakdowns(bd_data)
    anomalies = build_anomalies(table2, table4, bd_res, frame_global, frame_per_seq)

    # Cross-table consistency checks
    frame_vs_edge_active_c3_max_diff = max(
        abs(frame_per_seq[s]["sum_active_dt_c3"] - table2["per_seq"][s]["total_active_dt_c3"])
        for s in SEQS
    )
    frame_vs_edge_extracted_max_diff = max(
        abs(frame_per_seq[s]["sum_extracted_edges"] - table2["per_seq"][s]["total_extracted_edges"])
        for s in SEQS
    )
    edge_vs_corr_active_c3_max_diff = max(
        abs(table2["per_seq"][s]["total_active_dt_c3"] - table4["by_mode_pose"]["dynamic"]["X_C3"]["per_seq"][s]["n_active"])
        for s in SEQS
    )
    edge_vs_corr_active_dt_max_diff = max(
        abs(table2["per_seq"][s]["total_active_dt_dt"] - table4["by_mode_pose"]["dynamic"]["X_DT"]["per_seq"][s]["n_active"])
        for s in SEQS
    )
    bd_vs_corr_active_c3_max_diff = max(
        abs(bd_data["sequences"][s]["breakdown_dynamic_X_C3"]["n_active"] - table4["by_mode_pose"]["dynamic"]["X_C3"]["per_seq"][s]["n_active"])
        for s in SEQS
    )
    bd_vs_corr_active_dt_max_diff = max(
        abs(bd_data["sequences"][s]["breakdown_dynamic_X_DT"]["n_active"] - table4["by_mode_pose"]["dynamic"]["X_DT"]["per_seq"][s]["n_active"])
        for s in SEQS
    )

    result: Dict[str, Any] = {
        "metadata": {
            "script": str(Path(__file__).resolve()),
            "audit_dir": str(AUDIT_DIR),
            "config_version": bd_data.get("config_version"),
            "config_hash": bd_data.get("config_hash"),
            "notes": bd_data.get("notes"),
            "seqs": SEQS,
            "key_seqs": KEY_SEQS,
        },
        "data_quality_checks": {
            "row_counts": {
                "edge_extraction_per_seq": len(edge_rows),
                "frame_inventory": len(frame_rows),
                "correspondence_quality": len(corr_rows),
                "breakdown_sequences": len(bd_data["sequences"]),
            },
            "input_nonfinite_or_missing_count": len(nan_log),
            "input_nonfinite_or_missing_samples": nan_log[:20],
            "cross_table_max_abs_diffs": {
                "frame_vs_edge_active_c3": frame_vs_edge_active_c3_max_diff,
                "frame_vs_edge_extracted_edges": frame_vs_edge_extracted_max_diff,
                "edge_vs_corr_active_c3": edge_vs_corr_active_c3_max_diff,
                "edge_vs_corr_active_dt": edge_vs_corr_active_dt_max_diff,
                "breakdown_vs_corr_active_c3": bd_vs_corr_active_c3_max_diff,
                "breakdown_vs_corr_active_dt": bd_vs_corr_active_dt_max_diff,
                "fixed_vs_dynamic_XC3": table4["consistency_fixed_vs_dynamic_XC3_max_abs_diff"],
            },
        },
        "table2_edge_extraction": table2,
        "table4_correspondence_quality": table4,
        "breakdown_summaries": bd_res,
        "frame_inventory_summary": {
            "global": frame_global,
            "per_seq": frame_per_seq,
        },
        "anomalies": anomalies,
    }

    bad_out = count_nonfinite_json(result)
    assert not bad_out, f"Output contains non-finite values: {bad_out[:10]}"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)

    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    print(f"input_nonfinite_or_missing={len(nan_log)}, output_nonfinite={len(bad_out)}")
    print("cross_table_max_abs_diffs:", json.dumps(result["data_quality_checks"]["cross_table_max_abs_diffs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
