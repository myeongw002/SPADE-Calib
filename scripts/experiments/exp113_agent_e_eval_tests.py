#!/usr/bin/env python3
"""SPADE-EXP-113 Agent E: Integrator, Statistics Engine & Checkpoint Consolidator.

Reads completed per-sequence checkpoints from:
  - EXP113_CACHE / "part_a" / f"seq_{seq}.json"
  - EXP113_CACHE / "part_b" / f"seq_{seq}.json"
  - EXP113_CACHE / "part_c" / f"seq_{seq}.json"

Writes all required CSV/JSON summaries under OUT_DIR:
  - part_a_sfm_survival/
      database_inventory.csv, feature_survival.csv, track_inventory.csv,
      rejection_analysis.csv, surface_feature_usage.csv
  - part_b_plane_recovery/
      plane_intersection_summary.csv, recovery_quality.csv,
      heldout_reprojection.csv, track_group_comparison.csv,
      directional_information.csv, gradient_bias.csv, jacobian_validation.csv
  - part_c_dt_scaling/
      frame_inventory.csv, dt_scaling_per_seq.csv, dt_scaling_summary.csv,
      outer_iteration_comparison.csv, nested_sampling_comparison.csv,
      critical_sequence_analysis.csv, paired_statistics.csv
  - common:
      exp113_summary.json, runtime_summary.json, input_manifest.json, config.json

Strictly read-only on src/, prior results/*, and raw caches.
No PNG/PDF outputs and no plotting imports.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp113_common import (
    ALL_SEQS,
    CONFIG_HASH,
    CONFIG_VERSION,
    DT_BUDGETS,
    EXP112_REF_MEAN_I1,
    EXP112_REF_MEAN_I2,
    EXP113_CACHE,
    OUT_DIR,
    PART_A_DIR,
    PART_B_DIR,
    PART_C_DIR,
    SUBSETS,
    file_stat_sig,
    get_colmap_db_path,
    get_colmap_sparse_dir,
    get_config_dict,
    peak_rss_mib,
    write_csv_rows,
    write_json,
)

BOOTSTRAP_SEED: int = 113
BOOTSTRAP_RESAMPLES: int = 10_000
CRITICAL_SEQS: tuple[str, ...] = ("01", "02", "04")
TIE_TOL: float = 1e-9

PART_A_FILES: tuple[str, ...] = (
    "database_inventory.csv",
    "feature_survival.csv",
    "track_inventory.csv",
    "rejection_analysis.csv",
    "surface_feature_usage.csv",
)
PART_B_FILES: tuple[str, ...] = (
    "plane_intersection_summary.csv",
    "recovery_quality.csv",
    "heldout_reprojection.csv",
    "track_group_comparison.csv",
    "directional_information.csv",
    "gradient_bias.csv",
    "jacobian_validation.csv",
)
PART_C_FILES: tuple[str, ...] = (
    "frame_inventory.csv",
    "dt_scaling_per_seq.csv",
    "dt_scaling_summary.csv",
    "outer_iteration_comparison.csv",
    "nested_sampling_comparison.csv",
    "critical_sequence_analysis.csv",
    "paired_statistics.csv",
)


# ---------------------------------------------------------------------------
# Statistical Engine (deterministic, sequence-level equal-weight)
# ---------------------------------------------------------------------------
def _finite_array(values: Iterable[Any]) -> np.ndarray:
    arr: list[float] = []
    for v in values:
        if v is None or v == "":
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            arr.append(fv)
    return np.asarray(arr, dtype=np.float64)


def safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """Deterministic percentile bootstrap CI for the sample mean."""
    x = _finite_array(values)
    n = len(x)
    if n == 0:
        return None, None
    if n == 1:
        v = float(x[0])
        return v, v
    if np.all(x == x[0]):
        v = float(x[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = x[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def wilcoxon_paired_p(
    diffs: Iterable[float],
    *,
    alternative: str = "two-sided",
) -> float | None:
    """Two-sided Wilcoxon signed-rank p-value, graceful on zeros / small n."""
    d = _finite_array(diffs)
    if len(d) == 0:
        return None
    nz = d[np.abs(d) > TIE_TOL]
    if len(nz) == 0:
        return 1.0
    try:
        res = wilcoxon(nz, zero_method="wilcox", alternative=alternative)
        p = float(res.pvalue)
        return p if math.isfinite(p) else None
    except ValueError:
        return None


def holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values (preserving None slots)."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda t: t[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(valid):
        adj = min(1.0, p * float(m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def leave_one_sequence_out(seq_to_val: dict[str, float]) -> dict[str, Any]:
    """Leave-One-Sequence-Out (LOSO) influence analysis on the sequence mean."""
    items = [(s, float(v)) for s, v in sorted(seq_to_val.items()) if v is not None and math.isfinite(float(v))]
    n = len(items)
    if n == 0:
        return {
            "n_seqs": 0,
            "full_mean": None,
            "loso_min_mean": None,
            "loso_max_mean": None,
            "loso_range": None,
            "most_influential_seq": "",
            "max_abs_delta_mean": None,
            "per_seq_delta_mean": {},
        }
    full_mean = float(np.mean([v for _, v in items]))
    if n == 1:
        s0 = items[0][0]
        return {
            "n_seqs": 1,
            "full_mean": full_mean,
            "loso_min_mean": full_mean,
            "loso_max_mean": full_mean,
            "loso_range": 0.0,
            "most_influential_seq": s0,
            "max_abs_delta_mean": 0.0,
            "per_seq_delta_mean": {s0: 0.0},
        }
    total = sum(v for _, v in items)
    loo_means: dict[str, float] = {}
    deltas: dict[str, float] = {}
    for s, v in items:
        m_loo = (total - v) / float(n - 1)
        loo_means[s] = m_loo
        deltas[s] = m_loo - full_mean
    most_seq = max(deltas.keys(), key=lambda s: abs(deltas[s]))
    lo = min(loo_means.values())
    hi = max(loo_means.values())
    return {
        "n_seqs": n,
        "full_mean": full_mean,
        "loso_min_mean": float(lo),
        "loso_max_mean": float(hi),
        "loso_range": float(hi - lo),
        "most_influential_seq": most_seq,
        "max_abs_delta_mean": float(abs(deltas[most_seq])),
        "per_seq_delta_mean": deltas,
    }


def summarize_values(
    values: Iterable[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compute equal-weight summary statistics on a finite vector."""
    x = _finite_array(values)
    n = len(x)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "rmse": None,
            "std": None,
            "min": None,
            "max": None,
            "ci95_lo": None,
            "ci95_hi": None,
        }
    ci_lo, ci_hi = bootstrap_mean_ci(x, n_resamples=n_resamples, seed=seed)
    return {
        "n": int(n),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "rmse": float(np.sqrt(np.mean(x * x))),
        "std": float(np.std(x, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }


def paired_comparison(
    seq_a: dict[str, float],
    seq_b: dict[str, float],
    *,
    lower_is_better: bool = True,
    tol: float = TIE_TOL,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Paired sequence-level comparison for diff = a - b."""
    common = sorted(set(seq_a.keys()) & set(seq_b.keys()))
    diffs_map: dict[str, float] = {}
    vals_a: list[float] = []
    vals_b: list[float] = []
    improved = 0
    degraded = 0
    tied = 0
    for s in common:
        va = safe_float(seq_a[s])
        vb = safe_float(seq_b[s])
        if va is None or vb is None:
            continue
        d = va - vb
        diffs_map[s] = d
        vals_a.append(va)
        vals_b.append(vb)
        if abs(d) <= tol:
            tied += 1
        elif (d < 0.0) if lower_is_better else (d > 0.0):
            improved += 1
        else:
            degraded += 1
    diffs = list(diffs_map.values())
    st_d = summarize_values(diffs, seed=seed, n_resamples=n_resamples)
    loso = leave_one_sequence_out(diffs_map)
    return {
        "n_pairs": len(diffs),
        "seqs": ",".join(sorted(diffs_map.keys())),
        "mean_a": float(np.mean(vals_a)) if vals_a else None,
        "mean_b": float(np.mean(vals_b)) if vals_b else None,
        "median_a": float(np.median(vals_a)) if vals_a else None,
        "median_b": float(np.median(vals_b)) if vals_b else None,
        "diff_mean": st_d["mean"],
        "diff_median": st_d["median"],
        "diff_rmse": st_d["rmse"],
        "diff_max": st_d["max"],
        "diff_min": st_d["min"],
        "diff_ci95_lo": st_d["ci95_lo"],
        "diff_ci95_hi": st_d["ci95_hi"],
        "improved": improved,
        "degraded": degraded,
        "tied": tied,
        "wilcoxon_p": wilcoxon_paired_p(diffs),
        "loso_min_mean": loso["loso_min_mean"],
        "loso_max_mean": loso["loso_max_mean"],
        "loso_most_influential_seq": loso["most_influential_seq"],
        "loso_max_abs_delta_mean": loso["max_abs_delta_mean"],
    }


def macro_micro_stats(
    per_seq_rows: list[dict[str, Any]],
    num_key: str,
    den_key: str,
    rate_key: str | None = None,
) -> dict[str, Any]:
    """Separate macro (sequence-level equal weight) vs micro (pooled sum num / sum den)."""
    seq_rates: dict[str, float] = {}
    total_num = 0.0
    total_den = 0.0
    for r in per_seq_rows:
        seq = str(r.get("seq", ""))
        num = safe_float(r.get(num_key))
        den = safe_float(r.get(den_key))
        if num is not None and den is not None:
            total_num += num
            total_den += den
        rt = safe_float(r.get(rate_key)) if rate_key else None
        if rt is None and num is not None and den is not None and den > 0.0:
            rt = num / den
        if rt is not None:
            seq_rates[seq] = rt
    macro = summarize_values(seq_rates.values())
    micro_rate = (total_num / total_den) if total_den > 0.0 else None
    return {
        "n_seqs": macro["n"],
        "macro_mean": macro["mean"],
        "macro_median": macro["median"],
        "macro_min": macro["min"],
        "macro_max": macro["max"],
        "macro_ci95_lo": macro["ci95_lo"],
        "macro_ci95_hi": macro["ci95_hi"],
        "micro_num": total_num,
        "micro_den": total_den,
        "micro_rate": micro_rate,
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading & Schema Helpers
# ---------------------------------------------------------------------------
def _load_part_checkpoints(
    cache_dir: Path,
    part_name: str,
    expected_seqs: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    part_dir = cache_dir / part_name
    loaded: dict[str, dict[str, Any]] = {}
    invalid: dict[str, str] = {}
    missing: list[str] = []
    for seq in expected_seqs:
        p = part_dir / f"seq_{seq}.json"
        if not p.is_file():
            missing.append(seq)
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            invalid[seq] = f"json_error:{exc}"
            continue
        status = d.get("status", "ok")
        if status not in ("ok", "partial"):
            invalid[seq] = f"status:{status}"
            continue
        loaded[seq] = d
    if len(loaded) == len(expected_seqs) and not invalid:
        overall = "complete"
    elif loaded:
        overall = "partial"
    else:
        overall = "missing"
    meta = {
        "part": part_name,
        "status": overall,
        "n_expected": len(expected_seqs),
        "n_loaded": len(loaded),
        "seqs_present": sorted(loaded.keys()),
        "seqs_missing": missing,
        "seqs_invalid": invalid,
        "cache_dir": str(part_dir),
    }
    return loaded, meta


def _write_rows_dynamic(
    path: Path,
    default_fields: list[str],
    rows: list[dict[str, Any]],
) -> None:
    """Write CSV preserving default_fields order plus any extra keys seen in rows."""
    seen = set(default_fields)
    fields = list(default_fields)
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    write_csv_rows(path, fields, rows)


def _extract_row_list(ckpt: dict[str, Any], candidate_keys: tuple[str, ...], seq: str) -> list[dict[str, Any]]:
    """Extract a list of row dicts (or single dict wrapped in list) from a checkpoint."""
    for key in candidate_keys:
        val = ckpt.get(key)
        if isinstance(val, list):
            out: list[dict[str, Any]] = []
            for item in val:
                if isinstance(item, dict):
                    row = dict(item)
                    row.setdefault("seq", seq)
                    out.append(row)
            if out:
                return out
        elif isinstance(val, dict):
            row = dict(val)
            row.setdefault("seq", seq)
            return [row]
    return []


def _extract_timing(ckpt: dict[str, Any]) -> dict[str, Any]:
    wall = safe_float(ckpt.get("wall_s"))
    if wall is None:
        wall = safe_float(ckpt.get("elapsed_s"))
    if wall is None:
        wall = safe_float(ckpt.get("runtime_s"))
    if wall is None and isinstance(ckpt.get("runtime"), dict):
        wall = safe_float(ckpt["runtime"].get("total_s"))
    if wall is None and isinstance(ckpt.get("runtime_memory"), dict):
        wall = safe_float(ckpt["runtime_memory"].get("wall_clock_s"))
    rss = safe_float(ckpt.get("peak_rss_mib"))
    if rss is None:
        rss = safe_float(ckpt.get("peak_rss_mb"))
    if rss is None and isinstance(ckpt.get("runtime"), dict):
        rss = safe_float(ckpt["runtime"].get("peak_rss_mib"))
    if rss is None and isinstance(ckpt.get("runtime_memory"), dict):
        rss = safe_float(ckpt["runtime_memory"].get("peak_rss_mib"))
    out: dict[str, Any] = {
        "wall_s": wall,
        "peak_rss_mib": rss,
        "status": ckpt.get("status", "ok"),
        "config_hash": ckpt.get("config_hash", ""),
    }
    if isinstance(ckpt.get("runtime_memory"), dict):
        rm = ckpt["runtime_memory"]
        out.update({
            "cold_preprocess_s": safe_float(rm.get("cold_preprocess_s")),
            "warm_cache_load_s": safe_float(rm.get("warm_cache_load_s")),
            "cold_extract_per_frame_s": safe_float(rm.get("cold_extract_per_frame_s")),
            "n_newly_extracted": rm.get("n_newly_extracted"),
            "n_cache_reused": rm.get("n_cache_reused"),
            "peak_rss_after_cache_mib": safe_float(rm.get("peak_rss_after_cache_mib")),
            "disk_bytes_dt_cache": rm.get("disk_bytes_dt_cache"),
            "disk_bytes_ckpt_json": rm.get("disk_bytes_ckpt_json"),
            "dt_cache_cleaned": rm.get("dt_cache_cleaned"),
        })
    if isinstance(ckpt.get("budgets"), dict):
        b_times: dict[str, Any] = {}
        for bname, bobj in ckpt["budgets"].items():
            if not isinstance(bobj, dict):
                continue
            tm = bobj.get("timing") or {}
            b_times[bname] = {
                "n_valid_frames": bobj.get("n_valid_frames"),
                "dt_opt_i1_s": safe_float(bobj.get("dt_opt_i1_s") if "dt_opt_i1_s" in bobj else tm.get("dt_opt_i1_s")),
                "dt_opt_i2_s": safe_float(bobj.get("dt_opt_i2_s") if "dt_opt_i2_s" in bobj else tm.get("dt_opt_i2_s")),
                "dt_opt_total_s": safe_float(bobj.get("dt_opt_total_s") if "dt_opt_total_s" in bobj else tm.get("dt_opt_total_s")),
                "est_standalone_s": safe_float(tm.get("est_standalone_s")),
                "diag_s": safe_float(tm.get("diag_s")),
            }
        out["budget_timing"] = b_times
    return out


def _dict_to_rows_with_seq(
    ckpt: dict[str, Any],
    key: str,
    seq: str,
    id_col: str,
) -> list[dict[str, Any]]:
    val = ckpt.get(key)
    if isinstance(val, list):
        return [{**d, "seq": d.get("seq", seq)} for d in val if isinstance(d, dict)]
    if isinstance(val, dict):
        rows: list[dict[str, Any]] = []
        for k, v in val.items():
            if isinstance(v, dict):
                rows.append({"seq": seq, id_col: k, **v})
            else:
                rows.append({"seq": seq, id_col: k, "value": v})
        return rows
    return []


# ---------------------------------------------------------------------------
# Part A Integration (SfM Survival Audit)
# ---------------------------------------------------------------------------
def _flatten_part_a_native(seq: str, d: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    p0 = d.get("phase0") or {}
    cnt = p0.get("counts") or {}
    par = p0.get("parity") or {}
    sigs = {Path(str(s.get("path", ""))).name: s for s in (p0.get("input_sigs") or []) if isinstance(s, dict)}
    db_sig = sigs.get("database.db", {})
    db_row = {
        "seq": seq,
        "db_available": bool(db_sig.get("exists", False)),
        "db_path": db_sig.get("path", ""),
        "db_size_bytes": db_sig.get("size"),
        "db_mtime": db_sig.get("mtime"),
        "n_images": cnt.get("n_images_db"),
        "n_registered_images": cnt.get("n_images_registered"),
        "n_unregistered_images": cnt.get("n_images_unregistered"),
        "n_cameras_db": cnt.get("n_cameras_db"),
        "n_cameras_sparse": cnt.get("n_cameras_sparse"),
        "camera_model": ",".join(str(x) for x in (par.get("sparse_camera_model_names") or [])),
        "n_keypoints_total": cnt.get("n_keypoints_total"),
        "n_keypoints_registered": cnt.get("n_keypoints_registered"),
        "n_descriptors_total": None,
        "n_matched_pairs": cnt.get("n_raw_match_pairs_total"),
        "n_verified_pairs": cnt.get("n_verified_match_pairs_total"),
        "n_raw_matches_total": cnt.get("n_raw_match_edges"),
        "n_verified_matches_total": cnt.get("n_verified_match_edges"),
        "n_oob_verified_edges": cnt.get("n_oob_verified_edges"),
        "n_points3d": cnt.get("n_points3d"),
        "n_points3d_obs": cnt.get("n_points3d_obs"),
        "n_images_bin_linked_obs": cnt.get("n_images_bin_linked_obs"),
        "points3d_backref_ok": par.get("points3d_backref_ok"),
        "points3d_backref_mismatch": par.get("points3d_backref_mismatch"),
        "parity_checked_images": par.get("n_checked_images"),
        "parity_mismatched_images": par.get("n_mismatched_images"),
        "max_abs_diff_px": par.get("max_abs_diff_px"),
        "model_consistent": par.get("model_consistent"),
        "tvg_config_counts": json.dumps(cnt.get("tvg_config_counts", {}), sort_keys=True),
    }

    sv = d.get("survival") or {}
    obs_all = sv.get("obs_funnel_all_db") or {}
    obs_reg = sv.get("obs_funnel_registered_only") or {}
    lm = sv.get("landmark_funnel") or {}
    u_obs = sv.get("U_obs_breakdown") or {}
    u_lm = sv.get("U_landmark_breakdown") or {}
    tr = d.get("tracks") or {}
    tr_cls = tr.get("classes") or {}

    f0 = obs_all.get("F0_detected_kp")
    f1 = obs_all.get("F1_in_raw_matches")
    f2 = obs_all.get("F2_in_verified_tvg")
    f3_obs = obs_all.get("F3_linked_points3d_obs")
    f3_lm = lm.get("F3_unique_points3d")
    f4_lm = lm.get("F4_surface_window_unique_pids")
    f5_lm = lm.get("F5_pca_normal_valid_pids")
    f7_c = lm.get("F7_coarse_union_active_pids")
    f7_f = lm.get("F7_fine_union_active_pids")
    f7_all = lm.get("F7_all_union_active_pids")
    n_t2 = (tr_cls.get("T2_unreconstructed") or {}).get("n_tracks")
    n_tr_ver = sum(
        int((tr_cls.get(k) or {}).get("n_tracks") or 0)
        for k in ("T0_fully_reconstructed", "T1_partially_reconstructed", "T2_unreconstructed", "T3_conflict_ambiguous")
    )
    f6_c_last = (lm.get("F6_coarse_cand_pre_gate_per_iter") or [None])[-1]
    f6_f_last = (lm.get("F6_fine_cand_pre_gate_per_iter") or [None])[-1]
    surv_row = {
        "seq": seq,
        "stage": "SUMMARY_F0_F7",
        "n_keypoints": f0,
        "n_matched_obs": f1,
        "n_verified_obs": f2,
        "n_triangulated_obs": f3_obs,
        "n_used_in_calib": f7_all,
        "survival_rate": obs_all.get("rate_F3_over_F0"),
        "macro_or_micro": "seq",
        "F0_detected_kp": f0,
        "F1_in_raw_matches": f1,
        "F2_in_verified_tvg": f2,
        "F3_linked_points3d_obs": f3_obs,
        "F3_in_F2_obs": obs_all.get("F3_in_F2_obs"),
        "F3_not_in_F2_obs": obs_all.get("F3_not_in_F2_obs"),
        "F2_not_in_F1_obs": obs_all.get("F2_not_in_F1_obs"),
        "rate_F1_over_F0": obs_all.get("rate_F1_over_F0"),
        "rate_F2_over_F1": obs_all.get("rate_F2_over_F1"),
        "rate_F3_over_F2": obs_all.get("rate_F3_over_F2"),
        "rate_F3_over_F0": obs_all.get("rate_F3_over_F0"),
        "F0_reg_only": obs_reg.get("F0_detected_kp"),
        "F3_over_F0_reg_only": obs_reg.get("rate_F3_over_F0"),
        "F3_over_F2_reg_only": obs_reg.get("rate_F3_over_F2"),
        "F3_unique_points3d": f3_lm,
        "F4_surface_win_unique_pids": f4_lm,
        "F4_surface_win_occurrences": lm.get("F4_surface_window_occurrences"),
        "F4_n_windows": lm.get("F4_n_windows"),
        "F5_pca_normal_valid_pids": f5_lm,
        "F5_pca_normal_invalid_pids": lm.get("F5_pca_normal_invalid_pids"),
        "F6_coarse_last_cand_pre_gate": f6_c_last,
        "F6_fine_last_cand_pre_gate": f6_f_last,
        "F7_coarse_union_active_pids": f7_c,
        "F7_fine_union_active_pids": f7_f,
        "F7_fine_has_n_union_pids": lm.get("F7_fine_has_n_union_pids"),
        "F7_fine_ray_fallback_union_pids": lm.get("F7_fine_ray_fallback_union_pids"),
        "F7_all_union_active_pids": f7_all,
        "rate_F4_over_F3": lm.get("rate_F4_over_F3"),
        "rate_F5_over_F4": lm.get("rate_F5_over_F4"),
        "rate_F7_coarse_over_F5": lm.get("rate_F7_coarse_over_F5"),
        "rate_F7_fine_over_F4": lm.get("rate_F7_fine_over_F4"),
        "rate_F7_all_over_F3": lm.get("rate_F7_all_over_F3"),
        "n_verified_tracks_T0_T3": n_tr_ver,
        "n_T2_unreconstructed_tracks": n_t2,
        "rate_T2_over_verified_tracks": (float(n_t2) / float(n_tr_ver)) if (n_t2 is not None and n_tr_ver > 0) else None,
        "U0_unmatched_obs": u_obs.get("U0_unmatched_obs"),
        "U1_matched_unverified_obs": u_obs.get("U1_matched_unverified_obs"),
        "U2_verified_unreconstructed_obs": u_obs.get("U2_verified_unreconstructed_obs"),
        "U3_outside_surface_win_pids": u_lm.get("U3_outside_surface_window_pids"),
        "U4_invalid_pca_total_pids": u_lm.get("U4_invalid_pca_normal_total_pids"),
        "U4_fine_ray_fallback_active_pids": u_lm.get("U4_invalid_pca_normal_fine_ray_fallback_active_pids"),
        "U4_fine_never_active_pids": u_lm.get("U4_invalid_pca_normal_fine_never_active_pids"),
        "U5_rejected_corr_coarse_pids": u_lm.get("U5_rejected_corr_coarse_pids"),
        "U5_rejected_corr_fine_has_n_pids": u_lm.get("U5_rejected_corr_fine_has_n_pids"),
        "U5_rejected_corr_all_iters_pids": u_lm.get("U5_rejected_corr_all_iters_pids"),
        "U6_downweighted_lt_025_last_coarse_res": u_lm.get("U6_downweighted_lt_025_last_coarse_res"),
        "U6_downweighted_lt_025_last_fine_res": u_lm.get("U6_downweighted_lt_025_last_fine_res"),
        "U7_active_total_last_coarse_res": u_lm.get("U7_active_total_last_coarse_res"),
        "U7_active_total_last_fine_res": u_lm.get("U7_active_total_last_fine_res"),
        "s_ref": sv.get("s_ref"),
    }

    # Track inventory (T0..T4)
    ea = tr.get("edge_audit") or {}
    ca = tr.get("conflict_audit") or {}
    total_tracks = sum(int((v or {}).get("n_tracks") or 0) for v in tr_cls.values())
    n_t3 = int((tr_cls.get("T3_conflict_ambiguous") or {}).get("n_tracks") or 0)
    conflict_ratio = (float(n_t3) / float(n_tr_ver)) if n_tr_ver > 0 else None
    t2_diag = (d.get("dlt_diagnostics") or {}).get("t2_full_diagnostic") or {}
    track_rows: list[dict[str, Any]] = []
    for tname, tobj in tr_cls.items():
        nt = int((tobj or {}).get("n_tracks") or 0)
        no = int((tobj or {}).get("n_obs") or 0)
        lh = (tobj or {}).get("len_hist") or {}
        row: dict[str, Any] = {
            "seq": seq,
            "track_len_bin": tname,
            "track_class": tname.split("_")[0],
            "n_tracks": nt,
            "frac_tracks": (float(nt) / float(total_tracks)) if total_tracks > 0 else None,
            "frac_of_verified_tracks": (float(nt) / float(n_tr_ver)) if (n_tr_ver > 0 and not tname.startswith("T4")) else None,
            "n_obs_total": no,
            "mean_track_len": (float(no) / float(nt)) if nt > 0 else None,
            "median_track_len": None,
            "median_reproj_err_px": None,
            "len_1": lh.get("len_1", 0),
            "len_2": lh.get("len_2", 0),
            "len_3": lh.get("len_3", 0),
            "len_4": lh.get("len_4", 0),
            "len_5_9": lh.get("len_5_9", 0),
            "len_10_19": lh.get("len_10_19", 0),
            "len_20_plus": lh.get("len_20_plus", 0),
            "conflict_ratio_verified": conflict_ratio if tname.startswith("T3") else None,
            "n_same_image_dup_tracks": ca.get("n_same_image_dup_tracks") if tname.startswith("T3") else None,
            "n_pid_conflict_tracks": ca.get("n_pid_conflict_tracks") if tname.startswith("T3") else None,
            "n_oversized_tracks": ca.get("n_oversized_tracks") if tname.startswith("T3") else None,
            "n_unique_verified_edges": ea.get("n_unique_verified_edges") if tname.startswith("T0") else None,
        }
        if tname.startswith("T2") and t2_diag:
            row.update({
                "median_reproj_err_px": (t2_diag.get("reproj_med_px_pct") or {}).get("p50"),
                "reproj_p90_px": (t2_diag.get("reproj_med_px_pct") or {}).get("p90"),
                "parallax_max_p50_deg": (t2_diag.get("parallax_max_deg_pct") or {}).get("p50"),
                "parallax_max_p90_deg": (t2_diag.get("parallax_max_deg_pct") or {}).get("p90"),
                "parallax_med_p50_deg": (t2_diag.get("parallax_med_deg_pct") or {}).get("p50"),
                "baseline_p50_m": (t2_diag.get("baseline_m_pct") or {}).get("p50"),
                "baseline_p90_m": (t2_diag.get("baseline_m_pct") or {}).get("p90"),
                "span_frames_p50": (t2_diag.get("span_frames_pct") or {}).get("p50"),
                "span_frames_p90": (t2_diag.get("span_frames_pct") or {}).get("p90"),
                "dlt_ok_frac": t2_diag.get("dlt_ok_frac"),
                "all_pos_depth_frac": t2_diag.get("all_pos_depth_frac"),
                "low_parallax_lt_2deg_frac": t2_diag.get("low_parallax_lt_2deg_frac"),
                "short_track_len2_frac": t2_diag.get("short_track_len2_frac"),
                "dist_pp_mean_p50_px": (t2_diag.get("dist_pp_mean_px_pct") or {}).get("p50"),
            })
        track_rows.append(row)

    # Rejection analysis (estimated COLMAP reasons on T2 + DLT stats)
    rej_rows: list[dict[str, Any]] = []
    est_rc = t2_diag.get("estimated_reason_counts") or {}
    n_eval = float(t2_diag.get("n_evaluated") or 0)
    n_kp_tot = float(f0 or 0)
    for rcode, rcnt in est_rc.items():
        rej_rows.append({
            "seq": seq,
            "stage": "T2_unreconstructed_estimated",
            "reason_code": rcode,
            "n_rejected": int(rcnt),
            "frac_of_stage_input": (float(rcnt) / n_eval) if n_eval > 0 else None,
            "frac_of_total_keypoints": (float(rcnt) / n_kp_tot) if n_kp_tot > 0 else None,
            "is_estimated_cause": True,
            "dlt_ok_frac": t2_diag.get("dlt_ok_frac"),
            "all_pos_depth_frac": t2_diag.get("all_pos_depth_frac"),
            "low_parallax_lt_2deg_frac": t2_diag.get("low_parallax_lt_2deg_frac"),
            "short_track_len2_frac": t2_diag.get("short_track_len2_frac"),
            "parallax_max_p50_deg": (t2_diag.get("parallax_max_deg_pct") or {}).get("p50"),
            "reproj_med_p50_px": (t2_diag.get("reproj_med_px_pct") or {}).get("p50"),
            "reproj_max_p95_px": (t2_diag.get("reproj_max_px_pct") or {}).get("p95"),
        })

    # Surface feature usage (per iteration + landmark summary)
    surf_rows: list[dict[str, Any]] = []
    dedup = lm.get("F4_dedup_stats") or {}
    surf_rows.append({
        "seq": seq,
        "surface_group": "LANDMARK_FUNNEL",
        "n_tracks": f3_lm,
        "n_obs": lm.get("F4_surface_window_occurrences"),
        "n_used_in_c3": f7_all,
        "usage_rate": lm.get("rate_F7_all_over_F3"),
        "median_depth_m": None,
        "F3_unique_pids": f3_lm,
        "F4_win_unique_pids": f4_lm,
        "F4_win_occurrences": lm.get("F4_surface_window_occurrences"),
        "F4_raw_win_pt_pairs": dedup.get("raw_win_pt_pairs"),
        "F4_kept_win_pt_pairs": dedup.get("kept_win_pt_pairs"),
        "F4_dup_reduction_pct": dedup.get("dup_reduction_pct"),
        "F5_pca_valid_pids": f5_lm,
        "F7_coarse_union_pids": f7_c,
        "F7_fine_union_pids": f7_f,
        "F7_fine_has_n_union_pids": lm.get("F7_fine_has_n_union_pids"),
        "F7_fine_ray_fallback_union_pids": lm.get("F7_fine_ray_fallback_union_pids"),
        "F7_all_union_pids": f7_all,
        "F7_coarse_over_F5": lm.get("rate_F7_coarse_over_F5"),
        "F7_fine_over_F4": lm.get("rate_F7_fine_over_F4"),
        "F7_all_over_F3": lm.get("rate_F7_all_over_F3"),
    })
    for it in (sv.get("iter_stats") or []):
        wp = it.get("w_eff_pct") or {}
        ng = it.get("n_groups") or [None, None, None]
        surf_rows.append({
            "seq": seq,
            "surface_group": it.get("stage", f"it{it.get('iter')}"),
            "n_tracks": it.get("n_uniq_pids"),
            "n_obs": it.get("n_residuals"),
            "n_used_in_c3": it.get("n_residuals"),
            "usage_rate": (float(it["n_residuals"]) / float(it["n_cand_pre_gate"])) if it.get("n_cand_pre_gate") else None,
            "median_depth_m": None,
            "iter": it.get("iter"),
            "is_fine": it.get("is_fine"),
            "n_cand_pre_gate": it.get("n_cand_pre_gate"),
            "m3_rem": it.get("m3_rem"),
            "n_has_n": it.get("n_has_n"),
            "n_ray_fallback": it.get("n_ray_fallback"),
            "ray_fallback_frac": it.get("ray_fallback_frac"),
            "n_ground": ng[0] if len(ng) > 0 else None,
            "n_wall_x": ng[1] if len(ng) > 1 else None,
            "n_wall_y": ng[2] if len(ng) > 2 else None,
            "w_eff_p10": wp.get("p10"),
            "w_eff_p50": wp.get("p50"),
            "w_eff_p90": wp.get("p90"),
            "w_eff_has_n_med": it.get("w_eff_has_n_med"),
            "w_eff_ray_fb_med": it.get("w_eff_ray_fb_med"),
            "n_w_lt_010": it.get("n_w_lt_010"),
            "n_w_lt_025": it.get("n_w_lt_025"),
            "n_w_lt_050": it.get("n_w_lt_050"),
            "frac_w_lt_025": it.get("frac_w_lt_025"),
            "abs_r0_med_m": it.get("abs_r0_med_m"),
            "abs_r0_p90_m": it.get("abs_r0_p90_m"),
        })

    return {
        "db": [db_row],
        "surv": [surv_row],
        "tracks": track_rows,
        "rej": rej_rows,
        "surf": surf_rows,
    }


def integrate_part_a(
    ckpts: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    db_rows: list[dict[str, Any]] = []
    surv_rows: list[dict[str, Any]] = []
    track_rows: list[dict[str, Any]] = []
    rej_rows: list[dict[str, Any]] = []
    surf_rows: list[dict[str, Any]] = []

    for seq in sorted(ckpts.keys()):
        d = ckpts[seq]
        if "phase0" in d and "survival" in d and isinstance(d.get("tracks"), dict):
            flat = _flatten_part_a_native(seq, d)
            db_rows.extend(flat["db"])
            surv_rows.extend(flat["surv"])
            track_rows.extend(flat["tracks"])
            rej_rows.extend(flat["rej"])
            surf_rows.extend(flat["surf"])
        else:
            db_rows.extend(_extract_row_list(d, ("database_inventory", "db_inventory"), seq))
            surv_rows.extend(_extract_row_list(d, ("feature_survival", "survival"), seq))
            track_rows.extend(_extract_row_list(d, ("track_inventory", "tracks"), seq))
            rej_rows.extend(_extract_row_list(d, ("rejection_analysis", "rejections"), seq))
            surf_rows.extend(_extract_row_list(d, ("surface_feature_usage", "surface_usage"), seq))

    _write_rows_dynamic(
        out_dir / "database_inventory.csv",
        [
            "seq", "db_path", "n_images", "n_registered_images", "n_keypoints_total",
            "n_descriptors_total", "n_matched_pairs", "n_verified_pairs",
            "n_raw_matches_total", "n_verified_matches_total", "n_points3d",
        ],
        db_rows,
    )
    _write_rows_dynamic(
        out_dir / "feature_survival.csv",
        [
            "seq", "stage", "n_keypoints", "n_matched_obs", "n_verified_obs",
            "n_triangulated_obs", "n_used_in_calib", "survival_rate", "macro_or_micro",
        ],
        surv_rows,
    )
    _write_rows_dynamic(
        out_dir / "track_inventory.csv",
        [
            "seq", "track_len_bin", "n_tracks", "frac_tracks", "median_reproj_err_px",
            "median_track_len", "n_obs_total",
        ],
        track_rows,
    )
    _write_rows_dynamic(
        out_dir / "rejection_analysis.csv",
        [
            "seq", "stage", "reason_code", "n_rejected", "frac_of_stage_input",
            "frac_of_total_keypoints",
        ],
        rej_rows,
    )
    _write_rows_dynamic(
        out_dir / "surface_feature_usage.csv",
        [
            "seq", "surface_group", "n_tracks", "n_obs", "n_used_in_c3",
            "usage_rate", "median_depth_m",
        ],
        surf_rows,
    )

    # Macro vs micro feature recovery summary across subsets
    macro_micro: dict[str, Any] = {}
    if surv_rows:
        for subset_name, seqs in SUBSETS.items():
            sub_set = set(seqs)
            sub_rows = [r for r in surv_rows if str(r.get("seq")) in sub_set]
            if not sub_rows:
                continue
            entry: dict[str, Any] = {
                "matched_over_kp": macro_micro_stats(sub_rows, "n_matched_obs", "n_keypoints"),
                "verified_over_kp": macro_micro_stats(sub_rows, "n_verified_obs", "n_keypoints"),
                "triangulated_over_kp": macro_micro_stats(sub_rows, "n_triangulated_obs", "n_keypoints"),
                "used_over_triangulated": macro_micro_stats(sub_rows, "n_used_in_calib", "n_triangulated_obs"),
            }
            if any(r.get("F3_unique_points3d") is not None for r in sub_rows):
                entry["F7_all_over_F3_landmarks"] = macro_micro_stats(sub_rows, "F7_all_union_active_pids", "F3_unique_points3d")
                entry["F4_over_F3_landmarks"] = macro_micro_stats(sub_rows, "F4_surface_win_unique_pids", "F3_unique_points3d")
                entry["F5_over_F4_landmarks"] = macro_micro_stats(sub_rows, "F5_pca_normal_valid_pids", "F4_surface_win_unique_pids")
                entry["T2_over_verified_tracks"] = macro_micro_stats(sub_rows, "n_T2_unreconstructed_tracks", "n_verified_tracks_T0_T3")
            macro_micro[subset_name] = entry

    return {
        "row_counts": {
            "database_inventory": len(db_rows),
            "feature_survival": len(surv_rows),
            "track_inventory": len(track_rows),
            "rejection_analysis": len(rej_rows),
            "surface_feature_usage": len(surf_rows),
        },
        "macro_micro": macro_micro,
    }


# ---------------------------------------------------------------------------
# Part B Integration (Plane Recovery & Multi-View Information)
# ---------------------------------------------------------------------------
def _flatten_part_b_native(
    seq: str,
    d: dict[str, Any],
    p0p4_seq: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    inter_rows: list[dict[str, Any]] = []
    qual_rows: list[dict[str, Any]] = []
    reproj_rows: list[dict[str, Any]] = []
    grp_rows: list[dict[str, Any]] = []
    info_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []

    val = d.get("validation") or {}
    pose_aud = d.get("pose_source_audit") or {}
    skip_grp = d.get("skipped_by_group") or {}
    p0p4_grps = (p0p4_seq or {}).get("groups") or {}

    # 1) plane_intersection_summary.csv (combine P0..P4 audit if present + C3 held-out valid)
    c3_fixed = ((val.get("X_C3") or {}).get("fixed_assoc")) or {}
    if p0p4_grps:
        for gname, gobj in p0p4_grps.items():
            pc = gobj.get("p_counts") or {}
            rc = gobj.get("reason_counts") or {}
            n_cand = int(gobj.get("n") or 0)
            n_p1 = int(pc.get("P1", 0))
            ho_obj = c3_fixed.get("ALL" if gname == "ALL_G0_G4" else gname) or {}
            n_ho = int(ho_obj.get("n_obs") or 0)
            pg = ho_obj.get("plane_guided") or {}
            pr_sym = pg.get("pass_rates_e_sym") or {}
            lt3_rate = safe_float(pr_sym.get("lt_3px"))
            lt5_rate = safe_float(pr_sym.get("lt_5px"))
            inter_rows.append({
                "seq": seq,
                "plane_group": gname,
                "n_candidates": n_cand,
                "n_has_pgo_pose": gobj.get("n_has_pgo_pose"),
                "n_intersected": gobj.get("n_depth_valid"),
                "n_finite_supported": gobj.get("n_finite_supported"),
                "n_visible_not_occluded": gobj.get("n_visible_not_occluded"),
                "n_hull_exact_used": gobj.get("n_hull_exact_used"),
                "n_hull_fallback": gobj.get("n_hull_fallback"),
                "n_valid": n_p1,
                "P0": pc.get("P0", 0),
                "P1": pc.get("P1", 0),
                "P2": pc.get("P2", 0),
                "P3": pc.get("P3", 0),
                "P4": pc.get("P4", 0),
                "n_reject_p1_no_plane": rc.get("no_planes", 0) + rc.get("no_window", 0) + rc.get("no_pose", 0),
                "n_reject_p2_depth": rc.get("no_valid_depth_intersection", 0),
                "n_reject_p3_outside_hull": rc.get("unsupported_outside_patch", 0),
                "n_reject_p4_grazing": rc.get("grazing", 0),
                "n_reject_p5_ambiguous": pc.get("P2", 0),
                "n_reject_p6_occluded": rc.get("occluded", 0) + rc.get("occluded_and_grazing", 0),
                "n_same_surface_overlap": gobj.get("n_same_surface_overlap", 0),
                "n_heldout_eval_obs": n_ho,
                "heldout_lt_3px_est": int(round(n_ho * lt3_rate)) if lt3_rate is not None else None,
                "heldout_lt_5px_est": int(round(n_ho * lt5_rate)) if lt5_rate is not None else None,
                "recovery_rate": gobj.get("valid_p1_rate"),
                "p2_ambig_rate": gobj.get("p2_ambig_rate"),
                "pose_missing_tracks_total": pose_aud.get("n_tracks_with_missing_pose"),
                "pose_obs_odd_fid": pose_aud.get("n_obs_odd_fid"),
                "pose_obs_missing": pose_aud.get("n_obs_missing_pose"),
            })
    else:
        n_in = int(d.get("n_tracks_input") or 0)
        n_sk = int(d.get("n_tracks_skipped") or 0)
        n_ho = int((c3_fixed.get("ALL") or {}).get("n_obs") or 0)
        inter_rows.append({
            "seq": seq,
            "plane_group": "ALL_G0_G4",
            "n_candidates": n_in,
            "n_intersected": n_in - n_sk,
            "n_valid": n_ho,
            "recovery_rate": (float(n_ho) / float(n_in)) if n_in > 0 else None,
            "n_tracks_skipped": n_sk,
            "skipped_by_group": json.dumps(skip_grp, sort_keys=True),
            "pose_missing_tracks_total": pose_aud.get("n_tracks_with_missing_pose"),
        })

    # 2) recovery_quality.csv & heldout_reprojection.csv across all extrinsics & modes
    for ext_name, ext_obj in val.items():
        if not isinstance(ext_obj, dict):
            continue
        for assoc_mode, mode_obj in ext_obj.items():
            if not isinstance(mode_obj, dict):
                continue
            for grp_name, gobj in mode_obj.items():
                if not isinstance(gobj, dict):
                    continue
                pg = gobj.get("plane_guided") or {}
                e_ij = pg.get("e_ij") or {}
                e_ji = pg.get("e_ji") or {}
                e_sym = pg.get("e_sym") or {}
                e_3d = pg.get("e_3d_m") or {}
                pr_ij = pg.get("pass_rates_e_ij") or {}
                pr_sym = pg.get("pass_rates_e_sym") or {}
                sfm = (gobj.get("sfm_orig") or {}).get("e_reproj") or {}
                sfm_pr = (gobj.get("sfm_orig") or {}).get("pass_rates") or {}
                vis = (gobj.get("vis_tri_diag") or {}).get("e_reproj") or {}
                vis_pr = (gobj.get("vis_tri_diag") or {}).get("pass_rates") or {}
                ppi = gobj.get("physical_plane_identity") or {}
                pg_cnt = gobj.get("plane_group_counts") or {}
                cl_c = gobj.get("cluster_concentration") or {}
                win_c = gobj.get("window_concentration") or {}
                img_c = gobj.get("image_spatial_coverage") or {}

                reproj_rows.append({
                    "seq": seq,
                    "extrinsic": ext_name,
                    "assoc_mode": assoc_mode,
                    "track_group": grp_name,
                    "n_heldout_obs": gobj.get("n_obs"),
                    "n_tracks": gobj.get("n_tracks"),
                    "median_px": e_ij.get("med"),
                    "mean_px": e_ij.get("mean"),
                    "rmse_px": None,
                    "p90_px": e_ij.get("p90"),
                    "inlier_1px_rate": pr_ij.get("lt_1px"),
                    "inlier_2px_rate": pr_ij.get("lt_2px"),
                    "inlier_3px_rate": pr_ij.get("lt_3px"),
                    "inlier_5px_rate": pr_ij.get("lt_5px"),
                    "inlier_10px_rate": pr_ij.get("lt_10px"),
                    "e_ji_med_px": e_ji.get("med"),
                    "e_ji_p90_px": e_ji.get("p90"),
                    "e_sym_med_px": e_sym.get("med"),
                    "e_sym_p90_px": e_sym.get("p90"),
                    "e_sym_lt_1px": pr_sym.get("lt_1px"),
                    "e_sym_lt_2px": pr_sym.get("lt_2px"),
                    "e_sym_lt_3px": pr_sym.get("lt_3px"),
                    "e_sym_lt_5px": pr_sym.get("lt_5px"),
                    "e_sym_lt_10px": pr_sym.get("lt_10px"),
                    "e_3d_med_m": e_3d.get("med"),
                    "e_3d_p90_m": e_3d.get("p90"),
                    "sfm_n": sfm.get("n"),
                    "sfm_med_px": sfm.get("med"),
                    "sfm_p90_px": sfm.get("p90"),
                    "sfm_lt_3px": sfm_pr.get("lt_3px"),
                    "vis_n": vis.get("n"),
                    "vis_med_px": vis.get("med"),
                    "vis_p90_px": vis.get("p90"),
                    "vis_lt_3px": vis_pr.get("lt_3px"),
                    "depth_med_m": (gobj.get("depth_m") or {}).get("med"),
                    "parallax_med_deg": (gobj.get("parallax_deg") or {}).get("med"),
                    "same_plane_frac": ppi.get("same_plane_frac"),
                    "same_window_frac": ppi.get("same_window_frac"),
                    "same_cluster_frac": ppi.get("same_cluster_frac"),
                    "n_ground": pg_cnt.get("Ground", 0),
                    "n_wall_x": pg_cnt.get("Wall_X", 0),
                    "n_wall_y": pg_cnt.get("Wall_Y", 0),
                    "n_unique_clusters": cl_c.get("n_unique"),
                    "cluster_eff_count": cl_c.get("eff_count"),
                    "n_unique_windows": win_c.get("n_unique"),
                    "img_spatial_cov_frac": img_c.get("frac"),
                    "hull_used_frac": gobj.get("hull_used_frac"),
                    "ambiguous_frac": gobj.get("ambiguous_frac"),
                })
                if ext_name == "X_C3" and assoc_mode == "fixed_assoc":
                    qual_rows.append({
                        "seq": seq,
                        "metric": f"plane_guided_{grp_name}",
                        "track_group": grp_name,
                        "n_obs": gobj.get("n_obs"),
                        "n_tracks": gobj.get("n_tracks"),
                        "median": e_ij.get("med"),
                        "mean": e_ij.get("mean"),
                        "p90": e_ij.get("p90"),
                        "rmse": None,
                        "valid_rate": pr_ij.get("lt_3px"),
                        "recovery_rate": pr_ij.get("lt_5px"),
                        "e_sym_med_px": e_sym.get("med"),
                        "e_3d_med_m": e_3d.get("med"),
                        "inlier_1px": pr_ij.get("lt_1px"),
                        "inlier_2px": pr_ij.get("lt_2px"),
                        "inlier_3px": pr_ij.get("lt_3px"),
                        "inlier_5px": pr_ij.get("lt_5px"),
                        "inlier_10px": pr_ij.get("lt_10px"),
                        "sfm_med_px": sfm.get("med"),
                        "vis_med_px": vis.get("med"),
                        "depth_med_m": (gobj.get("depth_m") or {}).get("med"),
                        "parallax_med_deg": (gobj.get("parallax_deg") or {}).get("med"),
                        "same_plane_frac": ppi.get("same_plane_frac"),
                        "n_unique_clusters": cl_c.get("n_unique"),
                        "n_ground": pg_cnt.get("Ground", 0),
                        "n_wall_x": pg_cnt.get("Wall_X", 0),
                        "n_wall_y": pg_cnt.get("Wall_Y", 0),
                        "hull_used_frac": gobj.get("hull_used_frac"),
                        "img_spatial_cov_frac": img_c.get("frac"),
                    })

    # Add stratified C3 fixed_assoc rows to heldout_reprojection.csv
    strata = d.get("strata_c3_fixed") or {}
    for st_dim, st_map in strata.items():
        if not isinstance(st_map, dict):
            continue
        for st_bin, gobj in st_map.items():
            if not isinstance(gobj, dict):
                continue
            pg = gobj.get("plane_guided") or {}
            e_ij = pg.get("e_ij") or {}
            e_sym = pg.get("e_sym") or {}
            pr_ij = pg.get("pass_rates_e_ij") or {}
            vis = (gobj.get("vis_tri_diag") or {}).get("e_reproj") or {}
            sfm = (gobj.get("sfm_orig") or {}).get("e_reproj") or {}
            reproj_rows.append({
                "seq": seq,
                "extrinsic": "X_C3",
                "assoc_mode": f"strata_{st_dim}",
                "track_group": st_bin,
                "n_heldout_obs": gobj.get("n_obs"),
                "n_tracks": gobj.get("n_tracks"),
                "median_px": e_ij.get("med"),
                "mean_px": e_ij.get("mean"),
                "rmse_px": None,
                "p90_px": e_ij.get("p90"),
                "inlier_1px_rate": pr_ij.get("lt_1px"),
                "inlier_2px_rate": pr_ij.get("lt_2px"),
                "inlier_3px_rate": pr_ij.get("lt_3px"),
                "inlier_5px_rate": pr_ij.get("lt_5px"),
                "inlier_10px_rate": pr_ij.get("lt_10px"),
                "e_sym_med_px": e_sym.get("med"),
                "sfm_med_px": sfm.get("med"),
                "vis_med_px": vis.get("med"),
                "depth_med_m": (gobj.get("depth_m") or {}).get("med"),
                "parallax_med_deg": (gobj.get("parallax_deg") or {}).get("med"),
            })

    # 3) directional_information.csv & track_group_comparison.csv
    info_d = d.get("information_diagnosis") or {}
    whit = info_d.get("whitening") or {}

    def _emit_info_row(label: str, units: str, obj: dict[str, Any] | None, extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not isinstance(obj, dict):
            return None
        sp = obj.get("spectrum") or {}
        di = obj.get("dir_info_at_surface_v_min") or {}
        dis = obj.get("dir_info_at_surface_v_min_schur") or {}
        if not sp and not di and "trace_t" not in obj:
            return None
        er = sp.get("eigs_R") or [None, None, None]
        et = sp.get("eigs_t") or [None, None, None]
        etg = sp.get("eigs_t_given_R") or [None, None, None]
        row = {
            "seq": seq,
            "track_group": label,
            "units": units,
            "sigma_px": whit.get("sigma_px"),
            "info_rx": er[0] if len(er) > 0 else None,
            "info_ry": er[1] if len(er) > 1 else None,
            "info_rz": er[2] if len(er) > 2 else None,
            "info_tx": et[0] if len(et) > 0 else None,
            "info_ty": et[1] if len(et) > 1 else None,
            "info_tz": et[2] if len(et) > 2 else None,
            "eig_t_given_R_0": etg[0] if len(etg) > 0 else None,
            "eig_t_given_R_1": etg[1] if len(etg) > 1 else None,
            "eig_t_given_R_2": etg[2] if len(etg) > 2 else None,
            "min_eig": (sp.get("eigs_6") or [None])[0],
            "max_eig": (sp.get("eigs_6") or [None])[-1],
            "cond_num": sp.get("cond_6"),
            "cond_R": sp.get("cond_R"),
            "cond_t": sp.get("cond_t"),
            "cond_t_given_R": sp.get("cond_t_given_R"),
            "effective_dof": sp.get("eff_rank_6"),
            "eff_rank_R": sp.get("eff_rank_R"),
            "eff_rank_t": sp.get("eff_rank_t", obj.get("eff_rank_t")),
            "eff_rank_t_given_R": sp.get("eff_rank_t_given_R"),
            "trace_6": sp.get("trace_6"),
            "trace_R": sp.get("trace_R", obj.get("trace_R")),
            "trace_t": sp.get("trace_t", obj.get("trace_t")),
            "v_min_t": json.dumps(sp.get("v_min_t")) if sp.get("v_min_t") is not None else "",
            "dir_info_surf_vmin_raw": di.get("raw_tt"),
            "dir_info_surf_vmin_schur": di.get("schur_t_given_R"),
            "dir_info_surf_vmin_schur_raw": dis.get("raw_tt"),
            "dir_info_surf_vmin_schur_schur": dis.get("schur_t_given_R"),
        }
        if extra:
            row.update(extra)
        return row

    surf_info = info_d.get("surface") or {}
    if surf_info.get("available"):
        r = _emit_info_row("H_surface_metric", surf_info.get("units", "IRLS_metric"), surf_info, {"n_obs": surf_info.get("n_obs")})
        if r:
            info_rows.append(r)
    jdiff = info_d.get("jacobian_total_vs_fixed_P") or {}
    for key, label in (
        ("new_total_J_total", "H_new_ALL_J_total"),
        ("new_fixed_J_fixed_P", "H_new_ALL_J_fixed_P"),
        ("new_track_normalized", "H_new_ALL_track_norm"),
    ):
        extra = {
            "j_total_vs_fixed_rel_med": (jdiff.get("relative_diff") or {}).get("med") if key == "new_total_J_total" else None,
            "plane_cluster_eff_count": (info_d.get("plane_cluster_concentration") or {}).get("eff_count"),
            "window_eff_count": (info_d.get("window_concentration") or {}).get("eff_count"),
        }
        r = _emit_info_row(label, "whitened_px_inv_var", info_d.get(key), extra)
        if r:
            info_rows.append(r)

    for gname, ginfo in (info_d.get("by_track_group") or {}).items():
        r = _emit_info_row(f"GRP_{gname}", "whitened_px_inv_var", ginfo, {"n_obs": (c3_fixed.get(gname) or {}).get("n_obs")})
        if r:
            info_rows.append(r)
        # Also populate track_group_comparison.csv merging quality + info
        gq = c3_fixed.get(gname) or {}
        sp = (ginfo or {}).get("spectrum") or {}
        grp_rows.append({
            "seq": seq,
            "track_group": gname,
            "n_tracks": gq.get("n_tracks"),
            "n_obs": gq.get("n_obs"),
            "median_reproj_px": ((gq.get("plane_guided") or {}).get("e_ij") or {}).get("med"),
            "p90_reproj_px": ((gq.get("plane_guided") or {}).get("e_ij") or {}).get("p90"),
            "e_sym_med_px": ((gq.get("plane_guided") or {}).get("e_sym") or {}).get("med"),
            "sfm_med_px": ((gq.get("sfm_orig") or {}).get("e_reproj") or {}).get("med"),
            "vis_med_px": ((gq.get("vis_tri_diag") or {}).get("e_reproj") or {}).get("med"),
            "depth_med_m": (gq.get("depth_m") or {}).get("med"),
            "parallax_med_deg": (gq.get("parallax_deg") or {}).get("med"),
            "same_plane_frac": (gq.get("physical_plane_identity") or {}).get("same_plane_frac"),
            "info_trace": sp.get("trace_6"),
            "info_det": None,
            "cond_num": sp.get("cond_6"),
            "eff_rank_6": sp.get("eff_rank_6"),
            "eff_rank_t_given_R": sp.get("eff_rank_t_given_R"),
            "dir_info_surf_vmin_schur": ((ginfo or {}).get("dir_info_at_surface_v_min") or {}).get("schur_t_given_R"),
        })

    for pname, pinfo in (info_d.get("by_plane_group") or {}).items():
        r = _emit_info_row(f"PLANE_{pname}", "whitened_px_inv_var", pinfo)
        if r:
            info_rows.append(r)

    # 4) gradient_bias.csv (post-hoc at X_GT only)
    gb = d.get("gt_gradient_bias") or {}

    def _emit_grad_rows(scope: str, obj: dict[str, Any] | None) -> None:
        if not isinstance(obj, dict):
            return
        for wmode in ("unweighted", "cauchy_weighted"):
            wm = obj.get(wmode)
            if not isinstance(wm, dict):
                continue
            g6 = wm.get("g6") or [None] * 6
            row = {
                "seq": seq,
                "track_group": scope,
                "weighting": wmode,
                "n_obs": obj.get("n_obs"),
                "grad_rx": g6[0], "grad_ry": g6[1], "grad_rz": g6[2],
                "grad_tx": g6[3], "grad_ty": g6[4], "grad_tz": g6[5],
                "grad_rot_norm": wm.get("rot_norm"),
                "grad_trans_norm": wm.get("trans_norm"),
                "grad_norm": math.hypot(float(wm.get("rot_norm") or 0.0), float(wm.get("trans_norm") or 0.0)),
                "proj_surface_v_min": wm.get("proj_surface_v_min"),
                "step_norm": None,
                "cos_to_gt_dir": None,
            }
            if scope == "TOTAL":
                lu = gb.get("linearized_update") or {}
                if wmode == "unweighted":
                    row["pred_t_cm"] = lu.get("unweighted_t_cm")
                    row["pred_r_deg"] = lu.get("unweighted_r_deg")
                else:
                    row["pred_t_cm"] = lu.get("cauchy_weighted_t_cm")
                    row["pred_r_deg"] = lu.get("cauchy_weighted_r_deg")
            grad_rows.append(row)

    if gb.get("total"):
        _emit_grad_rows("TOTAL", gb.get("total"))
    for k, v in (gb.get("by_track_group") or {}).items():
        _emit_grad_rows(f"GRP_{k}", v)
    for k, v in (gb.get("by_plane_group") or {}).items():
        _emit_grad_rows(f"PLANE_{k}", v)
    for k, v in (gb.get("by_tier") or {}).items():
        _emit_grad_rows(f"TIER_{k}", v)

    return {
        "inter": inter_rows,
        "qual": qual_rows,
        "reproj": reproj_rows,
        "grp": grp_rows,
        "info": info_rows,
        "grad": grad_rows,
    }


def integrate_part_b(
    ckpts: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    inter_rows: list[dict[str, Any]] = []
    qual_rows: list[dict[str, Any]] = []
    reproj_rows: list[dict[str, Any]] = []
    grp_rows: list[dict[str, Any]] = []
    info_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    jac_rows: list[dict[str, Any]] = []

    p0p4_all: dict[str, Any] = {}
    if cache_dir is not None:
        p0p4_p = cache_dir / "part_b" / "p0p4_audit_all11.json"
        if p0p4_p.is_file():
            try:
                p0p4_all = (json.loads(p0p4_p.read_text(encoding="utf-8"))).get("seqs") or {}
            except Exception:
                p0p4_all = {}

    has_native = False
    for seq in sorted(ckpts.keys()):
        d = ckpts[seq]
        if "validation" in d and "information_diagnosis" in d:
            has_native = True
            flat = _flatten_part_b_native(seq, d, p0p4_all.get(seq))
            inter_rows.extend(flat["inter"])
            qual_rows.extend(flat["qual"])
            reproj_rows.extend(flat["reproj"])
            grp_rows.extend(flat["grp"])
            info_rows.extend(flat["info"])
            grad_rows.extend(flat["grad"])
            jd = (d.get("information_diagnosis") or {}).get("jacobian_total_vs_fixed_P") or {}
            rel = jd.get("relative_diff") or {}
            jac_rows.append({
                "seq": seq,
                "n_checked": (jd.get("j_total_norm") or {}).get("n"),
                "max_abs_err": None,
                "median_abs_err": None,
                "max_rel_err": None,
                "fd_step": None,
                "pass_tol_1e6": None,
                "j_total_norm_med": (jd.get("j_total_norm") or {}).get("med"),
                "j_fixed_P_norm_med": (jd.get("j_fixed_P_norm") or {}).get("med"),
                "total_vs_fixed_rel_diff_med": rel.get("med"),
                "total_vs_fixed_rel_diff_p90": rel.get("p90"),
                "total_vs_fixed_rel_diff_mean": rel.get("mean"),
            })
        else:
            inter_rows.extend(_extract_row_list(d, ("plane_intersection_summary", "plane_intersections"), seq))
            qual_rows.extend(_extract_row_list(d, ("recovery_quality", "plane_recovery_quality"), seq))
            reproj_rows.extend(_extract_row_list(d, ("heldout_reprojection", "heldout_reproj"), seq))
            grp_rows.extend(_extract_row_list(d, ("track_group_comparison", "track_groups"), seq))
            info_rows.extend(_extract_row_list(d, ("directional_information", "info_summary"), seq))
            grad_rows.extend(_extract_row_list(d, ("gradient_bias", "grad_bias"), seq))
            jac_rows.extend(_extract_row_list(d, ("jacobian_validation", "jac_validation"), seq))

    # Append self-test Jacobian FD verification rows when integrating real checkpoints
    if has_native and cache_dir is not None:
        st_p = cache_dir / "part_b" / "jacobian_selftest.json"
        if st_p.is_file():
            try:
                st_rows = json.loads(st_p.read_text(encoding="utf-8"))
                if isinstance(st_rows, list):
                    jac_rows.extend(st_rows)
            except Exception:
                pass

    _write_rows_dynamic(
        out_dir / "plane_intersection_summary.csv",
        [
            "seq", "plane_group", "n_candidates", "n_intersected", "n_valid",
            "n_reject_p1_no_plane", "n_reject_p2_depth", "n_reject_p3_outside_hull",
            "n_reject_p4_grazing", "n_reject_p5_ambiguous", "n_reject_p6_occluded",
            "recovery_rate",
        ],
        inter_rows,
    )
    _write_rows_dynamic(
        out_dir / "recovery_quality.csv",
        [
            "seq", "metric", "n_obs", "n_tracks", "median", "mean", "p90", "rmse",
            "valid_rate", "recovery_rate",
        ],
        qual_rows,
    )
    _write_rows_dynamic(
        out_dir / "heldout_reprojection.csv",
        [
            "seq", "track_group", "n_heldout_obs", "median_px", "mean_px", "rmse_px",
            "p90_px", "inlier_1px_rate", "inlier_2px_rate", "inlier_3px_rate",
        ],
        reproj_rows,
    )
    _write_rows_dynamic(
        out_dir / "track_group_comparison.csv",
        [
            "seq", "track_group", "n_tracks", "n_obs", "median_reproj_px",
            "info_trace", "info_det", "cond_num",
        ],
        grp_rows,
    )
    _write_rows_dynamic(
        out_dir / "directional_information.csv",
        [
            "seq", "track_group", "info_rx", "info_ry", "info_rz",
            "info_tx", "info_ty", "info_tz", "min_eig", "max_eig", "cond_num",
            "effective_dof",
        ],
        info_rows,
    )
    _write_rows_dynamic(
        out_dir / "gradient_bias.csv",
        [
            "seq", "track_group", "grad_rx", "grad_ry", "grad_rz",
            "grad_tx", "grad_ty", "grad_tz", "grad_norm", "step_norm",
            "cos_to_gt_dir",
        ],
        grad_rows,
    )
    _write_rows_dynamic(
        out_dir / "jacobian_validation.csv",
        [
            "seq", "n_checked", "max_abs_err", "median_abs_err", "max_rel_err",
            "fd_step", "pass_tol_1e6",
        ],
        jac_rows,
    )

    macro_micro: dict[str, Any] = {}
    if inter_rows:
        for subset_name, seqs in SUBSETS.items():
            sub_set = set(seqs)
            sub_rows = [r for r in inter_rows if str(r.get("seq")) in sub_set]
            if not sub_rows:
                continue
            macro_micro[subset_name] = macro_micro_stats(
                sub_rows, "n_valid", "n_candidates", rate_key="recovery_rate"
            )

    jac_check: dict[str, Any] = {}
    if jac_rows:
        errs = [safe_float(r.get("max_abs_err")) for r in jac_rows]
        errs_f = [e for e in errs if e is not None]
        jac_check = {
            "n_rows": len(jac_rows),
            "max_abs_err_overall": max(errs_f) if errs_f else None,
            "all_below_1e6": bool(errs_f and max(errs_f) < 1e-6),
        }

    return {
        "row_counts": {
            "plane_intersection_summary": len(inter_rows),
            "recovery_quality": len(qual_rows),
            "heldout_reprojection": len(reproj_rows),
            "track_group_comparison": len(grp_rows),
            "directional_information": len(info_rows),
            "gradient_bias": len(grad_rows),
            "jacobian_validation": len(jac_rows),
        },
        "macro_micro_recovery": macro_micro,
        "jacobian_validation_summary": jac_check,
    }


# ---------------------------------------------------------------------------
# Part C Integration (DT Frame Budget Scaling & Statistics)
# ---------------------------------------------------------------------------
def _normalize_dt_per_seq_rows(ckpts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seq in sorted(ckpts.keys()):
        d = ckpts[seq]
        if isinstance(d.get("budgets"), dict):
            rm = d.get("runtime_memory") or {}
            par = d.get("f24_exp112_parity") or {}
            for bname, bobj in d["budgets"].items():
                if not isinstance(bobj, dict):
                    continue
                btype = str(bobj.get("budget_type", "uniform"))
                base_budget = str(bobj.get("budget_name", bname)).replace("_nested", "")
                sp = bobj.get("spacing") or {}
                ee = bobj.get("edge_extraction") or {}
                tm = bobj.get("timing") or {}
                for oiter, key in (("1", "I1"), ("2", "I2")):
                    io = bobj.get(key) or {}
                    ev = io.get("eval_after") or {}
                    par_i = (par.get(key) or {}) if base_budget == "F24" and btype == "uniform" else {}
                    rows.append({
                        "seq": seq,
                        "budget": base_budget,
                        "budget_raw": bname,
                        "sampling": btype,
                        "outer_iter": oiter,
                        "n_frames": bobj.get("n_valid_frames"),
                        "n_fids_requested": bobj.get("n_fids_requested"),
                        "target_count": bobj.get("target_count"),
                        "capped_by_seq_len": bobj.get("capped_by_seq_len"),
                        "n_active_pts": io.get("n_dt_active"),
                        "n_valid_active_frames": io.get("n_valid_active_frames"),
                        "t_cm": ev.get("t_cm"),
                        "r_deg": ev.get("r_deg"),
                        "tx_cm": ev.get("tx_cm"),
                        "ty_cm": ev.get("ty_cm"),
                        "tz_cm": ev.get("tz_cm"),
                        "rx_deg": ev.get("rx_deg"),
                        "ry_deg": ev.get("ry_deg"),
                        "rz_deg": ev.get("rz_deg"),
                        "t_lt_2": ev.get("t_lt_2"),
                        "t_lt_3": ev.get("t_lt_3"),
                        "t_lt_5": ev.get("t_lt_5"),
                        "t_lt_10": ev.get("t_lt_10"),
                        "r_lt_01": ev.get("r_lt_01"),
                        "r_lt_02": ev.get("r_lt_02"),
                        "joint_ok": ev.get("joint_ok"),
                        "hard_discard": int(bool(io.get("is_hard_discard"))),
                        "accepted": int(bool(io.get("accepted"))),
                        "opt_success": int(bool(io.get("opt_success"))),
                        "opt_status": io.get("opt_status"),
                        "nfev": io.get("nfev"),
                        "njev": io.get("njev"),
                        "nfev_equiv": io.get("nfev_equiv"),
                        "optimality": io.get("optimality"),
                        "cost_before": io.get("cost_before"),
                        "cost_after": io.get("cost_after"),
                        "cost_drop_prop": io.get("cost_drop_prop"),
                        "med_dt_px": io.get("med_dt_px"),
                        "p90_dt_px": io.get("p90_dt_px"),
                        "oob_ratio": io.get("oob_ratio"),
                        "i1_i2_active_jaccard": bobj.get("i1_i2_active_jaccard"),
                        "fid_004234_in_budget": bobj.get("fid_004234_in_budget"),
                        "fid_004234_valid": bobj.get("fid_004234_valid"),
                        "temporal_spacing_s": sp.get("temporal_spacing_s"),
                        "spatial_spacing_m": sp.get("spatial_spacing_m"),
                        "n_pts_extracted_total": ee.get("n_pts_extracted_total"),
                        "wall_s": bobj.get("dt_opt_i1_s") if oiter == "1" else bobj.get("dt_opt_total_s"),
                        "dt_opt_iter_s": io.get("dt_opt_s"),
                        "est_standalone_s": tm.get("est_standalone_s"),
                        "cold_preprocess_s": rm.get("cold_preprocess_s"),
                        "peak_rss_mib": rm.get("peak_rss_mib"),
                        "exp112_abs_diff_t_cm": par_i.get("abs_diff_t_cm"),
                        "exp112_abs_diff_r_deg": par_i.get("abs_diff_r_deg"),
                        "exp112_diff_n_dt": par_i.get("diff_n_dt"),
                        "status": "ok" if not io.get("skipped_insufficient") else "skipped",
                    })
        else:
            extracted = _extract_row_list(
                d,
                ("dt_scaling_per_seq", "scaling_rows", "results", "budget_results"),
                seq,
            )
            rows.extend(extracted)
    return rows


def _extract_native_frame_inventory(ckpts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seq in sorted(ckpts.keys()):
        d = ckpts[seq]
        if not isinstance(d.get("budgets"), dict):
            continue
        bi = d.get("bounds_info") or {}
        n_tot = bi.get("n_total_frames")
        rm = d.get("runtime_memory") or {}
        for bname, bobj in d["budgets"].items():
            if not isinstance(bobj, dict):
                continue
            sp = bobj.get("spacing") or {}
            ee = bobj.get("edge_extraction") or {}
            mvl = bobj.get("margin_vs_legacy") or {}
            fids = bobj.get("fids") or []
            fids_sig = ",".join(str(x) for x in fids[:6]) + (f"...({len(fids)})" if len(fids) > 6 else "")
            nv = bobj.get("n_valid_frames")
            rows.append({
                "seq": seq,
                "budget": str(bobj.get("budget_name", bname)).replace("_nested", ""),
                "budget_raw": bname,
                "sampling": bobj.get("budget_type", "uniform"),
                "n_total_frames": n_tot,
                "target_count": bobj.get("target_count"),
                "capped_by_seq_len": bobj.get("capped_by_seq_len"),
                "n_selected_frames": bobj.get("n_fids_requested"),
                "n_valid_frames": nv,
                "n_skipped_frames": bobj.get("n_skipped_frames"),
                "pool_coverage": (float(nv) / float(n_tot)) if (nv is not None and n_tot) else None,
                "n_pts_total": ee.get("n_pts_extracted_total"),
                "n_pts_per_frame_med": ee.get("n_pts_per_frame_med"),
                "ang_kept_ratio": ee.get("ang_kept_ratio"),
                "active_i1": (bobj.get("I1") or {}).get("n_dt_active"),
                "active_i2": (bobj.get("I2") or {}).get("n_dt_active"),
                "temporal_span_s": sp.get("temporal_span_s"),
                "temporal_spacing_s": sp.get("temporal_spacing_s"),
                "path_length_m": sp.get("path_length_m"),
                "spatial_spacing_m": sp.get("spatial_spacing_m"),
                "margin_head_count": bi.get("margin_head_count"),
                "margin_tail_count": bi.get("margin_tail_count"),
                "n_margin_valid_frames": mvl.get("n_margin_valid_frames"),
                "n_cache_reused": rm.get("n_cache_reused"),
                "fid_004234_in_budget": bobj.get("fid_004234_in_budget"),
                "fids_hash": fids_sig,
            })
    return rows


def _extract_native_critical_rows(ckpts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    crit_set = {"01", "02", "04", "08", "10"}
    for seq in sorted(ckpts.keys()):
        if seq not in crit_set:
            continue
        d = ckpts[seq]
        if not isinstance(d.get("budgets"), dict):
            continue
        for bname, bobj in d["budgets"].items():
            if not isinstance(bobj, dict):
                continue
            btype = str(bobj.get("budget_type", "uniform"))
            base_budget = str(bobj.get("budget_name", bname)).replace("_nested", "")
            fd_c3 = ((bobj.get("failure_diag") or {}).get("at_X_C3")) or {}
            fd_gt = ((bobj.get("failure_diag") or {}).get("at_X_GT")) or {}
            f_c3 = fd_c3.get("frames") or []
            f_gt = fd_gt.get("frames") or []
            top_c3 = max(f_c3, key=lambda x: abs(float(x.get("lin_infl_ty_cm") or 0.0))) if f_c3 else {}
            fid4234_c3 = next((x for x in f_c3 if x.get("is_fid_004234")), {})
            fid4234_gt = next((x for x in f_gt if x.get("is_fid_004234")), {})
            for oiter, key in (("1", "I1"), ("2", "I2")):
                io = bobj.get(key) or {}
                ev = io.get("eval_after") or {}
                rows.append({
                    "seq": seq,
                    "budget": base_budget,
                    "sampling": btype,
                    "outer_iter": oiter,
                    "t_cm": ev.get("t_cm"),
                    "r_deg": ev.get("r_deg"),
                    "tx_cm": ev.get("tx_cm"),
                    "ty_cm": ev.get("ty_cm"),
                    "tz_cm": ev.get("tz_cm"),
                    "rx_deg": ev.get("rx_deg"),
                    "ry_deg": ev.get("ry_deg"),
                    "rz_deg": ev.get("rz_deg"),
                    "t_lt_5": ev.get("t_lt_5"),
                    "r_lt_02": ev.get("r_lt_02"),
                    "joint_ok": ev.get("joint_ok"),
                    "n_frames": bobj.get("n_valid_frames"),
                    "n_active_pts": io.get("n_dt_active"),
                    "i1_i2_active_jaccard": bobj.get("i1_i2_active_jaccard"),
                    "fid_004234_in_budget": bobj.get("fid_004234_in_budget"),
                    "H_yy_total_c3": fd_c3.get("H_yy_total"),
                    "g_y_total_c3": fd_c3.get("g_y_total"),
                    "gn_step_ty_cm_c3": fd_c3.get("gn_step_ty_cm"),
                    "top_frame_fid_c3": top_c3.get("fid"),
                    "top_frame_H_yy_share_c3": top_c3.get("H_yy_share"),
                    "top_frame_gy_abs_share_c3": top_c3.get("g_y_abs_share"),
                    "top_frame_lin_infl_ty_cm_c3": top_c3.get("lin_infl_ty_cm"),
                    "fid4234_H_yy_share_c3": fid4234_c3.get("H_yy_share"),
                    "fid4234_gy_abs_share_c3": fid4234_c3.get("g_y_abs_share"),
                    "fid4234_lin_infl_ty_cm_c3": fid4234_c3.get("lin_infl_ty_cm"),
                    "fid4234_infl_rank_c3": fid4234_c3.get("infl_rank"),
                    "fid4234_H_yy_share_gt": fid4234_gt.get("H_yy_share"),
                    "fid4234_gy_abs_share_gt": fid4234_gt.get("g_y_abs_share"),
                    "fid4234_lin_infl_ty_cm_gt": fid4234_gt.get("lin_infl_ty_cm"),
                    "gn_step_ty_cm_gt": fd_gt.get("gn_step_ty_cm"),
                })
    return rows


def _extract_metric_by_seq(
    rows: list[dict[str, Any]],
    metric: str,
    seqs: tuple[str, ...],
) -> dict[str, float]:
    seq_set = set(seqs)
    out: dict[str, float] = {}
    for r in rows:
        s = str(r.get("seq", ""))
        if s not in seq_set:
            continue
        v = safe_float(r.get(metric))
        if v is not None:
            out[s] = v
    return out


def _filter_dt_rows(
    rows: list[dict[str, Any]],
    *,
    budget: str | None = None,
    sampling: str | None = None,
    outer_iter: int | str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        if budget is not None and str(r.get("budget", "")) != str(budget):
            continue
        if sampling is not None:
            sv = str(r.get("sampling", r.get("mode", "")))
            if sv and sv != str(sampling):
                continue
        if outer_iter is not None:
            iv = r.get("outer_iter", r.get("iter", ""))
            if str(iv) != str(outer_iter):
                continue
        out.append(r)
    return out


def _build_dt_scaling_summary(per_seq_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    if not per_seq_rows:
        return summary_rows

    # Group distinct (budget, sampling, outer_iter) keys
    combos: list[tuple[str, str, str]] = sorted(
        {
            (
                str(r.get("budget", "")),
                str(r.get("sampling", r.get("mode", "uniform"))),
                str(r.get("outer_iter", r.get("iter", ""))),
            )
            for r in per_seq_rows
            if r.get("budget") is not None
        }
    )
    for budget, sampling, oiter in combos:
        grp = [
            r
            for r in per_seq_rows
            if str(r.get("budget", "")) == budget
            and str(r.get("sampling", r.get("mode", "uniform"))) == sampling
            and str(r.get("outer_iter", r.get("iter", ""))) == oiter
        ]
        for subset_name, seqs in SUBSETS.items():
            t_map = _extract_metric_by_seq(grp, "t_cm", seqs)
            r_map = _extract_metric_by_seq(grp, "r_deg", seqs)
            if not t_map and not r_map:
                continue
            t_st = summarize_values(t_map.values())
            r_st = summarize_values(r_map.values())
            t_loso = leave_one_sequence_out(t_map)
            r_loso = leave_one_sequence_out(r_map)
            t5_map = _extract_metric_by_seq(grp, "t_lt_5", seqs)
            j_map = _extract_metric_by_seq(grp, "joint_ok", seqs)
            t2_map = _extract_metric_by_seq(grp, "t_lt_2", seqs)
            t3_map = _extract_metric_by_seq(grp, "t_lt_3", seqs)
            t10_map = _extract_metric_by_seq(grp, "t_lt_10", seqs)
            r01_map = _extract_metric_by_seq(grp, "r_lt_01", seqs)
            r02_map = _extract_metric_by_seq(grp, "r_lt_02", seqs)
            hd_map = _extract_metric_by_seq(grp, "hard_discard", seqs)
            rt_map = _extract_metric_by_seq(grp, "wall_s", seqs)
            act_map = _extract_metric_by_seq(grp, "n_active_pts", seqs)
            nf_map = _extract_metric_by_seq(grp, "n_frames", seqs)
            summary_rows.append(
                {
                    "subset": subset_name,
                    "budget": budget,
                    "sampling": sampling,
                    "outer_iter": oiter,
                    "n_seqs": max(t_st["n"], r_st["n"]),
                    "t_cm_mean": t_st["mean"],
                    "t_cm_median": t_st["median"],
                    "t_cm_rmse": t_st["rmse"],
                    "t_cm_max": t_st["max"],
                    "t_cm_ci95_lo": t_st["ci95_lo"],
                    "t_cm_ci95_hi": t_st["ci95_hi"],
                    "t_cm_loso_min": t_loso["loso_min_mean"],
                    "t_cm_loso_max": t_loso["loso_max_mean"],
                    "t_cm_loso_seq": t_loso["most_influential_seq"],
                    "r_deg_mean": r_st["mean"],
                    "r_deg_median": r_st["median"],
                    "r_deg_rmse": r_st["rmse"],
                    "r_deg_max": r_st["max"],
                    "r_deg_ci95_lo": r_st["ci95_lo"],
                    "r_deg_ci95_hi": r_st["ci95_hi"],
                    "r_deg_loso_min": r_loso["loso_min_mean"],
                    "r_deg_loso_max": r_loso["loso_max_mean"],
                    "r_deg_loso_seq": r_loso["most_influential_seq"],
                    "t_lt_2_count": int(sum(t2_map.values())) if t2_map else None,
                    "t_lt_3_count": int(sum(t3_map.values())) if t3_map else None,
                    "t_lt_5_count": int(sum(t5_map.values())) if t5_map else None,
                    "t_lt_10_count": int(sum(t10_map.values())) if t10_map else None,
                    "r_lt_01_count": int(sum(r01_map.values())) if r01_map else None,
                    "r_lt_02_count": int(sum(r02_map.values())) if r02_map else None,
                    "joint_ok_count": int(sum(j_map.values())) if j_map else None,
                    "hard_discard_count": int(sum(hd_map.values())) if hd_map else None,
                    "mean_wall_s": float(np.mean(list(rt_map.values()))) if rt_map else None,
                    "sum_wall_s": float(sum(rt_map.values())) if rt_map else None,
                    "mean_active_pts": float(np.mean(list(act_map.values()))) if act_map else None,
                    "mean_n_frames": float(np.mean(list(nf_map.values()))) if nf_map else None,
                }
            )
    return summary_rows


def _build_paired_dt_stats(per_seq_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each budget vs F24 baseline and consecutive budgets, with Holm correction."""
    out: list[dict[str, Any]] = []
    if not per_seq_rows:
        return out

    samplings = sorted({str(r.get("sampling", r.get("mode", "uniform"))) for r in per_seq_rows})
    oiters = sorted({str(r.get("outer_iter", r.get("iter", ""))) for r in per_seq_rows})

    for sampling in samplings:
        for oiter in oiters:
            sub = [
                r
                for r in per_seq_rows
                if str(r.get("sampling", r.get("mode", "uniform"))) == sampling
                and str(r.get("outer_iter", r.get("iter", ""))) == oiter
            ]
            avail_budgets = [b for b in DT_BUDGETS if any(str(r.get("budget", "")) == b for r in sub)]
            pairs: list[tuple[str, str, str]] = []
            if "F24" in avail_budgets:
                for b in avail_budgets:
                    if b != "F24":
                        pairs.append((f"{b}_vs_F24", b, "F24"))
            for b_prev, b_next in zip(avail_budgets[:-1], avail_budgets[1:]):
                name = f"{b_next}_vs_{b_prev}"
                if not any(p[0] == name for p in pairs):
                    pairs.append((name, b_next, b_prev))

            for subset_name, seqs in SUBSETS.items():
                for metric, lower_better in (("t_cm", True), ("r_deg", True)):
                    fam_rows: list[dict[str, Any]] = []
                    for comp_name, b_a, b_b in pairs:
                        rows_a = [r for r in sub if str(r.get("budget", "")) == b_a]
                        rows_b = [r for r in sub if str(r.get("budget", "")) == b_b]
                        map_a = _extract_metric_by_seq(rows_a, metric, seqs)
                        map_b = _extract_metric_by_seq(rows_b, metric, seqs)
                        pc = paired_comparison(map_a, map_b, lower_is_better=lower_better)
                        if pc["n_pairs"] == 0:
                            continue
                        fam_rows.append(
                            {
                                "subset": subset_name,
                                "sampling": sampling,
                                "outer_iter": oiter,
                                "metric": metric,
                                "comparison": comp_name,
                                "budget_a": b_a,
                                "budget_b": b_b,
                                **pc,
                                "holm_p": None,
                            }
                        )
                    adj = holm_adjust([r["wilcoxon_p"] for r in fam_rows])
                    for r, ap in zip(fam_rows, adj):
                        r["holm_p"] = ap
                    out.extend(fam_rows)
    return out


def _build_outer_iter_comparison(per_seq_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare outer_iter=2 vs outer_iter=1 for each (budget, sampling, subset)."""
    out: list[dict[str, Any]] = []
    if not per_seq_rows:
        return out
    combos = sorted(
        {
            (str(r.get("budget", "")), str(r.get("sampling", r.get("mode", "uniform"))))
            for r in per_seq_rows
            if r.get("budget") is not None
        }
    )
    for budget, sampling in combos:
        r1 = [
            r
            for r in per_seq_rows
            if str(r.get("budget", "")) == budget
            and str(r.get("sampling", r.get("mode", "uniform"))) == sampling
            and str(r.get("outer_iter", r.get("iter", ""))) == "1"
        ]
        r2 = [
            r
            for r in per_seq_rows
            if str(r.get("budget", "")) == budget
            and str(r.get("sampling", r.get("mode", "uniform"))) == sampling
            and str(r.get("outer_iter", r.get("iter", ""))) == "2"
        ]
        if not r1 or not r2:
            continue
        for subset_name, seqs in SUBSETS.items():
            for metric in ("t_cm", "r_deg"):
                pc = paired_comparison(
                    _extract_metric_by_seq(r2, metric, seqs),
                    _extract_metric_by_seq(r1, metric, seqs),
                    lower_is_better=True,
                )
                if pc["n_pairs"] == 0:
                    continue
                out.append(
                    {
                        "subset": subset_name,
                        "budget": budget,
                        "sampling": sampling,
                        "metric": metric,
                        "comparison": "I2_vs_I1",
                        **pc,
                        "holm_p": None,
                    }
                )
    # Apply Holm across this family
    adj = holm_adjust([r["wilcoxon_p"] for r in out])
    for r, ap in zip(out, adj):
        r["holm_p"] = ap
    return out


def _build_nested_comparison(per_seq_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare nested vs legacy/uniform sampling where both exist."""
    out: list[dict[str, Any]] = []
    if not per_seq_rows:
        return out
    samplings = sorted({str(r.get("sampling", r.get("mode", ""))) for r in per_seq_rows if r.get("sampling") or r.get("mode")})
    nested_names = [s for s in samplings if "nest" in s.lower()]
    base_names = [s for s in samplings if "nest" not in s.lower()]
    if not nested_names or not base_names:
        return out
    for n_mode in nested_names:
        for b_mode in base_names:
            for budget in DT_BUDGETS:
                for oiter in ("1", "2"):
                    rn = [
                        r
                        for r in per_seq_rows
                        if str(r.get("budget", "")) == budget
                        and str(r.get("sampling", r.get("mode", ""))) == n_mode
                        and str(r.get("outer_iter", r.get("iter", ""))) == oiter
                    ]
                    rb = [
                        r
                        for r in per_seq_rows
                        if str(r.get("budget", "")) == budget
                        and str(r.get("sampling", r.get("mode", ""))) == b_mode
                        and str(r.get("outer_iter", r.get("iter", ""))) == oiter
                    ]
                    if not rn or not rb:
                        continue
                    for subset_name, seqs in SUBSETS.items():
                        for metric in ("t_cm", "r_deg"):
                            pc = paired_comparison(
                                _extract_metric_by_seq(rn, metric, seqs),
                                _extract_metric_by_seq(rb, metric, seqs),
                                lower_is_better=True,
                            )
                            if pc["n_pairs"] == 0:
                                continue
                            out.append(
                                {
                                    "subset": subset_name,
                                    "budget": budget,
                                    "outer_iter": oiter,
                                    "sampling_a": n_mode,
                                    "sampling_b": b_mode,
                                    "metric": metric,
                                    "comparison": f"{n_mode}_vs_{b_mode}",
                                    **pc,
                                    "holm_p": None,
                                }
                            )
    adj = holm_adjust([r["wilcoxon_p"] for r in out])
    for r, ap in zip(out, adj):
        r["holm_p"] = ap
    return out


def integrate_part_c(
    ckpts: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    frame_rows: list[dict[str, Any]] = []
    per_seq_rows = _normalize_dt_per_seq_rows(ckpts)
    crit_rows: list[dict[str, Any]] = []
    outer_rows_raw: list[dict[str, Any]] = []
    nested_rows_raw: list[dict[str, Any]] = []

    frame_rows = _extract_native_frame_inventory(ckpts)
    crit_rows = _extract_native_critical_rows(ckpts)
    for seq in sorted(ckpts.keys()):
        d = ckpts[seq]
        if not isinstance(d.get("budgets"), dict):
            frame_rows.extend(_extract_row_list(d, ("frame_inventory", "frames"), seq))
            crit_rows.extend(_extract_row_list(d, ("critical_sequence_analysis",), seq))
        outer_rows_raw.extend(_extract_row_list(d, ("outer_iteration_comparison",), seq))
        nested_rows_raw.extend(_extract_row_list(d, ("nested_sampling_comparison",), seq))

    summary_rows = _build_dt_scaling_summary(per_seq_rows)
    paired_rows = _build_paired_dt_stats(per_seq_rows)
    outer_rows = outer_rows_raw if outer_rows_raw else _build_outer_iter_comparison(per_seq_rows)
    nested_rows = nested_rows_raw if nested_rows_raw else _build_nested_comparison(per_seq_rows)

    if not crit_rows and per_seq_rows:
        for r in per_seq_rows:
            if str(r.get("seq", "")) in CRITICAL_SEQS:
                crit_rows.append(dict(r))

    _write_rows_dynamic(
        out_dir / "frame_inventory.csv",
        [
            "seq", "budget", "sampling", "n_total_frames", "n_selected_frames",
            "n_valid_frames", "n_pts_total", "fids_hash",
        ],
        frame_rows,
    )
    _write_rows_dynamic(
        out_dir / "dt_scaling_per_seq.csv",
        [
            "seq", "budget", "sampling", "outer_iter", "n_frames", "n_active_pts",
            "t_cm", "r_deg", "tx_cm", "ty_cm", "tz_cm", "rx_deg", "ry_deg", "rz_deg",
            "t_lt_2", "t_lt_3", "t_lt_5", "t_lt_10", "r_lt_01", "r_lt_02", "joint_ok",
            "wall_s", "status",
        ],
        per_seq_rows,
    )
    _write_rows_dynamic(
        out_dir / "dt_scaling_summary.csv",
        [
            "subset", "budget", "sampling", "outer_iter", "n_seqs",
            "t_cm_mean", "t_cm_median", "t_cm_rmse", "t_cm_max",
            "t_cm_ci95_lo", "t_cm_ci95_hi", "t_cm_loso_min", "t_cm_loso_max", "t_cm_loso_seq",
            "r_deg_mean", "r_deg_median", "r_deg_rmse", "r_deg_max",
            "r_deg_ci95_lo", "r_deg_ci95_hi", "r_deg_loso_min", "r_deg_loso_max", "r_deg_loso_seq",
            "t_lt_2_count", "t_lt_3_count", "t_lt_5_count",
            "r_lt_01_count", "r_lt_02_count", "joint_ok_count",
        ],
        summary_rows,
    )
    _write_rows_dynamic(
        out_dir / "outer_iteration_comparison.csv",
        [
            "subset", "budget", "sampling", "metric", "comparison", "n_pairs",
            "mean_a", "mean_b", "diff_mean", "diff_median", "diff_rmse", "diff_max",
            "diff_ci95_lo", "diff_ci95_hi", "improved", "degraded", "tied",
            "wilcoxon_p", "holm_p", "loso_min_mean", "loso_max_mean",
            "loso_most_influential_seq", "loso_max_abs_delta_mean",
        ],
        outer_rows,
    )
    _write_rows_dynamic(
        out_dir / "nested_sampling_comparison.csv",
        [
            "subset", "budget", "outer_iter", "sampling_a", "sampling_b", "metric",
            "comparison", "n_pairs", "mean_a", "mean_b", "diff_mean", "diff_median",
            "diff_rmse", "diff_max", "diff_ci95_lo", "diff_ci95_hi",
            "improved", "degraded", "tied", "wilcoxon_p", "holm_p",
            "loso_min_mean", "loso_max_mean", "loso_most_influential_seq", "loso_max_abs_delta_mean",
        ],
        nested_rows,
    )
    _write_rows_dynamic(
        out_dir / "critical_sequence_analysis.csv",
        [
            "seq", "budget", "sampling", "outer_iter", "t_cm", "r_deg",
            "tx_cm", "ty_cm", "tz_cm", "rx_deg", "ry_deg", "rz_deg",
            "t_lt_5", "joint_ok", "n_frames", "n_active_pts",
        ],
        crit_rows,
    )
    _write_rows_dynamic(
        out_dir / "paired_statistics.csv",
        [
            "subset", "sampling", "outer_iter", "metric", "comparison",
            "budget_a", "budget_b", "n_pairs", "seqs", "mean_a", "mean_b",
            "median_a", "median_b", "diff_mean", "diff_median", "diff_rmse",
            "diff_max", "diff_min", "diff_ci95_lo", "diff_ci95_hi",
            "improved", "degraded", "tied", "wilcoxon_p", "holm_p",
            "loso_min_mean", "loso_max_mean", "loso_most_influential_seq",
            "loso_max_abs_delta_mean",
        ],
        paired_rows,
    )

    return {
        "row_counts": {
            "frame_inventory": len(frame_rows),
            "dt_scaling_per_seq": len(per_seq_rows),
            "dt_scaling_summary": len(summary_rows),
            "outer_iteration_comparison": len(outer_rows),
            "nested_sampling_comparison": len(nested_rows),
            "critical_sequence_analysis": len(crit_rows),
            "paired_statistics": len(paired_rows),
        },
        "exp112_reference": {
            "I1": EXP112_REF_MEAN_I1,
            "I2": EXP112_REF_MEAN_I2,
        },
    }


# ---------------------------------------------------------------------------
# Input Manifest & Orchestration
# ---------------------------------------------------------------------------
def build_input_manifest(cache_dir: Path, seqs: tuple[str, ...]) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    for seq in seqs:
        sparse_dir = get_colmap_sparse_dir(seq)
        entries[seq] = {
            "colmap_db": file_stat_sig(get_colmap_db_path(seq)),
            "colmap_cameras_bin": file_stat_sig(sparse_dir / "cameras.bin"),
            "colmap_images_bin": file_stat_sig(sparse_dir / "images.bin"),
            "colmap_points3d_bin": file_stat_sig(sparse_dir / "points3D.bin"),
            "ckpt_part_a": file_stat_sig(cache_dir / "part_a" / f"seq_{seq}.json"),
            "ckpt_part_b": file_stat_sig(cache_dir / "part_b" / f"seq_{seq}.json"),
            "ckpt_part_c": file_stat_sig(cache_dir / "part_c" / f"seq_{seq}.json"),
        }
    return {
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cache_dir": str(cache_dir),
        "sequences": list(seqs),
        "inputs": entries,
    }


def integrate_all(
    *,
    cache_dir: Path = EXP113_CACHE,
    out_dir: Path = OUT_DIR,
    seqs: tuple[str, ...] = ALL_SEQS,
) -> dict[str, Any]:
    """Run full integration across Part A, Part B, Part C checkpoints."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    part_a_dir = out_dir / "part_a_sfm_survival"
    part_b_dir = out_dir / "part_b_plane_recovery"
    part_c_dir = out_dir / "part_c_dt_scaling"
    for d in (out_dir, part_a_dir, part_b_dir, part_c_dir):
        d.mkdir(parents=True, exist_ok=True)

    ckpts_a, meta_a = _load_part_checkpoints(cache_dir, "part_a", seqs)
    ckpts_b, meta_b = _load_part_checkpoints(cache_dir, "part_b", seqs)
    ckpts_c, meta_c = _load_part_checkpoints(cache_dir, "part_c", seqs)

    sum_a = integrate_part_a(ckpts_a, part_a_dir)
    sum_b = integrate_part_b(ckpts_b, part_b_dir, cache_dir=cache_dir)
    sum_c = integrate_part_c(ckpts_c, part_c_dir)

    part_statuses = {
        "part_a": meta_a["status"],
        "part_b": meta_b["status"],
        "part_c": meta_c["status"],
    }
    if all(v == "complete" for v in part_statuses.values()):
        overall_status = "complete"
    elif any(v in ("complete", "partial") for v in part_statuses.values()):
        overall_status = "partial"
    else:
        overall_status = "missing"

    runtime_by_part: dict[str, Any] = {}
    for pname, ckpts in (("part_a", ckpts_a), ("part_b", ckpts_b), ("part_c", ckpts_c)):
        per_seq_t = {s: _extract_timing(d) for s, d in sorted(ckpts.items())}
        walls = [t["wall_s"] for t in per_seq_t.values() if t["wall_s"] is not None]
        rss_vals = [t["peak_rss_mib"] for t in per_seq_t.values() if t["peak_rss_mib"] is not None]
        runtime_by_part[pname] = {
            "n_seqs_reported": len(per_seq_t),
            "sum_wall_s": float(sum(walls)) if walls else None,
            "max_wall_s": float(max(walls)) if walls else None,
            "max_peak_rss_mib": float(max(rss_vals)) if rss_vals else None,
            "per_seq": per_seq_t,
        }

    integ_wall_s = time.perf_counter() - t0
    config_payload = {
        **get_config_dict(),
        "config_hash": CONFIG_HASH,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "subsets": {k: list(v) for k, v in SUBSETS.items()},
        "critical_seqs": list(CRITICAL_SEQS),
        "tie_tol": TIE_TOL,
    }
    runtime_payload = {
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "integrator_wall_s": round(integ_wall_s, 4),
        "integrator_peak_rss_mib": round(peak_rss_mib(), 2),
        "parts": runtime_by_part,
    }
    manifest_payload = build_input_manifest(cache_dir, seqs)
    summary_payload = {
        "experiment": "SPADE-EXP-113",
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "part_statuses": part_statuses,
        "cache_dir": str(cache_dir),
        "out_dir": str(out_dir),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n_resamples": BOOTSTRAP_RESAMPLES},
        "part_a": {**meta_a, **sum_a},
        "part_b": {**meta_b, **sum_b},
        "part_c": {**meta_c, **sum_c},
        "outputs": {
            "part_a_sfm_survival": list(PART_A_FILES),
            "part_b_plane_recovery": list(PART_B_FILES),
            "part_c_dt_scaling": list(PART_C_FILES),
            "common": [
                "exp113_summary.json",
                "runtime_summary.json",
                "input_manifest.json",
                "config.json",
            ],
        },
        "no_plots_or_pdfs": True,
    }

    write_json(out_dir / "config.json", config_payload)
    write_json(out_dir / "runtime_summary.json", runtime_payload)
    write_json(out_dir / "input_manifest.json", manifest_payload)
    write_json(out_dir / "exp113_summary.json", summary_payload)
    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SPADE-EXP-113 Agent E integrator & stats engine")
    ap.add_argument("--cache-dir", type=Path, default=EXP113_CACHE, help="EXP113 checkpoint cache directory")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for CSV/JSON reports")
    ap.add_argument("--seqs", type=str, default="", help="Optional comma-separated sequences (default: All_11)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seqs = tuple(s.strip() for s in args.seqs.split(",") if s.strip()) if args.seqs else ALL_SEQS
    summary = integrate_all(cache_dir=args.cache_dir, out_dir=args.out_dir, seqs=seqs)
    print(
        json.dumps(
            {
                "overall_status": summary["overall_status"],
                "part_statuses": summary["part_statuses"],
                "out_dir": summary["out_dir"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
