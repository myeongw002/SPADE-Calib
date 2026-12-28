#!/usr/bin/env python3
"""SPADE-EXP-110 Analysis Agent 1: Accuracy, Statistics, Carryover, Runtime & DT6 Audit.

Strictly read-only on src/, runner/matcher scripts, and raw CSVs.
Writes:
  results/exp110_plane_correspondence_20261228/analysis_accuracy.json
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

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import CACHE_DIR, METHODS, OUT_DIR, SUBSETS, TIE_R_DEG, TIE_T_CM
from exp110_evaluation import (
    PAIRED_COMPARISONS,
    compute_overall_table,
    compute_paired_comparisons,
)
from exp110_runtime import atomic_write_json

SHORT_METHOD = {
    "M0_LEGACY": "M0",
    "M1_GATE_FIRST": "M1",
    "M2_MIN_PERP": "M2",
    "M3_FINITE_PATCH": "M3",
    "M4_OBS_RAY": "M4",
}

FOCUS_CARRYOVER_KEYS: list[tuple[str, str]] = [
    ("01", "E2_PGO_WIN"),
    ("02", "E2_PGO_WIN"),
    ("03", "E2_PGO_WIN"),
    ("04", "E2_PGO_WIN"),
    ("04", "E3_PGO_SEG"),
    ("06", "E2_PGO_WIN"),
    ("07", "E2_PGO_WIN"),
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _row_order_key(r: dict[str, Any]) -> tuple[int, str, int]:
    cond_rank = 0 if r["cond"] == "E2_PGO_WIN" else 1
    m_rank = METHODS.index(r["method"]) if r["method"] in METHODS else 99
    return (cond_rank, str(r["seq"]), m_rank)


def build_table3_surface(calib_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Per-sequence E2_PGO_WIN + 04 E3_PGO_SEG Surface C3 results."""
    rows: list[dict[str, Any]] = []
    for r in sorted(calib_rows, key=_row_order_key):
        rows.append({
            "seq": r["seq"],
            "cond": r["cond"],
            "method": r["method"],
            "short_method": SHORT_METHOD[r["method"]],
            "n_win_active": int(r["n_win_active"]),
            "n_clusters": int(r["n_clusters"]),
            "he_t_cm": float(r["he_t_cm"]),
            "he_r_deg": float(r["he_r_deg"]),
            "pre_t_cm": float(r["pre_t_cm"]),
            "pre_r_deg": float(r["pre_r_deg"]),
            "c3_t_cm": float(r["c3_t_cm"]),
            "c3_r_deg": float(r["c3_r_deg"]),
            "c3_tx_cm": float(r["c3_tx_cm"]),
            "c3_ty_cm": float(r["c3_ty_cm"]),
            "c3_tz_cm": float(r["c3_tz_cm"]),
            "c3_status": r["c3_status"],
            "c3_deg": int(r["c3_deg"]),
            "c3_obs_dim": int(r["c3_obs_dim"]),
            "c3_n_final": int(r["c3_n_final"]),
        })
    return rows


def build_table4_dt6(calib_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Per-sequence E2_PGO_WIN + 04 E3_PGO_SEG Final DT6 results."""
    rows: list[dict[str, Any]] = []
    for r in sorted(calib_rows, key=_row_order_key):
        rows.append({
            "seq": r["seq"],
            "cond": r["cond"],
            "method": r["method"],
            "short_method": SHORT_METHOD[r["method"]],
            "dt_t_cm": float(r["dt_t_cm"]),
            "dt_r_deg": float(r["dt_r_deg"]),
            "dt_tx_cm": float(r["dt_tx_cm"]),
            "dt_ty_cm": float(r["dt_ty_cm"]),
            "dt_tz_cm": float(r["dt_tz_cm"]),
            "joint_ok": int(r["joint_ok"]),
            "dt_n": int(r["dt_n"]),
            "dt_med_px": float(r["dt_med_px"]),
            "dt_oob_ratio": float(r["dt_oob_ratio"]),
            "dt_opt_success": int(r["dt_opt_success"]),
            "dt_opt_status": int(r["dt_opt_status"]) if r["dt_opt_status"] != "" else None,
            "dt_hard_discard": int(r["dt_hard_discard"]),
            "dt_nfev": int(r["dt_nfev"]),
        })
    return rows


def build_table5_overall(
    calib_e2: list[dict[str, str]],
    meta_overall: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute overall summary for BOTH Surface C3 and Final DT6 across all 4 subsets."""
    # 1) Cross-verify compute_overall_table vs runner_meta.json["overall_table"]
    # Cast c3_deg to int because exp110_evaluation.compute_overall_table uses bool(r.get("c3_deg", 0)),
    # where string "0" from csv.DictReader would evaluate as True.
    calib_e2_typed = [{**r, "c3_deg": int(r["c3_deg"])} for r in calib_e2]
    recomp = compute_overall_table(calib_e2_typed, subsets=SUBSETS, methods=METHODS)
    meta_idx = {(r["subset"], r["method"]): r for r in meta_overall}
    mismatches: list[str] = []
    for row in recomp:
        key = (row["subset"], row["method"])
        mr = meta_idx.get(key)
        if mr is None:
            mismatches.append(f"Missing in runner_meta: {key}")
            continue
        for k, v in row.items():
            mv = mr.get(k)
            if isinstance(v, float):
                if abs(v - float(mv)) > 1e-6:
                    mismatches.append(f"{key}.{k}: recomp={v} vs meta={mv}")
            elif v != mv:
                mismatches.append(f"{key}.{k}: recomp={v} vs meta={mv}")

    # 2) Build full dual-stage (Surface C3 & Final DT6) rows with threshold counts for BOTH
    full_rows: list[dict[str, Any]] = []
    for sub_name, seqs in SUBSETS.items():
        seq_set = set(seqs)
        for method in METHODS:
            sub = [r for r in calib_e2 if r["seq"] in seq_set and r["method"] == method]
            c3_t = np.asarray([float(r["c3_t_cm"]) for r in sub], dtype=np.float64)
            c3_r = np.asarray([float(r["c3_r_deg"]) for r in sub], dtype=np.float64)
            dt_t = np.asarray([float(r["dt_t_cm"]) for r in sub], dtype=np.float64)
            dt_r = np.asarray([float(r["dt_r_deg"]) for r in sub], dtype=np.float64)
            n_deg = int(sum(int(r["c3_deg"]) for r in sub))
            full_rows.append({
                "subset": sub_name,
                "method": method,
                "short_method": SHORT_METHOD[method],
                "n": len(sub),
                "c3": {
                    "mean_t_cm": round(float(np.mean(c3_t)), 4),
                    "med_t_cm": round(float(np.median(c3_t)), 4),
                    "rmse_t_cm": round(float(np.sqrt(np.mean(c3_t ** 2))), 4),
                    "max_t_cm": round(float(np.max(c3_t)), 4),
                    "mean_r_deg": round(float(np.mean(c3_r)), 4),
                    "med_r_deg": round(float(np.median(c3_r)), 4),
                    "lt_5cm": int(np.sum(c3_t < 5.0)),
                    "lt_10cm": int(np.sum(c3_t < 10.0)),
                    "lt_02deg": int(np.sum(c3_r < 0.2)),
                    "joint_ok": int(np.sum((c3_t < 5.0) & (c3_r < 0.2))),
                    "n_deg": n_deg,
                },
                "dt6": {
                    "mean_t_cm": round(float(np.mean(dt_t)), 4),
                    "med_t_cm": round(float(np.median(dt_t)), 4),
                    "rmse_t_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 4),
                    "max_t_cm": round(float(np.max(dt_t)), 4),
                    "mean_r_deg": round(float(np.mean(dt_r)), 4),
                    "med_r_deg": round(float(np.median(dt_r)), 4),
                    "lt_5cm": int(np.sum(dt_t < 5.0)),
                    "lt_10cm": int(np.sum(dt_t < 10.0)),
                    "lt_02deg": int(np.sum(dt_r < 0.2)),
                    "joint_ok": int(np.sum((dt_t < 5.0) & (dt_r < 0.2))),
                    "n_deg": n_deg,
                },
            })

    verify = {
        "n_checked": len(recomp),
        "exact_match": len(mismatches) == 0,
        "mismatches": mismatches,
    }
    return full_rows, verify


def build_table7_paired(
    calib_e2: list[dict[str, str]],
    paired_csv_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Recompute paired comparisons (B=10,000, seed=0) and cross-verify against CSV."""
    recomp = compute_paired_comparisons(
        calib_e2,
        subsets=SUBSETS,
        n_boot=10000,
        seed=0,
        comparisons=PAIRED_COMPARISONS,
    )
    csv_idx = {(r["subset"], r["metric"], r["comparison"]): r for r in paired_csv_rows}
    mismatches: list[str] = []
    for row in recomp:
        key = (row["subset"], row["metric"], row["comparison"])
        cr = csv_idx.get(key)
        if cr is None:
            mismatches.append(f"Missing in paired_comparison.csv: {key}")
            continue
        for k in ("n", "n_imp", "n_deg", "n_tie"):
            if int(row[k]) != int(cr[k]):
                mismatches.append(f"{key}.{k}: recomp={row[k]} vs csv={cr[k]}")
        for k in ("mean", "median", "ci95_lo", "ci95_hi", "wilcoxon_p", "worst_deg", "best_imp"):
            tol = 1e-6
            if abs(float(row[k]) - float(cr[k])) > tol:
                mismatches.append(f"{key}.{k}: recomp={row[k]} vs csv={cr[k]}")

    # Also check row count parity
    count_match = len(recomp) == len(paired_csv_rows)
    if not count_match:
        mismatches.append(f"Row count mismatch: recomp={len(recomp)} vs csv={len(paired_csv_rows)}")

    # Group by (subset, comparison) for clean Table 7 view
    recomp_idx = {(r["subset"], r["metric"], r["comparison"]): r for r in recomp}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for sub_name in SUBSETS:
        items: list[dict[str, Any]] = []
        for cname, m_new, m_old in PAIRED_COMPARISONS:
            c3 = recomp_idx[(sub_name, "c3_t_cm", cname)]
            dt = recomp_idx[(sub_name, "dt_t_cm", cname)]
            dr = recomp_idx[(sub_name, "dt_r_deg", cname)]
            items.append({
                "subset": sub_name,
                "comparison": cname,
                "new_method": m_new,
                "ref_method": m_old,
                "c3_t_cm": c3,
                "dt_t_cm": dt,
                "dt_r_deg": dr,
            })
        grouped[sub_name] = items

    verify = {
        "n_recomp": len(recomp),
        "n_csv": len(paired_csv_rows),
        "exact_match": len(mismatches) == 0,
        "mismatches": mismatches,
        "n_boot": 10000,
        "seed": 0,
        "tie_t_cm": TIE_T_CM,
        "tie_r_deg": TIE_R_DEG,
    }
    return recomp, grouped, verify


def _classify_carryover(dc3: float, ddt: float) -> str:
    """Classify Surface C3 -> Final DT6 delta carryover vs M0.

    Uses threshold 0.05 cm for DT6 absorption/noise floor.
    """
    if abs(dc3) < 0.01:
        return "no_surface_delta"
    if abs(ddt) < 0.05:
        return "absorbed_to_noise"
    if (dc3 > 0 and ddt < 0) or (dc3 < 0 and ddt > 0):
        return "flips"
    ratio = ddt / dc3
    if ratio >= 1.2:
        return "amplifies"
    if ratio >= 0.7:
        return "persists"
    return "shrinks"


def build_carryover_audit(calib_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Audit Surface -> DT6 carryover vs M0 for all |dC3| >= 0.2 cm and requested focus cases."""
    idx = {(r["seq"], r["cond"], r["method"]): r for r in calib_rows}
    all_non_m0: list[dict[str, Any]] = []
    ge_02cm: list[dict[str, Any]] = []
    focus_cases: list[dict[str, Any]] = []

    for r in sorted(calib_rows, key=_row_order_key):
        seq, cond, m = r["seq"], r["cond"], r["method"]
        if m == "M0_LEGACY":
            continue
        m0 = idx[(seq, cond, "M0_LEGACY")]
        dc3 = round(float(r["c3_t_cm"]) - float(m0["c3_t_cm"]), 4)
        ddt = round(float(r["dt_t_cm"]) - float(m0["dt_t_cm"]), 4)
        dr_c3 = round(float(r["c3_r_deg"]) - float(m0["c3_r_deg"]), 4)
        dr_dt = round(float(r["dt_r_deg"]) - float(m0["dt_r_deg"]), 4)
        c3_tx_d = round(float(r["c3_tx_cm"]) - float(m0["c3_tx_cm"]), 4)
        c3_ty_d = round(float(r["c3_ty_cm"]) - float(m0["c3_ty_cm"]), 4)
        c3_tz_d = round(float(r["c3_tz_cm"]) - float(m0["c3_tz_cm"]), 4)
        dt_tx_d = round(float(r["dt_tx_cm"]) - float(m0["dt_tx_cm"]), 4)
        dt_ty_d = round(float(r["dt_ty_cm"]) - float(m0["dt_ty_cm"]), 4)
        dt_tz_d = round(float(r["dt_tz_cm"]) - float(m0["dt_tz_cm"]), 4)
        ratio = round(ddt / dc3, 4) if abs(dc3) > 1e-9 else None
        rec = {
            "seq": seq,
            "cond": cond,
            "method": m,
            "short_method": SHORT_METHOD[m],
            "m0_c3_t_cm": float(m0["c3_t_cm"]),
            "c3_t_cm": float(r["c3_t_cm"]),
            "d_c3_t_cm": dc3,
            "m0_dt_t_cm": float(m0["dt_t_cm"]),
            "dt_t_cm": float(r["dt_t_cm"]),
            "d_dt_t_cm": ddt,
            "d_c3_r_deg": dr_c3,
            "d_dt_r_deg": dr_dt,
            "d_c3_xyz_cm": [c3_tx_d, c3_ty_d, c3_tz_d],
            "d_dt_xyz_cm": [dt_tx_d, dt_ty_d, dt_tz_d],
            "carryover_ratio_ddt_over_dc3": ratio,
            "abs_d_c3_ge_02": abs(dc3) >= 0.2,
            "classification": _classify_carryover(dc3, ddt),
        }
        all_non_m0.append(rec)
        if abs(dc3) >= 0.2:
            ge_02cm.append(rec)
        if (seq, cond) in FOCUS_CARRYOVER_KEYS:
            focus_cases.append(rec)

    # Also compute max |dC3| and |dDT6| per focus (seq, cond)
    focus_summary: list[dict[str, Any]] = []
    for seq, cond in FOCUS_CARRYOVER_KEYS:
        m0 = idx[(seq, cond, "M0_LEGACY")]
        sub = [x for x in focus_cases if x["seq"] == seq and x["cond"] == cond]
        focus_summary.append({
            "seq": seq,
            "cond": cond,
            "m0_c3_t_cm": float(m0["c3_t_cm"]),
            "m0_dt_t_cm": float(m0["dt_t_cm"]),
            "n_ge_02cm": sum(1 for x in sub if x["abs_d_c3_ge_02"]),
            "max_abs_d_c3_cm": round(max(abs(x["d_c3_t_cm"]) for x in sub), 4),
            "max_abs_d_dt_cm": round(max(abs(x["d_dt_t_cm"]) for x in sub), 4),
            "methods_ge_02cm": [x["short_method"] for x in sub if x["abs_d_c3_ge_02"]],
        })

    # Also flag any case where |dDT6| >= 0.2 cm despite |dC3| < 0.2 cm (e.g., component/rotation shift)
    large_ddt_small_dc3 = [x for x in all_non_m0 if abs(x["d_dt_t_cm"]) >= 0.2 and abs(x["d_c3_t_cm"]) < 0.2]

    # Count classifications among |dC3| >= 0.2 cm
    cls_counts = dict(Counter(x["classification"] for x in ge_02cm))
    return {
        "threshold_cm": 0.2,
        "dt6_noise_floor_cm": 0.05,
        "n_non_m0_total": len(all_non_m0),
        "n_abs_dc3_ge_02": len(ge_02cm),
        "classification_counts_ge_02": cls_counts,
        "entries_ge_02cm": ge_02cm,
        "large_ddt_small_dc3": large_ddt_small_dc3,
        "focus_summary": focus_summary,
        "focus_entries_all_methods": focus_cases,
    }


def _collect_cold_cache_meta() -> dict[str, Any]:
    """Read-only inspection of cold cache build metadata JSONs in scratch."""
    obs_files = sorted(CACHE_DIR.glob("obs_rays_seq_*.json"))
    ph_files = sorted(CACHE_DIR.glob("patch_hull_seq_*.json"))
    obs_rows: list[dict[str, Any]] = []
    ph_rows: list[dict[str, Any]] = []
    for p in obs_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        obs_rows.append({
            "seq": d["seq"],
            "elapsed_s": float(d["elapsed_s"]),
            "n_lm": int(d["n_lm"]),
            "n_rays_stored": int(d["n_rays_stored"]),
            "pass": bool(d["pass"]),
        })
    for p in ph_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        ph_rows.append({
            "seq": d["seq"],
            "cond": d["cond"],
            "cli_elapsed_s": float(d["cli_elapsed_s"]),
            "wall_elapsed_s": float(d["wall_elapsed_s"]),
            "n_units": int(d["n_units"]),
            "n_passing_planes": int(d["n_passing_planes"]),
            "n_hull_valid": int(d["n_hull_valid"]),
            "n_hull_invalid": int(d["n_hull_invalid"]),
        })
    return {
        "obs_rays": {
            "n_files": len(obs_rows),
            "sum_elapsed_s": round(sum(r["elapsed_s"] for r in obs_rows), 3),
            "max_seq_elapsed_s": round(max((r["elapsed_s"] for r in obs_rows), default=0.0), 3),
            "all_pass": all(r["pass"] for r in obs_rows) if obs_rows else None,
            "per_seq": obs_rows,
        },
        "patch_hull": {
            "n_files": len(ph_rows),
            "sum_cli_elapsed_s": round(sum(r["cli_elapsed_s"] for r in ph_rows), 3),
            "sum_wall_elapsed_s": round(sum(r["wall_elapsed_s"] for r in ph_rows), 3),
            "max_wall_elapsed_s": round(max((r["wall_elapsed_s"] for r in ph_rows), default=0.0), 3),
            "total_hull_invalid": sum(r["n_hull_invalid"] for r in ph_rows),
            "per_bundle": ph_rows,
        },
    }


def build_table8_runtime(
    rt_rows: list[dict[str, str]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Build Table 8 runtime breakdown (E2_PGO_WIN All-11 totals & per-seq means, plus 04 E3)."""
    e2_rows = [r for r in rt_rows if r["cond"] == "E2_PGO_WIN"]
    e3_rows = [r for r in rt_rows if r["cond"] == "E3_PGO_SEG"]

    per_method_e2: list[dict[str, Any]] = []
    for m in METHODS:
        sub = [r for r in e2_rows if r["method"] == m]
        n = len(sub)
        sum_cache = sum(float(r["t_cache_prep_s"]) for r in sub)
        sum_cand = sum(float(r["t_cand_search_s"]) for r in sub)
        sum_match = sum(float(r["t_match_select_s"]) for r in sub)
        sum_opt = sum(float(r["t_opt_solve_s"]) for r in sub)
        sum_c3 = sum(float(r["t_c3_total_s"]) for r in sub)
        sum_dt6 = sum(float(r["t_dt6_s"]) for r in sub)
        sum_total = sum_cache + sum_c3 + sum_dt6
        sum_marg = sum_c3 + sum_dt6
        sum_overhead = sum_c3 - (sum_cand + sum_match + sum_opt)
        max_rss = max(float(r["worker_peak_rss_mb"]) for r in sub)
        mean_rss = float(np.mean([float(r["worker_peak_rss_mb"]) for r in sub]))
        per_method_e2.append({
            "method": m,
            "short_method": SHORT_METHOD[m],
            "n_seqs": n,
            "totals_s": {
                "cache_prep": round(sum_cache, 3),
                "cand_search": round(sum_cand, 3),
                "match_select": round(sum_match, 3),
                "opt_solve": round(sum_opt, 3),
                "c3_overhead": round(sum_overhead, 3),
                "c3_total": round(sum_c3, 3),
                "dt6": round(sum_dt6, 3),
                "marginal_c3_plus_dt6": round(sum_marg, 3),
                "total_sum_worker_s": round(sum_total, 3),
            },
            "per_seq_mean_s": {
                "cache_prep": round(sum_cache / n, 3),
                "cand_search": round(sum_cand / n, 3),
                "match_select": round(sum_match / n, 3),
                "opt_solve": round(sum_opt / n, 3),
                "c3_overhead": round(sum_overhead / n, 3),
                "c3_total": round(sum_c3 / n, 3),
                "dt6": round(sum_dt6 / n, 3),
                "marginal_c3_plus_dt6": round(sum_marg / n, 3),
                "total_sum_worker_s": round(sum_total / n, 3),
            },
            "max_rss_mb": round(max_rss, 2),
            "mean_rss_mb": round(mean_rss, 2),
        })

    # Relative to M0 on c3_total & match_select & opt_solve
    m0_tot = per_method_e2[0]["totals_s"]
    for row in per_method_e2:
        t = row["totals_s"]
        row["ratio_vs_m0"] = {
            "match_select": round(t["match_select"] / m0_tot["match_select"], 3),
            "opt_solve": round(t["opt_solve"] / m0_tot["opt_solve"], 3),
            "c3_total": round(t["c3_total"] / m0_tot["c3_total"], 3),
            "dt6": round(t["dt6"] / m0_tot["dt6"], 3),
        }

    # Seq 04 E3_PGO_SEG
    per_method_04_e3: list[dict[str, Any]] = []
    for m in METHODS:
        sub = [r for r in e3_rows if r["method"] == m]
        if not sub:
            continue
        r = sub[0]
        cp = float(r["t_cache_prep_s"])
        c3 = float(r["t_c3_total_s"])
        dt6 = float(r["t_dt6_s"])
        per_method_04_e3.append({
            "method": m,
            "short_method": SHORT_METHOD[m],
            "cache_prep": round(cp, 3),
            "cand_search": round(float(r["t_cand_search_s"]), 3),
            "match_select": round(float(r["t_match_select_s"]), 3),
            "opt_solve": round(float(r["t_opt_solve_s"]), 3),
            "c3_total": round(c3, 3),
            "dt6": round(dt6, 3),
            "total_sum_worker_s": round(cp + c3 + dt6, 3),
            "max_rss_mb": round(float(r["worker_peak_rss_mb"]), 2),
        })

    # Deduplicated bundle cache_prep sum (each bundle loads cache once per worker)
    seen_bundle_cache: dict[tuple[str, str], float] = {}
    for r in rt_rows:
        seen_bundle_cache[(r["seq"], r["cond"])] = float(r["t_cache_prep_s"])
    sum_unique_cache_e2 = sum(v for (s, c), v in seen_bundle_cache.items() if c == "E2_PGO_WIN")
    sum_unique_cache_all12 = sum(seen_bundle_cache.values())
    all60_sum_c3 = sum(float(r["t_c3_total_s"]) for r in rt_rows)
    all60_sum_dt6 = sum(float(r["t_dt6_s"]) for r in rt_rows)
    max_rss_all60 = max(float(r["worker_peak_rss_mb"]) for r in rt_rows)

    cold_cache = _collect_cold_cache_meta()

    return {
        "note": (
            "t_cache_prep_s is measured once per (seq, cond) bundle load and repeated across all 5 method rows "
            "in runtime.csv. total_sum_worker_s = sum(t_cache_prep_s + t_c3_total_s + t_dt6_s) per method "
            "(each method standalone cost including bundle load), while marginal_c3_plus_dt6 excludes shared cache_prep. "
            "Note: worker_peak_rss_mb in runtime.csv uses RUSAGE_SELF in worker subprocesses (max=2653.19 MiB on Seq 03); "
            "parent RSS at start/end was 171.98/176.87 MiB."
        ),
        "runner_meta_wall_s": float(meta["elapsed_s"]),
        "workers_used": int(meta["workers_used"]),
        "parent_rss_start_mb": float(meta["resources_start"]["self_rss_mb"]),
        "parent_rss_end_mb": float(meta["resources_end"]["self_rss_mb"]),
        "max_worker_rss_mb_csv": round(max_rss_all60, 2),
        "unique_bundle_cache_prep_e2_s": round(sum_unique_cache_e2, 3),
        "unique_bundle_cache_prep_all12_s": round(sum_unique_cache_all12, 3),
        "all60_sum_c3_s": round(all60_sum_c3, 3),
        "all60_sum_dt6_s": round(all60_sum_dt6, 3),
        "all60_dedup_worker_total_s": round(sum_unique_cache_all12 + all60_sum_c3 + all60_sum_dt6, 3),
        "e2_per_method": per_method_e2,
        "seq04_e3_per_method": per_method_04_e3,
        "cold_cache_build_meta": cold_cache,
    }


def build_dt6_and_solver_audit(
    calib_rows: list[dict[str, str]],
    iter_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Audit DT6 statuses, hard discards, OOB ratios, and C3 solver statuses across all 60 runs."""
    dt_status_counts: Counter[str] = Counter()
    dt_success_counts: Counter[int] = Counter()
    dt_discard_counts: Counter[int] = Counter()
    by_method: dict[str, dict[str, Any]] = {}
    non_status2_rows: list[dict[str, Any]] = []
    oob_pos_rows: list[dict[str, Any]] = []

    for r in calib_rows:
        st = str(r["dt_opt_status"])
        succ = int(r["dt_opt_success"])
        disc = int(r["dt_hard_discard"])
        oob = float(r["dt_oob_ratio"])
        dt_status_counts[st] += 1
        dt_success_counts[succ] += 1
        dt_discard_counts[disc] += 1
        if st != "2":
            non_status2_rows.append({
                "seq": r["seq"],
                "cond": r["cond"],
                "method": r["method"],
                "dt_opt_status": int(st) if st != "" else None,
                "dt_opt_success": succ,
                "dt_hard_discard": disc,
                "dt_t_cm": float(r["dt_t_cm"]),
                "dt_r_deg": float(r["dt_r_deg"]),
                "dt_med_px": float(r["dt_med_px"]),
                "dt_oob_ratio": oob,
            })
        if oob > 0.0:
            oob_pos_rows.append({
                "seq": r["seq"],
                "cond": r["cond"],
                "method": r["method"],
                "dt_oob_ratio": oob,
            })

    for m in METHODS:
        sub = [r for r in calib_rows if r["method"] == m]
        st_c = Counter(str(r["dt_opt_status"]) for r in sub)
        med_px = [float(r["dt_med_px"]) for r in sub]
        by_method[m] = {
            "n_runs": len(sub),
            "dt_status_counts": dict(sorted(st_c.items())),
            "n_status_0_max_nfev": st_c.get("0", 0),
            "n_opt_success_0": sum(1 for r in sub if int(r["dt_opt_success"]) == 0),
            "n_hard_discard_1": sum(1 for r in sub if int(r["dt_hard_discard"]) == 1),
            "n_oob_gt_0": sum(1 for r in sub if float(r["dt_oob_ratio"]) > 0.0),
            "dt_med_px_min": round(min(med_px), 4),
            "dt_med_px_med": round(float(np.median(med_px)), 4),
            "dt_med_px_max": round(max(med_px), 4),
        }

    # Check C3 solver iterations in iteration_trace.csv
    c3_iter_status = Counter(str(r["opt_status"]) for r in iter_rows)
    c3_iter_ok = Counter(int(r["opt_ok"]) for r in iter_rows)
    c3_bad_iters = [
        {
            "seq": r["seq"],
            "cond": r["cond"],
            "method": r["method"],
            "iter": int(r["iter"]),
            "stage": r["stage"],
            "opt_ok": int(r["opt_ok"]),
            "opt_status": int(r["opt_status"]),
            "opt_nfev": int(r["opt_nfev"]),
        }
        for r in iter_rows
        if int(r["opt_ok"]) == 0 or str(r["opt_status"]) != "2"
    ]

    # Cross-check calib_rows final C3 values vs iteration_trace.csv iter==5
    idx_it5 = {(r["seq"], r["cond"], r["method"]): r for r in iter_rows if int(r["iter"]) == 5}
    it5_mismatches: list[str] = []
    for r in calib_rows:
        k = (r["seq"], r["cond"], r["method"])
        it5 = idx_it5.get(k)
        if it5 is None:
            it5_mismatches.append(f"Missing iter 5 for {k}")
            continue
        if abs(float(r["c3_t_cm"]) - float(it5["t_cm"])) > 0.011:
            it5_mismatches.append(f"{k} t_cm: calib={r['c3_t_cm']} vs it5={it5['t_cm']}")
        if abs(float(r["c3_r_deg"]) - float(it5["r_deg"])) > 0.002:
            it5_mismatches.append(f"{k} r_deg: calib={r['c3_r_deg']} vs it5={it5['r_deg']}")
        if int(r["c3_n_final"]) != int(it5["n_total"]):
            it5_mismatches.append(f"{k} n_final: calib={r['c3_n_final']} vs it5={it5['n_total']}")

    # Check dt_med_px by method specifically on All_11 E2
    return {
        "n_total_runs": len(calib_rows),
        "n_e2_runs": sum(1 for r in calib_rows if r["cond"] == "E2_PGO_WIN"),
        "n_e3_runs": sum(1 for r in calib_rows if r["cond"] == "E3_PGO_SEG"),
        "dt_status_counts_all60": dict(sorted(dt_status_counts.items())),
        "dt_status_0_count": dt_status_counts.get("0", 0),
        "dt_opt_success_counts": {str(k): v for k, v in sorted(dt_success_counts.items())},
        "dt_hard_discard_counts": {str(k): v for k, v in sorted(dt_discard_counts.items())},
        "dt_hard_discard_1_count": dt_discard_counts.get(1, 0),
        "dt_oob_gt_0_count": len(oob_pos_rows),
        "dt_non_status2_rows": non_status2_rows,
        "dt_oob_gt_0_rows": oob_pos_rows,
        "dt_by_method_all60": by_method,
        "c3_iter_trace_audit": {
            "n_iter_rows": len(iter_rows),
            "opt_ok_counts": {str(k): v for k, v in sorted(c3_iter_ok.items())},
            "opt_status_counts": dict(sorted(c3_iter_status.items())),
            "non_status2_or_failed_iters": c3_bad_iters,
            "calib_vs_iter5_exact_match": len(it5_mismatches) == 0,
            "calib_vs_iter5_mismatches": it5_mismatches,
        },
        "c3_deg_count_all60": sum(int(r["c3_deg"]) for r in calib_rows),
        "c3_obs_dim_counts_all60": dict(Counter(int(r["c3_obs_dim"]) for r in calib_rows)),
        "c3_status_counts_all60": dict(Counter(r["c3_status"] for r in calib_rows)),
    }


def main() -> None:
    calib_rows = _read_csv(OUT_DIR / "calibration_per_condition.csv")
    paired_csv_rows = _read_csv(OUT_DIR / "paired_comparison.csv")
    rt_rows = _read_csv(OUT_DIR / "runtime.csv")
    iter_rows = _read_csv(OUT_DIR / "iteration_trace.csv")
    meta = json.loads((OUT_DIR / "runner_meta.json").read_text(encoding="utf-8"))

    calib_e2 = [r for r in calib_rows if r["cond"] == "E2_PGO_WIN"]

    table3 = build_table3_surface(calib_rows)
    table4 = build_table4_dt6(calib_rows)
    table5, table5_verify = build_table5_overall(calib_e2, meta["overall_table"])
    table7_flat, table7_grouped, table7_verify = build_table7_paired(calib_e2, paired_csv_rows)
    carryover = build_carryover_audit(calib_rows)
    table8 = build_table8_runtime(rt_rows, meta)
    dt6_audit = build_dt6_and_solver_audit(calib_rows, iter_rows)

    # Check M0 regression
    m0_reg = meta.get("m0_regression_summary", [])
    m0_reg_ok = (
        len(m0_reg) == 12
        and all(
            float(x["a0_d_c3_vs_106_cm"]) == 0.0
            and float(x["a0_d_dt_vs_106_cm"]) == 0.0
            and int(x["a0_deg_match"]) == 1
            for x in m0_reg
        )
    )

    out = {
        "experiment": "SPADE-EXP-110",
        "source_dir": str(OUT_DIR),
        "config_version": meta["config_version"],
        "config_hash": meta["config_hash"],
        "verification": {
            "m0_exact_regression_all12": m0_reg_ok,
            "table5_vs_runner_meta": table5_verify,
            "table7_vs_paired_csv": table7_verify,
            "calib_vs_iter5": {
                "exact_match": dt6_audit["c3_iter_trace_audit"]["calib_vs_iter5_exact_match"],
                "mismatches": dt6_audit["c3_iter_trace_audit"]["calib_vs_iter5_mismatches"],
            },
        },
        "table3_surface_c3": table3,
        "table4_final_dt6": table4,
        "table5_overall": table5,
        "table7_paired_grouped": table7_grouped,
        "table7_paired_flat": table7_flat,
        "carryover_audit": carryover,
        "table8_runtime": table8,
        "dt6_and_solver_audit": dt6_audit,
    }

    dst = OUT_DIR / "analysis_accuracy.json"
    atomic_write_json(dst, out, indent=2)

    print(f"Wrote {dst}")
    print(f"  m0_exact_regression_all12 : {m0_reg_ok}")
    print(f"  table5_vs_runner_meta     : exact_match={table5_verify['exact_match']} (n={table5_verify['n_checked']})")
    print(f"  table7_vs_paired_csv      : exact_match={table7_verify['exact_match']} (n={table7_verify['n_recomp']})")
    print(f"  calib_vs_iter5            : exact_match={dt6_audit['c3_iter_trace_audit']['calib_vs_iter5_exact_match']}")
    print(f"  carryover |dC3|>=0.2 cm   : {carryover['n_abs_dc3_ge_02']} / {carryover['n_non_m0_total']} entries, classes={carryover['classification_counts_ge_02']}")
    print(f"  DT6 statuses (all 60)     : {dt6_audit['dt_status_counts_all60']} | hard_discard={dt6_audit['dt_hard_discard_1_count']} | status0={dt6_audit['dt_status_0_count']} | oob>0={dt6_audit['dt_oob_gt_0_count']}")
    print(f"  C3 iter statuses (360)    : {dt6_audit['c3_iter_trace_audit']['opt_status_counts']} | non-2={len(dt6_audit['c3_iter_trace_audit']['non_status2_or_failed_iters'])}")
    print(f"  Cold cache obs_rays sum   : {table8['cold_cache_build_meta']['obs_rays']['sum_elapsed_s']} s (max_seq={table8['cold_cache_build_meta']['obs_rays']['max_seq_elapsed_s']} s)")
    print(f"  Cold cache patch_hull sum : cli={table8['cold_cache_build_meta']['patch_hull']['sum_cli_elapsed_s']} s, wall={table8['cold_cache_build_meta']['patch_hull']['sum_wall_elapsed_s']} s, hull_invalid={table8['cold_cache_build_meta']['patch_hull']['total_hull_invalid']}")


if __name__ == "__main__":
    main()
