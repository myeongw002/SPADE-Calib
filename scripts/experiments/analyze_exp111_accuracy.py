#!/usr/bin/env python3
"""SPADE-EXP-111 Analysis Agent 1: Accuracy, Statistics, Runtime & Audits.

Reads strictly from:
  /home/myungw00/PROJECT/SPADE-Calib/results/exp111_surface_robust_optimization_20261228/
    - calibration_per_condition.csv
    - iteration_trace.csv
    - stress_test.csv
    - paired_comparison.csv
    - observability_comparison.csv
    - runtime.csv
    - runner_meta.json

Writes strictly to:
  /home/myungw00/PROJECT/SPADE-Calib/results/exp111_surface_robust_optimization_20261228/analysis_accuracy.json

Does not modify src/, runner/solver scripts, raw CSVs, or create PNG/PDF figures.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon

RESULTS_DIR = Path(
    "/home/myungw00/PROJECT/SPADE-Calib/results/exp111_surface_robust_optimization_20261228"
)
OUT_JSON = RESULTS_DIR / "analysis_accuracy.json"

ALL_SEQS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(11))
SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Remaining_7": tuple(s for s in ALL_SEQS if s not in ("01", "02", "04", "06")),
}
METHODS: tuple[str, ...] = (
    "R0_BASELINE",
    "R1_CAUCHY_C2F",
    "R2_HUBER",
    "R3_SOFT_L1",
    "R4_LINEAR",
)
METHOD_SHORT: dict[str, str] = {
    "R0_BASELINE": "R0",
    "R1_CAUCHY_C2F": "R1",
    "R2_HUBER": "R2",
    "R3_SOFT_L1": "R3",
    "R4_LINEAR": "R4",
}
PAIRED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("R1-R0", "R1_CAUCHY_C2F", "R0_BASELINE"),
    ("R2-R0", "R2_HUBER", "R0_BASELINE"),
    ("R3-R0", "R3_SOFT_L1", "R0_BASELINE"),
    ("R4-R0", "R4_LINEAR", "R0_BASELINE"),
)
TIE_T_CM: float = 0.01
TIE_R_DEG: float = 0.001
N_BOOT: int = 10000
BOOT_SEED: int = 0


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_int_flag(val: Any) -> int:
    """Safely parse '0'/'1' flags into int (never bool('0') -> True)."""
    if val is None or val == "":
        return 0
    if isinstance(val, bool):
        return int(val)
    s = str(val).strip().lower()
    if s in ("true", "false"):
        return int(s == "true")
    return int(float(s)) if ("." in s or "e" in s) else int(s)


def safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    v = float(val)
    return v if math.isfinite(v) else None


def round_opt(val: float | None, nd: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), nd)


def build_table1_solver_config(meta: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = meta["config"]
    loss_configs = cfg["loss_configs"]
    rows: list[dict[str, Any]] = []
    for m in METHODS:
        lc = loss_configs[m]
        coarse_scales = lc["coarse_scales"]
        rows.append(
            {
                "method": m,
                "short": METHOD_SHORT[m],
                "coarse_loss": lc["coarse_loss"],
                "coarse_scales_m": coarse_scales,
                "coarse_scale_str": (
                    "N/A (scale-invariant L2)"
                    if lc["coarse_loss"] == "linear"
                    else "/".join(f"{float(s):.2f}" for s in coarse_scales)
                ),
                "fine_loss": lc["fine_loss"],
                "fine_scale_m": float(lc["fine_scale"]),
                "guard_mode": "IRLS-weighted D1-consistent spectral DegGuard",
                "guard_weight_param": "none (hard eig thresholds; IRLS w_i=L'(r)/r)",
                "eig_thresh": float(cfg["eig_thresh"]),
                "rot_eig_thresh": float(cfg["rot_eig_thresh"]),
                "radii_m": cfg["radii"],
                "fine_start_it": int(cfg["fine_start_it"]),
                "min_correspondences": int(cfg["min_correspondences"]),
            }
        )
    return rows


def build_table4_c3_per_seq(e2m0: list[dict[str, str]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_seq: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in sorted(e2m0, key=lambda x: (x["seq"], METHODS.index(x["method"]))):
        entry = {
            "seq": r["seq"],
            "method": r["method"],
            "short": METHOD_SHORT[r["method"]],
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
            "c3_deg": parse_int_flag(r["c3_deg"]),
            "c3_obs_dim": int(r["c3_obs_dim"]),
            "c3_n_final": int(r["c3_n_final"]),
        }
        rows.append(entry)
        by_seq[r["seq"]][r["method"]] = entry
    return {"rows": rows, "by_seq": dict(by_seq)}


def build_table5_dt6_per_seq(e2m0: list[dict[str, str]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_seq: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in sorted(e2m0, key=lambda x: (x["seq"], METHODS.index(x["method"]))):
        entry = {
            "seq": r["seq"],
            "method": r["method"],
            "short": METHOD_SHORT[r["method"]],
            "dt_t_cm": float(r["dt_t_cm"]),
            "dt_r_deg": float(r["dt_r_deg"]),
            "dt_tx_cm": float(r["dt_tx_cm"]),
            "dt_ty_cm": float(r["dt_ty_cm"]),
            "dt_tz_cm": float(r["dt_tz_cm"]),
            "joint_ok": parse_int_flag(r["joint_ok"]),
            "dt_opt_status": int(r["dt_opt_status"]),
            "dt_opt_ok": parse_int_flag(r["dt_opt_ok"]),
            "dt_hard_discard": parse_int_flag(r["dt_hard_discard"]),
            "dt_init_med_px": float(r["dt_init_med_px"]),
            "dt_final_med_px": float(r["dt_final_med_px"]),
            "dt_t_update_cm": float(r["dt_t_update_cm"]),
            "dt_r_update_deg": float(r["dt_r_update_deg"]),
            "dt_oob_ratio": float(r["dt_oob_ratio"]),
            "dt_n_pts": int(r["dt_n_pts"]),
            "dt_nfev": int(r["dt_nfev"]),
        }
        rows.append(entry)
        by_seq[r["seq"]][r["method"]] = entry
    return {"rows": rows, "by_seq": dict(by_seq)}


def build_table6_overall_and_verify(
    e2m0: list[dict[str, str]],
    meta_overall: list[dict[str, Any]],
) -> dict[str, Any]:
    computed: list[dict[str, Any]] = []
    for sub_name, seqs in SUBSETS.items():
        seq_set = set(seqs)
        for method in METHODS:
            sub = [r for r in e2m0 if r["seq"] in seq_set and r["method"] == method]
            c3_t = np.asarray([float(r["c3_t_cm"]) for r in sub], dtype=np.float64)
            c3_r = np.asarray([float(r["c3_r_deg"]) for r in sub], dtype=np.float64)
            dt_t = np.asarray([float(r["dt_t_cm"]) for r in sub], dtype=np.float64)
            dt_r = np.asarray([float(r["dt_r_deg"]) for r in sub], dtype=np.float64)
            n_deg = int(sum(parse_int_flag(r["c3_deg"]) for r in sub))
            n_hd = int(sum(parse_int_flag(r["dt_hard_discard"]) for r in sub))
            n_joint_flag = int(sum(parse_int_flag(r["joint_ok"]) for r in sub))

            c3_lt5 = int(np.sum(c3_t < 5.0))
            c3_lt10 = int(np.sum(c3_t < 10.0))
            c3_lt02 = int(np.sum(c3_r < 0.2))
            c3_joint = int(np.sum((c3_t < 5.0) & (c3_r < 0.2)))

            dt_lt5 = int(np.sum(dt_t < 5.0))
            dt_lt10 = int(np.sum(dt_t < 10.0))
            dt_lt02 = int(np.sum(dt_r < 0.2))
            dt_joint = int(np.sum((dt_t < 5.0) & (dt_r < 0.2)))
            assert dt_joint == n_joint_flag, (
                f"joint_ok mismatch on {sub_name}/{method}: {dt_joint} vs {n_joint_flag}"
            )

            computed.append(
                {
                    "subset": sub_name,
                    "method": method,
                    "short": METHOD_SHORT[method],
                    "n": len(sub),
                    "c3_mean_t_cm": round(float(np.mean(c3_t)), 4),
                    "c3_med_t_cm": round(float(np.median(c3_t)), 4),
                    "c3_rmse_t_cm": round(float(np.sqrt(np.mean(c3_t ** 2))), 4),
                    "c3_max_t_cm": round(float(np.max(c3_t)), 4),
                    "c3_mean_r_deg": round(float(np.mean(c3_r)), 4),
                    "c3_med_r_deg": round(float(np.median(c3_r)), 4),
                    "c3_lt_5cm": c3_lt5,
                    "c3_lt_10cm": c3_lt10,
                    "c3_lt_02deg": c3_lt02,
                    "c3_joint_ok": c3_joint,
                    "n_deg": n_deg,
                    "dt_mean_t_cm": round(float(np.mean(dt_t)), 4),
                    "dt_med_t_cm": round(float(np.median(dt_t)), 4),
                    "dt_rmse_t_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 4),
                    "dt_max_t_cm": round(float(np.max(dt_t)), 4),
                    "dt_mean_r_deg": round(float(np.mean(dt_r)), 4),
                    "dt_med_r_deg": round(float(np.median(dt_r)), 4),
                    "dt_lt_5cm": dt_lt5,
                    "dt_lt_10cm": dt_lt10,
                    "dt_lt_02deg": dt_lt02,
                    "dt_joint_ok": dt_joint,
                    "dt_hard_discard_count": n_hd,
                }
            )

    # Cross-verify against runner_meta.json overall_table
    ref_idx = {(r["subset"], r["method"]): r for r in meta_overall}
    mismatches: list[dict[str, Any]] = []
    check_keys = (
        "n",
        "c3_mean_t_cm",
        "c3_med_t_cm",
        "c3_rmse_t_cm",
        "c3_max_t_cm",
        "c3_mean_r_deg",
        "c3_med_r_deg",
        "c3_lt_5cm",
        "c3_lt_10cm",
        "c3_lt_02deg",
        "c3_joint_ok",
        "n_deg",
        "dt_mean_t_cm",
        "dt_med_t_cm",
        "dt_rmse_t_cm",
        "dt_max_t_cm",
        "dt_mean_r_deg",
        "dt_med_r_deg",
        "dt_lt_5cm",
        "dt_lt_10cm",
        "dt_lt_02deg",
        "dt_joint_ok",
    )
    for row in computed:
        ref = ref_idx.get((row["subset"], row["method"]))
        if ref is None:
            mismatches.append({"key": (row["subset"], row["method"]), "reason": "missing_in_meta"})
            continue
        for k in check_keys:
            if abs(float(row[k]) - float(ref[k])) > 1e-4:
                mismatches.append(
                    {
                        "subset": row["subset"],
                        "method": row["method"],
                        "field": k,
                        "computed": row[k],
                        "meta": ref[k],
                    }
                )
    return {
        "rows": computed,
        "subset_definitions": {k: list(v) for k, v in SUBSETS.items()},
        "cross_verify_meta_overall": {
            "n_rows_checked": len(computed),
            "n_mismatches": len(mismatches),
            "mismatches": mismatches,
            "all_exact_match": len(mismatches) == 0,
        },
    }


def build_table7_stress_test(stress_rows: list[dict[str, str]]) -> dict[str, Any]:
    order = {
        ("E2_PGO_WIN", "M0_LEGACY"): 0,
        ("E2_PGO_WIN", "M3_FINITE_PATCH"): 1,
        ("E3_PGO_SEG", "M0_LEGACY"): 2,
    }
    rows: list[dict[str, Any]] = []
    for r in sorted(
        stress_rows,
        key=lambda x: (order[(x["cond"], x["matcher"])], METHODS.index(x["method"])),
    ):
        rows.append(
            {
                "seq": r["seq"],
                "cond": r["cond"],
                "matcher": r["matcher"],
                "method": r["method"],
                "short": METHOD_SHORT[r["method"]],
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
                "c3_deg": parse_int_flag(r["c3_deg"]),
                "c3_obs_dim": int(r["c3_obs_dim"]),
                "c3_n_final": int(r["c3_n_final"]),
                "dt_t_cm": float(r["dt_t_cm"]),
                "dt_r_deg": float(r["dt_r_deg"]),
                "dt_tx_cm": float(r["dt_tx_cm"]),
                "dt_ty_cm": float(r["dt_ty_cm"]),
                "dt_tz_cm": float(r["dt_tz_cm"]),
                "joint_ok": parse_int_flag(r["joint_ok"]),
                "dt_opt_status": int(r["dt_opt_status"]),
                "dt_opt_ok": parse_int_flag(r["dt_opt_ok"]),
                "dt_hard_discard": parse_int_flag(r["dt_hard_discard"]),
                "dt_t_update_cm": float(r["dt_t_update_cm"]),
                "dt_r_update_deg": float(r["dt_r_update_deg"]),
                "dt_init_med_px": float(r["dt_init_med_px"]),
                "dt_final_med_px": float(r["dt_final_med_px"]),
                "dt_oob_ratio": float(r["dt_oob_ratio"]),
            }
        )
    return {
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "n_c3_deg": sum(r["c3_deg"] for r in rows),
            "n_dt_hard_discard": sum(r["dt_hard_discard"] for r in rows),
            "hard_discard_cases": [
                {
                    "cond": r["cond"],
                    "matcher": r["matcher"],
                    "method": r["method"],
                    "c3_t_cm": r["c3_t_cm"],
                    "dt_t_cm": r["dt_t_cm"],
                    "dt_init_med_px": r["dt_init_med_px"],
                    "dt_final_med_px": r["dt_final_med_px"],
                }
                for r in rows
                if r["dt_hard_discard"] == 1
            ],
            "n_dt_joint_ok": sum(r["joint_ok"] for r in rows),
            "n_dt_lt_5cm": sum(1 for r in rows if r["dt_t_cm"] < 5.0),
        },
    }


def _agg_obs_group(group: list[dict[str, str]]) -> dict[str, Any]:
    w_sum = np.asarray([float(r["w_sum"]) for r in group], dtype=np.float64)
    n_tot = np.asarray([float(r["n_total"]) for r in group], dtype=np.float64)
    n_eff = np.asarray([float(r["n_eff_proxy"]) for r in group], dtype=np.float64)
    tail = np.asarray([float(r["outlier_tail_share"]) for r in group], dtype=np.float64)
    eig0 = np.asarray([float(r["eig_irls_0"]) for r in group], dtype=np.float64)
    eig1 = np.asarray([float(r["eig_irls_1"]) for r in group], dtype=np.float64)
    eig2 = np.asarray([float(r["eig_irls_2"]) for r in group], dtype=np.float64)
    obs_dim = [int(r["obs_dim"]) for r in group]
    g_chg = [parse_int_flag(r["guard_changed"]) for r in group]
    diff_cm = np.asarray([float(r["diff_update_cm"]) for r in group], dtype=np.float64)
    sub_diff = np.asarray([float(r["subspace_diff"]) for r in group], dtype=np.float64)

    return {
        "n_rows": len(group),
        "n_cases": len({(r["seq"], r["cond"], r["matcher"]) for r in group}),
        "n_total_mean": round(float(np.mean(n_tot)), 2),
        "w_sum_mean": round(float(np.mean(w_sum)), 2),
        "w_sum_median": round(float(np.median(w_sum)), 2),
        "w_sum_ratio_to_n_total_mean": round(float(np.mean(w_sum / n_tot)), 4),
        "n_eff_proxy_mean": round(float(np.mean(n_eff)), 2),
        "n_eff_proxy_median": round(float(np.median(n_eff)), 2),
        "n_eff_ratio_to_n_total_mean": round(float(np.mean(n_eff / n_tot)), 4),
        "outlier_tail_share_mean": round(float(np.mean(tail)), 6),
        "outlier_tail_share_median": round(float(np.median(tail)), 6),
        "outlier_tail_share_max": round(float(np.max(tail)), 6),
        "eig_irls_0_mean": round(float(np.mean(eig0)), 4),
        "eig_irls_0_median": round(float(np.median(eig0)), 4),
        "eig_irls_0_min": round(float(np.min(eig0)), 4),
        "eig_irls_0_max": round(float(np.max(eig0)), 4),
        "eig_irls_1_min": round(float(np.min(eig1)), 4),
        "eig_irls_2_min": round(float(np.min(eig2)), 4),
        "obs_dim_min": int(min(obs_dim)),
        "obs_dim_max": int(max(obs_dim)),
        "obs_dim_dist": dict(sorted(Counter(str(x) for x in obs_dim).items())),
        "guard_changed_sum": int(sum(g_chg)),
        "subspace_diff_max": round(float(np.max(sub_diff)), 8),
        "max_diff_update_cm": round(float(np.max(diff_cm)), 6),
        "mean_diff_update_cm": round(float(np.mean(diff_cm)), 6),
    }


def build_table8_obs_vs_degguard(obs_rows: list[dict[str, str]]) -> dict[str, Any]:
    cases = sorted({(r["seq"], r["cond"], r["matcher"]) for r in obs_rows})
    stages = ["Coarse_it0", "Coarse_it1", "Coarse_it2"]

    overall_by_method: list[dict[str, Any]] = []
    for m in METHODS:
        g = [r for r in obs_rows if r["robust_method"] == m]
        overall_by_method.append(
            {"method": m, "short": METHOD_SHORT[m], **_agg_obs_group(g)}
        )

    by_stage_method: list[dict[str, Any]] = []
    for st in stages:
        for m in METHODS:
            g = [r for r in obs_rows if r["stage"] == st and r["robust_method"] == m]
            by_stage_method.append(
                {"stage": st, "method": m, "short": METHOD_SHORT[m], **_agg_obs_group(g)}
            )

    # Also record rows where diff_update_cm > 0 and minimum eig_irls_0 case
    nonzero_diff = [
        {
            "seq": r["seq"],
            "cond": r["cond"],
            "matcher": r["matcher"],
            "stage": r["stage"],
            "method": r["robust_method"],
            "diff_update_cm": float(r["diff_update_cm"]),
            "guard_changed": parse_int_flag(r["guard_changed"]),
        }
        for r in obs_rows
        if float(r["diff_update_cm"]) > 0.0
    ]
    min_eig_row = min(obs_rows, key=lambda r: float(r["eig_irls_0"]))

    return {
        "fixed_state_cases": [
            {"seq": s, "cond": c, "matcher": mt} for (s, c, mt) in cases
        ],
        "n_fixed_state_cases": len(cases),
        "stages": stages,
        "overall_by_method": overall_by_method,
        "by_stage_and_method": by_stage_method,
        "nonzero_diff_update_rows": nonzero_diff,
        "global_min_eig_irls_0_case": {
            "seq": min_eig_row["seq"],
            "cond": min_eig_row["cond"],
            "matcher": min_eig_row["matcher"],
            "stage": min_eig_row["stage"],
            "method": min_eig_row["robust_method"],
            "eig_irls_0": float(min_eig_row["eig_irls_0"]),
            "obs_dim": int(min_eig_row["obs_dim"]),
        },
        "global_guard_changed_sum": sum(parse_int_flag(r["guard_changed"]) for r in obs_rows),
        "global_max_diff_update_cm": round(
            max(float(r["diff_update_cm"]) for r in obs_rows), 6
        ),
    }


def _paired_stats(
    paired_seqs: list[str],
    vals: list[float],
    tie_tol: float,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    mean_v = float(np.mean(a))
    med_v = float(np.median(a))
    imp = int(np.sum(a < -tie_tol))
    deg = int(np.sum(a > tie_tol))
    tie = int(n - imp - deg)

    b_idx = rng.integers(0, n, size=(int(n_boot), n))
    bm = np.mean(a[b_idx], axis=1)
    ci_lo, ci_hi = np.percentile(bm, [2.5, 97.5])

    nz = a[np.abs(a) > 1e-12]
    p_wil = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0

    total = float(np.sum(a))
    loo_means = np.asarray([(total - float(a[i])) / (n - 1) for i in range(n)], dtype=np.float64)
    loso_min = float(np.min(loo_means))
    loso_max = float(np.max(loo_means))
    most_idx = int(np.argmax(np.abs(loo_means - mean_v)))
    most_seq = str(paired_seqs[most_idx])
    per_seq_deltas = {s: round(float(v), 4) for s, v in zip(paired_seqs, a)}

    return {
        "n": n,
        "mean": round(mean_v, 4),
        "median": round(med_v, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "wilcoxon_p": round(p_wil, 6),
        "n_imp": imp,
        "n_deg": deg,
        "n_tie": tie,
        "worst_deg": round(float(np.max(a)), 4),
        "best_imp": round(float(np.min(a)), 4),
        "loso_min_mean": round(loso_min, 4),
        "loso_max_mean": round(loso_max, 4),
        "loso_most_influential_seq": most_seq,
        "loso_delta_without_most_influential": round(float(loo_means[most_idx]), 4),
        "per_seq_deltas": per_seq_deltas,
    }


def build_table9_paired_and_verify(
    e2m0: list[dict[str, str]],
    ref_paired_rows: list[dict[str, str]],
) -> dict[str, Any]:
    idx = {(r["seq"], r["method"]): r for r in e2m0}
    rng = np.random.default_rng(BOOT_SEED)
    computed: list[dict[str, Any]] = []

    for sub_name, seqs in SUBSETS.items():
        for metric_col, tie_tol in (
            ("c3_t_cm", TIE_T_CM),
            ("dt_t_cm", TIE_T_CM),
            ("dt_r_deg", TIE_R_DEG),
        ):
            for cname, m_new, m_old in PAIRED_COMPARISONS:
                p_seqs = [str(s) for s in seqs]
                ds = [float(idx[(s, m_new)][metric_col]) - float(idx[(s, m_old)][metric_col]) for s in p_seqs]
                st = _paired_stats(p_seqs, ds, tie_tol, rng, N_BOOT)
                computed.append(
                    {
                        "subset": sub_name,
                        "metric": metric_col,
                        "comparison": cname,
                        "new_method": m_new,
                        "ref_method": m_old,
                        "tie_tol": tie_tol,
                        **st,
                    }
                )

    # Extra metric: c3_r_deg (separate RNG so primary RNG stream matches paired_comparison.csv exactly)
    rng_extra = np.random.default_rng(BOOT_SEED)
    extra_c3_r: list[dict[str, Any]] = []
    for sub_name, seqs in SUBSETS.items():
        for cname, m_new, m_old in PAIRED_COMPARISONS:
            p_seqs = [str(s) for s in seqs]
            ds = [float(idx[(s, m_new)]["c3_r_deg"]) - float(idx[(s, m_old)]["c3_r_deg"]) for s in p_seqs]
            st = _paired_stats(p_seqs, ds, TIE_R_DEG, rng_extra, N_BOOT)
            extra_c3_r.append(
                {
                    "subset": sub_name,
                    "metric": "c3_r_deg",
                    "comparison": cname,
                    "new_method": m_new,
                    "ref_method": m_old,
                    "tie_tol": TIE_R_DEG,
                    **st,
                }
            )

    # Cross-verify against paired_comparison.csv
    ref_idx = {
        (r["subset"], r["metric"], r["comparison"]): r for r in ref_paired_rows
    }
    numeric_fields = (
        "n",
        "mean",
        "median",
        "ci95_lo",
        "ci95_hi",
        "wilcoxon_p",
        "n_imp",
        "n_deg",
        "n_tie",
        "worst_deg",
        "best_imp",
        "loso_min_mean",
        "loso_max_mean",
    )
    mismatches: list[dict[str, Any]] = []
    max_abs_diff: dict[str, float] = {k: 0.0 for k in numeric_fields}
    for row in computed:
        key = (row["subset"], row["metric"], row["comparison"])
        ref = ref_idx.get(key)
        if ref is None:
            mismatches.append({"key": list(key), "reason": "missing_in_csv"})
            continue
        for k in numeric_fields:
            diff = abs(float(row[k]) - float(ref[k]))
            max_abs_diff[k] = max(max_abs_diff[k], diff)
            tol = 1e-4 if k != "wilcoxon_p" else 1e-6
            if diff > tol:
                mismatches.append(
                    {
                        "key": list(key),
                        "field": k,
                        "computed": row[k],
                        "csv": float(ref[k]),
                        "diff": round(diff, 8),
                    }
                )
        if row["loso_most_influential_seq"] != ref["loso_most_influential_seq"]:
            mismatches.append(
                {
                    "key": list(key),
                    "field": "loso_most_influential_seq",
                    "computed": row["loso_most_influential_seq"],
                    "csv": ref["loso_most_influential_seq"],
                }
            )

    return {
        "bootstrap_B": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "tie_tol_t_cm": TIE_T_CM,
        "tie_tol_r_deg": TIE_R_DEG,
        "rows": computed,
        "extra_c3_r_deg_rows": extra_c3_r,
        "cross_verify_paired_csv": {
            "n_rows_checked": len(computed),
            "n_mismatches": len(mismatches),
            "max_abs_diff": {k: round(v, 8) for k, v in max_abs_diff.items()},
            "mismatches": mismatches,
            "all_exact_match": len(mismatches) == 0,
        },
    }


def build_table10_runtime(
    rt_rows: list[dict[str, str]],
    it_rows: list[dict[str, str]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    rt_e2m0 = [r for r in rt_rows if r["cond"] == "E2_PGO_WIN" and r["matcher"] == "M0_LEGACY"]
    it_e2m0 = [r for r in it_rows if r["cond"] == "E2_PGO_WIN" and r["matcher"] == "M0_LEGACY"]

    summary_rows: list[dict[str, Any]] = []
    for m in METHODS:
        rt_m = [r for r in rt_e2m0 if r["method"] == m]
        it_m = [r for r in it_e2m0 if r["method"] == m]
        assert len(rt_m) == 11, f"Expected 11 runtime rows for {m}, got {len(rt_m)}"
        assert len(it_m) == 66, f"Expected 66 iter rows for {m}, got {len(it_m)}"

        coarse_s = sum(
            float(r["t_cand_s"]) + float(r["t_match_s"]) + float(r["t_opt_s"])
            for r in it_m
            if parse_int_flag(r["is_fine"]) == 0
        )
        fine_s = sum(
            float(r["t_cand_s"]) + float(r["t_match_s"]) + float(r["t_opt_s"])
            for r in it_m
            if parse_int_flag(r["is_fine"]) == 1
        )
        c3_total = sum(float(r["t_c3_total_s"]) for r in rt_m)
        dt6_s = sum(float(r["t_dt6_s"]) for r in rt_m)
        cache_prep_s = sum(float(r["t_cache_prep_s"]) for r in rt_m)
        cand_s = sum(float(r["t_cand_search_s"]) for r in rt_m)
        match_s = sum(float(r["t_match_select_s"]) for r in rt_m)
        opt_s = sum(float(r["t_opt_solve_s"]) for r in rt_m)
        total_sum = c3_total + dt6_s
        max_rss_mb = max(float(r["worker_peak_rss_mb"]) for r in rt_m)

        summary_rows.append(
            {
                "method": m,
                "short": METHOD_SHORT[m],
                "n_seqs": 11,
                "coarse_s_total": round(coarse_s, 3),
                "coarse_s_per_seq": round(coarse_s / 11.0, 3),
                "fine_s_total": round(fine_s, 3),
                "fine_s_per_seq": round(fine_s / 11.0, 3),
                "coarse_plus_fine_s_total": round(coarse_s + fine_s, 3),
                "c3_overhead_s_total": round(c3_total - (coarse_s + fine_s), 3),
                "c3_total_s": round(c3_total, 3),
                "c3_total_s_per_seq": round(c3_total / 11.0, 3),
                "cand_search_s_total": round(cand_s, 3),
                "match_select_s_total": round(match_s, 3),
                "opt_solve_s_total": round(opt_s, 3),
                "dt6_s_total": round(dt6_s, 3),
                "dt6_s_per_seq": round(dt6_s / 11.0, 3),
                "total_sum_s": round(total_sum, 3),
                "total_sum_s_per_seq": round(total_sum / 11.0, 3),
                "cache_prep_s_total_shared": round(cache_prep_s, 3),
                "max_rss_mb": round(max_rss_mb, 2),
                "opt_solve_delta_vs_r0_pct": None,  # filled below
                "total_sum_delta_vs_r0_pct": None,  # filled below
            }
        )

    r0_opt = summary_rows[0]["opt_solve_s_total"]
    r0_tot = summary_rows[0]["total_sum_s"]
    for row in summary_rows:
        row["opt_solve_delta_vs_r0_pct"] = round(
            100.0 * (row["opt_solve_s_total"] - r0_opt) / r0_opt, 2
        )
        row["total_sum_delta_vs_r0_pct"] = round(
            100.0 * (row["total_sum_s"] - r0_tot) / r0_tot, 2
        )

    stress_rt = [
        r for r in rt_rows if not (r["cond"] == "E2_PGO_WIN" and r["matcher"] == "M0_LEGACY")
    ]
    all65_c3_plus_dt6 = sum(float(r["t_c3_total_s"]) + float(r["t_dt6_s"]) for r in rt_rows)
    return {
        "e2_m0_all11_rows": summary_rows,
        "runner_meta_wall_time_s": float(meta["elapsed_s"]),
        "workers_used": int(meta["workers_used"]),
        "n_bundles": int(meta["n_bundles"]),
        "n_runs": int(meta["n_runs"]),
        "all65_c3_plus_dt6_cpu_sum_s": round(all65_c3_plus_dt6, 3),
        "all65_max_rss_mb": round(max(float(r["worker_peak_rss_mb"]) for r in rt_rows), 2),
        "stress_extra_10_runs_c3_plus_dt6_s": round(
            sum(float(r["t_c3_total_s"]) + float(r["t_dt6_s"]) for r in stress_rt), 3
        ),
        "note": (
            "runner_meta elapsed_s=51.35s is wall-clock time at workers_used=4 with "
            "exp111 cache resume=true across all 13 bundles (65 runs). "
            "Per-method total_sum_s = c3_total_s + dt6_s (excluding shared cache_prep_s=98.685s). "
            "coarse_s and fine_s are summed from iteration_trace.csv (t_cand_s + t_match_s + t_opt_s); "
            "c3_overhead_s = c3_total_s - (coarse_s + fine_s) covers per-iter guard/logging/projection."
        ),
    }


def build_key_seq_audits(
    e2m0: list[dict[str, str]],
    stress_rows: list[dict[str, str]],
    it_rows: list[dict[str, str]],
) -> dict[str, Any]:
    idx = {(r["seq"], r["method"]): r for r in e2m0}
    key_seqs = ("01", "02", "04", "06", "07")
    per_seq: dict[str, Any] = {}

    for s in key_seqs:
        r0 = idx[(s, "R0_BASELINE")]
        methods_detail = []
        for m in METHODS:
            r = idx[(s, m)]
            methods_detail.append(
                {
                    "method": m,
                    "short": METHOD_SHORT[m],
                    "c3_t_cm": float(r["c3_t_cm"]),
                    "c3_r_deg": float(r["c3_r_deg"]),
                    "c3_tx_cm": float(r["c3_tx_cm"]),
                    "c3_ty_cm": float(r["c3_ty_cm"]),
                    "c3_tz_cm": float(r["c3_tz_cm"]),
                    "c3_n_final": int(r["c3_n_final"]),
                    "c3_deg": parse_int_flag(r["c3_deg"]),
                    "d_c3_vs_r0_cm": round(float(r["c3_t_cm"]) - float(r0["c3_t_cm"]), 4),
                    "dt_t_cm": float(r["dt_t_cm"]),
                    "dt_r_deg": float(r["dt_r_deg"]),
                    "dt_tx_cm": float(r["dt_tx_cm"]),
                    "dt_ty_cm": float(r["dt_ty_cm"]),
                    "dt_tz_cm": float(r["dt_tz_cm"]),
                    "d_dt_vs_r0_cm": round(float(r["dt_t_cm"]) - float(r0["dt_t_cm"]), 4),
                    "joint_ok": parse_int_flag(r["joint_ok"]),
                    "dt_opt_status": int(r["dt_opt_status"]),
                    "dt_hard_discard": parse_int_flag(r["dt_hard_discard"]),
                    "dt_t_update_cm": float(r["dt_t_update_cm"]),
                    "dt_r_update_deg": float(r["dt_r_update_deg"]),
                    "dt_init_med_px": float(r["dt_init_med_px"]),
                    "dt_final_med_px": float(r["dt_final_med_px"]),
                }
            )
        per_seq[s] = {
            "he_t_cm": float(r0["he_t_cm"]),
            "pre_t_cm": float(r0["pre_t_cm"]),
            "c3_t_range_cm": [
                min(x["c3_t_cm"] for x in methods_detail),
                max(x["c3_t_cm"] for x in methods_detail),
            ],
            "dt_t_range_cm": [
                min(x["dt_t_cm"] for x in methods_detail),
                max(x["dt_t_cm"] for x in methods_detail),
            ],
            "methods": methods_detail,
        }

    # Specific audit highlights
    seq02 = per_seq["02"]["methods"]
    seq02_bias = {
        "c3_ty_range_cm": [min(x["c3_ty_cm"] for x in seq02), max(x["c3_ty_cm"] for x in seq02)],
        "dt_ty_range_cm": [min(x["dt_ty_cm"] for x in seq02), max(x["dt_ty_cm"] for x in seq02)],
        "dt_ty_mean_cm": round(float(np.mean([x["dt_ty_cm"] for x in seq02])), 4),
        "ty_jump_dt_minus_c3_range_cm": [
            round(min(x["dt_ty_cm"] - x["c3_ty_cm"] for x in seq02), 4),
            round(max(x["dt_ty_cm"] - x["c3_ty_cm"] for x in seq02), 4),
        ],
        "c3_tz_range_cm": [min(x["c3_tz_cm"] for x in seq02), max(x["c3_tz_cm"] for x in seq02)],
        "dt_tz_range_cm": [min(x["dt_tz_cm"] for x in seq02), max(x["dt_tz_cm"] for x in seq02)],
        "dt_r_range_deg": [min(x["dt_r_deg"] for x in seq02), max(x["dt_r_deg"] for x in seq02)],
        "dt_joint_ok_all_methods": all(x["joint_ok"] == 1 for x in seq02),
        "dt_joint_fail_all_methods": all(x["joint_ok"] == 0 for x in seq02),
        "interpretation": (
            "DT6 removes almost all of Seq 02's C3 tz error (-7.23..-7.15 cm -> +0.18..+0.19 cm) "
            "but introduces a consistent +5.47..+5.49 cm ty bias (+9.35..+9.37 cm shift from C3 ty "
            "-3.88..-3.87 cm) and R=0.201..0.202 deg across all R0..R4."
        ),
    }

    seq01 = per_seq["01"]["methods"]
    seq01_sens = {
        "r0_c3_t_cm": seq01[0]["c3_t_cm"],
        "r0_dt_t_cm": seq01[0]["dt_t_cm"],
        "r4_linear_c3_t_cm": seq01[4]["c3_t_cm"],
        "r4_linear_d_c3_vs_r0_cm": seq01[4]["d_c3_vs_r0_cm"],
        "r4_linear_dt_t_cm": seq01[4]["dt_t_cm"],
        "r4_linear_d_dt_vs_r0_cm": seq01[4]["d_dt_vs_r0_cm"],
        "r4_linear_dt_r_deg": seq01[4]["dt_r_deg"],
        "r4_linear_d_dt_r_vs_r0_deg": round(seq01[4]["dt_r_deg"] - seq01[0]["dt_r_deg"], 4),
        "r2_huber_c3_t_cm": seq01[2]["c3_t_cm"],
        "r2_huber_d_c3_vs_r0_cm": seq01[2]["d_c3_vs_r0_cm"],
        "r2_huber_dt_t_cm": seq01[2]["dt_t_cm"],
        "r2_huber_d_dt_vs_r0_cm": seq01[2]["d_dt_vs_r0_cm"],
        "r1_c2f_d_c3_vs_r0_cm": seq01[1]["d_c3_vs_r0_cm"],
        "r1_c2f_d_dt_vs_r0_cm": seq01[1]["d_dt_vs_r0_cm"],
        "r3_soft_l1_d_c3_vs_r0_cm": seq01[3]["d_c3_vs_r0_cm"],
        "r3_soft_l1_d_dt_vs_r0_cm": seq01[3]["d_dt_vs_r0_cm"],
        "note": (
            f"On highway Seq 01, R1/R2/R3 worsen both C3 "
            f"(+{seq01[1]['d_c3_vs_r0_cm']:.2f}/+{seq01[2]['d_c3_vs_r0_cm']:.2f}/+{seq01[3]['d_c3_vs_r0_cm']:.2f} cm) "
            f"and DT6 (+{seq01[1]['d_dt_vs_r0_cm']:.2f}/+{seq01[2]['d_dt_vs_r0_cm']:.2f}/+{seq01[3]['d_dt_vs_r0_cm']:.2f} cm). "
            f"R4_LINEAR improves C3 slightly by {seq01[4]['d_c3_vs_r0_cm']:+.2f} cm "
            f"({seq01[0]['c3_t_cm']:.2f}->{seq01[4]['c3_t_cm']:.2f} cm) while DT6 is nearly unchanged "
            f"(T {seq01[0]['dt_t_cm']:.2f}->{seq01[4]['dt_t_cm']:.2f} cm, {seq01[4]['d_dt_vs_r0_cm']:+.2f} cm; "
            f"R {seq01[0]['dt_r_deg']:.3f}->{seq01[4]['dt_r_deg']:.3f} deg, "
            f"{seq01[4]['dt_r_deg'] - seq01[0]['dt_r_deg']:+.3f} deg). "
            f"By contrast, the -0.045/-0.046 deg DT6 rotation drops for R3/R4 in Table 9 occur on Seq 04 "
            f"(due to DT6 hard-discard keeping C3 R=0.314/0.313 deg vs R0 DT6 R=0.359 deg)."
        ),
    }

    # Check exact R4/R3 Seq 01 values directly (already in per_seq['01'])
    seq01_sens["r4_linear_d_dt_r_vs_r0_deg"] = round(seq01[4]["dt_r_deg"] - seq01[0]["dt_r_deg"], 4)
    seq01_sens["r3_soft_l1_d_dt_r_vs_r0_deg"] = round(seq01[3]["dt_r_deg"] - seq01[0]["dt_r_deg"], 4)

    seq06 = per_seq["06"]["methods"]
    seq07 = per_seq["07"]["methods"]
    seq06_07 = {
        "seq06_max_abs_d_c3_cm": round(max(abs(x["d_c3_vs_r0_cm"]) for x in seq06), 4),
        "seq06_max_abs_d_dt_cm": round(max(abs(x["d_dt_vs_r0_cm"]) for x in seq06), 4),
        "seq06_all_joint_ok": all(x["joint_ok"] == 1 for x in seq06),
        "seq07_max_abs_d_c3_cm": round(max(abs(x["d_c3_vs_r0_cm"]) for x in seq07), 4),
        "seq07_max_abs_d_dt_cm": round(max(abs(x["d_dt_vs_r0_cm"]) for x in seq07), 4),
        "seq07_all_joint_ok": all(x["joint_ok"] == 1 for x in seq07),
    }

    # Surface -> DT6 carryover across all 44 non-R0 E2/M0 paired deltas (and Normal_9 / all 11)
    def _carryover_stats(subset_name: str, seqs: tuple[str, ...]) -> dict[str, Any]:
        dc3, ddt = [], []
        amplified_big = []
        for s in seqs:
            r0 = idx[(s, "R0_BASELINE")]
            for m in METHODS[1:]:
                r = idx[(s, m)]
                dc = float(r["c3_t_cm"]) - float(r0["c3_t_cm"])
                dd = float(r["dt_t_cm"]) - float(r0["dt_t_cm"])
                dc3.append(dc)
                ddt.append(dd)
                if abs(dc) > 1.0 or abs(dd) > 1.0:
                    amplified_big.append(
                        {
                            "seq": s,
                            "method": m,
                            "d_c3_cm": round(dc, 4),
                            "d_dt_cm": round(dd, 4),
                            "dt_hard_discard": parse_int_flag(r["dt_hard_discard"]),
                        }
                    )
        a_c = np.asarray(dc3, dtype=np.float64)
        a_d = np.asarray(ddt, dtype=np.float64)
        pr = pearsonr(a_c, a_d) if np.std(a_c) > 0 and np.std(a_d) > 0 else None
        sr = spearmanr(a_c, a_d) if np.std(a_c) > 0 and np.std(a_d) > 0 else None
        return {
            "subset": subset_name,
            "n_pairs": len(dc3),
            "pearson_r": round(float(pr.statistic), 4) if pr is not None else None,
            "pearson_p": round(float(pr.pvalue), 6) if pr is not None else None,
            "spearman_rho": round(float(sr.statistic), 4) if sr is not None else None,
            "spearman_p": round(float(sr.pvalue), 6) if sr is not None else None,
            "mean_abs_d_c3_cm": round(float(np.mean(np.abs(a_c))), 4),
            "mean_abs_d_dt_cm": round(float(np.mean(np.abs(a_d))), 4),
            "max_abs_d_c3_cm": round(float(np.max(np.abs(a_c))), 4),
            "max_abs_d_dt_cm": round(float(np.max(np.abs(a_d))), 4),
            "large_shifts_gt_1cm": amplified_big,
        }

    # Seq 04 E2/M0 iteration trajectory highlight (where does basin jump happen?)
    seq04_traj: dict[str, list[dict[str, Any]]] = {}
    for m in METHODS:
        rows_m = sorted(
            [
                r
                for r in it_rows
                if r["seq"] == "04"
                and r["cond"] == "E2_PGO_WIN"
                and r["matcher"] == "M0_LEGACY"
                and r["method"] == m
            ],
            key=lambda x: int(x["iter"]),
        )
        seq04_traj[m] = [
            {
                "iter": int(r["iter"]),
                "stage": r["stage"],
                "loss_family": r["loss_family"],
                "f_scale": float(r["f_scale"]),
                "acc_dtx_cm": round(float(r["acc_dtx_cm"]), 2),
                "acc_dty_cm": round(float(r["acc_dty_cm"]), 2),
                "acc_dtz_cm": round(float(r["acc_dtz_cm"]), 2),
                "acc_dphi_deg": round(float(r["acc_dphi_deg"]), 4),
                "eig_irls_0": round(float(r["eig_irls_0"]), 2),
                "n_total": int(r["n_total"]),
                "opt_status": int(r["opt_status"]),
            }
            for r in rows_m
        ]

    return {
        "per_seq": per_seq,
        "seq02_dt6_ty_bias": seq02_bias,
        "seq01_sensitivity": seq01_sens,
        "seq06_07_regression_check": seq06_07,
        "seq04_e2_m0_iteration_trace": seq04_traj,
        "carryover_c3_to_dt6": {
            "All_11": _carryover_stats("All_11", SUBSETS["All_11"]),
            "Normal_9": _carryover_stats("Normal_9", SUBSETS["Normal_9"]),
            "Remaining_7": _carryover_stats("Remaining_7", SUBSETS["Remaining_7"]),
        },
        "seq04_all_conditions_summary": [
            {
                "cond": r["cond"],
                "matcher": r["matcher"],
                "method": r["method"],
                "c3_t_cm": float(r["c3_t_cm"]),
                "c3_tz_cm": float(r["c3_tz_cm"]),
                "dt_t_cm": float(r["dt_t_cm"]),
                "dt_opt_status": int(r["dt_opt_status"]),
                "dt_hard_discard": parse_int_flag(r["dt_hard_discard"]),
                "dt_t_update_cm": float(r["dt_t_update_cm"]),
            }
            for r in stress_rows
        ],
    }


def build_solver_status_audit(
    cal_rows: list[dict[str, str]],
    it_rows: list[dict[str, str]],
) -> dict[str, Any]:
    dt_dist = Counter(
        (int(r["dt_opt_status"]), parse_int_flag(r["dt_opt_ok"]), parse_int_flag(r["dt_hard_discard"]))
        for r in cal_rows
    )
    dt_non_status2 = [
        {
            "seq": r["seq"],
            "cond": r["cond"],
            "matcher": r["matcher"],
            "method": r["method"],
            "c3_t_cm": float(r["c3_t_cm"]),
            "dt_t_cm": float(r["dt_t_cm"]),
            "dt_r_deg": float(r["dt_r_deg"]),
            "dt_opt_status": int(r["dt_opt_status"]),
            "dt_opt_ok": parse_int_flag(r["dt_opt_ok"]),
            "dt_hard_discard": parse_int_flag(r["dt_hard_discard"]),
            "dt_t_update_cm": float(r["dt_t_update_cm"]),
            "dt_r_update_deg": float(r["dt_r_update_deg"]),
            "dt_init_med_px": float(r["dt_init_med_px"]),
            "dt_final_med_px": float(r["dt_final_med_px"]),
            "dt_oob_ratio": float(r["dt_oob_ratio"]),
        }
        for r in cal_rows
        if int(r["dt_opt_status"]) != 2 or parse_int_flag(r["dt_hard_discard"]) != 0
    ]
    c3_status_dist = Counter(r["c3_status"] for r in cal_rows)
    c3_deg_count = sum(parse_int_flag(r["c3_deg"]) for r in cal_rows)
    c3_obs_dim_dist = Counter(int(r["c3_obs_dim"]) for r in cal_rows)
    dt_oob_max = max(float(r["dt_oob_ratio"]) for r in cal_rows)
    dt_oob_nonzero = sum(1 for r in cal_rows if float(r["dt_oob_ratio"]) > 0.0)

    # Iteration trace audit (all 390 rows)
    it_opt_status_dist = Counter(int(r["opt_status"]) for r in it_rows)
    it_opt_ok_dist = Counter(parse_int_flag(r["opt_ok"]) for r in it_rows)
    it_rej_dist = Counter(parse_int_flag(r["update_rejected"]) for r in it_rows)
    it_deg_dist = Counter(parse_int_flag(r["degenerate"]) for r in it_rows)
    it_obs_dim_dist = Counter(int(r["obs_dim"]) for r in it_rows)
    it_rot_ok_dist = Counter(parse_int_flag(r["rot_ok"]) for r in it_rows)
    it_schur_deg_dist = Counter(parse_int_flag(r["schur_deg"]) for r in it_rows)
    it_status_by_method = {
        m: dict(
            sorted(
                Counter(str(int(r["opt_status"])) for r in it_rows if r["method"] == m).items()
            )
        )
        for m in METHODS
    }
    it_status_by_stage = {
        st: dict(
            sorted(
                Counter(
                    str(int(r["opt_status"]))
                    for r in it_rows
                    if (int(r["is_fine"]) == (1 if st == "Fine" else 0))
                ).items()
            )
        )
        for st in ("Coarse", "Fine")
    }
    it_status1_cases = [
        {
            "seq": r["seq"],
            "cond": r["cond"],
            "matcher": r["matcher"],
            "method": r["method"],
            "iter": int(r["iter"]),
            "stage": r["stage"],
            "opt_nfev": int(r["opt_nfev"]),
            "opt_optimality": float(r["opt_optimality"]),
        }
        for r in it_rows
        if int(r["opt_status"]) == 1
    ]

    return {
        "dt6_audit_65_runs": {
            "n_runs": len(cal_rows),
            "status_ok_discard_counts": [
                {
                    "dt_opt_status": k[0],
                    "dt_opt_ok": k[1],
                    "dt_hard_discard": k[2],
                    "count": v,
                }
                for k, v in sorted(dt_dist.items())
            ],
            "n_hard_discard": sum(
                parse_int_flag(r["dt_hard_discard"]) for r in cal_rows
            ),
            "n_opt_ok": sum(parse_int_flag(r["dt_opt_ok"]) for r in cal_rows),
            "dt_oob_ratio_max": round(dt_oob_max, 4),
            "dt_oob_ratio_nonzero_count": dt_oob_nonzero,
            "non_status2_or_discard_cases": dt_non_status2,
        },
        "c3_final_audit_65_runs": {
            "c3_status_dist": dict(c3_status_dist),
            "c3_deg_count": c3_deg_count,
            "c3_obs_dim_dist": {str(k): v for k, v in sorted(c3_obs_dim_dist.items())},
        },
        "iteration_trace_audit_390_iters": {
            "n_rows": len(it_rows),
            "opt_status_dist": {str(k): v for k, v in sorted(it_opt_status_dist.items())},
            "opt_ok_dist": {str(k): v for k, v in sorted(it_opt_ok_dist.items())},
            "update_rejected_dist": {str(k): v for k, v in sorted(it_rej_dist.items())},
            "degenerate_dist": {str(k): v for k, v in sorted(it_deg_dist.items())},
            "obs_dim_dist": {str(k): v for k, v in sorted(it_obs_dim_dist.items())},
            "rot_ok_dist": {str(k): v for k, v in sorted(it_rot_ok_dist.items())},
            "schur_deg_dist": {str(k): v for k, v in sorted(it_schur_deg_dist.items())},
            "opt_status_by_method": it_status_by_method,
            "opt_status_by_stage": it_status_by_stage,
            "opt_status_1_cases": it_status1_cases,
        },
    }


def main() -> None:
    meta = json.loads((RESULTS_DIR / "runner_meta.json").read_text(encoding="utf-8"))
    cal_rows = read_csv_rows(RESULTS_DIR / "calibration_per_condition.csv")
    it_rows = read_csv_rows(RESULTS_DIR / "iteration_trace.csv")
    stress_rows = read_csv_rows(RESULTS_DIR / "stress_test.csv")
    paired_csv_rows = read_csv_rows(RESULTS_DIR / "paired_comparison.csv")
    obs_rows = read_csv_rows(RESULTS_DIR / "observability_comparison.csv")
    rt_rows = read_csv_rows(RESULTS_DIR / "runtime.csv")

    assert len(cal_rows) == 65, len(cal_rows)
    assert len(it_rows) == 390, len(it_rows)
    assert len(stress_rows) == 15, len(stress_rows)
    assert len(obs_rows) == 105, len(obs_rows)
    assert len(rt_rows) == 65, len(rt_rows)

    e2m0 = [r for r in cal_rows if r["cond"] == "E2_PGO_WIN" and r["matcher"] == "M0_LEGACY"]
    assert len(e2m0) == 55, len(e2m0)

    table1 = build_table1_solver_config(meta)
    table4 = build_table4_c3_per_seq(e2m0)
    table5 = build_table5_dt6_per_seq(e2m0)
    table6 = build_table6_overall_and_verify(e2m0, meta["overall_table"])
    table7 = build_table7_stress_test(stress_rows)
    table8 = build_table8_obs_vs_degguard(obs_rows)
    table9 = build_table9_paired_and_verify(e2m0, paired_csv_rows)
    table10 = build_table10_runtime(rt_rows, it_rows, meta)
    key_audits = build_key_seq_audits(e2m0, stress_rows, it_rows)
    status_audit = build_solver_status_audit(cal_rows, it_rows)

    output = {
        "experiment": meta["experiment"],
        "config_version": meta["config_version"],
        "config_hash": meta["config_hash"],
        "source_dir": str(RESULTS_DIR),
        "r0_regression_check": {
            "n_targets": sum(
                1 for r in meta["r0_regression_summary"] if r["r0_d_c3_cm"] != ""
            ),
            "all_zero_diff": all(
                float(r["r0_d_c3_cm"]) == 0.0
                and float(r["r0_d_dt_cm"]) == 0.0
                and int(r["r0_n_match"]) == 1
                and int(r["r0_deg_match"]) == 1
                for r in meta["r0_regression_summary"]
                if r["r0_d_c3_cm"] != ""
            ),
            "targets": [r for r in meta["r0_regression_summary"] if r["r0_d_c3_cm"] != ""],
        },
        "table1_solver_config": table1,
        "table4_c3_per_seq_e2_m0": table4,
        "table5_dt6_per_seq_e2_m0": table5,
        "table6_overall_summary": table6,
        "table7_stress_test_seq04": table7,
        "table8_robust_loss_vs_degguard": table8,
        "table9_paired_statistics": table9,
        "table10_runtime": table10,
        "key_seq_audits": key_audits,
        "solver_status_and_discard_audit": status_audit,
    }

    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Compact verification stdout
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print("R0 regression all_zero_diff:", output["r0_regression_check"]["all_zero_diff"])
    print("Table 6 cross-verify meta overall:", table6["cross_verify_meta_overall"])
    print("Table 9 cross-verify paired_comparison.csv:", table9["cross_verify_paired_csv"])
    print("DT6 hard discards:", status_audit["dt6_audit_65_runs"]["n_hard_discard"])
    print("Iter trace opt_status:", status_audit["iteration_trace_audit_390_iters"]["opt_status_dist"])
    print("Iter trace update_rejected:", status_audit["iteration_trace_audit_390_iters"]["update_rejected_dist"])
    print("Obs global guard_changed_sum:", table8["global_guard_changed_sum"],
          "max_diff_update_cm:", table8["global_max_diff_update_cm"])


if __name__ == "__main__":
    main()
