#!/usr/bin/env python3
"""SPADE-EXP-110 statistical evaluation helpers (overall summary & paired comparisons).

Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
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

from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from exp110_common import METHODS, SUBSETS, TIE_R_DEG, TIE_T_CM

PAIRED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("M1-M0", "M1_GATE_FIRST", "M0_LEGACY"),
    ("M2-M1", "M2_MIN_PERP", "M1_GATE_FIRST"),
    ("M3-M2", "M3_FINITE_PATCH", "M2_MIN_PERP"),
    ("M3-M1", "M3_FINITE_PATCH", "M1_GATE_FIRST"),
    ("M4-M3", "M4_OBS_RAY", "M3_FINITE_PATCH"),
    ("M2-M0", "M2_MIN_PERP", "M0_LEGACY"),
    ("M3-M0", "M3_FINITE_PATCH", "M0_LEGACY"),
    ("M4-M0", "M4_OBS_RAY", "M0_LEGACY"),
)


def extract_dt6_diag_fields(dt_dg: dict[str, Any]) -> dict[str, Any]:
    """Map exact keys returned by eval_p1_ablation_all11.solve_dt_refine_v2."""
    opt_success = bool(dt_dg.get("opt_success", False))
    opt_status = dt_dg.get("opt_status")
    med_dt_px = dt_dg.get("med_dt_px")
    return {
        "dt_n": int(dt_dg.get("n_dt", 0)),
        "dt_med_px": float("nan") if med_dt_px is None else round(float(med_dt_px), 4),
        "dt_oob_ratio": round(float(dt_dg.get("oob_ratio", 0.0)), 4),
        "dt_opt_success": int(opt_success),
        "dt_opt_status": "" if opt_status is None else int(opt_status),
        "dt_hard_discard": int(not opt_success),
        "dt_nfev": -1,  # not exposed by solve_dt_refine_v2
    }


def _row_method(row: dict[str, Any]) -> str:
    return str(row.get("method", row.get("mode", "")))


def compute_overall_table(
    calib_e2: list[dict[str, Any]],
    subsets: dict[str, tuple[str, ...]] = SUBSETS,
    methods: tuple[str, ...] = METHODS,
) -> list[dict[str, Any]]:
    """Compute per-(subset, method) aggregate metrics on E2_PGO_WIN rows."""
    rows: list[dict[str, Any]] = []
    for sub_name, seqs in subsets.items():
        seq_set = set(seqs)
        for method in methods:
            sub = [r for r in calib_e2 if r.get("seq") in seq_set and _row_method(r) == method]
            if not sub:
                continue
            c3_t = np.asarray([float(r["c3_t_cm"]) for r in sub], dtype=np.float64)
            c3_r = np.asarray([float(r["c3_r_deg"]) for r in sub], dtype=np.float64)
            dt_t = np.asarray([float(r["dt_t_cm"]) for r in sub], dtype=np.float64)
            dt_r = np.asarray([float(r["dt_r_deg"]) for r in sub], dtype=np.float64)
            n_deg = int(sum(int(bool(r.get("c3_deg", 0))) for r in sub))
            rows.append({
                "subset": sub_name,
                "method": method,
                "n": len(sub),
                "c3_mean_t_cm": round(float(np.mean(c3_t)), 4),
                "c3_med_t_cm": round(float(np.median(c3_t)), 4),
                "c3_rmse_t_cm": round(float(np.sqrt(np.mean(c3_t ** 2))), 4),
                "c3_max_t_cm": round(float(np.max(c3_t)), 4),
                "c3_mean_r_deg": round(float(np.mean(c3_r)), 4),
                "c3_med_r_deg": round(float(np.median(c3_r)), 4),
                "dt_mean_t_cm": round(float(np.mean(dt_t)), 4),
                "dt_med_t_cm": round(float(np.median(dt_t)), 4),
                "dt_rmse_t_cm": round(float(np.sqrt(np.mean(dt_t ** 2))), 4),
                "dt_max_t_cm": round(float(np.max(dt_t)), 4),
                "dt_mean_r_deg": round(float(np.mean(dt_r)), 4),
                "dt_med_r_deg": round(float(np.median(dt_r)), 4),
                "lt_5cm": int(np.sum(dt_t < 5.0)),
                "lt_10cm": int(np.sum(dt_t < 10.0)),
                "lt_02deg": int(np.sum(dt_r < 0.2)),
                "joint_ok": int(np.sum((dt_t < 5.0) & (dt_r < 0.2))),
                "n_deg": n_deg,
            })
    return rows


def _paired_stats(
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
    }


def compute_paired_comparisons(
    calib_e2: list[dict[str, Any]],
    subsets: dict[str, tuple[str, ...]] = SUBSETS,
    n_boot: int = 10000,
    seed: int = 0,
    comparisons: tuple[tuple[str, str, str], ...] = PAIRED_COMPARISONS,
) -> list[dict[str, Any]]:
    """Compute paired bootstrap CI, Wilcoxon p-value, and win/loss/tie counts.

    Negative delta (new - old < -tie_tol) counts as an improvement.
    """
    idx = {(str(r["seq"]), _row_method(r)): r for r in calib_e2}
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for sub_name, seqs in subsets.items():
        for metric_col, tie_tol in (
            ("c3_t_cm", TIE_T_CM),
            ("dt_t_cm", TIE_T_CM),
            ("dt_r_deg", TIE_R_DEG),
        ):
            for cname, m_new, m_old in comparisons:
                ds = [
                    float(idx[(s, m_new)][metric_col]) - float(idx[(s, m_old)][metric_col])
                    for s in seqs
                    if (s, m_new) in idx and (s, m_old) in idx
                ]
                if not ds:
                    continue
                st = _paired_stats(ds, tie_tol, rng, n_boot)
                rows.append({
                    "subset": sub_name,
                    "metric": metric_col,
                    "comparison": cname,
                    "new_method": m_new,
                    "ref_method": m_old,
                    "tie_tol": tie_tol,
                    **st,
                })
    return rows
