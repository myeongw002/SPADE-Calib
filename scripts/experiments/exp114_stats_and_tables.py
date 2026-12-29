#!/usr/bin/env python3
"""SPADE-EXP-114 Agent E: Statistics, Baseline Regression, and Publication Tables.

Strictly read-only on src/, exp114_common.py, prior results/*, and prior exp104..113
scripts. No figures/plotting. Generates exact CSV/JSON deliverables from checkpoint
JSONs in inits_dir and runs_dir (handling I1 & I2 defensively).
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
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import (  # noqa: E402
    ALL_SEQS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CORE_CONDITIONS,
    DEFAULT_ALL11_CACHE,
    DT_BUDGETS_114F,
    DT_DEFAULT_BUDGET,
    EXP111_CKPT_DIR,
    EXP113C_F384_I2_REF,
    EXP113_PART_C_CACHE,
    INITS_CACHE_DIR,
    N0_POSE,
    N1_STATUS,
    OUT_DIR,
    RUNS_CACHE_DIR,
    SUBSETS,
    classify_failure,
    eval_pose_vs_gt,
    pose_distance_se3,
    write_csv_rows,
    write_json_atomic,
)

# ---------------------------------------------------------------------------
# Frozen Constants & Table Specifications
# ---------------------------------------------------------------------------
TIE_TOL_T_CM: float = 0.01
TIE_TOL_R_DEG: float = 0.001

FAILURE_CODES: tuple[str, ...] = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
ITERS: tuple[str, ...] = ("I1", "I2")

BUDGET_CONDITIONS_114F: tuple[str, ...] = (
    "A0_GT_DT",
    "A1_NOMINAL_N0_DT",
    "A2_GLOBAL_HE_DT",
    "A3_MULTI_HE_DT",
    "A6_MULTI_HE_GROUND_DT",
    "A5_MULTI_HE_SURFACE_DT",
)

FACTORIAL_SPECS: tuple[dict[str, str], ...] = (
    {
        "condition": "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        "he_init": "Global_HE",
        "surface_scale": "Global_Scale_Fixed_Windows",
        "fixed_window_note": "Global scale applied to fixed local windows; isolates metric structure under Global HE.",
    },
    {
        "condition": "A4b_GLOBAL_INIT_MULTI_SCALE",
        "he_init": "Global_HE",
        "surface_scale": "Multi_Scale",
        "fixed_window_note": "Multi-scale segments initialized from Global HE.",
    },
    {
        "condition": "A5b_MULTI_INIT_GLOBAL_SCALE",
        "he_init": "Multi_HE",
        "surface_scale": "Global_Scale_Fixed_Windows",
        "fixed_window_note": "Global scale applied to fixed local windows; initialized from Multi HE.",
    },
    {
        "condition": "A5_MULTI_HE_SURFACE_DT",
        "he_init": "Multi_HE",
        "surface_scale": "Multi_Scale",
        "fixed_window_note": "Default full multi-scale pipeline (matches EXP-113C F384 baseline).",
    },
)

# Section-9 paired comparisons: (comparison_id, ref_cond, cand_cond, label, is_oracle_comp)
SECTION9_COMPARISONS: tuple[tuple[str, str, str, str, int], ...] = (
    ("multi_scale_he_effect", "A2_GLOBAL_HE_DT", "A3_MULTI_HE_DT", "Multi-scale HE effect (A3 - A2)", 0),
    ("surface_total_effect", "A3_MULTI_HE_DT", "A5_MULTI_HE_SURFACE_DT", "Surface total effect (A5 - A3)", 0),
    ("ground_pre_effect", "A3_MULTI_HE_DT", "A6_MULTI_HE_GROUND_DT", "Ground Pre effect (A6 - A3)", 0),
    ("p2plane_pure_effect", "A6_MULTI_HE_GROUND_DT", "A5_MULTI_HE_SURFACE_DT", "P2Plane pure effect (A5 - A6)", 0),
    (
        "multiscale_metric_under_global_he",
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        "A4b_GLOBAL_INIT_MULTI_SCALE",
        "Multi-scale metric under Global HE (A4b - A4a)",
        0,
    ),
    (
        "multiscale_metric_under_multi_he",
        "A5b_MULTI_INIT_GLOBAL_SCALE",
        "A5_MULTI_HE_SURFACE_DT",
        "Multi-scale metric under Multi HE (A5 - A5b)",
        0,
    ),
    (
        "he_init_under_global_scale",
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        "A5b_MULTI_INIT_GLOBAL_SCALE",
        "HE init effect under Global scale (A5b - A4a)",
        0,
    ),
    (
        "he_init_under_multi_scale",
        "A4b_GLOBAL_INIT_MULTI_SCALE",
        "A5_MULTI_HE_SURFACE_DT",
        "HE init effect under Multi scale (A5 - A4b)",
        0,
    ),
    ("he_translation_effect", "A7_ROT_HE_ZERO_T_DT", "A3_MULTI_HE_DT", "HE translation effect (A3 - A7)", 0),
    ("full_pipeline_vs_nominal_n0", "A1_NOMINAL_N0_DT", "A5_MULTI_HE_SURFACE_DT", "Full pipeline vs Nominal N0 (A5 - A1)", 0),
    ("oracle_diagnostic_vs_a5", "A0_GT_DT", "A5_MULTI_HE_SURFACE_DT", "Oracle diagnostic gap (A5 - A0)", 1),
)

# Canonical init rows for Table 2
INIT_ROW_SPECS: tuple[tuple[str, str, tuple[str, ...], int], ...] = (
    ("N0", "A1_NOMINAL_N0_DT", ("N0", "n0", "nominal_n0", "A1_NOMINAL_N0_DT"), 0),
    ("N1", "N1_UNAVAILABLE", ("N1", "n1", "nominal_n1"), 0),
    ("Global_HE", "A2_GLOBAL_HE_DT", ("Global_HE", "global_he", "he_global", "he_glob", "X_he_global", "A2_GLOBAL_HE_DT"), 0),
    ("Multi_HE", "A3_MULTI_HE_DT", ("Multi_HE", "multi_he", "he_multi", "X_he_multi", "A3_MULTI_HE_DT"), 0),
    ("Ground_Pre", "A6_MULTI_HE_GROUND_DT", ("Ground_Pre", "ground_pre", "gnd_pre", "X_gnd_pre", "A6_MULTI_HE_GROUND_DT"), 0),
    (
        "A4a_Surface_C3",
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        ("A4a_Surface_C3", "A4a", "a4a", "A4a_GLOBAL_SCALE_FIXED_WINDOWS", "X_c3_a4a"),
        0,
    ),
    (
        "A4b_Surface_C3",
        "A4b_GLOBAL_INIT_MULTI_SCALE",
        ("A4b_Surface_C3", "A4b", "a4b", "A4b_GLOBAL_INIT_MULTI_SCALE", "X_c3_a4b"),
        0,
    ),
    (
        "A5b_Surface_C3",
        "A5b_MULTI_INIT_GLOBAL_SCALE",
        ("A5b_Surface_C3", "A5b", "a5b", "A5b_MULTI_INIT_GLOBAL_SCALE", "X_c3_a5b"),
        0,
    ),
    (
        "A5_Surface_C3",
        "A5_MULTI_HE_SURFACE_DT",
        ("A5_Surface_C3", "A5", "a5", "surface_c3", "X_c3", "A5_MULTI_HE_SURFACE_DT", "X_c3_a5"),
        0,
    ),
    (
        "A7_Rot_HE_Zero_T",
        "A7_ROT_HE_ZERO_T_DT",
        ("A7_Rot_HE_Zero_T", "A7", "a7", "rot_he_zero_t", "X_he_rot_zero_t", "A7_ROT_HE_ZERO_T_DT"),
        0,
    ),
)

HISTORICAL_EXP106_RUNTIME_CSV = ROOT / "results/exp106_plane_extraction_scope_20261228/runtime.csv"
HISTORICAL_EXP113_RUNTIME_JSON = ROOT / "results/exp113_feature_recovery_dt_scaling_20261229/runtime_summary.json"


# ---------------------------------------------------------------------------
# Numeric & Formatting Helpers (zero NaN/Inf leakage)
# ---------------------------------------------------------------------------
def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _to_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return int(round(v))


def _fmt_float(val: Any, ndigits: int = 6) -> float | str:
    v = _to_float(val)
    return "" if v is None else round(v, ndigits)


def _fmt_int(val: Any) -> int | str:
    v = _to_int(val)
    return "" if v is None else v


def _is_mat4(x: Any) -> bool:
    if x is None:
        return False
    try:
        arr = np.asarray(x, dtype=np.float64)
        return arr.shape == (4, 4) and bool(np.all(np.isfinite(arr)))
    except (TypeError, ValueError):
        return False


def _as_mat4(x: Any) -> np.ndarray | None:
    if not _is_mat4(x):
        return None
    return np.asarray(x, dtype=np.float64)


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Statistical Primitives (exact & deterministic)
# ---------------------------------------------------------------------------
def bootstrap_mean_ci(
    diffs: np.ndarray | list[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """Deterministic sequence-level percentile bootstrap CI for the mean difference."""
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return None, None
    if n == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = arr[idx].mean(axis=1)
    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)
    lo, hi = np.percentile(boot_means, [lo_pct, hi_pct])
    return float(lo), float(hi)


def mcnemar_exact_test(a_ok: np.ndarray | list[int], b_ok: np.ndarray | list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (diff = b - a)."""
    a = np.asarray(a_ok, dtype=np.int64)
    b = np.asarray(b_ok, dtype=np.int64)
    if a.shape != b.shape or len(a) == 0:
        return {
            "n00": 0,
            "n01": 0,
            "n10": 0,
            "n11": 0,
            "delta_count": 0,
            "delta_rate": None,
            "p_value": None,
        }
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))  # cand gained
    n10 = int(np.sum((a == 1) & (b == 0)))  # cand lost
    n11 = int(np.sum((a == 1) & (b == 1)))
    k = n01 + n10
    p_val = 1.0 if k == 0 else float(binomtest(min(n01, n10), k, p=0.5, alternative="two-sided").pvalue)
    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "delta_count": n01 - n10,
        "delta_rate": float((n01 - n10) / len(a)),
        "p_value": p_val,
    }


def wilcoxon_paired_with_ties(
    diffs: np.ndarray | list[float],
    *,
    tie_tol: float,
) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with explicit tie tolerance.

    Sign convention: diff = cand - ref.
    n_imp: diff < -tie_tol (cand has strictly lower error than ref).
    n_deg: diff > +tie_tol (cand has strictly higher error than ref).
    n_tie: |diff| <= tie_tol.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n_imp": 0, "n_deg": 0, "n_tie": 0, "wilcoxon_p": None}
    n_imp = int(np.sum(arr < -tie_tol))
    n_deg = int(np.sum(arr > tie_tol))
    n_tie = int(np.sum(np.abs(arr) <= tie_tol))
    nz = arr[np.abs(arr) > tie_tol]
    if len(nz) == 0:
        return {"n_imp": n_imp, "n_deg": n_deg, "n_tie": n_tie, "wilcoxon_p": 1.0}
    try:
        res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="auto")
        p_val = _to_float(res.pvalue)
    except ValueError:
        try:
            res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="approx")
            p_val = _to_float(res.pvalue)
        except Exception:
            p_val = 1.0
    if p_val is None:
        p_val = 1.0
    return {"n_imp": n_imp, "n_deg": n_deg, "n_tie": n_tie, "wilcoxon_p": float(p_val)}


def compute_loso(seqs: list[str], diffs: np.ndarray) -> dict[str, Any]:
    """Leave-one-sequence-out sensitivity of the mean difference."""
    n = len(diffs)
    if n == 0:
        return {"loso_min": None, "loso_max": None, "loso_most_inf_seq": ""}
    if n == 1:
        return {"loso_min": float(diffs[0]), "loso_max": float(diffs[0]), "loso_most_inf_seq": seqs[0]}
    full_mean = float(np.mean(diffs))
    total = float(np.sum(diffs))
    loso_means = [(total - float(diffs[i])) / (n - 1) for i in range(n)]
    deviations = [abs(m - full_mean) for m in loso_means]
    most_idx = int(np.argmax(deviations))
    return {
        "loso_min": float(min(loso_means)),
        "loso_max": float(max(loso_means)),
        "loso_most_inf_seq": seqs[most_idx],
    }


def compute_paired_stats(
    seqs: list[str],
    ref_vals: list[float],
    cand_vals: list[float],
    *,
    tie_tol: float,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Full sequence-level paired statistics (diff = cand - ref)."""
    pairs = [
        (s, float(r), float(c))
        for s, r, c in zip(seqs, ref_vals, cand_vals)
        if _to_float(r) is not None and _to_float(c) is not None
    ]
    if not pairs:
        return {
            "n_paired": 0,
            "mean_ref": None,
            "mean_cand": None,
            "mean_diff": None,
            "med_diff": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "wilcoxon_p": None,
            "n_imp": 0,
            "n_deg": 0,
            "n_tie": 0,
            "loso_min": None,
            "loso_max": None,
            "loso_most_inf_seq": "",
        }
    p_seqs = [p[0] for p in pairs]
    r_arr = np.array([p[1] for p in pairs], dtype=np.float64)
    c_arr = np.array([p[2] for p in pairs], dtype=np.float64)
    diffs = c_arr - r_arr
    ci_lo, ci_hi = bootstrap_mean_ci(diffs, n_resamples=n_resamples, seed=seed)
    wx = wilcoxon_paired_with_ties(diffs, tie_tol=tie_tol)
    loso = compute_loso(p_seqs, diffs)
    return {
        "n_paired": len(pairs),
        "mean_ref": float(np.mean(r_arr)),
        "mean_cand": float(np.mean(c_arr)),
        "mean_diff": float(np.mean(diffs)),
        "med_diff": float(np.median(diffs)),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "wilcoxon_p": wx["wilcoxon_p"],
        "n_imp": wx["n_imp"],
        "n_deg": wx["n_deg"],
        "n_tie": wx["n_tie"],
        "loso_min": loso["loso_min"],
        "loso_max": loso["loso_max"],
        "loso_most_inf_seq": loso["loso_most_inf_seq"],
    }


# ---------------------------------------------------------------------------
# Defensive Checkpoint Discovery & Normalization
# ---------------------------------------------------------------------------
def _complete_eval_dict(raw_eval: dict[str, Any] | None, X: np.ndarray | None, X_gt: np.ndarray | None) -> dict[str, Any]:
    """Build consistent Section-12 eval metrics from pose pair or precomputed eval dict."""
    if X is not None and X_gt is not None:
        return eval_pose_vs_gt(X, X_gt)
    d = raw_eval if isinstance(raw_eval, dict) else {}
    t_cm = _to_float(d.get("t_cm"))
    r_deg = _to_float(d.get("r_deg"))
    out: dict[str, Any] = {
        "t_cm": t_cm,
        "r_deg": r_deg,
        "tx_cm": _to_float(d.get("tx_cm")),
        "ty_cm": _to_float(d.get("ty_cm")),
        "tz_cm": _to_float(d.get("tz_cm")),
        "rx_deg": _to_float(d.get("rx_deg")),
        "ry_deg": _to_float(d.get("ry_deg")),
        "rz_deg": _to_float(d.get("rz_deg")),
    }
    if t_cm is not None:
        out["t_lt_2"] = _to_int(d.get("t_lt_2")) if d.get("t_lt_2") is not None else int(t_cm < 2.0)
        out["t_lt_3"] = _to_int(d.get("t_lt_3")) if d.get("t_lt_3") is not None else int(t_cm < 3.0)
        out["t_lt_5"] = _to_int(d.get("t_lt_5")) if d.get("t_lt_5") is not None else int(t_cm < 5.0)
        out["t_lt_10"] = _to_int(d.get("t_lt_10")) if d.get("t_lt_10") is not None else int(t_cm < 10.0)
    else:
        for k in ("t_lt_2", "t_lt_3", "t_lt_5", "t_lt_10"):
            out[k] = _to_int(d.get(k))
    if r_deg is not None:
        out["r_lt_01"] = _to_int(d.get("r_lt_01")) if d.get("r_lt_01") is not None else int(r_deg < 0.1)
        out["r_lt_02"] = _to_int(d.get("r_lt_02")) if d.get("r_lt_02") is not None else int(r_deg < 0.2)
        out["r_lt_05"] = _to_int(d.get("r_lt_05")) if d.get("r_lt_05") is not None else int(r_deg < 0.5)
    else:
        for k in ("r_lt_01", "r_lt_02", "r_lt_05"):
            out[k] = _to_int(d.get(k))
    if t_cm is not None and r_deg is not None:
        j5 = d.get("joint_5_02") if d.get("joint_5_02") is not None else d.get("joint_ok")
        out["joint_5_02"] = _to_int(j5) if j5 is not None else int(t_cm < 5.0 and r_deg < 0.2)
        out["joint_10_05"] = (
            _to_int(d.get("joint_10_05"))
            if d.get("joint_10_05") is not None
            else int(t_cm < 10.0 and r_deg < 0.5)
        )
    else:
        out["joint_5_02"] = _to_int(d.get("joint_5_02") if d.get("joint_5_02") is not None else d.get("joint_ok"))
        out["joint_10_05"] = _to_int(d.get("joint_10_05"))
    return out


def _normalize_iter_record(
    raw_iter: dict[str, Any] | None,
    *,
    X_gt: np.ndarray | None,
    fallback_before_X: np.ndarray | None = None,
    fallback_init_ok: bool = True,
) -> dict[str, Any]:
    d = raw_iter if isinstance(raw_iter, dict) else {}
    X_before = _as_mat4(_first_present(d, ("X_before_4x4", "X_init_4x4", "X_before")))
    if X_before is None:
        X_before = fallback_before_X
    X_after = _as_mat4(_first_present(d, ("X_after_4x4", "X_final_4x4", "X_prop_4x4", "X_after", "X_4x4")))

    raw_eval_after = d.get("eval_after") if isinstance(d.get("eval_after"), dict) else d
    if "t_cm" not in raw_eval_after and isinstance(d.get("eval_prop"), dict):
        raw_eval_after = d["eval_prop"]
    eval_after = _complete_eval_dict(raw_eval_after, X_after, X_gt)

    raw_eval_before = d.get("eval_before") if isinstance(d.get("eval_before"), dict) else None
    eval_before = _complete_eval_dict(raw_eval_before, X_before, X_gt)

    n_active = _to_int(_first_present(d, ("init_n_active", "n_dt_active", "n_active")))
    n_visible = _to_int(_first_present(d, ("init_n_visible", "n_visible_edges", "n_visible", "n_dt_visible")))
    gate_surv = _to_float(_first_present(d, ("init_gate_survival", "gate_survival")))
    if gate_surv is None and n_active is not None and n_visible is not None and n_visible > 0:
        gate_surv = float(n_active / n_visible)

    init_ok_val = d.get("init_ok")
    init_ok = bool(fallback_init_ok if init_ok_val is None else init_ok_val)
    skipped_insufficient = bool(d.get("skipped_insufficient", False))
    opt_status = _to_int(d.get("opt_status"))
    is_hard_discard = bool(d.get("is_hard_discard", False)) or (opt_status == 0 and bool(d.get("accepted") is False))
    opt_success_raw = d.get("opt_success")
    if opt_success_raw is None:
        opt_success = (opt_status is not None and opt_status > 0) or (
            eval_after["t_cm"] is not None and eval_after["r_deg"] is not None and not is_hard_discard
        )
    else:
        opt_success = bool(opt_success_raw)

    fcode_raw = _first_present(d, ("failure_code", "failure_class"))
    if isinstance(fcode_raw, str) and fcode_raw in FAILURE_CODES:
        failure_code = fcode_raw
    else:
        failure_code = classify_failure(
            init_ok=init_ok,
            n_visible=n_visible,
            n_active=n_active,
            skipped_insufficient=skipped_insufficient,
            opt_status=opt_status,
            opt_success=opt_success,
            is_hard_discard=is_hard_discard,
            t_cm=eval_after["t_cm"],
            r_deg=eval_after["r_deg"],
        )

    return {
        "present": bool(d),
        "X_before_4x4": X_before,
        "X_after_4x4": X_after,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "med_dt_px": _to_float(_first_present(d, ("med_dt_px", "init_med_dt_px"))),
        "init_med_dt_px": _to_float(_first_present(d, ("init_med_dt_px", "med_dt_px"))),
        "gate_survival": gate_surv,
        "n_active": n_active,
        "n_visible": n_visible,
        "init_ok": init_ok,
        "skipped_insufficient": skipped_insufficient,
        "opt_status": opt_status,
        "opt_success": opt_success,
        "is_hard_discard": is_hard_discard,
        "failure_code": failure_code,
        "dt_opt_s": _to_float(_first_present(d, ("dt_opt_s", "opt_s", "runtime_s"))),
        "nfev": _to_int(d.get("nfev")),
        "njev": _to_int(d.get("njev")),
        "cost_before": _to_float(d.get("cost_before")),
        "cost_after": _to_float(d.get("cost_after")),
    }


def _normalize_run_record(
    raw: dict[str, Any],
    *,
    seq: str,
    condition: str,
    budget: str,
    X_gt: np.ndarray | None,
) -> dict[str, Any]:
    X_gt_local = _as_mat4(raw.get("X_gt_4x4"))
    if X_gt_local is None:
        X_gt_local = _as_mat4(raw.get("X_gt"))
    if X_gt_local is None:
        X_gt_local = X_gt

    X_init = _as_mat4(_first_present(raw, ("X_init_4x4", "X_before_4x4", "X_start_4x4", "X_init")))
    X_c3 = _as_mat4(_first_present(raw, ("X_c3_4x4", "X_surface_4x4", "X_c3")))
    init_ok = bool(raw.get("init_ok", True))

    iters_out: dict[str, dict[str, Any]] = {}
    iter_src = raw.get("iters") if isinstance(raw.get("iters"), dict) else raw
    for it in ITERS:
        it_raw = iter_src.get(it) if isinstance(iter_src.get(it), dict) else None
        if it_raw is None and isinstance(raw.get("iterations"), dict):
            it_raw = raw["iterations"].get(it)
        if it_raw is None and isinstance(raw.get("iterations"), list):
            for elem in raw["iterations"]:
                if isinstance(elem, dict) and str(elem.get("label", "")).upper() == it:
                    it_raw = elem
                    break
        if it_raw is not None:
            fb_before = X_init if it == "I1" else (iters_out["I1"]["X_after_4x4"] if "I1" in iters_out else X_init)
            iters_out[it] = _normalize_iter_record(it_raw, X_gt=X_gt_local, fallback_before_X=fb_before, fallback_init_ok=init_ok)

    # Support flat checkpoint containing only final_eval / X_final
    if not iters_out and isinstance(raw.get("final_eval"), dict):
        iters_out["I2"] = _normalize_iter_record(
            {**raw, "eval_after": raw["final_eval"]},
            X_gt=X_gt_local,
            fallback_before_X=X_init,
            fallback_init_ok=init_ok,
        )

    dt_opt_total_s = _to_float(_first_present(raw, ("dt_opt_total_s", "dt_opt_s")))
    if dt_opt_total_s is None:
        parts = [iters_out[it]["dt_opt_s"] for it in ITERS if it in iters_out and iters_out[it]["dt_opt_s"] is not None]
        dt_opt_total_s = float(sum(parts)) if parts else None

    rt_raw = raw.get("runtime_s")
    if isinstance(rt_raw, dict):
        runtime_s = _to_float(_first_present(rt_raw, ("total_s", "wall_s", "dt_opt_total_s")))
    else:
        runtime_s = _to_float(_first_present(raw, ("runtime_s", "total_runtime_s", "wall_s", "est_standalone_s")))
    if runtime_s is None:
        runtime_s = dt_opt_total_s

    timing_dict = raw.get("timing") if isinstance(raw.get("timing"), dict) else {}
    dt_preproc_s = _to_float(_first_present(raw, ("dt_preproc_s", "dt_preproc_f384_s", "cold_preprocess_s", "cache_build_s")))
    if dt_preproc_s is None:
        dt_preproc_s = _to_float(_first_present(timing_dict, ("dt_preproc_s", "dt_preproc_f384_s", "cold_preprocess_s", "cache_build_s")))

    return {
        "seq": seq,
        "condition": condition,
        "budget": budget,
        "is_oracle": int(condition == "A0_GT_DT" or bool(raw.get("is_oracle", False))),
        "status": str(raw.get("status", "ok")),
        "init_ok": init_ok,
        "X_gt_4x4": X_gt_local,
        "X_init_4x4": X_init,
        "X_c3_4x4": X_c3,
        "iters": iters_out,
        "dt_opt_total_s": dt_opt_total_s,
        "dt_preproc_s": dt_preproc_s,
        "runtime_s": runtime_s,
        "peak_rss_mb": _to_float(_first_present(raw, ("peak_rss_mb", "peak_rss_mib"))),
        "fixed_window_note": raw.get("fixed_window_note"),
        "raw_timing": timing_dict,
    }


def _load_inits_map(inits_dir: Path) -> dict[str, dict[str, Any]]:
    inits_map: dict[str, dict[str, Any]] = {}
    if not inits_dir.exists():
        return inits_map
    for seq in ALL_SEQS:
        for cand in (
            inits_dir / f"seq_{seq}_inits.json",
            inits_dir / f"seq_{seq}.json",
            inits_dir / f"inits_seq_{seq}.json",
        ):
            data = _read_json_safe(cand)
            if data is not None:
                inits_map[seq] = data
                break
    return inits_map


def _extract_gt_for_seq(seq: str, inits_map: dict[str, dict[str, Any]]) -> np.ndarray | None:
    idata = inits_map.get(seq)
    if idata:
        for k in ("X_gt_4x4", "X_gt"):
            m = _as_mat4(idata.get(k))
            if m is not None:
                return m
    # Read-only fallback from cached all11 npz only if it exists
    npz_p = DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz"
    if npz_p.is_file():
        try:
            with np.load(npz_p) as z:
                if "X_gt" in z:
                    return _as_mat4(z["X_gt"])
        except Exception:
            pass
    return None


def _insert_run_record(
    runs: dict[tuple[str, str, str], dict[str, Any]],
    raw: dict[str, Any],
    *,
    seq: str,
    condition: str,
    budget: str,
    inits_map: dict[str, dict[str, Any]],
    gt_cache: dict[str, np.ndarray | None],
) -> None:
    if seq not in gt_cache:
        gt_cache[seq] = _extract_gt_for_seq(seq, inits_map)
    key = (seq, condition, budget)
    runs[key] = _normalize_run_record(raw, seq=seq, condition=condition, budget=budget, X_gt=gt_cache[seq])


def _is_ignored_run_path(path: Path, runs_dir: Path) -> bool:
    rel_parts = [p.lower() for p in path.relative_to(runs_dir).parts[:-1]]
    return any(
        any(tok in part for tok in ("perturb", "exp114b", "basin", "grid", "ray", "joint"))
        for part in rel_parts
    )


def _load_runs_map(
    runs_dir: Path,
    inits_map: dict[str, dict[str, Any]],
    gt_cache: dict[str, np.ndarray | None],
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    """Discover and normalize run checkpoints keyed by (seq, condition, budget).

    Also returns per-seq metadata (e.g. dt_preproc_f384_s, peak_rss_mb).
    """
    runs: dict[tuple[str, str, str], dict[str, Any]] = {}
    seq_meta: dict[str, dict[str, Any]] = {}
    if not runs_dir.exists():
        return runs, seq_meta

    all_json = sorted(p for p in runs_dir.rglob("*.json") if not p.name.startswith(".") and not _is_ignored_run_path(p, runs_dir))
    known_conds = set(CORE_CONDITIONS)
    known_budgets = set(DT_BUDGETS_114F)

    for p in all_json:
        data = _read_json_safe(p)
        if data is None:
            continue
        seq_val = str(data["seq"]).zfill(2) if "seq" in data and data["seq"] is not None else None
        if seq_val is None:
            for s in ALL_SEQS:
                if f"seq_{s}" in p.stem:
                    seq_val = s
                    break
        if seq_val is None:
            continue

        # Capture sequence-level runtime/memory metadata
        meta = seq_meta.setdefault(seq_val, {})
        for mk in ("dt_preproc_f384_s", "dt_preproc_s", "cold_preprocess_s"):
            v = _to_float(data.get(mk))
            if v is not None:
                meta.setdefault("dt_preproc_f384_s", v)
        if isinstance(data.get("runtime_memory"), dict):
            rm = data["runtime_memory"]
            v = _to_float(_first_present(rm, ("dt_preproc_f384_s", "dt_preproc_s", "cold_preprocess_s", "cache_build_s")))
            if v is not None:
                # Prefer F384 cache_build_s when budget is F384
                if str(data.get("budget", "")).upper() == "F384" or "dt_preproc_f384_s" not in meta:
                    meta["dt_preproc_f384_s"] = v
            rss = _to_float(_first_present(rm, ("peak_rss_mb", "peak_rss_mib")))
            if rss is not None:
                meta["peak_rss_mb"] = max(meta.get("peak_rss_mb", 0.0), rss)
        rss = _to_float(_first_present(data, ("peak_rss_mb", "peak_rss_mib")))
        if rss is not None:
            meta["peak_rss_mb"] = max(meta.get("peak_rss_mb", 0.0), rss)

        parsed_any = False

        # Schema 1: nested conditions dict {cond: {I1:..., I2:...} or {budget: {I1:..., I2:...}}}
        for container_key in ("conditions", "core", "core_runs", "runs"):
            cont = data.get(container_key)
            if not isinstance(cont, dict):
                continue
            for ck, cv in cont.items():
                if not isinstance(cv, dict):
                    continue
                if ck in known_conds:
                    # Either direct run dict or budget-keyed sub-dict
                    if any(b in cv for b in known_budgets) and not any(it in cv for it in ITERS):
                        for bk, bv in cv.items():
                            if bk in known_budgets and isinstance(bv, dict):
                                _insert_run_record(runs, bv, seq=seq_val, condition=ck, budget=bk, inits_map=inits_map, gt_cache=gt_cache)
                                parsed_any = True
                    else:
                        bname = str(cv.get("budget", data.get("budget", DT_DEFAULT_BUDGET)))
                        _insert_run_record(runs, cv, seq=seq_val, condition=ck, budget=bname, inits_map=inits_map, gt_cache=gt_cache)
                        parsed_any = True
                elif ck in known_budgets:
                    # budget -> condition mapping
                    for cond_k, cond_v in cv.items():
                        if cond_k in known_conds and isinstance(cond_v, dict):
                            _insert_run_record(runs, cond_v, seq=seq_val, condition=cond_k, budget=ck, inits_map=inits_map, gt_cache=gt_cache)
                            parsed_any = True

        # Schema 2: nested budgets dict {F24: {cond: {...}}, ...} or {F24: {...}} for a single condition
        if isinstance(data.get("budgets"), dict):
            bcont = data["budgets"]
            top_cond = data.get("condition")
            for bk, bv in bcont.items():
                if bk not in known_budgets or not isinstance(bv, dict):
                    continue
                if any(ck in bv for ck in known_conds):
                    for ck, cv in bv.items():
                        if ck in known_conds and isinstance(cv, dict):
                            _insert_run_record(runs, cv, seq=seq_val, condition=ck, budget=bk, inits_map=inits_map, gt_cache=gt_cache)
                            parsed_any = True
                elif isinstance(top_cond, str) and top_cond in known_conds:
                    _insert_run_record(runs, bv, seq=seq_val, condition=top_cond, budget=bk, inits_map=inits_map, gt_cache=gt_cache)
                    parsed_any = True

        # Schema 3: nested frame_budget dict
        if isinstance(data.get("frame_budget"), dict):
            fb = data["frame_budget"]
            for k1, v1 in fb.items():
                if not isinstance(v1, dict):
                    continue
                if k1 in known_budgets:
                    for k2, v2 in v1.items():
                        if k2 in known_conds and isinstance(v2, dict):
                            _insert_run_record(runs, v2, seq=seq_val, condition=k2, budget=k1, inits_map=inits_map, gt_cache=gt_cache)
                            parsed_any = True
                elif k1 in known_conds:
                    for k2, v2 in v1.items():
                        if k2 in known_budgets and isinstance(v2, dict):
                            _insert_run_record(runs, v2, seq=seq_val, condition=k1, budget=k2, inits_map=inits_map, gt_cache=gt_cache)
                            parsed_any = True

        # Schema 4: single (seq, condition, budget) record
        if not parsed_any:
            cond_val = data.get("condition")
            if not isinstance(cond_val, str) or cond_val not in known_conds:
                if p.parent.name in known_conds:
                    cond_val = p.parent.name
                else:
                    for c in known_conds:
                        if c in p.stem:
                            cond_val = c
                            break
            if isinstance(cond_val, str) and cond_val in known_conds:
                b_val = str(data.get("budget", ""))
                if b_val not in known_budgets:
                    b_val = DT_DEFAULT_BUDGET
                    for b in known_budgets:
                        if f"_{b}" in p.stem or p.stem.endswith(b):
                            b_val = b
                            break
                _insert_run_record(runs, data, seq=seq_val, condition=cond_val, budget=b_val, inits_map=inits_map, gt_cache=gt_cache)

    return runs, seq_meta


# ---------------------------------------------------------------------------
# Table Builders
# ---------------------------------------------------------------------------
def _extract_init_entry(
    idata: dict[str, Any] | None,
    aliases: tuple[str, ...],
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    if not idata:
        return None, None
    containers = [idata]
    for ck in ("conditions", "inits", "poses", "initializations", "surface_c3", "c3"):
        if isinstance(idata.get(ck), dict):
            containers.append(idata[ck])
    for cont in containers:
        for k in aliases:
            if k not in cont or cont[k] is None:
                continue
            val = cont[k]
            if isinstance(val, dict):
                mat = _as_mat4(_first_present(val, ("X_4x4", "pose_4x4", "X", "X_init_4x4", "X_c3_4x4", "matrix")))
                return val, mat
            mat = _as_mat4(val)
            if mat is not None:
                return {}, mat
    return None, None


def build_baseline_regression_rows(
    inits_map: dict[str, dict[str, Any]],
    runs: dict[tuple[str, str, str], dict[str, Any]],
    gt_cache: dict[str, np.ndarray | None],
) -> list[dict[str, Any]]:
    """Table 1: Parity / regression vs EXP-113C, all11_cache, EXP-111, EXP-112."""
    rows: list[dict[str, Any]] = []
    f384_i2_t: list[float] = []
    f384_i2_r: list[float] = []
    f384_i2_t_lt_5 = 0
    f384_i2_r_lt_02 = 0
    f384_i2_joint = 0

    for seq in ALL_SEQS:
        X_gt = gt_cache.get(seq)
        p113_path = EXP113_PART_C_CACHE / f"seq_{seq}.json"
        p113 = _read_json_safe(p113_path)
        run_a5_f384 = runs.get((seq, "A5_MULTI_HE_SURFACE_DT", "F384"))
        run_a5_f24 = runs.get((seq, "A5_MULTI_HE_SURFACE_DT", "F24"))

        # 1) A5 F384 I1 & I2 vs EXP-113C part_c F384 I1 & I2
        for it in ITERS:
            ref_it = None
            if p113 and isinstance(p113.get("budgets"), dict):
                b384 = p113["budgets"].get("F384")
                if isinstance(b384, dict) and isinstance(b384.get(it), dict):
                    ref_it = b384[it]
            cur_it = run_a5_f384["iters"].get(it) if run_a5_f384 else None

            ref_X = _as_mat4(ref_it.get("X_after_4x4")) if ref_it else None
            cur_X = cur_it["X_after_4x4"] if cur_it else None
            ref_ev = _complete_eval_dict(ref_it.get("eval_after") if ref_it else None, ref_X, X_gt)
            cur_ev = cur_it["eval_after"] if cur_it else _complete_eval_dict(None, None, None)

            if it == "I2" and cur_ev["t_cm"] is not None and cur_ev["r_deg"] is not None:
                f384_i2_t.append(cur_ev["t_cm"])
                f384_i2_r.append(cur_ev["r_deg"])
                f384_i2_t_lt_5 += int(cur_ev["t_lt_5"] or 0)
                f384_i2_r_lt_02 += int(cur_ev["r_lt_02"] or 0)
                f384_i2_joint += int(cur_ev["joint_5_02"] or 0)

            d_pose = pose_distance_se3(cur_X, ref_X) if (cur_X is not None and ref_X is not None) else None
            diff_t = (
                cur_ev["t_cm"] - ref_ev["t_cm"]
                if (cur_ev["t_cm"] is not None and ref_ev["t_cm"] is not None)
                else None
            )
            diff_r = (
                cur_ev["r_deg"] - ref_ev["r_deg"]
                if (cur_ev["r_deg"] is not None and ref_ev["r_deg"] is not None)
                else None
            )
            status = "missing_cur" if not cur_it else ("missing_ref" if not ref_it else "ok")
            tol_ok = (
                int(abs(diff_t) <= 0.05 and abs(diff_r) <= 0.005)
                if (diff_t is not None and diff_r is not None)
                else ""
            )
            rows.append(
                {
                    "check_id": f"a5_f384_vs_exp113c_{it.lower()}",
                    "seq": seq,
                    "iter": it,
                    "status": status,
                    "ref_source": "EXP113C_part_c_F384",
                    "cur_t_cm": _fmt_float(cur_ev["t_cm"]),
                    "ref_t_cm": _fmt_float(ref_ev["t_cm"]),
                    "diff_t_cm": _fmt_float(diff_t),
                    "cur_r_deg": _fmt_float(cur_ev["r_deg"]),
                    "ref_r_deg": _fmt_float(ref_ev["r_deg"]),
                    "diff_r_deg": _fmt_float(diff_r),
                    "pose_dT_cm": _fmt_float(d_pose["dT_cm"] if d_pose else None),
                    "pose_dR_deg": _fmt_float(d_pose["dR_deg"] if d_pose else None),
                    "tol_pass": tol_ok,
                    "note": "",
                }
            )

        # 2) X_he_multi vs all11_cache
        npz_p = DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz"
        ref_he = None
        if npz_p.is_file():
            try:
                with np.load(npz_p) as z:
                    if "X_he" in z:
                        ref_he = _as_mat4(z["X_he"])
            except Exception:
                ref_he = None
        _, cur_he = _extract_init_entry(
            inits_map.get(seq),
            ("Multi_HE", "multi_he", "he_multi", "X_he_multi", "A3_MULTI_HE_DT"),
        )
        if cur_he is None and seq in runs_he_fallback(runs):
            cur_he = runs_he_fallback(runs)[seq]
        d_he = pose_distance_se3(cur_he, ref_he) if (cur_he is not None and ref_he is not None) else None
        ref_he_ev = _complete_eval_dict(None, ref_he, X_gt)
        cur_he_ev = _complete_eval_dict(None, cur_he, X_gt)
        rows.append(
            {
                "check_id": "x_he_multi_vs_all11_cache",
                "seq": seq,
                "iter": "INIT",
                "status": "missing_cur" if cur_he is None else ("missing_ref" if ref_he is None else "ok"),
                "ref_source": "all11_cache_base_npz",
                "cur_t_cm": _fmt_float(cur_he_ev["t_cm"]),
                "ref_t_cm": _fmt_float(ref_he_ev["t_cm"]),
                "diff_t_cm": _fmt_float(
                    cur_he_ev["t_cm"] - ref_he_ev["t_cm"]
                    if (cur_he_ev["t_cm"] is not None and ref_he_ev["t_cm"] is not None)
                    else None
                ),
                "cur_r_deg": _fmt_float(cur_he_ev["r_deg"]),
                "ref_r_deg": _fmt_float(ref_he_ev["r_deg"]),
                "diff_r_deg": _fmt_float(
                    cur_he_ev["r_deg"] - ref_he_ev["r_deg"]
                    if (cur_he_ev["r_deg"] is not None and ref_he_ev["r_deg"] is not None)
                    else None
                ),
                "pose_dT_cm": _fmt_float(d_he["dT_cm"] if d_he else None),
                "pose_dR_deg": _fmt_float(d_he["dR_deg"] if d_he else None),
                "tol_pass": int(d_he["dT_cm"] <= 1e-4 and d_he["dR_deg"] <= 1e-5) if d_he else "",
                "note": "",
            }
        )

        # 3) A5 X_c3 vs EXP-111 X_c3_4x4
        ckpt111 = _read_json_safe(EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json")
        ref_c3 = _as_mat4(ckpt111.get("X_c3_4x4")) if ckpt111 else None
        _, cur_c3 = _extract_init_entry(
            inits_map.get(seq),
            ("A5_Surface_C3", "A5", "a5", "surface_c3", "X_c3", "A5_MULTI_HE_SURFACE_DT", "X_c3_a5"),
        )
        if cur_c3 is None and run_a5_f384 is not None:
            cur_c3 = run_a5_f384.get("X_c3_4x4") or run_a5_f384.get("X_init_4x4")
        d_c3 = pose_distance_se3(cur_c3, ref_c3) if (cur_c3 is not None and ref_c3 is not None) else None
        ref_c3_ev = _complete_eval_dict(None, ref_c3, X_gt)
        cur_c3_ev = _complete_eval_dict(None, cur_c3, X_gt)
        rows.append(
            {
                "check_id": "a5_xc3_vs_exp111_xc3",
                "seq": seq,
                "iter": "C3",
                "status": "missing_cur" if cur_c3 is None else ("missing_ref" if ref_c3 is None else "ok"),
                "ref_source": "EXP111_R0_BASELINE_X_c3_4x4",
                "cur_t_cm": _fmt_float(cur_c3_ev["t_cm"]),
                "ref_t_cm": _fmt_float(ref_c3_ev["t_cm"]),
                "diff_t_cm": _fmt_float(
                    cur_c3_ev["t_cm"] - ref_c3_ev["t_cm"]
                    if (cur_c3_ev["t_cm"] is not None and ref_c3_ev["t_cm"] is not None)
                    else None
                ),
                "cur_r_deg": _fmt_float(cur_c3_ev["r_deg"]),
                "ref_r_deg": _fmt_float(ref_c3_ev["r_deg"]),
                "diff_r_deg": _fmt_float(
                    cur_c3_ev["r_deg"] - ref_c3_ev["r_deg"]
                    if (cur_c3_ev["r_deg"] is not None and ref_c3_ev["r_deg"] is not None)
                    else None
                ),
                "pose_dT_cm": _fmt_float(d_c3["dT_cm"] if d_c3 else None),
                "pose_dR_deg": _fmt_float(d_c3["dR_deg"] if d_c3 else None),
                "tol_pass": int(d_c3["dT_cm"] <= 0.05 and d_c3["dR_deg"] <= 0.005) if d_c3 else "",
                "note": "",
            }
        )

        # 4a) Historical EXP-113C F24 vs EXP-112 DT6 parity (if recorded)
        if p113 and isinstance(p113.get("f24_exp112_parity"), dict) and p113["f24_exp112_parity"].get("available"):
            par = p113["f24_exp112_parity"]
            for it in ITERS:
                pi = par.get(it)
                if isinstance(pi, dict):
                    dt_diff = (
                        _to_float(pi["cur_t_cm"]) - _to_float(pi["ref_t_cm"])
                        if (_to_float(pi.get("cur_t_cm")) is not None and _to_float(pi.get("ref_t_cm")) is not None)
                        else None
                    )
                    dr_diff = (
                        _to_float(pi["cur_r_deg"]) - _to_float(pi["ref_r_deg"])
                        if (_to_float(pi.get("cur_r_deg")) is not None and _to_float(pi.get("ref_r_deg")) is not None)
                        else None
                    )
                    rows.append(
                        {
                            "check_id": f"exp113c_f24_vs_exp112_dt6_{it.lower()}",
                            "seq": seq,
                            "iter": it,
                            "status": "ok",
                            "ref_source": "EXP112_DT6_via_EXP113C_parity",
                            "cur_t_cm": _fmt_float(pi.get("cur_t_cm")),
                            "ref_t_cm": _fmt_float(pi.get("ref_t_cm")),
                            "diff_t_cm": _fmt_float(dt_diff),
                            "cur_r_deg": _fmt_float(pi.get("cur_r_deg")),
                            "ref_r_deg": _fmt_float(pi.get("ref_r_deg")),
                            "diff_r_deg": _fmt_float(dr_diff),
                            "pose_dT_cm": "",
                            "pose_dR_deg": "",
                            "tol_pass": int(bool(pi.get("matched", False))),
                            "note": f"diff_n_dt={pi.get('diff_n_dt', '')}",
                        }
                    )

        # 4b) EXP-114 A5 F24 I2 vs EXP-111 X_dt_4x4 (DT6 reference)
        ref_dt6 = _as_mat4(ckpt111.get("X_dt_4x4")) if ckpt111 else None
        cur_f24_i2 = run_a5_f24["iters"].get("I2") if run_a5_f24 else None
        cur_f24_X = cur_f24_i2["X_after_4x4"] if cur_f24_i2 else None
        d_f24 = pose_distance_se3(cur_f24_X, ref_dt6) if (cur_f24_X is not None and ref_dt6 is not None) else None
        ref_dt6_ev = _complete_eval_dict(None, ref_dt6, X_gt)
        cur_f24_ev = cur_f24_i2["eval_after"] if cur_f24_i2 else _complete_eval_dict(None, None, None)
        rows.append(
            {
                "check_id": "a5_f24_i2_vs_exp111_dt6",
                "seq": seq,
                "iter": "I2",
                "status": "missing_cur" if not cur_f24_i2 else ("missing_ref" if ref_dt6 is None else "ok"),
                "ref_source": "EXP111_R0_BASELINE_X_dt_4x4",
                "cur_t_cm": _fmt_float(cur_f24_ev["t_cm"]),
                "ref_t_cm": _fmt_float(ref_dt6_ev["t_cm"]),
                "diff_t_cm": _fmt_float(
                    cur_f24_ev["t_cm"] - ref_dt6_ev["t_cm"]
                    if (cur_f24_ev["t_cm"] is not None and ref_dt6_ev["t_cm"] is not None)
                    else None
                ),
                "cur_r_deg": _fmt_float(cur_f24_ev["r_deg"]),
                "ref_r_deg": _fmt_float(ref_dt6_ev["r_deg"]),
                "diff_r_deg": _fmt_float(
                    cur_f24_ev["r_deg"] - ref_dt6_ev["r_deg"]
                    if (cur_f24_ev["r_deg"] is not None and ref_dt6_ev["r_deg"] is not None)
                    else None
                ),
                "pose_dT_cm": _fmt_float(d_f24["dT_cm"] if d_f24 else None),
                "pose_dR_deg": _fmt_float(d_f24["dR_deg"] if d_f24 else None),
                "tol_pass": int(d_f24["dT_cm"] <= 0.1 and d_f24["dR_deg"] <= 0.01) if d_f24 else "",
                "note": "",
            }
        )

    # All-11 aggregate target check vs EXP113C_F384_I2_REF
    if f384_i2_t:
        mean_t = float(np.mean(f384_i2_t))
        mean_r = float(np.mean(f384_i2_r))
        rmse_t = float(np.sqrt(np.mean(np.square(f384_i2_t))))
        max_t = float(np.max(f384_i2_t))
        n_ok_seq = len(f384_i2_t)
        rows.append(
            {
                "check_id": "a5_f384_i2_all11_mean_t_vs_ref",
                "seq": "ALL_11" if n_ok_seq == 11 else f"SUBSET_{n_ok_seq}",
                "iter": "I2",
                "status": "ok" if n_ok_seq == 11 else "partial",
                "ref_source": "EXP113C_F384_I2_REF",
                "cur_t_cm": _fmt_float(mean_t),
                "ref_t_cm": _fmt_float(EXP113C_F384_I2_REF["mean_t_cm"]),
                "diff_t_cm": _fmt_float(mean_t - EXP113C_F384_I2_REF["mean_t_cm"]),
                "cur_r_deg": _fmt_float(mean_r),
                "ref_r_deg": _fmt_float(EXP113C_F384_I2_REF["mean_r_deg"]),
                "diff_r_deg": _fmt_float(mean_r - EXP113C_F384_I2_REF["mean_r_deg"]),
                "pose_dT_cm": "",
                "pose_dR_deg": "",
                "tol_pass": int(
                    n_ok_seq == 11
                    and abs(mean_t - EXP113C_F384_I2_REF["mean_t_cm"]) <= 0.05
                    and abs(mean_r - EXP113C_F384_I2_REF["mean_r_deg"]) <= 0.005
                ),
                "note": (
                    f"n={n_ok_seq};rmse_t={rmse_t:.4f}(ref={EXP113C_F384_I2_REF['rmse_t_cm']});"
                    f"max_t={max_t:.4f}(ref={EXP113C_F384_I2_REF['max_t_cm']});"
                    f"t<5={f384_i2_t_lt_5}(ref={int(EXP113C_F384_I2_REF['t_lt_5'])});"
                    f"r<0.2={f384_i2_r_lt_02}(ref={int(EXP113C_F384_I2_REF['r_lt_02'])});"
                    f"joint={f384_i2_joint}(ref={int(EXP113C_F384_I2_REF['joint_ok'])})"
                ),
            }
        )
    return rows


def runs_he_fallback(runs: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for seq in ALL_SEQS:
        r = runs.get((seq, "A3_MULTI_HE_DT", DT_DEFAULT_BUDGET))
        if r and r.get("X_init_4x4") is not None:
            out[seq] = r["X_init_4x4"]
    return out


def build_initialization_rows(
    inits_map: dict[str, dict[str, Any]],
    runs: dict[tuple[str, str, str], dict[str, Any]],
    gt_cache: dict[str, np.ndarray | None],
) -> list[dict[str, Any]]:
    """Table 2: Per-sequence initialization quality and DT basin entry diagnostics."""
    rows: list[dict[str, Any]] = []
    for seq in ALL_SEQS:
        idata = inits_map.get(seq)
        X_gt = gt_cache.get(seq)
        for init_name, cond_name, aliases, is_oracle in INIT_ROW_SPECS:
            if init_name == "N1":
                rows.append(
                    {
                        "seq": seq,
                        "init_name": init_name,
                        "condition": cond_name,
                        "is_oracle": 0,
                        "status": N1_STATUS,
                        "t_cm": "",
                        "r_deg": "",
                        "tx_cm": "",
                        "ty_cm": "",
                        "tz_cm": "",
                        "rx_deg": "",
                        "ry_deg": "",
                        "rz_deg": "",
                        "init_med_dt_px": "",
                        "init_gate_survival": "",
                        "init_n_active": "",
                        "init_n_visible": "",
                        "init_ok": 0,
                        "runtime_s": "",
                    }
                )
                continue

            entry, mat = _extract_init_entry(idata, aliases)
            run_rec = runs.get((seq, cond_name, DT_DEFAULT_BUDGET))
            i1_rec = run_rec["iters"].get("I1") if run_rec else None

            if mat is None and init_name == "N0":
                mat = N0_POSE
            if mat is None and run_rec is not None:
                mat = run_rec.get("X_init_4x4") or (i1_rec["X_before_4x4"] if i1_rec else None)

            raw_eval = None
            if entry:
                raw_eval = entry.get("eval") if isinstance(entry.get("eval"), dict) else (
                    entry.get("eval_init") if isinstance(entry.get("eval_init"), dict) else entry
                )
            elif i1_rec:
                raw_eval = i1_rec["eval_before"]

            ev = _complete_eval_dict(raw_eval, mat, X_gt)
            present = (entry is not None) or (mat is not None) or (ev["t_cm"] is not None)

            init_med_dt_px = _to_float(entry.get("init_med_dt_px") if entry else None)
            if init_med_dt_px is None and entry:
                init_med_dt_px = _to_float(entry.get("med_dt_px"))
            if init_med_dt_px is None and i1_rec:
                init_med_dt_px = i1_rec["init_med_dt_px"]

            init_n_active = _to_int(entry.get("init_n_active") if entry else None)
            if init_n_active is None and entry:
                init_n_active = _to_int(_first_present(entry, ("n_active", "n_dt_active")))
            if init_n_active is None and i1_rec:
                init_n_active = i1_rec["n_active"]

            init_n_visible = _to_int(entry.get("init_n_visible") if entry else None)
            if init_n_visible is None and entry:
                init_n_visible = _to_int(entry.get("n_visible"))
            if init_n_visible is None and i1_rec:
                init_n_visible = i1_rec["n_visible"]

            init_gate_survival = _to_float(entry.get("init_gate_survival") if entry else None)
            if init_gate_survival is None and entry:
                init_gate_survival = _to_float(entry.get("gate_survival"))
            if init_gate_survival is None and init_n_active is not None and init_n_visible is not None and init_n_visible > 0:
                init_gate_survival = float(init_n_active / init_n_visible)
            if init_gate_survival is None and i1_rec:
                init_gate_survival = i1_rec["gate_survival"]

            if entry and entry.get("init_ok") is not None:
                init_ok = int(bool(entry["init_ok"]))
            elif mat is not None or ev["t_cm"] is not None:
                init_ok = int(run_rec["init_ok"]) if run_rec else 1
            else:
                init_ok = 0

            rt_s: float | None = None
            if entry:
                er = entry.get("runtime_s")
                if isinstance(er, dict):
                    rt_s = _to_float(_first_present(er, ("total_s", "surface_s", "gnd_pre_s", "he_multi_s", "he_glob_s")))
                else:
                    rt_s = _to_float(er)
            top_rt = (
                idata.get("timing")
                if idata and isinstance(idata.get("timing"), dict)
                else (idata.get("runtime_s") if idata and isinstance(idata.get("runtime_s"), dict) else None)
            )
            if rt_s is None and top_rt:
                t_key_map = {
                    "Global_HE": ("he_glob_s", "he_global_s"),
                    "Multi_HE": ("he_multi_s",),
                    "Ground_Pre": ("gnd_pre_s", "ground_pre_s"),
                    "A5_Surface_C3": ("surface_s", "a5_surface_s"),
                    "A4a_Surface_C3": ("a4a_s", "a4a_surface_s"),
                    "A4b_Surface_C3": ("a4b_s", "a4b_surface_s"),
                    "A5b_Surface_C3": ("a5b_s", "a5b_surface_s"),
                }
                if init_name in t_key_map:
                    rt_s = _to_float(_first_present(top_rt, t_key_map[init_name]))

            rows.append(
                {
                    "seq": seq,
                    "init_name": init_name,
                    "condition": cond_name,
                    "is_oracle": is_oracle,
                    "status": "ok" if present else "missing",
                    "t_cm": _fmt_float(ev["t_cm"]),
                    "r_deg": _fmt_float(ev["r_deg"]),
                    "tx_cm": _fmt_float(ev["tx_cm"]),
                    "ty_cm": _fmt_float(ev["ty_cm"]),
                    "tz_cm": _fmt_float(ev["tz_cm"]),
                    "rx_deg": _fmt_float(ev["rx_deg"]),
                    "ry_deg": _fmt_float(ev["ry_deg"]),
                    "rz_deg": _fmt_float(ev["rz_deg"]),
                    "init_med_dt_px": _fmt_float(init_med_dt_px, 4),
                    "init_gate_survival": _fmt_float(init_gate_survival, 6),
                    "init_n_active": _fmt_int(init_n_active),
                    "init_n_visible": _fmt_int(init_n_visible),
                    "init_ok": init_ok,
                    "runtime_s": _fmt_float(rt_s, 4),
                }
            )
    return rows


def _aggregate_subset_metrics(
    records: list[dict[str, Any]],
    *,
    it: str,
) -> dict[str, Any]:
    """Compute Section-12 summary statistics across a list of normalized run records."""
    t_vals: list[float] = []
    r_vals: list[float] = []
    counts = {k: 0 for k in ("t_lt_2", "t_lt_3", "t_lt_5", "t_lt_10", "r_lt_01", "r_lt_02", "r_lt_05", "joint_5_02", "joint_10_05")}
    f_counts = {fc: 0 for fc in FAILURE_CODES}
    hard_discard_count = 0
    rt_vals: list[float] = []

    for rec in records:
        if rec is None:
            continue
        it_rec = rec["iters"].get(it)
        if it_rec is None:
            f_counts["F0" if not rec.get("init_ok", True) else "F3"] += 1
            continue
        ev = it_rec["eval_after"]
        if ev["t_cm"] is not None:
            t_vals.append(ev["t_cm"])
        if ev["r_deg"] is not None:
            r_vals.append(ev["r_deg"])
        for k in counts:
            counts[k] += int(ev[k] or 0)
        fc = it_rec.get("failure_code", "F3")
        if fc in f_counts:
            f_counts[fc] += 1
        if it_rec.get("is_hard_discard"):
            hard_discard_count += 1
        rt = it_rec["dt_opt_s"] if it_rec["dt_opt_s"] is not None else rec.get("runtime_s")
        if rt is not None:
            rt_vals.append(float(rt))

    t_arr = np.asarray(t_vals, dtype=np.float64)
    r_arr = np.asarray(r_vals, dtype=np.float64)
    fc_str = ";".join(f"{fc}:{f_counts[fc]}" for fc in FAILURE_CODES)

    return {
        "n_eval": len(t_vals),
        "mean_t_cm": float(np.mean(t_arr)) if len(t_arr) else None,
        "med_t_cm": float(np.median(t_arr)) if len(t_arr) else None,
        "rmse_t_cm": float(np.sqrt(np.mean(t_arr**2))) if len(t_arr) else None,
        "max_t_cm": float(np.max(t_arr)) if len(t_arr) else None,
        "mean_r_deg": float(np.mean(r_arr)) if len(r_arr) else None,
        "med_r_deg": float(np.median(r_arr)) if len(r_arr) else None,
        "rmse_r_deg": float(np.sqrt(np.mean(r_arr**2))) if len(r_arr) else None,
        "max_r_deg": float(np.max(r_arr)) if len(r_arr) else None,
        **counts,
        "failure_counts": fc_str,
        "hard_discard_count": hard_discard_count,
        "mean_runtime_s": float(np.mean(rt_vals)) if rt_vals else None,
        "sum_runtime_s": float(np.sum(rt_vals)) if rt_vals else None,
    }


def build_core_ablation_tables(
    runs: dict[tuple[str, str, str], dict[str, Any]],
    *,
    budget: str = DT_DEFAULT_BUDGET,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Table 4 (core_ablation_per_seq.csv) and Table 3 (core_ablation_summary.csv)."""
    per_seq_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for cond in CORE_CONDITIONS:
        is_oracle = int(cond == "A0_GT_DT")
        method_group = "oracle" if is_oracle else "gt_free_core"
        for it in ITERS:
            for seq in ALL_SEQS:
                rec = runs.get((seq, cond, budget))
                it_rec = rec["iters"].get(it) if rec else None
                if it_rec is None:
                    per_seq_rows.append(
                        {
                            "condition": cond,
                            "method_group": method_group,
                            "is_oracle": is_oracle,
                            "budget": budget,
                            "iter": it,
                            "seq": seq,
                            "status": "missing",
                            "t_cm": "",
                            "r_deg": "",
                            "tx_cm": "",
                            "ty_cm": "",
                            "tz_cm": "",
                            "rx_deg": "",
                            "ry_deg": "",
                            "rz_deg": "",
                            "t_lt_2": "",
                            "t_lt_3": "",
                            "t_lt_5": "",
                            "t_lt_10": "",
                            "r_lt_01": "",
                            "r_lt_02": "",
                            "r_lt_05": "",
                            "joint_5_02": "",
                            "joint_10_05": "",
                            "med_dt_px": "",
                            "gate_survival": "",
                            "n_active": "",
                            "n_visible": "",
                            "opt_status": "",
                            "opt_success": "",
                            "is_hard_discard": "",
                            "failure_code": "",
                            "runtime_s": "",
                            "dt_opt_s": "",
                            "nfev": "",
                            "njev": "",
                        }
                    )
                    continue
                ev = it_rec["eval_after"]
                per_seq_rows.append(
                    {
                        "condition": cond,
                        "method_group": method_group,
                        "is_oracle": is_oracle,
                        "budget": budget,
                        "iter": it,
                        "seq": seq,
                        "status": rec["status"],
                        "t_cm": _fmt_float(ev["t_cm"]),
                        "r_deg": _fmt_float(ev["r_deg"]),
                        "tx_cm": _fmt_float(ev["tx_cm"]),
                        "ty_cm": _fmt_float(ev["ty_cm"]),
                        "tz_cm": _fmt_float(ev["tz_cm"]),
                        "rx_deg": _fmt_float(ev["rx_deg"]),
                        "ry_deg": _fmt_float(ev["ry_deg"]),
                        "rz_deg": _fmt_float(ev["rz_deg"]),
                        "t_lt_2": _fmt_int(ev["t_lt_2"]),
                        "t_lt_3": _fmt_int(ev["t_lt_3"]),
                        "t_lt_5": _fmt_int(ev["t_lt_5"]),
                        "t_lt_10": _fmt_int(ev["t_lt_10"]),
                        "r_lt_01": _fmt_int(ev["r_lt_01"]),
                        "r_lt_02": _fmt_int(ev["r_lt_02"]),
                        "r_lt_05": _fmt_int(ev["r_lt_05"]),
                        "joint_5_02": _fmt_int(ev["joint_5_02"]),
                        "joint_10_05": _fmt_int(ev["joint_10_05"]),
                        "med_dt_px": _fmt_float(it_rec["med_dt_px"], 4),
                        "gate_survival": _fmt_float(it_rec["gate_survival"], 6),
                        "n_active": _fmt_int(it_rec["n_active"]),
                        "n_visible": _fmt_int(it_rec["n_visible"]),
                        "opt_status": _fmt_int(it_rec["opt_status"]),
                        "opt_success": int(bool(it_rec["opt_success"])),
                        "is_hard_discard": int(bool(it_rec["is_hard_discard"])),
                        "failure_code": it_rec["failure_code"],
                        "runtime_s": _fmt_float(rec["runtime_s"], 4),
                        "dt_opt_s": _fmt_float(it_rec["dt_opt_s"], 4),
                        "nfev": _fmt_int(it_rec["nfev"]),
                        "njev": _fmt_int(it_rec["njev"]),
                    }
                )

            for subset_name, subset_seqs in SUBSETS.items():
                recs = [runs.get((s, cond, budget)) for s in subset_seqs if (s, cond, budget) in runs]
                agg = _aggregate_subset_metrics(recs, it=it)
                summary_rows.append(
                    {
                        "condition": cond,
                        "method_group": method_group,
                        "is_oracle": is_oracle,
                        "budget": budget,
                        "iter": it,
                        "subset": subset_name,
                        "n_seqs": len(subset_seqs),
                        "n_eval": agg["n_eval"],
                        "mean_t_cm": _fmt_float(agg["mean_t_cm"]),
                        "med_t_cm": _fmt_float(agg["med_t_cm"]),
                        "rmse_t_cm": _fmt_float(agg["rmse_t_cm"]),
                        "max_t_cm": _fmt_float(agg["max_t_cm"]),
                        "mean_r_deg": _fmt_float(agg["mean_r_deg"]),
                        "med_r_deg": _fmt_float(agg["med_r_deg"]),
                        "rmse_r_deg": _fmt_float(agg["rmse_r_deg"]),
                        "max_r_deg": _fmt_float(agg["max_r_deg"]),
                        "t_lt_2": agg["t_lt_2"],
                        "t_lt_3": agg["t_lt_3"],
                        "t_lt_5": agg["t_lt_5"],
                        "t_lt_10": agg["t_lt_10"],
                        "r_lt_01": agg["r_lt_01"],
                        "r_lt_02": agg["r_lt_02"],
                        "r_lt_05": agg["r_lt_05"],
                        "joint_5_02": agg["joint_5_02"],
                        "joint_10_05": agg["joint_10_05"],
                        "failure_counts": agg["failure_counts"],
                        "hard_discard_count": agg["hard_discard_count"],
                        "mean_runtime_s": _fmt_float(agg["mean_runtime_s"], 4),
                        "sum_runtime_s": _fmt_float(agg["sum_runtime_s"], 4),
                    }
                )

    return per_seq_rows, summary_rows


def build_factorial_rows(
    inits_map: dict[str, dict[str, Any]],
    runs: dict[tuple[str, str, str], dict[str, Any]],
    gt_cache: dict[str, np.ndarray | None],
    *,
    budget: str = DT_DEFAULT_BUDGET,
) -> list[dict[str, Any]]:
    """Table 5: Exact 2x2 multi-scale factorial (A4a, A4b, A5b, A5)."""
    rows: list[dict[str, Any]] = []
    init_alias_map = {
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS": ("A4a_Surface_C3", "A4a", "a4a", "A4a_GLOBAL_SCALE_FIXED_WINDOWS", "X_c3_a4a"),
        "A4b_GLOBAL_INIT_MULTI_SCALE": ("A4b_Surface_C3", "A4b", "a4b", "A4b_GLOBAL_INIT_MULTI_SCALE", "X_c3_a4b"),
        "A5b_MULTI_INIT_GLOBAL_SCALE": ("A5b_Surface_C3", "A5b", "a5b", "A5b_MULTI_INIT_GLOBAL_SCALE", "X_c3_a5b"),
        "A5_MULTI_HE_SURFACE_DT": ("A5_Surface_C3", "A5", "a5", "surface_c3", "X_c3", "A5_MULTI_HE_SURFACE_DT", "X_c3_a5"),
    }
    for spec in FACTORIAL_SPECS:
        cond = spec["condition"]
        for subset_name, subset_seqs in SUBSETS.items():
            surf_t: list[float] = []
            surf_r: list[float] = []
            for s in subset_seqs:
                entry, mat = _extract_init_entry(inits_map.get(s), init_alias_map[cond])
                run_rec = runs.get((s, cond, budget))
                if mat is None and run_rec is not None:
                    mat = run_rec.get("X_c3_4x4") or run_rec.get("X_init_4x4")
                raw_ev = (
                    (entry.get("eval") if isinstance(entry.get("eval"), dict) else (entry.get("eval_init") if isinstance(entry.get("eval_init"), dict) else entry))
                    if entry
                    else None
                )
                if raw_ev is None and run_rec and "I1" in run_rec["iters"]:
                    raw_ev = run_rec["iters"]["I1"]["eval_before"]
                ev = _complete_eval_dict(raw_ev, mat, gt_cache.get(s))
                if ev["t_cm"] is not None:
                    surf_t.append(ev["t_cm"])
                if ev["r_deg"] is not None:
                    surf_r.append(ev["r_deg"])

            recs = [runs.get((s, cond, budget)) for s in subset_seqs if (s, cond, budget) in runs]
            agg_i1 = _aggregate_subset_metrics(recs, it="I1")
            agg_i2 = _aggregate_subset_metrics(recs, it="I2")

            note = spec["fixed_window_note"]
            for r in recs:
                if r.get("fixed_window_note"):
                    note = str(r["fixed_window_note"])
                    break

            rows.append(
                {
                    "condition": cond,
                    "he_init": spec["he_init"],
                    "surface_scale": spec["surface_scale"],
                    "subset": subset_name,
                    "n_seqs": len(subset_seqs),
                    "n_eval_i2": agg_i2["n_eval"],
                    "surface_mean_t_cm": _fmt_float(np.mean(surf_t) if surf_t else None),
                    "surface_mean_r_deg": _fmt_float(np.mean(surf_r) if surf_r else None),
                    "dt_i1_mean_t_cm": _fmt_float(agg_i1["mean_t_cm"]),
                    "dt_i1_mean_r_deg": _fmt_float(agg_i1["mean_r_deg"]),
                    "dt_i2_mean_t_cm": _fmt_float(agg_i2["mean_t_cm"]),
                    "dt_i2_mean_r_deg": _fmt_float(agg_i2["mean_r_deg"]),
                    "dt_i2_med_t_cm": _fmt_float(agg_i2["med_t_cm"]),
                    "dt_i2_max_t_cm": _fmt_float(agg_i2["max_t_cm"]),
                    "joint_5_02": agg_i2["joint_5_02"],
                    "joint_10_05": agg_i2["joint_10_05"],
                    "fixed_window_note": note,
                }
            )
    return rows


def _extract_paired_comparison(
    comparison_id: str,
    ref_label: str,
    cand_label: str,
    description: str,
    is_oracle_comp: int,
    it: str,
    subset_name: str,
    subset_seqs: tuple[str, ...],
    ref_data: dict[str, dict[str, Any]],
    cand_data: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute paired statistics for both t_cm and r_deg plus McNemar exact on joint_5_02."""
    common_seqs = [s for s in subset_seqs if s in ref_data and s in cand_data]
    ref_t = [ref_data[s]["t_cm"] for s in common_seqs]
    cand_t = [cand_data[s]["t_cm"] for s in common_seqs]
    ref_r = [ref_data[s]["r_deg"] for s in common_seqs]
    cand_r = [cand_data[s]["r_deg"] for s in common_seqs]

    st_t = compute_paired_stats(common_seqs, ref_t, cand_t, tie_tol=TIE_TOL_T_CM)
    st_r = compute_paired_stats(common_seqs, ref_r, cand_r, tie_tol=TIE_TOL_R_DEG)

    j_pairs = [
        (int(ref_data[s]["joint_5_02"]), int(cand_data[s]["joint_5_02"]))
        for s in common_seqs
        if ref_data[s].get("joint_5_02") is not None and cand_data[s].get("joint_5_02") is not None
    ]
    ref_j = [p[0] for p in j_pairs]
    cand_j = [p[1] for p in j_pairs]
    mc = mcnemar_exact_test(ref_j, cand_j)

    paired_rows: list[dict[str, Any]] = []
    for metric_name, st, tol in (("t_cm", st_t, TIE_TOL_T_CM), ("r_deg", st_r, TIE_TOL_R_DEG)):
        paired_rows.append(
            {
                "comparison_id": comparison_id,
                "label": description,
                "ref_cond": ref_label,
                "cand_cond": cand_label,
                "sign_convention": "cand_minus_ref",
                "is_oracle_comparison": is_oracle_comp,
                "iter": it,
                "subset": subset_name,
                "metric": metric_name,
                "n_seqs": len(subset_seqs),
                "n_paired": st["n_paired"],
                "mean_ref": _fmt_float(st["mean_ref"]),
                "mean_cand": _fmt_float(st["mean_cand"]),
                "mean_diff": _fmt_float(st["mean_diff"]),
                "med_diff": _fmt_float(st["med_diff"]),
                "ci95_lo": _fmt_float(st["ci95_lo"]),
                "ci95_hi": _fmt_float(st["ci95_hi"]),
                "bootstrap_B": BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "wilcoxon_p": _fmt_float(st["wilcoxon_p"], 6),
                "tie_tol": tol,
                "n_imp": st["n_imp"],
                "n_deg": st["n_deg"],
                "n_tie": st["n_tie"],
                "joint_5_02_ref": sum(ref_j) if j_pairs else "",
                "joint_5_02_cand": sum(cand_j) if j_pairs else "",
                "delta_joint_5_02": _fmt_float(mc["delta_rate"], 6),
                "delta_count_joint_5_02": mc["delta_count"] if j_pairs else "",
                "mcnemar_n01": mc["n01"] if j_pairs else "",
                "mcnemar_n10": mc["n10"] if j_pairs else "",
                "mcnemar_exact_p": _fmt_float(mc["p_value"], 6),
                "loso_min": _fmt_float(st["loso_min"]),
                "loso_max": _fmt_float(st["loso_max"]),
                "loso_most_inf_seq": st["loso_most_inf_seq"],
            }
        )

    contrib_row = {
        "comparison_id": comparison_id,
        "label": description,
        "ref_cond": ref_label,
        "cand_cond": cand_label,
        "sign_convention": "cand_minus_ref",
        "is_oracle_comparison": is_oracle_comp,
        "iter": it,
        "subset": subset_name,
        "n_paired": st_t["n_paired"],
        "t_mean_diff_cm": _fmt_float(st_t["mean_diff"]),
        "t_med_diff_cm": _fmt_float(st_t["med_diff"]),
        "t_ci95_lo": _fmt_float(st_t["ci95_lo"]),
        "t_ci95_hi": _fmt_float(st_t["ci95_hi"]),
        "t_wilcoxon_p": _fmt_float(st_t["wilcoxon_p"], 6),
        "t_imp_deg_tie": f"{st_t['n_imp']}/{st_t['n_deg']}/{st_t['n_tie']}",
        "t_loso_min": _fmt_float(st_t["loso_min"]),
        "t_loso_max": _fmt_float(st_t["loso_max"]),
        "t_loso_most_inf_seq": st_t["loso_most_inf_seq"],
        "r_mean_diff_deg": _fmt_float(st_r["mean_diff"]),
        "r_med_diff_deg": _fmt_float(st_r["med_diff"]),
        "r_ci95_lo": _fmt_float(st_r["ci95_lo"]),
        "r_ci95_hi": _fmt_float(st_r["ci95_hi"]),
        "r_wilcoxon_p": _fmt_float(st_r["wilcoxon_p"], 6),
        "r_imp_deg_tie": f"{st_r['n_imp']}/{st_r['n_deg']}/{st_r['n_tie']}",
        "r_loso_most_inf_seq": st_r["loso_most_inf_seq"],
        "joint_5_02_ref": sum(ref_j) if j_pairs else "",
        "joint_5_02_cand": sum(cand_j) if j_pairs else "",
        "delta_joint_5_02": _fmt_float(mc["delta_rate"], 6),
        "delta_count_joint_5_02": mc["delta_count"] if j_pairs else "",
        "mcnemar_exact_p": _fmt_float(mc["p_value"], 6),
    }
    return paired_rows, contrib_row


def build_contribution_and_paired_tables(
    runs: dict[tuple[str, str, str], dict[str, Any]],
    *,
    budget: str = DT_DEFAULT_BUDGET,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Table 10 (contribution_analysis.csv) and paired_statistics.csv."""
    paired_rows: list[dict[str, Any]] = []
    contrib_rows: list[dict[str, Any]] = []

    def _cond_eval_map(cond: str, it: str, stage: str = "after") -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for seq in ALL_SEQS:
            rec = runs.get((seq, cond, budget))
            if not rec:
                continue
            it_rec = rec["iters"].get(it)
            if not it_rec:
                continue
            ev = it_rec["eval_after"] if stage == "after" else it_rec["eval_before"]
            if ev["t_cm"] is not None and ev["r_deg"] is not None:
                out[seq] = ev
        return out

    # 1) Cross-condition Section-9 comparisons
    for comp_id, ref_cond, cand_cond, label, is_oracle_comp in SECTION9_COMPARISONS:
        for it in ITERS:
            ref_map = _cond_eval_map(ref_cond, it, stage="after")
            cand_map = _cond_eval_map(cand_cond, it, stage="after")
            for subset_name, subset_seqs in SUBSETS.items():
                p_rows, c_row = _extract_paired_comparison(
                    comp_id, ref_cond, cand_cond, label, is_oracle_comp, it, subset_name, subset_seqs, ref_map, cand_map
                )
                paired_rows.extend(p_rows)
                contrib_rows.append(c_row)

    # 2) X_before_DT vs X_after_DT for each core condition
    for cond in CORE_CONDITIONS:
        is_oracle_comp = int(cond == "A0_GT_DT")
        for it in ITERS:
            ref_map = _cond_eval_map(cond, it, stage="before")
            cand_map = _cond_eval_map(cond, it, stage="after")
            for subset_name, subset_seqs in SUBSETS.items():
                p_rows, c_row = _extract_paired_comparison(
                    f"dt_refinement_effect__{cond}",
                    f"{cond}::X_before_DT",
                    f"{cond}::X_after_DT",
                    f"DT refinement effect ({cond} after - before)",
                    is_oracle_comp,
                    it,
                    subset_name,
                    subset_seqs,
                    ref_map,
                    cand_map,
                )
                paired_rows.extend(p_rows)
                contrib_rows.append(c_row)

    return contrib_rows, paired_rows


def build_frame_budget_rows(
    runs: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Table 11: Frame budget × condition × iter interaction (summaries + per-seq rows)."""
    rows: list[dict[str, Any]] = []
    for budget in DT_BUDGETS_114F:
        for cond in BUDGET_CONDITIONS_114F:
            is_oracle = int(cond == "A0_GT_DT")
            method_group = "oracle" if is_oracle else "gt_free_core"
            for it in ITERS:
                # Summary rows across All_11, Non_Hwy_10, Normal_9
                for subset_name, subset_seqs in SUBSETS.items():
                    recs = [runs.get((s, cond, budget)) for s in subset_seqs if (s, cond, budget) in runs]
                    agg = _aggregate_subset_metrics(recs, it=it)
                    rows.append(
                        {
                            "row_type": "summary",
                            "budget": budget,
                            "condition": cond,
                            "method_group": method_group,
                            "is_oracle": is_oracle,
                            "iter": it,
                            "subset_or_seq": subset_name,
                            "n_seqs": len(subset_seqs),
                            "n_eval": agg["n_eval"],
                            "mean_t_cm": _fmt_float(agg["mean_t_cm"]),
                            "med_t_cm": _fmt_float(agg["med_t_cm"]),
                            "rmse_t_cm": _fmt_float(agg["rmse_t_cm"]),
                            "max_t_cm": _fmt_float(agg["max_t_cm"]),
                            "mean_r_deg": _fmt_float(agg["mean_r_deg"]),
                            "med_r_deg": _fmt_float(agg["med_r_deg"]),
                            "rmse_r_deg": _fmt_float(agg["rmse_r_deg"]),
                            "max_r_deg": _fmt_float(agg["max_r_deg"]),
                            "t_lt_5": agg["t_lt_5"],
                            "r_lt_02": agg["r_lt_02"],
                            "joint_5_02": agg["joint_5_02"],
                            "joint_10_05": agg["joint_10_05"],
                            "failure_counts": agg["failure_counts"],
                            "hard_discard_count": agg["hard_discard_count"],
                            "mean_runtime_s": _fmt_float(agg["mean_runtime_s"], 4),
                            "sum_runtime_s": _fmt_float(agg["sum_runtime_s"], 4),
                            "failure_code": "",
                        }
                    )
                # Per-sequence rows
                for seq in ALL_SEQS:
                    rec = runs.get((seq, cond, budget))
                    it_rec = rec["iters"].get(it) if rec else None
                    if it_rec is None:
                        rows.append(
                            {
                                "row_type": "per_seq",
                                "budget": budget,
                                "condition": cond,
                                "method_group": method_group,
                                "is_oracle": is_oracle,
                                "iter": it,
                                "subset_or_seq": seq,
                                "n_seqs": 1,
                                "n_eval": 0,
                                "mean_t_cm": "",
                                "med_t_cm": "",
                                "rmse_t_cm": "",
                                "max_t_cm": "",
                                "mean_r_deg": "",
                                "med_r_deg": "",
                                "rmse_r_deg": "",
                                "max_r_deg": "",
                                "t_lt_5": "",
                                "r_lt_02": "",
                                "joint_5_02": "",
                                "joint_10_05": "",
                                "failure_counts": "",
                                "hard_discard_count": "",
                                "mean_runtime_s": "",
                                "sum_runtime_s": "",
                                "failure_code": "MISSING",
                            }
                        )
                        continue
                    ev = it_rec["eval_after"]
                    rt = it_rec["dt_opt_s"] if it_rec["dt_opt_s"] is not None else rec.get("runtime_s")
                    rows.append(
                        {
                            "row_type": "per_seq",
                            "budget": budget,
                            "condition": cond,
                            "method_group": method_group,
                            "is_oracle": is_oracle,
                            "iter": it,
                            "subset_or_seq": seq,
                            "n_seqs": 1,
                            "n_eval": int(ev["t_cm"] is not None),
                            "mean_t_cm": _fmt_float(ev["t_cm"]),
                            "med_t_cm": _fmt_float(ev["t_cm"]),
                            "rmse_t_cm": _fmt_float(ev["t_cm"]),
                            "max_t_cm": _fmt_float(ev["t_cm"]),
                            "mean_r_deg": _fmt_float(ev["r_deg"]),
                            "med_r_deg": _fmt_float(ev["r_deg"]),
                            "rmse_r_deg": _fmt_float(ev["r_deg"]),
                            "max_r_deg": _fmt_float(ev["r_deg"]),
                            "t_lt_5": _fmt_int(ev["t_lt_5"]),
                            "r_lt_02": _fmt_int(ev["r_lt_02"]),
                            "joint_5_02": _fmt_int(ev["joint_5_02"]),
                            "joint_10_05": _fmt_int(ev["joint_10_05"]),
                            "failure_counts": f"{it_rec['failure_code']}:1",
                            "hard_discard_count": int(bool(it_rec["is_hard_discard"])),
                            "mean_runtime_s": _fmt_float(rt, 4),
                            "sum_runtime_s": _fmt_float(rt, 4),
                            "failure_code": it_rec["failure_code"],
                        }
                    )
    return rows


def _load_historical_upstream_reference() -> dict[str, Any]:
    """Read-only historical upstream reference timings from prior committed reports."""
    exp106_e2: dict[str, Any] = {}
    if HISTORICAL_EXP106_RUNTIME_CSV.is_file():
        try:
            with HISTORICAL_EXP106_RUNTIME_CSV.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("cond") == "E2_PGO_WIN":
                        exp106_e2 = row
                        break
        except Exception:
            exp106_e2 = {}

    exp113_rt = _read_json_safe(HISTORICAL_EXP113_RUNTIME_JSON) or {}
    exp113_parts = exp113_rt.get("parts") if isinstance(exp113_rt.get("parts"), dict) else {}

    return {
        "is_measured_in_exp114": False,
        "provenance_note": (
            "Historical cached upstream references loaded from prior experiment reports/CSVs. "
            "NOT re-executed or measured during EXP-114."
        ),
        "pycolmap_sfm": {
            "sum_wall_s": None,
            "status": "not_recorded_in_exp106_exp113_csvs",
            "note": "Cached SfM outputs reused; original PyCOLMAP runtime not re-measured in EXP-114.",
        },
        "glim_lidar_odometry": {
            "sum_wall_s": None,
            "status": "not_recorded_in_exp106_exp113_csvs",
            "note": "Cached GLIM batch64_times odometry reused; original GLIM runtime not re-measured in EXP-114.",
        },
        "balm2_and_pgo": {
            "sum_wall_s": _to_float(exp106_e2.get("pose_opt_s")),
            "source": str(HISTORICAL_EXP106_RUNTIME_CSV),
            "source_condition": "E2_PGO_WIN",
            "note": "Combined BALM2 + PGO pose optimization sum across All-11 (historical EXP-106 table).",
        },
        "plane_extraction": {
            "sum_wall_s": _to_float(exp106_e2.get("plane_extract_s")),
            "source": str(HISTORICAL_EXP106_RUNTIME_CSV),
            "source_condition": "E2_PGO_WIN",
            "peak_rss_mb": _to_float(exp106_e2.get("peak_rss_mb")),
            "note": "Historical EXP-106 E2_PGO_WIN plane extraction sum across All-11.",
        },
        "exp113_reference_runs": {
            "source": str(HISTORICAL_EXP113_RUNTIME_JSON),
            "part_a_sum_wall_s": _to_float(exp113_parts.get("part_a", {}).get("sum_wall_s"))
            if isinstance(exp113_parts.get("part_a"), dict)
            else None,
            "part_b_sum_wall_s": _to_float(exp113_parts.get("part_b", {}).get("sum_wall_s"))
            if isinstance(exp113_parts.get("part_b"), dict)
            else None,
            "part_c_sum_wall_s": _to_float(exp113_parts.get("part_c", {}).get("sum_wall_s"))
            if isinstance(exp113_parts.get("part_c"), dict)
            else None,
        },
    }


def _agg_timing_series(values: list[float | None]) -> dict[str, Any]:
    valid = [float(v) for v in values if _to_float(v) is not None]
    if not valid:
        return {"n_seqs": 0, "sum_s": None, "mean_s": None, "max_s": None}
    return {
        "n_seqs": len(valid),
        "sum_s": round(float(np.sum(valid)), 4),
        "mean_s": round(float(np.mean(valid)), 4),
        "max_s": round(float(np.max(valid)), 4),
    }


def build_runtime_summary(
    inits_map: dict[str, dict[str, Any]],
    runs: dict[tuple[str, str, str], dict[str, Any]],
    seq_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Table 12: Strictly separates measured EXP-114 times from historical upstream refs."""
    per_seq: dict[str, dict[str, Any]] = {}
    series: dict[str, list[float | None]] = {
        "he_glob_s": [],
        "he_multi_s": [],
        "gnd_pre_s": [],
        "surface_s": [],
        "dt_preproc_f384_s": [],
        "dt_opt_s": [],
        "peak_rss_mb": [],
    }
    by_budget_dt_opt: dict[str, list[float | None]] = {b: [] for b in DT_BUDGETS_114F}

    for seq in ALL_SEQS:
        idata = inits_map.get(seq) or {}
        itg = idata.get("timing") if isinstance(idata.get("timing"), dict) else {}
        irt = idata.get("runtime_s") if isinstance(idata.get("runtime_s"), dict) else {}
        conds_inits = idata.get("conditions") if isinstance(idata.get("conditions"), dict) else {}
        a5_init_rt = (
            conds_inits.get("A5_MULTI_HE_SURFACE_DT", {}).get("runtime_s", {})
            if isinstance(conds_inits.get("A5_MULTI_HE_SURFACE_DT"), dict)
            and isinstance(conds_inits.get("A5_MULTI_HE_SURFACE_DT", {}).get("runtime_s"), dict)
            else {}
        )
        meta = seq_meta.get(seq) or {}
        r_a5_f384 = runs.get((seq, "A5_MULTI_HE_SURFACE_DT", "F384"))

        he_glob_s = _to_float(_first_present(itg, ("he_glob_s", "he_global_s")))
        if he_glob_s is None:
            he_glob_s = _to_float(_first_present(irt, ("he_glob_s", "he_global_s")))
        he_multi_s = _to_float(_first_present(itg, ("he_multi_s",)))
        if he_multi_s is None:
            he_multi_s = _to_float(_first_present(irt, ("he_multi_s",)))
        gnd_pre_s = _to_float(_first_present(itg, ("gnd_pre_s", "ground_pre_s")))
        if gnd_pre_s is None:
            gnd_pre_s = _to_float(_first_present(a5_init_rt, ("gnd_pre_s", "ground_pre_s")))
        surface_s = _to_float(_first_present(itg, ("surface_s", "a5_surface_s", "c3_s")))
        if surface_s is None:
            surface_s = _to_float(_first_present(a5_init_rt, ("surface_s", "a5_surface_s", "c3_s")))

        dt_preproc_f384_s = _to_float(meta.get("dt_preproc_f384_s"))
        if dt_preproc_f384_s is None and r_a5_f384:
            dt_preproc_f384_s = r_a5_f384.get("dt_preproc_s")
        if dt_preproc_f384_s is None:
            dt_preproc_f384_s = _to_float(_first_present(itg, ("dt_preproc_f384_s", "dt_preproc_s")))

        dt_opt_s = r_a5_f384.get("dt_opt_total_s") if r_a5_f384 else None

        rss_cands = [
            _to_float(_first_present(idata, ("peak_rss_mb", "peak_rss_mib"))),
            _to_float(_first_present(itg, ("peak_rss_mb", "peak_rss_mib"))),
            _to_float(meta.get("peak_rss_mb")),
            _to_float(r_a5_f384.get("peak_rss_mb") if r_a5_f384 else None),
        ]
        rss_valid = [v for v in rss_cands if v is not None]
        peak_rss_mb = max(rss_valid) if rss_valid else None

        rec_s = {
            "he_glob_s": round(he_glob_s, 4) if he_glob_s is not None else None,
            "he_multi_s": round(he_multi_s, 4) if he_multi_s is not None else None,
            "gnd_pre_s": round(gnd_pre_s, 4) if gnd_pre_s is not None else None,
            "surface_s": round(surface_s, 4) if surface_s is not None else None,
            "dt_preproc_f384_s": round(dt_preproc_f384_s, 4) if dt_preproc_f384_s is not None else None,
            "dt_opt_s": round(dt_opt_s, 4) if dt_opt_s is not None else None,
            "peak_rss_mb": round(peak_rss_mb, 2) if peak_rss_mb is not None else None,
        }
        per_seq[seq] = rec_s
        for k in series:
            series[k].append(rec_s[k])

        for b in DT_BUDGETS_114F:
            rb = runs.get((seq, "A5_MULTI_HE_SURFACE_DT", b))
            by_budget_dt_opt[b].append(rb.get("dt_opt_total_s") if rb else None)

    rss_vals = [v for v in series["peak_rss_mb"] if v is not None]
    agg = {
        "he_glob_s": _agg_timing_series(series["he_glob_s"]),
        "he_multi_s": _agg_timing_series(series["he_multi_s"]),
        "gnd_pre_s": _agg_timing_series(series["gnd_pre_s"]),
        "surface_s": _agg_timing_series(series["surface_s"]),
        "dt_preproc_f384_s": _agg_timing_series(series["dt_preproc_f384_s"]),
        "dt_opt_s": _agg_timing_series(series["dt_opt_s"]),
        "peak_rss_mb": {
            "n_seqs": len(rss_vals),
            "max_mb": round(float(max(rss_vals)), 2) if rss_vals else None,
            "mean_mb": round(float(np.mean(rss_vals)), 2) if rss_vals else None,
        },
        "a5_dt_opt_by_budget": {b: _agg_timing_series(vs) for b, vs in by_budget_dt_opt.items()},
    }

    return _sanitize_json_obj(
        {
            "experiment": "SPADE-EXP-114",
            "table": "Table 12 - Runtime Summary",
            "measured_exp114": {
                "is_measured_in_exp114": True,
                "aggregate": agg,
                "per_seq": per_seq,
            },
            "historical_cached_upstream_reference": _load_historical_upstream_reference(),
        }
    )


# ---------------------------------------------------------------------------
# Public Entry Point & CLI
# ---------------------------------------------------------------------------
def build_stats_and_tables(
    *,
    runs_dir: Path = RUNS_CACHE_DIR,
    inits_dir: Path = INITS_CACHE_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, Path]:
    """Generate all required EXP-114 Table 1..5, 10..12 CSV/JSON deliverables."""
    runs_dir = Path(runs_dir)
    inits_dir = Path(inits_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inits_map = _load_inits_map(inits_dir)
    gt_cache: dict[str, np.ndarray | None] = {}
    for seq in ALL_SEQS:
        gt_cache[seq] = _extract_gt_for_seq(seq, inits_map)
    runs, seq_meta = _load_runs_map(runs_dir, inits_map, gt_cache)

    # 1. baseline_regression.csv (Table 1)
    reg_rows = build_baseline_regression_rows(inits_map, runs, gt_cache)
    reg_fields = [
        "check_id",
        "seq",
        "iter",
        "status",
        "ref_source",
        "cur_t_cm",
        "ref_t_cm",
        "diff_t_cm",
        "cur_r_deg",
        "ref_r_deg",
        "diff_r_deg",
        "pose_dT_cm",
        "pose_dR_deg",
        "tol_pass",
        "note",
    ]
    write_csv_rows(out_dir / "baseline_regression.csv", reg_fields, reg_rows)

    # 2. initialization_per_seq.csv (Table 2)
    init_rows = build_initialization_rows(inits_map, runs, gt_cache)
    init_fields = [
        "seq",
        "init_name",
        "condition",
        "is_oracle",
        "status",
        "t_cm",
        "r_deg",
        "tx_cm",
        "ty_cm",
        "tz_cm",
        "rx_deg",
        "ry_deg",
        "rz_deg",
        "init_med_dt_px",
        "init_gate_survival",
        "init_n_active",
        "init_n_visible",
        "init_ok",
        "runtime_s",
    ]
    write_csv_rows(out_dir / "initialization_per_seq.csv", init_fields, init_rows)

    # 3 & 4. core_ablation_per_seq.csv (Table 4) & core_ablation_summary.csv (Table 3)
    core_per_seq, core_summary = build_core_ablation_tables(runs, budget=DT_DEFAULT_BUDGET)
    core_per_seq_fields = [
        "condition",
        "method_group",
        "is_oracle",
        "budget",
        "iter",
        "seq",
        "status",
        "t_cm",
        "r_deg",
        "tx_cm",
        "ty_cm",
        "tz_cm",
        "rx_deg",
        "ry_deg",
        "rz_deg",
        "t_lt_2",
        "t_lt_3",
        "t_lt_5",
        "t_lt_10",
        "r_lt_01",
        "r_lt_02",
        "r_lt_05",
        "joint_5_02",
        "joint_10_05",
        "med_dt_px",
        "gate_survival",
        "n_active",
        "n_visible",
        "opt_status",
        "opt_success",
        "is_hard_discard",
        "failure_code",
        "runtime_s",
        "dt_opt_s",
        "nfev",
        "njev",
    ]
    write_csv_rows(out_dir / "core_ablation_per_seq.csv", core_per_seq_fields, core_per_seq)

    core_summary_fields = [
        "condition",
        "method_group",
        "is_oracle",
        "budget",
        "iter",
        "subset",
        "n_seqs",
        "n_eval",
        "mean_t_cm",
        "med_t_cm",
        "rmse_t_cm",
        "max_t_cm",
        "mean_r_deg",
        "med_r_deg",
        "rmse_r_deg",
        "max_r_deg",
        "t_lt_2",
        "t_lt_3",
        "t_lt_5",
        "t_lt_10",
        "r_lt_01",
        "r_lt_02",
        "r_lt_05",
        "joint_5_02",
        "joint_10_05",
        "failure_counts",
        "hard_discard_count",
        "mean_runtime_s",
        "sum_runtime_s",
    ]
    write_csv_rows(out_dir / "core_ablation_summary.csv", core_summary_fields, core_summary)

    # 5. factorial_ablation.csv (Table 5)
    fact_rows = build_factorial_rows(inits_map, runs, gt_cache, budget=DT_DEFAULT_BUDGET)
    fact_fields = [
        "condition",
        "he_init",
        "surface_scale",
        "subset",
        "n_seqs",
        "n_eval_i2",
        "surface_mean_t_cm",
        "surface_mean_r_deg",
        "dt_i1_mean_t_cm",
        "dt_i1_mean_r_deg",
        "dt_i2_mean_t_cm",
        "dt_i2_mean_r_deg",
        "dt_i2_med_t_cm",
        "dt_i2_max_t_cm",
        "joint_5_02",
        "joint_10_05",
        "fixed_window_note",
    ]
    write_csv_rows(out_dir / "factorial_ablation.csv", fact_fields, fact_rows)

    # 6 & 7. contribution_analysis.csv (Table 10) & paired_statistics.csv
    contrib_rows, paired_rows = build_contribution_and_paired_tables(runs, budget=DT_DEFAULT_BUDGET)
    contrib_fields = [
        "comparison_id",
        "label",
        "ref_cond",
        "cand_cond",
        "sign_convention",
        "is_oracle_comparison",
        "iter",
        "subset",
        "n_paired",
        "t_mean_diff_cm",
        "t_med_diff_cm",
        "t_ci95_lo",
        "t_ci95_hi",
        "t_wilcoxon_p",
        "t_imp_deg_tie",
        "t_loso_min",
        "t_loso_max",
        "t_loso_most_inf_seq",
        "r_mean_diff_deg",
        "r_med_diff_deg",
        "r_ci95_lo",
        "r_ci95_hi",
        "r_wilcoxon_p",
        "r_imp_deg_tie",
        "r_loso_most_inf_seq",
        "joint_5_02_ref",
        "joint_5_02_cand",
        "delta_joint_5_02",
        "delta_count_joint_5_02",
        "mcnemar_exact_p",
    ]
    write_csv_rows(out_dir / "contribution_analysis.csv", contrib_fields, contrib_rows)

    paired_fields = [
        "comparison_id",
        "label",
        "ref_cond",
        "cand_cond",
        "sign_convention",
        "is_oracle_comparison",
        "iter",
        "subset",
        "metric",
        "n_seqs",
        "n_paired",
        "mean_ref",
        "mean_cand",
        "mean_diff",
        "med_diff",
        "ci95_lo",
        "ci95_hi",
        "bootstrap_B",
        "bootstrap_seed",
        "wilcoxon_p",
        "tie_tol",
        "n_imp",
        "n_deg",
        "n_tie",
        "joint_5_02_ref",
        "joint_5_02_cand",
        "delta_joint_5_02",
        "delta_count_joint_5_02",
        "mcnemar_n01",
        "mcnemar_n10",
        "mcnemar_exact_p",
        "loso_min",
        "loso_max",
        "loso_most_inf_seq",
    ]
    write_csv_rows(out_dir / "paired_statistics.csv", paired_fields, paired_rows)

    # 8. frame_budget_interaction.csv (Table 11)
    fb_rows = build_frame_budget_rows(runs)
    fb_fields = [
        "row_type",
        "budget",
        "condition",
        "method_group",
        "is_oracle",
        "iter",
        "subset_or_seq",
        "n_seqs",
        "n_eval",
        "mean_t_cm",
        "med_t_cm",
        "rmse_t_cm",
        "max_t_cm",
        "mean_r_deg",
        "med_r_deg",
        "rmse_r_deg",
        "max_r_deg",
        "t_lt_5",
        "r_lt_02",
        "joint_5_02",
        "joint_10_05",
        "failure_counts",
        "hard_discard_count",
        "mean_runtime_s",
        "sum_runtime_s",
        "failure_code",
    ]
    write_csv_rows(out_dir / "frame_budget_interaction.csv", fb_fields, fb_rows)

    # 9. runtime_summary.json (Table 12)
    rt_summary = build_runtime_summary(inits_map, runs, seq_meta)
    write_json_atomic(out_dir / "runtime_summary.json", rt_summary)

    return {
        "baseline_regression": out_dir / "baseline_regression.csv",
        "initialization_per_seq": out_dir / "initialization_per_seq.csv",
        "core_ablation_per_seq": out_dir / "core_ablation_per_seq.csv",
        "core_ablation_summary": out_dir / "core_ablation_summary.csv",
        "factorial_ablation": out_dir / "factorial_ablation.csv",
        "contribution_analysis": out_dir / "contribution_analysis.csv",
        "paired_statistics": out_dir / "paired_statistics.csv",
        "frame_budget_interaction": out_dir / "frame_budget_interaction.csv",
        "runtime_summary": out_dir / "runtime_summary.json",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SPADE-EXP-114 Agent E: stats & publication tables.")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_CACHE_DIR)
    parser.add_argument("--inits-dir", type=Path, default=INITS_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    outputs = build_stats_and_tables(
        runs_dir=args.runs_dir,
        inits_dir=args.inits_dir,
        out_dir=args.out_dir,
    )
    print(f"EXP-114 Agent E wrote {len(outputs)} deliverables to {args.out_dir}:")
    for k, p in outputs.items():
        print(f"  - {k}: {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
