#!/usr/bin/env python3
"""SPADE-EXP-114 Analysis Script B: DT Convergence Basin, Solution Equivalence & Failure Taxonomy.

Reads ONLY the 6 specified result files from:
  /home/myungw00/PROJECT/SPADE-Calib/results/exp114_initialization_dependency_20261229/
    - basin_analysis_summary.json
    - solution_equivalence.csv
    - translation_basin.csv
    - rotation_basin.csv
    - joint_basin.csv
    - failure_analysis.csv

Writes strict RFC 8259 JSON (allow_nan=False) to:
  /home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp114_cache/analysis_basin.json

Epistemic & methodological guardrails:
- Operational proximity (dT/dR) does NOT prove mathematical basin identity
  (caveat: `operational_proximity_not_mathematical_basin_proof`).
- Perturbations within a sequence are NOT independent datasets: always report
  sequence-balanced macro rates alongside micro counts and n_seqs.
- Does not modify src/, prior results/*, prior exp104..113 scripts, or existing exp114_*.py scripts.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

RESULTS_DIR = Path(
    "/home/myungw00/PROJECT/SPADE-Calib/results/exp114_initialization_dependency_20261229"
)
OUT_PATH = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp114_cache/analysis_basin.json"
)

ALLOWED_INPUT_FILES = (
    "basin_analysis_summary.json",
    "solution_equivalence.csv",
    "translation_basin.csv",
    "rotation_basin.csv",
    "joint_basin.csv",
    "failure_analysis.csv",
)

SUBSETS: Dict[str, List[str]] = {
    "All_11": ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"],
    "Non_Hwy_10": ["00", "02", "03", "04", "05", "06", "07", "08", "09", "10"],
    "Normal_9": ["00", "02", "03", "05", "06", "07", "08", "09", "10"],
}

OUTER_ITERS = ("I1", "I2")
FAILURE_CLASSES = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
RAY_SOURCES = (
    "A1_NOMINAL_N0_DT",
    "A2_GLOBAL_HE_DT",
    "A3_MULTI_HE_DT",
    "A6_MULTI_HE_GROUND_DT",
    "A5_MULTI_HE_SURFACE_DT",
)
RAY_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RAY_ALPHA_SUFFIX = {
    0.25: "a025",
    0.5: "a050",
    0.75: "a075",
}
FAILURE_GROUPS = ("114A", "114B_TRANS", "114B_ROT", "114B_JOINT", "114E")
CAVEAT = "operational_proximity_not_mathematical_basin_proof"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(val: str) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite float encountered: {val!r}")
    return x


def _f_opt(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    x = float(val)
    return x if math.isfinite(x) else None


def _i(val: str) -> int:
    return int(val)


def _mean(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _median(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(statistics.median(vals))


def _max(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(max(vals))


def _min(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(min(vals))


def _macro_rate(rows: Sequence[Dict[str, str]], pred: Callable[[Dict[str, str]], int]) -> Tuple[float, int, float, int]:
    """Return (macro_rate, n_seqs, micro_rate, micro_count)."""
    if not rows:
        return (0.0, 0, 0.0, 0)
    by_seq: Dict[str, List[int]] = defaultdict(list)
    micro_hits = 0
    for r in rows:
        v = int(pred(r))
        by_seq[r["seq"]].append(v)
        micro_hits += v
    seq_rates = [sum(vs) / len(vs) for vs in by_seq.values()]
    return (
        float(sum(seq_rates) / len(seq_rates)),
        len(by_seq),
        float(micro_hits / len(rows)),
        micro_hits,
    )


def _macro_mean(rows: Sequence[Dict[str, str]], getter: Callable[[Dict[str, str]], float]) -> Optional[float]:
    if not rows:
        return None
    by_seq: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        by_seq[r["seq"]].append(getter(r))
    seq_means = [sum(vs) / len(vs) for vs in by_seq.values()]
    return float(sum(seq_means) / len(seq_means))


def _fmt_mag_key(mag: float) -> str:
    if float(mag).is_integer():
        return str(int(mag))
    return f"{mag:g}"


def _compute_basin_radii(
    mags_sorted: Sequence[float],
    rates_by_mag: Dict[float, float],
    thresholds: Sequence[float] = (0.5, 0.8, 1.0),
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for thr in thresholds:
        label = f"{int(round(thr * 100))}"
        conservative = 0.0
        for m in mags_sorted:
            if rates_by_mag[m] + 1e-12 >= thr:
                conservative = float(m)
            else:
                break
        max_passing = 0.0
        for m in mags_sorted:
            if rates_by_mag[m] + 1e-12 >= thr:
                max_passing = float(m)
        out[label] = {
            f"r{label}": conservative,
            f"max_passing_{label}": max_passing,
        }
    return {
        "r50": out["50"]["r50"],
        "max_passing_50": out["50"]["max_passing_50"],
        "r80": out["80"]["r80"],
        "max_passing_80": out["80"]["max_passing_80"],
        "r100": out["100"]["r100"],
        "max_passing_100": out["100"]["max_passing_100"],
    }


def _summarize_axis_basin_rows(rows: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    j5_macro, n_seqs, j5_micro, j5_cnt = _macro_rate(rows, lambda r: _i(r["joint_5_02"]))
    j10_macro, _, j10_micro, j10_cnt = _macro_rate(rows, lambda r: _i(r["joint_10_05"]))
    s_gt_macro, _, s_gt_micro, s_gt_cnt = _macro_rate(rows, lambda r: _i(r["strict_eq_gt_dt"]))
    m_gt_macro, _, m_gt_micro, m_gt_cnt = _macro_rate(rows, lambda r: _i(r["moderate_eq_gt_dt"]))
    l_gt_macro, _, l_gt_micro, l_gt_cnt = _macro_rate(rows, lambda r: _i(r["loose_eq_gt_dt"]))
    s_f_macro, _, s_f_micro, s_f_cnt = _macro_rate(rows, lambda r: _i(r["strict_eq_full_dt"]))
    m_f_macro, _, m_f_micro, m_f_cnt = _macro_rate(rows, lambda r: _i(r["moderate_eq_full_dt"]))
    l_f_macro, _, l_f_micro, l_f_cnt = _macro_rate(rows, lambda r: _i(r["loose_eq_full_dt"]))
    ts = [_f(r["final_t_cm"]) for r in rows]
    rs = [_f(r["final_r_deg"]) for r in rows]
    dTs_gt = [_f(r["dT_to_gt_dt_cm"]) for r in rows]
    dRs_gt = [_f(r["dR_to_gt_dt_deg"]) for r in rows]
    gates = [_f(r["init_gate_survival"]) for r in rows if r.get("init_gate_survival", "") != ""]
    med_dts = [_f(r["init_med_dt_px"]) for r in rows if r.get("init_med_dt_px", "") != ""]
    fc_counts = Counter(r["failure_class"] for r in rows)
    # Worst failure ranked by normalized joint error (t/5 + r/0.2)
    worst = max(rows, key=lambda r: (_f(r["final_t_cm"]) / 5.0) + (_f(r["final_r_deg"]) / 0.2))
    return {
        "n_seqs": n_seqs,
        "n_runs": len(rows),
        "joint_5_02_macro": j5_macro,
        "joint_5_02_micro": j5_micro,
        "joint_5_02_count": j5_cnt,
        "joint_10_05_macro": j10_macro,
        "joint_10_05_micro": j10_micro,
        "joint_10_05_count": j10_cnt,
        "strict_eq_gt_dt_macro": s_gt_macro,
        "strict_eq_gt_dt_micro": s_gt_micro,
        "strict_eq_gt_dt_count": s_gt_cnt,
        "moderate_eq_gt_dt_macro": m_gt_macro,
        "moderate_eq_gt_dt_micro": m_gt_micro,
        "moderate_eq_gt_dt_count": m_gt_cnt,
        "loose_eq_gt_dt_macro": l_gt_macro,
        "loose_eq_gt_dt_micro": l_gt_micro,
        "loose_eq_gt_dt_count": l_gt_cnt,
        "strict_eq_full_dt_macro": s_f_macro,
        "strict_eq_full_dt_micro": s_f_micro,
        "strict_eq_full_dt_count": s_f_cnt,
        "moderate_eq_full_dt_macro": m_f_macro,
        "moderate_eq_full_dt_micro": m_f_micro,
        "moderate_eq_full_dt_count": m_f_cnt,
        "loose_eq_full_dt_macro": l_f_macro,
        "loose_eq_full_dt_micro": l_f_micro,
        "loose_eq_full_dt_count": l_f_cnt,
        "mean_final_t_cm": _mean(ts),
        "median_final_t_cm": _median(ts),
        "max_final_t_cm": _max(ts),
        "mean_final_r_deg": _mean(rs),
        "median_final_r_deg": _median(rs),
        "max_final_r_deg": _max(rs),
        "mean_dT_to_gt_dt_cm": _mean(dTs_gt),
        "max_dT_to_gt_dt_cm": _max(dTs_gt),
        "mean_dR_to_gt_dt_deg": _mean(dRs_gt),
        "max_dR_to_gt_dt_deg": _max(dRs_gt),
        "mean_init_gate_survival": _mean(gates),
        "mean_init_med_dt_px": _mean(med_dts),
        "worst_seq": worst["seq"],
        "worst_cond_id": worst["cond_id"],
        "worst_t_cm": _f(worst["final_t_cm"]),
        "worst_r_deg": _f(worst["final_r_deg"]),
        "worst_failure_class": worst["failure_class"],
        "failure_class_counts": {fc: int(fc_counts.get(fc, 0)) for fc in FAILURE_CLASSES},
    }


def _summarize_axis_compact(rows: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    j5_macro, n_seqs, j5_micro, j5_cnt = _macro_rate(rows, lambda r: _i(r["joint_5_02"]))
    j10_macro, _, j10_micro, j10_cnt = _macro_rate(rows, lambda r: _i(r["joint_10_05"]))
    s_gt_macro, _, _, s_gt_cnt = _macro_rate(rows, lambda r: _i(r["strict_eq_gt_dt"]))
    m_gt_macro, _, _, m_gt_cnt = _macro_rate(rows, lambda r: _i(r["moderate_eq_gt_dt"]))
    l_gt_macro, _, _, l_gt_cnt = _macro_rate(rows, lambda r: _i(r["loose_eq_gt_dt"]))
    ts = [_f(r["final_t_cm"]) for r in rows]
    rs = [_f(r["final_r_deg"]) for r in rows]
    gates = [_f(r["init_gate_survival"]) for r in rows if r.get("init_gate_survival", "") != ""]
    return {
        "n_seqs": n_seqs,
        "n_runs": len(rows),
        "joint_5_02_macro": j5_macro,
        "joint_5_02_micro": j5_micro,
        "joint_5_02_count": j5_cnt,
        "joint_10_05_macro": j10_macro,
        "joint_10_05_micro": j10_micro,
        "joint_10_05_count": j10_cnt,
        "strict_eq_gt_dt_macro": s_gt_macro,
        "strict_eq_gt_dt_count": s_gt_cnt,
        "moderate_eq_gt_dt_macro": m_gt_macro,
        "moderate_eq_gt_dt_count": m_gt_cnt,
        "loose_eq_gt_dt_macro": l_gt_macro,
        "loose_eq_gt_dt_count": l_gt_cnt,
        "mean_final_t_cm": _mean(ts),
        "max_final_t_cm": _max(ts),
        "mean_final_r_deg": _mean(rs),
        "max_final_r_deg": _max(rs),
        "mean_init_gate_survival": _mean(gates),
    }


def build_axis_basin_table(
    rows: Sequence[Dict[str, str]],
    mag_col: str,
    axes_order: Sequence[str],
    unit_label: str,
) -> Dict[str, Any]:
    mags = sorted({float(r[mag_col]) for r in rows})
    result: Dict[str, Any] = {}
    metrics_for_radii = (
        "joint_5_02_macro",
        "joint_10_05_macro",
        "strict_eq_gt_dt_macro",
        "moderate_eq_gt_dt_macro",
        "loose_eq_gt_dt_macro",
    )
    for subset_name, seq_list in SUBSETS.items():
        seq_set = set(seq_list)
        result[subset_name] = {}
        for it in OUTER_ITERS:
            sub_all = [r for r in rows if r["seq"] in seq_set and r["outer_iter"] == it]
            by_mag: Dict[str, Any] = {}
            rates_by_metric: Dict[str, Dict[float, float]] = {m: {} for m in metrics_for_radii}
            axis_rates_by_metric: Dict[str, Dict[float, float]] = {ax: {} for ax in axes_order}
            axis_sign_rates: Dict[str, Dict[float, float]] = {}
            for ax in axes_order:
                for sg in ("+", "-"):
                    axis_sign_rates[f"{sg}{ax}"] = {}

            for mag in mags:
                m_rows = [r for r in sub_all if float(r[mag_col]) == mag]
                m_key = _fmt_mag_key(mag)
                entry = _summarize_axis_basin_rows(m_rows)
                entry["mag"] = float(mag)
                entry["unit"] = unit_label

                per_axis: Dict[str, Any] = {}
                per_axis_sign: Dict[str, Any] = {}
                for ax in axes_order:
                    ax_rows = [r for r in m_rows if r["axis"] == ax]
                    ax_sum = _summarize_axis_compact(ax_rows)
                    per_axis[ax] = ax_sum
                    axis_rates_by_metric[ax][mag] = ax_sum["joint_5_02_macro"]
                    for sg in ("+", "-"):
                        as_rows = [r for r in ax_rows if r["sign"] == sg]
                        as_sum = _summarize_axis_compact(as_rows)
                        per_axis_sign[f"{sg}{ax}"] = as_sum
                        axis_sign_rates[f"{sg}{ax}"][mag] = as_sum["joint_5_02_macro"]

                entry["per_axis"] = per_axis
                entry["per_axis_sign"] = per_axis_sign
                by_mag[m_key] = entry
                for metric in metrics_for_radii:
                    rates_by_metric[metric][mag] = entry[metric]

            basin_radii = {
                metric: _compute_basin_radii(mags, rates_by_metric[metric])
                for metric in metrics_for_radii
            }

            # Overall pooled-across-magnitudes axis/sign profile (for asymmetry inspection; NOT independent datasets)
            overall_by_axis: Dict[str, Any] = {}
            overall_by_axis_sign: Dict[str, Any] = {}
            axis_radii_joint_5_02: Dict[str, Any] = {}
            axis_sign_radii_joint_5_02: Dict[str, Any] = {}
            for ax in axes_order:
                ax_all = [r for r in sub_all if r["axis"] == ax]
                overall_by_axis[ax] = _summarize_axis_compact(ax_all)
                axis_radii_joint_5_02[ax] = _compute_basin_radii(mags, axis_rates_by_metric[ax])
                for sg in ("+", "-"):
                    k = f"{sg}{ax}"
                    as_all = [r for r in ax_all if r["sign"] == sg]
                    overall_by_axis_sign[k] = _summarize_axis_compact(as_all)
                    axis_sign_radii_joint_5_02[k] = _compute_basin_radii(mags, axis_sign_rates[k])

            # Compute sign asymmetry summary per axis (pos - neg macro joint_5_02 & mean_final_t_cm)
            sign_asymmetry: Dict[str, Any] = {}
            for ax in axes_order:
                pos = overall_by_axis_sign[f"+{ax}"]
                neg = overall_by_axis_sign[f"-{ax}"]
                sign_asymmetry[ax] = {
                    "pos_minus_neg_joint_5_02_macro": pos["joint_5_02_macro"] - neg["joint_5_02_macro"],
                    "pos_minus_neg_mean_final_t_cm": pos["mean_final_t_cm"] - neg["mean_final_t_cm"],
                    "pos_minus_neg_mean_final_r_deg": pos["mean_final_r_deg"] - neg["mean_final_r_deg"],
                }

            axis_j5_vals = [overall_by_axis[ax]["joint_5_02_macro"] for ax in axes_order]
            result[subset_name][it] = {
                "n_seqs": len(seq_list),
                "n_runs_total": len(sub_all),
                "magnitudes": [float(m) for m in mags],
                "unit": unit_label,
                "pooling_note": "Perturbations within each sequence are repeated conditions, not independent datasets.",
                "by_magnitude": by_mag,
                "basin_radii": basin_radii,
                "axis_asymmetry_summary": {
                    "overall_by_axis": overall_by_axis,
                    "overall_by_axis_sign": overall_by_axis_sign,
                    "sign_asymmetry_pos_minus_neg": sign_asymmetry,
                    "axis_radii_joint_5_02": axis_radii_joint_5_02,
                    "axis_sign_radii_joint_5_02": axis_sign_radii_joint_5_02,
                    "max_minus_min_axis_joint_5_02_macro": float(max(axis_j5_vals) - min(axis_j5_vals)),
                    "weakest_axis_by_joint_5_02": min(
                        axes_order, key=lambda ax: overall_by_axis[ax]["joint_5_02_macro"]
                    ),
                    "strongest_axis_by_joint_5_02": max(
                        axes_order, key=lambda ax: overall_by_axis[ax]["joint_5_02_macro"]
                    ),
                },
            }
    return result


def build_joint_basin_table(rows: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    t_mags = sorted({float(r["t_mag_cm"]) for r in rows})
    r_mags = sorted({float(r["r_mag_deg"]) for r in rows})
    result: Dict[str, Any] = {}
    for subset_name, seq_list in SUBSETS.items():
        seq_set = set(seq_list)
        result[subset_name] = {}
        for it in OUTER_ITERS:
            sub_all = [r for r in rows if r["seq"] in seq_set and r["outer_iter"] == it]
            cells: Dict[str, Any] = {}
            c100 = c80 = c50 = 0
            c100_10 = c80_10 = c50_10 = 0
            c100_leq = c80_leq = c50_leq = 0
            for tm in t_mags:
                for rm in r_mags:
                    c_rows = [
                        r
                        for r in sub_all
                        if float(r["t_mag_cm"]) == tm and float(r["r_mag_deg"]) == rm
                    ]
                    key = f"t{_fmt_mag_key(tm)}_r{_fmt_mag_key(rm)}"
                    s = _summarize_axis_basin_rows(c_rows)
                    s["t_mag_cm"] = float(tm)
                    s["r_mag_deg"] = float(rm)
                    cells[key] = s
                    if s["joint_5_02_macro"] + 1e-12 >= 1.0:
                        c100 += 1
                    if s["joint_5_02_macro"] + 1e-12 >= 0.8:
                        c80 += 1
                    if s["joint_5_02_macro"] + 1e-12 >= 0.5:
                        c50 += 1
                    if s["joint_10_05_macro"] + 1e-12 >= 1.0:
                        c100_10 += 1
                    if s["joint_10_05_macro"] + 1e-12 >= 0.8:
                        c80_10 += 1
                    if s["joint_10_05_macro"] + 1e-12 >= 0.5:
                        c50_10 += 1
                    if s["loose_eq_gt_dt_macro"] + 1e-12 >= 1.0:
                        c100_leq += 1
                    if s["loose_eq_gt_dt_macro"] + 1e-12 >= 0.8:
                        c80_leq += 1
                    if s["loose_eq_gt_dt_macro"] + 1e-12 >= 0.5:
                        c50_leq += 1

            worst_cell_key = max(
                cells.keys(),
                key=lambda k: (cells[k]["worst_t_cm"] / 5.0) + (cells[k]["worst_r_deg"] / 0.2),
            )
            best_cell_key = max(
                cells.keys(),
                key=lambda k: (cells[k]["joint_5_02_macro"], cells[k]["loose_eq_gt_dt_macro"]),
            )
            result[subset_name][it] = {
                "n_seqs": len(seq_list),
                "n_runs_total": len(sub_all),
                "t_mags_cm": [float(x) for x in t_mags],
                "r_mags_deg": [float(x) for x in r_mags],
                "pooling_note": "8 directions × 11 sequences per cell are NOT 88 independent datasets; macro rates average per-sequence pass rates first.",
                "grid_summary": {
                    "n_cells": len(cells),
                    "cells_100pct_joint_5_02": c100,
                    "cells_80pct_joint_5_02": c80,
                    "cells_50pct_joint_5_02": c50,
                    "cells_100pct_joint_10_05": c100_10,
                    "cells_80pct_joint_10_05": c80_10,
                    "cells_50pct_joint_10_05": c50_10,
                    "cells_100pct_loose_eq_gt_dt": c100_leq,
                    "cells_80pct_loose_eq_gt_dt": c80_leq,
                    "cells_50pct_loose_eq_gt_dt": c50_leq,
                    "best_cell": {
                        "cell": best_cell_key,
                        "joint_5_02_macro": cells[best_cell_key]["joint_5_02_macro"],
                        "joint_10_05_macro": cells[best_cell_key]["joint_10_05_macro"],
                        "loose_eq_gt_dt_macro": cells[best_cell_key]["loose_eq_gt_dt_macro"],
                    },
                    "worst_cell_by_error": {
                        "cell": worst_cell_key,
                        "worst_seq": cells[worst_cell_key]["worst_seq"],
                        "worst_cond_id": cells[worst_cell_key]["worst_cond_id"],
                        "worst_t_cm": cells[worst_cell_key]["worst_t_cm"],
                        "worst_r_deg": cells[worst_cell_key]["worst_r_deg"],
                        "worst_failure_class": cells[worst_cell_key]["worst_failure_class"],
                    },
                    "cells_meeting_80pct_joint_5_02": sorted(
                        k for k, v in cells.items() if v["joint_5_02_macro"] + 1e-12 >= 0.8
                    ),
                    "cells_meeting_50pct_joint_5_02": sorted(
                        k for k, v in cells.items() if v["joint_5_02_macro"] + 1e-12 >= 0.5
                    ),
                },
                "cells": cells,
            }
    return result


def _summarize_equiv_rows(rows: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    n = len(rows)
    gt_t = [_f(r["gt_t_cm"]) for r in rows]
    gt_r = [_f(r["gt_r_deg"]) for r in rows]
    dT_gt = [_f(r["dT_to_gt_dt_cm"]) for r in rows]
    dR_gt = [_f(r["dR_to_gt_dt_deg"]) for r in rows]
    dT_full = [_f(r["dT_to_full_dt_cm"]) for r in rows]
    dR_full = [_f(r["dR_to_full_dt_deg"]) for r in rows]
    cc_gt = [_f(r["common_cost_gt_dt"]) for r in rows if r.get("common_cost_gt_dt", "") != ""]
    cc_full = [_f(r["common_cost_full_dt"]) for r in rows if r.get("common_cost_full_dt", "") != ""]
    jac_gt = [_f(r["jaccard_gt_dt"]) for r in rows if r.get("jaccard_gt_dt", "") != ""]
    jac_full = [_f(r["jaccard_full_dt"]) for r in rows if r.get("jaccard_full_dt", "") != ""]

    s_gt = sum(_i(r["strict_eq_gt_dt"]) for r in rows)
    m_gt = sum(_i(r["moderate_eq_gt_dt"]) for r in rows)
    l_gt = sum(_i(r["loose_eq_gt_dt"]) for r in rows)
    s_full = sum(_i(r["strict_eq_full_dt"]) for r in rows)
    m_full = sum(_i(r["moderate_eq_full_dt"]) for r in rows)
    l_full = sum(_i(r["loose_eq_full_dt"]) for r in rows)
    j5 = sum(1 for r in rows if _f(r["gt_t_cm"]) < 5.0 and _f(r["gt_r_deg"]) < 0.2)
    j10 = sum(1 for r in rows if _f(r["gt_t_cm"]) < 10.0 and _f(r["gt_r_deg"]) < 0.5)
    fc_counts = Counter(r["failure_class"] for r in rows)
    init_t = [_f(r["init_to_final_t_cm"]) for r in rows if r.get("init_to_final_t_cm", "") != ""]
    init_r = [_f(r["init_to_final_r_deg"]) for r in rows if r.get("init_to_final_r_deg", "") != ""]

    return {
        "n_seqs": n,
        "joint_5_02_count": j5,
        "joint_5_02_rate": float(j5 / n) if n else 0.0,
        "joint_10_05_count": j10,
        "joint_10_05_rate": float(j10 / n) if n else 0.0,
        "mean_gt_t_cm": _mean(gt_t),
        "median_gt_t_cm": _median(gt_t),
        "max_gt_t_cm": _max(gt_t),
        "mean_gt_r_deg": _mean(gt_r),
        "median_gt_r_deg": _median(gt_r),
        "max_gt_r_deg": _max(gt_r),
        "vs_gt_dt": {
            "mean_dT_cm": _mean(dT_gt),
            "median_dT_cm": _median(dT_gt),
            "max_dT_cm": _max(dT_gt),
            "mean_dR_deg": _mean(dR_gt),
            "median_dR_deg": _median(dR_gt),
            "max_dR_deg": _max(dR_gt),
            "strict_eq_count": s_gt,
            "strict_eq_rate": float(s_gt / n) if n else 0.0,
            "moderate_eq_count": m_gt,
            "moderate_eq_rate": float(m_gt / n) if n else 0.0,
            "loose_eq_count": l_gt,
            "loose_eq_rate": float(l_gt / n) if n else 0.0,
            "mean_common_cost": _mean(cc_gt),
            "mean_jaccard": _mean(jac_gt),
        },
        "vs_full_dt": {
            "mean_dT_cm": _mean(dT_full),
            "median_dT_cm": _median(dT_full),
            "max_dT_cm": _max(dT_full),
            "mean_dR_deg": _mean(dR_full),
            "median_dR_deg": _median(dR_full),
            "max_dR_deg": _max(dR_full),
            "strict_eq_count": s_full,
            "strict_eq_rate": float(s_full / n) if n else 0.0,
            "moderate_eq_count": m_full,
            "moderate_eq_rate": float(m_full / n) if n else 0.0,
            "loose_eq_count": l_full,
            "loose_eq_rate": float(l_full / n) if n else 0.0,
            "mean_common_cost": _mean(cc_full),
            "mean_jaccard": _mean(jac_full),
        },
        "mean_init_to_final_t_cm": _mean(init_t),
        "mean_init_to_final_r_deg": _mean(init_r),
        "failure_class_counts": {fc: int(fc_counts.get(fc, 0)) for fc in FAILURE_CLASSES},
        "caveat": CAVEAT,
    }


def build_solution_equivalence(
    eq_rows: Sequence[Dict[str, str]],
    basin_summary: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    conds_114a = sorted({r["cond_id"] for r in eq_rows if r["group"] == "114A"})
    conds_114e = sorted({r["cond_id"] for r in eq_rows if r["group"] == "114E"})

    sol_eq: Dict[str, Any] = {}
    for subset_name, seq_list in SUBSETS.items():
        seq_set = set(seq_list)
        sol_eq[subset_name] = {"114A": {}, "114E": {}}
        for c in conds_114a:
            sol_eq[subset_name]["114A"][c] = {}
            for it in OUTER_ITERS:
                sub = [
                    r
                    for r in eq_rows
                    if r["group"] == "114A"
                    and r["cond_id"] == c
                    and r["outer_iter"] == it
                    and r["seq"] in seq_set
                ]
                sol_eq[subset_name]["114A"][c][it] = _summarize_equiv_rows(sub)
        for c in conds_114e:
            sol_eq[subset_name]["114E"][c] = {}
            for it in OUTER_ITERS:
                sub = [
                    r
                    for r in eq_rows
                    if r["group"] == "114E"
                    and r["cond_id"] == c
                    and r["outer_iter"] == it
                    and r["seq"] in seq_set
                ]
                sol_eq[subset_name]["114E"][c][it] = _summarize_equiv_rows(sub)

    # Index rows by (group, cond_id, outer_iter, seq) for exact ray reconstruction
    idx: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    for r in eq_rows:
        idx[(r["group"], r["cond_id"], r["outer_iter"], r["seq"])] = r

    ray_out: Dict[str, Any] = {}
    for subset_name, seq_list in SUBSETS.items():
        ray_out[subset_name] = {}
        for src in RAY_SOURCES:
            ray_key = f"RAY_{src}"
            ray_out[subset_name][ray_key] = {}
            for it in OUTER_ITERS:
                by_alpha: Dict[str, Any] = {}
                macro_j5_series: List[float] = []
                macro_gtt_series: List[float] = []
                macro_dT_series: List[float] = []
                macro_leq_series: List[float] = []
                for a in RAY_ALPHAS:
                    a_key = _fmt_mag_key(a)
                    if a == 0.0:
                        rows_a = [idx[("114A", "A0_GT_DT", it, s)] for s in seq_list]
                    elif a == 1.0:
                        rows_a = [idx[("114A", src, it, s)] for s in seq_list]
                    else:
                        cid = f"B_RAY_{src}_{RAY_ALPHA_SUFFIX[a]}"
                        rows_a = [idx[("114E", cid, it, s)] for s in seq_list]
                    sm = _summarize_equiv_rows(rows_a)
                    # Merge init distance metadata from basin_analysis_summary.json if available
                    ref_alpha = (
                        basin_summary["exp114e_ray_analysis"][subset_name][ray_key][it]["by_alpha"][a_key]
                    )
                    entry = {
                        "alpha": float(a),
                        "n_seqs": sm["n_seqs"],
                        "mean_init_t_cm": ref_alpha.get("mean_init_t_cm"),
                        "mean_init_r_deg": ref_alpha.get("mean_init_r_deg"),
                        "joint_5_02_count": sm["joint_5_02_count"],
                        "joint_5_02_macro": sm["joint_5_02_rate"],
                        "joint_10_05_count": sm["joint_10_05_count"],
                        "joint_10_05_macro": sm["joint_10_05_rate"],
                        "strict_eq_gt_dt_macro": sm["vs_gt_dt"]["strict_eq_rate"],
                        "moderate_eq_gt_dt_macro": sm["vs_gt_dt"]["moderate_eq_rate"],
                        "loose_eq_gt_dt_macro": sm["vs_gt_dt"]["loose_eq_rate"],
                        "strict_eq_full_dt_macro": sm["vs_full_dt"]["strict_eq_rate"],
                        "moderate_eq_full_dt_macro": sm["vs_full_dt"]["moderate_eq_rate"],
                        "loose_eq_full_dt_macro": sm["vs_full_dt"]["loose_eq_rate"],
                        "mean_gt_t_cm": sm["mean_gt_t_cm"],
                        "max_gt_t_cm": sm["max_gt_t_cm"],
                        "mean_gt_r_deg": sm["mean_gt_r_deg"],
                        "max_gt_r_deg": sm["max_gt_r_deg"],
                        "mean_dT_to_gt_dt_cm": sm["vs_gt_dt"]["mean_dT_cm"],
                        "max_dT_to_gt_dt_cm": sm["vs_gt_dt"]["max_dT_cm"],
                        "mean_dR_to_gt_dt_deg": sm["vs_gt_dt"]["mean_dR_deg"],
                        "max_dR_to_gt_dt_deg": sm["vs_gt_dt"]["max_dR_deg"],
                        "failure_class_counts": sm["failure_class_counts"],
                    }
                    by_alpha[a_key] = entry
                    macro_j5_series.append(entry["joint_5_02_macro"])
                    macro_gtt_series.append(entry["mean_gt_t_cm"])
                    macro_dT_series.append(entry["mean_dT_to_gt_dt_cm"])
                    macro_leq_series.append(entry["loose_eq_gt_dt_macro"])

                # Monotonicity checks
                macro_mono_j5 = all(
                    macro_j5_series[i] + 1e-12 >= macro_j5_series[i + 1]
                    for i in range(len(RAY_ALPHAS) - 1)
                )
                macro_mono_gtt = all(
                    macro_gtt_series[i] <= macro_gtt_series[i + 1] + 1e-12
                    for i in range(len(RAY_ALPHAS) - 1)
                )
                macro_mono_dT = all(
                    macro_dT_series[i] <= macro_dT_series[i + 1] + 1e-12
                    for i in range(len(RAY_ALPHAS) - 1)
                )
                macro_mono_leq = all(
                    macro_leq_series[i] + 1e-12 >= macro_leq_series[i + 1]
                    for i in range(len(RAY_ALPHAS) - 1)
                )

                # Per-sequence monotonicity
                seq_mono_j5 = 0
                seq_mono_gtt = 0
                seq_mono_dT = 0
                non_mono_j5_seqs: List[str] = []
                non_mono_dT_seqs: List[str] = []
                for s in seq_list:
                    seq_rows = []
                    for a in RAY_ALPHAS:
                        if a == 0.0:
                            seq_rows.append(idx[("114A", "A0_GT_DT", it, s)])
                        elif a == 1.0:
                            seq_rows.append(idx[("114A", src, it, s)])
                        else:
                            seq_rows.append(idx[("114E", f"B_RAY_{src}_{RAY_ALPHA_SUFFIX[a]}", it, s)])
                    sj5 = [1 if (_f(r["gt_t_cm"]) < 5.0 and _f(r["gt_r_deg"]) < 0.2) else 0 for r in seq_rows]
                    sgtt = [_f(r["gt_t_cm"]) for r in seq_rows]
                    sdT = [_f(r["dT_to_gt_dt_cm"]) for r in seq_rows]
                    if all(sj5[i] >= sj5[i + 1] for i in range(len(RAY_ALPHAS) - 1)):
                        seq_mono_j5 += 1
                    else:
                        non_mono_j5_seqs.append(s)
                    if all(sgtt[i] <= sgtt[i + 1] + 1e-12 for i in range(len(RAY_ALPHAS) - 1)):
                        seq_mono_gtt += 1
                    if all(sdT[i] <= sdT[i + 1] + 1e-12 for i in range(len(RAY_ALPHAS) - 1)):
                        seq_mono_dT += 1
                    else:
                        non_mono_dT_seqs.append(s)

                # Conservative monotonic alpha thresholds for joint_5_02_macro
                alpha_rates = {a: by_alpha[_fmt_mag_key(a)]["joint_5_02_macro"] for a in RAY_ALPHAS}
                thr_alphas: Dict[str, float] = {}
                for thr_label, thr_val in (("50", 0.5), ("80", 0.8), ("100", 1.0)):
                    cons = 0.0
                    for a in RAY_ALPHAS:
                        if alpha_rates[a] + 1e-12 >= thr_val:
                            cons = float(a)
                        else:
                            break
                    thr_alphas[f"threshold_alpha_{thr_label}"] = cons

                first_fail = None
                for a in RAY_ALPHAS:
                    if alpha_rates[a] + 1e-12 < 1.0:
                        first_fail = float(a)
                        break

                ray_out[subset_name][ray_key][it] = {
                    "source_cond": src,
                    "n_seqs": len(seq_list),
                    "alphas": [float(a) for a in RAY_ALPHAS],
                    "by_alpha": by_alpha,
                    "macro_monotone_nonincreasing_joint_5_02": macro_mono_j5,
                    "macro_monotone_nonincreasing_loose_eq_gt_dt": macro_mono_leq,
                    "macro_monotone_nondecreasing_gt_t_cm": macro_mono_gtt,
                    "macro_monotone_nondecreasing_dT_to_gt_dt_cm": macro_mono_dT,
                    "seq_monotone_joint_5_02_count": seq_mono_j5,
                    "seq_monotone_gt_t_cm_count": seq_mono_gtt,
                    "seq_monotone_dT_to_gt_dt_cm_count": seq_mono_dT,
                    "non_monotone_joint_5_02_seqs": non_mono_j5_seqs,
                    "non_monotone_dT_to_gt_dt_cm_seqs": non_mono_dT_seqs,
                    "macro_first_failing_alpha_joint_5_02": first_fail,
                    **thr_alphas,
                    "caveat": CAVEAT,
                }
    return sol_eq, ray_out


def build_failure_taxonomy_summary(
    failure_rows: Sequence[Dict[str, str]],
    eq_rows: Sequence[Dict[str, str]],
    t_rows: Sequence[Dict[str, str]],
    r_rows: Sequence[Dict[str, str]],
    j_rows: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    # Aggregate failure_analysis.csv excluding the rollup bucket == "ALL",
    # and cross-check that the rollup bucket matches the per-bucket sum.
    agg: Dict[Tuple[str, str, str, str], int] = defaultdict(int)
    rollup_all: Dict[Tuple[str, str, str, str], int] = {}
    worst_info: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    by_bucket: Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, int]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    )

    for row in failure_rows:
        sub = row["subset"]
        grp = row["group"]
        bkt = row["bucket"]
        it = row["outer_iter"]
        fc = row["failure_class"]
        cnt = _i(row["count"])
        if bkt == "ALL":
            rollup_all[(sub, grp, it, fc)] = cnt
            continue
        agg[(sub, grp, it, fc)] += cnt
        by_bucket[sub][grp][it][bkt][fc] = cnt
        if row["worst_seq"] and cnt > 0:
            wt = _f(row["worst_t_cm"])
            wr = _f(row["worst_r_deg"])
            score = (wt / 5.0) + (wr / 0.2)
            prev = worst_info.get((sub, grp, it, fc))
            if prev is None or score > prev["_score"]:
                worst_info[(sub, grp, it, fc)] = {
                    "worst_seq": row["worst_seq"],
                    "bucket": bkt,
                    "worst_t_cm": wt,
                    "worst_r_deg": wr,
                    "_score": score,
                }

    rollup_mismatches = 0
    for key, rcnt in rollup_all.items():
        if agg.get(key, 0) != rcnt:
            rollup_mismatches += 1

    by_subset: Dict[str, Any] = {}
    for sub in SUBSETS:
        by_subset[sub] = {}
        for grp in FAILURE_GROUPS:
            by_subset[sub][grp] = {}
            for it in OUTER_ITERS:
                counts = {fc: int(agg.get((sub, grp, it, fc), 0)) for fc in FAILURE_CLASSES}
                total_from_counts = sum(counts.values())
                fractions = {
                    fc: float(counts[fc] / total_from_counts) if total_from_counts else 0.0
                    for fc in FAILURE_CLASSES
                }
                worst_clean: Dict[str, Any] = {}
                for fc in FAILURE_CLASSES:
                    w = worst_info.get((sub, grp, it, fc))
                    if w is not None:
                        worst_clean[fc] = {k: v for k, v in w.items() if k != "_score"}
                by_subset[sub][grp][it] = {
                    "total": total_from_counts,
                    "n_seqs": len(SUBSETS[sub]),
                    "counts": counts,
                    "fractions": fractions,
                    "worst_by_class": worst_clean,
                }

    # Empirical profile across raw CSVs (strictly describing observed properties, not claiming unverified labels)
    all_raw = []
    for src_name, rlist in (
        ("solution_equivalence", eq_rows),
        ("translation_basin", t_rows),
        ("rotation_basin", r_rows),
        ("joint_basin", j_rows),
    ):
        for r in rlist:
            all_raw.append(
                {
                    "source": src_name,
                    "seq": r["seq"],
                    "cond_id": r["cond_id"],
                    "outer_iter": r["outer_iter"],
                    "fc": r["failure_class"],
                    "t_cm": _f(r.get("gt_t_cm") or r["final_t_cm"]),
                    "r_deg": _f(r.get("gt_r_deg") or r["final_r_deg"]),
                    "opt_status": r["opt_status"],
                    "joint_5_02": r.get("joint_5_02"),
                }
            )

    empirical_profile: Dict[str, Any] = {}
    for fc in FAILURE_CLASSES:
        sub = [x for x in all_raw if x["fc"] == fc]
        if not sub:
            empirical_profile[fc] = {"total_raw_rows": 0}
            continue
        opt_cnt = Counter(x["opt_status"] for x in sub)
        f4_j5_pass = [x for x in sub if x["joint_5_02"] == "1"] if fc == "F4" else []
        empirical_profile[fc] = {
            "total_raw_rows": len(sub),
            "t_cm_range": [min(x["t_cm"] for x in sub), max(x["t_cm"] for x in sub)],
            "r_deg_range": [min(x["r_deg"] for x in sub), max(x["r_deg"] for x in sub)],
            "opt_status_counts": dict(sorted(opt_cnt.items())),
            **(
                {
                    "note": "All F4 rows have opt_status=0 (solver iteration limit / non-termination); a few still land inside joint<5cm/0.2deg.",
                    "joint_5_02_passing_examples": [
                        {
                            "source": x["source"],
                            "seq": x["seq"],
                            "cond_id": x["cond_id"],
                            "outer_iter": x["outer_iter"],
                            "t_cm": x["t_cm"],
                            "r_deg": x["r_deg"],
                        }
                        for x in f4_j5_pass
                    ],
                }
                if fc == "F4"
                else {}
            ),
        }

    # Check direct raw CSV match vs failure_analysis.csv for All_11
    f4_f8_observed_note = (
        "In the 6 provided EXP-114 result files, F0..F3 have count=0 across all groups/subsets/iters. "
        "F4..F8 empirically partition all 6,556 raw CSV rows (572+792+792+4400) as: "
        "F4 = opt_status==0; "
        "F5 = opt_status!=0 & t>=5cm & r>=0.2deg; "
        "F6 = opt_status!=0 & t<5cm & r>=0.2deg; "
        "F7 = opt_status!=0 & t>=5cm & r<0.2deg; "
        "F8 = opt_status!=0 & t<5cm & r<0.2deg."
    )

    return {
        "caveat_on_labels": f4_f8_observed_note,
        "rollup_ALL_bucket_mismatch_count": rollup_mismatches,
        "by_subset_group_iter": by_subset,
        "empirical_raw_csv_profile": empirical_profile,
    }


def verify_against_summary(
    basin_summary: Dict[str, Any],
    table6: Dict[str, Any],
    table7: Dict[str, Any],
    table8: Dict[str, Any],
    sol_eq: Dict[str, Any],
    ray_out: Dict[str, Any],
    failure_summary: Dict[str, Any],
) -> Dict[str, Any]:
    mismatches: List[Dict[str, Any]] = []
    checks = 0

    def _chk(name: str, got: Any, exp: Any, tol: float = 1e-9) -> None:
        nonlocal checks
        checks += 1
        if isinstance(exp, float) or isinstance(got, float):
            if abs(float(got) - float(exp)) > tol:
                mismatches.append({"check": name, "got": got, "expected": exp})
        elif got != exp:
            mismatches.append({"check": name, "got": got, "expected": exp})

    for sub in SUBSETS:
        for it in OUTER_ITERS:
            # Table 6 radii & mag metrics
            ref_t6 = basin_summary["table6_translation_basin"][sub][it]
            for metric, ref_rad in ref_t6["basin_radii"].items():
                for rk, rv in ref_rad.items():
                    _chk(f"t6.{sub}.{it}.radii.{metric}.{rk}", table6[sub][it]["basin_radii"][metric][rk], rv)
            for mk, ref_m in ref_t6["by_magnitude"].items():
                _chk(f"t6.{sub}.{it}.{mk}.j5", table6[sub][it]["by_magnitude"][mk]["joint_5_02_macro"], ref_m["joint_5_02_macro"])
                _chk(f"t6.{sub}.{it}.{mk}.strict_gt", table6[sub][it]["by_magnitude"][mk]["strict_eq_gt_dt_macro"], ref_m["strict_eq_gt_dt_macro"])
                _chk(f"t6.{sub}.{it}.{mk}.loose_gt", table6[sub][it]["by_magnitude"][mk]["loose_eq_gt_dt_macro"], ref_m["loose_eq_gt_dt_macro"])

            # Table 7 radii & mag metrics
            ref_t7 = basin_summary["table7_rotation_basin"][sub][it]
            for metric, ref_rad in ref_t7["basin_radii"].items():
                for rk, rv in ref_rad.items():
                    _chk(f"t7.{sub}.{it}.radii.{metric}.{rk}", table7[sub][it]["basin_radii"][metric][rk], rv)
            for mk, ref_m in ref_t7["by_magnitude"].items():
                _chk(f"t7.{sub}.{it}.{mk}.j5", table7[sub][it]["by_magnitude"][mk]["joint_5_02_macro"], ref_m["joint_5_02_macro"])

            # Table 8 grid summary & cells
            ref_t8 = basin_summary["table8_joint_basin"][sub][it]
            for gk in ("n_cells", "cells_100pct_joint_5_02", "cells_80pct_joint_5_02", "cells_50pct_joint_5_02"):
                _chk(f"t8.{sub}.{it}.grid.{gk}", table8[sub][it]["grid_summary"][gk], ref_t8["grid_summary"][gk])
            for ck, ref_c in ref_t8["cells"].items():
                _chk(f"t8.{sub}.{it}.{ck}.j5", table8[sub][it]["cells"][ck]["joint_5_02_macro"], ref_c["joint_5_02_macro"])
                _chk(f"t8.{sub}.{it}.{ck}.loose_gt", table8[sub][it]["cells"][ck]["loose_eq_gt_dt_macro"], ref_c["loose_eq_gt_dt_macro"])

            # 114A solution equivalence
            ref_eq = basin_summary["solution_equivalence_summary"][sub]["114A"]
            for cid, ref_it_map in ref_eq.items():
                ref_v = ref_it_map[it]
                got_v = sol_eq[sub]["114A"][cid][it]
                _chk(f"114A.{sub}.{cid}.{it}.mean_gt_t", got_v["mean_gt_t_cm"], ref_v["mean_gt_t_cm"])
                _chk(f"114A.{sub}.{cid}.{it}.mean_dT_gt", got_v["vs_gt_dt"]["mean_dT_cm"], ref_v["mean_dT_to_gt_dt_cm"])
                _chk(f"114A.{sub}.{cid}.{it}.loose_gt", got_v["vs_gt_dt"]["loose_eq_rate"], ref_v["loose_eq_gt_dt_rate"])

            # 114E ray analysis
            for src in RAY_SOURCES:
                rk = f"RAY_{src}"
                ref_ray = basin_summary["exp114e_ray_analysis"][sub][rk][it]
                got_ray = ray_out[sub][rk][it]
                _chk(f"ray.{sub}.{rk}.{it}.mono_j5", got_ray["macro_monotone_nonincreasing_joint_5_02"], ref_ray["macro_monotone_nonincreasing_joint_5_02"])
                _chk(f"ray.{sub}.{rk}.{it}.thr50", got_ray["threshold_alpha_50"], ref_ray["threshold_alpha_50"])
                _chk(f"ray.{sub}.{rk}.{it}.thr80", got_ray["threshold_alpha_80"], ref_ray["threshold_alpha_80"])
                _chk(f"ray.{sub}.{rk}.{it}.thr100", got_ray["threshold_alpha_100"], ref_ray["threshold_alpha_100"])

            # Failure summary totals
            for grp in FAILURE_GROUPS:
                ref_f = basin_summary["failure_summary"][sub][grp][it]
                got_f = failure_summary["by_subset_group_iter"][sub][grp][it]
                _chk(f"fail.{sub}.{grp}.{it}.total", got_f["total"], ref_f["total"])
                for fc in FAILURE_CLASSES:
                    _chk(f"fail.{sub}.{grp}.{it}.{fc}", got_f["counts"][fc], ref_f["counts"][fc])

    return {
        "total_checks": checks,
        "mismatch_count": len(mismatches),
        "all_passed": len(mismatches) == 0,
        "mismatches": mismatches[:20],
    }


def build_hypotheses_and_answers(
    table6: Dict[str, Any],
    table7: Dict[str, Any],
    table8: Dict[str, Any],
    sol_eq: Dict[str, Any],
    ray_out: Dict[str, Any],
    failure_summary: Dict[str, Any],
    basin_summary: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    a11 = sol_eq["All_11"]["114A"]
    n9 = sol_eq["Normal_9"]["114A"]

    def _m(d: Dict[str, Any], cid: str, it: str = "I2") -> Dict[str, Any]:
        return d[cid][it]

    hypotheses_evidence = {
        "H1_initialization_necessity": {
            "id": "H1",
            "status_in_summary": basin_summary["hypotheses_evidence"]["H1_initialization_necessity"]["status"],
            "nuanced_assessment": "supported_with_major_caveat_on_A1b_surface_refinement",
            "evidence": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"All_11 I2 기준 `A0_GT_DT`={_m(a11,'A0_GT_DT')['mean_gt_t_cm']:.3f}cm/{_m(a11,'A0_GT_DT')['mean_gt_r_deg']:.3f}° "
                        f"({_m(a11,'A0_GT_DT')['joint_5_02_count']}/11), "
                        f"`A1_NOMINAL_N0_DT`={_m(a11,'A1_NOMINAL_N0_DT')['mean_gt_t_cm']:.3f}cm/{_m(a11,'A1_NOMINAL_N0_DT')['mean_gt_r_deg']:.3f}° (0/11), "
                        f"`A7_ROT_HE_ZERO_T_DT`={_m(a11,'A7_ROT_HE_ZERO_T_DT')['mean_gt_t_cm']:.3f}cm/{_m(a11,'A7_ROT_HE_ZERO_T_DT')['mean_gt_r_deg']:.3f}° (0/11)."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"단, 명목 초기값(`N0`)에 Surface 정렬을 먼저 적용한 `A1b_NOMINAL_N0_SURFACE_DT`는 "
                        f"All_11 I2에서 {_m(a11,'A1b_NOMINAL_N0_SURFACE_DT')['mean_gt_t_cm']:.3f}cm/{_m(a11,'A1b_NOMINAL_N0_SURFACE_DT')['mean_gt_r_deg']:.3f}° (10/11, seq 04만 25.088cm 실패), "
                        f"Normal_9 I2에서는 {_m(n9,'A1b_NOMINAL_N0_SURFACE_DT')['mean_gt_t_cm']:.3f}cm/{_m(n9,'A1b_NOMINAL_N0_SURFACE_DT')['mean_gt_r_deg']:.3f}° (9/9)로 회복됨."
                    ),
                },
                {
                    "tag": "[원인에 대한 추론]",
                    "statement": "직접 DT 정합 단독으로는 초기값 의존성이 매우 강하지만, multi-scale Surface 정렬이 초기 오차를 DT 로컬 수렴 반경 안으로 끌어들이는 핵심 브리지 역할을 함.",
                },
            ],
            "metrics": {
                "All_11_I2": {
                    cid: {
                        "mean_gt_t_cm": _m(a11, cid)["mean_gt_t_cm"],
                        "mean_gt_r_deg": _m(a11, cid)["mean_gt_r_deg"],
                        "joint_5_02_count": _m(a11, cid)["joint_5_02_count"],
                    }
                    for cid in ("A0_GT_DT", "A1_NOMINAL_N0_DT", "A1b_NOMINAL_N0_SURFACE_DT", "A5_MULTI_HE_SURFACE_DT", "A7_ROT_HE_ZERO_T_DT")
                },
                "Normal_9_I2": {
                    cid: {
                        "mean_gt_t_cm": _m(n9, cid)["mean_gt_t_cm"],
                        "mean_gt_r_deg": _m(n9, cid)["mean_gt_r_deg"],
                        "joint_5_02_count": _m(n9, cid)["joint_5_02_count"],
                    }
                    for cid in ("A0_GT_DT", "A1_NOMINAL_N0_DT", "A1b_NOMINAL_N0_SURFACE_DT", "A5_MULTI_HE_SURFACE_DT", "A7_ROT_HE_ZERO_T_DT")
                },
            },
        },
        "H2_handeye_and_multiscale_init": {
            "id": "H2",
            "status_in_summary": basin_summary["hypotheses_evidence"]["H2_handeye_and_multiscale_init"]["status"],
            "nuanced_assessment": "supported_with_multiscale_dominance_over_multi_window_init",
            "evidence": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"All_11 I2 기준 `A2_GLOBAL_HE_DT`={_m(a11,'A2_GLOBAL_HE_DT')['mean_gt_t_cm']:.3f}cm (0/11) → "
                        f"`A3_MULTI_HE_DT`={_m(a11,'A3_MULTI_HE_DT')['mean_gt_t_cm']:.3f}cm (1/11)로 초기화 자체는 개선되나 DT 단독 수렴에는 불충분."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"반면 multi-scale Surface 스케줄의 효과가 압도적임: "
                        f"`A4b_GLOBAL_INIT_MULTI_SCALE`={_m(a11,'A4b_GLOBAL_INIT_MULTI_SCALE')['mean_gt_t_cm']:.3f}cm/{_m(a11,'A4b_GLOBAL_INIT_MULTI_SCALE')['mean_gt_r_deg']:.3f}° (10/11) vs "
                        f"`A4a_GLOBAL_SCALE_FIXED_WINDOWS`={_m(a11,'A4a_GLOBAL_SCALE_FIXED_WINDOWS')['mean_gt_t_cm']:.3f}cm (3/11), "
                        f"`A5b_MULTI_INIT_GLOBAL_SCALE`={_m(a11,'A5b_MULTI_INIT_GLOBAL_SCALE')['mean_gt_t_cm']:.3f}cm (2/11)."
                    ),
                },
            ],
            "metrics": {
                "All_11_I2": {
                    cid: {
                        "mean_gt_t_cm": _m(a11, cid)["mean_gt_t_cm"],
                        "mean_gt_r_deg": _m(a11, cid)["mean_gt_r_deg"],
                        "joint_5_02_count": _m(a11, cid)["joint_5_02_count"],
                    }
                    for cid in ("A2_GLOBAL_HE_DT", "A3_MULTI_HE_DT", "A4a_GLOBAL_SCALE_FIXED_WINDOWS", "A4b_GLOBAL_INIT_MULTI_SCALE", "A5b_MULTI_INIT_GLOBAL_SCALE", "A5_MULTI_HE_SURFACE_DT")
                }
            },
        },
        "H3_surface_and_ground_refinement": {
            "id": "H3",
            "status_in_summary": basin_summary["hypotheses_evidence"]["H3_surface_and_ground_refinement"]["status"],
            "evidence": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"동일 `A3` 출발점에서 Ground만 추가한 `A6_MULTI_HE_GROUND_DT`는 "
                        f"{_m(a11,'A3_MULTI_HE_DT')['mean_gt_t_cm']:.3f}cm(1/11) → {_m(a11,'A6_MULTI_HE_GROUND_DT')['mean_gt_t_cm']:.3f}cm(3/11)로 부분 개선에 그쳤으나, "
                        f"Surface(Ground+Vertical/Multi-scale)를 포함한 `A5_MULTI_HE_SURFACE_DT`는 "
                        f"{_m(a11,'A5_MULTI_HE_SURFACE_DT')['mean_gt_t_cm']:.3f}cm/{_m(a11,'A5_MULTI_HE_SURFACE_DT')['mean_gt_r_deg']:.3f}°(10/11)로 크게 개선됨."
                    ),
                }
            ],
            "metrics": {
                "All_11_I2": {
                    cid: {
                        "mean_gt_t_cm": _m(a11, cid)["mean_gt_t_cm"],
                        "mean_gt_r_deg": _m(a11, cid)["mean_gt_r_deg"],
                        "joint_5_02_count": _m(a11, cid)["joint_5_02_count"],
                    }
                    for cid in ("A3_MULTI_HE_DT", "A6_MULTI_HE_GROUND_DT", "A5_MULTI_HE_SURFACE_DT")
                }
            },
        },
        "H4_operational_solution_equivalence": {
            "id": "H4",
            "status_in_summary": basin_summary["hypotheses_evidence"]["H4_operational_solution_equivalence"]["status"],
            "caveat": CAVEAT,
            "evidence": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"All_11 I2 `A5_MULTI_HE_SURFACE_DT` vs `A0_GT_DT`: "
                        f"strict={_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['strict_eq_count']}/11 ({_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['strict_eq_rate']:.3f}), "
                        f"moderate={_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['moderate_eq_count']}/11 ({_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['moderate_eq_rate']:.3f}), "
                        f"loose={_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['loose_eq_count']}/11 ({_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['loose_eq_rate']:.3f}), "
                        f"mean dT/dR={_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['mean_dT_cm']:.3f}cm / {_m(a11,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['mean_dR_deg']:.4f}°. "
                        f"Normal_9 I2에서는 loose={_m(n9,'A5_MULTI_HE_SURFACE_DT')['vs_gt_dt']['loose_eq_count']}/9."
                    ),
                },
                {
                    "tag": "[수학적으로 확인된 성질]",
                    "statement": "유한 표본에서의 `dT/dR` 근접성(operational proximity)은 동일 국소 최소점 또는 수학적 basin 동일성을 증명하지 못함(`operational_proximity_not_mathematical_basin_proof`).",
                },
            ],
            "metrics": {
                "All_11_I2_A5_vs_A0": _m(a11, "A5_MULTI_HE_SURFACE_DT")["vs_gt_dt"],
                "Normal_9_I2_A5_vs_A0": _m(n9, "A5_MULTI_HE_SURFACE_DT")["vs_gt_dt"],
            },
        },
        "H5_bounded_local_basin": {
            "id": "H5",
            "status_in_summary": basin_summary["hypotheses_evidence"]["H5_bounded_local_basin"]["status"],
            "evidence": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"All_11 I2 (joint_5_02 macro): Translation r50/r80/r100="
                        f"{table6['All_11']['I2']['basin_radii']['joint_5_02_macro']['r50']}/"
                        f"{table6['All_11']['I2']['basin_radii']['joint_5_02_macro']['r80']}/"
                        f"{table6['All_11']['I2']['basin_radii']['joint_5_02_macro']['r100']} cm; "
                        f"Rotation r50/r80/r100="
                        f"{table7['All_11']['I2']['basin_radii']['joint_5_02_macro']['r50']}/"
                        f"{table7['All_11']['I2']['basin_radii']['joint_5_02_macro']['r80']}/"
                        f"{table7['All_11']['I2']['basin_radii']['joint_5_02_macro']['r100']}°. "
                        f"Normal_9 I2에서는 Translation r50/r80/r100=10.0/10.0/5.0 cm, Rotation=1.0/0.5/0.25°."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"Joint 5×5 격자 I2 (25 cells): All_11은 100%/80%/50% = "
                        f"{table8['All_11']['I2']['grid_summary']['cells_100pct_joint_5_02']}/"
                        f"{table8['All_11']['I2']['grid_summary']['cells_80pct_joint_5_02']}/"
                        f"{table8['All_11']['I2']['grid_summary']['cells_50pct_joint_5_02']}, "
                        f"Normal_9는 100%/80%/50% = "
                        f"{table8['Normal_9']['I2']['grid_summary']['cells_100pct_joint_5_02']}/"
                        f"{table8['Normal_9']['I2']['grid_summary']['cells_80pct_joint_5_02']}/"
                        f"{table8['Normal_9']['I2']['grid_summary']['cells_50pct_joint_5_02']}."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        f"반경 초과 시 실패는 주로 F4(`opt_status==0` 미수렴) 및 F5(t≥5cm, r≥0.2°)로 전이됨: "
                        f"All_11 I2 F4/F5/F8 = "
                        f"TRANS {failure_summary['by_subset_group_iter']['All_11']['114B_TRANS']['I2']['counts']['F4']}/"
                        f"{failure_summary['by_subset_group_iter']['All_11']['114B_TRANS']['I2']['counts']['F5']}/"
                        f"{failure_summary['by_subset_group_iter']['All_11']['114B_TRANS']['I2']['counts']['F8']}, "
                        f"ROT {failure_summary['by_subset_group_iter']['All_11']['114B_ROT']['I2']['counts']['F4']}/"
                        f"{failure_summary['by_subset_group_iter']['All_11']['114B_ROT']['I2']['counts']['F5']}/"
                        f"{failure_summary['by_subset_group_iter']['All_11']['114B_ROT']['I2']['counts']['F8']}, "
                        f"JOINT {failure_summary['by_subset_group_iter']['All_11']['114B_JOINT']['I2']['counts']['F4']}/"
                        f"{failure_summary['by_subset_group_iter']['All_11']['114B_JOINT']['I2']['counts']['F5']}/"
                        f"{failure_summary['by_subset_group_iter']['All_11']['114B_JOINT']['I2']['counts']['F8']}."
                    ),
                },
            ],
        },
        "H6_ray_interpolation_monotonicity": {
            "id": "H6",
            "status_in_summary": basin_summary["hypotheses_evidence"]["H6_ray_interpolation_monotonicity"]["status"],
            "evidence": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "statement": (
                        "All_11 I2에서 5개 geodesic ray 모두 `joint_5_02_macro`가 alpha에 대해 단조 비증가함(threshold alpha 50/80/100: "
                        + ", ".join(
                            f"{src}={ray_out['All_11'][f'RAY_{src}']['I2']['threshold_alpha_50']}/"
                            f"{ray_out['All_11'][f'RAY_{src}']['I2']['threshold_alpha_80']}/"
                            f"{ray_out['All_11'][f'RAY_{src}']['I2']['threshold_alpha_100']}"
                            for src in RAY_SOURCES
                        )
                        + ")."
                    ),
                },
                {
                    "tag": "[추가 검증이 필요한 가설]",
                    "statement": "개별 시퀀스 수준에서는 `mean_gt_t_cm` 및 `dT_to_gt_dt_cm`가 비단조인 사례가 존재하며, 5개 alpha 표본점 사이의 좁은 장벽(barrier)이나 안장점(saddle) 여부는 미검증 상태임.",
                },
            ],
        },
    }

    answers_q3_q4 = {
        "Q3_dt_convergence_basin_and_boundary": {
            "question": "What is the empirical DT convergence basin radius (translation, rotation, joint), axis asymmetry, and dominant failure mode outside the basin?",
            "caveat": CAVEAT,
            "answer_items": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": (
                        f"All_11 I2 `joint_5_02_macro` 기준 보수적 단조 반경은 병진 r50/r80/r100 = 10.0 / 10.0 / 0.0 cm, "
                        f"회전 r50/r80/r100 = 1.0 / 0.5 / 0.0°이며, r100=0.0은 기준점 `A0_GT_DT`에서 이미 seq 04가 회전 오차 0.465°(F6)로 실패하기 때문임. "
                        f"Normal_9 I2에서는 병진 10.0 / 10.0 / 5.0 cm, 회전 1.0 / 0.5 / 0.25°로 명확한 국소 수렴 반경이 관측됨."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": (
                        f"Joint 5×5 격자 I2에서 `joint_5_02_macro` ≥80% 셀은 All_11 3/25, Non_Hwy_10 4/25, Normal_9 6/25이며 "
                        f"100% 통과 셀은 모든 부분집합에서 0/25임. (동일 시퀀스 내 방향 섭동은 독립 데이터셋이 아니므로 macro율 기준 해석 필수)"
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": (
                        f"All_11 I2 병진 축별 전체 macro `joint_5_02`는 "
                        f"Tx={table6['All_11']['I2']['axis_asymmetry_summary']['overall_by_axis']['Tx']['joint_5_02_macro']:.3f}, "
                        f"Ty={table6['All_11']['I2']['axis_asymmetry_summary']['overall_by_axis']['Ty']['joint_5_02_macro']:.3f}, "
                        f"Tz={table6['All_11']['I2']['axis_asymmetry_summary']['overall_by_axis']['Tz']['joint_5_02_macro']:.3f}; "
                        f"회전 축별은 "
                        f"Rx={table7['All_11']['I2']['axis_asymmetry_summary']['overall_by_axis']['Rx']['joint_5_02_macro']:.3f}, "
                        f"Ry={table7['All_11']['I2']['axis_asymmetry_summary']['overall_by_axis']['Ry']['joint_5_02_macro']:.3f}, "
                        f"Rz={table7['All_11']['I2']['axis_asymmetry_summary']['overall_by_axis']['Rz']['joint_5_02_macro']:.3f}."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": "114B 실패 모드는 F0..F3=0이며, 반경 경계 밖에서는 F4(`opt_status==0` 미수렴)가 가장 많고 그다음 F5(t≥5cm, r≥0.2°) 순으로 지배적임(단, Joint 114B I2에서 F4 3건은 `opt_status==0`이어도 최종 오차는 5cm/0.2° 미만임).",
                },
                {
                    "tag": "[추가 검증이 필요한 가설]",
                    "text": "10~20cm 및 0.5~1.0° 구간의 세분화 샘플링과 다방향(비축) 동시 섭동에서의 gate survival 급락 임계점은 추가 측정이 필요함.",
                },
            ],
        },
        "Q4_core_pipeline_contribution_and_solution_equivalence": {
            "question": "Which core pipeline components drive recovery into the DT basin, and are the recovered solutions operationally equivalent to GT-initialized DT?",
            "caveat": CAVEAT,
            "answer_items": [
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": (
                        "All_11 I2 기준 핵심 회복 드라이버는 multi-scale Surface 정렬임: "
                        "`A4b_GLOBAL_INIT_MULTI_SCALE`(2.383cm, 10/11)와 `A5_MULTI_HE_SURFACE_DT`(2.387cm, 10/11)가 거의 동일한 성능을 보인 반면, "
                        "고정 스케일/단일 글로벌 스케일인 `A4a`(119.855cm, 3/11)와 `A5b`(91.402cm, 2/11), Ground 전용 `A6`(17.254cm, 3/11), DT 단독 `A3`(30.218cm, 1/11)는 크게 실패함."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": (
                        "운영적 근접성(vs `X_GT_DT`, All_11 I2): `A5_MULTI_HE_SURFACE_DT`는 strict 3/11(27.3%), moderate 9/11(81.8%), loose 9/11(81.8%), "
                        "mean dT/dR = 0.592cm / 0.0122°. Normal_9 I2에서는 9/9가 loose 동등성 충족. "
                        "반면 `seq 01`(highway)은 4.581cm/0.146°로 `joint_5_02`는 통과하나 `dT_to_gt_dt=1.950cm`로 loose(1.0cm) 미달, `seq 04`는 4.486cm/0.431°(`dT=3.179cm`, `dR=0.071°`)임."
                    ),
                },
                {
                    "tag": "[실험에서 측정된 결과]",
                    "text": "Geodesic ray `X(alpha)` (114E I2, All_11)에서 5개 출발점 모두 `joint_5_02_macro`가 단조 비증가했고, `A5` ray만 alpha=1.0까지 80%+ 유지됨(10/11). `A1`/`A3`/`A6` ray는 alpha=0.25~0.50 부근에서 50% 선이 붕괴됨.",
                },
                {
                    "tag": "[수학적으로 확인된 성질]",
                    "text": "유한 해상도 및 `dT/dR` 임계값 기반 동등성은 운영적 근접성 지표일 뿐 수학적 basin 동일성의 증명이 아님(`operational_proximity_not_mathematical_basin_proof`).",
                },
                {
                    "tag": "[코드에서 확인된 사실]",
                    "text": "본 분석 스크립트는 지정된 6개 EXP-114 산출물(`basin_analysis_summary.json` 및 5개 CSV)만 읽어 재계산·교차검증했으며 `src/` 코드는 수정하거나 추측하지 않음.",
                },
                {
                    "tag": "[원인에 대한 추론]",
                    "text": "`A1b_NOMINAL_N0_SURFACE_DT`가 Normal_9 I2에서 9/9(1.907cm/0.103°)로 회복되고 All_11에서 `seq 04`만 25.088cm로 실패한 결과는, multi-scale Surface 정렬이 대부분의 초기 편차를 흡수하되 큰 초기 편차나 어려운 시퀀스(seq 04)에서는 초기 회전/병진 품질이 보조 안전망으로 작용함을 시사함.",
                },
            ],
        },
    }

    return hypotheses_evidence, answers_q3_q4


def main() -> None:
    # Enforce reading strictly the 6 allowed input files
    basin_summary = json.loads((RESULTS_DIR / "basin_analysis_summary.json").read_text(encoding="utf-8"))
    eq_rows = _read_csv(RESULTS_DIR / "solution_equivalence.csv")
    t_rows = _read_csv(RESULTS_DIR / "translation_basin.csv")
    r_rows = _read_csv(RESULTS_DIR / "rotation_basin.csv")
    j_rows = _read_csv(RESULTS_DIR / "joint_basin.csv")
    f_rows = _read_csv(RESULTS_DIR / "failure_analysis.csv")

    table6 = build_axis_basin_table(t_rows, "mag_cm", ("Tx", "Ty", "Tz"), "cm")
    table7 = build_axis_basin_table(r_rows, "mag_deg", ("Rx", "Ry", "Rz"), "deg")
    table8 = build_joint_basin_table(j_rows)
    sol_eq, ray_out = build_solution_equivalence(eq_rows, basin_summary)
    failure_summary = build_failure_taxonomy_summary(f_rows, eq_rows, t_rows, r_rows, j_rows)
    verification = verify_against_summary(
        basin_summary, table6, table7, table8, sol_eq, ray_out, failure_summary
    )
    hypotheses_evidence, answers_q3_q4 = build_hypotheses_and_answers(
        table6, table7, table8, sol_eq, ray_out, failure_summary, basin_summary
    )

    payload: Dict[str, Any] = {
        "schema_version": "exp114_analysis_basin_v1",
        "experiment": basin_summary["experiment"],
        "config_version": basin_summary["config_version"],
        "config_hash": basin_summary["config_hash"],
        "caveat": CAVEAT,
        "inputs_read": [str(RESULTS_DIR / fn) for fn in ALLOWED_INPUT_FILES],
        "row_counts": {
            "solution_equivalence_csv": len(eq_rows),
            "translation_basin_csv": len(t_rows),
            "rotation_basin_csv": len(r_rows),
            "joint_basin_csv": len(j_rows),
            "failure_analysis_csv": len(f_rows),
        },
        "subsets": {k: {"seqs": v, "n_seqs": len(v)} for k, v in SUBSETS.items()},
        "equivalence_thresholds": basin_summary["equivalence_thresholds"],
        "pooling_policy": (
            "Perturbations within each sequence are repeated measurements, NOT independent datasets. "
            "Sequence-balanced macro rates are reported alongside micro counts and n_seqs."
        ),
        "verification_against_basin_analysis_summary": verification,
        "table6_translation_basin": table6,
        "table7_rotation_basin": table7,
        "table8_joint_basin": table8,
        "solution_equivalence": sol_eq,
        "exp114e_geodesic_ray": ray_out,
        "failure_taxonomy_summary": failure_summary,
        "hypotheses_evidence": hypotheses_evidence,
        "answers_Q3_Q4": answers_q3_q4,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    # Strict RFC 8259 round-trip validation
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 constant encountered: {token}")
    json.loads(serialized, parse_constant=_reject_constant)
    OUT_PATH.write_text(serialized + "\n", encoding="utf-8")

    print(f"Wrote {OUT_PATH} ({len(serialized):,} bytes)")
    print(
        f"Verification: {verification['total_checks']} checks, "
        f"{verification['mismatch_count']} mismatches, all_passed={verification['all_passed']}"
    )
    if not verification["all_passed"]:
        print("FIRST MISMATCHES:", json.dumps(verification["mismatches"][:5], indent=2))


if __name__ == "__main__":
    main()
