#!/usr/bin/env python3
"""Analysis Agent B (Optimization, Calibration & Failure Mechanisms) for SPADE-EXP-112.

Stdlib-only, strictly read-only on raw EXP-112 CSV/JSON inputs.
Writes structured findings to:
  /home/myungw00/PROJECT/SPADE-Calib/results/exp112_dt_refinement_audit_20261229/analysis_opt_calib.json
"""

from __future__ import annotations

import collections
import csv
import datetime
import json
import math
import os
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BASE_DIR = "/home/myungw00/PROJECT/SPADE-Calib/results/exp112_dt_refinement_audit_20261229"
OUT_JSON = os.path.join(BASE_DIR, "analysis_opt_calib.json")

ALL_11 = [f"{i:02d}" for i in range(11)]
NON_HWY_10 = [s for s in ALL_11 if s != "01"]
NORMAL_9 = [s for s in ALL_11 if s not in ("01", "04")]

SUBSETS = {
    "All_11": ALL_11,
    "Non_Hwy_10": NON_HWY_10,
    "Normal_9": NORMAL_9,
}

# Reference baseline values cited for verification against calibration_per_seq.csv
REF_BASELINE_DT6 = {
    "c3_mean_t_cm": 9.7018,
    "dt6_mean_t_cm": 3.1182,
    "dt6_med_t_cm": 2.56,
    "dt6_rmse_t_cm": 3.5792,
    "dt6_max_t_cm": 7.11,
    "dt6_mean_r_deg": 0.1825,
    "dt6_lt5": 9,
    "dt6_lt10": 11,
    "dt6_joint": 6,
}


def read_csv(name: str) -> List[Dict[str, str]]:
    path = os.path.join(BASE_DIR, name)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_json(name: str) -> Any:
    path = os.path.join(BASE_DIR, name)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fval(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = s.strip()
    if s == "":
        return None
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float encountered in input: {s!r}")
    return v


def ival(s: Optional[str]) -> Optional[int]:
    if s is None:
        return None
    s = s.strip()
    if s == "":
        return None
    return int(s)


def parse_vec(s: Optional[str]) -> Optional[List[float]]:
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    s = s.strip("[]")
    vals = [float(x.strip()) for x in s.split(",") if x.strip()]
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float in vector: {s!r}")
    return vals


def parse_kv_notes(s: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not s:
        return out
    for part in s.split(";"):
        part = part.strip()
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        try:
            fv = float(v)
            if math.isfinite(fv):
                out[k] = fv
            else:
                out[k] = v
        except ValueError:
            out[k] = v
    return out


def percentile(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    xs = sorted(vals)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(vals: Iterable[Optional[float]]) -> Dict[str, Any]:
    xs = [v for v in vals if v is not None]
    if not xs:
        return {"n": 0, "min": None, "p05": None, "median": None, "mean": None, "p95": None, "max": None}
    return {
        "n": len(xs),
        "min": min(xs),
        "p05": percentile(xs, 0.05),
        "median": statistics.median(xs),
        "mean": statistics.mean(xs),
        "p95": percentile(xs, 0.95),
        "max": max(xs),
    }


def rmse(vals: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def cosine(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return None
    return dot(a, b) / (na * nb)


def assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite value at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan_inf(v, f"{path}[{i}]")


def stage_subset_metrics(rows: List[Dict[str, str]], seq_list: List[str]) -> Dict[str, Any]:
    sub = [r for r in rows if r["seq"] in seq_list]
    t_vals = [float(r["t_cm"]) for r in sub]
    r_vals = [float(r["r_deg"]) for r in sub]
    j_vals = [int(r["joint_ok"]) for r in sub]
    lt5 = sum(1 for v in t_vals if v < 5.0)
    lt10 = sum(1 for v in t_vals if v < 10.0)
    r_lt02 = sum(1 for v in r_vals if v < 0.2)
    joint_calc = sum(1 for t, rv in zip(t_vals, r_vals) if t < 5.0 and rv < 0.2)
    return {
        "n_seq": len(sub),
        "mean_t_cm": statistics.mean(t_vals),
        "med_t_cm": statistics.median(t_vals),
        "rmse_t_cm": rmse(t_vals),
        "max_t_cm": max(t_vals),
        "mean_r_deg": statistics.mean(r_vals),
        "med_r_deg": statistics.median(r_vals),
        "max_r_deg": max(r_vals),
        "lt5_count": lt5,
        "lt10_count": lt10,
        "r_lt02_count": r_lt02,
        "joint_ok_csv_count": sum(j_vals),
        "joint_ok_t5_r02_count": joint_calc,
    }


def analyze_table3(cal_rows: List[Dict[str, str]], trace_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    stages = ["HE", "GroundPre", "C3", "DT_it0", "DT_it1", "Final_DT6"]
    by_stage: Dict[str, List[Dict[str, str]]] = {
        st: [r for r in cal_rows if r["stage"] == st] for st in stages
    }
    subset_summaries: Dict[str, Dict[str, Any]] = {}
    for sub_name, seq_list in SUBSETS.items():
        subset_summaries[sub_name] = {
            st: stage_subset_metrics(by_stage[st], seq_list) for st in stages
        }

    # Check exact vs 2-decimal rounded reference baseline table
    c3_rows = sorted(by_stage["C3"], key=lambda r: r["seq"])
    dt6_rows = sorted(by_stage["Final_DT6"], key=lambda r: r["seq"])
    ref_c3_t = [float(r["ref_c3_t_cm"]) for r in c3_rows if r["ref_c3_t_cm"]]
    ref_dt_t = [float(r["ref_dt_t_cm"]) for r in dt6_rows if r["ref_dt_t_cm"]]
    ref_dt_r = [float(r["ref_dt_r_deg"]) for r in dt6_rows if r["ref_dt_r_deg"]]

    baseline_check = {
        "ref_cited": REF_BASELINE_DT6,
        "exact_csv_All_11_C3_mean_t_cm": subset_summaries["All_11"]["C3"]["mean_t_cm"],
        "exact_csv_All_11_DT6": subset_summaries["All_11"]["Final_DT6"],
        "from_2dp_ref_cols": {
            "c3_mean_t_cm": statistics.mean(ref_c3_t),
            "dt6_mean_t_cm": statistics.mean(ref_dt_t),
            "dt6_med_t_cm": statistics.median(ref_dt_t),
            "dt6_rmse_t_cm": rmse(ref_dt_t),
            "dt6_max_t_cm": max(ref_dt_t),
            "dt6_mean_r_deg": statistics.mean(ref_dt_r),
        },
        "diff_exact_minus_ref_cited": {
            "c3_mean_t_cm": subset_summaries["All_11"]["C3"]["mean_t_cm"] - REF_BASELINE_DT6["c3_mean_t_cm"],
            "dt6_mean_t_cm": subset_summaries["All_11"]["Final_DT6"]["mean_t_cm"] - REF_BASELINE_DT6["dt6_mean_t_cm"],
            "dt6_med_t_cm": subset_summaries["All_11"]["Final_DT6"]["med_t_cm"] - REF_BASELINE_DT6["dt6_med_t_cm"],
            "dt6_rmse_t_cm": subset_summaries["All_11"]["Final_DT6"]["rmse_t_cm"] - REF_BASELINE_DT6["dt6_rmse_t_cm"],
            "dt6_max_t_cm": subset_summaries["All_11"]["Final_DT6"]["max_t_cm"] - REF_BASELINE_DT6["dt6_max_t_cm"],
            "dt6_mean_r_deg": subset_summaries["All_11"]["Final_DT6"]["mean_r_deg"] - REF_BASELINE_DT6["dt6_mean_r_deg"],
        },
        "explanation": (
            "Tiny 0.0001-0.0006 cm / 0.0004 deg differences vs cited reference match 2-decimal-rounded "
            "ref_c3_t_cm / ref_dt_t_cm / ref_dt_r_deg summary arithmetic."
        ),
        "reg_vs_orig_max_abs_diff_max": max(float(r["reg_vs_orig_max_abs_diff"]) for r in dt6_rows),
        "reg_vs_orig_exact_zero_all11": all(float(r["reg_vs_orig_max_abs_diff"]) == 0.0 for r in dt6_rows),
        "reg_vs_exp111_max_abs_diff_max": max(float(r["reg_vs_exp111_max_abs_diff"]) for r in dt6_rows),
        "reg_vs_exp111_exact_zero_all11": all(float(r["reg_vs_exp111_max_abs_diff"]) == 0.0 for r in dt6_rows),
        "final_dt6_equals_dt_it1_max_abs_t_diff_cm": max(
            abs(float(a["t_cm"]) - float(b["t_cm"]))
            for a, b in zip(
                sorted(by_stage["Final_DT6"], key=lambda r: r["seq"]),
                sorted(by_stage["DT_it1"], key=lambda r: r["seq"]),
            )
        ),
    }

    # Index rows by (seq, stage)
    by_seq_stage = {(r["seq"], r["stage"]): r for r in cal_rows}
    trace_by_seq_iter = {(r["seq"], int(r["outer_iter"])): r for r in trace_rows}

    per_seq: List[Dict[str, Any]] = []
    it0_tr_classes = collections.Counter()
    it1_tr_classes = collections.Counter()
    overall_tr_classes = collections.Counter()
    joint_transitions_c3_to_it0 = collections.Counter()
    joint_transitions_it0_to_it1 = collections.Counter()
    joint_transitions_c3_to_it1 = collections.Counter()
    it1_t_worsened_seqs: List[str] = []
    it1_r_worsened_seqs: List[str] = []
    it1_joint_lost_seqs: List[str] = []
    it1_joint_gained_seqs: List[str] = []

    for seq in ALL_11:
        r_c3 = by_seq_stage[(seq, "C3")]
        r_it0 = by_seq_stage[(seq, "DT_it0")]
        r_it1 = by_seq_stage[(seq, "DT_it1")]
        r_fin = by_seq_stage[(seq, "Final_DT6")]
        t0 = trace_by_seq_iter[(seq, 0)]
        t1 = trace_by_seq_iter[(seq, 1)]

        overall_tr_classes[r_fin["tr_class"]] += 1
        it0_tr_classes[t0["iter_tr_class"]] += 1
        it1_tr_classes[t1["iter_tr_class"]] += 1

        jc3, j0, j1 = int(r_c3["joint_ok"]), int(r_it0["joint_ok"]), int(r_it1["joint_ok"])
        joint_transitions_c3_to_it0[f"{jc3}->{j0}"] += 1
        joint_transitions_it0_to_it1[f"{j0}->{j1}"] += 1
        joint_transitions_c3_to_it1[f"{jc3}->{j1}"] += 1

        d_t_it1 = float(t1["d_t_cm_vs_before"])
        d_r_it1 = float(t1["d_r_deg_vs_before"])
        if d_t_it1 > 0:
            it1_t_worsened_seqs.append(seq)
        if d_r_it1 > 0:
            it1_r_worsened_seqs.append(seq)
        if j0 == 1 and j1 == 0:
            it1_joint_lost_seqs.append(seq)
        if j0 == 0 and j1 == 1:
            it1_joint_gained_seqs.append(seq)

        def stage_dict(r: Dict[str, str]) -> Dict[str, Any]:
            return {
                "t_cm": fval(r["t_cm"]),
                "tx_cm": fval(r["tx_cm"]),
                "ty_cm": fval(r["ty_cm"]),
                "tz_cm": fval(r["tz_cm"]),
                "r_deg": fval(r["r_deg"]),
                "rx_deg": fval(r["rx_deg"]),
                "ry_deg": fval(r["ry_deg"]),
                "rz_deg": fval(r["rz_deg"]),
                "joint_ok": ival(r["joint_ok"]),
                "d_t_from_prev_cm": fval(r["d_t_cm_from_prev"]),
                "d_r_from_prev_deg": fval(r["d_r_deg_from_prev"]),
                "delta_from_c3_t_cm": fval(r["delta_from_c3_t_cm"]),
                "delta_from_c3_r_deg": fval(r["delta_from_c3_r_deg"]),
                "stage_tr_class": r["stage_tr_class"] or None,
                "cost_before": fval(r["cost_before"]),
                "cost_after": fval(r["cost_after"]),
                "cost_drop_prop": fval(r["cost_drop_prop"]),
                "dt_res_med_px": fval(r["dt_res_med_px"]),
                "n_dt_active": ival(r["n_dt_active"]),
                "n_valid_frames": ival(r["n_valid_frames"]),
                "oob_ratio": fval(r["oob_ratio"]),
                "opt_status": ival(r["opt_status"]),
                "opt_success": ival(r["opt_success"]),
                "nfev": ival(r["nfev"]),
                "njev": ival(r["njev"]),
                "optimality": fval(r["optimality"]),
                "accepted": ival(r["accepted"]),
                "prop_dt_cm": fval(r["prop_dt_cm"]),
                "prop_dr_deg": fval(r["prop_dr_deg"]),
            }

        per_seq.append({
            "seq": seq,
            "tr_class_c3_to_dt6": r_fin["tr_class"],
            "it0_tr_class": t0["iter_tr_class"],
            "it1_tr_class": t1["iter_tr_class"],
            "reg_vs_orig_max_abs_diff": fval(r_fin["reg_vs_orig_max_abs_diff"]),
            "reg_vs_exp111_max_abs_diff": fval(r_fin["reg_vs_exp111_max_abs_diff"]),
            "HE": stage_dict(by_seq_stage[(seq, "HE")]),
            "GroundPre": stage_dict(by_seq_stage[(seq, "GroundPre")]),
            "C3": stage_dict(r_c3),
            "DT_it0": stage_dict(r_it0),
            "DT_it1": stage_dict(r_it1),
            "Final_DT6": stage_dict(r_fin),
            "it0_prop_dx": parse_vec(t0["prop_dx"]),
            "it1_prop_dx": parse_vec(t1["prop_dx"]),
            "it0_did_reduce_cost": ival(t0["did_reduce_cost"]),
            "it1_did_reduce_cost": ival(t1["did_reduce_cost"]),
            "it0_is_hard_discard": ival(t0["is_hard_discard"]),
            "it1_is_hard_discard": ival(t1["is_hard_discard"]),
        })

    # Step-by-step comparison DT_it0 vs DT_it1
    dt_it0_vs_it1 = {
        "All_11_DT_it0": subset_summaries["All_11"]["DT_it0"],
        "All_11_DT_it1": subset_summaries["All_11"]["DT_it1"],
        "delta_it1_minus_it0": {
            "mean_t_cm": subset_summaries["All_11"]["DT_it1"]["mean_t_cm"] - subset_summaries["All_11"]["DT_it0"]["mean_t_cm"],
            "med_t_cm": subset_summaries["All_11"]["DT_it1"]["med_t_cm"] - subset_summaries["All_11"]["DT_it0"]["med_t_cm"],
            "rmse_t_cm": subset_summaries["All_11"]["DT_it1"]["rmse_t_cm"] - subset_summaries["All_11"]["DT_it0"]["rmse_t_cm"],
            "max_t_cm": subset_summaries["All_11"]["DT_it1"]["max_t_cm"] - subset_summaries["All_11"]["DT_it0"]["max_t_cm"],
            "mean_r_deg": subset_summaries["All_11"]["DT_it1"]["mean_r_deg"] - subset_summaries["All_11"]["DT_it0"]["mean_r_deg"],
            "joint_ok_count": subset_summaries["All_11"]["DT_it1"]["joint_ok_csv_count"] - subset_summaries["All_11"]["DT_it0"]["joint_ok_csv_count"],
        },
        "joint_transitions_c3_to_it0": dict(sorted(joint_transitions_c3_to_it0.items())),
        "joint_transitions_it0_to_it1": dict(sorted(joint_transitions_it0_to_it1.items())),
        "joint_transitions_c3_to_it1": dict(sorted(joint_transitions_c3_to_it1.items())),
        "it1_t_worsened_seqs": it1_t_worsened_seqs,
        "it1_r_worsened_seqs": it1_r_worsened_seqs,
        "it1_joint_lost_seqs": it1_joint_lost_seqs,
        "it1_joint_gained_seqs": it1_joint_gained_seqs,
        "all11_it0_accepted_count": sum(1 for r in trace_rows if int(r["outer_iter"]) == 0 and int(r["accepted"]) == 1),
        "all11_it1_accepted_count": sum(1 for r in trace_rows if int(r["outer_iter"]) == 1 and int(r["accepted"]) == 1),
        "all11_hard_discard_count": sum(1 for r in trace_rows if int(r["is_hard_discard"]) == 1),
        "it0_opt_status_counts": dict(sorted(collections.Counter(r["opt_status"] for r in trace_rows if int(r["outer_iter"]) == 0).items())),
        "it1_opt_status_counts": dict(sorted(collections.Counter(r["opt_status"] for r in trace_rows if int(r["outer_iter"]) == 1).items())),
    }

    return {
        "dataset_note": (
            "IMPORTANT: All 11 KITTI odometry sequences (00-10) constitute a development/audit set "
            "with no held-out validation or test split. All findings and candidate rankings must be "
            "validated on held-out sequences before claiming generalization."
        ),
        "subsets_definition": SUBSETS,
        "subset_summaries": subset_summaries,
        "baseline_verification": baseline_check,
        "tr_class_counts": {
            "overall_C3_to_Final_DT6": dict(sorted(overall_tr_classes.items())),
            "it0_C3_to_DT_it0": dict(sorted(it0_tr_classes.items())),
            "it1_DT_it0_to_DT_it1": dict(sorted(it1_tr_classes.items())),
        },
        "dt_it0_vs_dt_it1_comparison": dt_it0_vs_it1,
        "per_seq": per_seq,
    }


def analyze_jacobian(jac_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    methods = sorted(set(r["method"] for r in jac_rows))
    subsets = ["smooth_interior", "kink_or_oob", "all"]
    anchors = ["X_C3", "X_DT", "combined"]

    def agg_group(rows: List[Dict[str, str]]) -> Dict[str, Any]:
        param_cols = [
            "max_param_abs_err_rx", "max_param_abs_err_ry", "max_param_abs_err_rz",
            "max_param_abs_err_tx", "max_param_abs_err_ty", "max_param_abs_err_tz",
        ]
        n_pts_vals = [int(r["n_pts"]) for r in rows if r["n_pts"] != ""]
        n_tot_vals = [int(r["n_total_pts"]) for r in rows if r["n_total_pts"] != ""]
        n_kink_vals = [int(r["n_kink"]) for r in rows if r["n_kink"] != ""]
        n_oob_vals = [int(r["n_oob"]) for r in rows if r["n_oob"] != ""]
        return {
            "n_rows": len(rows),
            "n_pts_total": sum(n_pts_vals),
            "n_total_pts_sum": sum(n_tot_vals),
            "n_kink_total": sum(n_kink_vals),
            "n_oob_total": sum(n_oob_vals),
            "kink_fraction_mean": (sum(n_kink_vals) / sum(n_tot_vals)) if sum(n_tot_vals) > 0 else 0.0,
            "oob_fraction_mean": (sum(n_oob_vals) / sum(n_tot_vals)) if sum(n_tot_vals) > 0 else 0.0,
            "abs_err_med": summarize(fval(r["abs_err_med"]) for r in rows),
            "abs_err_p95": summarize(fval(r["abs_err_p95"]) for r in rows),
            "abs_err_max": summarize(fval(r["abs_err_max"]) for r in rows),
            "rel_err_med": summarize(fval(r["rel_err_med"]) for r in rows),
            "grad_dir_cos": summarize(fval(r["grad_dir_cos"]) for r in rows),
            "grad_norm_ratio": summarize(fval(r["grad_norm_ratio"]) for r in rows),
            "gn_step_dir_cos": summarize(fval(r["gn_step_dir_cos"]) for r in rows),
            "jac_eval_s": summarize(fval(r["jac_eval_s"]) for r in rows),
            "max_param_abs_err_median_across_rows": {
                c.replace("max_param_abs_err_", ""): summarize(fval(r[c]) for r in rows)["median"]
                for c in param_cols
            },
            "max_param_abs_err_max_across_rows": {
                c.replace("max_param_abs_err_", ""): summarize(fval(r[c]) for r in rows)["max"]
                for c in param_cols
            },
        }

    summary_by_anchor_subset_method: Dict[str, Any] = {}
    for anc in anchors:
        summary_by_anchor_subset_method[anc] = {}
        for sub in subsets:
            summary_by_anchor_subset_method[anc][sub] = {}
            for m in methods:
                if anc == "combined":
                    rows = [r for r in jac_rows if r["subset"] == sub and r["method"] == m]
                else:
                    rows = [r for r in jac_rows if r["anchor"] == anc and r["subset"] == sub and r["method"] == m]
                summary_by_anchor_subset_method[anc][sub][m] = agg_group(rows)

    # Runtime speedup of analytic_bilinear (and edge_normal_approx) vs forward_2pt_1e-4 and central_3pt_*
    eval_time_by_key: Dict[Tuple[str, str, str], float] = {}
    for r in jac_rows:
        if r["subset"] == "all":
            t = fval(r["jac_eval_s"])
            if t is not None:
                eval_time_by_key[(r["seq"], r["anchor"], r["method"])] = t

    speedups: Dict[str, Any] = {}
    for ref_m in ["forward_2pt_1e-4", "central_3pt_1e-3", "central_3pt_1e-4", "central_3pt_1e-5", "central_3pt_1e-6"]:
        for fast_m in ["analytic_bilinear", "edge_normal_approx"]:
            ratios = []
            for seq in ALL_11:
                for anc in ["X_C3", "X_DT"]:
                    t_ref = eval_time_by_key.get((seq, anc, ref_m))
                    t_fast = eval_time_by_key.get((seq, anc, fast_m))
                    if t_ref is not None and t_fast is not None and t_fast > 0:
                        ratios.append(t_ref / t_fast)
            med_ref = statistics.median(
                eval_time_by_key[(s, a, ref_m)] for s in ALL_11 for a in ["X_C3", "X_DT"]
            )
            med_fast = statistics.median(
                eval_time_by_key[(s, a, fast_m)] for s in ALL_11 for a in ["X_C3", "X_DT"]
            )
            speedups[f"{fast_m}_vs_{ref_m}"] = {
                "ratio_of_medians": med_ref / med_fast,
                "paired_ratio_stats": summarize(ratios),
                "median_eval_ms_fast": med_fast * 1000.0,
                "median_eval_ms_ref": med_ref * 1000.0,
            }

    # Check if kink_or_oob has rows where n_pts == 0
    kink_nonzero_rows = [
        {
            "seq": r["seq"], "anchor": r["anchor"], "n_kink": ival(r["n_kink"]),
            "n_oob": ival(r["n_oob"]), "n_pts": ival(r["n_pts"]), "n_total_pts": ival(r["n_total_pts"]),
        }
        for r in jac_rows
        if r["method"] == "forward_2pt_1e-4" and r["subset"] == "kink_or_oob"
    ]

    return {
        "ref_method": "analytic_bilinear",
        "total_rows": len(jac_rows),
        "methods": methods,
        "subsets": subsets,
        "anchors": ["X_C3", "X_DT"],
        "summary": summary_by_anchor_subset_method,
        "runtime_speedups_subset_all": speedups,
        "kink_oob_counts_per_seq_anchor": kink_nonzero_rows,
    }


def analyze_observability(obs_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for r in obs_rows:
        records.append({
            "seq": r["seq"],
            "outer_iter": ival(r["outer_iter"]),
            "n_active": ival(r["n_active"]),
            "skipped_insufficient": ival(r["skipped_insufficient"]),
            "n_kink": ival(r["n_kink"]),
            "n_oob": ival(r["n_oob"]),
            "cost_before": fval(r["cost_before"]),
            "cost_after": fval(r["cost_after"]),
            "hessian_type": r["hessian_type"],
            "param_units": r["param_units"],
            "eff_rank_tol": ival(r["eff_rank_tol"]),
            "eff_rank_ent": fval(r["eff_rank_ent"]),
            "cond_H": fval(r["cond_H"]),
            "cond_tt": fval(r["cond_tt"]),
            "cond_RR": fval(r["cond_RR"]),
            "cond_t_given_R": fval(r["cond_t_given_R"]),
            "cond_R_given_t": fval(r["cond_R_given_t"]),
            "coupling_ratio": fval(r["coupling_ratio"]),
            "schur_t_retention": fval(r["schur_t_retention"]),
            "schur_R_retention": fval(r["schur_R_retention"]),
            "eig_H": [fval(r[f"eig_H_{i}"]) for i in range(6)],
            "eig_tt": [fval(r[f"eig_tt_{i}"]) for i in range(3)],
            "eig_RR": [fval(r[f"eig_RR_{i}"]) for i in range(3)],
            "eig_t_given_R": [fval(r[f"eig_t_given_R_{i}"]) for i in range(3)],
            "eig_R_given_t": [fval(r[f"eig_R_given_t_{i}"]) for i in range(3)],
            "weak_H_vec": {k: fval(r[f"weak_H_vec_{k}"]) for k in ["rx", "ry", "rz", "tx", "ty", "tz"]},
            "weak_t_given_R_vec": {k: fval(r[f"weak_t_given_R_vec_{k}"]) for k in ["x", "y", "z"]},
            "weak_R_given_t_vec": {k: fval(r[f"weak_R_given_t_vec_{k}"]) for k in ["rx", "ry", "rz"]},
            "grad_norm_6": fval(r["grad_norm_6"]),
            "grad_norm_R": fval(r["grad_norm_R"]),
            "grad_norm_t": fval(r["grad_norm_t"]),
            "grad_proj_weak_H": fval(r["grad_proj_weak_H"]),
            "grad_proj_weak_t_given_R": fval(r["grad_proj_weak_t_given_R"]),
            "grad_proj_weak_R_given_t": fval(r["grad_proj_weak_R_given_t"]),
            "g": {k: fval(r[f"g_{k}"]) for k in ["rx", "ry", "rz", "tx", "ty", "tz"]},
            "gn_dt_cm": fval(r["gn_dt_cm"]),
            "gn_dr_deg": fval(r["gn_dr_deg"]),
            "gn_dx": {k: fval(r[f"gn_dx_{k}"]) for k in ["rx", "ry", "rz", "tx", "ty", "tz"]},
            "trf_prop_dt_cm": fval(r["trf_prop_dt_cm"]),
            "trf_prop_dr_deg": fval(r["trf_prop_dr_deg"]),
            "trf_prop_dx": {k: fval(r[f"trf_prop_dx_{k}"]) for k in ["rx", "ry", "rz", "tx", "ty", "tz"]},
            "trf_acc_dt_cm": fval(r["trf_acc_dt_cm"]),
            "trf_acc_dr_deg": fval(r["trf_acc_dr_deg"]),
            "trf_accepted": ival(r["trf_accepted"]),
            "opt_status": ival(r["opt_status"]),
            "nfev": ival(r["nfev"]),
            "cos_gn_vs_prop_6": fval(r["cos_gn_vs_prop_6"]),
            "cos_gn_vs_prop_t": fval(r["cos_gn_vs_prop_t"]),
            "cos_gn_vs_prop_R": fval(r["cos_gn_vs_prop_R"]),
            "cos_gn_vs_acc_6": fval(r["cos_gn_vs_acc_6"]),
            "cos_gn_vs_acc_t": fval(r["cos_gn_vs_acc_t"]),
            "cos_gn_vs_acc_R": fval(r["cos_gn_vs_acc_R"]),
            "trf_to_gn_t_ratio": (
                fval(r["trf_prop_dt_cm"]) / fval(r["gn_dt_cm"])
                if fval(r["gn_dt_cm"]) and fval(r["gn_dt_cm"]) > 0
                else None
            ),
            "trf_to_gn_r_ratio": (
                fval(r["trf_prop_dr_deg"]) / fval(r["gn_dr_deg"])
                if fval(r["gn_dr_deg"]) and fval(r["gn_dr_deg"]) > 0
                else None
            ),
        })

    # Dominant axis of weak_t_given_R and weak_R_given_t
    dom_t_counts: Dict[str, collections.Counter] = {"it0": collections.Counter(), "it1": collections.Counter()}
    dom_r_counts: Dict[str, collections.Counter] = {"it0": collections.Counter(), "it1": collections.Counter()}
    for rec in records:
        ik = f"it{rec['outer_iter']}"
        wt = rec["weak_t_given_R_vec"]
        wr = rec["weak_R_given_t_vec"]
        dom_t = max(wt.keys(), key=lambda k: abs(wt[k]))
        dom_r = max(wr.keys(), key=lambda k: abs(wr[k]))
        rec["weak_t_given_R_dom_axis"] = dom_t
        rec["weak_R_given_t_dom_axis"] = dom_r
        dom_t_counts[ik][dom_t] += 1
        dom_r_counts[ik][dom_r] += 1

    metrics_to_sum = [
        "eff_rank_ent", "cond_H", "cond_tt", "cond_RR", "cond_t_given_R", "cond_R_given_t",
        "coupling_ratio", "schur_t_retention", "schur_R_retention",
        "grad_norm_6", "grad_norm_R", "grad_norm_t",
        "gn_dt_cm", "gn_dr_deg", "trf_prop_dt_cm", "trf_prop_dr_deg",
        "trf_to_gn_t_ratio", "trf_to_gn_r_ratio",
        "cos_gn_vs_prop_6", "cos_gn_vs_prop_t", "cos_gn_vs_prop_R",
        "cos_gn_vs_acc_6", "cos_gn_vs_acc_t", "cos_gn_vs_acc_R",
    ]
    summary_by_iter: Dict[str, Any] = {}
    for it in (0, 1):
        sub = [x for x in records if x["outer_iter"] == it]
        summary_by_iter[f"it{it}"] = {
            m: summarize(x[m] for x in sub) for m in metrics_to_sum
        }
        summary_by_iter[f"it{it}"]["weak_t_given_R_dom_axis_counts"] = dict(sorted(dom_t_counts[f"it{it}"].items()))
        summary_by_iter[f"it{it}"]["weak_R_given_t_dom_axis_counts"] = dict(sorted(dom_r_counts[f"it{it}"].items()))
        summary_by_iter[f"it{it}"]["eff_rank_tol_counts"] = dict(sorted(collections.Counter(x["eff_rank_tol"] for x in sub).items()))
        summary_by_iter[f"it{it}"]["eig_t_given_R_0"] = summarize(x["eig_t_given_R"][0] for x in sub)
        summary_by_iter[f"it{it}"]["eig_R_given_t_0"] = summarize(x["eig_R_given_t"][0] for x in sub)

    return {
        "hessian_disclaimer": (
            "H = J^T W J is the IRLS Gauss-Newton PSD approximation (param units: rad,rad,rad,m,m,m), "
            "NOT the exact Hessian (omits second-derivative residual terms). "
            "Note also cond_H mixes rad and m units directly, whereas block Schur complements "
            "H_t|R and H_R|t isolate translation and rotation conditioning independently."
        ),
        "unique_hessian_types": sorted(set(r["hessian_type"] for r in obs_rows)),
        "unique_param_units": sorted(set(r["param_units"] for r in obs_rows)),
        "summary_by_iter": summary_by_iter,
        "records": records,
    }


def analyze_gt_objective(gt_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    support_modes = ["fixed_gt", "fixed_c3", "dynamic"]
    by_mode: Dict[str, Any] = {}
    for sm in support_modes:
        sub = sorted([r for r in gt_rows if r["support_mode"] == sm], key=lambda r: r["seq"])
        dt_lt_gt = [r["seq"] for r in sub if float(r["E_DT"]) < float(r["E_GT"])]
        dt_lt_c3 = [r["seq"] for r in sub if float(r["E_DT"]) < float(r["E_C3"])]
        gt_lt_c3 = [r["seq"] for r in sub if float(r["E_GT"]) < float(r["E_C3"])]
        cos_t_pos = [r["seq"] for r in sub if float(r["cos_bias_vs_actual_t"]) > 0]
        cos_r_pos = [r["seq"] for r in sub if float(r["cos_bias_vs_actual_R"]) > 0]
        cos_6_pos = [r["seq"] for r in sub if float(r["cos_bias_vs_actual_6"]) > 0]

        records = []
        for r in sub:
            records.append({
                "seq": r["seq"],
                "n_active_C3": ival(r["n_active_C3"]),
                "n_active_DT": ival(r["n_active_DT"]),
                "n_active_GT": ival(r["n_active_GT"]),
                "E_C3": fval(r["E_C3"]),
                "E_DT": fval(r["E_DT"]),
                "E_GT": fval(r["E_GT"]),
                "dE_DT_minus_C3": fval(r["dE_DT_minus_C3"]),
                "dE_GT_minus_C3": fval(r["dE_GT_minus_C3"]),
                "dE_DT_minus_GT": fval(r["dE_DT_minus_GT"]),
                "E_DT_lt_E_GT": float(r["E_DT"]) < float(r["E_GT"]),
                "med_dt_px_C3": fval(r["med_dt_px_C3"]),
                "med_dt_px_DT": fval(r["med_dt_px_DT"]),
                "med_dt_px_GT": fval(r["med_dt_px_GT"]),
                "oob_ratio_C3": fval(r["oob_ratio_C3"]),
                "oob_ratio_DT": fval(r["oob_ratio_DT"]),
                "oob_ratio_GT": fval(r["oob_ratio_GT"]),
                "g_GT": {k: fval(r[f"g_GT_{k}"]) for k in ["rx", "ry", "rz", "tx", "ty", "tz"]},
                "grad_GT_norm_6": fval(r["grad_GT_norm_6"]),
                "grad_GT_norm_R": fval(r["grad_GT_norm_R"]),
                "grad_GT_norm_t": fval(r["grad_GT_norm_t"]),
                "gn_bias_t_cm": fval(r["gn_bias_t_cm"]),
                "gn_bias_r_deg": fval(r["gn_bias_r_deg"]),
                "gn_bias_R_deg": {k: fval(r[f"gn_bias_{k}_deg"]) for k in ["rx", "ry", "rz"]},
                "gn_bias_t_vec_cm": {k: fval(r[f"gn_bias_{k}_cm"]) for k in ["tx", "ty", "tz"]},
                "actual_dt_minus_gt_t_cm": fval(r["actual_dt_minus_gt_t_cm"]),
                "actual_dt_minus_gt_r_deg": fval(r["actual_dt_minus_gt_r_deg"]),
                "actual_dt_minus_gt_R_deg": {k: fval(r[f"actual_dt_minus_gt_{k}_deg"]) for k in ["rx", "ry", "rz"]},
                "actual_dt_minus_gt_t_vec_cm": {k: fval(r[f"actual_dt_minus_gt_{k}_cm"]) for k in ["tx", "ty", "tz"]},
                "cos_bias_vs_actual_t": fval(r["cos_bias_vs_actual_t"]),
                "cos_bias_vs_actual_R": fval(r["cos_bias_vs_actual_R"]),
                "cos_bias_vs_actual_6": fval(r["cos_bias_vs_actual_6"]),
            })

        by_mode[sm] = {
            "n_seq": len(sub),
            "count_E_DT_lt_E_GT": len(dt_lt_gt),
            "seqs_E_DT_lt_E_GT": dt_lt_gt,
            "seqs_E_DT_ge_E_GT": [r["seq"] for r in sub if float(r["E_DT"]) >= float(r["E_GT"])],
            "count_E_DT_lt_E_C3": len(dt_lt_c3),
            "count_E_GT_lt_E_C3": len(gt_lt_c3),
            "count_cos_bias_vs_actual_t_pos": len(cos_t_pos),
            "count_cos_bias_vs_actual_R_pos": len(cos_r_pos),
            "count_cos_bias_vs_actual_6_pos": len(cos_6_pos),
            "dE_DT_minus_GT": summarize(fval(r["dE_DT_minus_GT"]) for r in sub),
            "dE_GT_minus_C3": summarize(fval(r["dE_GT_minus_C3"]) for r in sub),
            "dE_DT_minus_C3": summarize(fval(r["dE_DT_minus_C3"]) for r in sub),
            "grad_GT_norm_6": summarize(fval(r["grad_GT_norm_6"]) for r in sub),
            "grad_GT_norm_R": summarize(fval(r["grad_GT_norm_R"]) for r in sub),
            "grad_GT_norm_t": summarize(fval(r["grad_GT_norm_t"]) for r in sub),
            "gn_bias_t_cm": summarize(fval(r["gn_bias_t_cm"]) for r in sub),
            "gn_bias_r_deg": summarize(fval(r["gn_bias_r_deg"]) for r in sub),
            "actual_dt_minus_gt_t_cm": summarize(fval(r["actual_dt_minus_gt_t_cm"]) for r in sub),
            "actual_dt_minus_gt_r_deg": summarize(fval(r["actual_dt_minus_gt_r_deg"]) for r in sub),
            "cos_bias_vs_actual_t": summarize(fval(r["cos_bias_vs_actual_t"]) for r in sub),
            "cos_bias_vs_actual_R": summarize(fval(r["cos_bias_vs_actual_R"]) for r in sub),
            "cos_bias_vs_actual_6": summarize(fval(r["cos_bias_vs_actual_6"]) for r in sub),
            "per_seq": records,
        }

    return {
        "support_warning": (
            "Raw objective values E_C3, E_DT, E_GT MUST NEVER be compared across different support_mode rows "
            "(fixed_c3, fixed_gt, dynamic). Even within dynamic rows, active correspondence sets differ across poses. "
            "Valid objective comparisons hold the active support fixed (fixed_gt or fixed_c3)."
        ),
        "by_support_mode": by_mode,
    }


def analyze_objective_profile(prof_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    p5_rows = [r for r in prof_rows if r["profile_type"] == "profile_5dof"]
    p5_le_slice = sum(1 for r in p5_rows if r["profile_le_slice"] == "1")
    p5_fallback = sum(1 for r in p5_rows if r["used_slice_fallback"] == "1")
    p5_max_excess = max(
        (float(r["cost"]) - float(r["slice_cost_for_compare"]) for r in p5_rows),
        default=0.0,
    )

    groups: Dict[Tuple[str, str, str, str, str], List[Dict[str, str]]] = collections.defaultdict(list)
    for r in prof_rows:
        groups[(r["seq"], r["anchor"], r["support_mode"], r["profile_type"], r["axis"])].append(r)

    curve_summaries: List[Dict[str, Any]] = []
    for key in sorted(groups.keys()):
        seq, anchor, sm, ptype, axis = key
        rows = sorted(groups[key], key=lambda x: float(x["delta_val"]))
        min_row = min(rows, key=lambda x: float(x["cost"]))
        dvals = [float(x["delta_val"]) for x in rows]
        min_d = float(min_row["delta_val"])
        cost_0 = float(rows[0]["cost_at_0"])
        min_cost = float(min_row["cost"])
        curve_summaries.append({
            "seq": seq,
            "anchor": anchor,
            "support_mode": sm,
            "profile_type": ptype,
            "axis": axis,
            "unit": rows[0]["unit"],
            "n_pts": len(rows),
            "n_active": ival(rows[0]["n_active"]),
            "delta_range": [min(dvals), max(dvals)],
            "cost_at_0": cost_0,
            "min_cost": min_cost,
            "min_delta_val": min_d,
            "cost_gap_at_0": cost_0 - min_cost,
            "min_at_boundary": (min_d == min(dvals) or min_d == max(dvals)),
            "max_delta_cost": max(float(x["delta_cost"]) for x in rows),
            "min_med_dt_px": min(float(x["med_dt_px"]) for x in rows),
            "max_oob_ratio": max(float(x["oob_ratio"]) for x in rows),
            "profile_le_slice_count": sum(1 for x in rows if x["profile_le_slice"] == "1"),
            "used_slice_fallback_count": sum(1 for x in rows if x["used_slice_fallback"] == "1"),
        })

    def pick(seq: str, axes: Sequence[str], anchors: Sequence[str]) -> List[Dict[str, Any]]:
        return [
            c for c in curve_summaries
            if c["seq"] == seq and c["axis"] in axes and c["anchor"] in anchors
        ]

    return {
        "total_rows": len(prof_rows),
        "n_curves": len(curve_summaries),
        "profile_5dof_verification": {
            "n_rows": len(p5_rows),
            "profile_le_slice_count": p5_le_slice,
            "all_profile_le_slice": (p5_le_slice == len(p5_rows)),
            "used_slice_fallback_count": p5_fallback,
            "max_profile_minus_slice": p5_max_excess,
        },
        "perturbation_conventions": sorted(set(r["perturbation_convention"] for r in prof_rows)),
        "focus_seq02_ty": pick("02", ["ty"], ["X_C3", "X_DT", "X_GT"]),
        "focus_seq04_rot": pick("04", ["rx", "ry", "rz"], ["X_C3", "X_DT", "X_GT"]),
        "focus_seq01_weak_t_and_t": pick("01", ["weak_t_eigvec", "tx", "ty", "tz"], ["X_C3", "X_DT", "X_GT"]),
        "focus_seq06_07_rot_t_at_gt_dt": [
            c for c in curve_summaries if c["seq"] in ("06", "07") and c["anchor"] in ("X_DT", "X_GT")
        ],
        "all_curve_summaries": curve_summaries,
    }


def analyze_seq02(
    seq02_rows: List[Dict[str, str]],
    cal_rows: List[Dict[str, str]],
    trace_rows: List[Dict[str, str]],
    obs_rows: List[Dict[str, str]],
) -> Dict[str, Any]:
    # Outer-iter progression & sign flip
    s2_cal = {r["stage"]: r for r in cal_rows if r["seq"] == "02"}
    s2_tr = {int(r["outer_iter"]): r for r in trace_rows if r["seq"] == "02"}
    s2_obs = {int(r["outer_iter"]): r for r in obs_rows if r["seq"] == "02"}

    outer_iter_trace = {}
    for it in (0, 1):
        tr = s2_tr[it]
        ob = s2_obs[it]
        outer_iter_trace[f"it{it}"] = {
            "n_dt_active": ival(tr["n_dt_active"]),
            "before_t_cm": fval(tr["before_t_cm"]),
            "before_ty_cm": fval(tr["before_ty_cm"]),
            "before_r_deg": fval(tr["before_r_deg"]),
            "before_rx_deg": fval(tr["before_rx_deg"]),
            "after_t_cm": fval(tr["after_t_cm"]),
            "after_ty_cm": fval(tr["after_ty_cm"]),
            "after_r_deg": fval(tr["after_r_deg"]),
            "after_rx_deg": fval(tr["after_rx_deg"]),
            "d_t_cm_vs_before": fval(tr["d_t_cm_vs_before"]),
            "d_r_deg_vs_before": fval(tr["d_r_deg_vs_before"]),
            "d_ty_cm_vs_before": float(tr["after_ty_cm"]) - float(tr["before_ty_cm"]),
            "d_rx_deg_vs_before": float(tr["after_rx_deg"]) - float(tr["before_rx_deg"]),
            "before_joint_ok": ival(tr["before_joint_ok"]),
            "after_joint_ok": ival(tr["after_joint_ok"]),
            "iter_tr_class": tr["iter_tr_class"],
            "cost_before": fval(tr["cost_before"]),
            "cost_after": fval(tr["cost_after"]),
            "cost_drop_prop": fval(tr["cost_drop_prop"]),
            "g_ty": fval(ob["g_ty"]),
            "g_rx": fval(ob["g_rx"]),
            "gn_dx_ty_cm": float(ob["gn_dx_ty"]) * 100.0,
            "trf_prop_dx_ty_cm": float(ob["trf_prop_dx_ty"]) * 100.0,
            "gn_dt_cm": fval(ob["gn_dt_cm"]),
            "trf_prop_dt_cm": fval(ob["trf_prop_dt_cm"]),
            "cond_t_given_R": fval(ob["cond_t_given_R"]),
            "cond_R_given_t": fval(ob["cond_R_given_t"]),
            "coupling_ratio": fval(ob["coupling_ratio"]),
            "cos_gn_vs_prop_t": fval(ob["cos_gn_vs_prop_t"]),
            "cos_gn_vs_prop_R": fval(ob["cos_gn_vs_prop_R"]),
            "opt_status": ival(tr["opt_status"]),
            "nfev": ival(tr["nfev"]),
        }

    # Fixed support checks
    fixed_checks = []
    for r in seq02_rows:
        if r["group_type"] == "fixed_support_check":
            fixed_checks.append({
                "eval_pose": r["eval_pose"],
                "group_id": r["group_id"],
                "n_edges": ival(r["n_edges"]),
                "H_yy": fval(r["H_yy"]),
                "H_pitch_y": fval(r["H_pitch_y"]),
                "g_y": fval(r["g_y"]),
                "g_pitch": fval(r["g_pitch"]),
                "linear_influence_y_cm": fval(r["linear_influence_y_cm"]),
                "linear_influence_pitch_deg": fval(r["linear_influence_pitch_deg"]),
                "notes_raw": r["notes"],
                "notes_parsed": parse_kv_notes(r["notes"]),
            })

    # LOFO frames (10 selected at X_C3)
    lofo_frames = []
    for r in seq02_rows:
        if r["group_type"] == "frame" and r["lofo_selected"] == "1":
            lofo_frames.append({
                "eval_pose": r["eval_pose"],
                "group_id": r["group_id"],
                "frame_list_idx": ival(r["frame_list_idx"]),
                "frame_id": ival(r["frame_id"]),
                "n_edges": ival(r["n_edges"]),
                "depth_med_m": fval(r["depth_med_m"]),
                "n_horiz": ival(r["n_horiz"]),
                "n_vert": ival(r["n_vert"]),
                "n_diag": ival(r["n_diag"]),
                "H_yy": fval(r["H_yy"]),
                "H_pitch_y": fval(r["H_pitch_y"]),
                "g_y": fval(r["g_y"]),
                "g_pitch": fval(r["g_pitch"]),
                "dt_med_px": fval(r["dt_med_px"]),
                "linear_influence_y_cm": fval(r["linear_influence_y_cm"]),
                "linear_influence_pitch_deg": fval(r["linear_influence_pitch_deg"]),
                "linear_influence_rank": ival(r["linear_influence_rank"]),
                "lofo_rank_reason": r["lofo_rank_reason"],
                "actual_lofo_dty_cm": fval(r["actual_lofo_dty_cm"]),
                "actual_lofo_dt_cm": fval(r["actual_lofo_dt_cm"]),
                "actual_lofo_dr_deg": fval(r["actual_lofo_dr_deg"]),
                "actual_lofo_dt_error_cm": fval(r["actual_lofo_dt_error_cm"]),
                "actual_lofo_ty_error_cm": fval(r["actual_lofo_ty_error_cm"]),
                "actual_lofo_r_deg": fval(r["actual_lofo_r_deg"]),
                "pred_vs_actual_ratio": fval(r["pred_vs_actual_ratio"]),
                "lofo_opt_status": ival(r["lofo_opt_status"]),
                "lofo_opt_success": ival(r["lofo_opt_success"]),
                "lofo_nfev": r["lofo_nfev"],
                "lofo_nfev_total": sum(int(x) for x in r["lofo_nfev"].split("+") if x.strip()) if r["lofo_nfev"] else None,
            })
    lofo_frames.sort(key=lambda x: abs(x["actual_lofo_dty_cm"]), reverse=True)

    # Group contributions across eval_poses
    group_types = ["orientation", "depth_bin", "image_half_v", "ground_prox"]
    groups_by_pose: Dict[str, Any] = {}
    for ep in ["X_C3", "after_it0", "X_GT"]:
        groups_by_pose[ep] = {}
        for gt in group_types:
            groups_by_pose[ep][gt] = [
                {
                    "group_id": r["group_id"],
                    "n_edges": ival(r["n_edges"]),
                    "depth_med_m": fval(r["depth_med_m"]),
                    "H_yy": fval(r["H_yy"]),
                    "H_pitch_y": fval(r["H_pitch_y"]),
                    "g_y": fval(r["g_y"]),
                    "g_pitch": fval(r["g_pitch"]),
                    "dt_med_px": fval(r["dt_med_px"]),
                    "linear_influence_y_cm": fval(r["linear_influence_y_cm"]),
                    "linear_influence_pitch_deg": fval(r["linear_influence_pitch_deg"]),
                }
                for r in seq02_rows
                if r["eval_pose"] == ep and r["group_type"] == gt
            ]

    # Top 5 frames by |g_y| and |linear_influence_y_cm| at each pose
    frame_sums_and_top: Dict[str, Any] = {}
    for ep in ["X_C3", "after_it0", "X_GT"]:
        frows = [r for r in seq02_rows if r["eval_pose"] == ep and r["group_type"] == "frame"]
        frame_sums_and_top[ep] = {
            "n_frames": len(frows),
            "sum_n_edges": sum(int(r["n_edges"]) for r in frows),
            "sum_g_y": sum(float(r["g_y"]) for r in frows),
            "sum_g_pitch": sum(float(r["g_pitch"]) for r in frows),
            "sum_linear_influence_y_cm": sum(float(r["linear_influence_y_cm"]) for r in frows),
            "top5_abs_g_y": [
                {
                    "group_id": r["group_id"], "frame_id": ival(r["frame_id"]),
                    "n_edges": ival(r["n_edges"]), "g_y": fval(r["g_y"]),
                    "linear_influence_y_cm": fval(r["linear_influence_y_cm"]),
                }
                for r in sorted(frows, key=lambda x: abs(float(x["g_y"])), reverse=True)[:5]
            ],
            "top5_abs_lin_infl_y": [
                {
                    "group_id": r["group_id"], "frame_id": ival(r["frame_id"]),
                    "n_edges": ival(r["n_edges"]), "g_y": fval(r["g_y"]),
                    "linear_influence_y_cm": fval(r["linear_influence_y_cm"]),
                }
                for r in sorted(frows, key=lambda x: abs(float(x["linear_influence_y_cm"])), reverse=True)[:5]
            ],
        }

    # Check outer-iter ty sign flip note explicitly
    ty_c3 = float(s2_cal["C3"]["ty_cm"])
    ty_it0 = float(s2_cal["DT_it0"]["ty_cm"])
    ty_it1 = float(s2_cal["DT_it1"]["ty_cm"])
    rx_c3 = float(s2_cal["C3"]["rx_deg"])
    rx_it0 = float(s2_cal["DT_it0"]["rx_deg"])
    rx_it1 = float(s2_cal["DT_it1"]["rx_deg"])

    return {
        "pose_progression": {
            "C3": {"t_cm": fval(s2_cal["C3"]["t_cm"]), "ty_cm": ty_c3, "r_deg": fval(s2_cal["C3"]["r_deg"]), "rx_deg": rx_c3},
            "DT_it0": {"t_cm": fval(s2_cal["DT_it0"]["t_cm"]), "ty_cm": ty_it0, "r_deg": fval(s2_cal["DT_it0"]["r_deg"]), "rx_deg": rx_it0},
            "DT_it1": {"t_cm": fval(s2_cal["DT_it1"]["t_cm"]), "ty_cm": ty_it1, "r_deg": fval(s2_cal["DT_it1"]["r_deg"]), "rx_deg": rx_it1},
            "ty_sign_flip_C3_to_DT_it0": (ty_c3 < 0 < ty_it0),
            "rx_sign_flip_C3_to_DT_it0": (rx_c3 < 0 < rx_it0),
            "note": (
                "Both ty (-3.8768 -> +1.7863 -> +5.4731 cm) and rx (-0.1922 -> +0.0476 -> +0.1696 deg) "
                "cross zero during it0 (improving |t| 8.21->2.34 cm and R 0.196->0.075 deg, Joint 0->1), "
                "then continue monotonically positive during it1 (worsening |t| 2.34->6.06 cm and R 0.075->0.202 deg, "
                "Joint 1->0). Meanwhile g_y stays negative at X_C3 (-0.0781), after_it0 (-0.0298), and X_GT (-0.0723)."
            ),
        },
        "outer_iter_trace": outer_iter_trace,
        "fixed_support_checks": fixed_checks,
        "lofo_frames_sorted_by_abs_dty": lofo_frames,
        "group_contributions_by_pose": groups_by_pose,
        "frame_sums_and_top": frame_sums_and_top,
    }


def analyze_seq04(s4_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    rows_out = []
    for r in s4_rows:
        rows_out.append({
            "matcher": r["matcher"],
            "variant": r["variant"],
            "jac_mode": r["jac_mode"],
            "diff_step": fval(r["diff_step"]),
            "fixed_gate_mode": ival(r["fixed_gate_mode"]),
            "fixed_active_set_from_A": ival(r["fixed_active_set_from_A"]),
            "max_nfev": ival(r["max_nfev"]),
            "init_dt_norm_m": fval(r["dt_norm_m"]),
            "init_dR_deg": fval(r["dR_deg"]),
            "init_max_abs_diff": fval(r["max_abs_diff"]),
            "active_set_diff_count_it0": ival(r["active_set_diff_count_it0"]),
            "active_set_diff_count_it1": ival(r["active_set_diff_count_it1"]),
            "gate_border_diff": ival(r["gate_border_diff"]),
            "oob_diff": ival(r["oob_diff"]),
            "bilinear_cell_diff": ival(r["bilinear_cell_diff"]),
            "nearest_edge_diff": ival(r["nearest_edge_diff"]),
            "jac_max_diff": fval(r["jac_max_diff"]),
            "grad_diff_norm": fval(r["grad_diff_norm"]),
            "first_diverged_iter": ival(r["first_diverged_iter"]),
            "first_diverged_eval_idx": ival(r["first_diverged_eval_idx"]),
            "first_diverged_eval_idx_xi": ival(r["first_diverged_eval_idx_xi"]),
            "eval0_cost_abs_diff": fval(r["eval0_cost_abs_diff"]),
            "nfev_A": ival(r["nfev_A"]),
            "nfev_B": ival(r["nfev_B"]),
            "cost_before_A": fval(r["cost_before_A"]),
            "cost_before_B": fval(r["cost_before_B"]),
            "cost_after_A": fval(r["cost_after_A"]),
            "cost_after_B": fval(r["cost_after_B"]),
            "final_dt_t_cm_A": fval(r["final_dt_t_cm_A"]),
            "final_dt_t_cm_B": fval(r["final_dt_t_cm_B"]),
            "final_dt_r_deg_A": fval(r["final_dt_r_deg_A"]),
            "final_dt_r_deg_B": fval(r["final_dt_r_deg_B"]),
            "final_pose_diff_t_cm": fval(r["final_pose_diff_t_cm"]),
            "final_pose_diff_r_deg": fval(r["final_pose_diff_r_deg"]),
            "final_pose_max_abs_diff": fval(r["final_pose_max_abs_diff"]),
            "status_A": ival(r["status_A"]),
            "status_B": ival(r["status_B"]),
            "opt_ok_A": ival(r["opt_ok_A"]),
            "opt_ok_B": ival(r["opt_ok_B"]),
        })

    by_variant_matcher: Dict[str, Dict[str, Any]] = {}
    variants_order = [
        "baseline_default",
        "repeat_identical_init",
        "fixed_active_set_from_A",
        "fixed_gate_mode",
        "central_fd_3pt",
        "central_fd_3pt_1e-6",
        "analytic_jacobian",
        "max_nfev_100",
    ]
    for v in variants_order:
        by_variant_matcher[v] = {
            r["matcher"]: r for r in rows_out if r["variant"] == v
        }

    m3_diff_t_all = {r["variant"]: r["final_pose_diff_t_cm"] for r in rows_out if r["matcher"] == "M3_FINITE_PATCH"}
    m0_diff_t_all = {r["variant"]: r["final_pose_diff_t_cm"] for r in rows_out if r["matcher"] == "M0_LEGACY"}

    return {
        "n_rows": len(rows_out),
        "variants_order": variants_order,
        "summary_m3_final_pose_diff_t_cm": m3_diff_t_all,
        "summary_m0_final_pose_diff_t_cm": m0_diff_t_all,
        "by_variant": by_variant_matcher,
        "rows": rows_out,
    }


def analyze_hard_discard(
    hd_rows: List[Dict[str, str]],
    nat_pool: Dict[str, Any],
) -> Dict[str, Any]:
    normal_rows = [r for r in hd_rows if r["row_kind"] == "normal_baseline"]
    failure_rows = [r for r in hd_rows if r["row_kind"] == "failure"]

    # Deduplicate failure runs by (seq, source, variant, fp)
    failures_by_run: Dict[Tuple[str, str, str, str], List[Dict[str, str]]] = collections.defaultdict(list)
    for r in failure_rows:
        failures_by_run[(r["seq"], r["source"], r["variant"], r["fp"])].append(r)

    unique_failures = []
    outcome_counts_unique = collections.Counter()
    fiter_counts_unique = collections.Counter()
    for key, grp in sorted(failures_by_run.items()):
        seq, source, variant, fp = key
        grp_sorted = sorted(grp, key=lambda x: int(x["outer_iter"]))
        outcome = grp_sorted[0]["nfev_100_outcome"]
        fiter = grp_sorted[0]["failing_iter"]
        outcome_counts_unique[outcome] += 1
        fiter_counts_unique[fiter] += 1
        unique_failures.append({
            "seq": seq,
            "source": source,
            "variant": variant,
            "fp": fp,
            "failing_iter": fiter,
            "c3_t_cm": fval(grp_sorted[0]["c3_t_cm"]),
            "c3_r_deg": fval(grp_sorted[0]["c3_r_deg"]),
            "returned_pose_stage": grp_sorted[0]["returned_pose_stage"],
            "nfev_45_status": ival(grp_sorted[0]["nfev_45_status"]),
            "nfev_45_t_cm": fval(grp_sorted[0]["nfev_45_t_cm"]),
            "nfev_45_r_deg": fval(grp_sorted[0]["nfev_45_r_deg"]),
            "nfev_45_prop_t_cm": fval(grp_sorted[0]["nfev_45_prop_t_cm"]),
            "nfev_45_prop_r_deg": fval(grp_sorted[0]["nfev_45_prop_r_deg"]),
            "nfev_100_status": ival(grp_sorted[0]["nfev_100_status"]),
            "nfev_100_nfev": ival(grp_sorted[0]["nfev_100_nfev"]),
            "nfev_100_t_cm": fval(grp_sorted[0]["nfev_100_t_cm"]),
            "nfev_100_r_deg": fval(grp_sorted[0]["nfev_100_r_deg"]),
            "nfev_100_d_t_cm_vs_45": fval(grp_sorted[0]["nfev_100_d_t_cm_vs_45"]),
            "nfev_100_d_r_deg_vs_45": fval(grp_sorted[0]["nfev_100_d_r_deg_vs_45"]),
            "nfev_100_outcome": outcome,
            "iters": [
                {
                    "outer_iter": ival(r["outer_iter"]),
                    "cost_before": fval(r["cost_before"]),
                    "prop_cost_after": fval(r["prop_cost_after"]),
                    "cost_drop_prop": fval(r["cost_drop_prop"]),
                    "did_reduce_cost": ival(r["did_reduce_cost"]),
                    "nfev_45_iter_status": ival(r["nfev_45_iter_status"]),
                    "nfev_45_iter_nfev": ival(r["nfev_45_iter_nfev"]),
                }
                for r in grp_sorted
            ],
        })

    # Natural pool summary + overlap check with All-11 baseline
    runs = nat_pool["runs"]
    all11_overlap_in_nat_pool = [
        r["seq"] for r in runs if r["primary_variant"] == "M0_LEGACY_R0_BASELINE"
    ]
    nat_hard_discards = [r for r in runs if r["any_hard_discard"]]
    n_it0_status0 = sum(1 for r in runs if r["it0_status"] == 0)
    n_it1_status0 = sum(1 for r in runs if r["it1_status"] == 0)
    n_both_status0 = sum(1 for r in runs if r["it0_status"] == 0 and r["it1_status"] == 0)
    n_it1_only_status0 = sum(1 for r in runs if r["it0_status"] != 0 and r["it1_status"] == 0)

    # Breakdown by (source, tr_class) and (seq, hard_discard)
    hd_by_seq = collections.Counter(r["seq"] for r in nat_hard_discards)
    hd_by_source = collections.Counter(r["primary_source"] for r in nat_hard_discards)

    # Count total natural runs by source (counting provenance entries too!)
    prov_source_counts = collections.Counter()
    for r in runs:
        for p in r["provenance"]:
            prov_source_counts[p.split(":")[0]] += 1

    normal_outcomes = collections.Counter(r["nfev_100_outcome"] for r in normal_rows)
    normal_status0 = sum(1 for r in normal_rows if int(r["any_iter_failed"]) == 1)

    # Note: EXP-112 All-11 baseline uses same M0_LEGACY_R0_BASELINE on 00-10 as EXP-111 (11 seqs + 1 extra Seq04? check)
    return {
        "hard_discard_csv_rows": len(hd_rows),
        "all11_baseline_in_csv": {
            "n_runs": len(normal_rows),
            "n_any_hard_discard": normal_status0,
            "nfev_100_outcome_counts": dict(sorted(normal_outcomes.items())),
        },
        "natural_pool_summary": {
            "config_hash": nat_pool.get("config_hash"),
            "n_unique_xc3": nat_pool["n_unique_xc3"],
            "counts_by_primary_source": nat_pool["counts_by_source"],
            "provenance_entry_counts_by_source": dict(sorted(prov_source_counts.items())),
            "counts_by_seq": nat_pool["counts_by_seq"],
            "counts_by_tr_class": nat_pool["counts_by_tr_class"],
            "it0_status_counts": nat_pool["it0_status_counts"],
            "it1_status_counts": nat_pool["it1_status_counts"],
            "n_any_hard_discard": nat_pool["n_any_hard_discard"],
            "n_it0_hard_discard": nat_pool["n_it0_hard_discard"],
            "n_it1_only_hard_discard": nat_pool["n_it1_only_hard_discard"],
            "n_both_it0_it1_status0": n_both_status0,
            "n_it0_status0": n_it0_status0,
            "n_it1_status0": n_it1_status0,
            "n_it1_only_status0": n_it1_only_status0,
            "hard_discard_by_seq": dict(sorted(hd_by_seq.items())),
            "hard_discard_by_primary_source": dict(sorted(hd_by_source.items())),
            "m0_legacy_r0_baseline_primary_variant_seqs": sorted(all11_overlap_in_nat_pool),
            "m0_legacy_r0_baseline_primary_variant_count": len(all11_overlap_in_nat_pool),
            "hard_discard_rate_pct": 100.0 * nat_pool["n_any_hard_discard"] / nat_pool["n_unique_xc3"],
        },
        "unique_failure_runs_count": len(unique_failures),
        "failure_iter_rows_count": len(failure_rows),
        "failure_iter_did_reduce_cost_count": sum(1 for r in failure_rows if r["did_reduce_cost"] == "1"),
        "failure_failing_iter_counts": dict(sorted(fiter_counts_unique.items())),
        "failure_nfev_100_outcome_counts_unique": dict(sorted(outcome_counts_unique.items())),
        "failure_nfev_100_outcome_counts_all_csv_rows": dict(
            sorted(collections.Counter(r["nfev_100_outcome"] for r in failure_rows).items())
        ),
        "unique_failures": unique_failures,
        "all_11_baseline_nfev_check": [
            {
                "seq": r["seq"],
                "nfev_45_status": ival(r["nfev_45_status"]),
                "nfev_45_it0_status": ival(r["nfev_45_it0_status"]),
                "nfev_45_it1_status": ival(r["nfev_45_it1_status"]),
                "nfev_45_it0_nfev": ival(r["nfev_45_it0_nfev"]),
                "nfev_45_it1_nfev": ival(r["nfev_45_it1_nfev"]),
                "nfev_100_status": ival(r["nfev_100_status"]),
                "nfev_100_d_t_cm_vs_45": fval(r["nfev_100_d_t_cm_vs_45"]),
                "nfev_100_outcome": r["nfev_100_outcome"],
            }
            for r in normal_rows
        ],
    }


def build_questions_and_decisions(
    t3: Dict[str, Any],
    jac: Dict[str, Any],
    obs: Dict[str, Any],
    gt: Dict[str, Any],
    prof: Dict[str, Any],
    s02: Dict[str, Any],
    s04: Dict[str, Any],
    hd: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    sm_c3 = t3["subset_summaries"]["All_11"]["C3"]
    sm_it0 = t3["subset_summaries"]["All_11"]["DT_it0"]
    sm_it1 = t3["subset_summaries"]["All_11"]["DT_it1"]
    fg = gt["by_support_mode"]["fixed_gt"]
    fc = gt["by_support_mode"]["fixed_c3"]
    dyn = gt["by_support_mode"]["dynamic"]
    jac_comb_s = jac["summary"]["combined"]["smooth_interior"]
    jac_comb_all = jac["summary"]["combined"]["all"]
    sp_an_fwd = jac["runtime_speedups_subset_all"]["analytic_bilinear_vs_forward_2pt_1e-4"]
    sp_an_c3 = jac["runtime_speedups_subset_all"]["analytic_bilinear_vs_central_3pt_1e-4"]

    obs0 = obs["summary_by_iter"]["it0"]
    obs1 = obs["summary_by_iter"]["it1"]
    nat = hd["natural_pool_summary"]

    s02_fix_c3 = next(c for c in s02["fixed_support_checks"] if c["group_id"] == "fixed_support_c3_active")
    s02_gt_own = next(c for c in s02["fixed_support_checks"] if c["group_id"] == "x_gt_own_active")
    s02_gt_froz = next(c for c in s02["fixed_support_checks"] if c["group_id"] == "x_gt_frozen_c3_active")
    s02_top_lofo = s02["lofo_frames_sorted_by_abs_dty"][0]

    # Seq 04 key rows
    m3_base = s04["by_variant"]["baseline_default"]["M3_FINITE_PATCH"]
    m3_rep = s04["by_variant"]["repeat_identical_init"]["M3_FINITE_PATCH"]
    m3_fixa = s04["by_variant"]["fixed_active_set_from_A"]["M3_FINITE_PATCH"]
    m3_fixg = s04["by_variant"]["fixed_gate_mode"]["M3_FINITE_PATCH"]
    m3_c3 = s04["by_variant"]["central_fd_3pt"]["M3_FINITE_PATCH"]
    m3_c6 = s04["by_variant"]["central_fd_3pt_1e-6"]["M3_FINITE_PATCH"]
    m3_an = s04["by_variant"]["analytic_jacobian"]["M3_FINITE_PATCH"]
    m0_base = s04["by_variant"]["baseline_default"]["M0_LEGACY"]
    m0_an = s04["by_variant"]["analytic_jacobian"]["M0_LEGACY"]

    # Profile highlights
    s02_ty_gt = [c for c in prof["focus_seq02_ty"] if c["anchor"] == "X_GT"]
    s04_rot_gt = [c for c in prof["focus_seq04_rot"] if c["anchor"] == "X_GT"]
    s01_wt_gt = [c for c in prof["focus_seq01_weak_t_and_t"] if c["axis"] == "weak_t_eigvec" and c["anchor"] == "X_GT"]

    questions = {
        "Q7_outer_iter_dynamics_it0_vs_it1": {
            "question": "Does outer iteration 1 improve or degrade calibration relative to iteration 0?",
            "answer": (
                f"Iteration 0 delivers nearly all of the translation gain and peaks on Joint pass rate: "
                f"C3 ({sm_c3['mean_t_cm']:.4f} cm, {sm_c3['mean_r_deg']:.4f} deg, Joint {sm_c3['joint_ok_csv_count']}/11) "
                f"-> DT_it0 ({sm_it0['mean_t_cm']:.4f} cm, {sm_it0['mean_r_deg']:.4f} deg, Joint {sm_it0['joint_ok_csv_count']}/11) "
                f"-> DT_it1 ({sm_it1['mean_t_cm']:.4f} cm, {sm_it1['mean_r_deg']:.4f} deg, Joint {sm_it1['joint_ok_csv_count']}/11). "
                f"DT_it1 changes Mean T by only {t3['dt_it0_vs_dt_it1_comparison']['delta_it1_minus_it0']['mean_t_cm']:+.4f} cm "
                f"while worsening Mean R by {t3['dt_it0_vs_dt_it1_comparison']['delta_it1_minus_it0']['mean_r_deg']:+.4f} deg "
                f"and losing Joint pass on seqs {t3['dt_it0_vs_dt_it1_comparison']['it1_joint_lost_seqs']} (0 gained)."
            ),
        },
        "Q8_jacobian_accuracy_and_speed": {
            "question": "How accurate and fast is analytic_bilinear vs active forward_2pt_1e-4, central_3pt, and edge_normal_approx?",
            "answer": (
                f"On smooth_interior (combined X_C3 & X_DT, 22 rows): forward_2pt_1e-4 has median abs_err "
                f"{jac_comb_s['forward_2pt_1e-4']['abs_err_med']['median']:.3e}, p95 {jac_comb_s['forward_2pt_1e-4']['abs_err_p95']['median']:.3f}, "
                f"max {jac_comb_s['forward_2pt_1e-4']['abs_err_max']['max']:.1f}, grad_dir_cos med {jac_comb_s['forward_2pt_1e-4']['grad_dir_cos']['median']:.6f}, "
                f"gn_step_dir_cos med {jac_comb_s['forward_2pt_1e-4']['gn_step_dir_cos']['median']:.6f} "
                f"(min {jac_comb_s['forward_2pt_1e-4']['gn_step_dir_cos']['min']:.6f}). "
                f"central_3pt_1e-4 improves smooth_interior median abs_err to {jac_comb_s['central_3pt_1e-4']['abs_err_med']['median']:.3e} "
                f"(gn_step_dir_cos med {jac_comb_s['central_3pt_1e-4']['gn_step_dir_cos']['median']:.6f}) but is slower. "
                f"edge_normal_approx has poor agreement (grad_dir_cos med {jac_comb_s['edge_normal_approx']['grad_dir_cos']['median']:.4f}, "
                f"gn_step_dir_cos med {jac_comb_s['edge_normal_approx']['gn_step_dir_cos']['median']:.4f}). "
                f"analytic_bilinear is {sp_an_fwd['ratio_of_medians']:.2f}x faster than forward_2pt_1e-4 "
                f"({sp_an_fwd['median_eval_ms_fast']:.2f} ms vs {sp_an_fwd['median_eval_ms_ref']:.2f} ms) "
                f"and {sp_an_c3['ratio_of_medians']:.2f}x faster than central_3pt_1e-4."
            ),
        },
        "Q9_observability_conditioning": {
            "question": "Is DT6 rank-deficient or ill-conditioned, and do Schur blocks explain translation/rotation error?",
            "answer": (
                f"H = J^T W J (IRLS GN PSD, NOT exact Hessian) has eff_rank_tol=6 on all 22 (seq, iter) entries, "
                f"with well-conditioned decoupled blocks: at it0, med cond_t|R={obs0['cond_t_given_R']['median']:.2f} "
                f"(max {obs0['cond_t_given_R']['max']:.2f}), med cond_R|t={obs0['cond_R_given_t']['median']:.2f}, "
                f"med coupling_ratio={obs0['coupling_ratio']['median']:.3f}, med schur_t_retention={obs0['schur_t_retention']['median']:.3f}. "
                f"However, actual TRF steps are substantially larger/rotated relative to a single GN step on it0 "
                f"(med cos_gn_vs_prop_t={obs0['cos_gn_vs_prop_t']['median']:.3f}, med trf/gn_t={obs0['trf_to_gn_t_ratio']['median']:.2f}x)."
            ),
        },
        "Q10_objective_bias_at_gt": {
            "question": "Is DT6 stuck in a suboptimal local minimum, or does the DT objective itself prefer X_DT over X_GT?",
            "answer": (
                f"The DT objective systematically prefers X_DT over X_GT: E_DT < E_GT on "
                f"{fg['count_E_DT_lt_E_GT']}/11 sequences under fixed_gt support (med dE={fg['dE_DT_minus_GT']['median']:.6f}) "
                f"and {fc['count_E_DT_lt_E_GT']}/11 sequences under fixed_c3 support (med dE={fc['dE_DT_minus_GT']['median']:.6f}). "
                f"The GN bias direction -H^-1 g_GT aligns positively with actual X_DT - X_GT on "
                f"{fg['count_cos_bias_vs_actual_R_pos']}/11 in rotation (med cos={fg['cos_bias_vs_actual_R']['median']:.3f}) and "
                f"{fg['count_cos_bias_vs_actual_t_pos']}/11 in translation (med cos={fg['cos_bias_vs_actual_t']['median']:.3f}) under fixed_gt. "
                f"Under dynamic support (non-comparable active sets), E_DT < E_GT on {dyn['count_E_DT_lt_E_GT']}/11."
            ),
        },
        "Q11_profile_vs_slice_geometry": {
            "question": "Do 5-DOF profile likelihood curves reveal flat valleys or off-GT minima around X_GT and X_DT?",
            "answer": (
                f"All {prof['profile_5dof_verification']['profile_le_slice_count']}/{prof['profile_5dof_verification']['n_rows']} "
                f"profile_5dof rows satisfy E_profile <= E_slice (0 fallbacks). "
                f"Selected curves around X_GT: Seq 02 ty minima = {[(c['profile_type'], c['min_delta_val'], round(c['cost_gap_at_0'], 6)) for c in s02_ty_gt]}; "
                f"Seq 04 rot minima = {[(c['axis'], c['profile_type'], c['min_delta_val'], round(c['cost_gap_at_0'], 6)) for c in s04_rot_gt]}; "
                f"Seq 01 weak_t_eigvec minima = {[(c['profile_type'], c['min_delta_val'], round(c['cost_gap_at_0'], 6)) for c in s01_wt_gt]}."
            ),
        },
        "Q12_seq02_ty_mechanism": {
            "question": "What drives Seq 02's +5.47 cm ty overshoot and +0.20 deg rotation regression?",
            "answer": (
                f"Seq 02 exhibits an outer-iter sign-crossing overshoot: ty goes -3.88 -> +1.79 -> +5.47 cm and "
                f"rx goes -0.192 -> +0.048 -> +0.170 deg (Joint 0->1 at it0, then 1->0 at it1). "
                f"Dynamic re-matching accounts for nearly all of the it1 jump: {s02_fix_c3['notes_raw']} "
                f"(it1 actual dty={s02['outer_iter_trace']['it1']['d_ty_cm_vs_before']:+.4f} cm vs dyn_minus_fix={s02_fix_c3['notes_parsed'].get('dyn_minus_fix_dty_cm')}). "
                f"In GT-free nonlinear LOFO (10 frames), the single largest shift comes from {s02_top_lofo['group_id']} "
                f"(actual_lofo_dty={s02_top_lofo['actual_lofo_dty_cm']:+.4f} cm, linear pred={s02_top_lofo['linear_influence_y_cm']:+.4f} cm, "
                f"ratio={s02_top_lofo['pred_vs_actual_ratio']:.4f}, DT error drops to {s02_top_lofo['actual_lofo_dt_error_cm']:.4f} cm). "
                f"Even at X_GT, g_y remains negative ({s02_gt_own['g_y']:+.5f} own active, {s02_gt_froz['g_y']:+.5f} frozen C3), "
                f"indicating persistent upward/vertical residual bias (diag/upper-half dominant)."
            ),
        },
        "Q13_seq04_instability_cause": {
            "question": "What triggers Seq 04's tiny-perturbation instability (especially under M3_FINITE_PATCH)?",
            "answer": (
                f"Exact identical init is bit-deterministic (M3 diff=0.0 cm). Under baseline_default tiny init perturbation "
                f"(dt={m3_base['init_dt_norm_m']:.2e} m), M3_FINITE_PATCH diverges by {m3_base['final_pose_diff_t_cm']:.2f} cm / "
                f"{m3_base['final_pose_diff_r_deg']:.3f} deg (43.04 vs 61.35 cm, wrong basin), vs M0_LEGACY {m0_base['final_pose_diff_t_cm']:.4f} cm / "
                f"{m0_base['final_pose_diff_r_deg']:.2e} deg. Fixing active set or gate mode does NOT eliminate M3 divergence "
                f"(both {m3_fixa['final_pose_diff_t_cm']:.2f} cm / {m3_fixa['final_pose_diff_r_deg']:.3f} deg). "
                f"First divergence occurs at iter 0, eval 0, xi=8 (FD Jacobian evaluation!). "
                f"central_fd_3pt (1e-4) slashes M3 divergence to {m3_c3['final_pose_diff_t_cm']:.4f} cm / {m3_c3['final_pose_diff_r_deg']:.5f} deg "
                f"(M0={m0_c3_val(s04):.4f} cm). "
                f"Both central_fd_3pt_1e-6 (M3={m3_c6['final_pose_diff_t_cm']:.2e} cm, M0={s04['by_variant']['central_fd_3pt_1e-6']['M0_LEGACY']['final_pose_diff_t_cm']:.2e} cm, 0.0 deg) "
                f"and analytic_jacobian (M3={m3_an['final_pose_diff_t_cm']:.2e} cm, M0={m0_an['final_pose_diff_t_cm']:.2e} cm, 0.0 deg) "
                f"completely eliminate tiny-perturbation run-to-run divergence. However, M3 still converges to the wrong basin "
                f"({m3_an['final_dt_t_cm_A']:.2f} cm / {m3_an['final_dt_r_deg_A']:.3f} deg analytic; "
                f"{m3_c6['final_dt_t_cm_A']:.2f} cm / {m3_c6['final_dt_r_deg_A']:.3f} deg central 1e-6) vs M0 "
                f"({m0_an['final_dt_t_cm_A']:.2f} cm analytic)."
            ),
        },
        "Q14_hard_discard_frequency_and_impact": {
            "question": "How frequent is status=0 hard discard across all natural runs, and is raising max_nfev safe?",
            "answer": (
                f"On All-11 baseline: 0/11 hard discards (all 11 unchanged with max_nfev=100). "
                f"Across all {nat['n_unique_xc3']} unique natural X_C3 runs (EXP-109/110/111): "
                f"{nat['n_any_hard_discard']}/{nat['n_unique_xc3']} ({nat['hard_discard_rate_pct']:.2f}%) hit status=0 "
                f"— ALL {nat['n_any_hard_discard']} on Seq 04 (EXP-109: 1, EXP-111: 3), ALL failing both it0 and it1 "
                f"(0 it1-only failures), and ALL {hd['failure_iter_did_reduce_cost_count']}/{hd['failure_iter_rows_count']} "
                f"discarded steps had did_reduce_cost=1. "
                f"Raising max_nfev=100 is UNSAFE blindly: of the 4 unique failure runs, 1 improved (EXP-109 A2_PCA -> 1.63 cm) "
                f"but 3 worsened into a wrong basin (~61.4 cm, ~0.72 deg)."
            ),
        },
        "Q15_why_r_loss_and_m3_failed_earlier": {
            "question": "Why did changing the robust loss (R0-R4) or matcher (M3) fail to fix DT6?",
            "answer": (
                "Because the core failure is objective bias toward X_DT on 11/11 sequences (both fixed_gt and fixed_c3 supports) "
                "plus outer-iter dynamic re-matching drift (Seq 02 it1) and multi-basin instability (Seq 04). "
                "Re-weighting residuals with another symmetric robust loss leaves the biased edge-to-DT alignment minimum intact, "
                "while finite-patch matching (M3) worsens basin instability on Seq 04 (20.04 cm divergence under 4.4 nm perturbation)."
            ),
        },
        "Q16_single_highest_leverage_next_step": {
            "question": "Based strictly on EXP-112 evidence, what is the strongest single next hypothesis for EXP-113?",
            "answer": (
                "Decouple and audit the bias source + outer-iteration stopping/re-matching rule FIRST as a clean diagnostic/ablation: "
                "specifically, test (1) stopping at DT_it0 / damped outer re-matching (since DT_it0 already hits 8/11 Joint, "
                "3.1606 cm, 0.1572 deg vs DT_it1 6/11, 3.1181 cm, 0.1821 deg, and Seq 02's entire +3.69 cm it1 overshoot comes "
                "from dynamic re-matching), paired with (2) inspecting Seq 02 frame f21_fid004234 / objective-bias sources "
                "rather than blind solver tweaks (max_nfev=100 worsens 3/4 hard discards; analytic_bilinear gives speedup but "
                "does not fix the 11/11 objective bias)."
            ),
        },
    }

    # Candidate Decision A-J Matrix (strictly grounded in measured EXP-112 numbers)
    decision_matrix = [
        {
            "id": "A",
            "candidate": "Status quo / keep DT6 (M0_LEGACY_R0_BASELINE) as-is",
            "targets": "Baseline reference",
            "evidence_for": f"0/11 hard discards on All-11; exact 0.0 regression; 3.1181 cm / 0.1821 deg / 6/11 Joint.",
            "evidence_against": f"E_DT < E_GT on 11/11 (fixed_gt & fixed_c3); loses 2 Joint passes in it1 (8/11 -> 6/11); 4/148 (2.70%) Seq 04 hard discards.",
            "risk": "Low",
            "verdict": "Control only",
        },
        {
            "id": "B",
            "candidate": "Analytic bilinear Jacobian (drop-in replacement for forward_2pt_1e-4)",
            "targets": "Runtime, FD noise & kink artifacts",
            "evidence_for": (
                f"{sp_an_fwd['ratio_of_medians']:.2f}x faster Jacobian eval than forward_2pt_1e-4 "
                f"({sp_an_fwd['median_eval_ms_fast']:.2f} vs {sp_an_fwd['median_eval_ms_ref']:.2f} ms); "
                f"eliminates FD step-size noise, kink distortion, AND Seq 04 run-to-run divergence "
                f"(M3 diff={m3_an['final_pose_diff_t_cm']:.2e} cm, M0 diff={m0_an['final_pose_diff_t_cm']:.2e} cm, 0.0 deg)."
            ),
            "evidence_against": (
                f"Does NOT fix 11/11 objective bias (E_DT < E_GT unchanged) and does NOT prevent M3 from converging "
                f"to the wrong basin on Seq 04 ({m3_an['final_dt_t_cm_A']:.2f} cm / {m3_an['final_dt_r_deg_A']:.3f} deg)."
            ),
            "risk": "Low (engineering win, not accuracy fix)",
            "verdict": "Good engineering hygiene, NOT primary accuracy fix",
        },
        {
            "id": "C",
            "candidate": "Central FD 3-point (diff_step=1e-4)",
            "targets": "FD Jacobian accuracy & Seq 04 stability",
            "evidence_for": (
                f"Cuts smooth_interior median abs_err vs forward_2pt_1e-4 "
                f"({jac_comb_s['central_3pt_1e-4']['abs_err_med']['median']:.2e} vs {jac_comb_s['forward_2pt_1e-4']['abs_err_med']['median']:.2e}); "
                f"slashes Seq 04 M3 divergence {m3_base['final_pose_diff_t_cm']:.2f} -> {m3_c3['final_pose_diff_t_cm']:.4f} cm."
            ),
            "evidence_against": (
                f"Slower than forward_2pt_1e-4 ({sp_an_c3['median_eval_ms_ref']/sp_an_fwd['median_eval_ms_ref']:.2f}x) and "
                f"{sp_an_c3['ratio_of_medians']:.2f}x slower than analytic_bilinear; M0 Seq 04 diff rises {m0_base['final_pose_diff_t_cm']:.4f} -> {m0_c3_val(s04):.4f} cm."
            ),
            "risk": "Low-Medium",
            "verdict": "Inferior to analytic_bilinear (B) for speed and exactness",
        },
        {
            "id": "D",
            "candidate": "Edge-normal approximate Jacobian",
            "targets": "Jacobian speed",
            "evidence_for": f"Fastest eval ({jac['runtime_speedups_subset_all']['edge_normal_approx_vs_forward_2pt_1e-4']['median_eval_ms_fast']:.2f} ms).",
            "evidence_against": (
                f"Severe gradient & GN-step direction mismatch (smooth_interior grad_dir_cos med "
                f"{jac_comb_s['edge_normal_approx']['grad_dir_cos']['median']:.4f}, gn_step_dir_cos med "
                f"{jac_comb_s['edge_normal_approx']['gn_step_dir_cos']['median']:.4f})."
            ),
            "risk": "High",
            "verdict": "REJECT",
        },
        {
            "id": "E",
            "candidate": "Raise max_nfev (45 -> 100) to recover status=0 hard discards",
            "targets": "Hard-discard rate (4/148)",
            "evidence_for": "Recovers 1/4 unique failure runs (EXP-109 A2_PCA -> 1.63 cm); 0/11 impact on clean All-11 baseline.",
            "evidence_against": (
                "Worsens 3/4 unique failure runs into a wrong basin (~61.4 cm, ~0.72 deg; EXP-111 R3/R4/M3_R1). "
                "Does not address All-11 DT6 error at all."
            ),
            "risk": "High (wrong-basin attraction)",
            "verdict": "REJECT as standalone fix",
        },
        {
            "id": "F",
            "candidate": "Outer-iteration control: stop at it0 / freeze or damp active-set re-matching",
            "targets": "it1 rotation regression & Seq 02 dynamic overshoot",
            "evidence_for": (
                f"DT_it0 achieves {sm_it0['mean_t_cm']:.4f} cm / {sm_it0['mean_r_deg']:.4f} deg / {sm_it0['joint_ok_csv_count']}/11 Joint "
                f"(vs DT_it1 {sm_it1['mean_t_cm']:.4f} cm / {sm_it1['mean_r_deg']:.4f} deg / {sm_it1['joint_ok_csv_count']}/11 Joint). "
                f"On Seq 02, dynamic re-matching accounts for dyn_minus_fix_dty={s02_fix_c3['notes_parsed'].get('dyn_minus_fix_dty_cm')} cm "
                f"(vs it1 dty={s02['outer_iter_trace']['it1']['d_ty_cm_vs_before']:+.4f} cm)."
            ),
            "evidence_against": (
                "Does not remove the underlying fixed-support bias at X_GT (11/11 E_DT < E_GT) or Seq 01/04 it0 residuals; "
                "stopping at it0 leaves Seq 00/03/04/06/07/09 slightly further from final T (-0.04 cm mean net across 11)."
            ),
            "risk": "Low (risk of under-refining large C3 errors if completely uncalibrated; must validate on held-out seqs)",
            "verdict": "STRONGEST low-risk EXP-113 ablation candidate (test fixed-support & early-stop/damped outer loop)",
        },
        {
            "id": "G",
            "candidate": "Frame/group consistency filtering or robust frame-level reweighting (e.g., LOFO / cross-frame consensus)",
            "targets": "Objective bias & single-frame leverage (Seq 02 f21)",
            "evidence_for": (
                f"On Seq 02, single frame {s02_top_lofo['group_id']} shifts DT ty by {s02_top_lofo['actual_lofo_dty_cm']:+.4f} cm "
                f"(nonlinear LOFO >> linear prediction ratio={s02_top_lofo['pred_vs_actual_ratio']:.4f}); "
                f"E_DT < E_GT on 11/11 indicates systematic correspondence/alignment bias."
            ),
            "evidence_against": (
                "Only tested on Seq 02 (dev set); no guarantee a single outlier frame explains the other 10 sequences' bias "
                "(could be systemic LiDAR-edge/image-edge offset or edge extraction geometry)."
            ),
            "risk": "Medium (overfitting risk if tuned to Seq 02 f21)",
            "verdict": "Promising follow-up after understanding systemic 11/11 bias mechanism",
        },
        {
            "id": "H",
            "candidate": "Rotation/translation decoupling or regularized/damped GN step",
            "targets": "Conditioning / T-R trade-off / overshoot",
            "evidence_for": (
                f"T/R trade-off class B occurs on 6/11 seqs overall; it0->it1 loses 2 Joint passes due to rotation creep "
                f"({obs0['cos_gn_vs_prop_R']['median']:.3f} med cos_gn_vs_prop_R)."
            ),
            "evidence_against": (
                f"Decoupled Schur blocks are ALREADY well-conditioned (it0 med cond_t|R={obs0['cond_t_given_R']['median']:.2f}, "
                f"cond_R|t={obs0['cond_R_given_t']['median']:.2f}, eff_rank_tol=6 on 22/22). "
                "Damping alone converges toward the same biased minimum (E_DT < E_GT on 11/11)."
            ),
            "risk": "Low-Medium",
            "verdict": "Secondary; only treats symptom of biased objective",
        },
        {
            "id": "I",
            "candidate": "Accept-if-cost-reduced fallback (instead of discarding status=0) with guard",
            "targets": "Hard-discard rate (4/148)",
            "evidence_for": (
                f"All {hd['failure_iter_did_reduce_cost_count']}/{hd['failure_iter_rows_count']} discarded failure steps reduced cost "
                "(did_reduce_cost=1); safer than max_nfev=100 which ran to wrong basin (~61.4 cm) on 3/4."
            ),
            "evidence_against": (
                "Still unverified whether the partial step at nfev=45 improves GT on those 3 EXP-111 runs "
                "(their prop_t_cm at nfev=45 is already ~46.4 cm on Seq 04)."
            ),
            "risk": "Medium",
            "verdict": "Minor edge-case safeguard; NOT primary EXP-113 focus",
        },
        {
            "id": "J",
            "candidate": "Fix upstream objective bias (edge representation / matching geometry / non-DT term)",
            "targets": "Root cause: 11/11 E_DT < E_GT",
            "evidence_for": (
                f"11/11 sequences have E_DT < E_GT on BOTH fixed_gt and fixed_c3 supports; "
                f"GN bias direction at X_GT points directly toward X_DT - X_GT "
                f"(med cos R={fg['cos_bias_vs_actual_R']['median']:.3f}, med cos t={fg['cos_bias_vs_actual_t']['median']:.3f})."
            ),
            "evidence_against": (
                "Requires cross-referencing correspondence/edge-extraction diagnostics (beyond pure optimizer/calibration tables) "
                "before locking a specific objective change; highest design scope."
            ),
            "risk": "Medium (design scope, must validate on held-out sequences)",
            "verdict": "ROOT-CAUSE direction; pair with (F) ablation & (B) analytic Jacobian in EXP-113 roadmap",
        },
    ]

    recommendation = {
        "primary_recommendation_for_exp113": "F (outer-iteration control / fixed-support ablation) paired with J (root-cause bias attribution across all 11 seqs)",
        "engineering_companion": "B (analytic_bilinear Jacobian for 3x+ faster exact derivatives without FD artifacts; explicitly NOT expected to fix bias alone)",
        "do_not_pursue": ["D (edge_normal_approx)", "E (blind max_nfev=100)"],
        "caveat": (
            "All 11 sequences are a development set. Any EXP-113 decision must lock hypotheses cleanly and validate "
            "out-of-sample before claiming general improvement."
        ),
        "rationale": (
            "EXP-112 rules out solver rank deficiency (eff_rank=6, well-conditioned Schur blocks) and rules out "
            "hard-discard as a baseline driver (0/11 on All-11; 4/148 total, all Seq 04). Instead, two concrete "
            "mechanisms dominate: (1) systematic objective bias (E_DT < E_GT on 11/11 fixed_gt & fixed_c3, "
            "g_GT direction aligned with X_DT - X_GT on 11/11 R and 10/11 t), and (2) outer-iteration dynamic "
            "re-matching drift (DT_it0 peaks at 8/11 Joint, 0.1572 deg; it1 loses 2 Joint passes and explains "
            "essentially all of Seq 02's +3.69 cm ty jump)."
        ),
    }

    return questions, decision_matrix, recommendation


def m0_c3_val(s04: Dict[str, Any]) -> float:
    return float(s04["by_variant"]["central_fd_3pt"]["M0_LEGACY"]["final_pose_diff_t_cm"])


def main() -> int:
    cal_rows = read_csv("calibration_per_seq.csv")
    trace_rows = read_csv("dt_iteration_trace.csv")
    jac_rows = read_csv("jacobian_validation.csv")
    obs_rows = read_csv("observability_analysis.csv")
    gt_rows = read_csv("gt_objective_analysis.csv")
    prof_rows = read_csv("objective_profile.csv")
    s02_rows = read_csv("seq02_ty_contribution.csv")
    s04_rows = read_csv("seq04_numerical_sensitivity.csv")
    hd_rows = read_csv("hard_discard_analysis.csv")
    nat_pool = read_json("natural_xc3_propagation_summary.json")

    input_counts = {
        "calibration_per_seq.csv": len(cal_rows),
        "dt_iteration_trace.csv": len(trace_rows),
        "jacobian_validation.csv": len(jac_rows),
        "observability_analysis.csv": len(obs_rows),
        "gt_objective_analysis.csv": len(gt_rows),
        "objective_profile.csv": len(prof_rows),
        "seq02_ty_contribution.csv": len(s02_rows),
        "seq04_numerical_sensitivity.csv": len(s04_rows),
        "hard_discard_analysis.csv": len(hd_rows),
        "natural_xc3_propagation_summary.json_runs": len(nat_pool["runs"]),
    }

    t3 = analyze_table3(cal_rows, trace_rows)
    jac = analyze_jacobian(jac_rows)
    obs = analyze_observability(obs_rows)
    gt = analyze_gt_objective(gt_rows)
    prof = analyze_objective_profile(prof_rows)
    s02 = analyze_seq02(s02_rows, cal_rows, trace_rows, obs_rows)
    s04 = analyze_seq04(s04_rows)
    hd = analyze_hard_discard(hd_rows, nat_pool)

    questions, decision_matrix, recommendation = build_questions_and_decisions(
        t3, jac, obs, gt, prof, s02, s04, hd
    )

    result = {
        "meta": {
            "experiment": "SPADE-EXP-112",
            "agent": "Analysis Agent B (Optimization, Calibration & Failure Mechanisms)",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "base_dir": BASE_DIR,
            "input_row_counts": input_counts,
            "dev_set_warning": "All 11 KITTI sequences (00-10) are a development set; no held-out split.",
        },
        "table3_calibration_and_stage_trace": t3,
        "jacobian_validation": jac,
        "table5_observability": obs,
        "table6_gt_objective_diagnosis": gt,
        "objective_profile_summary": prof,
        "table7_seq02_ty_bias": s02,
        "table8_seq04_numerical_instability": s04,
        "hard_discard_and_natural_pool": hd,
        "questions_q7_q16": questions,
        "decision_matrix_a_to_j": decision_matrix,
        "recommendation_exp113": recommendation,
    }

    assert_no_nan_inf(result)

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=False)

    print(f"OK: wrote {OUT_JSON} ({os.path.getsize(OUT_JSON)} bytes), zero NaNs/Infs.")
    print("Input row counts:", json.dumps(input_counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
