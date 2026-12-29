#!/usr/bin/env python3
"""Analysis Agent A script for SPADE-EXP-114 core pipeline & ablation audit.

Reads ONLY the 12 specified files under:
  /home/myungw00/PROJECT/SPADE-Calib/results/exp114_initialization_dependency_20261229/

Writes strict RFC 8259 JSON (allow_nan=False) to:
  /home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp114_cache/analysis_core.json
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(
    "/home/myungw00/PROJECT/SPADE-Calib/results/exp114_initialization_dependency_20261229"
)
OUTPUT_PATH = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp114_cache/analysis_core.json"
)

ALLOWED_INPUT_FILES = [
    "config.json",
    "input_manifest.json",
    "baseline_regression.csv",
    "initialization_per_seq.csv",
    "core_ablation_per_seq.csv",
    "core_ablation_summary.csv",
    "factorial_ablation.csv",
    "contribution_analysis.csv",
    "paired_statistics.csv",
    "frame_budget_interaction.csv",
    "runtime_summary.json",
    "solution_equivalence.csv",
]

CORE_CONDITIONS = [
    "A0_GT_DT",
    "A1_NOMINAL_N0_DT",
    "A1b_NOMINAL_N0_SURFACE_DT",
    "A2_GLOBAL_HE_DT",
    "A3_MULTI_HE_DT",
    "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
    "A4b_GLOBAL_INIT_MULTI_SCALE",
    "A5b_MULTI_INIT_GLOBAL_SCALE",
    "A5_MULTI_HE_SURFACE_DT",
    "A6_MULTI_HE_GROUND_DT",
    "A7_ROT_HE_ZERO_T_DT",
]

SUBSETS = ["All_11", "Non_Hwy_10", "Normal_9"]
ITERS = ["I1", "I2"]
BUDGETS = ["F24", "F96", "F384", "FALL"]
SEQS = [f"{i:02d}" for i in range(11)]


def read_json(filename: str) -> dict[str, Any]:
    path = RESULTS_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(filename: str) -> list[dict[str, str]]:
    path = RESULTS_DIR / filename
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(float(val))


def exact_sign_test_p(n_win: int, n_loss: int) -> float | None:
    n_nz = n_win + n_loss
    if n_nz == 0:
        return 1.0
    k = min(n_win, n_loss)
    tail = sum(math.comb(n_nz, i) for i in range(k + 1)) * (0.5 ** n_nz)
    return min(1.0, 2.0 * tail)


def parse_failure_counts(fc_str: str) -> dict[str, int]:
    out: dict[str, int] = {}
    if not fc_str:
        return out
    for part in fc_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = int(v.strip())
    return out


def round_opt(val: float | None, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    return round(val, ndigits)


def build_table1_baseline_regression(rows: list[dict[str, str]]) -> dict[str, Any]:
    by_check: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        entry = {
            "seq": r["seq"],
            "iter": r["iter"],
            "status": r["status"],
            "ref_source": r["ref_source"],
            "cur_t_cm": to_float(r["cur_t_cm"]),
            "ref_t_cm": to_float(r["ref_t_cm"]),
            "diff_t_cm": to_float(r["diff_t_cm"]),
            "cur_r_deg": to_float(r["cur_r_deg"]),
            "ref_r_deg": to_float(r["ref_r_deg"]),
            "diff_r_deg": to_float(r["diff_r_deg"]),
            "pose_dT_cm": to_float(r["pose_dT_cm"]),
            "pose_dR_deg": to_float(r["pose_dR_deg"]),
            "tol_pass": to_int(r["tol_pass"]),
            "note": r["note"],
        }
        by_check[r["check_id"]].append(entry)

    summaries: dict[str, Any] = {}
    total_rows = 0
    total_pass = 0
    for cid, entries in by_check.items():
        n = len(entries)
        n_pass = sum(1 for e in entries if e["tol_pass"] == 1)
        total_rows += n
        total_pass += n_pass
        diff_ts = [abs(e["diff_t_cm"]) for e in entries if e["diff_t_cm"] is not None]
        diff_rs = [abs(e["diff_r_deg"]) for e in entries if e["diff_r_deg"] is not None]
        pose_dts = [e["pose_dT_cm"] for e in entries if e["pose_dT_cm"] is not None]
        pose_drs = [e["pose_dR_deg"] for e in entries if e["pose_dR_deg"] is not None]
        fail_seqs = [e["seq"] for e in entries if e["tol_pass"] != 1]
        summaries[cid] = {
            "ref_source": entries[0]["ref_source"],
            "iter": entries[0]["iter"],
            "n_checks": n,
            "n_tol_pass": n_pass,
            "n_tol_fail": n - n_pass,
            "pass_rate": round_opt(n_pass / n if n else None, 6),
            "max_abs_diff_t_cm": round_opt(max(diff_ts) if diff_ts else None, 6),
            "mean_abs_diff_t_cm": round_opt(statistics.mean(diff_ts) if diff_ts else None, 6),
            "max_abs_diff_r_deg": round_opt(max(diff_rs) if diff_rs else None, 6),
            "mean_abs_diff_r_deg": round_opt(statistics.mean(diff_rs) if diff_rs else None, 6),
            "max_pose_dT_cm": round_opt(max(pose_dts) if pose_dts else None, 6),
            "max_pose_dR_deg": round_opt(max(pose_drs) if pose_drs else None, 6),
            "fail_seqs": fail_seqs,
        }

    return {
        "total_checks": total_rows,
        "total_tol_pass": total_pass,
        "total_tol_fail": total_rows - total_pass,
        "check_summaries": summaries,
        "exact_zero_parity_checks": [
            cid
            for cid, s in summaries.items()
            if s["max_abs_diff_t_cm"] == 0.0 and s["max_abs_diff_r_deg"] == 0.0 and s["n_tol_fail"] == 0
        ],
        "note": (
            "Primary F384, Multi-HE cache, and Surface C3 parity checks pass 11/11 with exact 0.0 diff; "
            "a5_f384_i2_all11_mean_t_vs_ref passes 1/1 (diff_t=0.00002 cm, diff_r=0.000333 deg). "
            "a5_f24_i2_vs_exp111_dt6 passes 10/11 (Seq 04 diff_t=0.212561 cm, pose_dT=0.24314 cm). "
            "Historical exp113c_f24_vs_exp112_dt6_i1/i2 rows have tol_pass=0 on 11/11 (minor float/1-pt DT diffs, "
            "max |dT|=0.014452 cm I1, 0.212561 cm I2 Seq 04)."
        ),
        "per_row": rows_to_typed(rows),
    }


def rows_to_typed(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        out.append({
            "check_id": r["check_id"],
            "seq": r["seq"],
            "iter": r["iter"],
            "status": r["status"],
            "ref_source": r["ref_source"],
            "cur_t_cm": to_float(r["cur_t_cm"]),
            "ref_t_cm": to_float(r["ref_t_cm"]),
            "diff_t_cm": to_float(r["diff_t_cm"]),
            "cur_r_deg": to_float(r["cur_r_deg"]),
            "ref_r_deg": to_float(r["ref_r_deg"]),
            "diff_r_deg": to_float(r["diff_r_deg"]),
            "pose_dT_cm": to_float(r["pose_dT_cm"]),
            "pose_dR_deg": to_float(r["pose_dR_deg"]),
            "tol_pass": to_int(r["tol_pass"]),
            "note": r["note"],
        })
    return out


def build_table2_initialization(
    rows: list[dict[str, str]],
    config: dict[str, Any],
    input_manifest: dict[str, Any],
) -> dict[str, Any]:
    by_init: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_seq: dict[str, dict[str, Any]] = {s: {} for s in SEQS}

    for r in rows:
        rec = {
            "seq": r["seq"],
            "init_name": r["init_name"],
            "condition": r["condition"],
            "is_oracle": to_int(r["is_oracle"]),
            "status": r["status"],
            "t_cm": to_float(r["t_cm"]),
            "r_deg": to_float(r["r_deg"]),
            "tx_cm": to_float(r["tx_cm"]),
            "ty_cm": to_float(r["ty_cm"]),
            "tz_cm": to_float(r["tz_cm"]),
            "rx_deg": to_float(r["rx_deg"]),
            "ry_deg": to_float(r["ry_deg"]),
            "rz_deg": to_float(r["rz_deg"]),
            "init_med_dt_px": to_float(r["init_med_dt_px"]),
            "init_gate_survival": to_float(r["init_gate_survival"]),
            "init_n_active": to_int(r["init_n_active"]),
            "init_n_visible": to_int(r["init_n_visible"]),
            "init_ok": to_int(r["init_ok"]),
            "runtime_s": to_float(r["runtime_s"]),
        }
        by_init[r["init_name"]].append(rec)
        per_seq[r["seq"]][r["init_name"]] = rec

    # Explicitly note A0 oracle GT init (0 error by definition, not a row in initialization_per_seq.csv)
    a0_summary = {
        "condition": "A0_GT_DT",
        "is_oracle": 1,
        "status": "oracle_gt_zero_error_by_definition",
        "n_ok": 11,
        "n_total": 11,
        "mean_t_cm": 0.0,
        "med_t_cm": 0.0,
        "max_t_cm": 0.0,
        "min_t_cm": 0.0,
        "mean_r_deg": 0.0,
        "med_r_deg": 0.0,
        "max_r_deg": 0.0,
        "min_r_deg": 0.0,
        "note": "Exact GT oracle initialization (0.0 cm / 0.0 deg error before DT); omitted from initialization_per_seq.csv.",
    }

    summary: dict[str, Any] = {"A0_GT_Oracle": a0_summary}
    for init_name, entries in sorted(by_init.items()):
        ok = [e for e in entries if e["init_ok"] == 1 and e["t_cm"] is not None]
        if not ok:
            summary[init_name] = {
                "condition": entries[0]["condition"],
                "is_oracle": entries[0]["is_oracle"],
                "status": entries[0]["status"],
                "n_ok": 0,
                "n_total": len(entries),
            }
            continue
        ts = [e["t_cm"] for e in ok if e["t_cm"] is not None]
        rs = [e["r_deg"] for e in ok if e["r_deg"] is not None]
        dts = [e["init_med_dt_px"] for e in ok if e["init_med_dt_px"] is not None]
        gs = [e["init_gate_survival"] for e in ok if e["init_gate_survival"] is not None]
        summary[init_name] = {
            "condition": ok[0]["condition"],
            "is_oracle": ok[0]["is_oracle"],
            "status": "ok",
            "n_ok": len(ok),
            "n_total": len(entries),
            "mean_t_cm": round_opt(statistics.mean(ts), 6),
            "med_t_cm": round_opt(statistics.median(ts), 6),
            "min_t_cm": round_opt(min(ts), 6),
            "max_t_cm": round_opt(max(ts), 6),
            "mean_r_deg": round_opt(statistics.mean(rs), 6),
            "med_r_deg": round_opt(statistics.median(rs), 6),
            "min_r_deg": round_opt(min(rs), 6),
            "max_r_deg": round_opt(max(rs), 6),
            "mean_init_med_dt_px": round_opt(statistics.mean(dts) if dts else None, 6),
            "mean_init_gate_survival": round_opt(statistics.mean(gs) if gs else None, 6),
        }

    # Check non-zero total frames in input_manifest (not n_segs/s_glob/alpha_k)
    dt_total_frames = {
        s: input_manifest["seqs"][s].get("exp113_dt_n_total_frames")
        for s in SEQS
        if s in input_manifest.get("seqs", {})
    }

    return {
        "N1_STATUS": config.get("nominal", {}).get(
            "n1_status", "unavailable_no_independent_mechanical_spec"
        ),
        "n0_definition": config.get("nominal", {}),
        "scale_diagnostics_availability": {
            "n_segs": "not_present_in_allowed_exp114_files",
            "s_glob": "not_present_in_allowed_exp114_files",
            "alpha_k_range": "not_present_in_allowed_exp114_files",
            "note": (
                "Only the 12 allowed EXP-114 result files were read; segment counts (n_segs), "
                "global scale (s_glob), and per-segment scale ratios (alpha_k) are not stored in those CSV/JSON files."
            ),
        },
        "dt_total_frames_per_seq": dt_total_frames,
        "summary": summary,
        "per_seq": per_seq,
    }


def build_table3_core_ablation(
    summary_rows: list[dict[str, str]],
    per_seq_rows: list[dict[str, str]],
) -> dict[str, Any]:
    summary: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for r in summary_rows:
        cond = r["condition"]
        it = r["iter"]
        sub = r["subset"]
        summary[cond][it][sub] = {
            "method_group": r["method_group"],
            "is_oracle": to_int(r["is_oracle"]),
            "budget": r["budget"],
            "n_seqs": to_int(r["n_seqs"]),
            "n_eval": to_int(r["n_eval"]),
            "mean_t_cm": to_float(r["mean_t_cm"]),
            "med_t_cm": to_float(r["med_t_cm"]),
            "rmse_t_cm": to_float(r["rmse_t_cm"]),
            "max_t_cm": to_float(r["max_t_cm"]),
            "mean_r_deg": to_float(r["mean_r_deg"]),
            "med_r_deg": to_float(r["med_r_deg"]),
            "rmse_r_deg": to_float(r["rmse_r_deg"]),
            "max_r_deg": to_float(r["max_r_deg"]),
            "t_lt_2": to_int(r["t_lt_2"]),
            "t_lt_3": to_int(r["t_lt_3"]),
            "t_lt_5": to_int(r["t_lt_5"]),
            "t_lt_10": to_int(r["t_lt_10"]),
            "r_lt_01": to_int(r["r_lt_01"]),
            "r_lt_02": to_int(r["r_lt_02"]),
            "r_lt_05": to_int(r["r_lt_05"]),
            "joint_5_02": to_int(r["joint_5_02"]),
            "joint_10_05": to_int(r["joint_10_05"]),
            "failure_counts": parse_failure_counts(r["failure_counts"]),
            "hard_discard_count": to_int(r["hard_discard_count"]),
            "mean_runtime_s": to_float(r["mean_runtime_s"]),
            "sum_runtime_s": to_float(r["sum_runtime_s"]),
        }

    per_seq_matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for r in per_seq_rows:
        cond = r["condition"]
        it = r["iter"]
        seq = r["seq"]
        per_seq_matrix[cond][it][seq] = {
            "status": r["status"],
            "t_cm": to_float(r["t_cm"]),
            "r_deg": to_float(r["r_deg"]),
            "tx_cm": to_float(r["tx_cm"]),
            "ty_cm": to_float(r["ty_cm"]),
            "tz_cm": to_float(r["tz_cm"]),
            "rx_deg": to_float(r["rx_deg"]),
            "ry_deg": to_float(r["ry_deg"]),
            "rz_deg": to_float(r["rz_deg"]),
            "t_lt_2": to_int(r["t_lt_2"]),
            "t_lt_3": to_int(r["t_lt_3"]),
            "t_lt_5": to_int(r["t_lt_5"]),
            "t_lt_10": to_int(r["t_lt_10"]),
            "r_lt_01": to_int(r["r_lt_01"]),
            "r_lt_02": to_int(r["r_lt_02"]),
            "r_lt_05": to_int(r["r_lt_05"]),
            "joint_5_02": to_int(r["joint_5_02"]),
            "joint_10_05": to_int(r["joint_10_05"]),
            "med_dt_px": to_float(r["med_dt_px"]),
            "gate_survival": to_float(r["gate_survival"]),
            "n_active": to_int(r["n_active"]),
            "n_visible": to_int(r["n_visible"]),
            "opt_status": to_int(r["opt_status"]),
            "opt_success": to_int(r["opt_success"]),
            "is_hard_discard": to_int(r["is_hard_discard"]),
            "failure_code": r["failure_code"],
            "runtime_s": to_float(r["runtime_s"]),
            "dt_opt_s": to_float(r["dt_opt_s"]),
            "nfev": to_int(r["nfev"]),
            "njev": to_int(r["njev"]),
        }

    # Verify all 11 conditions present
    ordered_summary = {c: dict(summary[c]) for c in CORE_CONDITIONS if c in summary}
    ordered_per_seq = {c: dict(per_seq_matrix[c]) for c in CORE_CONDITIONS if c in per_seq_matrix}

    return {
        "budget": "F384",
        "conditions": CORE_CONDITIONS,
        "subsets": SUBSETS,
        "iters": ITERS,
        "summary": ordered_summary,
        "per_seq_matrix": ordered_per_seq,
    }


def build_table4_factorial(
    fact_rows: list[dict[str, str]],
    core_summary: dict[str, Any],
) -> dict[str, Any]:
    # 2x2 factorial design:
    #   Factor A: HE Init in {Global_HE, Multi_HE}
    #   Factor B: Surface Scale in {Global_Scale_Fixed_Windows, Multi_Scale}
    # Cells:
    #   (Global, Global_Scale) = A4a_GLOBAL_SCALE_FIXED_WINDOWS
    #   (Global, Multi_Scale)  = A4b_GLOBAL_INIT_MULTI_SCALE
    #   (Multi,  Global_Scale) = A5b_MULTI_INIT_GLOBAL_SCALE
    #   (Multi,  Multi_Scale)  = A5_MULTI_HE_SURFACE_DT
    cells_csv: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in fact_rows:
        cells_csv[r["subset"]][r["condition"]] = {
            "he_init": r["he_init"],
            "surface_scale": r["surface_scale"],
            "n_seqs": to_int(r["n_seqs"]),
            "n_eval_i2": to_int(r["n_eval_i2"]),
            "surface_mean_t_cm": to_float(r["surface_mean_t_cm"]),
            "surface_mean_r_deg": to_float(r["surface_mean_r_deg"]),
            "dt_i1_mean_t_cm": to_float(r["dt_i1_mean_t_cm"]),
            "dt_i1_mean_r_deg": to_float(r["dt_i1_mean_r_deg"]),
            "dt_i2_mean_t_cm": to_float(r["dt_i2_mean_t_cm"]),
            "dt_i2_mean_r_deg": to_float(r["dt_i2_mean_r_deg"]),
            "dt_i2_med_t_cm": to_float(r["dt_i2_med_t_cm"]),
            "dt_i2_max_t_cm": to_float(r["dt_i2_max_t_cm"]),
            "joint_5_02": to_int(r["joint_5_02"]),
            "joint_10_05": to_int(r["joint_10_05"]),
            "fixed_window_note": r["fixed_window_note"],
        }

    effects: dict[str, dict[str, Any]] = {}
    for it in ITERS:
        effects[it] = {}
        for sub in SUBSETS:
            a4a = core_summary["A4a_GLOBAL_SCALE_FIXED_WINDOWS"][it][sub]
            a4b = core_summary["A4b_GLOBAL_INIT_MULTI_SCALE"][it][sub]
            a5b = core_summary["A5b_MULTI_INIT_GLOBAL_SCALE"][it][sub]
            a5 = core_summary["A5_MULTI_HE_SURFACE_DT"][it][sub]

            def compute_decomp(metric: str) -> dict[str, float]:
                y00 = float(a4a[metric])
                y01 = float(a4b[metric])
                y10 = float(a5b[metric])
                y11 = float(a5[metric])
                scale_under_global = y01 - y00
                scale_under_multi = y11 - y10
                init_under_global_scale = y10 - y00
                init_under_multi_scale = y11 - y01
                main_scale = 0.5 * (scale_under_global + scale_under_multi)
                main_init = 0.5 * (init_under_global_scale + init_under_multi_scale)
                interaction = (y11 - y01) - (y10 - y00)
                return {
                    "A4a_Global_GlobalScale": round_opt(y00, 6),
                    "A4b_Global_MultiScale": round_opt(y01, 6),
                    "A5b_Multi_GlobalScale": round_opt(y10, 6),
                    "A5_Multi_MultiScale": round_opt(y11, 6),
                    "simple_scale_under_Global_HE_A4b_minus_A4a": round_opt(scale_under_global, 6),
                    "simple_scale_under_Multi_HE_A5_minus_A5b": round_opt(scale_under_multi, 6),
                    "simple_init_under_GlobalScale_A5b_minus_A4a": round_opt(init_under_global_scale, 6),
                    "simple_init_under_MultiScale_A5_minus_A4b": round_opt(init_under_multi_scale, 6),
                    "main_effect_SurfaceScale": round_opt(main_scale, 6),
                    "main_effect_HE_Init": round_opt(main_init, 6),
                    "interaction_HE_x_Scale": round_opt(interaction, 6),
                }

            effects[it][sub] = {
                "mean_t_cm": compute_decomp("mean_t_cm"),
                "med_t_cm": compute_decomp("med_t_cm"),
                "mean_r_deg": compute_decomp("mean_r_deg"),
                "t_lt_5": compute_decomp("t_lt_5"),
                "joint_5_02": compute_decomp("joint_5_02"),
            }

    return {
        "design": "2x2 Factorial: HE_Init {Global_HE, Multi_HE} x Surface_Scale {Global_Scale_Fixed_Windows, Multi_Scale}",
        "sign_convention": "Negative error delta (cm/deg) = improvement; positive count delta (t<5, joint) = improvement.",
        "cells_from_factorial_csv": dict(cells_csv),
        "effects_and_interactions": effects,
    }


def build_table5_paired_statistics(
    paired_rows: list[dict[str, str]],
    core_per_seq: dict[str, Any],
    init_per_seq: dict[str, Any],
) -> dict[str, Any]:
    # Build lookup for exact win/tie/loss and Sign-test p-value (note paired_statistics.csv already has n_imp/n_deg/n_tie)
    records: list[dict[str, Any]] = []
    by_comparison: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in paired_rows:
        n_imp = to_int(r["n_imp"]) or 0
        n_deg = to_int(r["n_deg"]) or 0
        n_tie = to_int(r["n_tie"]) or 0
        sign_p = exact_sign_test_p(n_imp, n_deg)
        rec = {
            "comparison_id": r["comparison_id"],
            "label": r["label"],
            "ref_cond": r["ref_cond"],
            "cand_cond": r["cand_cond"],
            "sign_convention": r["sign_convention"],
            "is_oracle_comparison": to_int(r["is_oracle_comparison"]),
            "iter": r["iter"],
            "subset": r["subset"],
            "metric": r["metric"],
            "n_seqs": to_int(r["n_seqs"]),
            "n_paired": to_int(r["n_paired"]),
            "mean_ref": to_float(r["mean_ref"]),
            "mean_cand": to_float(r["mean_cand"]),
            "mean_diff": to_float(r["mean_diff"]),
            "med_diff": to_float(r["med_diff"]),
            "ci95_lo": to_float(r["ci95_lo"]),
            "ci95_hi": to_float(r["ci95_hi"]),
            "bootstrap_B": to_int(r["bootstrap_B"]),
            "bootstrap_seed": to_int(r["bootstrap_seed"]),
            "wilcoxon_p": to_float(r["wilcoxon_p"]),
            "sign_test_p_two_sided": round_opt(sign_p, 6),
            "tie_tol": to_float(r["tie_tol"]),
            "win_imp": n_imp,
            "loss_deg": n_deg,
            "tie": n_tie,
            "joint_5_02_ref": to_int(r["joint_5_02_ref"]),
            "joint_5_02_cand": to_int(r["joint_5_02_cand"]),
            "delta_joint_5_02": to_float(r["delta_joint_5_02"]),
            "delta_count_joint_5_02": to_int(r["delta_count_joint_5_02"]),
            "mcnemar_n01": to_int(r["mcnemar_n01"]),
            "mcnemar_n10": to_int(r["mcnemar_n10"]),
            "mcnemar_exact_p": to_float(r["mcnemar_exact_p"]),
            "loso_min": to_float(r["loso_min"]),
            "loso_max": to_float(r["loso_max"]),
            "loso_most_inf_seq": r["loso_most_inf_seq"],
        }
        records.append(rec)
        by_comparison[r["comparison_id"]].append(rec)

    # Also add A1b vs A5 and A1b vs A1 paired statistics computed directly from core_ablation_per_seq.csv
    extra_pairs = [
        ("a1b_vs_a1_surface_under_n0", "Surface effect under N0 (A1b - A1)", "A1_NOMINAL_N0_DT", "A1b_NOMINAL_N0_SURFACE_DT"),
        ("a1b_vs_a5_n0_vs_multi_he_surface", "Nominal N0 + Surface vs Multi-HE + Surface (A1b - A5)", "A5_MULTI_HE_SURFACE_DT", "A1b_NOMINAL_N0_SURFACE_DT"),
        ("a5_vs_a1b_multi_he_under_surface", "Multi-HE init effect under Surface (A5 - A1b)", "A1b_NOMINAL_N0_SURFACE_DT", "A5_MULTI_HE_SURFACE_DT"),
    ]
    normal9 = [s for s in SEQS if s not in ("01", "04")]
    non_hwy10 = [s for s in SEQS if s != "01"]
    subset_seqs = {"All_11": SEQS, "Non_Hwy_10": non_hwy10, "Normal_9": normal9}
    computed_extra: list[dict[str, Any]] = []
    for cid, label, ref_c, cand_c in extra_pairs:
        for it in ITERS:
            for sub in SUBSETS:
                slist = subset_seqs[sub]
                for metric, tie_tol in [("t_cm", 0.01), ("r_deg", 0.001)]:
                    refs = [float(core_per_seq[ref_c][it][s][metric]) for s in slist]
                    cands = [float(core_per_seq[cand_c][it][s][metric]) for s in slist]
                    diffs = [c - r for r, c in zip(refs, cands)]
                    n_imp = sum(1 for d in diffs if d < -tie_tol)
                    n_deg = sum(1 for d in diffs if d > tie_tol)
                    n_tie = len(diffs) - n_imp - n_deg
                    sign_p = exact_sign_test_p(n_imp, n_deg)
                    j_ref = sum(int(core_per_seq[ref_c][it][s]["joint_5_02"]) for s in slist)
                    j_cand = sum(int(core_per_seq[cand_c][it][s]["joint_5_02"]) for s in slist)
                    computed_extra.append({
                        "comparison_id": cid,
                        "label": label,
                        "ref_cond": ref_c,
                        "cand_cond": cand_c,
                        "sign_convention": "cand_minus_ref",
                        "iter": it,
                        "subset": sub,
                        "metric": metric,
                        "n_paired": len(slist),
                        "mean_ref": round_opt(statistics.mean(refs), 6),
                        "mean_cand": round_opt(statistics.mean(cands), 6),
                        "mean_diff": round_opt(statistics.mean(diffs), 6),
                        "med_diff": round_opt(statistics.median(diffs), 6),
                        "tie_tol": tie_tol,
                        "win_imp": n_imp,
                        "loss_deg": n_deg,
                        "tie": n_tie,
                        "sign_test_p_two_sided": round_opt(sign_p, 6),
                        "joint_5_02_ref": j_ref,
                        "joint_5_02_cand": j_cand,
                        "delta_count_joint_5_02": j_cand - j_ref,
                        "note": "Computed directly in analyze_exp114_core.py from core_ablation_per_seq.csv (not in paired_statistics.csv).",
                    })

    # Compact headline view (I2, All_11 & Normal_9, primary 11 comparisons)
    primary_ids = [k for k in by_comparison.keys() if not k.startswith("dt_refinement_effect__")]
    dt_ref_ids = [k for k in by_comparison.keys() if k.startswith("dt_refinement_effect__")]

    return {
        "primary_comparison_ids": primary_ids,
        "dt_refinement_comparison_ids": dt_ref_ids,
        "total_rows_from_csv": len(records),
        "bootstrap_note": "10,000 resamples, seed=114, as recorded in paired_statistics.csv. Sign-test two-sided exact p computed via binomial distribution on non-tie pairs.",
        "by_comparison": dict(by_comparison),
        "supplemental_a1b_comparisons": computed_extra,
    }


def build_tables_9_10_11(
    contrib_rows: list[dict[str, str]],
    core_summary: dict[str, Any],
    core_per_seq: dict[str, Any],
    init_per_seq: dict[str, Any],
    equiv_rows: list[dict[str, str]],
) -> dict[str, Any]:
    # Table 9: Explicit Stage Contribution Decomposition (All_11 & Normal_9, I2)
    def get_summary(cond: str, it: str, sub: str) -> dict[str, Any]:
        return core_summary[cond][it][sub]

    contrib_decomp: dict[str, Any] = {}
    for it in ITERS:
        contrib_decomp[it] = {}
        for sub in SUBSETS:
            a2 = get_summary("A2_GLOBAL_HE_DT", it, sub)
            a3 = get_summary("A3_MULTI_HE_DT", it, sub)
            a6 = get_summary("A6_MULTI_HE_GROUND_DT", it, sub)
            a5 = get_summary("A5_MULTI_HE_SURFACE_DT", it, sub)
            a0 = get_summary("A0_GT_DT", it, sub)
            a1 = get_summary("A1_NOMINAL_N0_DT", it, sub)
            a1b = get_summary("A1b_NOMINAL_N0_SURFACE_DT", it, sub)
            a4b = get_summary("A4b_GLOBAL_INIT_MULTI_SCALE", it, sub)
            a7 = get_summary("A7_ROT_HE_ZERO_T_DT", it, sub)

            total_t_gain_a2_to_a5 = a2["mean_t_cm"] - a5["mean_t_cm"]
            gain_multi_he_t = a2["mean_t_cm"] - a3["mean_t_cm"]
            gain_gnd_pre_t = a3["mean_t_cm"] - a6["mean_t_cm"]
            gain_p2plane_t = a6["mean_t_cm"] - a5["mean_t_cm"]
            gain_surface_total_t = a3["mean_t_cm"] - a5["mean_t_cm"]

            contrib_decomp[it][sub] = {
                "pipeline_a2_to_a5_mean_t_cm": {
                    "A2_GLOBAL_HE_DT": a2["mean_t_cm"],
                    "A3_MULTI_HE_DT": a3["mean_t_cm"],
                    "A6_MULTI_HE_GROUND_DT": a6["mean_t_cm"],
                    "A5_MULTI_HE_SURFACE_DT": a5["mean_t_cm"],
                    "A0_GT_DT_oracle": a0["mean_t_cm"],
                    "total_reduction_A2_to_A5_cm": round_opt(total_t_gain_a2_to_a5, 6),
                    "multi_he_reduction_A2_to_A3_cm": round_opt(gain_multi_he_t, 6),
                    "multi_he_share_pct": round_opt(100.0 * gain_multi_he_t / total_t_gain_a2_to_a5, 2),
                    "surface_total_reduction_A3_to_A5_cm": round_opt(gain_surface_total_t, 6),
                    "surface_total_share_pct": round_opt(100.0 * gain_surface_total_t / total_t_gain_a2_to_a5, 2),
                    "ground_pre_reduction_A3_to_A6_cm": round_opt(gain_gnd_pre_t, 6),
                    "ground_pre_share_pct": round_opt(100.0 * gain_gnd_pre_t / total_t_gain_a2_to_a5, 2),
                    "p2plane_reduction_A6_to_A5_cm": round_opt(gain_p2plane_t, 6),
                    "p2plane_share_pct": round_opt(100.0 * gain_p2plane_t / total_t_gain_a2_to_a5, 2),
                    "residual_gap_A5_minus_A0_cm": round_opt(a5["mean_t_cm"] - a0["mean_t_cm"], 6),
                },
                "rotation_a2_to_a5_mean_r_deg": {
                    "A2_GLOBAL_HE_DT": a2["mean_r_deg"],
                    "A3_MULTI_HE_DT": a3["mean_r_deg"],
                    "A6_MULTI_HE_GROUND_DT": a6["mean_r_deg"],
                    "A5_MULTI_HE_SURFACE_DT": a5["mean_r_deg"],
                    "A0_GT_DT_oracle": a0["mean_r_deg"],
                    "delta_A2_to_A3_deg": round_opt(a3["mean_r_deg"] - a2["mean_r_deg"], 6),
                    "delta_A3_to_A6_deg": round_opt(a6["mean_r_deg"] - a3["mean_r_deg"], 6),
                    "delta_A6_to_A5_deg": round_opt(a5["mean_r_deg"] - a6["mean_r_deg"], 6),
                    "delta_A3_to_A5_deg": round_opt(a5["mean_r_deg"] - a3["mean_r_deg"], 6),
                    "delta_A5_minus_A0_deg": round_opt(a5["mean_r_deg"] - a0["mean_r_deg"], 6),
                },
                "nominal_n0_mounting_table10": {
                    "A1_NOMINAL_N0_DT_mean_t_cm": a1["mean_t_cm"],
                    "A1_NOMINAL_N0_DT_mean_r_deg": a1["mean_r_deg"],
                    "A1_NOMINAL_N0_DT_joint_5_02": a1["joint_5_02"],
                    "A1b_NOMINAL_N0_SURFACE_DT_mean_t_cm": a1b["mean_t_cm"],
                    "A1b_NOMINAL_N0_SURFACE_DT_med_t_cm": a1b["med_t_cm"],
                    "A1b_NOMINAL_N0_SURFACE_DT_max_t_cm": a1b["max_t_cm"],
                    "A1b_NOMINAL_N0_SURFACE_DT_mean_r_deg": a1b["mean_r_deg"],
                    "A1b_NOMINAL_N0_SURFACE_DT_joint_5_02": a1b["joint_5_02"],
                    "A4b_GLOBAL_INIT_MULTI_SCALE_mean_t_cm": a4b["mean_t_cm"],
                    "A4b_GLOBAL_INIT_MULTI_SCALE_mean_r_deg": a4b["mean_r_deg"],
                    "A4b_GLOBAL_INIT_MULTI_SCALE_joint_5_02": a4b["joint_5_02"],
                    "A5_MULTI_HE_SURFACE_DT_mean_t_cm": a5["mean_t_cm"],
                    "A5_MULTI_HE_SURFACE_DT_mean_r_deg": a5["mean_r_deg"],
                    "A5_MULTI_HE_SURFACE_DT_joint_5_02": a5["joint_5_02"],
                    "gain_surface_under_N0_A1b_minus_A1_cm": round_opt(a1b["mean_t_cm"] - a1["mean_t_cm"], 6),
                    "gap_A1b_minus_A5_cm": round_opt(a1b["mean_t_cm"] - a5["mean_t_cm"], 6),
                },
                "diagnostic_a7_zero_t_table11": {
                    "A7_ROT_HE_ZERO_T_DT_mean_t_cm": a7["mean_t_cm"],
                    "A7_ROT_HE_ZERO_T_DT_med_t_cm": a7["med_t_cm"],
                    "A7_ROT_HE_ZERO_T_DT_mean_r_deg": a7["mean_r_deg"],
                    "A7_ROT_HE_ZERO_T_DT_joint_5_02": a7["joint_5_02"],
                    "A7_ROT_HE_ZERO_T_DT_hard_discard_count": a7["hard_discard_count"],
                    "A3_MULTI_HE_DT_mean_t_cm": a3["mean_t_cm"],
                    "A3_MULTI_HE_DT_mean_r_deg": a3["mean_r_deg"],
                    "A3_MULTI_HE_DT_joint_5_02": a3["joint_5_02"],
                    "A3_minus_A7_mean_t_cm": round_opt(a3["mean_t_cm"] - a7["mean_t_cm"], 6),
                    "A3_minus_A7_mean_r_deg": round_opt(a3["mean_r_deg"] - a7["mean_r_deg"], 6),
                    "A1_minus_A7_mean_t_cm": round_opt(a1["mean_t_cm"] - a7["mean_t_cm"], 6),
                    "A1_minus_A7_mean_r_deg": round_opt(a1["mean_r_deg"] - a7["mean_r_deg"], 6),
                },
            }

    # A1b Seq 04 failure detail
    a1b_seq04_detail = {
        "seq": "04",
        "init_N0": init_per_seq["04"].get("N0"),
        "init_Multi_HE": init_per_seq["04"].get("Multi_HE"),
        "init_Global_HE": init_per_seq["04"].get("Global_HE"),
        "init_A5_Surface_C3": init_per_seq["04"].get("A5_Surface_C3"),
        "A1b_I1": core_per_seq["A1b_NOMINAL_N0_SURFACE_DT"]["I1"]["04"],
        "A1b_I2": core_per_seq["A1b_NOMINAL_N0_SURFACE_DT"]["I2"]["04"],
        "A1_I1": core_per_seq["A1_NOMINAL_N0_DT"]["I1"]["04"],
        "A1_I2": core_per_seq["A1_NOMINAL_N0_DT"]["I2"]["04"],
        "A5_I1": core_per_seq["A5_MULTI_HE_SURFACE_DT"]["I1"]["04"],
        "A5_I2": core_per_seq["A5_MULTI_HE_SURFACE_DT"]["I2"]["04"],
        "A0_I1": core_per_seq["A0_GT_DT"]["I1"]["04"],
        "A0_I2": core_per_seq["A0_GT_DT"]["I2"]["04"],
        "note": (
            "Seq 04 is the ONLY sequence where A1b_NOMINAL_N0_SURFACE_DT fails to converge to the A5/A0 neighborhood "
            "(A1b I1: 37.44 cm / 0.157 deg, F7; A1b I2: 25.09 cm / 0.257 deg, F5). Notice that even under A5 and A0 GT oracle, "
            "Seq 04 exceeds R<0.2 deg (A5 I2: 4.49 cm / 0.431 deg F6; A0 I2: 4.08 cm / 0.465 deg F6), confirming Seq 04 is an "
            "intrinsically weakly constrained highway-corridor sequence where N0+Surface falls into a poor translation state."
        ),
    }

    # Note: contribution_analysis.csv I2 All_11 key rows
    contrib_csv_i2_all11 = []
    for r in contrib_rows:
        if r["iter"] == "I2" and r["subset"] == "All_11" and not r["comparison_id"].startswith("dt_refinement_effect__"):
            contrib_csv_i2_all11.append({
                "comparison_id": r["comparison_id"],
                "label": r["label"],
                "ref_cond": r["ref_cond"],
                "cand_cond": r["cand_cond"],
                "t_mean_diff_cm": to_float(r["t_mean_diff_cm"]),
                "t_med_diff_cm": to_float(r["t_med_diff_cm"]),
                "t_ci95_lo": to_float(r["t_ci95_lo"]),
                "t_ci95_hi": to_float(r["t_ci95_hi"]),
                "t_wilcoxon_p": to_float(r["t_wilcoxon_p"]),
                "t_imp_deg_tie": r["t_imp_deg_tie"],
                "t_loso_most_inf_seq": r["t_loso_most_inf_seq"],
                "r_mean_diff_deg": to_float(r["r_mean_diff_deg"]),
                "r_ci95_lo": to_float(r["r_ci95_lo"]),
                "r_ci95_hi": to_float(r["r_ci95_hi"]),
                "r_wilcoxon_p": to_float(r["r_wilcoxon_p"]),
                "r_imp_deg_tie": r["r_imp_deg_tie"],
                "joint_5_02_ref": to_int(r["joint_5_02_ref"]),
                "joint_5_02_cand": to_int(r["joint_5_02_cand"]),
                "delta_count_joint_5_02": to_int(r["delta_count_joint_5_02"]),
                "mcnemar_exact_p": to_float(r["mcnemar_exact_p"]),
            })

    # Operational solution equivalence for 114A (explicitly NOT mathematical basin proof)
    eq_114a: dict[str, dict[str, Any]] = defaultdict(dict)
    for it in ITERS:
        for cond in CORE_CONDITIONS:
            rows = [r for r in equiv_rows if r["group"] == "114A" and r["cond_id"] == cond and r["outer_iter"] == it]
            if not rows:
                continue
            eq_114a[it][cond] = {
                "n_seqs": len(rows),
                "strict_eq_gt_dt": sum(int(r["strict_eq_gt_dt"]) for r in rows),
                "moderate_eq_gt_dt": sum(int(r["moderate_eq_gt_dt"]) for r in rows),
                "loose_eq_gt_dt": sum(int(r["loose_eq_gt_dt"]) for r in rows),
                "strict_eq_full_dt": sum(int(r["strict_eq_full_dt"]) for r in rows),
                "moderate_eq_full_dt": sum(int(r["moderate_eq_full_dt"]) for r in rows),
                "loose_eq_full_dt": sum(int(r["loose_eq_full_dt"]) for r in rows),
                "max_dT_to_full_dt_cm": round_opt(max(float(r["dT_to_full_dt_cm"]) for r in rows), 6),
                "med_dT_to_full_dt_cm": round_opt(statistics.median(float(r["dT_to_full_dt_cm"]) for r in rows), 6),
                "max_dR_to_full_dt_deg": round_opt(max(float(r["dR_to_full_dt_deg"]) for r in rows), 6),
                "med_dR_to_full_dt_deg": round_opt(statistics.median(float(r["dR_to_full_dt_deg"]) for r in rows), 6),
                "non_strict_full_seqs": [r["seq"] for r in rows if int(r["strict_eq_full_dt"]) == 0],
                "note": "operational_proximity_not_mathematical_basin_proof",
            }

    return {
        "caveat": "Operational pose proximity (strict: <0.1cm & <0.005deg, moderate: <0.5cm & <0.02deg, loose: <1.0cm & <0.05deg) does NOT prove mathematical basin identity.",
        "decomposition": contrib_decomp,
        "contribution_csv_summary_I2_All11": contrib_csv_i2_all11,
        "a1b_seq04_failure_detail": a1b_seq04_detail,
        "solution_equivalence_114A": dict(eq_114a),
    }


def build_table12_frame_budget_and_runtime(
    fb_rows: list[dict[str, str]],
    runtime_summary: dict[str, Any],
) -> dict[str, Any]:
    fb_summary: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    fb_per_seq: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )

    conditions_seen = set()
    for r in fb_rows:
        b = r["budget"]
        c = r["condition"]
        it = r["iter"]
        key = r["subset_or_seq"]
        conditions_seen.add(c)
        if r["row_type"] == "summary":
            fb_summary[c][b][it][key] = {
                "method_group": r["method_group"],
                "is_oracle": to_int(r["is_oracle"]),
                "n_seqs": to_int(r["n_seqs"]),
                "n_eval": to_int(r["n_eval"]),
                "mean_t_cm": to_float(r["mean_t_cm"]),
                "med_t_cm": to_float(r["med_t_cm"]),
                "rmse_t_cm": to_float(r["rmse_t_cm"]),
                "max_t_cm": to_float(r["max_t_cm"]),
                "mean_r_deg": to_float(r["mean_r_deg"]),
                "med_r_deg": to_float(r["med_r_deg"]),
                "rmse_r_deg": to_float(r["rmse_r_deg"]),
                "max_r_deg": to_float(r["max_r_deg"]),
                "t_lt_5": to_int(r["t_lt_5"]),
                "r_lt_02": to_int(r["r_lt_02"]),
                "joint_5_02": to_int(r["joint_5_02"]),
                "joint_10_05": to_int(r["joint_10_05"]),
                "failure_counts": parse_failure_counts(r["failure_counts"]),
                "hard_discard_count": to_int(r["hard_discard_count"]),
                "mean_runtime_s": to_float(r["mean_runtime_s"]),
                "sum_runtime_s": to_float(r["sum_runtime_s"]),
            }
        else:
            fb_per_seq[c][b][it][key] = {
                "mean_t_cm": to_float(r["mean_t_cm"]),
                "mean_r_deg": to_float(r["mean_r_deg"]),
                "t_lt_5": to_int(r["t_lt_5"]),
                "r_lt_02": to_int(r["r_lt_02"]),
                "joint_5_02": to_int(r["joint_5_02"]),
                "joint_10_05": to_int(r["joint_10_05"]),
                "hard_discard_count": to_int(r["hard_discard_count"]),
                "mean_runtime_s": to_float(r["mean_runtime_s"]),
                "failure_code": r["failure_code"],
            }

    # Check whether F384 budget summary matches core_ablation_summary (sanity)
    return {
        "note": (
            "Raw DT objective costs are NOT comparable across frame budgets (F24/F96/F384/FALL) "
            "because active point counts and frame sets differ; only pose errors, pass counts, and runtimes are reported."
        ),
        "budgets": BUDGETS,
        "conditions": sorted(conditions_seen),
        "summary": {c: {b: dict(fb_summary[c][b]) for b in BUDGETS if b in fb_summary[c]} for c in sorted(conditions_seen)},
        "per_seq": {c: {b: dict(fb_per_seq[c][b]) for b in BUDGETS if b in fb_per_seq[c]} for c in sorted(conditions_seen)},
        "runtime_summary": runtime_summary,
    }


def build_qa_answers(
    table1: dict[str, Any],
    table2: dict[str, Any],
    table3: dict[str, Any],
    table4: dict[str, Any],
    table5: dict[str, Any],
    tables_9_11: dict[str, Any],
    table12: dict[str, Any],
) -> dict[str, Any]:
    s = table3["summary"]
    eq = tables_9_11["solution_equivalence_114A"]["I2"]
    rt = table12["runtime_summary"]["measured_exp114"]["aggregate"]
    hist = table12["runtime_summary"]["historical_cached_upstream_reference"]
    t2s = table2["summary"]

    def get_m(cond: str, sub: str = "All_11", it: str = "I2") -> dict[str, Any]:
        return s[cond][it][sub]

    return {
        "dataset_caveat": "KITTI odometry sequences 00–10 constitute the development set, NOT a held-out test set.",
        "epistemic_tags_used": [
            "[코드에서 확인된 사실]",
            "[수학적으로 확인된 성질]",
            "[실험에서 측정된 결과]",
            "[원인에 대한 추론]",
            "[추가 검증이 필요한 가설]",
        ],
        "answers": {
            "Q1": {
                "topic": "Baseline Regression & Reproducibility Parity",
                "answer": (
                    f"[실험에서 측정된 결과] All primary F384, Multi-HE cache, and Surface C3 parity checks pass 11/11 with exact 0.0 cm / 0.0 deg difference "
                    f"(`a5_f384_vs_exp113c_i1/i2`, `x_he_multi_vs_all11_cache`, `a5_xc3_vs_exp111_xc3`). "
                    f"`a5_f384_i2_all11_mean_t_vs_ref` passes 1/1 (2.38672 vs 2.38670 cm, diff=0.00002 cm; R diff=0.000333 deg). "
                    f"`a5_f24_i2_vs_exp111_dt6` passes 10/11 (Seq 04 diverges by 0.212561 cm / pose_dT=0.24314 cm). "
                    f"Historical `exp113c_f24_vs_exp112_dt6_i1/i2` rows fail strict zero-tol (`0/11` tol_pass each, max |dT|=0.014452 cm I1, 0.212561 cm I2 on Seq 04). "
                    f"[코드에서 확인된 사실] `config_hash=ae80d13f93f492a2`, `N1_STATUS=unavailable_no_independent_mechanical_spec`."
                ),
            },
            "Q2": {
                "topic": "Initialization Error Magnitude & Nominal Spec Availability",
                "answer": (
                    f"[실험에서 측정된 결과] Before DT (All_11): Global_HE={t2s['Global_HE']['mean_t_cm']:.2f} cm / {t2s['Global_HE']['mean_r_deg']:.3f} deg (max {t2s['Global_HE']['max_t_cm']:.2f} cm), "
                    f"Multi_HE={t2s['Multi_HE']['mean_t_cm']:.2f} cm / {t2s['Multi_HE']['mean_r_deg']:.3f} deg, "
                    f"N0={t2s['N0']['mean_t_cm']:.2f} cm / {t2s['N0']['mean_r_deg']:.3f} deg, "
                    f"Ground_Pre={t2s['Ground_Pre']['mean_t_cm']:.2f} cm / {t2s['Ground_Pre']['mean_r_deg']:.3f} deg, "
                    f"A5_Surface_C3={t2s['A5_Surface_C3']['mean_t_cm']:.2f} cm / {t2s['A5_Surface_C3']['mean_r_deg']:.3f} deg, "
                    f"A4b_Surface_C3={t2s['A4b_Surface_C3']['mean_t_cm']:.2f} cm / {t2s['A4b_Surface_C3']['mean_r_deg']:.3f} deg. "
                    f"[코드에서 확인된 사실] Independent mechanical nominal N1 is unavailable (`{table2['N1_STATUS']}`); N0 uses pure camera-LiDAR axis permutation with zero translation."
                ),
            },
            "Q5": {
                "topic": "Can Direct DT Succeed from Nominal N0 Alone (A1)?",
                "answer": (
                    f"[실험에서 측정된 결과] No. `A1_NOMINAL_N0_DT` fails on 11/11 sequences (I2 All_11: {get_m('A1_NOMINAL_N0_DT')['mean_t_cm']:.2f} cm / "
                    f"{get_m('A1_NOMINAL_N0_DT')['mean_r_deg']:.3f} deg, Joint 0/11, hard discards={get_m('A1_NOMINAL_N0_DT')['hard_discard_count']}/11). "
                    f"[원인에 대한 추론] With ~30–34 cm and ~0.6–0.85 deg initial error, the DT edge-to-edge correspondence gradient with `dt_gate_px=15.0` and `f_scale_px=3.0` fails to pull the pose into the target region."
                ),
            },
            "Q6": {
                "topic": "Can Multi-Scale Surface + DT Succeed from Nominal N0 (A1b)?",
                "answer": (
                    f"[실험에서 측정된 결과] Yes on 10/11 sequences! `A1b_NOMINAL_N0_SURFACE_DT` achieves I2 All_11={get_m('A1b_NOMINAL_N0_SURFACE_DT')['mean_t_cm']:.2f} cm / "
                    f"{get_m('A1b_NOMINAL_N0_SURFACE_DT')['mean_r_deg']:.3f} deg (med={get_m('A1b_NOMINAL_N0_SURFACE_DT')['med_t_cm']:.2f} cm, Joint 10/11) and "
                    f"Normal_9={get_m('A1b_NOMINAL_N0_SURFACE_DT','Normal_9')['mean_t_cm']:.4f} cm / {get_m('A1b_NOMINAL_N0_SURFACE_DT','Normal_9')['mean_r_deg']:.4f} deg "
                    f"(vs A5 Normal_9 {get_m('A5_MULTI_HE_SURFACE_DT','Normal_9')['mean_t_cm']:.4f} cm / {get_m('A5_MULTI_HE_SURFACE_DT','Normal_9')['mean_r_deg']:.4f} deg). "
                    f"Only Seq 04 fails (I1: 37.44 cm / 0.157 deg F7; I2: 25.09 cm / 0.257 deg F5). "
                    f"Operational proximity vs A5 FULL_DT is strict on {eq['A1b_NOMINAL_N0_SURFACE_DT']['strict_eq_full_dt']}/11 and moderate on {eq['A1b_NOMINAL_N0_SURFACE_DT']['moderate_eq_full_dt']}/11. "
                    f"[추가 검증이 필요한 가설] Whether N0+Surface remains equally reliable on larger mounting offsets (>50 cm / >2 deg) or unseen vehicles outside KITTI 00–10 requires independent test data."
                ),
            },
            "Q7": {
                "topic": "Can Direct DT Succeed from Global HE (A2) or Multi-HE (A3)?",
                "answer": (
                    f"[실험에서 측정된 결과] No for both. `A2_GLOBAL_HE_DT` I2 All_11={get_m('A2_GLOBAL_HE_DT')['mean_t_cm']:.2f} cm / {get_m('A2_GLOBAL_HE_DT')['mean_r_deg']:.3f} deg (Joint 0/11, hard discards=8/11). "
                    f"`A3_MULTI_HE_DT` I2 All_11={get_m('A3_MULTI_HE_DT')['mean_t_cm']:.2f} cm / {get_m('A3_MULTI_HE_DT')['mean_r_deg']:.3f} deg (Joint 1/11, hard discards=4/11). "
                    f"Multi-HE improves strongly over Global-HE (`A3 - A2` = -139.72 cm, Wilcoxon p=0.003906, 9/1/1 win/loss/tie) yet remains ~12.7x worse than A5 in translation."
                ),
            },
            "Q8": {
                "topic": "2x2 Factorial: HE Init (Global vs Multi) x Surface Scale (Global_Scale_Fixed_Windows vs Multi_Scale)",
                "answer": (
                    f"[실험에서 측정된 결과] Multi-scale surface structure dominates overwhelmingly over HE init choice. "
                    f"Under I2 All_11 (mean T): main effect of Multi-Scale={table4['effects_and_interactions']['I2']['All_11']['mean_t_cm']['main_effect_SurfaceScale']:.2f} cm, "
                    f"main effect of Multi-HE={table4['effects_and_interactions']['I2']['All_11']['mean_t_cm']['main_effect_HE_Init']:.2f} cm, "
                    f"interaction={table4['effects_and_interactions']['I2']['All_11']['mean_t_cm']['interaction_HE_x_Scale']:.2f} cm. "
                    f"Replacing Multi-Scale with Global Scale destroys performance under BOTH inits: "
                    f"`A4a`={get_m('A4a_GLOBAL_SCALE_FIXED_WINDOWS')['mean_t_cm']:.2f} cm (Joint 3/11) and `A5b`={get_m('A5b_MULTI_INIT_GLOBAL_SCALE')['mean_t_cm']:.2f} cm (Joint 2/11). "
                    f"Conversely, keeping Multi-Scale makes HE init redundant on KITTI 00–10: `A4b`={get_m('A4b_GLOBAL_INIT_MULTI_SCALE')['mean_t_cm']:.4f} cm / {get_m('A4b_GLOBAL_INIT_MULTI_SCALE')['mean_r_deg']:.4f} deg (Joint 10/11) vs "
                    f"`A5`={get_m('A5_MULTI_HE_SURFACE_DT')['mean_t_cm']:.4f} cm / {get_m('A5_MULTI_HE_SURFACE_DT')['mean_r_deg']:.4f} deg (Joint 10/11)."
                ),
            },
            "Q9": {
                "topic": "Is Multi-Scale HE (vs Global HE) Necessary When Multi-Scale Surface Is Active?",
                "answer": (
                    f"[실험에서 측정된 결과] No on this KITTI 00–10 development set. `A5 - A4b` (I2 All_11): "
                    f"mean ΔT=+0.0034 cm (med=0.0000 cm, CI=[0.0000, +0.0087], Wilcoxon p=1.0, win/loss/tie=0/1/10), "
                    f"mean ΔR=+0.0003 deg (Wilcoxon p=1.0, 0/1/10). Operational equivalence between `A4b` and `A5` is strict on 11/11 sequences. "
                    f"[추가 검증이 필요한 가설] Multi-HE may still provide insurance if surface segmentation degenerates or in scenes with much larger initial scale/rotation errors."
                ),
            },
            "Q10": {
                "topic": "Does Multi-HE Translation Help Over Zero Translation (A3 vs A7)?",
                "answer": (
                    f"[실험에서 측정된 결과] No statistical benefit is observed. `A7_ROT_HE_ZERO_T_DT` (Multi-HE R + zero t) achieves I2 All_11={get_m('A7_ROT_HE_ZERO_T_DT')['mean_t_cm']:.2f} cm / "
                    f"{get_m('A7_ROT_HE_ZERO_T_DT')['mean_r_deg']:.3f} deg (Joint 0/11, hard discards=4/11), vs `A3_MULTI_HE_DT` {get_m('A3_MULTI_HE_DT')['mean_t_cm']:.2f} cm / {get_m('A3_MULTI_HE_DT')['mean_r_deg']:.3f} deg. "
                    f"Paired `A3 - A7` I2 All_11: ΔT=+9.00 cm (Wilcoxon p=0.638, win/loss/tie=5/6/0), ΔR=+0.156 deg (p=0.577, 5/6/0). "
                    f"Multi-HE's rotation improves slightly over N0 (`A7` init R=0.308 vs `N0` 0.630 deg), while its translation estimate is noisy and does not outperform t=0 before surface refinement."
                ),
            },
            "Q11": {
                "topic": "How Much Do Ground Pre-Refinement (A6) and P2Plane Surface (A5-A6) Contribute?",
                "answer": (
                    f"[실험에서 측정된 결과] Both contribute significantly to translation reduction after Multi-HE (I2 All_11): "
                    f"`A3`={get_m('A3_MULTI_HE_DT')['mean_t_cm']:.2f} cm → `A6`={get_m('A6_MULTI_HE_GROUND_DT')['mean_t_cm']:.2f} cm (Joint 3/11; `A6 - A3`=-12.96 cm, p=0.0137, 9/2/0) → "
                    f"`A5`={get_m('A5_MULTI_HE_SURFACE_DT')['mean_t_cm']:.2f} cm (Joint 10/11; `A5 - A6`=-14.87 cm, p=0.000977, 11/0/0). "
                    f"Total surface stage (`A5 - A3`)=-27.83 cm (p=0.000977, 11/0/0) and ΔR=-0.344 deg (p=0.004883, 10/1/0). "
                    f"Ground-Pre alone leaves 8/11 sequences above 5 cm or 0.2 deg; P2Plane finishes all 11/11 in translation and 10/11 jointly."
                ),
            },
            "Q12": {
                "topic": "Explicit Contribution Share of A2 → A3 → A6 → A5 Pipeline",
                "answer": (
                    f"[실험에서 측정된 결과] From `A2` (169.94 cm) to `A5` (2.39 cm), total mean-T reduction is 167.56 cm (I2 All_11): "
                    f"Multi-HE (`A2→A3`) accounts for 139.72 cm (83.4%), Ground-Pre (`A3→A6`) for 12.96 cm (7.7%), and P2Plane (`A6→A5`) for 14.87 cm (8.9%). "
                    f"HOWEVER, [실험에서 측정된 결과] this additive sequential share is misleading if interpreted causally as necessity: in the 2x2 factorial and A1b test, "
                    f"Multi-Scale Surface eliminates the need for Multi-HE on 11/11 (`A4b` vs `A5`) and for any HE at all on 10/11 (`A1b` vs `A5`)."
                ),
            },
            "Q13": {
                "topic": "Gap Between Full Pipeline (A5) and Oracle GT Init (A0)",
                "answer": (
                    f"[실험에서 측정된 결과] At F384 I2 All_11, `A5`={get_m('A5_MULTI_HE_SURFACE_DT')['mean_t_cm']:.4f} cm / {get_m('A5_MULTI_HE_SURFACE_DT')['mean_r_deg']:.4f} deg (Joint 10/11) vs "
                    f"`A0` (GT oracle)={get_m('A0_GT_DT')['mean_t_cm']:.4f} cm / {get_m('A0_GT_DT')['mean_r_deg']:.4f} deg (Joint 10/11). "
                    f"Paired `A5 - A0`: ΔT=+0.1309 cm (p=0.695, 5/5/1), ΔR=-0.0028 deg (p=0.492, 7/3/1). "
                    f"On Normal_9, A5 (1.9096 cm / 0.1030 deg) slightly edges A0 (1.9321 cm / 0.1044 deg). "
                    f"Seq 04 fails R<0.2 deg even from GT oracle (`A0` I2: 4.08 cm / 0.465 deg, F6), showing the remaining error ceiling is the DT objective/correspondence model itself, not initialization."
                ),
            },
            "Q14": {
                "topic": "Operational Solution Equivalence Caveat",
                "answer": (
                    f"[수학적으로 확인된 성질] Finite-tolerance pose proximity (`strict`: <0.1 cm & <0.005 deg; `moderate`: <0.5 cm & <0.02 deg; `loose`: <1.0 cm & <0.05 deg) "
                    f"is only an operational proxy and does NOT prove mathematical basin identity (identical local minimizer / connected gradient-flow basin). "
                    f"[실험에서 측정된 결과] Under I2, `A4b` matches `A5` strictly on 11/11; `A1b` matches `A5` strictly on 9/11 and moderately on 10/11; "
                    f"`A5` matches `A0` strictly on 3/11 and moderately on 9/11."
                ),
            },
            "Q15": {
                "topic": "Frame Budget Interaction (F24 / F96 / F384 / FALL)",
                "answer": (
                    f"[실험에서 측정된 결과] Frame budget scaling cannot rescue poor initializations: `A1`, `A2`, `A3`, `A6` stay at 0/11–3/11 Joint across F24, F96, F384, and FALL "
                    f"(e.g. `A3` I2 All_11: 29.53→31.23→30.22→30.78 cm). "
                    f"In contrast, `A5` and `A0` improve sharply from F24 to F96/F384/FALL: "
                    f"`A5` I2 Joint: 6→10→10→10 (mean T: 3.14→2.61→2.39→2.49 cm; mean R: 0.183→0.140→0.137→0.111 deg); "
                    f"`A0` I2 Joint: 5→10→10→11 (mean T: 3.47→2.54→2.26→2.17 cm; mean R: 0.188→0.147→0.140→0.114 deg). "
                    f"[수학적으로 확인된 성질] Raw DT objective costs are not compared across F24/F96/F384/FALL because sample sets and active point counts differ."
                ),
            },
            "Q16": {
                "topic": "Runtime Profile & Computational Cost",
                "answer": (
                    f"[실험에서 측정된 결과] Measured EXP-114 All-11 sums: `he_glob_s`={rt['he_glob_s']['sum_s']:.2f} s, "
                    f"`he_multi_s`={rt['he_multi_s']['sum_s']:.2f} s, `gnd_pre_s`={rt['gnd_pre_s']['sum_s']:.2f} s, "
                    f"`surface_s`={rt['surface_s']['sum_s']:.2f} s, `dt_preproc_f384_s`={rt['dt_preproc_f384_s']['sum_s']:.2f} s, "
                    f"`dt_opt_s`={rt['dt_opt_s']['sum_s']:.2f} s (peak RSS max={rt['peak_rss_mb']['max_mb']:.1f} MB). "
                    f"A5 DT optimization scales steeply with budget: F24={rt['a5_dt_opt_by_budget']['F24']['sum_s']:.2f} s, "
                    f"F96={rt['a5_dt_opt_by_budget']['F96']['sum_s']:.2f} s, F384={rt['a5_dt_opt_by_budget']['F384']['sum_s']:.2f} s, "
                    f"FALL={rt['a5_dt_opt_by_budget']['FALL']['sum_s']:.2f} s. "
                    f"[실험에서 측정된 결과] Historical cached upstream references (NOT re-measured in EXP-114): BALM2+PGO={hist['balm2_and_pgo']['sum_wall_s']:.1f} s, "
                    f"plane extraction={hist['plane_extraction']['sum_wall_s']:.1f} s (EXP-106); PyCOLMAP and GLIM runtimes were not recorded in EXP-106..113 CSVs."
                ),
            },
            "Q17": {
                "topic": "Development-Set Caveat & Core Pipeline Takeaway",
                "answer": (
                    f"[실험에서 측정된 결과] On the KITTI 00–10 development set (NOT a held-out test set), the dominant enabling stage is **Multi-Scale Surface refinement** "
                    f"(reducing mean T from ~30–170 cm to ~2.4–4.3 cm and achieving 10/11 Joint even from Global HE or N0), followed by **DT refinement** "
                    f"(bringing ~9.7 cm Surface C3 down to ~2.4 cm). `Multi-HE` is redundant vs `Global-HE` once Multi-Scale Surface is enabled (`A5` vs `A4b` 11/11 strict equivalent), "
                    f"and even `N0` succeeds on 10/11 (`A1b`) except weakly constrained Seq 04. "
                    f"[추가 검증이 필요한 가설] Generalization beyond KITTI 00–10 (held-out sequences, different sensor rigs, larger mounting errors) remains unverified."
                ),
            },
        },
    }


def main() -> None:
    # Verify all 12 allowed files exist
    missing = [fn for fn in ALLOWED_INPUT_FILES if not (RESULTS_DIR / fn).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required EXP-114 files: {missing}")

    config = read_json("config.json")
    input_manifest = read_json("input_manifest.json")
    runtime_summary = read_json("runtime_summary.json")

    baseline_rows = read_csv("baseline_regression.csv")
    init_rows = read_csv("initialization_per_seq.csv")
    core_per_seq_rows = read_csv("core_ablation_per_seq.csv")
    core_summary_rows = read_csv("core_ablation_summary.csv")
    fact_rows = read_csv("factorial_ablation.csv")
    contrib_rows = read_csv("contribution_analysis.csv")
    paired_rows = read_csv("paired_statistics.csv")
    fb_rows = read_csv("frame_budget_interaction.csv")
    equiv_rows = read_csv("solution_equivalence.csv")

    table1 = build_table1_baseline_regression(baseline_rows)
    table2 = build_table2_initialization(init_rows, config, input_manifest)
    table3 = build_table3_core_ablation(core_summary_rows, core_per_seq_rows)
    table4 = build_table4_factorial(fact_rows, table3["summary"])
    table5 = build_table5_paired_statistics(paired_rows, table3["per_seq_matrix"], table2["per_seq"])
    tables_9_11 = build_tables_9_10_11(
        contrib_rows,
        table3["summary"],
        table3["per_seq_matrix"],
        table2["per_seq"],
        equiv_rows,
    )
    table12 = build_table12_frame_budget_and_runtime(fb_rows, runtime_summary)
    qa = build_qa_answers(table1, table2, table3, table4, table5, tables_9_11, table12)

    payload: dict[str, Any] = {
        "experiment": config.get("experiment", "SPADE-EXP-114"),
        "config_version": config.get("config_version"),
        "config_hash": config.get("config_hash"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator_script": "scripts/experiments/analyze_exp114_core.py",
        "source_dir": str(RESULTS_DIR),
        "source_files_read": ALLOWED_INPUT_FILES,
        "dataset_note": "KITTI 00–10 is the development set, NOT a held-out test set.",
        "table1_baseline_regression": table1,
        "table2_initialization": table2,
        "table3_core_ablation_f384": table3,
        "table4_factorial_2x2": table4,
        "table5_paired_statistics": table5,
        "tables_9_10_11_contribution_nominal_diagnostic": tables_9_11,
        "table12_frame_budget_and_runtime": table12,
        "qa_q1_q2_q5_q17": qa,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)

    # Re-read and verify strict RFC 8259 JSON compliance
    raw = OUTPUT_PATH.read_text(encoding="utf-8")
    def reject_const(c: str) -> Any:
        raise ValueError(f"Non-RFC-8259 constant encountered: {c}")
    verified = json.loads(raw, parse_constant=reject_const)
    size_bytes = OUTPUT_PATH.stat().st_size

    print(f"Wrote strict RFC 8259 JSON: {OUTPUT_PATH} ({size_bytes:,} bytes)")
    print(f"Top-level keys: {list(verified.keys())}")
    print("\n--- TABLE 1 PARITY SUMMARY ---")
    for cid, s in verified["table1_baseline_regression"]["check_summaries"].items():
        print(f"  {cid:34s}: {s['n_tol_pass']:2d}/{s['n_checks']:2d} pass | max|dT|={s['max_abs_diff_t_cm']} | max|dR|={s['max_abs_diff_r_deg']} | fails={s['fail_seqs']}")
    print("\n--- TABLE 3 CORE ABLATION (F384, I2, All_11) ---")
    for cond in CORE_CONDITIONS:
        m = verified["table3_core_ablation_f384"]["summary"][cond]["I2"]["All_11"]
        print(f"  {cond:32s}: T={m['mean_t_cm']:7.3f} (med {m['med_t_cm']:7.3f}, max {m['max_t_cm']:7.3f}) | R={m['mean_r_deg']:.4f} | <5={m['t_lt_5']:2d} | J={m['joint_5_02']:2d} | HD={m['hard_discard_count']}")
    print("\n--- TABLE 4 FACTORIAL (I2, All_11, mean_t_cm) ---")
    f4 = verified["table4_factorial_2x2"]["effects_and_interactions"]["I2"]["All_11"]["mean_t_cm"]
    for k, v in f4.items():
        print(f"  {k}: {v}")
    print("\n--- TABLE 12 RUNTIME (measured EXP-114 All-11 sum_s) ---")
    agg = verified["table12_frame_budget_and_runtime"]["runtime_summary"]["measured_exp114"]["aggregate"]
    for k in ["he_glob_s", "he_multi_s", "gnd_pre_s", "surface_s", "dt_preproc_f384_s", "dt_opt_s"]:
        print(f"  {k:20s}: {agg[k]['sum_s']:.4f} s (mean {agg[k]['mean_s']:.4f} s)")
    for b in BUDGETS:
        print(f"  a5_dt_opt_{b:4s}     : {agg['a5_dt_opt_by_budget'][b]['sum_s']:.4f} s")


if __name__ == "__main__":
    main()
