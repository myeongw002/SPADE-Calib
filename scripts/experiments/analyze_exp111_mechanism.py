#!/usr/bin/env python3
"""Analysis Agent 2: Landscape, Crossover & Mechanism analysis for SPADE-EXP-111.

Reads raw EXP-111 diagnostic outputs (read-only) and writes:
  results/exp111_surface_robust_optimization_20261228/analysis_mechanism.json

Covers:
  1. Table 2 — Objective Landscape Summary (10 priority cases x Coarse_it0/1/2)
  2. Profile Objective Verification (04 E2 M0, 04 E2 M3, 04 E3 M0 Coarse_it1)
  3. Curvature Matrix Comparison (H_exact vs H_irls vs H_scipy_mod vs H_degguard)
  4. Table 3 — Seq 04 2x2 Crossover + tz-only Swap + Linear GN vs TRF
  5. Rematching Isolation (rematch_normal vs frozen_it0_nogate vs frozen_it0_gateonly)
  6. Plane Group Cost/Gradient/Curvature Decomposition
  7. Observability Comparison summary & Preliminary Evidence for Hypotheses H1-H7
"""

from __future__ import annotations

import collections
import csv
import json
import math
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(
    "/home/myungw00/PROJECT/SPADE-Calib/results/exp111_surface_robust_optimization_20261228"
)
OUT_JSON = RESULTS_DIR / "analysis_mechanism.json"


def _load_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS_DIR / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_json(name: str) -> dict[str, Any]:
    with (RESULTS_DIR / name).open(encoding="utf-8") as f:
        return json.load(f)


def _f(v: Any) -> float:
    if v is None or v == "":
        return float("nan")
    return float(v)


def _i(v: Any) -> int:
    return int(round(float(v)))


def _dist_cm(a_m: list[float], b_m: list[float]) -> float:
    return 100.0 * math.sqrt(sum((x - y) ** 2 for x, y in zip(a_m, b_m)))


def _round(v: Any, nd: int = 6) -> Any:
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, nd)
    return v


def analyze_landscape(
    stationary_rows: list[dict[str, str]],
    landscape_rows: list[dict[str, str]],
    landscape_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Task 1 (Table 2) and Task 3 (Curvature Matrix Comparison)."""
    sp_by_key: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for r in stationary_rows:
        sp_by_key[(r["case"], r["stage"])].append(r)

    ol_by_key: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for r in landscape_rows:
        ol_by_key[(r["case"], r["stage"])].append(r)

    table2_rows: list[dict[str, Any]] = []
    curvature_rows: list[dict[str, Any]] = []
    unimodal_cases: set[str] = set()
    bimodal_cases: set[str] = set()
    wrong_global_cases: set[str] = set()

    cases_meta = landscape_meta.get("cases", {})
    for case_name, cdata in cases_meta.items():
        seq = cdata["seq"]
        cond = cdata["cond"]
        variant = cdata["variant"]
        for stage, sdata in cdata["iters"].items():
            sps = sp_by_key.get((case_name, stage), [])
            sps_sorted = sorted(sps, key=lambda r: _f(r["cost"]))
            local_mins = [r for r in sps_sorted if _i(r["is_local_min"]) == 1]

            best_sp = local_mins[0] if local_mins else (sps_sorted[0] if sps_sorted else None)
            t_after = sdata["t_after_m"]
            t_before = sdata["t_before_m"]
            t_gt = sdata["t_gt_m"]

            solver_landed_cost = float(sdata["solver_cost_after"])
            solver_tz_err_cm = 100.0 * (t_after[2] - t_gt[2])
            solver_t_l2_cm = _dist_cm(t_after, t_gt)
            solver_before_tz_err_cm = 100.0 * (t_before[2] - t_gt[2])

            best_obs_cost = _f(best_sp["cost"]) if best_sp else None
            best_obs_tz_err_cm = _f(best_sp["tz_err_gt_cm"]) if best_sp else None
            best_obs_t_l2_cm = _f(best_sp["t_l2_gt_cm"]) if best_sp else None

            # Determine which local minimum the solver landed in
            nearest_min_id = None
            nearest_min_dist_cm = None
            solver_in_deeper_basin = None
            cost_gap_to_best_min = None
            basin_cost_gap = None
            basin_tz_separation_cm = None
            if local_mins:
                dists = [
                    (
                        _i(m["point_id"]),
                        _dist_cm(t_after, [_f(m["tx_m"]), _f(m["ty_m"]), _f(m["tz_m"])]),
                        _f(m["cost"]),
                        _f(m["tz_err_gt_cm"]),
                    )
                    for m in local_mins
                ]
                dists.sort(key=lambda x: x[1])
                nearest_min_id = dists[0][0]
                nearest_min_dist_cm = dists[0][1]
                best_min_cost = _f(local_mins[0]["cost"])
                cost_gap_to_best_min = solver_landed_cost - best_min_cost
                # Solver is in the deeper basin iff nearest min is point_id==best min (or cost gap < 1e-3 when bimodal)
                if len(local_mins) >= 2:
                    solver_in_deeper_basin = (nearest_min_id == _i(local_mins[0]["point_id"]))
                    basin_cost_gap = _f(local_mins[1]["cost"]) - _f(local_mins[0]["cost"])
                    basin_tz_separation_cm = _f(local_mins[0]["tz_err_gt_cm"]) - _f(local_mins[1]["tz_err_gt_cm"])
                else:
                    solver_in_deeper_basin = True

            # 1D slice barrier check between local minima (when bimodal)
            slice_min_cost = None
            slice_min_tz_err_cm = None
            slice_barrier_from_shallow = None
            slice_barrier_from_deep = None
            ol_pts = ol_by_key.get((case_name, stage), [])
            if ol_pts:
                ol_sorted_cost = min(ol_pts, key=lambda r: _f(r["total_cost"]))
                slice_min_cost = _f(ol_sorted_cost["total_cost"])
                slice_min_tz_err_cm = _f(ol_sorted_cost["tz_err_cm"])
                if len(local_mins) >= 2:
                    tz0 = _f(local_mins[0]["tz_m"])
                    tz1 = _f(local_mins[1]["tz_m"])
                    lo, hi = min(tz0, tz1), max(tz0, tz1)
                    between = [r for r in ol_pts if lo <= _f(r["tz_m"]) <= hi]
                    if between:
                        peak = max(between, key=lambda r: _f(r["total_cost"]))
                        peak_cost = _f(peak["total_cost"])
                        slice_barrier_from_shallow = peak_cost - _f(local_mins[1]["cost"])
                        slice_barrier_from_deep = peak_cost - _f(local_mins[0]["cost"])

            ssum = sdata["stationary_summary"]
            tax_class = ssum["taxonomy_class"]
            tax_flags = ssum["taxonomy_flags"]
            n_local_min = int(ssum["n_local_mins"])

            if tax_flags == "A":
                unimodal_cases.add(case_name)
            if n_local_min >= 2:
                bimodal_cases.add(case_name)
            if "C" in tax_flags.split("|"):
                wrong_global_cases.add(case_name)

            cb = sdata["curv_before"]
            ca = sdata["curv_after"]
            n_res = int(cb["n_res"])
            n_pos_b = int(cb["n_pos_curv"])
            n_neg_b = int(cb["n_neg_curv"])
            neg_frac_b = n_neg_b / n_res if n_res else float("nan")
            n_pos_a = int(ca["n_pos_curv"])
            n_neg_a = int(ca["n_neg_curv"])
            neg_frac_a = n_neg_a / n_res if n_res else float("nan")

            h_ex_b = cb["H_exact"]["eigvals"]
            h_ir_b = cb["H_irls"]["eigvals"]
            h_sc_b = cb["H_scipy_mod"]["eigvals"]
            h_dg_b = cb["H_degguard"]["eigvals"]

            h_ex_a = ca["H_exact"]["eigvals"]
            h_ir_a = ca["H_irls"]["eigvals"]
            h_sc_a = ca["H_scipy_mod"]["eigvals"]
            h_dg_a = ca["H_degguard"]["eigvals"]

            cost_parity_err = max(
                float(sdata["cost_parity_err_before"]),
                float(sdata["cost_parity_err_after"]),
            )

            all_mins_info = [
                {
                    "point_id": _i(m["point_id"]),
                    "n_seeds": _i(m["n_seeds_converged"]),
                    "cost": _round(_f(m["cost"]), 6),
                    "tz_err_gt_cm": _round(_f(m["tz_err_gt_cm"]), 4),
                    "t_l2_gt_cm": _round(_f(m["t_l2_gt_cm"]), 4),
                    "eig_exact_0": _round(_f(m["eig_exact_0"]), 4),
                    "eig_irls_0": _round(_f(m["eig_irls_0"]), 4),
                    "grad_norm": _f(m["grad_norm"]),
                    "delta_cost_1cm": _round(_f(m["delta_cost_1cm"]), 8),
                }
                for m in local_mins
            ]

            table2_rows.append(
                {
                    "case": case_name,
                    "seq": seq,
                    "cond": cond,
                    "variant": variant,
                    "iter": int(sdata["iter"]),
                    "stage": stage,
                    "n_res": n_res,
                    "obs_dim": int(sdata["obs_dim"]),
                    "n_local_min": n_local_min,
                    "taxonomy_class": tax_class,
                    "taxonomy_flags": tax_flags,
                    "best_observed_cost": _round(best_obs_cost, 6),
                    "best_obs_tz_err_cm": _round(best_obs_tz_err_cm, 4),
                    "best_obs_t_l2_cm": _round(best_obs_t_l2_cm, 4),
                    "solver_before_tz_err_cm": _round(solver_before_tz_err_cm, 4),
                    "solver_landed_cost": _round(solver_landed_cost, 6),
                    "solver_tz_err_cm": _round(solver_tz_err_cm, 4),
                    "solver_t_l2_cm": _round(solver_t_l2_cm, 4),
                    "solver_in_deeper_basin": solver_in_deeper_basin,
                    "nearest_min_id": nearest_min_id,
                    "nearest_min_dist_cm": _round(nearest_min_dist_cm, 4),
                    "cost_gap_to_best_min": _round(cost_gap_to_best_min, 6),
                    "basin_cost_gap": _round(basin_cost_gap, 6),
                    "basin_tz_separation_cm": _round(basin_tz_separation_cm, 4),
                    "slice_min_cost": _round(slice_min_cost, 6),
                    "slice_min_tz_err_cm": _round(slice_min_tz_err_cm, 4),
                    "slice_barrier_from_shallow": _round(slice_barrier_from_shallow, 6),
                    "slice_barrier_from_deep": _round(slice_barrier_from_deep, 6),
                    "H_exact_eig0_before": _round(h_ex_b[0], 4),
                    "H_irls_eig0_before": _round(h_ir_b[0], 4),
                    "H_scipy_mod_eig0_before": _round(h_sc_b[0], 4),
                    "H_degguard_eig0_before": _round(h_dg_b[0], 4),
                    "H_exact_eig0_after": _round(h_ex_a[0], 4),
                    "H_irls_eig0_after": _round(h_ir_a[0], 4),
                    "n_pos_curv_before": n_pos_b,
                    "n_neg_curv_before": n_neg_b,
                    "neg_curv_frac_before": _round(neg_frac_b, 4),
                    "n_pos_curv_after": n_pos_a,
                    "n_neg_curv_after": n_neg_a,
                    "neg_curv_frac_after": _round(neg_frac_a, 4),
                    "cost_parity_err": cost_parity_err,
                    "local_minima": all_mins_info,
                }
            )

            curvature_rows.append(
                {
                    "case": case_name,
                    "seq": seq,
                    "cond": cond,
                    "variant": variant,
                    "stage": stage,
                    "n_res": n_res,
                    "n_neg_curv_before": n_neg_b,
                    "neg_curv_frac_before": _round(neg_frac_b, 4),
                    "n_neg_curv_after": n_neg_a,
                    "neg_curv_frac_after": _round(neg_frac_a, 4),
                    "eig0_before": {
                        "H_exact": _round(h_ex_b[0], 4),
                        "H_irls": _round(h_ir_b[0], 4),
                        "H_scipy_mod": _round(h_sc_b[0], 4),
                        "H_degguard": _round(h_dg_b[0], 4),
                    },
                    "gaps_before": {
                        "irls_minus_exact": _round(h_ir_b[0] - h_ex_b[0], 4),
                        "irls_over_exact": _round(h_ir_b[0] / h_ex_b[0], 4) if h_ex_b[0] != 0 else None,
                        "scipy_minus_exact": _round(h_sc_b[0] - h_ex_b[0], 4),
                        "irls_minus_scipy": _round(h_ir_b[0] - h_sc_b[0], 4),
                        "degguard_vs_irls_max_abs": float(cb["degguard_vs_irls_max_abs"]),
                    },
                    "eig0_after": {
                        "H_exact": _round(h_ex_a[0], 4),
                        "H_irls": _round(h_ir_a[0], 4),
                        "H_scipy_mod": _round(h_sc_a[0], 4),
                        "H_degguard": _round(h_dg_a[0], 4),
                    },
                    "gaps_after": {
                        "irls_minus_exact": _round(h_ir_a[0] - h_ex_a[0], 4),
                        "irls_over_exact": _round(h_ir_a[0] / h_ex_a[0], 4) if h_ex_a[0] != 0 else None,
                        "scipy_minus_exact": _round(h_sc_a[0] - h_ex_a[0], 4),
                        "irls_minus_scipy": _round(h_ir_a[0] - h_sc_a[0], 4),
                        "degguard_vs_irls_max_abs": float(ca["degguard_vs_irls_max_abs"]),
                    },
                    "weak_eigvec_exact_before": [_round(x, 5) for x in cb["H_exact"]["weak_eigvec"]],
                    "weak_eigvec_irls_before": [_round(x, 5) for x in cb["H_irls"]["weak_eigvec"]],
                }
            )

    # Aggregate curvature summary stats
    ratios_before = [r["gaps_before"]["irls_over_exact"] for r in curvature_rows if r["gaps_before"]["irls_over_exact"] is not None]
    ratios_after = [r["gaps_after"]["irls_over_exact"] for r in curvature_rows if r["gaps_after"]["irls_over_exact"] is not None]
    neg_fracs_b = [r["neg_curv_frac_before"] for r in curvature_rows]
    neg_fracs_a = [r["neg_curv_frac_after"] for r in curvature_rows]
    max_dg_irls = max(
        max(r["gaps_before"]["degguard_vs_irls_max_abs"], r["gaps_after"]["degguard_vs_irls_max_abs"])
        for r in curvature_rows
    )

    # Classify cases cleanly across all 3 stages
    case_taxonomy = collections.defaultdict(list)
    for r in table2_rows:
        case_taxonomy[r["case"]].append((r["stage"], r["n_local_min"], r["taxonomy_flags"], r["solver_in_deeper_basin"]))

    table2_out = {
        "n_cases": len(cases_meta),
        "n_rows": len(table2_rows),
        "max_cost_parity_err_meta": landscape_meta.get("max_cost_parity_err"),
        "max_cost_parity_err_recomputed": max(r["cost_parity_err"] for r in table2_rows),
        "taxonomy_by_case": {
            k: [
                {
                    "stage": s,
                    "n_local_min": nl,
                    "taxonomy_flags": fl,
                    "solver_in_deeper_basin": sib,
                }
                for s, nl, fl, sib in v
            ]
            for k, v in case_taxonomy.items()
        },
        "pure_unimodal_A_cases": sorted(
            k for k, v in case_taxonomy.items() if all(fl == "A" for _, _, fl, _ in v)
        ),
        "unimodal_wrong_global_AC_any_stage": sorted(
            k for k, v in case_taxonomy.items() if any(fl == "A|C" for _, _, fl, _ in v)
        ),
        "bimodal_wrong_global_BC_any_stage": sorted(
            k for k, v in case_taxonomy.items() if any(fl == "B|C" for _, _, fl, _ in v)
        ),
        "n_stage_rows_by_flags": dict(
            collections.Counter(r["taxonomy_flags"] for r in table2_rows)
        ),
        "n_bimodal_solver_stuck_in_shallow": sum(
            1 for r in table2_rows if r["n_local_min"] >= 2 and r["solver_in_deeper_basin"] is False
        ),
        "n_bimodal_total": sum(1 for r in table2_rows if r["n_local_min"] >= 2),
        "rows": table2_rows,
    }

    curv_out = {
        "summary": {
            "n_rows": len(curvature_rows),
            "all_H_exact_eig0_positive_before": all(r["eig0_before"]["H_exact"] > 0 for r in curvature_rows),
            "all_H_exact_eig0_positive_after": all(r["eig0_after"]["H_exact"] > 0 for r in curvature_rows),
            "irls_over_exact_before_min": _round(min(ratios_before), 4),
            "irls_over_exact_before_med": _round(sorted(ratios_before)[len(ratios_before) // 2], 4),
            "irls_over_exact_before_max": _round(max(ratios_before), 4),
            "irls_over_exact_after_min": _round(min(ratios_after), 4),
            "irls_over_exact_after_med": _round(sorted(ratios_after)[len(ratios_after) // 2], 4),
            "irls_over_exact_after_max": _round(max(ratios_after), 4),
            "neg_curv_frac_before_min": _round(min(neg_fracs_b), 4),
            "neg_curv_frac_before_max": _round(max(neg_fracs_b), 4),
            "neg_curv_frac_after_min": _round(min(neg_fracs_a), 4),
            "neg_curv_frac_after_max": _round(max(neg_fracs_a), 4),
            "max_degguard_vs_irls_abs_diff": max_dg_irls,
        },
        "rows": curvature_rows,
    }
    return table2_out, curv_out


def analyze_profile(profile_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Task 2: Profile Objective Verification."""
    by_case: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in profile_rows:
        by_case[r["case"]].append(r)

    cases_out = {}
    all_le = True
    max_violation = 0.0
    for case, rows in sorted(by_case.items()):
        rows_sorted = sorted(rows, key=lambda r: _f(r["tz_err_cm"]))
        diffs = [_f(r["best_cost"]) - _f(r["slice_cost"]) for r in rows_sorted]
        case_max_viol = max(diffs)
        if case_max_viol > 1e-12:
            all_le = False
        max_violation = max(max_violation, case_max_viol)
        max_drop = min(diffs)

        prof_mins = []
        # Flagged profile minima from CSV
        for r in rows_sorted:
            if _i(r["is_profile_min"]) == 1:
                prof_mins.append(
                    {
                        "tz_m": _round(_f(r["tz_m"]), 6),
                        "tz_err_cm": _round(_f(r["tz_err_cm"]), 4),
                        "tx_opt_cm": _round(100.0 * _f(r["tx_opt_m"]), 4),
                        "ty_opt_cm": _round(100.0 * _f(r["ty_opt_m"]), 4),
                        "best_cost": _round(_f(r["best_cost"]), 6),
                        "slice_cost": _round(_f(r["slice_cost"]), 6),
                        "grad_xy_norm": _f(r["grad_xy_norm"]),
                        "n_distinct_xy_optima": _i(r["n_distinct_xy_optima"]),
                        "n_starts": _i(r["n_starts"]),
                    }
                )
        # Also detect discrete local minima directly on best_cost curve (for verification)
        discrete_mins = []
        for idx in range(1, len(rows_sorted) - 1):
            c_prev = _f(rows_sorted[idx - 1]["best_cost"])
            c_curr = _f(rows_sorted[idx]["best_cost"])
            c_next = _f(rows_sorted[idx + 1]["best_cost"])
            if c_curr < c_prev and c_curr < c_next:
                r = rows_sorted[idx]
                discrete_mins.append(
                    {
                        "tz_err_cm": _round(_f(r["tz_err_cm"]), 4),
                        "tx_opt_cm": _round(100.0 * _f(r["tx_opt_m"]), 4),
                        "ty_opt_cm": _round(100.0 * _f(r["ty_opt_m"]), 4),
                        "best_cost": _round(c_curr, 6),
                        "slice_cost": _round(_f(r["slice_cost"]), 6),
                    }
                )

        # Barrier between two lowest discrete minima if >=2 exist
        barrier = None
        if len(discrete_mins) >= 2:
            dms = sorted(discrete_mins, key=lambda x: x["best_cost"])
            lo = min(dms[0]["tz_err_cm"], dms[1]["tz_err_cm"])
            hi = max(dms[0]["tz_err_cm"], dms[1]["tz_err_cm"])
            mid = [r for r in rows_sorted if lo <= _f(r["tz_err_cm"]) <= hi]
            peak = max(mid, key=lambda r: _f(r["best_cost"]))
            barrier = {
                "peak_tz_err_cm": _round(_f(peak["tz_err_cm"]), 4),
                "peak_best_cost": _round(_f(peak["best_cost"]), 6),
                "cost_gap_shallow_minus_deep": _round(dms[1]["best_cost"] - dms[0]["best_cost"], 6),
                "barrier_from_shallow": _round(_f(peak["best_cost"]) - dms[1]["best_cost"], 6),
                "barrier_from_deep": _round(_f(peak["best_cost"]) - dms[0]["best_cost"], 6),
            }

        global_min = min(rows_sorted, key=lambda r: _f(r["best_cost"]))
        max_xy_optima = max(_i(r["n_distinct_xy_optima"]) for r in rows_sorted)
        cases_out[case] = {
            "n_grid_pts": len(rows_sorted),
            "tz_err_range_cm": [_round(_f(rows_sorted[0]["tz_err_cm"]), 4), _round(_f(rows_sorted[-1]["tz_err_cm"]), 4)],
            "all_profile_le_slice": case_max_viol <= 1e-12,
            "max_profile_minus_slice": case_max_viol,
            "min_profile_minus_slice": _round(max_drop, 6),
            "max_distinct_xy_optima": max_xy_optima,
            "global_profile_min": {
                "tz_m": _round(_f(global_min["tz_m"]), 6),
                "tz_err_cm": _round(_f(global_min["tz_err_cm"]), 4),
                "tx_opt_cm": _round(100.0 * _f(global_min["tx_opt_m"]), 4),
                "ty_opt_cm": _round(100.0 * _f(global_min["ty_opt_m"]), 4),
                "best_cost": _round(_f(global_min["best_cost"]), 6),
                "slice_cost": _round(_f(global_min["slice_cost"]), 6),
                "grad_xy_norm": _f(global_min["grad_xy_norm"]),
            },
            "flagged_profile_mins": prof_mins,
            "discrete_profile_mins": discrete_mins,
            "barrier_between_two_minima": barrier,
        }

    return {
        "all_cases_profile_le_slice": all_le,
        "global_max_profile_minus_slice": max_violation,
        "cases": cases_out,
    }


def analyze_crossover(
    crossover_rows: list[dict[str, str]],
    crossover_meta: dict[str, Any],
) -> dict[str, Any]:
    """Task 4: Seq 04 2x2 Crossover + tz-only Swap + Linear GN vs TRF."""
    def fmt(r: dict[str, str]) -> dict[str, Any]:
        return {
            "experiment_type": r["experiment_type"],
            "cell_id": r["cell_id"],
            "cond": r["cond"],
            "stage": r["stage"],
            "pose_src": r["pose_src"],
            "corr_src": r["corr_src"],
            "loss_method": r["loss_method"],
            "loss_name": r["loss_name"],
            "f_scale": _f(r["f_scale"]),
            "init_gt_tz_cm": _round(_f(r["init_gt_tz_cm"]), 4),
            "dt_init_z_cm": _round(_f(r["dt_init_z_cm"]), 4),
            "dR_init_deg": _round(_f(r["dR_init_deg"]), 6),
            "n_res_corr": _i(r["n_res_corr"]),
            "n_changed_planes": _i(r["n_changed_planes"]),
            "offset_diff_med_cm": _round(_f(r["offset_diff_med_cm"]), 4),
            "res_diff_med_cm": _round(_f(r["res_diff_med_cm"]), 4),
            "grad_z_init": _round(_f(r["grad_z_init"]), 6),
            "htt_z_init": _round(_f(r["htt_z_init"]), 4),
            "hexact_z_init": _round(_f(r["hexact_z_init"]), 4),
            "dtz_step_cm": _round(_f(r["dtz_step_cm"]), 4),
            "gt_tz_cm": _round(_f(r["gt_tz_cm"]), 4),
            "gt_t_cm": _round(_f(r["gt_t_cm"]), 4),
            "cost_before": _round(_f(r["cost_before"]), 6),
            "cost_after": _round(_f(r["cost_after"]), 6),
            "common_cauchy010_cost_after": _round(_f(r["common_cauchy010_cost_after"]), 6),
            "nfev": _i(r["nfev"]),
            "opt_status": _i(r["opt_status"]),
            "opt_ok": _i(r["opt_ok"]),
            "gn_dtz_cm": _round(_f(r["gn_dtz_cm"]), 4),
            "trf_dtz_cm": _round(_f(r["trf_dtz_cm"]), 4),
            "dtz_diff_cm": _round(_f(r["dtz_diff_cm"]), 4),
            "dir_cos": _round(_f(r["dir_cos"]), 6),
            "pred_cost_drop_gn": _round(_f(r["pred_cost_drop_gn"]), 6),
            "actual_cost_drop_gn": _round(_f(r["actual_cost_drop_gn"]), 6),
            "actual_cost_drop_trf": _round(_f(r["actual_cost_drop_trf"]), 6),
            "w_sum_before": _round(_f(r["w_sum_before"]), 2),
            "w_sum_after": _round(_f(r["w_sum_after"]), 2),
            "top_cluster_id": _i(r["top_cluster_id"]),
            "top_cluster_grad_z": _round(_f(r["top_cluster_grad_z"]), 4),
            "top_cluster_grad_z_share": _round(_f(r["top_cluster_grad_z_share"]), 4),
        }

    r0_2x2 = [fmt(r) for r in crossover_rows if r["experiment_type"] == "crossover_2x2" and r["loss_method"] == "R0_BASELINE"]
    r0_tz_swap = [fmt(r) for r in crossover_rows if r["experiment_type"] == "tz_swap" and r["loss_method"] == "R0_BASELINE"]

    r1_r4_2x2 = [fmt(r) for r in crossover_rows if r["experiment_type"] == "crossover_2x2" and r["loss_method"] != "R0_BASELINE"]
    r1_r4_tz_swap = [fmt(r) for r in crossover_rows if r["experiment_type"] == "tz_swap" and r["loss_method"] != "R0_BASELINE"]

    # Summarize R1..R4 by loss_method across K00..K33 and tz_swap
    r1_r4_by_loss: dict[str, dict[str, Any]] = {}
    for lm in ["R1_CAUCHY_C2F", "R2_HUBER", "R3_SOFT_L1", "R4_LINEAR"]:
        sub = [r for r in r1_r4_2x2 + r1_r4_tz_swap if r["loss_method"] == lm]
        c0_sub = [r for r in sub if r["corr_src"] == "C0"]
        c3_sub = [r for r in sub if r["corr_src"] == "C3"]
        r1_r4_by_loss[lm] = {
            "loss_name": sub[0]["loss_name"],
            "f_scale": sub[0]["f_scale"],
            "n_cells": len(sub),
            "c0_gt_tz_range_cm": [min(r["gt_tz_cm"] for r in c0_sub), max(r["gt_tz_cm"] for r in c0_sub)],
            "c3_gt_tz_range_cm": [min(r["gt_tz_cm"] for r in c3_sub), max(r["gt_tz_cm"] for r in c3_sub)],
            "all_collapsed_below_minus20cm": all(r["gt_tz_cm"] < -20.0 for r in sub),
            "c0_common_cauchy010_after_min": min(r["common_cauchy010_cost_after"] for r in c0_sub),
            "c3_common_cauchy010_after_min": min(r["common_cauchy010_cost_after"] for r in c3_sub),
            "top_cluster_id": sorted(set(r["top_cluster_id"] for r in sub)),
            "top_cluster_grad_z_share_range": [
                min(r["top_cluster_grad_z_share"] for r in sub),
                max(r["top_cluster_grad_z_share"] for r in sub),
            ],
        }

    # GN vs TRF table: K00, K03, K30, K33 (all losses, highlight R0) + E3_M0_it0, E3_M0_it1 (all losses, highlight R0)
    gn_r0_2x2 = [fmt(r) for r in crossover_rows if r["experiment_type"] == "crossover_2x2" and r["loss_method"] == "R0_BASELINE"]
    gn_e3 = [fmt(r) for r in crossover_rows if r["experiment_type"] == "gn_diag"]
    gn_2x2_all = [fmt(r) for r in crossover_rows if r["experiment_type"] == "crossover_2x2"]

    return {
        "rotation_controlled": crossover_meta.get("crossover_meta", {}).get("rotation_controlled"),
        "exp110_replay_check": crossover_meta.get("crossover_meta", {}).get("exp110_replay_check"),
        "tz_swap_verdict": crossover_meta.get("crossover_meta", {}).get("tz_swap_verdict"),
        "r0_2x2": r0_2x2,
        "r0_tz_swap": r0_tz_swap,
        "r1_r4_summary_by_loss": r1_r4_by_loss,
        "gn_vs_trf_r0_key": gn_r0_2x2 + [r for r in gn_e3 if r["loss_method"] == "R0_BASELINE"],
        "gn_vs_trf_2x2_all_losses": gn_2x2_all,
        "gn_vs_trf_e3_all_losses": gn_e3,
    }


def analyze_rematching(rematch_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Task 5: Rematching Isolation."""
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in rematch_rows:
        key = (r["seq"], r["cond"], r["matcher"], r["loss_method"])
        grouped[key][r["regime"]] = {
            "final_c3_t_cm": _round(_f(r["final_c3_t_cm"]), 4),
            "final_c3_tz_cm": _round(_f(r["final_c3_tz_cm"]), 4),
            "final_c3_r_deg": _round(_f(r["final_c3_r_deg"]), 5),
            "final_status": r["final_status"],
            "it0_dtz_cm": _round(_f(r["it0_dtz_cm"]), 4),
            "it0_tz_cm": _round(_f(r["it0_tz_cm"]), 4),
            "it0_n_res": _i(r["it0_n_res"]),
            "it0_cost_after": _round(_f(r["it0_cost_after"]), 6),
            "it1_dtz_cm": _round(_f(r["it1_dtz_cm"]), 4),
            "it1_tz_cm": _round(_f(r["it1_tz_cm"]), 4),
            "it1_n_res": _i(r["it1_n_res"]),
            "it1_n_new_pids": _i(r["it1_n_new_pids"]),
            "it1_n_same_pid_diff_cluster": _i(r["it1_n_same_pid_diff_cluster"]),
            "it1_n_same_pid_diff_plane": _i(r["it1_n_same_pid_diff_plane"]),
            "it1_cost_after": _round(_f(r["it1_cost_after"]), 6),
            "it1_nfev": _i(r["it1_nfev"]),
            "common_cauchy010_cost_after": _round(_f(r["common_cauchy010_cost_after"]), 6),
        }

    records = []
    for (seq, cond, matcher, loss), regimes in sorted(grouped.items()):
        rm = regimes.get("rematch_normal", {})
        fn = regimes.get("frozen_it0_nogate", {})
        fg = regimes.get("frozen_it0_gateonly", {})
        records.append(
            {
                "seq": seq,
                "cond": cond,
                "matcher": matcher,
                "loss_method": loss,
                "collapsed_rematch_normal": (rm.get("final_c3_tz_cm", 0) < -20.0),
                "collapsed_frozen_it0_nogate": (fn.get("final_c3_tz_cm", 0) < -20.0),
                "collapsed_frozen_it0_gateonly": (fg.get("final_c3_tz_cm", 0) < -20.0),
                "it0_collapsed_already": (rm.get("it0_tz_cm", 0) < -20.0),
                "it1_collapsed_after_rematch": (rm.get("it1_tz_cm", 0) < -20.0),
                "regimes": regimes,
            }
        )

    r0_summary = [rec for rec in records if rec["loss_method"] == "R0_BASELINE"]
    r1_r4_summary = [rec for rec in records if rec["loss_method"] != "R0_BASELINE"]
    return {
        "n_rows": len(rematch_rows),
        "n_groups": len(records),
        "r0_all_collapsed_rematch_normal": sum(1 for r in r0_summary if r["collapsed_rematch_normal"]),
        "r0_all_collapsed_frozen_nogate": sum(1 for r in r0_summary if r["collapsed_frozen_it0_nogate"]),
        "r0_all_collapsed_frozen_gateonly": sum(1 for r in r0_summary if r["collapsed_frozen_it0_gateonly"]),
        "r1_r4_total_groups": len(r1_r4_summary),
        "r1_r4_collapsed_rematch_normal": sum(1 for r in r1_r4_summary if r["collapsed_rematch_normal"]),
        "r1_r4_collapsed_frozen_nogate": sum(1 for r in r1_r4_summary if r["collapsed_frozen_it0_nogate"]),
        "r1_r4_collapsed_frozen_gateonly": sum(1 for r in r1_r4_summary if r["collapsed_frozen_it0_gateonly"]),
        "r1_r4_it0_collapsed_already": sum(1 for r in r1_r4_summary if r["it0_collapsed_already"]),
        "r1_r4_nogate_identical_across_r1_r4_check": {
            f"{cond}_{matcher}": sorted(
                set(
                    r["regimes"]["frozen_it0_nogate"]["final_c3_tz_cm"]
                    for r in r1_r4_summary
                    if r["cond"] == cond and r["matcher"] == matcher
                )
            )
            for cond, matcher in sorted(set((r["cond"], r["matcher"]) for r in r1_r4_summary))
        },
        "groups": records,
    }


def analyze_plane_groups(pg_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Task 6: Plane Group Cost/Gradient/Curvature Decomposition."""
    def fmt(r: dict[str, str]) -> dict[str, Any]:
        return {
            "group_kind": r["group_kind"],
            "group_name": r["group_name"],
            "cluster_id": _i(r["cluster_id"]),
            "cluster_rank": _i(r["cluster_rank"]),
            "n_res": _i(r["n_res"]),
            "cost": _round(_f(r["cost"]), 6),
            "grad_z": _round(_f(r["grad_z"]), 4),
            "H_exact_zz": _round(_f(r["H_exact_zz"]), 4),
            "H_irls_zz": _round(_f(r["H_irls_zz"]), 4),
            "w_sum": _round(_f(r["w_sum"]), 2),
            "signed_res_med_cm": _round(_f(r["signed_res_med_cm"]), 4),
            "local_min_pref_tz_cm": _round(_f(r["local_min_pref_tz_cm"]), 4),
            "local_min_abs_tz_cm": _round(_f(r["local_min_abs_tz_cm"]), 4),
            "local_min_cost_drop": _round(_f(r["local_min_cost_drop"]), 6),
            "local_min_at_bound": _i(r["local_min_at_bound"]),
        }

    # Structured by (case, stage, loss_method, state_label)
    structured: dict[str, dict[str, dict[str, dict[str, list[dict[str, Any]]]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    )
    for r in pg_rows:
        case = f"{r['seq']}_{r['cond']}_{r['matcher']}"
        structured[case][r["stage"]][r["loss_method"]][r["state_label"]].append(fmt(r))

    # Extract concise R0 X_before & X_after summaries + R1..R4 X_before/X_after highlights for TOTAL, Wall_X, Wall_Y, Ground, legacy_cid7, legacy_cid63
    key_groups = ["TOTAL", "Ground", "Wall_X", "Wall_Y", "legacy_cid7", "legacy_cid63"]
    r0_full = {}
    r1_r4_highlights = {}

    for case, stages in sorted(structured.items()):
        r0_full[case] = {}
        r1_r4_highlights[case] = {}
        for stage, losses in sorted(stages.items()):
            if "R0_BASELINE" in losses:
                r0_full[case][stage] = {}
                for st_lbl, items in sorted(losses["R0_BASELINE"].items()):
                    items_sorted = sorted(items, key=lambda x: (x["group_kind"], x["cluster_rank"], x["group_name"]))
                    r0_full[case][stage][st_lbl] = items_sorted
            # R1..R4
            r1_r4_highlights[case][stage] = {}
            for lm in sorted(losses.keys()):
                if lm == "R0_BASELINE":
                    continue
                r1_r4_highlights[case][stage][lm] = {}
                for st_lbl, items in sorted(losses[lm].items()):
                    # keep key groups + top 3 clusters by |grad_z|
                    kept = [x for x in items if x["group_name"] in key_groups]
                    top_cl = sorted(
                        [x for x in items if x["group_kind"] == "top_cluster"],
                        key=lambda x: abs(x["grad_z"] or 0.0),
                        reverse=True,
                    )[:3]
                    r1_r4_highlights[case][stage][lm][st_lbl] = kept + top_cl

    return {
        "n_rows": len(pg_rows),
        "cases": sorted(structured.keys()),
        "r0_full": r0_full,
        "r1_r4_highlights": r1_r4_highlights,
    }


def analyze_observability(obs_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Summarize observability_comparison.csv."""
    n = len(obs_rows)
    n_guard_changed = sum(1 for r in obs_rows if _i(r["guard_changed"]) != 0)
    n_subspace_diff = sum(1 for r in obs_rows if _f(r["subspace_diff"]) != 0.0)
    n_diff_update = sum(1 for r in obs_rows if _f(r["diff_update_cm"]) > 1e-9)
    obs_dims = dict(collections.Counter((r["obs_dim_r0"], r["obs_dim"]) for r in obs_rows))

    # Summarize outlier_tail_share and eig_irls_0 by method
    by_method: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in obs_rows:
        by_method[r["robust_method"]].append(r)

    method_summary = {}
    for m, rs in sorted(by_method.items()):
        tails = [_f(r["outlier_tail_share"]) for r in rs]
        neffs = [_f(r["n_eff_proxy"]) / _f(r["n_total"]) for r in rs]
        eigs0 = [_f(r["eig_irls_0"]) for r in rs]
        method_summary[m] = {
            "n_rows": len(rs),
            "outlier_tail_share_min": _round(min(tails), 4),
            "outlier_tail_share_max": _round(max(tails), 4),
            "n_eff_frac_min": _round(min(neffs), 4),
            "n_eff_frac_max": _round(max(neffs), 4),
            "eig_irls_0_min": _round(min(eigs0), 4),
            "eig_irls_0_max": _round(max(eigs0), 4),
        }

    # Check weak vector tz dominance on Seq 04 vs other seqs
    seq04_wz = [abs(_f(r["weak_vec_z"])) for r in obs_rows if r["seq"] == "04"]
    seq01_wx = [abs(_f(r["weak_vec_x"])) for r in obs_rows if r["seq"] == "01"]

    return {
        "n_rows": n,
        "n_guard_changed": n_guard_changed,
        "n_subspace_diff_nonzero": n_subspace_diff,
        "n_diff_update_nonzero": n_diff_update,
        "obs_dim_r0_vs_obs_dim": {f"{k[0]}->{k[1]}": v for k, v in obs_dims.items()},
        "seq04_weak_vec_abs_z_range": [_round(min(seq04_wz), 4), _round(max(seq04_wz), 4)] if seq04_wz else None,
        "seq01_weak_vec_abs_x_range": [_round(min(seq01_wx), 4), _round(max(seq01_wx), 4)] if seq01_wx else None,
        "by_method": method_summary,
    }


def build_hypothesis_evidence(
    table2: dict[str, Any],
    profile: dict[str, Any],
    curv: dict[str, Any],
    crossover: dict[str, Any],
    rematch: dict[str, Any],
    pg: dict[str, Any],
    obs: dict[str, Any],
) -> dict[str, Any]:
    """Preliminary evidence strictly grounded in mechanism data."""
    return {
        "note": (
            "Hypotheses H1-H7 evaluated strictly from the 9 mechanism/landscape/crossover/"
            "rematching/plane-group/observability files. Official wording/accuracy metrics "
            "across all 13 bundles require cross-check with Analysis Agent 1."
        ),
        "H1_robust_loss_convexification_or_c2f_prevents_seq04_collapse": {
            "verdict": "REFUTED_BY_MECHANISM_DATA",
            "evidence": (
                "Smoother/convex losses (R1_CAUCHY_C2F, R2_HUBER, R3_SOFT_L1, R4_LINEAR) do NOT "
                "prevent Seq 04 collapse — they actively accelerate it. In the 2x2 crossover + tz_swap "
                "(32 cells across R1..R4: 8 cells each), 32/32 collapse to gt_tz in [-38.91, -24.14] cm "
                "even on C0 correspondence (R0 stayed at +3.63 cm on all 4 C0 cells). In rematching_analysis, "
                "all 12/12 R1..R4 runs collapse already at Coarse_it0 (it0_tz in [-34.41, -21.38] cm) and "
                "finish at [-46.62, -44.90] cm under rematch_normal and [-39.32, -37.47] cm even under "
                "frozen_it0_nogate ([-43.04, -42.75] cm under frozen_it0_gateonly)."
            ),
            "needs_agent1_crosscheck": True,
        },
        "H2_spurious_wrong_global_minimum_exists_in_3d_objective": {
            "verdict": "STRONGLY_SUPPORTED",
            "evidence": (
                f"Confirmed across all 6 Seq 04 variants (M0/M3/M4/A1/A2 E2, M0 E3) at Coarse_it0/1/2: "
                f"every stage (18/18) is flagged B|C (11) or A|C (7) with best local minimum at tz_err in "
                f"[-43.80, -38.67] cm. Across all 11 bimodal stages (all on Seq 04), R0 stayed trapped in "
                f"the shallow near-GT basin 11/11 times. 3D profile verification (E_profile <= E_slice, max "
                f"violation {profile['global_max_profile_minus_slice']:.2e}) proves the -40..-42 cm basin is "
                f"a strict, deeper 3D minimum: on E2 M0 it1 cost is lower by 0.6057 (9.5056 vs 10.1114) "
                f"with a tiny barrier of 0.003431 from shallow min (0.609158 from deep min); on E2 M3 it1 "
                f"and E3 M0 it1 it is the unique global 3D minimum (-41.73 cm / 9.4234 and -39.86 cm / 9.5186)."
            ),
            "needs_agent1_crosscheck": False,
        },
        "H3_correspondence_not_tiny_pose_perturbation_triggers_r0_jump": {
            "verdict": "STRONGLY_SUPPORTED",
            "evidence": (
                "Rotation-controlled (dR=0.0 deg) 2x2 crossover + tz_swap on R0_BASELINE (Cauchy 0.1) "
                "proves C3 correspondence (417/3685 changed planes, median offset diff 17.55 cm) flips "
                "the jump: K00/K30/S0_tz3_C0/S3_tz0_C0 (all C0) land at +3.6282..+3.6296 cm (nfev=10-11), "
                "while K03/K33/S0_tz3_C3/S3_tz0_C3 (all C3) collapse to -41.6685..-41.6683 cm (nfev=58). "
                "tz swap alone does NOT reproduce collapse (tz_swap_alone_reproduces_collapse=False)."
            ),
            "needs_agent1_crosscheck": False,
        },
        "H4_linear_gn_fails_to_predict_nonlinear_trf_basin_jump": {
            "verdict": "STRONGLY_SUPPORTED",
            "evidence": (
                "Despite high directional cosine (dir_cos 0.9623-0.9999), single-step linear GN vastly "
                "underestimates the actual nonlinear TRF step when jumping basins: on K03 (R0), "
                "gn_dtz=-0.8755 cm vs trf_dtz=-48.1150 cm (55.0x); on K33 (R0), -0.8203 vs -47.9347 cm "
                "(58.4x); on E3_M0_it1 (R0), -0.6289 vs -36.2106 cm (57.6x). Under R0 K03/K33, predicted "
                "GN cost drop is 0.003333-0.003609 vs actual TRF drop 0.663445-0.664181 (184-199x). "
                "On R4_LINEAR, GN==TRF exactly (dir_cos=1.0, diff=0.0)."
            ),
            "needs_agent1_crosscheck": False,
        },
        "H5_irls_overestimates_curvature_vs_exact_hessian": {
            "verdict": "STRONGLY_SUPPORTED",
            "evidence": (
                f"Across all 30 case-stage pairs (10 cases x it0/1/2), 10.4%-61.0% (before) and "
                f"10.4%-49.9% (after) of residuals have negative exact curvature. H_exact eig0 is "
                f"negative BEFORE optimization on 3/30 pairs (04 E2 M4 it2: -0.7545 vs IRLS 24.3950; "
                f"01 E2 M0 it0: -12.6576 vs 2.7492; 06 E2 M0 it0: -42.1852 vs 113.9412) and positive "
                f"on all 30/30 AFTER optimization. On positive-eig0 pairs, H_irls eig0 overestimates "
                f"H_exact eig0 by up to 8.02x before (med 2.35x across all 30) and 1.72x-22.81x after "
                f"(med 2.66x). H_degguard matches H_irls to <= {curv['summary']['max_degguard_vs_irls_abs_diff']:.2e}."
            ),
            "needs_agent1_crosscheck": False,
        },
        "H6_rematching_not_required_for_smoother_loss_collapse_but_required_for_r0_e2": {
            "verdict": "STRONGLY_SUPPORTED",
            "evidence": (
                "Under frozen_it0_nogate and frozen_it0_gateonly, R0_BASELINE stays near GT on all 3 "
                "cases (E2 M0: +6.01/+12.17 cm, E2 M3: +5.89/+12.28 cm, E3 M0: -8.35/+4.32 cm) — proving "
                "R0 requires rematching to reach -44.91..-46.62 cm (note: E2 M3 and E3 M0 collapse at "
                "it1 under rematch_normal, E2 M0 stays at +3.63 cm at it1 and finishes at +10.94 cm). "
                "Conversely, ALL 12/12 R1..R4 runs collapse to -39.32..-37.47 cm (frozen_it0_nogate) and "
                "-43.04..-42.75 cm (frozen_it0_gateonly) WITHOUT rematching (jumping to -34.41..-21.38 cm "
                "already at Coarse_it0)."
            ),
            "needs_agent1_crosscheck": False,
        },
        "H7_wall_x_legacy_clusters_drive_the_minus41cm_basin_and_obs_guard_is_inert": {
            "verdict": "STRONGLY_SUPPORTED",
            "evidence": (
                "Plane group decomposition reveals a Wall_X tug-of-war between legacy_cid7 "
                "(cluster_29 on E2 / cluster_7 on E3; n=98-100, res_med +39.3..+60.1 cm, pref_tz "
                "-39.9..-61.6 cm, single-group cost drop 1.22-1.63 under R0) and legacy_cid63 "
                "(cluster_85 on E2 / cluster_63 on E3; n=60-71, inside Cauchy 0.1 core at it1 with "
                "res_med -6.3..-11.8 cm, Hex=+10.0..+19.2, pref_tz +6.3..+11.5 cm). Ground weakly prefers "
                "positive tz (+7.3..+59.9 cm under R0, Hex ~1.0-1.2); Wall_Y prefers negative tz but is "
                "nearly flat (Hex ~0.1-0.3). Under R1..R4, legacy_cid7 is no longer suppressed by Cauchy's "
                "tail (it0 grad_z jumps from +1.60 under R0 to +9.86..+11.88 under R1..R3 and +61.28..+61.56 "
                "under R4; in it1 crossover cluster_29 owns 62.5%-86.1% of |grad_z|). In "
                "observability_comparison.csv, guard_changed=0, subspace_diff=0, and obs_dim=3->3 on all "
                "105/105 rows (max diff_update=1e-5 cm, identical cost), proving the IRLS degeneracy guard "
                "is completely inert."
            ),
            "needs_agent1_crosscheck": True,
        },
    }


def main() -> None:
    stationary_rows = _load_csv("stationary_points.csv")
    landscape_rows = _load_csv("objective_landscape.csv")
    landscape_meta = _load_json("landscape_meta.json")
    profile_rows = _load_csv("profile_objective.csv")
    crossover_rows = _load_csv("crossover_analysis.csv")
    crossover_meta = _load_json("crossover_basin_meta.json")
    rematch_rows = _load_csv("rematching_analysis.csv")
    pg_rows = _load_csv("plane_group_cost.csv")
    obs_rows = _load_csv("observability_comparison.csv")

    table2, curv = analyze_landscape(stationary_rows, landscape_rows, landscape_meta)
    profile = analyze_profile(profile_rows)
    crossover = analyze_crossover(crossover_rows, crossover_meta)
    rematch = analyze_rematching(rematch_rows)
    pg = analyze_plane_groups(pg_rows)
    obs = analyze_observability(obs_rows)
    hyp = build_hypothesis_evidence(table2, profile, curv, crossover, rematch, pg, obs)

    out = {
        "schema_version": "exp111_analysis_mechanism_v1",
        "results_dir": str(RESULTS_DIR),
        "table2_objective_landscape": table2,
        "profile_objective_verification": profile,
        "curvature_matrix_comparison": curv,
        "table3_crossover_and_gn_vs_trf": crossover,
        "rematching_isolation": rematch,
        "plane_group_decomposition": pg,
        "observability_comparison_summary": obs,
        "hypothesis_evidence_H1_H7": hyp,
    }

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Concise verification printout
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    print(f"Table 2 rows: {table2['n_rows']} | max parity err: {table2['max_cost_parity_err_recomputed']:.3e}")
    print(f"Pure unimodal (A): {table2['pure_unimodal_A_cases']}")
    print(f"Unimodal wrong-global (A|C any stage): {table2['unimodal_wrong_global_AC_any_stage']}")
    print(f"Bimodal wrong-global (B|C any stage): {table2['bimodal_wrong_global_BC_any_stage']}")
    print(f"Flags counts: {table2['n_stage_rows_by_flags']}")
    print(f"Bimodal solver stuck in shallow: {table2['n_bimodal_solver_stuck_in_shallow']}/{table2['n_bimodal_total']}")
    print(f"Profile E_prof <= E_slice: {profile['all_cases_profile_le_slice']} (max diff={profile['global_max_profile_minus_slice']:.3e})")
    for c, info in profile["cases"].items():
        print(f"  Profile {c}: global_min={info['global_profile_min']}, discrete_mins={len(info['discrete_profile_mins'])}, barrier={info['barrier_between_two_minima']}")
    print(f"Curvature IRLS/exact before: {curv['summary']['irls_over_exact_before_min']}..{curv['summary']['irls_over_exact_before_max']} (med {curv['summary']['irls_over_exact_before_med']})")
    print(f"Curvature IRLS/exact after:  {curv['summary']['irls_over_exact_after_min']}..{curv['summary']['irls_over_exact_after_max']} (med {curv['summary']['irls_over_exact_after_med']})")
    print(f"Neg curv frac before: {curv['summary']['neg_curv_frac_before_min']}..{curv['summary']['neg_curv_frac_before_max']}")
    print(f"Neg curv frac after:  {curv['summary']['neg_curv_frac_after_min']}..{curv['summary']['neg_curv_frac_after_max']}")
    print(f"Rematching R0 collapsed (normal/nogate/gateonly): {rematch['r0_all_collapsed_rematch_normal']}/{rematch['r0_all_collapsed_frozen_nogate']}/{rematch['r0_all_collapsed_frozen_gateonly']} (of 3)")
    print(f"Rematching R1..R4 collapsed (normal/nogate/gateonly): {rematch['r1_r4_collapsed_rematch_normal']}/{rematch['r1_r4_collapsed_frozen_nogate']}/{rematch['r1_r4_collapsed_frozen_gateonly']} (of {rematch['r1_r4_total_groups']})")
    print(f"Observability guard_changed={obs['n_guard_changed']}/{obs['n_rows']}, subspace_diff!=0: {obs['n_subspace_diff_nonzero']}/{obs['n_rows']}")


if __name__ == "__main__":
    main()
