#!/usr/bin/env python3
"""Mechanism & Correspondence analysis for SPADE-EXP-110.

Reads raw CSV/JSON outputs from results/exp110_plane_correspondence_20261228/
and patch-hull cache JSONs, computes verified tables and root-cause traces,
and writes analysis_mechanism.json.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

RES_DIR = Path(
    "/home/myungw00/PROJECT/SPADE-Calib/results/exp110_plane_correspondence_20261228"
)
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/"
    "156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp110_cache"
)
OUT_JSON = RES_DIR / "analysis_mechanism.json"

METHODS = [
    "M0_LEGACY",
    "M1_GATE_FIRST",
    "M2_MIN_PERP",
    "M3_FINITE_PATCH",
    "M4_OBS_RAY",
]
AUDIT_STAGES = ["Coarse_it0", "Coarse_it1", "Fine_it3", "Fine_it5"]
ALL_STAGES = [
    "Coarse_it0",
    "Coarse_it1",
    "Coarse_it2",
    "Fine_it3",
    "Fine_it4",
    "Fine_it5",
]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except ValueError:
        return None


def to_int(val: Any) -> int | None:
    v = to_float(val)
    return None if v is None else int(round(v))


def safe_mean(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return statistics.fmean(clean) if clean else None


def safe_median(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return statistics.median(clean) if clean else None


def r(val: float | None, nd: int = 4) -> float | None:
    return None if val is None else round(val, nd)


def analyze_table1_candidate_audit(rows: list[dict[str, str]]) -> dict[str, Any]:
    e2_rows = [row for row in rows if row["cond"] == "E2_PGO_WIN"]
    e3_rows = [row for row in rows if row["cond"] == "E3_PGO_SEG"]

    per_seq = {}
    for row in rows:
        key = f"{row['seq']}_{row['cond']}"
        per_seq.setdefault(key, {})[row["stage"]] = {
            "total_sfm_pts": to_int(row["total_sfm_pts"]),
            "n_in_radius": to_int(row["n_in_radius"]),
            "n_normal_ray_pass": to_int(row["n_normal_ray_pass"]),
            "n_valid_any": to_int(row["n_valid_any"]),
            "n_first_perp_rejected": to_int(row["n_first_perp_rejected"]),
            "n_first_rejected_but_other_valid": to_int(
                row["n_first_rejected_but_other_valid"]
            ),
            "n_first_rejected_no_other_valid": to_int(
                row["n_first_rejected_no_other_valid"]
            ),
            "recoverable_rate": to_float(row["recoverable_rate"]),
            "recoverable_frac_of_total": to_float(row["recoverable_frac_of_total"]),
            "n_alt_smaller_perp": to_int(row["n_alt_smaller_perp"]),
            "alt_smaller_perp_frac": to_float(row["alt_smaller_perp_frac"]),
            "n_pre_m3": to_int(row["n_pre_m3"]),
            "n_final_residuals": to_int(row["n_final_residuals"]),
            "n_m3_removed": to_int(row["n_m3_removed"]),
        }

    def pool(subset: list[dict[str, str]]) -> dict[str, Any]:
        by_stage = {}
        for st in AUDIT_STAGES:
            sr = [x for x in subset if x["stage"] == st]
            tot = sum(to_int(x["total_sfm_pts"]) or 0 for x in sr)
            in_rad = sum(to_int(x["n_in_radius"]) or 0 for x in sr)
            ang_ok = sum(to_int(x["n_normal_ray_pass"]) or 0 for x in sr)
            valid_any = sum(to_int(x["n_valid_any"]) or 0 for x in sr)
            first_rej = sum(to_int(x["n_first_perp_rejected"]) or 0 for x in sr)
            recov = sum(to_int(x["n_first_rejected_but_other_valid"]) or 0 for x in sr)
            no_other = sum(to_int(x["n_first_rejected_no_other_valid"]) or 0 for x in sr)
            alt_sm = sum(to_int(x["n_alt_smaller_perp"]) or 0 for x in sr)
            pre_m3 = sum(to_int(x["n_pre_m3"]) or 0 for x in sr)
            n_fin = sum(to_int(x["n_final_residuals"]) or 0 for x in sr)
            m3_rm = sum(to_int(x["n_m3_removed"]) or 0 for x in sr)
            by_stage[st] = {
                "n_seqs": len(sr),
                "total_sfm_pts": tot,
                "n_in_radius": in_rad,
                "n_normal_ray_pass": ang_ok,
                "n_valid_any": valid_any,
                "n_first_perp_rejected": first_rej,
                "n_first_rejected_but_other_valid": recov,
                "n_first_rejected_no_other_valid": no_other,
                "recoverable_rate_pooled": (recov / first_rej) if first_rej else 0.0,
                "recoverable_rate_seq_mean": safe_mean(
                    [to_float(x["recoverable_rate"]) for x in sr]
                ),
                "recoverable_rate_seq_median": safe_median(
                    [to_float(x["recoverable_rate"]) for x in sr]
                ),
                "recoverable_frac_of_total_pooled": (recov / tot) if tot else 0.0,
                "first_rej_frac_of_ang_ok_pooled": (first_rej / ang_ok)
                if ang_ok
                else 0.0,
                "n_alt_smaller_perp": alt_sm,
                "alt_smaller_perp_frac_pooled": (alt_sm / ang_ok) if ang_ok else 0.0,
                "alt_smaller_perp_frac_of_valid_any": (alt_sm / valid_any)
                if valid_any
                else 0.0,
                "alt_smaller_perp_frac_seq_mean": safe_mean(
                    [to_float(x["alt_smaller_perp_frac"]) for x in sr]
                ),
                "alt_smaller_perp_frac_seq_median": safe_median(
                    [to_float(x["alt_smaller_perp_frac"]) for x in sr]
                ),
                "n_pre_m3": pre_m3,
                "n_final_residuals": n_fin,
                "n_m3_removed": m3_rm,
            }
        return by_stage

    return {
        "pooled_e2_all11": pool(e2_rows),
        "e3_seq04": pool(e3_rows),
        "per_seq": per_seq,
    }


def analyze_table2_fixed_state(rows: list[dict[str, str]]) -> dict[str, Any]:
    e2_rows = [row for row in rows if row["cond"] == "E2_PGO_WIN"]
    agg: dict[str, dict[str, Any]] = {}

    for st in AUDIT_STAGES:
        agg[st] = {}
        for m in METHODS:
            sr = [x for x in e2_rows if x["stage"] == st and x["method"] == m]
            n_m = [to_int(x["n_matches"]) for x in sr]
            sum_m = sum(v or 0 for v in n_m)
            sum_chg_tot = sum(to_int(x["changed_pid_total"]) or 0 for x in sr)
            sum_rec = sum(to_int(x["n_recovered_pid"]) or 0 for x in sr)
            sum_drp = sum(to_int(x["n_dropped_pid"]) or 0 for x in sr)
            sum_chg_pl = sum(to_int(x["n_changed_plane"]) or 0 for x in sr)
            sum_chg_cl = sum(to_int(x["n_changed_cluster"]) or 0 for x in sr)
            sum_common = sum(to_int(x["n_common_pid"]) or 0 for x in sr)

            # Per-seq common vs M0 deltas
            d_med = []
            d_p90 = []
            n_med_imp = n_med_deg = n_med_tie = 0
            for x in sr:
                cm = to_float(x["common_gt_med_cm"])
                mm = to_float(x["m0_common_gt_med_cm"])
                cp = to_float(x["common_gt_p90_cm"])
                mp = to_float(x["m0_common_gt_p90_cm"])
                if cm is not None and mm is not None:
                    d = cm - mm
                    d_med.append(d)
                    if d < -1e-4:
                        n_med_imp += 1
                    elif d > 1e-4:
                        n_med_deg += 1
                    else:
                        n_med_tie += 1
                if cp is not None and mp is not None:
                    d_p90.append(cp - mp)

            agg[st][m] = {
                "n_seqs": len(sr),
                "correspondence": {
                    "n_matches_sum": sum_m,
                    "n_matches_mean": safe_mean([float(v) for v in n_m if v is not None]),
                    "n_matches_median": safe_median(
                        [float(v) for v in n_m if v is not None]
                    ),
                    "changed_pid_total_sum": sum_chg_tot,
                    "n_recovered_pid_sum": sum_rec,
                    "n_dropped_pid_sum": sum_drp,
                    "n_changed_plane_sum": sum_chg_pl,
                    "n_changed_cluster_sum": sum_chg_cl,
                    "cluster_change_rate_mean": safe_mean(
                        [to_float(x["cluster_change_rate"]) for x in sr]
                    ),
                    "cluster_change_rate_median": safe_median(
                        [to_float(x["cluster_change_rate"]) for x in sr]
                    ),
                    "cluster_change_rate_pooled_over_common": (
                        sum_chg_cl / sum_common if sum_common else 0.0
                    ),
                    "outside_hull_pct_mean": safe_mean(
                        [to_float(x["outside_hull_pct"]) for x in sr]
                    ),
                    "outside_hull_pct_median": safe_median(
                        [to_float(x["outside_hull_pct"]) for x in sr]
                    ),
                    "sel_rank_mean_seq_mean": safe_mean(
                        [to_float(x["sel_rank_mean"]) for x in sr]
                    ),
                    "perp_dist_med_m_seq_mean": safe_mean(
                        [to_float(x["perp_dist_med_m"]) for x in sr]
                    ),
                    "perp_dist_med_m_seq_median": safe_median(
                        [to_float(x["perp_dist_med_m"]) for x in sr]
                    ),
                    "patch_dist_med_m_seq_mean": safe_mean(
                        [to_float(x["patch_dist_med_m"]) for x in sr]
                    ),
                    "patch_dist_med_m_seq_median": safe_median(
                        [to_float(x["patch_dist_med_m"]) for x in sr]
                    ),
                    "normal_cos_med_seq_mean": safe_mean(
                        [to_float(x["normal_cos_med"]) for x in sr]
                    ),
                    "obs_ray_score_med_seq_mean": safe_mean(
                        [to_float(x["obs_ray_score_med"]) for x in sr]
                    ),
                },
                "full_accepted_gt": {
                    "gt_med_cm_mean": safe_mean([to_float(x["gt_med_cm"]) for x in sr]),
                    "gt_med_cm_median": safe_median(
                        [to_float(x["gt_med_cm"]) for x in sr]
                    ),
                    "gt_rmse_cm_mean": safe_mean(
                        [to_float(x["gt_rmse_cm"]) for x in sr]
                    ),
                    "gt_rmse_cm_median": safe_median(
                        [to_float(x["gt_rmse_cm"]) for x in sr]
                    ),
                    "gt_p90_cm_mean": safe_mean([to_float(x["gt_p90_cm"]) for x in sr]),
                    "gt_p90_cm_median": safe_median(
                        [to_float(x["gt_p90_cm"]) for x in sr]
                    ),
                    "gt_gt10_pct_mean": safe_mean(
                        [to_float(x["gt_gt10_pct"]) for x in sr]
                    ),
                    "gt_gt25_pct_mean": safe_mean(
                        [to_float(x["gt_gt25_pct"]) for x in sr]
                    ),
                    "gt_gt50_pct_mean": safe_mean(
                        [to_float(x["gt_gt50_pct"]) for x in sr]
                    ),
                    "gt_signed_g_cm_mean": safe_mean(
                        [to_float(x["gt_signed_g_cm"]) for x in sr]
                    ),
                    "gt_signed_wx_cm_mean": safe_mean(
                        [to_float(x["gt_signed_wx_cm"]) for x in sr]
                    ),
                    "gt_signed_wy_cm_mean": safe_mean(
                        [to_float(x["gt_signed_wy_cm"]) for x in sr]
                    ),
                },
                "common_pid_vs_m0": {
                    "n_common_pid_sum": sum_common,
                    "n_common_pid_mean": safe_mean(
                        [to_float(x["n_common_pid"]) for x in sr]
                    ),
                    "common_gt_med_cm_mean": safe_mean(
                        [to_float(x["common_gt_med_cm"]) for x in sr]
                    ),
                    "common_gt_med_cm_median": safe_median(
                        [to_float(x["common_gt_med_cm"]) for x in sr]
                    ),
                    "m0_common_gt_med_cm_mean": safe_mean(
                        [to_float(x["m0_common_gt_med_cm"]) for x in sr]
                    ),
                    "m0_common_gt_med_cm_median": safe_median(
                        [to_float(x["m0_common_gt_med_cm"]) for x in sr]
                    ),
                    "delta_common_med_cm_mean": safe_mean(d_med),
                    "delta_common_med_cm_median": safe_median(d_med),
                    "common_gt_p90_cm_mean": safe_mean(
                        [to_float(x["common_gt_p90_cm"]) for x in sr]
                    ),
                    "m0_common_gt_p90_cm_mean": safe_mean(
                        [to_float(x["m0_common_gt_p90_cm"]) for x in sr]
                    ),
                    "delta_common_p90_cm_mean": safe_mean(d_p90),
                    "delta_common_p90_cm_median": safe_median(d_p90),
                    "common_gt_gt25_pct_mean": safe_mean(
                        [to_float(x["common_gt_gt25_pct"]) for x in sr]
                    ),
                    "seq_counts_med_vs_m0": {
                        "improved": n_med_imp,
                        "degraded": n_med_deg,
                        "tie": n_med_tie,
                    },
                },
            }

    # Check whether M4's delta on full_accepted comes from filtering vs plane selection
    m4_vs_m0_decomposition = {}
    for st in AUDIT_STAGES:
        m0 = agg[st]["M0_LEGACY"]
        m4 = agg[st]["M4_OBS_RAY"]
        full_d_med = m4["full_accepted_gt"]["gt_med_cm_mean"] - m0["full_accepted_gt"]["gt_med_cm_mean"]
        full_d_p90 = m4["full_accepted_gt"]["gt_p90_cm_mean"] - m0["full_accepted_gt"]["gt_p90_cm_mean"]
        sel_d_med = m4["common_pid_vs_m0"]["delta_common_med_cm_mean"]
        sel_d_p90 = m4["common_pid_vs_m0"]["delta_common_p90_cm_mean"]
        flt_d_med = (
            m4["common_pid_vs_m0"]["m0_common_gt_med_cm_mean"]
            - m0["full_accepted_gt"]["gt_med_cm_mean"]
        )
        flt_d_p90 = (
            m4["common_pid_vs_m0"]["m0_common_gt_p90_cm_mean"]
            - m0["full_accepted_gt"]["gt_p90_cm_mean"]
        )
        # Note: full_d = (M4_full - M4_common) + (M4_common - M0_common) + (M0_common - M0_full)
        m4_recov_d_med = (
            m4["full_accepted_gt"]["gt_med_cm_mean"]
            - m4["common_pid_vs_m0"]["common_gt_med_cm_mean"]
        )
        m4_recov_d_p90 = (
            m4["full_accepted_gt"]["gt_p90_cm_mean"]
            - m4["common_pid_vs_m0"]["common_gt_p90_cm_mean"]
        )
        m4_vs_m0_decomposition[st] = {
            "m0_n_matches_sum": m0["correspondence"]["n_matches_sum"],
            "m4_n_matches_sum": m4["correspondence"]["n_matches_sum"],
            "m4_dropped_sum": m4["correspondence"]["n_dropped_pid_sum"],
            "m4_recovered_sum": m4["correspondence"]["n_recovered_pid_sum"],
            "m4_changed_plane_sum": m4["correspondence"]["n_changed_plane_sum"],
            "m4_changed_cluster_sum": m4["correspondence"]["n_changed_cluster_sum"],
            "drop_frac_of_m0": (
                m4["correspondence"]["n_dropped_pid_sum"]
                / m0["correspondence"]["n_matches_sum"]
            ),
            "full_delta_med_cm": full_d_med,
            "filtering_delta_med_cm_m0common_minus_m0full": flt_d_med,
            "plane_sel_delta_med_cm_m4common_minus_m0common": sel_d_med,
            "recovered_delta_med_cm_m4full_minus_m4common": m4_recov_d_med,
            "full_delta_p90_cm": full_d_p90,
            "filtering_delta_p90_cm_m0common_minus_m0full": flt_d_p90,
            "plane_sel_delta_p90_cm_m4common_minus_m0common": sel_d_p90,
            "recovered_delta_p90_cm_m4full_minus_m4common": m4_recov_d_p90,
        }

    # Per-sequence common PID summary for M4 vs M0 at Coarse_it0 and Fine_it5
    per_seq_focus = {}
    for seq in ["01", "02", "04", "06", "07"]:
        per_seq_focus[seq] = {}
        for st in AUDIT_STAGES:
            per_seq_focus[seq][st] = {
                x["method"]: x
                for x in e2_rows
                if x["seq"] == seq and x["stage"] == st
            }

    return {
        "all11_e2_by_stage_method": agg,
        "m4_vs_m0_decomposition": m4_vs_m0_decomposition,
        "per_seq_e2_focus": per_seq_focus,
    }


def analyze_table6_seq04_e3(
    stress_rows: list[dict[str, str]],
    trace_rows: list[dict[str, str]],
    corr_rows: list[dict[str, str]],
    obs_rows: list[dict[str, str]],
    calib_rows: list[dict[str, str]],
) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for row in stress_rows:
        g = row["group"]
        m = row["method"]
        groups.setdefault(g, {})[m] = {
            "stage": row["stage"],
            "n_group_ref": to_int(row["n_group_ref"]),
            "n_matched": to_int(row["n_matched"]),
            "n_recovered_or_retained": to_int(row["n_recovered_or_retained"]),
            "n_lost": to_int(row["n_lost"]),
            "n_plane_changed": to_int(row["n_plane_changed"]),
            "perp_med_cm": to_float(row["perp_med_cm"]),
            "centroid_med_m": to_float(row["centroid_med_m"]),
            "hull_dist_med_m": to_float(row["hull_dist_med_m"]),
            "outside_hull_pct": to_float(row["outside_hull_pct"]),
            "obs_ray_score_med": to_float(row["obs_ray_score_med"]),
            "H_zz_share_pct": to_float(row["H_zz_share_pct"]),
            "g_z_share_pct": to_float(row["g_z_share_pct"]),
            "gt_signed_med_cm": to_float(row["gt_signed_med_cm"]),
            "gt_abs_med_cm": to_float(row["gt_abs_med_cm"]),
        }

    calib_e3 = {}
    for m in METHODS:
        t_it0 = next(
            x
            for x in trace_rows
            if x["seq"] == "04"
            and x["cond"] == "E3_PGO_SEG"
            and x["method"] == m
            and x["iter"] == "0"
        )
        t_it1 = next(
            x
            for x in trace_rows
            if x["seq"] == "04"
            and x["cond"] == "E3_PGO_SEG"
            and x["method"] == m
            and x["iter"] == "1"
        )
        t_it5 = next(
            x
            for x in trace_rows
            if x["seq"] == "04"
            and x["cond"] == "E3_PGO_SEG"
            and x["method"] == m
            and x["iter"] == "5"
        )
        cb = next(
            x
            for x in calib_rows
            if x["seq"] == "04" and x["cond"] == "E3_PGO_SEG" and x["method"] == m
        )
        c_it0 = next(
            x
            for x in corr_rows
            if x["seq"] == "04"
            and x["cond"] == "E3_PGO_SEG"
            and x["method"] == m
            and x["iter"] == "0"
        )
        c_it1 = next(
            x
            for x in corr_rows
            if x["seq"] == "04"
            and x["cond"] == "E3_PGO_SEG"
            and x["method"] == m
            and x["iter"] == "1"
        )
        calib_e3[m] = {
            "it0_acc_dtz_cm": to_float(t_it0["acc_dtz_cm"]),
            "it0_tz_cm": to_float(t_it0["tz_cm"]),
            "it0_t_cm": to_float(t_it0["t_cm"]),
            "it0_n_wx": to_int(t_it0["n_wx"]),
            "it0_n_obs_ray_fail": to_int(c_it0["rej_obs_ray_fail"]),
            "it1_acc_dtz_cm": to_float(t_it1["acc_dtz_cm"]),
            "it1_tz_cm": to_float(t_it1["tz_cm"]),
            "it1_t_cm": to_float(t_it1["t_cm"]),
            "it1_n_wx": to_int(t_it1["n_wx"]),
            "it1_n_obs_ray_fail": to_int(c_it1["rej_obs_ray_fail"]),
            "it5_t_cm": to_float(t_it5["t_cm"]),
            "c3_t_cm": to_float(cb["c3_t_cm"]),
            "c3_r_deg": to_float(cb["c3_r_deg"]),
            "c3_tx_cm": to_float(cb["c3_tx_cm"]),
            "c3_ty_cm": to_float(cb["c3_ty_cm"]),
            "c3_tz_cm": to_float(cb["c3_tz_cm"]),
            "c3_deg": to_int(cb["c3_deg"]),
            "c3_obs_dim": to_int(cb["c3_obs_dim"]),
            "c3_n_final": to_int(cb["c3_n_final"]),
            "dt_t_cm": to_float(cb["dt_t_cm"]),
            "dt_r_deg": to_float(cb["dt_r_deg"]),
            "dt_tx_cm": to_float(cb["dt_tx_cm"]),
            "dt_ty_cm": to_float(cb["dt_ty_cm"]),
            "dt_tz_cm": to_float(cb["dt_tz_cm"]),
            "joint_ok": to_int(cb["joint_ok"]),
        }

    # Full E3 iteration trace
    full_trace_e3 = build_seq_trace(
        "04", "E3_PGO_SEG", trace_rows, corr_rows, obs_rows, [], calib_rows
    )
    return {
        "groups": groups,
        "summary_by_method": calib_e3,
        "full_trace_by_method": full_trace_e3,
    }


def build_seq_trace(
    seq: str,
    cond: str,
    trace_rows: list[dict[str, str]],
    corr_rows: list[dict[str, str]],
    obs_rows: list[dict[str, str]],
    fs_rows: list[dict[str, str]],
    calib_rows: list[dict[str, str]],
) -> dict[str, Any]:
    out: dict[str, Any] = {"calibration": {}, "trace": {}}
    for m in METHODS:
        cb = next(
            (
                x
                for x in calib_rows
                if x["seq"] == seq and x["cond"] == cond and x["method"] == m
            ),
            None,
        )
        if cb:
            out["calibration"][m] = {
                "he_t_cm": to_float(cb["he_t_cm"]),
                "pre_t_cm": to_float(cb["pre_t_cm"]),
                "c3_t_cm": to_float(cb["c3_t_cm"]),
                "c3_r_deg": to_float(cb["c3_r_deg"]),
                "c3_tx_cm": to_float(cb["c3_tx_cm"]),
                "c3_ty_cm": to_float(cb["c3_ty_cm"]),
                "c3_tz_cm": to_float(cb["c3_tz_cm"]),
                "c3_deg": to_int(cb["c3_deg"]),
                "c3_obs_dim": to_int(cb["c3_obs_dim"]),
                "c3_n_final": to_int(cb["c3_n_final"]),
                "dt_t_cm": to_float(cb["dt_t_cm"]),
                "dt_r_deg": to_float(cb["dt_r_deg"]),
                "dt_tx_cm": to_float(cb["dt_tx_cm"]),
                "dt_ty_cm": to_float(cb["dt_ty_cm"]),
                "dt_tz_cm": to_float(cb["dt_tz_cm"]),
                "joint_ok": to_int(cb["joint_ok"]),
                "dt_med_px": to_float(cb["dt_med_px"]),
            }

        m_trace = []
        for it in range(6):
            it_s = str(it)
            tr = next(
                (
                    x
                    for x in trace_rows
                    if x["seq"] == seq
                    and x["cond"] == cond
                    and x["method"] == m
                    and x["iter"] == it_s
                ),
                None,
            )
            co = next(
                (
                    x
                    for x in corr_rows
                    if x["seq"] == seq
                    and x["cond"] == cond
                    and x["method"] == m
                    and x["iter"] == it_s
                ),
                None,
            )
            ob = next(
                (
                    x
                    for x in obs_rows
                    if x["seq"] == seq
                    and x["cond"] == cond
                    and x["method"] == m
                    and x["iter"] == it_s
                ),
                None,
            )
            fs = next(
                (
                    x
                    for x in fs_rows
                    if x["seq"] == seq
                    and x["cond"] == cond
                    and x["method"] == m
                    and x["iter"] == it_s
                ),
                None,
            )
            if not tr:
                continue
            entry = {
                "iter": it,
                "stage": tr["stage"],
                "opt_dof": to_int(tr["opt_dof"]),
                "opt_ok": to_int(tr["opt_ok"]),
                "opt_status": to_int(tr["opt_status"]),
                "opt_nfev": to_int(tr["opt_nfev"]),
                "cost_before": to_float(tr["cost_before"]),
                "cost_after": to_float(tr["cost_after"]),
                "n_total": to_int(tr["n_total"]),
                "n_g": to_int(tr["n_g"]),
                "n_wx": to_int(tr["n_wx"]),
                "n_wy": to_int(tr["n_wy"]),
                "acc_dtx_cm": to_float(tr["acc_dtx_cm"]),
                "acc_dty_cm": to_float(tr["acc_dty_cm"]),
                "acc_dtz_cm": to_float(tr["acc_dtz_cm"]),
                "acc_dphi_deg": to_float(tr["acc_dphi_deg"]),
                "t_cm": to_float(tr["t_cm"]),
                "r_deg": to_float(tr["r_deg"]),
                "tx_cm": to_float(tr["tx_cm"]),
                "ty_cm": to_float(tr["ty_cm"]),
                "tz_cm": to_float(tr["tz_cm"]),
            }
            if co:
                entry["corr"] = {
                    "n_in_rad": to_int(co["n_in_rad"]),
                    "n_ang_ok": to_int(co["n_ang_ok"]),
                    "n_valid_any": to_int(co["n_valid_any"]),
                    "n_pre_m3": to_int(co["n_pre_m3"]),
                    "n_m3_removed": to_int(co["n_m3_removed"]),
                    "n_final": to_int(co["n_final"]),
                    "n_hull_fallback": to_int(co["n_hull_fallback"]),
                    "n_obs_ray_fallback": to_int(co["n_obs_ray_fallback"]),
                    "n_signed_ray_checks": to_int(co["n_signed_ray_checks"]),
                    "n_unsigned_ray_checks": to_int(co["n_unsigned_ray_checks"]),
                    "n_anchor_vs_obs_disagree": to_int(co["n_anchor_vs_obs_disagree"]),
                    "outside_hull_pct": to_float(co["outside_hull_pct"]),
                    "perp_dist_med": to_float(co["perp_dist_med"]),
                    "patch_dist_med": to_float(co["patch_dist_med"]),
                    "hull_dist_med": to_float(co["hull_dist_med"]),
                    "anchor_ray_cos_med": to_float(co["anchor_ray_cos_med"]),
                    "obs_ray_score_med": to_float(co["obs_ray_score_med"]),
                    "rej_perp_gate_fail": to_int(co["rej_perp_gate_fail"]),
                    "rej_obs_ray_fail": to_int(co["rej_obs_ray_fail"]),
                    "rej_m3_ground_filter": to_int(co["rej_m3_ground_filter"]),
                }
            if ob:
                entry["obs"] = {
                    "target_matrix": ob["target_matrix"],
                    "eig_tt_0": to_float(ob["eig_tt_0"]),
                    "eig_tt_1": to_float(ob["eig_tt_1"]),
                    "eig_tt_2": to_float(ob["eig_tt_2"]),
                    "eig_tm_0": to_float(ob["eig_tm_0"]),
                    "eig_tm_1": to_float(ob["eig_tm_1"]),
                    "eig_tm_2": to_float(ob["eig_tm_2"]),
                    "eig_rr_0": to_float(ob["eig_rr_0"]),
                    "obs_dim": to_int(ob["obs_dim"]),
                    "obs_dim_d1": to_int(ob["obs_dim_d1"]),
                    "rot_ok": to_int(ob["rot_ok"]),
                    "schur_deg": to_int(ob["schur_deg"]),
                    "degenerate": to_int(ob["degenerate"]),
                    "weak_vec": [
                        to_float(ob["weak_vec_x"]),
                        to_float(ob["weak_vec_y"]),
                        to_float(ob["weak_vec_z"]),
                    ],
                }
            if fs:
                entry["fixed_state"] = {
                    "n_matches": to_int(fs["n_matches"]),
                    "n_dropped_pid": to_int(fs["n_dropped_pid"]),
                    "n_recovered_pid": to_int(fs["n_recovered_pid"]),
                    "n_changed_plane": to_int(fs["n_changed_plane"]),
                    "n_changed_cluster": to_int(fs["n_changed_cluster"]),
                    "outside_hull_pct": to_float(fs["outside_hull_pct"]),
                    "gt_med_cm": to_float(fs["gt_med_cm"]),
                    "gt_p90_cm": to_float(fs["gt_p90_cm"]),
                    "gt_signed_g_cm": to_float(fs["gt_signed_g_cm"]),
                    "gt_signed_wx_cm": to_float(fs["gt_signed_wx_cm"]),
                    "gt_signed_wy_cm": to_float(fs["gt_signed_wy_cm"]),
                    "n_common_pid": to_int(fs["n_common_pid"]),
                    "common_gt_med_cm": to_float(fs["common_gt_med_cm"]),
                    "m0_common_gt_med_cm": to_float(fs["m0_common_gt_med_cm"]),
                }
            m_trace.append(entry)
        out["trace"][m] = m_trace
    return out


def analyze_orientation_and_rays(
    corr_rows: list[dict[str, str]],
) -> dict[str, Any]:
    hull_files = sorted(glob.glob(str(CACHE_DIR / "patch_hull_seq_*.json")))
    hull_per_bundle = []
    tot_planes = 0
    tot_pass = 0
    tot_hull_valid = 0
    tot_hull_invalid = 0
    tot_orient_rel = 0
    for hp in hull_files:
        d = json.loads(Path(hp).read_text())
        hull_per_bundle.append(
            {
                "seq": d["seq"],
                "cond": d["cond"],
                "n_units": d["n_units"],
                "n_planes_total": d["n_planes_total"],
                "n_passing_planes": d["n_passing_planes"],
                "n_hull_valid": d["n_hull_valid"],
                "n_hull_invalid": d["n_hull_invalid"],
                "n_orient_reliable": d["n_orient_reliable"],
                "orient_reliable_frac": d["orient_reliable_frac"],
                "sensor_side_frac_median": d["sensor_side_frac_median"],
                "sensor_side_frac_p10": d["sensor_side_frac_p10"],
                "sensor_side_frac_min": d["sensor_side_frac_min"],
            }
        )
        tot_planes += d["n_planes_total"]
        tot_pass += d["n_passing_planes"]
        tot_hull_valid += d["n_hull_valid"]
        tot_hull_invalid += d["n_hull_invalid"]
        tot_orient_rel += d["n_orient_reliable"]

    e2_corr = [x for x in corr_rows if x["cond"] == "E2_PGO_WIN"]
    ray_by_stage_method: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        ray_by_stage_method[st] = {}
        for m in METHODS:
            sr = [x for x in e2_corr if x["stage"] == st and x["method"] == m]
            s_signed = sum(to_int(x["n_signed_ray_checks"]) or 0 for x in sr)
            s_unsigned = sum(to_int(x["n_unsigned_ray_checks"]) or 0 for x in sr)
            s_obs_fb = sum(to_int(x["n_obs_ray_fallback"]) or 0 for x in sr)
            s_hull_fb = sum(to_int(x["n_hull_fallback"]) or 0 for x in sr)
            s_disagree = sum(to_int(x["n_anchor_vs_obs_disagree"]) or 0 for x in sr)
            s_obs_fail = sum(to_int(x["rej_obs_ray_fail"]) or 0 for x in sr)
            s_ang_ok = sum(to_int(x["n_ang_ok"]) or 0 for x in sr)
            s_in_rad = sum(to_int(x["n_in_rad"]) or 0 for x in sr)
            s_m3_rm = sum(to_int(x["n_m3_removed"]) or 0 for x in sr)
            s_final = sum(to_int(x["n_final"]) or 0 for x in sr)
            tot_checks = s_signed + s_unsigned
            ray_by_stage_method[st][m] = {
                "n_seqs": len(sr),
                "n_in_rad_sum": s_in_rad,
                "n_ang_ok_sum": s_ang_ok,
                "n_signed_ray_checks_sum": s_signed,
                "n_unsigned_ray_checks_sum": s_unsigned,
                "unsigned_frac_of_checks": (
                    s_unsigned / tot_checks if tot_checks else 0.0
                ),
                "n_obs_ray_fallback_sum": s_obs_fb,
                "n_hull_fallback_sum": s_hull_fb,
                "n_anchor_vs_obs_disagree_sum": s_disagree,
                "disagree_frac_of_signed_checks": (
                    s_disagree / s_signed if s_signed else 0.0
                ),
                "n_obs_ray_fail_sum": s_obs_fail,
                "n_m3_removed_sum": s_m3_rm,
                "n_final_sum": s_final,
                "outside_hull_pct_mean": safe_mean(
                    [to_float(x["outside_hull_pct"]) for x in sr]
                ),
                "outside_hull_pct_median": safe_median(
                    [to_float(x["outside_hull_pct"]) for x in sr]
                ),
            }

    # Per-seq M4 ray audit at Coarse_it0 and Fine_it5
    m4_per_seq_it0 = {}
    for x in e2_corr:
        if x["method"] == "M4_OBS_RAY" and x["stage"] in ("Coarse_it0", "Fine_it5"):
            m4_per_seq_it0.setdefault(x["seq"], {})[x["stage"]] = {
                "n_signed_ray_checks": to_int(x["n_signed_ray_checks"]),
                "n_unsigned_ray_checks": to_int(x["n_unsigned_ray_checks"]),
                "n_obs_ray_fallback": to_int(x["n_obs_ray_fallback"]),
                "n_hull_fallback": to_int(x["n_hull_fallback"]),
                "n_anchor_vs_obs_disagree": to_int(x["n_anchor_vs_obs_disagree"]),
                "rej_obs_ray_fail": to_int(x["rej_obs_ray_fail"]),
                "n_final": to_int(x["n_final"]),
            }

    return {
        "patch_hull_summary": {
            "n_bundles": len(hull_per_bundle),
            "n_planes_total_sum": tot_planes,
            "n_passing_planes_sum": tot_pass,
            "n_hull_valid_sum": tot_hull_valid,
            "n_hull_invalid_sum": tot_hull_invalid,
            "n_orient_reliable_sum": tot_orient_rel,
            "orient_reliable_frac_pooled": tot_orient_rel / tot_pass if tot_pass else 0.0,
            "orient_reliable_frac_min": min(
                b["orient_reliable_frac"] for b in hull_per_bundle
            ),
            "orient_reliable_frac_max": max(
                b["orient_reliable_frac"] for b in hull_per_bundle
            ),
            "orient_reliable_frac_median": statistics.median(
                b["orient_reliable_frac"] for b in hull_per_bundle
            ),
            "sensor_side_frac_median_range": [
                min(b["sensor_side_frac_median"] for b in hull_per_bundle),
                max(b["sensor_side_frac_median"] for b in hull_per_bundle),
            ],
            "sensor_side_frac_p10_range": [
                min(b["sensor_side_frac_p10"] for b in hull_per_bundle),
                max(b["sensor_side_frac_p10"] for b in hull_per_bundle),
            ],
            "sensor_side_frac_min_overall": min(
                b["sensor_side_frac_min"] for b in hull_per_bundle
            ),
            "per_bundle": hull_per_bundle,
        },
        "e2_all11_ray_audit_by_stage_method": ray_by_stage_method,
        "m4_per_seq_it0_it5": m4_per_seq_it0,
    }


def analyze_k_sufficiency(k_json: dict[str, Any]) -> dict[str, Any]:
    rows = k_json["rows"]
    by_stage = {}
    for st in AUDIT_STAGES:
        sr_e2 = [x for x in rows if x["cond"] == "E2_PGO_WIN" and x["stage"] == st]
        sr_all = [x for x in rows if x["stage"] == st]

        def agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
            k8 = sum(x["n_valid_any_k8"] for x in subset)
            k16 = sum(x["n_valid_any_k16"] for x in subset)
            k32 = sum(x["n_valid_any_k32"] for x in subset)
            new_gt8 = sum(x["n_new_valid_only_gt8"] for x in subset)
            new_16 = sum(x["n_new_valid_k16_vs_k8"] for x in subset)
            new_32 = sum(x["n_new_valid_k32_vs_k16"] for x in subset)
            bp_imp = sum(x["best_perp_improved_count_gt8"] for x in subset)
            gt_imp = sum(x["gt_oracle_best_perp_improved_gt8"] for x in subset)
            return {
                "n_bundles": len(subset),
                "n_valid_any_k8": k8,
                "n_valid_any_k16": k16,
                "n_valid_any_k32": k32,
                "n_new_valid_only_gt8": new_gt8,
                "n_new_valid_k16_vs_k8": new_16,
                "n_new_valid_k32_vs_k16": new_32,
                "new_valid_frac_of_k32": (new_gt8 / k32) if k32 else 0.0,
                "best_perp_improved_gt8": bp_imp,
                "best_perp_improved_frac_of_k8": (bp_imp / k8) if k8 else 0.0,
                "gt_oracle_improved_gt8": gt_imp,
                "gt_oracle_improved_frac_of_k8": (gt_imp / k8) if k8 else 0.0,
            }

        by_stage[st] = {"e2_01_04_06": agg(sr_e2), "all_4_bundles": agg(sr_all)}
    return {"by_stage": by_stage, "rows": rows}


def analyze_m4_constraint_drops(trace_rows: list[dict[str, str]]) -> dict[str, Any]:
    out = {}
    for st in ALL_STAGES:
        m0 = [x for x in trace_rows if x["cond"] == "E2_PGO_WIN" and x["stage"] == st and x["method"] == "M0_LEGACY"]
        m4 = [x for x in trace_rows if x["cond"] == "E2_PGO_WIN" and x["stage"] == st and x["method"] == "M4_OBS_RAY"]
        g0, wx0, wy0 = (sum(to_int(x[k]) or 0 for x in m0) for k in ("n_g", "n_wx", "n_wy"))
        g4, wx4, wy4 = (sum(to_int(x[k]) or 0 for x in m4) for k in ("n_g", "n_wx", "n_wy"))
        out[st] = {
            "n_g_m0": g0, "n_g_m4": g4, "n_g_drop_pct": 100.0 * (g4 - g0) / g0 if g0 else 0.0,
            "n_wx_m0": wx0, "n_wx_m4": wx4, "n_wx_drop_pct": 100.0 * (wx4 - wx0) / wx0 if wx0 else 0.0,
            "n_wy_m0": wy0, "n_wy_m4": wy4, "n_wy_drop_pct": 100.0 * (wy4 - wy0) / wy0 if wy0 else 0.0,
        }
    return out


def analyze_all11_calib_overview(calib_rows: list[dict[str, str]]) -> dict[str, Any]:
    out = {}
    for row in calib_rows:
        if row["cond"] != "E2_PGO_WIN":
            continue
        seq = row["seq"]
        m = row["method"]
        out.setdefault(seq, {})[m] = {
            "c3_t_cm": to_float(row["c3_t_cm"]),
            "c3_r_deg": to_float(row["c3_r_deg"]),
            "c3_tx_cm": to_float(row["c3_tx_cm"]),
            "c3_ty_cm": to_float(row["c3_ty_cm"]),
            "c3_tz_cm": to_float(row["c3_tz_cm"]),
            "c3_deg": to_int(row["c3_deg"]),
            "c3_obs_dim": to_int(row["c3_obs_dim"]),
            "c3_n_final": to_int(row["c3_n_final"]),
            "dt_t_cm": to_float(row["dt_t_cm"]),
            "dt_r_deg": to_float(row["dt_r_deg"]),
            "dt_tx_cm": to_float(row["dt_tx_cm"]),
            "dt_ty_cm": to_float(row["dt_ty_cm"]),
            "dt_tz_cm": to_float(row["dt_tz_cm"]),
        }
    return out


def print_digest(result: dict[str, Any]) -> None:
    print("=== TABLE 1: CANDIDATE AUDIT (Pooled All-11 E2_PGO_WIN) ===")
    for st, d in result["table1_candidate_audit"]["pooled_e2_all11"].items():
        print(
            f"{st:10s} | total={d['total_sfm_pts']:8d} | first_rej={d['n_first_perp_rejected']:5d} "
            f"| other_valid={d['n_first_rejected_but_other_valid']:4d} "
            f"| recov_rate={100*d['recoverable_rate_pooled']:5.2f}% "
            f"| recov/tot={100*d['recoverable_frac_of_total_pooled']:6.4f}% "
            f"| alt_sm_perp={d['n_alt_smaller_perp']:7d} ({100*d['alt_smaller_perp_frac_pooled']:5.2f}% of ang_ok)"
        )
    print("\n--- Seq 04 E3_PGO_SEG ---")
    for st, d in result["table1_candidate_audit"]["e3_seq04"].items():
        print(
            f"{st:10s} | total={d['total_sfm_pts']:6d} | first_rej={d['n_first_perp_rejected']:4d} "
            f"| other_valid={d['n_first_rejected_but_other_valid']:3d} "
            f"| recov_rate={100*d['recoverable_rate_pooled']:5.2f}% "
            f"| alt_sm_perp={d['n_alt_smaller_perp']:5d} ({100*d['alt_smaller_perp_frac_pooled']:5.2f}%)"
        )

    print("\n=== TABLE 2: FIXED-STATE CORRESPONDENCE (All-11 E2_PGO_WIN) ===")
    for st in AUDIT_STAGES:
        print(f"\n[{st}]")
        for m in METHODS:
            d = result["table2_fixed_state"]["all11_e2_by_stage_method"][st][m]
            c = d["correspondence"]
            f = d["full_accepted_gt"]
            cm = d["common_pid_vs_m0"]
            print(
                f"  {m:15s} | n={c['n_matches_sum']:7d} chg={c['changed_pid_total_sum']:6d} "
                f"(rec={c['n_recovered_pid_sum']:4d} drp={c['n_dropped_pid_sum']:6d} "
                f"pl={c['n_changed_plane_sum']:6d} cl={c['n_changed_cluster_sum']:6d}) "
                f"| cl_rate={100*(c['cluster_change_rate_mean'] or 0):5.2f}% "
                f"| outH={c['outside_hull_pct_mean'] if c['outside_hull_pct_mean'] is not None else float('nan'):5.2f}% "
                f"| FULL med={f['gt_med_cm_mean']:.3f} rmse={f['gt_rmse_cm_mean']:.3f} p90={f['gt_p90_cm_mean']:.3f} "
                f">10/25/50={f['gt_gt10_pct_mean']:.2f}/{f['gt_gt25_pct_mean']:.2f}/{f['gt_gt50_pct_mean']:.2f}% "
                f"sgn(G/WX/WY)={f['gt_signed_g_cm_mean']:+.3f}/{f['gt_signed_wx_cm_mean']:+.3f}/{f['gt_signed_wy_cm_mean']:+.3f} "
                f"| COMMON(n={cm['n_common_pid_sum']}) med={cm['common_gt_med_cm_mean']:.3f} (M0={cm['m0_common_gt_med_cm_mean']:.3f}, d={cm['delta_common_med_cm_mean']:+.4f}) "
                f"p90={cm['common_gt_p90_cm_mean']:.3f} (M0={cm['m0_common_gt_p90_cm_mean']:.3f}, d={cm['delta_common_p90_cm_mean']:+.4f}) "
                f">25={cm['common_gt_gt25_pct_mean']:.2f}% imp/deg/tie={cm['seq_counts_med_vs_m0']}"
            )

    print("\n--- M4 vs M0 Decomposition (mean across All-11 E2_PGO_WIN) ---")
    for st, d in result["table2_fixed_state"]["m4_vs_m0_decomposition"].items():
        print(
            f"  {st:10s} | drop={d['m4_dropped_sum']:6d} ({100*d['drop_frac_of_m0']:.2f}% of M0) "
            f"rec={d['m4_recovered_sum']:3d} chg_pl={d['m4_changed_plane_sum']:5d} chg_cl={d['m4_changed_cluster_sum']:5d} "
            f"| dMed full={d['full_delta_med_cm']:+.4f} = filt({d['filtering_delta_med_cm_m0common_minus_m0full']:+.4f}) "
            f"+ sel({d['plane_sel_delta_med_cm_m4common_minus_m0common']:+.4f}) + rec({d['recovered_delta_med_cm_m4full_minus_m4common']:+.4f}) "
            f"| dP90 full={d['full_delta_p90_cm']:+.4f} = filt({d['filtering_delta_p90_cm_m0common_minus_m0full']:+.4f}) "
            f"+ sel({d['plane_sel_delta_p90_cm_m4common_minus_m0common']:+.4f}) + rec({d['recovered_delta_p90_cm_m4full_minus_m4common']:+.4f})"
        )

    print("\n=== TABLE 6: SEQ 04 E3_PGO_SEG STRESS TEST ===")
    for m in METHODS:
        s = result["table6_seq04_e3"]["summary_by_method"][m]
        print(
            f"  {m:15s} | it0_dtz={s['it0_acc_dtz_cm']:+7.2f} (tz={s['it0_tz_cm']:+6.2f}, obs_fail={s['it0_n_obs_ray_fail']}) "
            f"| it1_dtz={s['it1_acc_dtz_cm']:+7.2f} (tz={s['it1_tz_cm']:+6.2f}, obs_fail={s['it1_n_obs_ray_fail']}) "
            f"| C3={s['c3_t_cm']:5.2f}cm (tx={s['c3_tx_cm']:+.2f} ty={s['c3_ty_cm']:+.2f} tz={s['c3_tz_cm']:+.2f}) "
            f"| DT6={s['dt_t_cm']:5.2f}cm (tz={s['dt_tz_cm']:+.2f})"
        )

    print("\n=== ROOT CAUSE: SEQ 04 E2_PGO_WIN (it0..it5) ===")
    s04 = result["seq04_e2_root_cause"]
    for m in METHODS:
        cb = s04["calibration"][m]
        print(
            f"\n[{m}] C3={cb['c3_t_cm']:.2f}cm (tx={cb['c3_tx_cm']:+.2f} ty={cb['c3_ty_cm']:+.2f} tz={cb['c3_tz_cm']:+.2f}, r={cb['c3_r_deg']:.3f}°, deg={cb['c3_deg']}, obs_dim={cb['c3_obs_dim']}) "
            f"| DT6={cb['dt_t_cm']:.2f}cm (tx={cb['dt_tx_cm']:+.2f} ty={cb['dt_ty_cm']:+.2f} tz={cb['dt_tz_cm']:+.2f})"
        )
        for e in s04["trace"][m]:
            c = e.get("corr", {})
            o = e.get("obs", {})
            print(
                f"  it{e['iter']}({e['stage']:10s}) dof={e['opt_dof']} ok={e['opt_ok']} st={e['opt_status']} "
                f"n(G/WX/WY)={e['n_g']}/{e['n_wx']}/{e['n_wy']} (tot={e['n_total']}) "
                f"dt=({e['acc_dtx_cm']:+.2f},{e['acc_dty_cm']:+.2f},{e['acc_dtz_cm']:+.2f}) "
                f"t=({e['tx_cm']:+.2f},{e['ty_cm']:+.2f},{e['tz_cm']:+.2f}) |t|={e['t_cm']:.2f} "
                f"| eig_tt=({o.get('eig_tt_0',0):.2f},{o.get('eig_tt_1',0):.2f},{o.get('eig_tt_2',0):.2f}) "
                f"eig_tm0={o.get('eig_tm_0', float('nan')):.2f} od={o.get('obs_dim')} deg={o.get('degenerate')} "
                f"| obsF={c.get('rej_obs_ray_fail')} dis={c.get('n_anchor_vs_obs_disagree')} outH={c.get('outside_hull_pct')}"
            )

    print("\n=== OTHER KEY SEQUENCES (C3 / DT6 Summary) ===")
    for seq in ["01", "02", "06", "07"]:
        print(f"\n[Seq {seq} E2_PGO_WIN]")
        for m in METHODS:
            cb = result["key_sequences"][seq]["calibration"][m]
            print(
                f"  {m:15s} | C3={cb['c3_t_cm']:5.2f}cm ({cb['c3_tx_cm']:+.2f},{cb['c3_ty_cm']:+.2f},{cb['c3_tz_cm']:+.2f}) "
                f"r={cb['c3_r_deg']:.3f}° deg={cb['c3_deg']} od={cb['c3_obs_dim']} n={cb['c3_n_final']} "
                f"| DT6={cb['dt_t_cm']:5.2f}cm ({cb['dt_tx_cm']:+.2f},{cb['dt_ty_cm']:+.2f},{cb['dt_tz_cm']:+.2f}) r={cb['dt_r_deg']:.3f}°"
            )

    print("\n=== ORIENTATION & RAY DISAGREEMENT AUDIT ===")
    ph = result["orientation_and_rays"]["patch_hull_summary"]
    print(
        f"Patch Hulls (12 bundles): planes_total={ph['n_planes_total_sum']} passing={ph['n_passing_planes_sum']} "
        f"hull_valid={ph['n_hull_valid_sum']} hull_invalid={ph['n_hull_invalid_sum']} "
        f"orient_reliable={ph['n_orient_reliable_sum']} ({100*ph['orient_reliable_frac_pooled']:.2f}%, "
        f"range [{100*ph['orient_reliable_frac_min']:.2f}%, {100*ph['orient_reliable_frac_max']:.2f}%]) "
        f"ssf_med_range={ph['sensor_side_frac_median_range']} ssf_p10_range={ph['sensor_side_frac_p10_range']} "
        f"ssf_min_overall={ph['sensor_side_frac_min_overall']}"
    )
    print("\nM4_OBS_RAY across All-11 E2_PGO_WIN by stage:")
    for st in ALL_STAGES:
        d = result["orientation_and_rays"]["e2_all11_ray_audit_by_stage_method"][st]["M4_OBS_RAY"]
        print(
            f"  {st:10s} | signed={d['n_signed_ray_checks_sum']:7d} unsigned={d['n_unsigned_ray_checks_sum']:6d} "
            f"({100*d['unsigned_frac_of_checks']:.2f}%) | obs_fb={d['n_obs_ray_fallback_sum']} "
            f"hull_fb={d['n_hull_fallback_sum']} | disagree={d['n_anchor_vs_obs_disagree_sum']:6d} "
            f"({100*d['disagree_frac_of_signed_checks']:.2f}% of signed) | obs_ray_fail={d['n_obs_ray_fail_sum']:6d} "
            f"| m3_rm={d['n_m3_removed_sum']:4d} | n_final={d['n_final_sum']:7d}"
        )

    print("\n=== K=8/16/32 RECALL AUDIT ===")
    for st in AUDIT_STAGES:
        d = result["k_sufficiency"]["by_stage"][st]["all_4_bundles"]
        print(
            f"  {st:10s} | k8={d['n_valid_any_k8']:6d} k16={d['n_valid_any_k16']:6d} k32={d['n_valid_any_k32']:6d} "
            f"| new>8={d['n_new_valid_only_gt8']:3d} ({100*d['new_valid_frac_of_k32']:.4f}%) "
            f"k16-8={d['n_new_valid_k16_vs_k8']:3d} k32-16={d['n_new_valid_k32_vs_k16']:2d} "
            f"| best_perp_imp={d['best_perp_improved_gt8']:5d} ({100*d['best_perp_improved_frac_of_k8']:.2f}%) "
            f"| gt_oracle_imp={d['gt_oracle_improved_gt8']:5d} ({100*d['gt_oracle_improved_frac_of_k8']:.2f}%)"
        )


def main() -> None:
    cand_rows = load_csv(RES_DIR / "candidate_audit.csv")
    fs_rows = load_csv(RES_DIR / "fixed_state_correspondence.csv")
    corr_rows = load_csv(RES_DIR / "correspondence_per_iteration.csv")
    trace_rows = load_csv(RES_DIR / "iteration_trace.csv")
    obs_rows = load_csv(RES_DIR / "observability_summary.csv")
    stress_rows = load_csv(RES_DIR / "seq04_e3_stress_test.csv")
    calib_rows = load_csv(RES_DIR / "calibration_per_condition.csv")
    k_json = json.loads((RES_DIR / "k_sufficiency_diag.json").read_text())

    result = {
        "experiment": "SPADE-EXP-110",
        "analysis_role": "Analysis Agent 2 — Mechanism & Correspondence",
        "table1_candidate_audit": analyze_table1_candidate_audit(cand_rows),
        "table2_fixed_state": analyze_table2_fixed_state(fs_rows),
        "table6_seq04_e3": analyze_table6_seq04_e3(
            stress_rows, trace_rows, corr_rows, obs_rows, calib_rows
        ),
        "seq04_e2_root_cause": build_seq_trace(
            "04", "E2_PGO_WIN", trace_rows, corr_rows, obs_rows, fs_rows, calib_rows
        ),
        "key_sequences": {
            seq: build_seq_trace(
                seq, "E2_PGO_WIN", trace_rows, corr_rows, obs_rows, fs_rows, calib_rows
            )
            for seq in ["01", "02", "06", "07"]
        },
        "all11_e2_calibration_overview": analyze_all11_calib_overview(calib_rows),
        "m4_vs_m0_constraint_drops_all11_e2": analyze_m4_constraint_drops(trace_rows),
        "orientation_and_rays": analyze_orientation_and_rays(corr_rows),
        "k_sufficiency": analyze_k_sufficiency(k_json),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"Wrote {OUT_JSON}\n")
    print_digest(result)


if __name__ == "__main__":
    main()
