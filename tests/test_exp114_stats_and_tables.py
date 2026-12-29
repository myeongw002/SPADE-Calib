#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-114 Agent E (exp114_stats_and_tables.py).

Synthetic data only — zero KITTI All-11 runs, zero writes outside tmp_path.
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
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CORE_CONDITIONS,
    DT_BUDGETS_114F,
    N0_POSE,
    N1_STATUS,
)
from exp114_stats_and_tables import (  # noqa: E402
    BUDGET_CONDITIONS_114F,
    SECTION9_COMPARISONS,
    TIE_TOL_R_DEG,
    TIE_TOL_T_CM,
    bootstrap_mean_ci,
    build_stats_and_tables,
    compute_loso,
    compute_paired_stats,
    mcnemar_exact_test,
    wilcoxon_paired_with_ties,
)


def _pose_with_err(X_gt: np.ndarray, dt_cm: tuple[float, float, float], rotvec_deg: tuple[float, float, float]) -> np.ndarray:
    """Create a 4x4 SE(3) pose offset from X_gt by exact camera-frame dt (cm) and rotvec (deg)."""
    X = np.array(X_gt, dtype=np.float64, copy=True)
    dR = Rotation.from_rotvec(np.deg2rad(np.array(rotvec_deg, dtype=np.float64))).as_matrix()
    X[:3, :3] = dR @ X_gt[:3, :3]
    X[:3, 3] = X_gt[:3, 3] + np.array(dt_cm, dtype=np.float64) / 100.0
    return X


def _assert_no_nan_in_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows, f"CSV {path.name} is unexpectedly empty"
    bad_tokens = {"nan", "inf", "-inf", "+inf", "none"}
    for i, row in enumerate(rows):
        for k, v in row.items():
            s = (v or "").strip()
            assert s.lower() not in bad_tokens, f"{path.name} row {i} col {k} has invalid token {v!r}"
    return rows


def _assert_no_nan_in_json(obj: object, path_str: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_in_json(v, f"{path_str}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_in_json(v, f"{path_str}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path_str}: {obj}"


def test_bootstrap_determinism_and_exact_bounds() -> None:
    diffs = np.array([-2.0, -1.0, -0.5, 0.2, -3.5, -1.2, -0.8], dtype=np.float64)
    lo1, hi1 = bootstrap_mean_ci(diffs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    lo2, hi2 = bootstrap_mean_ci(diffs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    assert lo1 is not None and hi1 is not None
    assert lo1 == lo2 and hi1 == hi2  # exact determinism

    # Verify against direct numpy reference draw with identical seed
    rng = np.random.default_rng(114)
    idx = rng.integers(0, len(diffs), size=(10000, len(diffs)))
    ref_means = diffs[idx].mean(axis=1)
    ref_lo, ref_hi = np.percentile(ref_means, [2.5, 97.5])
    assert math.isclose(lo1, float(ref_lo), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(hi1, float(ref_hi), rel_tol=0.0, abs_tol=1e-12)

    # Constant distribution collapses exactly to constant
    c_lo, c_hi = bootstrap_mean_ci([4.25, 4.25, 4.25, 4.25], seed=114)
    assert c_lo == pytest.approx(4.25, abs=1e-12)
    assert c_hi == pytest.approx(4.25, abs=1e-12)

    # Single element & empty
    assert bootstrap_mean_ci([1.5]) == (1.5, 1.5)
    assert bootstrap_mean_ci([]) == (None, None)


def test_mcnemar_exact_two_sided_known_tables() -> None:
    # n01=6, n10=0 -> exact two-sided p = 2 * (0.5**6) = 2/64 = 0.03125
    a = [0, 0, 0, 0, 0, 0, 1, 1]
    b = [1, 1, 1, 1, 1, 1, 1, 1]
    res = mcnemar_exact_test(a, b)
    assert (res["n00"], res["n01"], res["n10"], res["n11"]) == (0, 6, 0, 2)
    assert res["delta_count"] == 6
    assert res["delta_rate"] == pytest.approx(6 / 8, abs=1e-12)
    assert res["p_value"] == pytest.approx(0.03125, abs=1e-12)

    # n01=5, n10=1 -> exact two-sided p = 2 * (C(6,0) + C(6,1)) / 64 = 14/64 = 0.21875
    a2 = [0, 0, 0, 0, 0, 1, 0, 1]
    b2 = [1, 1, 1, 1, 1, 0, 0, 1]
    res2 = mcnemar_exact_test(a2, b2)
    assert (res2["n00"], res2["n01"], res2["n10"], res2["n11"]) == (1, 5, 1, 1)
    assert res2["p_value"] == pytest.approx(14.0 / 64.0, abs=1e-12)

    # Balanced discordant -> p = 1.0
    res3 = mcnemar_exact_test([0, 0, 1, 1], [1, 1, 0, 0])
    assert res3["p_value"] == pytest.approx(1.0, abs=1e-12)

    # Zero discordant -> p = 1.0
    res4 = mcnemar_exact_test([1, 0, 1, 0], [1, 0, 1, 0])
    assert res4["p_value"] == pytest.approx(1.0, abs=1e-12)


def test_wilcoxon_and_tie_tolerance_and_loso() -> None:
    # Mix of improvements (< -0.01), ties (|d| <= 0.01), degradations (> +0.01)
    diffs_t = np.array([-2.0, -1.5, -0.005, 0.01, -0.5, -0.8, 0.2, -3.0], dtype=np.float64)
    wx = wilcoxon_paired_with_ties(diffs_t, tie_tol=TIE_TOL_T_CM)
    assert wx["n_imp"] == 5
    assert wx["n_deg"] == 1
    assert wx["n_tie"] == 2  # -0.005 and +0.01 inclusive
    assert wx["wilcoxon_p"] is not None and 0.0 < wx["wilcoxon_p"] < 0.2

    # All ties -> p = 1.0
    wx_all_tie = wilcoxon_paired_with_ties([0.0, 0.0005, -0.0009], tie_tol=TIE_TOL_R_DEG)
    assert (wx_all_tie["n_imp"], wx_all_tie["n_deg"], wx_all_tie["n_tie"]) == (0, 0, 3)
    assert wx_all_tie["wilcoxon_p"] == 1.0

    # Strict improvement across n=6 -> exact p = 2 / 64 = 0.03125
    wx_imp = wilcoxon_paired_with_ties([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], tie_tol=TIE_TOL_T_CM)
    assert (wx_imp["n_imp"], wx_imp["n_deg"], wx_imp["n_tie"]) == (6, 0, 0)
    assert wx_imp["wilcoxon_p"] == pytest.approx(0.03125, abs=1e-12)

    # LOSO identifies exact most influential outlier sequence
    seqs = ["00", "01", "02", "03"]
    vals = np.array([-1.0, -20.0, -1.2, -0.8], dtype=np.float64)
    loso = compute_loso(seqs, vals)
    assert loso["loso_most_inf_seq"] == "01"
    assert loso["loso_max"] == pytest.approx(-1.0, abs=1e-12)
    assert loso["loso_min"] == pytest.approx((-1.0 - 20.0 - 1.2) / 3.0, abs=1e-12)

    # Paired stats end-to-end helper
    st = compute_paired_stats(seqs, [10.0, 25.0, 10.2, 9.8], [9.0, 5.0, 9.0, 9.0], tie_tol=TIE_TOL_T_CM)
    assert st["n_paired"] == 4
    assert st["mean_diff"] == pytest.approx(float(np.mean(vals)), abs=1e-12)
    assert st["loso_most_inf_seq"] == "01"


def test_end_to_end_synthetic_3seq_aggregation(tmp_path: Path) -> None:
    inits_dir = tmp_path / "inits"
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "out"
    inits_dir.mkdir()
    runs_dir.mkdir()

    synth_seqs = ("00", "01", "02")
    X_gt = np.array(N0_POSE, dtype=np.float64, copy=True)
    X_gt[:3, 3] = np.array([0.05, -0.08, -0.25], dtype=np.float64)

    for s_idx, seq in enumerate(synth_seqs):
        base_scale = 1.0 + 0.5 * s_idx
        inits_payload = {
            "seq": seq,
            "X_gt_4x4": X_gt.tolist(),
            "inits": {
                "N0": {"X_4x4": N0_POSE.tolist(), "init_ok": True, "init_med_dt_px": 18.0, "init_n_active": 200, "init_n_visible": 500},
                "Global_HE": {"X_4x4": _pose_with_err(X_gt, (12.0 * base_scale, 3.0, -4.0), (0.3, -0.2, 0.1)).tolist(), "init_ok": True, "init_med_dt_px": 8.0, "init_n_active": 350, "init_n_visible": 500},
                "Multi_HE": {"X_4x4": _pose_with_err(X_gt, (6.0 * base_scale, 2.0, -1.0), (0.15, -0.1, 0.05)).tolist(), "init_ok": True, "init_med_dt_px": 5.2, "init_n_active": 410, "init_n_visible": 500},
                "Ground_Pre": {"X_4x4": _pose_with_err(X_gt, (4.0 * base_scale, 1.5, -0.8), (0.10, -0.08, 0.03)).tolist(), "init_ok": True, "init_med_dt_px": 3.8, "init_n_active": 440, "init_n_visible": 500},
                "A4a": {"X_4x4": _pose_with_err(X_gt, (5.5 * base_scale, 1.0, 0.5), (0.14, 0.02, -0.05)).tolist(), "init_ok": True},
                "A4b": {"X_4x4": _pose_with_err(X_gt, (4.2 * base_scale, 0.8, 0.3), (0.11, 0.02, -0.04)).tolist(), "init_ok": True},
                "A5b": {"X_4x4": _pose_with_err(X_gt, (3.8 * base_scale, 0.6, 0.2), (0.09, 0.01, -0.03)).tolist(), "init_ok": True},
                "A5": {"X_4x4": _pose_with_err(X_gt, (2.8 * base_scale, 0.5, 0.2), (0.07, 0.01, -0.02)).tolist(), "init_ok": True},
                "A7": {"X_4x4": _pose_with_err(X_gt, (18.0 * base_scale, 0.0, 0.0), (0.15, 0.0, 0.0)).tolist(), "init_ok": True},
            },
            "timing": {
                "he_glob_s": 0.4 + 0.1 * s_idx,
                "he_multi_s": 0.7 + 0.1 * s_idx,
                "gnd_pre_s": 0.02,
                "surface_s": 4.2 + s_idx,
                "dt_preproc_f384_s": 3.5 + 0.5 * s_idx,
            },
            "peak_rss_mb": 900.0 + 100.0 * s_idx,
        }
        (inits_dir / f"seq_{seq}.json").write_text(json.dumps(inits_payload), encoding="utf-8")

        conds_dict: dict[str, dict] = {}
        for c_idx, cond in enumerate(CORE_CONDITIONS):
            # Vary errors deterministically across conditions so stats & McNemar are exercised
            err_t_i1 = 0.8 + 0.4 * c_idx + 0.3 * s_idx
            err_t_i2 = max(0.3, err_t_i1 - 0.35)
            if cond == "A0_GT_DT":
                err_t_i1, err_t_i2 = 0.5, 0.3
            elif cond == "A5_MULTI_HE_SURFACE_DT":
                err_t_i1, err_t_i2 = 1.8 + 0.2 * s_idx, 1.2 + 0.2 * s_idx
            elif cond == "A1_NOMINAL_N0_DT":
                err_t_i1, err_t_i2 = 12.0 + s_idx, 10.5 + s_idx
            err_r_i1 = 0.04 + 0.025 * c_idx
            err_r_i2 = max(0.02, err_r_i1 - 0.01)

            X_before = _pose_with_err(X_gt, (err_t_i1 + 1.5, 0.0, 0.0), (err_r_i1 + 0.05, 0.0, 0.0))
            X_i1 = _pose_with_err(X_gt, (err_t_i1, 0.0, 0.0), (err_r_i1, 0.0, 0.0))
            X_i2 = _pose_with_err(X_gt, (err_t_i2, 0.0, 0.0), (err_r_i2, 0.0, 0.0))

            conds_dict[cond] = {
                "condition": cond,
                "budget": "F384",
                "is_oracle": int(cond == "A0_GT_DT"),
                "X_init_4x4": X_before.tolist(),
                "X_c3_4x4": X_before.tolist(),
                "dt_opt_total_s": 2.0 + 0.1 * c_idx,
                "I1": {
                    "X_before_4x4": X_before.tolist(),
                    "X_after_4x4": X_i1.tolist(),
                    "n_dt_active": 300,
                    "n_visible": 500,
                    "med_dt_px": 2.4,
                    "opt_status": 2,
                    "opt_success": True,
                    "is_hard_discard": False,
                    "dt_opt_s": 1.1,
                    "nfev": 8,
                    "njev": 7,
                },
                "I2": {
                    "X_before_4x4": X_i1.tolist(),
                    "X_after_4x4": X_i2.tolist(),
                    "n_dt_active": 310,
                    "n_visible": 500,
                    "med_dt_px": 1.9,
                    "opt_status": 2,
                    "opt_success": True,
                    "is_hard_discard": False,
                    "dt_opt_s": 0.9,
                    "nfev": 6,
                    "njev": 5,
                },
            }

        # Populate frame-budget runs across F24, F96, F384, FALL
        budgets_dict: dict[str, dict] = {}
        for b_idx, budget in enumerate(DT_BUDGETS_114F):
            if budget == "F384":
                continue
            budgets_dict[budget] = {}
            for cond in BUDGET_CONDITIONS_114F:
                base_t = 1.0 if cond == "A0_GT_DT" else (1.5 if cond == "A5_MULTI_HE_SURFACE_DT" else 4.0)
                t_val = base_t + (3 - b_idx) * 0.4 + 0.1 * s_idx
                X_b = _pose_with_err(X_gt, (t_val, 0.0, 0.0), (0.08, 0.0, 0.0))
                budgets_dict[budget][cond] = {
                    "condition": cond,
                    "budget": budget,
                    "dt_opt_total_s": 0.3 * (b_idx + 1),
                    "I1": {"X_after_4x4": X_b.tolist(), "n_dt_active": 200, "n_visible": 400, "opt_status": 2, "opt_success": True, "dt_opt_s": 0.15 * (b_idx + 1)},
                    "I2": {"X_after_4x4": X_b.tolist(), "n_dt_active": 210, "n_visible": 400, "opt_status": 2, "opt_success": True, "dt_opt_s": 0.15 * (b_idx + 1)},
                }

        run_payload = {
            "seq": seq,
            "dt_preproc_f384_s": 3.5 + 0.5 * s_idx,
            "peak_rss_mb": 1050.0 + 50.0 * s_idx,
            "conditions": conds_dict,
            "budgets": budgets_dict,
        }
        (runs_dir / f"seq_{seq}.json").write_text(json.dumps(run_payload), encoding="utf-8")

    # Add a perturbation JSON that must be ignored by core aggregation
    pert_dir = runs_dir / "perturb_exp114b"
    pert_dir.mkdir()
    (pert_dir / "seq_00_A5_MULTI_HE_SURFACE_DT.json").write_text(
        json.dumps({"seq": "00", "condition": "A5_MULTI_HE_SURFACE_DT", "budget": "F384", "I2": {"t_cm": 999.0, "r_deg": 99.0}}),
        encoding="utf-8",
    )

    outputs = build_stats_and_tables(runs_dir=runs_dir, inits_dir=inits_dir, out_dir=out_dir)
    expected_files = {
        "baseline_regression.csv",
        "initialization_per_seq.csv",
        "core_ablation_per_seq.csv",
        "core_ablation_summary.csv",
        "factorial_ablation.csv",
        "contribution_analysis.csv",
        "paired_statistics.csv",
        "frame_budget_interaction.csv",
        "runtime_summary.json",
    }
    assert {p.name for p in outputs.values()} == expected_files
    for p in outputs.values():
        assert p.is_file()

    # Check all CSVs have zero NaNs/Infs
    csv_data = {name: _assert_no_nan_in_csv(out_dir / name) for name in expected_files if name.endswith(".csv")}

    # Verify Table 2: N1 explicitly unavailable
    n1_rows = [r for r in csv_data["initialization_per_seq.csv"] if r["init_name"] == "N1"]
    assert len(n1_rows) == 11
    assert all(r["status"] == N1_STATUS and r["init_ok"] == "0" for r in n1_rows)

    # Verify Table 3: Oracle strictly separated & perturbation file ignored
    a0_rows = [r for r in csv_data["core_ablation_summary.csv"] if r["condition"] == "A0_GT_DT"]
    a5_all11_i2 = [
        r for r in csv_data["core_ablation_summary.csv"]
        if r["condition"] == "A5_MULTI_HE_SURFACE_DT" and r["subset"] == "All_11" and r["iter"] == "I2"
    ]
    assert all(r["is_oracle"] == "1" and r["method_group"] == "oracle" for r in a0_rows)
    assert len(a5_all11_i2) == 1
    assert a5_all11_i2[0]["is_oracle"] == "0"
    assert a5_all11_i2[0]["method_group"] == "gt_free_core"
    assert int(a5_all11_i2[0]["n_eval"]) == 3
    assert float(a5_all11_i2[0]["mean_t_cm"]) == pytest.approx(1.4, abs=1e-4)  # (1.2 + 1.4 + 1.6)/3

    # Verify Table 5: 4 factorial conditions x 3 subsets = 12 rows
    assert len(csv_data["factorial_ablation.csv"]) == 12
    assert {r["condition"] for r in csv_data["factorial_ablation.csv"]} == {
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        "A4b_GLOBAL_INIT_MULTI_SCALE",
        "A5b_MULTI_INIT_GLOBAL_SCALE",
        "A5_MULTI_HE_SURFACE_DT",
    }

    # Verify Table 10 & paired_statistics contain all Section-9 + before/after DT comparisons
    contrib_ids = {r["comparison_id"] for r in csv_data["contribution_analysis.csv"]}
    for comp_id, *_ in SECTION9_COMPARISONS:
        assert comp_id in contrib_ids
    for cond in CORE_CONDITIONS:
        assert f"dt_refinement_effect__{cond}" in contrib_ids
    # Every paired row for seqs 00,01,02 has finite numeric CI, p-value, and LOSO
    p_a5_a1_i2 = [
        r for r in csv_data["paired_statistics.csv"]
        if r["comparison_id"] == "full_pipeline_vs_nominal_n0" and r["iter"] == "I2" and r["subset"] == "All_11" and r["metric"] == "t_cm"
    ]
    assert len(p_a5_a1_i2) == 1
    assert int(p_a5_a1_i2[0]["n_paired"]) == 3
    assert float(p_a5_a1_i2[0]["ci95_lo"]) <= float(p_a5_a1_i2[0]["mean_diff"]) <= float(p_a5_a1_i2[0]["ci95_hi"])
    assert 0.0 <= float(p_a5_a1_i2[0]["wilcoxon_p"]) <= 1.0
    assert 0.0 <= float(p_a5_a1_i2[0]["mcnemar_exact_p"]) <= 1.0
    assert p_a5_a1_i2[0]["loso_most_inf_seq"] in synth_seqs

    # Verify Table 11: both summary and per_seq rows across all 4 budgets
    fb_rows = csv_data["frame_budget_interaction.csv"]
    assert {r["row_type"] for r in fb_rows} == {"summary", "per_seq"}
    assert {r["budget"] for r in fb_rows} == set(DT_BUDGETS_114F)
    assert {r["condition"] for r in fb_rows} == set(BUDGET_CONDITIONS_114F)

    # Verify Table 12: runtime_summary.json strictly separates measured vs historical
    rt = json.loads((out_dir / "runtime_summary.json").read_text(encoding="utf-8"))
    _assert_no_nan_in_json(rt)
    assert rt["measured_exp114"]["is_measured_in_exp114"] is True
    assert rt["historical_cached_upstream_reference"]["is_measured_in_exp114"] is False
    assert rt["measured_exp114"]["aggregate"]["he_glob_s"]["n_seqs"] == 3
    assert rt["measured_exp114"]["aggregate"]["dt_opt_s"]["n_seqs"] == 3
    assert rt["measured_exp114"]["aggregate"]["peak_rss_mb"]["max_mb"] == pytest.approx(1150.0, abs=1e-2)


def test_sibling_schema_compatibility(tmp_path: Path) -> None:
    """Verify exact compatibility with exp114_motion_surface.py and exp114_dt_runner.py JSON layouts."""
    inits_dir = tmp_path / "inits"
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "out"
    inits_dir.mkdir()
    runs_dir.mkdir()

    X_gt = np.array(N0_POSE, dtype=np.float64, copy=True)
    X_gt[:3, 3] = np.array([0.04, -0.09, -0.30], dtype=np.float64)
    X_a5_c3 = _pose_with_err(X_gt, (3.0, 0.0, 0.0), (0.08, 0.0, 0.0))
    X_a5_i1 = _pose_with_err(X_gt, (1.5, 0.0, 0.0), (0.05, 0.0, 0.0))
    X_a5_i2 = _pose_with_err(X_gt, (1.0, 0.0, 0.0), (0.04, 0.0, 0.0))

    inits_payload = {
        "experiment": "SPADE-EXP-114",
        "seq": "00",
        "X_gt_4x4": X_gt.tolist(),
        "runtime_s": {"he_prep_s": 0.2, "he_glob_s": 0.5, "he_multi_s": 0.9, "total_s": 6.0},
        "conditions": {
            "A3_MULTI_HE_DT": {
                "X_init_4x4": _pose_with_err(X_gt, (7.0, 0.0, 0.0), (0.12, 0.0, 0.0)).tolist(),
                "X_he_4x4": _pose_with_err(X_gt, (7.0, 0.0, 0.0), (0.12, 0.0, 0.0)).tolist(),
                "runtime_s": {"he_multi_s": 0.9},
            },
            "A5_MULTI_HE_SURFACE_DT": {
                "X_init_4x4": X_a5_c3.tolist(),
                "X_he_4x4": _pose_with_err(X_gt, (7.0, 0.0, 0.0), (0.12, 0.0, 0.0)).tolist(),
                "runtime_s": {"he_multi_s": 0.9, "gnd_pre_s": 0.03, "surface_s": 4.1},
                "eval_init": {"t_cm": 3.0, "r_deg": 0.08},
            },
        },
    }
    (inits_dir / "seq_00_inits.json").write_text(json.dumps(inits_payload), encoding="utf-8")

    run_payload = {
        "experiment": "SPADE-EXP-114",
        "seq": "00",
        "group": "114a_f384",
        "budget": "F384",
        "runtime_memory": {"cache_build_s": 4.5, "solver_total_s": 2.1, "wall_clock_s": 7.0, "peak_rss_mib": 1120.5},
        "runs": {
            "A5_MULTI_HE_SURFACE_DT": {
                "init_ok": True,
                "X_final_4x4": X_a5_i2.tolist(),
                "failure_class": "F8",
                "I1": {
                    "X_before_4x4": X_a5_c3.tolist(),
                    "X_after_4x4": X_a5_i1.tolist(),
                    "n_visible_edges": 500,
                    "n_dt_active": 400,
                    "opt_status": 2,
                    "opt_success": True,
                    "is_hard_discard": False,
                    "dt_opt_s": 1.2,
                },
                "I2": {
                    "X_before_4x4": X_a5_i1.tolist(),
                    "X_after_4x4": X_a5_i2.tolist(),
                    "n_visible_edges": 500,
                    "n_dt_active": 410,
                    "opt_status": 2,
                    "opt_success": True,
                    "is_hard_discard": False,
                    "dt_opt_s": 0.9,
                },
            }
        },
    }
    (runs_dir / "seq_00_114a_f384.json").write_text(json.dumps(run_payload), encoding="utf-8")

    outputs = build_stats_and_tables(runs_dir=runs_dir, inits_dir=inits_dir, out_dir=out_dir)
    rt = json.loads(outputs["runtime_summary"].read_text(encoding="utf-8"))
    _assert_no_nan_in_json(rt)
    s00 = rt["measured_exp114"]["per_seq"]["00"]
    assert s00["he_glob_s"] == pytest.approx(0.5, abs=1e-4)
    assert s00["he_multi_s"] == pytest.approx(0.9, abs=1e-4)
    assert s00["gnd_pre_s"] == pytest.approx(0.03, abs=1e-4)
    assert s00["surface_s"] == pytest.approx(4.1, abs=1e-4)
    assert s00["dt_preproc_f384_s"] == pytest.approx(4.5, abs=1e-4)
    assert s00["dt_opt_s"] == pytest.approx(2.1, abs=1e-4)
    assert s00["peak_rss_mb"] == pytest.approx(1120.5, abs=1e-2)

    init_rows = _assert_no_nan_in_csv(outputs["initialization_per_seq"])
    mhe_00 = [r for r in init_rows if r["seq"] == "00" and r["init_name"] == "Multi_HE"]
    assert len(mhe_00) == 1 and mhe_00[0]["status"] == "ok"

    core_rows = _assert_no_nan_in_csv(outputs["core_ablation_per_seq"])
    a5_00_i2 = [
        r for r in core_rows
        if r["seq"] == "00" and r["condition"] == "A5_MULTI_HE_SURFACE_DT" and r["iter"] == "I2"
    ]
    assert len(a5_00_i2) == 1
    assert a5_00_i2[0]["n_visible"] == "500"
    assert a5_00_i2[0]["n_active"] == "410"
    assert float(a5_00_i2[0]["gate_survival"]) == pytest.approx(0.82, abs=1e-5)
    assert a5_00_i2[0]["failure_code"] == "F8"

