#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-114 Agent D (basin & convergence analysis).

Uses synthetic checkpoints only; never runs full KITTI sequences.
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
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_basin_analysis import (
    FAILURE_ANALYSIS_FIELDS,
    JOINT_BASIN_FIELDS,
    NOTE_OPERATIONAL_EQUIV,
    ROTATION_BASIN_FIELDS,
    SOLUTION_EQUIV_FIELDS,
    TRANSLATION_BASIN_FIELDS,
    build_basin_and_equiv_outputs,
)
from exp114_common import (
    DT_MIN_ACTIVE,
    EQUIV_LOOSE_R_DEG,
    EQUIV_LOOSE_T_CM,
    EQUIV_MOD_R_DEG,
    EQUIV_MOD_T_CM,
    EQUIV_STRICT_R_DEG,
    EQUIV_STRICT_T_CM,
    classify_failure,
    classify_solution_equivalence,
    pose_distance_se3,
)


def _make_pose(t_cm: tuple[float, float, float], rotvec_deg: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(np.deg2rad(np.asarray(rotvec_deg, dtype=np.float64))).as_matrix()
    T[:3, 3] = np.asarray(t_cm, dtype=np.float64) / 100.0
    return T


def _perturb_from_gt(X_gt: np.ndarray, t_cm: tuple[float, float, float], rotvec_deg: tuple[float, float, float]) -> np.ndarray:
    X = X_gt.copy()
    dR = Rotation.from_rotvec(np.deg2rad(np.asarray(rotvec_deg, dtype=np.float64))).as_matrix()
    X[:3, :3] = dR @ X_gt[:3, :3]
    X[:3, 3] = X_gt[:3, 3] + np.asarray(t_cm, dtype=np.float64) / 100.0
    return X


def _assert_no_nan_in_csv(path: Path, expected_fields: list[str]) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    low = text.lower()
    for bad in ("nan", "inf", "-inf"):
        for line_idx, line in enumerate(low.splitlines()):
            if line_idx == 0:
                continue
            for cell in line.split(","):
                assert cell.strip() != bad, f"Found {bad!r} in {path.name} line {line_idx + 1}: {line}"
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == expected_fields
        rows = list(reader)
    return rows


def test_pose_distance_se3_symmetry_and_identity() -> None:
    A = _make_pose((10.0, -25.0, 5.0), (0.3, -0.8, 1.2))
    B = _make_pose((13.4, -21.0, 7.5), (-0.2, 0.5, 0.9))

    d_aa = pose_distance_se3(A, A)
    assert d_aa["dT_cm"] == pytest.approx(0.0, abs=1e-12)
    assert d_aa["dR_deg"] == pytest.approx(0.0, abs=1e-12)
    assert d_aa["max_abs_diff"] == pytest.approx(0.0, abs=1e-12)

    d_ab = pose_distance_se3(A, B)
    d_ba = pose_distance_se3(B, A)
    assert d_ab["dT_cm"] == pytest.approx(d_ba["dT_cm"], abs=1e-12)
    assert d_ab["dR_deg"] == pytest.approx(d_ba["dR_deg"], abs=1e-12)
    assert d_ab["dR_rad"] == pytest.approx(d_ba["dR_rad"], abs=1e-12)
    assert d_ab["max_abs_diff"] == pytest.approx(d_ba["max_abs_diff"], abs=1e-12)

    # Signed translation flips sign
    for a, b in zip(d_ab["dt_cm"], d_ba["dt_cm"]):
        assert a == pytest.approx(-b, abs=1e-12)


def test_solution_equivalence_boundaries() -> None:
    eps = 1e-6
    # Strictly inside strict threshold
    assert classify_solution_equivalence(EQUIV_STRICT_T_CM - eps, EQUIV_STRICT_R_DEG - eps) == {
        "strict_equiv": 1,
        "moderate_equiv": 1,
        "loose_equiv": 1,
    }
    # At exact strict boundary (strict condition is '<', so strict=0, moderate=1, loose=1)
    assert classify_solution_equivalence(EQUIV_STRICT_T_CM, EQUIV_STRICT_R_DEG - eps) == {
        "strict_equiv": 0,
        "moderate_equiv": 1,
        "loose_equiv": 1,
    }
    # Rotation exceeds strict but inside moderate
    assert classify_solution_equivalence(0.05, EQUIV_STRICT_R_DEG + eps) == {
        "strict_equiv": 0,
        "moderate_equiv": 1,
        "loose_equiv": 1,
    }
    # Between moderate and loose
    assert classify_solution_equivalence(EQUIV_MOD_T_CM, EQUIV_MOD_R_DEG - eps) == {
        "strict_equiv": 0,
        "moderate_equiv": 0,
        "loose_equiv": 1,
    }
    assert classify_solution_equivalence(EQUIV_LOOSE_T_CM - eps, EQUIV_LOOSE_R_DEG - eps) == {
        "strict_equiv": 0,
        "moderate_equiv": 0,
        "loose_equiv": 1,
    }
    # At exact loose boundary or above -> all 0
    assert classify_solution_equivalence(EQUIV_LOOSE_T_CM, 0.0) == {
        "strict_equiv": 0,
        "moderate_equiv": 0,
        "loose_equiv": 0,
    }
    assert classify_solution_equivalence(0.0, EQUIV_LOOSE_R_DEG) == {
        "strict_equiv": 0,
        "moderate_equiv": 0,
        "loose_equiv": 0,
    }
    # Non-finite values -> all 0
    assert classify_solution_equivalence(math.nan, 0.0) == {
        "strict_equiv": 0,
        "moderate_equiv": 0,
        "loose_equiv": 0,
    }
    assert classify_solution_equivalence(0.0, math.inf) == {
        "strict_equiv": 0,
        "moderate_equiv": 0,
        "loose_equiv": 0,
    }


def test_failure_classification_priority() -> None:
    # F0 dominates everything
    assert classify_failure(
        init_ok=False,
        n_visible=0,
        n_active=0,
        skipped_insufficient=True,
        opt_status=0,
        opt_success=False,
        is_hard_discard=True,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F0"

    # F1 dominates F2, F4, F3, F8
    assert classify_failure(
        init_ok=True,
        n_visible=DT_MIN_ACTIVE - 1,
        n_active=0,
        skipped_insufficient=True,
        opt_status=0,
        opt_success=False,
        is_hard_discard=True,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F1"

    # F2 dominates F4, F3, F8 (via n_active or skipped_insufficient)
    assert classify_failure(
        init_ok=True,
        n_visible=DT_MIN_ACTIVE,
        n_active=DT_MIN_ACTIVE - 1,
        skipped_insufficient=False,
        opt_status=0,
        opt_success=False,
        is_hard_discard=True,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F2"
    assert classify_failure(
        init_ok=True,
        n_visible=100,
        n_active=100,
        skipped_insufficient=True,
        opt_status=0,
        opt_success=False,
        is_hard_discard=True,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F2"

    # F4 dominates F3, F8 (hard discard or opt_status == 0)
    assert classify_failure(
        init_ok=True,
        n_visible=100,
        n_active=80,
        skipped_insufficient=False,
        opt_status=2,
        opt_success=False,
        is_hard_discard=True,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F4"
    assert classify_failure(
        init_ok=True,
        n_visible=100,
        n_active=80,
        skipped_insufficient=False,
        opt_status=0,
        opt_success=True,
        is_hard_discard=False,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F4"

    # F3 dominates F8/F6/F7/F5 (solver failure or non-finite error)
    assert classify_failure(
        init_ok=True,
        n_visible=100,
        n_active=80,
        skipped_insufficient=False,
        opt_status=-1,
        opt_success=False,
        is_hard_discard=False,
        t_cm=1.0,
        r_deg=0.05,
    ) == "F3"
    assert classify_failure(
        init_ok=True,
        n_visible=100,
        n_active=80,
        skipped_insufficient=False,
        opt_status=2,
        opt_success=True,
        is_hard_discard=False,
        t_cm=math.nan,
        r_deg=0.05,
    ) == "F3"

    # Geometric outcome taxonomy: F8 (ok), F6 (rot fail), F7 (trans fail), F5 (both fail)
    common_ok = dict(
        init_ok=True,
        n_visible=100,
        n_active=80,
        skipped_insufficient=False,
        opt_status=2,
        opt_success=True,
        is_hard_discard=False,
    )
    assert classify_failure(**common_ok, t_cm=4.9, r_deg=0.19) == "F8"
    assert classify_failure(**common_ok, t_cm=4.9, r_deg=0.20) == "F6"
    assert classify_failure(**common_ok, t_cm=5.0, r_deg=0.19) == "F7"
    assert classify_failure(**common_ok, t_cm=5.0, r_deg=0.20) == "F5"


def _write_synthetic_two_seq_fixtures(inits_dir: Path, runs_dir: Path) -> None:
    inits_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    X_gt_map = {
        "00": _make_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "01": _make_pose((5.0, -3.0, 2.0), (0.5, -0.3, 0.2)),
    }

    for seq in ("00", "01"):
        X_gt = X_gt_map[seq]
        X_a0_i1 = _perturb_from_gt(X_gt, (1.0, 0.5, 0.0), (0.05, 0.02, 0.0))
        X_a0_i2 = _perturb_from_gt(X_gt, (0.8, 0.3, 0.0), (0.04, 0.02, 0.0))
        X_a5_i1 = _perturb_from_gt(X_gt, (1.04, 0.51, 0.0), (0.051, 0.02, 0.0))
        X_a5_i2 = _perturb_from_gt(X_gt, (0.83, 0.31, 0.0), (0.041, 0.02, 0.0))
        X_a1_i1 = _perturb_from_gt(X_gt, (35.0, 12.0, -8.0), (1.2, -0.6, 0.4))
        X_a1_i2 = _perturb_from_gt(X_gt, (28.0, 10.0, -6.0), (0.9, -0.4, 0.3))
        X_a3_i1 = _perturb_from_gt(X_gt, (2.5, 0.8, 0.2), (0.09, 0.03, 0.0))
        X_a3_i2 = _perturb_from_gt(X_gt, (1.9, 0.6, 0.1), (0.07, 0.02, 0.0))

        # Agent A init file
        (inits_dir / f"seq_{seq}_inits.json").write_text(
            json.dumps(
                {
                    "seq": seq,
                    "X_gt_4x4": X_gt.tolist(),
                    "inits": {
                        "A0_GT_DT": X_gt.tolist(),
                        "A1_NOMINAL_N0_DT": _perturb_from_gt(X_gt, (40.0, 0.0, 0.0), (1.5, 0.0, 0.0)).tolist(),
                        "A3_MULTI_HE_DT": _perturb_from_gt(X_gt, (8.0, 0.0, 0.0), (0.2, 0.0, 0.0)).tolist(),
                        "A5_MULTI_HE_SURFACE_DT": _perturb_from_gt(X_gt, (3.0, 0.0, 0.0), (0.08, 0.0, 0.0)).tolist(),
                    },
                }
            ),
            encoding="utf-8",
        )

        # Agent C 114A (mix dict outer_iters for seq 00 and flat X_I1_4x4/X_I2_4x4 + list runs for seq 01)
        if seq == "00":
            payload_114a = {
                "seq": seq,
                "runs": {
                    "A0_GT_DT": {
                        "outer_iters": {
                            "I1": {"X_4x4": X_a0_i1.tolist(), "opt_status": 2, "final_cost": 1.10, "n_visible": 200, "n_active": 150},
                            "I2": {"X_4x4": X_a0_i2.tolist(), "opt_status": 2, "final_cost": 1.05, "n_visible": 200, "n_active": 155},
                        }
                    },
                    "A1_NOMINAL_N0_DT": {
                        "outer_iters": {
                            "I1": {"X_4x4": X_a1_i1.tolist(), "opt_status": 2, "final_cost": 4.20, "n_visible": 180, "n_active": 40, "skipped_insufficient": True},
                            "I2": {"X_4x4": X_a1_i2.tolist(), "opt_status": 2, "final_cost": 3.80, "n_visible": 180, "n_active": 110},
                        }
                    },
                    "A3_MULTI_HE_DT": {
                        "outer_iters": {
                            "I1": {"X_4x4": X_a3_i1.tolist(), "opt_status": 2, "final_cost": 1.40, "n_visible": 195, "n_active": 140},
                            "I2": {"X_4x4": X_a3_i2.tolist(), "opt_status": 2, "final_cost": 1.32, "n_visible": 195, "n_active": 142},
                        }
                    },
                    "A5_MULTI_HE_SURFACE_DT": {
                        "outer_iters": {
                            "I1": {
                                "X_4x4": X_a5_i1.tolist(),
                                "opt_status": 2,
                                "final_cost": 1.12,
                                "n_visible": 200,
                                "n_active": 149,
                                "common_cost_gt_dt": 1.11,
                                "jaccard_gt_dt": 0.96,
                            },
                            "I2": {
                                "X_4x4": X_a5_i2.tolist(),
                                "opt_status": 2,
                                "final_cost": 1.06,
                                "n_visible": 200,
                                "n_active": 154,
                                "common_support": {
                                    "gt_dt": {"common_cost": 1.055, "jaccard": 0.98},
                                    "full_dt": {"common_cost": 1.06, "jaccard": 1.0},
                                },
                            },
                        }
                    },
                },
            }
        else:
            payload_114a = {
                "seq": seq,
                "runs": [
                    {
                        "cond_id": "A0_GT_DT",
                        "X_I1_4x4": X_a0_i1.tolist(),
                        "X_I2_4x4": X_a0_i2.tolist(),
                        "opt_status": 2,
                        "n_visible": 210,
                        "n_active": 160,
                    },
                    {
                        "cond_id": "A1_NOMINAL_N0_DT",
                        "X_I1_4x4": X_a1_i1.tolist(),
                        "X_I2_4x4": X_a1_i2.tolist(),
                        "opt_status": 2,
                        "n_visible": 170,
                        "n_active": 120,
                    },
                    {
                        "cond_id": "A3_MULTI_HE_DT",
                        "X_I1_4x4": X_a3_i1.tolist(),
                        "X_I2_4x4": X_a3_i2.tolist(),
                        "opt_status": 2,
                        "n_visible": 190,
                        "n_active": 145,
                    },
                    {
                        "cond_id": "A5_MULTI_HE_SURFACE_DT",
                        "X_I1_4x4": X_a5_i1.tolist(),
                        "X_I2_4x4": X_a5_i2.tolist(),
                        "opt_status": 2,
                        "n_visible": 208,
                        "n_active": 158,
                    },
                ],
                "common_support": {
                    "A5_MULTI_HE_SURFACE_DT": {
                        "I2": {
                            "gt_dt": {"common_cost": 1.04, "jaccard": 0.97},
                            "full_dt": {"common_cost": 1.04, "jaccard": 1.0},
                        }
                    }
                },
            }
        (runs_dir / f"seq_{seq}_114a_f384.json").write_text(json.dumps(payload_114a), encoding="utf-8")

        # Agent C 114B Axis (translation + rotation with deliberate +/- asymmetry on seq 01)
        axis_runs: dict[str, dict] = {}
        for mag_cm in (5.0, 20.0):
            for ax in ("Tx", "Ty", "Tz"):
                for sgn in ("+", "-"):
                    cid = f"T_{sgn}{ax}_{mag_cm:g}cm"
                    fail_case = (mag_cm == 20.0 and ax == "Tx" and sgn == "-" and seq == "01")
                    X_out = (
                        _perturb_from_gt(X_gt, (18.0, 2.0, 0.0), (0.35, 0.0, 0.0))
                        if fail_case
                        else _perturb_from_gt(X_gt, (0.85, 0.31, 0.0), (0.041, 0.02, 0.0))
                    )
                    axis_runs[cid] = {
                        "kind": "translation",
                        "axis": ax,
                        "sign": sgn,
                        "mag_cm": mag_cm,
                        "X_init_4x4": _perturb_from_gt(
                            X_gt,
                            (mag_cm if (ax == "Tx" and sgn == "+") else (-mag_cm if ax == "Tx" else 0.0),
                             mag_cm if (ax == "Ty" and sgn == "+") else (-mag_cm if ax == "Ty" else 0.0),
                             mag_cm if (ax == "Tz" and sgn == "+") else (-mag_cm if ax == "Tz" else 0.0)),
                            (0.0, 0.0, 0.0),
                        ).tolist(),
                        "outer_iters": {
                            "I1": {"X_4x4": X_out.tolist(), "opt_status": 2, "n_visible": 200, "n_active": 120, "nfev": 15, "init_med_dt_px": 2.1, "init_gate_survival": 0.9},
                            "I2": {"X_4x4": X_out.tolist(), "opt_status": 2, "n_visible": 200, "n_active": 130, "nfev": 12, "init_med_dt_px": 1.2, "init_gate_survival": 0.95},
                        },
                    }
        for mag_deg in (0.1, 1.0):
            for ax in ("Rx", "Ry", "Rz"):
                for sgn in ("+", "-"):
                    cid = f"R_{sgn}{ax}_{mag_deg:g}deg"
                    fail_case = (mag_deg == 1.0 and seq == "01" and sgn == "-")
                    X_out = (
                        _perturb_from_gt(X_gt, (2.0, 0.0, 0.0), (0.45, 0.0, 0.0))
                        if fail_case
                        else _perturb_from_gt(X_gt, (0.82, 0.30, 0.0), (0.04, 0.02, 0.0))
                    )
                    axis_runs[cid] = {
                        "kind": "rotation",
                        "axis": ax,
                        "sign": sgn,
                        "mag_deg": mag_deg,
                        "X_init_4x4": _perturb_from_gt(X_gt, (0.0, 0.0, 0.0), (mag_deg, 0.0, 0.0)).tolist(),
                        "outer_iters": {
                            "I1": {"X_4x4": X_out.tolist(), "opt_status": 2, "n_visible": 195, "n_active": 115, "nfev": 18, "init_med_dt_px": 3.0, "init_gate_survival": 0.85},
                            "I2": {"X_4x4": X_out.tolist(), "opt_status": 2, "n_visible": 195, "n_active": 125, "nfev": 14, "init_med_dt_px": 1.5, "init_gate_survival": 0.92},
                        },
                    }
        (runs_dir / f"seq_{seq}_114b_axis_f384.json").write_text(
            json.dumps({"seq": seq, "runs": axis_runs}), encoding="utf-8"
        )

        # Agent C 114B Joint
        joint_runs = []
        for t_mag in (5.0, 20.0):
            for r_mag in (0.1, 0.5):
                for d_idx in range(2):
                    fail_case = (t_mag == 20.0 and r_mag == 0.5 and seq == "01" and d_idx == 1)
                    X_out = (
                        _perturb_from_gt(X_gt, (12.0, 3.0, 0.0), (0.15, 0.0, 0.0))
                        if fail_case
                        else _perturb_from_gt(X_gt, (0.85, 0.31, 0.0), (0.041, 0.02, 0.0))
                    )
                    joint_runs.append(
                        {
                            "cond_id": f"J_t{t_mag:g}cm_r{r_mag:g}deg_d{d_idx}",
                            "t_mag_cm": t_mag,
                            "r_mag_deg": r_mag,
                            "dir_id": f"d{d_idx}",
                            "X_init_4x4": _perturb_from_gt(X_gt, (t_mag, 0.0, 0.0), (r_mag, 0.0, 0.0)).tolist(),
                            "outer_iters": {
                                "I1": {"X_4x4": X_out.tolist(), "opt_status": 2, "n_visible": 200, "n_active": 120, "nfev": 20, "init_med_dt_px": 2.4, "init_gate_survival": 0.88},
                                "I2": {"X_4x4": X_out.tolist(), "opt_status": 2, "n_visible": 200, "n_active": 130, "nfev": 16, "init_med_dt_px": 1.3, "init_gate_survival": 0.94},
                            },
                        }
                    )
        (runs_dir / f"seq_{seq}_114b_joint_f384.json").write_text(
            json.dumps({"seq": seq, "runs": joint_runs}), encoding="utf-8"
        )

        # Agent C 114E Rays
        rays_payload = {
            "seq": seq,
            "rays": {
                "A1_NOMINAL_N0_DT": [
                    {
                        "cond_id": "RAY_A1_a0.25",
                        "source_cond": "A1_NOMINAL_N0_DT",
                        "alpha": 0.25,
                        "X_init_4x4": _perturb_from_gt(X_gt, (10.0, 0.0, 0.0), (0.375, 0.0, 0.0)).tolist(),
                        "outer_iters": {
                            "I1": {"X_4x4": _perturb_from_gt(X_gt, (1.1, 0.4, 0.0), (0.05, 0.02, 0.0)).tolist(), "opt_status": 2, "n_visible": 200, "n_active": 140},
                            "I2": {"X_4x4": _perturb_from_gt(X_gt, (0.9, 0.32, 0.0), (0.042, 0.02, 0.0)).tolist(), "opt_status": 2, "n_visible": 200, "n_active": 145},
                        },
                    },
                    {
                        "cond_id": "RAY_A1_a0.5",
                        "source_cond": "A1_NOMINAL_N0_DT",
                        "alpha": 0.5,
                        "X_init_4x4": _perturb_from_gt(X_gt, (20.0, 0.0, 0.0), (0.75, 0.0, 0.0)).tolist(),
                        "outer_iters": {
                            "I1": {"X_4x4": _perturb_from_gt(X_gt, (4.0, 1.0, 0.0), (0.12, 0.04, 0.0)).tolist(), "opt_status": 2, "n_visible": 190, "n_active": 120},
                            "I2": {"X_4x4": _perturb_from_gt(X_gt, (3.2, 0.8, 0.0), (0.10, 0.03, 0.0)).tolist(), "opt_status": 2, "n_visible": 190, "n_active": 125},
                        },
                    },
                    {
                        "cond_id": "RAY_A1_a0.75",
                        "source_cond": "A1_NOMINAL_N0_DT",
                        "alpha": 0.75,
                        "X_init_4x4": _perturb_from_gt(X_gt, (30.0, 0.0, 0.0), (1.125, 0.0, 0.0)).tolist(),
                        "outer_iters": {
                            "I1": {"X_4x4": _perturb_from_gt(X_gt, (18.0, 6.0, 0.0), (0.65, 0.0, 0.0)).tolist(), "opt_status": 2, "n_visible": 185, "n_active": 90},
                            "I2": {"X_4x4": _perturb_from_gt(X_gt, (15.0, 5.0, 0.0), (0.55, 0.0, 0.0)).tolist(), "opt_status": 2, "n_visible": 185, "n_active": 95},
                        },
                    },
                ]
            },
        }
        (runs_dir / f"seq_{seq}_114e_rays_f384.json").write_text(json.dumps(rays_payload), encoding="utf-8")


def test_end_to_end_synthetic_two_seqs(tmp_path: Path) -> None:
    inits_dir = tmp_path / "inits"
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "out"
    _write_synthetic_two_seq_fixtures(inits_dir, runs_dir)

    summary = build_basin_and_equiv_outputs(runs_dir=runs_dir, inits_dir=inits_dir, out_dir=out_dir)

    assert set(summary["loaded_groups"]) == {"INITS", "114A", "114B_AXIS", "114B_JOINT", "114E"}
    assert summary["missing_groups"] == []
    assert summary["note"] == NOTE_OPERATIONAL_EQUIV

    # Strict RFC 8259 JSON parse rejecting NaN/Infinity
    def _reject_const(tok: str) -> None:
        raise AssertionError(f"Non-standard JSON constant found: {tok}")

    raw_json = (out_dir / "basin_analysis_summary.json").read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=_reject_const)

    # All 5 CSVs exist, exact fields, zero NaNs/infs
    equiv_rows = _assert_no_nan_in_csv(out_dir / "solution_equivalence.csv", SOLUTION_EQUIV_FIELDS)
    trans_rows = _assert_no_nan_in_csv(out_dir / "translation_basin.csv", TRANSLATION_BASIN_FIELDS)
    rot_rows = _assert_no_nan_in_csv(out_dir / "rotation_basin.csv", ROTATION_BASIN_FIELDS)
    joint_rows = _assert_no_nan_in_csv(out_dir / "joint_basin.csv", JOINT_BASIN_FIELDS)
    fail_rows = _assert_no_nan_in_csv(out_dir / "failure_analysis.csv", FAILURE_ANALYSIS_FIELDS)

    # Counts:
    # 114A: 2 seqs * 4 conds * 2 iters = 16; 114E: 2 seqs * 3 alphas * 2 iters = 12 -> total 28
    assert len(equiv_rows) == 28
    # Trans: 2 seqs * 2 mags * 3 axes * 2 signs * 2 iters = 48
    assert len(trans_rows) == 48
    # Rot: 2 seqs * 2 mags * 3 axes * 2 signs * 2 iters = 48
    assert len(rot_rows) == 48
    # Joint: 2 seqs * 2 t_mags * 2 r_mags * 2 dirs * 2 iters = 32
    assert len(joint_rows) == 32
    assert len(fail_rows) > 0

    # Check A5 vs A0_GT_DT equivalence is strict=1, note set, common_support propagated
    a5_00_i2 = [
        r for r in equiv_rows if r["seq"] == "00" and r["cond_id"] == "A5_MULTI_HE_SURFACE_DT" and r["outer_iter"] == "I2"
    ][0]
    assert a5_00_i2["strict_eq_gt_dt"] == "1"
    assert a5_00_i2["note"] == NOTE_OPERATIONAL_EQUIV
    assert float(a5_00_i2["common_cost_gt_dt"]) == pytest.approx(1.055)
    assert float(a5_00_i2["jaccard_gt_dt"]) == pytest.approx(0.98)

    # Check A1 seq 00 I1 classified as F2 (n_active=40 < 50)
    a1_00_i1 = [
        r for r in equiv_rows if r["seq"] == "00" and r["cond_id"] == "A1_NOMINAL_N0_DT" and r["outer_iter"] == "I1"
    ][0]
    assert a1_00_i1["failure_class"] == "F2"

    # Check Tables 6/7/8 + asymmetry + basin radii + worst seq
    t6_i2 = parsed["table6_translation_basin"]["All_11"]["I2"]
    assert t6_i2["basin_radii"]["joint_5_02_macro"]["r100"] == pytest.approx(5.0)
    assert t6_i2["by_magnitude"]["20"]["worst_seq"] == "01"
    assert t6_i2["by_magnitude"]["20"]["axis_plus_minus_asymmetry"]["Tx"]["abs_diff"] == pytest.approx(0.5)

    t7_i2 = parsed["table7_rotation_basin"]["All_11"]["I2"]
    assert t7_i2["basin_radii"]["joint_5_02_macro"]["r100"] == pytest.approx(0.1)

    t8_i2 = parsed["table8_joint_basin"]["All_11"]["I2"]
    assert t8_i2["grid_summary"]["n_cells"] == 4
    assert t8_i2["grid_summary"]["cells_100pct_joint_5_02"] == 3

    # Non_Hwy_10 excludes seq 01, so all 20cm translation perturbations pass!
    t6_nh_i2 = parsed["table6_translation_basin"]["Non_Hwy_10"]["I2"]
    assert t6_nh_i2["basin_radii"]["joint_5_02_macro"]["r100"] == pytest.approx(20.0)

    # EXP-114E ray monotonicity & thresholds (augmented with 0.0 and 1.0 endpoints from 114A)
    ray_i2 = parsed["exp114e_ray_analysis"]["All_11"]["A1_NOMINAL_N0_DT"]["I2"]
    assert sorted(ray_i2["by_alpha"].keys(), key=float) == ["0", "0.25", "0.5", "0.75", "1"]
    assert ray_i2["macro_monotone_nonincreasing_joint_5_02"] is True
    assert ray_i2["threshold_alpha_100"] == pytest.approx(0.5)
    assert ray_i2["macro_first_failing_alpha_joint_5_02"] == pytest.approx(0.75)

    # H1..H6 structured evidence present
    hyp = parsed["hypotheses_evidence"]
    assert len(hyp) == 6
    assert hyp["H1_initialization_necessity"]["status"] == "supported"
    assert hyp["H4_operational_solution_equivalence"]["status"] == "supported"
    assert hyp["H6_ray_interpolation_monotonicity"]["status"] == "supported"


def test_missing_optional_groups_and_cli(tmp_path: Path) -> None:
    inits_dir = tmp_path / "inits"
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "out_cli"
    inits_dir.mkdir()
    runs_dir.mkdir()

    X_gt = _make_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    (runs_dir / "seq_00_114a_f384.json").write_text(
        json.dumps(
            {
                "seq": "00",
                "X_gt_4x4": X_gt.tolist(),
                "runs": {
                    "A0_GT_DT": {
                        "X_I1_4x4": _perturb_from_gt(X_gt, (0.5, 0.0, 0.0), (0.02, 0.0, 0.0)).tolist(),
                        "X_I2_4x4": _perturb_from_gt(X_gt, (0.4, 0.0, 0.0), (0.01, 0.0, 0.0)).tolist(),
                        "opt_status": 2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/experiments/exp114_basin_analysis.py"),
            "--runs-dir",
            str(runs_dir),
            "--inits-dir",
            str(inits_dir),
            "--out-dir",
            str(out_dir),
            "--seqs",
            "00",
        ],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert "EXP-114 Agent D complete" in proc.stdout

    summary = json.loads((out_dir / "basin_analysis_summary.json").read_text(encoding="utf-8"))
    assert summary["loaded_groups"] == ["114A"]
    assert set(summary["missing_groups"]) == {"INITS", "114B_AXIS", "114B_JOINT", "114E"}
    assert summary["hypotheses_evidence"]["H5_bounded_local_basin"]["status"] == "insufficient_data"
    assert summary["hypotheses_evidence"]["H6_ray_interpolation_monotonicity"]["status"] == "insufficient_data"
    for fname, fields in (
        ("solution_equivalence.csv", SOLUTION_EQUIV_FIELDS),
        ("translation_basin.csv", TRANSLATION_BASIN_FIELDS),
        ("rotation_basin.csv", ROTATION_BASIN_FIELDS),
        ("joint_basin.csv", JOINT_BASIN_FIELDS),
        ("failure_analysis.csv", FAILURE_ANALYSIS_FIELDS),
    ):
        _assert_no_nan_in_csv(out_dir / fname, fields)
