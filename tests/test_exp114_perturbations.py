#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-114B Oracle perturbation generator.

Covers:
  - Identity perturbation (a=0, b=0) equals X_gt exactly (0.0).
  - Exact translation magnitude & geodesic rotation magnitude (< 1e-12),
    det(R)=+1, orthogonality (< 1e-12), and strict decoupling (rotation does NOT
    perturb translation; translation does NOT perturb rotation).
  - Antipodal symmetry & identical directions across repeated calls / seed 114.
  - Exact counts: 36 trans + 36 rot + 200 joint + 15 ray = 287/seq.
  - Ray interpolation endpoints: ray(alpha=0) == X_gt, ray(alpha=1) == X_init,
    geodesic linearity at 0.25 / 0.5 / 0.75.
  - GT-independent manifest CSV write & verification helper against synthetic X_gt.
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
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import (
    JOINT_N_DIRECTIONS,
    JOINT_SEED,
    NOMINAL_R,
    RAY_ALPHAS,
    pose_distance_se3,
    pose_fingerprint,
    so3_geodesic_rad,
)
from exp114_perturbations import (
    DEFAULT_RAY_SOURCES,
    MANIFEST_FIELDNAMES,
    ZERO_MAG_ALIAS,
    apply_decoupled_perturbation,
    build_all_oracle_tasks,
    build_axis_perturbations,
    build_joint_perturbations,
    build_perturbation_manifest_rows,
    build_ray_interpolations,
    generate_joint_directions,
    interpolate_se3_ray,
    project_se3_so3,
    so3_exp,
    so3_log,
    verify_manifest_against_pose,
    write_perturbation_manifest,
)


def _make_pose(rotvec_deg: tuple[float, float, float], t_m: tuple[float, float, float]) -> np.ndarray:
    X = np.eye(4, dtype=np.float64)
    X[:3, :3] = Rotation.from_rotvec(np.deg2rad(rotvec_deg)).as_matrix() @ NOMINAL_R
    X[:3, 3] = np.asarray(t_m, dtype=np.float64)
    return X


@pytest.fixture
def x_gt() -> np.ndarray:
    return _make_pose((0.7, -1.2, 0.4), (0.045, -0.082, -0.271))


@pytest.fixture
def named_inits(x_gt: np.ndarray) -> dict[str, np.ndarray]:
    specs = [
        (0.18, np.array([1.0, -0.2, 0.3]), math.radians(0.8), np.array([0.2, 0.9, -0.1])),
        (0.09, np.array([-0.5, 0.7, 0.1]), math.radians(0.4), np.array([-0.8, 0.1, 0.5])),
        (0.06, np.array([0.1, 0.3, -0.9]), math.radians(0.35), np.array([0.3, -0.7, 0.6])),
        (0.12, np.array([-0.2, -0.8, 0.4]), math.radians(0.55), np.array([0.7, 0.5, 0.2])),
        (0.30, np.array([0.4, 0.1, 0.8]), math.radians(1.5), np.array([-0.4, -0.6, 0.7])),
    ]
    return {
        name: apply_decoupled_perturbation(x_gt, a_m, u_t, b_rad, u_r)
        for name, (a_m, u_t, b_rad, u_r) in zip(DEFAULT_RAY_SOURCES, specs)
    }


def test_identity_perturbation_equals_gt(x_gt: np.ndarray) -> None:
    X_id = apply_decoupled_perturbation(x_gt, 0.0, np.zeros(3), 0.0, np.zeros(3))
    assert np.array_equal(X_id, x_gt)
    d = pose_distance_se3(X_id, x_gt)
    assert d["dT_m"] == 0.0
    assert d["dR_rad"] == 0.0
    assert d["max_abs_diff"] == 0.0
    assert pose_fingerprint(X_id) == pose_fingerprint(x_gt)


@pytest.mark.parametrize("a_m", [0.0, 1e-6, 0.05, 0.3, 1.0])
@pytest.mark.parametrize("b_deg", [0.0, 1e-5, 0.1, 0.5, 2.0, 5.0])
def test_exact_magnitudes_and_so3_invariants(x_gt: np.ndarray, a_m: float, b_deg: float) -> None:
    u_t = np.array([0.3, -0.7, 0.5], dtype=np.float64)
    u_r = np.array([-0.4, 0.2, 0.9], dtype=np.float64)
    b_rad = math.radians(b_deg)

    X_p = apply_decoupled_perturbation(x_gt, a_m, u_t, b_rad, u_r)
    R_p = X_p[:3, :3]

    assert abs(float(np.linalg.det(R_p)) - 1.0) < 1e-12
    assert float(np.max(np.abs(R_p.T @ R_p - np.eye(3)))) < 1e-12

    d = pose_distance_se3(X_p, x_gt)
    assert abs(d["dT_m"] - a_m) < 1e-12
    assert abs(d["dR_rad"] - b_rad) < 1e-12
    assert abs(so3_geodesic_rad(R_p, x_gt[:3, :3]) - b_rad) < 1e-12

    if a_m == 0.0:
        # Rotation must NEVER perturb translation.
        assert np.array_equal(X_p[:3, 3], x_gt[:3, 3])
    if b_rad == 0.0:
        # Translation must NEVER perturb rotation.
        assert np.array_equal(R_p, x_gt[:3, :3])


def test_so3_exp_log_roundtrip() -> None:
    rng = np.random.default_rng(7)
    for mag in (0.0, 1e-10, 1e-7, 1e-4, 0.05, 0.5, 2.5):
        v = rng.standard_normal(3)
        v = v / np.linalg.norm(v) * mag
        R = so3_exp(v)
        v_rec = so3_log(R)
        assert float(np.linalg.norm(v_rec - v)) < 1e-12


def test_joint_directions_antipodal_and_deterministic() -> None:
    d1 = generate_joint_directions(seed=JOINT_SEED, n_dirs=JOINT_N_DIRECTIONS)
    d2 = generate_joint_directions(seed=JOINT_SEED, n_dirs=JOINT_N_DIRECTIONS)
    assert len(d1) == 8
    assert len(d2) == 8

    for a, b in zip(d1, d2):
        assert a["dir_id"] == b["dir_id"]
        assert a["antipodal_pair_id"] == b["antipodal_pair_id"]
        assert np.array_equal(a["u_t"], b["u_t"])
        assert np.array_equal(a["u_r"], b["u_r"])
        assert abs(float(np.linalg.norm(a["u_t"])) - 1.0) < 1e-14
        assert abs(float(np.linalg.norm(a["u_r"])) - 1.0) < 1e-14

    # Check exact antipodal pairing (4 pairs) and zero mean.
    for p in range(JOINT_N_DIRECTIONS // 2):
        pos = d1[2 * p]
        neg = d1[2 * p + 1]
        assert pos["antipodal_pair_id"] == p
        assert neg["antipodal_pair_id"] == p
        assert pos["sign"] == 1 and neg["sign"] == -1
        assert float(np.linalg.norm(pos["u_t"] + neg["u_t"])) < 1e-14
        assert float(np.linalg.norm(pos["u_r"] + neg["u_r"])) < 1e-14

    mean_ut = np.mean([d["u_t"] for d in d1], axis=0)
    mean_ur = np.mean([d["u_r"] for d in d1], axis=0)
    assert float(np.linalg.norm(mean_ut)) < 1e-14
    assert float(np.linalg.norm(mean_ur)) < 1e-14


def test_exact_task_counts_and_metadata(x_gt: np.ndarray, named_inits: dict[str, np.ndarray]) -> None:
    axis_tasks = build_axis_perturbations("00", x_gt)
    trans_tasks = [t for t in axis_tasks if t["category"] == "B_TRANS_AXIS"]
    rot_tasks = [t for t in axis_tasks if t["category"] == "B_ROT_AXIS"]
    joint_tasks = build_joint_perturbations("00", x_gt)
    ray_tasks = build_ray_interpolations("00", x_gt, named_inits)
    all_tasks = build_all_oracle_tasks("00", x_gt, named_inits)

    assert len(trans_tasks) == 36
    assert len(rot_tasks) == 36
    assert len(axis_tasks) == 72
    assert len(joint_tasks) == 200
    assert len(ray_tasks) == 15
    assert len(all_tasks) == 287

    # All fingerprints unique and none equal to X_gt.
    fps = {t["fp"] for t in all_tasks}
    assert len(fps) == 287
    assert pose_fingerprint(x_gt) not in fps

    for t in all_tasks:
        assert t["meta"]["is_oracle"] is True
        assert t["meta"]["oracle_diagnostic"] is True
        assert t["meta"]["zero_mag_alias"] == ZERO_MAG_ALIAS
        assert t["meta"]["t_err_cm"] < 1e-10
        assert t["meta"]["r_err_deg"] < 1e-10

    # Joint directions are identical across sequences (independent of X_gt).
    x_gt_other = _make_pose((-3.1, 2.4, -0.8), (-0.12, 0.05, 0.41))
    joint_other = build_joint_perturbations("07", x_gt_other)
    for t0, t7 in zip(joint_tasks, joint_other):
        assert t0["cond_id"] == t7["cond_id"]
        assert t0["meta"]["ut"] == t7["meta"]["ut"]
        assert t0["meta"]["ur"] == t7["meta"]["ur"]


def test_ray_interpolation_endpoints_and_geodesic_linearity(
    x_gt: np.ndarray, named_inits: dict[str, np.ndarray]
) -> None:
    for name, X_init in named_inits.items():
        X_0 = interpolate_se3_ray(x_gt, X_init, 0.0)
        X_1 = interpolate_se3_ray(x_gt, X_init, 1.0)
        assert np.array_equal(X_0, x_gt)
        assert np.array_equal(X_1, X_init)

        d_full = pose_distance_se3(X_init, x_gt)
        dt_full = np.asarray(d_full["dt_m"], dtype=np.float64)
        rotvec_full = so3_log(X_init[:3, :3] @ x_gt[:3, :3].T)

        for alpha in RAY_ALPHAS:
            X_a = interpolate_se3_ray(x_gt, X_init, alpha)
            d_a = pose_distance_se3(X_a, x_gt)
            d_rem = pose_distance_se3(X_init, X_a)

            assert abs(d_a["dT_m"] - alpha * d_full["dT_m"]) < 1e-12
            assert abs(d_rem["dT_m"] - (1.0 - alpha) * d_full["dT_m"]) < 1e-12
            assert abs(d_a["dR_rad"] - alpha * d_full["dR_rad"]) < 1e-12
            assert abs(d_rem["dR_rad"] - (1.0 - alpha) * d_full["dR_rad"]) < 1e-12
            assert float(np.max(np.abs(np.asarray(d_a["dt_m"]) - alpha * dt_full))) < 1e-12
            rotvec_a = so3_log(X_a[:3, :3] @ x_gt[:3, :3].T)
            assert float(np.max(np.abs(rotvec_a - alpha * rotvec_full))) < 1e-12


def test_ray_skips_missing_or_none_and_deduplicates_gt_alias(
    x_gt: np.ndarray, named_inits: dict[str, np.ndarray]
) -> None:
    partial = {
        "A2_GLOBAL_HE_DT": named_inits["A2_GLOBAL_HE_DT"],
        "A3_MULTI_HE_DT": None,
        "A1_NOMINAL_N0_DT": x_gt.copy(),  # exact alias of GT -> deduped in build_all_oracle_tasks
    }
    ray_tasks = build_ray_interpolations("00", x_gt, partial)
    assert len(ray_tasks) == 6  # A2 (3) + A1 (3)
    all_tasks = build_all_oracle_tasks("00", x_gt, partial)
    assert len(all_tasks) == 272 + 3  # A1 ray poses equal GT and are deduplicated


def test_manifest_write_and_verify(tmp_path: Path, x_gt: np.ndarray) -> None:
    out_csv = tmp_path / "perturbation_manifest.csv"
    summary = write_perturbation_manifest(out_csv, verify_X_gt=x_gt)
    assert out_csv.is_file()
    assert summary["n_rows"] == 272
    ver = summary["verification"]
    assert ver["counts"] == {"B_TRANS_AXIS": 36, "B_ROT_AXIS": 36, "B_JOINT": 200}
    assert ver["max_t_err_m"] < 1e-12
    assert ver["max_r_err_rad"] < 1e-12
    assert ver["max_orth_err"] < 1e-12
    assert ver["max_det_err"] < 1e-12

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == MANIFEST_FIELDNAMES
        disk_rows = list(reader)
    assert len(disk_rows) == 272

    rows_mem = build_perturbation_manifest_rows()
    ver_mem = verify_manifest_against_pose(rows_mem, x_gt)
    assert ver_mem["n_rows"] == 272


def test_kitti_text_rounded_x_gt_is_cleanly_projected(x_gt: np.ndarray) -> None:
    X_rounded = x_gt.copy()
    # Mimic KITTI calib.txt ~7-digit rounding (~1e-7 non-orthogonality)
    X_rounded[:3, :3] = np.round(X_rounded[:3, :3], 7)
    raw_orth = float(np.max(np.abs(X_rounded[:3, :3].T @ X_rounded[:3, :3] - np.eye(3))))
    assert 1e-8 < raw_orth < 1e-5

    X_base = project_se3_so3(X_rounded)
    assert np.array_equal(X_base[:3, 3], X_rounded[:3, 3])
    assert float(np.max(np.abs(X_base[:3, :3].T @ X_base[:3, :3] - np.eye(3)))) < 1e-12
    assert abs(float(np.linalg.det(X_base[:3, :3])) - 1.0) < 1e-12

    X_p = apply_decoupled_perturbation(
        X_rounded, 0.2, np.array([1.0, 0.0, 0.0]), math.radians(0.5), np.array([0.0, 1.0, 0.0])
    )
    assert float(np.max(np.abs(X_p[:3, :3].T @ X_p[:3, :3] - np.eye(3)))) < 1e-12
    assert abs(float(np.linalg.det(X_p[:3, :3])) - 1.0) < 1e-12
    d = pose_distance_se3(X_p, X_base)
    assert abs(d["dT_m"] - 0.2) < 1e-12
    assert abs(d["dR_rad"] - math.radians(0.5)) < 1e-12

    # Clearly corrupt matrix must still raise ValueError.
    X_bad = x_gt.copy()
    X_bad[0, 0] += 0.05
    with pytest.raises(ValueError, match="rotation invalid"):
        project_se3_so3(X_bad)
