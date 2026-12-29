#!/usr/bin/env python3
"""SPADE-EXP-114B: Deterministic Oracle Initialization Perturbation Generator.

STRICTLY ORACLE DIAGNOSTIC — separated from GT-free calibration conditions.
Constructs reproducible SE(3) perturbations around a reference pose X_gt:
  - Decoupled axis perturbations (36 translation-only + 36 rotation-only = 72/seq)
  - Pre-fixed antipodal joint perturbations (5 x 5 x 8 = 200/seq, 2,200 across All-11)
  - Geodesic ray interpolations between X_gt and named GT-free inits (15/seq, 165 total)

Zero-magnitude perturbations (a=0, b=0, alpha=0) are explicitly deduplicated aliases
of ``A0_GT_DT``. ``alpha=1`` ray endpoints are deduplicated aliases of their source
GT-free init condition.

Sets single-thread BLAS/OMP env vars prior to NumPy/SciPy imports.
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
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import (
    ALL_SEQS,
    CACHE_DIR,
    JOINT_N_DIRECTIONS,
    JOINT_ROT_MAGS_DEG,
    JOINT_SEED,
    JOINT_TRANS_MAGS_CM,
    OUT_DIR,
    RAY_ALPHAS,
    ROT_MAGS_DEG,
    TRANS_MAGS_CM,
    pose_distance_se3,
    pose_fingerprint,
    so3_geodesic_rad,
    write_csv_rows,
    write_json_atomic,
)

# ---------------------------------------------------------------------------
# Frozen Constants & Canonical Specs
# ---------------------------------------------------------------------------
ZERO_MAG_ALIAS: str = "A0_GT_DT"

DEFAULT_RAY_SOURCES: tuple[str, ...] = (
    "A2_GLOBAL_HE_DT",
    "A3_MULTI_HE_DT",
    "A6_MULTI_HE_GROUND_DT",
    "A5_MULTI_HE_SURFACE_DT",
    "A1_NOMINAL_N0_DT",
)

TRANS_AXIS_SPECS: tuple[tuple[str, str, int, tuple[float, float, float]], ...] = (
    ("+X", "pX", 0, (1.0, 0.0, 0.0)),
    ("-X", "nX", 0, (-1.0, 0.0, 0.0)),
    ("+Y", "pY", 1, (0.0, 1.0, 0.0)),
    ("-Y", "nY", 1, (0.0, -1.0, 0.0)),
    ("+Z", "pZ", 2, (0.0, 0.0, 1.0)),
    ("-Z", "nZ", 2, (0.0, 0.0, -1.0)),
)

ROT_AXIS_SPECS: tuple[tuple[str, str, int, tuple[float, float, float]], ...] = (
    ("+Rx", "pRx", 0, (1.0, 0.0, 0.0)),
    ("-Rx", "nRx", 0, (-1.0, 0.0, 0.0)),
    ("+Ry", "pRy", 1, (0.0, 1.0, 0.0)),
    ("-Ry", "nRy", 1, (0.0, -1.0, 0.0)),
    ("+Rz", "pRz", 2, (0.0, 0.0, 1.0)),
    ("-Rz", "nRz", 2, (0.0, 0.0, -1.0)),
)

MANIFEST_FIELDNAMES: list[str] = [
    "category",
    "cond_id",
    "req_t_cm",
    "req_r_deg",
    "dir_id",
    "axis_label",
    "ut_x",
    "ut_y",
    "ut_z",
    "ur_x",
    "ur_y",
    "ur_z",
    "antipodal_pair_id",
    "seed",
    "zero_mag_alias",
]

DEFAULT_TOL_ORTH: float = 1e-12
DEFAULT_TOL_DET: float = 1e-12
DEFAULT_TOL_MAG_M: float = 1e-12
DEFAULT_TOL_MAG_RAD: float = 1e-12


# ---------------------------------------------------------------------------
# SO(3) / SE(3) Lie Group Helpers (exact Rodrigues, small-angle safe)
# ---------------------------------------------------------------------------
def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map ``Exp([omega]_x)`` with small-angle Taylor guard."""
    w = np.asarray(omega, dtype=np.float64)
    if w.shape != (3,) or not np.all(np.isfinite(w)):
        raise ValueError(f"Expected finite 3-vector omega, got shape={w.shape}")
    theta = float(np.linalg.norm(w))
    if theta == 0.0:
        return np.eye(3, dtype=np.float64)
    K = _skew(w)
    if theta < 1e-8:
        th2 = theta * theta
        a = 1.0 - th2 / 6.0 + (th2 * th2) / 120.0
        b = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / (theta * theta)
    R = np.eye(3, dtype=np.float64) + a * K + b * (K @ K)
    return R


def so3_log(R: np.ndarray) -> np.ndarray:
    """Numerically stable SO(3) logarithm map returning axis-angle vector in rad."""
    M = np.asarray(R, dtype=np.float64)
    if M.shape != (3, 3) or not np.all(np.isfinite(M)):
        raise ValueError(f"Expected finite 3x3 rotation matrix, got shape={M.shape}")
    theta = so3_geodesic_rad(M, np.eye(3, dtype=np.float64))
    if theta == 0.0:
        return np.zeros(3, dtype=np.float64)
    if theta > math.pi - 1e-5:
        return np.asarray(Rotation.from_matrix(M).as_rotvec(), dtype=np.float64)
    vee = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]], dtype=np.float64)
    if theta < 1e-7:
        th2 = theta * theta
        scale = 0.5 * (1.0 + th2 / 6.0 + 7.0 * (th2 * th2) / 360.0)
    else:
        scale = theta / (2.0 * math.sin(theta))
    return scale * vee


def _validate_se3(X: np.ndarray, name: str = "X_gt", tol_orth: float = 1e-5) -> np.ndarray:
    M = np.asarray(X, dtype=np.float64)
    if M.shape != (4, 4) or not np.all(np.isfinite(M)):
        raise ValueError(f"{name} must be a finite 4x4 SE(3) matrix, got shape={M.shape}")
    if not np.allclose(M[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-10):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1], got {M[3, :]}")
    R = M[:3, :3]
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    if det_err > tol_orth or orth_err > tol_orth:
        raise ValueError(f"{name} rotation invalid: |det-1|={det_err:.3e}, orth_err={orth_err:.3e}")
    return M


def project_se3_so3(
    X: np.ndarray,
    *,
    name: str = "X_gt",
    tol_orth: float = 1e-5,
    tol_noop: float = 1e-13,
) -> np.ndarray:
    """Validate SE(3) and SVD-project rotation to exact SO(3) when needed.

    KITTI ``calib.txt`` stores rotation entries rounded to ~7 decimal digits
    (``|det-1| ~ 7e-8``, ``||R^T R - I|| ~ 9e-8``). When already orthogonal within
    ``tol_noop``, returns an exact copy without altering bits. Translation is never modified.
    """
    M = _validate_se3(X, name=name, tol_orth=tol_orth)
    R = M[:3, :3]
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    if det_err < tol_noop and orth_err < tol_noop:
        return M.copy()
    U, _, Vt = np.linalg.svd(R)
    R_so3 = U @ Vt
    if float(np.linalg.det(R_so3)) < 0.0:
        U[:, -1] *= -1.0
        R_so3 = U @ Vt
    out = M.copy()
    out[:3, :3] = R_so3
    return out


def _normalize_unit(v: np.ndarray, *, name: str, allow_zero: bool = False) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector, got shape={arr.shape}")
    n = float(np.linalg.norm(arr))
    if n == 0.0:
        if allow_zero:
            return np.zeros(3, dtype=np.float64)
        raise ValueError(f"{name} must be non-zero when magnitude > 0")
    return arr / n


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def _fmt_cm_tag(cm: float) -> str:
    if abs(cm - round(cm)) < 1e-12:
        return f"{int(round(cm)):03d}cm"
    return f"{cm:g}".replace(".", "p") + "cm"


def _fmt_deg_tag(deg: float) -> str:
    if abs(deg - round(deg)) < 1e-12:
        return f"{int(round(deg))}p0deg"
    return f"{deg:g}".replace(".", "p") + "deg"


# ---------------------------------------------------------------------------
# 1. Core Decoupled Perturbation Operator (Oracle Diagnostic Only)
# ---------------------------------------------------------------------------
def apply_decoupled_perturbation(
    X_gt: np.ndarray,
    a_m: float,
    u_t: np.ndarray,
    b_rad: float,
    u_r: np.ndarray,
) -> np.ndarray:
    """Apply strictly decoupled camera-frame translation and rotation perturbations.

    Formula (left-multiplicative SO(3), additive camera-frame translation):
        t_init = t_GT + a_m * u_t_hat
        R_init = Exp(b_rad * [u_r_hat]_x) @ R_GT

    Rotation perturbation NEVER modifies ``t_init``. Asserts SO(3) integrity and exact
    realized translation/geodesic magnitudes to < 1e-12.
    """
    base = project_se3_so3(X_gt, name="X_gt")
    a = float(a_m)
    b = float(b_rad)
    if not (math.isfinite(a) and a >= 0.0):
        raise ValueError(f"a_m must be finite and >= 0, got {a_m}")
    if not (math.isfinite(b) and b >= 0.0):
        raise ValueError(f"b_rad must be finite and >= 0, got {b_rad}")
    if b > math.pi:
        raise ValueError(f"b_rad must be <= pi for unique geodesic magnitude check, got {b_rad}")

    ut_hat = _normalize_unit(u_t, name="u_t", allow_zero=(a == 0.0))
    ur_hat = _normalize_unit(u_r, name="u_r", allow_zero=(b == 0.0))

    R_gt = base[:3, :3]
    t_gt = base[:3, 3]

    # Strictly decoupled: rotation never touches t_init; translation never touches R_init.
    t_init = t_gt.copy() if a == 0.0 else (t_gt + a * ut_hat)
    R_init = R_gt.copy() if b == 0.0 else (so3_exp(b * ur_hat) @ R_gt)

    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, :3] = R_init
    X_init[:3, 3] = t_init

    # Strict geometric invariants
    det_err = abs(float(np.linalg.det(R_init)) - 1.0)
    orth_err = float(np.max(np.abs(R_init.T @ R_init - np.eye(3))))
    actual_t_m = float(np.linalg.norm(t_init - t_gt))
    actual_r_rad = so3_geodesic_rad(R_init, R_gt)

    assert det_err < DEFAULT_TOL_DET, f"det(R_init) drift: {det_err:.3e}"
    assert orth_err < DEFAULT_TOL_ORTH, f"R_init orthogonality drift: {orth_err:.3e}"
    assert abs(actual_t_m - a) < DEFAULT_TOL_MAG_M, (
        f"Translation magnitude mismatch: actual={actual_t_m:.15e}, req={a:.15e}"
    )
    assert abs(actual_r_rad - b) < DEFAULT_TOL_MAG_RAD, (
        f"Rotation geodesic mismatch: actual={actual_r_rad:.15e}, req={b:.15e}"
    )
    if a == 0.0:
        assert np.array_equal(t_init, t_gt), "Rotation perturbation modified t_init!"

    return X_init


# ---------------------------------------------------------------------------
# 2. Pre-fixed Antipodal Joint Direction Manifest (identical across all seqs)
# ---------------------------------------------------------------------------
def _sample_unit_sphere(rng: np.random.Generator) -> np.ndarray:
    while True:
        v = rng.standard_normal(3)
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            return v / n


def generate_joint_directions(
    seed: int = JOINT_SEED,
    n_dirs: int = JOINT_N_DIRECTIONS,
) -> list[dict[str, Any]]:
    """Generate deterministic antipodal (u_t, u_r) unit-vector pairs uniformly on S^2.

    For ``n_dirs = 8``, produces 4 independent antipodal pairs:
      ``D00 = (+u_t_0, +u_r_0)``, ``D01 = (-u_t_0, -u_r_0)``, ...,
      ``D06 = (+u_t_3, +u_r_3)``, ``D07 = (-u_t_3, -u_r_3)``.
    Completely independent of sequence ID and X_gt.
    """
    if n_dirs <= 0 or n_dirs % 2 != 0:
        raise ValueError(f"n_dirs must be a positive even integer, got {n_dirs}")
    rng = np.random.default_rng(int(seed))
    n_pairs = n_dirs // 2
    dirs: list[dict[str, Any]] = []
    for pair_id in range(n_pairs):
        u_t = _sample_unit_sphere(rng)
        u_r = _sample_unit_sphere(rng)
        for sign_idx, sign in enumerate((1.0, -1.0)):
            dir_idx = 2 * pair_id + sign_idx
            ut_s = sign * u_t
            ur_s = sign * u_r
            assert abs(float(np.linalg.norm(ut_s)) - 1.0) < 1e-14
            assert abs(float(np.linalg.norm(ur_s)) - 1e-14)
            dirs.append(
                {
                    "dir_idx": dir_idx,
                    "dir_id": f"D{dir_idx:02d}",
                    "antipodal_pair_id": pair_id,
                    "sign": int(sign),
                    "u_t": ut_s.copy(),
                    "u_r": ur_s.copy(),
                    "seed": int(seed),
                }
            )
    return dirs


# ---------------------------------------------------------------------------
# 3. Task Builders (Axis, Joint, Ray Interpolation)
# ---------------------------------------------------------------------------
def _make_task(
    *,
    seq: str,
    cond_id: str,
    category: str,
    X_gt: np.ndarray,
    X_init: np.ndarray,
    req_t_cm: float,
    req_r_deg: float,
    dir_id: str,
    antipodal_pair_id: int | None,
    axis_label: str | None,
    u_t: np.ndarray,
    u_r: np.ndarray,
    alpha: float | None = None,
    source_init: str | None = None,
    seed: int | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dist = pose_distance_se3(X_init, X_gt)
    meta: dict[str, Any] = {
        "is_oracle": True,
        "oracle_diagnostic": True,
        "zero_mag_alias": ZERO_MAG_ALIAS,
        "req_t_cm": float(req_t_cm),
        "req_r_deg": float(req_r_deg),
        "act_t_cm": float(dist["dT_cm"]),
        "act_r_deg": float(dist["dR_deg"]),
        "t_err_cm": float(abs(dist["dT_cm"] - req_t_cm)),
        "r_err_deg": float(abs(dist["dR_deg"] - req_r_deg)),
        "dir_id": dir_id,
        "antipodal_pair_id": antipodal_pair_id,
        "axis_label": axis_label,
        "ut": [float(v) for v in u_t],
        "ur": [float(v) for v in u_r],
        "alpha": None if alpha is None else float(alpha),
        "source_init": source_init,
        "seed": None if seed is None else int(seed),
    }
    if extra_meta:
        meta.update(extra_meta)
    return {
        "seq": seq,
        "cond_id": cond_id,
        "category": category,
        "X_init": X_init,
        "fp": pose_fingerprint(X_init),
        "meta": meta,
    }


def build_axis_perturbations(seq: str, X_gt: np.ndarray) -> list[dict[str, Any]]:
    """Build 36 translation-only + 36 rotation-only axis perturbations (72/seq).

    Zero magnitude is omitted as a deduplicated alias of ``A0_GT_DT``.
    """
    base = project_se3_so3(X_gt, name="X_gt")
    zero_v = np.zeros(3, dtype=np.float64)
    tasks: list[dict[str, Any]] = []

    # Translation-only: 6 magnitudes x 6 signed axes = 36
    for cm in TRANS_MAGS_CM:
        a_m = float(cm) * 0.01
        cm_tag = _fmt_cm_tag(float(cm))
        for axis_label, tag, pair_id, vec in TRANS_AXIS_SPECS:
            u_t = np.asarray(vec, dtype=np.float64)
            X_init = apply_decoupled_perturbation(base, a_m, u_t, 0.0, zero_v)
            cond_id = f"B_TRANS_{cm_tag}_{tag}"
            tasks.append(
                _make_task(
                    seq=seq,
                    cond_id=cond_id,
                    category="B_TRANS_AXIS",
                    X_gt=base,
                    X_init=X_init,
                    req_t_cm=float(cm),
                    req_r_deg=0.0,
                    dir_id=tag,
                    antipodal_pair_id=pair_id,
                    axis_label=axis_label,
                    u_t=u_t,
                    u_r=zero_v,
                )
            )

    # Rotation-only: 6 magnitudes x 6 signed axes = 36
    for deg in ROT_MAGS_DEG:
        b_rad = math.radians(float(deg))
        deg_tag = _fmt_deg_tag(float(deg))
        for axis_label, tag, pair_id, vec in ROT_AXIS_SPECS:
            u_r = np.asarray(vec, dtype=np.float64)
            X_init = apply_decoupled_perturbation(base, 0.0, zero_v, b_rad, u_r)
            cond_id = f"B_ROT_{deg_tag}_{tag}"
            tasks.append(
                _make_task(
                    seq=seq,
                    cond_id=cond_id,
                    category="B_ROT_AXIS",
                    X_gt=base,
                    X_init=X_init,
                    req_t_cm=0.0,
                    req_r_deg=float(deg),
                    dir_id=tag,
                    antipodal_pair_id=pair_id,
                    axis_label=axis_label,
                    u_t=zero_v,
                    u_r=u_r,
                )
            )

    return tasks


def build_joint_perturbations(
    seq: str,
    X_gt: np.ndarray,
    *,
    seed: int = JOINT_SEED,
    n_dirs: int = JOINT_N_DIRECTIONS,
) -> list[dict[str, Any]]:
    """Build 5x5x8 = 200 joint decoupled perturbations per sequence (2,200 total)."""
    base = project_se3_so3(X_gt, name="X_gt")
    dirs = generate_joint_directions(seed=seed, n_dirs=n_dirs)
    tasks: list[dict[str, Any]] = []

    for cm in JOINT_TRANS_MAGS_CM:
        a_m = float(cm) * 0.01
        cm_tag = _fmt_cm_tag(float(cm))
        for deg in JOINT_ROT_MAGS_DEG:
            b_rad = math.radians(float(deg))
            deg_tag = _fmt_deg_tag(float(deg))
            for d in dirs:
                u_t = d["u_t"]
                u_r = d["u_r"]
                X_init = apply_decoupled_perturbation(base, a_m, u_t, b_rad, u_r)
                cond_id = f"B_JOINT_{cm_tag}_{deg_tag}_{d['dir_id']}"
                tasks.append(
                    _make_task(
                        seq=seq,
                        cond_id=cond_id,
                        category="B_JOINT",
                        X_gt=base,
                        X_init=X_init,
                        req_t_cm=float(cm),
                        req_r_deg=float(deg),
                        dir_id=d["dir_id"],
                        antipodal_pair_id=d["antipodal_pair_id"],
                        axis_label=None,
                        u_t=u_t,
                        u_r=u_r,
                        seed=seed,
                    )
                )

    return tasks


def interpolate_se3_ray(X_gt: np.ndarray, X_init: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SE(3) ray interpolation from ``X_gt`` (alpha=0) to ``X_init`` (alpha=1).

        t(alpha) = t_GT + alpha * (t_init - t_GT)
        R(alpha) = Exp(alpha * Log(R_init @ R_GT^T)) @ R_GT
    """
    A = _validate_se3(X_gt, name="X_gt")
    B = _validate_se3(X_init, name="X_init")
    a = float(alpha)
    if not math.isfinite(a):
        raise ValueError(f"alpha must be finite, got {alpha}")
    if a == 0.0:
        return A.copy()
    if a == 1.0:
        return B.copy()

    A_so3 = project_se3_so3(A, name="X_gt")
    B_so3 = project_se3_so3(B, name="X_init")
    R_gt, t_gt = A_so3[:3, :3], A_so3[:3, 3]
    R_in, t_in = B_so3[:3, :3], B_so3[:3, 3]

    t_ray = t_gt + a * (t_in - t_gt)
    omega_rel = so3_log(R_in @ R_gt.T)
    R_ray = so3_exp(a * omega_rel) @ R_gt

    X_ray = np.eye(4, dtype=np.float64)
    X_ray[:3, :3] = R_ray
    X_ray[:3, 3] = t_ray

    det_err = abs(float(np.linalg.det(R_ray)) - 1.0)
    orth_err = float(np.max(np.abs(R_ray.T @ R_ray - np.eye(3))))
    assert det_err < DEFAULT_TOL_DET, f"ray det(R) drift: {det_err:.3e}"
    assert orth_err < DEFAULT_TOL_ORTH, f"ray orthogonality drift: {orth_err:.3e}"
    return X_ray


def build_ray_interpolations(
    seq: str,
    X_gt: np.ndarray,
    named_inits: dict[str, np.ndarray | None],
    *,
    alphas: tuple[float, ...] = RAY_ALPHAS,
    source_names: tuple[str, ...] = DEFAULT_RAY_SOURCES,
) -> list[dict[str, Any]]:
    """Build geodesic ray interpolations toward named GT-free inits (default 15/seq).

    ``alpha=0`` is omitted as a deduplicated alias of ``A0_GT_DT``.
    ``alpha=1`` is omitted as a deduplicated alias of the source init condition.
    """
    base = project_se3_so3(X_gt, name="X_gt")
    tasks: list[dict[str, Any]] = []

    for name in source_names:
        X_src = named_inits.get(name)
        if X_src is None:
            continue
        src = project_se3_so3(X_src, name=f"named_inits[{name}]")
        full_dist = pose_distance_se3(src, base)
        dt_vec = np.asarray(full_dist["dt_m"], dtype=np.float64)
        full_t_m = float(full_dist["dT_m"])
        u_t = dt_vec / full_t_m if full_t_m > 0.0 else np.zeros(3, dtype=np.float64)

        omega_rel = so3_log(src[:3, :3] @ base[:3, :3].T)
        full_r_rad = float(np.linalg.norm(omega_rel))
        u_r = omega_rel / full_r_rad if full_r_rad > 0.0 else np.zeros(3, dtype=np.float64)

        for alpha in alphas:
            a = float(alpha)
            if a == 0.0 or a == 1.0:
                continue
            X_ray = interpolate_se3_ray(base, src, a)
            req_t_cm = a * full_dist["dT_cm"]
            req_r_deg = a * full_dist["dR_deg"]
            alpha_tag = f"a{int(round(a * 100)):03d}"
            cond_id = f"B_RAY_{name}_{alpha_tag}"
            tasks.append(
                _make_task(
                    seq=seq,
                    cond_id=cond_id,
                    category="B_RAY",
                    X_gt=base,
                    X_init=X_ray,
                    req_t_cm=req_t_cm,
                    req_r_deg=req_r_deg,
                    dir_id=f"RAY_{name}",
                    antipodal_pair_id=None,
                    axis_label=None,
                    u_t=u_t,
                    u_r=u_r,
                    alpha=a,
                    source_init=name,
                    extra_meta={
                        "alpha_0_alias": ZERO_MAG_ALIAS,
                        "alpha_1_alias": name,
                        "full_dT_cm": float(full_dist["dT_cm"]),
                        "full_dR_deg": float(full_dist["dR_deg"]),
                    },
                )
            )

    return tasks


# ---------------------------------------------------------------------------
# 4. GT-Independent Perturbation Manifest & Verification Helper
# ---------------------------------------------------------------------------
def build_perturbation_manifest_rows(
    *,
    seed: int = JOINT_SEED,
    n_dirs: int = JOINT_N_DIRECTIONS,
) -> list[dict[str, Any]]:
    """Build canonical GT-independent rows for all axis (72) + joint (200) specs."""
    rows: list[dict[str, Any]] = []

    for cm in TRANS_MAGS_CM:
        cm_tag = _fmt_cm_tag(float(cm))
        for axis_label, tag, pair_id, vec in TRANS_AXIS_SPECS:
            rows.append(
                {
                    "category": "B_TRANS_AXIS",
                    "cond_id": f"B_TRANS_{cm_tag}_{tag}",
                    "req_t_cm": float(cm),
                    "req_r_deg": 0.0,
                    "dir_id": tag,
                    "axis_label": axis_label,
                    "ut_x": float(vec[0]),
                    "ut_y": float(vec[1]),
                    "ut_z": float(vec[2]),
                    "ur_x": 0.0,
                    "ur_y": 0.0,
                    "ur_z": 0.0,
                    "antipodal_pair_id": pair_id,
                    "seed": "",
                    "zero_mag_alias": ZERO_MAG_ALIAS,
                }
            )

    for deg in ROT_MAGS_DEG:
        deg_tag = _fmt_deg_tag(float(deg))
        for axis_label, tag, pair_id, vec in ROT_AXIS_SPECS:
            rows.append(
                {
                    "category": "B_ROT_AXIS",
                    "cond_id": f"B_ROT_{deg_tag}_{tag}",
                    "req_t_cm": 0.0,
                    "req_r_deg": float(deg),
                    "dir_id": tag,
                    "axis_label": axis_label,
                    "ut_x": 0.0,
                    "ut_y": 0.0,
                    "ut_z": 0.0,
                    "ur_x": float(vec[0]),
                    "ur_y": float(vec[1]),
                    "ur_z": float(vec[2]),
                    "antipodal_pair_id": pair_id,
                    "seed": "",
                    "zero_mag_alias": ZERO_MAG_ALIAS,
                }
            )

    dirs = generate_joint_directions(seed=seed, n_dirs=n_dirs)
    for cm in JOINT_TRANS_MAGS_CM:
        cm_tag = _fmt_cm_tag(float(cm))
        for deg in JOINT_ROT_MAGS_DEG:
            deg_tag = _fmt_deg_tag(float(deg))
            for d in dirs:
                ut = d["u_t"]
                ur = d["u_r"]
                rows.append(
                    {
                        "category": "B_JOINT",
                        "cond_id": f"B_JOINT_{cm_tag}_{deg_tag}_{d['dir_id']}",
                        "req_t_cm": float(cm),
                        "req_r_deg": float(deg),
                        "dir_id": d["dir_id"],
                        "axis_label": "",
                        "ut_x": float(ut[0]),
                        "ut_y": float(ut[1]),
                        "ut_z": float(ut[2]),
                        "ur_x": float(ur[0]),
                        "ur_y": float(ur[1]),
                        "ur_z": float(ur[2]),
                        "antipodal_pair_id": d["antipodal_pair_id"],
                        "seed": int(seed),
                        "zero_mag_alias": ZERO_MAG_ALIAS,
                    }
                )

    return rows


def verify_manifest_against_pose(
    rows: list[dict[str, Any]],
    X_gt: np.ndarray,
) -> dict[str, Any]:
    """Verify every manifest row reproduces exact SE(3) perturbation magnitudes on ``X_gt``."""
    raw_gt = _validate_se3(X_gt, name="X_gt")
    raw_orth_err = float(np.max(np.abs(raw_gt[:3, :3].T @ raw_gt[:3, :3] - np.eye(3))))
    base = project_se3_so3(raw_gt, name="X_gt")
    max_t_err_m = 0.0
    max_r_err_rad = 0.0
    max_orth_err = 0.0
    max_det_err = 0.0
    counts: dict[str, int] = {}

    for r in rows:
        a_m = float(r["req_t_cm"]) * 0.01
        b_rad = math.radians(float(r["req_r_deg"]))
        u_t = np.array([float(r["ut_x"]), float(r["ut_y"]), float(r["ut_z"])], dtype=np.float64)
        u_r = np.array([float(r["ur_x"]), float(r["ur_y"]), float(r["ur_z"])], dtype=np.float64)
        X_init = apply_decoupled_perturbation(base, a_m, u_t, b_rad, u_r)

        dist = pose_distance_se3(X_init, base)
        max_t_err_m = max(max_t_err_m, abs(dist["dT_m"] - a_m))
        max_r_err_rad = max(max_r_err_rad, abs(dist["dR_rad"] - b_rad))
        R = X_init[:3, :3]
        max_orth_err = max(max_orth_err, float(np.max(np.abs(R.T @ R - np.eye(3)))))
        max_det_err = max(max_det_err, abs(float(np.linalg.det(R)) - 1.0))
        cat = str(r["category"])
        counts[cat] = counts.get(cat, 0) + 1

    return {
        "n_rows": len(rows),
        "counts": counts,
        "raw_gt_orth_err": raw_orth_err,
        "max_t_err_m": max_t_err_m,
        "max_r_err_rad": max_r_err_rad,
        "max_orth_err": max_orth_err,
        "max_det_err": max_det_err,
    }


def write_perturbation_manifest(
    out_path: Path = OUT_DIR / "perturbation_manifest.csv",
    *,
    seed: int = JOINT_SEED,
    n_dirs: int = JOINT_N_DIRECTIONS,
    verify_X_gt: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write canonical GT-independent axis + joint perturbation manifest CSV."""
    rows = build_perturbation_manifest_rows(seed=seed, n_dirs=n_dirs)
    write_csv_rows(Path(out_path), MANIFEST_FIELDNAMES, rows)
    result: dict[str, Any] = {
        "path": str(out_path),
        "n_rows": len(rows),
        "seed": int(seed),
        "n_dirs": int(n_dirs),
        "zero_mag_alias": ZERO_MAG_ALIAS,
        "sequences_identical": list(ALL_SEQS),
    }
    if verify_X_gt is not None:
        result["verification"] = verify_manifest_against_pose(rows, verify_X_gt)
    return result


# ---------------------------------------------------------------------------
# 5. Combined Deduplicated Oracle Task Builder
# ---------------------------------------------------------------------------
def build_all_oracle_tasks(
    seq: str,
    X_gt: np.ndarray,
    named_inits: dict[str, np.ndarray | None] | None = None,
    *,
    seed: int = JOINT_SEED,
    n_dirs: int = JOINT_N_DIRECTIONS,
    alphas: tuple[float, ...] = RAY_ALPHAS,
    source_names: tuple[str, ...] = DEFAULT_RAY_SOURCES,
) -> list[dict[str, Any]]:
    """Build all deduplicated Oracle diagnostic tasks for a single sequence.

    Combines axis (36+36=72) + joint (200) + ray (up to 15) = up to 287 tasks/seq.
    Deduplicates exact pose fingerprints (``pose_fingerprint(X_init)``), recording any
    colliding condition IDs in ``meta['aliases']``. Collisions with ``X_gt`` are also
    flagged and deduplicated against ``A0_GT_DT``.
    """
    base = project_se3_so3(X_gt, name="X_gt")
    gt_fp = pose_fingerprint(base)

    raw_tasks = build_axis_perturbations(seq, base)
    raw_tasks.extend(build_joint_perturbations(seq, base, seed=seed, n_dirs=n_dirs))
    if named_inits is not None:
        raw_tasks.extend(
            build_ray_interpolations(
                seq,
                base,
                named_inits,
                alphas=alphas,
                source_names=source_names,
            )
        )

    deduped: list[dict[str, Any]] = []
    by_fp: dict[str, dict[str, Any]] = {}
    for task in raw_tasks:
        fp = task["fp"]
        if fp == gt_fp:
            # Exact alias of A0_GT_DT; skip duplicate evaluation
            continue
        if fp in by_fp:
            existing = by_fp[fp]
            aliases = existing["meta"].setdefault("aliases", [])
            aliases.append(task["cond_id"])
            continue
        task["meta"].setdefault("aliases", [])
        by_fp[fp] = task
        deduped.append(task)

    return deduped


def _main() -> None:
    parser = argparse.ArgumentParser(description="Write SPADE-EXP-114B perturbation manifest.")
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR / "perturbation_manifest.csv",
        help="Output CSV path for the GT-independent perturbation manifest.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=CACHE_DIR / "perturbation_manifest_summary.json",
        help="Optional summary JSON output path.",
    )
    parser.add_argument("--seed", type=int, default=JOINT_SEED)
    parser.add_argument("--n-dirs", type=int, default=JOINT_N_DIRECTIONS)
    args = parser.parse_args()

    summary = write_perturbation_manifest(args.out, seed=args.seed, n_dirs=args.n_dirs)
    write_json_atomic(args.summary_json, summary)
    print(
        f"EXP-114B manifest written: {summary['path']} "
        f"(rows={summary['n_rows']}, seed={summary['seed']}, n_dirs={summary['n_dirs']})"
    )


if __name__ == "__main__":
    _main()
