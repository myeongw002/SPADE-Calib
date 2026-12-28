#!/usr/bin/env python3
"""SPADE-EXP-111 shared constants, SciPy-parity robust loss primitives, and loader.

Strictly read-only on src/, prior results/*, and prior exp104..110 scripts.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into optimization or DegGuard).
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

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import (
    EIG_THRESH,
    EXP106_CACHE,
    EXP107_CACHE,
    EXP108_CACHE,
    F_SCALE,
    FINE_START_IT,
    K_CAND,
    LPT_SEQ_ORDER,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    MIN_CORRESPONDENCES,
    NORMAL_COS_THRESH,
    RADII,
    RAY_COS_THRESH,
    ROT_EIG_THRESH,
    SCRATCH,
    SUBSETS,
    TIE_R_DEG,
    TIE_T_CM,
    load_sequence_bundle,
)

# ---------------------------------------------------------------------------
# Frozen Experiment Parameters
# ---------------------------------------------------------------------------
ROBUST_METHODS: tuple[str, ...] = (
    "R0_BASELINE",
    "R1_CAUCHY_C2F",
    "R2_HUBER",
    "R3_SOFT_L1",
    "R4_LINEAR",
)

LOSS_CONFIGS: dict[str, dict[str, Any]] = {
    "R0_BASELINE": {
        "coarse_loss": "cauchy",
        "coarse_scales": (0.10, 0.10, 0.10),
        "fine_loss": "cauchy",
        "fine_scale": 0.10,
    },
    "R1_CAUCHY_C2F": {
        "coarse_loss": "cauchy",
        "coarse_scales": (0.30, 0.20, 0.10),
        "fine_loss": "cauchy",
        "fine_scale": 0.10,
    },
    "R2_HUBER": {
        "coarse_loss": "huber",
        "coarse_scales": (0.10, 0.10, 0.10),
        "fine_loss": "cauchy",
        "fine_scale": 0.10,
    },
    "R3_SOFT_L1": {
        "coarse_loss": "soft_l1",
        "coarse_scales": (0.10, 0.10, 0.10),
        "fine_loss": "cauchy",
        "fine_scale": 0.10,
    },
    "R4_LINEAR": {
        "coarse_loss": "linear",
        "coarse_scales": (1.0, 1.0, 1.0),  # scale is N/A for linear loss
        "fine_loss": "cauchy",
        "fine_scale": 0.10,
    },
}

# Verified EXP-110 baseline reference targets for pilot regression
EXP110_RESULTS = ROOT / "results/exp110_plane_correspondence_20261228"
EXP109_RESULTS = ROOT / "results/exp109_confidence_weighting_20261228"
EXP107_RESULTS = ROOT / "results/exp107_overlap_redundancy_20261228"
EXP110_CACHE = SCRATCH / "exp110_cache"
CACHE_DIR = SCRATCH / "exp111_cache"
OUT_DIR = ROOT / "results/exp111_surface_robust_optimization_20261228"

CONFIG_VERSION: str = "exp111_v1"

REGRESSION_TARGETS: dict[tuple[str, str, str], dict[str, Any]] = {
    ("01", "E2_PGO_WIN", "M0_LEGACY"): {"c3_t_cm": 20.05, "dt_t_cm": 7.11, "c3_n_final": 513, "c3_deg": 0},
    ("02", "E2_PGO_WIN", "M0_LEGACY"): {"c3_t_cm": 8.21, "dt_t_cm": 6.06, "c3_n_final": 86898, "c3_deg": 0},
    ("04", "E2_PGO_WIN", "M0_LEGACY"): {"c3_t_cm": 15.68, "dt_t_cm": 1.52, "c3_n_final": 2087, "c3_deg": 0},
    ("06", "E2_PGO_WIN", "M0_LEGACY"): {"c3_t_cm": 5.65, "dt_t_cm": 1.75, "c3_n_final": 8154, "c3_deg": 0},
    ("07", "E2_PGO_WIN", "M0_LEGACY"): {"c3_t_cm": 7.23, "dt_t_cm": 3.02, "c3_n_final": 21551, "c3_deg": 0},
    ("04", "E2_PGO_WIN", "M3_FINITE_PATCH"): {"c3_t_cm": 46.43, "dt_t_cm": 43.04, "c3_n_final": 2065, "c3_deg": 0},
    ("04", "E3_PGO_SEG", "M0_LEGACY"): {"c3_t_cm": 48.05, "dt_t_cm": 33.91, "c3_n_final": 1923, "c3_deg": 0},
}


def get_config_dict() -> dict[str, Any]:
    return {
        "config_version": CONFIG_VERSION,
        "robust_methods": list(ROBUST_METHODS),
        "loss_configs": {
            k: {
                "coarse_loss": v["coarse_loss"],
                "coarse_scales": list(v["coarse_scales"]),
                "fine_loss": v["fine_loss"],
                "fine_scale": v["fine_scale"],
            }
            for k, v in LOSS_CONFIGS.items()
        },
        "radii": list(RADII),
        "max_perp_gnd": list(MAX_PERP_GND),
        "max_perp_wall": list(MAX_PERP_WALL),
        "fine_start_it": FINE_START_IT,
        "normal_cos_thresh": NORMAL_COS_THRESH,
        "ray_cos_thresh": RAY_COS_THRESH,
        "k_cand": K_CAND,
        "eig_thresh": EIG_THRESH,
        "rot_eig_thresh": ROT_EIG_THRESH,
        "min_correspondences": MIN_CORRESPONDENCES,
    }


def get_config_hash() -> str:
    payload = json.dumps(get_config_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def get_iter_loss_and_scale(robust_method: str, it: int) -> tuple[str, float]:
    """Return (loss_name, f_scale) for a given robust method and outer iteration (0..5)."""
    cfg = LOSS_CONFIGS[robust_method]
    if it < FINE_START_IT:
        return str(cfg["coarse_loss"]), float(cfg["coarse_scales"][it])
    return str(cfg["fine_loss"]), float(cfg["fine_scale"])


def _scipy_rho(z: np.ndarray, loss_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of SciPy 1.11.4 IMPLEMENTED_LOSSES (rho, rho', rho'')."""
    z = np.asarray(z, dtype=np.float64)
    if loss_name == "linear":
        return z.copy(), np.ones_like(z), np.zeros_like(z)
    if loss_name == "cauchy":
        t = 1.0 + z
        return np.log1p(z), 1.0 / t, -1.0 / (t * t)
    if loss_name == "soft_l1":
        t = 1.0 + z
        s = np.sqrt(t)
        return 2.0 * (s - 1.0), 1.0 / s, -0.5 / (t * s)
    if loss_name == "huber":
        rho0 = np.empty_like(z)
        rho1 = np.empty_like(z)
        rho2 = np.empty_like(z)
        mask = z <= 1.0
        rho0[mask] = z[mask]
        rho1[mask] = 1.0
        rho2[mask] = 0.0
        if np.any(~mask):
            zm = z[~mask]
            sm = np.sqrt(zm)
            rho0[~mask] = 2.0 * sm - 1.0
            rho1[~mask] = 1.0 / sm
            rho2[~mask] = -0.5 / (zm * sm)
        return rho0, rho1, rho2
    raise ValueError(f"Unsupported loss_name={loss_name!r}")


def eval_loss_terms(
    r: np.ndarray,
    loss_name: str,
    f_scale: float = 0.10,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate exact SciPy-parity objective cost, gradient, IRLS weight, curvature, and Triggs scale.

    For residual r_i, z_i = (r_i / c)^2:
        L_i(r_i) = 0.5 * w_i * c^2 * rho(z_i)      (with c=1 for linear -> 0.5 * w_i * r_i^2)
        L'_i(r_i) = w_i * r_i * rho'(z_i)
        w_irls_i  = w_i * rho'(z_i)                (continuous: 1.0 * w_i at r_i = 0)
        L''_i(r_i)= w_i * (rho'(z_i) + 2 z_i rho''(z_i))

    Note on Huber boundary |r_i| == c: rho'' jumps from 0 to -0.5 at z=1; L'' jumps from 1 to 0.
    Uses SciPy's z <= 1 convention (left derivative L'' = 1 at |r| == c).
    """
    r_arr = np.asarray(r, dtype=np.float64)
    if loss_name == "linear":
        c = 1.0
    else:
        c = float(f_scale)
        if not np.isfinite(c) or c <= 0.0:
            raise ValueError(f"Invalid f_scale={f_scale} for loss={loss_name}")
    c2 = c * c
    z = (r_arr * r_arr) / c2
    rho0, rho1, rho2 = _scipy_rho(z, loss_name)

    if weights is None:
        ext_w = np.ones_like(r_arr)
    else:
        ext_w = np.asarray(weights, dtype=np.float64)

    per_res_cost = 0.5 * ext_w * c2 * rho0
    d1 = ext_w * r_arr * rho1
    w_irls = ext_w * rho1
    d2 = ext_w * (rho1 + 2.0 * z * rho2)

    # SciPy _lsq/common.py:scale_for_robust_loss_function (Triggs second-order modification):
    #   alpha_i = 1 - sqrt(max(0, 1 + 2 * z_i * rho''_i / rho'_i))
    #   G_mod   = J^T diag(rho'_i + 2 * z_i * rho''_i) J  when 1 + 2 z rho'' / rho' >= 0
    # More specifically, SciPy uses J_scale = sqrt(rho1), alpha_i = 1 - sqrt(max(eps, 1 + 2*z*rho2/rho1)),
    # and effective curvature factor clamped >= 0 inside the modified Jacobian (exact mirror).
    eps = np.finfo(np.float64).eps
    ratio = np.where(rho1 > eps, 1.0 + 2.0 * z * (rho2 / np.maximum(rho1, eps)), 0.0)
    ratio_pos = np.maximum(ratio, 0.0)
    # In SciPy least_squares, when ratio >= 0, effective diagonal matches L'' = rho1 + 2*z*rho2;
    # when ratio < 0 (Cauchy |r| > c), SciPy drops the negative rank-1 term by clamping alpha_sq >= 0.
    triggs_alpha = 1.0 - np.sqrt(ratio_pos)
    scipy_mod_weight = ext_w * rho1 * ratio_pos

    return {
        "cost": float(np.sum(per_res_cost)),
        "per_res_cost": per_res_cost,
        "z": z,
        "rho0": rho0,
        "rho1": rho1,
        "rho2": rho2,
        "d1": d1,
        "w_irls": w_irls,
        "d2": d2,
        "triggs_alpha": triggs_alpha,
        "scipy_mod_weight": scipy_mod_weight,
    }


def compute_coarse_linear_system(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    R0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (A, b) such that r(t) = A @ t + b for fixed rotation R0.

    Matches r_i = ((P_{c,i} - t)^T R0 - C_{p,i}^T) N_{p,i}:
      U_c = N_p @ R0.T
      A   = -U_c
      b   = einsum('ij,ij->i', P_c @ R0 - C_p, N_p)
    """
    P_c = np.asarray(P_c, dtype=np.float64)
    C_p = np.asarray(C_p, dtype=np.float64)
    N_p = np.asarray(N_p, dtype=np.float64)
    R0 = np.asarray(R0, dtype=np.float64)
    U_c = N_p @ R0.T
    A = -U_c
    b = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
    return A, b


def compute_coarse_matrices(
    A: np.ndarray,
    b: np.ndarray,
    t: np.ndarray,
    loss_name: str,
    f_scale: float = 0.10,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact cost, gradient, H_exact, H_irls, H_scipy_mod, and eigen-decompositions."""
    r = A @ np.asarray(t, dtype=np.float64) + b
    lt = eval_loss_terms(r, loss_name, f_scale=f_scale, weights=weights)
    grad = A.T @ lt["d1"]
    H_exact = (A * lt["d2"][:, None]).T @ A
    H_exact = 0.5 * (H_exact + H_exact.T)
    H_irls = (A * lt["w_irls"][:, None]).T @ A
    H_irls = 0.5 * (H_irls + H_irls.T)
    H_scipy_mod = (A * lt["scipy_mod_weight"][:, None]).T @ A
    H_scipy_mod = 0.5 * (H_scipy_mod + H_scipy_mod.T)

    eig_exact, vec_exact = np.linalg.eigh(H_exact)
    eig_irls, vec_irls = np.linalg.eigh(H_irls)
    eig_scipy_mod, vec_scipy_mod = np.linalg.eigh(H_scipy_mod)

    return {
        "r": r,
        "cost": lt["cost"],
        "per_res_cost": lt["per_res_cost"],
        "d1": lt["d1"],
        "w_irls": lt["w_irls"],
        "d2": lt["d2"],
        "grad": grad,
        "grad_norm": float(np.linalg.norm(grad)),
        "H_exact": H_exact,
        "H_irls": H_irls,
        "H_scipy_mod": H_scipy_mod,
        "eig_exact": eig_exact,
        "vec_exact": vec_exact,
        "eig_irls": eig_irls,
        "vec_irls": vec_irls,
        "eig_scipy_mod": eig_scipy_mod,
        "vec_scipy_mod": vec_scipy_mod,
        "n_pos_curv": int(np.sum(lt["d2"] > 0.0)),
        "n_neg_curv": int(np.sum(lt["d2"] < 0.0)),
        "n_zero_curv": int(np.sum(lt["d2"] == 0.0)),
    }


def load_exp111_bundle(
    seq: str,
    cond: str = "E2_PGO_WIN",
    matcher: str = "M0_LEGACY",
    *,
    attach_dt: bool = True,
) -> dict[str, Any]:
    """Load cached sequence bundle reusing EXP-110 caches (zero recomputation)."""
    return load_sequence_bundle(
        seq,
        cond,
        attach_patches=(matcher == "M3_FINITE_PATCH"),
        attach_obs_rays=(matcher == "M4_OBS_RAY"),
        attach_dt=attach_dt,
    )
