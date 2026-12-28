#!/usr/bin/env python3
"""Unit and smoke tests for SPADE-EXP-111 Agent A (exp111_landscape.py)."""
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
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp111_common import (
    EXP109_RESULTS,
    compute_coarse_linear_system,
    compute_coarse_matrices,
    eval_loss_terms,
)
from exp111_landscape import (
    COST_PARITY_TOL,
    find_and_classify_stationary_points,
    replay_case_states,
    run_landscape_audit,
    scan_1d_tz_landscape,
    scan_3d_profile_tz,
)


def _make_synthetic_system(seed: int = 42, n: int = 60):
    rng = np.random.default_rng(seed)
    P_c = rng.normal(0.0, 8.0, size=(n, 3))
    C_p = rng.normal(0.0, 8.0, size=(n, 3))
    N_p = rng.normal(0.0, 1.0, size=(n, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    # Random proper rotation
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    G_id = rng.integers(0, 3, size=n)
    weights = rng.uniform(0.3, 1.7, size=n)
    A, b = compute_coarse_linear_system(P_c, C_p, N_p, Q)
    return A, b, G_id, weights


def test_exact_cost_parity_vs_scipy_unweighted_and_weighted():
    """Verify eval_loss_terms & compute_coarse_matrices match SciPy least_squares cost < 1e-12."""
    from exp109_weighted_solver import make_weighted_cauchy_loss

    A, b, _, weights = _make_synthetic_system(seed=7, n=80)
    t_test = np.array([0.12, -0.07, 0.31], dtype=np.float64)
    f_scale = 0.10

    def fun(dt):
        return A @ (t_test + dt) + b

    # Unweighted Cauchy
    res_u = least_squares(fun, np.zeros(3), method="trf", loss="cauchy", f_scale=f_scale, max_nfev=1)
    m_u = compute_coarse_matrices(A, b, t_test, "cauchy", f_scale=f_scale, weights=None)
    assert abs(m_u["cost"] - float(res_u.cost)) < 1e-12

    # External-weighted Cauchy
    res_w = least_squares(
        fun,
        np.zeros(3),
        method="trf",
        loss=make_weighted_cauchy_loss(weights),
        f_scale=f_scale,
        max_nfev=1,
    )
    m_w = compute_coarse_matrices(A, b, t_test, "cauchy", f_scale=f_scale, weights=weights)
    assert abs(m_w["cost"] - float(res_w.cost)) < 1e-12

    # Also check optimized point parity
    res_opt = least_squares(
        fun, np.zeros(3), method="trf", loss="cauchy", f_scale=f_scale, ftol=1e-12, xtol=1e-12
    )
    m_opt = compute_coarse_matrices(A, b, t_test + res_opt.x, "cauchy", f_scale=f_scale)
    assert abs(m_opt["cost"] - float(res_opt.cost)) < 1e-12


def test_analytic_gradient_and_hessian_vs_finite_differences():
    """Verify analytic gradient and H_exact match central finite differences accurately."""
    A, b, _, weights = _make_synthetic_system(seed=13, n=100)
    t0 = np.array([-0.15, 0.22, -0.09], dtype=np.float64)
    f_scale = 0.10
    eps_g = 1e-6
    eps_h = 1e-4

    for w in (None, weights):
        m0 = compute_coarse_matrices(A, b, t0, "cauchy", f_scale=f_scale, weights=w)
        grad_fd = np.zeros(3, dtype=np.float64)
        H_fd_cost = np.zeros((3, 3), dtype=np.float64)
        H_fd_grad = np.zeros((3, 3), dtype=np.float64)

        def cost_fn(t):
            return eval_loss_terms(A @ t + b, "cauchy", f_scale=f_scale, weights=w)["cost"]

        def grad_fn(t):
            return compute_coarse_matrices(A, b, t, "cauchy", f_scale=f_scale, weights=w)["grad"]

        for i in range(3):
            ei = np.zeros(3, dtype=np.float64)
            ei[i] = eps_g
            grad_fd[i] = (cost_fn(t0 + ei) - cost_fn(t0 - ei)) / (2.0 * eps_g)
            H_fd_grad[:, i] = (grad_fn(t0 + ei) - grad_fn(t0 - ei)) / (2.0 * eps_g)

            eih = np.zeros(3, dtype=np.float64)
            eih[i] = eps_h
            H_fd_cost[i, i] = (cost_fn(t0 + eih) - 2.0 * m0["cost"] + cost_fn(t0 - eih)) / (eps_h * eps_h)

        for i in range(3):
            for j in range(i + 1, 3):
                ei = np.zeros(3, dtype=np.float64)
                ej = np.zeros(3, dtype=np.float64)
                ei[i] = eps_h
                ej[j] = eps_h
                hij = (
                    cost_fn(t0 + ei + ej)
                    - cost_fn(t0 + ei - ej)
                    - cost_fn(t0 - ei + ej)
                    + cost_fn(t0 - ei - ej)
                ) / (4.0 * eps_h * eps_h)
                H_fd_cost[i, j] = hij
                H_fd_cost[j, i] = hij

        np.testing.assert_allclose(m0["grad"], grad_fd, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(m0["H_exact"], H_fd_grad, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(m0["H_exact"], H_fd_cost, rtol=1e-4, atol=1e-5)


def test_synthetic_bimodal_cauchy_detects_two_local_minima_class_b():
    """Construct bimodal 2-plane Cauchy landscape with negative curvature between minima."""
    # Two strong opposing z-planes at z = -0.35 m and z = +0.35 m (f_scale = 0.10 m)
    # Weak x and y anchoring planes keep (tx, ty) strictly convex and well-conditioned.
    rows_A = []
    rows_b = []
    rows_g = []

    for _ in range(20):
        rows_A.append([0.0, 0.0, 1.0]); rows_b.append(0.35); rows_g.append(1)
        rows_A.append([0.0, 0.0, 1.0]); rows_b.append(-0.35); rows_g.append(1)
    for _ in range(10):
        rows_A.append([1.0, 0.0, 0.0]); rows_b.append(0.0); rows_g.append(2)
        rows_A.append([0.0, 1.0, 0.0]); rows_b.append(0.0); rows_g.append(0)

    A = np.asarray(rows_A, dtype=np.float64)
    b = np.asarray(rows_b, dtype=np.float64)
    G_id = np.asarray(rows_g, dtype=np.int64)
    t_zero = np.zeros(3, dtype=np.float64)

    # Confirm negative z-curvature at the barrier z = 0
    m_mid = compute_coarse_matrices(A, b, t_zero, "cauchy", f_scale=0.10)
    assert m_mid["H_exact"][2, 2] < 0.0
    assert m_mid["n_neg_curv"] >= 40

    scan_rows, tz_min_seeds = scan_1d_tz_landscape(
        A, b, G_id, t_zero, t_zero, np.array([0.0, 0.0, -0.35]),
        loss_name="cauchy", f_scale=0.10, coarse_step=0.005, refine_step=0.0005,
    )
    assert len(tz_min_seeds) == 2
    assert any(r["exact_curv_z"] < 0.0 for r in scan_rows)

    sp_rows, summary = find_and_classify_stationary_points(
        A, b, np.array([0.0, 0.0, -0.35]), [t_zero, *tz_min_seeds],
        V_obs=np.eye(3, dtype=np.float64), obs_dim=3,
        loss_name="cauchy", f_scale=0.10,
    )
    assert summary["taxonomy_class"] == "B"
    assert summary["n_local_mins"] == 2
    local_mins = sorted([r for r in sp_rows if r["is_local_min"] == 1], key=lambda r: r["tz_m"])
    assert len(local_mins) == 2
    assert local_mins[0]["tz_m"] < -0.25
    assert local_mins[1]["tz_m"] > 0.25
    assert all(r["delta_cost_1cm"] > 0.0 for r in local_mins)


def test_profile_objective_lower_equal_slice():
    """Verify E_profile(tz) <= E_slice(tz) at every sampled tz."""
    A, b, G_id, _ = _make_synthetic_system(seed=29, n=90)
    t_before = np.array([0.20, -0.15, 0.05], dtype=np.float64)
    t_after = np.array([-0.05, 0.12, -0.18], dtype=np.float64)
    t_gt = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    prof_rows, _ = scan_3d_profile_tz(
        A, b, t_before, t_after, t_gt,
        real_xy_starts=[t_before[:2], t_after[:2], np.array([0.0, 0.0])],
        loss_name="cauchy", f_scale=0.10,
        step=0.05, half_span=0.5, ext_margin=0.10,
    )
    assert len(prof_rows) > 0
    for r in prof_rows:
        assert r["best_cost"] <= r["slice_cost"] + 1e-10
        assert r["n_distinct_xy_optima"] >= 1


def test_smoke_seq04_e2_m0_it1(tmp_path: Path):
    """Quick smoke test: exp111_landscape runs cleanly on Seq 04 E2 M0 Coarse_it1."""
    meta = run_landscape_audit(
        [("04", "E2_PGO_WIN", "M0_LEGACY")],
        iters=(1,),
        out_dir=tmp_path,
        skip_profile=False,
        smoke=True,
    )
    assert meta["n_cases"] == 1
    assert meta["max_cost_parity_err"] < COST_PARITY_TOL

    case_key = "04_E2_PGO_WIN_M0_LEGACY"
    it_meta = meta["cases"][case_key]["iters"]["Coarse_it1"]
    assert it_meta["cost_parity_err_before"] < COST_PARITY_TOL
    assert it_meta["cost_parity_err_after"] < COST_PARITY_TOL
    assert it_meta["curv_before"]["degguard_vs_irls_max_abs"] < 1e-10
    assert it_meta["did_profile"] is True

    # Verify expected CSV artifacts exist and are non-empty
    for fname in ("objective_landscape.csv", "profile_objective.csv", "stationary_points.csv"):
        fpath = tmp_path / fname
        assert fpath.exists()
        with fpath.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0

    # Verify profile <= slice on real Seq 04 data
    with (tmp_path / "profile_objective.csv").open() as f:
        for r in csv.DictReader(f):
            assert float(r["best_cost"]) <= float(r["slice_cost"]) + 1e-10


def test_exp109_seq04_a1_a2_parity():
    """Verify A1_DISTANCE and A2_PCA full replay matches EXP-109 calibration_per_condition.csv."""
    ref_path = EXP109_RESULTS / "calibration_per_condition.csv"
    assert ref_path.exists()
    ref = {}
    with ref_path.open() as f:
        for r in csv.DictReader(f):
            ref[(r["seq"], r["cond"], r["mode"])] = float(r["c3_t_cm"])

    for var in ("A1_DISTANCE", "A2_PCA"):
        rep = replay_case_states("04", "E2_PGO_WIN", var, iters=(0, 1, 2), full_run=True)
        for it in (0, 1, 2):
            assert rep["states"][it]["cost_parity_err_before"] < COST_PARITY_TOL
            assert rep["states"][it]["cost_parity_err_after"] < COST_PARITY_TOL
        assert abs(rep["final_t_cm"] - ref[("04", "E2_PGO_WIN", var)]) < 0.02
