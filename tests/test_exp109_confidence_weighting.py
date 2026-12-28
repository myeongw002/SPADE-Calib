#!/usr/bin/env python3
"""Unit & regression tests for SPADE-EXP-109 (20 mandatory tests)."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp109_weighted_solver import (
    PCA_STATUS_L2_DEGEN,
    PCA_STATUS_LOW_NBRS,
    PCA_STATUS_MISSING,
    PCA_STATUS_VALID_HAS_N,
    PCA_STATUS_VALID_NO_N,
    combine_confidence,
    compute_distance_confidence,
    compute_pca_confidence,
    make_weighted_cauchy_loss,
    normalize_confidence,
    solve_p2plane_weighted_c3,
    weighted_6dof_info,
)

EXP108_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
EXP106_OUT = ROOT / "results/exp106_plane_extraction_scope_20261228"


# 1. Existing sfm_w formula exact match
def test_01_sfm_w_formula_match() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [12.0, 16.0, 0.0], [0.0, 0.0, 20.0]])
    w = compute_distance_confidence(pts)
    assert math.isclose(w[0], 1.0, rel_tol=1e-12)
    assert math.isclose(w[1], 1.0 / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(w[2], 1.0 / math.sqrt(2.0), rel_tol=1e-12)


# 2. Distance increase monotonically decreases confidence
def test_02_distance_monotonic_decrease() -> None:
    rs = np.linspace(2.0, 35.0, 20)
    pts = np.column_stack([rs, np.zeros_like(rs), np.zeros_like(rs)])
    w = compute_distance_confidence(pts)
    assert np.all(np.diff(w) < 0.0)


# 3. PCA eigenvalue ordering
def test_03_pca_eigval_ordering() -> None:
    z = np.load(EXP108_CACHE / "sfm_cache_seq_04.npz")
    ev = z["lm_pca_eig_asc"]
    assert np.all(ev[:, 0] <= ev[:, 1] + 1e-15)
    assert np.all(ev[:, 1] <= ev[:, 2] + 1e-15)


# 4. Planar cloud yields high PCA confidence
def test_04_planar_high_pca_conf() -> None:
    ev = np.array([[1e-4, 0.5, 1.0], [0.005, 0.4, 0.9]])
    wp, q, st = compute_pca_confidence(ev, np.array([True, True]))
    assert np.all(wp > 0.98)
    assert np.all(st == PCA_STATUS_VALID_HAS_N)


# 5. Isotropic cloud yields low PCA confidence
def test_05_isotropic_low_pca_conf() -> None:
    ev = np.array([[0.8, 0.9, 1.0], [0.95, 1.0, 1.05]])
    wp, q, st = compute_pca_confidence(ev, np.array([False, False]))
    assert np.all(wp < 0.25)
    assert np.all(st == PCA_STATUS_VALID_NO_N)


# 6. l2 near-zero & NaN handling
def test_06_l2_near_zero_and_nan() -> None:
    ev = np.array([[0.0, 1e-12, 0.5], [np.nan, 0.5, 1.0]])
    wp, q, st = compute_pca_confidence(ev, np.array([False, False]))
    assert wp[0] == 1.0 and st[0] == PCA_STATUS_L2_DEGEN
    assert wp[1] == 1.0 and st[1] == PCA_STATUS_MISSING


# 7. Missing PCA / insufficient neighbors fallback
def test_07_missing_pca_low_nbrs_fallback() -> None:
    ev = np.array([[0.2, 0.5, 1.0]])
    wp, _, st = compute_pca_confidence(ev, np.array([False]), nbr_counts=np.array([10]), min_nbrs=15)
    assert wp[0] == 1.0 and st[0] == PCA_STATUS_LOW_NBRS
    wp2, _, st2 = compute_pca_confidence(None, np.array([False, True]))
    assert np.all(wp2 == 1.0) and np.all(st2 == PCA_STATUS_MISSING)


# 8. Combined confidence exact product
def test_08_combined_confidence() -> None:
    wd = np.array([0.8, 0.5, 0.9])
    wp = np.array([0.9, 0.4, 0.7])
    assert np.allclose(combine_confidence("A0_BASELINE", wd, wp), 1.0)
    assert np.allclose(combine_confidence("A1_DISTANCE", wd, wp), wd)
    assert np.allclose(combine_confidence("A2_PCA", wd, wp), wp)
    assert np.allclose(combine_confidence("A3_DISTANCE_PCA", wd, wp), wd * wp)


# 9. Mean weight normalization preserves sum(a_i * c_tilde_i) == sum(a_i)
def test_09_mean_weight_normalization() -> None:
    rng = np.random.default_rng(1)
    c = rng.uniform(0.1, 1.0, size=100)
    a = rng.uniform(0.05, 1.0, size=100)
    ct, nf, fb = normalize_confidence(c, a)
    assert not fb and nf > 1.0
    assert math.isclose(float(np.sum(a * ct)), float(np.sum(a)), rel_tol=1e-12)


# 10. All confidence=1 matches baseline
def test_10_all_ones_matches_baseline() -> None:
    rng = np.random.default_rng(2)
    A = rng.normal(size=(60, 3))
    b = rng.normal(size=60) * 0.25
    r0 = least_squares(lambda x: A @ x - b, np.zeros(3), method="trf", loss="cauchy", f_scale=0.10, x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9)
    r1 = least_squares(lambda x: A @ x - b, np.zeros(3), method="trf", loss=make_weighted_cauchy_loss(np.ones(60)), f_scale=0.10, x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9)
    assert float(np.max(np.abs(r0.x - r1.x))) < 1e-9


# 11. Constant confidence after normalization matches baseline
def test_11_constant_conf_normalized_matches_baseline() -> None:
    rng = np.random.default_rng(3)
    c = np.full(40, 0.37)
    a = rng.uniform(0.1, 1.0, size=40)
    ct, _, fb = normalize_confidence(c, a)
    assert not fb
    assert np.allclose(ct, 1.0, atol=1e-12)


# 12. Weighted Cauchy objective formula exact match
def test_12_weighted_cauchy_objective_match() -> None:
    rng = np.random.default_rng(4)
    A = rng.normal(size=(40, 3))
    b = rng.normal(size=40) * 0.2
    c = rng.uniform(0.2, 2.0, size=40)
    f = 0.10
    res = least_squares(lambda x: A @ x - b, np.zeros(3), method="trf", loss=make_weighted_cauchy_loss(c), f_scale=f, x_scale="jac", max_nfev=60, ftol=1e-10, xtol=1e-10)
    r = A @ res.x - b
    obj = 0.5 * f * f * float(np.sum(c * np.log1p((r / f) ** 2)))
    assert abs(res.cost - obj) < 1e-13


# 13. Weighted robust gradient finite difference
def test_13_weighted_robust_gradient_fd() -> None:
    rng = np.random.default_rng(5)
    A = rng.normal(size=(40, 3))
    b = rng.normal(size=40) * 0.25
    c = rng.uniform(0.2, 2.2, size=40)
    f = 0.10
    x0 = np.array([0.04, -0.02, 0.03])
    def obj(x):
        r = A @ x - b
        return 0.5 * f * f * float(np.sum(c * np.log1p((r / f) ** 2)))
    r0 = A @ x0 - b
    w_eff = c / (1.0 + (r0 / f) ** 2)
    g_ana = A.T @ (w_eff * r0)
    eps = 1e-7
    g_fd = np.array([(obj(x0 + eps * np.eye(3)[k]) - obj(x0 - eps * np.eye(3)[k])) / (2 * eps) for k in range(3)])
    assert float(np.max(np.abs(g_ana - g_fd))) < 1e-7


# 14. External c_i * rho(r_i^2) != internal rho(c_i * r_i^2)
def test_14_external_vs_internal_cauchy_distinct() -> None:
    rng = np.random.default_rng(6)
    A = rng.normal(size=(50, 3))
    b = rng.normal(size=50) * 0.30
    c = rng.uniform(0.15, 2.5, size=50)
    f = 0.10
    r_ext = least_squares(lambda x: A @ x - b, np.zeros(3), method="trf", loss=make_weighted_cauchy_loss(c), f_scale=f, x_scale="jac", max_nfev=80, ftol=1e-10, xtol=1e-10)
    r_int = least_squares(lambda x: np.sqrt(c) * (A @ x - b), np.zeros(3), method="trf", loss="cauchy", f_scale=f, x_scale="jac", max_nfev=80, ftol=1e-10, xtol=1e-10)
    assert float(np.linalg.norm(r_ext.x - r_int.x)) > 1e-3


# 15. DegGuard & solver weight consistency
def test_15_degguard_solver_weight_consistency() -> None:
    rng = np.random.default_rng(7)
    P_c = rng.normal(0.0, 5.0, size=(30, 3))
    C_p = rng.normal(0.0, 5.0, size=(30, 3))
    N_p = rng.normal(size=(30, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    R0 = Rotation.from_euler("xyz", [0.05, -0.04, 0.08]).as_matrix()
    t0 = np.array([0.1, -0.05, 0.2])
    c = rng.uniform(0.3, 1.8, size=30)
    info = weighted_6dof_info(P_c, C_p, N_p, R0, t0, c, f_scale=0.10, is_fine=False)
    # Direct recompute
    r = np.einsum("ij,ij->i", (P_c - t0) @ R0 - C_p, N_p)
    w = c / (1.0 + (r / 0.10) ** 2)
    J = -(N_p @ R0.T)
    assert np.allclose(info["H_tt"], (J * w[:, None]).T @ J, atol=1e-12)
    assert np.allclose(info["g_t"], J.T @ (w * r), atol=1e-12)


# 16. Group Hessian additivity
def test_16_group_hessian_additivity() -> None:
    rng = np.random.default_rng(8)
    P_c = rng.normal(size=(40, 3))
    C_p = rng.normal(size=(40, 3))
    N_p = rng.normal(size=(40, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    c = rng.uniform(0.2, 2.0, size=40)
    info = weighted_6dof_info(P_c, C_p, N_p, np.eye(3), np.zeros(3), c, f_scale=0.10)
    grp = rng.integers(0, 3, size=40)
    H_sum = np.zeros((3, 3))
    for g in range(3):
        m = grp == g
        Jg = info["J_t"][m]
        wg = info["w_eff"][m]
        H_sum += (Jg * wg[:, None]).T @ Jg
    assert float(np.max(np.abs(H_sum - info["H_tt"]))) < 1e-12


# 17. Correspondence index parity with sfm_w & PCA indices on real Seq 04 data
def test_17_seq04_sfm_w_and_pca_parity() -> None:
    z = np.load(EXP108_CACHE / "sfm_cache_seq_04.npz")
    wd = compute_distance_confidence(z["lm_xyz_anchor"])
    assert float(np.max(np.abs(wd - z["lm_sfm_w"]))) < 1e-12
    wp, q, st = compute_pca_confidence(z["lm_pca_eig_asc"], z["lm_has_n"])
    assert len(wp) == len(z["lm_pid"])
    assert np.all(np.isfinite(wp)) and np.all((wp >= 0.0) & (wp <= 1.0))


# 18. Synthetic biased plane influence decreases when its confidence is lowered
def test_18_synthetic_biased_plane_influence() -> None:
    # Two X-normal planes: clean (r=0) vs biased (+0.08 m); Y/Z clean
    n = 15
    J = np.vstack([
        np.tile([1.0, 0.0, 0.0], (n, 1)),
        np.tile([1.0, 0.0, 0.0], (n, 1)),
        np.tile([0.0, 1.0, 0.0], (n, 1)),
        np.tile([0.0, 0.0, 1.0], (n, 1)),
    ])
    b = np.concatenate([np.zeros(n), np.full(n, 0.08), np.zeros(n), np.zeros(n)])
    c_eq = np.ones(4 * n)
    c_dn = np.concatenate([np.ones(n), np.full(n, 0.2), np.ones(2 * n)])
    r_eq = least_squares(lambda x: J @ x - b, np.zeros(3), method="trf", loss=make_weighted_cauchy_loss(c_eq), f_scale=0.10)
    r_dn = least_squares(lambda x: J @ x - b, np.zeros(3), method="trf", loss=make_weighted_cauchy_loss(c_dn), f_scale=0.10)
    assert abs(r_dn.x[0]) < abs(r_eq.x[0])


# 19. GT-free execution path (X_gt=None identical to X_gt=given)
def test_19_gt_free_execution_path() -> None:
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(19)
    pc = rng.uniform(-5.0, 5.0, size=(80, 3))
    pc[:, 2] = 10.0
    pl_c = pc.copy()
    pl_n = np.tile([0.0, 0.0, 1.0], (80, 1))
    item = {
        "seg": 0, "anchor_frame": 0,
        "sfm_c": pc, "sfm_n": pl_n, "sfm_has_n": np.ones(80, dtype=bool),
        "sfm_w": compute_distance_confidence(pc),
        "sfm_w_pca": np.full(80, 0.8), "sfm_pca_q": np.full(80, 0.2),
        "sfm_pca_status": np.zeros(80, dtype=np.int8),
        "sfm_pid": np.arange(80, dtype=np.int64),
        "plane_c": pl_c, "plane_n": pl_n, "plane_grp": np.zeros(80, dtype=np.int64),
        "tree": cKDTree(pl_c),
    }
    cl = [np.zeros(80, dtype=np.int64)]
    X0 = np.eye(4)
    X_none, _ = solve_p2plane_weighted_c3(X0, [item], cl, mode="A3_DISTANCE_PCA", X_gt=None)
    X_gt, _ = solve_p2plane_weighted_c3(X0, [item], cl, mode="A3_DISTANCE_PCA", X_gt=np.eye(4) + 0.2)
    assert np.array_equal(X_none, X_gt)


# 20. EXP-106/107 baseline regression check (verified from pilot / full CSV)
def test_20_exp106_baseline_regression() -> None:
    out_csv = ROOT / "results/exp109_confidence_weighting_20261228/calibration_per_condition.csv"
    if not out_csv.is_file():
        pytest.skip("Run run_exp109_ablation.py first to generate calibration_per_condition.csv")
    rows = [r for r in csv.DictReader(out_csv.open()) if r["mode"] == "A0_BASELINE"]
    assert len(rows) >= 11
    for r in rows:
        assert float(r["a0_d_c3_vs_106_cm"]) <= 0.02
        assert float(r["a0_d_dt_vs_106_cm"]) <= 0.10
        assert int(r["a0_deg_match"]) == 1
