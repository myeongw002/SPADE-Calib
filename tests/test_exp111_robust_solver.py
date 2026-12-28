#!/usr/bin/env python3
"""Unit tests for SPADE-EXP-111 robust loss primitives, observability guard, and solver."""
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

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp101_cluster_guard import evaluate_cluster_observability
from exp111_common import (
    compute_coarse_linear_system,
    compute_coarse_matrices,
    eval_loss_terms,
)
from exp111_robust_solver import compute_robust_observability, solve_p2plane_robust


def _scipy_cost_for_residuals(r: np.ndarray, loss_name: str, f_scale: float) -> float:
    """Evaluate SciPy's exact public least_squares cost at residual vector r."""
    r = np.asarray(r, dtype=np.float64)
    res = least_squares(
        lambda _x: r,
        np.zeros(1, dtype=np.float64),
        method="trf",
        loss=loss_name,
        f_scale=f_scale,
        max_nfev=1,
    )
    return float(res.cost)


def _make_synthetic_scene(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    G_id: np.ndarray,
    cid_a: np.ndarray,
    pid_a: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[str, Any]]:
    """Build a minimal synthetic seg_items + cl_ids_per_win + exact-passthrough matcher registry."""
    n = len(P_c)
    if pid_a is None:
        pid_a = np.arange(n, dtype=np.int64)
    item = {
        "tree": cKDTree(C_p) if n > 0 else None,
        "sfm_c": P_c.copy(),
        "sfm_pid": pid_a.copy(),
        "plane_c": C_p.copy(),
        "plane_n": N_p.copy(),
        "plane_grp": G_id.copy(),
        "plane_anchor": np.zeros(n, dtype=np.int64),
        "anchor_pos": np.zeros((1, 3), dtype=np.float64),
        "sfm_n": np.zeros((n, 3), dtype=np.float64),
        "sfm_has_n": np.zeros(n, dtype=bool),
    }

    def match_exact(
        it_item: dict[str, Any],
        X: np.ndarray,
        *,
        it: int,
        rad: float,
        mp_g: float,
        mp_w: float,
        is_fine: bool,
        use_m3: bool,
        cand: dict[str, Any],
    ) -> dict[str, Any]:
        m = len(it_item["sfm_c"])
        idx = np.arange(m, dtype=np.int64)
        zeros = np.zeros(m, dtype=np.float64)
        ones = np.ones(m, dtype=np.float64)
        return {
            "sel_pts": idx,
            "sel_pln": idx,
            "sel_pid": np.asarray(it_item["sfm_pid"], dtype=np.int64),
            "sel_rank": zeros,
            "centroid_dist": zeros,
            "perp_dist": zeros,
            "patch_dist": zeros,
            "hull_dist": zeros,
            "normal_cos": ones,
            "anchor_ray_cos": ones,
            "obs_ray_score": ones,
            "stats": {"n_pts": m, "n_in_rad": m, "n_ang_ok": m, "n_valid_any": m, "n_pre_m3": m, "n_m3_removed": 0, "n_final": m},
        }

    reg = {"M0_LEGACY": match_exact}
    return [item], [cid_a.copy()], reg


def _build_full_rank_p2plane(
    rng: np.random.Generator,
    n_per_axis: int = 30,
    noise_std: float = 0.02,
    t_true: np.ndarray | None = None,
    R_true: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a well-conditioned 6-DoF synthetic point-to-plane dataset."""
    if t_true is None:
        t_true = np.array([0.12, -0.08, 0.15], dtype=np.float64)
    if R_true is None:
        R_true = Rotation.from_euler("xyz", [1.5, -1.2, 2.0], degrees=True).as_matrix()

    pts_list, c_list, n_list, g_list, cid_list = [], [], [], [], []
    normals = [
        (np.array([0.0, 0.0, 1.0]), 0, 0),
        (np.array([1.0, 0.0, 0.0]), 1, 1),
        (np.array([0.0, 1.0, 0.0]), 2, 2),
    ]
    for nvec, gid, cid in normals:
        # Spread points on two orthogonal tangent axes with large lever arm for rotation
        u = np.array([1.0, 0.0, 0.0]) if abs(nvec[0]) < 0.5 else np.array([0.0, 1.0, 0.0])
        v = np.cross(nvec, u)
        u_vals = rng.uniform(-5.0, 5.0, size=n_per_axis)
        v_vals = rng.uniform(-5.0, 5.0, size=n_per_axis)
        base = 2.0 * nvec[None, :]
        C = base + u_vals[:, None] * u[None, :] + v_vals[:, None] * v[None, :]
        # Exact relationship: (P_c - t_true) @ R_true = C + noise * nvec
        noise = rng.normal(0.0, noise_std, size=n_per_axis)
        P_world = C + noise[:, None] * nvec[None, :]
        P_c = P_world @ R_true.T + t_true[None, :]
        N = np.repeat(nvec[None, :], n_per_axis, axis=0)
        pts_list.append(P_c)
        c_list.append(C)
        n_list.append(N)
        g_list.append(np.full(n_per_axis, gid, dtype=np.int64))
        cid_list.append(np.full(n_per_axis, cid, dtype=np.int64))

    P_c = np.vstack(pts_list)
    C_p = np.vstack(c_list)
    N_p = np.vstack(n_list)
    G_id = np.concatenate(g_list)
    cid_a = np.concatenate(cid_list)
    X_gt = np.eye(4, dtype=np.float64)
    X_gt[:3, :3] = R_true
    X_gt[:3, 3] = t_true
    return P_c, C_p, N_p, G_id, cid_a, X_gt


# ---------------------------------------------------------------------------
# Tests 1-4: SciPy cost parity for Cauchy, Huber, Soft L1, Linear
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loss_name", ["cauchy", "huber", "soft_l1", "linear"])
@pytest.mark.parametrize("f_scale", [0.10, 0.20, 0.30])
def test_01_to_04_scipy_cost_parity(loss_name: str, f_scale: float) -> None:
    c = 1.0 if loss_name == "linear" else f_scale
    r = np.array([0.0, 1e-12, 0.1 * c, -0.5 * c, c, -c, 2.5 * c, -15.0 * c, 100.0], dtype=np.float64)
    lt = eval_loss_terms(r, loss_name, f_scale=f_scale)
    scipy_cost = _scipy_cost_for_residuals(r, loss_name, f_scale)
    assert np.isfinite(lt["cost"])
    assert abs(lt["cost"] - scipy_cost) < 1e-12 * max(1.0, abs(scipy_cost))


# ---------------------------------------------------------------------------
# Tests 5-6: Analytic gradient & exact Hessian vs central finite differences
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loss_name", ["cauchy", "huber", "soft_l1", "linear"])
def test_05_06_analytic_grad_and_hessian_vs_fd(loss_name: str) -> None:
    f_scale = 0.10
    # Avoid exact Huber kink |r| == f_scale for smooth central-FD verification
    r = np.array([-2.3, -0.45, -0.099, -0.01, 0.0, 0.03, 0.099, 0.101, 0.55, 3.1], dtype=np.float64)
    lt = eval_loss_terms(r, loss_name, f_scale=f_scale)

    eps = 1e-6
    for i in range(len(r)):
        rp = r.copy()
        rm = r.copy()
        rp[i] += eps
        rm[i] -= eps
        tp = eval_loss_terms(rp, loss_name, f_scale=f_scale)
        tm = eval_loss_terms(rm, loss_name, f_scale=f_scale)
        d1_fd = (tp["cost"] - tm["cost"]) / (2.0 * eps)
        d2_fd = (tp["d1"][i] - tm["d1"][i]) / (2.0 * eps)
        assert abs(lt["d1"][i] - d1_fd) < 1e-7, f"{loss_name} d1 mismatch at r={r[i]}"
        assert abs(lt["d2"][i] - d2_fd) < 1e-6, f"{loss_name} d2 mismatch at r={r[i]}"

    # Check Huber boundary convention: |r| == f_scale uses left derivative z <= 1 -> d2 = 1.0
    if loss_name == "huber":
        b_exact = eval_loss_terms(np.array([f_scale, -f_scale]), "huber", f_scale=f_scale)
        b_left = eval_loss_terms(np.array([f_scale - 1e-6]), "huber", f_scale=f_scale)
        b_right = eval_loss_terms(np.array([f_scale + 1e-6]), "huber", f_scale=f_scale)
        assert np.allclose(b_exact["d2"], [1.0, 1.0])
        assert np.allclose(b_left["d2"], [1.0])
        assert np.allclose(b_right["d2"], [0.0])

    # Check full 3D matrix gradient & exact Hessian vs central FD on linear system r(t) = A t + b
    rng = np.random.default_rng(111)
    A = rng.normal(size=(40, 3))
    b = rng.normal(scale=0.35, size=40)
    # Keep residuals away from Huber |r| == f_scale
    t = np.array([0.05, -0.02, 0.08], dtype=np.float64)
    if loss_name == "huber":
        r_t = A @ t + b
        mask_near = np.abs(np.abs(r_t) - f_scale) < 1e-3
        b[mask_near] += 0.02

    cm = compute_coarse_matrices(A, b, t, loss_name, f_scale=f_scale)
    h = 1e-6
    grad_fd = np.zeros(3, dtype=np.float64)
    H_fd = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        cp = compute_coarse_matrices(A, b, t + e, loss_name, f_scale=f_scale)
        cm_m = compute_coarse_matrices(A, b, t - e, loss_name, f_scale=f_scale)
        grad_fd[j] = (cp["cost"] - cm_m["cost"]) / (2.0 * h)
        H_fd[:, j] = (cp["grad"] - cm_m["grad"]) / (2.0 * h)
    assert np.max(np.abs(cm["grad"] - grad_fd)) < 1e-6
    assert np.max(np.abs(cm["H_exact"] - H_fd)) < 1e-5


# ---------------------------------------------------------------------------
# Tests 7-8: IRLS weight stability & zero residual handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loss_name", ["cauchy", "huber", "soft_l1", "linear"])
def test_07_08_irls_weight_stability_and_zero_residual(loss_name: str) -> None:
    c = 0.10
    r = np.array([0.0, 1e-15, c, 1e4], dtype=np.float64)
    lt = eval_loss_terms(r, loss_name, f_scale=c)

    for key in ("per_res_cost", "d1", "w_irls", "d2", "triggs_alpha", "scipy_mod_weight"):
        assert np.all(np.isfinite(lt[key])), f"{loss_name} produced non-finite {key}"

    assert lt["w_irls"][0] == 1.0
    assert lt["d1"][0] == 0.0
    assert lt["d2"][0] == 1.0
    assert abs(lt["w_irls"][1] - 1.0) < 1e-15
    assert np.all(lt["w_irls"] > 0.0)
    if loss_name == "linear":
        assert np.allclose(lt["w_irls"], 1.0)
    else:
        assert lt["w_irls"][0] >= lt["w_irls"][1] >= lt["w_irls"][2] > lt["w_irls"][3]


# ---------------------------------------------------------------------------
# Test 9: Synthetic negative-curvature Cauchy test
# ---------------------------------------------------------------------------
def test_09_cauchy_negative_exact_curvature_vs_irls_psd() -> None:
    A = np.eye(3, dtype=np.float64)
    b = np.array([0.25, 0.30, 0.40], dtype=np.float64)  # All |r| > f_scale=0.10
    cm = compute_coarse_matrices(A, b, np.zeros(3), "cauchy", f_scale=0.10)
    assert cm["eig_exact"][0] < 0.0
    assert np.all(cm["eig_exact"] < 0.0)
    assert np.all(cm["eig_irls"] > 0.0)
    assert np.all(cm["eig_scipy_mod"] >= 0.0)
    assert cm["n_neg_curv"] == 3


# ---------------------------------------------------------------------------
# Test 10: Huber & Soft L1 convexity (H_exact >= -1e-12 everywhere)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loss_name", ["huber", "soft_l1", "linear"])
def test_10_huber_soft_l1_convexity(loss_name: str) -> None:
    c = 0.10
    r_sweep = np.concatenate([
        np.linspace(-100.0, 100.0, 501),
        np.array([-c, -c - 1e-12, -c + 1e-12, 0.0, c - 1e-12, c, c + 1e-12]),
    ])
    lt = eval_loss_terms(r_sweep, loss_name, f_scale=c)
    assert np.all(lt["d2"] >= -1e-12)

    rng = np.random.default_rng(7)
    A = rng.normal(size=(80, 3))
    b = rng.normal(scale=2.0, size=80)
    for scale in (0.0, 0.1, 1.0, 10.0):
        t = rng.normal(scale=scale, size=3)
        cm = compute_coarse_matrices(A, b, t, loss_name, f_scale=c)
        assert float(cm["eig_exact"][0]) >= -1e-12


# ---------------------------------------------------------------------------
# Test 11: Linear loss exact match against closed-form -(A^T A)^{-1} A^T b
# ---------------------------------------------------------------------------
def test_11_linear_loss_closed_form_match() -> None:
    rng = np.random.default_rng(2026)
    P_c, C_p, N_p, G_id, cid_a, _ = _build_full_rank_p2plane(rng, n_per_axis=25, noise_std=0.05)
    R0 = np.eye(3, dtype=np.float64)
    t0 = np.array([0.30, -0.25, 0.40], dtype=np.float64)
    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, :3] = R0
    X_init[:3, 3] = t0

    A, b = compute_coarse_linear_system(P_c, C_p, N_p, R0)
    t_cf = -np.linalg.solve(A.T @ A, A.T @ b)

    seg_items, cl_per_win, reg = _make_synthetic_scene(P_c, C_p, N_p, G_id, cid_a)
    _, diag = solve_p2plane_robust(
        X_init,
        seg_items,
        cl_per_win,
        robust_method="R4_LINEAR",
        matcher="M0_LEGACY",
        matcher_registry=reg,
    )
    t_it0 = diag["iter_trace"][0]["X_after"][:3, 3]
    assert diag["iter_trace"][0]["loss_family"] == "linear"
    assert np.max(np.abs(t_it0 - t_cf)) < 1e-10


# ---------------------------------------------------------------------------
# Test 12: Fixed-rotation residual linearity r(t) = A t + b
# ---------------------------------------------------------------------------
def test_12_fixed_rotation_residual_linearity() -> None:
    rng = np.random.default_rng(42)
    P_c = rng.normal(scale=5.0, size=(50, 3))
    C_p = rng.normal(scale=5.0, size=(50, 3))
    N_p = rng.normal(size=(50, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    R0 = Rotation.random(random_state=rng).as_matrix()

    A, b = compute_coarse_linear_system(P_c, C_p, N_p, R0)
    for _ in range(5):
        t = rng.normal(scale=3.0, size=3)
        r_lin = A @ t + b
        r_dir = np.einsum("ij,ij->i", (P_c - t) @ R0 - C_p, N_p)
        assert np.max(np.abs(r_lin - r_dir)) < 1e-12


# ---------------------------------------------------------------------------
# Test 13: Rank-deficient translation problem (DegGuard subspace restriction)
# ---------------------------------------------------------------------------
def test_13_rank_deficient_degguard_subspace_restriction() -> None:
    rng = np.random.default_rng(13)
    n = 40
    # Ground-only planes: normal [0, 0, 1] -> only tz observable
    C_p = np.column_stack([rng.uniform(-5, 5, n), rng.uniform(-5, 5, n), np.zeros(n)])
    P_c = C_p + np.array([0.5, -0.4, 0.25])[None, :]
    N_p = np.repeat(np.array([[0.0, 0.0, 1.0]]), n, axis=0)
    G_id = np.zeros(n, dtype=np.int64)
    cid_a = np.zeros(n, dtype=np.int64)

    R0 = np.eye(3)
    t0 = np.zeros(3)
    obs = compute_robust_observability(P_c, C_p, N_p, G_id, R0, t0, loss_name="cauchy", f_scale=0.10, is_fine=False)
    assert obs["obs_dim"] == 1
    assert obs["obs_dim_d1"] == 1
    assert obs["degenerate"] is True
    assert obs["weighted_jac_rank"] == 1
    assert abs(obs["V_obs"][2, 0]) > 1.0 - 1e-12

    seg_items, cl_per_win, reg = _make_synthetic_scene(P_c, C_p, N_p, G_id, cid_a)
    X_init = np.eye(4)
    _, diag = solve_p2plane_robust(X_init, seg_items, cl_per_win, robust_method="R0_BASELINE", matcher="M0_LEGACY", matcher_registry=reg)
    row0 = diag["iter_trace"][0]
    assert row0["obs_dim"] == 1
    assert abs(row0["acc_dtx_cm"]) < 1e-12
    assert abs(row0["acc_dty_cm"]) < 1e-12
    assert abs(row0["acc_dtz_cm"] - 25.0) < 1e-6  # Recovers tz = +0.25 m exactly


# ---------------------------------------------------------------------------
# Test 14: DegGuard weight consistency (R0 bit-exact vs exp101_cluster_guard B0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("is_fine", [False, True])
def test_14_degguard_r0_bit_exact_vs_exp101_b0(is_fine: bool) -> None:
    rng = np.random.default_rng(101)
    P_c, C_p, N_p, _, cid_a, _ = _build_full_rank_p2plane(rng, n_per_axis=35, noise_std=0.12)
    R0 = Rotation.from_euler("xyz", [0.8, -0.5, 1.1], degrees=True).as_matrix()
    t0 = np.array([0.04, -0.06, 0.09], dtype=np.float64)

    ref = evaluate_cluster_observability(
        P_c,
        C_p,
        N_p,
        cid_a,
        R0,
        t0,
        0.10,
        mode="B0",
        eig_thresh=1.0,
        rot_eig_thresh=10.0,
        use_schur_target=is_fine,
        compute_schur_loo=is_fine,
    )
    got = compute_robust_observability(
        P_c,
        C_p,
        N_p,
        cid_a,
        R0,
        t0,
        loss_name="cauchy",
        f_scale=0.10,
        eig_thresh=1.0,
        rot_eig_thresh=10.0,
        is_fine=is_fine,
    )
    assert np.max(np.abs(got["eig_tt"] - ref["eig_tt"])) < 1e-12
    assert np.max(np.abs(got["eig_tm"] - ref["eig_tm"])) < 1e-12
    assert np.max(np.abs(got["eig_rr"] - ref["eig_rr"])) < 1e-12
    assert got["obs_dim"] == ref["obs_dim"]
    assert got["obs_dim_d1"] == ref["obs_dim_d1"]
    assert got["rot_ok"] == ref["rot_ok"]
    assert got["schur_deg"] == ref["schur_deg"]
    assert got["target_name"] == ref["target_name"]
    assert np.allclose(np.abs(got["V_obs"]), np.abs(ref["V_obs"]), atol=1e-12)


# ---------------------------------------------------------------------------
# Test 15: GT-free path & determinism across repeated runs (+ override/freeze flags)
# ---------------------------------------------------------------------------
def test_15_gt_free_path_and_determinism() -> None:
    rng = np.random.default_rng(15)
    P_c, C_p, N_p, G_id, cid_a, _ = _build_full_rank_p2plane(rng, n_per_axis=25, noise_std=0.04)
    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, 3] = np.array([0.05, -0.04, 0.06], dtype=np.float64)

    X_gt_wild = np.eye(4, dtype=np.float64)
    X_gt_wild[:3, :3] = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    X_gt_wild[:3, 3] = np.array([1000.0, -500.0, 250.0], dtype=np.float64)

    seg_items, cl_per_win, reg = _make_synthetic_scene(P_c, C_p, N_p, G_id, cid_a)
    X1, d1 = solve_p2plane_robust(X_init, seg_items, cl_per_win, robust_method="R2_HUBER", matcher="M0_LEGACY", X_gt=None, matcher_registry=reg)
    X2, d2 = solve_p2plane_robust(X_init, seg_items, cl_per_win, robust_method="R2_HUBER", matcher="M0_LEGACY", X_gt=None, matcher_registry=reg)
    X3, d3 = solve_p2plane_robust(X_init, seg_items, cl_per_win, robust_method="R2_HUBER", matcher="M0_LEGACY", X_gt=X_gt_wild, matcher_registry=reg)

    assert np.array_equal(X1, X2)
    assert np.array_equal(X1, X3)
    assert d1["pid_sets"] == d3["pid_sets"]
    for k in ("cost_before", "cost_after", "cauchy010_cost_before", "cauchy010_cost_after", "acc_dtx_cm", "acc_dty_cm", "acc_dtz_cm", "obs_dim"):
        for r1, r2, r3 in zip(d1["iter_trace"], d2["iter_trace"], d3["iter_trace"]):
            assert r1[k] == r2[k] == r3[k]
    assert np.isnan(d1["iter_trace"][0]["t_cm"])
    assert np.isfinite(d3["iter_trace"][0]["t_cm"])

    # Smoke-test override_V_obs_by_it & freeze_correspondence_from_it0 (both gate settings)
    V_z = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    _, d_ov = solve_p2plane_robust(
        X_init, seg_items, cl_per_win,
        robust_method="R0_BASELINE",
        override_V_obs_by_it={0: V_z},
        matcher_registry=reg,
    )
    assert d_ov["iter_trace"][0]["opt_dof"] == 1
    assert abs(d_ov["iter_trace"][0]["acc_dtx_cm"]) < 1e-12
    assert abs(d_ov["iter_trace"][0]["acc_dty_cm"]) < 1e-12

    _, d_fr = solve_p2plane_robust(
        X_init, seg_items, cl_per_win,
        robust_method="R1_CAUCHY_C2F",
        freeze_correspondence_from_it0=True,
        frozen_corr_apply_gates=True,
        matcher_registry=reg,
    )
    assert len(d_fr["iter_trace"]) == 6
    assert d_fr["corr_rows"][1]["frozen"] == 1
    assert d_fr["corr_rows"][1]["frozen_gated"] == 1


# ---------------------------------------------------------------------------
# Test 16: Synthetic two-plane offset bimodal test (same normal, diff support & bias)
# ---------------------------------------------------------------------------
def test_16_synthetic_two_plane_offset_bimodal() -> None:
    rng = np.random.default_rng(16)
    # Majority Ground mode: 80 pts at z = 0.0; minority biased mode: 20 pts at z = +0.50 m
    n_maj, n_min = 80, 20
    C_maj = np.column_stack([rng.uniform(-4, 4, n_maj), rng.uniform(-4, 4, n_maj), np.zeros(n_maj)])
    P_maj = C_maj.copy()
    C_min = np.column_stack([rng.uniform(-4, 4, n_min), rng.uniform(-4, 4, n_min), np.full(n_min, -0.50)])
    P_min = C_min + np.array([0.0, 0.0, 0.50])[None, :]  # residual r = +0.50 - tz
    # Well-conditioned walls pinning tx=0, ty=0
    n_w = 25
    C_wx = np.column_stack([np.full(n_w, 2.0), rng.uniform(-3, 3, n_w), rng.uniform(-1, 1, n_w)])
    C_wy = np.column_stack([rng.uniform(-3, 3, n_w), np.full(n_w, 2.0), rng.uniform(-1, 1, n_w)])

    P_c = np.vstack([P_maj, P_min, C_wx, C_wy])
    C_p = np.vstack([C_maj, C_min, C_wx, C_wy])
    N_p = np.vstack([
        np.repeat(np.array([[0.0, 0.0, 1.0]]), n_maj + n_min, axis=0),
        np.repeat(np.array([[1.0, 0.0, 0.0]]), n_w, axis=0),
        np.repeat(np.array([[0.0, 1.0, 0.0]]), n_w, axis=0),
    ])
    G_id = np.concatenate([
        np.zeros(n_maj + n_min, dtype=np.int64),
        np.ones(n_w, dtype=np.int64),
        np.full(n_w, 2, dtype=np.int64),
    ])
    cid_a = np.concatenate([
        np.zeros(n_maj, dtype=np.int64),
        np.ones(n_min, dtype=np.int64),
        np.full(n_w, 2, dtype=np.int64),
        np.full(n_w, 3, dtype=np.int64),
    ])

    seg_items, cl_per_win, reg = _make_synthetic_scene(P_c, C_p, N_p, G_id, cid_a)
    X_init = np.eye(4, dtype=np.float64)

    tz_it0: dict[str, float] = {}
    tz_it2: dict[str, float] = {}
    for rm in ("R0_BASELINE", "R1_CAUCHY_C2F", "R2_HUBER", "R3_SOFT_L1", "R4_LINEAR"):
        _, diag = solve_p2plane_robust(
            X_init,
            seg_items,
            cl_per_win,
            robust_method=rm,
            matcher="M0_LEGACY",
            freeze_correspondence_from_it0=True,
            frozen_corr_apply_gates=False,
            matcher_registry=reg,
        )
        tz_it0[rm] = float(diag["iter_trace"][0]["X_after"][2, 3])
        tz_it2[rm] = float(diag["iter_trace"][2]["X_after"][2, 3])
        # Verify stationarity at it2 (Coarse fixed-correspondence optimum)
        assert diag["iter_trace"][2]["opt_ok"] == 1

    # Linear converges to exact weighted mean 0.20 * 0.50 = 0.10 m
    assert abs(tz_it0["R4_LINEAR"] - 0.10) < 1e-9
    # Convex robust losses pull strictly less than Linear, yet remain > 0 (bounded influence)
    assert 0.0 < tz_it0["R2_HUBER"] < tz_it0["R4_LINEAR"]
    assert 0.0 < tz_it0["R3_SOFT_L1"] < tz_it0["R4_LINEAR"]
    # Redescending Cauchy(0.10) downweights the +0.50 m mode most strongly -> closest to majority mode 0.0
    assert 0.0 <= tz_it0["R0_BASELINE"] < tz_it0["R2_HUBER"]
    assert 0.0 <= tz_it0["R0_BASELINE"] < tz_it0["R3_SOFT_L1"]
    # By Coarse_it2 (R1 reaches c=0.10), R0 and R1 land in the same majority basin near 0.0
    assert abs(tz_it2["R0_BASELINE"] - tz_it2["R1_CAUCHY_C2F"]) < 1e-4
    assert tz_it2["R1_CAUCHY_C2F"] < tz_it2["R2_HUBER"]
    assert tz_it2["R2_HUBER"] < tz_it2["R4_LINEAR"]
