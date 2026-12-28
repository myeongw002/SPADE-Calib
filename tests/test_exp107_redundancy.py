#!/usr/bin/env python3
"""Unit and synthetic tests for SPADE-EXP-107 (15 unit tests + 4 synthetic Tests A-D = 19)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104_window_and_pgo import se3_inv
from exp107_common import CACHE_DIR, OUT_DIR
from exp_all11_common import ALL_SEQS


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _overlap_coeff(a: set, b: set) -> float:
    m = min(len(a), len(b))
    return len(a & b) / m if m > 0 else 0.0


def _pack_raw_id(fid: int, ridx: int) -> int:
    return ((fid & 0xFFFFFFFF) << 32) | (ridx & 0xFFFFFFFF)


# 1. Same PID identity
def test_01_same_pid_identity() -> None:
    pids = np.array([101, 202, 101, 303, 101])
    n_res = len(pids)
    n_pid = len(np.unique(pids))
    assert n_res == 5 and n_pid == 3
    assert np.isclose(n_res / n_pid, 5.0 / 3.0)


# 2. Cross-sequence numeric PID separation via (seq, pid)
def test_02_cross_seq_pid_separation() -> None:
    obs = [("00", 42), ("01", 42), ("00", 42), ("02", 42)]
    assert len({pid for _, pid in obs}) == 1
    assert len(set(obs)) == 3


# 3. Same raw point ID encoding (seq, frame_id, raw_idx)
def test_03_raw_point_id_uniqueness() -> None:
    a = ("04", _pack_raw_id(12, 5000))
    b = ("04", _pack_raw_id(12, 5001))
    c = ("04", _pack_raw_id(13, 5000))
    d = ("05", _pack_raw_id(12, 5000))
    assert len({a, b, c, d}) == 4
    assert a == ("04", _pack_raw_id(12, 5000))


# 4. Support Jaccard calculation
def test_04_support_jaccard() -> None:
    assert np.isclose(_jaccard({1, 2, 3}, {2, 3, 4}), 2.0 / 4.0)
    assert np.isclose(_jaccard({1, 2}, {3, 4}), 0.0)
    assert np.isclose(_jaccard({1, 2}, {1, 2}), 1.0)


# 5. Overlap coefficient calculation
def test_05_overlap_coefficient() -> None:
    assert np.isclose(_overlap_coeff({1, 2, 3}, {2, 3}), 1.0)
    assert np.isclose(_overlap_coeff({1, 2, 3, 4}, {3, 5}), 0.5)
    assert np.isclose(_overlap_coeff(set(), {1}), 0.0)


# 6. Plane normal sign invariance in residual & Hessian
def test_06_normal_sign_invariance() -> None:
    p = np.array([2.0, -1.0, 3.0])
    c = np.array([2.1, -0.8, 2.7])
    n = np.array([0.0, 0.0, 1.0])
    r1 = float(np.dot(n, p - c))
    r2 = float(np.dot(-n, p - c))
    assert np.isclose(r1 * r1, r2 * r2)
    assert np.allclose(np.outer(n, n), np.outer(-n, -n))
    assert np.allclose(r1 * n, r2 * (-n))


# 7. Coordinate transform residual invariance
def test_07_coord_transform_residual_invariance() -> None:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.15, 0.7]).as_matrix()
    T[:3, 3] = np.array([15.0, -6.0, 2.5])
    T_inv = se3_inv(T)
    p_w, c_w = np.array([18.0, -5.0, 3.0]), np.array([17.5, -5.2, 2.8])
    n_w = np.array([0.6, -0.8, 0.0])
    p_a = T_inv[:3, :3] @ p_w + T_inv[:3, 3]
    c_a = T_inv[:3, :3] @ c_w + T_inv[:3, 3]
    n_a = T_inv[:3, :3] @ n_w
    assert np.isclose(abs(np.dot(n_w, p_w - c_w)), abs(np.dot(n_a, p_a - c_a)), atol=1e-12)


# 8. Group Hessian additivity
def test_08_group_hessian_additivity() -> None:
    rng = np.random.default_rng(0)
    J = rng.normal(size=(40, 3))
    w = rng.uniform(0.1, 1.0, size=40)
    g = rng.integers(0, 5, size=40)
    H_tot = (J * w[:, None]).T @ J
    H_sum = sum((J[g == k] * w[g == k, None]).T @ J[g == k] for k in range(5))
    assert np.max(np.abs(H_sum - H_tot)) < 1e-12


# 9. Group Gradient additivity
def test_09_group_gradient_additivity() -> None:
    rng = np.random.default_rng(1)
    J = rng.normal(size=(40, 3))
    r = rng.normal(size=40)
    w = rng.uniform(0.1, 1.0, size=40)
    g = rng.integers(0, 5, size=40)
    g_tot = J.T @ (w * r)
    g_sum = sum(J[g == k].T @ (w[g == k] * r[g == k]) for k in range(5))
    assert np.max(np.abs(g_sum - g_tot)) < 1e-12


# 10. Directional contribution normalization & N_eff bounds
def test_10_directional_contribution_norm() -> None:
    rng = np.random.default_rng(2)
    v = np.array([1.0, 0.0, 0.0])
    H_groups = [np.diag(rng.uniform(0.5, 5.0, 3)) for _ in range(4)]
    vals = np.array([float(v @ H @ v) for H in H_groups])
    p = vals / np.sum(vals)
    neff = 1.0 / np.sum(p * p)
    assert np.isclose(np.sum(p), 1.0, atol=1e-12)
    assert 1.0 <= neff <= 4.0 + 1e-12


# 11. Gradient cancellation ratio bounds & exact cancellation
def test_11_gradient_cancellation_ratio() -> None:
    gs = np.array([2.5, -2.5, 1.0, -1.0])
    c_ratio = abs(np.sum(gs)) / np.sum(np.abs(gs))
    assert np.isclose(c_ratio, 0.0)
    gs2 = np.array([1.0, 2.0, 3.0])
    assert np.isclose(abs(np.sum(gs2)) / np.sum(np.abs(gs2)), 1.0)


# 12. Leave-One-Cluster-Out direct recomputation match
def test_12_loo_direct_recomputation_match() -> None:
    rng = np.random.default_rng(3)
    J = rng.normal(size=(30, 3))
    r = rng.normal(scale=0.05, size=30)
    w = 1.0 / (1.0 + (r / 0.10) ** 2)
    g = rng.integers(0, 4, size=30)
    H = (J * w[:, None]).T @ J
    grad = J.T @ (w * r)
    for k in range(4):
        m = g == k
        H_sub = H - (J[m] * w[m, None]).T @ J[m]
        grad_sub = grad - J[m].T @ (w[m] * r[m])
        H_dir = (J[~m] * w[~m, None]).T @ J[~m]
        grad_dir = J[~m].T @ (w[~m] * r[~m])
        assert np.allclose(H_sub, H_dir, atol=1e-12)
        assert np.allclose(grad_sub, grad_dir, atol=1e-12)


# 13. Singular Hessian handling via pinv
def test_13_singular_hessian_pinv() -> None:
    J = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    r = np.array([0.05, -0.02, 0.03])
    H = J.T @ J
    g = J.T @ r
    dx = -np.linalg.pinv(H, rcond=1e-9) @ g
    assert np.all(np.isfinite(dx))
    assert np.isclose(dx[0], 0.0, atol=1e-12)


# 14. Observable subspace projection orthogonality
def test_14_observable_subspace_projection() -> None:
    H = np.diag([0.2, 5.0, 20.0])  # eig_thresh=1.0 -> 2D subspace
    evals, evecs = np.linalg.eigh(H)
    V = evecs[:, evals >= 1.0]
    assert V.shape == (3, 2)
    assert np.allclose(V.T @ V, np.eye(2), atol=1e-12)
    g = np.array([10.0, 1.0, -2.0])
    dx = -V @ np.linalg.solve(V.T @ H @ V, V.T @ g)
    assert np.isclose(dx[0], 0.0, atol=1e-12)


# 15. E2/E3 regression parity vs EXP-106 across all 11 seqs
def test_15_exp107_diag_cache_regression_vs_exp106() -> None:
    for s in ALL_SEQS:
        p = CACHE_DIR / f"diag_seq_{s}_done.json"
        assert p.is_file(), f"Missing diag cache for seq {s}"
        d = json.loads(p.read_text())
        for c in ("E2_PGO_WIN", "E3_PGO_SEG"):
            assert d["reg"][c]["pass"] is True
            assert d["reg"][c]["d_c3_vs_106_cm"] <= 0.02
            assert d["reg"][c]["d_dt_vs_106_cm"] <= 0.10


# Synthetic Test A: Uniform k× duplication scales H by k×, leaves undamped GN step INVARIANT
def test_synth_A_uniform_duplication_gn_invariance() -> None:
    rng = np.random.default_rng(10)
    J = rng.normal(size=(25, 3))
    r = rng.normal(scale=0.05, size=25)
    w = 1.0 / (1.0 + (r / 0.10) ** 2)
    H1 = (J * w[:, None]).T @ J
    g1 = J.T @ (w * r)
    dx1 = -np.linalg.pinv(H1) @ g1

    k = 4
    Jk = np.vstack([J] * k)
    rk = np.concatenate([r] * k)
    wk = np.concatenate([w] * k)
    Hk = (Jk * wk[:, None]).T @ Jk
    gk = Jk.T @ (wk * rk)
    dxk = -np.linalg.pinv(Hk) @ gk

    assert np.allclose(Hk, k * H1, atol=1e-11)
    assert np.allclose(gk, k * g1, atol=1e-11)
    assert np.allclose(dxk, dx1, atol=1e-12)


# Synthetic Test B: Independent noisy obs on same plane shrink estimator variance
def test_synth_B_independent_obs_shrinks_variance() -> None:
    rng = np.random.default_rng(11)
    n1, n2 = 20, 200
    var1 = np.var([np.mean(rng.normal(0.0, 0.05, n1)) for _ in range(500)])
    var2 = np.var([np.mean(rng.normal(0.0, 0.05, n2)) for _ in range(500)])
    assert var2 < var1 / 5.0


# Synthetic Test C: Duplicating biased plane increases leverage vs unbiased plane on same axis
def test_synth_C_duplicated_biased_plane_leverage() -> None:
    # Biased X plane (+0.10 m) competes against an unbiased X plane (0.00 m); Y and Z are unbiased
    Jx_biased = np.tile([1.0, 0.0, 0.0], (10, 1))
    Jx_clean = np.tile([1.0, 0.0, 0.0], (10, 1))
    Jy = np.tile([0.0, 1.0, 0.0], (10, 1))
    Jz = np.tile([0.0, 0.0, 1.0], (10, 1))
    rx_biased = np.full(10, 0.10)
    rx_clean = np.zeros(10)
    ry = np.zeros(10)
    rz = np.zeros(10)

    def _solve_x(mult_x: int) -> float:
        J = np.vstack([Jx_biased] * mult_x + [Jx_clean, Jy, Jz])
        r = np.concatenate([rx_biased] * mult_x + [rx_clean, ry, rz])
        H = J.T @ J
        g = J.T @ r
        return float((-np.linalg.pinv(H) @ g)[0])

    # 1 copy -> -0.05 m; 5 copies -> -0.0833 m (strictly larger bias magnitude)
    e1 = abs(_solve_x(1))
    e5 = abs(_solve_x(5))
    assert math.isclose(e1, 0.05, rel_tol=1e-9)
    assert math.isclose(e5, 0.10 * 5 / 6, rel_tol=1e-9)
    assert e5 > e1


# Synthetic Test D: Multi-direction independent planes yield low dominance & high N_eff
def test_synth_D_balanced_multidirection_planes() -> None:
    n_dirs = 6
    thetas = np.linspace(0, 2 * math.pi, n_dirs, endpoint=False)
    normals = np.column_stack([np.cos(thetas), np.sin(thetas), np.full(n_dirs, 0.5)])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    H_groups = [np.outer(n, n) for n in normals]
    H = sum(H_groups)
    evals, evecs = np.linalg.eigh(H)
    v0 = evecs[:, 0]
    vals = np.array([float(v0 @ Hg @ v0) for Hg in H_groups])
    p = vals / np.sum(vals)
    dom = float(np.max(p))
    neff = 1.0 / float(np.sum(p * p))
    assert evals[0] > 1.0
    assert dom < 0.35
    assert neff > 3.5
