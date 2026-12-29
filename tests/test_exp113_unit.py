#!/usr/bin/env python3
"""SPADE-EXP-113 Unit Tests: 10 Synthetic Limiting Cases, Helpers & Stats Engine.

Covers:
  - All 10 synthetic limiting cases required by Section 9.2:
      1. Same frame i == j, same observation -> r == 0, dr/dξ == 0 (< 1e-10).
      2. A_ji == Identity, same ray -> zero residual & zero information.
      3. Pure translation motion -> nonzero translation Jacobian matching central FD (< 1e-6).
      4. Pure rotation motion -> analytic vs central FD match (< 1e-6).
      5. Low parallax motion -> small translation sensitivity vs normal parallax.
      6. Near-parallel ray-plane intersection (|n·d_L| -> 0) -> sensitivity blowup / P4 grazing flag.
      7. Plane normal sign-flip invariance (n, b -> -n, -b gives identical λ, P_L, r, J_total).
      8. Coordinate frame change invariance (rigid transform preserves reprojection error & plane distance).
      9. Metric scale consistency (scaling scene & t_X by s scales λ, P_L by s; pixel residual unchanged).
     10. Extrinsic convention (p_C = R_X p_L + t_X, left-perturbation R' = exp(ξ_r)R_X, t' = t_X + ξ_t)
         verified against central FD (< 1e-6).
  - Clean graceful integration tests against exp113_agent_b_plane_geom and
    exp113_agent_c_multiview_info (skip cleanly if sibling file is still finishing).
  - COLMAP helpers: decode_pair_id round-trip, qvec_to_rotmat orthogonality & det = +1.
  - DT sampling: reconstruct_legacy_dt_fids exactness, nested subset monotonicity.
  - Statistics engine: bootstrap 95% CI, Wilcoxon signed-rank, Holm correction, LOSO.
  - Integrator smoke test on synthetic temp checkpoints (partial/missing tolerance, zero PNG/PDF).
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp113_common import (
    ALL_SEQS,
    COLMAP_PAIR_ID_DIV,
    MIN_GRAZING_COS,
    decode_pair_id,
    qvec_to_rotmat,
    reconstruct_legacy_dt_fids,
)
from exp113_agent_e_eval_tests import (
    PART_A_FILES,
    PART_B_FILES,
    PART_C_FILES,
    bootstrap_mean_ci,
    holm_adjust,
    integrate_all,
    leave_one_sequence_out,
    macro_micro_stats,
    paired_comparison,
    wilcoxon_paired_p,
)


# ---------------------------------------------------------------------------
# Reference Analytic Ray-Plane Transfer & Total Jacobian (Section 9.2 Contract)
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


def _apply_left_perturbation(R_X: np.ndarray, t_X: np.ndarray, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """p_C = R_X p_L + t_X with left-perturbation R' = exp([xi_r]_x) R_X, t' = t_X + xi_t."""
    dR = Rotation.from_rotvec(np.asarray(xi[:3], dtype=np.float64)).as_matrix()
    return dR @ R_X, t_X + np.asarray(xi[3:6], dtype=np.float64)


def _ref_transfer_and_jacobian(
    u_i: np.ndarray,
    u_j: np.ndarray,
    K: np.ndarray,
    n_L: np.ndarray,
    b_L: float,
    R_ji: np.ndarray,
    t_ji: np.ndarray,
    R_X: np.ndarray,
    t_X: np.ndarray,
    *,
    min_grazing_cos: float = MIN_GRAZING_COS,
) -> dict[str, Any]:
    """Exact analytic ray-plane transfer and total Jacobian dr/dxi (2x6).

    Convention:
      p_C = R_X p_L + t_X
      R' = exp([xi_r]_x) R_X,  t' = t_X + xi_t,  xi = [xi_r, xi_t] in R^6
      Plane in LiDAR frame i: n_L^T p_{L_i} + b_L = 0
      Relative LiDAR motion i -> j: p_{L_j} = R_ji p_{L_i} + t_ji
    """
    n = np.asarray(n_L, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    n = n / n_norm
    b = float(b_L) / n_norm

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    v_i = np.array([(u_i[0] - cx) / fx, (u_i[1] - cy) / fy, 1.0], dtype=np.float64)
    v_i_hat = v_i / np.linalg.norm(v_i)

    # Camera origin and ray direction in LiDAR frame i
    o_L = -R_X.T @ t_X
    d_L = R_X.T @ v_i
    denom = float(n @ d_L)
    grazing_cos = abs(float(n @ (R_X.T @ v_i_hat)))
    is_grazing_p4 = grazing_cos < min_grazing_cos

    lam = -(float(n @ o_L) + b) / denom
    P_L = o_L + lam * d_L

    P_Lj = R_ji @ P_L + t_ji
    P_Cj = R_X @ P_Lj + t_X
    X, Y, Z = float(P_Cj[0]), float(P_Cj[1]), float(P_Cj[2])
    u_hat = np.array([fx * (X / Z) + cx, fy * (Y / Z) + cy], dtype=np.float64)
    r = u_hat - np.asarray(u_j, dtype=np.float64)

    # Total derivative of P_L wrt xi = [xi_r, xi_t]
    # delta o_L + lam * delta d_L = R_X^T ( [R_X P_L]_x xi_r - xi_t )
    M_src = np.hstack((_skew(R_X @ P_L), -np.eye(3, dtype=np.float64)))  # 3x6
    d_o_plus_lam_d = R_X.T @ M_src
    proj_plane = np.eye(3, dtype=np.float64) - np.outer(d_L, n) / denom
    dP_L_dxi = proj_plane @ d_o_plus_lam_d  # 3x6

    # Explicit + implicit derivative of P_Cj wrt xi
    dP_Cj_explicit = np.hstack((-_skew(R_X @ P_Lj), np.eye(3, dtype=np.float64)))  # 3x6
    dP_Cj_dxi = dP_Cj_explicit + (R_X @ R_ji) @ dP_L_dxi  # 3x6

    # Projection Jacobian 2x3
    J_proj = np.array(
        [
            [fx / Z, 0.0, -fx * X / (Z * Z)],
            [0.0, fy / Z, -fy * Y / (Z * Z)],
        ],
        dtype=np.float64,
    )
    J_total = J_proj @ dP_Cj_dxi  # 2x6

    return {
        "lam": float(lam),
        "P_L": P_L,
        "P_Cj": P_Cj,
        "u_hat": u_hat,
        "r": r,
        "J_total": J_total,
        "J_info": J_total.T @ J_total,
        "dP_L_dxi": dP_L_dxi,
        "grazing_cos": grazing_cos,
        "is_grazing_p4": bool(is_grazing_p4),
    }


def _central_fd_jacobian(
    u_i: np.ndarray,
    u_j: np.ndarray,
    K: np.ndarray,
    n_L: np.ndarray,
    b_L: float,
    R_ji: np.ndarray,
    t_ji: np.ndarray,
    R_X: np.ndarray,
    t_X: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    J_fd = np.zeros((2, 6), dtype=np.float64)
    for k in range(6):
        xi_p = np.zeros(6, dtype=np.float64)
        xi_m = np.zeros(6, dtype=np.float64)
        xi_p[k] = eps
        xi_m[k] = -eps
        Rp, tp = _apply_left_perturbation(R_X, t_X, xi_p)
        Rm, tm = _apply_left_perturbation(R_X, t_X, xi_m)
        rp = _ref_transfer_and_jacobian(u_i, u_j, K, n_L, b_L, R_ji, t_ji, Rp, tp)["r"]
        rm = _ref_transfer_and_jacobian(u_i, u_j, K, n_L, b_L, R_ji, t_ji, Rm, tm)["r"]
        J_fd[:, k] = (rp - rm) / (2.0 * eps)
    return J_fd


def _base_camera_scene() -> dict[str, Any]:
    """Deterministic KITTI-like camera-LiDAR synthetic scene."""
    K = np.array(
        [
            [718.856, 0.0, 607.1928],
            [0.0, 718.856, 185.2157],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Typical KITTI LiDAR -> Camera rotation + small perturbation
    R_base = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    R_X = Rotation.from_rotvec(np.array([0.02, -0.015, 0.01])).as_matrix() @ R_base
    t_X = np.array([-0.06, -0.08, -0.27], dtype=np.float64)
    # Ground-like tilted plane in LiDAR frame i: z + 0.05*x + 1.65 = 0
    n_L = np.array([0.05, -0.03, 1.0], dtype=np.float64)
    n_L /= np.linalg.norm(n_L)
    b_L = 1.65
    # Choose pixel looking forward-down onto the plane
    u_i = np.array([690.0, 295.0], dtype=np.float64)
    return {"K": K, "R_X": R_X, "t_X": t_X, "n_L": n_L, "b_L": b_L, "u_i": u_i}


def _try_import_sibling(module_name: str):
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Section 9.2: All 10 Synthetic Limiting Cases (Reference Analytic Contract)
# ---------------------------------------------------------------------------
class TestSection92SyntheticLimitingCases:
    def test_case01_same_frame_zero_residual_and_zero_jacobian(self) -> None:
        sc = _base_camera_scene()
        out = _ref_transfer_and_jacobian(
            sc["u_i"], sc["u_i"], sc["K"], sc["n_L"], sc["b_L"],
            np.eye(3), np.zeros(3), sc["R_X"], sc["t_X"],
        )
        assert np.max(np.abs(out["r"])) < 1e-10
        assert np.max(np.abs(out["J_total"])) < 1e-10
        J_fd = _central_fd_jacobian(
            sc["u_i"], sc["u_i"], sc["K"], sc["n_L"], sc["b_L"],
            np.eye(3), np.zeros(3), sc["R_X"], sc["t_X"],
            eps=1e-5,
        )
        # Pixel coordinates ~300 px -> float64 roundoff / (2e-5) is ~3e-9.
        assert np.max(np.abs(J_fd)) < 1e-8

    def test_case02_identity_motion_same_ray_zero_information(self) -> None:
        sc = _base_camera_scene()
        out = _ref_transfer_and_jacobian(
            sc["u_i"], sc["u_i"], sc["K"], sc["n_L"], sc["b_L"],
            np.eye(3), np.zeros(3), sc["R_X"], sc["t_X"],
        )
        assert np.linalg.norm(out["r"]) < 1e-12
        assert np.max(np.abs(out["J_info"])) < 1e-20

    def test_case03_pure_translation_matches_central_fd(self) -> None:
        sc = _base_camera_scene()
        R_ji = np.eye(3, dtype=np.float64)
        t_ji = np.array([-2.5, 0.3, -0.1], dtype=np.float64)
        u_j = sc["u_i"] + np.array([12.0, -4.0])
        out = _ref_transfer_and_jacobian(
            sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"],
        )
        J_fd = _central_fd_jacobian(
            sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"],
        )
        assert np.linalg.norm(out["J_total"][:, 3:]) > 1e-3
        assert np.max(np.abs(out["J_total"] - J_fd)) < 1e-6

    def test_case04_pure_rotation_matches_central_fd(self) -> None:
        sc = _base_camera_scene()
        R_ji = Rotation.from_euler("xyz", [2.0, -3.5, 8.0], degrees=True).as_matrix()
        t_ji = np.zeros(3, dtype=np.float64)
        u_j = sc["u_i"] + np.array([-20.0, 6.0])
        out = _ref_transfer_and_jacobian(
            sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"],
        )
        J_fd = _central_fd_jacobian(
            sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"],
        )
        assert np.linalg.norm(out["J_total"][:, :3]) > 1.0
        assert np.max(np.abs(out["J_total"] - J_fd)) < 1e-6

    def test_case05_low_parallax_has_small_translation_sensitivity(self) -> None:
        sc = _base_camera_scene()
        R_ji = np.eye(3, dtype=np.float64)
        out_low = _ref_transfer_and_jacobian(
            sc["u_i"], sc["u_i"], sc["K"], sc["n_L"], sc["b_L"],
            R_ji, np.array([-0.02, 0.0, 0.0]), sc["R_X"], sc["t_X"],
        )
        out_norm = _ref_transfer_and_jacobian(
            sc["u_i"], sc["u_i"], sc["K"], sc["n_L"], sc["b_L"],
            R_ji, np.array([-3.0, 0.2, 0.0]), sc["R_X"], sc["t_X"],
        )
        s_low = float(np.linalg.norm(out_low["J_total"][:, 3:]))
        s_norm = float(np.linalg.norm(out_norm["J_total"][:, 3:]))
        assert s_low < 0.05 * s_norm

    def test_case06_near_parallel_grazing_blowup_and_p4_flag(self) -> None:
        sc = _base_camera_scene()
        # Construct a ray almost parallel to the plane z + 1.65 = 0
        n_flat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        b_flat = 1.65
        R_X = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        t_X = np.array([0.0, -0.05, -0.2], dtype=np.float64)
        # Pixel just below horizon => very small |n·d_L|
        u_grazing = np.array([sc["K"][0, 2], sc["K"][1, 2] + 15.0], dtype=np.float64)
        u_steep = np.array([sc["K"][0, 2], sc["K"][1, 2] + 250.0], dtype=np.float64)
        R_ji = np.eye(3)
        t_ji = np.array([-2.0, 0.0, 0.0])

        out_g = _ref_transfer_and_jacobian(u_grazing, u_grazing, sc["K"], n_flat, b_flat, R_ji, t_ji, R_X, t_X)
        out_s = _ref_transfer_and_jacobian(u_steep, u_steep, sc["K"], n_flat, b_flat, R_ji, t_ji, R_X, t_X)
        assert out_g["is_grazing_p4"] is True
        assert out_s["is_grazing_p4"] is False
        assert out_g["grazing_cos"] < MIN_GRAZING_COS
        assert float(np.linalg.norm(out_g["dP_L_dxi"])) > 50.0 * float(np.linalg.norm(out_s["dP_L_dxi"]))

    def test_case07_plane_normal_sign_flip_invariance(self) -> None:
        sc = _base_camera_scene()
        R_ji = Rotation.from_euler("xyz", [1.0, -2.0, 4.0], degrees=True).as_matrix()
        t_ji = np.array([-2.2, 0.4, -0.05], dtype=np.float64)
        u_j = sc["u_i"] + np.array([5.0, -2.0])
        a = _ref_transfer_and_jacobian(sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"])
        b = _ref_transfer_and_jacobian(sc["u_i"], u_j, sc["K"], -sc["n_L"], -sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"])
        assert math.isclose(a["lam"], b["lam"], rel_tol=1e-12, abs_tol=1e-12)
        assert np.allclose(a["P_L"], b["P_L"], atol=1e-12)
        assert np.allclose(a["r"], b["r"], atol=1e-12)
        assert np.allclose(a["J_total"], b["J_total"], atol=1e-11)

    def test_case08_coordinate_frame_rigid_transform_invariance(self) -> None:
        sc = _base_camera_scene()
        R_ji = Rotation.from_euler("xyz", [1.5, -1.0, 5.0], degrees=True).as_matrix()
        t_ji = np.array([-2.8, 0.35, 0.1], dtype=np.float64)
        u_j = sc["u_i"] + np.array([8.0, -3.0])
        base = _ref_transfer_and_jacobian(sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"])

        # Apply arbitrary rigid transform G = (R_g, t_g) to LiDAR frame: p' = R_g p + t_g
        R_g = Rotation.from_euler("xyz", [17.0, -23.0, 41.0], degrees=True).as_matrix()
        t_g = np.array([12.3, -4.5, 7.8], dtype=np.float64)
        # Plane: n'^T p' + b' = 0 where n' = R_g n, b' = b - n'^T t_g
        n_p = R_g @ sc["n_L"]
        b_p = sc["b_L"] - float(n_p @ t_g)
        # Extrinsics: p_C = R_X (R_g^T (p' - t_g)) + t_X
        R_Xp = sc["R_X"] @ R_g.T
        t_Xp = sc["t_X"] - R_Xp @ t_g
        # Relative motion: p_j' = R_g (R_ji R_g^T (p_i' - t_g) + t_ji) + t_g
        R_jip = R_g @ R_ji @ R_g.T
        t_jip = R_g @ t_ji + t_g - R_jip @ t_g

        moved = _ref_transfer_and_jacobian(u_i=sc["u_i"], u_j=u_j, K=sc["K"], n_L=n_p, b_L=b_p, R_ji=R_jip, t_ji=t_jip, R_X=R_Xp, t_X=t_Xp)
        assert math.isclose(base["lam"], moved["lam"], rel_tol=1e-11, abs_tol=1e-11)
        assert np.allclose(moved["P_L"], R_g @ base["P_L"] + t_g, atol=1e-11)
        dist_base = float(sc["n_L"] @ base["P_L"] + sc["b_L"])
        dist_moved = float(n_p @ moved["P_L"] + b_p)
        assert abs(dist_base) < 1e-12
        assert abs(dist_moved) < 1e-12
        assert np.allclose(base["r"], moved["r"], atol=1e-10)

    def test_case09_metric_scale_consistency(self) -> None:
        sc = _base_camera_scene()
        R_ji = Rotation.from_euler("xyz", [-0.8, 1.2, 3.5], degrees=True).as_matrix()
        t_ji = np.array([-2.1, -0.4, 0.08], dtype=np.float64)
        u_j = sc["u_i"] + np.array([7.0, 2.5])
        s = 3.7

        a = _ref_transfer_and_jacobian(sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"])
        b = _ref_transfer_and_jacobian(
            sc["u_i"], u_j, sc["K"], sc["n_L"], s * sc["b_L"], R_ji, s * t_ji, sc["R_X"], s * sc["t_X"],
        )
        assert math.isclose(b["lam"], s * a["lam"], rel_tol=1e-12)
        assert np.allclose(b["P_L"], s * a["P_L"], atol=1e-11)
        assert np.allclose(b["P_Cj"], s * a["P_Cj"], atol=1e-11)
        assert np.allclose(b["r"], a["r"], atol=1e-11)

    def test_case10_extrinsic_convention_left_perturbation_fd(self) -> None:
        sc = _base_camera_scene()
        R_ji = Rotation.from_euler("xyz", [2.5, -1.7, 6.2], degrees=True).as_matrix()
        t_ji = np.array([-3.2, 0.85, -0.15], dtype=np.float64)
        u_j = sc["u_i"] + np.array([-9.0, 4.5])
        # Verify p_C = R_X p_L + t_X directly
        out = _ref_transfer_and_jacobian(sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"])
        P_Cj_check = sc["R_X"] @ (R_ji @ out["P_L"] + t_ji) + sc["t_X"]
        assert np.allclose(out["P_Cj"], P_Cj_check, atol=1e-12)

        J_fd = _central_fd_jacobian(sc["u_i"], u_j, sc["K"], sc["n_L"], sc["b_L"], R_ji, t_ji, sc["R_X"], sc["t_X"])
        max_abs_err = float(np.max(np.abs(out["J_total"] - J_fd)))
        assert max_abs_err < 1e-6


# ---------------------------------------------------------------------------
# Graceful Sibling Module Integration Hooks (Agent B & Agent C)
# ---------------------------------------------------------------------------
def test_sibling_agent_b_plane_geom_optional() -> None:
    mod_b = _try_import_sibling("exp113_agent_b_plane_geom")
    if mod_b is None:
        pytest.skip("exp113_agent_b_plane_geom not yet available (sibling finishing)")
    # Check module imports cleanly and exposes callable plane geometry primitive(s)
    callables = [k for k, v in vars(mod_b).items() if callable(v) and not k.startswith("_")]
    assert len(callables) > 0, "exp113_agent_b_plane_geom has no public callables"


def test_sibling_agent_c_multiview_info_optional() -> None:
    mod_c = _try_import_sibling("exp113_agent_c_multiview_info")
    if mod_c is None:
        pytest.skip("exp113_agent_c_multiview_info not yet available (sibling finishing)")
    callables = [k for k, v in vars(mod_c).items() if callable(v) and not k.startswith("_")]
    assert len(callables) > 0, "exp113_agent_c_multiview_info has no public callables"


# ---------------------------------------------------------------------------
# COLMAP & DT Sampling Helpers
# ---------------------------------------------------------------------------
class TestCommonHelpers:
    def test_decode_pair_id_roundtrip(self) -> None:
        cases = [(1, 2), (1, 100), (42, 43), (1234, 5678), (0, 99999), (4540, 4541)]
        for i1, i2 in cases:
            pid = i1 * COLMAP_PAIR_ID_DIV + i2
            r1, r2 = decode_pair_id(pid)
            assert (r1, r2) == (i1, i2)

    def test_qvec_to_rotmat_orthogonality_and_det(self) -> None:
        rng = np.random.default_rng(113)
        for _ in range(25):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            R = qvec_to_rotmat(q)
            assert R.shape == (3, 3)
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
            assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)

    def test_reconstruct_legacy_dt_fids_exactness(self) -> None:
        # Normal sequence
        fids_24 = reconstruct_legacy_dt_fids(1000, 24)
        expected = sorted(set(np.linspace(15, 985, 24).round().astype(int).tolist()))
        assert fids_24 == expected
        assert len(fids_24) == 24
        assert fids_24 == sorted(set(fids_24))

        # Short sequence edge case
        fids_short = reconstruct_legacy_dt_fids(30, 24)
        f_start = min(15, 30 // 10)
        f_end = max(f_start + 1, 30 - 15)
        n_k = min(24, f_end - f_start)
        assert fids_short == sorted(set(np.linspace(f_start, f_end, n_k).round().astype(int).tolist()))

    def test_nested_subset_monotonicity(self) -> None:
        # Construct deterministic nested schedule F24 ⊂ F96_nested ⊂ FALL
        f_all = reconstruct_legacy_dt_fids(1000, 970)
        f_24 = set(reconstruct_legacy_dt_fids(1000, 24))
        pool_rem = sorted(set(f_all) - f_24)
        need_96 = 96 - len(f_24)
        idx_96 = np.linspace(0, len(pool_rem) - 1, need_96).round().astype(int)
        f_96_nested = f_24 | {pool_rem[i] for i in idx_96}
        assert f_24.issubset(f_96_nested)
        assert f_96_nested.issubset(set(f_all))
        assert len(f_24) < len(f_96_nested) < len(f_all)


# ---------------------------------------------------------------------------
# Statistics Engine Tests
# ---------------------------------------------------------------------------
class TestStatisticsEngine:
    def test_bootstrap_ci_deterministic_and_bounds(self) -> None:
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        lo1, hi1 = bootstrap_mean_ci(vals, n_resamples=2000, seed=113)
        lo2, hi2 = bootstrap_mean_ci(vals, n_resamples=2000, seed=113)
        assert lo1 == lo2 and hi1 == hi2
        assert lo1 is not None and hi1 is not None
        assert lo1 <= float(np.mean(vals)) <= hi1
        # Constant vector -> degenerate CI
        c_lo, c_hi = bootstrap_mean_ci([3.5, 3.5, 3.5], n_resamples=500, seed=113)
        assert c_lo == 3.5 and c_hi == 3.5
        # Empty vector -> (None, None)
        assert bootstrap_mean_ci([]) == (None, None)

    def test_wilcoxon_signed_rank(self) -> None:
        # All negative strongly different from 0 -> small p
        p_sig = wilcoxon_paired_p([-3.0, -2.5, -4.0, -1.8, -2.2, -3.5, -2.9, -3.1])
        assert p_sig is not None and p_sig < 0.02
        # All zeros -> p == 1.0
        assert wilcoxon_paired_p([0.0, 0.0, 0.0]) == 1.0
        # Empty -> None
        assert wilcoxon_paired_p([]) is None

    def test_holm_correction(self) -> None:
        raw = [0.01, 0.04, 0.03, None, 0.20]
        adj = holm_adjust(raw)
        assert adj[3] is None
        # Sorted valid: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotonic 0.09), 0.20 (*1=0.20)
        assert math.isclose(adj[0], 0.04, abs_tol=1e-12)
        assert math.isclose(adj[2], 0.09, abs_tol=1e-12)
        assert math.isclose(adj[1], 0.09, abs_tol=1e-12)
        assert math.isclose(adj[4], 0.20, abs_tol=1e-12)
        # All capped at <= 1.0
        assert all(p <= 1.0 for p in holm_adjust([0.5, 0.8, 0.9]) if p is not None)

    def test_loso_influence(self) -> None:
        data = {"00": 1.0, "01": 10.0, "02": 1.0, "03": 1.0}
        res = leave_one_sequence_out(data)
        assert res["n_seqs"] == 4
        assert res["most_influential_seq"] == "01"
        assert math.isclose(res["full_mean"], 3.25, abs_tol=1e-12)
        assert math.isclose(res["loso_min_mean"], 1.0, abs_tol=1e-12)
        assert math.isclose(res["loso_max_mean"], 4.0, abs_tol=1e-12)

    def test_paired_comparison_and_macro_micro(self) -> None:
        seq_a = {"00": 2.0, "01": 5.0, "02": 3.0, "03": 4.0}
        seq_b = {"00": 3.0, "01": 5.0, "02": 4.0, "03": 2.0}
        pc = paired_comparison(seq_a, seq_b, lower_is_better=True)
        assert pc["n_pairs"] == 4
        assert pc["improved"] == 2
        assert pc["degraded"] == 1
        assert pc["tied"] == 1

        rows = [
            {"seq": "00", "num": 10, "den": 100},
            {"seq": "01", "num": 900, "den": 1000},
        ]
        mm = macro_micro_stats(rows, "num", "den")
        assert math.isclose(mm["macro_mean"], 0.5, abs_tol=1e-12)
        assert math.isclose(mm["micro_rate"], 910.0 / 1100.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Integrator End-to-End Smoke Test (Synthetic Temp Checkpoints)
# ---------------------------------------------------------------------------
def test_integrator_writes_all_required_files_and_handles_partial(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    (cache / "part_a").mkdir(parents=True)
    (cache / "part_c").mkdir(parents=True)
    # Deliberately omit part_b entirely to test missing-part tolerance

    (cache / "part_a" / "seq_00.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "wall_s": 1.25,
                "peak_rss_mib": 120.0,
                "database_inventory": [{"seq": "00", "n_images": 100, "n_keypoints_total": 50000}],
                "feature_survival": [{"seq": "00", "stage": "all", "n_keypoints": 50000, "n_matched_obs": 10000, "n_verified_obs": 8000, "n_triangulated_obs": 4000, "n_used_in_calib": 500}],
            }
        ),
        encoding="utf-8",
    )
    (cache / "part_c" / "seq_00.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "wall_s": 2.5,
                "peak_rss_mib": 150.0,
                "dt_scaling_per_seq": [
                    {"seq": "00", "budget": "F24", "sampling": "uniform", "outer_iter": 1, "t_cm": 3.0, "r_deg": 0.15, "t_lt_5": 1, "joint_ok": 1},
                    {"seq": "00", "budget": "F48", "sampling": "uniform", "outer_iter": 1, "t_cm": 2.6, "r_deg": 0.12, "t_lt_5": 1, "joint_ok": 1},
                    {"seq": "00", "budget": "F24", "sampling": "uniform", "outer_iter": 2, "t_cm": 2.9, "r_deg": 0.14, "t_lt_5": 1, "joint_ok": 1},
                    {"seq": "00", "budget": "F48", "sampling": "uniform", "outer_iter": 2, "t_cm": 2.4, "r_deg": 0.11, "t_lt_5": 1, "joint_ok": 1},
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = integrate_all(cache_dir=cache, out_dir=out, seqs=("00", "01"))
    assert summary["overall_status"] == "partial"
    assert summary["part_statuses"] == {"part_a": "partial", "part_b": "missing", "part_c": "partial"}

    for fname in PART_A_FILES:
        assert (out / "part_a_sfm_survival" / fname).is_file()
    for fname in PART_B_FILES:
        assert (out / "part_b_plane_recovery" / fname).is_file()
    for fname in PART_C_FILES:
        assert (out / "part_c_dt_scaling" / fname).is_file()
    for fname in ("exp113_summary.json", "runtime_summary.json", "input_manifest.json", "config.json"):
        assert (out / fname).is_file()

    # Guarantee zero PNG/PDF artifacts
    forbidden = list(out.rglob("*.png")) + list(out.rglob("*.pdf"))
    assert forbidden == []
