#!/usr/bin/env python3
"""Unit and real-data parity tests for EXP-111 Agent C (crossover & basin audit)."""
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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import get_matcher_registry
from exp111_common import compute_coarse_linear_system, compute_coarse_matrices, load_exp111_bundle
from exp111_crossover_and_basin import (
    REF_K00_DTZ_CM,
    REF_K00_NFEV,
    REF_K00_TZ_ERR_CM,
    REF_K33_DTZ_CM,
    REF_K33_NFEV,
    REF_K33_TZ_ERR_CM,
    apply_perp_gate_only,
    compute_gn_step_comparison,
    copy_correspondence,
    decompose_plane_groups,
    find_group_1d_tz_min,
    make_tz_swapped_pose,
    run_crossover_and_tz_swap,
    solve_fixed_corr_step,
)


def _make_synthetic_corr(n: int = 120, seed: int = 42, rank_deficient_z: bool = False) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    P_c = rng.uniform(-5.0, 5.0, size=(n, 3))
    N_p = np.zeros((n, 3), dtype=np.float64)
    G_id = np.zeros(n, dtype=np.int64)
    cid = np.zeros(n, dtype=np.int64)

    for i in range(n):
        if rank_deficient_z:
            grp = 1 if i % 2 == 0 else 2
        else:
            grp = i % 3
        G_id[i] = grp
        cid[i] = grp * 10 + (i % 4)
        if grp == 0:
            v = np.array([rng.normal(0, 0.05), rng.normal(0, 0.05), 1.0])
        elif grp == 1:
            v = np.array([1.0, rng.normal(0, 0.05), 0.0 if rank_deficient_z else rng.normal(0, 0.05)])
        else:
            v = np.array([rng.normal(0, 0.05), 1.0, 0.0 if rank_deficient_z else rng.normal(0, 0.05)])
        N_p[i] = v / np.linalg.norm(v)

    R_true = Rotation.from_euler("xyz", [2.0, -3.0, 5.0], degrees=True).as_matrix()
    t_true = np.array([0.12, -0.08, 0.25], dtype=np.float64)
    noise = rng.normal(0.0, 0.15, size=n)
    C_p = (P_c - t_true) @ R_true - noise[:, None] * N_p

    corr = {
        "n_total": n,
        "it": 1,
        "stage": "Coarse_it1",
        "is_fine": False,
        "rad": 2.2,
        "mp_g": 1.0,
        "mp_w": 1.2,
        "matcher": "SYNTH",
        "P_c": P_c,
        "C_p": C_p,
        "N_p": N_p,
        "G_id": G_id,
        "cid": cid,
        "pid": np.arange(1000, 1000 + n, dtype=np.int64),
        "win_idx": np.zeros(n, dtype=np.int64),
        "pln_idx": np.arange(n, dtype=np.int64),
        "sel_pts": np.arange(n, dtype=np.int64),
        "anchor_frame": np.zeros(n, dtype=np.int64),
    }
    X_init = np.eye(4, dtype=np.float64)
    X_init[:3, :3] = R_true
    X_init[:3, 3] = t_true + np.array([0.05, -0.04, 0.10])
    return corr, X_init


def test_crossover_input_isolation() -> None:
    corr, X_init = _make_synthetic_corr(n=90, seed=7)
    corr_orig = copy_correspondence(corr)
    X_orig = X_init.copy()

    # Run solver on a copy and also mutate X afterward
    X_mut = X_init.copy()
    step = solve_fixed_corr_step(X_mut, corr, loss_name="cauchy", f_scale=0.10, is_fine=False)
    X_mut[:3, 3] += 99.0
    X_mut[:3, :3] = np.eye(3)

    # Original X_init and corr must be completely untouched
    assert np.array_equal(X_init, X_orig)
    for key in ("P_c", "C_p", "N_p", "G_id", "cid", "pid", "win_idx", "pln_idx"):
        assert np.array_equal(corr[key], corr_orig[key])

    # Mutating a copied correspondence must never mutate the original
    corr_copy = copy_correspondence(corr)
    corr_copy["P_c"][0, 0] += 1234.5
    corr_copy["pid"][0] = -999
    assert np.array_equal(corr["P_c"], corr_orig["P_c"])
    assert np.array_equal(corr["pid"], corr_orig["pid"])

    # step["X_before"] must equal X_orig and not alias X_mut
    assert np.array_equal(step["X_before"], X_orig)
    assert step["opt_ok"] is True


def test_tz_only_swap_exactness() -> None:
    rng = np.random.default_rng(123)
    X0 = np.eye(4, dtype=np.float64)
    X0[:3, :3] = Rotation.from_euler("xyz", [1.5, -2.2, 4.7], degrees=True).as_matrix()
    X0[:3, 3] = rng.normal(size=3)

    X3 = np.eye(4, dtype=np.float64)
    X3[:3, :3] = Rotation.from_euler("xyz", [-0.5, 1.1, -3.3], degrees=True).as_matrix()
    X3[:3, 3] = X0[:3, 3] + np.array([0.005, -0.003, 0.0018])

    X0_tz3 = make_tz_swapped_pose(X0, X3)
    X3_tz0 = make_tz_swapped_pose(X3, X0)

    # tx, ty, and R unchanged to < 1e-15; tz swapped exactly
    assert np.max(np.abs(X0_tz3[:3, :3] - X0[:3, :3])) < 1e-15
    assert np.max(np.abs(X0_tz3[:2, 3] - X0[:2, 3])) < 1e-15
    assert abs(X0_tz3[2, 3] - X3[2, 3]) < 1e-15

    assert np.max(np.abs(X3_tz0[:3, :3] - X3[:3, :3])) < 1e-15
    assert np.max(np.abs(X3_tz0[:2, 3] - X3[:2, 3])) < 1e-15
    assert abs(X3_tz0[2, 3] - X0[2, 3]) < 1e-15


@pytest.mark.parametrize("loss_name,f_scale", [("cauchy", 0.10), ("huber", 0.10), ("soft_l1", 0.10), ("linear", 1.0)])
def test_gn_closed_form_parity_full_and_subspace(loss_name: str, f_scale: float) -> None:
    # Full 3D observable case
    corr, X_init = _make_synthetic_corr(n=120, seed=11, rank_deficient_z=False)
    R0 = X_init[:3, :3]
    t0 = X_init[:3, 3]
    A, b = compute_coarse_linear_system(corr["P_c"], corr["C_p"], corr["N_p"], R0)
    mats = compute_coarse_matrices(A, b, t0, loss_name, f_scale=f_scale)
    V_full = np.eye(3, dtype=np.float64)
    gn = compute_gn_step_comparison(A, b, t0, t0 + 0.01, V_full, corr["cid"], loss_name=loss_name, f_scale=f_scale)
    res_vec = mats["H_irls"] @ gn["dt_gn"] + mats["grad"]
    assert np.linalg.norm(res_vec) < 1e-11
    assert gn["gn_sub_residual"] < 1e-11

    # Rank-deficient 2D observable subspace (wall normals only in xy, R=I)
    corr_2d, X_2d = _make_synthetic_corr(n=120, seed=19, rank_deficient_z=True)
    X_2d[:3, :3] = np.eye(3, dtype=np.float64)
    R_2d = X_2d[:3, :3]
    t_2d = X_2d[:3, 3]
    A2, b2 = compute_coarse_linear_system(corr_2d["P_c"], corr_2d["C_p"], corr_2d["N_p"], R_2d)
    m2 = compute_coarse_matrices(A2, b2, t_2d, loss_name, f_scale=f_scale)
    V_xy = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    gn2 = compute_gn_step_comparison(A2, b2, t_2d, t_2d + np.array([0.01, 0.01, 0.0]), V_xy, corr_2d["cid"], loss_name=loss_name, f_scale=f_scale)
    # H_IRLS @ dt_GN == -g on observable subspace V_xy
    sub_err = V_xy.T @ (m2["H_irls"] @ gn2["dt_gn"] + m2["grad"])
    assert np.linalg.norm(sub_err) < 1e-11
    assert abs(gn2["dt_gn"][2]) < 1e-14


@pytest.mark.parametrize("loss_name,f_scale", [("cauchy", 0.10), ("huber", 0.10), ("soft_l1", 0.10), ("linear", 1.0)])
def test_exact_group_additivity(loss_name: str, f_scale: float) -> None:
    corr, X_init = _make_synthetic_corr(n=150, seed=29)
    legacy_pids = {
        "legacy_cid7": set(corr["pid"][:20].tolist()),
        "legacy_cid63": set(corr["pid"][20:35].tolist()),
    }
    rows = decompose_plane_groups(
        corr,
        X_init,
        seq="SY",
        cond="SYNTH",
        matcher_name="SYNTH",
        it=1,
        loss_method="TEST",
        loss_name=loss_name,
        f_scale=f_scale,
        state_label="X_before",
        legacy_pid_sets=legacy_pids,
        top_k_clusters=5,
        compute_1d_min=True,
    )
    part_rows = [r for r in rows if r["group_kind"] == "partition"]
    total_row = [r for r in rows if r["group_kind"] == "total"][0]
    assert len(part_rows) == 3

    for col in ("cost", "grad_z", "H_exact_zz", "H_irls_zz", "w_sum"):
        s = sum(float(r[col]) for r in part_rows)
        t = float(total_row[col])
        assert abs(s - t) <= max(1e-12, 1e-12 * max(1.0, abs(t))), f"{col}: {s} vs {t}"

    assert sum(int(r["n_res"]) for r in part_rows) == int(total_row["n_res"])


def test_perp_gate_only_and_1d_min() -> None:
    corr, X_init = _make_synthetic_corr(n=60, seed=31)
    gated = apply_perp_gate_only(corr, X_init, mp_g=0.10, mp_w=0.10)
    assert gated["n_total"] <= corr["n_total"]
    R0 = X_init[:3, :3]
    t0 = X_init[:3, 3]
    if gated["n_total"] > 0:
        r = np.einsum("ij,ij->i", (gated["P_c"] - t0) @ R0 - gated["C_p"], gated["N_p"])
        assert np.all(np.abs(r) <= 0.10 + 1e-12)

    # 1D tz argmin sanity check: single exact shifted residual r = 0.25 - tz -> argmin at +25 cm
    r0 = np.full(10, 0.25, dtype=np.float64)
    a_z = np.full(10, -1.0, dtype=np.float64)
    res = find_group_1d_tz_min(r0, a_z, "cauchy", 0.10, half_width_m=1.0)
    assert abs(res["pref_dtz_cm"] - 25.0) < 1e-3
    assert res["min_cost"] < 1e-10


def test_real_data_seq04_k00_k33_exp110_replay() -> None:
    bundle_m0 = load_exp111_bundle("04", "E2_PGO_WIN", "M0_LEGACY", attach_dt=False)
    bundle_m3 = load_exp111_bundle("04", "E2_PGO_WIN", "M3_FINITE_PATCH", attach_dt=False)
    reg = get_matcher_registry()
    rows, meta = run_crossover_and_tz_swap(
        bundle_m0,
        bundle_m3,
        bundle_e3_m0=None,
        tz_swap_all_losses=False,
        matcher_registry=reg,
    )
    chk = meta["exp110_replay_check"]
    assert chk["k00_pass"], f"K00 mismatch: {chk['k00_got']} vs {chk['k00_ref']}"
    assert chk["k33_pass"], f"K33 mismatch: {chk['k33_got']} vs {chk['k33_ref']}"
    assert abs(chk["k00_got"]["dtz_step_cm"] - REF_K00_DTZ_CM) < 0.01
    assert abs(chk["k00_got"]["gt_tz_cm"] - REF_K00_TZ_ERR_CM) < 0.01
    assert chk["k00_got"]["nfev"] == REF_K00_NFEV
    assert abs(chk["k33_got"]["dtz_step_cm"] - REF_K33_DTZ_CM) < 0.01
    assert abs(chk["k33_got"]["gt_tz_cm"] - REF_K33_TZ_ERR_CM) < 0.01
    assert chk["k33_got"]["nfev"] == REF_K33_NFEV
    assert meta["rotation_controlled"] is True
    assert abs(meta["dR_init_X0_vs_X3_deg"]) < 1e-10
    assert len(rows) >= 24  # 4 cells * 5 losses + 4 tz_swap rows
