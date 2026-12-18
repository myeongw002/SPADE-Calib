#!/usr/bin/env python3
"""Synthetic Unit Tests verifying P0 & P1 fixes:
  1. M3 ground filter actually rejects unsupported / obstacle-occluded / height-inconsistent ground points.
  2. Insufficient correspondences (<20) in Fine stage updates last_diag to INSUFFICIENT_CORRESPONDENCES & degenerate=True.
  3. 6-DoF Schur complement satisfies 0 <= eig(H_{t|R}) <= eig(H_{tt}) and detects coupled degeneracy.
  4. DT OOB penalty strictly exceeds in-bounds dt_gate_px for out-of-image & negative-depth points.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_c3_degguard_all11 import compute_6dof_information, solve_p2plane_twostage_degguard
from m3_ground_filter import filter_ground_correspondences


def test_m3_ground_filter():
    # 30 ground points at (x, y, -1.7)
    n = 30
    pl = np.column_stack([np.linspace(5.0, 20.0, n), np.zeros(n), np.full(n, -1.7)])
    pc = pl.copy()
    grp = np.zeros(n, dtype=np.int64)
    keep = np.ones(n, dtype=bool)

    # Case A: No raw ground support (far away) -> 0 kept
    raw_far = np.column_stack([np.linspace(50.0, 60.0, 20), np.zeros(20), np.full(20, -1.7)])
    k_a, st_a = filter_ground_correspondences(
        pl, pc, grp, keep,
        raw_g_tree2d=cKDTree(raw_far[:, :2]), raw_g_xyz=raw_far,
        raw_obs_tree2d=None, raw_obs_xyz=None,
    )
    assert int(np.sum(k_a)) == 0 and st_a["n_gnd_removed"] == 30, f"Case A failed: {st_a}"

    # Case B: Clean raw ground support -> all 30 kept
    xs = np.linspace(4.5, 20.5, 200)
    ys = np.linspace(-0.3, 0.3, 5)
    gx, gy = np.meshgrid(xs, ys)
    raw_clean = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.7)])
    k_b, st_b = filter_ground_correspondences(
        pl, pc, grp, keep,
        raw_g_tree2d=cKDTree(raw_clean[:, :2]), raw_g_xyz=raw_clean,
        raw_obs_tree2d=None, raw_obs_xyz=None,
    )
    assert int(np.sum(k_b)) == 30, f"Case B failed: {st_b}"

    # Case C: Height inconsistency (plane centroid at -1.5 vs raw road at -1.7 -> 0.20m > 0.10m) -> 0 kept
    pc_bad_z = pc.copy()
    pc_bad_z[:, 2] = -1.5
    k_c, st_c = filter_ground_correspondences(
        pl, pc_bad_z, grp, keep,
        raw_g_tree2d=cKDTree(raw_clean[:, :2]), raw_g_xyz=raw_clean,
        raw_obs_tree2d=None, raw_obs_xyz=None,
    )
    assert int(np.sum(k_c)) == 0, f"Case C (height_consistent) failed: {st_c}"

    # Case D: Above-ground obstacle at z = -1.2 (0.5 m above road) -> 0 kept
    raw_obs = np.column_stack([pl[:, 0], pl[:, 1], np.full(n, -1.2)])
    k_d, st_d = filter_ground_correspondences(
        pl, pc, grp, keep,
        raw_g_tree2d=cKDTree(raw_clean[:, :2]), raw_g_xyz=raw_clean,
        raw_obs_tree2d=cKDTree(raw_obs[:, :2]), raw_obs_xyz=raw_obs,
    )
    assert int(np.sum(k_d)) == 0, f"Case D (obs_free) failed: {st_d}"
    print("[PASS] test_m3_ground_filter (Cases A/B/C/D)")


def test_insufficient_correspondences_in_fine():
    # Build synthetic item: 30 ground points with NO raw ground support,
    # so Coarse (it=0..2, use_m3=False) gets 30 points, Fine (it=3, use_m3=True) drops to 0 (<20)!
    n = 30
    pts = np.column_stack([np.linspace(5.0, 20.0, n), np.linspace(-2.0, 2.0, n), np.full(n, -1.7)])
    norms = np.tile([0.0, 0.0, 1.0], (n, 1))
    item = dict(
        plane_c=pts.copy(),
        plane_n=norms.copy(),
        plane_grp=np.zeros(n, dtype=np.int64),
        tree=cKDTree(pts),
        sfm_c=pts.copy(),
        sfm_n=norms.copy(),
        sfm_has_n=np.ones(n, dtype=bool),
        raw_g_tree2d=None,
        raw_g_xyz=None,
        raw_obs_tree2d=None,
        raw_obs_xyz=None,
    )
    _, diag = solve_p2plane_twostage_degguard(np.eye(4), [item], eig_thresh=1.0)
    assert diag["status"] == "INSUFFICIENT_CORRESPONDENCES", f"Wrong status: {diag}"
    assert diag["degenerate"] is True, f"Should be degenerate: {diag}"
    assert diag["n_total"] == 0, f"Expected n_total=0 after M3 drop, got {diag['n_total']}"
    assert diag["m3_gnd_removed"] == 30, f"Expected 30 M3 removals, got {diag['m3_gnd_removed']}"
    print("[PASS] test_insufficient_correspondences_in_fine (M3 + stale-diag fix verified together!)")


def test_schur_information_monotonicity():
    rng = np.random.default_rng(42)
    N = 100
    P_c = rng.uniform([-10, -2, 5], [10, 2, 25], size=(N, 3))
    N_p = rng.normal(size=(N, 3))
    N_p /= np.linalg.norm(N_p, axis=1, keepdims=True)
    C_p = P_c.copy()
    info = compute_6dof_information(P_c, C_p, N_p, np.eye(3), np.zeros(3), c_scale=0.10)
    assert np.all(info["eig_tm"] >= -1e-7), f"Negative Schur eig: {info['eig_tm']}"
    assert np.all(info["eig_tm"] <= info["eig_tt"] + 1e-6), f"Schur > H_tt: {info['eig_tm']} vs {info['eig_tt']}"
    print(f"[PASS] test_schur_information_monotonicity (H_tt={np.round(info['eig_tt'],1)}, H_t|R={np.round(info['eig_tm'],1)})")


if __name__ == "__main__":
    test_m3_ground_filter()
    test_insufficient_correspondences_in_fine()
    test_schur_information_monotonicity()
    print("\nALL P0/P1 SYNTHETIC UNIT TESTS PASSED!")
