#!/usr/bin/env python3
"""Tests for SPADE-EXP-110 M0_LEGACY matcher & candidate loss audit (A2/A3)."""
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

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_candidate_audit import (
    audit_window_candidates,
    compute_k_sufficiency_window,
    finalize_audit_row,
    run_candidate_loss_audit,
)
from exp110_common import (
    EXP107_CACHE,
    FINE_START_IT,
    MAX_PERP_GND,
    MAX_PERP_WALL,
    RADII,
    load_sequence_bundle,
    prepare_window_candidates,
)
from exp110_match_legacy import match_window_m0_legacy


def _make_synthetic_item(
    sfm_c: np.ndarray,
    sfm_n: np.ndarray,
    sfm_has_n: np.ndarray,
    plane_c: np.ndarray,
    plane_n: np.ndarray,
    plane_grp: np.ndarray,
) -> dict:
    tree = cKDTree(plane_c) if len(plane_c) > 0 else None
    return {
        "seg": 0,
        "anchor_frame": 0,
        "sfm_c": np.asarray(sfm_c, dtype=np.float64),
        "sfm_pid": np.arange(len(sfm_c), dtype=np.int64) + 100,
        "sfm_n": np.asarray(sfm_n, dtype=np.float64),
        "sfm_has_n": np.asarray(sfm_has_n, dtype=bool),
        "plane_c": np.asarray(plane_c, dtype=np.float64),
        "plane_n": np.asarray(plane_n, dtype=np.float64),
        "plane_grp": np.asarray(plane_grp, dtype=np.int64),
        "tree": tree,
    }


def _check_stats_partition(stats: dict) -> None:
    rc = stats["rejection_counts"]
    assert (
        rc["no_cand_in_radius"]
        + rc["normal_or_ray_fail"]
        + rc["perp_gate_fail"]
        + rc["obs_ray_fail"]
        + rc["m3_ground_filter"]
        + stats["n_final"]
        == stats["n_pts"]
    )
    assert stats["n_pre_m3"] - stats["n_m3_removed"] == stats["n_final"]
    assert rc["m3_ground_filter"] == stats["n_m3_removed"]
    assert rc["obs_ray_fail"] == 0


@pytest.mark.parametrize("seq", ["04", "06"])
def test_m0_legacy_bit_exact_parity_exp107(seq: str) -> None:
    cond = "E2_PGO_WIN"
    npz_path = EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz"
    json_path = EXP107_CACHE / f"diag_seq_{seq}_{cond}.json"
    if not (npz_path.is_file() and json_path.is_file()):
        pytest.skip(f"Missing EXP-107 cache for Seq {seq}")

    bundle = load_sequence_bundle(
        seq,
        cond,
        attach_patches=False,
        attach_obs_rays=False,
        attach_dt=False,
    )
    z_diag = np.load(npz_path)
    j_diag = json.loads(json_path.read_text(encoding="utf-8"))
    meta_by_it = {int(m["iter"]): m for m in j_diag["iter_meta"]}

    for it in (0, 1, 3, 5):
        X_before = np.asarray(z_diag[f"it{it}_X_before"], dtype=np.float64)
        rad = RADII[it]
        mp_g = MAX_PERP_GND[it]
        mp_w = MAX_PERP_WALL[it]
        is_fine = it >= FINE_START_IT
        use_m3 = is_fine

        got_seg, got_anc, got_pid, got_lidx, got_perp = [], [], [], [], []
        tot_m3_rem = 0
        tot_pre_m3 = 0
        tot_final = 0
        tot_valid_any = 0

        for item in bundle["active"]:
            res = match_window_m0_legacy(
                item,
                X_before,
                it=it,
                rad=rad,
                mp_g=mp_g,
                mp_w=mp_w,
                is_fine=is_fine,
                use_m3=use_m3,
            )
            _check_stats_partition(res["stats"])
            nk = len(res["sel_pts"])
            assert np.all(np.isnan(res["patch_dist"]))
            assert np.all(np.isnan(res["hull_dist"]))
            assert np.all(np.isnan(res["obs_ray_score"]))

            tot_m3_rem += res["stats"]["n_m3_removed"]
            tot_pre_m3 += res["stats"]["n_pre_m3"]
            tot_final += res["stats"]["n_final"]
            tot_valid_any += res["stats"]["n_valid_any"]

            if nk > 0:
                got_seg.append(np.full(nk, int(item["seg"]), dtype=np.int64))
                got_anc.append(np.full(nk, int(item["anchor_frame"]), dtype=np.int64))
                got_pid.append(res["sel_pid"])
                got_lidx.append(res["sel_pln"])
                got_perp.append(res["perp_dist"])

        g_seg = np.concatenate(got_seg)
        g_anc = np.concatenate(got_anc)
        g_pid = np.concatenate(got_pid)
        g_lidx = np.concatenate(got_lidx)
        g_perp = np.concatenate(got_perp)

        ref_seg = z_diag[f"it{it}_seg"]
        ref_anc = z_diag[f"it{it}_anc"]
        ref_pid = z_diag[f"it{it}_pid"]
        ref_lidx = z_diag[f"it{it}_lidx"]
        ref_perp = np.abs(z_diag[f"it{it}_r0"])

        assert tot_final == int(meta_by_it[it]["n_total"]) == len(ref_pid)
        assert tot_m3_rem == int(meta_by_it[it]["m3_rem"])
        assert tot_pre_m3 - tot_m3_rem == tot_final
        assert tot_valid_any >= tot_pre_m3

        # Exact identical ordering and (seg, anc, pid, lidx) tuples
        assert np.array_equal(g_seg, ref_seg)
        assert np.array_equal(g_anc, ref_anc)
        assert np.array_equal(g_pid, ref_pid)
        assert np.array_equal(g_lidx, ref_lidx)
        assert np.allclose(g_perp, ref_perp, rtol=0.0, atol=1e-12)


def test_m0_legacy_cand_reuse_identical() -> None:
    X = np.eye(4, dtype=np.float64)
    item = _make_synthetic_item(
        sfm_c=np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        sfm_n=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        sfm_has_n=np.array([True, True]),
        plane_c=np.array([[0.1, 0.0, 0.05], [0.2, 0.0, 0.01]]),
        plane_n=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        plane_grp=np.array([0, 0]),
    )
    cand = prepare_window_candidates(item, X, rad=2.0, mp_g=0.2, mp_w=0.3, is_fine=False)
    r1 = match_window_m0_legacy(item, X, it=0, rad=2.0, mp_g=0.2, mp_w=0.3, is_fine=False, use_m3=False)
    r2 = match_window_m0_legacy(item, X, it=0, rad=2.0, mp_g=0.2, mp_w=0.3, is_fine=False, use_m3=False, cand=cand)
    assert np.array_equal(r1["sel_pts"], r2["sel_pts"])
    assert np.array_equal(r1["sel_pln"], r2["sel_pln"])
    assert np.allclose(r1["perp_dist"], r2["perp_dist"], rtol=0.0, atol=0.0)
    assert r1["stats"] == r2["stats"]


def test_synthetic_candidate_loss_accounting() -> None:
    """Verify exact A2 counts across all 6 point archetypes."""
    X = np.eye(4, dtype=np.float64)
    # Use rad=2.0, mp_g=0.20, mp_w=0.30, is_fine=False (normal cos >= 0.866)
    # Planes placed far apart along x so each SfM point only sees its own cluster.
    plane_c = np.array(
        [
            # Cluster for pt1 (x=10): only wrong normal
            [10.05, 0.0, 0.0],
            # Cluster for pt2 (x=20): first valid (perp=0.10), no alt
            [20.05, 0.0, 0.10],
            # Cluster for pt3 (x=30): first valid (perp=0.15), second valid closer (perp=0.02)
            [30.05, 0.0, 0.15],
            [30.20, 0.0, 0.02],
            # Cluster for pt4 (x=40): first ang_ok FAILS perp (0.50), second valid (0.05) -> RECOVERABLE
            [40.05, 0.0, 0.50],
            [40.60, 0.0, 0.05],
            # Cluster for pt5 (x=50): first ang_ok FAILS perp (0.50), no other valid
            [50.05, 0.0, 0.50],
            [50.20, 0.0, 0.01],  # wrong normal
            # Cluster for pt6 (x=60): closest fails ang_ok, 2nd passes ang_ok & perp
            [60.02, 0.0, 0.00],  # wrong normal
            [60.10, 0.0, 0.05],  # valid (selected as first_k=1)
        ],
        dtype=np.float64,
    )
    plane_n = np.array(
        [
            [1.0, 0.0, 0.0],  # pt1: orthogonal to [0,0,1]
            [0.0, 0.0, 1.0],  # pt2
            [0.0, 0.0, 1.0],  # pt3 c0
            [0.0, 0.0, 1.0],  # pt3 c1
            [0.0, 0.0, 1.0],  # pt4 c0
            [0.0, 0.0, 1.0],  # pt4 c1
            [0.0, 0.0, 1.0],  # pt5 c0
            [1.0, 0.0, 0.0],  # pt5 c1 (bad normal)
            [1.0, 0.0, 0.0],  # pt6 c0 (bad normal)
            [0.0, 0.0, 1.0],  # pt6 c1 (good)
        ],
        dtype=np.float64,
    )
    plane_grp = np.zeros(len(plane_c), dtype=np.int64)  # all ground (mp_g=0.20)

    sfm_c = np.array(
        [
            [0.0, 0.0, 0.0],   # pt0: no candidate in radius
            [10.0, 0.0, 0.0],  # pt1: in radius, fails normal
            [20.0, 0.0, 0.0],  # pt2: first_k passes, no alt
            [30.0, 0.0, 0.0],  # pt3: first_k passes, alt has smaller perp
            [40.0, 0.0, 0.0],  # pt4: first_k rejected, other valid (recoverable!)
            [50.0, 0.0, 0.0],  # pt5: first_k rejected, no other valid
            [60.0, 0.0, 0.0],  # pt6: closest fails ang_ok, first_k=1 passes
        ],
        dtype=np.float64,
    )
    sfm_n = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(sfm_c), 1))
    sfm_has_n = np.ones(len(sfm_c), dtype=bool)
    item = _make_synthetic_item(sfm_c, sfm_n, sfm_has_n, plane_c, plane_n, plane_grp)

    cand = prepare_window_candidates(item, X, rad=2.0, mp_g=0.20, mp_w=0.30, is_fine=False)
    m0 = match_window_m0_legacy(item, X, it=0, rad=2.0, mp_g=0.20, mp_w=0.30, is_fine=False, use_m3=False, cand=cand)
    _check_stats_partition(m0["stats"])

    wc = audit_window_candidates(cand, m0)
    row = finalize_audit_row("SYN", "E2_PGO_WIN", 0, wc)

    assert row["total_sfm_pts"] == 7
    assert row["n_in_radius"] == 6
    assert row["n_normal_ray_pass"] == 5
    assert row["n_first_selected"] == 5
    assert row["n_first_perp_rejected"] == 2  # pt4, pt5
    assert row["n_first_rejected_but_other_valid"] == 1  # pt4
    assert row["n_first_rejected_no_other_valid"] == 1  # pt5
    assert row["n_alt_smaller_perp"] == 2  # pt3 (0.02 < 0.15) and pt4 (0.05 < 0.50)
    assert row["n_pre_m3"] == 3  # pt2, pt3, pt6
    assert row["n_final_residuals"] == 3
    assert row["n_m3_removed"] == 0
    assert row["n_valid_any"] == row["n_pre_m3"] + row["n_first_rejected_but_other_valid"]
    assert np.isclose(row["recoverable_rate"], 0.5)
    assert np.isclose(row["recoverable_frac_of_total"], 1.0 / 7.0)
    assert np.isclose(row["alt_smaller_perp_frac"], 2.0 / 5.0)


@pytest.mark.parametrize("n_pts,n_planes", [(0, 0), (5, 0), (0, 5), (3, 2)])
def test_empty_and_no_candidate_cases(n_pts: int, n_planes: int) -> None:
    X = np.eye(4, dtype=np.float64)
    # Place points far from planes so n_pts=3, n_planes=2 yields zero in-radius hits
    sfm_c = np.zeros((n_pts, 3), dtype=np.float64)
    sfm_n = np.tile(np.array([[0.0, 0.0, 1.0]]), (n_pts, 1)) if n_pts else np.empty((0, 3))
    sfm_has_n = np.ones(n_pts, dtype=bool)
    plane_c = np.full((n_planes, 3), 100.0, dtype=np.float64)
    plane_n = np.tile(np.array([[0.0, 0.0, 1.0]]), (n_planes, 1)) if n_planes else np.empty((0, 3))
    plane_grp = np.zeros(n_planes, dtype=np.int64)

    item = _make_synthetic_item(sfm_c, sfm_n, sfm_has_n, plane_c, plane_n, plane_grp)
    cand = prepare_window_candidates(item, X, rad=1.0, mp_g=0.2, mp_w=0.3, is_fine=True)
    m0 = match_window_m0_legacy(item, X, it=3, rad=1.0, mp_g=0.2, mp_w=0.3, is_fine=True, use_m3=True, cand=cand)
    _check_stats_partition(m0["stats"])
    assert len(m0["sel_pts"]) == 0
    assert m0["stats"]["rejection_counts"]["no_cand_in_radius"] == n_pts

    wc = audit_window_candidates(cand, m0)
    row = finalize_audit_row("EMPTY", "E2_PGO_WIN", 3, wc)
    assert row["total_sfm_pts"] == n_pts
    assert row["n_in_radius"] == 0
    assert row["n_first_perp_rejected"] == 0
    assert row["n_first_rejected_but_other_valid"] == 0
    assert row["n_alt_smaller_perp"] == 0
    assert row["recoverable_rate"] == 0.0
    assert row["recoverable_frac_of_total"] == 0.0
    assert row["alt_smaller_perp_frac"] == 0.0


def test_k_sufficiency_rank_beyond_8() -> None:
    """Candidate at rank index 9 (>8) adds valid match and improves GT residual."""
    X_before = np.eye(4, dtype=np.float64)
    X_gt = np.eye(4, dtype=np.float64)
    X_gt[2, 3] = 0.05  # shifts pl_gt.z to -0.05

    # 10 planes: first 8 are at closer centroid distance with valid perp=0.14 (gt_perp=0.19),
    # 9th (index 8) is farther centroid distance with perp=0.05 (gt_perp=0.00).
    plane_c = np.zeros((10, 3), dtype=np.float64)
    plane_n = np.tile(np.array([[0.0, 0.0, 1.0]]), (10, 1))
    plane_grp = np.zeros(10, dtype=np.int64)
    for k in range(8):
        plane_c[k] = [0.05 + 0.01 * k, 0.0, 0.14]
    plane_c[8] = [0.50, 0.0, -0.05]  # best under both X_before (0.05 < 0.14) and X_gt (0.0 < 0.19)
    plane_c[9] = [0.60, 0.0, 0.18]

    sfm_c = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    sfm_n = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    sfm_has_n = np.array([True])
    item = _make_synthetic_item(sfm_c, sfm_n, sfm_has_n, plane_c, plane_n, plane_grp)

    wk = compute_k_sufficiency_window(
        item, X_before, X_gt, rad=2.0, mp_g=0.20, mp_w=0.30, is_fine=False, ks=(8, 16, 32)
    )
    assert wk["n_valid_any_k8"] == 1
    assert wk["n_valid_any_k32"] == 1
    assert wk["n_new_valid_only_gt8"] == 0
    assert wk["best_perp_improved_count_gt8"] == 1
    assert wk["gt_oracle_best_perp_improved_gt8"] == 1


def test_audit_smoke_seq04() -> None:
    if not (EXP107_CACHE / "diag_seq_04_E2_PGO_WIN.npz").is_file():
        pytest.skip("Missing EXP-107 cache for Seq 04")
    rows = run_candidate_loss_audit(["04"], ["E2_PGO_WIN"], include_04_e3=False, iters=(0, 3))
    assert len(rows) == 2
    for r in rows:
        assert r["n_valid_any"] == r["n_pre_m3"] + r["n_first_rejected_but_other_valid"]
        assert r["n_pre_m3"] - r["n_m3_removed"] == r["n_final_residuals"]
        assert r["n_first_perp_rejected"] == (
            r["n_first_rejected_but_other_valid"] + r["n_first_rejected_no_other_valid"]
        )
