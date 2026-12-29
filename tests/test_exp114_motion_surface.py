#!/usr/bin/env python3
"""Unit & Seq 04 smoke tests for SPADE-EXP-114 Agent A (exp114_motion_surface.py)."""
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
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp114_common import CORE_CONDITIONS, INITS_CACHE_DIR
from exp114_motion_surface import (
    FIXED_WINDOW_NOTE,
    build_seq_inits,
    make_a7_rot_zero_t,
    rescale_items_to_global,
)


def _make_planar_window(seg: int, offset: np.ndarray, n_grid: int = 8) -> dict:
    xs, ys = np.meshgrid(np.linspace(-0.8, 0.8, n_grid), np.linspace(-0.8, 0.8, n_grid))
    zs = np.full_like(xs, 3.0)
    pts = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()]) + offset[None, :]
    plane_c = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float64)
    plane_n = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    plane_grp = np.array([0, 1], dtype=np.int64)
    tree = cKDTree(plane_c)
    return {
        "seg": seg,
        "sfm_c": pts,
        "sfm_pid": np.arange(len(pts), dtype=np.int64),
        "sfm_n": np.zeros_like(pts),
        "sfm_has_n": np.zeros(len(pts), dtype=bool),
        "plane_c": plane_c,
        "plane_n": plane_n,
        "plane_grp": plane_grp,
        "tree": tree,
    }


def test_rescale_items_to_global_preserves_lidar_and_scales_sfm() -> None:
    alpha_k = np.array([0.8, 1.25], dtype=np.float64)
    s_glob = 1.0
    it0 = _make_planar_window(0, np.array([0.0, 0.0, 0.0]))
    it1 = _make_planar_window(1, np.array([1.0, -0.5, 0.5]))
    orig_c0 = it0["sfm_c"].copy()
    orig_c1 = it1["sfm_c"].copy()
    orig_plane_c0 = it0["plane_c"].copy()
    orig_plane_n0 = it0["plane_n"].copy()

    rescaled = rescale_items_to_global([it0, it1], alpha_k, s_glob)
    assert len(rescaled) == 2

    # Exact sfm_c scaling by s_glob / alpha_k[seg]
    np.testing.assert_allclose(rescaled[0]["sfm_c"], orig_c0 * (s_glob / alpha_k[0]), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(rescaled[1]["sfm_c"], orig_c1 * (s_glob / alpha_k[1]), rtol=0.0, atol=1e-15)

    # Original items must not be mutated
    np.testing.assert_allclose(it0["sfm_c"], orig_c0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(it1["sfm_c"], orig_c1, rtol=0.0, atol=0.0)

    # LiDAR geometry & KD-tree preserved identically
    assert rescaled[0]["tree"] is it0["tree"]
    assert rescaled[1]["tree"] is it1["tree"]
    np.testing.assert_array_equal(rescaled[0]["plane_c"], orig_plane_c0)
    np.testing.assert_array_equal(rescaled[0]["plane_n"], orig_plane_n0)

    # Normals recomputed cleanly on rescaled geometry (finite unit vectors for planar grid)
    assert rescaled[0]["sfm_n"].shape == orig_c0.shape
    assert np.all(np.isfinite(rescaled[0]["sfm_n"]))
    assert np.any(rescaled[0]["sfm_has_n"])
    norms = np.linalg.norm(rescaled[0]["sfm_n"][rescaled[0]["sfm_has_n"]], axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)


def test_make_a7_rot_zero_t_preserves_rotation_and_zeros_translation() -> None:
    R = Rotation.from_euler("xyz", [12.3, -4.5, 89.7], degrees=True).as_matrix()
    X = np.eye(4, dtype=np.float64)
    X[:3, :3] = R
    X[:3, 3] = np.array([1.23, -4.56, 7.89], dtype=np.float64)

    X_a7 = make_a7_rot_zero_t(X)
    assert X_a7.shape == (4, 4)
    np.testing.assert_array_equal(X_a7[:3, :3], R)
    np.testing.assert_array_equal(X_a7[:3, 3], np.zeros(3, dtype=np.float64))
    np.testing.assert_array_equal(X_a7[3, :], np.array([0.0, 0.0, 0.0, 1.0]))
    assert abs(float(np.linalg.det(X_a7[:3, :3])) - 1.0) < 1e-12


def test_seq04_smoke_and_parity() -> None:
    res = build_seq_inits("04", resume=False)
    assert (INITS_CACHE_DIR / "seq_04_inits.json").is_file()

    pc = res["parity_checks"]
    assert pc["he_multi_vs_base_max_abs_diff"] < 1e-10
    assert pc["a5_c3_vs_exp111_max_abs_diff"] < 1e-10

    conds = res["conditions"]
    assert set(CORE_CONDITIONS).issubset(conds.keys())
    assert len(conds) == len(CORE_CONDITIONS)

    # Check required tags & notes
    assert conds["A0_GT_DT"]["is_oracle"] is True
    assert conds["A1b_NOMINAL_N0_SURFACE_DT"]["uses_multiscale_sfm"] is True
    assert conds["A7_ROT_HE_ZERO_T_DT"]["diagnostic_only"] is True
    for c in (
        "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
        "A4b_GLOBAL_INIT_MULTI_SCALE",
        "A5b_MULTI_INIT_GLOBAL_SCALE",
        "A5_MULTI_HE_SURFACE_DT",
    ):
        assert conds[c]["fixed_window_note"] == FIXED_WINDOW_NOTE

    # Check valid s_glob and alpha_k
    si = res["scale_info"]
    assert np.isfinite(si["s_glob"]) and si["s_glob"] > 0.0
    alphas = np.asarray(si["alpha_k"], dtype=np.float64)
    assert len(alphas) == si["n_segs"] >= 1
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0.0)

    # A7 matches A3 rotation exactly with zero translation
    X_a3 = np.asarray(conds["A3_MULTI_HE_DT"]["X_init_4x4"], dtype=np.float64)
    X_a7 = np.asarray(conds["A7_ROT_HE_ZERO_T_DT"]["X_init_4x4"], dtype=np.float64)
    np.testing.assert_array_equal(X_a7[:3, :3], X_a3[:3, :3])
    np.testing.assert_array_equal(X_a7[:3, 3], np.zeros(3, dtype=np.float64))
