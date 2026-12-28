#!/usr/bin/env python3
"""Unit tests and single-sequence (Seq 04) smoke test for EXP-112 Agent A edge audit."""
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
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp112_edge_audit import (
    FRAME_INVENTORY_FIELDS,
    PER_SEQ_FIELDS,
    check_cache_parity,
    classify_edge_orientations,
    compute_gini,
    compute_grid4x4_stats,
    run_edge_audit,
)


def test_compute_gini_exact_cases() -> None:
    assert compute_gini([]) == 0.0
    assert compute_gini([0.0, 0.0, 0.0]) == 0.0
    assert compute_gini([5.0, 5.0, 5.0, 5.0]) == pytest.approx(0.0, abs=1e-12)
    # Single nonzero out of n=4 -> (n - 1) / n = 0.75
    assert compute_gini([0.0, 0.0, 0.0, 10.0]) == pytest.approx(0.75, abs=1e-12)
    # Monotonicity under concentration
    g_even = compute_gini([10, 12, 11, 9])
    g_skew = compute_gini([1, 2, 3, 36])
    assert 0.0 < g_even < g_skew < 1.0
    with pytest.raises(ValueError):
        compute_gini([1.0, -2.0])


def test_compute_grid4x4_stats_uniform_and_concentrated() -> None:
    W, H = 400, 200
    # Empty input
    empty = compute_grid4x4_stats(np.array([]), np.array([]), W, H)
    assert empty["total"] == 0
    assert empty["max_share"] == 0.0
    assert empty["entropy_norm"] == 0.0

    # Uniform: exactly 1 point in each of the 16 cells
    xs, ys = [], []
    for r in range(4):
        for c in range(4):
            xs.append((c + 0.5) * W / 4.0)
            ys.append((r + 0.5) * H / 4.0)
    unif = compute_grid4x4_stats(np.array(xs), np.array(ys), W, H)
    assert unif["total"] == 16
    assert unif["max_share"] == pytest.approx(1.0 / 16.0, abs=1e-12)
    assert unif["entropy_norm"] == pytest.approx(1.0, abs=1e-12)
    assert np.all(unif["counts"] == 1)

    # All points in top-left cell (cell 0)
    conc = compute_grid4x4_stats(np.array([1.0, 5.0, 10.0]), np.array([1.0, 5.0, 10.0]), W, H)
    assert conc["total"] == 3
    assert conc["max_share"] == pytest.approx(1.0, abs=1e-12)
    assert conc["entropy_norm"] == pytest.approx(0.0, abs=1e-12)
    assert conc["counts"][0] == 3
    assert np.sum(conc["counts"][1:]) == 0


def test_classify_edge_orientations_h_v_d() -> None:
    size = 64
    # Horizontal step edge -> tangent horizontal -> H
    img_h = np.zeros((size, size), dtype=np.uint8)
    img_h[size // 2 :, :] = 255
    mask_h = np.zeros((size, size), dtype=bool)
    mask_h[size // 2, 4 : size - 4] = True
    oh = classify_edge_orientations(img_h, mask_h)
    assert oh["n_h"] == int(np.sum(mask_h))
    assert oh["n_v"] == 0
    assert oh["n_d"] == 0
    assert oh["h_frac"] == pytest.approx(1.0, abs=1e-12)

    # Vertical step edge -> tangent vertical -> V
    img_v = np.zeros((size, size), dtype=np.uint8)
    img_v[:, size // 2 :] = 255
    mask_v = np.zeros((size, size), dtype=bool)
    mask_v[4 : size - 4, size // 2] = True
    ov = classify_edge_orientations(img_v, mask_v)
    assert ov["n_v"] == int(np.sum(mask_v))
    assert ov["n_h"] == 0
    assert ov["n_d"] == 0
    assert ov["v_frac"] == pytest.approx(1.0, abs=1e-12)

    # 45-deg diagonal step edge -> tangent diagonal -> D
    yy, xx = np.mgrid[0:size, 0:size]
    img_d = (xx >= yy).astype(np.uint8) * 255
    mask_d = np.zeros((size, size), dtype=bool)
    for k in range(6, size - 6):
        mask_d[k, k] = True
    od = classify_edge_orientations(img_d, mask_d)
    assert od["n_d"] == int(np.sum(mask_d))
    assert od["n_h"] == 0
    assert od["n_v"] == 0
    assert od["d_frac"] == pytest.approx(1.0, abs=1e-12)

    # Empty mask
    oe = classify_edge_orientations(img_h, np.zeros((size, size), dtype=bool))
    assert oe["n_h"] == oe["n_v"] == oe["n_d"] == 0
    assert oe["h_frac"] == oe["v_frac"] == oe["d_frac"] == 0.0


def test_check_cache_parity_synthetic() -> None:
    pts0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    dt0 = np.ones((8, 12), dtype=np.float32) * 1.5
    re = [{"frame": 15, "W": 12, "H": 8, "pts": pts0.copy(), "dt": dt0.copy()}]

    # Exact parity but stored_meta_fid holds loop index 0 instead of 15
    cached_ok = [{
        "stored_meta_fid": 0,
        "frame_id": 15,
        "W": 12,
        "H": 8,
        "pts": pts0.copy(),
        "dt": dt0.copy(),
    }]
    res_ok = check_cache_parity(cached_ok, re)
    assert res_ok["cache_parity_count_match"] == 1
    assert res_ok["cache_parity_wh_ok"] == 1
    assert res_ok["cache_parity_fids_ok"] == 1
    assert res_ok["cache_parity_pts_max_diff"] == 0.0
    assert res_ok["cache_parity_dt_max_diff"] == 0.0
    assert res_ok["frame_id_meta_mismatch_count"] == 1

    # Perturbed pts and dt + wrong W
    cached_bad = [{
        "stored_meta_fid": 15,
        "frame_id": 15,
        "W": 10,
        "H": 8,
        "pts": pts0 + 0.25,
        "dt": dt0 + np.float32(0.5),
    }]
    res_bad = check_cache_parity(cached_bad, re)
    assert res_bad["cache_parity_wh_ok"] == 0
    assert res_bad["cache_parity_pts_max_diff"] == pytest.approx(0.25, abs=1e-12)
    assert res_bad["cache_parity_dt_max_diff"] == pytest.approx(0.5, abs=1e-6)
    assert res_bad["frame_id_meta_mismatch_count"] == 0


def test_seq04_single_sequence_smoke(tmp_path: Path) -> None:
    summary = run_edge_audit(seqs=["04"], out_dir=tmp_path)
    assert summary["cache_parity_all_ok"] is True
    assert summary["finite_check_ok"] is True
    assert summary["n_seq_rows"] == 1
    assert summary["n_frame_rows"] == 24
    assert summary["edge_preproc_s"] > 0.0
    assert summary["dt_construct_s"] > 0.0
    assert summary["total_s"] >= summary["edge_preproc_s"]

    row = summary["per_seq_rows"][0]
    assert row["seq"] == "04"
    assert row["n_dt_frames"] == 24
    assert row["frame_id_meta_mismatch_count"] == 24
    assert row["cache_parity_pts_max_diff"] == 0.0
    assert row["cache_parity_dt_max_diff"] == 0.0
    assert row["total_active_dt_c3"] > 0
    assert row["times_monotonic_ok"] == 1
    assert 0.0 <= row["frame_active_gini"] <= 1.0
    assert 0.0 <= row["grid4x4_entropy_norm"] <= 1.0
    assert math.isclose(
        row["img_edge_h_frac"] + row["img_edge_v_frac"] + row["img_edge_d_frac"],
        1.0,
        abs_tol=1e-4,
    )

    # Verify CSV schemas and row counts
    seq_csv = tmp_path / "edge_extraction_per_seq.csv"
    frame_csv = tmp_path / "frame_inventory.csv"
    assert seq_csv.is_file()
    assert frame_csv.is_file()
    with seq_csv.open(encoding="utf-8") as f:
        r_seq = list(csv.DictReader(f))
        assert f.seek(0) == 0
        assert next(csv.reader(f)) == PER_SEQ_FIELDS
    with frame_csv.open(encoding="utf-8") as f:
        r_frame = list(csv.DictReader(f))
        assert f.seek(0) == 0
        assert next(csv.reader(f)) == FRAME_INVENTORY_FIELDS
    assert len(r_seq) == 1
    assert len(r_frame) == 24
