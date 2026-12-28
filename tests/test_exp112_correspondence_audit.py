#!/usr/bin/env python3
"""Unit tests and Seq 04 smoke test for SPADE-EXP-112 Agent B correspondence audit."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp112_correspondence_audit import (
    CORR_CSV_FIELDS,
    build_edge_geometry_from_edges,
    classify_edge_tangent,
    compute_edge_tangent_and_type,
    estimate_3d_silhouette_tangents,
    run_correspondence_audit,
)


def test_exact_label_to_edge_coord_recovery() -> None:
    """Synthetic edge image verifies dt_raw==0 at edges and exact Euclidean match."""
    H, W = 32, 40
    edges = np.zeros((H, W), dtype=np.uint8)
    # Place a few isolated pixels and a vertical edge segment
    edges[5, 7] = 255
    edges[10:25, 22] = 255
    edges[28, 35] = 255
    blur = np.zeros((H, W), dtype=np.uint8)

    geom = build_edge_geometry_from_edges(edges, blur, verify_exact=True)
    ck = geom["checks"]
    assert ck["edge_dt_raw_all_zero"] is True
    assert ck["edge_dt_raw_max"] == 0.0
    assert ck["all_labels_mapped"] is True
    assert ck["edge_euclid_max"] == 0.0
    # OpenCV distanceTransformWithLabels uses 5x5 chamfer L2 approximation (~0.43 px max vs exact Euclidean)
    assert ck["chamfer_vs_euclid_max_abs"] < 0.6
    assert ck["chamfer_vs_euclid_med_abs"] < 0.2

    # Recovered nearest-edge Euclidean distance matches brute-force Euclidean distance very tightly
    eys, exs = np.nonzero(edges > 0)
    yy, xx = np.indices((H, W), dtype=np.float64)
    bf_all = np.min(np.hypot(xx[:, :, None] - exs[None, None, :], yy[:, :, None] - eys[None, None, :]), axis=2)
    euc_all = np.hypot(xx - geom["lbl_to_ex"][geom["labels"]], yy - geom["lbl_to_ey"][geom["labels"]])
    assert float(np.max(np.abs(euc_all - bf_all))) < 0.1

    # Explicitly verify specific query pixels map to the exact nearest edge pixel
    lbls = geom["labels"]
    ey = geom["lbl_to_ey"][lbls]
    ex = geom["lbl_to_ex"][lbls]
    # Exact edge pixel maps to itself
    assert (ey[5, 7], ex[5, 7]) == (5, 7)
    assert (ey[15, 22], ex[15, 22]) == (15, 22)
    # Neighbor pixel (5, 10) -> closest edge is (5, 7) with dist = 3.0
    assert (ey[5, 10], ex[5, 10]) == (5, 7)
    assert math.isclose(math.hypot(10 - ex[5, 10], 5 - ey[5, 10]), 3.0, abs_tol=1e-9)
    # Verify exact Euclidean distance matches brute-force minimum over all edge pixels
    eys, exs = np.nonzero(edges > 0)
    for py, px in ((0, 0), (12, 18), (20, 30), (31, 39)):
        bf_min = float(np.min(np.hypot(exs - px, eys - py)))
        rec_d = float(math.hypot(ex[py, px] - px, ey[py, px] - py))
        assert math.isclose(rec_d, bf_min, abs_tol=1e-9)
    # Blurred DT at an edge pixel must be strictly positive (smoothing lifts 0-distance trough)
    assert float(geom["dt_blur_rebuilt"][5, 7]) > 0.0


def test_sobel_tangent_and_edge_classification() -> None:
    """Verify Sobel tangent direction and vertical/horizontal/diagonal/unknown classification."""
    # Direct unit-tangent classification boundary checks
    angles_deg = np.array([0.0, 20.0, 30.0, 45.0, 60.0, 75.0, 90.0])
    # Angle measured from vertical axis: (sin(a), cos(a))
    tx = np.sin(np.radians(angles_deg))
    ty = np.cos(np.radians(angles_deg))
    valid = np.ones_like(tx, dtype=bool)
    valid_mixed = np.append(valid, False)
    tx_mixed = np.append(tx, 0.0)
    ty_mixed = np.append(ty, 0.0)
    cls = classify_edge_tangent(tx_mixed, ty_mixed, valid_mixed)
    assert list(cls) == [
        "vertical",
        "vertical",
        "diagonal",
        "diagonal",
        "diagonal",
        "horizontal",
        "horizontal",
        "unknown",
    ]

    # End-to-end Sobel check on synthetic step images
    H, W = 32, 32
    # Vertical step edge -> gx != 0, gy == 0 -> tangent along y -> vertical
    img_v = np.zeros((H, W), dtype=np.uint8)
    img_v[:, 16:] = 200
    sob_v = compute_edge_tangent_and_type(img_v)
    assert sob_v["edge_type"][16, 16] == "vertical"
    assert abs(float(sob_v["ty"][16, 16])) > 0.99
    assert sob_v["edge_type"][16, 4] == "unknown"

    # Horizontal step edge -> gx == 0, gy != 0 -> tangent along x -> horizontal
    img_h = np.zeros((H, W), dtype=np.uint8)
    img_h[16:, :] = 200
    sob_h = compute_edge_tangent_and_type(img_h)
    assert sob_h["edge_type"][16, 16] == "horizontal"
    assert abs(float(sob_h["tx"][16, 16])) > 0.99

    # 45-degree diagonal step edge -> diagonal
    yy, xx = np.indices((H, W))
    img_d = np.where(xx + yy >= 32, 200, 0).astype(np.uint8)
    sob_d = compute_edge_tangent_and_type(img_d)
    assert sob_d["edge_type"][16, 16] == "diagonal"


def test_3d_silhouette_single_ring_rejection_and_pole_acceptance() -> None:
    """Single-ring horizontal scanline must be rejected; vertical pole must be accepted."""
    # Single-ring horizontal scanline at z = 0.0 (elevation = 0 deg, tiny jitter < 0.5 deg)
    ys = np.linspace(-0.4, 0.4, 12)
    pts_ring = np.column_stack([
        np.full(12, 10.0),
        ys,
        np.linspace(-0.01, 0.01, 12),  # elevation span ~ 0.11 deg < 0.5 deg
    ])
    res_ring = estimate_3d_silhouette_tangents(pts_ring)
    assert not np.any(res_ring["estimable"])
    assert np.all(res_ring["elev_span_deg"] < 0.5)

    # Vertical pole at (10, 0, z) spanning z in [-0.4, 0.4] -> elevation span ~ 4.58 deg >= 0.5 deg
    zs = np.linspace(-0.4, 0.4, 10)
    pts_pole = np.column_stack([np.full(10, 10.0), np.zeros(10), zs])
    res_pole = estimate_3d_silhouette_tangents(pts_pole)
    assert np.all(res_pole["estimable"])
    assert np.all(res_pole["linearity"] >= 0.99)
    # Tangent must align with Z axis (up to sign)
    z_align = np.abs(res_pole["tangents"][:, 2])
    assert np.all(z_align > 0.999)

    # Isotropic 3D cluster spanning elevation but low linearity -> rejected
    rng = np.random.default_rng(42)
    pts_blob = np.array([
        [10.0, 0.0, 0.0],
        [10.2, 0.0, 0.0],
        [9.8, 0.0, 0.0],
        [10.0, 0.2, 0.0],
        [10.0, -0.2, 0.0],
        [10.0, 0.0, 0.2],
        [10.0, 0.0, -0.2],
    ])
    _ = rng
    res_blob = estimate_3d_silhouette_tangents(pts_blob)
    assert not np.any(res_blob["estimable"])


def test_seq04_smoke_audit(tmp_path: Path) -> None:
    """Smoke test on KITTI Seq 04: 6 rows, 0 NaNs, valid blur_minus_raw_med, exact checks."""
    out = run_correspondence_audit(seqs=["04"], out_dir=tmp_path)
    csv_path = Path(out["csv_path"])
    json_path = Path(out["json_path"])
    assert csv_path.is_file()
    assert json_path.is_file()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert set(rows[0].keys()) == set(CORR_CSV_FIELDS)

    seen = {(r["pose_name"], r["support_mode"]) for r in rows}
    expected = {
        (p, m)
        for p in ("X_C3", "X_DT", "X_GT")
        for m in ("fixed_c3", "dynamic")
    }
    assert seen == expected

    numeric_fields = [k for k in CORR_CSV_FIELDS if k not in ("seq", "pose_name", "support_mode")]
    for r in rows:
        assert r["seq"] == "04"
        for k in numeric_fields:
            val = float(r[k])
            assert math.isfinite(val), f"Non-finite value for {k} in {r['pose_name']}/{r['support_mode']}: {r[k]}"
        bmr = float(r["blur_minus_raw_med"])
        assert -1.0 <= bmr <= 2.0
        assert int(float(r["n_active"])) > 0
        assert int(float(r["n_unique_nearest_edge_px"])) > 0

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    s04 = summary["sequences"]["04"]
    ck = s04["exact_pipeline_checks"]
    assert ck["edge_dt_raw_all_zero"] is True
    assert ck["all_labels_mapped"] is True
    assert ck["rebuilt_vs_cached_dt_max_abs_px"] < 1e-4
    assert ck["replay_vs_recorded_X_dt"]["max_abs_diff"] < 1e-6
    assert "breakdown_dynamic_X_C3" in s04
    assert "breakdown_dynamic_X_DT" in s04
    assert "orientation_bins" in s04["breakdown_dynamic_X_C3"]
    assert "depth_bins" in s04["breakdown_dynamic_X_C3"]
    assert "image_grid_4x4" in s04["breakdown_dynamic_X_C3"]
    assert "edge_type_bins" in s04["breakdown_dynamic_X_C3"]
    assert "X_C3->after_it0" in s04["outer_iter_turnover"]
