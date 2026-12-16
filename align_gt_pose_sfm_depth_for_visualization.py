#!/usr/bin/env python3
"""Diagnostic-only metric Camera-Z alignment using fixed KITTI GT-pose SfM.

This is NOT a GT-free calibration input. The COLMAP model must be the
triangulated `global/sparse` (or `global/sparse_txt`) created by
run_kitti_gt_sfm_scene_selection.py, never the seed `global/model_gt`.
Because camera poses and triangulated XYZ are metric under the GT-fixed
experiment, sfm_scale_to_metric=1.0 (NOT the normal Hand-Eye scale).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from spade_calib.camera.planes import CameraGeometry
from spade_calib.camera.sfm_anchors import build_sfm_metric_anchors
from spade_calib.camera.metric_alignment import (
    MetricAlignmentSettings, align_relative_da2_to_sfm,
)
from spade_calib.io.legacy import LegacySfMAnchors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relative-depth", type=Path, required=True)
    parser.add_argument("--colmap-model", type=Path, required=True)
    parser.add_argument("--camera-json", type=Path, required=True)
    parser.add_argument("--image-name", default="000546.png")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--gt-pose-diagnostic-only", action="store_true", required=True,
        help="Explicit consent to use KITTI fixed GT camera poses for VISUAL QA ONLY.",
    )
    args = parser.parse_args()

    raw_path = args.relative_depth.expanduser().resolve(strict=True)
    model_path = args.colmap_model.expanduser().resolve(strict=True)
    camera_path = args.camera_json.expanduser().resolve(strict=True)
    dest = args.output.expanduser().resolve()
    if model_path.name == "model_gt" or model_path.name not in ("sparse", "sparse_txt"):
        raise ValueError(
            "Expected the TRIANGULATED GT-fixed diagnostic model at global/sparse "
            "or global/sparse_txt; do not use model_gt or an ordinary COLMAP model."
        )
    if dest.suffix != ".npy":
        raise ValueError("Output must end with .npy")
    if dest == raw_path:
        raise ValueError("Output must differ from raw relative depth.")
    raw = np.load(raw_path, allow_pickle=False)
    geometry = CameraGeometry.from_json(camera_path)
    if raw.ndim != 2 or raw.shape != (geometry.height, geometry.width):
        raise ValueError("Raw DA2 shape differs from CameraGeometry.")
    fields, anchor_report = build_sfm_metric_anchors(
        model_path, args.image_name, geometry, sfm_scale_to_metric=1.0
    )
    anchors = LegacySfMAnchors(
        xy=fields["xy"], depth_m=fields["depth_m"],
        reprojection_error_px=fields["reprojection_error_px"],
        image_shape=tuple(map(int, fields["image_shape"])),
        sfm_scale=1.0,
    )
    metric, fit_report = align_relative_da2_to_sfm(
        raw, anchors, MetricAlignmentSettings()
    )
    # Override upstream's generic non-GT default: this reconstruction
    # intentionally fixes KITTI GT camera poses.
    anchor_report["gt_used_for_fitting"] = True
    fit_report["gt_used_for_fitting"] = True
    fit_report.update({
        "status": "visualization_diagnostic_only",
        "metric_scale_source": "fixed KITTI GT camera poses (SfM scale = 1)",
        "source_raw_da2": str(raw_path),
        "source_colmap_model": str(model_path),
        "source_camera_geometry": str(camera_path),
        "source_image_name": args.image_name,
        "anchor_report": anchor_report,
        "WARNING": (
            "KITTI GT camera poses are involved in geometry and depth fitting. "
            "DO NOT use this depth for GT-free calibration, adaptive scan selection, "
            "or unbiased evaluation. This file is only for visual inspection "
            "of camera plane extraction on frame 546."
        ),
    })
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=".gt_visual_depth_", suffix=".npy", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("wb") as f:
            np.save(f, metric, allow_pickle=False)
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    meta_path = dest.with_suffix(".json")
    meta_path.write_text(
        json.dumps(fit_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(dest),
        "accepted_anchors": anchor_report["accepted_metric_anchors"],
        "heldout_median_relative_error": fit_report["heldout"]["median_relative_error"],
        "metric_valid_fraction": fit_report["metric_valid_fraction"],
        "WARNING": "Diagnostic with KITTI GT-fixed camera poses; NOT for GT-free calibration",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
