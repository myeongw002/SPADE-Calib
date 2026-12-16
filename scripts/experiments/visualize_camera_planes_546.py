#!/usr/bin/env python3
"""Visualize SPADE-Calib camera planes on any KITTI frame, including 546.

Uses the existing spade_calib.camera.planes.extract_camera_planes.
A ground-normal prior supports pre-matching visualizations when no matched
ground plane exists yet. Orientation-only non-ground is NOT semantic static
surface classification or a physical Camera-LiDAR correspondence.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from spade_calib.camera.planes import (
    CameraGeometry,
    CameraPlaneSettings,
    extract_camera_planes,
)

LOG = logging.getLogger("spade.plane.visualization")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--metric-depth", type=Path, required=True, help="Metric camera optical-Z depth .npy")
    p.add_argument("--camera-json", type=Path, required=True, help="Camera intrinsics JSON (depth_type=camera_z_m)")
    p.add_argument("--rgb", type=Path, help="Optional corresponding, rectified RGB image")
    p.add_argument("--ground-diagnostics", type=Path, help="Existing ground_diagnostics.json with selected_camera_plane")
    p.add_argument("--ground-id", type=str, help="Explicit candidate ID; overrides diagnostics")
    p.add_argument("--ground-normal-camera", type=float, nargs=3, metavar=("NX", "NY", "NZ"),
                   help="Approximate ground normal in camera coordinates, e.g. 0 1 0 for rectified KITTI. "
                        "Used only when no matched ground candidate exists; orientation PRIOR, not GT.")
    p.add_argument("--dynamic-mask", type=Path,
                   help="Optional binary image, white/nonzero marks dynamic or forbidden pixels")
    p.add_argument("--max-dynamic-overlap", type=float, default=0.20,
                   help="Reject candidate when dynamic mask covers more than this support fraction")
    p.add_argument("--min-quality-pixels", type=int, default=120,
                   help="Minimum processing-resolution pixels for review shortlist")
    p.add_argument("--max-quality-rmse-m", type=float, default=0.08,
                   help="Maximum fitted plane RMSE for review shortlist (heuristic)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--processing-width", type=int, default=320)
    p.add_argument("--processing-height", type=int, default=180)
    p.add_argument("--max-planes", type=int, default=24)
    p.add_argument("--ground-like-angle-deg", type=float, default=20.0,
                   help="Absolute normal angle <= this is ground-parallel candidate")
    p.add_argument("--non-ground-angle-deg", type=float, default=25.0,
                   help="Absolute normal angle >= this is non-ground orientation candidate")
    p.add_argument("--alpha", type=float, default=0.45)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve_ground_id(args: argparse.Namespace, valid_ids: set[str]) -> tuple[str | None, str]:
    if args.ground_id is not None:
        chosen, source = args.ground_id, "--ground-id"
    elif args.ground_diagnostics is not None:
        data = json.loads(args.ground_diagnostics.read_text(encoding="utf-8"))
        chosen = data.get("matching", {}).get("selected_camera_plane")
        source = str(args.ground_diagnostics)
    else:
        return None, "unspecified; classification disabled"
    if chosen is None:
        LOG.warning("No matched Camera Ground ID found; showing candidates without classifying them")
        return None, source
    if chosen not in valid_ids:
        raise ValueError(f"Ground ID {chosen!r} not among current plane proposals: {sorted(valid_ids)}. "
                         "Check that depth, intrinsics and extraction settings match the previous run.")
    return chosen, source


def normal_angle_deg(n0: np.ndarray, n1: np.ndarray) -> float:
    a = np.asarray(n0, dtype=np.float64)
    b = np.asarray(n1, dtype=np.float64)
    if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
        raise ValueError("Degenerate plane normal")
    c = float(np.clip(abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1))
    return math.degrees(math.acos(c))


def plane_color_bgr(index: int) -> tuple[int, int, int]:
    """Deterministic diverse colors, independent of lighting/depth."""
    hue = (index * 47 + 7) % 180
    hsv = np.uint8([[[hue, 215, 244]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def metric_depth_background(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        raise ValueError("No finite positive Metric Depth values")
    # Log depth gives readable detail for both near and far surfaces.
    d = np.zeros(depth.shape, dtype=np.float32)
    logged = np.log(np.maximum(depth[valid], 0.1))
    low, high = np.percentile(logged, [2, 98])
    if high <= low:
        high = low + 1
    d[valid] = np.clip((logged-low) / (high-low), 0, 1)
    gray = (255 * (1.0 - d)).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~valid] = (50, 50, 50)
    return colored


def mask_at_native_resolution(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("Plane mask must be HxW")
    return cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def add_planes(base: np.ndarray, records: list[dict[str, Any]], masks: dict[str, np.ndarray],
               *, alpha: float, show_classes: set[str] | None, add_labels: bool) -> np.ndarray:
    out = base.copy()
    H, W = base.shape[:2]
    # Paint larger candidates first, leaving smaller ones visible.
    for record in sorted(records, key=lambda r: -r["pixel_count"]):
        if show_classes is not None and record["classification"] not in show_classes:
            continue
        name = record["id"]
        mask = masks[name]
        if not mask.any():
            continue
        color = (38, 210, 76) if record["classification"] == "matched_ground_hypothesis" else (
            (160, 160, 160) if record["classification"] == "ground_parallel_candidate" else
            (44, 210, 245) if record["classification"] == "ambiguous_orientation" else
            plane_color_bgr(record["index"])
        )
        color_vec = np.array(color, dtype=np.float64)
        out[mask] = np.round(out[mask] * (1 - alpha) + color_vec * alpha).astype(np.uint8)
        # Boundary helps to distinguish adjacent patches with similar hue.
        contour_mask = mask.astype(np.uint8)
        contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 1, lineType=cv2.LINE_AA)
        if add_labels:
            moments = cv2.moments(contour_mask, binaryImage=True)
            if moments["m00"] > 0:
                cx, cy = int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
                cx, cy = int(np.clip(cx, 8, W-80)), int(np.clip(cy, 22, H-8))
                label = name.replace("camera_plane_", "P")
                cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, .53,
                            (8, 8, 8), 3, cv2.LINE_AA)
                cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, .53,
                            (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_contact_sheet(base: np.ndarray, planes: list[dict[str, Any]],
                       masks: dict[str, np.ndarray], *, cols: int = 4) -> np.ndarray:
    from PIL import Image, ImageDraw
    thumb_w, thumb_h, caption_h = 330, 105, 65
    total_w = thumb_w * cols
    rows = math.ceil(len(planes) / cols)
    total_h = (thumb_h + caption_h) * max(rows, 1)
    canvas = Image.new("RGB", (total_w, total_h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    for index, r in enumerate(planes):
        y, x = divmod(index, cols)
        x0, y0 = x * thumb_w, y * (thumb_h + caption_h)
        overlay = add_planes(base, [r], masks, alpha=.68, show_classes=None, add_labels=False)
        im = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        im.thumbnail((thumb_w - 12, thumb_h - 8), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + (thumb_w-im.width)//2, y0 + (thumb_h-im.height)//2))
        gt = r["angle_from_ground_deg"]
        draw.text((x0 + 8, y0 + thumb_h + 1),
                  f"{r['id']}  |  {r['classification']}", fill=(35, 35, 35))
        angle_txt = "unknown" if gt is None else f"{gt:.1f} deg"
        draw.text((x0 + 8, y0 + thumb_h + 18),
                  f"Normal delta: {angle_txt}  |  RMSE: {r['rmse_m']:.3f} m", fill=(60, 60, 60))
        draw.text((x0 + 8, y0 + thumb_h + 35),
                  f"Area: {r['pixel_count']} px (processing grid)", fill=(60, 60, 60))
        draw.line([(x0, y0 + thumb_h + caption_h - 1),
                   (x0 + thumb_w, y0 + thumb_h + caption_h - 1)], fill=(225, 225, 225), width=1)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    if not 0 < args.alpha <= 1 or not 0 <= args.ground_like_angle_deg < args.non_ground_angle_deg <= 90:
        raise ValueError("Invalid alpha/ground-like/non-ground thresholds")
    if args.max_planes < 1:
        raise ValueError("max-planes must be >=1")
    if not 0 <= args.max_dynamic_overlap <= 1:
        raise ValueError("--max-dynamic-overlap must be in [0,1]")
    if args.min_quality_pixels < 3 or args.max_quality_rmse_m <= 0:
        raise ValueError("Invalid candidate quality thresholds")

    geom = CameraGeometry.from_json(args.camera_json)
    depth = np.load(args.metric_depth, allow_pickle=False)
    if depth.shape != (geom.height, geom.width):
        raise ValueError(f"Depth {depth.shape} does not match intrinsics ({geom.height}, {geom.width})")
    depth_bg = metric_depth_background(depth)
    if args.rgb is not None:
        rgb = cv2.imread(str(args.rgb), cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(f"Could not load RGB: {args.rgb}")
        if rgb.shape[:2] != depth.shape:
            raise ValueError(f"RGB shape {rgb.shape[:2]} differs from Metric Depth {depth.shape}")
    else:
        rgb = None

    settings = CameraPlaneSettings(processing_width=args.processing_width,
                                   processing_height=args.processing_height,
                                   max_planes=args.max_planes)
    planes, diag = extract_camera_planes(depth, geom, settings)
    if not planes:
        raise RuntimeError("No camera plane candidate extracted")
    ground_id, ground_source = resolve_ground_id(args, {p.identifier for p in planes})
    ground = next((p for p in planes if p.identifier == ground_id), None)
    if ground is not None:
        reference_normal = ground.plane.normal
        reference_source = f"matched candidate {ground_id} (provisional)"
    elif args.ground_normal_camera is not None:
        reference_normal = np.asarray(args.ground_normal_camera, dtype=np.float64)
        if not np.isfinite(reference_normal).all() or np.linalg.norm(reference_normal) < 1e-9:
            raise ValueError("--ground-normal-camera must be a finite nonzero vector")
        reference_normal /= np.linalg.norm(reference_normal)
        reference_source = "user-provided approximate camera-frame normal; no physical ground match"
    else:
        reference_normal = None
        reference_source = "no reference; orientation classification unavailable"
        LOG.warning("Provide --ground-normal-camera 0 1 0 to classify orientation candidates on KITTI Camera 2")

    dynamic = None
    if args.dynamic_mask is not None:
        dynamic_img = cv2.imread(str(args.dynamic_mask), cv2.IMREAD_GRAYSCALE)
        if dynamic_img is None:
            raise FileNotFoundError(f"Could not load dynamic mask: {args.dynamic_mask}")
        if dynamic_img.shape != depth.shape:
            raise ValueError(f"Dynamic mask shape {dynamic_img.shape} != depth {depth.shape}")
        dynamic = dynamic_img > 0

    records: list[dict[str, Any]] = []
    masks: dict[str, np.ndarray] = {}
    for idx, p in enumerate(planes):
        angle = normal_angle_deg(reference_normal, p.plane.normal) if reference_normal is not None else None
        if p.identifier == ground_id:
            cls = "matched_ground_hypothesis"
        elif angle is None:
            cls = "unclassified_candidate"
        elif angle <= args.ground_like_angle_deg:
            cls = "ground_parallel_candidate"
        elif angle >= args.non_ground_angle_deg:
            cls = "non_ground_orientation_candidate"
        else:
            cls = "ambiguous_orientation"
        full_mask = mask_at_native_resolution(p.mask, geom.width, geom.height)
        dynamic_overlap = (float(np.count_nonzero(full_mask & dynamic)) / max(1, int(full_mask.sum()))
                           if dynamic is not None else None)
        if cls != "non_ground_orientation_candidate":
            review_status = "not_selected_as_non_ground"
        elif p.pixel_count < args.min_quality_pixels or p.rmse_m > args.max_quality_rmse_m:
            review_status = "reject_low_geom_quality"
        elif dynamic_overlap is not None and dynamic_overlap > args.max_dynamic_overlap:
            review_status = "reject_dynamic_mask_overlap"
        else:
            review_status = "review_candidate_NOT_verified_static_or_matched"
        records.append({
            "index": idx, "id": p.identifier, "classification": cls,
            "review_status": review_status, "dynamic_mask_overlap_fraction": dynamic_overlap,
            "normal_camera": [float(v) for v in p.plane.normal],
            "offset_m": float(p.plane.offset_m), "rmse_m": float(p.rmse_m),
            "pixel_count": int(p.pixel_count), "processing_shape": list(p.image_shape),
            "angle_from_ground_deg": angle,
        })
        masks[p.identifier] = full_mask

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_out = out_dir / "plane_masks.npz"
    np.savez_compressed(masks_out, **{p.identifier: p.mask.astype(np.uint8) for p in planes})
    backgrounds = [("depth", depth_bg)] + ([("rgb", rgb)] if rgb is not None else [])
    for bg_label, base in backgrounds:
        assert base is not None
        for postfix, classes in (
            ("all", None),
            ("non_ground", {"non_ground_orientation_candidate"}),
            ("ground_and_parallel", {"matched_ground_hypothesis", "ground_parallel_candidate"}),
        ):
            image = add_planes(base, records, masks, alpha=args.alpha,
                               show_classes=classes, add_labels=True)
            path = out_dir / f"{bg_label}_{postfix}_planes.png"
            if not cv2.imwrite(str(path), image):
                raise IOError(f"Failed to write {path}")
            LOG.info("Saved %s", path)
        # The filtered overlay is only a REVIEW shortlist, never a set of
        # certified calibration correspondences.
        shortlist = [r for r in records if r["review_status"] ==
                     "review_candidate_NOT_verified_static_or_matched"]
        preview = add_planes(base, shortlist, masks, alpha=args.alpha,
                             show_classes=None, add_labels=True)
        cv2.imwrite(str(out_dir / f"{bg_label}_review_shortlist.png"), preview)
        gal = make_contact_sheet(base, records, masks)
        cv2.imwrite(str(out_dir / f"{bg_label}_plane_gallery.png"), gal)

    counts = {cl: sum(1 for r in records if r["classification"] == cl)
              for cl in sorted(set(r["classification"] for r in records))}
    summary = {
        "source": {"depth": str(args.metric_depth.resolve()),
                   "camera_json": str(args.camera_json.resolve()),
                   "rgb": str(args.rgb.resolve()) if args.rgb else None,
                   "ground_diagnostics": str(args.ground_diagnostics.resolve()) if args.ground_diagnostics else None},
        "ground_id": ground_id, "ground_id_source": ground_source,
        "ground_reference_source": reference_source,
        "ground_reference_normal_camera": reference_normal.tolist() if reference_normal is not None else None,
        "dynamic_mask": str(args.dynamic_mask.resolve()) if args.dynamic_mask else None,
        "review_thresholds": {
            "min_quality_pixels": args.min_quality_pixels,
            "max_quality_rmse_m": args.max_quality_rmse_m,
            "max_dynamic_overlap": args.max_dynamic_overlap,
            "warning": "Geometric/mask screening only. Static-world identity, metric depth accuracy, and LiDAR correspondence remain unverified."
        },
        "classification_rules": {
            "ground_parallel_at_most_deg": args.ground_like_angle_deg,
            "non_ground_orientation_at_least_deg": args.non_ground_angle_deg,
            "note": "Normal-only candidate partition; neither semantic ground/non-ground nor physical matching ground truth."},
        "candidate_counts": counts,
        "extractor_diagnostics": diag,
        "planes": records,
    }
    save_json(out_dir / "plane_summary.json", summary)
    LOG.info("Plane proposals=%d, class counts=%s", len(records), counts)
    LOG.info("Review shortlist: %d (not verified as static or physically matched)",
             sum(r["review_status"] == "review_candidate_NOT_verified_static_or_matched" for r in records))
    print(json.dumps({"output_dir": str(out_dir), "plane_count": len(records),
                      "ground_id": ground_id, "candidate_counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
