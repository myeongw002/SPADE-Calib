#!/usr/bin/env python3
"""Audit KITTI07 frame-105 ground using a GT-pose COLMAP sparse reconstruction.

Uses reconstructed 3D points observed in camera frame (not DA2/LiDAR geometry)
to fit a *reference* ground plane. Compares against existing DA2/LiDAR planes,
with KITTI GT camera2<-velodyne transform ONLY for evaluation.

IMPORTANT: 'GT-pose SfM' is not a ground truth surface. KITTI poses are used
for pose verification; COLMAP triangulation/reprojection errors remain.

Dependencies: numpy, scipy, matplotlib (for plots); no pycolmap needed.
Reads COLMAP sparse models in .bin or .txt format.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.spatial.transform import Rotation

LOG = logging.getLogger("gt_sfm_ground")
# Standard COLMAP camera IDs and parameter counts (all we need are dimensions).
CAMERA_MODELS = {
    0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5,
    8: 4, 9: 5, 10: 12,
}


@dataclass(frozen=True)
class RegisteredImage:
    image_id: int
    name: str
    camera_id: int
    R_cw: np.ndarray  # world->camera
    t_cw: np.ndarray  # world->camera
    pixels: np.ndarray  # Nx2, original input resolution
    point_ids: np.ndarray  # N, -1 for untriangulated

    @property
    def T_wc(self) -> np.ndarray:
        result = np.eye(4)
        result[:3, :3] = self.R_cw.T
        result[:3, 3] = -self.R_cw.T @ self.t_cw
        return result


@dataclass(frozen=True)
class Point:
    xyz_w: np.ndarray
    reproj_error_px: float
    track_length: int


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    offset_m: float

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=float)
        norm = np.linalg.norm(n)
        if n.shape != (3,) or not np.isfinite(n).all() or norm < 1e-10:
            raise ValueError("Invalid plane normal")
        if not np.isfinite(self.offset_m):
            raise ValueError("Invalid plane offset")
        object.__setattr__(self, "normal", n / norm)
        object.__setattr__(self, "offset_m", float(self.offset_m) / norm)

    def as_json(self) -> dict:
        return {"normal": self.normal.tolist(), "offset_m": self.offset_m}


def exact(f: BinaryIO, size: int) -> bytes:
    v = f.read(size)
    if len(v) != size:
        raise ValueError("Truncated COLMAP binary model")
    return v


def c_string(f: BinaryIO) -> str:
    data = bytearray()
    while True:
        b = exact(f, 1)
        if b == b"\0":
            return data.decode("utf-8")
        data.extend(b)
        if len(data) > 100_000:
            raise ValueError("Excessive COLMAP image name length")


def load_model(model_dir: Path, target_frame: int, image_name: str | None,
               support_window: int):
    """Read cameras, registered image tracks; load only needed 3D points."""
    suffix = "bin" if all((model_dir / f"{f}.bin").exists()
                          for f in ("cameras", "images", "points3D")) else "txt"
    if not all((model_dir / f"{f}.{suffix}").exists()
               for f in ("cameras", "images", "points3D")):
        raise FileNotFoundError(f"COLMAP sparse model missing cameras/images/points3D in {model_dir}")

    cameras: dict[int, tuple[int, int]] = {}
    images: dict[int, RegisteredImage] = {}
    if suffix == "bin":
        with (model_dir / "cameras.bin").open("rb") as f:
            (total,) = struct.unpack("<Q", exact(f, 8))
            for _ in range(total):
                cam_id, model_id, w, h = struct.unpack("<iiQQ", exact(f, 24))
                if model_id not in CAMERA_MODELS:
                    raise ValueError(f"Unsupported COLMAP camera model ID {model_id}")
                exact(f, CAMERA_MODELS[model_id] * 8)
                cameras[cam_id] = (int(w), int(h))
        with (model_dir / "images.bin").open("rb") as f:
            (total,) = struct.unpack("<Q", exact(f, 8))
            point_fmt = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
            for _ in range(total):
                row = struct.unpack("<i7di", exact(f, 64))
                iid = int(row[0]); q = np.array(row[1:5]); t = np.array(row[5:8]); cid = int(row[8])
                name = c_string(f)
                (num_obs,) = struct.unpack("<Q", exact(f, 8))
                if num_obs > 100_000_000:
                    raise ValueError("Implausible COLMAP observation count")
                raw = np.frombuffer(exact(f, 24 * num_obs), dtype=point_fmt)
                R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
                pixels = np.column_stack([raw["x"], raw["y"]]) if num_obs else np.zeros((0, 2))
                images[iid] = RegisteredImage(iid, name, cid, R, t, pixels, raw["id"].copy())
    else:
        for line in (model_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.split()
            cameras[int(row[0])] = (int(row[2]), int(row[3]))
        lines = (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
        lines = [x for x in lines if not x.lstrip().startswith("#")]
        for index in range(0, len(lines), 2):
            header = lines[index].strip()
            if not header:
                continue
            row = header.split()
            if len(row) < 10:
                raise ValueError(f"Invalid images.txt pose at line {index + 1}")
            obs = lines[index + 1].split() if index + 1 < len(lines) else []
            if len(obs) % 3:
                raise ValueError("Invalid images.txt observation triplets")
            xy = np.array([float(x) for j, x in enumerate(obs) if j % 3 != 2]).reshape(-1, 2)
            pids = np.array([int(obs[j]) for j in range(2, len(obs), 3)], dtype=np.int64)
            q = np.array([float(x) for x in row[1:5]])
            t = np.array([float(x) for x in row[5:8]])
            R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            iid = int(row[0])
            images[iid] = RegisteredImage(iid, row[9], int(row[8]), R, t, xy, pids)
    if not images:
        raise ValueError("No registered images in the model")

    target = choose_target(images, target_frame, image_name)
    wanted: set[int] = {int(p) for p in target.point_ids if p >= 0}
    if support_window > 0:
        for im in images.values():
            fid = frame_index(im.name)
            if (im.camera_id == target.camera_id and fid is not None
                    and abs(fid - target_frame) <= support_window):
                wanted.update(int(p) for p in im.point_ids if p >= 0)
    LOG.info("Reading %d relevant 3D tracks from points3D", len(wanted))
    points: dict[int, Point] = {}
    if suffix == "bin":
        with (model_dir / "points3D.bin").open("rb") as f:
            (total,) = struct.unpack("<Q", exact(f, 8))
            for _ in range(total):
                pid, x, y, z, _r, _g, _b, error, track_len = struct.unpack(
                    "<QdddBBBdQ", exact(f, 51)
                )
                if track_len > 100_000_000:
                    raise ValueError("Implausible COLMAP track length")
                if pid in wanted:
                    points[int(pid)] = Point(np.array([x, y, z]), float(error), int(track_len))
                f.seek(8 * track_len, 1)
    else:
        for line in (model_dir / "points3D.txt").open("r", encoding="utf-8"):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.split()
            pid = int(row[0])
            if pid in wanted:
                points[pid] = Point(np.array([float(v) for v in row[1:4]]),
                                    float(row[7]), (len(row) - 8) // 2)
    return cameras, images, points, suffix


def frame_index(name: str) -> int | None:
    match = re.search(r"(\d+)$", Path(name).stem)
    return int(match.group(1)) if match else None


def choose_target(images: dict[int, RegisteredImage], frame: int,
                  image_name: str | None) -> RegisteredImage:
    if image_name:
        candidates = [im for im in images.values() if im.name == image_name]
    else:
        candidates = [im for im in images.values() if frame_index(im.name) == frame]
        if len(candidates) > 1:
            c2 = [im for im in candidates if "image_2/" in im.name.replace("\\", "/")]
            if len(c2) == 1:
                candidates = c2
    if len(candidates) != 1:
        nearby = [im.name for im in images.values()
                  if frame_index(im.name) is not None and abs(frame_index(im.name) - frame) <= 5]
        raise ValueError(f"Expected exactly one image for frame={frame}, found {len(candidates)}. "
                         f"Nearby registered images: {nearby[:15]}. Use --image-name if ambiguous.")
    return candidates[0]


def read_calib(path: Path) -> dict[str, np.ndarray]:
    entries: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, colon, values = line.partition(":")
        if not colon:
            continue
        nums = np.fromstring(values, sep=" ")
        if nums.size == 12:
            entries[name.strip()] = nums.reshape(3, 4)
    for key in ("P0", "P2", "Tr"):
        if key not in entries:
            raise ValueError(f"Missing KITTI Odometry calib entry {key} in {path}")
    return entries


def gt_lidar_to_camera2(cal: dict[str, np.ndarray]) -> np.ndarray:
    """Matches SPADE-Calib evaluation.kitti.kitti_gt_camera_lidar()."""
    p0, p2 = cal["P0"], cal["P2"]
    c0 = -np.linalg.solve(p0[:, :3], p0[:, 3])
    c2 = -np.linalg.solve(p2[:, :3], p2[:, 3])
    T = np.eye(4)
    T[:3, :3] = cal["Tr"][:, :3]
    T[:3, 3] = cal["Tr"][:, 3] + c0 - c2
    return T


def gt_cam2_from_cam0(cal: dict[str, np.ndarray]) -> np.ndarray:
    p0, p2 = cal["P0"], cal["P2"]
    c0 = -np.linalg.solve(p0[:, :3], p0[:, 3])
    c2 = -np.linalg.solve(p2[:, :3], p2[:, 3])
    T = np.eye(4)
    T[:3, 3] = c0 - c2
    return T  # p_C2 = T_C2_C0 p_C0


def read_gt_poses(path: Path) -> list[np.ndarray]:
    poses = []
    for line_index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        vals = np.fromstring(line, sep=" ")
        if vals.size != 12:
            raise ValueError(f"KITTI poses.txt line {line_index}: expected 12 numbers")
        pose = np.eye(4)
        pose[:3, :] = vals.reshape(3, 4)
        poses.append(pose)
    if not poses:
        raise ValueError(f"No poses read from {path}")
    return poses


def validate_gt_pose_model(target: RegisteredImage, images: dict[int, RegisteredImage],
                           poses_cam0: list[np.ndarray], cal: dict[str, np.ndarray],
                           window: int, max_med_t: float, max_med_angle: float) -> dict:
    """Check relative camera motion *including metric scale*, invariant to world origin."""
    center_id = frame_index(target.name)
    if center_id is None or center_id >= len(poses_cam0):
        raise ValueError("Target frame ID not available in KITTI GT poses")
    T_C2_C0 = gt_cam2_from_cam0(cal)
    T_WC2_ref = poses_cam0[center_id] @ np.linalg.inv(T_C2_C0)
    T_mod_ref = target.T_wc
    report_rows = []
    selected = [im for im in images.values()
                if im.camera_id == target.camera_id and frame_index(im.name) is not None
                and frame_index(im.name) != center_id
                and abs(frame_index(im.name) - center_id) <= window]
    for im in selected:
        fid = frame_index(im.name)
        assert fid is not None
        if fid >= len(poses_cam0):
            continue
        T_gt_rel = np.linalg.inv(T_WC2_ref) @ (poses_cam0[fid] @ np.linalg.inv(T_C2_C0))
        T_md_rel = np.linalg.inv(T_mod_ref) @ im.T_wc
        t_diff = float(np.linalg.norm(T_gt_rel[:3, 3] - T_md_rel[:3, 3]))
        rotation_deg = float(np.degrees(np.linalg.norm(
            Rotation.from_matrix(T_gt_rel[:3, :3].T @ T_md_rel[:3, :3]).as_rotvec())))
        report_rows.append({"frame": fid, "translation_relative_diff_m": t_diff,
                            "rotation_relative_diff_deg": rotation_deg})
    if len(report_rows) < 2:
        raise ValueError("GT model validation needs >=2 neighboring registered frames; "
                         "adjust --pose-check-window or verify COLMAP images")
    t = np.array([r["translation_relative_diff_m"] for r in report_rows])
    r = np.array([r["rotation_relative_diff_deg"] for r in report_rows])
    passed = float(np.median(t)) <= max_med_t and float(np.median(r)) <= max_med_angle
    return {"passed": bool(passed), "pairs_checked": len(report_rows),
            "median_translation_relative_diff_m": float(np.median(t)),
            "median_rotation_relative_diff_deg": float(np.median(r)),
            "max_translation_relative_diff_m": float(t.max()),
            "max_rotation_relative_diff_deg": float(r.max()),
            "threshold_median_translation_m": max_med_t,
            "threshold_median_rotation_deg": max_med_angle,
            "note": "This checks camera relative motions/scale, not which image was used to triangulate. "
                    "A model with BA-refined poses may still pass; compare with COLMAP provenance.",
            "per_frame": sorted(report_rows, key=lambda x: x["frame"])}


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("depth_type") != "camera_z_m":
        raise ValueError("Expected camera_z_m in SPADE-Calib intrinsics")
    K = np.asarray(d["K"], dtype=float)
    distortion = np.asarray(d.get("distortion", []), dtype=float)
    w, h = int(d["width"]), int(d["height"])
    if K.shape != (3, 3) or not np.isfinite(K).all() or w <= 0 or h <= 0:
        raise ValueError("Invalid intrinsic calibration")
    return K, distortion, w, h


def project_to_image(xyz_c: np.ndarray, K: np.ndarray, distortion: np.ndarray) -> np.ndarray:
    if len(distortion):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install opencv-python for nonzero camera distortion") from exc
        pixels, _ = cv2.projectPoints(xyz_c.reshape(-1, 1, 3), np.zeros(3),
                                      np.zeros(3), K, distortion)
        return pixels.reshape(-1, 2)
    z = xyz_c[:, 2]
    xy = xyz_c[:, :2] / z[:, None]
    return (K[:2, :2] @ xy.T).T + K[:2, 2]


def collect_candidates(target: RegisteredImage, images: dict[int, RegisteredImage],
                       points: dict[int, Point], K: np.ndarray, distortion: np.ndarray,
                       width: int, height: int, args: argparse.Namespace):
    observation = {}  # point-id -> original / projected pixel location, direct wins
    frames_used = set()
    if args.support_window > 0:
        for im in images.values():
            fid = frame_index(im.name)
            if fid is None or abs(fid - args.frame) > args.support_window:
                continue
            if im.camera_id != target.camera_id:
                continue
            frames_used.add(fid)
            for pid in im.point_ids:
                if pid >= 0:
                    observation[int(pid)] = None  # project into target; target-only visibility unverified
    for xy, pid in zip(target.pixels, target.point_ids):
        if pid >= 0:
            observation[int(pid)] = xy.copy()  # actual target image observation
    frames_used.add(args.frame)

    xyz_w, xy_pixels, ids, is_direct = [], [], [], []
    target_ids = {int(p) for p in target.point_ids if p >= 0}
    for pid, xy in observation.items():
        p = points.get(pid)
        if p is None or p.track_length < args.min_track_length:
            continue
        if not np.isfinite(p.reproj_error_px) or p.reproj_error_px > args.max_reproj_error:
            continue
        xyz_c = target.R_cw @ p.xyz_w + target.t_cw
        if not np.isfinite(xyz_c).all() or not args.min_depth <= xyz_c[2] <= args.max_depth:
            continue
        if xy is None:
            xy = project_to_image(xyz_c[None, :], K, distortion)[0]
        u, v = xy
        if not (np.isfinite(xy).all() and 0 <= u < width and 0 <= v < height):
            continue
        if v < args.roi_y_min * height:
            continue
        xyz_w.append(xyz_c)
        xy_pixels.append(xy)
        ids.append(pid)
        is_direct.append(pid in target_ids)
    if not xyz_w:
        raise ValueError("No SfM 3D tracks after filters. Try --roi-y-min 0.45, "
                         "--support-window 5, --max-reproj-error 5; inspect target tracks.")
    return (np.asarray(xyz_w), np.asarray(xy_pixels), np.asarray(ids, dtype=np.int64),
            np.asarray(is_direct, dtype=bool), sorted(frames_used))


def load_mask(path: Path | None, uv: np.ndarray, width: int, height: int) -> np.ndarray:
    if path is None:
        return np.ones(len(uv), dtype=bool)
    from PIL import Image
    arr = np.asarray(Image.open(path).convert("L"))
    if arr.shape != (height, width):
        raise ValueError(f"Mask must be {width}x{height}, got {arr.shape[::-1]}")
    ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, width - 1)
    iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, height - 1)
    return arr[iy, ix] > 127


def plane_svd(points: np.ndarray) -> tuple[Plane, float]:
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    if normal[1] < 0:
        normal *= -1
    plane = Plane(normal, -float(normal @ center))
    residuals = points @ plane.normal + plane.offset_m
    return plane, float(np.sqrt(np.mean(residuals * residuals)))


def fit_ground_ransac(xyz: np.ndarray, uv: np.ndarray, args: argparse.Namespace,
                     width: int, height: int):
    if len(xyz) < args.min_inliers:
        raise ValueError(f"Only {len(xyz)} 3D points; need >= {args.min_inliers}")
    rng = np.random.default_rng(args.seed)
    cos_max_tilt = float(np.cos(np.deg2rad(args.max_normal_tilt_deg)))
    best_mask = None
    best_support = -1
    for _ in range(args.ransac_iters):
        tri = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        m = np.linalg.norm(n)
        if m < 1e-9:
            continue
        n = n / m
        if n[1] < 0:
            n = -n
        if n[1] < cos_max_tilt:
            continue
        d = -float(n @ tri[0])
        if not args.min_camera_ground_height <= -d <= args.max_camera_ground_height:
            continue
        mask = np.abs(xyz @ n + d) < args.ransac_threshold
        support = int(mask.sum())
        if support > best_support:
            best_support, best_mask = support, mask
    if best_mask is None or best_support < args.min_inliers:
        raise ValueError("No credible ground plane found. The GT SfM may lack road features; "
                         "inspect scatter/mask or use --support-window 5 / manual --mask.")

    mask = best_mask
    for _ in range(4):
        plane, rmse = plane_svd(xyz[mask])
        if plane.normal[1] < cos_max_tilt or not (args.min_camera_ground_height <=
                            -plane.offset_m <= args.max_camera_ground_height):
            raise ValueError("Refitted plane does not satisfy ground normal/height constraints")
        next_mask = np.abs(xyz @ plane.normal + plane.offset_m) < args.ransac_threshold
        if int(next_mask.sum()) < args.min_inliers:
            break
        if np.array_equal(next_mask, mask):
            break
        mask = next_mask
    plane, rmse = plane_svd(xyz[mask])
    if int(mask.sum()) < args.min_inliers:
        raise ValueError("Too few inliers after refinement")
    uv_in = uv[mask]
    span_u = float(np.ptp(uv_in[:, 0]) / width)
    span_v = float(np.ptp(uv_in[:, 1]) / height)
    if span_u < args.min_horizontal_span:
        raise ValueError(f"Ground inliers cover only {span_u:.3f} of image width. "
                         "Plane degeneracy possible; lower --min-horizontal-span only after inspecting.")
    return plane, mask, {"inlier_count": int(mask.sum()), "candidate_count": len(xyz),
                         "rmse_m": rmse, "horizontal_image_span_fraction": span_u,
                         "vertical_image_span_fraction": span_v,
                         "normal_tilt_from_camera_down_deg":
                         float(np.degrees(np.arccos(np.clip(plane.normal[1], -1, 1)))),
                         "estimated_camera_height_m": -plane.offset_m}


def read_matches(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("convention") != "T_camera_lidar" or not isinstance(d.get("matches"), list):
        raise ValueError("Expected SPADE-Calib ground_matches.json")
    return d["matches"]


def signed_plane_difference(ref: Plane, test: Plane) -> dict:
    # Both planes must be in same coordinate frame and metric units.
    s = 1.0 if np.dot(ref.normal, test.normal) >= 0 else -1.0
    normal = s * test.normal
    offset = s * test.offset_m
    angle = float(np.degrees(np.arccos(np.clip(float(ref.normal @ normal), -1, 1))))
    delta_d = float(ref.offset_m - offset)
    return {"normal_angle_deg": angle, "signed_offset_error_m": delta_d,
            "absolute_offset_error_m": abs(delta_d),
            "note": "Plane offsets measured at camera origin; nonparallel plane distance varies spatially."}



def gt_pose_accumulate_lidar(velodyne_dir: Path, target_frame: int, radius: int,
                             poses_c0: list[np.ndarray], cal: dict[str, np.ndarray],
                             T_camera2_lidar: np.ndarray, K: np.ndarray,
                             distortion: np.ndarray, width: int, height: int,
                             roi_y_min: float, pixel_mask: Path | None,
                             min_range: float, max_range: float) -> tuple[np.ndarray, dict]:
    """Independent KITTI *GT-pose* rigid LiDAR accumulation for matched camera FoV.

    This is NOT a ground-truth surface: point noise, moving objects, and intra-scan
    motion remain. Project with GT extrinsic only for an *evaluation* ROI.
    """
    if not velodyne_dir.is_dir():
        raise FileNotFoundError(velodyne_dir)
    if radius < 0:
        raise ValueError("scan radius must be nonnegative")
    T_C0_L = np.eye(4)
    T_C0_L[:3, :] = cal["Tr"]
    if target_frame >= len(poses_c0):
        raise ValueError("LiDAR target frame exceeds KITTI GT pose file")
    T_W_Lref = poses_c0[target_frame] @ T_C0_L
    T_Lref_W = np.linalg.inv(T_W_Lref)
    frames = range(max(0, target_frame - radius),
                   min(len(poses_c0), target_frame + radius + 1))
    clouds: list[np.ndarray] = []
    contributions: dict[str, dict[str, int]] = {}
    # Optional user-supplied 2D mask, independent of the current LiDAR cloud.
    mask_img = None
    if pixel_mask is not None:
        from PIL import Image
        mask_img = np.asarray(Image.open(pixel_mask).convert("L"))
        if mask_img.shape != (height, width):
            raise ValueError("Road mask size mismatch with camera intrinsics")
    for frame in frames:
        raw_path = velodyne_dir / f"{frame:06d}.bin"
        if not raw_path.is_file():
            raise FileNotFoundError(f"LiDAR source scan missing: {raw_path}")
        raw = np.fromfile(raw_path, dtype="<f4")
        if raw.size % 4 != 0:
            raise ValueError(f"LiDAR scan has non-4-column float32 records: {raw_path}")
        xyz = raw.reshape(-1, 4)[:, :3].astype(np.float64)
        valid = np.isfinite(xyz).all(axis=1)
        xyz = xyz[valid]
        ranges = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(ranges >= min_range) & (ranges <= max_range)]
        T_Lref_Li = T_Lref_W @ (poses_c0[frame] @ T_C0_L)
        xyz_lref = (T_Lref_Li[:3, :3] @ xyz.T).T + T_Lref_Li[:3, 3]
        xyz_camera = (T_camera2_lidar[:3, :3] @ xyz_lref.T).T + T_camera2_lidar[:3, 3]
        infront = (xyz_camera[:, 2] > 1.0) & (xyz_camera[:, 2] < max_range)
        xyz_lref, xyz_camera = xyz_lref[infront], xyz_camera[infront]
        uv = project_to_image(xyz_camera, K, distortion)
        u, v = uv[:, 0], uv[:, 1]
        choose = (np.isfinite(uv).all(axis=1) & (u >= 0) & (u < width) &
                  (v >= roi_y_min * height) & (v < height))
        if mask_img is not None:
            ix = np.clip(np.rint(u).astype(int), 0, width - 1)
            iy = np.clip(np.rint(v).astype(int), 0, height - 1)
            choose &= mask_img[iy, ix] > 127
        xyz_lref = xyz_lref[choose]
        clouds.append(xyz_lref)
        contributions[str(frame)] = {"raw_count": int(raw.size // 4),
                                     "in_eval_camera_roi": int(len(xyz_lref))}
    result = np.concatenate(clouds, axis=0) if clouds else np.empty((0, 3))
    if len(result) < 40:
        raise ValueError("Too few GT-accumulated LiDAR points in Camera evaluation ROI")
    return result, {"source_frames": list(frames), "point_count": int(len(result)),
                    "per_frame": contributions,
                    "pose_source": "KITTI poses (frame-aligned) + calib Tr",
                    "motion_model": "rigid, no per-point deskew",
                    "visibility": "camera 2D FoV and image-lower-ROI only; occlusion not verified"}


def fit_lidar_ground(xyz: np.ndarray, args: argparse.Namespace) -> tuple[Plane, np.ndarray, dict]:
    """RANSAC + SVD on LiDAR points in target LiDAR axes (Z is up)."""
    source_points = len(xyz)
    generator = np.random.default_rng(args.seed)
    if len(xyz) > args.max_lidar_fit_points:
        xyz = xyz[generator.choice(len(xyz), args.max_lidar_fit_points, replace=False)]
    if len(xyz) < args.min_lidar_ground_inliers:
        raise ValueError(f"Only {len(xyz)} LiDAR candidate points for plane fitting")
    best = None
    best_count = -1
    cos_max = float(np.cos(np.deg2rad(args.lidar_max_tilt_deg)))
    for _ in range(args.lidar_ransac_iters):
        tri = xyz[generator.choice(len(xyz), 3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-9:
            continue
        n = n / n_norm
        if n[2] < 0:
            n *= -1
        if n[2] < cos_max:
            continue
        d = -float(n @ tri[0])
        if not args.min_camera_ground_height <= d <= args.max_camera_ground_height:
            continue
        mask = np.abs(xyz @ n + d) < args.lidar_ransac_threshold
        count = int(np.sum(mask))
        if count > best_count:
            best, best_count = mask, count
    if best is None or best_count < args.min_lidar_ground_inliers:
        raise ValueError("No GT-pose LiDAR ground in camera ROI meets plane / support thresholds")
    mask = best
    for _ in range(4):
        centroid = xyz[mask].mean(axis=0)
        _, _, Vh = np.linalg.svd(xyz[mask] - centroid, full_matrices=False)
        n = Vh[-1]
        if n[2] < 0:
            n *= -1
        d = -float(n @ centroid)
        candidate = np.abs(xyz @ n + d) < args.lidar_ransac_threshold
        if np.array_equal(candidate, mask) or candidate.sum() < args.min_lidar_ground_inliers:
            break
        mask = candidate
    # Refit once more on the final support so plane and inlier mask correspond.
    centroid = xyz[mask].mean(axis=0)
    _, _, Vh = np.linalg.svd(xyz[mask] - centroid, full_matrices=False)
    n = Vh[-1]
    if n[2] < 0:
        n = -n
    plane = Plane(n, -float(n @ centroid))
    if plane.normal[2] < cos_max or not (args.min_camera_ground_height <= plane.offset_m
                                         <= args.max_camera_ground_height):
        raise ValueError("GT LiDAR plane refit violates ground orientation/height assumptions")
    err = xyz[mask] @ plane.normal + plane.offset_m
    return plane, xyz[mask], {"input_points_after_camera_roi": source_points,
                              "ransac_sampled_points": int(len(xyz)),
                              "inlier_count": int(mask.sum()),
                              "rmse_m": float(np.sqrt(np.mean(err * err))),
                              "orientation_prior": "LiDAR +Z up"}

def main() -> int:
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pa.add_argument("--model", type=Path,
                    default=Path.home() / "PROJECT/SPADE-Calib/results/kitti07_gt_sfm_compare/global/sparse")
    pa.add_argument("--frame", type=int, default=105)
    pa.add_argument("--image-name", help="Exact COLMAP registered image name if ambiguous")
    pa.add_argument("--gt-poses", type=Path, required=True,
                    help="KITTI Odometry GT poses/07.txt: each row T_world_camera0 (3x4)")
    pa.add_argument("--calib", type=Path, required=True,
                    help="KITTI Odometry calib/sequences/07/calib.txt (P0/P2/Tr)")
    pa.add_argument("--intrinsics", type=Path, required=True,
                    help="SPADE-Calib camera2_intrinsics.json")
    pa.add_argument("--matches", type=Path, help="Existing GLIM/DA2 ground_000105/ground_matches.json")
    pa.add_argument("--velodyne-dir", type=Path,
                    help="Raw KITTI Odometry sequence 07 Velodyne .bin directory; enables independent GT-pose LiDAR accumulation")
    pa.add_argument("--lidar-scan-radius", type=int, default=5,
                    help="Use target +/- N raw KITTI scans with GT poses")
    pa.add_argument("--lidar-min-range", type=float, default=0.8)
    pa.add_argument("--lidar-max-range", type=float, default=55.0)
    pa.add_argument("--max-lidar-fit-points", type=int, default=60000)
    pa.add_argument("--lidar-ransac-iters", type=int, default=420)
    pa.add_argument("--lidar-ransac-threshold", type=float, default=0.10)
    pa.add_argument("--min-lidar-ground-inliers", type=int, default=150)
    pa.add_argument("--lidar-max-tilt-deg", type=float, default=25.0)
    pa.add_argument("--image", type=Path, help="Optional raw KITTI image_2/000105.png for overlay")
    pa.add_argument("--mask", type=Path, help="Optional independent binary/manual road mask, target full resolution")
    pa.add_argument("--output-dir", type=Path, default=Path("./gt_sfm_ground_audit"))
    pa.add_argument("--support-window", type=int, default=0,
                    help="Use points tracked in +/-N frames, projecting to target. NOT all target-visible.")
    pa.add_argument("--pose-check-window", type=int, default=10)
    pa.add_argument("--pose-median-translation-max", type=float, default=0.10)
    pa.add_argument("--pose-median-rotation-max", type=float, default=0.20)
    pa.add_argument("--allow-non-gt-poses", action="store_true",
                    help="Diagnostic only: continue even if relative model poses differ from KITTI GT")
    pa.add_argument("--roi-y-min", type=float, default=0.52,
                    help="Lower ROI boundary as fraction of image height (heuristic, not label)")
    pa.add_argument("--min-track-length", type=int, default=2)
    pa.add_argument("--max-reproj-error", type=float, default=3.0)
    pa.add_argument("--min-depth", type=float, default=1.0)
    pa.add_argument("--max-depth", type=float, default=55.0)
    pa.add_argument("--ransac-iters", type=int, default=3000)
    pa.add_argument("--ransac-threshold", type=float, default=0.12, help="Inlier orthogonal distance in m")
    pa.add_argument("--min-inliers", type=int, default=18)
    pa.add_argument("--min-camera-ground-height", type=float, default=0.7)
    pa.add_argument("--max-camera-ground-height", type=float, default=3.0)
    pa.add_argument("--max-normal-tilt-deg", type=float, default=20.0)
    pa.add_argument("--min-horizontal-span", type=float, default=0.10)
    pa.add_argument("--seed", type=int, default=20261118)
    pa.add_argument("--no-plot", action="store_true")
    pa.add_argument("--verbose", action="store_true")
    args = pa.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    if args.frame < 0 or not 0 <= args.roi_y_min < 1:
        pa.error("--frame must be >=0 and --roi-y-min must be in [0,1)")
    if (args.support_window < 0 or args.ransac_iters < 1 or args.min_inliers < 3 or
            args.max_lidar_fit_points < 3 or args.lidar_ransac_iters < 1 or
            args.min_lidar_ground_inliers < 3 or args.lidar_scan_radius < 0):
        pa.error("Invalid window/iterations/inlier threshold")
    for path in (args.model, args.gt_poses, args.calib, args.intrinsics):
        if not path.exists():
            raise FileNotFoundError(f"Required path missing: {path}")
    K, distortion, width, height = load_intrinsics(args.intrinsics)
    cal = read_calib(args.calib)
    poses = read_gt_poses(args.gt_poses)
    # Select only tracks observed at target / nearby frames to limit RAM use.
    LOG.info("Reading COLMAP sparse model: %s", args.model)
    cameras, images, points, model_format = load_model(
        args.model, args.frame, args.image_name, args.support_window
    )
    target = choose_target(images, args.frame, args.image_name)
    if target.camera_id not in cameras:
        raise ValueError(f"Target camera_id {target.camera_id} missing")
    if cameras[target.camera_id] != (width, height):
        raise ValueError(f"Intrinsic/image dimensions mismatch: {cameras[target.camera_id]} vs {(width, height)}")
    LOG.info("Target: %s, tracks=%d, model points=%d", target.name,
             np.count_nonzero(target.point_ids >= 0), len(points))
    pose_report = validate_gt_pose_model(target, images, poses, cal,
                                         args.pose_check_window,
                                         args.pose_median_translation_max,
                                         args.pose_median_rotation_max)
    LOG.info("GT-pose check: %s | relative median t diff %.5fm / R diff %.5fdeg",
             pose_report["passed"], pose_report["median_translation_relative_diff_m"],
             pose_report["median_rotation_relative_diff_deg"])
    if not pose_report["passed"] and not args.allow_non_gt_poses:
        raise ValueError("This COLMAP model is NOT consistent enough with KITTI GT poses. "
                         f"Median t={pose_report['median_translation_relative_diff_m']:.3f}m, "
                         f"R={pose_report['median_rotation_relative_diff_deg']:.3f}deg. "
                         "Use true GT-pose-fixed model or --allow-non-gt-poses for diagnostic only.")

    xyz_c, uv, ids, direct, frames_used = collect_candidates(
        target, images, points, K, distortion, width, height, args
    )
    eligible = load_mask(args.mask, uv, width, height)
    xyz_c, uv, ids, direct = xyz_c[eligible], uv[eligible], ids[eligible], direct[eligible]
    plane_sfm, inliers, stats = fit_ground_ransac(xyz_c, uv, args, width, height)
    LOG.info("GT-pose SfM plane: n=%s d=%.6fm, support %d/%d, rmse=%.4fm",
             plane_sfm.normal, plane_sfm.offset_m, stats["inlier_count"],
             stats["candidate_count"], stats["rmse_m"])

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    gt_T = gt_lidar_to_camera2(cal)
    result = {
        "schema_version": 1,
        "kind": "gt_pose_sfm_ground_audit_not_ground_truth_segmentation",
        "inputs": {"model": str(args.model.resolve()), "model_format": model_format,
                   "target_image": target.name, "frame": args.frame,
                   "gt_poses": str(args.gt_poses.resolve()), "calib": str(args.calib.resolve()),
                   "intrinsics": str(args.intrinsics.resolve()),
                   "ground_matches": str(args.matches.resolve()) if args.matches else None,
                   "manual_mask": str(args.mask.resolve()) if args.mask else None,
                   "used_neighbor_projected_tracks": args.support_window > 0,
                   "frames_used": frames_used},
        "pose_model_verification": pose_report,
        "ground_estimation": {**stats, "plane_camera": plane_sfm.as_json(),
                              "target_observed_inliers": int(np.sum(inliers & direct)),
                              "neighbor_only_inliers": int(np.sum(inliers & ~direct)),
                              "ground_label_is_independently_verified": bool(args.mask is not None),
                              "warning": "Orientation/height and lower-image ROI are heuristics; a manual mask "
                                         "only marks selected pixels, not true 3D ground."},
        "T_camera2_lidar_kitti_gt": gt_T.tolist(),
        "gt_pose_lidar_input_dir": str(args.velodyne_dir.resolve()) if args.velodyne_dir else None,
        "comparisons": [],
        "limitations": ["GT camera poses do not provide ground-surface GT.",
                        "COLMAP track noise/triangulation, texture bias and occlusion remain.",
                        "Image y-ROI and horizontal-plane gate are not ground annotations.",
                        "Plane offsets compare at camera origin, not averaged surface distance.",
                        "GT extrinsic is used in audit only; never re-fit extrinsic with it."],
    }
    if args.velodyne_dir:
        lidar_xyz, accumulation_info = gt_pose_accumulate_lidar(
            args.velodyne_dir, args.frame, args.lidar_scan_radius, poses, cal, gt_T,
            K, distortion, width, height, args.roi_y_min, args.mask,
            args.lidar_min_range, args.lidar_max_range,
        )
        gt_lidar_plane, lidar_inliers, lidar_fit_stats = fit_lidar_ground(lidar_xyz, args)
        normal_cam = gt_T[:3, :3] @ gt_lidar_plane.normal
        gt_lidar_in_camera = Plane(
            normal_cam, gt_lidar_plane.offset_m - float(normal_cam @ gt_T[:3, 3]))
        result["independent_gt_pose_lidar_ground"] = {
            "accumulation": accumulation_info,
            "fit": lidar_fit_stats,
            "plane_lidar_frame": gt_lidar_plane.as_json(),
            "plane_camera_frame_using_GT_extrinsic": gt_lidar_in_camera.as_json(),
            "sfm_vs_gt_pose_lidar": signed_plane_difference(plane_sfm, gt_lidar_in_camera),
        }
        np.save(out / "gt_pose_lidar_ground_inliers.npy", lidar_inliers)
        LOG.info("GT-pose SfM vs GT-pose accumulated LiDAR: %.5fdeg, |offset| %.5fm",
                 result["independent_gt_pose_lidar_ground"]["sfm_vs_gt_pose_lidar"]["normal_angle_deg"],
                 result["independent_gt_pose_lidar_ground"]["sfm_vs_gt_pose_lidar"]["absolute_offset_error_m"])

    if args.matches:
        if not args.matches.is_file():
            raise FileNotFoundError(args.matches)
        for entry in read_matches(args.matches):
            cam = Plane(np.asarray(entry["camera"]["normal"]), float(entry["camera"]["offset_m"]))
            li = Plane(np.asarray(entry["lidar"]["normal"]), float(entry["lidar"]["offset_m"]))
            n_c = gt_T[:3, :3] @ li.normal
            lidar_in_cam = Plane(n_c, li.offset_m - float(n_c @ gt_T[:3, 3]))
            comparisons = {
                "match_id": entry["id"],
                "sfm_vs_da2_camera": signed_plane_difference(plane_sfm, cam),
                "sfm_vs_gt_transformed_lidar": signed_plane_difference(plane_sfm, lidar_in_cam),
                "da2_vs_gt_transformed_lidar": signed_plane_difference(cam, lidar_in_cam),
                "da2_plane_camera": cam.as_json(),
                "lidar_plane_in_camera_with_GT": lidar_in_cam.as_json(),
            }
            if args.velodyne_dir:
                comparisons["da2_vs_gt_pose_lidar"] = signed_plane_difference(cam, gt_lidar_in_camera)
                comparisons["glim_lidar_vs_gt_pose_lidar"] = signed_plane_difference(lidar_in_cam, gt_lidar_in_camera)
            result["comparisons"].append(comparisons)
            for key in ("sfm_vs_da2_camera", "sfm_vs_gt_transformed_lidar",
                        "da2_vs_gt_transformed_lidar"):
                rr = comparisons[key]
                LOG.info("%s: normal=%.4fdeg, |offset|=%.4fm", key,
                         rr["normal_angle_deg"], rr["absolute_offset_error_m"])

    np.savez_compressed(out / "gt_pose_sfm_ground_points.npz", xyz_camera=xyz_c,
                        image_xy=uv, point_id=ids, inlier=inliers,
                        directly_observed_in_target=direct)
    (out / "gt_pose_sfm_ground_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(16, 5), dpi=150)
            if args.image:
                image = plt.imread(args.image)
                if tuple(image.shape[:2]) != (height, width):
                    raise ValueError(f"Image shape {image.shape[:2]} != {(height, width)}")
                ax.imshow(image)
            else:
                ax.set_facecolor("#222222")
                ax.set_xlim(0, width)
                ax.set_ylim(height, 0)
            ax.scatter(uv[~inliers, 0], uv[~inliers, 1], s=8, c="orange",
                       alpha=.55, label=f"Candidate outliers ({(~inliers).sum()})")
            ax.scatter(uv[inliers, 0], uv[inliers, 1], s=9, c="lime",
                       alpha=.85, label=f"SfM ground ({inliers.sum()})")
            ax.set_title(f"GT-pose SfM / frame {args.frame:06d}: {inliers.sum()} inliers "
                         f"(RMSE={stats['rmse_m']:.3f} m), NOT ground-truth mask")
            ax.legend(loc="upper right")
            ax.set_xlabel("u (px)")
            ax.set_ylabel("v (px)")
            ax.set_aspect("equal")
            fig.tight_layout()
            fig.savefig(out / "gt_pose_sfm_ground_overlay.png")
            plt.close(fig)
        except ImportError:
            LOG.warning("matplotlib missing: result plots skipped")
    print(json.dumps({"output_dir": str(out), "pose_verified": pose_report["passed"],
                      "plane": plane_sfm.as_json(), "stats": stats,
                      "comparisons": result["comparisons"],
                      "gt_pose_lidar": result.get("independent_gt_pose_lidar_ground")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, OSError, KeyError, RuntimeError) as err:
        LOG.error("%s: %s", type(err).__name__, err)
        sys.exit(2)
