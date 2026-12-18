"""Clean Python front-end for the standalone C++ hku-mars/BALM2 optimizer,
including converged plane surfel export and ground/non-ground classification.
"""
from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

DEFAULT_BALM2_BIN = Path("/home/myungw00/PROJECT/BALM/standalone/balm2_cli")


@dataclass(frozen=True)
class BALM2Settings:
    voxel_size: float = 2.0
    outer_iters: int = 2
    min_range_m: float = 0.5
    max_range_m: float = 65.0
    downsample_leaf_m: float = 0.0
    eigen_ratio: float = 1.0 / 16.0
    export_planes: bool = True
    final_revoxel: bool = False
    binary: Path = DEFAULT_BALM2_BIN


@dataclass(frozen=True)
class BALM2Planes:
    """Converged BALM2 plane surfels in a 3D frame (world or anchor LiDAR frame)."""
    voxel_id: NDArray[np.int64]       # (M,)
    centroids: NDArray[np.float64]    # (M, 3)
    normals: NDArray[np.float64]      # (M, 3) unit vectors
    offsets: NDArray[np.float64]      # (M,) d = -n.c
    eigenvalues: NDArray[np.float64]  # (M, 3) l0 <= l1 <= l2
    thickness_m: NDArray[np.float64]  # (M,) sqrt(l0)
    planarity: NDArray[np.float64]    # (M,) l0 / l1
    n_points: NDArray[np.int64]       # (M,)
    n_scans: NDArray[np.int64]        # (M,)
    labels: tuple[str, ...] | None = None  # optional: 'ground' | 'wall' | 'other'

    @property
    def count(self) -> int:
        return int(len(self.voxel_id))


@dataclass(frozen=True)
class BALM2Result:
    poses_world_lidar: NDArray[np.float64]  # (N, 4, 4)
    meta: dict
    stdout: str
    planes_world: BALM2Planes | None = None


def _load_planes_csv(path: Path) -> BALM2Planes:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    if not rows:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        emptyi = np.empty((0,), dtype=np.int64)
        return BALM2Planes(emptyi, empty3, empty3, empty1, empty3, empty1, empty1, emptyi, emptyi)
    return BALM2Planes(
        voxel_id=np.array([int(r["voxel_id"]) for r in rows], dtype=np.int64),
        centroids=np.array([[float(r["cx"]), float(r["cy"]), float(r["cz"])] for r in rows], dtype=np.float64),
        normals=np.array([[float(r["nx"]), float(r["ny"]), float(r["nz"])] for r in rows], dtype=np.float64),
        offsets=np.array([float(r["d"]) for r in rows], dtype=np.float64),
        eigenvalues=np.array([[float(r["l0"]), float(r["l1"]), float(r["l2"])] for r in rows], dtype=np.float64),
        thickness_m=np.array([float(r["thickness_m"]) for r in rows], dtype=np.float64),
        planarity=np.array([float(r["planarity"]) for r in rows], dtype=np.float64),
        n_points=np.array([int(r["n_points"]) for r in rows], dtype=np.int64),
        n_scans=np.array([int(r["n_scans"]) for r in rows], dtype=np.int64),
    )


def transform_and_classify_planes(
    planes_world: BALM2Planes,
    T_world_anchor: NDArray[np.float64],
    *,
    ground_nz_min: float = 0.90,
    ground_z_range: tuple[float, float] = (-2.6, -1.0),
    wall_nz_max: float = 0.35,
) -> BALM2Planes:
    """Transform world-frame BALM2 planes into an anchor LiDAR frame (X forward, Y left, Z up)
    and classify each plane voxel into 'ground', 'wall', or 'other'.

    Normals are oriented consistently:
      - ground: +Z (upward)
      - wall/other: pointing toward the anchor sensor origin (-c . n > 0)
    """
    T_aw = np.linalg.inv(np.asarray(T_world_anchor, dtype=np.float64))
    R = T_aw[:3, :3]
    t = T_aw[:3, 3]
    c = planes_world.centroids @ R.T + t
    n = planes_world.normals @ R.T
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    labels = []
    for i in range(len(c)):
        abs_nz = abs(n[i, 2])
        if abs_nz >= ground_nz_min and ground_z_range[0] <= c[i, 2] <= ground_z_range[1]:
            labels.append("ground")
            if n[i, 2] < 0:
                n[i] = -n[i]
        elif abs_nz <= wall_nz_max:
            labels.append("wall")
            if np.dot(n[i], c[i]) > 0:
                n[i] = -n[i]
        else:
            labels.append("other")
            if np.dot(n[i], c[i]) > 0:
                n[i] = -n[i]

    d = -np.einsum("ij,ij->i", n, c)
    return BALM2Planes(
        voxel_id=planes_world.voxel_id.copy(),
        centroids=c,
        normals=n,
        offsets=d,
        eigenvalues=planes_world.eigenvalues.copy(),
        thickness_m=planes_world.thickness_m.copy(),
        planarity=planes_world.planarity.copy(),
        n_points=planes_world.n_points.copy(),
        n_scans=planes_world.n_scans.copy(),
        labels=tuple(labels),
    )


def save_planes_csv(path: Path, planes: BALM2Planes) -> None:
    cols = [
        "voxel_id", "label", "cx", "cy", "cz", "nx", "ny", "nz", "d",
        "l0", "l1", "l2", "thickness_m", "planarity", "n_points", "n_scans",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(planes.count):
            lbl = planes.labels[i] if planes.labels is not None else ""
            w.writerow([
                int(planes.voxel_id[i]), lbl,
                f"{planes.centroids[i,0]:.6f}", f"{planes.centroids[i,1]:.6f}", f"{planes.centroids[i,2]:.6f}",
                f"{planes.normals[i,0]:.6f}", f"{planes.normals[i,1]:.6f}", f"{planes.normals[i,2]:.6f}",
                f"{planes.offsets[i]:.6f}",
                f"{planes.eigenvalues[i,0]:.8f}", f"{planes.eigenvalues[i,1]:.8f}", f"{planes.eigenvalues[i,2]:.8f}",
                f"{planes.thickness_m[i]:.6f}", f"{planes.planarity[i]:.6f}",
                int(planes.n_points[i]), int(planes.n_scans[i]),
            ])


def save_planes_ply(path: Path, planes: BALM2Planes) -> None:
    """Save plane centroids + normals + RGB class color as ASCII PLY for CloudCompare.
    Colors: ground=green, wall(X-normal)=red, wall(Y-normal)=blue, other=gray.
    """
    n = planes.count
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for i in range(n):
        lbl = planes.labels[i] if planes.labels is not None else "other"
        if lbl == "ground":
            r, g, b = 40, 220, 60
        elif lbl == "wall":
            if abs(planes.normals[i, 0]) >= abs(planes.normals[i, 1]):
                r, g, b = 235, 60, 60   # X-dominant wall (forward/back facing)
            else:
                r, g, b = 60, 120, 240  # Y-dominant wall (left/right facing)
        else:
            r, g, b = 160, 160, 160
        c = planes.centroids[i]
        nv = planes.normals[i]
        lines.append(f"{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} {nv[0]:.5f} {nv[1]:.5f} {nv[2]:.5f} {r} {g} {b}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_balm2(
    scan_paths: Sequence[Path],
    initial_poses_world_lidar: NDArray[np.float64],
    settings: BALM2Settings = BALM2Settings(),
) -> BALM2Result:
    """Run official C++ BALM2 on a sequence of KITTI .bin scans and initial SE(3) poses."""
    poses = np.asarray(initial_poses_world_lidar, dtype=np.float64)
    n = len(scan_paths)
    if poses.shape != (n, 4, 4) or n < 2:
        raise ValueError(f"Expected ({n}, 4, 4) poses for {n} scans, got {poses.shape}")
    if not settings.binary.is_file():
        raise FileNotFoundError(f"BALM2 binary not found: {settings.binary}")

    with tempfile.TemporaryDirectory(prefix="balm2_") as tmpdir:
        tmp = Path(tmpdir)
        manifest = tmp / "manifest.txt"
        out_poses = tmp / "refined_poses.txt"
        out_meta = tmp / "meta.json"
        out_planes = tmp / "planes.csv"

        lines = []
        for p, T in zip(scan_paths, poses):
            vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
            lines.append(f"{Path(p).resolve()} {vals}")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            str(settings.binary),
            "--manifest", str(manifest),
            "--out-poses", str(out_poses),
            "--out-meta", str(out_meta),
            "--voxel-size", str(settings.voxel_size),
            "--outer-iters", str(settings.outer_iters),
            "--min-range", str(settings.min_range_m),
            "--max-range", str(settings.max_range_m),
            "--downsample", str(settings.downsample_leaf_m),
            "--eigen-ratio", str(settings.eigen_ratio),
        ]
        if settings.export_planes:
            cmd.extend(["--out-planes", str(out_planes)])
        if settings.final_revoxel:
            cmd.append("--final-revoxel")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"BALM2 failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        raw = np.loadtxt(out_poses, dtype=np.float64, ndmin=2)
        if raw.shape != (n, 12) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid BALM2 output poses shape: {raw.shape}")
        refined = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
        refined[:, :3, :] = raw.reshape(n, 3, 4)
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        planes = _load_planes_csv(out_planes) if settings.export_planes and out_planes.is_file() else None
        return BALM2Result(poses_world_lidar=refined, meta=meta, stdout=proc.stdout, planes_world=planes)
