#!/usr/bin/env python3
"""SPADE-EXP-113 shared contract, constants, read-only loaders, and utilities.

Strictly read-only on src/, prior results/*, prior exp104..112 scripts, and raw caches.
Sets single-thread BLAS/OMP env vars BEFORE importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into matching, plane selection, frame selection,
or optimization).
"""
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
import hashlib
import json
import math
import sqlite3
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE
from exp106_common import get_seq_w2_specs
from exp110_common import EXP106_CACHE, EXP107_CACHE, EXP108_CACHE, CACHE_DIR as EXP110_CACHE

# ---------------------------------------------------------------------------
# Frozen Paths & Config
# ---------------------------------------------------------------------------
CONFIG_VERSION: str = "exp113_v1"
PYCOLMAP_ROOT = Path("/home/myungw00/PROJECT/pycolmap")
KITTI_ROOT = Path("/media/myungw00/256GB_SSD/kitti")
EXP111_CKPT_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp111_cache/ckpt"
)
EXP112_OUT_DIR = ROOT / "results/exp112_dt_refinement_audit_20261229"
EXP113_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/56005a5d-bfd3-4c27-a743-c8738eb46310/scratch/exp113_cache"
)
OUT_DIR = ROOT / "results/exp113_feature_recovery_dt_scaling_20261229"
PART_A_DIR = OUT_DIR / "part_a_sfm_survival"
PART_B_DIR = OUT_DIR / "part_b_plane_recovery"
PART_C_DIR = OUT_DIR / "part_c_dt_scaling"

COLMAP_PAIR_ID_DIV = 2147483647

SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
}

# Frozen DT constants (exact mirror of eval_p1_ablation_all11 / exp112_common)
DT_BUDGETS: tuple[str, ...] = ("F24", "F48", "F96", "F192", "F384", "FALL")
DT_BUDGET_COUNTS: dict[str, int | None] = {
    "F24": 24,
    "F48": 48,
    "F96": 96,
    "F192": 192,
    "F384": 384,
    "FALL": None,
}
DT_MAX_PTS_PER_FRAME: int = 600
DT_MAX_ADJ_DEG: float = 1.5
DT_CANNY_LO: int = 60
DT_CANNY_HI: int = 150
DT_IMG_BLUR_KSIZE: tuple[int, int] = (3, 3)
DT_IMG_BLUR_SIGMA: float = 0.8
DT_MAP_BLUR_KSIZE: tuple[int, int] = (3, 3)
DT_MAP_BLUR_SIGMA: float = 0.7
DT_DIST_MASK: int = 5
DT_RANGE_JUMP_M: float = 0.6
DT_BOX_X: tuple[float, float] = (3.0, 28.0)
DT_BOX_ABS_Y: float = 18.0
DT_BOX_MIN_Z: float = -1.2
DT_MIN_PTS_PER_FRAME: int = 20

DT_OUTER_ITERS: int = 2
DT_F_SCALE_PX: float = 3.0
DT_GATE_PX: float = 15.0
DT_MIN_ACTIVE: int = 50
DT_Z_ACTIVE_MIN: float = 2.0
DT_BORDER_PX: float = 2.0
DT_OOB_Z_MIN: float = 1.0
DT_OOB_Z_PENALTY_SCALE: float = 20.0
DT_DIFF_STEP: float = 1e-4
DT_MAX_NFEV: int = 45
DT_FTOL: float = 1e-7
DT_XTOL: float = 1e-7

# Plane recovery constants (strictly GT-free)
PLANE_GROUP_NAMES: dict[int, str] = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}
MIN_GRAZING_COS: float = 0.174  # cos(80 deg)
MIN_DEPTH_M: float = 1.0
MAX_DEPTH_M: float = 80.0
PATCH_MARGIN_M: float = 0.35
AMBIGUITY_DEPTH_GAP_M: float = 0.40
OCCLUSION_TOL_M: float = 0.60
DEFAULT_PIXEL_NOISE_SIGMA: float = 1.0

# EXP-112 baseline reference (E2_PGO_WIN / M0_LEGACY / R0_BASELINE)
EXP112_REF_MEAN_I1 = {"t_cm": 3.1606, "r_deg": 0.1572, "t_lt_5": 10, "joint": 8}
EXP112_REF_MEAN_I2 = {"t_cm": 3.1181, "r_deg": 0.1821, "t_lt_5": 9, "joint": 6}


def get_config_dict() -> dict[str, Any]:
    return {
        "config_version": CONFIG_VERSION,
        "dt_budgets": list(DT_BUDGETS),
        "dt_max_pts_per_frame": DT_MAX_PTS_PER_FRAME,
        "dt_outer_iters": DT_OUTER_ITERS,
        "dt_f_scale_px": DT_F_SCALE_PX,
        "dt_gate_px": DT_GATE_PX,
        "dt_diff_step": DT_DIFF_STEP,
        "dt_max_nfev": DT_MAX_NFEV,
        "dt_ftol": DT_FTOL,
        "dt_xtol": DT_XTOL,
        "min_grazing_cos": MIN_GRAZING_COS,
        "min_depth_m": MIN_DEPTH_M,
        "max_depth_m": MAX_DEPTH_M,
        "patch_margin_m": PATCH_MARGIN_M,
        "ambiguity_depth_gap_m": AMBIGUITY_DEPTH_GAP_M,
        "occlusion_tol_m": OCCLUSION_TOL_M,
        "default_pixel_noise_sigma": DEFAULT_PIXEL_NOISE_SIGMA,
    }


def get_config_hash() -> str:
    payload = json.dumps(get_config_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


CONFIG_HASH: str = get_config_hash()


# ---------------------------------------------------------------------------
# Generic Serialization & Checkpoint Utilities
# ---------------------------------------------------------------------------
def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Unserializable type: {type(obj)}")


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def file_stat_sig(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    st = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": int(st.st_size),
        "mtime": float(st.st_mtime),
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=json_default, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def is_checkpoint_valid(ckpt_json: Path, expected_inputs: list[Path] | None = None) -> bool:
    if not ckpt_json.is_file():
        return False
    try:
        d = json.loads(ckpt_json.read_text(encoding="utf-8"))
    except Exception:
        return False
    if d.get("config_hash") != CONFIG_HASH:
        return False
    if d.get("status") != "ok":
        return False
    if expected_inputs:
        saved = {s["path"]: s for s in d.get("input_sigs", []) if "path" in s}
        for p in expected_inputs:
            cur = file_stat_sig(p)
            prev = saved.get(str(p))
            if prev is None or prev.get("size") != cur.get("size"):
                return False
    return True


def peak_rss_mib() -> float:
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# ---------------------------------------------------------------------------
# SE(3) & Error Metrics
# ---------------------------------------------------------------------------
def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (qw, qx, qy, qz) -> 3x3 rotation matrix."""
    qw, qx, qy, qz = [float(x) for x in qvec]
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose_diff_metrics(X_a: np.ndarray, X_b: np.ndarray) -> dict[str, Any]:
    """Translation (camera frame, X_a - X_b) and SO(3) geodesic rotation difference."""
    A = np.asarray(X_a, dtype=np.float64)
    B = np.asarray(X_b, dtype=np.float64)
    dt = A[:3, 3] - B[:3, 3]
    dR = A[:3, :3] @ B[:3, :3].T
    tr_val = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
    dR_rad = float(math.acos(tr_val))
    rotvec_deg = np.rad2deg(Rotation.from_matrix(dR).as_rotvec())
    return {
        "dt_m": [float(v) for v in dt],
        "dt_cm": [float(v * 100.0) for v in dt],
        "dt_norm_m": float(np.linalg.norm(dt)),
        "dt_norm_cm": float(np.linalg.norm(dt) * 100.0),
        "dR_rad": dR_rad,
        "dR_deg": float(math.degrees(dR_rad)),
        "rotvec_deg": [float(v) for v in rotvec_deg],
    }


def eval_pose_vs_gt(X: np.ndarray, X_gt: np.ndarray) -> dict[str, Any]:
    d = pose_diff_metrics(X, X_gt)
    return {
        "t_cm": d["dt_norm_cm"],
        "r_deg": d["dR_deg"],
        "tx_cm": d["dt_cm"][0],
        "ty_cm": d["dt_cm"][1],
        "tz_cm": d["dt_cm"][2],
        "rx_deg": d["rotvec_deg"][0],
        "ry_deg": d["rotvec_deg"][1],
        "rz_deg": d["rotvec_deg"][2],
        "t_lt_2": int(d["dt_norm_cm"] < 2.0),
        "t_lt_3": int(d["dt_norm_cm"] < 3.0),
        "t_lt_5": int(d["dt_norm_cm"] < 5.0),
        "t_lt_10": int(d["dt_norm_cm"] < 10.0),
        "r_lt_01": int(d["dR_deg"] < 0.1),
        "r_lt_02": int(d["dR_deg"] < 0.2),
        "joint_ok": int(d["dt_norm_cm"] < 5.0 and d["dR_deg"] < 0.2),
    }


def reconstruct_legacy_dt_fids(n_total_frames: int, n_keyframes: int = 24) -> list[int]:
    """Exact replica of frame ID generation inside extract_dt_frames_angular."""
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    n_k = min(n_keyframes, f_end - f_start)
    return sorted(set(np.linspace(f_start, f_end, n_k).round().astype(int).tolist()))


def decode_pair_id(pair_id: int) -> tuple[int, int]:
    """Decode COLMAP pair_id -> (image_id1, image_id2)."""
    pid = int(pair_id)
    i2 = pid % COLMAP_PAIR_ID_DIV
    i1 = (pid - i2) // COLMAP_PAIR_ID_DIV
    return int(i1), int(i2)


# ---------------------------------------------------------------------------
# COLMAP Read-Only Loaders (preserving ALL point2D indices 1-to-1 with DB)
# ---------------------------------------------------------------------------
def get_colmap_dir(seq: str) -> Path:
    return PYCOLMAP_ROOT / f"output_kitti{seq}_ov5"


def get_colmap_db_path(seq: str) -> Path:
    return get_colmap_dir(seq) / "database.db"


def get_colmap_sparse_dir(seq: str) -> Path:
    return get_colmap_dir(seq) / "sparse/0"


def open_colmap_db_readonly(seq: str) -> sqlite3.Connection:
    db_path = get_colmap_db_path(seq)
    if not db_path.is_file():
        raise FileNotFoundError(f"COLMAP database.db not found for Seq {seq}: {db_path}")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def load_raw_colmap_cameras(path: Path) -> dict[int, dict[str, Any]]:
    models = {
        0: ("SIMPLE_PINHOLE", 3),
        1: ("PINHOLE", 4),
        2: ("SIMPLE_RADIAL", 4),
        3: ("RADIAL", 5),
        4: ("OPENCV", 8),
    }
    out: dict[int, dict[str, Any]] = {}
    with Path(path).open("rb") as f:
        n_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_cams):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            mname, n_params = models[mid]
            params = np.array(struct.unpack("<" + "d" * n_params, f.read(8 * n_params)), dtype=np.float64)
            if mname in ("PINHOLE", "OPENCV"):
                fx, fy, cx, cy = params[:4]
            else:
                fx = fy = params[0]
                cx, cy = params[1:3]
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            out[int(cid)] = {
                "camera_id": int(cid),
                "model_id": int(mid),
                "model_name": mname,
                "width": int(w),
                "height": int(h),
                "params": params,
                "K": K,
            }
    return out


def load_raw_colmap_images(path: Path) -> dict[int, dict[str, Any]]:
    """Parse COLMAP images.bin preserving ALL n_pts2d rows so kp_idx aligns 1-to-1 with database.db.

    Returns dict keyed by COLMAP image_id.
    """
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
    out: dict[int, dict[str, Any]] = {}
    with Path(path).open("rb") as f:
        n_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_imgs):
            v = struct.unpack("<i4d3di", f.read(64))
            image_id = int(v[0])
            qvec = np.array(v[1:5], dtype=np.float64)
            t_cw = np.array(v[5:8], dtype=np.float64)
            camera_id = int(v[8])
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch:
                    raise ValueError(f"Truncated image name in {path}")
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            n_pts2d = struct.unpack("<Q", f.read(8))[0]
            arr = np.frombuffer(f.read(n_pts2d * 24), dtype=dt)
            xy = np.column_stack((arr["x"], arr["y"])).astype(np.float64, copy=True) if n_pts2d else np.empty((0, 2), dtype=np.float64)
            pids = arr["pid"].astype(np.int64, copy=True) if n_pts2d else np.empty(0, dtype=np.int64)
            fid = int(Path(name).stem)
            out[image_id] = {
                "image_id": image_id,
                "name": name,
                "fid": fid,
                "camera_id": camera_id,
                "qvec": qvec,
                "R_cw": qvec_to_rotmat(qvec),
                "t_cw": t_cw,
                "xy": xy,
                "pids": pids,
                "n_pts2d": int(n_pts2d),
            }
    return out


def load_raw_colmap_points3d_summary(path: Path) -> dict[int, dict[str, Any]]:
    """Parse points3D.bin returning point_id -> xyz, rgb, error, track_len, image_ids, point2D_idxs."""
    out: dict[int, dict[str, Any]] = {}
    with Path(path).open("rb") as f:
        n_pts = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_pts):
            hdr = struct.unpack("<Q3d3Bd", f.read(43))
            pid = int(hdr[0])
            xyz = np.array(hdr[1:4], dtype=np.float64)
            error = float(hdr[7])
            track_len = struct.unpack("<Q", f.read(8))[0]
            tbuf = f.read(track_len * 8)
            tr = np.frombuffer(tbuf, dtype=np.dtype([("image_id", "<i4"), ("pt2d_idx", "<i4")]))
            out[pid] = {
                "pid": pid,
                "xyz": xyz,
                "error": error,
                "track_len": int(track_len),
                "image_ids": tr["image_id"].astype(np.int64, copy=True),
                "pt2d_idxs": tr["pt2d_idx"].astype(np.int64, copy=True),
            }
    return out


# ---------------------------------------------------------------------------
# Sequence Baseline & Geometry Bundle Loader (strictly read-only)
# ---------------------------------------------------------------------------
def load_kitti_times_s(seq: str) -> np.ndarray:
    return np.loadtxt(KITTI_ROOT / f"data_odometry_calib/sequences/{seq}/times.txt", dtype=np.float64)


def load_seq_baseline_bundle(seq: str, *, load_patches: bool = True, load_sfm_cache: bool = False) -> dict[str, Any]:
    """Load baseline poses, PGO trajectory, E2_PGO_WIN planes + finite hulls, and optional SfM cache."""
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    ckpt = json.loads((EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json").read_text(encoding="utf-8"))
    z_pgo = np.load(EXP106_CACHE / f"pgo_seq_{seq}.npz")

    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
    w2_specs, _ = get_seq_w2_specs(boundaries)

    pgo_fids = np.asarray(z_pgo["frame_ids"], dtype=np.int64)
    pgo_T_opt = np.asarray(z_pgo["T_opt"], dtype=np.float64)
    fid_to_pgo_pose = {int(f): pgo_T_opt[i] for i, f in enumerate(pgo_fids)}

    # Unpack E2_PGO_WIN planes & exp110 finite patch hulls
    z_planes = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")
    z_hulls = np.load(EXP110_CACHE / f"patch_hull_seq_{seq}_E2_PGO_WIN.npz") if load_patches else None

    windows: list[dict[str, Any]] = []
    for wi, sp in enumerate(w2_specs):
        seg_id = int(sp.seg_id)
        win_id = int(sp.win_id)
        anchor = int(sp.anchor_frame)
        win_fids = [int(f) for f in sp.frame_ids]
        start_f = min(win_fids) if win_fids else anchor
        end_f = max(win_fids) if win_fids else anchor
        pkey = f"E2_PGO_WIN_s{seg_id:02d}_w{win_id:02d}"

        if f"{pkey}_c" in z_planes:
            plane_c = np.asarray(z_planes[f"{pkey}_c"], dtype=np.float64)
            plane_n = np.asarray(z_planes[f"{pkey}_n"], dtype=np.float64)
            plane_d = np.asarray(z_planes[f"{pkey}_d"], dtype=np.float64) if f"{pkey}_d" in z_planes else -np.einsum("ij,ij->i", plane_n, plane_c)
            plane_th = np.asarray(z_planes[f"{pkey}_th"], dtype=np.float64) if f"{pkey}_th" in z_planes else np.full(len(plane_c), 0.05)
            plane_npts = np.asarray(z_planes[f"{pkey}_npts"], dtype=np.int64) if f"{pkey}_npts" in z_planes else np.zeros(len(plane_c), dtype=np.int64)
            plane_extent = np.asarray(z_planes[f"{pkey}_extent_m"], dtype=np.float64) if f"{pkey}_extent_m" in z_planes else np.full(len(plane_c), 2.0)
            plane_prad = np.asarray(z_planes[f"{pkey}_patch_radius_m"], dtype=np.float64) if f"{pkey}_patch_radius_m" in z_planes else plane_extent * 0.5
        else:
            plane_c = np.empty((0, 3), dtype=np.float64)
            plane_n = np.empty((0, 3), dtype=np.float64)
            plane_d = np.empty(0, dtype=np.float64)
            plane_th = np.empty(0, dtype=np.float64)
            plane_npts = np.empty(0, dtype=np.int64)
            plane_extent = np.empty(0, dtype=np.float64)
            plane_prad = np.empty(0, dtype=np.float64)

        # Normalize plane normals safely (note: planes_seq_*.npz is stored in WORLD frame!)
        if len(plane_n):
            nrm = np.maximum(np.linalg.norm(plane_n, axis=1, keepdims=True), 1e-12)
            plane_n = plane_n / nrm
            plane_d = -np.einsum("ij,ij->i", plane_n, plane_c)

        # Plane group classification in anchor frame: 0=Ground, 1=Wall_X, 2=Wall_Y
        plane_grp = np.zeros(len(plane_n), dtype=np.int64)
        if len(plane_n):
            T_wa = fid_to_pgo_pose.get(anchor)
            n_for_grp = (plane_n @ T_wa[:3, :3]) if T_wa is not None else plane_n
            abs_n = np.abs(n_for_grp)
            is_gnd = abs_n[:, 2] >= 0.707
            is_wx = (~is_gnd) & (abs_n[:, 0] >= abs_n[:, 1])
            plane_grp = np.where(is_gnd, 0, np.where(is_wx, 1, 2)).astype(np.int64)

        win_rec: dict[str, Any] = {
            "wi": wi,
            "seg_idx": seg_id,
            "win_idx": win_id,
            "anchor_frame": anchor,
            "start_frame": start_f,
            "end_frame": end_f,
            "frame_ids": np.asarray(win_fids, dtype=np.int64),
            "planes_frame": "world",
            "plane_c": plane_c,
            "plane_n": plane_n,
            "plane_d": plane_d,
            "plane_th": plane_th,
            "plane_npts": plane_npts,
            "plane_extent_m": plane_extent,
            "plane_patch_radius_m": plane_prad,
            "plane_grp": plane_grp,
            "tree": cKDTree(plane_c) if len(plane_c) else None,
        }

        if z_hulls is not None and f"{pkey}_hull_valid" in z_hulls:
            win_rec["U_w"] = np.asarray(z_hulls[f"{pkey}_U_w"], dtype=np.float64)
            win_rec["n_phys_w"] = np.asarray(z_hulls[f"{pkey}_n_phys_w"], dtype=np.float64)
            win_rec["hull_valid"] = np.asarray(z_hulls[f"{pkey}_hull_valid"], dtype=bool)
            win_rec["hull_uv"] = np.asarray(z_hulls[f"{pkey}_hull_uv"], dtype=np.float64)
            win_rec["hull_nverts"] = np.asarray(z_hulls[f"{pkey}_hull_nverts"], dtype=np.int64)
            win_rec["hull_extent"] = np.asarray(z_hulls[f"{pkey}_extent"], dtype=np.float64)
            win_rec["sensor_side_frac"] = np.asarray(z_hulls[f"{pkey}_sensor_side_frac"], dtype=np.float64)

        windows.append(win_rec)

    out: dict[str, Any] = {
        "seq": seq,
        "K": np.asarray(z_base["K"], dtype=np.float64),
        "X_he": np.asarray(ckpt["X_he_4x4"], dtype=np.float64),
        "X_pre": np.asarray(ckpt["X_pre_4x4"], dtype=np.float64),
        "X_c3": np.asarray(ckpt["X_c3_4x4"], dtype=np.float64),
        "X_dt": np.asarray(ckpt["X_dt_4x4"], dtype=np.float64),
        "X_gt": np.asarray(z_base["X_gt"], dtype=np.float64),
        "s_ref": float(np.asarray(z_base["s_ref"]).item()),
        "alpha_k": np.asarray(z_base["alpha_k_per_seg"], dtype=np.float64),
        "boundaries": boundaries,
        "w2_specs": w2_specs,
        "T_glim": T_glim,
        "pgo_fids": pgo_fids,
        "pgo_T_opt": pgo_T_opt,
        "fid_to_pgo_pose": fid_to_pgo_pose,
        "n_frames": len(T_glim),
        "col_registered": np.asarray(z_base["col_registered"], dtype=bool),
        "windows": windows,
        "lidar_dir": KITTI_ROOT / f"data_odometry_velodyne/sequences/{seq}/velodyne",
        "img_dir": KITTI_ROOT / f"data_odometry_color/sequences/{seq}/image_2",
        "times_path": KITTI_ROOT / f"data_odometry_calib/sequences/{seq}/times.txt",
        "exp111_calib_row": ckpt["calib_row"],
        "exp111_c3_diag": ckpt.get("c3_diag", {}),
        "exp111_dt_diag": ckpt.get("dt_diag", {}),
    }

    if load_sfm_cache:
        sfm_p = EXP108_CACHE / f"sfm_cache_seq_{seq}.npz"
        out["sfm_cache"] = np.load(sfm_p) if sfm_p.is_file() else None
    return out
