#!/usr/bin/env python3
"""SPADE-EXP-114 shared constants, SE(3) math, failure taxonomy, and I/O helpers.

Strictly diagnostic/ablation-only and read-only on src/, prior results/*, and prior
exp104..113 scripts. Sets single-thread BLAS/OMP/OpenCV env vars prior to imports.
GT is strictly post-hoc (and explicit Oracle initialization in EXP-114B/A0 only).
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
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE
from exp110_common import EXP106_CACHE, SCRATCH

# ---------------------------------------------------------------------------
# Frozen Paths & Constants
# ---------------------------------------------------------------------------
EXPERIMENT_ID: str = "SPADE-EXP-114"
CONFIG_VERSION: str = "exp114_v1"

KITTI_ROOT = Path("/media/myungw00/256GB_SSD/kitti")
OUT_DIR = ROOT / "results/exp114_initialization_dependency_20261229"
CACHE_DIR = SCRATCH / "exp114_cache"
INITS_CACHE_DIR = CACHE_DIR / "inits"
RUNS_CACHE_DIR = CACHE_DIR / "runs"

EXP111_CKPT_DIR = SCRATCH / "exp111_cache/ckpt"
EXP113_ROOT_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/56005a5d-bfd3-4c27-a743-c8738eb46310/scratch/exp113_cache"
)
EXP113_PART_C_CACHE = EXP113_ROOT_CACHE / "part_c"
EXP113_DT_FRAMES_CACHE = EXP113_ROOT_CACHE / "dt_frames"
EXP113_RESULTS_DIR = ROOT / "results/exp113_feature_recovery_dt_scaling_20261229"

SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
}

# Frozen DT Refinement parameters (exact mirror of EXP-113C F384)
DT_BUDGETS_114F: tuple[str, ...] = ("F24", "F96", "F384", "FALL")
DT_DEFAULT_BUDGET: str = "F384"
DT_BUDGET_COUNTS: dict[str, int | None] = {
    "F24": 24,
    "F96": 96,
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
DT_OOB_PENALTY: bool = True
DT_DIFF_STEP: float = 1e-4
DT_MAX_NFEV: int = 45
DT_FTOL: float = 1e-7
DT_XTOL: float = 1e-7
DT_JAC_MODE: str = "2-point"

# Nominal Mounting (Section 6)
NOMINAL_R: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
N0_POSE: np.ndarray = np.eye(4, dtype=np.float64)
N0_POSE[:3, :3] = NOMINAL_R
assert abs(float(np.linalg.det(NOMINAL_R)) - 1.0) < 1e-15
assert float(np.max(np.abs(NOMINAL_R.T @ NOMINAL_R - np.eye(3)))) < 1e-15
N1_STATUS: str = "unavailable_no_independent_mechanical_spec"

# Core Ablation Condition Names (EXP-114A)
CORE_CONDITIONS: tuple[str, ...] = (
    "A0_GT_DT",
    "A1_NOMINAL_N0_DT",
    "A1b_NOMINAL_N0_SURFACE_DT",
    "A2_GLOBAL_HE_DT",
    "A3_MULTI_HE_DT",
    "A4a_GLOBAL_SCALE_FIXED_WINDOWS",
    "A4b_GLOBAL_INIT_MULTI_SCALE",
    "A5b_MULTI_INIT_GLOBAL_SCALE",
    "A5_MULTI_HE_SURFACE_DT",
    "A6_MULTI_HE_GROUND_DT",
    "A7_ROT_HE_ZERO_T_DT",
)

# EXP-114B Perturbation Schedules
TRANS_MAGS_CM: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
ROT_MAGS_DEG: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
JOINT_TRANS_MAGS_CM: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 50.0)
JOINT_ROT_MAGS_DEG: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0)
JOINT_N_DIRECTIONS: int = 8
JOINT_SEED: int = 114
RAY_ALPHAS: tuple[float, ...] = (0.25, 0.5, 0.75)

# Operational Solution Equivalence Thresholds (Section 8)
EQUIV_STRICT_T_CM: float = 0.1
EQUIV_STRICT_R_DEG: float = 0.005
EQUIV_MOD_T_CM: float = 0.5
EQUIV_MOD_R_DEG: float = 0.02
EQUIV_LOOSE_T_CM: float = 1.0
EQUIV_LOOSE_R_DEG: float = 0.05

# Bootstrap settings
BOOTSTRAP_RESAMPLES: int = 10000
BOOTSTRAP_SEED: int = 114

# EXP-113C F384 I2 Reference Targets (All-11)
EXP113C_F384_I2_REF: dict[str, float] = {
    "mean_t_cm": 2.3867,
    "mean_r_deg": 0.1364,
    "rmse_t_cm": 2.7412,
    "max_t_cm": 4.5808,
    "t_lt_5": 11,
    "r_lt_02": 10,
    "joint_ok": 10,
}


def get_config_dict() -> dict[str, Any]:
    return {
        "experiment": EXPERIMENT_ID,
        "config_version": CONFIG_VERSION,
        "core_conditions": list(CORE_CONDITIONS),
        "dt_default_budget": DT_DEFAULT_BUDGET,
        "dt_budgets_114f": list(DT_BUDGETS_114F),
        "dt_solver": {
            "outer_iters": DT_OUTER_ITERS,
            "f_scale_px": DT_F_SCALE_PX,
            "dt_gate_px": DT_GATE_PX,
            "min_active": DT_MIN_ACTIVE,
            "z_active_min": DT_Z_ACTIVE_MIN,
            "border_px": DT_BORDER_PX,
            "oob_penalty": DT_OOB_PENALTY,
            "jac_mode": DT_JAC_MODE,
            "diff_step": DT_DIFF_STEP,
            "max_nfev": DT_MAX_NFEV,
            "ftol": DT_FTOL,
            "xtol": DT_XTOL,
        },
        "dt_extraction": {
            "max_pts_per_frame": DT_MAX_PTS_PER_FRAME,
            "max_adj_deg": DT_MAX_ADJ_DEG,
            "canny": [DT_CANNY_LO, DT_CANNY_HI],
            "img_blur": [list(DT_IMG_BLUR_KSIZE), DT_IMG_BLUR_SIGMA],
            "map_blur": [list(DT_MAP_BLUR_KSIZE), DT_MAP_BLUR_SIGMA],
            "dist_mask": DT_DIST_MASK,
            "range_jump_m": DT_RANGE_JUMP_M,
            "box": {"x": list(DT_BOX_X), "abs_y": DT_BOX_ABS_Y, "min_z": DT_BOX_MIN_Z},
        },
        "nominal": {
            "n0_R": NOMINAL_R.tolist(),
            "n0_t": [0.0, 0.0, 0.0],
            "n1_status": N1_STATUS,
        },
        "perturbations": {
            "trans_mags_cm": list(TRANS_MAGS_CM),
            "rot_mags_deg": list(ROT_MAGS_DEG),
            "joint_trans_mags_cm": list(JOINT_TRANS_MAGS_CM),
            "joint_rot_mags_deg": list(JOINT_ROT_MAGS_DEG),
            "joint_n_directions": JOINT_N_DIRECTIONS,
            "joint_seed": JOINT_SEED,
            "ray_alphas": list(RAY_ALPHAS),
        },
        "equivalence_thresholds": {
            "strict": {"t_cm": EQUIV_STRICT_T_CM, "r_deg": EQUIV_STRICT_R_DEG},
            "moderate": {"t_cm": EQUIV_MOD_T_CM, "r_deg": EQUIV_MOD_R_DEG},
            "loose": {"t_cm": EQUIV_LOOSE_T_CM, "r_deg": EQUIV_LOOSE_R_DEG},
        },
        "bootstrap": {"n_resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
    }


def get_config_hash() -> str:
    payload = json.dumps(get_config_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


CONFIG_HASH: str = get_config_hash()


# ---------------------------------------------------------------------------
# I/O & Fingerprinting Helpers
# ---------------------------------------------------------------------------
def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Unserializable type: {type(obj)}")


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def pose_fingerprint(X: np.ndarray, ndigits: int = 12) -> str:
    arr = np.round(np.asarray(X, dtype=np.float64), ndigits)
    # Normalize -0.0 to +0.0 for deterministic hashing
    arr = np.where(arr == 0.0, 0.0, arr)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def file_stat_sig(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    st = path.stat()
    return {"path": str(path), "exists": True, "size_bytes": int(st.st_size), "mtime_epoch": round(st.st_mtime, 2)}


# ---------------------------------------------------------------------------
# Numerically Stable SE(3) / SO(3) Metrics & Taxonomies
# ---------------------------------------------------------------------------
def so3_geodesic_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Small-angle numerically stable geodesic angle between SO(3) matrices."""
    dR = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    # Skew vector magnitude via atan2(sin_th, cos_th) avoids acos cancellation near 0
    skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    sin_th = 0.5 * float(np.linalg.norm(skew))
    cos_th = 0.5 * float(np.trace(dR) - 1.0)
    return float(math.atan2(sin_th, cos_th))


def pose_distance_se3(X_a: np.ndarray, X_b: np.ndarray) -> dict[str, Any]:
    """Symmetric SE(3) distance with signed camera-frame translation and rotation error vector.

    Translation difference: t_a - t_b.
    Rotation difference: Log(R_a @ R_b^T) in camera frame (deg), geodesic angle via atan2.
    """
    A = np.asarray(X_a, dtype=np.float64)
    B = np.asarray(X_b, dtype=np.float64)
    dt = A[:3, 3] - B[:3, 3]
    dR_mat = A[:3, :3] @ B[:3, :3].T
    dR_rad = so3_geodesic_rad(A[:3, :3], B[:3, :3])
    rotvec_deg = np.rad2deg(Rotation.from_matrix(dR_mat).as_rotvec())
    return {
        "dt_m": [float(v) for v in dt],
        "dt_cm": [float(v * 100.0) for v in dt],
        "dT_m": float(np.linalg.norm(dt)),
        "dT_cm": float(np.linalg.norm(dt) * 100.0),
        "dR_rad": dR_rad,
        "dR_deg": float(math.degrees(dR_rad)),
        "rotvec_deg": [float(v) for v in rotvec_deg],
        "max_abs_diff": float(np.max(np.abs(A - B))),
    }


def eval_pose_vs_gt(X: np.ndarray, X_gt: np.ndarray) -> dict[str, Any]:
    """Post-hoc GT evaluation metrics with all Section-12 binary thresholds."""
    d = pose_distance_se3(X, X_gt)
    t_cm = d["dT_cm"]
    r_deg = d["dR_deg"]
    return {
        "t_cm": t_cm,
        "r_deg": r_deg,
        "tx_cm": d["dt_cm"][0],
        "ty_cm": d["dt_cm"][1],
        "tz_cm": d["dt_cm"][2],
        "rx_deg": d["rotvec_deg"][0],
        "ry_deg": d["rotvec_deg"][1],
        "rz_deg": d["rotvec_deg"][2],
        "t_lt_2": int(t_cm < 2.0),
        "t_lt_3": int(t_cm < 3.0),
        "t_lt_5": int(t_cm < 5.0),
        "t_lt_10": int(t_cm < 10.0),
        "r_lt_01": int(r_deg < 0.1),
        "r_lt_02": int(r_deg < 0.2),
        "r_lt_05": int(r_deg < 0.5),
        "joint_5_02": int(t_cm < 5.0 and r_deg < 0.2),
        "joint_10_05": int(t_cm < 10.0 and r_deg < 0.5),
    }


def classify_solution_equivalence(dT_cm: float, dR_deg: float) -> dict[str, int]:
    """Operational solution-equivalence flags (NOT mathematical basin identity proofs)."""
    if not (math.isfinite(dT_cm) and math.isfinite(dR_deg)):
        return {"strict_equiv": 0, "moderate_equiv": 0, "loose_equiv": 0}
    return {
        "strict_equiv": int(dT_cm < EQUIV_STRICT_T_CM and dR_deg < EQUIV_STRICT_R_DEG),
        "moderate_equiv": int(dT_cm < EQUIV_MOD_T_CM and dR_deg < EQUIV_MOD_R_DEG),
        "loose_equiv": int(dT_cm < EQUIV_LOOSE_T_CM and dR_deg < EQUIV_LOOSE_R_DEG),
    }


def classify_failure(
    *,
    init_ok: bool,
    n_visible: int | None,
    n_active: int | None,
    skipped_insufficient: bool,
    opt_status: int | None,
    opt_success: bool,
    is_hard_discard: bool,
    t_cm: float | None,
    r_deg: float | None,
) -> str:
    """Section-12 F0..F8 failure taxonomy (mutually exclusive priority order)."""
    if not init_ok:
        return "F0"
    if n_visible is not None and n_visible < DT_MIN_ACTIVE:
        return "F1"
    if skipped_insufficient or (n_active is not None and n_active < DT_MIN_ACTIVE):
        return "F2"
    if is_hard_discard or (opt_status == 0):
        return "F4"
    if not opt_success or (opt_status is None or opt_status < 0):
        return "F3"
    if t_cm is None or r_deg is None or not (math.isfinite(t_cm) and math.isfinite(r_deg)):
        return "F3"
    t_ok = t_cm < 5.0
    r_ok = r_deg < 0.2
    if t_ok and r_ok:
        return "F8"
    if t_ok and not r_ok:
        return "F6"
    if (not t_ok) and r_ok:
        return "F7"
    return "F5"


# ---------------------------------------------------------------------------
# Upstream Loaders (strictly read-only)
# ---------------------------------------------------------------------------
def load_exp113c_reference(seq: str) -> dict[str, Any]:
    p = EXP113_PART_C_CACHE / f"seq_{seq}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_seq_base_meta(seq: str) -> dict[str, Any]:
    z = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    ckpt = json.loads(
        (EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json").read_text(encoding="utf-8")
    )
    return {
        "seq": seq,
        "K": np.asarray(z["K"], dtype=np.float64),
        "X_gt": np.asarray(z["X_gt"], dtype=np.float64),
        "X_he_multi_cached": np.asarray(z["X_he"], dtype=np.float64),
        "X_pre_cached": np.asarray(ckpt["X_pre_4x4"], dtype=np.float64),
        "X_c3_cached": np.asarray(ckpt["X_c3_4x4"], dtype=np.float64),
        "X_dt_f24_cached": np.asarray(ckpt["X_dt_4x4"], dtype=np.float64),
        "s_ref": float(np.asarray(z["s_ref"]).item()),
        "alpha_k": np.asarray(z["alpha_k_per_seg"], dtype=np.float64),
        "boundaries": np.asarray(z["boundaries"], dtype=np.int64),
        "n_frames": int(len(z["T_glim"])),
        "lidar_dir": KITTI_ROOT / f"data_odometry_velodyne/sequences/{seq}/velodyne",
        "img_dir": KITTI_ROOT / f"data_odometry_color/sequences/{seq}/image_2",
    }


def build_input_manifest(seqs: tuple[str, ...] = ALL_SEQS) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    for seq in seqs:
        meta_p = EXP113_DT_FRAMES_CACHE / f"seq_{seq}/meta.json"
        dt_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        entries[seq] = {
            "all11_base": file_stat_sig(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz"),
            "exp106_planes": file_stat_sig(EXP106_CACHE / f"planes_seq_{seq}.npz"),
            "exp106_pgo": file_stat_sig(EXP106_CACHE / f"pgo_seq_{seq}.npz"),
            "exp111_ckpt_r0": file_stat_sig(EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json"),
            "exp113_part_c": file_stat_sig(EXP113_PART_C_CACHE / f"seq_{seq}.json"),
            "exp113_dt_meta": file_stat_sig(meta_p),
            "exp113_dt_pts": file_stat_sig(EXP113_DT_FRAMES_CACHE / f"seq_{seq}/pts_data.npy"),
            "exp113_dt_n_total_frames": dt_meta.get("n_total_frames"),
        }
    return {
        "experiment": EXPERIMENT_ID,
        "config_version": CONFIG_VERSION,
        "config_hash": CONFIG_HASH,
        "n1_status": N1_STATUS,
        "seqs": entries,
    }


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(OUT_DIR / "config.json", {**get_config_dict(), "config_hash": CONFIG_HASH})
    write_json_atomic(OUT_DIR / "input_manifest.json", build_input_manifest())
    print(f"EXP-114 Phase 0 ready | CONFIG_HASH={CONFIG_HASH} | OUT_DIR={OUT_DIR}")
