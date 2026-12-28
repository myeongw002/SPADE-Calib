#!/usr/bin/env python3
"""SPADE-EXP-112 shared contract, loaders, exact DT math primitives, and audited solver.

Strictly diagnostic-only and read-only on src/, prior results/*, and prior exp104..111 scripts.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
GT is strictly post-hoc only (never passed into optimization).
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
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE
from exp110_common import EXP106_CACHE, EXP107_CACHE, EXP108_CACHE, SCRATCH

# ---------------------------------------------------------------------------
# Frozen Experiment Constants (exact mirror of active DT pipeline)
# ---------------------------------------------------------------------------
CONFIG_VERSION: str = "exp112_v1"
KITTI_ROOT = Path("/media/myungw00/256GB_SSD/kitti")
OUT_DIR = ROOT / "results/exp112_dt_refinement_audit_20261229"
CACHE_DIR = SCRATCH / "exp112_cache"
EXP110_CKPT_DIR = SCRATCH / "exp110_cache/ckpt"
EXP111_CKPT_DIR = SCRATCH / "exp111_cache/ckpt"

PRIORITY_SEQS: tuple[str, ...] = ("01", "02", "04", "06", "07")
SUBSETS: dict[str, tuple[str, ...]] = {
    "All_11": ALL_SEQS,
    "Non_Hwy_10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal_9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Remaining_7": tuple(s for s in ALL_SEQS if s not in ("01", "02", "04", "06")),
}

# Frozen DT extraction parameters (eval_p1_ablation_all11.extract_dt_frames_angular)
DT_N_KEYFRAMES: int = 24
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

# Frozen DT solver parameters (eval_p1_ablation_all11.solve_dt_refine_v2)
OUTER_ITERS: int = 2
F_SCALE_DT_PX: float = 3.0
DT_GATE_PX: float = 15.0
DT_MIN_ACTIVE: int = 50
DT_Z_ACTIVE_MIN: float = 2.0
DT_BORDER_PX: float = 2.0
DT_OOB_Z_MIN: float = 1.0
DT_OOB_Z_PENALTY_SCALE: float = 20.0
OOB_PENALTY: bool = True
DIFF_STEP: float = 1e-4
MAX_NFEV: int = 45
FTOL: float = 1e-7
XTOL: float = 1e-7

# EXP-111 Reference Targets (E2_PGO_WIN / M0_LEGACY / R0_BASELINE)
REF_DT6_EXPECTED: dict[str, dict[str, float]] = {
    "00": {"c3_t_cm": 9.36, "dt_t_cm": 2.56, "dt_r_deg": 0.061},
    "01": {"c3_t_cm": 20.05, "dt_t_cm": 7.11, "dt_r_deg": 0.284},
    "02": {"c3_t_cm": 8.21, "dt_t_cm": 6.06, "dt_r_deg": 0.201},
    "03": {"c3_t_cm": 16.96, "dt_t_cm": 2.04, "dt_r_deg": 0.117},
    "04": {"c3_t_cm": 15.68, "dt_t_cm": 1.52, "dt_r_deg": 0.359},
    "05": {"c3_t_cm": 4.78, "dt_t_cm": 2.32, "dt_r_deg": 0.146},
    "06": {"c3_t_cm": 5.65, "dt_t_cm": 1.75, "dt_r_deg": 0.187},
    "07": {"c3_t_cm": 7.23, "dt_t_cm": 3.02, "dt_r_deg": 0.124},
    "08": {"c3_t_cm": 3.51, "dt_t_cm": 2.63, "dt_r_deg": 0.256},
    "09": {"c3_t_cm": 6.98, "dt_t_cm": 1.61, "dt_r_deg": 0.034},
    "10": {"c3_t_cm": 8.31, "dt_t_cm": 3.68, "dt_r_deg": 0.238},
}


def get_config_dict() -> dict[str, Any]:
    return {
        "config_version": CONFIG_VERSION,
        "dt_n_keyframes": DT_N_KEYFRAMES,
        "dt_max_pts_per_frame": DT_MAX_PTS_PER_FRAME,
        "dt_max_adj_deg": DT_MAX_ADJ_DEG,
        "dt_canny": [DT_CANNY_LO, DT_CANNY_HI],
        "dt_img_blur": [list(DT_IMG_BLUR_KSIZE), DT_IMG_BLUR_SIGMA],
        "dt_map_blur": [list(DT_MAP_BLUR_KSIZE), DT_MAP_BLUR_SIGMA],
        "dt_dist_mask": DT_DIST_MASK,
        "dt_range_jump_m": DT_RANGE_JUMP_M,
        "dt_box": {"x": list(DT_BOX_X), "abs_y": DT_BOX_ABS_Y, "min_z": DT_BOX_MIN_Z},
        "outer_iters": OUTER_ITERS,
        "f_scale_dt_px": F_SCALE_DT_PX,
        "dt_gate_px": DT_GATE_PX,
        "dt_min_active": DT_MIN_ACTIVE,
        "dt_z_active_min": DT_Z_ACTIVE_MIN,
        "dt_border_px": DT_BORDER_PX,
        "oob_penalty": OOB_PENALTY,
        "diff_step": DIFF_STEP,
        "max_nfev": MAX_NFEV,
        "ftol": FTOL,
        "xtol": XTOL,
    }


def get_config_hash() -> str:
    payload = json.dumps(get_config_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


CONFIG_HASH: str = get_config_hash()


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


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


def pose_diff_metrics(X_a: np.ndarray, X_b: np.ndarray) -> dict[str, Any]:
    """Separate translation, SO(3) rotation, and raw matrix differences (X_a - X_b)."""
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
        "max_abs_diff": float(np.max(np.abs(A - B))),
        "max_abs_R_diff": float(np.max(np.abs(A[:3, :3] - B[:3, :3]))),
        "max_abs_t_diff": float(np.max(np.abs(dt))),
    }


def eval_pose_vs_gt(X: np.ndarray, X_gt: np.ndarray) -> dict[str, Any]:
    """Post-hoc GT evaluation using exact camera-frame signed translation and SO(3) error."""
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
        "joint_ok": int(d["dt_norm_cm"] < 5.0 and d["dR_deg"] < 0.2),
    }


def reconstruct_legacy_dt_fids(n_total_frames: int, n_keyframes: int = DT_N_KEYFRAMES) -> list[int]:
    """Exact replica of frame ID generation inside extract_dt_frames_angular."""
    f_start = min(15, n_total_frames // 10)
    f_end = max(f_start + 1, n_total_frames - 15)
    n_k = min(n_keyframes, f_end - f_start)
    return sorted(set(np.linspace(f_start, f_end, n_k).round().astype(int).tolist()))


def load_kitti_times_s(seq: str) -> np.ndarray:
    p = KITTI_ROOT / f"data_odometry_calib/sequences/{seq}/times.txt"
    return np.loadtxt(p, dtype=np.float64)


# ---------------------------------------------------------------------------
# Data Loaders (strictly read-only on caches)
# ---------------------------------------------------------------------------
def load_exp112_seq_data(seq: str) -> dict[str, Any]:
    """Load cached sequence data, exact baseline poses, and reconstructed real DT frame IDs."""
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    n_frames = len(T_glim)
    expected_fids = reconstruct_legacy_dt_fids(n_frames, DT_N_KEYFRAMES)

    n_dt = int(np.asarray(z_base["n_dt_frames"]).item())
    dt_frames: list[dict[str, Any]] = []
    for i in range(n_dt):
        stored_idx, W, H = [int(x) for x in z_base[f"dt_meta_{i}"]]
        real_fid = int(expected_fids[i]) if i < len(expected_fids) else int(stored_idx)
        dt_frames.append({
            "idx": i,
            "stored_meta_fid": stored_idx,  # audit note: extract_all11_shared_cache stored loop index i!
            "frame": real_fid,
            "frame_id": real_fid,
            "W": W,
            "H": H,
            "pts": np.asarray(z_base[f"dt_pts_{i}"], dtype=np.float64),
            "dt": np.asarray(z_base[f"dt_map_{i}"], dtype=np.float32),
        })

    ckpt_p = EXP111_CKPT_DIR / f"run_seq_{seq}_E2_PGO_WIN_M0_LEGACY_R0_BASELINE.json"
    ckpt = json.loads(ckpt_p.read_text(encoding="utf-8"))

    pgo_p = EXP106_CACHE / f"pgo_seq_{seq}.npz"
    pgo_info: dict[str, Any] = {"exists": pgo_p.is_file()}
    if pgo_p.is_file():
        zp = np.load(pgo_p)
        pgo_info["keys"] = list(zp.keys())

    lidar_dir = KITTI_ROOT / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI_ROOT / f"data_odometry_color/sequences/{seq}/image_2"

    # Window specs from exp106_common for frame overlap audit
    from exp106_common import get_seq_w2_specs

    boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
    w2_specs, _ = get_seq_w2_specs(boundaries)

    return {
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
        "n_frames": n_frames,
        "col_registered": np.asarray(z_base["col_registered"], dtype=bool),
        "dt_frames": dt_frames,
        "expected_fids": expected_fids,
        "lidar_dir": lidar_dir,
        "img_dir": img_dir,
        "times_path": KITTI_ROOT / f"data_odometry_calib/sequences/{seq}/times.txt",
        "exp111_calib_row": ckpt["calib_row"],
        "exp111_c3_diag": ckpt.get("c3_diag", {}),
        "exp111_dt_diag": ckpt.get("dt_diag", {}),
        "pgo_info": pgo_info,
    }


def _matrix_fingerprint(X: np.ndarray, ndigits: int = 12) -> str:
    arr = np.round(np.asarray(X, dtype=np.float64), ndigits)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def load_or_build_exp109_xc3(cache_only: bool = False) -> list[dict[str, Any]]:
    """Compute (once) and cache EXP-109 natural X_c3 poses for A0..A3 across E2_PGO_WIN + Seq 04 E3."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / "exp109_xc3.json"
    if cache_p.is_file():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    if cache_only:
        return []

    from exp109_weighted_solver import MODES, solve_p2plane_weighted_c3
    from exp110_common import load_sequence_bundle
    from run_exp109_ablation import _attach_pca_conf_to_items

    records: list[dict[str, Any]] = []
    targets: list[tuple[str, str]] = [(s, "E2_PGO_WIN") for s in ALL_SEQS] + [("04", "E3_PGO_SEG")]
    for seq, cond in targets:
        bundle = load_sequence_bundle(seq, cond, attach_patches=False, attach_obs_rays=False, attach_dt=False)
        sfm_p = EXP108_CACHE / f"sfm_cache_seq_{seq}.npz"
        if sfm_p.is_file():
            z_sfm = np.load(sfm_p)
            _attach_pca_conf_to_items(bundle["active"], z_sfm)
        else:
            continue
        for mode in MODES:
            X_c3, dg = solve_p2plane_weighted_c3(
                bundle["X_pre"], bundle["active"], bundle["cl_per_win"], mode=mode
            )
            records.append({
                "source": "EXP-109",
                "seq": seq,
                "cond": cond,
                "variant": mode,
                "X_c3_4x4": X_c3.tolist(),
                "c3_diag_deg": bool(dg.get("degenerate", False)),
                "c3_status": str(dg.get("status", "")),
                "fp": _matrix_fingerprint(X_c3),
            })
    cache_p.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_natural_xc3_pool(*, include_exp109: bool = True) -> list[dict[str, Any]]:
    """Load deduplicated natural X_c3 poses from EXP-111, EXP-110, and optionally EXP-109."""
    raw: list[dict[str, Any]] = []

    for p in sorted(EXP111_CKPT_DIR.glob("run_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        X_c3 = np.asarray(d["X_c3_4x4"], dtype=np.float64)
        raw.append({
            "source": "EXP-111",
            "seq": d["seq"],
            "cond": d["cond"],
            "variant": f"{d['matcher']}_{d['method']}",
            "X_c3_4x4": d["X_c3_4x4"],
            "ref_dt_t_cm": float(d["calib_row"].get("dt_t_cm", math.nan)),
            "ref_dt_status": int(d["calib_row"].get("dt_opt_status", -99)),
            "fp": _matrix_fingerprint(X_c3),
        })

    for p in sorted(EXP110_CKPT_DIR.glob("run_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        X_c3 = np.asarray(d["X_c3_4x4"], dtype=np.float64)
        raw.append({
            "source": "EXP-110",
            "seq": d["seq"],
            "cond": d["cond"],
            "variant": str(d["method"]),
            "X_c3_4x4": d["X_c3_4x4"],
            "ref_dt_t_cm": float(d["calib_row"].get("dt_t_cm", math.nan)),
            "ref_dt_status": int(d["calib_row"].get("dt_opt_status", -99)),
            "fp": _matrix_fingerprint(X_c3),
        })

    if include_exp109:
        raw.extend(load_or_build_exp109_xc3(cache_only=False))

    # Deduplicate by (seq, fp), keeping provenance tags
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in raw:
        key = (str(rec["seq"]), str(rec["fp"]))
        if key not in dedup:
            dedup[key] = {
                "seq": rec["seq"],
                "cond": rec["cond"],
                "fp": rec["fp"],
                "X_c3_4x4": rec["X_c3_4x4"],
                "primary_source": rec["source"],
                "primary_variant": rec["variant"],
                "provenance": [f"{rec['source']}:{rec['cond']}:{rec['variant']}"],
            }
        else:
            dedup[key]["provenance"].append(f"{rec['source']}:{rec['cond']}:{rec['variant']}")
    return sorted(dedup.values(), key=lambda r: (r["seq"], r["primary_source"], r["primary_variant"]))


def reconstruct_seq04_ulp_pair(
    cond: str = "E2_PGO_WIN",
    matcher: str = "M3_FINITE_PATCH",
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Reproduce exact Cauchy IRLS expression-order ULP pair from EXP-111 without modifying prior scripts.

    Order A (aligned with exp101_cluster_guard B0): w = 1 / (1 + (r / f_scale)^2)
    Order B (eval_loss_terms z = r^2 / f_scale^2):    w = 1 / (1 + (r * r) / (f_scale * f_scale))
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / f"seq04_ulp_pair_{cond}_{matcher}.json"
    if cache_p.is_file() and not force:
        return json.loads(cache_p.read_text(encoding="utf-8"))

    import exp111_robust_solver as rsol
    from exp111_common import load_exp111_bundle

    bundle = load_exp111_bundle(
        "04", cond, matcher=matcher, attach_dt=False
    )

    # Order A: current exp111_robust_solver (matches exp101 B0)
    X_c3_A, dg_A = rsol.solve_p2plane_robust(
        bundle["X_pre"],
        bundle["active"],
        bundle["cl_per_win"],
        matcher=matcher,
        robust_method="R0_BASELINE",
    )

    # Order B: temporarily monkey-patch compute_robust_observability via eval_loss_terms order
    # (pure in-memory call swap; restores original immediately in finally block)
    orig_fn = rsol.compute_robust_observability

    def _order_b_obs(*args: Any, **kwargs: Any) -> dict[str, Any]:
        orig_eval = rsol.eval_loss_terms

        def _wrapped_eval(r: np.ndarray, loss_name: str, f_scale: float = 0.10, weights: Any = None) -> dict[str, Any]:
            res = orig_eval(r, loss_name, f_scale=f_scale, weights=weights)
            return res

        # Directly compute w_eff via z = r^2 / c^2 (monkeypatching via local copy of logic)
        res = orig_fn(*args, **kwargs)
        P_c, C_p, N_p, G_group, R0, t0 = args[:6]
        loss_name = kwargs.get("loss_name", "cauchy")
        f_scale = float(kwargs.get("f_scale", 0.10))
        if loss_name != "cauchy" or len(P_c) == 0:
            return res
        q = np.asarray(P_c, dtype=np.float64) - np.asarray(t0, dtype=np.float64)
        pl0 = q @ np.asarray(R0, dtype=np.float64)
        r0 = np.einsum("ij,ij->i", pl0 - np.asarray(C_p, dtype=np.float64), np.asarray(N_p, dtype=np.float64))
        c2 = f_scale * f_scale
        w_eff_b = 1.0 / (1.0 + (r0 * r0) / c2)
        U_c = np.asarray(N_p, dtype=np.float64) @ np.asarray(R0, dtype=np.float64).T
        J_R = -np.cross(q, U_c)
        J_t = -U_c
        H_tt = 0.5 * ((U_c * w_eff_b[:, None]).T @ U_c + ((U_c * w_eff_b[:, None]).T @ U_c).T)
        H_RR = 0.5 * ((J_R * w_eff_b[:, None]).T @ J_R + ((J_R * w_eff_b[:, None]).T @ J_R).T)
        H_Rt = (J_R * w_eff_b[:, None]).T @ J_t
        H_tm = 0.5 * ((H_tt - H_Rt.T @ np.linalg.pinv(H_RR, rcond=1e-9) @ H_Rt) + (H_tt - H_Rt.T @ np.linalg.pinv(H_RR, rcond=1e-9) @ H_Rt).T)
        eig_tt, vec_tt = np.linalg.eigh(H_tt)
        eig_tm, vec_tm = np.linalg.eigh(H_tm)
        eig_rr, vec_rr = np.linalg.eigh(H_RR)
        is_fine = bool(kwargs.get("is_fine", False))
        eig_th = float(kwargs.get("eig_thresh", 1.0))
        rot_th = float(kwargs.get("rot_eig_thresh", 10.0))
        rot_ok = bool(float(eig_rr[0]) >= rot_th)
        schur_deg = bool((float(eig_tm[0]) < eig_th) or (not rot_ok))
        t_eigs, t_vecs = (eig_tm, vec_tm) if is_fine else (eig_tt, vec_tt)
        obs_mask = t_eigs >= eig_th
        out = dict(res)
        out.update({
            "H_tt": H_tt, "H_RR": H_RR, "H_Rt": H_Rt, "H_tm": H_tm, "S": H_tm,
            "eig_tt": eig_tt, "vec_tt": vec_tt, "eig_tm": eig_tm, "vec_tm": vec_tm,
            "eig_rr": eig_rr, "vec_rr": vec_rr, "w_eff": w_eff_b,
            "obs_dim": int(np.sum(obs_mask)),
            "obs_dim_d1": int(np.sum(eig_tt >= eig_th)),
            "V_obs": t_vecs[:, obs_mask],
            "rot_ok": rot_ok, "schur_deg": schur_deg,
            "b0_is_deg": bool((int(np.sum(eig_tt >= eig_th)) < 3) or (is_fine and schur_deg)),
            "degenerate": bool((int(np.sum(obs_mask)) < 3) or (is_fine and schur_deg)),
        })
        return out

    try:
        rsol.compute_robust_observability = _order_b_obs
        X_c3_B, dg_B = rsol.solve_p2plane_robust(
            bundle["X_pre"],
            bundle["active"],
            bundle["cl_per_win"],
            matcher=matcher,
            robust_method="R0_BASELINE",
        )
    finally:
        rsol.compute_robust_observability = orig_fn

    diff = pose_diff_metrics(X_c3_B, X_c3_A)
    out = {
        "seq": "04",
        "cond": cond,
        "matcher": matcher,
        "order_A_desc": "w = 1.0 / (1.0 + (r / f_scale) ** 2)  [exp101 B0 order]",
        "order_B_desc": "w = 1.0 / (1.0 + (r * r) / (f_scale * f_scale))  [eval_loss_terms z order]",
        "X_c3_A": X_c3_A.tolist(),
        "X_c3_B": X_c3_B.tolist(),
        "pose_diff_B_minus_A": diff,
        "c3_deg_A": bool(dg_A.get("degenerate", False)),
        "c3_deg_B": bool(dg_B.get("degenerate", False)),
    }
    cache_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Exact Read-Only DT Math Primitives
# ---------------------------------------------------------------------------
def bilinear_sample_dt_exact(dt_map: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bit-exact mirror of eval_joint_3way_dt.bilinear_sample_dt."""
    H, W = dt_map.shape
    u_c = np.clip(u, 0.0, W - 1.001)
    v_c = np.clip(v, 0.0, H - 1.001)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0]
    v10 = dt_map[y0, x0 + 1]
    v01 = dt_map[y0 + 1, x0]
    v11 = dt_map[y0 + 1, x0 + 1]
    return (1.0 - dx) * (1.0 - dy) * v00 + dx * (1.0 - dy) * v10 + (1.0 - dx) * dy * v01 + dx * dy * v11


def bilinear_sample_dt_and_grad(
    dt_map: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    kink_eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (val, dD_du, dD_dv, near_kink) for bilinear interpolation on dt_map."""
    H, W = dt_map.shape
    u_max = W - 1.001
    v_max = H - 1.001
    u_c = np.clip(u, 0.0, u_max)
    v_c = np.clip(v, 0.0, v_max)
    x0 = u_c.astype(np.int32)
    y0 = v_c.astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = dt_map[y0, x0].astype(np.float64)
    v10 = dt_map[y0, x0 + 1].astype(np.float64)
    v01 = dt_map[y0 + 1, x0].astype(np.float64)
    v11 = dt_map[y0 + 1, x0 + 1].astype(np.float64)
    val = (1.0 - dx) * (1.0 - dy) * v00 + dx * (1.0 - dy) * v10 + (1.0 - dx) * dy * v01 + dx * dy * v11
    d_du = (1.0 - dy) * (v10 - v00) + dy * (v11 - v01)
    d_dv = (1.0 - dx) * (v01 - v00) + dx * (v11 - v10)
    clamped_u = (u <= 0.0) | (u >= u_max)
    clamped_v = (v <= 0.0) | (v >= v_max)
    d_du = np.where(clamped_u, 0.0, d_du)
    d_dv = np.where(clamped_v, 0.0, d_dv)
    near_kink = (
        clamped_u
        | clamped_v
        | (dx < kink_eps)
        | (dx > 1.0 - kink_eps)
        | (dy < kink_eps)
        | (dy > 1.0 - kink_eps)
    )
    return val, d_du, d_dv, near_kink


def collect_dt_active(
    X: np.ndarray,
    dt_frames: list[dict[str, Any]],
    K: np.ndarray,
    *,
    dt_gate_px: float = DT_GATE_PX,
    z_min: float = DT_Z_ACTIVE_MIN,
    border_px: float = DT_BORDER_PX,
) -> tuple[list[dict[str, Any]], int]:
    """Exact mirror of solve_dt_refine_v2 active-set collection, preserving frame & point IDs."""
    R_cur, t_cur = X[:3, :3], X[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    active: list[dict[str, Any]] = []
    n_tot = 0
    for fi, df in enumerate(dt_frames):
        pts = np.asarray(df["pts"], dtype=np.float64)
        if len(pts) == 0:
            continue
        pc = pts @ R_cur.T + t_cur
        ok = pc[:, 2] >= z_min
        if not np.any(ok):
            continue
        idx_ok = np.flatnonzero(ok)
        pts_ok, pc_ok = pts[ok], pc[ok]
        u = fx * pc_ok[:, 0] / pc_ok[:, 2] + cx
        v = fy * pc_ok[:, 1] / pc_ok[:, 2] + cy
        W_im, H_im = int(df["W"]), int(df["H"])
        in_b = (u >= border_px) & (u < W_im - border_px) & (v >= border_px) & (v < H_im - border_px)
        if not np.any(in_b):
            continue
        idx_b = idx_ok[in_b]
        pts_b = pts_ok[in_b]
        d_vals = bilinear_sample_dt_exact(df["dt"], u[in_b], v[in_b])
        keep = d_vals <= float(dt_gate_px)
        if np.any(keep):
            nk = int(np.sum(keep))
            active.append({
                "frame_list_idx": fi,
                "frame_id": int(df.get("frame", df.get("frame_id", fi))),
                "orig_pt_idx": idx_b[keep],
                "pts": pts_b[keep],
                "dt": df["dt"],
                "W": W_im,
                "H": H_im,
                "d_init": d_vals[keep].astype(np.float64),
            })
            n_tot += nk
    return active, n_tot


def eval_dt_residuals_and_cost(
    xi: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    dt_active: list[dict[str, Any]],
    K: np.ndarray,
    *,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    dt_gate_px: float = DT_GATE_PX,
    oob_penalty: bool = OOB_PENALTY,
    fixed_gate_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate exact active DT residuals, SciPy loss cost, IRLS weights, and flags."""
    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
    t = t0 + xi[3:6]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    r_raw_parts, u_parts, v_parts, z_parts, oob_parts = [], [], [], [], []
    for item in dt_active:
        pc = item["pts"] @ R.T + t
        z_raw = pc[:, 2]
        if oob_penalty:
            zc = np.maximum(z_raw, DT_OOB_Z_MIN)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            d_in = bilinear_sample_dt_exact(item["dt"], u, v)
            W_im, H_im = float(item["W"]), float(item["H"])
            dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
            dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
            dz_out = np.maximum(0.0, DT_OOB_Z_MIN - z_raw) * DT_OOB_Z_PENALTY_SCALE
            is_oob = (z_raw < DT_OOB_Z_MIN) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
            val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
        else:
            zc = np.maximum(z_raw, 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            val = bilinear_sample_dt_exact(item["dt"], u, v)
            W_im, H_im = float(item["W"]), float(item["H"])
            is_oob = (z_raw < DT_OOB_Z_MIN) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
        r_raw_parts.append(val.astype(np.float64))
        u_parts.append(u.astype(np.float64))
        v_parts.append(v.astype(np.float64))
        z_parts.append(z_raw.astype(np.float64))
        oob_parts.append(is_oob.astype(bool))

    r_raw = np.concatenate(r_raw_parts)
    if fixed_gate_mask is not None:
        r_raw = r_raw[fixed_gate_mask]
    r_scaled = r_raw / float(f_scale_dt_px)
    n_tot = len(r_scaled)
    w_dt = 1.0 / max(n_tot, 1)
    z = r_scaled * r_scaled
    # SciPy least_squares minimizes 0.5 * sum(rho(z_i)) where rho(z_i) = w_dt * log1p(z_i)
    cost = float(0.5 * w_dt * np.sum(np.log1p(z)))
    w_irls = w_dt / (1.0 + z)
    return {
        "r_raw": r_raw,
        "r_scaled": r_scaled,
        "z": z,
        "cost": cost,
        "w_dt": w_dt,
        "w_irls": w_irls,
        "u": np.concatenate(u_parts)[fixed_gate_mask] if fixed_gate_mask is not None else np.concatenate(u_parts),
        "v": np.concatenate(v_parts)[fixed_gate_mask] if fixed_gate_mask is not None else np.concatenate(v_parts),
        "z_raw": np.concatenate(z_parts)[fixed_gate_mask] if fixed_gate_mask is not None else np.concatenate(z_parts),
        "is_oob": np.concatenate(oob_parts)[fixed_gate_mask] if fixed_gate_mask is not None else np.concatenate(oob_parts),
    }


def _left_jac_so3(omega: np.ndarray) -> np.ndarray:
    """Left Jacobian J_l(omega) of SO(3) such that d/d(dxi) exp(omega+dxi) = exp(J_l dxi) exp(omega)."""
    th = float(np.linalg.norm(omega))
    if th < 1e-8:
        K = np.array([
            [0.0, -omega[2], omega[1]],
            [omega[2], 0.0, -omega[0]],
            [-omega[1], omega[0], 0.0],
        ], dtype=np.float64)
        return np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    K = np.array([
        [0.0, -omega[2], omega[1]],
        [omega[2], 0.0, -omega[0]],
        [-omega[1], omega[0], 0.0],
    ], dtype=np.float64)
    c1 = (1.0 - math.cos(th)) / (th * th)
    c2 = (th - math.sin(th)) / (th * th * th)
    return np.eye(3) + c1 * K + c2 * (K @ K)


def compute_analytic_dt_jacobian(
    xi: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    dt_active: list[dict[str, Any]],
    K: np.ndarray,
    *,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    dt_gate_px: float = DT_GATE_PX,
    oob_penalty: bool = OOB_PENALTY,
    kink_eps: float = 1e-3,
    fixed_gate_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic Jacobian J = d(r_scaled)/d(xi) for left-perturbed R=exp(xi[:3])@R0, t=t0+xi[3:6].

    Returns (J, is_kink, is_oob).
    """
    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
    t = t0 + xi[3:6]
    Jl = _left_jac_so3(xi[:3])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    inv_fs = 1.0 / float(f_scale_dt_px)

    J_parts, kink_parts, oob_parts = [], [], []
    for item in dt_active:
        Rp = item["pts"] @ R.T  # (N, 3), rotated point without translation
        pc = Rp + t
        x, y, z_raw = pc[:, 0], pc[:, 1], pc[:, 2]
        W_im, H_im = float(item["W"]), float(item["H"])
        n = len(pc)

        if oob_penalty:
            zc = np.maximum(z_raw, DT_OOB_Z_MIN)
            z_clamped = z_raw < DT_OOB_Z_MIN
        else:
            zc = np.maximum(z_raw, 0.5)
            z_clamped = z_raw < 0.5

        inv_z = 1.0 / zc
        u = fx * x * inv_z + cx
        v = fy * y * inv_z + cy
        _, dD_du, dD_dv, near_px_kink = bilinear_sample_dt_and_grad(item["dt"], u, v, kink_eps=kink_eps)

        # Projection Jacobian d(u,v)/d(pc)
        du_dx = fx * inv_z
        du_dz = np.where(z_clamped, 0.0, -fx * x * inv_z * inv_z)
        dv_dy = fy * inv_z
        dv_dz = np.where(z_clamped, 0.0, -fy * y * inv_z * inv_z)

        if oob_penalty:
            dx_lo = u < 0.0
            dx_hi = u > (W_im - 1.0)
            dy_lo = v < 0.0
            dy_hi = v > (H_im - 1.0)
            dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
            dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
            is_oob = (z_raw < DT_OOB_Z_MIN) | dx_lo | dx_hi | dy_lo | dy_hi
            hyp = np.hypot(dx_out, dy_out)
            hyp_safe = np.where(hyp > 1e-12, hyp, 1.0)
            dh_du = np.where(dx_lo, -dx_out / hyp_safe, np.where(dx_hi, dx_out / hyp_safe, 0.0))
            dh_dv = np.where(dy_lo, -dy_out / hyp_safe, np.where(dy_hi, dy_out / hyp_safe, 0.0))
            dval_du = np.where(is_oob, dh_du, dD_du)
            dval_dv = np.where(is_oob, dh_dv, dD_dv)
            dval_dz_direct = np.where(z_raw < DT_OOB_Z_MIN, -DT_OOB_Z_PENALTY_SCALE, 0.0)
            oob_kink = (
                (np.abs(z_raw - DT_OOB_Z_MIN) < 1e-3)
                | (np.abs(u) < 1e-2)
                | (np.abs(u - (W_im - 1.0)) < 1e-2)
                | (np.abs(v) < 1e-2)
                | (np.abs(v - (H_im - 1.0)) < 1e-2)
            )
            is_kink = near_px_kink | oob_kink
        else:
            is_oob = (z_raw < DT_OOB_Z_MIN) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
            dval_du = dD_du
            dval_dv = dD_dv
            dval_dz_direct = np.zeros(n, dtype=np.float64)
            is_kink = near_px_kink | (np.abs(z_raw - 0.5) < 1e-3)

        # Chain rule: dval/d(pc) = (g_x, g_y, g_z)
        gx = dval_du * du_dx
        gy = dval_dv * dv_dy
        gz = dval_du * du_dz + dval_dv * dv_dz + dval_dz_direct
        g_pc = np.stack([gx, gy, gz], axis=1)  # (N, 3)

        # d(pc)/d(omega_left) = -[Rp]_x => g_pc . (-(Rp x d)) = (Rp x g_pc) . d
        J_r_left = np.cross(Rp, g_pc) @ Jl
        J_t = g_pc
        J_blk = np.hstack([J_r_left, J_t]) * inv_fs
        J_parts.append(J_blk)
        kink_parts.append(is_kink)
        oob_parts.append(is_oob)

    J = np.vstack(J_parts)
    is_kink_all = np.concatenate(kink_parts)
    is_oob_all = np.concatenate(oob_parts)
    if fixed_gate_mask is not None:
        J = J[fixed_gate_mask]
        is_kink_all = is_kink_all[fixed_gate_mask]
        is_oob_all = is_oob_all[fixed_gate_mask]
    return J, is_kink_all, is_oob_all


def solve_dt_refine_v2_audited(
    X_init: np.ndarray,
    dt_frames: list[dict[str, Any]],
    K: np.ndarray,
    *,
    rot_prior_deg: float | None = None,
    outer_iters: int = OUTER_ITERS,
    f_scale_dt_px: float = F_SCALE_DT_PX,
    dt_gate_px: float = DT_GATE_PX,
    oob_penalty: bool = OOB_PENALTY,
    diff_step: float = DIFF_STEP,
    max_nfev: int = MAX_NFEV,
    ftol: float = FTOL,
    xtol: float = XTOL,
    jac_mode: str = "2-point",
    fixed_active_set: list[dict[str, Any]] | None = None,
    fixed_gate_mode: bool = False,
    record_evals: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure read-only instrumented mirror of eval_p1_ablation_all11.solve_dt_refine_v2.

    Default arguments produce bit-exact parity (0.0 diff) with unmodified solve_dt_refine_v2.
    """
    X = X_init.copy()
    R_prior = X_init[:3, :3].copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    last_diag: dict[str, Any] = {
        "n_dt": 0, "med_dt_px": None, "oob_ratio": 0.0, "opt_success": False, "opt_status": None,
    }
    outer_traces: list[dict[str, Any]] = []

    for oit in range(outer_iters):
        if fixed_active_set is not None:
            dt_active_meta = fixed_active_set
            n_dt_tot = int(sum(len(a["pts"]) for a in dt_active_meta))
        elif fixed_gate_mode and oit > 0 and outer_traces:
            dt_active_meta = prev_active_meta  # type: ignore[name-defined]
            n_dt_tot = int(sum(len(a["pts"]) for a in dt_active_meta))
        else:
            dt_active_meta, n_dt_tot = collect_dt_active(
                X, dt_frames, K, dt_gate_px=dt_gate_px
            )
            prev_active_meta = dt_active_meta

        if n_dt_tot < DT_MIN_ACTIVE:
            outer_traces.append({
                "iter": oit, "n_dt": n_dt_tot, "n_valid_frames": len(dt_active_meta),
                "skipped_insufficient": True, "opt_success": False, "opt_status": None,
                "nfev": 0, "njev": 0, "optimality": None, "cost_before": None, "cost_after": None,
                "accepted": False, "prop_dx": [0.0] * 6, "acc_dx": [0.0] * 6,
            })
            break

        dt_active = [(a["pts"], a["dt"], a["W"], a["H"]) for a in dt_active_meta]
        w_dt = np.full(n_dt_tot, 1.0 / n_dt_tot, dtype=np.float64)
        use_rp = rot_prior_deg is not None and rot_prior_deg > 0
        sigma_r_rad = np.deg2rad(rot_prior_deg) if use_rp else 1.0
        w_rp = np.full(3, 0.05 / 3.0, dtype=np.float64) if use_rp else np.zeros(0)

        def loss_fn(z: np.ndarray) -> np.ndarray:
            out = np.empty((3, len(z)), dtype=np.float64)
            out[0, :n_dt_tot] = w_dt * np.log1p(z[:n_dt_tot])
            out[1, :n_dt_tot] = w_dt / (1.0 + z[:n_dt_tot])
            out[2, :n_dt_tot] = -w_dt / ((1.0 + z[:n_dt_tot]) ** 2)
            if use_rp:
                out[0, n_dt_tot:] = w_rp * z[n_dt_tot:]
                out[1, n_dt_tot:] = w_rp
                out[2, n_dt_tot:] = 0.0
            return out

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        eval_log: list[dict[str, Any]] = []

        def fun(xi: np.ndarray) -> np.ndarray:
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            t = t0 + xi[3:6]
            parts = []
            for pts_b, dt_map, W_im, H_im in dt_active:
                pc = pts_b @ R.T + t
                if oob_penalty:
                    z_raw = pc[:, 2]
                    zc = np.maximum(z_raw, 1.0)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    d_in = bilinear_sample_dt_exact(dt_map, u, v)
                    dx_out = np.maximum(0.0, -u) + np.maximum(0.0, u - (W_im - 1.0))
                    dy_out = np.maximum(0.0, -v) + np.maximum(0.0, v - (H_im - 1.0))
                    dz_out = np.maximum(0.0, 1.0 - z_raw) * 20.0
                    is_oob = (z_raw < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)
                    val = np.where(is_oob, dt_gate_px + np.hypot(dx_out, dy_out) + dz_out, d_in)
                    parts.append(val / f_scale_dt_px)
                else:
                    zc = np.maximum(pc[:, 2], 0.5)
                    u = fx * pc[:, 0] / zc + cx
                    v = fy * pc[:, 1] / zc + cy
                    parts.append(bilinear_sample_dt_exact(dt_map, u, v) / f_scale_dt_px)
            if use_rp:
                dR = R @ R_prior.T
                rv = Rotation.from_matrix(dR).as_rotvec()
                parts.append(rv / sigma_r_rad)
            out_r = np.concatenate(parts)
            if record_evals:
                zc_tot = float(0.5 * np.sum(w_dt * np.log1p(out_r[:n_dt_tot] ** 2)))
                eval_log.append({
                    "eval_idx": len(eval_log),
                    "xi": [float(v) for v in xi],
                    "cost": zc_tot,
                })
            return out_r

        def jac_analytic(xi: np.ndarray) -> np.ndarray:
            J_dt, _, _ = compute_analytic_dt_jacobian(
                xi, R0, t0, dt_active_meta, K,
                f_scale_dt_px=f_scale_dt_px, dt_gate_px=dt_gate_px, oob_penalty=oob_penalty,
            )
            if not use_rp:
                return J_dt
            R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
            dR = R @ R_prior.T
            rv = Rotation.from_matrix(dR).as_rotvec()
            J_rp = np.zeros((3, 6), dtype=np.float64)
            J_rp[:, :3] = np.linalg.solve(_left_jac_so3(rv), _left_jac_so3(xi[:3])) / sigma_r_rad
            return np.vstack([J_dt, J_rp])

        r0 = fun(np.zeros(6))
        cost_before = float(0.5 * np.sum(loss_fn(r0 * r0)[0]))
        if jac_mode == "analytic":
            res = least_squares(
                fun, np.zeros(6), jac=jac_analytic, method="trf", loss=loss_fn,
                x_scale="jac", max_nfev=max_nfev, ftol=ftol, xtol=xtol,
            )
        else:
            res = least_squares(
                fun, np.zeros(6), jac=jac_mode, method="trf", loss=loss_fn,
                x_scale="jac", diff_step=diff_step, max_nfev=max_nfev, ftol=ftol, xtol=xtol,
            )

        prop_cost_after = float(res.cost)
        opt_ok = bool(res.success) and bool(np.all(np.isfinite(res.x)))
        X_before = X.copy()
        X_prop = np.eye(4, dtype=np.float64)
        if np.all(np.isfinite(res.x)):
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + res.x[3:6]
        else:
            X_prop = X_before.copy()
        if opt_ok:
            X = X_prop.copy()

        dt_end = []
        n_oob = 0
        Rf, tf = X[:3, :3], X[:3, 3]
        for pts_b, dt_map, W_im, H_im in dt_active:
            pc = pts_b @ Rf.T + tf
            zc = np.maximum(pc[:, 2], 0.5)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            n_oob += int(np.sum((pc[:, 2] < 1.0) | (u < 0.0) | (u > W_im - 1.0) | (v < 0.0) | (v > H_im - 1.0)))
            dt_end.append(bilinear_sample_dt_exact(dt_map, u, v))
        med_px = float(np.median(np.concatenate(dt_end)))
        oob_ratio = float(n_oob / max(n_dt_tot, 1))
        last_diag = {
            "n_dt": n_dt_tot,
            "med_dt_px": round(med_px, 2),
            "oob_ratio": round(oob_ratio, 4),
            "opt_success": opt_ok,
            "opt_status": int(res.status),
        }
        outer_traces.append({
            "iter": oit,
            "n_dt": n_dt_tot,
            "n_valid_frames": len(dt_active_meta),
            "skipped_insufficient": False,
            "X_before": X_before.tolist(),
            "X_prop": X_prop.tolist(),
            "X_after": X.tolist(),
            "cost_before": cost_before,
            "prop_cost_after": prop_cost_after,
            "cost_after": prop_cost_after if opt_ok else cost_before,
            "cost_drop_prop": cost_before - prop_cost_after,
            "opt_success": opt_ok,
            "opt_status": int(res.status),
            "opt_message": str(res.message),
            "nfev": int(res.nfev),
            "njev": int(res.njev) if res.njev is not None else -1,
            "optimality": float(res.optimality),
            "accepted": opt_ok,
            "prop_dx": [float(v) for v in res.x],
            "acc_dx": [float(v) for v in res.x] if opt_ok else [0.0] * 6,
            "prop_dt_cm": float(np.linalg.norm(res.x[3:6]) * 100.0) if np.all(np.isfinite(res.x)) else math.nan,
            "prop_dr_deg": float(np.rad2deg(np.linalg.norm(res.x[:3]))) if np.all(np.isfinite(res.x)) else math.nan,
            "med_dt_px": med_px,
            "oob_ratio": oob_ratio,
            "jac_at_sol": np.asarray(res.jac, dtype=np.float64) if False else None,
            "eval_log": eval_log if record_evals else [],
        })

    return X, {**last_diag, "outer_traces": outer_traces}
