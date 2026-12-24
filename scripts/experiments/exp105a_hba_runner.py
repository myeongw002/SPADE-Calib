#!/usr/bin/env python3
"""SPADE-EXP-105A Runner: Execute official hku-mars/HBA (standalone ROS-free CLI)
on KITTI Odometry 00-10 initialized by GLIM64 (100% GT-free).

Strict guarantees:
- Zero ground-truth poses are read or passed to HBA.
- GLIM64 original files are strictly read-only (verified via SHA-256 before/after).
- Strict timestamp matching against KITTI times.txt + 1.0 s.
- No silent fallback to GLIM on HBA failure or NaN/Inf.
- Output format matches GLIM64 odom_lidar.txt:
    timestamp tx ty tz qx qy qz qw  (xyzw)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Fixed paths
HBA_REPO = Path("/home/myungw00/PROJECT/HBA")
DEFAULT_HBA_BIN = HBA_REPO / "standalone" / "hba_cli"
GLIM_ROOT = Path("/home/myungw00/PROJECT/glim/batch64_times")
KITTI_VELO_ROOT = Path("/media/myungw00/256GB_SSD/kitti/data_odometry_velodyne/sequences")
KITTI_CALIB_ROOT = Path("/media/myungw00/256GB_SSD/kitti/data_odometry_calib/sequences")
RESULT_ROOT = Path("/home/myungw00/PROJECT/SPADE-Calib/results/exp105a_hba_trajectory_20261224")
RAW_ROOT = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp105a_hba_raw"
)

DEFAULT_SEQ_ORDER = ["07", "04", "01", "00", "02", "03", "05", "06", "08", "09", "10"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15 or not math.isfinite(n):
        return np.full((3, 3), np.nan, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_angle_deg(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> float:
    n1 = np.linalg.norm(q1_xyzw)
    n2 = np.linalg.norm(q2_xyzw)
    if n1 < 1e-15 or n2 < 1e-15:
        return float("nan")
    dot = float(np.clip(abs(np.dot(q1_xyzw / n1, q2_xyzw / n2)), 0.0, 1.0))
    return math.degrees(2.0 * math.acos(dot))


def load_glim_odom(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return timestamps (N,), translations (N,3), quaternions xyzw (N,4)."""
    rows = []
    with path.open("r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 8:
                raise ValueError(f"Malformed GLIM line in {path}: {s}")
            rows.append([float(v) for v in parts[:8]])
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1:4], arr[:, 4:8]


def load_kitti_times(path: Path) -> np.ndarray:
    vals = [float(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    return np.asarray(vals, dtype=np.float64)


def match_timestamps(
    glim_ts: np.ndarray, kitti_ts: np.ndarray, offset_s: float = 1.0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Nearest-neighbor match glim_ts against kitti_ts + offset_s."""
    shifted = kitti_ts + offset_s
    idx = np.searchsorted(shifted, glim_ts, side="left")
    matched = np.empty_like(idx)
    dts_ms = np.empty(len(glim_ts), dtype=np.float64)
    for i, (t, pos) in enumerate(zip(glim_ts, idx)):
        cands = []
        if pos > 0:
            cands.append(pos - 1)
        if pos < len(shifted):
            cands.append(pos)
        best = min(cands, key=lambda k: abs(shifted[k] - t))
        matched[i] = best
        dts_ms[i] = abs(shifted[best] - t) * 1000.0

    n_unique = int(len(np.unique(matched)))
    is_strictly_inc = bool(np.all(np.diff(matched) > 0)) if len(matched) > 1 else True
    stats = {
        "n_glim": int(len(glim_ts)),
        "n_kitti": int(len(kitti_ts)),
        "n_unique_matched": n_unique,
        "strictly_increasing": is_strictly_inc,
        "first_frame_id": int(matched[0]),
        "last_frame_id": int(matched[-1]),
        "dt_med_ms": float(np.median(dts_ms)),
        "dt_p95_ms": float(np.percentile(dts_ms, 95)),
        "dt_max_ms": float(np.max(dts_ms)),
    }
    if n_unique != len(glim_ts) or not is_strictly_inc:
        raise RuntimeError(f"Non-unique or non-monotonic timestamp match: {stats}")
    return matched.astype(np.int64), stats


def validate_trajectory(
    pos_out: np.ndarray,
    quat_out_xyzw: np.ndarray,
    pos_init: np.ndarray,
    quat_init_xyzw: np.ndarray,
    matched_ts: np.ndarray,
) -> dict[str, Any]:
    n = len(pos_init)
    if len(pos_out) != n or len(quat_out_xyzw) != n:
        return {"valid": False, "error": f"row_count mismatch: got {len(pos_out)}, expected {n}"}

    nan_inf_cnt = int(
        np.sum(~np.all(np.isfinite(pos_out), axis=1) | ~np.all(np.isfinite(quat_out_xyzw), axis=1))
    )
    non_ortho_cnt = 0
    bad_det_cnt = 0
    corr_t = []
    corr_r = []
    for i in range(n):
        if not np.all(np.isfinite(pos_out[i])) or not np.all(np.isfinite(quat_out_xyzw[i])):
            continue
        R = quat_xyzw_to_rotmat(quat_out_xyzw[i])
        if not np.all(np.isfinite(R)):
            non_ortho_cnt += 1
            bad_det_cnt += 1
            continue
        if np.linalg.norm(R.T @ R - np.eye(3)) > 1e-6:
            non_ortho_cnt += 1
        if abs(np.linalg.det(R) - 1.0) > 1e-6:
            bad_det_cnt += 1
        corr_t.append(float(np.linalg.norm(pos_out[i] - pos_init[i])))
        corr_r.append(quat_angle_deg(quat_out_xyzw[i], quat_init_xyzw[i]))

    dup_ts_cnt = int(len(matched_ts) - len(np.unique(matched_ts)))
    step_out = np.linalg.norm(np.diff(pos_out, axis=0), axis=1) if n > 1 else np.array([0.0])
    step_init = np.linalg.norm(np.diff(pos_init, axis=0), axis=1) if n > 1 else np.array([0.0])
    finite_steps = step_out[np.isfinite(step_out)]
    finite_step_diff = np.abs(step_out - step_init)
    finite_step_diff = finite_step_diff[np.isfinite(finite_step_diff)]

    f0_t_err = float(np.linalg.norm(pos_out[0] - pos_init[0])) if np.all(np.isfinite(pos_out[0])) else float("nan")
    f0_r_err = quat_angle_deg(quat_out_xyzw[0], quat_init_xyzw[0])

    valid = (nan_inf_cnt == 0) and (non_ortho_cnt == 0) and (bad_det_cnt == 0) and (dup_ts_cnt == 0)
    return {
        "valid": bool(valid),
        "n_rows": int(n),
        "nan_inf_cnt": nan_inf_cnt,
        "non_ortho_cnt": non_ortho_cnt,
        "bad_det_cnt": bad_det_cnt,
        "dup_ts_cnt": dup_ts_cnt,
        "max_step_m": float(np.max(finite_steps)) if len(finite_steps) else float("nan"),
        "max_step_jump_vs_glim_m": float(np.max(finite_step_diff)) if len(finite_step_diff) else float("nan"),
        "med_corr_t_m": float(np.median(corr_t)) if corr_t else float("nan"),
        "max_corr_t_m": float(np.max(corr_t)) if corr_t else float("nan"),
        "med_corr_r_deg": float(np.median(corr_r)) if corr_r else float("nan"),
        "max_corr_r_deg": float(np.max(corr_r)) if corr_r else float("nan"),
        "frame0_pos_err_m": f0_t_err,
        "frame0_rot_err_deg": f0_r_err,
    }


def collect_environment(hba_bin: Path) -> dict[str, Any]:
    hba_commit = subprocess.check_output(
        ["git", "-C", str(HBA_REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    hba_status = subprocess.check_output(
        ["git", "-C", str(HBA_REPO), "status", "-s", "--untracked-files=no"], text=True
    ).strip()
    ldd_out = subprocess.check_output(["ldd", str(hba_bin)], text=True)
    gtsam_line = [l.strip() for l in ldd_out.splitlines() if "libgtsam" in l]
    pcl_lines = [l.strip() for l in ldd_out.splitlines() if "libpcl_" in l]
    mem_total_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "mem_total_gib": round(mem_total_gib, 2),
        "hba_repo": str(HBA_REPO),
        "hba_commit": hba_commit,
        "hba_tracked_modified": bool(hba_status),
        "hba_tracked_status": hba_status,
        "hba_bin": str(hba_bin),
        "hba_bin_sha256": sha256_file(hba_bin),
        "hba_bin_gtsam_link": gtsam_line,
        "hba_bin_pcl_links": pcl_lines,
        "gt_passed_to_hba": False,
    }


def write_experiment_config(thread_num: int, hba_bin: Path, seq_order: list[str]) -> None:
    cfg = f"""experiment: SPADE-EXP-105A
description: Official hku-mars/HBA standalone ROS-free integration on KITTI 00-10 (GLIM64 init, 100% GT-free)
hba_repo: {HBA_REPO}
hba_commit: a0cdd474996fd9bb76888c8d1839b49b70aa0818
hba_license: GPLv2
hba_binary: {hba_bin}
gt_passed_to_hba: false
scan_stride: 1
timestamp_matching: "KITTI times.txt + 1.0 s nearest unique monotonic"
sequence_order: [{", ".join(f'"{s}"' for s in seq_order)}]
hba_official_parameters:
  total_layer_num: 3
  thread_num: {thread_num}
  WIN_SIZE: 10
  GAP: 5
  downsample_size: 0.1
  voxel_size: 4.0
  layer_limit: 2
  MIN_PT: 15
  local_eigen_ratio: 0.1
  global_eigen_ratio: 0.2
  reject_ratio: 0.05
  max_iter: 10
  keyframe_downsample_size: 0.05
  FULL_HESS: true
  ENABLE_FILTER: false
  pgo_solver: "GTSAM ISAM2 (relinearizeThreshold=0.01, relinearizeSkip=1, 1 pass)"
  output_frame_restoration: "T_world_opt = T_world_init0 * T_hba_local"
"""
    (RESULT_ROOT / "experiment_config.yaml").write_text(cfg)


def rebuild_tables_from_disk() -> None:
    """Rebuild input_manifest.csv, hba_execution_summary.csv, hba_layer_statistics.csv from pose_metadata.json."""
    traj_root = RESULT_ROOT / "trajectories"
    if not traj_root.is_dir():
        return
    metas = []
    for p in sorted(traj_root.glob("*/pose_metadata.json")):
        metas.append(json.loads(p.read_text()))
    if not metas:
        return

    # Sort by KITTI seq ID
    metas.sort(key=lambda m: m["seq"])

    with (RESULT_ROOT / "input_manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "seq", "n_glim", "n_kitti", "n_bin", "n_matched", "first_frame_id", "last_frame_id",
            "strictly_increasing", "dt_med_ms", "dt_p95_ms", "dt_max_ms",
            "glim_sha256_before", "glim_sha256_after", "glim_unchanged",
        ])
        for m in metas:
            tm = m["timestamp_matching"]
            w.writerow([
                m["seq"], tm["n_glim"], tm["n_kitti"], m["n_bin_files"], m["n_matched"],
                tm["first_frame_id"], tm["last_frame_id"], tm["strictly_increasing"],
                f'{tm["dt_med_ms"]:.6f}', f'{tm["dt_p95_ms"]:.6f}', f'{tm["dt_max_ms"]:.6f}',
                m["glim_sha256_before"], m["glim_sha256_after"], m["glim_unchanged"],
            ])

    with (RESULT_ROOT / "hba_execution_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "seq", "status", "returncode", "n_scans", "wall_time_s", "hba_runtime_s", "peak_rss_mib",
            "l1_windows", "l2_windows", "global_win_size", "global_outer_iters", "global_runtime_s",
            "pgo_ok", "pgo_vertices", "pgo_l0_factors", "pgo_l0_skip_zero", "pgo_l0_nonfinite",
            "pgo_upper_factors", "pgo_upper_skip_zero", "pgo_upper_nonfinite", "pgo_runtime_s",
            "nan_inf_cnt", "non_ortho_cnt", "bad_det_cnt", "dup_ts_cnt",
            "med_corr_t_m", "max_corr_t_m", "med_corr_r_deg", "max_corr_r_deg",
            "max_step_jump_vs_glim_m", "frame0_pos_err_m", "frame0_rot_err_deg", "error",
        ])
        for m in metas:
            d = m.get("hba_diag") or {}
            ls = d.get("layers") or []
            l1w = ls[0]["n_windows"] if len(ls) > 0 else ""
            l2w = ls[1]["n_windows"] if len(ls) > 1 else ""
            gb = d.get("global_ba") or {}
            pg = d.get("pgo") or {}
            val = m.get("validation") or {}
            w.writerow([
                m["seq"], m["status"], m["returncode"], m["n_matched"],
                f'{m["wall_time_s"]:.3f}',
                f'{d.get("total_runtime_s", float("nan")):.3f}' if "total_runtime_s" in d else "",
                f'{d.get("peak_rss_mib", float("nan")):.1f}' if "peak_rss_mib" in d else "",
                l1w, l2w, gb.get("window_size", ""), gb.get("outer_iters", ""),
                f'{gb.get("total_s", float("nan")):.3f}' if "total_s" in gb else "",
                pg.get("pgo_ok", ""), pg.get("vertex_size", ""),
                pg.get("layer0_factors_added", ""), pg.get("layer0_skipped_zero_norm", ""), pg.get("layer0_nonfinite_var", ""),
                pg.get("upper_factors_added", ""), pg.get("upper_skipped_zero_norm", ""), pg.get("upper_nonfinite_var", ""),
                f'{pg.get("pgo_runtime_s", float("nan")):.3f}' if "pgo_runtime_s" in pg else "",
                val.get("nan_inf_cnt", ""), val.get("non_ortho_cnt", ""), val.get("bad_det_cnt", ""), val.get("dup_ts_cnt", ""),
                f'{val.get("med_corr_t_m", float("nan")):.5f}' if "med_corr_t_m" in val else "",
                f'{val.get("max_corr_t_m", float("nan")):.5f}' if "max_corr_t_m" in val else "",
                f'{val.get("med_corr_r_deg", float("nan")):.5f}' if "med_corr_r_deg" in val else "",
                f'{val.get("max_corr_r_deg", float("nan")):.5f}' if "max_corr_r_deg" in val else "",
                f'{val.get("max_step_jump_vs_glim_m", float("nan")):.5f}' if "max_step_jump_vs_glim_m" in val else "",
                f'{val.get("frame0_pos_err_m", float("nan")):.3e}' if "frame0_pos_err_m" in val else "",
                f'{val.get("frame0_rot_err_deg", float("nan")):.3e}' if "frame0_rot_err_deg" in val else "",
                m.get("error", ""),
            ])

    with (RESULT_ROOT / "hba_layer_statistics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "seq", "layer", "thread_num", "pose_size", "n_windows", "n_full_windows", "n_tail_windows",
            "tail", "last_win_size", "next_pose_size", "hessian_size",
            "outer_iters_mean", "inner_iters_sum", "plane_voxels_init_mean", "plane_voxels_final_mean",
            "plane_voxels_final_min", "rejected_voxels_last_mean",
            "empty_voxel_iters", "ldlt_non_success", "eig_div_zero_risk", "num_all_zero_risk",
            "residual1_zero_risk", "hess_nonfinite_cnt", "hess_zero_norm_cnt", "hess_tiny_comp_cnt",
            "runtime_s",
        ])
        for m in metas:
            d = m.get("hba_diag") or {}
            for L in d.get("layers", []):
                w.writerow([
                    m["seq"], f"L{L['layer_num']}", L["thread_num"], L["pose_size"],
                    L["n_windows"], L["n_full_windows"], L["n_tail_windows"],
                    L["tail"], L["last_win_size"], L["next_pose_size"], L["hessian_size"],
                    f'{L["outer_iters_mean"]:.3f}', L["inner_iters_sum"],
                    f'{L["plane_voxels_init_mean"]:.1f}', f'{L["plane_voxels_final_mean"]:.1f}',
                    L["plane_voxels_final_min"], f'{L["rejected_voxels_last_mean"]:.1f}',
                    L["empty_voxel_iters"], L["ldlt_non_success"], L["eig_div_zero_risk"],
                    L["num_all_zero_risk"], L["residual1_zero_risk"],
                    L["hess_nonfinite_cnt"], L["hess_zero_norm_cnt"], L["hess_tiny_comp_cnt"],
                    f'{L["runtime_s"]:.3f}',
                ])
            gb = d.get("global_ba")
            if gb:
                iters = gb.get("iters", [])
                pv0 = iters[0]["plane_voxels"] if iters else 0
                pvf = iters[-1]["plane_voxels"] if iters else 0
                rej_last = iters[-1]["rejected"] if iters else 0
                in_sum = sum(it["inner_iters"] for it in iters)
                ldlt_f = sum(it["ldlt_non_success"] for it in iters)
                eig_r = sum(it["eig_div_zero_risk"] for it in iters)
                r1_z = sum(it["residual1_zero_risk"] for it in iters)
                w.writerow([
                    m["seq"], "L3_GLOBAL", m["requested_thread_num"], gb["window_size"],
                    1, 1, 0, 0, gb["window_size"], 0, gb["hessian_size"],
                    f'{gb["outer_iters"]:.3f}', in_sum,
                    f"{pv0:.1f}", f"{pvf:.1f}", pvf, f"{rej_last:.1f}",
                    gb["empty_voxel_iters"], ldlt_f, eig_r,
                    gb["num_all_zero_risk"], r1_z,
                    gb["hess_nonfinite_cnt"], gb["hess_zero_norm_cnt"], gb["hess_tiny_comp_cnt"],
                    f'{gb["total_s"]:.3f}',
                ])


def run_sequence(seq: str, hba_bin: Path, thread_num: int, resume: bool) -> dict[str, Any]:
    traj_dir = RESULT_ROOT / "trajectories" / seq
    raw_dir = RAW_ROOT / seq
    log_path = RESULT_ROOT / "logs" / f"{seq}.log"
    meta_path = traj_dir / "pose_metadata.json"

    if resume and meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if old.get("status") == "OK":
            print(f"[Seq {seq}] Resume: already OK, skipping.", flush=True)
            return old

    traj_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    glim_path = GLIM_ROOT / f"result_kitti{seq}_64" / "odom_lidar.txt"
    times_path = KITTI_CALIB_ROOT / seq / "times.txt"
    velo_dir = KITTI_VELO_ROOT / seq / "velodyne"
    if not glim_path.is_file() or not times_path.is_file() or not velo_dir.is_dir():
        raise FileNotFoundError(f"Missing inputs for Seq {seq}: {glim_path}, {times_path}, {velo_dir}")

    glim_sha_before = sha256_file(glim_path)
    glim_ts, glim_pos, glim_q_xyzw = load_glim_odom(glim_path)
    kitti_ts = load_kitti_times(times_path)
    n_bin_files = len(list(velo_dir.glob("*.bin")))
    matched_fids, ts_stats = match_timestamps(glim_ts, kitti_ts, offset_s=1.0)
    matched_ts = kitti_ts[matched_fids] + 1.0

    # Write manifest (tx ty tz qw qx qy qz -> wxyz for HBA mypcl::pose)
    manifest_path = raw_dir / "manifest.txt"
    with manifest_path.open("w") as f:
        for i, fid in enumerate(matched_fids):
            bp = velo_dir / f"{int(fid):06d}.bin"
            if not bp.is_file():
                raise FileNotFoundError(f"Missing velodyne scan: {bp}")
            tx, ty, tz = glim_pos[i]
            qx, qy, qz, qw = glim_q_xyzw[i]
            f.write(f"{bp} {tx:.12f} {ty:.12f} {tz:.12f} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f}\n")

    # Save frame_ids.csv
    frame_ids_csv = traj_dir / "frame_ids.csv"
    with frame_ids_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_idx", "frame_id", "timestamp_s"])
        for i, (fid, ts) in enumerate(zip(matched_fids, matched_ts)):
            w.writerow([i, int(fid), f"{ts:.9f}"])

    diag_path = raw_dir / "diag.json"
    cmd = [
        str(hba_bin),
        "--manifest", str(manifest_path),
        "--out-dir", str(raw_dir),
        "--raw-out-dir", str(raw_dir),
        "--out-meta", str(diag_path),
        "--total-layer-num", "3",
        "--thread-num", str(thread_num),
    ]
    print(f"[Seq {seq}] Starting HBA ({len(matched_fids)} scans, threads={thread_num}) ...", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w") as lf:
        lf.write(f"# CMD: {' '.join(cmd)}\n")
        lf.write(f"# START_UTC: {datetime.now(timezone.utc).isoformat()}\n")
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
        lf.write(f"\n# END_UTC: {datetime.now(timezone.utc).isoformat()}\n")
        lf.write(f"# RETURN_CODE: {proc.returncode}\n")
    wall_s = time.perf_counter() - t0

    glim_sha_after = sha256_file(glim_path)
    hba_diag = json.loads(diag_path.read_text()) if diag_path.is_file() else {}
    poses_world_path = raw_dir / "poses_world.txt"

    status = "OK"
    error_msg = ""
    validation: dict[str, Any] = {}
    odom_out_path = traj_dir / "odom_lidar_hba.txt"

    if poses_world_path.is_file():
        arr = np.loadtxt(poses_world_path, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        pos_out = arr[:, 0:3]
        q_out_xyzw = arr[:, 3:7]
        validation = validate_trajectory(pos_out, q_out_xyzw, glim_pos, glim_q_xyzw, matched_ts)

        # Always write odom_lidar_hba.txt for inspection if shape matches (marked invalid in metadata if NaN/Inf)
        if len(pos_out) == len(matched_ts):
            with odom_out_path.open("w") as f:
                for i in range(len(matched_ts)):
                    f.write(
                        f"{matched_ts[i]:.9f} "
                        f"{pos_out[i,0]:.9f} {pos_out[i,1]:.9f} {pos_out[i,2]:.9f} "
                        f"{q_out_xyzw[i,0]:.9f} {q_out_xyzw[i,1]:.9f} {q_out_xyzw[i,2]:.9f} {q_out_xyzw[i,3]:.9f}\n"
                    )
        if proc.returncode != 0:
            status = "FAIL"
            error_msg = f"hba_cli returncode={proc.returncode}"
        elif not validation.get("valid", False):
            status = "INVALID_POSES"
            error_msg = f"validation failed: {validation}"
    else:
        status = "FAIL"
        error_msg = f"poses_world.txt missing (returncode={proc.returncode})"

    if glim_sha_before != glim_sha_after:
        status = "FAIL"
        error_msg += " | GLIM file SHA-256 changed!"

    meta = {
        "seq": seq,
        "status": status,
        "error": error_msg,
        "returncode": proc.returncode,
        "wall_time_s": wall_s,
        "requested_thread_num": thread_num,
        "hba_bin": str(hba_bin),
        "hba_bin_sha256": sha256_file(hba_bin),
        "gt_passed_to_hba": False,
        "glim_path": str(glim_path),
        "glim_sha256_before": glim_sha_before,
        "glim_sha256_after": glim_sha_after,
        "glim_unchanged": glim_sha_before == glim_sha_after,
        "n_bin_files": n_bin_files,
        "n_matched": int(len(matched_fids)),
        "timestamp_matching": ts_stats,
        "raw_output_dir": str(raw_dir),
        "log_path": str(log_path),
        "odom_lidar_hba_path": str(odom_out_path) if odom_out_path.is_file() else "",
        "frame_ids_csv_path": str(frame_ids_csv),
        "validation": validation,
        "hba_diag": hba_diag,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[Seq {seq}] {status} | wall={wall_s:.2f}s | peak_rss={hba_diag.get('peak_rss_mib', 0):.1f} MiB "
        f"| nan_inf={validation.get('nan_inf_cnt', -1)} | med_dt={validation.get('med_corr_t_m', float('nan')):.4f}m "
        f"| max_dt={validation.get('max_corr_t_m', float('nan')):.4f}m",
        flush=True,
    )
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="SPADE-EXP-105A official HBA runner")
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_SEQ_ORDER)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--thread-num", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1, help="Kept at 1 for safe sequential RAM usage")
    ap.add_argument("--hba-bin", type=Path, default=DEFAULT_HBA_BIN)
    args = ap.parse_args()

    if not args.hba_bin.is_file():
        raise FileNotFoundError(f"HBA CLI not found: {args.hba_bin}")

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_ROOT.mkdir(parents=True, exist_ok=True)

    env = collect_environment(args.hba_bin)
    (RESULT_ROOT / "environment.json").write_text(json.dumps(env, indent=2))
    write_experiment_config(args.thread_num, args.hba_bin, args.seqs)

    all_ok = True
    for seq in args.seqs:
        try:
            meta = run_sequence(seq, args.hba_bin, args.thread_num, args.resume)
            if meta["status"] != "OK":
                all_ok = False
        except Exception as exc:
            all_ok = False
            print(f"[Seq {seq}] EXCEPTION: {exc}", flush=True)
        rebuild_tables_from_disk()

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
