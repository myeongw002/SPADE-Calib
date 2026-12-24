#!/usr/bin/env python3
"""SPADE-EXP-105B shared constants, HBA/GLIM trajectory adapter, and Phase 0 audit.

Strictly read-only on EXP-105A HBA outputs, GLIM64 originals, and src/.
GT is never passed into any solver loader.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp104b_metrics import check_se3_orthonormality
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv

KITTI = Path("/media/myungw00/256GB_SSD/kitti")
PYCOLMAP_PATTERN = "/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0"
G64_PATTERN = "/home/myungw00/PROJECT/glim/batch64_times/result_kitti{seq}_64/odom_lidar.txt"
EXP105A_TRAJ_DIR = ROOT / "results/exp105a_hba_trajectory_20261224/trajectories"
HBA_TRAJ_PATTERN = str(EXP105A_TRAJ_DIR / "{seq}/odom_lidar_hba.txt")
EXP104_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp104_cache"
)
EXP104_RESULTS = ROOT / "results/exp104_overlapping_balm2_20261224"
EXP105A_RESULTS = ROOT / "results/exp105a_hba_trajectory_20261224"
STREAM_PLANE_BIN = EXP104_CACHE / "exp104_plane_extract_cli"

OUT_DIR = ROOT / "results/exp105b_hba_calibration_20261224"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp105b_cache"
)

# Frozen EXP-104/105B pipeline constants (NO tuning!)
FROZEN_CONFIG: dict[str, Any] = {
    "experiment": "SPADE-EXP-105B",
    "seqs": list(ALL_SEQS),
    "camera": "Camera2",
    "hba_source": "HBA + numerical guard, EXP-105A (hku-mars/HBA a0cdd474996fd9bb76888c8d1839b49b70aa0818, judge_eigen 0/0 guard)",
    "scale_mode": "N3_METRIC_RELATIVE",
    "lag": 10,
    "lidar_min_baseline_m": 0.5,
    "use_eff_bic": True,
    "window_scheme": "W2_OVERLAP (win_size=81, nom_step=60, scan_stride=2)",
    "fixed_pose_extractor": {
        "binary": str(STREAM_PLANE_BIN),
        "voxel_size_m": 2.0,
        "layer_limit": 2,
        "min_ps": 15,
        "eigen_ratio": 1.0 / 16.0,
        "min_range_m": 0.5,
        "max_range_m": 65.0,
        "heldout_mod": 5,
        "heldout_rem": 2,
    },
    "plane_filter": {
        "n_scans_min": 4,
        "n_points_min": 60,
        "thickness_max_m": 0.08,
        "l1_min": 0.04,
    },
    "surface_c3": {
        "eig_thresh": 1.0,
        "rot_eig_thresh": 10.0,
        "use_schur_deg": True,
        "legacy_c3_fine_match": True,
        "legacy_coarse_c_scale": False,
        "f_scale_m": 0.10,
    },
    "cluster_guard_b2": {
        "mode": "B2",
        "eig_thresh": 1.0,
        "c_scale_m": 0.10,
    },
    "dt_refine": {
        "mode": "Always 6-DoF DT (EXP-098 A2)",
        "n_keyframes": 24,
        "max_adj_deg": 1.5,
        "rot_prior_deg": None,
        "oob_penalty": True,
    },
    "bootstrap": {"n_reps": 10000, "seed": 0},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_odom_lidar_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load GLIM/HBA odom_lidar*.txt (t tx ty tz qx qy qz qw, xyzw) -> (timestamps, T_world_lidar)."""
    raw = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if raw.shape[1] != 8:
        raise ValueError(f"Expected 8 columns in {path}, got {raw.shape}")
    ts = raw[:, 0].copy()
    T = np.repeat(np.eye(4, dtype=np.float64)[None], len(raw), axis=0)
    T[:, :3, :3] = Rotation.from_quat(raw[:, 4:8]).as_matrix()
    T[:, :3, 3] = raw[:, 1:4]
    return ts, T


def load_hba_se3_with_meta(seq: str) -> dict[str, Any]:
    """Load EXP-105A HBA trajectory + frame_ids + metadata + fingerprint."""
    tdir = EXP105A_TRAJ_DIR / seq
    odom_path = tdir / "odom_lidar_hba.txt"
    fids_path = tdir / "frame_ids.csv"
    meta_path = tdir / "pose_metadata.json"
    for p in (odom_path, fids_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing EXP-105A file: {p}")

    ts, T = load_odom_lidar_txt(odom_path)
    with fids_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fids = np.array([int(r["frame_id"]) for r in rows], dtype=np.int64)
    ts_csv = np.array([float(r["timestamp_s"]) for r in rows], dtype=np.float64)
    if len(fids) != len(ts):
        raise ValueError(f"Seq {seq}: frame_ids len ({len(fids)}) != odom len ({len(ts)})")
    if float(np.max(np.abs(ts - ts_csv))) > 1e-6:
        raise ValueError(f"Seq {seq}: odom timestamps mismatch frame_ids.csv")
    if not np.all(np.diff(fids) > 0):
        raise ValueError(f"Seq {seq}: HBA frame_ids not strictly increasing")

    meta = json.loads(meta_path.read_text())
    return {
        "seq": seq,
        "odom_path": str(odom_path),
        "sha256": sha256_file(odom_path),
        "timestamps": ts,
        "frame_ids": fids,
        "T_world_lidar": T,
        "meta": meta,
    }


def load_glim_se3_with_ts(seq: str) -> dict[str, Any]:
    p = Path(G64_PATTERN.format(seq=seq))
    ts, T = load_odom_lidar_txt(p)
    return {
        "seq": seq,
        "odom_path": str(p),
        "sha256": sha256_file(p),
        "timestamps": ts,
        "T_world_lidar": T,
    }


def phase0_audit_all11() -> list[dict[str, Any]]:
    """Run all 13 Phase 0 checks across KITTI 00–10 and write manifest & config."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for seq in ALL_SEQS:
        gl = load_glim_se3_with_ts(seq)
        hb = load_hba_se3_with_meta(seq)
        t_kitti = np.loadtxt(KITTI / f"data_odometry_calib/sequences/{seq}/times.txt", dtype=np.float64)
        t_k1 = t_kitti + 1.0
        z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        n_colmap = int(len(z_base["col_registered"]))
        n_col_reg = int(np.sum(z_base["col_registered"]))
        bounds = z_base["boundaries"]

        n_gl, n_hb = len(gl["T_world_lidar"]), len(hb["T_world_lidar"])
        min_len = min(n_gl, n_hb, len(t_k1))
        gl_dt_ms = float(np.max(np.abs(gl["timestamps"][:min_len] - t_k1[:min_len])) * 1e3)
        hb_dt_ms = float(np.max(np.abs(hb["timestamps"][:min_len] - t_k1[:min_len])) * 1e3)
        ts_match_ok = bool(np.allclose(gl["timestamps"][:min_len], hb["timestamps"][:min_len], atol=1e-6))

        o_gl = check_se3_orthonormality(gl["T_world_lidar"])
        o_hb = check_se3_orthonormality(hb["T_world_lidar"])
        fids_eq_idx = bool(np.array_equal(hb["frame_ids"], np.arange(n_hb, dtype=np.int64)))

        # Verify EXP-105A saved odom SHA256 hasn't drifted if stored in metadata
        meta_sha = hb["meta"].get("odom_lidar_hba_sha256", "")
        sha_ok = (meta_sha == "" or meta_sha == hb["sha256"])

        rows.append({
            "seq": seq,
            "n_kitti": len(t_kitti),
            "n_glim": n_gl,
            "n_hba": n_hb,
            "n_common_glim_hba": min(n_gl, n_hb),
            "n_missing_tail": len(t_kitti) - n_gl,
            "n_colmap_frames": n_colmap,
            "n_colmap_registered": n_col_reg,
            "glim_bound_end": int(bounds[-1]),
            "bound_within_hba": bool(int(bounds[-1]) <= n_hb),
            "fids_eq_arange": fids_eq_idx,
            "glim_kitti_max_dt_ms": round(gl_dt_ms, 6),
            "hba_kitti_max_dt_ms": round(hb_dt_ms, 6),
            "ts_glim_hba_match": ts_match_ok,
            "glim_ortho_err": o_gl["max_ortho_err"],
            "hba_ortho_err": o_hb["max_ortho_err"],
            "glim_det_min": o_gl["min_det"],
            "hba_det_min": o_hb["min_det"],
            "glim_nonfinite": o_gl["n_nonfinite"],
            "hba_nonfinite": o_hb["n_nonfinite"],
            "hba_meta_sha_ok": sha_ok,
            "glim_sha256_16": gl["sha256"][:16],
            "hba_sha256_16": hb["sha256"][:16],
        })

    write_csv(OUT_DIR / "input_manifest.csv", rows)
    # Write experiment_config.yaml cleanly (valid YAML subset)
    yaml_lines = [
        "experiment: SPADE-EXP-105B",
        f"hba_source: \"{FROZEN_CONFIG['hba_source']}\"",
        f"scale_mode: {FROZEN_CONFIG['scale_mode']}",
        f"lag: {FROZEN_CONFIG['lag']}",
        f"lidar_min_baseline_m: {FROZEN_CONFIG['lidar_min_baseline_m']}",
        f"use_eff_bic: {str(FROZEN_CONFIG['use_eff_bic']).lower()}",
        f"window_scheme: \"{FROZEN_CONFIG['window_scheme']}\"",
        "fixed_pose_extractor:",
        "  voxel_size_m: 2.0",
        "  layer_limit: 2",
        "  min_ps: 15",
        "  eigen_ratio: 0.0625",
        "  min_range_m: 0.5",
        "  max_range_m: 65.0",
        "  heldout_mod: 5",
        "  heldout_rem: 2",
        "surface_c3:",
        "  eig_thresh: 1.0",
        "  rot_eig_thresh: 10.0",
        "  use_schur_deg: true",
        "  legacy_c3_fine_match: true",
        "  legacy_coarse_c_scale: false",
        "  f_scale_m: 0.10",
        "dt_refine:",
        "  mode: \"Always 6-DoF DT (EXP-098 A2)\"",
        "  n_keyframes: 24",
        "  max_adj_deg: 1.5",
        "  oob_penalty: true",
        "bootstrap:",
        "  n_reps: 10000",
        "  seed: 0",
        "seqs: [\"00\", \"01\", \"02\", \"03\", \"04\", \"05\", \"06\", \"07\", \"08\", \"09\", \"10\"]",
    ]
    (OUT_DIR / "experiment_config.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    rs = phase0_audit_all11()
    print(f"[EXP-105B Phase 0] Audited {len(rs)}/11 seqs -> {OUT_DIR / 'input_manifest.csv'}")
    for r in rs:
        print(
            f"  Seq {r['seq']}: gl={r['n_glim']} hb={r['n_hba']} tail={r['n_missing_tail']} "
            f"fids_ok={r['fids_eq_arange']} ts_ok={r['ts_glim_hba_match']} "
            f"dt_max=({r['glim_kitti_max_dt_ms']:.4f}/{r['hba_kitti_max_dt_ms']:.4f}ms) "
            f"nf=({r['glim_nonfinite']}/{r['hba_nonfinite']}) sha_ok={r['hba_meta_sha_ok']}"
        )
