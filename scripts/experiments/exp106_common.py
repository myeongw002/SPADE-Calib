#!/usr/bin/env python3
"""SPADE-EXP-106 shared constants, Phase 0 audit, PGO cache, fixed-pose extractor,
and Segment-to-Window plane query adapter.

Strictly read-only on src/, EXP-104/104B/105A/105B outputs, and GLIM64 originals.
GT is NEVER passed into any solver, query, or plane-extraction function.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes, _load_planes_csv, transform_and_classify_planes
from exp104_window_and_pgo import WindowSpec, generate_windows_w2, se3_inv, solve_segment_pgo
from exp105b_common import EXP104_CACHE, EXP104_RESULTS, KITTI
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv

EXP105B_RESULTS = ROOT / "results/exp105b_hba_calibration_20261224"
EXP104B_RESULTS = ROOT / "results/exp104b_trajectory_audit_20261224"
OUT_DIR = ROOT / "results/exp106_plane_extraction_scope_20261228"
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp106_cache"
)
EXP106_PLANE_BIN = CACHE_DIR / "exp106_plane_extract_cli"
EXP104_PLANE_BIN = EXP104_CACHE / "exp104_plane_extract_cli"

CONDITIONS: tuple[str, ...] = (
    "E0_GLIM_WIN",
    "E1_GLIM_SEG",
    "E2_PGO_WIN",
    "E3_PGO_SEG",
)
SUPPORT_DIST_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-10m", 0.0, 10.0),
    ("10-20m", 10.0, 20.0),
    ("20-40m", 20.0, 40.0),
    ("40-80m", 40.0, 80.0),
    (">=80m", 80.0, float("inf")),
)

FROZEN_PARAMS: dict[str, Any] = {
    "voxel_size": 2.0,
    "min_range_m": 0.5,
    "max_range_m": 65.0,
    "eigen_ratio": 1.0 / 16.0,
    "min_ps": 15,
    "heldout_mod": 5,
    "heldout_rem": 2,
    "n_scans_min": 4,
    "n_points_min": 60,
    "thickness_max_m": 0.08,
    "l1_min": 0.04,
    "win_size": 81,
    "nom_step": 60,
    "scan_stride": 2,
    "pgo_steps": (1, 5, 15),
    "pgo_max_iters": 20,
    "max_anchor_dist_m": 65.0,
}


def load_cached_w2_balm(spec: WindowSpec, seq: str) -> dict[str, Any]:
    """Load cached EXP-104 W2 BALM2 window result without re-running BALM2."""
    wdir = EXP104_CACHE / "balm2_windows" / f"seq_{seq}" / "W2"
    prefix = f"s{spec.seg_id:02d}_w{spec.win_id:02d}_{spec.frame_ids[0]:05d}_{spec.frame_ids[-1]:05d}_"
    matches = sorted(wdir.glob(f"{prefix}*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 cached W2 npz matching {prefix}* in {wdir}, found {len(matches)}")
    z = np.load(matches[0])
    planes_w = BALM2Planes(
        voxel_id=z["p_vid"], centroids=z["p_c"], normals=z["p_n"], offsets=z["p_d"],
        eigenvalues=z["p_eig"], thickness_m=z["p_th"], planarity=z["p_plan"],
        n_points=z["p_npts"], n_scans=z["p_nsc"],
    )
    return {
        "spec": spec,
        "poses_world_lidar": np.asarray(z["poses_balm"], dtype=np.float64),
        "planes_world": planes_w,
    }


def get_seq_w2_specs(boundaries: np.ndarray) -> tuple[list[WindowSpec], dict[int, list[WindowSpec]]]:
    specs: list[WindowSpec] = []
    by_seg: dict[int, list[WindowSpec]] = {}
    for sk in range(len(boundaries) - 1):
        sw = generate_windows_w2(
            sk, int(boundaries[sk]), int(boundaries[sk + 1]),
            win_size=FROZEN_PARAMS["win_size"],
            nom_step=FROZEN_PARAMS["nom_step"],
            scan_stride=FROZEN_PARAMS["scan_stride"],
        )
        specs.extend(sw)
        by_seg[sk] = sw
    return specs, by_seg


def load_or_build_seq_pgo(seq: str, *, force_rebuild: bool = False) -> tuple[dict[int, np.ndarray], dict[int, dict[str, Any]]]:
    """Return (pgo_pose_lookup[fid]->T_WL, seg_pgo_meta[seg_id]). Cached in scratch/exp106_cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE_DIR / f"pgo_seq_{seq}.npz"
    meta_p = CACHE_DIR / f"pgo_seq_{seq}.json"
    if (not force_rebuild) and ckpt.is_file() and meta_p.is_file():
        z = np.load(ckpt)
        fids = z["frame_ids"]
        poses = z["T_opt"]
        lookup = {int(f): poses[i] for i, f in enumerate(fids)}
        return lookup, json.loads(meta_p.read_text())

    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    boundaries = np.asarray(z_base["boundaries"], dtype=np.int64)
    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    _, by_seg = get_seq_w2_specs(boundaries)

    all_fids: list[int] = []
    all_T: list[np.ndarray] = []
    seg_meta: dict[str, Any] = {}
    for sk in range(len(boundaries) - 1):
        sw = [load_cached_w2_balm(sp, seq) for sp in by_seg[sk]]
        pgo = solve_segment_pgo(
            sw, T_glim,
            steps=FROZEN_PARAMS["pgo_steps"],
            max_iters=FROZEN_PARAMS["pgo_max_iters"],
        )
        for f, T in zip(pgo["frame_ids"], pgo["T_opt"]):
            all_fids.append(int(f))
            all_T.append(T)
        seg_meta[str(sk)] = pgo["meta"]

    fids_arr = np.asarray(all_fids, dtype=np.int64)
    T_arr = np.asarray(all_T, dtype=np.float64)
    assert len(fids_arr) == len(set(all_fids)), f"Seq {seq}: duplicate frame IDs across PGO segments!"
    np.savez_compressed(ckpt, frame_ids=fids_arr, T_opt=T_arr)
    meta_p.write_text(json.dumps(seg_meta, indent=2, default=json_default))
    lookup = {int(f): T_arr[i] for i, f in enumerate(fids_arr)}
    return lookup, seg_meta


def _load_support_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {
            "voxel_id": np.empty(0, dtype=np.int64),
            "layer": np.empty(0, dtype=np.int64),
            "vx": np.empty(0, dtype=np.int64),
            "vy": np.empty(0, dtype=np.int64),
            "vz": np.empty(0, dtype=np.int64),
            "first_scan_idx": np.empty(0, dtype=np.int64),
            "last_scan_idx": np.empty(0, dtype=np.int64),
            "extent_m": np.empty(0, dtype=np.float64),
            "patch_radius_m": np.empty(0, dtype=np.float64),
            "ho_n": np.empty(0, dtype=np.int64),
            "ho_med_m": np.empty(0, dtype=np.float64),
            "ho_rmse_m": np.empty(0, dtype=np.float64),
            "ho_p90_m": np.empty(0, dtype=np.float64),
            "ho_in2_cnt": np.empty(0, dtype=np.int64),
            "ho_in5_cnt": np.empty(0, dtype=np.int64),
            "ho_in10_cnt": np.empty(0, dtype=np.int64),
        }
    return {
        "voxel_id": np.array([int(r["voxel_id"]) for r in rows], dtype=np.int64),
        "layer": np.array([int(r["layer"]) for r in rows], dtype=np.int64),
        "vx": np.array([int(r["vx"]) for r in rows], dtype=np.int64),
        "vy": np.array([int(r["vy"]) for r in rows], dtype=np.int64),
        "vz": np.array([int(r["vz"]) for r in rows], dtype=np.int64),
        "first_scan_idx": np.array([int(r["first_scan_idx"]) for r in rows], dtype=np.int64),
        "last_scan_idx": np.array([int(r["last_scan_idx"]) for r in rows], dtype=np.int64),
        "extent_m": np.array([float(r["extent_m"]) for r in rows], dtype=np.float64),
        "patch_radius_m": np.array([float(r["patch_radius_m"]) for r in rows], dtype=np.float64),
        "ho_n": np.array([int(r["ho_n"]) for r in rows], dtype=np.int64),
        "ho_med_m": np.array([float(r["ho_med_m"]) for r in rows], dtype=np.float64),
        "ho_rmse_m": np.array([float(r["ho_rmse_m"]) for r in rows], dtype=np.float64),
        "ho_p90_m": np.array([float(r["ho_p90_m"]) for r in rows], dtype=np.float64),
        "ho_in2_cnt": np.array([int(r["ho_in2_cnt"]) for r in rows], dtype=np.int64),
        "ho_in5_cnt": np.array([int(r["ho_in5_cnt"]) for r in rows], dtype=np.int64),
        "ho_in10_cnt": np.array([int(r["ho_in10_cnt"]) for r in rows], dtype=np.int64),
    }


def extract_planes_exp106(
    frame_ids: Sequence[int],
    poses_world_lidar: np.ndarray,
    lidar_dir: Path,
    *,
    voxel_size: float = 2.0,
    min_range_m: float = 0.5,
    max_range_m: float = 65.0,
    eigen_ratio: float = 1.0 / 16.0,
    min_ps: int = 15,
    heldout_mod: int = 5,
    heldout_rem: int = 2,
    eval_ho_fids: Sequence[int] | None = None,
    eval_ho_poses: np.ndarray | None = None,
    binary: Path = EXP106_PLANE_BIN,
) -> tuple[BALM2Planes, dict[str, np.ndarray], dict[str, Any]]:
    """Run EXP-106 streaming fixed-pose plane extractor with strict scan dedup & telemetry."""
    fids = [int(f) for f in frame_ids]
    if len(fids) != len(set(fids)):
        raise ValueError("Duplicate frame IDs passed to extract_planes_exp106!")
    if len(fids) != len(poses_world_lidar):
        raise ValueError(f"Mismatch frame_ids ({len(fids)}) vs poses ({len(poses_world_lidar)})")
    if not binary.is_file():
        raise FileNotFoundError(f"EXP-106 extractor binary not found: {binary}")

    with tempfile.TemporaryDirectory(prefix="exp106_pln_") as td:
        td_p = Path(td)
        mf = td_p / "manifest.txt"
        out_csv = td_p / "planes.csv"
        out_sup = td_p / "support.csv"
        out_meta = td_p / "meta.json"
        out_ho = td_p / "ho_stats.json"
        eh_mf = td_p / "eval_ho_manifest.txt"
        out_eh = td_p / "eval_ho_stats.json"

        def _write_mf(p: Path, fs: Sequence[int], ps: np.ndarray) -> None:
            lines = []
            for f, T in zip(fs, ps):
                bp = (lidar_dir / f"{int(f):06d}.bin").resolve()
                vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
                lines.append(f"{bp} {vals}")
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        _write_mf(mf, fids, poses_world_lidar)
        cmd = [
            str(binary),
            "--manifest", str(mf),
            "--out-planes", str(out_csv),
            "--out-support-csv", str(out_sup),
            "--out-meta", str(out_meta),
            "--voxel-size", str(voxel_size),
            "--min-range", str(min_range_m),
            "--max-range", str(max_range_m),
            "--eigen-ratio", str(eigen_ratio),
            "--min-ps", str(min_ps),
        ]
        if heldout_mod > 0:
            cmd.extend([
                "--heldout-mod", str(heldout_mod),
                "--heldout-rem", str(heldout_rem),
                "--out-heldout-stats", str(out_ho),
            ])
        if eval_ho_fids is not None and len(eval_ho_fids) > 0:
            assert eval_ho_poses is not None and len(eval_ho_poses) == len(eval_ho_fids)
            _write_mf(eh_mf, eval_ho_fids, eval_ho_poses)
            cmd.extend([
                "--eval-heldout-manifest", str(eh_mf),
                "--out-eval-heldout-stats", str(out_eh),
            ])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"exp106_plane_extract_cli failed ({proc.returncode}): {proc.stderr}")

        planes = _load_planes_csv(out_csv)
        support = _load_support_csv(out_sup)
        meta = json.loads(out_meta.read_text())
        meta["heldout"] = json.loads(out_ho.read_text()) if (heldout_mod > 0 and out_ho.is_file()) else None
        meta["eval_heldout_common"] = json.loads(out_eh.read_text()) if (out_eh.is_file()) else None
        return planes, support, meta


def classify_planes_in_frame(
    planes_world: BALM2Planes,
    T_world_ref: np.ndarray,
    *,
    max_dist_m: float | None = None,
    patch_radii_m: np.ndarray | None = None,
    support_dict: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Transform world planes into ref LiDAR frame with exact legacy filter & Ground/WX/WY classification.

    Note: Does NOT mutate T_world_ref or planes_world.
    If patch_radii_m is given with max_dist_m, selects planes with
      ||c_ref|| - patch_radius_m <= max_dist_m
    and reports `n_radius_rescued` (planes in (max_dist_m, max_dist_m + patch_radius_m]).
    """
    planes = transform_and_classify_planes(planes_world, T_world_ref)
    lbl_arr = np.array(planes.labels)
    good = (
        (planes.n_scans >= FROZEN_PARAMS["n_scans_min"])
        & (planes.n_points >= FROZEN_PARAMS["n_points_min"])
        & (planes.thickness_m <= FROZEN_PARAMS["thickness_max_m"])
        & (planes.eigenvalues[:, 1] >= FROZEN_PARAMS["l1_min"])
        & np.isin(lbl_arr, ["ground", "wall"])
    )
    n_radius_rescued = 0
    if max_dist_m is not None:
        dists = np.linalg.norm(planes.centroids, axis=1)
        if patch_radii_m is not None:
            in_strict = good & (dists <= max_dist_m)
            in_ext = good & ((dists - patch_radii_m) <= max_dist_m)
            n_radius_rescued = int(np.sum(in_ext & ~in_strict))
            good = in_ext
        else:
            good = good & (dists <= max_dist_m)

    idx_good = np.flatnonzero(good)
    c_p = planes.centroids[good]
    n_p = planes.normals[good].copy()
    th_p = planes.thickness_m[good]
    lbl_p = lbl_arr[good]
    vid_p = planes.voxel_id[good]
    eig_p = planes.eigenvalues[good]
    npts_p = planes.n_points[good]
    nsc_p = planes.n_scans[good]

    grp_p = np.zeros(len(c_p), dtype=np.int64)
    is_wall = lbl_p == "wall"
    is_wx = is_wall & (np.abs(n_p[:, 0]) >= np.abs(n_p[:, 1]))
    is_wy = is_wall & ~is_wx
    grp_p[is_wx] = 1
    grp_p[is_wy] = 2
    for i in range(len(c_p)):
        if grp_p[i] == 0:
            if n_p[i, 2] < 0:
                n_p[i] = -n_p[i]
        else:
            if np.dot(n_p[i], c_p[i]) > 0:
                n_p[i] = -n_p[i]

    out = {
        "plane_c": c_p,
        "plane_n": n_p,
        "plane_th": th_p,
        "plane_grp": grp_p,
        "plane_voxel_id": vid_p,
        "plane_eigvals": eig_p,
        "plane_n_points": npts_p,
        "plane_n_scans": nsc_p,
        "plane_area_m2": math.pi * np.sqrt(np.maximum(eig_p[:, 1], 0.0) * np.maximum(eig_p[:, 2], 0.0)),
    }
    meta = {
        "good_indices": idx_good,
        "n_radius_rescued": n_radius_rescued,
    }
    if support_dict is not None:
        out["plane_extent_m"] = support_dict["extent_m"][good]
        out["plane_patch_radius_m"] = support_dict["patch_radius_m"][good]
    return out, meta


def query_segment_planes_for_window(
    seg_planes: BALM2Planes,
    seg_support: dict[str, np.ndarray],
    T_world_anchor: np.ndarray,
    *,
    max_anchor_dist_m: float = 65.0,
    include_patch_radius: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Query a Segment-level plane map into an existing Window Anchor LiDAR frame (GT-free)."""
    radii = seg_support["patch_radius_m"] if include_patch_radius else None
    out, meta = classify_planes_in_frame(
        seg_planes, T_world_anchor,
        max_dist_m=max_anchor_dist_m,
        patch_radii_m=radii,
        support_dict=seg_support,
    )
    out["seg_plane_id"] = out["plane_voxel_id"].copy()
    return out, meta


def phase0_audit_all11() -> list[dict[str, Any]]:
    """Verify all 11 sequences: segment/window counts, PGO coverage, held-out overlap."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for seq in ALL_SEQS:
        z = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
        bounds = np.asarray(z["boundaries"], dtype=np.int64)
        T_glim = np.asarray(z["T_glim"], dtype=np.float64)
        specs, by_seg = get_seq_w2_specs(bounds)
        pgo_lookup, _ = load_or_build_seq_pgo(seq)

        n_uniq = 0
        n_slots = 0
        n_missing_pgo = 0
        n_ho_seg = 0
        n_ho_win_all = 0
        n_ho_common = 0
        bound_ok = True
        for sk in range(len(bounds) - 1):
            a, b = int(bounds[sk]), int(bounds[sk + 1])
            sw = by_seg[sk]
            for sp in sw:
                if not all(a <= f < b for f in sp.frame_ids):
                    bound_ok = False
                n_slots += len(sp.frame_ids)
            uf = sorted({int(f) for sp in sw for f in sp.frame_ids})
            n_uniq += len(uf)
            n_missing_pgo += sum(1 for f in uf if f not in pgo_lookup)
            ho_seg = {f for i, f in enumerate(uf) if i % 5 == 2}
            win_flags: dict[int, list[bool]] = {}
            for sp in sw:
                for i, f in enumerate(sp.frame_ids):
                    win_flags.setdefault(int(f), []).append(i % 5 == 2)
            ho_win_all = {f for f, fl in win_flags.items() if all(fl)}
            n_ho_seg += len(ho_seg)
            n_ho_win_all += len(ho_win_all)
            n_ho_common += len(ho_seg & ho_win_all)

        rows.append({
            "seq": seq,
            "n_glim": len(T_glim),
            "n_segs": len(bounds) - 1,
            "n_w2_windows": len(specs),
            "n_unique_scans": n_uniq,
            "n_window_slots": n_slots,
            "scan_dup_ratio": round(n_slots / max(n_uniq, 1), 4),
            "n_missing_pgo": n_missing_pgo,
            "all_bounds_ok": bound_ok,
            "n_ho_seg": n_ho_seg,
            "n_ho_win_all": n_ho_win_all,
            "n_ho_common": n_ho_common,
        })
    write_csv(OUT_DIR / "phase0_audit.csv", rows)
    return rows


if __name__ == "__main__":
    rs = phase0_audit_all11()
    tot_s = sum(r["n_segs"] for r in rs)
    tot_w = sum(r["n_w2_windows"] for r in rs)
    tot_u = sum(r["n_unique_scans"] for r in rs)
    tot_sl = sum(r["n_window_slots"] for r in rs)
    tot_mp = sum(r["n_missing_pgo"] for r in rs)
    print(f"[EXP-106 Phase 0] 11/11 audited: segs={tot_s}, wins={tot_w}, uniq={tot_u}, slots={tot_sl} ({tot_sl/tot_u:.3f}x), missing_pgo={tot_mp}")
    for r in rs:
        print(f"  Seq {r['seq']}: segs={r['n_segs']:2d} wins={r['n_w2_windows']:2d} uniq={r['n_unique_scans']:4d} slots={r['n_window_slots']:4d} ({r['scan_dup_ratio']:.3f}x) ho_common={r['n_ho_common']:3d} pgo_miss={r['n_missing_pgo']}")
