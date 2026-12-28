#!/usr/bin/env python3
"""SPADE-EXP-110 finite plane patch hull cache builder and window attacher.

Builds compact per-(seq, cond) patch hull & raw LiDAR sensor-side orientation
caches from cached EXP-106 PGO poses + KITTI .bin scans using exp110_patch_hull_cli.
Verifies strict plane geometry parity against EXP-106 planes_seq_{seq}.npz.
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

import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp105b_common import KITTI
from exp106_common import FROZEN_PARAMS, get_seq_w2_specs, load_or_build_seq_pgo
from exp110_common import (
    CACHE_DIR,
    CONDITIONS,
    EXP106_CACHE,
    ORIENT_RELIABLE_THRESH,
    PATCH_HULL_BIN,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE


def _write_manifest(path: Path, frame_ids: Sequence[int], poses: np.ndarray, lidar_dir: Path) -> None:
    lines = []
    for f, T in zip(frame_ids, poses):
        bp = (lidar_dir / f"{int(f):06d}.bin").resolve()
        vals = " ".join(f"{v:.12g}" for v in T[:3, :].ravel())
        lines.append(f"{bp} {vals}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_planes_hull(csv_path: Path, hulls_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    if n == 0:
        return {
            "vid": np.empty(0, dtype=np.int64),
            "c_w": np.empty((0, 3), dtype=np.float64),
            "n_w": np.empty((0, 3), dtype=np.float64),
            "U_w": np.empty((0, 3, 2), dtype=np.float64),
            "n_phys_w": np.empty((0, 3), dtype=np.float64),
            "sensor_side_frac": np.empty(0, dtype=np.float64),
            "hull_valid": np.empty(0, dtype=bool),
            "hull_area": np.empty(0, dtype=np.float64),
            "extent": np.empty((0, 2), dtype=np.float64),
            "hull_uv": np.empty((0, 0, 2), dtype=np.float64),
            "hull_nverts": np.empty(0, dtype=np.int32),
        }

    vid = np.empty(n, dtype=np.int64)
    c_w = np.empty((n, 3), dtype=np.float64)
    n_w = np.empty((n, 3), dtype=np.float64)
    U_w = np.empty((n, 3, 2), dtype=np.float64)
    n_phys_w = np.empty((n, 3), dtype=np.float64)
    ssf = np.empty(n, dtype=np.float64)
    hvalid = np.empty(n, dtype=bool)
    harea = np.empty(n, dtype=np.float64)
    extent = np.empty((n, 2), dtype=np.float64)
    nverts = np.empty(n, dtype=np.int32)

    for i, r in enumerate(rows):
        vid[i] = int(r["voxel_id"])
        c_w[i] = (float(r["cx"]), float(r["cy"]), float(r["cz"]))
        n_w[i] = (float(r["nx"]), float(r["ny"]), float(r["nz"]))
        U_w[i, :, 0] = (float(r["e1x"]), float(r["e1y"]), float(r["e1z"]))
        U_w[i, :, 1] = (float(r["e2x"]), float(r["e2y"]), float(r["e2z"]))
        n_phys_w[i] = (float(r["n_phys_x"]), float(r["n_phys_y"]), float(r["n_phys_z"]))
        ssf[i] = float(r["sensor_side_frac"])
        hvalid[i] = int(r["hull_valid"]) != 0
        harea[i] = float(r["hull_area"])
        extent[i] = (float(r["extent_u"]), float(r["extent_v"]))
        nverts[i] = int(r["n_verts"])

    v_max = int(nverts.max()) if n > 0 else 0
    hull_uv = np.zeros((n, v_max, 2), dtype=np.float64)
    with hulls_path.open("r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    if len(lines) != n:
        raise ValueError(f"hulls.txt line count ({len(lines)}) != CSV rows ({n})")
    for i, line in enumerate(lines):
        toks = line.split()
        lv = int(toks[0])
        nv = int(toks[1])
        if lv != int(vid[i]) or nv != int(nverts[i]):
            raise ValueError(f"Mismatch at row {i}: hulls vid={lv}/nv={nv} vs csv vid={vid[i]}/nv={nverts[i]}")
        if nv > 0:
            coords = np.fromiter((float(x) for x in toks[2:]), dtype=np.float64, count=2 * nv)
            hull_uv[i, :nv, :] = coords.reshape(nv, 2)

    return {
        "vid": vid,
        "c_w": c_w,
        "n_w": n_w,
        "U_w": U_w,
        "n_phys_w": n_phys_w,
        "sensor_side_frac": ssf,
        "hull_valid": hvalid,
        "hull_area": harea,
        "extent": extent,
        "hull_uv": hull_uv,
        "hull_nverts": nverts,
    }


def extract_patch_hulls(
    frame_ids: Sequence[int],
    poses_world_lidar: np.ndarray,
    lidar_dir: Path,
    *,
    voxel_size: float = FROZEN_PARAMS["voxel_size"],
    min_range_m: float = FROZEN_PARAMS["min_range_m"],
    max_range_m: float = FROZEN_PARAMS["max_range_m"],
    eigen_ratio: float = FROZEN_PARAMS["eigen_ratio"],
    min_ps: int = FROZEN_PARAMS["min_ps"],
    heldout_mod: int = FROZEN_PARAMS["heldout_mod"],
    heldout_rem: int = FROZEN_PARAMS["heldout_rem"],
    binary: Path = PATCH_HULL_BIN,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fids = [int(f) for f in frame_ids]
    if len(fids) != len(set(fids)):
        raise ValueError("Duplicate frame IDs passed to extract_patch_hulls!")
    if len(fids) != len(poses_world_lidar):
        raise ValueError(f"Mismatch frame_ids ({len(fids)}) vs poses ({len(poses_world_lidar)})")
    if not binary.is_file():
        raise FileNotFoundError(f"Patch hull binary not found: {binary}")

    with tempfile.TemporaryDirectory(prefix="exp110_hull_") as td:
        td_p = Path(td)
        mf = td_p / "manifest.txt"
        out_csv = td_p / "planes_hull.csv"
        out_hulls = td_p / "hulls.txt"
        out_meta = td_p / "meta.json"
        _write_manifest(mf, fids, poses_world_lidar, lidar_dir)
        cmd = [
            str(binary),
            "--manifest", str(mf),
            "--out-planes-hull", str(out_csv),
            "--out-hulls", str(out_hulls),
            "--out-meta", str(out_meta),
            "--voxel-size", str(voxel_size),
            "--min-range", str(min_range_m),
            "--max-range", str(max_range_m),
            "--eigen-ratio", str(eigen_ratio),
            "--min-ps", str(min_ps),
            "--heldout-mod", str(heldout_mod),
            "--heldout-rem", str(heldout_rem),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"exp110_patch_hull_cli failed ({proc.returncode}): {proc.stderr}")
        data = _load_planes_hull(out_csv, out_hulls)
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        return data, meta


def verify_parity_vs_exp106(
    data: dict[str, np.ndarray],
    z_106: np.lib.npyio.NpzFile,
    prefix: str,
) -> dict[str, Any]:
    vid_106 = np.asarray(z_106[f"{prefix}_vid"], dtype=np.int64)
    c_106 = np.asarray(z_106[f"{prefix}_c"], dtype=np.float64)
    n_106 = np.asarray(z_106[f"{prefix}_n"], dtype=np.float64)

    vid_new = data["vid"]
    if len(vid_new) != len(vid_106):
        raise AssertionError(f"{prefix}: plane count mismatch new={len(vid_new)} vs exp106={len(vid_106)}")
    if len(vid_new) == 0:
        return {"n_planes": 0, "max_dc_m": 0.0, "min_abs_ndot": 1.0, "exact_vid_order": True}

    exact_vid_order = bool(np.array_equal(vid_new, vid_106))
    o_new = np.argsort(vid_new)
    o_106 = np.argsort(vid_106)
    if not np.array_equal(vid_new[o_new], vid_106[o_106]):
        raise AssertionError(f"{prefix}: voxel_id set mismatch vs exp106")

    c_new_s = data["c_w"][o_new]
    c_106_s = c_106[o_106]
    n_new_s = data["n_w"][o_new]
    n_106_s = n_106[o_106]

    max_dc = float(np.max(np.abs(c_new_s - c_106_s)))
    max_dc_l2 = float(np.max(np.linalg.norm(c_new_s - c_106_s, axis=1)))
    min_abs_ndot = float(np.min(np.abs(np.einsum("ij,ij->i", n_new_s, n_106_s))))

    # Note: exp106_plane_extract_cli.cpp formats CSV with setprecision(10), so coordinates
    # around ~100-500m round at ~1e-8..1e-7m. Enforce strict bound <= 1e-6m and dot >= 1-1e-9.
    if max_dc > 1e-6:
        raise AssertionError(f"{prefix}: centroid parity failure max|dc|={max_dc:.3e}m")
    if min_abs_ndot < 1.0 - 1e-9:
        raise AssertionError(f"{prefix}: normal parity failure min|n.n|={min_abs_ndot:.15f}")

    return {
        "n_planes": int(len(vid_new)),
        "max_dc_m": max_dc,
        "max_dc_l2_m": max_dc_l2,
        "min_abs_ndot": min_abs_ndot,
        "exact_vid_order": exact_vid_order,
    }


def build_seq_cond_patch_cache(
    seq: str,
    cond: str,
    *,
    resume: bool = False,
    binary: Path = PATCH_HULL_BIN,
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"patch_hull_seq_{seq}_{cond}.npz"
    out_json = CACHE_DIR / f"patch_hull_seq_{seq}_{cond}.json"
    if resume and out_npz.is_file() and out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    bounds = np.asarray(z_base["boundaries"], dtype=np.int64)
    _, by_seg = get_seq_w2_specs(bounds)
    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    z_106 = np.load(EXP106_CACHE / f"planes_seq_{seq}.npz")

    store: dict[str, np.ndarray] = {}
    is_seg = cond == "E3_PGO_SEG"

    n_units = 0
    n_planes_total = 0
    n_passing_total = 0
    n_hull_valid = 0
    n_hull_invalid = 0
    n_orient_reliable = 0
    max_dc = 0.0
    max_dc_l2 = 0.0
    min_abs_ndot = 1.0
    all_exact_order = True
    cli_elapsed_s = 0.0
    ssf_vals: list[np.ndarray] = []

    for sk in range(len(bounds) - 1):
        sw = by_seg[sk]
        if is_seg:
            uf = sorted({int(f) for sp in sw for f in sp.frame_ids})
            poses_s = np.array([pgo_lookup[f] for f in uf], dtype=np.float64)
            key = f"{cond}_s{sk:02d}"
            tasks = [(key, uf, poses_s)]
        else:
            tasks = [
                (
                    f"{cond}_s{sk:02d}_w{sp.win_id:02d}",
                    list(sp.frame_ids),
                    np.array([pgo_lookup[f] for f in sp.frame_ids], dtype=np.float64),
                )
                for sp in sw
            ]

        for key, fids, poses in tasks:
            data, meta = extract_patch_hulls(fids, poses, lidar_dir, binary=binary)
            par = verify_parity_vs_exp106(data, z_106, key)
            n_units += 1
            cli_elapsed_s += float(meta.get("elapsed_s", 0.0))
            n_planes_total += int(meta["n_planes"])
            n_passing_total += int(meta["n_passing_planes"])
            n_hull_valid += int(meta["n_hull_valid"])
            n_hull_invalid += int(meta["n_passing_planes"]) - int(meta["n_hull_valid"])
            max_dc = max(max_dc, float(par["max_dc_m"]))
            max_dc_l2 = max(max_dc_l2, float(par.get("max_dc_l2_m", 0.0)))
            min_abs_ndot = min(min_abs_ndot, float(par["min_abs_ndot"]))
            all_exact_order = all_exact_order and bool(par["exact_vid_order"])

            # Track orientation stats on passing planes (n_verts > 0 or hull_valid checked)
            n_p = int(meta["n_passing_planes"])
            if n_p > 0:
                th = np.asarray(z_106[f"{key}_th"], dtype=np.float64)
                eig = np.asarray(z_106[f"{key}_eig"], dtype=np.float64)
                npts = np.asarray(z_106[f"{key}_npts"], dtype=np.int64)
                nsc = np.asarray(z_106[f"{key}_nsc"], dtype=np.int64)
                pass_mask = (nsc >= 4) & (npts >= 60) & (th <= 0.08) & (eig[:, 1] >= 0.04)
                if np.any(pass_mask):
                    s = data["sensor_side_frac"][pass_mask]
                    ssf_vals.append(s)
                    n_orient_reliable += int(np.sum(s >= ORIENT_RELIABLE_THRESH))

            store[f"{key}_vid"] = data["vid"]
            store[f"{key}_U_w"] = data["U_w"]
            store[f"{key}_n_phys_w"] = data["n_phys_w"]
            store[f"{key}_sensor_side_frac"] = data["sensor_side_frac"]
            store[f"{key}_hull_valid"] = data["hull_valid"]
            store[f"{key}_hull_area"] = data["hull_area"]
            store[f"{key}_extent"] = data["extent"]
            store[f"{key}_hull_uv"] = data["hull_uv"]
            store[f"{key}_hull_nverts"] = data["hull_nverts"]

    np.savez_compressed(out_npz, **store)
    elapsed_s = time.perf_counter() - t0

    if ssf_vals:
        ssf_all = np.concatenate(ssf_vals)
        ssf_med = float(np.median(ssf_all))
        ssf_p10 = float(np.percentile(ssf_all, 10))
        ssf_min = float(np.min(ssf_all))
        ssf_rel_frac = float(np.mean(ssf_all >= ORIENT_RELIABLE_THRESH))
    else:
        ssf_med = ssf_p10 = ssf_min = ssf_rel_frac = float("nan")

    summary = {
        "seq": seq,
        "cond": cond,
        "n_units": n_units,
        "n_planes_total": n_planes_total,
        "n_passing_planes": n_passing_total,
        "n_hull_valid": n_hull_valid,
        "n_hull_invalid": n_hull_invalid,
        "n_orient_reliable": n_orient_reliable,
        "orient_reliable_frac": ssf_rel_frac,
        "sensor_side_frac_median": ssf_med,
        "sensor_side_frac_p10": ssf_p10,
        "sensor_side_frac_min": ssf_min,
        "max_parity_dc_m": max_dc,
        "max_parity_dc_l2_m": max_dc_l2,
        "min_parity_ndot": min_abs_ndot,
        "exact_vid_order": all_exact_order,
        "cli_elapsed_s": cli_elapsed_s,
        "wall_elapsed_s": elapsed_s,
        "npz_bytes": int(out_npz.stat().st_size),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def attach_patch_geometry(
    seq: str,
    cond: str,
    items: list[dict[str, Any]],
    pgo_lookup: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Attach anchor-frame patch hull and physical normal fields to window items."""
    npz_path = CACHE_DIR / f"patch_hull_seq_{seq}_{cond}.npz"
    json_path = CACHE_DIR / f"patch_hull_seq_{seq}_{cond}.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Patch hull cache not found: {npz_path}")

    z = np.load(npz_path)
    meta_json = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
    is_seg = cond == "E3_PGO_SEG"

    n_planes = 0
    n_hull_valid = 0
    n_hull_invalid = 0
    n_orient_reliable = 0
    n_orient_disagrees_anchor = 0

    for item in items:
        key = f"{cond}_s{int(item['seg']):02d}" if is_seg else f"{cond}_s{int(item['seg']):02d}_w{int(item['win_idx']):02d}"
        pids_key = "seg_plane_id" if (is_seg and "seg_plane_id" in item) else "plane_voxel_id"
        pids = np.asarray(item[pids_key], dtype=np.int64)
        m = len(pids)
        if m == 0:
            item["plane_U"] = np.empty((0, 3, 2), dtype=np.float64)
            item["plane_hull_uv"] = np.empty((0, 0, 2), dtype=np.float64)
            item["plane_hull_nverts"] = np.empty(0, dtype=np.int32)
            item["plane_hull_valid"] = np.empty(0, dtype=bool)
            item["plane_hull_area"] = np.empty(0, dtype=np.float64)
            item["plane_hull_extent"] = np.empty((0, 2), dtype=np.float64)
            item["plane_n_phys"] = np.empty((0, 3), dtype=np.float64)
            item["plane_orient_reliable"] = np.empty(0, dtype=bool)
            item["plane_orient_frac"] = np.empty(0, dtype=np.float64)
            item["plane_orient_disagrees_anchor"] = np.empty(0, dtype=bool)
            continue

        c_vid = np.asarray(z[f"{key}_vid"], dtype=np.int64)
        vid_map = {int(v): idx for idx, v in enumerate(c_vid)}
        try:
            sel = np.array([vid_map[int(p)] for p in pids], dtype=np.int64)
        except KeyError as e:
            raise KeyError(f"{seq} {cond} {key}: missing voxel_id {e} in patch hull cache") from e

        R_wa = np.asarray(pgo_lookup[int(item["anchor_frame"])][:3, :3], dtype=np.float64)
        U_w = np.asarray(z[f"{key}_U_w"], dtype=np.float64)[sel]
        n_phys_w = np.asarray(z[f"{key}_n_phys_w"], dtype=np.float64)[sel]
        ssf = np.asarray(z[f"{key}_sensor_side_frac"], dtype=np.float64)[sel]
        hvalid = np.asarray(z[f"{key}_hull_valid"], dtype=bool)[sel]
        harea = np.asarray(z[f"{key}_hull_area"], dtype=np.float64)[sel]
        extent = np.asarray(z[f"{key}_extent"], dtype=np.float64)[sel]
        huv = np.asarray(z[f"{key}_hull_uv"], dtype=np.float64)[sel]
        hnv = np.asarray(z[f"{key}_hull_nverts"], dtype=np.int32)[sel]

        # Rotate tangent basis and physical normal from world frame to anchor LiDAR frame.
        # 2D hull vertices hull_uv are strictly rigid-transform invariant.
        U_anc = np.einsum("ij,mjk->mik", R_wa.T, U_w)
        n_phys_anc = n_phys_w @ R_wa
        orient_rel = ssf >= ORIENT_RELIABLE_THRESH
        disagree = np.einsum("ij,ij->i", n_phys_anc, np.asarray(item["plane_n"], dtype=np.float64)) < 0.0

        item["plane_U"] = U_anc
        item["plane_hull_uv"] = huv
        item["plane_hull_nverts"] = hnv
        item["plane_hull_valid"] = hvalid
        item["plane_hull_area"] = harea
        item["plane_hull_extent"] = extent
        item["plane_n_phys"] = n_phys_anc
        item["plane_orient_reliable"] = orient_rel
        item["plane_orient_frac"] = ssf
        item["plane_orient_disagrees_anchor"] = disagree

        n_planes += m
        n_hv = int(np.sum(hvalid))
        n_hull_valid += n_hv
        n_hull_invalid += m - n_hv
        n_orient_reliable += int(np.sum(orient_rel))
        n_orient_disagrees_anchor += int(np.sum(disagree))

    return {
        "n_planes": n_planes,
        "n_hull_valid": n_hull_valid,
        "n_hull_invalid": n_hull_invalid,
        "n_orient_reliable": n_orient_reliable,
        "n_orient_disagrees_anchor": n_orient_disagrees_anchor,
        "orient_disagree_frac": float(n_orient_disagrees_anchor / n_planes) if n_planes > 0 else float("nan"),
        "max_parity_dc_m": float(meta_json.get("max_parity_dc_m", float("nan"))),
        "min_parity_ndot": float(meta_json.get("min_parity_ndot", float("nan"))),
    }


def _worker(args: tuple[str, str, bool]) -> dict[str, Any]:
    seq, cond, resume = args
    return build_seq_cond_patch_cache(seq, cond, resume=resume)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build EXP-110 finite plane patch hull caches.")
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS), help="Sequences to process (e.g. 04 06)")
    parser.add_argument("--conds", nargs="+", default=list(CONDITIONS), help="Conditions to process (E2_PGO_WIN E3_PGO_SEG)")
    parser.add_argument("--include-04-e3", action="store_true", help="Always include (04, E3_PGO_SEG)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker count")
    parser.add_argument("--resume", action="store_true", help="Skip already-built caches")
    args = parser.parse_args()

    jobs: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str]] = set()
    for seq in args.seqs:
        for cond in args.conds:
            pair = (seq, cond)
            if pair not in seen:
                seen.add(pair)
                jobs.append((seq, cond, args.resume))
    if args.include_04_e3 and ("04", "E3_PGO_SEG") not in seen:
        jobs.append(("04", "E3_PGO_SEG", args.resume))

    t0 = time.perf_counter()
    if args.workers > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_worker, jobs))
    else:
        results = [_worker(j) for j in jobs]

    for r in results:
        print(
            f"[patch_cache] seq={r['seq']} cond={r['cond']} units={r['n_units']} "
            f"planes={r['n_planes_total']} pass={r['n_passing_planes']} "
            f"hull_ok={r['n_hull_valid']} hull_bad={r['n_hull_invalid']} "
            f"orient_rel={r['orient_reliable_frac']:.4f} ssf_med={r['sensor_side_frac_median']:.4f} "
            f"ssf_p10={r['sensor_side_frac_p10']:.4f} "
            f"max_dc={r['max_parity_dc_m']:.2e}m min_ndot={r['min_parity_ndot']:.12f} "
            f"exact_order={r['exact_vid_order']} size={r['npz_bytes']/1024:.1f}KB "
            f"wall={r['wall_elapsed_s']:.2f}s"
        )
    print(f"[patch_cache] done {len(results)} jobs in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
