#!/usr/bin/env python3
"""SPADE-EXP-110 observation ray cache builder and loader.

Builds per-landmark unit observation rays in each window's anchor camera frame
directly from `SCRATCH/exp108_cache/sfm_cache_seq_{seq}.npz` (bit-exact vs EXP-107).

Camera convention in exp108_cache:
    X_c = R_cw @ X_w + t_cw_raw
    C_w_raw = -R_cw.T @ t_cw_raw

Strictly read-only on src/, exp108_cache/, exp110_common.py, and prior results/*.
Sets single-thread BLAS/OMP env vars prior to importing NumPy/SciPy.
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
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from exp110_common import ALL_SEQS, CACHE_DIR, EXP108_CACHE

CHUNK_SIZE: int = 25_000


def compute_camera_centers_world(
    cam_R_cw: np.ndarray,
    cam_t_cw_raw: np.ndarray,
) -> np.ndarray:
    """Recover camera centers in raw world frame: C_w = -R_cw.T @ t_cw."""
    R = np.asarray(cam_R_cw, dtype=np.float64)
    t = np.asarray(cam_t_cw_raw, dtype=np.float64)
    return -np.einsum("mji,mj->mi", R, t)


def build_observation_rays_from_arrays(
    *,
    boundaries: np.ndarray,
    cam_fids: np.ndarray,
    cam_R_cw: np.ndarray,
    cam_t_cw_raw: np.ndarray,
    lm_seg_id: np.ndarray,
    lm_anc_fid: np.ndarray,
    lm_pid: np.ndarray,
    lm_up_idx: np.ndarray,
    lm_scale_eff: np.ndarray,
    lm_xyz_raw: np.ndarray,
    lm_xyz_anchor: np.ndarray,
    obs_ptr: np.ndarray,
    obs_fid: np.ndarray,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build CSR observation rays in anchor camera frame for every landmark.

    Filtering rules:
      1. Deduplicate same-frame observations per landmark (dual-orientation SIFT).
      2. Keep strictly same scale segment: boundaries[seg_id] <= fid < boundaries[seg_id + 1].
      3. Keep strictly positive depth in the actual observing camera:
             z_obs = (R_cw_k @ xyz_raw + t_cw_raw_k)[2] > 0.0
      4. Do NOT drop behind-anchor landmarks (xyz_anchor[2] <= 0.0).
      5. Unit observation ray in anchor camera frame:
             v_w = xyz_raw - C_w_raw_k
             v_anc = R_anc @ v_w
             r_c_ik = v_anc / ||v_anc||
    """
    bounds = np.asarray(boundaries, dtype=np.int64)
    fids_cam = np.asarray(cam_fids, dtype=np.int64)
    R_cw = np.asarray(cam_R_cw, dtype=np.float64)
    t_cw = np.asarray(cam_t_cw_raw, dtype=np.float64)

    seg_id = np.asarray(lm_seg_id, dtype=np.int32)
    anc_fid = np.asarray(lm_anc_fid, dtype=np.int32)
    pid = np.asarray(lm_pid, dtype=np.int64)
    up_idx = np.asarray(lm_up_idx, dtype=np.int64)
    scale_eff = np.asarray(lm_scale_eff, dtype=np.float64)
    xyz_raw = np.asarray(lm_xyz_raw, dtype=np.float64)
    xyz_anc = np.asarray(lm_xyz_anchor, dtype=np.float64)
    ptr_obs = np.asarray(obs_ptr, dtype=np.int64)
    fid_obs = np.asarray(obs_fid, dtype=np.int64)

    n_lm = len(pid)
    n_cams = len(fids_cam)
    if n_cams > 1 and not np.all(fids_cam[:-1] < fids_cam[1:]):
        order_c = np.argsort(fids_cam, kind="mergesort")
        fids_cam = fids_cam[order_c]
        R_cw = R_cw[order_c]
        t_cw = t_cw[order_c]

    C_w_raw = compute_camera_centers_world(R_cw, t_cw)

    # Map anchor frame IDs -> camera index
    anc_cidx = np.searchsorted(fids_cam, anc_fid.astype(np.int64))
    valid_anc = (anc_cidx < n_cams) & (fids_cam[np.minimum(anc_cidx, max(n_cams - 1, 0))] == anc_fid)
    if n_lm > 0 and not np.all(valid_anc):
        n_bad_anc = int(np.sum(~valid_anc))
        raise ValueError(f"{n_bad_anc} landmarks have unregistered anchor frames")

    ray_n = np.zeros(n_lm, dtype=np.int32)
    ray_c_chunks: list[np.ndarray] = []
    ray_fid_chunks: list[np.ndarray] = []

    n_obs_raw_total = 0
    n_obs_total = 0
    n_dup_dropped = 0
    n_obs_same_seg = 0
    n_obs_unregistered = 0
    n_obs_pos_depth = 0
    n_obs_degen_norm = 0
    max_anchor_equiv_err = 0.0
    max_anchor_equiv_err_cached = 0.0
    max_unit_norm_err = 0.0

    for start in range(0, n_lm, max(int(chunk_size), 1)):
        end = min(start + max(int(chunk_size), 1), n_lm)
        ui = up_idx[start:end]
        starts = ptr_obs[ui]
        cnt = ptr_obs[ui + 1] - starts
        tot = int(np.sum(cnt))
        n_obs_raw_total += tot
        if tot == 0:
            continue

        lm_local = np.arange(start, end, dtype=np.int64)
        pair_lm = np.repeat(lm_local, cnt)
        grp_starts = np.repeat(starts, cnt)
        cum = np.cumsum(cnt)
        prev_cum = np.repeat(cum - cnt, cnt)
        obs_indices = grp_starts + (np.arange(tot, dtype=np.int64) - prev_cum)
        pair_fid = fid_obs[obs_indices]

        # Deduplicate same-frame observations per landmark (handles sorted & unsorted input)
        if tot > 1:
            unsorted = np.any((pair_lm[1:] == pair_lm[:-1]) & (pair_fid[1:] < pair_fid[:-1]))
            if unsorted:
                ord_p = np.lexsort((pair_fid, pair_lm))
                pair_lm = pair_lm[ord_p]
                pair_fid = pair_fid[ord_p]
            keep_uniq = np.empty(tot, dtype=bool)
            keep_uniq[0] = True
            keep_uniq[1:] = (pair_lm[1:] != pair_lm[:-1]) | (pair_fid[1:] != pair_fid[:-1])
            n_dup_dropped += int(tot - np.sum(keep_uniq))
            pair_lm = pair_lm[keep_uniq]
            pair_fid = pair_fid[keep_uniq]

        n_obs_total += len(pair_lm)

        # Strictly same scale segment: boundaries[seg_id] <= fid < boundaries[seg_id + 1]
        s_ids = seg_id[pair_lm]
        seg_a = bounds[s_ids]
        seg_b = bounds[s_ids + 1]
        in_seg = (pair_fid >= seg_a) & (pair_fid < seg_b)
        pair_lm = pair_lm[in_seg]
        pair_fid = pair_fid[in_seg]
        n_obs_same_seg += len(pair_lm)
        if len(pair_lm) == 0:
            continue

        # Look up actual observing camera index
        cidx = np.searchsorted(fids_cam, pair_fid)
        reg_ok = cidx < n_cams
        if np.any(reg_ok):
            cidx_clip = np.where(reg_ok, cidx, 0)
            reg_ok = reg_ok & (fids_cam[cidx_clip] == pair_fid)
        n_unreg = int(np.sum(~reg_ok))
        if n_unreg:
            n_obs_unregistered += n_unreg
            pair_lm = pair_lm[reg_ok]
            pair_fid = pair_fid[reg_ok]
            cidx = cidx[reg_ok]
        if len(pair_lm) == 0:
            continue

        # Positive depth check strictly in actual observing camera frame
        X_w = xyz_raw[pair_lm]
        z_obs = np.einsum("ij,ij->i", R_cw[cidx, 2, :], X_w) + t_cw[cidx, 2]
        pos_ok = z_obs > 0.0
        pair_lm = pair_lm[pos_ok]
        pair_fid = pair_fid[pos_ok]
        cidx = cidx[pos_ok]
        X_w = X_w[pos_ok]
        n_obs_pos_depth += len(pair_lm)
        if len(pair_lm) == 0:
            continue

        # Unit observation ray in anchor camera frame (scale-invariant)
        v_w = X_w - C_w_raw[cidx]
        aidx = anc_cidx[pair_lm]
        R_anc = R_cw[aidx]
        v_anc = np.einsum("nij,nj->ni", R_anc, v_w)
        norms = np.linalg.norm(v_anc, axis=1)
        valid_norm = norms > 1e-12
        n_degen = int(np.sum(~valid_norm))
        if n_degen:
            n_obs_degen_norm += n_degen
            pair_lm = pair_lm[valid_norm]
            pair_fid = pair_fid[valid_norm]
            cidx = cidx[valid_norm]
            aidx = aidx[valid_norm]
            R_anc = R_anc[valid_norm]
            X_w = X_w[valid_norm]
            v_anc = v_anc[valid_norm]
            norms = norms[valid_norm]
        if len(pair_lm) == 0:
            continue

        r_c = v_anc / norms[:, None]

        # Audit unit norm
        unit_err = float(np.max(np.abs(np.linalg.norm(r_c, axis=1) - 1.0)))
        if unit_err > max_unit_norm_err:
            max_unit_norm_err = unit_err

        # Audit equivalence against scaled anchor-frame difference:
        #   (P_anc - C_anc_k) / ||P_anc - C_anc_k||
        s_eff = scale_eff[pair_lm, None]
        t_anc = t_cw[aidx]
        P_anc_re = s_eff * (np.einsum("nij,nj->ni", R_anc, X_w) + t_anc)
        C_anc_k = s_eff * (np.einsum("nij,nj->ni", R_anc, C_w_raw[cidx]) + t_anc)
        diff_re = P_anc_re - C_anc_k
        norm_re = np.linalg.norm(diff_re, axis=1)
        good_re = norm_re > 1e-12
        if np.any(good_re):
            r_re = diff_re[good_re] / norm_re[good_re, None]
            err_re = float(np.max(np.abs(r_c[good_re] - r_re)))
            if err_re > max_anchor_equiv_err:
                max_anchor_equiv_err = err_re

        diff_cached = xyz_anc[pair_lm] - C_anc_k
        norm_cached = np.linalg.norm(diff_cached, axis=1)
        good_cached = norm_cached > 1e-12
        if np.any(good_cached):
            r_cached = diff_cached[good_cached] / norm_cached[good_cached, None]
            err_cached = float(np.max(np.abs(r_c[good_cached] - r_cached)))
            if err_cached > max_anchor_equiv_err_cached:
                max_anchor_equiv_err_cached = err_cached

        # Count kept rays per landmark (pair_lm is sorted ascending within [start, end))
        counts_chunk = np.bincount(pair_lm - start, minlength=end - start)
        ray_n[start:end] = counts_chunk.astype(np.int32)
        ray_c_chunks.append(r_c.astype(np.float64, copy=False))
        ray_fid_chunks.append(pair_fid.astype(np.int32, copy=False))

    ray_ptr = np.zeros(n_lm + 1, dtype=np.int64)
    if n_lm > 0:
        ray_ptr[1:] = np.cumsum(ray_n, dtype=np.int64)

    if ray_c_chunks:
        ray_c = np.vstack(ray_c_chunks)
        ray_fid = np.concatenate(ray_fid_chunks)
    else:
        ray_c = np.empty((0, 3), dtype=np.float64)
        ray_fid = np.empty(0, dtype=np.int32)

    assert len(ray_fid) == int(ray_ptr[-1]) == len(ray_c)

    arrays = {
        "lm_seg_id": seg_id.astype(np.int32, copy=False),
        "lm_anc_fid": anc_fid.astype(np.int32, copy=False),
        "lm_pid": pid.astype(np.int64, copy=False),
        "lm_ray_ptr": ray_ptr,
        "lm_ray_n": ray_n,
        "ray_c": ray_c,
        "ray_fid": ray_fid,
    }
    n_behind_anchor = int(np.sum(xyz_anc[:, 2] <= 0.0)) if n_lm > 0 else 0
    n_lm_0 = int(np.sum(ray_n == 0))
    n_lm_1 = int(np.sum(ray_n == 1))
    n_lm_lt2 = int(np.sum(ray_n < 2))
    n_lm_ge2 = int(np.sum(ray_n >= 2))

    summary = {
        "n_lm": int(n_lm),
        "n_behind_anchor": n_behind_anchor,
        "n_obs_raw_total": int(n_obs_raw_total),
        "n_obs_total": int(n_obs_total),
        "n_dup_same_frame_dropped": int(n_dup_dropped),
        "n_obs_same_seg": int(n_obs_same_seg),
        "n_obs_unregistered": int(n_obs_unregistered),
        "n_obs_pos_depth": int(n_obs_pos_depth),
        "n_obs_degen_norm": int(n_obs_degen_norm),
        "n_rays_stored": int(len(ray_fid)),
        "n_lm_0_obs": n_lm_0,
        "n_lm_1_obs": n_lm_1,
        "n_lm_lt2_obs": n_lm_lt2,
        "n_lm_ge2_obs": n_lm_ge2,
        "max_anchor_equiv_err": max_anchor_equiv_err,
        "max_anchor_equiv_err_from_cached_xyz": max_anchor_equiv_err_cached,
        "max_unit_norm_err": max_unit_norm_err,
    }
    return arrays, summary


def build_seq_obs_ray_cache(seq: str, *, skip_existing: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"obs_rays_seq_{seq}.npz"
    out_json = CACHE_DIR / f"obs_rays_seq_{seq}.json"
    if skip_existing and out_npz.is_file() and out_json.is_file():
        print(f"[skip] Seq {seq} obs ray cache exists", flush=True)
        return json.loads(out_json.read_text())

    in_npz = EXP108_CACHE / f"sfm_cache_seq_{seq}.npz"
    if not in_npz.is_file():
        raise FileNotFoundError(f"Missing EXP-108 SfM cache: {in_npz}")

    t_start = time.perf_counter()
    with np.load(in_npz) as z:
        arrays, summary = build_observation_rays_from_arrays(
            boundaries=z["boundaries"],
            cam_fids=z["cam_fids"],
            cam_R_cw=z["cam_R_cw"],
            cam_t_cw_raw=z["cam_t_cw_raw"],
            lm_seg_id=z["lm_seg_id"],
            lm_anc_fid=z["lm_anc_fid"],
            lm_pid=z["lm_pid"],
            lm_up_idx=z["lm_up_idx"],
            lm_scale_eff=z["lm_scale_eff"],
            lm_xyz_raw=z["lm_xyz_raw"],
            lm_xyz_anchor=z["lm_xyz_anchor"],
            obs_ptr=z["obs_ptr"],
            obs_fid=z["obs_fid"],
        )

    assert summary["max_anchor_equiv_err"] < 1e-10, (
        f"Seq {seq}: max_anchor_equiv_err={summary['max_anchor_equiv_err']}"
    )
    assert summary["max_unit_norm_err"] < 1e-12, (
        f"Seq {seq}: max_unit_norm_err={summary['max_unit_norm_err']}"
    )

    np.savez_compressed(out_npz, **arrays)
    meta = {
        "seq": seq,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        **summary,
        "pass": True,
    }
    out_json.write_text(json.dumps(meta, indent=2))
    print(
        f"[Seq {seq}] n_lm={meta['n_lm']:,} behind_anc={meta['n_behind_anchor']:,} "
        f"obs={meta['n_obs_total']:,} same_seg={meta['n_obs_same_seg']:,} "
        f"pos_z={meta['n_obs_pos_depth']:,} lt2={meta['n_lm_lt2_obs']:,} ge2={meta['n_lm_ge2_obs']:,} "
        f"dup_drop={meta['n_dup_same_frame_dropped']:,} "
        f"anc_err={meta['max_anchor_equiv_err']:.2e} "
        f"({meta['elapsed_s']}s)",
        flush=True,
    )
    return meta


def attach_observation_rays(
    seq: str,
    items: list[dict[str, Any]],
    *,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Attach per-window CSR observation rays onto `items` in-place.

    Contract keys attached to each item dict:
        sfm_obs_ray_ptr: (N+1,) int64
        sfm_obs_ray_c:   (R_w, 3) float64
        sfm_obs_ray_n:   (N,) int32
        sfm_obs_ray_fid: (R_w,) int32

    Matches landmarks strictly by (seg, anchor_frame, sfm_pid) and asserts zero missing.
    """
    npz_path = CACHE_DIR / f"obs_rays_seq_{seq}.npz" if cache_path is None else Path(cache_path)
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Observation ray cache missing for Seq {seq}: {npz_path}. "
            f"Run exp110_observation_cache.py --seqs {seq} first."
        )

    with np.load(npz_path) as z:
        lm_seg_id = np.asarray(z["lm_seg_id"], dtype=np.int32)
        lm_anc_fid = np.asarray(z["lm_anc_fid"], dtype=np.int32)
        lm_pid = np.asarray(z["lm_pid"], dtype=np.int64)
        lm_ray_ptr = np.asarray(z["lm_ray_ptr"], dtype=np.int64)
        lm_ray_n = np.asarray(z["lm_ray_n"], dtype=np.int32)
        ray_c_all = np.asarray(z["ray_c"], dtype=np.float64)
        ray_fid_all = np.asarray(z["ray_fid"], dtype=np.int32)

    lookup: dict[tuple[int, int, int], int] = {
        (int(lm_seg_id[i]), int(lm_anc_fid[i]), int(lm_pid[i])): i
        for i in range(len(lm_pid))
    }

    n_lm_total = 0
    n_lt2_total = 0
    n_ge2_total = 0
    n_behind_anchor = 0
    n_rays_total = 0
    n_missing_total = 0

    for item in items:
        pids = np.asarray(item["sfm_pid"], dtype=np.int64)
        n_w = len(pids)
        if n_w == 0:
            item["sfm_obs_ray_ptr"] = np.zeros(1, dtype=np.int64)
            item["sfm_obs_ray_c"] = np.empty((0, 3), dtype=np.float64)
            item["sfm_obs_ray_n"] = np.empty(0, dtype=np.int32)
            item["sfm_obs_ray_fid"] = np.empty(0, dtype=np.int32)
            continue

        seg = int(item["seg"] if "seg" in item else item["seg_id"])
        anc = int(item["anchor_frame"])
        gidxs = np.empty(n_w, dtype=np.int64)
        miss = 0
        for i in range(n_w):
            gi = lookup.get((seg, anc, int(pids[i])), -1)
            if gi < 0:
                miss += 1
            gidxs[i] = gi
        n_missing_total += miss
        assert miss == 0, (
            f"Seq {seq} seg={seg} anc={anc}: {miss}/{n_w} landmarks missing from obs ray cache!"
        )

        w_n = lm_ray_n[gidxs].astype(np.int32, copy=True)
        w_ptr = np.zeros(n_w + 1, dtype=np.int64)
        w_ptr[1:] = np.cumsum(w_n, dtype=np.int64)
        r_w = int(w_ptr[-1])
        if r_w > 0:
            g_starts = lm_ray_ptr[gidxs]
            grp_starts = np.repeat(g_starts, w_n)
            prev_cum = np.repeat(w_ptr[:-1], w_n)
            flat_idx = grp_starts + (np.arange(r_w, dtype=np.int64) - prev_cum)
            w_ray_c = ray_c_all[flat_idx].astype(np.float64, copy=True)
            w_ray_fid = ray_fid_all[flat_idx].astype(np.int32, copy=True)
        else:
            w_ray_c = np.empty((0, 3), dtype=np.float64)
            w_ray_fid = np.empty(0, dtype=np.int32)

        item["sfm_obs_ray_ptr"] = w_ptr
        item["sfm_obs_ray_c"] = w_ray_c
        item["sfm_obs_ray_n"] = w_n
        item["sfm_obs_ray_fid"] = w_ray_fid

        n_lm_total += n_w
        n_lt2 = int(np.sum(w_n < 2))
        n_lt2_total += n_lt2
        n_ge2_total += n_w - n_lt2
        n_rays_total += r_w
        if "sfm_c" in item and len(item["sfm_c"]) == n_w:
            n_behind_anchor += int(np.sum(np.asarray(item["sfm_c"], dtype=np.float64)[:, 2] <= 0.0))

    return {
        "seq": seq,
        "n_windows": int(len(items)),
        "n_lm": int(n_lm_total),
        "n_lt2_obs": int(n_lt2_total),
        "n_ge2_obs": int(n_ge2_total),
        "n_behind_anchor": int(n_behind_anchor),
        "n_obs_rays_attached": int(n_rays_total),
        "n_missing": int(n_missing_total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SPADE-EXP-110 observation ray caches.")
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.workers <= 1 or len(args.seqs) <= 1:
        res = [build_seq_obs_ray_cache(s, skip_existing=args.resume) for s in args.seqs]
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(build_seq_obs_ray_cache, s, skip_existing=args.resume) for s in args.seqs]
            res = [f.result() for f in futs]

    print(
        f"[EXP-110 Obs Ray Cache] {len(res)} seqs done | ALL PASS={all(r['pass'] for r in res)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
