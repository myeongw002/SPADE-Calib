#!/usr/bin/env python3
"""SPADE-EXP-108 Phase 1: Common read-only SfM landmark & observation cache.

Reuses existing GLIM/PyCOLMAP/BALM2/PGO/EXP-106/EXP-107 caches without modifying
any production solver or prior results. Performs bit-exact parity verification
against EXP-107 active correspondences on every sequence.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_normal_c2f_calib import attach_sfm_normals
from exp099_geometry import read_colmap_cameras
from exp104_map_and_calib import build_sfm_points_for_windows
from exp106_common import CACHE_DIR as EXP106_CACHE, get_seq_w2_specs
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.io.kitti import frame_id_from_name
from spade_calib.selection.metric_normalization import normalize_colmap_images_and_tracks

PYCOLMAP_ROOT = Path("/home/myungw00/PROJECT/pycolmap")
EXP107_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp107_cache"
)
CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp108_cache"
)
OUT_DIR = ROOT / "results/exp108_sfm_reliability_20261228"
K_NN_PCA = 15
PCA_MAX_RAD = 1.2
PCA_MAX_PLAN = 0.10


def _compute_pca_details(pts: np.ndarray, k_nn: int = K_NN_PCA) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of eval_normal_c2f_calib.attach_sfm_normals plus eigvals/rad/nbr_idx."""
    n = len(pts)
    if n < k_nn:
        return (
            np.zeros((n, 3), dtype=np.float64),
            np.zeros(n, dtype=bool),
            np.zeros((n, 3), dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
            np.full((n, k_nn), -1, dtype=np.int32),
        )
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=k_nn)
    nbrs = pts[idxs]
    mu = nbrs.mean(axis=1, keepdims=True)
    dif = nbrs - mu
    cov = np.einsum("nki,nkj->nij", dif, dif) / float(k_nn)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending: l0 <= l1 <= l2
    l0 = np.maximum(eigvals[:, 0], 0.0)
    l1 = np.maximum(eigvals[:, 1], 1e-12)
    normals = eigvecs[:, :, 0].copy()
    flip = np.einsum("ij,ij->i", normals, pts) > 0.0
    normals[flip] *= -1.0
    rad = dists[:, -1].astype(np.float64)
    has_n = (rad <= PCA_MAX_RAD) & ((l0 / l1) <= PCA_MAX_PLAN) & (l1 >= 0.01)
    return normals, has_n, eigvals.astype(np.float64), rad, idxs.astype(np.int32)


def build_seq_cache(seq: str, *, skip_existing: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"sfm_cache_seq_{seq}.npz"
    out_json = CACHE_DIR / f"sfm_cache_seq_{seq}.json"
    if skip_existing and out_npz.is_file() and out_json.is_file():
        print(f"[skip] Seq {seq} sfm cache exists", flush=True)
        return json.loads(out_json.read_text())

    t_start = time.perf_counter()
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    s_ref = float(np.asarray(z_base["s_ref"]).item())
    alpha_k = np.asarray(z_base["alpha_k_per_seg"], dtype=np.float64)
    bounds = np.asarray(z_base["boundaries"], dtype=np.int64)
    X_gt = np.asarray(z_base["X_gt"], dtype=np.float64)

    sfm_dir = PYCOLMAP_ROOT / f"output_kitti{seq}_ov5/sparse/0"
    cams = read_colmap_cameras(sfm_dir / "cameras.bin")
    assert len(cams) == 1, f"Seq {seq}: expected 1 COLMAP camera, got {len(cams)}"
    cam0 = next(iter(cams.values()))
    assert cam0["model_name"] == "PINHOLE", f"Seq {seq}: expected PINHOLE, got {cam0['model_name']}"
    K = np.asarray(cam0["K"], dtype=np.float64)
    width, height = int(cam0["width"]), int(cam0["height"])

    images_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    tr_raw_map = {int(tr.point_id): tr for tr in tracks_raw}

    # Normalized scene (exact match to exp107_common.py)
    norm_s0 = normalize_colmap_images_and_tracks(images_raw, tracks_raw, s_ref)
    imgs_s0: dict[int, dict[str, Any]] = {}
    for _, rec in norm_s0.images_2d.items():
        fid = frame_id_from_name(rec["name"])
        imgs_s0[fid] = rec

    specs, _ = get_seq_w2_specs(bounds)
    sfm_s0, dedup_st = build_sfm_points_for_windows(
        specs, imgs_s0, norm_s0.tracks, alpha_k, dedup_by_closest_anchor=True
    )

    # Camera pose table sorted by fid
    cam_fids = np.array(sorted(images_raw.keys()), dtype=np.int64)
    cam_img_ids = np.array([int(images_raw[int(f)]["image_id"]) for f in cam_fids], dtype=np.int64)
    cam_R_cw = np.stack([images_raw[int(f)]["R_cw"] for f in cam_fids], axis=0).astype(np.float64)
    cam_t_cw_raw = np.stack([images_raw[int(f)]["t_cw"] for f in cam_fids], axis=0).astype(np.float64)

    # Build global observation index (pid -> list of (fid, u, v)) ONLY for active PIDs
    active_pid_set: set[int] = set()
    for d in sfm_s0:
        if len(d["sfm_pid"]):
            active_pid_set.update(int(p) for p in d["sfm_pid"])

    pid_obs: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    n_dup_obs_same_frame = 0
    for f in cam_fids:
        fid = int(f)
        im = images_raw[fid]
        pids = im["pid"]
        xys = im["xy"]
        for idx in range(len(pids)):
            p = int(pids[idx])
            if p in active_pid_set:
                pid_obs[p].append((fid, float(xys[idx, 0]), float(xys[idx, 1])))

    # Sort observations per pid by fid (keep all; count duplicate (pid, fid) pairs)
    for p, lst in pid_obs.items():
        lst.sort(key=lambda x: x[0])
        seen_f = {x[0] for x in lst}
        n_dup_obs_same_frame += len(lst) - len(seen_f)

    # Assemble flattened window-local landmark arrays
    lm_win_idx_l, lm_seg_l, lm_anc_l, lm_pid_l, lm_scale_l = [], [], [], [], []
    lm_xyz_raw_l, lm_xyz_m_l, lm_xyz_anc_l = [], [], []
    lm_sfm_w_l, lm_err_l, lm_trlen_l, lm_cross_l = [], [], [], []
    lm_has_n_l, lm_n_l, lm_eig_l, lm_rad_l, lm_nbr_l = [], [], [], [], []
    lm_win_local_start = np.zeros(len(specs) + 1, dtype=np.int64)

    # Also build exact parity check lookup: (win_idx, pid) -> lm_global_idx
    win_pid_to_idx: dict[tuple[int, int], int] = {}
    cur = 0
    for wi, (sp, d) in enumerate(zip(specs, sfm_s0)):
        lm_win_local_start[wi] = cur
        pts_anc = d["sfm_c"]
        n_w = len(pts_anc)
        if n_w == 0:
            continue
        # Verify exact match with attach_sfm_normals
        tmp = [{"sfm_c": pts_anc}]
        attach_sfm_normals(tmp, k_nn=K_NN_PCA, max_rad=PCA_MAX_RAD, max_planarity=PCA_MAX_PLAN)
        normals, has_n, eigvals, rad, nbr_idx = _compute_pca_details(pts_anc, K_NN_PCA)
        assert np.array_equal(has_n, tmp[0]["sfm_has_n"]), f"Seq {seq} w{wi}: has_n mismatch"
        if np.any(has_n):
            max_dn = float(np.max(np.abs(normals[has_n] - tmp[0]["sfm_n"][has_n])))
            assert max_dn < 1e-12, f"Seq {seq} w{wi}: normal mismatch {max_dn}"

        seg_a = int(bounds[sp.seg_id])
        seg_b = int(bounds[sp.seg_id + 1])  # exclusive
        s_eff = float(s_ref * alpha_k[sp.seg_id])

        pids = d["sfm_pid"]
        xyz_raw = np.empty((n_w, 3), dtype=np.float64)
        col_err = np.empty(n_w, dtype=np.float64)
        tr_len = np.empty(n_w, dtype=np.int32)
        n_cross = np.empty(n_w, dtype=np.int32)
        for j in range(n_w):
            p = int(pids[j])
            tr = tr_raw_map[p]
            xyz_raw[j] = tr.xyz
            col_err[j] = float(tr.error_px)
            tr_len[j] = int(len(tr.image_ids))
            obs_fids = [x[0] for x in pid_obs[p]]
            n_cross[j] = int(sum(1 for of in obs_fids if of < seg_a or of >= seg_b))
            win_pid_to_idx[(wi, p)] = cur + j

        lm_win_idx_l.append(np.full(n_w, wi, dtype=np.int32))
        lm_seg_l.append(np.full(n_w, sp.seg_id, dtype=np.int32))
        lm_anc_l.append(np.full(n_w, sp.anchor_frame, dtype=np.int32))
        lm_pid_l.append(pids.astype(np.int64))
        lm_scale_l.append(np.full(n_w, s_eff, dtype=np.float64))
        lm_xyz_raw_l.append(xyz_raw)
        lm_xyz_m_l.append(xyz_raw * s_eff)
        lm_xyz_anc_l.append(pts_anc.astype(np.float64))
        lm_sfm_w_l.append(d["sfm_w"].astype(np.float64))
        lm_err_l.append(col_err)
        lm_trlen_l.append(tr_len)
        lm_cross_l.append(n_cross)
        lm_has_n_l.append(has_n)
        lm_n_l.append(normals)
        lm_eig_l.append(eigvals)
        lm_rad_l.append(rad)
        lm_nbr_l.append(nbr_idx)
        cur += n_w
    lm_win_local_start[len(specs)] = cur

    lm_win_idx = np.concatenate(lm_win_idx_l)
    lm_seg_id = np.concatenate(lm_seg_l)
    lm_anc_fid = np.concatenate(lm_anc_l)
    lm_pid = np.concatenate(lm_pid_l)
    lm_scale_eff = np.concatenate(lm_scale_l)
    lm_xyz_raw = np.vstack(lm_xyz_raw_l)
    lm_xyz_metric = np.vstack(lm_xyz_m_l)
    lm_xyz_anchor = np.vstack(lm_xyz_anc_l)
    lm_sfm_w = np.concatenate(lm_sfm_w_l)
    lm_colmap_err = np.concatenate(lm_err_l)
    lm_track_len = np.concatenate(lm_trlen_l)
    lm_n_crossing_obs = np.concatenate(lm_cross_l)
    lm_has_n = np.concatenate(lm_has_n_l)
    lm_sfm_n = np.vstack(lm_n_l)
    lm_pca_eig_asc = np.vstack(lm_eig_l)
    lm_pca_rad = np.concatenate(lm_rad_l)
    lm_pca_nbr_idx = np.vstack(lm_nbr_l)

    # Check coordinate identity: s_eff * (R_anc @ xyz_raw + t_anc_raw) == lm_xyz_anchor
    fid_to_cam_idx = {int(f): i for i, f in enumerate(cam_fids)}
    anc_cidx = np.array([fid_to_cam_idx[int(a)] for a in lm_anc_fid], dtype=np.int64)
    pc_recomp = lm_scale_eff[:, None] * (
        np.einsum("nij,nj->ni", cam_R_cw[anc_cidx], lm_xyz_raw) + cam_t_cw_raw[anc_cidx]
    )
    max_coord_err = float(np.max(np.abs(pc_recomp - lm_xyz_anchor)))
    assert max_coord_err < 1e-10, f"Seq {seq}: anchor coord mismatch {max_coord_err}"

    # Build CSR observation arrays per landmark (referencing unique pid_obs via obs_ptr)
    # To save space & stay fast, store obs for UNIQUE active PIDs + lm_up_idx mapping into unique pids
    uniq_pids = np.array(sorted(pid_obs.keys()), dtype=np.int64)
    up_map = {int(p): i for i, p in enumerate(uniq_pids)}
    lm_up_idx = np.array([up_map[int(p)] for p in lm_pid], dtype=np.int32)
    obs_ptr = np.zeros(len(uniq_pids) + 1, dtype=np.int64)
    tot_obs = sum(len(pid_obs[int(p)]) for p in uniq_pids)
    obs_fid = np.empty(tot_obs, dtype=np.int32)
    obs_uv = np.empty((tot_obs, 2), dtype=np.float64)
    pos = 0
    for i, p in enumerate(uniq_pids):
        lst = pid_obs[int(p)]
        obs_ptr[i] = pos
        for f_o, u_o, v_o in lst:
            obs_fid[pos] = f_o
            obs_uv[pos, 0] = u_o
            obs_uv[pos, 1] = v_o
            pos += 1
    obs_ptr[len(uniq_pids)] = pos

    # Parity verification against EXP-107 active correspondences (ALL conditions, it0/it1/it5)
    # Map (seg, anc, pid) -> lm_global_idx (note: win_idx in EXP-107 is index into `active`, NOT `specs`!)
    seg_anc_pid_to_idx: dict[tuple[int, int, int], int] = {
        (int(lm_seg_id[i]), int(lm_anc_fid[i]), int(lm_pid[i])): i
        for i in range(len(lm_pid))
    }
    parity: dict[str, Any] = {}
    max_pc_diff_all = 0.0
    max_r0_diff_all = 0.0
    max_w_diff_all = 0.0
    n_missing_all = 0
    n_f102_hits: dict[str, int] = {}

    for cond in ("E2_PGO_WIN", "E3_PGO_SEG"):
        z107 = np.load(EXP107_CACHE / f"diag_seq_{seq}_{cond}.npz")
        cond_p = {}
        for it in (0, 1, 5):
            pfx = f"it{it}"
            seg_a = z107[f"{pfx}_seg"]
            anc_a = z107[f"{pfx}_anc"]
            pid_a = z107[f"{pfx}_pid"]
            pc_107 = z107[f"{pfx}_P_c"]
            cp_107 = z107[f"{pfx}_C_p"]
            np_107 = z107[f"{pfx}_N_p"]
            r0_107 = z107[f"{pfx}_r0"]
            w_107 = z107[f"{pfx}_w_eff"]
            Xb = z107[f"{pfx}_X_before"]

            idxs = []
            miss = 0
            for s_i, a_i, p_i in zip(seg_a, anc_a, pid_a):
                gi = seg_anc_pid_to_idx.get((int(s_i), int(a_i), int(p_i)), -1)
                if gi < 0:
                    miss += 1
                idxs.append(gi)
            idxs_arr = np.asarray(idxs, dtype=np.int64)
            n_missing_all += miss
            assert miss == 0, f"Seq {seq} {cond} {pfx}: {miss} active PIDs missing from cache!"

            pc_c = lm_xyz_anchor[idxs_arr]
            d_pc = float(np.max(np.abs(pc_c - pc_107)))
            R0, t0 = Xb[:3, :3], Xb[:3, 3]
            r0_c = np.einsum("ij,ij->i", (pc_c - t0) @ R0 - cp_107, np_107)
            w_c = 1.0 / (1.0 + (r0_c / 0.10) ** 2)
            d_r0 = float(np.max(np.abs(r0_c - r0_107)))
            d_w = float(np.max(np.abs(w_c - w_107)))

            max_pc_diff_all = max(max_pc_diff_all, d_pc)
            max_r0_diff_all = max(max_r0_diff_all, d_r0)
            max_w_diff_all = max(max_w_diff_all, d_w)
            assert d_pc < 1e-12, f"Seq {seq} {cond} {pfx}: d_pc={d_pc}"
            assert d_r0 < 1e-12, f"Seq {seq} {cond} {pfx}: d_r0={d_r0}"
            assert d_w < 1e-12, f"Seq {seq} {cond} {pfx}: d_w={d_w}"

            cond_p[pfx] = {
                "n_res": int(len(pid_a)),
                "missing": miss,
                "max_d_pc_m": d_pc,
                "max_d_r0_m": d_r0,
                "max_d_w_eff": d_w,
            }
            if seq == "04":
                # Count how many active residuals include frame 102 in their COLMAP track
                hit_102 = 0
                for gi in idxs_arr:
                    ui = int(lm_up_idx[gi])
                    fids_o = obs_fid[obs_ptr[ui]:obs_ptr[ui + 1]]
                    if 102 in fids_o:
                        hit_102 += 1
                n_f102_hits[f"{cond}_{pfx}"] = hit_102
        parity[cond] = cond_p

    # Save window specs metadata for downstream GT rematching
    win_seg = np.array([sp.seg_id for sp in specs], dtype=np.int32)
    win_id = np.array([sp.win_id for sp in specs], dtype=np.int32)
    win_anc = np.array([sp.anchor_frame for sp in specs], dtype=np.int32)
    win_f_start = np.array([sp.frame_ids[0] for sp in specs], dtype=np.int32)
    win_f_end = np.array([sp.frame_ids[-1] for sp in specs], dtype=np.int32)

    np.savez_compressed(
        out_npz,
        K=K, width=np.int64(width), height=np.int64(height),
        s_ref=np.float64(s_ref), alpha_k_per_seg=alpha_k, boundaries=bounds, X_gt=X_gt,
        cam_fids=cam_fids, cam_img_ids=cam_img_ids, cam_R_cw=cam_R_cw, cam_t_cw_raw=cam_t_cw_raw,
        win_seg=win_seg, win_id=win_id, win_anc=win_anc,
        win_f_start=win_f_start, win_f_end=win_f_end,
        lm_win_local_start=lm_win_local_start,
        lm_win_idx=lm_win_idx, lm_seg_id=lm_seg_id, lm_anc_fid=lm_anc_fid,
        lm_pid=lm_pid, lm_up_idx=lm_up_idx, lm_scale_eff=lm_scale_eff,
        lm_xyz_raw=lm_xyz_raw, lm_xyz_metric=lm_xyz_metric, lm_xyz_anchor=lm_xyz_anchor,
        lm_sfm_w=lm_sfm_w, lm_colmap_err=lm_colmap_err, lm_track_len=lm_track_len,
        lm_n_crossing_obs=lm_n_crossing_obs,
        lm_has_n=lm_has_n, lm_sfm_n=lm_sfm_n, lm_pca_eig_asc=lm_pca_eig_asc,
        lm_pca_rad=lm_pca_rad, lm_pca_nbr_idx=lm_pca_nbr_idx,
        uniq_pids=uniq_pids, obs_ptr=obs_ptr, obs_fid=obs_fid, obs_uv=obs_uv,
    )

    meta = {
        "seq": seq,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "n_windows": len(specs),
        "n_segs": int(len(bounds) - 1),
        "n_registered_cams": int(len(cam_fids)),
        "camera_model": cam0["model_name"],
        "width": width, "height": height,
        "s_ref": s_ref,
        "n_lm_total": int(len(lm_pid)),
        "n_unique_active_pids": int(len(uniq_pids)),
        "n_total_2d_obs": int(tot_obs),
        "n_dup_obs_same_frame": int(n_dup_obs_same_frame),
        "n_has_n": int(np.sum(lm_has_n)),
        "has_n_pct": round(100.0 * float(np.mean(lm_has_n)), 2),
        "n_behind_anchor": int(np.sum(lm_xyz_anchor[:, 2] <= 0.0)),
        "n_crossing_lm": int(np.sum(lm_n_crossing_obs > 0)),
        "max_coord_recomp_err_m": max_coord_err,
        "dedup_stats": dedup_st,
        "parity": parity,
        "max_pc_diff_all_m": max_pc_diff_all,
        "max_r0_diff_all_m": max_r0_diff_all,
        "max_w_diff_all": max_w_diff_all,
        "n_missing_all": n_missing_all,
        "seq04_f102_active_hits": n_f102_hits if seq == "04" else None,
        "pass": True,
    }
    out_json.write_text(json.dumps(meta, indent=2))
    print(
        f"[Seq {seq}] n_lm={meta['n_lm_total']:,} uniq_pid={meta['n_unique_active_pids']:,} "
        f"obs={meta['n_total_2d_obs']:,} has_n={meta['has_n_pct']:.1f}% behind_anc={meta['n_behind_anchor']:,} "
        f"dup_same_f={n_dup_obs_same_frame} max_d_pc={max_pc_diff_all:.2e} max_d_r0={max_r0_diff_all:.2e} "
        f"({meta['elapsed_s']}s)",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers <= 1 or len(args.seqs) <= 1:
        res = [build_seq_cache(s, skip_existing=args.resume) for s in args.seqs]
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(build_seq_cache, s, skip_existing=args.resume) for s in args.seqs]
            res = [f.result() for f in futs]
    print(f"[EXP-108 Cache] {len(res)} seqs done | ALL PASS={all(r['pass'] for r in res)}", flush=True)


if __name__ == "__main__":
    main()
