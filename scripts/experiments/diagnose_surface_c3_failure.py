#!/usr/bin/env python3
"""Stage 1 Surface C3 Failure Diagnosis — Shared Trace Extractor & Regression Verifier.

Reuses frozen N3_METRIC_RELATIVE (GLIM64 batch64_times, base commit 875c6b8) on:
  - Failure cases: KITTI 01, 04
  - Control cases: KITTI 06, 07

Strictly read-only instrumentation: NO solver changes, NO hyperparameter tuning, NO GT in solver.
Asserts exact numerical equivalence (< 1e-12) against unmodified
`estimate_ground_offset_prealign` and `solve_p2plane_twostage_degguard`, and writes a shared
cache bundle per sequence for parallel Agent A & Agent B analyses.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from balm2_wrapper import BALM2Settings, run_balm2, transform_and_classify_planes
from eval_c3_degguard_all11 import compute_6dof_information, get_git_commit, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_ground_prealign_all11 import estimate_ground_offset_prealign
from eval_normal_c2f_calib import attach_sfm_normals
from m3_ground_filter import filter_ground_correspondences
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.evaluation.kitti import evaluate_camera_lidar
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
)

DEFAULT_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/surface_diag_cache"
)
# Expected N3_METRIC_RELATIVE C3 L2 errors (cm) from commit 875c6b8 for sanity verification
EXPECTED_C3_CM = {"01": 127.57, "04": 41.84, "06": 4.60, "07": 2.85}


def _compute_triang_angles(tracks: list, images_2d: dict) -> dict[int, float]:
    """Max pairwise viewing-ray angle (deg) across all registered camera centers for each track."""
    cam_centers = {
        rec["image_id"]: -(rec["R_cw"].T @ rec["t_cw"])
        for rec in images_2d.values()
    }
    out = {}
    for tr in tracks:
        cs = [cam_centers[iid] for iid in tr.image_ids if iid in cam_centers]
        if len(cs) < 2:
            out[int(tr.point_id)] = float("nan")
            continue
        C = np.asarray(cs, dtype=np.float64)
        V = tr.xyz[None, :] - C
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        ok = norms[:, 0] > 1e-9
        if np.sum(ok) < 2:
            out[int(tr.point_id)] = float("nan")
            continue
        U = V[ok] / norms[ok]
        # Sample up to 16 cameras evenly if track is very long
        if len(U) > 16:
            U = U[np.linspace(0, len(U) - 1, 16).round().astype(int)]
        dots = np.clip(U @ U.T, -1.0, 1.0)
        min_dot = float(np.min(dots))
        out[int(tr.point_id)] = float(np.degrees(np.arccos(min_dot)))
    return out


def extract_window_with_meta(
    seg_k: int,
    w_start: int,
    w_stop: int,
    alpha_k: float,
    d,
    T_glim: np.ndarray,
    lidar_dir: Path,
    images_2d: dict,
    tracks: list,
    triang_deg_map: dict[int, float],
    scan_stride: int = 2,
    max_cam_dist: float = 35.0,
) -> dict | None:
    """Identical math to eval_pbacalib_rayplane.extract_window_with_poses + diagnostic metadata."""
    frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop, scan_stride)]
    if len(frame_ids) < 10:
        frame_ids = [int(d.ids[idx]) for idx in range(w_start, w_stop)]
    anc_local = len(frame_ids) // 2
    anc_frame = frame_ids[anc_local]
    if anc_frame not in images_2d:
        return None
    scan_paths = [lidar_dir / f"{f:06d}.bin" for f in frame_ids]

    res_b = run_balm2(scan_paths, T_glim[frame_ids], BALM2Settings(voxel_size=2.0, outer_iters=2))
    planes = transform_and_classify_planes(res_b.planes_world, res_b.poses_world_lidar[anc_local])

    lbl_arr = np.array(planes.labels)
    good_p = (
        (planes.n_scans >= 4)
        & (planes.n_points >= 60)
        & (planes.thickness_m <= 0.08)
        & (planes.eigenvalues[:, 1] >= 0.04)
        & np.isin(lbl_arr, ["ground", "wall"])
    )
    c_p = planes.centroids[good_p]
    n_p = planes.normals[good_p]
    th_p = planes.thickness_m[good_p]
    lbl_p = lbl_arr[good_p]
    vid_p = planes.voxel_id[good_p]
    eig_p = planes.eigenvalues[good_p]
    npts_p = planes.n_points[good_p]
    nsc_p = planes.n_scans[good_p]
    if len(c_p) == 0:
        return None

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

    anc_img = images_2d[anc_frame]
    R_cw_anc, t_cw_anc = anc_img["R_cw"], anc_img["t_cw"]
    win_img_ids = {images_2d[f]["image_id"] for f in range(frame_ids[0], frame_ids[-1] + 1) if f in images_2d}

    pts_c, pts_w_sfm, pts_pid = [], [], []
    pts_tlen, pts_err, pts_tri, pts_win_obs = [], [], [], []
    for tr in tracks:
        if len(tr.image_ids) < 4 or tr.error_px > 1.5:
            continue
        n_win_obs = sum(1 for iid in tr.image_ids if iid in win_img_ids)
        if n_win_obs < 3:
            continue
        pc = alpha_k * (R_cw_anc @ tr.xyz + t_cw_anc)
        rng = float(np.linalg.norm(pc))
        if 2.0 <= rng <= max_cam_dist:
            pts_c.append(pc)
            pts_w_sfm.append(1.0 / np.sqrt(1.0 + (rng / 20.0) ** 2))
            pts_pid.append(tr.point_id)
            pts_tlen.append(len(tr.image_ids))
            pts_err.append(float(tr.error_px))
            pts_tri.append(float(triang_deg_map.get(int(tr.point_id), np.nan)))
            pts_win_obs.append(n_win_obs)
    if not pts_c:
        return None

    balm_poses = {f: res_b.poses_world_lidar[idx] for idx, f in enumerate(frame_ids)}
    return dict(
        seg=seg_k,
        anchor_frame=anc_frame,
        frame_ids=frame_ids,
        balm_poses=balm_poses,
        scale=alpha_k,
        plane_c=c_p,
        plane_n=n_p,
        plane_th=th_p,
        plane_grp=grp_p,
        plane_voxel_id=vid_p,
        plane_eigvals=eig_p,
        plane_n_points=npts_p,
        plane_n_scans=nsc_p,
        tree=cKDTree(c_p),
        sfm_c=np.asarray(pts_c, dtype=np.float64),
        sfm_w=np.asarray(pts_w_sfm, dtype=np.float64),
        sfm_pid=np.asarray(pts_pid, dtype=np.int64),
        sfm_track_len=np.asarray(pts_tlen, dtype=np.int64),
        sfm_reproj_err=np.asarray(pts_err, dtype=np.float64),
        sfm_triang_deg=np.asarray(pts_tri, dtype=np.float64),
        sfm_win_obs=np.asarray(pts_win_obs, dtype=np.int64),
    )


def attach_sfm_normals_with_planarity(items: list[dict], k_nn: int = 15, max_rad: float = 1.2, max_planarity: float = 0.10) -> None:
    """Identical math to eval_normal_c2f_calib.attach_sfm_normals + records planarity & l1."""
    for it in items:
        pts = it["sfm_c"]
        n_pts = len(pts)
        if n_pts < k_nn:
            it["sfm_n"] = np.zeros((n_pts, 3), dtype=np.float64)
            it["sfm_has_n"] = np.zeros(n_pts, dtype=bool)
            it["sfm_planarity"] = np.full(n_pts, np.nan, dtype=np.float64)
            it["sfm_l1"] = np.full(n_pts, np.nan, dtype=np.float64)
            continue
        tree = cKDTree(pts)
        dists, idxs = tree.query(pts, k=k_nn)
        nbrs = pts[idxs]
        mu = nbrs.mean(axis=1, keepdims=True)
        dif = nbrs - mu
        cov = np.einsum("nki,nkj->nij", dif, dif) / float(k_nn)
        eigvals, eigvecs = np.linalg.eigh(cov)
        l0 = np.maximum(eigvals[:, 0], 0.0)
        l1 = np.maximum(eigvals[:, 1], 1e-12)
        normals = eigvecs[:, :, 0]
        flip = np.einsum("ij,ij->i", normals, pts) > 0.0
        normals[flip] *= -1.0
        has_n = (dists[:, -1] <= max_rad) & ((l0 / l1) <= max_planarity) & (l1 >= 0.01)
        it["sfm_n"] = normals
        it["sfm_has_n"] = has_n
        it["sfm_planarity"] = l0 / l1
        it["sfm_l1"] = l1


def estimate_ground_offset_prealign_traced(
    X_he: np.ndarray,
    multi_items: list[dict],
    *,
    max_range_m: float = 30.0,
    normal_cos_thresh: float = 0.906,
    bw_m: float = 0.08,
) -> tuple[np.ndarray, dict]:
    """Exact replica of eval_ground_prealign_all11.estimate_ground_offset_prealign with full trace."""
    R_he = X_he[:3, :3]
    deltas_n, deltas_all, n_C_list = [], [], []
    n_gnd_planes = 0
    for it in multi_items:
        pg = it.get("plane_grp")
        if pg is None:
            continue
        g_mask = pg == 0
        if int(np.sum(g_mask)) < 3:
            continue
        pc_g = it["plane_c"][g_mask]
        pn_g = it["plane_n"][g_mask].copy()
        flip = pn_g[:, 2] < 0
        pn_g[flip] *= -1.0
        r_pl = np.linalg.norm(pc_g[:, :2], axis=1)
        near_pl = r_pl <= max_range_m
        if int(np.sum(near_pl)) >= 3:
            pc_g = pc_g[near_pl]
            pn_g = pn_g[near_pl]
        n_gnd_planes += int(len(pc_g))
        n_L = np.mean(pn_g, axis=0)
        n_L /= max(np.linalg.norm(n_L), 1e-12)
        d_L = float(np.median(pc_g @ n_L))
        n_C = R_he @ n_L
        n_C_list.append(n_C)
        sfm_c = it["sfm_c"]
        if len(sfm_c) == 0:
            continue
        r_sfm = np.linalg.norm(sfm_c, axis=1)
        near_sfm = (r_sfm >= 2.0) & (r_sfm <= max_range_m)
        if not np.any(near_sfm):
            continue
        deltas_all.append((sfm_c[near_sfm] @ n_C) - d_L)
        has_n = it.get("sfm_has_n")
        sfm_n = it.get("sfm_n")
        if has_n is not None and sfm_n is not None:
            m_gn = near_sfm & has_n & (np.abs(sfm_n @ n_C) >= normal_cos_thresh)
            if np.any(m_gn):
                deltas_n.append((sfm_c[m_gn] @ n_C) - d_L)

    if not n_C_list or not deltas_all:
        return X_he.copy(), {"applied": False, "reason": "no_ground_data", "n_gnd_planes": n_gnd_planes}

    n_C_bar = np.mean(np.vstack(n_C_list), axis=0)
    n_C_bar /= max(np.linalg.norm(n_C_bar), 1e-12)
    d_n_cat = np.concatenate(deltas_n) if deltas_n else np.zeros(0, dtype=np.float64)
    d_all_cat = np.concatenate(deltas_all)
    if len(d_n_cat) >= 80:
        vals, src = d_n_cat, "planar_ground_normal"
    else:
        q_hi = np.percentile(d_all_cat, 45.0)
        vals, src = d_all_cat[d_all_cat <= q_hi], "all_lower_45pct"
    lo, hi = np.percentile(vals, [1.0, 99.0])
    vals_t = vals[(vals >= lo) & (vals <= hi)]
    if len(vals_t) < 20:
        return X_he.copy(), {"applied": False, "reason": "too_few_samples", "n_gnd_planes": n_gnd_planes}

    grid = np.arange(lo, hi + 0.01, 0.02, dtype=np.float64)
    dens = np.zeros_like(grid)
    inv_2bw2 = 0.5 / (bw_m * bw_m)
    for i0 in range(0, len(vals_t), 4000):
        v = vals_t[i0 : i0 + 4000]
        diff = grid[:, None] - v[None, :]
        dens += np.sum(np.exp(-(diff * diff) * inv_2bw2), axis=1)
    peak_val = float(grid[int(np.argmax(dens))])
    inliers = vals_t[np.abs(vals_t - peak_val) <= 0.15]
    s_star = float(np.median(inliers)) if len(inliers) >= 10 else peak_val

    X_pre = X_he.copy()
    t_old = X_he[:3, 3]
    shift = float(s_star - np.dot(n_C_bar, t_old))
    shift_vec = shift * n_C_bar
    X_pre[:3, 3] = t_old + shift_vec
    return X_pre, {
        "applied": True,
        "src": src,
        "n_gnd_planes": int(n_gnd_planes),
        "n_samples_raw_planar": int(len(d_n_cat)),
        "n_samples_raw_all": int(len(d_all_cat)),
        "n_samples": int(len(vals_t)),
        "n_inliers": int(len(inliers)),
        "peak_val_m": peak_val,
        "s_star_m": s_star,
        "shift_cm": float(shift * 100.0),
        "n_C_bar": n_C_bar.tolist(),
        "shift_vec_m": shift_vec.tolist(),
        "t_before": t_old.tolist(),
        "t_after": X_pre[:3, 3].tolist(),
    }


def _collect_correspondences(
    X: np.ndarray,
    seg_items: list[dict],
    rad: float,
    mp_w: float,
    mp_g: float,
    is_fine: bool,
    use_m3: bool,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    legacy_c3_fine_match: bool = True,
) -> dict:
    """Exact replica of correspondence matching in solve_p2plane_twostage_degguard."""
    T_lc = np.linalg.inv(X)
    R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
    R_cl = X[:3, :3]

    keys = [
        "win_idx", "sfm_local_idx", "sfm_pid", "pln_local_idx", "pln_voxel_id",
        "P_c", "C_p", "N_p", "G_id", "pln_th", "pln_eigvals", "pln_n_pts", "pln_n_scans",
        "sfm_n", "sfm_has_n", "sfm_planarity", "sfm_l1", "sfm_track_len", "sfm_reproj_err",
        "sfm_triang_deg", "eucl_dist", "tang_dist",
    ]
    bufs = {k: [] for k in keys}
    m3_bef = m3_aft = m3_rem = 0
    m3_removed_rows = []

    for wi, item in enumerate(seg_items):
        if item["tree"] is None or len(item["sfm_c"]) == 0:
            continue
        pc = item["sfm_c"]
        pl = pc @ R_lc.T + t_lc
        n_planes = len(item["plane_c"])
        k_cand = min(8, n_planes)
        dists, nn = item["tree"].query(pl, k=k_cand, distance_upper_bound=rad)
        if k_cand == 1:
            dists = dists[:, None]
            nn = nn[:, None]
        valid_cand = np.isfinite(dists) & (nn < n_planes)
        if not np.any(valid_cand):
            continue

        n_sfm_l = item["sfm_n"] @ R_cl
        has_n = item["sfm_has_n"]
        ray_c = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)
        ray_l = ray_c @ R_cl
        nn_safe = np.where(valid_cand, nn, 0)
        cand_n = item["plane_n"][nn_safe]
        ndot = np.abs(np.einsum("ni,nki->nk", n_sfm_l, cand_n))
        rdot = np.einsum("ni,nki->nk", ray_l, cand_n)

        if not is_fine:
            cand_ok = valid_cand & has_n[:, None] & (ndot >= normal_cos_thresh)
        elif legacy_c3_fine_match:
            cand_ok = valid_cand & np.where(has_n[:, None], ndot >= normal_cos_thresh, rdot <= -ray_cos_thresh)
        else:
            norm_pass = (~has_n[:, None]) | (ndot >= normal_cos_thresh)
            cand_ok = valid_cand & norm_pass & (rdot <= -ray_cos_thresh)

        any_ok = np.any(cand_ok, axis=1)
        if not np.any(any_ok):
            continue
        first_k = np.argmax(cand_ok[any_ok], axis=1)
        sel_pts = np.flatnonzero(any_ok)
        sel_pln = nn[sel_pts, first_k]
        sel_dist = dists[sel_pts, first_k]

        c_m = item["plane_c"][sel_pln]
        n_m = item["plane_n"][sel_pln]
        g_m = item["plane_grp"][sel_pln]
        pl_m = pl[sel_pts]
        r_signed = np.einsum("ij,ij->i", pl_m - c_m, n_m)
        perp = np.abs(r_signed)
        is_gnd = g_m == 0
        keep = np.where(is_gnd, perp <= mp_g, perp <= mp_w)

        if use_m3 and np.any(keep & is_gnd):
            keep_pre_m3 = keep.copy()
            keep, m3_st = filter_ground_correspondences(
                pl_m, c_m, g_m, keep,
                raw_g_tree2d=item.get("raw_g_tree2d"),
                raw_g_xyz=item.get("raw_g_xyz"),
                raw_obs_tree2d=item.get("raw_obs_tree2d"),
                raw_obs_xyz=item.get("raw_obs_xyz"),
            )
            m3_bef += m3_st["n_gnd_before"]
            m3_aft += m3_st["n_gnd_after"]
            m3_rem += m3_st["n_gnd_removed"]
            rem_mask = keep_pre_m3 & (~keep)
            if np.any(rem_mask):
                m3_removed_rows.append(np.column_stack([
                    np.full(int(np.sum(rem_mask)), wi, dtype=np.float64),
                    sel_pts[rem_mask], sel_pln[rem_mask], r_signed[rem_mask], sel_dist[rem_mask]
                ]))

        if np.any(keep):
            sp = sel_pts[keep]
            sl = sel_pln[keep]
            eu = sel_dist[keep]
            perp_k = perp[keep]
            tang = np.sqrt(np.maximum(0.0, eu * eu - perp_k * perp_k))
            bufs["win_idx"].append(np.full(len(sp), wi, dtype=np.int64))
            bufs["sfm_local_idx"].append(sp)
            bufs["sfm_pid"].append(item["sfm_pid"][sp])
            bufs["pln_local_idx"].append(sl)
            bufs["pln_voxel_id"].append(item["plane_voxel_id"][sl])
            bufs["P_c"].append(pc[sp])
            bufs["C_p"].append(c_m[keep])
            bufs["N_p"].append(n_m[keep])
            bufs["G_id"].append(g_m[keep])
            bufs["pln_th"].append(item["plane_th"][sl])
            bufs["pln_eigvals"].append(item["plane_eigvals"][sl])
            bufs["pln_n_pts"].append(item["plane_n_points"][sl])
            bufs["pln_n_scans"].append(item["plane_n_scans"][sl])
            bufs["sfm_n"].append(item["sfm_n"][sp])
            bufs["sfm_has_n"].append(item["sfm_has_n"][sp])
            bufs["sfm_planarity"].append(item["sfm_planarity"][sp])
            bufs["sfm_l1"].append(item["sfm_l1"][sp])
            bufs["sfm_track_len"].append(item["sfm_track_len"][sp])
            bufs["sfm_reproj_err"].append(item["sfm_reproj_err"][sp])
            bufs["sfm_triang_deg"].append(item["sfm_triang_deg"][sp])
            bufs["eucl_dist"].append(eu)
            bufs["tang_dist"].append(tang)

    if not bufs["P_c"]:
        return {"n_total": 0, "m3_bef": m3_bef, "m3_aft": m3_aft, "m3_rem": m3_rem}
    out = {k: (np.vstack(v) if k in ("P_c", "C_p", "N_p", "pln_eigvals", "sfm_n") else np.concatenate(v)) for k, v in bufs.items()}
    out["n_total"] = int(len(out["P_c"]))
    out["m3_bef"] = int(m3_bef)
    out["m3_aft"] = int(m3_aft)
    out["m3_rem"] = int(m3_rem)
    out["m3_removed_rows"] = np.vstack(m3_removed_rows) if m3_removed_rows else np.empty((0, 5), dtype=np.float64)
    return out


def cauchy_cost(r: np.ndarray, f_scale: float) -> float:
    """SciPy least_squares Cauchy loss cost: 0.5 * sum(f^2 * log(1 + (r/f)^2))."""
    f2 = f_scale * f_scale
    return float(0.5 * f2 * np.sum(np.log1p((r * r) / f2)))


def solve_p2plane_twostage_degguard_traced(
    X_init: np.ndarray,
    seg_items: list[dict],
    X_gt: np.ndarray,
    *,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    f_scale: float = 0.10,
    eig_thresh: float = 1.0,
    rot_eig_thresh: float = 10.0,
    use_schur_deg: bool = True,
    legacy_c3_fine_match: bool = True,
    coarse_wall_gate_m: float = 2.20,
) -> tuple[np.ndarray, list[dict], dict[str, np.ndarray]]:
    """Exact replica of solve_p2plane_twostage_degguard with full per-iter trace & GT post-eval."""
    X = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [coarse_wall_gate_m, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3

    T_lc_gt = np.linalg.inv(X_gt)
    R_lc_gt, t_lc_gt = T_lc_gt[:3, :3], T_lc_gt[:3, 3]

    iter_meta = []
    npz_data: dict[str, np.ndarray] = {}

    for it in range(len(radii)):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]
        is_fine = it >= fine_start_it
        use_m3 = is_fine

        corr = _collect_correspondences(
            X, seg_items, rad, mp_w, mp_g, is_fine, use_m3,
            normal_cos_thresh, ray_cos_thresh, legacy_c3_fine_match,
        )
        n_total = corr["n_total"]
        if n_total < 20:
            iter_meta.append({
                "iter": it, "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}", "is_fine": is_fine,
                "status": "INSUFFICIENT_CORRESPONDENCES", "n_total": n_total,
                "m3_bef": corr["m3_bef"], "m3_aft": corr["m3_aft"], "m3_rem": corr["m3_rem"],
                "X_before": X.tolist(), "X_proposed": X.tolist(), "X_accepted": X.tolist(),
            })
            break

        P_c = corr["P_c"]
        C_p = corr["C_p"]
        N_p = corr["N_p"]
        G_id = corr["G_id"]
        n_groups = [int(np.sum(G_id == g)) for g in range(3)]

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        c_scale = max(f_scale, 0.5 * mp_g) if not is_fine else f_scale
        info = compute_6dof_information(P_c, C_p, N_p, R0, t0, c_scale)
        eigvals = info["eig_tt"]
        eigvecs = info["vec_tt"]
        eig_tm = info["eig_tm"]
        eig_rr = info["eig_rr"]
        U_c = info["U_c"]

        # Also store full eigenvectors of H_t_marg and H_RR at c_scale AND at actual solver f_scale
        q0 = P_c - t0
        pl0 = q0 @ R0
        r_before = np.einsum("ij,ij->i", pl0 - C_p, N_p)
        J_R0 = -np.cross(q0, U_c)
        w_info = 1.0 / (1.0 + (r_before / c_scale) ** 2)
        H_tt_info = (U_c * w_info[:, None]).T @ U_c
        H_RR_info = (J_R0 * w_info[:, None]).T @ J_R0
        H_Rt_info = (J_R0 * w_info[:, None]).T @ (-U_c)
        H_tm_info = H_tt_info - H_Rt_info.T @ np.linalg.pinv(H_RR_info, rcond=1e-9) @ H_Rt_info
        H_tm_info = 0.5 * (H_tm_info + H_tm_info.T)
        eig_tm_check, vec_tm_info = np.linalg.eigh(H_tm_info)
        eig_rr_check, vec_rr_info = np.linalg.eigh(H_RR_info)

        obs_mask = eigvals >= eig_thresh
        obs_dim = int(np.sum(obs_mask))
        t_deg = obs_dim < 3
        schur_deg = (float(eig_tm[0]) < eig_thresh) or (float(eig_rr[0]) < rot_eig_thresh)
        is_degenerate = (t_deg or schur_deg) if (is_fine and use_schur_deg) else t_deg

        if obs_dim == 0:
            iter_meta.append({
                "iter": it, "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}", "is_fine": is_fine,
                "status": "GEOMETRIC_DEGENERACY", "n_total": n_total, "n_groups": n_groups,
                "X_before": X.tolist(), "X_proposed": X.tolist(), "X_accepted": X.tolist(),
                "eigvals_htt": eigvals.tolist(), "eigvals_ht_marg": eig_tm.tolist(), "eigvals_hrr": eig_rr.tolist(),
                "obs_dim": 0, "is_degenerate": True, "used_6dof": False,
            })
            break

        V_obs = eigvecs[:, obs_mask]
        use_6dof = is_fine and (not is_degenerate)

        if use_6dof:
            def fun_6dof(xi: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                t = t0 + xi[3:6]
                pl_cur = (P_c - t) @ R
                return np.einsum("ij,ij->i", pl_cur - C_p, N_p)

            res = least_squares(
                fun_6dof, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale,
                x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
            )
            X_prop = np.eye(4, dtype=np.float64)
            X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
            X_prop[:3, 3] = t0 + res.x[3:6]
        else:
            const_term = np.einsum("ij,ij->i", P_c @ R0 - C_p, N_p)
            U_sub = U_c @ V_obs
            r_base = const_term - U_c @ t0

            def fun_sub(beta: np.ndarray) -> np.ndarray:
                return r_base - U_sub @ beta

            res = least_squares(
                fun_sub, np.zeros(obs_dim), method="trf", loss="cauchy", f_scale=f_scale,
                x_scale="jac", max_nfev=60, ftol=1e-9, xtol=1e-9,
            )
            X_prop = X.copy()
            X_prop[:3, 3] = t0 + V_obs @ res.x

        opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
        X_acc = X_prop.copy() if opt_ok else X.copy()
        step_status = "OPTIMIZER_FAILURE" if not opt_ok else ("GEOMETRIC_DEGENERACY" if is_degenerate else "SUCCESS")
        accept_reason = (
            "accepted_no_deg_rejection_guard" if (opt_ok and is_degenerate)
            else ("accepted_opt_ok" if opt_ok else f"rejected_opt_failure_status_{int(res.status)}")
        )

        pl_after = (P_c - X_acc[:3, 3]) @ X_acc[:3, :3]
        r_after = np.einsum("ij,ij->i", pl_after - C_p, N_p)
        pl_gt = P_c @ R_lc_gt.T + t_lc_gt
        r_gt = np.einsum("ij,ij->i", pl_gt - C_p, N_p)

        cost_before = cauchy_cost(r_before, f_scale)
        cost_after = cauchy_cost(r_after, f_scale)
        w_sol_before = 1.0 / (1.0 + (r_before / f_scale) ** 2)
        w_sol_after = 1.0 / (1.0 + (r_after / f_scale) ** 2)

        # Limited EXP-B-4 GT rematch at X_gt with identical matching rule
        gt_corr = _collect_correspondences(
            X_gt, seg_items, rad, mp_w, mp_g, is_fine, use_m3,
            normal_cos_thresh, ray_cos_thresh, legacy_c3_fine_match,
        )
        if gt_corr["n_total"] > 0:
            pl_gr = gt_corr["P_c"] @ R_lc_gt.T + t_lc_gt
            r_gt_rematch = np.einsum("ij,ij->i", pl_gr - gt_corr["C_p"], gt_corr["N_p"])
            gr_groups = [int(np.sum(gt_corr["G_id"] == g)) for g in range(3)]
        else:
            r_gt_rematch = np.empty(0, dtype=np.float64)
            gr_groups = [0, 0, 0]

        n_uniq_pid = int(len(np.unique(np.column_stack([corr["win_idx"], corr["sfm_pid"]]), axis=0)))
        n_uniq_pid_global = int(len(np.unique(corr["sfm_pid"])))
        n_uniq_plane = int(len(np.unique(np.column_stack([corr["win_idx"], corr["pln_local_idx"]]), axis=0)))
        n_uniq_voxel = int(len(np.unique(corr["pln_voxel_id"])))

        iter_meta.append({
            "iter": it,
            "stage": f"{'Fine' if is_fine else 'Coarse'}_it{it}",
            "is_fine": is_fine,
            "rad": rad, "mp_w": mp_w, "mp_g": mp_g,
            "f_scale_solver": f_scale,
            "c_scale_info": c_scale,
            "use_m3": use_m3,
            "status": step_status,
            "accept_reason": accept_reason,
            "opt_ok": opt_ok,
            "res_status": int(res.status),
            "res_nfev": int(res.nfev),
            "res_optimality": float(res.optimality),
            "res_cost_scipy": float(res.cost),
            "res_x": res.x.tolist(),
            "X_before": X.tolist(),
            "X_proposed": X_prop.tolist(),
            "X_accepted": X_acc.tolist(),
            "cost_before": cost_before,
            "cost_after": cost_after,
            "raw_rms_before": float(np.sqrt(np.mean(r_before ** 2))),
            "raw_med_before": float(np.median(np.abs(r_before))),
            "raw_rms_after": float(np.sqrt(np.mean(r_after ** 2))),
            "raw_med_after": float(np.median(np.abs(r_after))),
            "w_rms_before": float(np.sqrt(np.sum(w_sol_before * r_before ** 2) / max(np.sum(w_sol_before), 1e-12))),
            "w_rms_after": float(np.sqrt(np.sum(w_sol_after * r_after ** 2) / max(np.sum(w_sol_after), 1e-12))),
            "n_total": n_total,
            "n_groups": n_groups,
            "n_uniq_win_pid": n_uniq_pid,
            "n_uniq_pid_global": n_uniq_pid_global,
            "n_uniq_win_plane": n_uniq_plane,
            "n_uniq_voxel": n_uniq_voxel,
            "m3_bef": corr["m3_bef"], "m3_aft": corr["m3_aft"], "m3_rem": corr["m3_rem"],
            "eigvals_htt": eigvals.tolist(),
            "vec_tt": eigvecs.tolist(),
            "eigvals_ht_marg": eig_tm.tolist(),
            "vec_tm": vec_tm_info.tolist(),
            "eigvals_hrr": eig_rr.tolist(),
            "vec_rr": vec_rr_info.tolist(),
            "obs_mask": obs_mask.tolist(),
            "obs_dim": obs_dim,
            "t_deg": bool(t_deg),
            "schur_deg": bool(schur_deg),
            "is_degenerate": bool(is_degenerate),
            "used_6dof": bool(use_6dof),
            "cond_htt": float(info["cond_tt"]),
            "cond_ht_marg": float(info["cond_tm"]),
            "gt_rematch_n_total": int(gt_corr["n_total"]),
            "gt_rematch_n_groups": gr_groups,
        })

        p = f"it{it}_"
        for k in (
            "win_idx", "sfm_local_idx", "sfm_pid", "pln_local_idx", "pln_voxel_id",
            "P_c", "C_p", "N_p", "G_id", "pln_th", "pln_eigvals", "pln_n_pts", "pln_n_scans",
            "sfm_n", "sfm_has_n", "sfm_planarity", "sfm_l1", "sfm_track_len", "sfm_reproj_err",
            "sfm_triang_deg", "eucl_dist", "tang_dist", "m3_removed_rows",
        ):
            npz_data[p + k] = corr[k]
        npz_data[p + "r_before"] = r_before
        npz_data[p + "r_after"] = r_after
        npz_data[p + "r_gt"] = r_gt
        if gt_corr["n_total"] > 0:
            npz_data[p + "gt_rematch_P_c"] = gt_corr["P_c"]
            npz_data[p + "gt_rematch_C_p"] = gt_corr["C_p"]
            npz_data[p + "gt_rematch_N_p"] = gt_corr["N_p"]
            npz_data[p + "gt_rematch_G_id"] = gt_corr["G_id"]
            npz_data[p + "gt_rematch_r_gt"] = r_gt_rematch
        else:
            npz_data[p + "gt_rematch_r_gt"] = np.empty(0, dtype=np.float64)

        X = X_acc
        if not opt_ok:
            break

    return X, iter_meta, npz_data


def run_seq(seq: str, cache_dir: Path) -> dict:
    t0 = time.time()
    cmp_args = NS(
        archive="outputs/scale_glim64_all",
        kitti=KITTI, sfm=None, g16=None, g64=G64_PATTERN,
        only64=True, allow_clock_difference=True, lag=10,
    )
    d = cmp_he.inputs(cmp_args, seq)
    p64_raw = d.pairs["64"]
    n_frames = len(d.ids)
    max_k_cap = max(12, n_frames // 100)

    X0_nat = np.array(w.fit_full_trajectory(d.samples["64"], d.hs).to_dict()["T_camera_lidar"])
    X0_t0 = X0_nat.copy()
    X0_t0[:3, 3] = 0.0

    ref = estimate_reference_scale(p64_raw, lidar_min_baseline_m=0.5)
    assert ref.valid, f"s_ref failed on {seq}: {ref.failure_reason}"
    p64_metric = normalize_motion_pairs(p64_raw, ref.s_ref).pairs

    ev = estimate_pair_scales_mode(
        p64_metric, X0_t0, d.ss, mode="N3_METRIC_RELATIVE", s_ref=ref.s_ref, lidar_min_baseline_m=0.5
    )
    part, _ = exact_within_dp_partition_with_ev(
        p64_metric, ev, n_frames, d.ss, lag=10, max_k_cap=max_k_cap, use_eff_bic=True
    )
    groups = part.groups(p64_metric)
    mask = ev.valid & (groups >= 0)
    fit, _, _, _, _ = w.model(p64_metric, part, mask, mask, mask, X0_t0, ev, d.ss, d.hs)
    X_he = fit.T_camera_lidar
    alpha_k = np.asarray(fit.scales, dtype=np.float64)

    sfm_dir = Path(f"/home/myungw00/PROJECT/pycolmap/output_kitti{seq}_ov5/sparse/0")
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    triang_deg_map = _compute_triang_angles(norm_scene.tracks, norm_scene.images_2d)

    T_glim = load_glim_se3(Path(G64_PATTERN.format(seq=seq)).expanduser().resolve())
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"

    items = []
    for k, (a, b) in enumerate(part.intervals):
        n_win = max(1, int(round((b - a) / 150.0)))
        edges = np.linspace(a, b, n_win + 1).round().astype(int)
        for j in range(n_win):
            sa, sb = int(edges[j]), int(edges[j + 1])
            smid = (sa + sb) // 2
            it = extract_window_with_meta(
                k, max(sa, smid - 40), min(sb, smid + 41), float(alpha_k[k]), d, T_glim,
                lidar_dir, norm_scene.images_2d, norm_scene.tracks, triang_deg_map,
            )
            if it is not None:
                items.append(it)
    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals_with_planarity(items)

    # 1. Regression check against UNMODIFIED functions
    X_pre_orig, _ = estimate_ground_offset_prealign(X_he, items)
    X_c3_orig, c3_dg_orig = solve_p2plane_twostage_degguard(
        X_pre_orig, items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )

    # 2. Traced run
    X_pre_tr, gnd_diag = estimate_ground_offset_prealign_traced(X_he, items)
    X_c3_tr, iter_meta, npz_data = solve_p2plane_twostage_degguard_traced(
        X_pre_tr, items, d.xgt, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True, legacy_c3_fine_match=True
    )

    pre_diff = float(np.max(np.abs(X_pre_tr - X_pre_orig)))
    c3_diff = float(np.max(np.abs(X_c3_tr - X_c3_orig)))
    assert pre_diff < 1e-12, f"Seq {seq} GndPre regression mismatch: {pre_diff}"
    assert c3_diff < 1e-12, f"Seq {seq} C3 regression mismatch: {c3_diff}"

    ev_he = evaluate_camera_lidar(X_he, d.xgt)
    ev_pre = evaluate_camera_lidar(X_pre_tr, d.xgt)
    ev_c3 = evaluate_camera_lidar(X_c3_tr, d.xgt)
    c3_t_cm = float(ev_c3["translation_error_total_m"] * 100.0)
    assert abs(c3_t_cm - EXPECTED_C3_CM[seq]) <= 0.02, (
        f"Seq {seq} C3 {c3_t_cm:.2f}cm != expected {EXPECTED_C3_CM[seq]:.2f}cm (875c6b8)"
    )

    # Save per-window geometry for Figure 3
    npz_data["n_windows"] = np.array([len(items)], dtype=np.int64)
    for wi, it in enumerate(items):
        npz_data[f"win_{wi}_anchor_frame"] = np.array([it["anchor_frame"]], dtype=np.int64)
        npz_data[f"win_{wi}_sfm_c"] = it["sfm_c"]
        npz_data[f"win_{wi}_plane_c"] = it["plane_c"]
        npz_data[f"win_{wi}_plane_n"] = it["plane_n"]
        npz_data[f"win_{wi}_plane_grp"] = it["plane_grp"]
        raw_g = it.get("raw_g_xyz")
        if raw_g is not None and len(raw_g) > 0:
            step = max(1, len(raw_g) // 2500)
            npz_data[f"win_{wi}_raw_g_xyz"] = raw_g[::step]

    meta = {
        "seq": seq,
        "git_commit": get_git_commit(),
        "mode": "N3_METRIC_RELATIVE",
        "s_ref": float(ref.s_ref),
        "n_valid_pairs": int(np.sum(mask)),
        "K": len(part.intervals),
        "boundaries": [int(x) for x in part.boundaries],
        "n_windows": len(items),
        "X_gt": d.xgt.tolist(),
        "X_he": X_he.tolist(),
        "X_pre": X_pre_tr.tolist(),
        "X_c3": X_c3_tr.tolist(),
        "he_t_cm": round(float(ev_he["translation_error_total_m"] * 100.0), 4),
        "he_r_deg": round(float(ev_he["rotation_error_total_deg"]), 4),
        "pre_t_cm": round(float(ev_pre["translation_error_total_m"] * 100.0), 4),
        "pre_r_deg": round(float(ev_pre["rotation_error_total_deg"]), 4),
        "c3_t_cm": round(c3_t_cm, 4),
        "c3_r_deg": round(float(ev_c3["rotation_error_total_deg"]), 4),
        "c3_deg": bool(c3_dg_orig["degenerate"]),
        "c3_status": c3_dg_orig["status"],
        "regression": {
            "pre_max_abs_diff": pre_diff,
            "c3_max_abs_diff": c3_diff,
            "expected_c3_cm_875c6b8": EXPECTED_C3_CM[seq],
            "passed": True,
        },
        "gnd_pre": gnd_diag,
        "iters": iter_meta,
        "elapsed_s": round(time.time() - t0, 2),
    }
    np.savez_compressed(cache_dir / f"seq_{seq}_trace.npz", **npz_data)
    (cache_dir / f"seq_{seq}_meta.json").write_text(
        json.dumps(meta, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o))
    )

    print(
        f"[seq {seq}] PASS reg(pre={pre_diff:.1e}, c3={c3_diff:.1e}) | "
        f"HE={meta['he_t_cm']:6.2f} -> Pre={meta['pre_t_cm']:6.2f} (shift={gnd_diag.get('shift_cm',0):+6.2f}cm) "
        f"-> C3={meta['c3_t_cm']:6.2f}cm/{meta['c3_r_deg']:.3f}d (deg={meta['c3_deg']}) | {meta['elapsed_s']}s",
        flush=True,
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["01", "04", "06", "07"])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    for s in args.seqs:
        run_seq(s, cache_dir)
    print(f"All traces saved to {cache_dir}")


if __name__ == "__main__":
    main()
