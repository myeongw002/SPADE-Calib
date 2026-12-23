#!/usr/bin/env python3
"""SPADE-EXP-099 Agent A: Wall_X Structure & Support Analysis (read-only diagnosis).

Analyzes fixed Coarse_it0 Wall_X correspondences on KITTI Seq 04 (primary failure)
and Seq 06 (control) from the shared exp099 cache.

Does NOT modify any solver, threshold, DegGuard, DT, BIC, or src/spade_calib/ files.
Does NOT re-run BALM2 or PyCOLMAP.

Outputs (strictly):
  - results/wallx_structural_bias_20261223/wallx_landmark_details.csv
  - results/wallx_structural_bias_20261223/plane_support_analysis.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "scripts" / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp099_geometry import compute_2d_hull_support  # noqa: E402

CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp099_cache"
)
OUT_DIR = REPO_ROOT / "results" / "wallx_structural_bias_20261223"
OUT_LANDMARK_CSV = OUT_DIR / "wallx_landmark_details.csv"
OUT_PLANE_CSV = OUT_DIR / "plane_support_analysis.csv"

SEQS = ["04", "06"]
CAUCHY_SCALE_M = 0.10

# Physical plane clustering thresholds (within same window, transitive CC)
CLUSTER_NORM_DEG = 10.0
CLUSTER_OFFSET_M = 0.5
CLUSTER_CENTROID_M = 5.0


def orient_wallx_normal(N_p: np.ndarray, R_gt: np.ndarray) -> tuple[np.ndarray, bool]:
    """Shared normal orientation convention: ensure (R_gt @ N_p_oriented)[2] >= 0."""
    n_cam_gt = R_gt @ N_p
    if n_cam_gt[2] < 0.0:
        return -N_p.copy(), True
    return N_p.copy(), False


def orient_group_normal_for_context(N_p: np.ndarray, R_gt: np.ndarray, gid: int) -> np.ndarray:
    """Consistent normal orientation for Ground/Wall_X/Wall_Y context summary."""
    n_cam_gt = R_gt @ N_p
    if gid == 1:  # Wall_X: +Z_cam
        return -N_p if n_cam_gt[2] < 0.0 else N_p
    if gid == 0:  # Ground: +Z_lidar (upward)
        return -N_p if N_p[2] < 0.0 else N_p
    # Wall_Y: +X_cam
    return -N_p if n_cam_gt[0] < 0.0 else N_p


def compute_residual(P_c: np.ndarray, C_p: np.ndarray, N_p: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Point-to-plane residual r = N_p @ (R.T @ (P_c - t) - C_p)."""
    p_L = (R.T @ (P_c - t).T).T
    return np.einsum("ij,ij->i", N_p, p_L - C_p)


def residual_stats(vals: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {"n": 0}
    med = float(np.median(arr))
    mad = float(1.4826 * np.median(np.abs(arr - med)))
    mean = float(np.mean(arr))
    rmse = float(np.sqrt(np.mean(arr ** 2)))
    p10, p90 = [float(x) for x in np.percentile(arr, [10, 90])]
    pct_neg = float(100.0 * np.mean(arr < 0.0))
    pct_pos = float(100.0 * np.mean(arr > 0.0))
    if med < 0.0:
        pct_same = pct_neg
    elif med > 0.0:
        pct_same = pct_pos
    else:
        pct_same = float(100.0 * np.mean(arr == 0.0))
    return {
        "n": n,
        "median_cm": round(med * 100.0, 3),
        "mean_cm": round(mean * 100.0, 3),
        "mad_cm": round(mad * 100.0, 3),
        "rmse_cm": round(rmse * 100.0, 3),
        "p10_cm": round(p10 * 100.0, 3),
        "p90_cm": round(p90 * 100.0, 3),
        "pct_neg": round(pct_neg, 2),
        "pct_pos": round(pct_pos, 2),
        "pct_same_sign_as_med": round(pct_same, 2),
    }


def cluster_physical_planes(
    planes: list[dict[str, Any]],
    norm_deg_thresh: float = CLUSTER_NORM_DEG,
    offset_thresh: float = CLUSTER_OFFSET_M,
    dist_thresh: float = CLUSTER_CENTROID_M,
    same_window: bool = True,
) -> dict[tuple[int, int], int]:
    """Transitive connected components for physical plane clusters.

    Edge condition between plane i and plane j:
      - (if same_window) win_idx_i == win_idx_j
      - folded normal angle arccos(|n_i · n_j|) < norm_deg_thresh (deg)
      - max(|n_i · (c_i - c_j)|, |n_j · (c_i - c_j)|) < offset_thresh (m)
      - ||c_i - c_j|| < dist_thresh (m)
    """
    m = len(planes)
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(m):
        for j in range(i + 1, m):
            pi, pj = planes[i], planes[j]
            if same_window and pi["win_idx"] != pj["win_idx"]:
                continue
            ni = pi["N_p_oriented"]
            nj = pj["N_p_oriented"]
            ci = pi["C_p"]
            cj = pj["C_p"]
            ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(ni, nj)), 0.0, 1.0))))
            if ang >= norm_deg_thresh:
                continue
            diff = ci - cj
            off = max(abs(float(np.dot(ni, diff))), abs(float(np.dot(nj, diff))))
            if off >= offset_thresh:
                continue
            dist = float(np.linalg.norm(diff))
            if dist >= dist_thresh:
                continue
            union(i, j)

    root_to_cid: dict[int, int] = {}
    out: dict[tuple[int, int], int] = {}
    # Order clusters deterministically by (win_idx, pln_local_idx)
    order = sorted(range(m), key=lambda k: (planes[k]["win_idx"], planes[k]["pln_local_idx"]))
    for k in order:
        r = find(k)
        if r not in root_to_cid:
            root_to_cid[r] = len(root_to_cid)
        out[(planes[k]["win_idx"], planes[k]["pln_local_idx"])] = root_to_cid[r]
    return out


def safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if len(xv) < 3 or np.std(xv) < 1e-15 or np.std(yv) < 1e-15:
        return {"n": int(len(xv)), "spearman_rho": float("nan"), "spearman_p": float("nan"),
                "pearson_r": float("nan"), "pearson_p": float("nan")}
    sr = spearmanr(xv, yv)
    pr = pearsonr(xv, yv)
    return {
        "n": int(len(xv)),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
    }


def compute_local_forward_cam(
    anchor_fid: int,
    half_span: int,
    fid_to_idx: dict[int, int],
    col_R_cw_raw: np.ndarray,
    C_raw: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """Compute local forward motion direction transformed into anchor camera frame.

    Uses COLMAP raw poses between f_prev = anchor_fid - half_span and f_next = anchor_fid + half_span.
    """
    f_prev = anchor_fid - half_span
    f_next = anchor_fid + half_span
    if anchor_fid not in fid_to_idx or f_prev not in fid_to_idx or f_next not in fid_to_idx:
        return np.full(3, np.nan), f_prev, f_next
    v_w = C_raw[fid_to_idx[f_next]] - C_raw[fid_to_idx[f_prev]]
    v_c = col_R_cw_raw[fid_to_idx[anchor_fid]] @ v_w
    norm = float(np.linalg.norm(v_c))
    if norm < 1e-12:
        return np.full(3, np.nan), f_prev, f_next
    return v_c / norm, f_prev, f_next


def filter_plane_support(
    sup_pts: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    plane_th: float,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter raw BALM2-posed scan points around C_p to planar neighborhood."""
    if len(sup_pts) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
    diff = sup_pts - C_p[None, :]
    dists = np.linalg.norm(diff, axis=1)
    offs = diff @ N_p
    band = max(3.0 * float(plane_th), 0.12)
    mask = (np.abs(offs) <= band) & (dists <= radius_m)
    return sup_pts[mask], offs[mask]


def analyze_sequence(seq: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    npz_path = CACHE_DIR / f"seq_{seq}_exp099.npz"
    meta_path = CACHE_DIR / f"seq_{seq}_exp099.json"
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text())

    X_pre = d["X_pre"]
    X_gt = d["X_gt"]
    R_pre, t_pre = X_pre[:3, :3], X_pre[:3, 3]
    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]

    # Full-correspondence sanity & context residuals
    corr_G_id = d["corr_G_id"]
    corr_N_p = d["corr_N_p"]
    corr_C_p = d["corr_C_p"]
    corr_P_c = d["corr_P_c"]

    N_p_ctx = np.array(
        [orient_group_normal_for_context(corr_N_p[i], R_gt, int(corr_G_id[i])) for i in range(len(corr_G_id))],
        dtype=np.float64,
    )
    r_gndpre_all = compute_residual(corr_P_c, corr_C_p, N_p_ctx, R_pre, t_pre)
    r_gt_all = compute_residual(corr_P_c, corr_C_p, N_p_ctx, R_gt, t_gt)
    w_all = 1.0 / (1.0 + (r_gndpre_all / CAUCHY_SCALE_M) ** 2)
    J_tz_all = -((R_pre @ N_p_ctx.T).T[:, 2])
    g_tz_all = w_all * r_gndpre_all * J_tz_all

    # Sanity check against solver H_tt eigenvalues from cache JSON
    n_cam_pre_all = (R_pre @ N_p_ctx.T).T
    J_all = -n_cam_pre_all
    H_tt = (J_all * w_all[:, None]).T @ J_all
    eigs_htt = np.sort(np.linalg.eigvalsh(H_tt))
    ref_eigs = np.array(meta["reproduction"]["c0_eigvals_htt"], dtype=np.float64)
    eig_max_diff = float(np.max(np.abs(eigs_htt - ref_eigs)))

    # Group gradient summary
    group_summary = {}
    for gid, gname in [(0, "Ground"), (1, "Wall_X"), (2, "Wall_Y")]:
        m = corr_G_id == gid
        group_summary[gname] = {
            "n_corr": int(np.sum(m)),
            "g_tz_sum": round(float(np.sum(g_tz_all[m])), 4),
            "g_tz_abs_sum": round(float(np.sum(np.abs(g_tz_all[m]))), 4),
            "H_tt_zz": round(float(np.sum(w_all[m] * J_tz_all[m] ** 2)), 4),
            "r_gt_stats": residual_stats(r_gt_all[m]),
            "r_gndpre_stats": residual_stats(r_gndpre_all[m]),
        }

    # Wall_X subset
    wx_idxs = np.where(corr_G_id == 1)[0]
    n_wx = len(wx_idxs)

    # Raw COLMAP camera centers & frame index map
    col_fids = d["col_fids"]
    col_R_cw_raw = d["col_R_cw_raw"]
    col_t_cw_raw = d["col_t_cw_raw"]
    fid_to_idx = {int(f): i for i, f in enumerate(col_fids)}
    C_raw_all = -np.einsum("nji,nj->ni", col_R_cw_raw, col_t_cw_raw)

    # Group obs by pid for fast lookup
    obs_pid = d["obs_pid"]
    obs_fid = d["obs_fid"]
    pid_to_obs_idx: dict[int, np.ndarray] = {}
    order_obs = np.argsort(obs_pid, kind="mergesort")
    sorted_pids = obs_pid[order_obs]
    uniq_pids, starts, counts = np.unique(sorted_pids, return_index=True, return_counts=True)
    for pid, st, cnt in zip(uniq_pids, starts, counts):
        pid_to_obs_idx[int(pid)] = order_obs[st : st + cnt]

    # Collect unique Wall_X planes for clustering
    uniq_plane_keys = sorted(
        set((int(d["corr_win_idx"][ci]), int(d["corr_pln_local_idx"][ci])) for ci in wx_idxs)
    )
    plane_info_list: list[dict[str, Any]] = []
    plane_key_to_info: dict[tuple[int, int], dict[str, Any]] = {}
    for wi, pi in uniq_plane_keys:
        mask_p = wx_idxs[
            (d["corr_win_idx"][wx_idxs] == wi) & (d["corr_pln_local_idx"][wx_idxs] == pi)
        ]
        ci0 = int(mask_p[0])
        N_raw = corr_N_p[ci0]
        N_ori, flipped = orient_wallx_normal(N_raw, R_gt)
        C_p = corr_C_p[ci0].copy()
        info = {
            "win_idx": wi,
            "pln_local_idx": pi,
            "pln_voxel_id": int(d["corr_pln_voxel_id"][ci0]),
            "anchor_frame": int(d["corr_anchor_frame"][ci0]),
            "N_p_raw": N_raw.copy(),
            "N_p_oriented": N_ori,
            "normal_flipped": flipped,
            "C_p": C_p,
            "plane_th": float(d["corr_pln_th"][ci0]),
            "plane_planarity": float(d["corr_pln_planarity"][ci0]),
            "plane_n_pts": int(d["corr_pln_n_pts"][ci0]),
            "plane_n_scans": int(d["corr_pln_n_scans"][ci0]),
            "corr_idxs": mask_p,
        }
        plane_info_list.append(info)
        plane_key_to_info[(wi, pi)] = info

    # Cluster physical planes (within-window and cross-window sensitivity)
    key_to_cluster = cluster_physical_planes(plane_info_list, same_window=True)
    key_to_cluster_xwin = cluster_physical_planes(plane_info_list, same_window=False)

    # Precompute local forward motion direction in anchor camera frame for each anchor
    anchor_fwd_1: dict[int, tuple[np.ndarray, int, int]] = {}
    anchor_fwd_5: dict[int, tuple[np.ndarray, int, int]] = {}
    for af in sorted(set(int(d["corr_anchor_frame"][ci]) for ci in wx_idxs)):
        anchor_fwd_1[af] = compute_local_forward_cam(af, 1, fid_to_idx, col_R_cw_raw, C_raw_all)
        anchor_fwd_5[af] = compute_local_forward_cam(af, 5, fid_to_idx, col_R_cw_raw, C_raw_all)

    # Build per-landmark rows + per-plane support analysis
    landmark_rows: list[dict[str, Any]] = []
    plane_rows: list[dict[str, Any]] = []

    # Cache per-plane hull results for r<=2.0 and r<=2.5
    corr_hull_20: dict[int, dict[str, Any]] = {}
    corr_hull_25: dict[int, dict[str, Any]] = {}

    for pinfo in plane_info_list:
        wi, pi = pinfo["win_idx"], pinfo["pln_local_idx"]
        cid = key_to_cluster[(wi, pi)]
        cid_xwin = key_to_cluster_xwin[(wi, pi)]
        sup_key = f"sup_w{wi}_p{pi}"
        sup_raw = d[sup_key].astype(np.float64)
        C_p = pinfo["C_p"]
        N_ori = pinfo["N_p_oriented"]
        pth = pinfo["plane_th"]

        mask_p = pinfo["corr_idxs"]
        P_c_p = corr_P_c[mask_p]
        P_L_gt_p = (R_gt.T @ (P_c_p - t_gt).T).T

        # Primary: radius <= 2.0 m (matching BALM2 voxel_size=2.0 m)
        sup_20, offs_20 = filter_plane_support(sup_raw, C_p, N_ori, pth, 2.0)
        hull_20 = compute_2d_hull_support(sup_20, P_L_gt_p, C_p, N_ori)
        # Sensitivity: radius <= 2.5 m
        sup_25, offs_25 = filter_plane_support(sup_raw, C_p, N_ori, pth, 2.5)
        hull_25 = compute_2d_hull_support(sup_25, P_L_gt_p, C_p, N_ori)

        # Plane residual/gradient stats
        r_gt_p = compute_residual(P_c_p, np.repeat(C_p[None, :], len(mask_p), axis=0),
                                  np.repeat(N_ori[None, :], len(mask_p), axis=0), R_gt, t_gt)
        r_pre_p = compute_residual(P_c_p, np.repeat(C_p[None, :], len(mask_p), axis=0),
                                   np.repeat(N_ori[None, :], len(mask_p), axis=0), R_pre, t_pre)
        w_p = 1.0 / (1.0 + (r_pre_p / CAUCHY_SCALE_M) ** 2)
        J_tz_p = float(-(R_pre @ N_ori)[2])
        g_tz_p = w_p * r_pre_p * J_tz_p

        for j, ci in enumerate(mask_p):
            corr_hull_20[int(ci)] = {
                "n_support": hull_20["n_support"],
                "area_m2": hull_20["area_m2"],
                "extent_u": hull_20["extent_u"],
                "extent_v": hull_20["extent_v"],
                "dist_centroid_2d": float(hull_20["dist_centroid_2d"][j]),
                "inside_hull": bool(hull_20["inside_hull"][j]),
                "dist_to_hull_2d": float(hull_20["dist_to_hull_2d"][j]),
            }
            corr_hull_25[int(ci)] = {
                "n_support": hull_25["n_support"],
                "area_m2": hull_25["area_m2"],
                "inside_hull": bool(hull_25["inside_hull"][j]),
                "dist_to_hull_2d": float(hull_25["dist_to_hull_2d"][j]),
            }

        # Support extents along LiDAR axes (r <= 2.0 m)
        if len(sup_20) > 0:
            sup_ext_x = float(np.ptp(sup_20[:, 0]))
            sup_ext_y = float(np.ptp(sup_20[:, 1]))
            sup_ext_z = float(np.ptp(sup_20[:, 2]))
            sup_th_std = float(np.std(offs_20))
            sup_th_mad = float(1.4826 * np.median(np.abs(offs_20 - np.median(offs_20))))
            sup_th_ptp = float(np.ptp(offs_20))
        else:
            sup_ext_x = sup_ext_y = sup_ext_z = float("nan")
            sup_th_std = sup_th_mad = sup_th_ptp = float("nan")

        # Also check query LiDAR Z range & camera Z range
        pids_p = d["corr_sfm_pid"][mask_p]
        n_inside = int(np.sum(hull_20["inside_hull"]))
        n_outside = int(len(mask_p) - n_inside)
        n_inside_25 = int(np.sum(hull_25["inside_hull"]))
        n_outside_25 = int(len(mask_p) - n_inside_25)

        dist_hull_arr = np.asarray(hull_20["dist_to_hull_2d"], dtype=np.float64)
        med_d_hull = float(np.nanmedian(dist_hull_arr)) if np.any(np.isfinite(dist_hull_arr)) else float("nan")

        plane_rows.append({
            "seq": seq,
            "win_idx": wi,
            "pln_local_idx": pi,
            "pln_voxel_id": pinfo["pln_voxel_id"],
            "anchor_frame": pinfo["anchor_frame"],
            "phys_cluster_id": cid,
            "phys_cluster_xwin_id": cid_xwin,
            "normal_flipped": pinfo["normal_flipped"],
            "n_corr": int(len(mask_p)),
            "n_uniq_pid": int(len(np.unique(pids_p))),
            "n_support_raw_25": int(len(sup_raw)),
            "n_support": int(hull_20["n_support"]),
            "n_support_25": int(hull_25["n_support"]),
            "area_m2": round(float(hull_20["area_m2"]), 4),
            "area_m2_25": round(float(hull_25["area_m2"]), 4),
            "extent_u": round(float(hull_20["extent_u"]), 4),
            "extent_v": round(float(hull_20["extent_v"]), 4),
            "sup_extent_lx": round(sup_ext_x, 4),
            "sup_extent_ly": round(sup_ext_y, 4),
            "sup_extent_lz": round(sup_ext_z, 4),
            "sup_off_std_m": round(sup_th_std, 5),
            "sup_off_mad_m": round(sup_th_mad, 5),
            "sup_off_ptp_m": round(sup_th_ptp, 5),
            "n_inside": n_inside,
            "n_outside": n_outside,
            "n_inside_25": n_inside_25,
            "n_outside_25": n_outside_25,
            "med_r_gt_cm": round(float(np.median(r_gt_p) * 100.0), 3),
            "mean_r_gt_cm": round(float(np.mean(r_gt_p) * 100.0), 3),
            "med_abs_r_gt_cm": round(float(np.median(np.abs(r_gt_p)) * 100.0), 3),
            "med_r_gndpre_cm": round(float(np.median(r_pre_p) * 100.0), 3),
            "med_dist_to_hull_m": round(med_d_hull, 4),
            "med_dist_centroid_2d_m": round(float(np.median(hull_20["dist_centroid_2d"])), 4),
            "med_Z_c_m": round(float(np.median(P_c_p[:, 2])), 3),
            "centroid_l_x": round(float(C_p[0]), 4),
            "centroid_l_y": round(float(C_p[1]), 4),
            "centroid_l_z": round(float(C_p[2]), 4),
            "normal_l_x": round(float(N_ori[0]), 5),
            "normal_l_y": round(float(N_ori[1]), 5),
            "normal_l_z": round(float(N_ori[2]), 5),
            "plane_th": round(float(pth), 5),
            "plane_planarity": round(pinfo["plane_planarity"], 5),
            "plane_n_pts": pinfo["plane_n_pts"],
            "plane_n_scans": pinfo["plane_n_scans"],
            "J_tz_gndpre": round(J_tz_p, 5),
            "w_mean_gndpre": round(float(np.mean(w_p)), 5),
            "z_grad_sum": round(float(np.sum(g_tz_p)), 5),
            "z_grad_abs_sum": round(float(np.sum(np.abs(g_tz_p))), 5),
            "h_tz_sum": round(float(np.sum(w_p * J_tz_p ** 2)), 5),
        })

    # Per-correspondence rows
    for ci in wx_idxs:
        ci = int(ci)
        wi = int(d["corr_win_idx"][ci])
        pi = int(d["corr_pln_local_idx"][ci])
        af = int(d["corr_anchor_frame"][ci])
        pid = int(d["corr_sfm_pid"][ci])
        scale_used = float(d["corr_scale_used"][ci])

        C_p = corr_C_p[ci]
        N_raw = corr_N_p[ci]
        N_ori, flipped = orient_wallx_normal(N_raw, R_gt)
        P_c = corr_P_c[ci]

        p_L_pre = R_pre.T @ (P_c - t_pre)
        p_L_rgt_tpre = R_gt.T @ (P_c - t_pre)
        p_L_gt = R_gt.T @ (P_c - t_gt)

        r_pre = float(N_ori @ (p_L_pre - C_p))
        r_rgt_tpre = float(N_ori @ (p_L_rgt_tpre - C_p))
        r_gt = float(N_ori @ (p_L_gt - C_p))

        w_i = float(1.0 / (1.0 + (r_pre / CAUCHY_SCALE_M) ** 2))
        J_tz_i = float(-(R_pre @ N_ori)[2])
        g_tz_i = float(w_i * r_pre * J_tz_i)

        # Depth & range
        Z_c = float(P_c[2])
        range_m = float(np.linalg.norm(P_c))
        ray_c = P_c / max(range_m, 1e-12)

        # Viewing ray in LiDAR frame (direction vector from camera center to landmark)
        ray_l = R_gt.T @ ray_c
        ray_normal_ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(ray_l, N_ori)), 0.0, 1.0))))
        grazing_ang = float(90.0 - ray_normal_ang)

        # Epipole angles
        fwd_1, f1_prev, f1_next = anchor_fwd_1[af]
        fwd_5, f5_prev, f5_next = anchor_fwd_5[af]
        epi_1 = float(np.degrees(np.arccos(np.clip(np.dot(ray_c, fwd_1), -1.0, 1.0)))) if np.all(np.isfinite(fwd_1)) else float("nan")
        epi_5 = float(np.degrees(np.arccos(np.clip(np.dot(ray_c, fwd_5), -1.0, 1.0)))) if np.all(np.isfinite(fwd_5)) else float("nan")
        opt_ang = float(np.degrees(np.arccos(np.clip(ray_c[2], -1.0, 1.0))))

        # SfM normal vs LiDAR plane normal (corr_sfm_n is in anchor camera frame -> rotate via sfm_n @ R_gt)
        sfm_has_n = bool(d["corr_sfm_has_n"][ci])
        if sfm_has_n:
            sfm_n_c = d["corr_sfm_n"][ci]
            sfm_n_l = sfm_n_c @ R_gt
            n_norm = float(np.linalg.norm(sfm_n_l))
            if n_norm > 1e-12:
                sfm_n_l = sfm_n_l / n_norm
                sfm_n_plane_ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(sfm_n_l, N_ori)), 0.0, 1.0))))
            else:
                sfm_n_plane_ang = float("nan")
        else:
            sfm_n_plane_ang = float("nan")

        # Recomputed triangulation angle & effective metric baseline from raw COLMAP poses
        oidxs = pid_to_obs_idx.get(pid, np.empty(0, dtype=np.int64))
        n_obs = int(len(oidxs))
        if n_obs > 0:
            fids_obs = obs_fid[oidxs]
            uniq_fids_obs = np.unique(fids_obs)
            c_idxs = [fid_to_idx[int(f)] for f in fids_obs if int(f) in fid_to_idx]
            obs_fid_min = int(np.min(fids_obs))
            obs_fid_max = int(np.max(fids_obs))
            obs_to_anchor_min = int(obs_fid_min - af)
            obs_to_anchor_max = int(obs_fid_max - af)
            n_uniq_obs_fid = int(len(uniq_fids_obs))
            if len(c_idxs) >= 2:
                C_obs = C_raw_all[c_idxs]
                diff_c = C_obs[:, None, :] - C_obs[None, :, :]
                eff_baseline_m = float(np.max(np.linalg.norm(diff_c, axis=-1)) * scale_used)
                X_raw = d["corr_P_raw_world"][ci]
                V = X_raw[None, :] - C_obs
                vn = np.linalg.norm(V, axis=1, keepdims=True)
                ok_v = vn[:, 0] > 1e-12
                if int(np.sum(ok_v)) >= 2:
                    U = V[ok_v] / vn[ok_v]
                    dots = np.clip(U @ U.T, -1.0, 1.0)
                    max_triang_recomp = float(np.degrees(np.arccos(np.min(dots))))
                else:
                    max_triang_recomp = float("nan")
            else:
                eff_baseline_m = 0.0
                max_triang_recomp = float("nan")
        else:
            obs_fid_min = obs_fid_max = obs_to_anchor_min = obs_to_anchor_max = -999999
            n_uniq_obs_fid = 0
            eff_baseline_m = float("nan")
            max_triang_recomp = float("nan")

        h20 = corr_hull_20[ci]
        h25 = corr_hull_25[ci]

        landmark_rows.append({
            "seq": seq,
            "corr_idx": ci,
            "win_idx": wi,
            "seg_id": int(d["corr_seg_id"][ci]),
            "anchor_frame": af,
            "sfm_pid": pid,
            "pln_local_idx": pi,
            "pln_voxel_id": int(d["corr_pln_voxel_id"][ci]),
            "phys_cluster_id": key_to_cluster[(wi, pi)],
            "phys_cluster_xwin_id": key_to_cluster_xwin[(wi, pi)],
            "normal_flipped": flipped,
            "P_c_x": round(float(P_c[0]), 5),
            "P_c_y": round(float(P_c[1]), 5),
            "P_c_z": round(Z_c, 5),
            "P_L_gt_x": round(float(p_L_gt[0]), 5),
            "P_L_gt_y": round(float(p_L_gt[1]), 5),
            "P_L_gt_z": round(float(p_L_gt[2]), 5),
            "Z_c": round(Z_c, 5),
            "range_m": round(range_m, 5),
            "r_gndpre": round(r_pre, 6),
            "r_rgt_tpre": round(r_rgt_tpre, 6),
            "r_gt": round(r_gt, 6),
            "abs_r_gt": round(abs(r_gt), 6),
            "w_irl_gndpre": round(w_i, 6),
            "J_tz_gndpre": round(J_tz_i, 6),
            "g_tz_gndpre": round(g_tz_i, 6),
            "abs_g_tz_gndpre": round(abs(g_tz_i), 6),
            "track_len": int(d["corr_sfm_track_len"][ci]),
            "n_obs_in_cache": n_obs,
            "n_uniq_obs_fid": n_uniq_obs_fid,
            "obs_fid_min": obs_fid_min,
            "obs_fid_max": obs_fid_max,
            "obs_to_anchor_min": obs_to_anchor_min,
            "obs_to_anchor_max": obs_to_anchor_max,
            "max_triang_deg_cache": round(float(d["corr_sfm_triang_deg"][ci]), 5),
            "max_triang_deg_recomp": round(max_triang_recomp, 5),
            "eff_baseline_m": round(eff_baseline_m, 5),
            "epipole_angle_deg": round(epi_1, 5),
            "epipole_frames": f"{f1_prev}-{f1_next}",
            "epipole_angle_5_deg": round(epi_5, 5),
            "optical_axis_angle_deg": round(opt_ang, 5),
            "sfm_reproj_err_px": round(float(d["corr_sfm_reproj_err"][ci]), 5),
            "ray_normal_angle_deg": round(ray_normal_ang, 5),
            "grazing_angle_deg": round(grazing_ang, 5),
            "sfm_has_n": sfm_has_n,
            "sfm_n_plane_angle_deg": round(sfm_n_plane_ang, 5),
            "sfm_planarity": round(float(d["corr_sfm_planarity"][ci]), 5),
            "eucl_dist_m": round(float(d["corr_eucl_dist"][ci]), 5),
            "tang_dist_m": round(float(d["corr_tang_dist"][ci]), 5),
            "plane_th": round(float(d["corr_pln_th"][ci]), 5),
            "plane_planarity": round(float(d["corr_pln_planarity"][ci]), 5),
            "plane_n_pts": int(d["corr_pln_n_pts"][ci]),
            "plane_n_scans": int(d["corr_pln_n_scans"][ci]),
            "n_support_pts": h20["n_support"],
            "plane_area_m2": round(h20["area_m2"], 4),
            "plane_extent_u": round(h20["extent_u"], 4),
            "plane_extent_v": round(h20["extent_v"], 4),
            "dist_centroid_2d": round(h20["dist_centroid_2d"], 5),
            "inside_hull": h20["inside_hull"],
            "dist_to_hull_2d": round(h20["dist_to_hull_2d"], 5),
            "inside_hull_25": h25["inside_hull"],
            "dist_to_hull_2d_25": round(h25["dist_to_hull_2d"], 5),
        })

    # ---- Summaries ----
    # Part A-1 inventory
    uniq_pid_cnt = len(set(r["sfm_pid"] for r in landmark_rows))
    uniq_win_pid_cnt = len(set((r["win_idx"], r["sfm_pid"]) for r in landmark_rows))
    uniq_win_pln_cnt = len(uniq_plane_keys)
    uniq_vox_cnt = len(set(r["pln_voxel_id"] for r in landmark_rows))
    win_breakdown = {}
    for w_info in meta["windows"]:
        wi = int(w_info["win_idx"])
        rs = [r for r in landmark_rows if r["win_idx"] == wi]
        ps = [p for p in plane_rows if p["win_idx"] == wi]
        win_breakdown[f"w{wi}_af{w_info['anchor_frame']}"] = {
            "n_corr": len(rs),
            "n_uniq_pid": len(set(r["sfm_pid"] for r in rs)),
            "n_planes": len(ps),
            "n_clusters": len(set(p["phys_cluster_id"] for p in ps)),
        }

    # Physical cluster breakdown
    cluster_summary = []
    for cid in sorted(set(p["phys_cluster_id"] for p in plane_rows)):
        ps = [p for p in plane_rows if p["phys_cluster_id"] == cid]
        rs = [r for r in landmark_rows if r["phys_cluster_id"] == cid]
        r_gt_c = np.array([r["r_gt"] for r in rs], dtype=np.float64)
        cluster_summary.append({
            "phys_cluster_id": cid,
            "win_idx": ps[0]["win_idx"],
            "anchor_frame": ps[0]["anchor_frame"],
            "n_planes": len(ps),
            "n_corr": len(rs),
            "n_uniq_pid": len(set(r["sfm_pid"] for r in rs)),
            "med_r_gt_cm": round(float(np.median(r_gt_c) * 100.0), 3),
            "med_abs_r_gt_cm": round(float(np.median(np.abs(r_gt_c)) * 100.0), 3),
            "z_grad_sum": round(float(sum(r["g_tz_gndpre"] for r in rs)), 4),
            "centroid_l_mean": [round(float(np.mean([p[f"centroid_l_{ax}"] for p in ps])), 2) for ax in "xyz"],
            "normal_l_mean": [round(float(np.mean([p[f"normal_l_{ax}"] for p in ps])), 3) for ax in "xyz"],
            "n_inside": int(sum(r["inside_hull"] for r in rs)),
            "n_outside": int(sum(not r["inside_hull"] for r in rs)),
        })

    top5_largest_planes = sorted(plane_rows, key=lambda p: (-p["n_corr"], -p["plane_n_pts"]))[:5]
    top5_zgrad_planes = sorted(plane_rows, key=lambda p: -abs(p["z_grad_sum"]))[:5]
    top5_zgrad_landmarks = sorted(landmark_rows, key=lambda r: -abs(r["g_tz_gndpre"]))[:5]

    # Part A-2 residual summaries
    r_pre_arr = np.array([r["r_gndpre"] for r in landmark_rows], dtype=np.float64)
    r_rgt_tpre_arr = np.array([r["r_rgt_tpre"] for r in landmark_rows], dtype=np.float64)
    r_gt_arr = np.array([r["r_gt"] for r in landmark_rows], dtype=np.float64)

    # Unique pid (dedup: keep first occurrence if duplicates ever exist)
    seen_pid = set()
    uniq_idx = []
    for i, r in enumerate(landmark_rows):
        if r["sfm_pid"] not in seen_pid:
            seen_pid.add(r["sfm_pid"])
            uniq_idx.append(i)
    uniq_idx_arr = np.array(uniq_idx, dtype=np.int64)

    cl_med_pre = np.array([np.median([r["r_gndpre"] for r in landmark_rows if r["phys_cluster_id"] == c["phys_cluster_id"]]) for c in cluster_summary])
    cl_med_rgt_tpre = np.array([np.median([r["r_rgt_tpre"] for r in landmark_rows if r["phys_cluster_id"] == c["phys_cluster_id"]]) for c in cluster_summary])
    cl_med_gt = np.array([np.median([r["r_gt"] for r in landmark_rows if r["phys_cluster_id"] == c["phys_cluster_id"]]) for c in cluster_summary])

    # Part A-3 correlations
    feat_keys = [
        "Z_c", "range_m", "track_len", "n_obs_in_cache", "n_uniq_obs_fid",
        "max_triang_deg_cache", "max_triang_deg_recomp", "eff_baseline_m",
        "epipole_angle_deg", "epipole_angle_5_deg", "optical_axis_angle_deg",
        "sfm_reproj_err_px", "grazing_angle_deg", "ray_normal_angle_deg",
        "sfm_n_plane_angle_deg", "eucl_dist_m", "tang_dist_m",
        "dist_centroid_2d", "dist_to_hull_2d",
    ]
    corrs_signed = {}
    corrs_abs = {}
    for fk in feat_keys:
        xv = np.array([float(r[fk]) for r in landmark_rows], dtype=np.float64)
        corrs_signed[fk] = safe_corr(xv, r_gt_arr)
        corrs_abs[fk] = safe_corr(xv, np.abs(r_gt_arr))

    # Feature summary distributions
    feat_medians = {}
    for fk in feat_keys:
        xv = np.array([float(r[fk]) for r in landmark_rows], dtype=np.float64)
        xv = xv[np.isfinite(xv)]
        feat_medians[fk] = {
            "med": round(float(np.median(xv)), 3) if len(xv) else None,
            "p10": round(float(np.percentile(xv, 10)), 3) if len(xv) else None,
            "p90": round(float(np.percentile(xv, 90)), 3) if len(xv) else None,
        }

    # Part A-4 inside vs outside hull + dist_centroid_2d quartiles
    inside_20 = np.array([r["inside_hull"] for r in landmark_rows], dtype=bool)
    inside_25 = np.array([r["inside_hull_25"] for r in landmark_rows], dtype=bool)
    dc_arr = np.array([r["dist_centroid_2d"] for r in landmark_rows], dtype=np.float64)
    q_edges = np.quantile(dc_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    quartiles = {}
    for qi in range(4):
        if qi < 3:
            qm = (dc_arr >= q_edges[qi]) & (dc_arr < q_edges[qi + 1])
        else:
            qm = (dc_arr >= q_edges[qi]) & (dc_arr <= q_edges[qi + 1])
        quartiles[f"Q{qi+1}_[{q_edges[qi]:.2f},{q_edges[qi+1]:.2f}]m"] = {
            "n": int(np.sum(qm)),
            "signed_r_gt": residual_stats(r_gt_arr[qm]),
            "abs_r_gt_med_cm": round(float(np.median(np.abs(r_gt_arr[qm])) * 100.0), 3) if np.any(qm) else None,
            "pct_inside_20": round(float(100.0 * np.mean(inside_20[qm])), 1) if np.any(qm) else None,
        }

    # Quick anomaly checks
    n_obs_behind_anchor = sum(1 for r in landmark_rows if r["obs_fid_max"] < r["anchor_frame"])
    n_obs_ahead_anchor = sum(1 for r in landmark_rows if r["obs_fid_min"] > r["anchor_frame"])
    n_obs_dup_fid = sum(1 for r in landmark_rows if r["n_uniq_obs_fid"] < r["n_obs_in_cache"])
    tri_diffs = np.array([
        abs(r["max_triang_deg_recomp"] - r["max_triang_deg_cache"])
        for r in landmark_rows if np.isfinite(r["max_triang_deg_recomp"])
    ])

    summary = {
        "seq": seq,
        "htt_eig_max_diff_vs_cache": eig_max_diff,
        "htt_eigs": [round(float(x), 4) for x in eigs_htt],
        "group_summary": group_summary,
        "a1_inventory": {
            "wallx_total": n_wx,
            "uniq_pid": uniq_pid_cnt,
            "uniq_win_pid": uniq_win_pid_cnt,
            "uniq_win_plane": uniq_win_pln_cnt,
            "uniq_voxel_id": uniq_vox_cnt,
            "n_phys_clusters_within_win": len(cluster_summary),
            "n_phys_clusters_cross_win": len(set(p["phys_cluster_xwin_id"] for p in plane_rows)),
            "n_normal_flipped": int(sum(r["normal_flipped"] for r in landmark_rows)),
            "wallx_z_grad_sum": round(float(np.sum([r["g_tz_gndpre"] for r in landmark_rows])), 4),
            "wallx_z_grad_abs_sum": round(float(np.sum([abs(r["g_tz_gndpre"]) for r in landmark_rows])), 4),
            "win_breakdown": win_breakdown,
            "clusters": cluster_summary,
            "top5_largest_planes": [
                {k: p[k] for k in ["win_idx", "pln_local_idx", "pln_voxel_id", "phys_cluster_id",
                                   "n_corr", "n_uniq_pid", "plane_n_pts", "plane_planarity",
                                   "z_grad_sum", "med_r_gt_cm", "n_inside", "n_outside"]}
                for p in top5_largest_planes
            ],
            "top5_zgrad_planes": [
                {k: p[k] for k in ["win_idx", "pln_local_idx", "pln_voxel_id", "phys_cluster_id",
                                   "n_corr", "n_uniq_pid", "w_mean_gndpre", "J_tz_gndpre",
                                   "z_grad_sum", "z_grad_abs_sum", "med_r_gndpre_cm", "med_r_gt_cm"]}
                for p in top5_zgrad_planes
            ],
            "top5_zgrad_landmarks": [
                {k: r[k] for k in ["corr_idx", "win_idx", "pln_local_idx", "sfm_pid",
                                   "w_irl_gndpre", "J_tz_gndpre", "g_tz_gndpre", "r_gndpre", "r_gt", "Z_c"]}
                for r in top5_zgrad_landmarks
            ],
        },
        "a2_residuals": {
            "all_corr": {
                "r_gndpre": residual_stats(r_pre_arr),
                "r_rgt_tpre": residual_stats(r_rgt_tpre_arr),
                "r_gt": residual_stats(r_gt_arr),
            },
            "uniq_pid": {
                "r_gndpre": residual_stats(r_pre_arr[uniq_idx_arr]),
                "r_rgt_tpre": residual_stats(r_rgt_tpre_arr[uniq_idx_arr]),
                "r_gt": residual_stats(r_gt_arr[uniq_idx_arr]),
            },
            "cluster_medians": {
                "r_gndpre": residual_stats(cl_med_pre),
                "r_rgt_tpre": residual_stats(cl_med_rgt_tpre),
                "r_gt": residual_stats(cl_med_gt),
            },
        },
        "a3_feature_medians": feat_medians,
        "a3_corrs_signed_r_gt": corrs_signed,
        "a3_corrs_abs_r_gt": corrs_abs,
        "a4_support": {
            "r20_inside": {
                "signed": residual_stats(r_gt_arr[inside_20]),
                "abs_med_cm": round(float(np.median(np.abs(r_gt_arr[inside_20])) * 100.0), 3) if np.any(inside_20) else None,
            },
            "r20_outside": {
                "signed": residual_stats(r_gt_arr[~inside_20]),
                "abs_med_cm": round(float(np.median(np.abs(r_gt_arr[~inside_20])) * 100.0), 3) if np.any(~inside_20) else None,
            },
            "r25_inside": {
                "signed": residual_stats(r_gt_arr[inside_25]),
                "abs_med_cm": round(float(np.median(np.abs(r_gt_arr[inside_25])) * 100.0), 3) if np.any(inside_25) else None,
            },
            "r25_outside": {
                "signed": residual_stats(r_gt_arr[~inside_25]),
                "abs_med_cm": round(float(np.median(np.abs(r_gt_arr[~inside_25])) * 100.0), 3) if np.any(~inside_25) else None,
            },
            "dist_centroid_2d_quartiles": quartiles,
            "n_planes_area_gt0_r20": int(sum(1 for p in plane_rows if p["area_m2"] > 0.0)),
            "n_planes_total": len(plane_rows),
        },
        "anomalies": {
            "n_obs_strictly_behind_anchor": n_obs_behind_anchor,
            "n_obs_strictly_ahead_anchor": n_obs_ahead_anchor,
            "n_obs_with_dup_fid": n_obs_dup_fid,
            "n_triang_diff_gt_1e-3_deg": int(np.sum(tri_diffs > 1e-3)),
            "max_triang_diff_deg": round(float(np.max(tri_diffs)), 4) if len(tri_diffs) else 0.0,
        },
    }
    return landmark_rows, plane_rows, summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    all_landmark_rows: list[dict[str, Any]] = []
    all_plane_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for seq in SEQS:
        l_rows, p_rows, summ = analyze_sequence(seq)
        all_landmark_rows.extend(l_rows)
        all_plane_rows.extend(p_rows)
        summaries[seq] = summ

    write_csv(OUT_LANDMARK_CSV, all_landmark_rows)
    write_csv(OUT_PLANE_CSV, all_plane_rows)

    print(f"Wrote {len(all_landmark_rows)} rows -> {OUT_LANDMARK_CSV}")
    print(f"Wrote {len(all_plane_rows)} rows -> {OUT_PLANE_CSV}")
    print(json.dumps(summaries, indent=2, default=str))


if __name__ == "__main__":
    main()
