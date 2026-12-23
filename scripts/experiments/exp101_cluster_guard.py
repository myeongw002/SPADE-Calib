#!/usr/bin/env python3
"""SPADE-EXP-101: Cluster-Aware Surface Observability Guard (GT-free).

Implements:
  - GT-free plane grouping across all semantic labels (Ground, Wall_X, Wall_Y treated identically):
      * B0: Legacy D1 (no LOO guard)
      * B1 (voxel_loo): group ID = (win_idx, voxel_id)
      * B2 (cluster_loo): transitive connected components in GLIM64 world frame
                          using exact EXP-099 fixed thresholds (norm_deg < 10.0,
                          offset < 0.5 m, centroid_dist < 5.0 m) and unsigned folded
                          normal dot |n_i . n_j| (ZERO R_gt / GT dependency).
      * B3 (window_loo): group ID = win_idx
  - Exact per-group Hessian decomposition (H_tt, H_RR, H_Rt) and Leave-One-Cluster-Out
    directional observability guard with exact Schur complement removal S_{-c}.
  - Two-stage solver `solve_p2plane_cluster_degguard` preserving B0 bit-for-bit parity
    with `eval_c3_degguard_all11.solve_p2plane_twostage_degguard`.

Does NOT modify any existing default solver or threshold.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from eval_p1_ablation_all11 import pack_eval
from m3_ground_filter import filter_ground_correspondences

ALL_MODES = ("B0", "B1", "B2", "B3")
GROUP_NAMES = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}

# Exact EXP-099 fixed thresholds (DO NOT TUNE)
CLUSTER_NORM_DEG = 10.0
CLUSTER_OFFSET_M = 0.5
CLUSTER_CENTROID_M = 5.0

DEFAULT_F_SCALE = 0.10
DEFAULT_EIG_THRESH = 1.0
DEFAULT_ROT_EIG_THRESH = 10.0
DEFAULT_RCOND = 1e-9


def _sym3(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _cauchy_cost(r: np.ndarray, f_scale: float) -> float:
    f2 = f_scale * f_scale
    return float(0.5 * f2 * np.sum(np.log1p((r * r) / f2)))


def _lookup_pose(T_glim: np.ndarray | dict[int, np.ndarray] | None, anchor_frame: int) -> np.ndarray:
    if T_glim is None:
        return np.eye(4, dtype=np.float64)
    if isinstance(T_glim, dict):
        return np.asarray(T_glim[int(anchor_frame)], dtype=np.float64)
    return np.asarray(T_glim[int(anchor_frame)], dtype=np.float64)


def _transitive_plane_clusters(
    centroids: np.ndarray,
    normals: np.ndarray,
    win_idxs: np.ndarray,
    local_idxs: np.ndarray,
    *,
    norm_deg_thresh: float = CLUSTER_NORM_DEG,
    offset_thresh: float = CLUSTER_OFFSET_M,
    dist_thresh: float = CLUSTER_CENTROID_M,
    same_window: bool = False,
) -> np.ndarray:
    """GT-free transitive connected components using unsigned folded normal dot |n_i . n_j|.

    Edge condition between plane i and plane j:
      - (if same_window) win_idx_i == win_idx_j
      - arccos(clip(|n_i . n_j|, 0, 1)) < norm_deg_thresh (deg)
      - max(|n_i . (c_i - c_j)|, |n_j . (c_i - c_j)|) < offset_thresh (m)
      - ||c_i - c_j|| < dist_thresh (m)

    Uses cKDTree.query_pairs for exact fast candidate generation on large sequences.
    Cluster IDs are assigned deterministically in sorted (win_idx, local_idx) order.
    """
    m = len(centroids)
    if m == 0:
        return np.empty(0, dtype=np.int64)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    n_unit = normals / np.maximum(norms, 1e-12)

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

    # cKDTree.query_pairs uses <= dist_thresh; we verify strict < dist_thresh below
    tree = cKDTree(centroids)
    pairs = tree.query_pairs(r=dist_thresh, output_type="ndarray")
    if len(pairs) > 0:
        ii = pairs[:, 0]
        jj = pairs[:, 1]
        if same_window:
            same_m = win_idxs[ii] == win_idxs[jj]
            ii = ii[same_m]
            jj = jj[same_m]
        if len(ii) > 0:
            diff = centroids[ii] - centroids[jj]
            dist = np.linalg.norm(diff, axis=1)
            ok = dist < dist_thresh
            if np.any(ok):
                ii, jj, diff = ii[ok], jj[ok], diff[ok]
                # Strict angle < norm_deg_thresh  <=>  |n_i . n_j| > cos(norm_deg_thresh)
                abs_dot = np.abs(np.einsum("ij,ij->i", n_unit[ii], n_unit[jj]))
                ok_ang = np.degrees(np.arccos(np.clip(abs_dot, 0.0, 1.0))) < norm_deg_thresh
                if np.any(ok_ang):
                    ii, jj, diff = ii[ok_ang], jj[ok_ang], diff[ok_ang]
                    off_i = np.abs(np.einsum("ij,ij->i", n_unit[ii], diff))
                    off_j = np.abs(np.einsum("ij,ij->i", n_unit[jj], diff))
                    ok_off = np.maximum(off_i, off_j) < offset_thresh
                    for a, b in zip(ii[ok_off].tolist(), jj[ok_off].tolist()):
                        union(a, b)

    root_to_cid: dict[int, int] = {}
    out = np.empty(m, dtype=np.int64)
    order = sorted(range(m), key=lambda k: (int(win_idxs[k]), int(local_idxs[k])))
    for k in order:
        r = find(k)
        if r not in root_to_cid:
            root_to_cid[r] = len(root_to_cid)
        out[k] = root_to_cid[r]
    return out


def build_window_plane_groups(
    seg_items: list[dict],
    T_glim: np.ndarray | dict[int, np.ndarray] | None = None,
    *,
    norm_deg_thresh: float = CLUSTER_NORM_DEG,
    offset_thresh: float = CLUSTER_OFFSET_M,
    dist_thresh: float = CLUSTER_CENTROID_M,
) -> dict[str, Any]:
    """Pre-compute GT-free plane group IDs for B0/B1/B2/B3 across all windows.

    ALL planes (Ground, Wall_X, Wall_Y) are treated identically in clustering.
    Cross-window transform uses GLIM64 `T_glim[anchor_frame]` (T_world_lidar, 100% GT-free).
    Normal comparison uses unsigned folded dot |n_i . n_j| (ZERO R_gt dependency).
    """
    c_w_list: list[np.ndarray] = []
    n_w_list: list[np.ndarray] = []
    c_l_list: list[np.ndarray] = []
    n_l_list: list[np.ndarray] = []
    win_idx_list: list[np.ndarray] = []
    local_idx_list: list[np.ndarray] = []
    voxel_id_list: list[np.ndarray] = []
    grp_list: list[np.ndarray] = []
    anchor_list: list[int] = []
    window_slices: list[tuple[int, int]] = []
    cursor = 0

    for wi, item in enumerate(seg_items):
        c_l = np.asarray(item["plane_c"], dtype=np.float64)
        n_l = np.asarray(item["plane_n"], dtype=np.float64)
        g_p = np.asarray(item["plane_grp"], dtype=np.int64)
        m = len(c_l)
        window_slices.append((cursor, cursor + m))
        if m == 0:
            continue
        af = int(item.get("anchor_frame", 0))
        if "plane_voxel_id" in item and item["plane_voxel_id"] is not None:
            vids = np.asarray(item["plane_voxel_id"], dtype=np.int64)
        else:
            vids = np.arange(m, dtype=np.int64)

        T_wl = _lookup_pose(T_glim, af)
        R_wl, t_wl = T_wl[:3, :3], T_wl[:3, 3]
        c_w = c_l @ R_wl.T + t_wl
        n_w = n_l @ R_wl.T
        n_w = n_w / np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), 1e-12)

        c_l_list.append(c_l)
        n_l_list.append(n_l)
        c_w_list.append(c_w)
        n_w_list.append(n_w)
        win_idx_list.append(np.full(m, wi, dtype=np.int64))
        local_idx_list.append(np.arange(m, dtype=np.int64))
        voxel_id_list.append(vids)
        grp_list.append(g_p)
        anchor_list.extend([af] * m)
        cursor += m

    n_planes_total = cursor
    if n_planes_total == 0:
        empty_per_win = [np.empty(0, dtype=np.int64) for _ in seg_items]
        return {
            "mode_groups": {m: list(empty_per_win) for m in ALL_MODES},
            "within_win_cluster_ids": list(empty_per_win),
            "plane_records": [],
            "summary": {
                "gt_free": True,
                "uses_glim_world_transform": T_glim is not None,
                "cluster_thresholds": {
                    "norm_deg": norm_deg_thresh,
                    "offset_m": offset_thresh,
                    "centroid_m": dist_thresh,
                },
                "n_windows": len(seg_items),
                "n_planes_total": 0,
                "n_b1_voxel_groups": 0,
                "n_b2_xwin_clusters": 0,
                "n_b2_within_clusters": 0,
                "n_b3_window_groups": 0,
                "n_mixed_label_clusters_xwin": 0,
                "by_semantic_group": {},
            },
        }

    c_w_all = np.vstack(c_w_list)
    n_w_all = np.vstack(n_w_list)
    c_l_all = np.vstack(c_l_list)
    n_l_all = np.vstack(n_l_list)
    win_all = np.concatenate(win_idx_list)
    loc_all = np.concatenate(local_idx_list)
    vox_all = np.concatenate(voxel_id_list)
    grp_all = np.concatenate(grp_list)

    # B1: deterministic globally unique integer ID for (win_idx, voxel_id)
    b1_key_to_id: dict[tuple[int, int], int] = {}
    b1_all = np.empty(n_planes_total, dtype=np.int64)
    for k in range(n_planes_total):
        key = (int(win_all[k]), int(vox_all[k]))
        if key not in b1_key_to_id:
            b1_key_to_id[key] = len(b1_key_to_id)
        b1_all[k] = b1_key_to_id[key]

    # B2: GT-free cross-window clustering in GLIM64 world frame (ALL planes together)
    b2_xwin_all = _transitive_plane_clusters(
        c_w_all, n_w_all, win_all, loc_all,
        norm_deg_thresh=norm_deg_thresh,
        offset_thresh=offset_thresh,
        dist_thresh=dist_thresh,
        same_window=False,
    )
    # Diagnostic: within-window clustering in anchor LiDAR frame
    b2_within_all = _transitive_plane_clusters(
        c_l_all, n_l_all, win_all, loc_all,
        norm_deg_thresh=norm_deg_thresh,
        offset_thresh=offset_thresh,
        dist_thresh=dist_thresh,
        same_window=True,
    )

    # B3: window ID
    b3_all = win_all.copy()

    # Slice back per window
    b0_per_win = [np.zeros(b - a, dtype=np.int64) for a, b in window_slices]
    b1_per_win = [b1_all[a:b].copy() for a, b in window_slices]
    b2_per_win = [b2_xwin_all[a:b].copy() for a, b in window_slices]
    b2_win_per_win = [b2_within_all[a:b].copy() for a, b in window_slices]
    b3_per_win = [b3_all[a:b].copy() for a, b in window_slices]

    # Diagnostic inventory per plane
    plane_records: list[dict[str, Any]] = []
    for k in range(n_planes_total):
        wi = int(win_all[k])
        li = int(loc_all[k])
        it = seg_items[wi]
        npts = int(it["plane_n_points"][li]) if "plane_n_points" in it else -1
        nsc = int(it["plane_n_scans"][li]) if "plane_n_scans" in it else -1
        pth = float(it["plane_th"][li]) if "plane_th" in it else float("nan")
        gid = int(grp_all[k])
        plane_records.append({
            "win_idx": wi,
            "pln_local_idx": li,
            "anchor_frame": int(anchor_list[k]),
            "voxel_id": int(vox_all[k]),
            "plane_grp": gid,
            "group_name": GROUP_NAMES.get(gid, f"G{gid}"),
            "b1_group_id": int(b1_all[k]),
            "b2_xwin_cluster_id": int(b2_xwin_all[k]),
            "b2_within_cluster_id": int(b2_within_all[k]),
            "b3_window_id": int(b3_all[k]),
            "centroid_l_x": round(float(c_l_all[k, 0]), 4),
            "centroid_l_y": round(float(c_l_all[k, 1]), 4),
            "centroid_l_z": round(float(c_l_all[k, 2]), 4),
            "normal_l_x": round(float(n_l_all[k, 0]), 5),
            "normal_l_y": round(float(n_l_all[k, 1]), 5),
            "normal_l_z": round(float(n_l_all[k, 2]), 5),
            "centroid_w_x": round(float(c_w_all[k, 0]), 4),
            "centroid_w_y": round(float(c_w_all[k, 1]), 4),
            "centroid_w_z": round(float(c_w_all[k, 2]), 4),
            "normal_w_x": round(float(n_w_all[k, 0]), 5),
            "normal_w_y": round(float(n_w_all[k, 1]), 5),
            "normal_w_z": round(float(n_w_all[k, 2]), 5),
            "plane_th": round(pth, 5) if np.isfinite(pth) else float("nan"),
            "plane_n_points": npts,
            "plane_n_scans": nsc,
        })

    # Mixed-label cluster check (did Ground ever merge with Wall_X/Wall_Y?)
    cluster_labels: dict[int, set[int]] = {}
    for k in range(n_planes_total):
        cid = int(b2_xwin_all[k])
        cluster_labels.setdefault(cid, set()).add(int(grp_all[k]))
    n_mixed = sum(1 for s in cluster_labels.values() if len(s) > 1)
    n_mixed_gnd_wall = sum(1 for s in cluster_labels.values() if (0 in s) and ((1 in s) or (2 in s)))

    by_sem: dict[str, Any] = {}
    for gid, gname in GROUP_NAMES.items():
        m = grp_all == gid
        if not np.any(m):
            by_sem[gname] = {
                "n_planes": 0, "n_b1": 0, "n_b2_xwin": 0, "n_b2_within": 0,
                "largest_xwin_planes": 0, "largest_xwin_share": 0.0,
            }
            continue
        _, counts_xw = np.unique(b2_xwin_all[m], return_counts=True)
        largest = int(np.max(counts_xw))
        by_sem[gname] = {
            "n_planes": int(np.sum(m)),
            "n_b1": int(len(np.unique(b1_all[m]))),
            "n_b2_xwin": int(len(counts_xw)),
            "n_b2_within": int(len(np.unique(b2_within_all[m]))),
            "largest_xwin_planes": largest,
            "largest_xwin_share": round(float(largest / np.sum(m)), 4),
        }

    # Check if Ground merged into 1 giant cluster across the sequence
    gnd_info = by_sem.get("Ground", {})
    ground_merged_single = (gnd_info.get("n_planes", 0) > 1) and (gnd_info.get("n_b2_xwin", 0) == 1)

    return {
        "mode_groups": {
            "B0": b0_per_win,
            "B1": b1_per_win,
            "B2": b2_per_win,
            "B3": b3_per_win,
        },
        "within_win_cluster_ids": b2_win_per_win,
        "plane_records": plane_records,
        "summary": {
            "gt_free": True,
            "uses_glim_world_transform": T_glim is not None,
            "cluster_thresholds": {
                "norm_deg": norm_deg_thresh,
                "offset_m": offset_thresh,
                "centroid_m": dist_thresh,
            },
            "n_windows": len(seg_items),
            "n_planes_total": n_planes_total,
            "n_b1_voxel_groups": int(len(b1_key_to_id)),
            "n_b2_xwin_clusters": int(len(np.unique(b2_xwin_all))),
            "n_b2_within_clusters": int(len(np.unique(b2_within_all))),
            "n_b3_window_groups": int(len(np.unique(b3_all))),
            "n_mixed_label_clusters_xwin": int(n_mixed),
            "n_mixed_gnd_wall_clusters_xwin": int(n_mixed_gnd_wall),
            "ground_merged_single_cluster": bool(ground_merged_single),
            "by_semantic_group": by_sem,
        },
    }


def evaluate_cluster_observability(
    P_c: np.ndarray,
    C_p: np.ndarray,
    N_p: np.ndarray,
    G_group: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    c_scale: float = DEFAULT_F_SCALE,
    *,
    mode: str = "B2",
    eig_thresh: float = DEFAULT_EIG_THRESH,
    rot_eig_thresh: float = DEFAULT_ROT_EIG_THRESH,
    rcond: float = DEFAULT_RCOND,
    use_schur_target: bool = False,
    compute_schur_loo: bool | None = None,
) -> dict[str, Any]:
    """Compute exact per-group Hessian decomposition & Leave-One-Cluster-Out observability.

    Uses exact D1 Cauchy IRLS weight w_i = 1 / (1 + (r_i / c_scale)^2).
    For Schur complement LOO removal, ALWAYS recomputes:
        S_{-c} = H_tt_{-c} - H_Rt_{-c}^T pinv(H_RR_{-c}, rcond) H_Rt_{-c}
    NEVER subtracts S_c!
    """
    if mode not in ALL_MODES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {ALL_MODES}")
    if not np.isfinite(c_scale) or c_scale <= 0.0:
        raise ValueError(f"Invalid c_scale={c_scale}")

    P_c = np.asarray(P_c, dtype=np.float64)
    C_p = np.asarray(C_p, dtype=np.float64)
    N_p = np.asarray(N_p, dtype=np.float64)
    G_group = np.asarray(G_group, dtype=np.int64)
    R0 = np.asarray(R0, dtype=np.float64)
    t0 = np.asarray(t0, dtype=np.float64)

    q = P_c - t0
    pl0 = q @ R0
    r0 = np.einsum("ij,ij->i", pl0 - C_p, N_p)
    w_eff = 1.0 / (1.0 + (r0 / c_scale) ** 2)

    U_c = N_p @ R0.T
    J_R = -np.cross(q, U_c)
    J_t = -U_c

    H_tt = _sym3((U_c * w_eff[:, None]).T @ U_c)
    H_RR = _sym3((J_R * w_eff[:, None]).T @ J_R)
    H_Rt = (J_R * w_eff[:, None]).T @ J_t

    uniq_groups = np.unique(G_group)
    n_groups = int(len(uniq_groups))

    # Exact per-group information blocks (preserving additivity)
    H_tt_groups: list[np.ndarray] = []
    H_RR_groups: list[np.ndarray] = []
    H_Rt_groups: list[np.ndarray] = []
    group_counts: list[int] = []
    for gid in uniq_groups:
        m = G_group == gid
        group_counts.append(int(np.sum(m)))
        U_g = U_c[m]
        JR_g = J_R[m]
        Jt_g = J_t[m]
        w_g = w_eff[m]
        H_tt_groups.append(_sym3((U_g * w_g[:, None]).T @ U_g))
        H_RR_groups.append(_sym3((JR_g * w_g[:, None]).T @ JR_g))
        H_Rt_groups.append((JR_g * w_g[:, None]).T @ Jt_g)

    H_tt_sum = np.sum(H_tt_groups, axis=0) if n_groups > 0 else np.zeros((3, 3), dtype=np.float64)
    H_RR_sum = np.sum(H_RR_groups, axis=0) if n_groups > 0 else np.zeros((3, 3), dtype=np.float64)
    H_Rt_sum = np.sum(H_Rt_groups, axis=0) if n_groups > 0 else np.zeros((3, 3), dtype=np.float64)

    err_htt = float(np.linalg.norm(H_tt - H_tt_sum, ord="fro"))
    err_hrr = float(np.linalg.norm(H_RR - H_RR_sum, ord="fro"))
    err_hrt = float(np.linalg.norm(H_Rt - H_Rt_sum, ord="fro"))

    norm_htt = max(1.0, float(np.linalg.norm(H_tt, ord="fro")))
    norm_hrr = max(1.0, float(np.linalg.norm(H_RR, ord="fro")))
    norm_hrt = max(1.0, float(np.linalg.norm(H_Rt, ord="fro")))
    assert err_htt < max(1e-10, 1e-12 * norm_htt), f"H_tt additivity failed: {err_htt} (norm={norm_htt})"
    assert err_hrr < max(1e-10, 1e-12 * norm_hrr), f"H_RR additivity failed: {err_hrr} (norm={norm_hrr})"
    assert err_hrt < max(1e-10, 1e-12 * norm_hrt), f"H_Rt additivity failed: {err_hrt} (norm={norm_hrt})"

    # Full 6-DoF Schur complement S
    H_RR_pinv = np.linalg.pinv(H_RR, rcond=rcond)
    S = _sym3(H_tt - H_Rt.T @ H_RR_pinv @ H_Rt)

    eig_tt, vec_tt = np.linalg.eigh(H_tt)
    eig_tm, vec_tm = np.linalg.eigh(S)
    eig_rr, vec_rr = np.linalg.eigh(H_RR)

    rot_ok = bool(float(eig_rr[0]) >= rot_eig_thresh)
    schur_deg = bool((float(eig_tm[0]) < eig_thresh) or (not rot_ok))

    # Leave-one-out H_tt_minus_c
    H_tt_minus_list: list[np.ndarray] = []
    for c_idx in range(n_groups):
        if n_groups == 1:
            H_tt_minus_list.append(np.zeros((3, 3), dtype=np.float64))
        else:
            H_tt_minus_list.append(_sym3(H_tt - H_tt_groups[c_idx]))

    # Directional stats on H_tt eigenbasis (always computed)
    htt_dir_stats: list[dict[str, Any]] = []
    I_loo_htt = np.zeros(3, dtype=np.float64)
    for j in range(3):
        vj = vec_tt[:, j]
        lam_j = float(eig_tt[j])
        if n_groups == 0:
            I_loo_htt[j] = 0.0
            htt_dir_stats.append({
                "dir_idx": j, "eig_vec": vj.copy(), "lambda_j": lam_j,
                "I_total": 0.0, "I_loo": 0.0, "dominance": float("nan"),
                "N_eff": 0.0, "dominant_group": -1, "worst_loo_group": -1,
            })
            continue
        I_cj = np.array([float(vj @ H_tt_groups[c] @ vj) for c in range(n_groups)], dtype=np.float64)
        I_cj_pos = np.maximum(I_cj, 0.0)
        I_tot = float(np.sum(I_cj_pos))
        if I_tot > 1e-15:
            p_cj = I_cj_pos / I_tot
            dom = float(np.max(p_cj))
            neff = float(1.0 / max(float(np.sum(p_cj * p_cj)), 1e-15))
            dom_gid = int(uniq_groups[int(np.argmax(I_cj_pos))])
        else:
            dom = float("nan")
            neff = 0.0
            dom_gid = -1
        loo_vals = np.array([float(vj @ M @ vj) for M in H_tt_minus_list], dtype=np.float64)
        worst_idx = int(np.argmin(loo_vals))
        I_loo_htt[j] = float(loo_vals[worst_idx])
        htt_dir_stats.append({
            "dir_idx": j,
            "eig_vec": vj.copy(),
            "lambda_j": lam_j,
            "I_total": I_tot,
            "I_loo": float(loo_vals[worst_idx]),
            "dominance": dom,
            "N_eff": neff,
            "dominant_group": dom_gid,
            "worst_loo_group": int(uniq_groups[worst_idx]),
        })

    # Exact Schur LOO removal S_{-c} (computed when requested or when target is S)
    do_schur_loo = bool(use_schur_target if compute_schur_loo is None else compute_schur_loo)
    S_minus_list: list[np.ndarray] = []
    schur_dir_stats: list[dict[str, Any]] | None = None
    I_loo_s: np.ndarray | None = None
    if do_schur_loo:
        for c_idx in range(n_groups):
            if n_groups == 1:
                S_minus_list.append(np.zeros((3, 3), dtype=np.float64))
            else:
                H_tt_m = _sym3(H_tt - H_tt_groups[c_idx])
                H_RR_m = _sym3(H_RR - H_RR_groups[c_idx])
                H_Rt_m = H_Rt - H_Rt_groups[c_idx]
                H_RR_m_pinv = np.linalg.pinv(H_RR_m, rcond=rcond)
                S_minus_list.append(_sym3(H_tt_m - H_Rt_m.T @ H_RR_m_pinv @ H_Rt_m))

        I_loo_s = np.zeros(3, dtype=np.float64)
        schur_dir_stats = []
        for j in range(3):
            vj = vec_tm[:, j]
            lam_j = float(eig_tm[j])
            if n_groups == 0:
                I_loo_s[j] = 0.0
                schur_dir_stats.append({
                    "dir_idx": j, "eig_vec": vj.copy(), "lambda_j": lam_j,
                    "I_loo": 0.0, "max_delta_S_c": 0.0, "worst_loo_group": -1,
                    "dominant_delta_group": -1, "dominance_htt_on_v": float("nan"),
                    "N_eff_htt_on_v": 0.0, "dominant_htt_group": -1,
                })
                continue
            loo_vals = np.array([float(vj @ Sm @ vj) for Sm in S_minus_list], dtype=np.float64)
            worst_idx = int(np.argmin(loo_vals))
            I_loo_s[j] = float(loo_vals[worst_idx])

            # Marginal Schur contribution (explicitly NOT additive!)
            delta_S_c = np.maximum(0.0, lam_j - loo_vals)
            dom_s_idx = int(np.argmax(delta_S_c))

            # Exact additive H_tt shares projected onto Schur eigenvector v_j
            I_htt_c = np.maximum(np.array([float(vj @ Hg @ vj) for Hg in H_tt_groups], dtype=np.float64), 0.0)
            I_htt_tot = float(np.sum(I_htt_c))
            if I_htt_tot > 1e-15:
                p_htt = I_htt_c / I_htt_tot
                dom_htt = float(np.max(p_htt))
                neff_htt = float(1.0 / max(float(np.sum(p_htt * p_htt)), 1e-15))
                dom_htt_gid = int(uniq_groups[int(np.argmax(I_htt_c))])
            else:
                dom_htt = float("nan")
                neff_htt = 0.0
                dom_htt_gid = -1

            schur_dir_stats.append({
                "dir_idx": j,
                "eig_vec": vj.copy(),
                "lambda_j": lam_j,
                "I_loo": float(loo_vals[worst_idx]),
                "max_delta_S_c": float(delta_S_c[dom_s_idx]),
                "worst_loo_group": int(uniq_groups[worst_idx]),
                "dominant_delta_group": int(uniq_groups[dom_s_idx]),
                "dominance_htt_on_v": dom_htt,
                "N_eff_htt_on_v": neff_htt,
                "dominant_htt_group": dom_htt_gid,
            })

    # Active target matrix & retention rule
    if use_schur_target:
        assert I_loo_s is not None and schur_dir_stats is not None
        target_name = "S"
        target_eigs, target_vecs = eig_tm, vec_tm
        target_minus_list = S_minus_list
        target_I_loo = I_loo_s
        target_dir_stats = schur_dir_stats
    else:
        target_name = "H_tt"
        target_eigs, target_vecs = eig_tt, vec_tt
        target_minus_list = H_tt_minus_list
        target_I_loo = I_loo_htt
        target_dir_stats = htt_dir_stats

    obs_mask_d1 = eig_tt >= eig_thresh
    obs_dim_d1 = int(np.sum(obs_mask_d1))
    obs_mask_htt_loo = (eig_tt >= eig_thresh) & (I_loo_htt >= eig_thresh)
    obs_dim_htt_loo = int(np.sum(obs_mask_htt_loo))

    if mode == "B0":
        obs_mask = target_eigs >= eig_thresh
    else:
        obs_mask = (target_eigs >= eig_thresh) & (target_I_loo >= eig_thresh)
    obs_dim = int(np.sum(obs_mask))

    V_obs = target_vecs[:, obs_mask]
    if obs_dim > 0:
        orth_err_vobs = float(np.max(np.abs(V_obs.T @ V_obs - np.eye(obs_dim))))
        sub_eigs = [
            float(np.linalg.eigvalsh(_sym3(V_obs.T @ M @ V_obs))[0])
            for M in target_minus_list
        ]
        subspace_min_loo = float(min(sub_eigs)) if sub_eigs else float("nan")
        subspace_worst_group = int(uniq_groups[int(np.argmin(sub_eigs))]) if sub_eigs else -1
    else:
        orth_err_vobs = 0.0
        subspace_min_loo = float("nan")
        subspace_worst_group = -1

    return {
        "mode": mode,
        "target_name": target_name,
        "U_c": U_c,
        "w_eff": w_eff,
        "r0": r0,
        "H_tt": H_tt,
        "H_RR": H_RR,
        "H_Rt": H_Rt,
        "S": S,
        "eig_tt": eig_tt,
        "vec_tt": vec_tt,
        "eig_tm": eig_tm,
        "vec_tm": vec_tm,
        "eig_rr": eig_rr,
        "vec_rr": vec_rr,
        "rot_ok": rot_ok,
        "schur_deg": schur_deg,
        "unique_groups": uniq_groups,
        "group_counts": group_counts,
        "n_groups": n_groups,
        "H_tt_groups": H_tt_groups,
        "H_RR_groups": H_RR_groups,
        "H_Rt_groups": H_Rt_groups,
        "H_tt_minus_list": H_tt_minus_list,
        "S_minus_list": S_minus_list,
        "additivity_err_htt": err_htt,
        "additivity_err_hrr": err_hrr,
        "additivity_err_hrt": err_hrt,
        "target_eigs": target_eigs,
        "target_vecs": target_vecs,
        "target_I_loo": target_I_loo,
        "I_loo_htt": I_loo_htt,
        "I_loo_s": I_loo_s,
        "htt_dir_stats": htt_dir_stats,
        "schur_dir_stats": schur_dir_stats,
        "target_dir_stats": target_dir_stats,
        "obs_mask": obs_mask,
        "obs_dim": obs_dim,
        "obs_dim_d1": obs_dim_d1,
        "obs_dim_htt_loo": obs_dim_htt_loo,
        "V_obs": V_obs,
        "orth_err_vobs": orth_err_vobs,
        "subspace_min_loo": subspace_min_loo,
        "subspace_worst_group": subspace_worst_group,
    }


def _build_dir_info_rows(
    mode: str,
    it: int,
    stage: str,
    info: dict[str, Any],
    eig_thresh: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Always log H_tt directions
    for d in info["htt_dir_stats"]:
        j = int(d["dir_idx"])
        vj = d["eig_vec"]
        retained_target = bool(info["obs_mask"][j]) if info["target_name"] == "H_tt" else None
        retained_htt_loo = bool((d["lambda_j"] >= eig_thresh) and (d["I_loo"] >= eig_thresh))
        rows.append({
            "mode": mode,
            "iter": it,
            "stage": stage,
            "matrix": "H_tt",
            "is_active_target": info["target_name"] == "H_tt",
            "dir_idx": j,
            "n_groups": info["n_groups"],
            "vec_x": round(float(vj[0]), 5),
            "vec_y": round(float(vj[1]), 5),
            "vec_z": round(float(vj[2]), 5),
            "lambda_j": round(float(d["lambda_j"]), 6),
            "I_loo_j": round(float(d["I_loo"]), 6),
            "delta_S_c_max": float("nan"),
            "dominance_htt": round(float(d["dominance"]), 5) if np.isfinite(d["dominance"]) else float("nan"),
            "N_eff_htt": round(float(d["N_eff"]), 4),
            "dominant_group": int(d["dominant_group"]),
            "worst_loo_group": int(d["worst_loo_group"]),
            "retained_active": retained_target,
            "retained_d1": bool(d["lambda_j"] >= eig_thresh),
            "retained_loo": retained_htt_loo,
            "subspace_min_loo": round(float(info["subspace_min_loo"]), 6) if np.isfinite(info["subspace_min_loo"]) else float("nan"),
            "rot_ok": bool(info["rot_ok"]),
            "hrr_eig0": round(float(info["eig_rr"][0]), 4),
        })
    # Log Schur S directions whenever computed
    if info["schur_dir_stats"] is not None:
        for d in info["schur_dir_stats"]:
            j = int(d["dir_idx"])
            vj = d["eig_vec"]
            retained_target = bool(info["obs_mask"][j]) if info["target_name"] == "S" else None
            retained_s_loo = bool((d["lambda_j"] >= eig_thresh) and (d["I_loo"] >= eig_thresh))
            rows.append({
                "mode": mode,
                "iter": it,
                "stage": stage,
                "matrix": "S",
                "is_active_target": info["target_name"] == "S",
                "dir_idx": j,
                "n_groups": info["n_groups"],
                "vec_x": round(float(vj[0]), 5),
                "vec_y": round(float(vj[1]), 5),
                "vec_z": round(float(vj[2]), 5),
                "lambda_j": round(float(d["lambda_j"]), 6),
                "I_loo_j": round(float(d["I_loo"]), 6),
                "delta_S_c_max": round(float(d["max_delta_S_c"]), 6),
                "dominance_htt": round(float(d["dominance_htt_on_v"]), 5) if np.isfinite(d["dominance_htt_on_v"]) else float("nan"),
                "N_eff_htt": round(float(d["N_eff_htt_on_v"]), 4),
                "dominant_group": int(d["dominant_htt_group"]),
                "worst_loo_group": int(d["worst_loo_group"]),
                "retained_active": retained_target,
                "retained_d1": bool(d["lambda_j"] >= eig_thresh),
                "retained_loo": retained_s_loo,
                "subspace_min_loo": round(float(info["subspace_min_loo"]), 6) if np.isfinite(info["subspace_min_loo"]) else float("nan"),
                "rot_ok": bool(info["rot_ok"]),
                "hrr_eig0": round(float(info["eig_rr"][0]), 4),
            })
    return rows


def solve_p2plane_cluster_degguard(
    X_init: np.ndarray,
    seg_items: list[dict],
    group_plan: dict[str, Any] | None = None,
    *,
    mode: str = "B0",
    X_gt: np.ndarray | None = None,
    normal_cos_thresh: float = 0.866,
    ray_cos_thresh: float = 0.174,
    f_scale: float = DEFAULT_F_SCALE,
    eig_thresh: float = DEFAULT_EIG_THRESH,
    rot_eig_thresh: float = DEFAULT_ROT_EIG_THRESH,
    use_schur_deg: bool = True,
    legacy_c3_fine_match: bool = True,
    coarse_wall_gate_m: float = 2.20,
    rcond: float = DEFAULT_RCOND,
    compute_schur_loo_diag: bool = True,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Two-stage Point-to-Plane solver with Cluster-Aware Leave-One-Group-Out DegGuard.

    For mode == 'B0', matches unmodified `solve_p2plane_twostage_degguard`
    (with `legacy_coarse_c_scale=False, use_schur_deg=True, legacy_c3_fine_match=True`)
    bit-for-bit.
    """
    if mode not in ALL_MODES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {ALL_MODES}")

    if group_plan is None:
        group_plan = build_window_plane_groups(seg_items, T_glim=None)
    plane_grp_ids_per_win = group_plan["mode_groups"][mode]

    X = X_init.copy()
    radii = [3.0, 2.2, 1.5, 1.2, 1.0, 0.9]
    max_perp_wall = [coarse_wall_gate_m, 1.20, 0.60, 0.40, 0.30, 0.25]
    max_perp_gnd = [1.50, 1.00, 0.40, 0.25, 0.18, 0.15]
    fine_start_it = 3

    iter_rows: list[dict[str, Any]] = []
    dir_rows: list[dict[str, Any]] = []
    last_diag: dict[str, Any] = {
        "status": "INSUFFICIENT_CORRESPONDENCES",
        "iteration": -1,
        "n_total": 0,
        "n_groups": [0, 0, 0],
        "obs_dim": 0,
        "degenerate": True,
        "used_6dof": False,
        "opt_success": False,
        "opt_status": None,
    }

    for it in range(len(radii)):
        rad = radii[it]
        mp_w = max_perp_wall[it]
        mp_g = max_perp_gnd[it]
        is_fine = it >= fine_start_it
        stage = f"{'Fine' if is_fine else 'Coarse'}_it{it}"
        use_m3 = is_fine

        T_lc = np.linalg.inv(X)
        R_lc, t_lc = T_lc[:3, :3], T_lc[:3, 3]
        R_cl = X[:3, :3]

        all_pc, all_c, all_n, all_grp, all_lg = [], [], [], [], []
        m3_rem_tot = 0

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

            c_m = item["plane_c"][sel_pln]
            n_m = item["plane_n"][sel_pln]
            g_m = item["plane_grp"][sel_pln]
            lg_m = plane_grp_ids_per_win[wi][sel_pln]
            pl_m = pl[sel_pts]
            perp = np.abs(np.einsum("ij,ij->i", pl_m - c_m, n_m))
            is_gnd = g_m == 0
            keep = np.where(is_gnd, perp <= mp_g, perp <= mp_w)

            if use_m3 and np.any(keep & is_gnd):
                keep, m3_st = filter_ground_correspondences(
                    pl_m, c_m, g_m, keep,
                    raw_g_tree2d=item.get("raw_g_tree2d"),
                    raw_g_xyz=item.get("raw_g_xyz"),
                    raw_obs_tree2d=item.get("raw_obs_tree2d"),
                    raw_obs_xyz=item.get("raw_obs_xyz"),
                )
                m3_rem_tot += int(m3_st["n_gnd_removed"])

            if np.any(keep):
                all_pc.append(pc[sel_pts[keep]])
                all_c.append(c_m[keep])
                all_n.append(n_m[keep])
                all_grp.append(g_m[keep])
                all_lg.append(lg_m[keep])

        n_total = int(sum(len(a) for a in all_pc))
        if n_total < 20:
            n_groups_sem = [int(np.sum(np.concatenate(all_grp) == g)) for g in range(3)] if all_grp else [0, 0, 0]
            e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
            iter_rows.append({
                "mode": mode, "iter": it, "stage": stage, "target_matrix": "",
                "c_scale": np.nan, "f_scale": f_scale, "n_total": n_total,
                "n_gnd": n_groups_sem[0], "n_wx": n_groups_sem[1], "n_wy": n_groups_sem[2],
                "n_loo_groups": 0, "status": "INSUFFICIENT_CORRESPONDENCES",
                "degenerate": True, "obs_dim": 0, "obs_dim_d1": 0, "obs_dim_htt_loo": 0,
                "opt_dof": 0, "used_6dof": False, "accepted": False,
                "reason": "insufficient_correspondences",
                "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
                "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
                "r_deg": e_acc["r_deg"], "m3_rem": m3_rem_tot,
            })
            last_diag = {
                "status": "INSUFFICIENT_CORRESPONDENCES", "iteration": it,
                "n_total": n_total, "n_groups": n_groups_sem, "obs_dim": 0,
                "degenerate": True, "used_6dof": False, "opt_success": False,
                "opt_status": None,
            }
            break

        P_c = np.vstack(all_pc)
        C_p = np.vstack(all_c)
        N_p = np.vstack(all_n)
        G_sem = np.concatenate(all_grp)
        G_loo = np.concatenate(all_lg)
        n_groups_sem = [int(np.sum(G_sem == g)) for g in range(3)]

        R0 = X[:3, :3].copy()
        t0 = X[:3, 3].copy()
        c_scale = f_scale

        # Pre-check rot_ok using total H_RR? Actually evaluate_cluster_observability computes both H_tt and S cleanly.
        # In B0, active target is always H_tt (matches D1).
        # In B1/B2/B3, active target in Fine is S when use_schur_deg and rot_ok, else H_tt.
        need_schur_target = False
        if mode != "B0" and is_fine and use_schur_deg:
            # Quick rot_ok check on total H_RR before full LOO pass
            q_tmp = P_c - t0
            r_tmp = np.einsum("ij,ij->i", q_tmp @ R0 - C_p, N_p)
            w_tmp = 1.0 / (1.0 + (r_tmp / c_scale) ** 2)
            U_tmp = N_p @ R0.T
            JR_tmp = -np.cross(q_tmp, U_tmp)
            HRR_tmp = _sym3((JR_tmp * w_tmp[:, None]).T @ JR_tmp)
            rot_ok_tmp = float(np.linalg.eigvalsh(HRR_tmp)[0]) >= rot_eig_thresh
            need_schur_target = bool(rot_ok_tmp)

        do_schur_loo = bool(need_schur_target or (compute_schur_loo_diag and is_fine and mode != "B0"))
        info = evaluate_cluster_observability(
            P_c, C_p, N_p, G_loo, R0, t0, c_scale,
            mode=mode,
            eig_thresh=eig_thresh,
            rot_eig_thresh=rot_eig_thresh,
            rcond=rcond,
            use_schur_target=need_schur_target,
            compute_schur_loo=do_schur_loo,
        )
        dir_rows.extend(_build_dir_info_rows(mode, it, stage, info, eig_thresh))

        eig_tt = info["eig_tt"]
        eig_tm = info["eig_tm"]
        eig_rr = info["eig_rr"]
        U_c = info["U_c"]
        r_before = info["r0"]
        obs_dim = int(info["obs_dim"])
        obs_dim_d1 = int(info["obs_dim_d1"])
        V_obs = info["V_obs"]
        rot_ok = bool(info["rot_ok"])
        schur_deg = bool(info["schur_deg"])
        b0_is_deg = (obs_dim_d1 < 3) or (is_fine and use_schur_deg and schur_deg)
        is_degenerate = (obs_dim < 3) or (is_fine and use_schur_deg and schur_deg)

        # B0: keep exact `if obs_dim == 0: break` parity with solve_p2plane_twostage_degguard
        if mode == "B0" and obs_dim == 0:
            e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
            iter_rows.append({
                "mode": mode, "iter": it, "stage": stage, "target_matrix": info["target_name"],
                "c_scale": round(c_scale, 4), "f_scale": round(f_scale, 4),
                "n_total": n_total, "n_gnd": n_groups_sem[0], "n_wx": n_groups_sem[1], "n_wy": n_groups_sem[2],
                "n_loo_groups": info["n_groups"],
                "htt_eig0": round(float(eig_tt[0]), 6), "htt_eig1": round(float(eig_tt[1]), 6), "htt_eig2": round(float(eig_tt[2]), 6),
                "htm_eig0": round(float(eig_tm[0]), 6), "htm_eig1": round(float(eig_tm[1]), 6), "htm_eig2": round(float(eig_tm[2]), 6),
                "hrr_eig0": round(float(eig_rr[0]), 4),
                "obs_dim": 0, "obs_dim_d1": obs_dim_d1, "obs_dim_htt_loo": int(info["obs_dim_htt_loo"]),
                "opt_dof": 0, "used_6dof": False, "rot_ok": rot_ok, "schur_deg": schur_deg,
                "degenerate": True, "status": "GEOMETRIC_DEGENERACY", "opt_status": None, "opt_nfev": 0,
                "accepted": False, "reason": "obs_dim_zero_break",
                "prop_dtx_cm": 0.0, "prop_dty_cm": 0.0, "prop_dtz_cm": 0.0,
                "acc_dtx_cm": 0.0, "acc_dty_cm": 0.0, "acc_dtz_cm": 0.0,
                "drot_deg": 0.0, "subspace_min_loo": float("nan"),
                "orth_err_vobs": 0.0,
                "add_err_htt": info["additivity_err_htt"],
                "add_err_hrr": info["additivity_err_hrr"],
                "add_err_hrt": info["additivity_err_hrt"],
                "cost_before": round(_cauchy_cost(r_before, f_scale), 6),
                "cost_after": round(_cauchy_cost(r_before, f_scale), 6),
                "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
                "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
                "r_deg": e_acc["r_deg"], "m3_rem": m3_rem_tot,
            })
            last_diag = {
                "status": "GEOMETRIC_DEGENERACY", "iteration": it,
                "n_total": n_total, "n_groups": n_groups_sem,
                "eigvals_htt": [round(float(v), 4) for v in eig_tt],
                "eigvals_ht_marg": [round(float(v), 4) for v in eig_tm],
                "eigvals_hrr": [round(float(v), 4) for v in eig_rr],
                "obs_dim": 0, "degenerate": True, "used_6dof": False,
                "opt_success": False, "opt_status": None,
            }
            break

        # Choose optimization parameterization
        allow_rot = bool(is_fine and (not b0_is_deg))
        use_6dof = False
        opt_dof = 0
        opt_ok = True
        opt_status: int | None = None
        opt_nfev = 0
        reason = ""
        X_prop = X.copy()

        if allow_rot:
            if obs_dim == 3:
                use_6dof = True
                opt_dof = 6

                def fun_6dof(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + xi[3:6]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

                res = least_squares(
                    fun_6dof, np.zeros(6), method="trf", loss="cauchy", f_scale=f_scale,
                    x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
                )
                X_prop = np.eye(4, dtype=np.float64)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + res.x[3:6]
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_status = int(res.status)
                opt_nfev = int(res.nfev)
                reason = "fine_6dof"
            elif obs_dim > 0:
                opt_dof = 3 + obs_dim

                def fun_red(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi[:3]).as_matrix() @ R0
                    t = t0 + V_obs @ xi[3:]
                    return np.einsum("ij,ij->i", (P_c - t) @ R - C_p, N_p)

                res = least_squares(
                    fun_red, np.zeros(opt_dof), method="trf", loss="cauchy", f_scale=f_scale,
                    x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
                )
                X_prop = np.eye(4, dtype=np.float64)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix() @ R0
                X_prop[:3, 3] = t0 + V_obs @ res.x[3:]
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_status = int(res.status)
                opt_nfev = int(res.nfev)
                reason = f"fine_rot_plus_{obs_dim}t"
            else:
                # 3-DoF rotation-only (t fixed)
                opt_dof = 3

                def fun_rot(xi: np.ndarray) -> np.ndarray:
                    R = Rotation.from_rotvec(xi).as_matrix() @ R0
                    return np.einsum("ij,ij->i", (P_c - t0) @ R - C_p, N_p)

                res = least_squares(
                    fun_rot, np.zeros(3), method="trf", loss="cauchy", f_scale=f_scale,
                    x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9,
                )
                X_prop = np.eye(4, dtype=np.float64)
                X_prop[:3, :3] = Rotation.from_rotvec(res.x).as_matrix() @ R0
                X_prop[:3, 3] = t0.copy()
                opt_ok = bool(res.success) and np.all(np.isfinite(X_prop))
                opt_status = int(res.status)
                opt_nfev = int(res.nfev)
                reason = "fine_rot_only_0t"
        else:
            if obs_dim > 0:
                opt_dof = obs_dim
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
                opt_status = int(res.status)
                opt_nfev = int(res.nfev)
                reason = f"rfixed_{obs_dim}t"
            else:
                # 0-DoF frozen: keep X unchanged, continue to next iter (so Fine can run with ray matches)
                opt_dof = 0
                opt_ok = True
                X_prop = X.copy()
                reason = "0dof_frozen"

        if not opt_ok:
            accepted = False
            reason = f"rejected_opt_failure_status_{opt_status}"
            X_acc = X.copy()
        elif opt_dof == 0:
            accepted = False
            X_acc = X.copy()
        else:
            accepted = True
            X_acc = X_prop.copy()

        prop_dt = (X_prop[:3, 3] - t0) * 100.0
        acc_dt = (X_acc[:3, 3] - t0) * 100.0
        drot_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(X_acc[:3, :3] @ R0.T).as_rotvec())))
        r_after = np.einsum("ij,ij->i", (P_c - X_acc[:3, 3]) @ X_acc[:3, :3] - C_p, N_p)
        X = X_acc

        e_acc = pack_eval(X, X_gt) if X_gt is not None else {"t_cm": np.nan, "xyz_cm": [np.nan]*3, "r_deg": np.nan}
        step_status = "OPTIMIZER_FAILURE" if not opt_ok else ("GEOMETRIC_DEGENERACY" if is_degenerate else "SUCCESS")
        iter_rows.append({
            "mode": mode, "iter": it, "stage": stage, "target_matrix": info["target_name"],
            "c_scale": round(c_scale, 4), "f_scale": round(f_scale, 4),
            "n_total": n_total, "n_gnd": n_groups_sem[0], "n_wx": n_groups_sem[1], "n_wy": n_groups_sem[2],
            "n_loo_groups": info["n_groups"],
            "htt_eig0": round(float(eig_tt[0]), 6), "htt_eig1": round(float(eig_tt[1]), 6), "htt_eig2": round(float(eig_tt[2]), 6),
            "htm_eig0": round(float(eig_tm[0]), 6), "htm_eig1": round(float(eig_tm[1]), 6), "htm_eig2": round(float(eig_tm[2]), 6),
            "hrr_eig0": round(float(eig_rr[0]), 4),
            "obs_dim": obs_dim, "obs_dim_d1": obs_dim_d1, "obs_dim_htt_loo": int(info["obs_dim_htt_loo"]),
            "opt_dof": opt_dof, "used_6dof": bool(use_6dof), "rot_ok": rot_ok, "schur_deg": schur_deg,
            "degenerate": bool(is_degenerate), "status": step_status,
            "opt_status": opt_status, "opt_nfev": opt_nfev,
            "accepted": bool(accepted), "reason": reason,
            "prop_dtx_cm": round(float(prop_dt[0]), 4), "prop_dty_cm": round(float(prop_dt[1]), 4), "prop_dtz_cm": round(float(prop_dt[2]), 4),
            "acc_dtx_cm": round(float(acc_dt[0]), 4), "acc_dty_cm": round(float(acc_dt[1]), 4), "acc_dtz_cm": round(float(acc_dt[2]), 4),
            "drot_deg": round(drot_deg, 5),
            "subspace_min_loo": round(float(info["subspace_min_loo"]), 6) if np.isfinite(info["subspace_min_loo"]) else float("nan"),
            "orth_err_vobs": info["orth_err_vobs"],
            "add_err_htt": info["additivity_err_htt"],
            "add_err_hrr": info["additivity_err_hrr"],
            "add_err_hrt": info["additivity_err_hrt"],
            "cost_before": round(_cauchy_cost(r_before, f_scale), 6),
            "cost_after": round(_cauchy_cost(r_after, f_scale), 6),
            "t_l2_cm": e_acc["t_cm"], "tx_err_cm": e_acc["xyz_cm"][0],
            "ty_err_cm": e_acc["xyz_cm"][1], "tz_err_cm": e_acc["xyz_cm"][2],
            "r_deg": e_acc["r_deg"], "m3_rem": m3_rem_tot,
        })
        last_diag = {
            "status": step_status, "iteration": it,
            "n_total": n_total, "n_groups": n_groups_sem,
            "n_loo_groups": info["n_groups"],
            "target_matrix": info["target_name"],
            "eigvals_htt": [round(float(v), 4) for v in eig_tt],
            "eigvals_ht_marg": [round(float(v), 4) for v in eig_tm],
            "eigvals_hrr": [round(float(v), 4) for v in eig_rr],
            "obs_dim": obs_dim, "obs_dim_d1": obs_dim_d1,
            "obs_dim_htt_loo": int(info["obs_dim_htt_loo"]),
            "opt_dof": opt_dof,
            "degenerate": bool(is_degenerate or (not opt_ok)),
            "used_6dof": bool(use_6dof),
            "subspace_min_loo": round(float(info["subspace_min_loo"]), 6) if np.isfinite(info["subspace_min_loo"]) else None,
            "opt_success": opt_ok, "opt_status": opt_status,
        }
        if not opt_ok:
            break

    return X, last_diag, iter_rows, dir_rows
