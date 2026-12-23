#!/usr/bin/env python3
"""Shared helpers for SPADE-EXP-100/101/102 All-11 extension and SPADE-EXP-103.

All optimization, grouping, correspondence extraction, and anchor inference helpers
are 100% GT-free. GT is accepted ONLY in post-hoc evaluation functions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from analyze_exp100_pca_and_calib import (
    CAUCHY_SCALE_M,
    K_NN,
    MAX_PLANARITY,
    MAX_RAD,
    MIN_L1,
    compute_local_pca,
    extract_iter_correspondences,
)
from correct_exp100_eval import assign_segments, eval_pair_rpe
from exp100_motion_and_tri import se3_inverse
from exp101_cluster_guard import (
    CLUSTER_CENTROID_M,
    CLUSTER_NORM_DEG,
    CLUSTER_OFFSET_M,
    build_window_plane_groups,
)

ALL_SEQS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(11))
LAGS: tuple[int, ...] = (1, 10, 30, 60)
DIST_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-10m", 0.0, 10.0),
    ("10-30m", 10.0, 30.0),
    ("30-50m", 30.0, 50.0),
    (">=50m", 50.0, float("inf")),
)

SUBSETS: dict[str, tuple[str, ...]] = {
    "All 11": ALL_SEQS,
    "Non-Hwy 10": tuple(s for s in ALL_SEQS if s != "01"),
    "Normal 9": tuple(s for s in ALL_SEQS if s not in ("01", "04")),
    "Urban 8": tuple(s for s in ALL_SEQS if s not in ("01", "03", "04")),
    "Seq 01": ("01",),
    "Seq 04": ("04",),
}

EXPECTED_EXP102_ANCHORS: dict[str, dict[int, int]] = {
    "04": {0: 65},
    "06": {0: 75, 1: 400, 2: 600, 3: 765},
}

DEFAULT_ALL11_CACHE = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/all11_cache"
)
EXP100_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp100_cache"
)
EXP102_CACHE_DIR = Path(
    "/home/myungw00/.gemini/antigravity/brain/156ed57d-3a9c-4ff1-b2de-e30d89aa33dd/scratch/exp102_cache"
)
RESULTS_PHASE1 = ROOT / "results/exp100_102_all11_20261223"
RESULTS_EXP103 = ROOT / "results/exp103_ba_cluster_20261223"

GROUP_NAMES: dict[int, str] = {0: "Ground", 1: "Wall_X", 2: "Wall_Y"}

# Exact D1 Coarse_it0 parameters (from eval_c3_degguard_all11.solve_p2plane_twostage_degguard)
COARSE_IT0_RAD = 3.0
COARSE_IT0_MP_W = 2.20
COARSE_IT0_MP_G = 1.50
NORMAL_COS_THRESH = 0.866
RAY_COS_THRESH = 0.174


def json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        val = float(o)
        return None if not np.isfinite(val) else val
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        else:
            path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def infer_segment_anchors(d: Any, meta: dict[str, Any]) -> dict[int, int]:
    """GT-free segment anchor inference: first Surface window's anchor_frame per segment."""
    n_windows = int(meta["n_windows"])
    n_segs = len(meta["boundaries"]) - 1
    anchors: dict[int, int] = {}
    for sk in range(n_segs):
        win_ids = [wi for wi in range(n_windows) if int(d[f"win_{wi}_seg"][0]) == sk]
        if win_ids:
            anchors[sk] = int(d[f"win_{win_ids[0]}_anchor"][0])
    return anchors


def load_base_seq(cache_dir: Path, seq: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load all11_cache/seq_{seq}_base.{npz,json} into standard dicts matching analyze_exp100_pca_and_calib."""
    npz_path = cache_dir / f"seq_{seq}_base.npz"
    json_path = cache_dir / f"seq_{seq}_base.json"
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(json_path.read_text())

    n_win = int(meta["n_windows"])
    base_windows: list[dict[str, Any]] = []
    for wi in range(n_win):
        raw_g_xyz = d[f"win_{wi}_raw_g_xyz"]
        raw_obs_xyz = d[f"win_{wi}_raw_obs_xyz"]
        plane_c = d[f"win_{wi}_plane_c"]
        base_windows.append({
            "win_idx": wi,
            "seg": int(d[f"win_{wi}_seg"][0]),
            "anchor_frame": int(d[f"win_{wi}_anchor"][0]),
            "scale_used": float(d[f"win_{wi}_scale_used"][0]),
            "frame_ids": d[f"win_{wi}_frame_ids"],
            "plane_c": plane_c,
            "plane_n": d[f"win_{wi}_plane_n"],
            "plane_grp": d[f"win_{wi}_plane_grp"],
            "plane_th": d[f"win_{wi}_plane_th"],
            "plane_voxel_id": d[f"win_{wi}_plane_vid"],
            "tree": cKDTree(plane_c) if len(plane_c) > 0 else None,
            "raw_g_xyz": raw_g_xyz,
            "raw_g_tree2d": cKDTree(raw_g_xyz[:, :2]) if len(raw_g_xyz) >= 10 else None,
            "raw_obs_xyz": raw_obs_xyz,
            "raw_obs_tree2d": cKDTree(raw_obs_xyz[:, :2]) if len(raw_obs_xyz) >= 10 else None,
            "sfm_c_p0": d[f"win_{wi}_sfm_c"],
            "sfm_pid_p0": d[f"win_{wi}_sfm_pid"],
            "sfm_w_p0": d[f"win_{wi}_sfm_w"],
            "sfm_n_p0": d[f"win_{wi}_sfm_n"],
            "sfm_has_n_p0": d[f"win_{wi}_sfm_has_n"].astype(bool),
            "sfm_planarity_p0": d[f"win_{wi}_sfm_planarity"],
        })

    n_dt = int(d["n_dt_frames"][0])
    dt_frames: list[dict[str, Any]] = []
    for di in range(n_dt):
        fid, W, H = [int(x) for x in d[f"dt_meta_{di}"]]
        dt_frames.append({
            "frame_id": fid,
            "W": W,
            "H": H,
            "dt": d[f"dt_map_{di}"],
            "pts": d[f"dt_pts_{di}"],
        })

    scalars = {
        "K": d["K"],
        "X_gt": d["X_gt"],
        "X_he": d["X_he"],
        "X_pre": d["X_pre"],
        "X_c3": d["X_c3"],
        "X_dt": d["X_dt"],
        "T_glim": d["T_glim"],
        "s_ref": float(d["s_ref"][0]),
        "alpha_k_per_seg": d["alpha_k_per_seg"],
        "boundaries": d["boundaries"],
        "corr0_P_c": d["corr0_P_c"],
        "corr0_C_p": d["corr0_C_p"],
        "corr0_N_p": d["corr0_N_p"],
        "corr0_G_id": d["corr0_G_id"],
        "corr0_sfm_pid": d["corr0_sfm_pid"],
        "corr0_win_idx": d["corr0_win_idx"],
        "corr0_pln_local_idx": d["corr0_pln_local_idx"],
    }
    return scalars, base_windows, dt_frames, meta


def extract_coarse_it0_corr_from_windows(
    X_pre: np.ndarray,
    items: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Extract exact D1 Coarse_it0 correspondences from Surface window dicts (100% GT-free)."""
    corr = extract_iter_correspondences(
        X_pre,
        items,
        0,
        normal_cos_thresh=NORMAL_COS_THRESH,
        ray_cos_thresh=RAY_COS_THRESH,
        coarse_wall_gate_m=COARSE_IT0_MP_W,
    )
    return {
        "P_c": corr["P_c"],
        "C_p": corr["C_p"],
        "N_p": corr["N_p"],
        "G_id": corr["G_id"],
        "sfm_pid": corr["sfm_pid"],
        "win_idx": corr["win_idx"],
        "pln_local_idx": corr["pln_idx"],
    }


def detect_abnormal_colmap_jumps(
    R_cw_raw: np.ndarray,
    t_cw_raw: np.ndarray,
    col_reg: np.ndarray,
    s_ref: float,
    boundaries: np.ndarray,
    alpha_k: np.ndarray,
    *,
    trans_thresh_m: float = 5.0,
    rot_thresh_deg: float = 15.0,
) -> dict[str, Any]:
    """Flag consecutive registered PyCOLMAP pose jumps exceeding trans_thresh_m or rot_thresh_deg."""
    n = len(R_cw_raw)
    seg = assign_segments(n, boundaries)
    idxs = np.flatnonzero(col_reg)
    jumps: list[dict[str, Any]] = []
    max_t = 0.0
    max_r = 0.0
    for k in range(len(idxs) - 1):
        i, j = int(idxs[k]), int(idxs[k + 1])
        if seg[i] != seg[j]:
            continue
        sc = float(s_ref * alpha_k[seg[i]])
        R_e = R_cw_raw[j] @ R_cw_raw[i].T
        t_e = sc * (t_cw_raw[j] - R_e @ t_cw_raw[i])
        dt = float(np.linalg.norm(t_e))
        dr = float(np.degrees(Rotation.from_matrix(R_e).magnitude()))
        if dt > max_t:
            max_t = dt
        if dr > max_r:
            max_r = dr
        if dt > trans_thresh_m or dr > rot_thresh_deg:
            jumps.append({"f_i": i, "f_j": j, "gap": j - i, "dt_m": round(dt, 3), "dr_deg": round(dr, 3)})
    return {
        "n_abnormal_jumps": len(jumps),
        "max_step_t_m": round(max_t, 4),
        "max_step_r_deg": round(max_r, 4),
        "jumps_sample": jumps[:10],
    }


def compute_anchor_rel_distance_bins(
    R_est: np.ndarray,
    t_est: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    col_reg: np.ndarray,
    boundaries: np.ndarray,
    anchors: dict[int, int],
) -> list[dict[str, Any]]:
    """Compute anchor-relative translation & rotation error binned by GT camera distance from anchor."""
    n_frames = len(R_est)
    seg = assign_segments(n_frames, boundaries)
    rows: list[dict[str, Any]] = []
    # Collect per-bin errors across all segments
    bin_data: dict[str, dict[str, list[float]]] = {
        name: {"t_err": [], "tx": [], "ty": [], "tz": [], "r_err": []}
        for name, _, _ in DIST_BINS
    }
    for sk, anc in sorted(anchors.items()):
        if not col_reg[anc]:
            continue
        f0, f1 = int(boundaries[sk]), int(boundaries[sk + 1])
        T_anc_e = np.eye(4, dtype=np.float64)
        T_anc_e[:3, :3], T_anc_e[:3, 3] = R_est[anc], t_est[anc]
        T_anc_g = np.eye(4, dtype=np.float64)
        T_anc_g[:3, :3], T_anc_g[:3, 3] = R_gt[anc], t_gt[anc]
        T_anc_g_inv = se3_inverse(T_anc_g)

        for f in range(f0, f1):
            if not col_reg[f] or f == anc:
                continue
            if not (np.all(np.isfinite(R_est[f])) and np.all(np.isfinite(t_est[f]))):
                continue
            Tf_e = np.eye(4, dtype=np.float64)
            Tf_e[:3, :3], Tf_e[:3, 3] = R_est[f], t_est[f]
            Tf_g = np.eye(4, dtype=np.float64)
            Tf_g[:3, :3], Tf_g[:3, 3] = R_gt[f], t_gt[f]

            B_e = T_anc_e @ se3_inverse(Tf_e)
            B_g = T_anc_g @ se3_inverse(Tf_g)
            dist = float(np.linalg.norm(B_g[:3, 3]))
            d_xyz = B_e[:3, 3] - B_g[:3, 3]
            t_err = float(np.linalg.norm(d_xyz))
            r_err = float(np.degrees(Rotation.from_matrix(B_e[:3, :3] @ B_g[:3, :3].T).magnitude()))
            for name, lo, hi in DIST_BINS:
                if lo <= dist < hi:
                    bd = bin_data[name]
                    bd["t_err"].append(t_err)
                    bd["tx"].append(float(d_xyz[0]))
                    bd["ty"].append(float(d_xyz[1]))
                    bd["tz"].append(float(d_xyz[2]))
                    bd["r_err"].append(r_err)
                    break

    for name, _, _ in DIST_BINS:
        bd = bin_data[name]
        n = len(bd["t_err"])
        rows.append({
            "dist_bin": name,
            "n_frames": n,
            "t_err_med_m": float(np.median(bd["t_err"])) if n else float("nan"),
            "t_err_p90_m": float(np.percentile(bd["t_err"], 90)) if n else float("nan"),
            "tx_med_m": float(np.median(bd["tx"])) if n else float("nan"),
            "ty_med_m": float(np.median(bd["ty"])) if n else float("nan"),
            "tz_med_m": float(np.median(bd["tz"])) if n else float("nan"),
            "r_err_med_deg": float(np.median(bd["r_err"])) if n else float("nan"),
        })
    return rows


def eval_within_segment_rpe_all_lags(
    R_est: np.ndarray,
    t_est: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    col_reg: np.ndarray,
    boundaries: np.ndarray,
    *,
    per_seg_scales: np.ndarray | None = None,
    lags: tuple[int, ...] = LAGS,
    common_valid_mask: np.ndarray | None = None,
) -> dict[int, dict[str, Any]]:
    """Compute within-segment paired RPE for all lags, excluding crossing pairs."""
    n_frames = len(R_est)
    seg = assign_segments(n_frames, boundaries)
    est_fin = np.all(np.isfinite(R_est), axis=(1, 2)) & np.all(np.isfinite(t_est), axis=1)
    reg_eff = col_reg & est_fin
    if common_valid_mask is not None:
        reg_eff = reg_eff & common_valid_mask

    out: dict[int, dict[str, Any]] = {}
    for lag in lags:
        i_all = np.arange(0, max(0, n_frames - lag), dtype=np.int64)
        j_all = i_all + lag
        reg_pair = col_reg[i_all] & col_reg[j_all]
        within = seg[i_all] == seg[j_all]
        valid = within & reg_eff[i_all] & reg_eff[j_all]
        pi = i_all[valid]
        pj = j_all[valid]
        sc_arr = per_seg_scales[seg[pi]] if per_seg_scales is not None else None
        m = eval_pair_rpe(R_est, t_est, R_gt, t_gt, pi, pj, per_pair_scale=sc_arr)
        m["n_within_pairs"] = int(len(pi))
        m["n_crossing_excluded"] = int(np.sum(reg_pair & (~within)))
        m["n_total_reg_pairs"] = int(np.sum(reg_pair))
        out[lag] = m
    return out


def compute_fixed_corr_residuals_with_clusters(
    X_gt: np.ndarray,
    X_pre: np.ndarray,
    base_windows: list[dict[str, Any]],
    scalars: dict[str, Any],
    cond_windows: list[dict[str, np.ndarray]],
    *,
    mode_cluster: str = "B2",
) -> list[dict[str, Any]]:
    """Evaluate fixed Coarse_it0 residuals per group (Ground/Wall_X/Wall_Y) with both
    point-level and cluster/window-level medians plus N_eff (Kish effective sample size
    across clusters/windows).
    """
    corr_pc_p0 = scalars["corr0_P_c"]
    corr_cp = scalars["corr0_C_p"]
    corr_np = scalars["corr0_N_p"]
    corr_gid = scalars["corr0_G_id"]
    corr_pid = scalars["corr0_sfm_pid"]
    corr_wi = scalars["corr0_win_idx"]
    corr_pi = scalars["corr0_pln_local_idx"]
    T_glim = scalars["T_glim"]

    if len(corr_gid) == 0:
        return []

    # Map (wi, pid) -> local_idx
    pid_maps = [{int(p): i for i, p in enumerate(w["sfm_pid_p0"])} for w in base_windows]
    # Build GT-free cluster IDs for all fixed correspondences
    grp_items = [
        {
            "anchor_frame": w["anchor_frame"],
            "plane_c": w["plane_c"],
            "plane_n": w["plane_n"],
            "plane_grp": w["plane_grp"],
            "plane_voxel_id": w["plane_voxel_id"],
        }
        for w in base_windows
    ]
    grp_res = build_window_plane_groups(grp_items, T_glim=T_glim)
    mode_per_win = grp_res["mode_groups"][mode_cluster]
    cluster_ids = np.array(
        [int(mode_per_win[int(wi)][int(pi)]) for wi, pi in zip(corr_wi, corr_pi)],
        dtype=np.int64,
    )

    R_gt, t_gt = X_gt[:3, :3], X_gt[:3, 3]
    R_pre, t_pre = X_pre[:3, :3], X_pre[:3, 3]

    # Look up transformed points
    n = len(corr_gid)
    P_c = np.full((n, 3), np.nan, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    for i in range(n):
        wi = int(corr_wi[i])
        li = pid_maps[wi].get(int(corr_pid[i]), -1)
        if li >= 0 and cond_windows[wi]["ok"][li]:
            P_c[i] = cond_windows[wi]["sfm_c"][li]
            ok[i] = np.all(np.isfinite(P_c[i]))

    rows: list[dict[str, Any]] = []
    for gid in (0, 1, 2):
        gm = (corr_gid == gid) & ok
        n_total_g = int(np.sum(corr_gid == gid))
        n_valid_g = int(np.sum(gm))
        if n_valid_g == 0:
            rows.append({
                "group": GROUP_NAMES[gid],
                "n_total": n_total_g,
                "n_valid": 0,
                "n_clusters": 0,
                "n_windows": 0,
                "n_eff_cluster": 0.0,
                "r_gt_pt_med_cm": float("nan"),
                "r_gt_pt_iqr_cm": float("nan"),
                "r_gt_pt_abs_med_cm": float("nan"),
                "r_gt_cluster_med_cm": float("nan"),
                "r_gt_window_med_cm": float("nan"),
                "r_pre_pt_med_cm": float("nan"),
                "r_pre_cluster_med_cm": float("nan"),
                "r_pre_window_med_cm": float("nan"),
            })
            continue
        p_g = P_c[gm]
        c_g = corr_cp[gm]
        n_g = corr_np[gm]
        cl_g = cluster_ids[gm]
        wi_g = corr_wi[gm]

        r_gt = np.einsum("ij,ij->i", (p_g - t_gt) @ R_gt - c_g, n_g) * 100.0
        r_pre = np.einsum("ij,ij->i", (p_g - t_pre) @ R_pre - c_g, n_g) * 100.0

        uniq_cl, cl_cnt = np.unique(cl_g, return_counts=True)
        cl_med_gt = [float(np.median(r_gt[cl_g == cid])) for cid in uniq_cl]
        cl_med_pre = [float(np.median(r_pre[cl_g == cid])) for cid in uniq_cl]
        n_eff_cl = float((np.sum(cl_cnt) ** 2) / np.sum(cl_cnt.astype(np.float64) ** 2))

        uniq_wi = np.unique(wi_g)
        wi_med_gt = [float(np.median(r_gt[wi_g == wid])) for wid in uniq_wi]
        wi_med_pre = [float(np.median(r_pre[wi_g == wid])) for wid in uniq_wi]

        q75, q25 = np.percentile(r_gt, [75, 25])
        rows.append({
            "group": GROUP_NAMES[gid],
            "n_total": n_total_g,
            "n_valid": n_valid_g,
            "n_clusters": int(len(uniq_cl)),
            "n_windows": int(len(uniq_wi)),
            "n_eff_cluster": round(n_eff_cl, 2),
            "r_gt_pt_med_cm": round(float(np.median(r_gt)), 3),
            "r_gt_pt_iqr_cm": round(float(q75 - q25), 3),
            "r_gt_pt_abs_med_cm": round(float(np.median(np.abs(r_gt))), 3),
            "r_gt_cluster_med_cm": round(float(np.median(cl_med_gt)), 3),
            "r_gt_window_med_cm": round(float(np.median(wi_med_gt)), 3),
            "r_pre_pt_med_cm": round(float(np.median(r_pre)), 3),
            "r_pre_cluster_med_cm": round(float(np.median(cl_med_pre)), 3),
            "r_pre_window_med_cm": round(float(np.median(wi_med_pre)), 3),
        })
    return rows


def build_surface_items_for_cond(
    base_windows: list[dict[str, Any]],
    cond_windows: list[dict[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """Build fresh Surface window dicts with newly computed local PCA normals (no caching)."""
    items: list[dict[str, Any]] = []
    for wi, bw in enumerate(base_windows):
        pts = cond_windows[wi]["sfm_c"]
        ok = cond_windows[wi]["ok"] & np.all(np.isfinite(pts), axis=1)
        pts_v = pts[ok]
        pca = compute_local_pca(
            pts_v, k_nn=K_NN, max_rad=MAX_RAD, max_planarity=MAX_PLANARITY, min_l1=MIN_L1
        )
        items.append({
            "win_idx": wi,
            "seg": bw["seg"],
            "anchor_frame": bw["anchor_frame"],
            "frame_ids": bw["frame_ids"],
            "plane_c": bw["plane_c"],
            "plane_n": bw["plane_n"],
            "plane_grp": bw["plane_grp"],
            "plane_th": bw["plane_th"],
            "plane_voxel_id": bw["plane_voxel_id"],
            "tree": bw["tree"],
            "raw_g_xyz": bw["raw_g_xyz"],
            "raw_g_tree2d": bw["raw_g_tree2d"],
            "raw_obs_xyz": bw["raw_obs_xyz"],
            "raw_obs_tree2d": bw["raw_obs_tree2d"],
            "sfm_c": pts_v,
            "sfm_pid": bw["sfm_pid_p0"][ok],
            "sfm_w": bw["sfm_w_p0"][ok],
            "sfm_n": pca["normals"],
            "sfm_has_n": pca["has_n"],
            "sfm_planarity": pca["planarity"],
        })
    return items
