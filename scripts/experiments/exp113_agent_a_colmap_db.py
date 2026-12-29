#!/usr/bin/env python3
"""SPADE-EXP-113 Agent A: COLMAP Database & Feature Survival Analyst.

Standalone, multiprocessing-friendly CLI analyzing:
  1. Phase 0 COLMAP DB & sparse/0 inventory + DB vs images.bin parity check.
  2. Feature survival stages F0..F7 and loss breakdown U0..U7
     (strictly separating observation-level F0-F3 vs landmark-level F3-F7,
      and tracking Fine-stage has_n==False ray-fallback usage separately).
  3. Verified feature track reconstruction from two_view_geometries (rows > 0)
     using scipy.sparse connected components with conflict/dup/oversize audits
     and mutually exclusive classification into T0..T4.
  4. Diagnostic multi-view SVD DLT triangulation on T2 (optionally capped via
     --max-t2-tracks while keeping full track counts exact) and comparison
     groups G0..G3, assigning estimated rejection reasons.
  5. Compact CSR-style NPZ export covering groups G0..G6 for Agents B & C.

Strictly read-only on COLMAP databases, sparse binaries, src/, and prior caches.
GT is NEVER used for sampling, grouping, triangulation, or diagnostics.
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
import gc
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import exp113_common as C

# ---------------------------------------------------------------------------
# Frozen Group & Reason Vocabularies
# ---------------------------------------------------------------------------
GROUP_ID_MAP: dict[str, int] = {
    "G0_active_surface": 0,
    "G1_recon_invalid_pca_normal": 1,
    "G2_recon_rejected_surface_corr": 2,
    "G3_T1_partial_track": 3,
    "G4_T2_unreconstructed": 4,
    "G5_G4_low_parallax_subset": 5,
    "G6_G4_short_track_subset": 6,
}

GROUP_NAME_BY_ID: dict[int, str] = {v: k for k, v in GROUP_ID_MAP.items()}

EST_REASON_MAP: dict[str, int] = {
    "unknown": 0,
    "low_parallax_candidate": 1,
    "short_track_candidate": 2,
    "negative_depth": 3,
    "high_reprojection_error": 4,
    "geometric_conflict": 5,
    "reconstruction_connectivity": 6,
}

EST_REASON_NAME_BY_ID: dict[int, str] = {v: k for k, v in EST_REASON_MAP.items()}

LOW_PARALLAX_DEG: float = 2.0
OVERSIZED_TRACK_THRESH: int = 100
DLT_MAX_VIEWS_PAIRWISE: int = 16
DLT_MED_REPROJ_ERR_THRESH_PX: float = 4.0
DLT_MAX_REPROJ_ERR_THRESH_PX: float = 10.0
DLT_OK_MED_REPROJ_PX: float = 10.0
DLT_OK_MAX_DEPTH_M: float = 500.0

SAMPLE_CAPS: dict[int, int] = {
    0: 2000,  # G0: active Surface landmark tracks
    1: 1000,  # G1: reconstructed invalid PCA normal
    2: 1000,  # G2: reconstructed rejected by Surface correspondence
    3: 2000,  # G3: T1 partially reconstructed
    4: 2000,  # G4: T2 completely unreconstructed
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_pct(vals: np.ndarray, qs: tuple[float, ...] = (0, 5, 10, 25, 50, 75, 90, 95, 100)) -> dict[str, float | None]:
    if vals.size == 0:
        return {f"p{int(q)}": None for q in qs}
    fin = vals[np.isfinite(vals)]
    if fin.size == 0:
        return {f"p{int(q)}": None for q in qs}
    ps = np.percentile(fin, qs)
    return {f"p{int(q)}": float(v) for q, v in zip(qs, ps)}


def _len_histogram(lengths: np.ndarray) -> dict[str, int]:
    if lengths.size == 0:
        return {"len_1": 0, "len_2": 0, "len_3": 0, "len_4": 0, "len_5_9": 0, "len_10_19": 0, "len_20_plus": 0}
    return {
        "len_1": int(np.sum(lengths == 1)),
        "len_2": int(np.sum(lengths == 2)),
        "len_3": int(np.sum(lengths == 3)),
        "len_4": int(np.sum(lengths == 4)),
        "len_5_9": int(np.sum((lengths >= 5) & (lengths <= 9))),
        "len_10_19": int(np.sum((lengths >= 10) & (lengths <= 19))),
        "len_20_plus": int(np.sum(lengths >= 20)),
    }


def _stratified_sample_indices(
    candidates: np.ndarray,
    keys: np.ndarray,
    cap: int,
    seed: int,
) -> np.ndarray:
    """Deterministic GT-free stratified sample across sorted key bins."""
    n = int(candidates.size)
    if n <= cap:
        return np.sort(candidates)
    order = np.argsort(keys, kind="mergesort")
    sorted_cand = candidates[order]
    # Uniformly spaced indices with small deterministic jitter inside each bin
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, n, cap + 1)
    chosen = np.empty(cap, dtype=np.int64)
    for i in range(cap):
        lo = int(edges[i])
        hi = max(lo + 1, int(edges[i + 1]))
        chosen[i] = sorted_cand[rng.integers(lo, hi)]
    return np.sort(np.unique(chosen))


def _reason_histogram(reason_ids: np.ndarray) -> dict[str, int]:
    out = {name: 0 for name in EST_REASON_MAP}
    if reason_ids.size == 0:
        return out
    uniq, cnts = np.unique(reason_ids, return_counts=True)
    for u, c in zip(uniq, cnts):
        out[EST_REASON_NAME_BY_ID.get(int(u), "unknown")] = int(c)
    return out


# ---------------------------------------------------------------------------
# Phase 0: Read-only DB & Sparse Binary Loading + Parity Verification
# ---------------------------------------------------------------------------
def _load_db_and_verify_parity(
    seq: str,
) -> dict[str, Any]:
    db_path = C.get_colmap_db_path(seq)
    sparse_dir = C.get_colmap_sparse_dir(seq)
    cams_path = sparse_dir / "cameras.bin"
    imgs_path = sparse_dir / "images.bin"
    pts_path = sparse_dir / "points3D.bin"

    input_sigs = [
        C.file_stat_sig(db_path),
        C.file_stat_sig(cams_path),
        C.file_stat_sig(imgs_path),
        C.file_stat_sig(pts_path),
    ]

    cams_sparse = C.load_raw_colmap_cameras(cams_path)
    imgs_sparse = C.load_raw_colmap_images(imgs_path)
    pts3d = C.load_raw_colmap_points3d_summary(pts_path)

    conn = C.open_colmap_db_readonly(seq)
    try:
        cur = conn.cursor()

        # Cameras in DB
        db_cams: dict[int, dict[str, Any]] = {}
        for cid, model_id, w, h, blob in cur.execute(
            "SELECT camera_id, model, width, height, params FROM cameras"
        ):
            params = np.frombuffer(blob, dtype=np.float64) if blob else np.empty(0, dtype=np.float64)
            db_cams[int(cid)] = {
                "camera_id": int(cid),
                "model_id": int(model_id),
                "width": int(w),
                "height": int(h),
                "params": params.copy(),
            }

        # Images in DB
        db_images: dict[int, tuple[str, int]] = {}
        for iid, name, cid in cur.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id"):
            db_images[int(iid)] = (str(name), int(cid))

        img_ids_sorted = sorted(db_images.keys())
        img_id_to_slot = {iid: idx for idx, iid in enumerate(img_ids_sorted)}
        n_db_images = len(img_ids_sorted)

        # Load keypoints (xy only) in flat arrays preserving 1-to-1 kp_idx
        kp_counts = np.zeros(n_db_images, dtype=np.int64)
        kp_xy_list: list[np.ndarray] = []

        # Parity check counters (registered images)
        n_checked_images = 0
        n_missing_in_db = 0
        n_count_mismatch = 0
        n_mismatched_images = 0
        max_abs_diff_px = 0.0

        # Also track cameras referenced by registered images
        reg_cam_model_match = True
        for iid, (name, cid) in db_images.items():
            # verify camera model consistency if registered
            if iid in imgs_sparse:
                im_s = imgs_sparse[iid]
                if im_s["camera_id"] != cid or cid not in db_cams or im_s["camera_id"] not in cams_sparse:
                    reg_cam_model_match = False
                else:
                    if db_cams[cid]["model_id"] != cams_sparse[im_s["camera_id"]]["model_id"]:
                        reg_cam_model_match = False

        kp_rows = cur.execute("SELECT image_id, rows, cols, data FROM keypoints ORDER BY image_id").fetchall()
        seen_kp_imgs: set[int] = set()
        kp_xy_by_slot: list[np.ndarray] = [np.empty((0, 2), dtype=np.float32) for _ in range(n_db_images)]

        for iid, rows, cols, blob in kp_rows:
            iid = int(iid)
            rows = int(rows)
            cols = int(cols)
            if iid not in img_id_to_slot:
                continue
            slot = img_id_to_slot[iid]
            seen_kp_imgs.add(iid)
            kp_counts[slot] = rows
            if rows > 0 and blob is not None:
                arr = np.frombuffer(blob, dtype=np.float32).reshape(rows, cols)
                xy = arr[:, :2].copy()
            else:
                xy = np.empty((0, 2), dtype=np.float32)
            kp_xy_by_slot[slot] = xy

            if iid in imgs_sparse:
                n_checked_images += 1
                im_s = imgs_sparse[iid]
                if im_s["n_pts2d"] != rows:
                    n_count_mismatch += 1
                    n_mismatched_images += 1
                elif rows > 0:
                    diff = float(np.max(np.abs(im_s["xy"] - xy.astype(np.float64))))
                    if diff > max_abs_diff_px:
                        max_abs_diff_px = diff
                    if diff > 1e-3:
                        n_mismatched_images += 1

        for iid in imgs_sparse:
            if iid not in seen_kp_imgs:
                n_missing_in_db += 1
                n_mismatched_images += 1

        img_offsets = np.zeros(n_db_images + 1, dtype=np.int64)
        np.cumsum(kp_counts, out=img_offsets[1:])
        n_kp_total = int(img_offsets[-1])

        kp_xy_all = np.vstack(kp_xy_by_slot) if n_kp_total > 0 else np.empty((0, 2), dtype=np.float32)
        del kp_xy_by_slot

        # Populate node metadata arrays
        node_pid = np.full(n_kp_total, -1, dtype=np.int64)
        node_is_reg = np.zeros(n_kp_total, dtype=bool)
        node_img_id = np.empty(n_kp_total, dtype=np.int32)
        node_kp_idx = np.empty(n_kp_total, dtype=np.int32)
        node_fid = np.full(n_kp_total, -1, dtype=np.int32)

        for slot, iid in enumerate(img_ids_sorted):
            s0, s1 = int(img_offsets[slot]), int(img_offsets[slot + 1])
            cnt = s1 - s0
            if cnt == 0:
                continue
            node_img_id[s0:s1] = iid
            node_kp_idx[s0:s1] = np.arange(cnt, dtype=np.int32)
            if iid in imgs_sparse:
                im_s = imgs_sparse[iid]
                node_is_reg[s0:s1] = True
                node_fid[s0:s1] = int(im_s["fid"])
                if im_s["n_pts2d"] == cnt:
                    node_pid[s0:s1] = im_s["pids"]
            else:
                try:
                    node_fid[s0:s1] = int(Path(db_images[iid][0]).stem)
                except ValueError:
                    node_fid[s0:s1] = -1

        # Verify points3D.bin back-references against images.bin
        n_pts3d_obs = 0
        n_pts3d_backref_ok = 0
        n_pts3d_backref_mismatch = 0
        for pid, rec in pts3d.items():
            tlen = rec["track_len"]
            n_pts3d_obs += tlen
            iids = rec["image_ids"]
            kidxs = rec["pt2d_idxs"]
            for j in range(tlen):
                ii = int(iids[j])
                ki = int(kidxs[j])
                im_s = imgs_sparse.get(ii)
                if im_s is not None and 0 <= ki < im_s["n_pts2d"] and im_s["pids"][ki] == pid:
                    n_pts3d_backref_ok += 1
                else:
                    n_pts3d_backref_mismatch += 1

        # Raw matches -> F1 node mask & counts
        n_raw_pairs_total = int(cur.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
        n_raw_pairs_pos = 0
        n_raw_edges = 0
        in_raw_match = np.zeros(n_kp_total, dtype=bool)
        for pair_id, rows, cols, blob in cur.execute("SELECT pair_id, rows, cols, data FROM matches WHERE rows > 0"):
            rows = int(rows)
            cols = int(cols)
            if rows <= 0 or blob is None:
                continue
            i1, i2 = C.decode_pair_id(pair_id)
            s1_slot = img_id_to_slot.get(i1)
            s2_slot = img_id_to_slot.get(i2)
            if s1_slot is None or s2_slot is None:
                continue
            arr = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)
            k1 = arr[:, 0].astype(np.int64)
            k2 = arr[:, 1].astype(np.int64)
            ok = (k1 < kp_counts[s1_slot]) & (k2 < kp_counts[s2_slot])
            k1 = k1[ok]
            k2 = k2[ok]
            if k1.size == 0:
                continue
            n_raw_pairs_pos += 1
            n_raw_edges += int(k1.size)
            in_raw_match[img_offsets[s1_slot] + k1] = True
            in_raw_match[img_offsets[s2_slot] + k2] = True

        # Verified matches (two_view_geometries, rows > 0) -> F2 mask & edge arrays
        n_tvg_pairs_total = int(cur.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0])
        tvg_config_counts: dict[str, int] = {}
        for cfg, cnt in cur.execute("SELECT config, COUNT(*) FROM two_view_geometries GROUP BY config"):
            tvg_config_counts[str(int(cfg))] = int(cnt)

        n_ver_pairs_pos = 0
        n_ver_edges_raw = 0
        n_oob_edges = 0
        in_ver_match = np.zeros(n_kp_total, dtype=bool)
        edge_u_list: list[np.ndarray] = []
        edge_v_list: list[np.ndarray] = []

        for pair_id, rows, cols, blob in cur.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"
        ):
            rows = int(rows)
            cols = int(cols)
            if rows <= 0 or blob is None:
                continue
            i1, i2 = C.decode_pair_id(pair_id)
            s1_slot = img_id_to_slot.get(i1)
            s2_slot = img_id_to_slot.get(i2)
            if s1_slot is None or s2_slot is None:
                continue
            arr = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)
            k1 = arr[:, 0].astype(np.int64)
            k2 = arr[:, 1].astype(np.int64)
            ok = (k1 < kp_counts[s1_slot]) & (k2 < kp_counts[s2_slot])
            n_oob_edges += int(np.sum(~ok))
            k1 = k1[ok]
            k2 = k2[ok]
            if k1.size == 0:
                continue
            u = img_offsets[s1_slot] + k1
            v = img_offsets[s2_slot] + k2
            n_ver_pairs_pos += 1
            n_ver_edges_raw += int(u.size)
            in_ver_match[u] = True
            in_ver_match[v] = True
            # Normalize undirected edge (min, max)
            lo = np.minimum(u, v)
            hi = np.maximum(u, v)
            edge_u_list.append(lo)
            edge_v_list.append(hi)

        if edge_u_list:
            edge_u_raw = np.concatenate(edge_u_list)
            edge_v_raw = np.concatenate(edge_v_list)
        else:
            edge_u_raw = np.empty(0, dtype=np.int64)
            edge_v_raw = np.empty(0, dtype=np.int64)
        del edge_u_list, edge_v_list

    finally:
        conn.close()

    # Check camera model summary
    db_cam_models = sorted({v["model_id"] for v in db_cams.values()})
    sp_cam_models = sorted({v["model_id"] for v in cams_sparse.values()})
    model_consistent = bool(reg_cam_model_match and (db_cam_models == sp_cam_models))

    # Build fast lookup of per-camera pose & K for registered images
    cam_pose: dict[int, dict[str, Any]] = {}
    for iid, im_s in imgs_sparse.items():
        R_cw = im_s["R_cw"]
        t_cw = im_s["t_cw"]
        C_w = -R_cw.T @ t_cw
        cam = cams_sparse[im_s["camera_id"]]
        P_cw = np.hstack([R_cw, t_cw[:, None]])  # (3, 4)
        cam_pose[iid] = {
            "fid": int(im_s["fid"]),
            "R_cw": R_cw,
            "t_cw": t_cw,
            "P_cw": P_cw,
            "C_w": C_w,
            "K": cam["K"],
            "fx": float(cam["K"][0, 0]),
            "fy": float(cam["K"][1, 1]),
            "cx": float(cam["K"][0, 2]),
            "cy": float(cam["K"][1, 2]),
            "width": int(cam["width"]),
            "height": int(cam["height"]),
        }

    phase0 = {
        "input_sigs": input_sigs,
        "counts": {
            "n_images_db": n_db_images,
            "n_images_registered": len(imgs_sparse),
            "n_images_unregistered": n_db_images - len(imgs_sparse),
            "n_cameras_db": len(db_cams),
            "n_cameras_sparse": len(cams_sparse),
            "n_keypoints_total": n_kp_total,
            "n_keypoints_registered": int(np.sum(node_is_reg)),
            "n_raw_match_pairs_total": n_raw_pairs_total,
            "n_raw_match_pairs_pos": n_raw_pairs_pos,
            "n_raw_match_edges": n_raw_edges,
            "n_verified_match_pairs_total": n_tvg_pairs_total,
            "n_verified_match_pairs_pos": n_ver_pairs_pos,
            "n_verified_match_edges": n_ver_edges_raw,
            "n_oob_verified_edges": n_oob_edges,
            "n_points3d": len(pts3d),
            "n_points3d_obs": n_pts3d_obs,
            "n_images_bin_linked_obs": int(np.sum(node_pid >= 0)),
            "tvg_config_counts": tvg_config_counts,
        },
        "parity": {
            "n_checked_images": n_checked_images,
            "n_missing_in_db": n_missing_in_db,
            "n_count_mismatch": n_count_mismatch,
            "n_mismatched_images": n_mismatched_images,
            "max_abs_diff_px": max_abs_diff_px,
            "model_consistent": model_consistent,
            "db_camera_model_ids": db_cam_models,
            "sparse_camera_model_ids": sp_cam_models,
            "sparse_camera_model_names": sorted({v["model_name"] for v in cams_sparse.values()}),
            "points3d_backref_ok": n_pts3d_backref_ok,
            "points3d_backref_mismatch": n_pts3d_backref_mismatch,
        },
    }

    return {
        "phase0": phase0,
        "cams_sparse": cams_sparse,
        "imgs_sparse": imgs_sparse,
        "pts3d": pts3d,
        "cam_pose": cam_pose,
        "img_ids_sorted": img_ids_sorted,
        "img_offsets": img_offsets,
        "kp_counts": kp_counts,
        "kp_xy": kp_xy_all,
        "node_pid": node_pid,
        "node_is_reg": node_is_reg,
        "node_img_id": node_img_id,
        "node_kp_idx": node_kp_idx,
        "node_fid": node_fid,
        "in_raw_match": in_raw_match,
        "in_ver_match": in_ver_match,
        "edge_u_raw": edge_u_raw,
        "edge_v_raw": edge_v_raw,
    }


# ---------------------------------------------------------------------------
# Phase 1: Feature Survival Stages F0..F7 & U0..U7
# ---------------------------------------------------------------------------
def _compute_survival_f0_f7(
    seq: str,
    db_data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    node_pid = db_data["node_pid"]
    node_is_reg = db_data["node_is_reg"]
    in_raw = db_data["in_raw_match"]
    in_ver = db_data["in_ver_match"]
    pts3d = db_data["pts3d"]

    has_pid = node_pid >= 0
    f0_obs = int(node_pid.size)
    f1_obs = int(np.sum(in_raw))
    f2_obs = int(np.sum(in_ver))
    f3_obs = int(np.sum(has_pid))
    f3_in_f2 = int(np.sum(has_pid & in_ver))
    f3_not_in_f2 = int(np.sum(has_pid & ~in_ver))
    f2_in_f1 = int(np.sum(in_ver & in_raw))
    f2_not_in_f1 = int(np.sum(in_ver & ~in_raw))

    # Registered-only observation funnel
    f0_reg = int(np.sum(node_is_reg))
    f1_reg = int(np.sum(in_raw & node_is_reg))
    f2_reg = int(np.sum(in_ver & node_is_reg))
    f3_reg = int(np.sum(has_pid & node_is_reg))

    # Unique PIDs in F3
    f3_pids = set(pts3d.keys())
    n_f3_pids = len(f3_pids)

    # Load EXP-108 sfm_cache & EXP-107 trace (diag_seq_{seq}_E2_PGO_WIN.*)
    p108 = C.EXP108_CACHE / f"sfm_cache_seq_{seq}.npz"
    p107_npz = C.EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.npz"
    p107_json = C.EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.json"
    if not p108.is_file():
        raise FileNotFoundError(f"Missing EXP-108 sfm_cache: {p108}")
    if not p107_npz.is_file() or not p107_json.is_file():
        raise FileNotFoundError(f"Missing EXP-107 diag trace: {p107_npz} / {p107_json}")

    d107 = json.loads(p107_json.read_text(encoding="utf-8"))
    z108 = np.load(p108)
    z107 = np.load(p107_npz)

    s_ref = float(np.asarray(z108["s_ref"]).item())
    lm_pid = np.asarray(z108["lm_pid"], dtype=np.int64)
    lm_has_n = np.asarray(z108["lm_has_n"], dtype=bool)
    lm_win_idx = np.asarray(z108["lm_win_idx"], dtype=np.int32)

    # Aggregate per-unique PID (a PID may appear in >1 window in some sequences)
    pid_has_n_map: dict[int, bool] = {}
    for p, hn in zip(lm_pid.tolist(), lm_has_n.tolist()):
        prev = pid_has_n_map.get(p, False)
        pid_has_n_map[p] = bool(prev or hn)

    f4_pids = set(pid_has_n_map.keys())
    f5_has_n_pids = {p for p, hn in pid_has_n_map.items() if hn}
    f5_no_n_pids = {p for p, hn in pid_has_n_map.items() if not hn}
    f4_not_in_f3 = len(f4_pids - f3_pids)

    # Per-iteration F6/F7 audit from EXP-107
    iter_meta_list = d107.get("iter_meta", [])
    iter_stats: list[dict[str, Any]] = []

    coarse_union_pids: set[int] = set()
    fine_union_pids: set[int] = set()
    all_union_pids: set[int] = set()
    fine_ray_fallback_union_pids: set[int] = set()
    fine_has_n_union_pids: set[int] = set()
    coarse_ray_fallback_count = 0

    pid_active_coarse: set[int] = set()
    pid_active_fine: set[int] = set()
    pid_w_eff_last: dict[int, float] = {}

    for meta in iter_meta_list:
        it = int(meta["iter"])
        is_fine = bool(meta["is_fine"])
        pids = np.asarray(z107[f"it{it}_pid"], dtype=np.int64)
        w_eff = np.asarray(z107[f"it{it}_w_eff"], dtype=np.float64)
        r0 = np.asarray(z107[f"it{it}_r0"], dtype=np.float64)
        g_id = np.asarray(z107[f"it{it}_G_id"], dtype=np.int64)

        hn_mask = np.array([pid_has_n_map.get(int(p), False) for p in pids], dtype=bool)
        in_108_mask = np.array([int(p) in pid_has_n_map for p in pids], dtype=bool)
        ray_fb_mask = in_108_mask & (~hn_mask)

        uniq_it_pids = set(int(p) for p in np.unique(pids).tolist())
        all_union_pids |= uniq_it_pids
        if is_fine:
            fine_union_pids |= uniq_it_pids
            pid_active_fine |= uniq_it_pids
            for p, is_hn, is_rf in zip(pids.tolist(), hn_mask.tolist(), ray_fb_mask.tolist()):
                if is_hn:
                    fine_has_n_union_pids.add(int(p))
                elif is_rf:
                    fine_ray_fallback_union_pids.add(int(p))
        else:
            coarse_union_pids |= uniq_it_pids
            pid_active_coarse |= uniq_it_pids
            coarse_ray_fallback_count += int(np.sum(ray_fb_mask))

        # Store latest weight per PID (prefer Fine over Coarse as iteration advances)
        for p, w in zip(pids.tolist(), w_eff.tolist()):
            pid_w_eff_last[int(p)] = float(w)

        w_lt_01 = int(np.sum(w_eff < 0.10))
        w_lt_025 = int(np.sum(w_eff < 0.25))
        w_lt_05 = int(np.sum(w_eff < 0.50))
        n_res = int(pids.size)

        w_hn = w_eff[hn_mask]
        w_rf = w_eff[ray_fb_mask]

        iter_stats.append({
            "iter": it,
            "stage": str(meta["stage"]),
            "is_fine": is_fine,
            "n_cand_pre_gate": int(meta.get("n_cand_pre_gate", 0)),
            "m3_rem": int(meta.get("m3_rem", 0)),
            "n_residuals": n_res,
            "n_uniq_pids": len(uniq_it_pids),
            "n_in_sfm_cache": int(np.sum(in_108_mask)),
            "n_has_n": int(np.sum(hn_mask)),
            "n_ray_fallback": int(np.sum(ray_fb_mask)),
            "ray_fallback_frac": float(np.sum(ray_fb_mask) / n_res) if n_res > 0 else 0.0,
            "n_groups": [int(np.sum(g_id == 0)), int(np.sum(g_id == 1)), int(np.sum(g_id == 2))],
            "w_eff_pct": _safe_pct(w_eff),
            "w_eff_has_n_med": float(np.median(w_hn)) if w_hn.size else None,
            "w_eff_ray_fb_med": float(np.median(w_rf)) if w_rf.size else None,
            "n_w_lt_010": w_lt_01,
            "n_w_lt_025": w_lt_025,
            "n_w_lt_050": w_lt_05,
            "frac_w_lt_025": float(w_lt_025 / n_res) if n_res > 0 else 0.0,
            "abs_r0_med_m": float(np.median(np.abs(r0))) if r0.size else None,
            "abs_r0_p90_m": float(np.percentile(np.abs(r0), 90)) if r0.size else None,
        })

    # Find final Coarse (it2 or last non-fine) and final Fine (it5 or last fine)
    coarse_iters = [s for s in iter_stats if not s["is_fine"]]
    fine_iters = [s for s in iter_stats if s["is_fine"]]
    last_coarse = coarse_iters[-1] if coarse_iters else None
    last_fine = fine_iters[-1] if fine_iters else None

    # Active PID subsets relative to F4/F5
    coarse_not_in_f5 = len(coarse_union_pids - f5_has_n_pids)
    fine_not_in_f4 = len(fine_union_pids - f4_pids)

    # U0..U7 breakdown (separating obs-level U0-U2 and landmark-level U3-U7)
    u_obs = {
        "U0_unmatched_obs": f0_obs - f1_obs,
        "U1_matched_unverified_obs": f1_obs - f2_in_f1,
        "U2_verified_unreconstructed_obs": f2_obs - f3_in_f2,
        "U2_verified_unreconstructed_obs_reg": f2_reg - int(np.sum(has_pid & in_ver & node_is_reg)),
        "note": "Observation-level mutually exclusive loss among detected keypoints (F0..F3).",
    }

    n_f4 = len(f4_pids)
    n_f5_hn = len(f5_has_n_pids)
    n_f5_non = len(f5_no_n_pids)
    n_coarse_u = len(coarse_union_pids)
    n_fine_u = len(fine_union_pids)
    n_all_u = len(all_union_pids)

    u_lm = {
        "U3_outside_surface_window_pids": n_f3_pids - len(f4_pids & f3_pids),
        "U4_invalid_pca_normal_total_pids": n_f5_non,
        "U4_invalid_pca_normal_coarse_inaccessible_pids": n_f5_non,
        "U4_invalid_pca_normal_fine_ray_fallback_active_pids": len(fine_ray_fallback_union_pids),
        "U4_invalid_pca_normal_fine_never_active_pids": n_f5_non - len(fine_ray_fallback_union_pids),
        "U5_rejected_corr_coarse_pids": len(f5_has_n_pids - coarse_union_pids),
        "U5_rejected_corr_fine_has_n_pids": len(f5_has_n_pids - fine_has_n_union_pids),
        "U5_rejected_corr_fine_all_pids": len(f4_pids - fine_union_pids),
        "U5_rejected_corr_all_iters_pids": len(f4_pids - all_union_pids),
        "U6_downweighted_lt_025_last_coarse_res": last_coarse["n_w_lt_025"] if last_coarse else 0,
        "U6_downweighted_lt_025_last_fine_res": last_fine["n_w_lt_025"] if last_fine else 0,
        "U6_downweighted_lt_010_last_fine_res": last_fine["n_w_lt_010"] if last_fine else 0,
        "U7_active_ge_025_last_coarse_res": (last_coarse["n_residuals"] - last_coarse["n_w_lt_025"]) if last_coarse else 0,
        "U7_active_ge_025_last_fine_res": (last_fine["n_residuals"] - last_fine["n_w_lt_025"]) if last_fine else 0,
        "U7_active_total_last_coarse_res": last_coarse["n_residuals"] if last_coarse else 0,
        "U7_active_total_last_fine_res": last_fine["n_residuals"] if last_fine else 0,
        "U7_active_union_coarse_pids": n_coarse_u,
        "U7_active_union_fine_pids": n_fine_u,
        "U7_active_union_all_pids": n_all_u,
        "note": "Landmark-level breakdown starting from F3 unique points3D_ids; U4 distinguishes Coarse (inaccessible) vs Fine (ray-fallback).",
    }

    invariants = {
        "F1_subset_F0": f1_obs <= f0_obs,
        "F2_subset_F1": f2_not_in_f1 == 0,
        "F3_obs_subset_F2": f3_not_in_f2 == 0,
        "F3_reg_subset_F2_reg": int(np.sum(has_pid & node_is_reg & ~in_ver)) == 0,
        "F4_pids_subset_F3_pids": f4_not_in_f3 == 0,
        "F5_partition_equals_F4": (n_f5_hn + n_f5_non) == n_f4,
        "coarse_zero_ray_fallback": coarse_ray_fallback_count == 0,
        "coarse_pids_subset_F5_has_n": coarse_not_in_f5 == 0,
        "fine_pids_subset_F4": fine_not_in_f4 == 0,
    }

    survival = {
        "extra_input_sigs": [
            C.file_stat_sig(p108),
            C.file_stat_sig(p107_npz),
            C.file_stat_sig(p107_json),
        ],
        "s_ref": s_ref,
        "obs_funnel_all_db": {
            "F0_detected_kp": f0_obs,
            "F1_in_raw_matches": f1_obs,
            "F2_in_verified_tvg": f2_obs,
            "F3_linked_points3d_obs": f3_obs,
            "F3_in_F2_obs": f3_in_f2,
            "F3_not_in_F2_obs": f3_not_in_f2,
            "F2_not_in_F1_obs": f2_not_in_f1,
            "rate_F1_over_F0": float(f1_obs / f0_obs) if f0_obs else 0.0,
            "rate_F2_over_F1": float(f2_obs / f1_obs) if f1_obs else 0.0,
            "rate_F3_over_F2": float(f3_in_f2 / f2_obs) if f2_obs else 0.0,
            "rate_F3_over_F0": float(f3_obs / f0_obs) if f0_obs else 0.0,
        },
        "obs_funnel_registered_only": {
            "F0_detected_kp": f0_reg,
            "F1_in_raw_matches": f1_reg,
            "F2_in_verified_tvg": f2_reg,
            "F3_linked_points3d_obs": f3_reg,
            "rate_F1_over_F0": float(f1_reg / f0_reg) if f0_reg else 0.0,
            "rate_F2_over_F1": float(f2_reg / f1_reg) if f1_reg else 0.0,
            "rate_F3_over_F2": float(f3_reg / f2_reg) if f2_reg else 0.0,
            "rate_F3_over_F0": float(f3_reg / f0_reg) if f3_reg else 0.0,
        },
        "landmark_funnel": {
            "F3_unique_points3d": n_f3_pids,
            "F4_surface_window_unique_pids": n_f4,
            "F4_surface_window_occurrences": int(lm_pid.size),
            "F4_n_windows": int(np.unique(lm_win_idx).size) if lm_win_idx.size else 0,
            "F4_dedup_stats": d107.get("dedup_stats", {}),
            "F4_not_in_F3_pids": f4_not_in_f3,
            "F5_pca_normal_valid_pids": n_f5_hn,
            "F5_pca_normal_invalid_pids": n_f5_non,
            "F5_has_n_frac_of_F4": float(n_f5_hn / n_f4) if n_f4 else 0.0,
            "F6_coarse_cand_pre_gate_per_iter": [s["n_cand_pre_gate"] for s in coarse_iters],
            "F6_fine_cand_pre_gate_per_iter": [s["n_cand_pre_gate"] for s in fine_iters],
            "F6_fine_m3_rem_per_iter": [s["m3_rem"] for s in fine_iters],
            "F7_coarse_union_active_pids": n_coarse_u,
            "F7_fine_union_active_pids": n_fine_u,
            "F7_all_union_active_pids": n_all_u,
            "F7_fine_has_n_union_pids": len(fine_has_n_union_pids),
            "F7_fine_ray_fallback_union_pids": len(fine_ray_fallback_union_pids),
            "F7_coarse_ray_fallback_obs_total": coarse_ray_fallback_count,
            "F7_last_coarse": last_coarse,
            "F7_last_fine": last_fine,
            "rate_F4_over_F3": float(n_f4 / n_f3_pids) if n_f3_pids else 0.0,
            "rate_F5_over_F4": float(n_f5_hn / n_f4) if n_f4 else 0.0,
            "rate_F7_coarse_over_F5": float(n_coarse_u / n_f5_hn) if n_f5_hn else 0.0,
            "rate_F7_fine_over_F4": float(n_fine_u / n_f4) if n_f4 else 0.0,
            "rate_F7_all_over_F3": float(n_all_u / n_f3_pids) if n_f3_pids else 0.0,
        },
        "iter_stats": iter_stats,
        "U_obs_breakdown": u_obs,
        "U_landmark_breakdown": u_lm,
        "invariants": invariants,
    }

    aux = {
        "s_ref": s_ref,
        "pid_has_n_map": pid_has_n_map,
        "pid_active_coarse": pid_active_coarse,
        "pid_active_fine": pid_active_fine,
        "pid_active_all": all_union_pids,
        "pid_w_eff_last": pid_w_eff_last,
        "f5_has_n_pids": f5_has_n_pids,
        "f5_no_n_pids": f5_no_n_pids,
        "last_fine_pids": set(int(p) for p in np.unique(np.asarray(z107[f"it{fine_iters[-1]['iter']}_pid"], dtype=np.int64)).tolist()) if fine_iters else set(),
    }
    return survival, aux


# ---------------------------------------------------------------------------
# Phase 2: Verified Track Reconstruction & Conflict Auditing (T0..T4)
# ---------------------------------------------------------------------------
def _reconstruct_verified_tracks(
    db_data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    node_pid = db_data["node_pid"]
    node_is_reg = db_data["node_is_reg"]
    node_img_id = db_data["node_img_id"]
    n_nodes = int(node_pid.size)

    eu = db_data["edge_u_raw"]
    ev = db_data["edge_v_raw"]
    n_edges_raw = int(eu.size)

    # Audit self-loops & duplicate undirected edges
    if n_edges_raw > 0:
        self_mask = eu == ev
        n_self_loops = int(np.sum(self_mask))
        if n_self_loops > 0:
            keep = ~self_mask
            eu = eu[keep]
            ev = ev[keep]

        # Encode undirected edge as uint64 key (n_nodes is typically < 2e7 -> safe up to 4e9)
        keys = eu.astype(np.uint64) * np.uint64(max(n_nodes, 1)) + ev.astype(np.uint64)
        uniq_keys = np.unique(keys)
        n_edges_uniq = int(uniq_keys.size)
        n_dup_edges = int(eu.size) - n_edges_uniq
        ue_u = (uniq_keys // np.uint64(max(n_nodes, 1))).astype(np.int32)
        ue_v = (uniq_keys % np.uint64(max(n_nodes, 1))).astype(np.int32)
        del keys, uniq_keys

        # Connected components via C-speed scipy csgraph
        ones = np.ones(n_edges_uniq, dtype=np.uint8)
        adj = coo_matrix((ones, (ue_u, ue_v)), shape=(n_nodes, n_nodes)).tocsr()
        n_comps, labels = connected_components(csgraph=adj, directed=False, return_labels=True)
        del adj, ones
    else:
        n_self_loops = 0
        n_edges_uniq = 0
        n_dup_edges = 0
        ue_u = np.empty(0, dtype=np.int32)
        ue_v = np.empty(0, dtype=np.int32)
        n_comps = n_nodes
        labels = np.arange(n_nodes, dtype=np.int32)

    # Group nodes by component via argsort(labels) -> CSR slices
    order = np.argsort(labels, kind="mergesort")
    lbl_sorted = labels[order]
    comp_counts = np.bincount(lbl_sorted, minlength=n_comps).astype(np.int64)
    comp_starts = np.zeros(n_comps + 1, dtype=np.int64)
    np.cumsum(comp_counts, out=comp_starts[1:])

    # Verified pair count per component (each unique edge stays inside one component)
    comp_edge_cnt = np.bincount(labels[ue_u], minlength=n_comps).astype(np.int32) if n_edges_uniq > 0 else np.zeros(n_comps, dtype=np.int32)
    del labels

    # Vectorized fast pass: singletons (len==1) and non-singletons
    # Class codes: 0=T0, 1=T1, 2=T2, 3=T3, 4=T4
    comp_cls = np.full(n_comps, 4, dtype=np.int8)
    comp_single_pid = np.full(n_comps, -1, dtype=np.int64)
    comp_n_reg_imgs = np.zeros(n_comps, dtype=np.int32)
    comp_n_uniq_imgs = np.ones(n_comps, dtype=np.int32)

    # Audit counters
    n_same_img_dup = 0
    n_pid_conflict = 0
    n_oversized = 0
    n_t4_with_pid = 0
    n_t2_ge2_reg_imgs = 0
    n_t2_lt2_reg_imgs = 0
    max_comp_size = int(comp_counts.max()) if comp_counts.size else 0
    max_obs_per_img_global = 1

    # Singletons that somehow have a PID
    s1_mask = comp_counts == 1
    if np.any(s1_mask):
        s1_nodes = order[comp_starts[:-1][s1_mask]]
        n_t4_with_pid = int(np.sum(node_pid[s1_nodes] >= 0))
        comp_n_reg_imgs[s1_mask] = node_is_reg[s1_nodes].astype(np.int32)

    multi_cids = np.flatnonzero(comp_counts >= 2)
    for cid in multi_cids.tolist():
        s0 = int(comp_starts[cid])
        s1 = int(comp_starts[cid + 1])
        c_len = s1 - s0
        nodes = order[s0:s1]

        imgs = node_img_id[nodes]
        # Fast unique check for small arrays
        if c_len == 2:
            same_dup = bool(imgs[0] == imgs[1])
            n_u_img = 1 if same_dup else 2
            max_per_img = 2 if same_dup else 1
            r0 = bool(node_is_reg[nodes[0]])
            r1 = bool(node_is_reg[nodes[1]])
            n_r_img = int(r0) + (int(r1) if not same_dup else 0)
            p0 = int(node_pid[nodes[0]])
            p1 = int(node_pid[nodes[1]])
            if p0 >= 0 and p1 >= 0:
                if p0 == p1:
                    n_dpid = 1
                    spid = p0
                    n_linked = 2
                else:
                    n_dpid = 2
                    spid = -1
                    n_linked = 2
            elif p0 >= 0:
                n_dpid = 1
                spid = p0
                n_linked = 1
            elif p1 >= 0:
                n_dpid = 1
                spid = p1
                n_linked = 1
            else:
                n_dpid = 0
                spid = -1
                n_linked = 0
        else:
            u_imgs, u_cnts = np.unique(imgs, return_counts=True)
            n_u_img = int(u_imgs.size)
            max_per_img = int(u_cnts.max())
            same_dup = n_u_img < c_len
            rmask = node_is_reg[nodes]
            n_r_img = int(np.unique(imgs[rmask]).size) if np.any(rmask) else 0
            pids = node_pid[nodes]
            valid_pids = pids[pids >= 0]
            n_linked = int(valid_pids.size)
            if n_linked == 0:
                n_dpid = 0
                spid = -1
            else:
                p_first = valid_pids[0]
                if np.all(valid_pids == p_first):
                    n_dpid = 1
                    spid = int(p_first)
                else:
                    n_dpid = int(np.unique(valid_pids).size)
                    spid = -1

        comp_n_uniq_imgs[cid] = n_u_img
        comp_n_reg_imgs[cid] = n_r_img
        if max_per_img > max_obs_per_img_global:
            max_obs_per_img_global = max_per_img

        pid_conf = n_dpid >= 2
        oversz = c_len > OVERSIZED_TRACK_THRESH
        if same_dup:
            n_same_img_dup += 1
        if pid_conf:
            n_pid_conflict += 1
        if oversz:
            n_oversized += 1

        if same_dup or pid_conf or oversz:
            comp_cls[cid] = 3  # T3
        elif n_dpid == 1:
            comp_single_pid[cid] = spid
            if n_linked == c_len:
                comp_cls[cid] = 0  # T0
            else:
                comp_cls[cid] = 1  # T1
        else:
            # n_dpid == 0 and not same_dup => n_u_img == c_len >= 2
            comp_cls[cid] = 2  # T2
            if n_r_img >= 2:
                n_t2_ge2_reg_imgs += 1
            else:
                n_t2_lt2_reg_imgs += 1

    # Summarize T0..T4 counts & length histograms
    cls_names = ["T0_fully_reconstructed", "T1_partially_reconstructed", "T2_unreconstructed", "T3_conflict_ambiguous", "T4_singleton"]
    t_summary: dict[str, Any] = {}
    tot_comps = 0
    tot_obs = 0
    for code, cname in enumerate(cls_names):
        m = comp_cls == code
        lens = comp_counts[m]
        nc = int(lens.size)
        no = int(lens.sum())
        tot_comps += nc
        tot_obs += no
        t_summary[cname] = {
            "n_tracks": nc,
            "n_obs": no,
            "len_hist": _len_histogram(lens),
        }

    # Check how many distinct PIDs are covered by T0+T1 vs points3D.bin
    t01_pids = comp_single_pid[(comp_cls == 0) | (comp_cls == 1)]
    n_t01_uniq_pids = int(np.unique(t01_pids[t01_pids >= 0]).size) if t01_pids.size else 0

    # Map valid pid -> component id (for T0/T1; if conflict/multiple keep largest)
    pid_to_cid: dict[int, int] = {}
    t01_cids = np.flatnonzero((comp_cls == 0) | (comp_cls == 1))
    for cid in t01_cids.tolist():
        p = int(comp_single_pid[cid])
        prev = pid_to_cid.get(p)
        if prev is None or comp_counts[cid] > comp_counts[prev]:
            pid_to_cid[p] = cid

    track_report = {
        "edge_audit": {
            "n_raw_verified_edges": n_edges_raw,
            "n_self_loop_edges": n_self_loops,
            "n_unique_verified_edges": n_edges_uniq,
            "n_duplicate_verified_edges": n_dup_edges,
            "n_total_components": int(n_comps),
            "oversized_threshold": OVERSIZED_TRACK_THRESH,
        },
        "conflict_audit": {
            "n_same_image_dup_tracks": n_same_img_dup,
            "n_pid_conflict_tracks": n_pid_conflict,
            "n_oversized_tracks": n_oversized,
            "n_t4_singleton_with_pid": n_t4_with_pid,
            "max_component_size": max_comp_size,
            "max_obs_per_img_in_any_track": max_obs_per_img_global,
        },
        "t2_registration_split": {
            "n_t2_ge2_reg_imgs": n_t2_ge2_reg_imgs,
            "n_t2_lt2_reg_imgs": n_t2_lt2_reg_imgs,
        },
        "classes": t_summary,
        "invariants": {
            "sum_tracks_equals_total_components": tot_comps == int(n_comps),
            "sum_obs_equals_total_keypoints": tot_obs == n_nodes,
            "n_t0_plus_t1_unique_pids": n_t01_uniq_pids,
        },
    }

    del ue_u, ue_v
    track_data = {
        "order": order,
        "comp_starts": comp_starts,
        "comp_counts": comp_counts,
        "comp_cls": comp_cls,
        "comp_single_pid": comp_single_pid,
        "comp_n_reg_imgs": comp_n_reg_imgs,
        "comp_n_uniq_imgs": comp_n_uniq_imgs,
        "comp_edge_cnt": comp_edge_cnt,
        "pid_to_cid": pid_to_cid,
    }
    return track_report, track_data


# ---------------------------------------------------------------------------
# Phase 3: Diagnostic Multi-View SVD DLT Triangulation & Reason Assignment
# ---------------------------------------------------------------------------
def _undistort_to_norm_xy(
    u: float,
    v: float,
    cam: dict[str, Any],
) -> tuple[float, float]:
    """Convert pixel coords to normalized camera plane coords (exact for PINHOLE)."""
    xn = (u - cam["cx"]) / cam["fx"]
    yn = (v - cam["cy"]) / cam["fy"]
    return xn, yn


def _triangulate_and_score_track(
    nodes: np.ndarray,
    node_img_id: np.ndarray,
    node_kp_idx: np.ndarray,
    node_fid: np.ndarray,
    kp_xy: np.ndarray,
    cam_pose: dict[int, dict[str, Any]],
    s_ref: float,
    n_verified_pairs: int,
    has_conflict: bool = False,
) -> dict[str, Any]:
    """Multi-view SVD DLT triangulation + geometric quality diagnostics on one track."""
    n_obs_total = int(nodes.size)
    # Gather registered observations (one per image_id if duplicates exist? keep all for DLT unless conflict)
    reg_iids: list[int] = []
    reg_u: list[float] = []
    reg_v: list[float] = []
    reg_fids: list[int] = []
    dist_pp: list[float] = []
    u_norms: list[float] = []
    v_norms: list[float] = []

    for nd in nodes.tolist():
        iid = int(node_img_id[nd])
        cp = cam_pose.get(iid)
        if cp is None:
            continue
        u = float(kp_xy[nd, 0])
        v = float(kp_xy[nd, 1])
        reg_iids.append(iid)
        reg_u.append(u)
        reg_v.append(v)
        reg_fids.append(int(cp["fid"]))
        dx = u - cp["cx"]
        dy = v - cp["cy"]
        dist_pp.append(math.hypot(dx, dy))
        u_norms.append(u / max(cp["width"], 1))
        v_norms.append(v / max(cp["height"], 1))

    n_reg = len(reg_iids)
    n_uniq_reg = len(set(reg_iids))

    if n_reg > 0:
        span_frames = int(max(reg_fids) - min(reg_fids))
        dist_pp_mean = float(np.mean(dist_pp))
        dist_pp_min = float(np.min(dist_pp))
        mean_u_norm = float(np.mean(u_norms))
        mean_v_norm = float(np.mean(v_norms))
    else:
        span_frames = 0
        dist_pp_mean = float("nan")
        dist_pp_min = float("nan")
        mean_u_norm = float("nan")
        mean_v_norm = float("nan")

    if n_uniq_reg < 2:
        return {
            "n_obs_total": n_obs_total,
            "n_reg": n_reg,
            "span_frames": span_frames,
            "baseline_raw": 0.0,
            "baseline_m": 0.0,
            "parallax_deg": 0.0,
            "parallax_med_deg": 0.0,
            "dist_pp_mean_px": dist_pp_mean,
            "dist_pp_min_px": dist_pp_min,
            "mean_u_norm": mean_u_norm,
            "mean_v_norm": mean_v_norm,
            "n_verified_pairs": n_verified_pairs,
            "dlt_ok": False,
            "all_pos_depth": False,
            "xyz_raw": np.array([np.nan, np.nan, np.nan], dtype=np.float64),
            "reproj_med_px": float("nan"),
            "reproj_max_px": float("nan"),
            "dlt_cond": float("nan"),
            "est_reason": EST_REASON_MAP["geometric_conflict"] if has_conflict else EST_REASON_MAP["reconstruction_connectivity"],
        }

    # Build camera centers and DLT matrix A (2*k, 4) in normalized coordinates
    # Cap DLT views for gigantic tracks to keep SVD O(1) while still evaluating reprojection across views
    if n_reg > 40:
        sel = np.linspace(0, n_reg - 1, 40).round().astype(np.int64)
    else:
        sel = np.arange(n_reg, dtype=np.int64)

    k = int(sel.size)
    centers = np.empty((k, 3), dtype=np.float64)
    A = np.empty((2 * k, 4), dtype=np.float64)
    R_list = np.empty((k, 3, 3), dtype=np.float64)
    t_list = np.empty((k, 3), dtype=np.float64)
    uv_arr = np.empty((k, 2), dtype=np.float64)
    fx_arr = np.empty(k, dtype=np.float64)
    fy_arr = np.empty(k, dtype=np.float64)
    cx_arr = np.empty(k, dtype=np.float64)
    cy_arr = np.empty(k, dtype=np.float64)

    for j, idx in enumerate(sel.tolist()):
        cp = cam_pose[reg_iids[idx]]
        P = cp["P_cw"]
        u = reg_u[idx]
        v = reg_v[idx]
        xn, yn = _undistort_to_norm_xy(u, v, cp)
        A[2 * j] = xn * P[2] - P[0]
        A[2 * j + 1] = yn * P[2] - P[1]
        centers[j] = cp["C_w"]
        R_list[j] = cp["R_cw"]
        t_list[j] = cp["t_cw"]
        uv_arr[j, 0] = u
        uv_arr[j, 1] = v
        fx_arr[j] = cp["fx"]
        fy_arr[j] = cp["fy"]
        cx_arr[j] = cp["cx"]
        cy_arr[j] = cp["cy"]

    # Max pairwise baseline
    if k == 2:
        baseline_raw = float(np.linalg.norm(centers[0] - centers[1]))
    else:
        # Subsample up to DLT_MAX_VIEWS_PAIRWISE for pairwise ops
        p_idx = np.linspace(0, k - 1, min(k, DLT_MAX_VIEWS_PAIRWISE)).round().astype(np.int64)
        cp_sub = centers[p_idx]
        diffs = cp_sub[:, None, :] - cp_sub[None, :, :]
        dists = np.linalg.norm(diffs, axis=2)
        baseline_raw = float(dists.max())
    baseline_m = baseline_raw * s_ref

    # Solve A @ X = 0 via SVD
    _, svals, vt = np.linalg.svd(A, full_matrices=False)
    cond = float(svals[0] / max(svals[2], 1e-12)) if svals.size >= 3 else float("inf")
    xh = vt[-1]
    w_hom = float(xh[3])

    if not np.all(np.isfinite(xh)) or abs(w_hom) <= 1e-9:
        return {
            "n_obs_total": n_obs_total,
            "n_reg": n_reg,
            "span_frames": span_frames,
            "baseline_raw": baseline_raw,
            "baseline_m": baseline_m,
            "parallax_deg": 0.0,
            "parallax_med_deg": 0.0,
            "dist_pp_mean_px": dist_pp_mean,
            "dist_pp_min_px": dist_pp_min,
            "mean_u_norm": mean_u_norm,
            "mean_v_norm": mean_v_norm,
            "n_verified_pairs": n_verified_pairs,
            "dlt_ok": False,
            "all_pos_depth": False,
            "xyz_raw": np.array([np.nan, np.nan, np.nan], dtype=np.float64),
            "reproj_med_px": float("nan"),
            "reproj_max_px": float("nan"),
            "dlt_cond": cond,
            "est_reason": EST_REASON_MAP["geometric_conflict"] if has_conflict else EST_REASON_MAP["negative_depth"],
        }

    X_w = xh[:3] / w_hom
    if not np.all(np.isfinite(X_w)):
        all_pos_depth = False
        reproj_med = float("nan")
        reproj_max = float("nan")
        parallax_max = 0.0
        parallax_med = 0.0
        dlt_ok = False
        max_depth_m = float("inf")
    else:
        # Project into all k views
        X_c = np.einsum("kij,j->ki", R_list, X_w) + t_list
        depths = X_c[:, 2]
        all_pos_depth = bool(np.all(depths > 1e-6))
        max_depth_m = float(np.max(np.abs(depths)) * s_ref)

        safe_z = np.where(np.abs(depths) > 1e-9, depths, 1e-9)
        u_proj = fx_arr * (X_c[:, 0] / safe_z) + cx_arr
        v_proj = fy_arr * (X_c[:, 1] / safe_z) + cy_arr
        err = np.hypot(u_proj - uv_arr[:, 0], v_proj - uv_arr[:, 1])
        reproj_med = float(np.median(err))
        reproj_max = float(np.max(err))

        # Triangulation angle between viewing rays from camera centers to X_w
        if k == 2:
            r0 = X_w - centers[0]
            r1 = X_w - centers[1]
            n0 = float(np.linalg.norm(r0))
            n1 = float(np.linalg.norm(r1))
            if n0 > 1e-9 and n1 > 1e-9:
                cang = float(np.clip(np.dot(r0, r1) / (n0 * n1), -1.0, 1.0))
                ang = math.degrees(math.acos(cang))
            else:
                ang = 0.0
            parallax_max = ang
            parallax_med = ang
        else:
            p_idx = np.linspace(0, k - 1, min(k, DLT_MAX_VIEWS_PAIRWISE)).round().astype(np.int64)
            rays = X_w[None, :] - centers[p_idx]
            norms = np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
            rays_u = rays / norms
            dots = np.clip(rays_u @ rays_u.T, -1.0, 1.0)
            iu, ju = np.triu_indices(rays_u.shape[0], k=1)
            angs = np.rad2deg(np.arccos(dots[iu, ju]))
            parallax_max = float(angs.max()) if angs.size else 0.0
            parallax_med = float(np.median(angs)) if angs.size else 0.0

        dlt_ok = bool(
            all_pos_depth
            and np.isfinite(reproj_med)
            and reproj_med < DLT_OK_MED_REPROJ_PX
            and max_depth_m < DLT_OK_MAX_DEPTH_M
        )

    # Estimated rejection reason (strictly diagnostic heuristic, NOT COLMAP internal log)
    if has_conflict:
        reason = EST_REASON_MAP["geometric_conflict"]
    elif not all_pos_depth:
        reason = EST_REASON_MAP["negative_depth"]
    elif parallax_max < LOW_PARALLAX_DEG:
        reason = EST_REASON_MAP["low_parallax_candidate"]
    elif (not np.isfinite(reproj_med)) or reproj_med > DLT_MED_REPROJ_ERR_THRESH_PX or reproj_max > DLT_MAX_REPROJ_ERR_THRESH_PX:
        reason = EST_REASON_MAP["high_reprojection_error"]
    elif n_reg == 2:
        reason = EST_REASON_MAP["short_track_candidate"]
    else:
        reason = EST_REASON_MAP["unknown"]

    return {
        "n_obs_total": n_obs_total,
        "n_reg": n_reg,
        "span_frames": span_frames,
        "baseline_raw": baseline_raw,
        "baseline_m": baseline_m,
        "parallax_deg": parallax_max,
        "parallax_med_deg": parallax_med,
        "dist_pp_mean_px": dist_pp_mean,
        "dist_pp_min_px": dist_pp_min,
        "mean_u_norm": mean_u_norm,
        "mean_v_norm": mean_v_norm,
        "n_verified_pairs": n_verified_pairs,
        "dlt_ok": dlt_ok,
        "all_pos_depth": all_pos_depth,
        "xyz_raw": X_w if np.all(np.isfinite(X_w)) else np.array([np.nan, np.nan, np.nan], dtype=np.float64),
        "reproj_med_px": reproj_med,
        "reproj_max_px": reproj_max,
        "dlt_cond": cond,
        "est_reason": reason,
    }


def _summarize_diag_list(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {"n_evaluated": 0}
    par = np.array([r["parallax_deg"] for r in recs], dtype=np.float64)
    par_med = np.array([r["parallax_med_deg"] for r in recs], dtype=np.float64)
    base_m = np.array([r["baseline_m"] for r in recs], dtype=np.float64)
    span = np.array([r["span_frames"] for r in recs], dtype=np.float64)
    reproj = np.array([r["reproj_med_px"] for r in recs], dtype=np.float64)
    reproj_max = np.array([r["reproj_max_px"] for r in recs], dtype=np.float64)
    tlen = np.array([r["n_obs_total"] for r in recs], dtype=np.int64)
    vpairs = np.array([r["n_verified_pairs"] for r in recs], dtype=np.float64)
    dist_pp = np.array([r["dist_pp_mean_px"] for r in recs], dtype=np.float64)
    dlt_ok = np.array([r["dlt_ok"] for r in recs], dtype=bool)
    pos_d = np.array([r["all_pos_depth"] for r in recs], dtype=bool)
    reasons = np.array([r["est_reason"] for r in recs], dtype=np.int64)
    u_norm = np.array([r["mean_u_norm"] for r in recs], dtype=np.float64)
    v_norm = np.array([r["mean_v_norm"] for r in recs], dtype=np.float64)

    fin_uv = np.isfinite(u_norm) & np.isfinite(v_norm)
    region_h3x3 = np.zeros((3, 3), dtype=np.int64)
    if np.any(fin_uv):
        bx = np.clip((u_norm[fin_uv] * 3.0).astype(np.int64), 0, 2)
        by = np.clip((v_norm[fin_uv] * 3.0).astype(np.int64), 0, 2)
        for ix, iy in zip(bx.tolist(), by.tolist()):
            region_h3x3[iy, ix] += 1

    return {
        "n_evaluated": len(recs),
        "dlt_ok_count": int(np.sum(dlt_ok)),
        "dlt_ok_frac": float(np.mean(dlt_ok)),
        "all_pos_depth_frac": float(np.mean(pos_d)),
        "low_parallax_lt_2deg_count": int(np.sum(par < LOW_PARALLAX_DEG)),
        "low_parallax_lt_2deg_frac": float(np.mean(par < LOW_PARALLAX_DEG)),
        "short_track_len2_count": int(np.sum(tlen == 2)),
        "short_track_len2_frac": float(np.mean(tlen == 2)),
        "track_len_hist": _len_histogram(tlen),
        "parallax_max_deg_pct": _safe_pct(par, (5, 10, 25, 50, 75, 90, 95)),
        "parallax_med_deg_pct": _safe_pct(par_med, (10, 25, 50, 75, 90)),
        "baseline_m_pct": _safe_pct(base_m, (10, 25, 50, 75, 90)),
        "span_frames_pct": _safe_pct(span, (10, 25, 50, 75, 90)),
        "reproj_med_px_pct": _safe_pct(reproj, (10, 25, 50, 75, 90, 95)),
        "reproj_max_px_pct": _safe_pct(reproj_max, (10, 25, 50, 75, 90, 95)),
        "verified_pairs_pct": _safe_pct(vpairs, (10, 25, 50, 75, 90)),
        "dist_pp_mean_px_pct": _safe_pct(dist_pp, (10, 25, 50, 75, 90)),
        "region_grid_3x3_rows_top_to_bot": region_h3x3.tolist(),
        "estimated_reason_counts": _reason_histogram(reasons),
    }


def _build_groups_and_dlt(
    seq: str,
    db_data: dict[str, Any],
    survival_aux: dict[str, Any],
    track_data: dict[str, Any],
    max_t2_tracks: int | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    seed_base = 11300 + int(seq)
    s_ref = survival_aux["s_ref"]
    pid_to_cid = track_data["pid_to_cid"]
    pid_has_n_map = survival_aux["pid_has_n_map"]
    pid_active_coarse = survival_aux["pid_active_coarse"]
    pid_active_fine = survival_aux["pid_active_fine"]
    pid_w_eff_last = survival_aux["pid_w_eff_last"]
    last_fine_pids = survival_aux["last_fine_pids"]
    pts3d = db_data["pts3d"]

    order = track_data["order"]
    comp_starts = track_data["comp_starts"]
    comp_counts = track_data["comp_counts"]
    comp_cls = track_data["comp_cls"]
    comp_single_pid = track_data["comp_single_pid"]
    comp_n_reg_imgs = track_data["comp_n_reg_imgs"]
    comp_edge_cnt = track_data["comp_edge_cnt"]

    node_img_id = db_data["node_img_id"]
    node_kp_idx = db_data["node_kp_idx"]
    node_fid = db_data["node_fid"]
    node_is_reg = db_data["node_is_reg"]
    kp_xy = db_data["kp_xy"]
    cam_pose = db_data["cam_pose"]

    # Helper to gather unique component IDs for PID groups
    def _cids_for_pids(pid_iter: set[int]) -> np.ndarray:
        cids = [pid_to_cid[p] for p in sorted(pid_iter) if p in pid_to_cid and comp_n_reg_imgs[pid_to_cid[p]] >= 2]
        return np.array(cids, dtype=np.int64)

    # G0: active Surface landmark tracks (prioritize final Fine it5 active, then remaining Fine/Coarse union)
    g0_pool_pids = last_fine_pids if len(last_fine_pids) >= SAMPLE_CAPS[0] else (pid_active_fine | pid_active_coarse)
    g0_pool = _cids_for_pids(g0_pool_pids)
    g0_sel = _stratified_sample_indices(g0_pool, comp_counts[g0_pool] if g0_pool.size else np.empty(0), SAMPLE_CAPS[0], seed_base + 0)

    # G1: reconstructed invalid PCA normal (has_n == False in sfm_cache)
    g1_pool = _cids_for_pids(survival_aux["f5_no_n_pids"])
    g1_sel = _stratified_sample_indices(g1_pool, comp_counts[g1_pool] if g1_pool.size else np.empty(0), SAMPLE_CAPS[1], seed_base + 1)

    # G2: reconstructed with valid PCA normal, rejected by Surface correspondence (never active in Coarse)
    g2_pool_pids = survival_aux["f5_has_n_pids"] - pid_active_coarse
    g2_pool = _cids_for_pids(g2_pool_pids)
    g2_sel = _stratified_sample_indices(g2_pool, comp_counts[g2_pool] if g2_pool.size else np.empty(0), SAMPLE_CAPS[2], seed_base + 2)

    # G3: T1 partially reconstructed verified tracks (>=2 reg views)
    g3_pool = np.flatnonzero((comp_cls == 1) & (comp_n_reg_imgs >= 2))
    g3_sel = _stratified_sample_indices(g3_pool, comp_counts[g3_pool] if g3_pool.size else np.empty(0), SAMPLE_CAPS[3], seed_base + 3)

    # G4: T2 completely unreconstructed verified tracks (>=2 reg views)
    t2_all_reg = np.flatnonzero((comp_cls == 2) & (comp_n_reg_imgs >= 2))
    n_t2_total_reg = int(t2_all_reg.size)
    if max_t2_tracks is not None and max_t2_tracks > 0 and n_t2_total_reg > max_t2_tracks:
        t2_eval_cids = _stratified_sample_indices(t2_all_reg, comp_counts[t2_all_reg], max_t2_tracks, seed_base + 40)
        t2_capped = True
    else:
        t2_eval_cids = t2_all_reg
        t2_capped = False

    # Evaluate DLT on ALL t2_eval_cids (for full diagnostic summary!), then sample up to SAMPLE_CAPS[4] for NPZ
    t2_recs: list[dict[str, Any]] = []
    for cid in t2_eval_cids.tolist():
        s0, s1 = int(comp_starts[cid]), int(comp_starts[cid + 1])
        rec = _triangulate_and_score_track(
            order[s0:s1], node_img_id, node_kp_idx, node_fid, kp_xy, cam_pose, s_ref, int(comp_edge_cnt[cid]), has_conflict=False
        )
        t2_recs.append(rec)

    t2_summary_all = _summarize_diag_list(t2_recs)
    t2_summary_all["n_t2_total_ge2_reg"] = n_t2_total_reg
    t2_summary_all["max_t2_tracks_cap"] = max_t2_tracks
    t2_summary_all["was_capped"] = t2_capped

    # Choose G4 stored tracks from t2_eval_cids (stratified on track_len so G5/G6 are well represented)
    if t2_eval_cids.size <= SAMPLE_CAPS[4]:
        g4_pos = np.arange(t2_eval_cids.size, dtype=np.int64)
    else:
        g4_pos = _stratified_sample_indices(
            np.arange(t2_eval_cids.size, dtype=np.int64),
            comp_counts[t2_eval_cids],
            SAMPLE_CAPS[4],
            seed_base + 4,
        )
    g4_sel = t2_eval_cids[g4_pos]
    g4_precomputed = {int(t2_eval_cids[p]): t2_recs[int(p)] for p in g4_pos.tolist()}

    # Build flat CSR export across G0..G4 (G5/G6 are subsets of G4 flagged cleanly without duplicate rows)
    group_sels: list[tuple[int, np.ndarray]] = [
        (0, g0_sel),
        (1, g1_sel),
        (2, g2_sel),
        (3, g3_sel),
        (4, g4_sel),
    ]

    obs_fid_list: list[np.ndarray] = []
    obs_u_list: list[np.ndarray] = []
    obs_v_list: list[np.ndarray] = []
    obs_kp_list: list[np.ndarray] = []
    obs_img_list: list[np.ndarray] = []

    tr_start_list: list[int] = []
    tr_len_list: list[int] = []
    tr_n_obs_total_list: list[int] = []
    tr_group_list: list[int] = []
    tr_pid_list: list[int] = []
    tr_parallax_list: list[float] = []
    tr_parallax_med_list: list[float] = []
    tr_baseline_list: list[float] = []
    tr_span_list: list[int] = []
    tr_vpairs_list: list[int] = []
    tr_dist_pp_list: list[float] = []
    tr_dlt_ok_list: list[bool] = []
    tr_all_pos_depth_list: list[bool] = []
    tr_dlt_xyz_list: list[np.ndarray] = []
    tr_colmap_xyz_list: list[np.ndarray] = []
    tr_reproj_list: list[float] = []
    tr_reproj_max_list: list[float] = []
    tr_cond_list: list[float] = []
    tr_reason_list: list[int] = []
    tr_has_n_list: list[int] = []
    tr_act_coarse_list: list[bool] = []
    tr_act_fine_list: list[bool] = []
    tr_w_eff_list: list[float] = []

    per_group_recs: dict[int, list[dict[str, Any]]] = {g: [] for g in range(5)}
    cur_obs_offset = 0

    for gid, cids in group_sels:
        for cid in cids.tolist():
            s0, s1 = int(comp_starts[cid]), int(comp_starts[cid + 1])
            nodes = order[s0:s1]
            # Store registered observations only (with exact fid, kp_idx, img_id, u, v)
            reg_nodes = nodes[node_is_reg[nodes]]
            if reg_nodes.size < 2:
                continue

            if gid == 4 and cid in g4_precomputed:
                rec = g4_precomputed[cid]
            else:
                rec = _triangulate_and_score_track(
                    nodes, node_img_id, node_kp_idx, node_fid, kp_xy, cam_pose, s_ref, int(comp_edge_cnt[cid]), has_conflict=False
                )

            per_group_recs[gid].append(rec)

            n_reg_obs = int(reg_nodes.size)
            obs_fid_list.append(node_fid[reg_nodes].astype(np.int32))
            obs_u_list.append(kp_xy[reg_nodes, 0].astype(np.float32))
            obs_v_list.append(kp_xy[reg_nodes, 1].astype(np.float32))
            obs_kp_list.append(node_kp_idx[reg_nodes].astype(np.int32))
            obs_img_list.append(node_img_id[reg_nodes].astype(np.int32))

            pid = int(comp_single_pid[cid])
            tr_start_list.append(cur_obs_offset)
            tr_len_list.append(n_reg_obs)
            tr_n_obs_total_list.append(rec["n_obs_total"])
            tr_group_list.append(gid)
            tr_pid_list.append(pid)
            tr_parallax_list.append(rec["parallax_deg"])
            tr_parallax_med_list.append(rec["parallax_med_deg"])
            tr_baseline_list.append(rec["baseline_m"])
            tr_span_list.append(rec["span_frames"])
            tr_vpairs_list.append(rec["n_verified_pairs"])
            tr_dist_pp_list.append(rec["dist_pp_mean_px"])
            tr_dlt_ok_list.append(rec["dlt_ok"])
            tr_all_pos_depth_list.append(rec["all_pos_depth"])
            tr_dlt_xyz_list.append(rec["xyz_raw"])
            if pid >= 0 and pid in pts3d:
                tr_colmap_xyz_list.append(pts3d[pid]["xyz"])
            else:
                tr_colmap_xyz_list.append(np.array([np.nan, np.nan, np.nan], dtype=np.float64))
            tr_reproj_list.append(rec["reproj_med_px"])
            tr_reproj_max_list.append(rec["reproj_max_px"])
            tr_cond_list.append(rec["dlt_cond"])
            tr_reason_list.append(rec["est_reason"])

            if pid >= 0 and pid in pid_has_n_map:
                tr_has_n_list.append(1 if pid_has_n_map[pid] else 0)
            else:
                tr_has_n_list.append(-1)
            tr_act_coarse_list.append(bool(pid >= 0 and pid in pid_active_coarse))
            tr_act_fine_list.append(bool(pid >= 0 and pid in pid_active_fine))
            tr_w_eff_list.append(float(pid_w_eff_last.get(pid, float("nan"))) if pid >= 0 else float("nan"))

            cur_obs_offset += n_reg_obs

    # Pack NPZ arrays
    if cur_obs_offset > 0:
        obs_fid = np.concatenate(obs_fid_list)
        obs_u = np.concatenate(obs_u_list)
        obs_v = np.concatenate(obs_v_list)
        obs_kp_idx = np.concatenate(obs_kp_list)
        obs_img_id = np.concatenate(obs_img_list)
    else:
        obs_fid = np.empty(0, dtype=np.int32)
        obs_u = np.empty(0, dtype=np.float32)
        obs_v = np.empty(0, dtype=np.float32)
        obs_kp_idx = np.empty(0, dtype=np.int32)
        obs_img_id = np.empty(0, dtype=np.int32)

    tr_group = np.array(tr_group_list, dtype=np.int8)
    tr_len = np.array(tr_len_list, dtype=np.int32)
    tr_parallax_deg = np.array(tr_parallax_list, dtype=np.float64)
    is_low_parallax = (tr_parallax_deg < LOW_PARALLAX_DEG)
    is_short_track = (tr_len == 2)

    g5_track_idx = np.flatnonzero((tr_group == 4) & is_low_parallax).astype(np.int32)
    g6_track_idx = np.flatnonzero((tr_group == 4) & is_short_track).astype(np.int32)

    npz_payload: dict[str, np.ndarray] = {
        "obs_fid": obs_fid,
        "obs_u": obs_u,
        "obs_v": obs_v,
        "obs_kp_idx": obs_kp_idx,
        "obs_img_id": obs_img_id,
        "tr_start": np.array(tr_start_list, dtype=np.int64),
        "tr_len": tr_len,
        "tr_n_obs_total": np.array(tr_n_obs_total_list, dtype=np.int32),
        "tr_group": tr_group,
        "tr_pid": np.array(tr_pid_list, dtype=np.int64),
        "tr_parallax_deg": tr_parallax_deg,
        "tr_parallax_med_deg": np.array(tr_parallax_med_list, dtype=np.float64),
        "tr_baseline_m": np.array(tr_baseline_list, dtype=np.float64),
        "tr_span_frames": np.array(tr_span_list, dtype=np.int32),
        "tr_n_verified_pairs": np.array(tr_vpairs_list, dtype=np.int32),
        "tr_dist_pp_mean_px": np.array(tr_dist_pp_list, dtype=np.float64),
        "tr_dlt_ok": np.array(tr_dlt_ok_list, dtype=bool),
        "tr_all_pos_depth": np.array(tr_all_pos_depth_list, dtype=bool),
        "tr_dlt_xyz_raw": np.array(tr_dlt_xyz_list, dtype=np.float64).reshape(-1, 3) if tr_dlt_xyz_list else np.empty((0, 3), dtype=np.float64),
        "tr_colmap_xyz_raw": np.array(tr_colmap_xyz_list, dtype=np.float64).reshape(-1, 3) if tr_colmap_xyz_list else np.empty((0, 3), dtype=np.float64),
        "tr_dlt_reproj_px": np.array(tr_reproj_list, dtype=np.float64),
        "tr_dlt_reproj_max_px": np.array(tr_reproj_max_list, dtype=np.float64),
        "tr_dlt_cond": np.array(tr_cond_list, dtype=np.float64),
        "tr_est_reason": np.array(tr_reason_list, dtype=np.int8),
        "tr_has_n": np.array(tr_has_n_list, dtype=np.int8),
        "tr_active_coarse": np.array(tr_act_coarse_list, dtype=bool),
        "tr_active_fine": np.array(tr_act_fine_list, dtype=bool),
        "tr_w_eff_last": np.array(tr_w_eff_list, dtype=np.float64),
        "is_low_parallax": is_low_parallax,
        "is_short_track": is_short_track,
        "g5_track_idx": g5_track_idx,
        "g6_track_idx": g6_track_idx,
    }

    # Summarize G0..G6
    group_summaries: dict[str, Any] = {}
    pool_sizes = {0: int(g0_pool.size), 1: int(g1_pool.size), 2: int(g2_pool.size), 3: int(g3_pool.size), 4: n_t2_total_reg}
    for gid in range(5):
        gname = GROUP_NAME_BY_ID[gid]
        s = _summarize_diag_list(per_group_recs[gid])
        s["pool_size"] = pool_sizes[gid]
        s["stored_tracks"] = int(np.sum(tr_group == gid))
        group_summaries[gname] = s

    # Add G5 & G6 summaries (subsets of stored G4)
    g5_recs = [r for r in per_group_recs[4] if r["parallax_deg"] < LOW_PARALLAX_DEG]
    g6_recs = [r for r in per_group_recs[4] if r["n_reg"] == 2]
    group_summaries[GROUP_NAME_BY_ID[5]] = _summarize_diag_list(g5_recs)
    group_summaries[GROUP_NAME_BY_ID[5]]["stored_subset_count"] = int(g5_track_idx.size)
    group_summaries[GROUP_NAME_BY_ID[6]] = _summarize_diag_list(g6_recs)
    group_summaries[GROUP_NAME_BY_ID[6]]["stored_subset_count"] = int(g6_track_idx.size)

    diag_report = {
        "thresholds": {
            "low_parallax_deg": LOW_PARALLAX_DEG,
            "dlt_med_reproj_err_thresh_px": DLT_MED_REPROJ_ERR_THRESH_PX,
            "dlt_max_reproj_err_thresh_px": DLT_MAX_REPROJ_ERR_THRESH_PX,
            "dlt_ok_med_reproj_px": DLT_OK_MED_REPROJ_PX,
            "dlt_ok_max_depth_m": DLT_OK_MAX_DEPTH_M,
        },
        "t2_full_diagnostic": t2_summary_all,
        "groups": group_summaries,
        "npz_stats": {
            "n_stored_tracks_g0_g4": int(tr_group.size),
            "n_stored_obs": int(obs_fid.size),
            "n_g5_low_parallax_in_g4": int(g5_track_idx.size),
            "n_g6_short_track_in_g4": int(g6_track_idx.size),
        },
    }
    return diag_report, npz_payload


# ---------------------------------------------------------------------------
# Per-Sequence Driver & CLI
# ---------------------------------------------------------------------------
def _ckpt_paths(seq: str) -> tuple[Path, Path]:
    out_dir = C.EXP113_CACHE / "part_a"
    return out_dir / f"seq_{seq}.json", out_dir / f"seq_{seq}.npz"


def _expected_inputs(seq: str) -> list[Path]:
    sparse = C.get_colmap_sparse_dir(seq)
    return [
        C.get_colmap_db_path(seq),
        sparse / "cameras.bin",
        sparse / "images.bin",
        sparse / "points3D.bin",
        C.EXP108_CACHE / f"sfm_cache_seq_{seq}.npz",
        C.EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.npz",
        C.EXP107_CACHE / f"diag_seq_{seq}_E2_PGO_WIN.json",
    ]


def _is_valid_part_a_ckpt(seq: str, max_t2_tracks: int | None) -> bool:
    jpath, npath = _ckpt_paths(seq)
    if not npath.is_file():
        return False
    if not C.is_checkpoint_valid(jpath, _expected_inputs(seq)):
        return False
    try:
        d = json.loads(jpath.read_text(encoding="utf-8"))
    except Exception:
        return False
    return d.get("max_t2_tracks") == max_t2_tracks


def process_sequence(seq: str, max_t2_tracks: int | None = None, resume: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    jpath, npath = _ckpt_paths(seq)

    if resume and _is_valid_part_a_ckpt(seq, max_t2_tracks):
        return {
            "seq": seq,
            "status": "skipped_resume",
            "elapsed_s": time.perf_counter() - t0,
            "json_path": str(jpath),
            "npz_path": str(npath),
        }

    # Phase 0: COLMAP DB & sparse/0 inventory + parity check
    db_data = _load_db_and_verify_parity(seq)
    t_p0 = time.perf_counter()

    # Phase 1: F0..F7 & U0..U7 survival analysis
    survival, survival_aux = _compute_survival_f0_f7(seq, db_data)
    t_p1 = time.perf_counter()

    # Phase 2: Verified track reconstruction & conflict audits (T0..T4)
    track_report, track_data = _reconstruct_verified_tracks(db_data)
    t_p2 = time.perf_counter()

    # Phase 3: Diagnostic DLT triangulation & G0..G6 CSR export
    diag_report, npz_payload = _build_groups_and_dlt(seq, db_data, survival_aux, track_data, max_t2_tracks)
    t_p3 = time.perf_counter()

    # Save compact NPZ atomically
    npath.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npath.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **npz_payload)
    tmp_npz.replace(npath)
    npz_bytes = int(npath.stat().st_size)

    input_sigs = db_data["phase0"]["input_sigs"] + survival["extra_input_sigs"]
    survival_clean = {k: v for k, v in survival.items() if k != "extra_input_sigs"}

    elapsed = time.perf_counter() - t0
    rss_mib = C.peak_rss_mib()

    result = {
        "schema_version": "exp113_part_a_v1",
        "config_hash": C.CONFIG_HASH,
        "status": "ok",
        "seq": seq,
        "max_t2_tracks": max_t2_tracks,
        "group_id_map": GROUP_ID_MAP,
        "est_reason_map": EST_REASON_MAP,
        "sample_caps": {GROUP_NAME_BY_ID[k]: v for k, v in SAMPLE_CAPS.items()},
        "gt_used": False,
        "input_sigs": input_sigs,
        "phase0": db_data["phase0"],
        "survival": survival_clean,
        "tracks": track_report,
        "dlt_diagnostics": diag_report,
        "outputs": {
            "json_path": str(jpath),
            "npz_path": str(npath),
            "npz_size_mb": round(npz_bytes / (1024.0 * 1024.0), 4),
        },
        "runtime": {
            "phase0_s": round(t_p0 - t0, 3),
            "phase1_s": round(t_p1 - t_p0, 3),
            "phase2_s": round(t_p2 - t_p1, 3),
            "phase3_s": round(t_p3 - t_p2, 3),
            "total_s": round(elapsed, 3),
            "peak_rss_mib": round(rss_mib, 2),
        },
    }
    C.write_json(jpath, result)

    # Free memory cleanly for multiprocessing reuse
    del db_data, survival_aux, track_data, npz_payload
    gc.collect()

    return {
        "seq": seq,
        "status": "ok",
        "elapsed_s": elapsed,
        "peak_rss_mib": rss_mib,
        "npz_size_mb": npz_bytes / (1024.0 * 1024.0),
        "json_path": str(jpath),
        "npz_path": str(npath),
    }


def _parse_seqs(seq_arg: str) -> list[str]:
    if seq_arg.strip().lower() == "all":
        return list(C.ALL_SEQS)
    seqs = [s.strip().zfill(2) for s in seq_arg.split(",") if s.strip()]
    bad = [s for s in seqs if s not in C.ALL_SEQS]
    if bad:
        raise ValueError(f"Unknown sequence IDs: {bad}; expected subset of {C.ALL_SEQS}")
    return seqs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SPADE-EXP-113 Agent A: COLMAP DB & feature survival analysis")
    ap.add_argument("--seq", type=str, default="all", help="Comma-separated sequences (e.g. 04,07) or 'all'")
    ap.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    ap.add_argument("--resume", action="store_true", help="Skip sequences with valid cached checkpoints")
    ap.add_argument("--dry-run", action="store_true", help="Check inputs and print plan without running")
    ap.add_argument(
        "--max-t2-tracks",
        type=int,
        default=None,
        help="Optional cap on T2 tracks evaluated by diagnostic DLT (full track counts remain exact)",
    )
    args = ap.parse_args(argv)

    seqs = _parse_seqs(args.seq)
    max_t2 = args.max_t2_tracks if (args.max_t2_tracks is None or args.max_t2_tracks > 0) else None

    if args.dry_run:
        missing = 0
        for s in seqs:
            inps = _expected_inputs(s)
            bad = [str(p) for p in inps if not p.is_file()]
            jpath, npath = _ckpt_paths(s)
            cached = _is_valid_part_a_ckpt(s, max_t2) if args.resume else False
            print(f"[DRY-RUN] seq={s} missing={len(bad)} cached={cached} out={jpath.name},{npath.name}")
            for b in bad:
                print(f"  MISSING: {b}")
            missing += len(bad)
        return 1 if missing else 0

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    if args.workers <= 1 or len(seqs) <= 1:
        for s in seqs:
            r = process_sequence(s, max_t2_tracks=max_t2, resume=args.resume)
            results.append(r)
            print(
                f"[PART-A] seq={r['seq']} status={r['status']} "
                f"elapsed={r['elapsed_s']:.2f}s "
                f"rss={r.get('peak_rss_mib', 0):.1f}MiB "
                f"npz={r.get('npz_size_mb', 0):.2f}MB"
            )
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seqs))) as ex:
            futs = {ex.submit(process_sequence, s, max_t2, args.resume): s for s in seqs}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(
                    f"[PART-A] seq={r['seq']} status={r['status']} "
                    f"elapsed={r['elapsed_s']:.2f}s "
                    f"rss={r.get('peak_rss_mib', 0):.1f}MiB "
                    f"npz={r.get('npz_size_mb', 0):.2f}MB"
                )

    results.sort(key=lambda x: x["seq"])
    print(f"[PART-A] Done {len(results)} seq(s) in {time.perf_counter() - t_start:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
