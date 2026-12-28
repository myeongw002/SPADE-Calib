#!/usr/bin/env python3
"""SPADE-EXP-106 Phases 1, 3, 4: Window vs Segment Fixed-Pose Plane Extraction,
Plane Quality, Diversity/Clustering, Common-Space Comparison, Paired Held-out Consistency,
and Support Distance vs Trajectory Error Analysis (KITTI 00-10).

Caches exact extracted planes per sequence under scratch/exp106_cache/planes_seq_{s}.npz
so run_exp106_calibration.py reuses them with zero duplicate plane extraction.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

from balm2_wrapper import BALM2Planes
from exp101_cluster_guard import _transitive_plane_clusters
from exp104_map_and_calib import load_gt_lidar_poses
from exp104_window_and_pgo import se3_inv, so3_log
from exp106_common import (
    CACHE_DIR,
    CONDITIONS,
    EXP104B_RESULTS,
    FROZEN_PARAMS,
    KITTI,
    OUT_DIR,
    SUPPORT_DIST_BINS,
    classify_planes_in_frame,
    extract_planes_exp106,
    get_seq_w2_specs,
    load_or_build_seq_pgo,
)
from exp_all11_common import ALL_SEQS, DEFAULT_ALL11_CACHE, json_default, write_csv

HO_LABEL = "Plane-fitting held-out scan consistency (excluded from fitting, NOT pose opt)"
FIG1_TARGET_SEQS = {"04": 0, "06": 0}


def _pack_planes_dict(planes: BALM2Planes, sup: dict[str, np.ndarray], prefix: str, store: dict[str, np.ndarray]) -> None:
    store[f"{prefix}_vid"] = planes.voxel_id
    store[f"{prefix}_c"] = planes.centroids
    store[f"{prefix}_n"] = planes.normals
    store[f"{prefix}_d"] = planes.offsets
    store[f"{prefix}_eig"] = planes.eigenvalues
    store[f"{prefix}_th"] = planes.thickness_m
    store[f"{prefix}_plan"] = planes.planarity
    store[f"{prefix}_npts"] = planes.n_points
    store[f"{prefix}_nsc"] = planes.n_scans
    for k in ("layer", "first_scan_idx", "last_scan_idx", "extent_m", "patch_radius_m", "ho_n", "ho_med_m", "ho_rmse_m", "ho_p90_m", "ho_in2_cnt", "ho_in5_cnt", "ho_in10_cnt"):
        store[f"{prefix}_{k}"] = sup[k]


def _load_seg_ate_map() -> dict[tuple[str, int, str], dict[str, float]]:
    p = EXP104B_RESULTS / "segment_ate.csv"
    out: dict[tuple[str, int, str], dict[str, float]] = {}
    with p.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[(r["seq"], int(r["seg_id"]), r["method"])] = {
                "ate_t_rmse_cm": float(r["ate_t_rmse_cm"]),
                "ate_r_rmse_deg": float(r["ate_r_rmse_deg"]),
                "anc_t_rmse_cm": float(r["anc_t_rmse_cm"]),
                "anc_r_rmse_deg": float(r["anc_r_rmse_deg"]),
                "end_t_cm": float(r["end_t_cm"]),
                "path_len_m": float(r["path_len_m"]),
            }
    return out


def _cum_travel_dist(fids: list[int], poses: np.ndarray) -> np.ndarray:
    d = np.zeros(len(fids), dtype=np.float64)
    for i in range(1, len(fids)):
        d[i] = d[i - 1] + float(np.linalg.norm(poses[i, :3, 3] - poses[i - 1, :3, 3]))
    return d


def _match_common_space(
    c_win: np.ndarray, n_win: np.ndarray, c_seg: np.ndarray, n_seg: np.ndarray,
    *, max_dist_m: float = 2.0, max_ang_deg: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (win_matched, seg_matched) using world-frame proximity & folded normal angle."""
    wm = np.zeros(len(c_win), dtype=bool)
    sm = np.zeros(len(c_seg), dtype=bool)
    if len(c_win) == 0 or len(c_seg) == 0:
        return wm, sm
    cos_th = math.cos(math.radians(max_ang_deg))
    ts = cKDTree(c_seg)
    dists, idx = ts.query(c_win, k=min(8, len(c_seg)), distance_upper_bound=max_dist_m)
    if dists.ndim == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    for i in range(len(c_win)):
        for k in range(idx.shape[1]):
            j = int(idx[i, k])
            if not np.isfinite(dists[i, k]) or j >= len(c_seg):
                continue
            if abs(float(np.dot(n_win[i], n_seg[j]))) >= cos_th:
                wm[i] = True
                break
    tw = cKDTree(c_win)
    dists2, idx2 = tw.query(c_seg, k=min(8, len(c_win)), distance_upper_bound=max_dist_m)
    if dists2.ndim == 1:
        dists2 = dists2[:, None]
        idx2 = idx2[:, None]
    for j in range(len(c_seg)):
        for k in range(idx2.shape[1]):
            i = int(idx2[j, k])
            if not np.isfinite(dists2[j, k]) or i >= len(c_win):
                continue
            if abs(float(np.dot(n_seg[j], n_win[i]))) >= cos_th:
                sm[j] = True
                break
    return wm, sm


def _rel_pose_err(T_est_a: np.ndarray, T_est_b: np.ndarray, T_gt_a: np.ndarray, T_gt_b: np.ndarray) -> tuple[float, float]:
    Ze = se3_inv(T_est_a) @ T_est_b
    Zg = se3_inv(T_gt_a) @ T_gt_b
    D = se3_inv(Zg) @ Ze
    t_cm = float(np.linalg.norm(D[:3, 3]) * 100.0)
    r_deg = float(math.degrees(np.linalg.norm(so3_log(D[:3, :3]))))
    return t_cm, r_deg


def _norm_cond(ns: np.ndarray) -> tuple[float, list[float]]:
    if len(ns) < 3:
        return (float("nan"), [0.0, 0.0, 0.0])
    ev = np.linalg.eigvalsh(ns.T @ ns)
    return (float(ev[-1] / max(ev[0], 1e-12)), [float(x) for x in ev])


def run_seq(seq: str, *, skip_existing: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_ckpt = CACHE_DIR / f"plane_analysis_seq_{seq}.json"
    npz_ckpt = CACHE_DIR / f"planes_seq_{seq}.npz"
    if skip_existing and meta_ckpt.is_file() and npz_ckpt.is_file():
        print(f"[skip] Seq {seq} planes already cached", flush=True)
        return json.loads(meta_ckpt.read_text())

    t0 = time.perf_counter()
    z_base = np.load(DEFAULT_ALL11_CACHE / f"seq_{seq}_base.npz")
    bounds = np.asarray(z_base["boundaries"], dtype=np.int64)
    T_glim = np.asarray(z_base["T_glim"], dtype=np.float64)
    pgo_lookup, _ = load_or_build_seq_pgo(seq)
    T_gt = load_gt_lidar_poses(seq, KITTI)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    specs, by_seg = get_seq_w2_specs(bounds)
    seg_ate_map = _load_seg_ate_map()

    glim_lookup = {i: T_glim[i] for i in range(len(T_glim))}
    store: dict[str, np.ndarray] = {}
    ho_acc: dict[str, dict[str, float]] = {}
    ho_comm_acc: dict[str, dict[str, float]] = {}
    for c in CONDITIONS:
        ho_acc[c] = {"total": 0, "matched": 0, "in2": 0, "in5": 0, "in10": 0, "sum_sq": 0.0, "sum_abs": 0.0}
        ho_comm_acc[c] = {"total": 0, "matched": 0, "in2": 0, "in5": 0, "in10": 0, "sum_sq": 0.0, "sum_abs": 0.0}

    def _add_ho(acc: dict[str, float], h: dict[str, Any] | None) -> None:
        if not h:
            return
        n = int(h.get("n_heldout_pts", 0))
        acc["total"] += int(h.get("total_ho_pts", 0))
        acc["matched"] += n
        acc["in2"] += int(h.get("inlier_2cm_cnt", 0))
        acc["in5"] += int(h.get("inlier_5cm_cnt", 0))
        acc["in10"] += int(h.get("inlier_10cm_cnt", 0))
        if n > 0 and h.get("heldout_rmse_m") is not None:
            r = float(h["heldout_rmse_m"])
            acc["sum_sq"] += (r * r) * n
        if n > 0 and h.get("heldout_mean_m") is not None:
            acc["sum_abs"] += float(h["heldout_mean_m"]) * n

    # Per-condition collectors (world-frame filtered planes + common seg-ref classified + support records)
    c_world_c: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_world_n: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_grp_ref: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_th: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_plan: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_npts: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_nsc: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_area: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_widx: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_lidx: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    c_ho_meds: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    c_ho_p90s: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    c_ho_comm_meds: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    c_ho_comm_p90s: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    c_ext_s: dict[str, float] = {c: 0.0 for c in CONDITIONS}
    c_uniq_scans: dict[str, int] = {c: 0 for c in CONDITIONS}
    c_scan_slots: dict[str, int] = {c: 0 for c in CONDITIONS}

    # Common space A/B/C/D counts
    ab_counts = {
        "GLIM": {"n_win": 0, "n_seg": 0, "win_common": 0, "win_only": 0, "seg_common": 0, "seg_only": 0, "th_win_c": [], "th_seg_c": [], "th_win_o": [], "th_seg_o": []},
        "PGO": {"n_win": 0, "n_seg": 0, "win_common": 0, "win_only": 0, "seg_common": 0, "seg_only": 0, "th_win_c": [], "th_seg_c": [], "th_win_o": [], "th_seg_o": []},
    }

    sup_rows: list[dict[str, Any]] = []
    fig1_slices: dict[str, np.ndarray] = {}
    win_counter = 0

    for sk in range(len(bounds) - 1):
        sw = by_seg[sk]
        uf = sorted({int(f) for sp in sw for f in sp.frame_ids})
        ho_seg = {f for i, f in enumerate(uf) if i % 5 == 2}
        win_flags: dict[int, list[bool]] = {}
        for sp in sw:
            for i, f in enumerate(sp.frame_ids):
                win_flags.setdefault(int(f), []).append(i % 5 == 2)
        ho_win_all = {f for f, fl in win_flags.items() if all(fl)}
        ho_common_fids = sorted(ho_seg & ho_win_all)

        # Common segment reference frame (first frame of segment) for fair G/WX/WY comparison
        T_ref_glim = glim_lookup[uf[0]]
        T_ref_pgo = pgo_lookup[uf[0]]
        mid_f = uf[len(uf) // 2]

        # Extract Segment planes (E1_GLIM_SEG, E3_PGO_SEG)
        seg_res: dict[str, tuple[BALM2Planes, dict[str, np.ndarray], dict[str, Any]]] = {}
        for cname, lookup, T_ref, ate_m in [
            ("E1_GLIM_SEG", glim_lookup, T_ref_glim, "L0_GLIM"),
            ("E3_PGO_SEG", pgo_lookup, T_ref_pgo, "L2_BALM_PGO"),
        ]:
            poses_s = np.array([lookup[f] for f in uf], dtype=np.float64)
            eh_poses = np.array([lookup[f] for f in ho_common_fids], dtype=np.float64) if ho_common_fids else None
            pw, sup, pm = extract_planes_exp106(
                uf, poses_s, lidar_dir,
                heldout_mod=5, heldout_rem=2,
                eval_ho_fids=ho_common_fids, eval_ho_poses=eh_poses,
            )
            _pack_planes_dict(pw, sup, f"{cname}_s{sk:02d}", store)
            seg_res[cname] = (pw, sup, pm)
            c_ext_s[cname] += float(pm.get("elapsed_s", 0.0))
            c_uniq_scans[cname] += len(uf)
            c_scan_slots[cname] += len(uf)
            _add_ho(ho_acc[cname], pm.get("heldout"))
            _add_ho(ho_comm_acc[cname], pm.get("eval_heldout_common"))
            if pm.get("heldout") and pm["heldout"].get("heldout_med_m") is not None:
                c_ho_meds[cname].append(float(pm["heldout"]["heldout_med_m"]) * 100.0)
                c_ho_p90s[cname].append(float(pm["heldout"]["heldout_p90_m"]) * 100.0)
            if pm.get("eval_heldout_common") and pm["eval_heldout_common"].get("heldout_med_m") is not None:
                c_ho_comm_meds[cname].append(float(pm["eval_heldout_common"]["heldout_med_m"]) * 100.0)
                c_ho_comm_p90s[cname].append(float(pm["eval_heldout_common"]["heldout_p90_m"]) * 100.0)

            fc, fmeta = classify_planes_in_frame(pw, T_ref, support_dict=sup)
            gidx = fmeta["good_indices"]
            c_w = pw.centroids[gidx]
            n_w = pw.normals[gidx]
            c_world_c[cname].append(c_w)
            c_world_n[cname].append(n_w)
            c_grp_ref[cname].append(fc["plane_grp"])
            c_th[cname].append(fc["plane_th"])
            c_plan[cname].append(pw.planarity[gidx])
            c_npts[cname].append(fc["plane_n_points"])
            c_nsc[cname].append(fc["plane_n_scans"])
            c_area[cname].append(fc["plane_area_m2"])
            c_widx[cname].append(np.full(len(gidx), sk, dtype=np.int64))
            c_lidx[cname].append(np.arange(len(gidx), dtype=np.int64))

            # Phase 4 support rows for segment planes (exact support interval [first_fid, last_fid])
            cdist = _cum_travel_dist(uf, poses_s)
            ate_info = seg_ate_map.get((seq, sk, ate_m), {})
            T_anc_ref = lookup[mid_f]
            for li, gi in enumerate(gidx):
                si0 = int(sup["first_scan_idx"][gi])
                si1 = int(sup["last_scan_idx"][gi])
                f0, f1 = int(uf[si0]), int(uf[si1])
                rt_cm, rr_deg = _rel_pose_err(poses_s[si0], poses_s[si1], T_gt[f0], T_gt[f1]) if si1 > si0 else (0.0, 0.0)
                sup_rows.append({
                    "seq": seq, "seg_id": sk, "cond": cname, "grp": int(fc["plane_grp"][li]),
                    "n_points": int(fc["plane_n_points"][li]), "n_scans": int(fc["plane_n_scans"][li]),
                    "first_fid": f0, "last_fid": f1, "span_frames": f1 - f0,
                    "travel_dist_m": round(float(cdist[si1] - cdist[si0]), 3),
                    "anchor_dist_m": round(float(np.linalg.norm(c_w[li] - T_anc_ref[:3, 3])), 3),
                    "rel_t_err_cm": round(rt_cm, 4), "rel_r_err_deg": round(rr_deg, 5),
                    "thickness_cm": round(float(fc["plane_th"][li]) * 100.0, 4),
                    "ho_n": int(sup["ho_n"][gi]),
                    "ho_med_cm": round(float(sup["ho_med_m"][gi]) * 100.0, 4) if sup["ho_n"][gi] > 0 else float("nan"),
                    "seg_ate_t_rmse_cm": round(ate_info.get("ate_t_rmse_cm", float("nan")), 4),
                    "seg_ate_r_rmse_deg": round(ate_info.get("ate_r_rmse_deg", float("nan")), 5),
                })

            if FIG1_TARGET_SEQS.get(seq) == sk:
                fig1_slices[f"s{seq}_{cname}_c"] = fc["plane_c"]
                fig1_slices[f"s{seq}_{cname}_grp"] = fc["plane_grp"]

        # Extract Window planes (E0_GLIM_WIN, E2_PGO_WIN)
        win_c_w = {"E0_GLIM_WIN": [], "E2_PGO_WIN": []}
        win_n_w = {"E0_GLIM_WIN": [], "E2_PGO_WIN": []}
        win_th_w = {"E0_GLIM_WIN": [], "E2_PGO_WIN": []}
        for sp in sw:
            win_counter += 1
            fids_w = list(sp.frame_ids)
            eh_w = [f for f in fids_w if f in ho_common_fids]
            for cname, lookup, T_ref in [
                ("E0_GLIM_WIN", glim_lookup, T_ref_glim),
                ("E2_PGO_WIN", pgo_lookup, T_ref_pgo),
            ]:
                poses_w = np.array([lookup[f] for f in fids_w], dtype=np.float64)
                eh_poses_w = np.array([lookup[f] for f in eh_w], dtype=np.float64) if eh_w else None
                pw, sup, pm = extract_planes_exp106(
                    fids_w, poses_w, lidar_dir,
                    heldout_mod=5, heldout_rem=2,
                    eval_ho_fids=eh_w, eval_ho_poses=eh_poses_w,
                )
                _pack_planes_dict(pw, sup, f"{cname}_s{sk:02d}_w{sp.win_id:02d}", store)
                c_ext_s[cname] += float(pm.get("elapsed_s", 0.0))
                c_scan_slots[cname] += len(fids_w)
                _add_ho(ho_acc[cname], pm.get("heldout"))
                _add_ho(ho_comm_acc[cname], pm.get("eval_heldout_common"))
                if pm.get("heldout") and pm["heldout"].get("heldout_med_m") is not None:
                    c_ho_meds[cname].append(float(pm["heldout"]["heldout_med_m"]) * 100.0)
                    c_ho_p90s[cname].append(float(pm["heldout"]["heldout_p90_m"]) * 100.0)
                if pm.get("eval_heldout_common") and pm["eval_heldout_common"].get("heldout_med_m") is not None:
                    c_ho_comm_meds[cname].append(float(pm["eval_heldout_common"]["heldout_med_m"]) * 100.0)
                    c_ho_comm_p90s[cname].append(float(pm["eval_heldout_common"]["heldout_p90_m"]) * 100.0)

                fc, fmeta = classify_planes_in_frame(pw, T_ref, support_dict=sup)
                gidx = fmeta["good_indices"]
                c_w = pw.centroids[gidx]
                n_w = pw.normals[gidx]
                c_world_c[cname].append(c_w)
                c_world_n[cname].append(n_w)
                c_grp_ref[cname].append(fc["plane_grp"])
                c_th[cname].append(fc["plane_th"])
                c_plan[cname].append(pw.planarity[gidx])
                c_npts[cname].append(fc["plane_n_points"])
                c_nsc[cname].append(fc["plane_n_scans"])
                c_area[cname].append(fc["plane_area_m2"])
                c_widx[cname].append(np.full(len(gidx), win_counter, dtype=np.int64))
                c_lidx[cname].append(np.arange(len(gidx), dtype=np.int64))

                win_c_w[cname].append(c_w)
                win_n_w[cname].append(n_w)
                win_th_w[cname].append(fc["plane_th"])

                if FIG1_TARGET_SEQS.get(seq) == sk:
                    fig1_slices[f"s{seq}_{cname}_w{sp.win_id:02d}_c"] = fc["plane_c"]
                    fig1_slices[f"s{seq}_{cname}_w{sp.win_id:02d}_grp"] = fc["plane_grp"]
                    anc_p_ref = (se3_inv(T_ref) @ lookup[sp.anchor_frame])[:3, 3]
                    fig1_slices[f"s{seq}_{cname}_w{sp.win_id:02d}_anc"] = anc_p_ref

            c_uniq_scans["E0_GLIM_WIN"] += 0
        c_uniq_scans["E0_GLIM_WIN"] += len(uf)
        c_uniq_scans["E2_PGO_WIN"] += len(uf)

        # Common-space A/B/C/D comparison per segment
        for tag, wc, sc in [("GLIM", "E0_GLIM_WIN", "E1_GLIM_SEG"), ("PGO", "E2_PGO_WIN", "E3_PGO_SEG")]:
            cw = np.vstack(win_c_w[wc]) if any(len(a) for a in win_c_w[wc]) else np.empty((0, 3))
            nw = np.vstack(win_n_w[wc]) if any(len(a) for a in win_n_w[wc]) else np.empty((0, 3))
            tw = np.concatenate(win_th_w[wc]) if any(len(a) for a in win_th_w[wc]) else np.empty(0)
            # Get last appended seg arrays (corresponding to current sk)
            cs = c_world_c[sc][-1]
            ns = c_world_n[sc][-1]
            ts = c_th[sc][-1]
            wm, sm = _match_common_space(cw, nw, cs, ns, max_dist_m=2.0, max_ang_deg=15.0)
            ab = ab_counts[tag]
            ab["n_win"] += len(cw); ab["n_seg"] += len(cs)
            ab["win_common"] += int(np.sum(wm)); ab["win_only"] += int(np.sum(~wm))
            ab["seg_common"] += int(np.sum(sm)); ab["seg_only"] += int(np.sum(~sm))
            if np.any(wm): ab["th_win_c"].extend((tw[wm] * 100.0).tolist())
            if np.any(~wm): ab["th_win_o"].extend((tw[~wm] * 100.0).tolist())
            if np.any(sm): ab["th_seg_c"].extend((ts[sm] * 100.0).tolist())
            if np.any(~sm): ab["th_seg_o"].extend((ts[~sm] * 100.0).tolist())

    np.savez_compressed(npz_ckpt, **store)
    if fig1_slices:
        np.savez_compressed(CACHE_DIR / f"fig1_slices_seq_{seq}.npz", **fig1_slices)

    # Aggregate sequence-level plane quality rows (with EXP-101 B2 physical clustering in world frame)
    pq_rows: list[dict[str, Any]] = []
    for c in CONDITIONS:
        cw = np.vstack(c_world_c[c]) if any(len(a) for a in c_world_c[c]) else np.empty((0, 3))
        nw = np.vstack(c_world_n[c]) if any(len(a) for a in c_world_n[c]) else np.empty((0, 3))
        grps = np.concatenate(c_grp_ref[c]) if any(len(a) for a in c_grp_ref[c]) else np.empty(0, dtype=np.int64)
        ths = np.concatenate(c_th[c]) if any(len(a) for a in c_th[c]) else np.empty(0)
        pls = np.concatenate(c_plan[c]) if any(len(a) for a in c_plan[c]) else np.empty(0)
        npts = np.concatenate(c_npts[c]) if any(len(a) for a in c_npts[c]) else np.empty(0)
        nscs = np.concatenate(c_nsc[c]) if any(len(a) for a in c_nsc[c]) else np.empty(0)
        areas = np.concatenate(c_area[c]) if any(len(a) for a in c_area[c]) else np.empty(0)
        widx = np.concatenate(c_widx[c]) if any(len(a) for a in c_widx[c]) else np.empty(0, dtype=np.int64)
        lidx = np.concatenate(c_lidx[c]) if any(len(a) for a in c_lidx[c]) else np.empty(0, dtype=np.int64)

        if len(cw) > 0:
            cl_ids = _transitive_plane_clusters(cw, nw, widx, lidx, same_window=False)
            n_cl = int(len(np.unique(cl_ids)))
            cl_g = int(len(np.unique(cl_ids[grps == 0]))) if np.any(grps == 0) else 0
            cl_wx = int(len(np.unique(cl_ids[grps == 1]))) if np.any(grps == 1) else 0
            cl_wy = int(len(np.unique(cl_ids[grps == 2]))) if np.any(grps == 2) else 0
        else:
            n_cl = cl_g = cl_wx = cl_wy = 0

        nc_all, ev_all = _norm_cond(nw)
        def _stat(arr: np.ndarray, fn: str) -> float:
            if len(arr) == 0: return float("nan")
            if fn == "med": return round(float(np.median(arr)) * 100.0, 4)
            if fn == "mean": return round(float(np.mean(arr)) * 100.0, 4)
            if fn == "p90": return round(float(np.percentile(arr, 90)) * 100.0, 4)
            return float("nan")

        def _ho_fmt(acc: dict[str, float]) -> dict[str, float]:
            tot = max(acc["total"], 1)
            m = acc["matched"]
            return {
                "tot": int(acc["total"]), "matched": int(m),
                "cov_pct": round(100.0 * m / tot, 3),
                "rmse_cm": round(math.sqrt(acc["sum_sq"] / m) * 100.0, 4) if m else float("nan"),
                "mean_cm": round((acc["sum_abs"] / m) * 100.0, 4) if m else float("nan"),
                "in2_pct": round(100.0 * acc["in2"] / max(m, 1), 3),
                "in5_pct": round(100.0 * acc["in5"] / max(m, 1), 3),
                "in10_pct": round(100.0 * acc["in10"] / max(m, 1), 3),
            }

        hn = _ho_fmt(ho_acc[c])
        hc = _ho_fmt(ho_comm_acc[c])
        pq_rows.append({
            "seq": seq, "cond": c,
            "n_uniq_scans": c_uniq_scans[c], "n_scan_slots": c_scan_slots[c],
            "n_planes": len(cw), "n_g": int(np.sum(grps == 0)), "n_wx": int(np.sum(grps == 1)), "n_wy": int(np.sum(grps == 2)),
            "n_clusters": n_cl, "n_cl_g": cl_g, "n_cl_wx": cl_wx, "n_cl_wy": cl_wy,
            "dup_plane_ratio": round(1.0 - n_cl / max(len(cw), 1), 4),
            "n_pts_sum": int(np.sum(npts)) if len(npts) else 0,
            "n_scans_med": round(float(np.median(nscs)), 2) if len(nscs) else float("nan"),
            "area_sum_m2": round(float(np.sum(areas)), 1) if len(areas) else 0.0,
            "planarity_med": round(float(np.median(pls)), 5) if len(pls) else float("nan"),
            "th_all_med_cm": _stat(ths, "med"), "th_all_mean_cm": _stat(ths, "mean"), "th_all_p90_cm": _stat(ths, "p90"),
            "th_g_med_cm": _stat(ths[grps == 0], "med"), "th_g_mean_cm": _stat(ths[grps == 0], "mean"), "th_g_p90_cm": _stat(ths[grps == 0], "p90"),
            "th_w_med_cm": _stat(ths[grps > 0], "med"), "th_wx_med_cm": _stat(ths[grps == 1], "med"), "th_wy_med_cm": _stat(ths[grps == 2], "med"),
            "normal_cond": round(nc_all, 3), "norm_eig0": round(ev_all[0], 2), "norm_eig1": round(ev_all[1], 2), "norm_eig2": round(ev_all[2], 2),
            "ho_native_med_cm": round(float(np.median(c_ho_meds[c])), 4) if c_ho_meds[c] else float("nan"),
            "ho_native_p90_cm": round(float(np.median(c_ho_p90s[c])), 4) if c_ho_p90s[c] else float("nan"),
            "ho_native_rmse_cm": hn["rmse_cm"], "ho_native_cov_pct": hn["cov_pct"],
            "ho_native_in2_pct": hn["in2_pct"], "ho_native_in5_pct": hn["in5_pct"], "ho_native_in10_pct": hn["in10_pct"],
            "ho_comm_med_cm": round(float(np.median(c_ho_comm_meds[c])), 4) if c_ho_comm_meds[c] else float("nan"),
            "ho_comm_p90_cm": round(float(np.median(c_ho_comm_p90s[c])), 4) if c_ho_comm_p90s[c] else float("nan"),
            "ho_comm_rmse_cm": hc["rmse_cm"], "ho_comm_cov_pct": hc["cov_pct"],
            "ho_comm_in2_pct": hc["in2_pct"], "ho_comm_in5_pct": hc["in5_pct"], "ho_comm_in10_pct": hc["in10_pct"],
            "ho_comm_total_pts": hc["tot"], "ho_comm_matched_pts": hc["matched"],
            "extract_s": round(c_ext_s[c], 3),
        })

    # Summarize common space A/B/C/D per seq
    ab_summary = {}
    for tag, ab in ab_counts.items():
        ab_summary[tag] = {
            "n_win": ab["n_win"], "n_seg": ab["n_seg"],
            "win_common": ab["win_common"], "win_only": ab["win_only"],
            "seg_common": ab["seg_common"], "seg_only": ab["seg_only"],
            "th_win_common_med_cm": round(float(np.median(ab["th_win_c"])), 4) if ab["th_win_c"] else None,
            "th_seg_common_med_cm": round(float(np.median(ab["th_seg_c"])), 4) if ab["th_seg_c"] else None,
            "th_win_only_med_cm": round(float(np.median(ab["th_win_o"])), 4) if ab["th_win_o"] else None,
            "th_seg_only_med_cm": round(float(np.median(ab["th_seg_o"])), 4) if ab["th_seg_o"] else None,
        }

    # Save raw support rows per seq (compressed JSON) for Phase 4 aggregation
    out_obj = {
        "seq": seq,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pq_rows": pq_rows,
        "ab_summary": ab_summary,
        "sup_rows": sup_rows,
    }
    meta_ckpt.write_text(json.dumps(out_obj, default=json_default))
    print(f"=== [EXP-106 Planes] Seq {seq} DONE in {out_obj['elapsed_s']:.1f}s ===", flush=True)
    return out_obj


def aggregate_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pq_all: list[dict[str, Any]] = []
    sup_all: list[dict[str, Any]] = []
    ab_all: dict[str, list[dict[str, Any]]] = {"GLIM": [], "PGO": []}
    seqs_done = []
    for s in ALL_SEQS:
        p = CACHE_DIR / f"plane_analysis_seq_{s}.json"
        if not p.is_file():
            continue
        seqs_done.append(s)
        o = json.loads(p.read_text())
        pq_all.extend(o["pq_rows"])
        sup_all.extend(o["sup_rows"])
        for tag in ("GLIM", "PGO"):
            ab_all[tag].append({"seq": s, **o["ab_summary"][tag]})

    write_csv(OUT_DIR / "plane_quality_per_seq.csv", pq_all)
    # Write Phase 4 binned support analysis CSV + correlation summary
    sup_bins_rows: list[dict[str, Any]] = []
    for cname in ("E1_GLIM_SEG", "E3_PGO_SEG"):
        rs = [r for r in sup_all if r["cond"] == cname]
        for blbl, lo, hi in SUPPORT_DIST_BINS:
            bs = [r for r in rs if lo <= float(r["travel_dist_m"]) < hi]
            if not bs:
                continue
            th = np.array([float(r["thickness_cm"]) for r in bs])
            hm = np.array([float(r["ho_med_cm"]) for r in bs if math.isfinite(float(r["ho_med_cm"]))])
            rt = np.array([float(r["rel_t_err_cm"]) for r in bs])
            rr = np.array([float(r["rel_r_err_deg"]) for r in bs])
            sa = np.array([float(r["seg_ate_t_rmse_cm"]) for r in bs if math.isfinite(float(r["seg_ate_t_rmse_cm"]))])
            sup_bins_rows.append({
                "cond": cname, "dist_bin": blbl, "n_planes": len(bs),
                "th_med_cm": round(float(np.median(th)), 4),
                "th_mean_cm": round(float(np.mean(th)), 4),
                "th_p90_cm": round(float(np.percentile(th, 90)), 4),
                "ho_med_cm": round(float(np.median(hm)), 4) if len(hm) else float("nan"),
                "ho_n_planes": len(hm),
                "rel_t_err_med_cm": round(float(np.median(rt)), 4),
                "rel_r_err_med_deg": round(float(np.median(rr)), 5),
                "seg_ate_med_cm": round(float(np.median(sa)), 4) if len(sa) else float("nan"),
            })
    write_csv(OUT_DIR / "plane_support_analysis.csv", sup_bins_rows)

    # Pooled & per-sequence correlations (rel_pose_err vs seg_ate predicting thickness & ho_med)
    corr_summary: dict[str, Any] = {}
    for cname in ("E1_GLIM_SEG", "E3_PGO_SEG"):
        rs = [r for r in sup_all if r["cond"] == cname and math.isfinite(float(r["seg_ate_t_rmse_cm"]))]
        th = np.array([float(r["thickness_cm"]) for r in rs])
        rt = np.array([float(r["rel_t_err_cm"]) for r in rs])
        rr = np.array([float(r["rel_r_err_deg"]) for r in rs])
        td = np.array([float(r["travel_dist_m"]) for r in rs])
        sa = np.array([float(r["seg_ate_t_rmse_cm"]) for r in rs])
        def _sp(x, y):
            if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
                return {"rho": None, "p": None, "pearson": None}
            rho, pval = spearmanr(x, y)
            pr, _ = pearsonr(x, y)
            return {"rho": round(float(rho), 4), "p": float(pval), "pearson": round(float(pr), 4)}
        per_seq_rel = []
        per_seq_ate = []
        for s in seqs_done:
            ss = [r for r in rs if r["seq"] == s]
            if len(ss) >= 10:
                per_seq_rel.append(float(spearmanr([r["rel_t_err_cm"] for r in ss], [r["thickness_cm"] for r in ss]).statistic))
                per_seq_ate.append(float(spearmanr([r["seg_ate_t_rmse_cm"] for r in ss], [r["thickness_cm"] for r in ss]).statistic))
        corr_summary[cname] = {
            "n_planes": len(rs),
            "note": "Patches within same segment/plane are NOT independent observations; correlations are descriptive only.",
            "pooled_travel_vs_th": _sp(td, th),
            "pooled_rel_t_vs_th": _sp(rt, th),
            "pooled_rel_r_vs_th": _sp(rr, th),
            "pooled_seg_ate_vs_th": _sp(sa, th),
            "per_seq_med_rho_rel_t_vs_th": round(float(np.nanmedian(per_seq_rel)), 4) if per_seq_rel else None,
            "per_seq_med_rho_seg_ate_vs_th": round(float(np.nanmedian(per_seq_ate)), 4) if per_seq_ate else None,
        }

    # Common-space aggregate
    ab_tot = {}
    for tag in ("GLIM", "PGO"):
        ab_tot[tag] = {
            k: sum(int(x[k]) for x in ab_all[tag])
            for k in ("n_win", "n_seg", "win_common", "win_only", "seg_common", "seg_only")
        }
        ab_tot[tag]["per_seq"] = ab_all[tag]

    (OUT_DIR / "plane_support_correlations.json").write_text(
        json.dumps({"ho_label": HO_LABEL, "correlations": corr_summary, "common_space_abcd": ab_tot}, indent=2, default=json_default)
    )
    print(f"[EXP-106 Planes] Aggregated {len(seqs_done)}/11 seqs -> {OUT_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            run_seq(s, skip_existing=args.resume)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_seq, s, skip_existing=args.resume) for s in args.seqs]
            for fut in cf.as_completed(futs):
                fut.result()
    aggregate_all()
    print(f"[EXP-106 Planes] Total wall time: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
