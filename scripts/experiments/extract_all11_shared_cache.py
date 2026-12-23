#!/usr/bin/env python3
"""Phase 0: Shared KITTI 00-10 cache extractor + coverage & input audit.

Extracts all 11 sequences with the exact frozen N3_METRIC_RELATIVE + D1 DegGuard +
Always 6-DoF DT (EXP-098 A2) pipeline. Does NOT depend on exp099_cache.
Cross-checks Seq 04 & 06 arrays against exp100_cache (< 1e-12).

Outputs:
  - <cache_dir>/seq_{00..10}_base.{npz,json}   (scratch only, never committed)
  - results/exp100_102_all11_20261223/experiment_coverage.csv
  - results/exp100_102_all11_20261223/input_audit.csv
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"), str(ROOT)]

import compare_kitti_he as cmp_he
import run_scale_weighting_final as w
from diagnose_surface_c3_failure import (
    _compute_triang_angles,
    attach_sfm_normals_with_planarity,
    estimate_ground_offset_prealign_traced,
    extract_window_with_meta,
)
from diagnose_vp_line_feasibility import load_kitti_K2
from eval_c3_degguard_all11 import get_git_commit, solve_p2plane_twostage_degguard
from eval_ground_clutter_filter import attach_anchor_raw_trees
from eval_p1_ablation_all11 import extract_dt_frames_angular, pack_eval, solve_dt_refine_v2
from exp099_geometry import compute_kitti_gt_cam2_poses, read_colmap_cameras
from exp102_joint_ba import build_motion_edges, find_fixed_cameras
from exp_all11_common import (
    ALL_SEQS,
    DEFAULT_ALL11_CACHE,
    EXP100_CACHE_DIR,
    EXPECTED_EXP102_ANCHORS,
    RESULTS_PHASE1,
    detect_abnormal_colmap_jumps,
    extract_coarse_it0_corr_from_windows,
    infer_segment_anchors,
    json_default,
    sha256_file,
    write_csv,
)
from run_ba2_invdepth_calib import read_colmap_images_with_2d
from run_balm2_p2plane_calib import G64_PATTERN, KITTI, load_glim_se3
from spade_calib.calibration.segment_geometry import read_sparse_tracks
from spade_calib.selection.metric_normalization import (
    estimate_pair_scales_mode,
    estimate_reference_scale,
    exact_within_dp_partition_with_ev,
    normalize_colmap_images_and_tracks,
    normalize_motion_pairs,
)

# Reference EXP-098 A2 values (cm) for sanity checks (not forced!)
REF_A2_C3_CM = {
    "00": 8.97, "01": 17.29, "02": 7.42, "03": 17.64, "04": 41.84,
    "05": 10.35, "06": 4.60, "07": 2.85, "08": 3.06, "09": 4.89, "10": 5.08,
}
REF_A2_DT6_CM = {
    "00": 2.39, "01": 7.93, "02": 5.88, "03": 2.03, "04": 18.75,
    "05": 2.34, "06": 1.74, "07": 3.03, "08": 2.67, "09": 1.90, "10": 3.64,
}


def _compute_ba_connectivity_audit(
    n_frames: int,
    boundaries: np.ndarray,
    anchors: dict[int, int],
    items: list[dict[str, Any]],
    col_reg: np.ndarray,
    T_glim: np.ndarray,
    X_he: np.ndarray,
    uniq_pids: np.ndarray,
    obs_starts: np.ndarray,
    obs_counts: np.ndarray,
    obs_fid: np.ndarray,
) -> dict[str, Any]:
    """Compute per-segment V1/V3 connected components and disconnected fixed camera counts."""
    pid_to_idx = {int(p): i for i, p in enumerate(uniq_pids)}
    n_segs = len(boundaries) - 1
    v1_cc_sum = v1_disc_sum = v3_cc_sum = v3_disc_sum = 0
    v1_max_cc = v3_max_cc = 0
    seg_details = []
    for sk in range(n_segs):
        f0, f1 = int(boundaries[sk]), int(boundaries[sk + 1])
        n_cam = f1 - f0
        win_ids = [wi for wi, it in enumerate(items) if int(it["seg"]) == sk]
        if not win_ids:
            seg_details.append({"seg": sk, "n_cam": n_cam, "n_win": 0, "n_pts": 0, "anchor": None})
            continue
        anc_local = anchors[sk] - f0
        seen: set[int] = set()
        obs_cam_list, obs_pt_list = [], []
        pt_idx = 0
        for wi in win_ids:
            for pid_np in items[wi]["sfm_pid"]:
                pid = int(pid_np)
                if pid in seen:
                    continue
                seen.add(pid)
                oi = pid_to_idx[pid]
                s, c = int(obs_starts[oi]), int(obs_counts[oi])
                fids = obs_fid[s : s + c]
                in_b = (fids >= f0) & (fids < f1)
                fk = fids[in_b]
                fk = fk[col_reg[fk]]
                if len(fk) >= 2:
                    obs_cam_list.append((fk - f0).astype(np.int64))
                    obs_pt_list.append(np.full(len(fk), pt_idx, dtype=np.int64))
                    pt_idx += 1
        obs_cam = np.concatenate(obs_cam_list) if obs_cam_list else np.empty(0, dtype=np.int64)
        obs_pt = np.concatenate(obs_pt_list) if obs_pt_list else np.empty(0, dtype=np.int64)
        fixed_v1, cc_v1, disc_v1 = find_fixed_cameras(n_cam, obs_cam, obs_pt, anc_local, None)
        motion = build_motion_edges(T_glim[f0:f1], X_he, col_reg[f0:f1], lags=(1, 10))
        fixed_v3, cc_v3, disc_v3 = find_fixed_cameras(n_cam, obs_cam, obs_pt, anc_local, motion)
        v1_cc_sum += cc_v1
        v1_disc_sum += disc_v1
        v3_cc_sum += cc_v3
        v3_disc_sum += disc_v3
        v1_max_cc = max(v1_max_cc, cc_v1)
        v3_max_cc = max(v3_max_cc, cc_v3)
        seg_details.append({
            "seg": sk, "f0": f0, "f1": f1, "n_cam": n_cam, "n_win": len(win_ids),
            "anchor": anchors[sk], "n_pts": pt_idx,
            "v1_cc": cc_v1, "v1_disc": disc_v1,
            "v3_cc": cc_v3, "v3_disc": disc_v3,
        })
    return {
        "v1_cc_total": v1_cc_sum, "v1_disc_total": v1_disc_sum, "v1_max_cc": v1_max_cc,
        "v3_cc_total": v3_cc_sum, "v3_disc_total": v3_disc_sum, "v3_max_cc": v3_max_cc,
        "segments": seg_details,
    }


def extract_seq_base(seq: str, cache_dir: Path, *, skip_existing: bool = False) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"seq_{seq}_base.npz"
    json_path = cache_dir / f"seq_{seq}_base.json"
    if skip_existing and npz_path.is_file() and json_path.is_file():
        print(f"[skip] Seq {seq} already cached at {npz_path}", flush=True)
        return json.loads(json_path.read_text())

    t0 = time.time()
    print(f"\n=== Extracting shared base cache for KITTI Seq {seq} ===", flush=True)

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
    glim_path = Path(G64_PATTERN.format(seq=seq)).expanduser().resolve()
    cams = read_colmap_cameras(sfm_dir / "cameras.bin")
    cam = next(iter(cams.values()))
    K_cam = cam["K"]
    images_2d_raw = read_colmap_images_with_2d(sfm_dir / "images.bin")
    tracks_raw = list(read_sparse_tracks(sfm_dir / "points3D.bin"))
    norm_scene = normalize_colmap_images_and_tracks(images_2d_raw, tracks_raw, ref.s_ref)
    triang_deg_map = _compute_triang_angles(norm_scene.tracks, norm_scene.images_2d)

    gt_poses = compute_kitti_gt_cam2_poses(seq, KITTI)
    T_glim = load_glim_se3(glim_path)
    lidar_dir = KITTI / f"data_odometry_velodyne/sequences/{seq}/velodyne"
    img_dir = KITTI / f"data_odometry_color/sequences/{seq}/image_2"
    K_dt = load_kitti_K2(seq)
    k_diff = float(np.max(np.abs(K_cam - K_dt)))
    assert k_diff < 1e-6, f"Seq {seq} COLMAP K != KITTI P2 K (max diff {k_diff:.3e})"

    items: list[dict[str, Any]] = []
    n_empty_windows = 0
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
            else:
                n_empty_windows += 1
    attach_anchor_raw_trees(seq, items)
    attach_sfm_normals_with_planarity(items)

    # Exact EXP-098 A2 baseline (D1 DegGuard + Always 6-DoF DT)
    X_pre, _ = estimate_ground_offset_prealign_traced(X_he, items)
    X_c3, c3_dg = solve_p2plane_twostage_degguard(
        X_pre, items, eig_thresh=1.0, rot_eig_thresh=10.0, use_schur_deg=True,
        legacy_c3_fine_match=True, legacy_coarse_c_scale=False,
    )
    dt_frames, _ = extract_dt_frames_angular(n_frames, lidar_dir, img_dir, n_keyframes=24, max_adj_deg=1.5)
    X_dt, dt_dg = solve_dt_refine_v2(X_c3, dt_frames, K_dt, rot_prior_deg=None, oob_penalty=True)

    e_he = pack_eval(X_he, d.xgt)
    e_pre = pack_eval(X_pre, d.xgt)
    e_c3 = pack_eval(X_c3, d.xgt)
    e_dt = pack_eval(X_dt, d.xgt)
    print(
        f"  [Seq {seq}] A2: HE={e_he['t_cm']:.2f}/{e_he['r_deg']:.3f} | "
        f"GndPre={e_pre['t_cm']:.2f} | C3={e_c3['t_cm']:.2f}/{e_c3['r_deg']:.3f} (deg={c3_dg['degenerate']}) | "
        f"DT6={e_dt['t_cm']:.2f}/{e_dt['r_deg']:.3f} | ref=({REF_A2_C3_CM[seq]:.2f}/{REF_A2_DT6_CM[seq]:.2f})",
        flush=True,
    )

    # Extract exact Coarse_it0 correspondences (no exp099_cache dependency)
    corr0 = extract_coarse_it0_corr_from_windows(X_pre, items)

    # Collect unique window point3D_ids and CSR-indexed 2D observations
    win_pids_all: set[int] = set()
    for it in items:
        win_pids_all.update(int(x) for x in it["sfm_pid"])
    win_pids_sorted = np.array(sorted(win_pids_all), dtype=np.int64)

    obs_pid_list, obs_fid_list, obs_u_list, obs_v_list = [], [], [], []
    col_R_cw_raw = np.full((n_frames, 3, 3), np.nan, dtype=np.float64)
    col_t_cw_raw = np.full((n_frames, 3), np.nan, dtype=np.float64)
    col_registered = np.zeros(n_frames, dtype=bool)
    n_col_total_imgs = len(images_2d_raw)
    n_col_oob_frames = 0

    for f, im in sorted(images_2d_raw.items()):
        if 0 <= f < n_frames:
            col_R_cw_raw[f] = im["R_cw"]
            col_t_cw_raw[f] = im["t_cw"]
            col_registered[f] = True
        else:
            n_col_oob_frames += 1
        pids = im["pid"]
        xys = im["xy"]
        if len(win_pids_sorted) == 0 or len(pids) == 0:
            continue
        pos = np.searchsorted(win_pids_sorted, pids)
        pos_clip = np.minimum(pos, len(win_pids_sorted) - 1)
        hit = (pos < len(win_pids_sorted)) & (win_pids_sorted[pos_clip] == pids)
        if np.any(hit):
            obs_pid_list.append(pids[hit].astype(np.int64))
            obs_fid_list.append(np.full(int(np.sum(hit)), int(f), dtype=np.int64))
            obs_u_list.append(xys[hit, 0].astype(np.float64))
            obs_v_list.append(xys[hit, 1].astype(np.float64))

    if obs_pid_list:
        obs_pid = np.concatenate(obs_pid_list)
        obs_fid = np.concatenate(obs_fid_list)
        obs_u = np.concatenate(obs_u_list)
        obs_v = np.concatenate(obs_v_list)
        order = np.lexsort((obs_fid, obs_pid))
        obs_pid = obs_pid[order]
        obs_fid = obs_fid[order]
        obs_u = obs_u[order]
        obs_v = obs_v[order]
        uniq_obs_pids, obs_starts, obs_counts = np.unique(obs_pid, return_index=True, return_counts=True)
        assert np.array_equal(uniq_obs_pids, win_pids_sorted), f"Seq {seq}: some window pids missing 2D obs!"
    else:
        obs_pid = np.empty(0, dtype=np.int64)
        obs_fid = np.empty(0, dtype=np.int64)
        obs_u = np.empty(0, dtype=np.float64)
        obs_v = np.empty(0, dtype=np.float64)
        uniq_obs_pids = np.empty(0, dtype=np.int64)
        obs_starts = np.empty(0, dtype=np.int64)
        obs_counts = np.empty(0, dtype=np.int64)

    # Audit checks
    boundaries = np.asarray(part.boundaries, dtype=np.int64)
    n_segs = len(boundaries) - 1
    anchors_by_seg: dict[int, int] = {}
    for sk in range(n_segs):
        wids = [wi for wi, it in enumerate(items) if int(it["seg"]) == sk]
        if wids:
            anchors_by_seg[sk] = int(items[wids[0]]["anchor_frame"])
    if seq in EXPECTED_EXP102_ANCHORS:
        assert anchors_by_seg == EXPECTED_EXP102_ANCHORS[seq], (
            f"Seq {seq} anchor mismatch: {anchors_by_seg} vs {EXPECTED_EXP102_ANCHORS[seq]}"
        )

    glim_fin = np.all(np.isfinite(T_glim[:n_frames]), axis=(1, 2))
    col_unreg_fids = np.flatnonzero(~col_registered)
    col_reg_fids = np.flatnonzero(col_registered)
    max_col_gap = int(np.max(np.diff(col_reg_fids))) if len(col_reg_fids) >= 2 else 0
    jump_audit = detect_abnormal_colmap_jumps(
        col_R_cw_raw, col_t_cw_raw, col_registered, float(ref.s_ref), boundaries, alpha_k
    )
    ba_conn = _compute_ba_connectivity_audit(
        n_frames, boundaries, anchors_by_seg, items, col_registered, T_glim[:n_frames],
        X_he, uniq_obs_pids, obs_starts, obs_counts, obs_fid,
    )

    # Check per-window observation coverage
    win_obs_counts = np.asarray([int(obs_counts[np.searchsorted(uniq_obs_pids, p)]) for it in items for p in it["sfm_pid"]], dtype=np.int64)
    win_n_planes = [int(len(it["plane_c"])) for it in items]
    win_n_pts = [int(len(it["sfm_pid"])) for it in items]
    n_corr_g = int(np.sum(corr0["G_id"] == 0))
    n_corr_wx = int(np.sum(corr0["G_id"] == 1))
    n_corr_wy = int(np.sum(corr0["G_id"] == 2))

    # Cross-check against exp100_cache on Seq 04 & 06
    crosscheck: dict[str, Any] = {"checked": False}
    exp100_npz_p = EXP100_CACHE_DIR / f"seq_{seq}_exp100.npz"
    if exp100_npz_p.is_file():
        ref100 = np.load(exp100_npz_p, allow_pickle=False)
        d_he = float(np.max(np.abs(X_he - ref100["X_he"])))
        d_pre = float(np.max(np.abs(X_pre - ref100["X_pre"])))
        d_c3 = float(np.max(np.abs(X_c3 - ref100["X_c3"])))
        d_dt = float(np.max(np.abs(X_dt - ref100["X_dt"])))
        d_sref = float(abs(ref.s_ref - float(ref100["s_ref"][0])))
        d_alpha = float(np.max(np.abs(alpha_k - ref100["alpha_k_per_seg"])))
        b_eq = bool(np.array_equal(boundaries, ref100["boundaries"]))
        d_win_sfm = max(
            float(np.max(np.abs(items[wi]["sfm_c"] - ref100[f"win_{wi}_sfm_c"])))
            for wi in range(len(items))
        )
        d_win_pln = max(
            float(np.max(np.abs(items[wi]["plane_c"] - ref100[f"win_{wi}_plane_c"])))
            for wi in range(len(items))
        )
        crosscheck = {
            "checked": True, "d_he": d_he, "d_pre": d_pre, "d_c3": d_c3, "d_dt": d_dt,
            "d_sref": d_sref, "d_alpha": d_alpha, "boundaries_equal": b_eq,
            "d_win_sfm": d_win_sfm, "d_win_pln": d_win_pln,
            "n_corr0": len(corr0["G_id"]), "n_corr99": len(ref100["corr99_G_id"]),
        }
        print(
            f"  [Seq {seq}] vs exp100_cache: d_he={d_he:.2e}, d_c3={d_c3:.2e}, d_dt={d_dt:.2e}, "
            f"d_sref={d_sref:.2e}, d_win_sfm={d_win_sfm:.2e}, d_win_pln={d_win_pln:.2e}, b_eq={b_eq}",
            flush=True,
        )

    # Save compact NPZ
    npz_dict: dict[str, np.ndarray] = {
        "K": K_cam,
        "X_he": X_he,
        "X_pre": X_pre,
        "X_c3": X_c3,
        "X_dt": X_dt,
        "X_gt": d.xgt,
        "s_ref": np.array([ref.s_ref], dtype=np.float64),
        "alpha_k_per_seg": alpha_k,
        "boundaries": boundaries,
        "T_glim": T_glim[:n_frames],
        "gt_T_W_C2": gt_poses["T_W_C2"][:n_frames],
        "gt_R_cw": gt_poses["R_cw"][:n_frames],
        "gt_t_cw": gt_poses["t_cw"][:n_frames],
        "col_registered": col_registered,
        "col_R_cw_raw": col_R_cw_raw,
        "col_t_cw_raw": col_t_cw_raw,
        "uniq_pids": uniq_obs_pids,
        "obs_starts": obs_starts.astype(np.int64),
        "obs_counts": obs_counts.astype(np.int64),
        "obs_fid": obs_fid,
        "obs_u": obs_u,
        "obs_v": obs_v,
        "corr0_P_c": corr0["P_c"],
        "corr0_C_p": corr0["C_p"],
        "corr0_N_p": corr0["N_p"],
        "corr0_G_id": corr0["G_id"],
        "corr0_sfm_pid": corr0["sfm_pid"],
        "corr0_win_idx": corr0["win_idx"],
        "corr0_pln_local_idx": corr0["pln_local_idx"],
        "n_dt_frames": np.array([len(dt_frames)], dtype=np.int64),
    }
    for di, df in enumerate(dt_frames):
        npz_dict[f"dt_pts_{di}"] = df["pts"]
        npz_dict[f"dt_map_{di}"] = df["dt"]
        npz_dict[f"dt_meta_{di}"] = np.array([df.get("frame_id", df.get("fid", di)), df["W"], df["H"]], dtype=np.int64)
    for wi, it in enumerate(items):
        fids = np.asarray(it["frame_ids"], dtype=np.int64)
        balm_p = np.asarray([it["balm_poses"][int(f)] for f in fids], dtype=np.float64)
        npz_dict[f"win_{wi}_seg"] = np.array([it["seg"]], dtype=np.int64)
        npz_dict[f"win_{wi}_anchor"] = np.array([it["anchor_frame"]], dtype=np.int64)
        npz_dict[f"win_{wi}_scale_used"] = np.array([ref.s_ref * float(it["scale"])], dtype=np.float64)
        npz_dict[f"win_{wi}_frame_ids"] = fids
        npz_dict[f"win_{wi}_balm_poses"] = balm_p
        npz_dict[f"win_{wi}_plane_c"] = it["plane_c"]
        npz_dict[f"win_{wi}_plane_n"] = it["plane_n"]
        npz_dict[f"win_{wi}_plane_grp"] = it["plane_grp"]
        npz_dict[f"win_{wi}_plane_th"] = it["plane_th"]
        npz_dict[f"win_{wi}_plane_vid"] = it["plane_voxel_id"]
        npz_dict[f"win_{wi}_sfm_pid"] = it["sfm_pid"]
        npz_dict[f"win_{wi}_sfm_c"] = it["sfm_c"]
        npz_dict[f"win_{wi}_sfm_w"] = it["sfm_w"]
        npz_dict[f"win_{wi}_sfm_n"] = it["sfm_n"]
        npz_dict[f"win_{wi}_sfm_has_n"] = it["sfm_has_n"]
        npz_dict[f"win_{wi}_sfm_planarity"] = it["sfm_planarity"]
        npz_dict[f"win_{wi}_sfm_l1"] = it["sfm_l1"]
        npz_dict[f"win_{wi}_sfm_track_len"] = it["sfm_track_len"]
        npz_dict[f"win_{wi}_sfm_reproj_err"] = it["sfm_reproj_err"]
        npz_dict[f"win_{wi}_raw_g_xyz"] = it["raw_g_xyz"]
        npz_dict[f"win_{wi}_raw_obs_xyz"] = it["raw_obs_xyz"]

    np.savez_compressed(npz_path, **npz_dict)
    meta = {
        "seq": seq,
        "git_commit": get_git_commit(),
        "n_frames": int(n_frames),
        "n_col_registered": int(np.sum(col_registered)),
        "n_col_unregistered": int(len(col_unreg_fids)),
        "n_col_total_imgs": int(n_col_total_imgs),
        "n_col_oob_frames": int(n_col_oob_frames),
        "max_col_gap": max_col_gap,
        "n_glim_finite": int(np.sum(glim_fin)),
        "n_glim_nonfinite": int(np.sum(~glim_fin)),
        "s_ref": float(ref.s_ref),
        "alpha_k": [float(x) for x in alpha_k],
        "boundaries": [int(x) for x in boundaries],
        "anchors_by_seg": {str(k): int(v) for k, v in anchors_by_seg.items()},
        "n_segs": int(n_segs),
        "n_windows": int(len(items)),
        "n_empty_windows": int(n_empty_windows),
        "n_planes_total": int(sum(win_n_planes)),
        "n_win_pts_total": int(sum(win_n_pts)),
        "n_unique_win_pids": int(len(win_pids_sorted)),
        "n_2d_obs_total": int(len(obs_pid)),
        "obs_per_pt_med": float(np.median(win_obs_counts)) if len(win_obs_counts) else 0.0,
        "n_dt_frames": int(len(dt_frames)),
        "n_corr0_total": int(len(corr0["G_id"])),
        "n_corr0_g": n_corr_g,
        "n_corr0_wx": n_corr_wx,
        "n_corr0_wy": n_corr_wy,
        "colmap_jumps": jump_audit,
        "ba_connectivity": ba_conn,
        "k_diff_vs_kitti_p2": k_diff,
        "baseline_a2": {
            "he": e_he,
            "gndpre": e_pre,
            "c3": e_c3,
            "c3_deg": bool(c3_dg["degenerate"]),
            "c3_status": str(c3_dg["status"]),
            "c3_obs_dim": int(c3_dg["obs_dim"]),
            "dt6": e_dt,
            "dt_ok": bool(dt_dg.get("opt_success", False)),
        },
        "provenance": {
            "points3D_sha256": sha256_file(sfm_dir / "points3D.bin"),
            "glim64_odom_sha256": sha256_file(glim_path),
            "cache_npz_sha256": sha256_file(npz_path),
        },
        "exp100_crosscheck": crosscheck,
        "npz_path": str(npz_path),
        "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json_path.write_text(json.dumps(meta, indent=2, default=json_default))
    print(f"  [Seq {seq}] Saved {npz_path.name} ({meta['npz_size_mb']:.2f} MB) in {meta['elapsed_s']:.1f}s", flush=True)
    return meta


def write_phase0_reports(cache_dir: Path, out_dir: Path, metas: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. experiment_coverage.csv
    cov_rows = []
    for s in ALL_SEQS:
        e100_done = s in ("04", "06")
        e101_full = s in ("01", "04", "06", "07")
        e102_done = s in ("04", "06")
        cov_rows.append({
            "seq": s,
            "exp100_prev_status": "done(P0..P5)" if e100_done else "missing",
            "exp100_prev_commit": "6fd2ab2/629ce9a" if e100_done else "",
            "exp100_action": "reuse_and_verify" if e100_done else "run_all_P0_to_P5",
            "exp101_prev_B0_B2": "done",
            "exp101_prev_B1_B3": "done" if e101_full else "missing",
            "exp101_prev_commit": "24bbfa2",
            "exp101_action": "verify_only" if e101_full else "run_missing_B1_B3",
            "exp102_prev_status": "done(V0..V3)" if e102_done else "missing",
            "exp102_prev_commit": "52acd25" if e102_done else "",
            "exp102_action": "reuse_and_verify" if e102_done else "run_all_V0_to_V3",
            "exp103_action": "run_C0_C1_C2_C3",
        })
    write_csv(out_dir / "experiment_coverage.csv", cov_rows)

    # 2. input_audit.csv
    aud_rows = []
    for m in sorted(metas, key=lambda x: x["seq"]):
        bc = m["ba_connectivity"]
        cj = m["colmap_jumps"]
        b_a2 = m["baseline_a2"]
        aud_rows.append({
            "seq": m["seq"],
            "n_frames": m["n_frames"],
            "n_col_reg": m["n_col_registered"],
            "n_col_unreg": m["n_col_unregistered"],
            "col_reg_pct": round(100.0 * m["n_col_registered"] / max(m["n_frames"], 1), 2),
            "max_col_gap": m["max_col_gap"],
            "n_glim_nonfinite": m["n_glim_nonfinite"],
            "s_ref": round(m["s_ref"], 6),
            "n_segs": m["n_segs"],
            "n_windows": m["n_windows"],
            "n_empty_windows": m["n_empty_windows"],
            "n_planes": m["n_planes_total"],
            "n_unique_win_pids": m["n_unique_win_pids"],
            "n_2d_obs_total": m["n_2d_obs_total"],
            "obs_per_pt_med": m["obs_per_pt_med"],
            "n_corr0_g": m["n_corr0_g"],
            "n_corr0_wx": m["n_corr0_wx"],
            "n_corr0_wy": m["n_corr0_wy"],
            "n_colmap_jumps": cj["n_abnormal_jumps"],
            "max_step_t_m": cj["max_step_t_m"],
            "max_step_r_deg": cj["max_step_r_deg"],
            "v1_cc_sum": bc["v1_cc_total"],
            "v1_disc_sum": bc["v1_disc_total"],
            "v3_cc_sum": bc["v3_cc_total"],
            "v3_disc_sum": bc["v3_disc_total"],
            "a2_he_t_cm": round(b_a2["he"]["t_cm"], 2),
            "a2_c3_t_cm": round(b_a2["c3"]["t_cm"], 2),
            "a2_dt6_t_cm": round(b_a2["dt6"]["t_cm"], 2),
            "a2_c3_deg": b_a2["c3_deg"],
            "a2_c3_obs_dim": b_a2["c3_obs_dim"],
            "cache_mb": m["npz_size_mb"],
            "cache_elapsed_s": m["elapsed_s"],
        })
    write_csv(out_dir / "input_audit.csv", aud_rows)
    print(f"\n[Phase 0] Wrote {out_dir / 'experiment_coverage.csv'} and {out_dir / 'input_audit.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=list(ALL_SEQS))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ALL11_CACHE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_PHASE1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    skip = args.skip_existing or args.resume
    t0 = time.time()
    metas: list[dict[str, Any]] = []
    if args.workers <= 1 or len(args.seqs) <= 1:
        for s in args.seqs:
            metas.append(extract_seq_base(s, args.cache_dir, skip_existing=skip))
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(extract_seq_base, s, args.cache_dir, skip_existing=skip): s for s in args.seqs}
            for fut in cf.as_completed(futs):
                metas.append(fut.result())

    # If all 11 metas exist on disk, write combined Phase 0 reports
    all_metas = []
    for s in ALL_SEQS:
        jp = args.cache_dir / f"seq_{s}_base.json"
        if jp.is_file():
            all_metas.append(json.loads(jp.read_text()))
    if all_metas:
        write_phase0_reports(args.cache_dir, args.out_dir, all_metas)
    print(f"[Phase 0] Done in {time.time() - t0:.1f}s ({len(metas)} processed, {len(all_metas)} total cached).", flush=True)


if __name__ == "__main__":
    main()
